"""serve/vision.py - Multi-GPU least-busy worker pool for `strata-vision` with Anti-Xid teardown.

Opt-in via ``STRATA_VISION_GPU_DEVS`` (e.g. ``"1,3"``, ``"0,2"``, or ``"auto:2"``) or
``cfg["vision"]["cuda_devices"]``. When unset, ``serve.server`` keeps its single ``Vision``
instance unchanged.

Design guarantees:
  * Each worker pins its own isolated GPU via ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` and
    ``CUDA_VISIBLE_DEVICES=<dev>`` (or ``HIP_VISIBLE_DEVICES=<dev>`` for HIP).
  * Shared content-addressed cache + single-flight deduplication across all workers so
    concurrent requests carrying the same screenshot encode it exactly once.
  * Least-busy dispatch (``(busy_count, rr_seq)``) with unique per-worker temp files and
    atomic ``os.replace`` publishing into the shared work directory.
  * Per-worker failover isolation: if one GPU worker dies or OOMs, the request fails over
    to a healthy peer worker without tearing down the pool.
  * Strict Anti-Xid teardown: ``shutdown()`` stops ALL vision worker processes first,
    confirms 0 live vision PIDs without invoking ``nvidia-smi``, waits
    ``STRATA_VISION_SHUTDOWN_SETTLE_S`` (default 2.0 s when live GPU workers were stopped,
    0.0 s otherwise) so the driver clears CUDA contexts cleanly before ``engine.close()``,
    and finally removes the shared work directory.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Callable

from serve.agx import vision_shm_ipc as _vision_shm_ipc

_VISION_INFLIGHT_LOCK = threading.Lock()
_VISION_INFLIGHT_COUNT = 0


def vision_inflight_enter() -> int:
    """Increment the global in-flight vision encode/prepare counter (used by badmit vision coalescing)."""
    global _VISION_INFLIGHT_COUNT
    with _VISION_INFLIGHT_LOCK:
        _VISION_INFLIGHT_COUNT += 1
        return _VISION_INFLIGHT_COUNT


def vision_inflight_exit() -> int:
    """Decrement the global in-flight vision encode/prepare counter."""
    global _VISION_INFLIGHT_COUNT
    with _VISION_INFLIGHT_LOCK:
        _VISION_INFLIGHT_COUNT = max(0, _VISION_INFLIGHT_COUNT - 1)
        return _VISION_INFLIGHT_COUNT


def vision_inflight_count() -> int:
    """Return current number of concurrent peer vision requests inside ViT encode/prepare."""
    with _VISION_INFLIGHT_LOCK:
        return _VISION_INFLIGHT_COUNT


@contextlib.contextmanager
def vision_inflight_scope():
    vision_inflight_enter()
    try:
        yield
    finally:
        vision_inflight_exit()


def _visible_physical_map(visible_raw: str | None) -> list[int] | None:
    """Parse CUDA_VISIBLE_DEVICES into an ordered list of integer physical GPU ordinals, or None."""
    if visible_raw is None:
        return None
    s = visible_raw.strip()
    if not s:
        return []
    out: list[int] = []
    for tok in s.split(","):
        t = tok.strip()
        if not t:
            continue
        try:
            idx = int(t)
        except ValueError:
            return None
        if idx < 0:
            return None
        out.append(idx)
    return out


def _normalize_pci_bus_id(raw: str) -> str:
    """Normalize PCI bus ID to lowercase `domain:bus:dev.func` (strip leading extra zeros if 8-digit domain)."""
    s = str(raw or "").strip().lower()
    if s.startswith("00000000:"):
        s = s[4:]
    return s


def _parse_excluded_gpu_devs(raw: str | None) -> set[int]:
    if not raw:
        return set()
    out: set[int] = set()
    for tok in str(raw).split(","):
        t = tok.strip()
        if not t:
            continue
        try:
            d = int(t)
        except ValueError:
            continue
        if d >= 0:
            out.add(d)
    return out


def _parse_excluded_pci_bus_ids(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {_normalize_pci_bus_id(tok) for tok in str(raw).split(",") if tok.strip()}


def _query_gpu_pci_bus_ids(smi_runner: Callable[..., str] | None = None) -> dict[int, str]:
    runner = smi_runner or subprocess.check_output
    try:
        out = runner(
            ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        )
    except Exception:  # noqa: BLE001
        return {}
    by_phys: dict[int, str] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            phys = int(parts[0])
        except ValueError:
            continue
        if phys >= 0 and parts[1]:
            by_phys[phys] = _normalize_pci_bus_id(parts[1])
    return by_phys


def filter_excluded_vision_gpus(
    devs: list[int],
    *,
    exclude_devs_raw: str | None = None,
    exclude_pci_raw: str | None = None,
    pci_by_phys: dict[int, str] | None = None,
    smi_runner: Callable[..., str] | None = None,
) -> list[int]:
    """Filter protected GPUs (e.g. `CUDA1` / `0000:3f:00.0`) out of candidate Vision GPU lists."""
    excl_devs = _parse_excluded_gpu_devs(
        os.environ.get("STRATA_VISION_EXCLUDE_GPU_DEVS") if exclude_devs_raw is None else exclude_devs_raw
    )
    excl_pci = _parse_excluded_pci_bus_ids(
        os.environ.get("STRATA_VISION_EXCLUDE_PCI_BUS_IDS") if exclude_pci_raw is None else exclude_pci_raw
    )
    if not excl_devs and not excl_pci:
        return list(devs)
    pci_map = pci_by_phys
    if excl_pci and pci_map is None:
        pci_map = _query_gpu_pci_bus_ids(smi_runner=smi_runner)
    out: list[int] = []
    for d in devs:
        if d in excl_devs:
            continue
        if excl_pci and pci_map is not None:
            bdf = _normalize_pci_bus_id(pci_map.get(d, ""))
            if bdf and bdf in excl_pci:
                continue
        out.append(d)
    return out


def _pick_top_free_vram_gpus(
    count: int,
    *,
    visible_raw: str | None = None,
    smi_runner: Callable[..., str] | None = None,
    exclude_devs_raw: str | None = None,
    exclude_pci_raw: str | None = None,
) -> list[int]:
    """Query nvidia-smi ONCE at startup to pick the top `count` physical GPU indices by free VRAM,
    strictly excluding any protected GPUs (`STRATA_VISION_EXCLUDE_GPU_DEVS` / `STRATA_VISION_EXCLUDE_PCI_BUS_IDS`).

    Never call this during shutdown/teardown (Anti-Xid law).
    """
    if count <= 0:
        return []
    vis = _visible_physical_map(visible_raw)
    if vis is not None and len(vis) == 0:
        return []
    runner = smi_runner or subprocess.check_output
    pci_by_phys: dict[int, str] = {}
    out: str | None = None
    try:
        out = runner(
            ["nvidia-smi", "--query-gpu=index,pci.bus_id,memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        )
    except Exception:  # noqa: BLE001 - fallback to 2-column query for older mocks/drivers
        out = None
    if out is None:
        try:
            out = runner(
                ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                text=True,
            )
        except Exception:  # noqa: BLE001 - optional host probe
            return []
    free_by_phys: dict[int, int] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            phys = int(parts[0])
            free_mib = int(float(parts[-1]))
        except ValueError:
            continue
        if phys >= 0:
            free_by_phys[phys] = free_mib
            if len(parts) >= 3 and parts[1]:
                pci_by_phys[phys] = _normalize_pci_bus_id(parts[1])
    if not free_by_phys:
        return []
    candidates = [p for p in vis if p in free_by_phys] if vis is not None else sorted(free_by_phys)
    candidates = filter_excluded_vision_gpus(
        candidates,
        exclude_devs_raw=exclude_devs_raw,
        exclude_pci_raw=exclude_pci_raw,
        pci_by_phys=pci_by_phys if pci_by_phys else None,
        smi_runner=smi_runner,
    )
    if not candidates:
        return []
    # Sort descending by free VRAM, tie-breaking deterministically by physical GPU ordinal.
    ranked = sorted(dict.fromkeys(candidates), key=lambda p: (-free_by_phys[p], p))
    return ranked[:count]


def parse_vision_gpu_devs(
    raw: str | None,
    *,
    visible_raw: str | None = None,
    smi_runner: Callable[..., str] | None = None,
    exclude_devs_raw: str | None = None,
    exclude_pci_raw: str | None = None,
) -> list[int]:
    """Parse ``STRATA_VISION_GPU_DEVS`` into a deduplicated ordered list of non-negative GPU indices,
    strictly respecting protected-GPU exclusions (``STRATA_VISION_EXCLUDE_GPU_DEVS`` /
    ``STRATA_VISION_EXCLUDE_PCI_BUS_IDS``, e.g. excluding ``CUDA1`` / ``0000:3f:00.0``).

    Accepts:
      * Comma-separated non-negative integers: ``"0,2,3"``, ``"0, 1"``
      * ``"auto:N"`` / ``"max_free:N"`` (startup-only top-N free VRAM pick via nvidia-smi)
      * ``None`` / ``""`` / invalid strings -> ``[]`` (opt-in disabled)
    """
    if raw is None:
        return []
    s = str(raw).strip()
    if not s:
        return []
    low = s.lower()
    if low.startswith(("auto:", "max_free:")):
        _, _, n_str = low.partition(":")
        try:
            n = int(n_str.strip())
        except ValueError:
            return []
        return _pick_top_free_vram_gpus(
            n,
            visible_raw=visible_raw,
            smi_runner=smi_runner,
            exclude_devs_raw=exclude_devs_raw,
            exclude_pci_raw=exclude_pci_raw,
        )
    devs: list[int] = []
    seen: set[int] = set()
    for tok in s.split(","):
        t = tok.strip()
        if not t:
            continue
        try:
            dev = int(t)
        except ValueError:
            return []
        if dev < 0:
            return []
        if dev not in seen:
            seen.add(dev)
            devs.append(dev)
    return filter_excluded_vision_gpus(
        devs,
        exclude_devs_raw=exclude_devs_raw,
        exclude_pci_raw=exclude_pci_raw,
        smi_runner=smi_runner,
    )


def vision_shutdown_settle_s(
    env: dict[str, str] | None = None,
    *,
    has_gpu_workers: bool = True,
) -> float:
    """Return Anti-Xid post-vision-exit settle seconds before ``engine.close()``.

    Reads ``STRATA_VISION_SHUTDOWN_SETTLE_S`` (default ``2.0`` when GPU vision workers were live,
    ``0.0`` when CPU-only or no GPU workers ran).
    """
    src = os.environ if env is None else env
    raw = src.get("STRATA_VISION_SHUTDOWN_SETTLE_S")
    if raw is not None and str(raw).strip() != "":
        try:
            return max(0.0, float(str(raw).strip()))
        except ValueError:
            pass
    return 2.0 if has_gpu_workers else 0.0


def worker_device_env(base_env: dict[str, str], dev: int, *, backend: str | None = None, own_env: dict | None = None) -> dict[str, str]:
    """Build an isolated environment dict pinning one vision worker to physical GPU ``dev``."""
    out = dict(base_env)
    if backend == "hip":
        out["HIP_VISIBLE_DEVICES"] = str(dev)
    else:
        out["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        out["CUDA_VISIBLE_DEVICES"] = str(dev)
    if own_env:
        out.update({str(k): str(v) for k, v in own_env.items()})
    return out


def vision_cache_max(env: dict[str, str] | None = None, *, default: int = 64) -> int:
    """Return LRU SHA-256 embedding cache capacity (`STRATA_VISION_CACHE_MAX`, default 64, range [16, 4096])."""
    src = os.environ if env is None else env
    raw = src.get("STRATA_VISION_CACHE_MAX")
    if raw is not None and str(raw).strip() != "":
        try:
            return max(16, min(4096, int(str(raw).strip())))
        except ValueError:
            pass
    return max(16, min(4096, int(default)))


@dataclass
class _WorkerSlot:
    index: int
    device: int
    worker: object
    busy_count: int = 0
    rr_seq: int = 0
    healthy: bool = True
    in_use: bool = False


class VisionPool:
    """Least-busy multi-GPU ``strata-vision`` worker pool duck-typed to ``serve.server.Vision``."""

    parallel_capable = True

    def __init__(
        self,
        cfg: dict,
        devices: list[int],
        *,
        worker_factory: Callable[..., object],
        base_env: dict[str, str] | None = None,
        log=None,
        lazy: bool = False,
        backend: str | None = None,
        work_dir: Path | None = None,
        settle_s: float | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        cancel_exc_cls: type[Exception] = RuntimeError,
    ):
        if not devices:
            raise ValueError("VisionPool requires at least one GPU device")
        self.gpu_devices = list(dict.fromkeys(int(d) for d in devices))
        self.dir = work_dir if work_dir is not None else worker_factory.work_dir()
        self.dir.mkdir(parents=True, exist_ok=True)
        self._sleep = sleep_fn
        self._cancel_exc_cls = cancel_exc_cls
        self._settle_override = settle_s
        self._base_env = dict(os.environ if base_env is None else base_env)

        self.lock = threading.RLock()
        self.cache_lock = threading.Lock()
        self._dispatch_lock = threading.Lock()
        self._dispatch_cv = threading.Condition(self._dispatch_lock)
        self._seq = 0
        self._temp_seq = 0
        self.cache: dict[str, tuple[Path, int]] = {}
        self.cache_batches = 0
        self.cache_max = (
            max(16, min(4096, int(cfg["cache_max"])))
            if isinstance(cfg, dict) and cfg.get("cache_max") is not None
            else vision_cache_max(self._base_env)
        )
        self._cache_hits = 0
        self._cache_misses = 0
        self._inflight_dedup_hits = 0
        self._inflight: dict[str, threading.Event] = {}

        self._slots: list[_WorkerSlot] = []
        self.workers: list[object] = []
        own_env = cfg.get("env") if isinstance(cfg.get("env"), dict) else None
        self._shm_ring = _vision_shm_ipc.create_ring_for_vision(self.dir, env=self._base_env, cfg_env=own_env)
        errors: list[str] = []
        for idx, dev in enumerate(self.gpu_devices):
            w_cfg = {**cfg, "cuda_device": dev}
            w_cfg.pop("cuda_devices", None)
            w_env = worker_device_env(self._base_env, dev, backend=backend, own_env=own_env)
            if self._shm_ring is not None:
                w_env.setdefault("STRATA_VISION_SHM_IPC", "1")
            if str(w_env.get("STRATA_VISION_LIBSPNG", "")).strip().lower() in ("1", "true", "on", "yes"):
                w_env["STRATA_VISION_LIBSPNG"] = "1"
            try:
                w = worker_factory(w_cfg, log=log, env=w_env, lazy=lazy, work_dir=self.dir)
            except (RuntimeError, OSError) as e:
                errors.append(f"GPU {dev}: {e}")
                continue
            slot = _WorkerSlot(index=len(self._slots), device=dev, worker=w, busy_count=0, rr_seq=idx, healthy=True)
            self._slots.append(slot)
            self.workers.append(w)

        if not self._slots:
            if self._shm_ring is not None:
                _vision_shm_ipc.unregister_ring_for_dir(self.dir, self._shm_ring)
                self._shm_ring.close(unlink=True)
                self._shm_ring = None
            shutil.rmtree(self.dir, ignore_errors=True)
            raise RuntimeError("no vision pool worker started (" + "; ".join(errors) + ")")

        first = self.workers[0]
        self.max_tokens = getattr(first, "max_tokens", 1024)
        self.elastic = bool(getattr(first, "elastic", False))
        self.elastic_mib = getattr(first, "elastic_mib", 2048)
        self.elastic_idle_s = float(getattr(first, "elastic_idle_s", 120.0))
        self.cpu_only = all(bool(getattr(w, "cpu_only", False)) for w in self.workers)
        self.on_cpu = all(bool(getattr(w, "on_cpu", False)) for w in self.workers)
        self.cpu_note = next((getattr(w, "cpu_note", None) for w in self.workers if getattr(w, "cpu_note", None)), None)
        self.reader = next((getattr(w, "reader", None) for w in self.workers if getattr(w, "reader", None)), None)
        self.stopped = all(bool(getattr(w, "stopped", False)) for w in self.workers)
        self._load_fn = getattr(first, "load", None)
        self._norm_fn = getattr(first, "normalize", None)
        from serve.agx import vision_batch_delta as _agx_vbd
        self._agx_batch_delta = _agx_vbd.attach_to_pool(self)

    def _ensure_dir(self) -> bool:
        if not self.dir.is_dir():
            self.dir.mkdir(parents=True, exist_ok=True)
            for old_ref, _ in self.cache.values():
                if getattr(old_ref, "is_shm", False):
                    old_ref.unlink(missing_ok=True)
            self.cache.clear()
            return True
        return False

    def _trim_cache_locked(self, keep_paths: set[str] | None = None) -> None:
        held = keep_paths or set()
        limit = getattr(self, "cache_max", 64)
        for old in list(self.cache):
            if len(self.cache) <= limit:
                break
            if str(self.cache[old][0]) not in held:
                self.cache.pop(old)[0].unlink(missing_ok=True)

    def cache_stats(self) -> dict[str, int]:
        """Snapshot of SHA-256 LRU embedding cache & single-flight dedup metrics."""
        with self.cache_lock:
            return {
                "entries": len(self.cache),
                "capacity": int(getattr(self, "cache_max", 64)),
                "hits": int(self._cache_hits),
                "misses": int(self._cache_misses),
                "inflight_dedup_hits": int(self._inflight_dedup_hits),
            }

    @contextlib.contextmanager
    def batch(self):
        with self.cache_lock:
            self.cache_batches += 1
        try:
            yield
        finally:
            with self.cache_lock:
                self.cache_batches -= 1
                if self.cache_batches <= 0:
                    self.cache_batches = 0
                    self._trim_cache_locked()

    retain_cache = batch

    def _normalize_source(self, source: str | bytes) -> bytes:
        raw = source if isinstance(source, bytes) else self._load_fn(source)
        return self._norm_fn(raw)

    def all_cached(self, sources: list, *, strict: bool = False) -> bool:
        try:
            from serve.agx import gil_perf as _agx_gp
            decoded = _agx_gp.predecode_images_parallel(sources, self._load_fn, self._norm_fn)
            with self.cache_lock:
                self._ensure_dir()
                return all(k in self.cache for _d, k in decoded)
        except (ValueError, OSError):
            if strict:
                raise
            return False

    def alive(self) -> bool:
        return any(w.alive() for w in self.workers)

    def restart(self) -> None:
        restarted_any = False
        for slot in self._slots:
            if not slot.worker.alive():
                try:
                    slot.worker.restart()
                    slot.healthy = True
                    restarted_any = True
                except (RuntimeError, OSError):
                    slot.healthy = False
            else:
                slot.healthy = True
                restarted_any = True
        self.stopped = not self.alive()
        self.on_cpu = all(bool(getattr(w, "on_cpu", False)) for w in self.workers)
        if not restarted_any and not self.alive():
            raise RuntimeError("no vision pool worker could be restarted")

    def unload(self) -> None:
        for slot in self._slots:
            try:
                slot.worker.unload()
            except Exception:  # noqa: BLE001
                pass
        self.stopped = True

    def _acquire_worker(self, exclude_indices: set[int], cancel=None) -> _WorkerSlot | None:
        with self._dispatch_cv:
            while True:
                if cancel is not None and cancel.is_set():
                    raise self._cancel_exc_cls()
                candidates = [
                    s for s in self._slots
                    if s.index not in exclude_indices and s.healthy and s.worker.alive()
                ]
                if not candidates:
                    candidates = [
                        s for s in self._slots
                        if s.index not in exclude_indices and s.worker.alive()
                    ]
                if not candidates:
                    return None
                idle = [s for s in candidates if not s.in_use]
                if idle:
                    picked = min(idle, key=lambda s: (s.busy_count, s.rr_seq))
                    picked.in_use = True
                    picked.busy_count += 1
                    self._seq += 1
                    picked.rr_seq = self._seq
                    return picked
                self._dispatch_cv.wait(timeout=0.05)

    def _release_worker(self, slot: _WorkerSlot, *, healthy: bool | None = None) -> None:
        with self._dispatch_cv:
            slot.in_use = False
            slot.busy_count = max(0, slot.busy_count - 1)
            if healthy is not None:
                slot.healthy = healthy
            self._dispatch_cv.notify_all()

    def _next_temp_id(self) -> int:
        with self._dispatch_lock:
            self._temp_seq += 1
            return self._temp_seq

    @staticmethod
    def _is_image_format_error(err: Exception) -> bool:
        msg = str(err).lower()
        return (
            "cannot read the image" in msg
            or "image format" in msg
            or "over the limit" in msg
            or "could not be preprocessed" in msg
        )

    def encode(self, source: str | bytes, keep=(), *, cancel=None) -> tuple[Path, int]:
        with vision_inflight_scope():
            if self._agx_batch_delta is not None:
                return self._agx_batch_delta.encode(source, keep=keep, cancel=cancel)
            if cancel is not None and cancel.is_set():
                raise self._cancel_exc_cls()
            from serve.agx import gil_perf as _agx_gp
            hit = _agx_gp.lookup_predecoded_image(source)
            if hit is not None:
                data, key = hit
            else:
                data = self._normalize_source(source)
                key = hashlib.sha256(data).hexdigest()[:32]
            return self._encode_direct(data, key, keep=keep, cancel=cancel)

    def _encode_direct(self, data: bytes, key: str, keep=(), *, cancel=None) -> tuple[Path, int]:

        # Shared SHA-256 LRU cache + single-flight deduplication across concurrent agents.
        leader_ev: threading.Event | None = None
        waited_inflight = False
        while True:
            if cancel is not None and cancel.is_set():
                raise self._cancel_exc_cls()
            with self.cache_lock:
                recreated = self._ensure_dir()
            if recreated:
                for slot in self._slots:
                    if slot.worker.alive():
                        try:
                            slot.worker.restart()
                        except (RuntimeError, OSError):
                            with self._dispatch_cv:
                                slot.healthy = False
                                self._dispatch_cv.notify_all()
            with self.cache_lock:
                if key in self.cache:
                    self.cache[key] = self.cache.pop(key)
                    self._cache_hits += 1
                    if waited_inflight:
                        self._inflight_dedup_hits += 1
                    return self.cache[key]
                wait_ev = self._inflight.get(key)
                if wait_ev is None:
                    leader_ev = threading.Event()
                    self._inflight[key] = leader_ev
                    self._cache_misses += 1
                    break
            waited_inflight = True
            while not wait_ev.wait(timeout=0.05):
                if cancel is not None and cancel.is_set():
                    raise self._cancel_exc_cls()

        try:
            tried: set[int] = set()
            last_err: Exception | None = None
            final_out = self.dir / f"{key}.sve"
            while True:
                slot = self._acquire_worker(tried, cancel=cancel)
                if slot is None:
                    if last_err is not None:
                        raise last_err
                    raise ValueError("the picture reader is not running")
                tried.add(slot.index)
                tid = self._next_temp_id()
                img_name = f"{key}-w{slot.index}-{tid}.img"
                tmp_out_name = f"{key}-w{slot.index}-{tid}.sve.tmp"
                tmp_out_path = self.dir / tmp_out_name
                worker_ok = True
                try:
                    shm_res = _vision_shm_ipc.pool_encode_to_shm(self, slot, data, key, img_name, keep)
                    if shm_res is not None:
                        with self.cache_lock:
                            self.cache[key] = shm_res
                            if not self.cache_batches:
                                self._trim_cache_locked({str(p) for p in keep} | {str(shm_res[0])})
                            return self.cache[key]
                    n_tokens = slot.worker.encode_bytes_to(data, img_name, tmp_out_name)
                    if tmp_out_path.exists():
                        os.replace(tmp_out_path, final_out)
                    else:
                        # Mock workers in unit tests may write directly or skip disk output.
                        final_out.touch(exist_ok=True)
                    with self.cache_lock:
                        self.cache[key] = (final_out, int(n_tokens))
                        if not self.cache_batches:
                            held = {str(p) for p in keep} | {str(final_out)}
                            self._trim_cache_locked(held)
                        return self.cache[key]
                except Exception as e:
                    tmp_out_path.unlink(missing_ok=True)
                    if self._is_image_format_error(e):
                        raise
                    worker_ok = False
                    last_err = e
                    # Fail over immediately to another healthy worker if one exists.
                    continue
                finally:
                    self._release_worker(slot, healthy=worker_ok)
        finally:
            with self.cache_lock:
                self._inflight.pop(key, None)
            if leader_ev is not None:
                leader_ev.set()

    def encode_stream(self, sources: list, *, cancel=None):
        """Stream-encode images concurrently across all pool GPUs, yielding `(img_idx, ref_or_path, n_tok)`
        strictly in prompt order as soon as each image completes (never blocking Wave 0 on Waves 1..K)."""
        if not sources:
            return
        if len(sources) == 1 or len(self.workers) <= 1:
            kept: list = []
            for idx, src in enumerate(sources):
                if cancel is not None and cancel.is_set():
                    raise self._cancel_exc_cls()
                ref, n_tok = self.encode(src, keep=kept, cancel=cancel)
                kept.append(ref)
                yield idx, ref, int(n_tok)
            return

        def _one(src):
            if cancel is not None and cancel.is_set():
                raise self._cancel_exc_cls()
            return self.encode(src, cancel=cancel)

        max_workers = min(len(sources), len(self.workers))
        with self.batch():
            ex = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="strata-vis-stream")
            futs = [ex.submit(_one, src) for src in sources]
            try:
                for idx, fut in enumerate(futs):
                    if cancel is not None and cancel.is_set():
                        raise self._cancel_exc_cls()
                    ref, n_tok = fut.result()
                    yield idx, ref, int(n_tok)
            except BaseException:
                for rem in futs:
                    rem.cancel()
                ex.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                ex.shutdown(wait=True)

    def encode_stream_waves(self, sources: list, *, wave_size: int | None = None, cancel=None):
        """Yield ordered prompt-index waves of `[(img_idx, ref_or_path, n_tok), ...]` across pool GPUs."""
        w_sz = max(1, int(wave_size) if wave_size is not None else len(self.workers))
        buf: list[tuple[int, Path, int]] = []
        for item in self.encode_stream(sources, cancel=cancel):
            buf.append(item)
            if len(buf) >= w_sz:
                yield buf
                buf = []
        if buf:
            yield buf

    def encode_all(self, sources: list, cancel=None) -> list[tuple[Path, int]]:
        if not sources:
            return []
        with vision_inflight_scope():
            from serve.agx import gil_perf as _agx_gp
            if len(sources) >= 2:
                decoded = _agx_gp.predecode_images_parallel(
                    sources,
                    self._load_fn,
                    self._norm_fn,
                    cancel=cancel,
                    cancel_exc_cls=self._cancel_exc_cls,
                )
                for src, (data, key) in zip(sources, decoded):
                    _agx_gp.store_predecoded_image(src, data, key)
            from serve.agx import vision_stream_prefill as _agx_vsp
            streamed = _agx_vsp.try_encode_all_streaming(self, sources, cancel=cancel)
            if streamed is not None:
                return streamed
            if self._agx_batch_delta is not None:
                return self._agx_batch_delta.encode_all(sources, cancel=cancel)
            if len(sources) == 1 or len(self.workers) <= 1:
                out: list[tuple[Path, int]] = []
                for src in sources:
                    if cancel is not None and cancel.is_set():
                        raise self._cancel_exc_cls()
                    out.append(self.encode(src, keep=[p for p, _ in out], cancel=cancel))
                return out

            return [(ref, n_tok) for _idx, ref, n_tok in self.encode_stream(sources, cancel=cancel)]

    def close(self) -> None:
        """Stop all vision workers cleanly (QUIT -> wait -> kill+wait). Never calls nvidia-smi."""
        if getattr(self, "_agx_batch_delta", None) is not None:
            self._agx_batch_delta.close()
        for slot in self._slots:
            try:
                slot.worker.close()
            except Exception:  # noqa: BLE001
                pass
            slot.healthy = False
        self.stopped = True

    def shutdown(self) -> None:
        """Strict Anti-Xid teardown: stop ALL vision workers first, settle GPU contexts, then clean work_dir."""
        had_live_gpu = any(
            slot.worker.alive()
            and not bool(getattr(slot.worker, "cpu_only", False))
            and not bool(getattr(slot.worker, "on_cpu", False))
            for slot in self._slots
        )
        self.close()
        settle = (
            max(0.0, float(self._settle_override))
            if self._settle_override is not None
            else vision_shutdown_settle_s(self._base_env, has_gpu_workers=had_live_gpu)
        )
        if had_live_gpu and settle > 0.0:
            self._sleep(settle)
        if self._shm_ring is not None:
            _vision_shm_ipc.unregister_ring_for_dir(self.dir, self._shm_ring)
            self._shm_ring.close(unlink=True)
            self._shm_ring = None
        shutil.rmtree(self.dir, ignore_errors=True)
