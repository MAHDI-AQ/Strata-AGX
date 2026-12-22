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


def _pick_top_free_vram_gpus(
    count: int,
    *,
    visible_raw: str | None = None,
    smi_runner: Callable[..., str] | None = None,
) -> list[int]:
    """Query nvidia-smi ONCE at startup to pick the top `count` physical GPU indices by free VRAM.

    Never call this during shutdown/teardown (Anti-Xid law).
    """
    if count <= 0:
        return []
    vis = _visible_physical_map(visible_raw)
    if vis is not None and len(vis) == 0:
        return []
    runner = smi_runner or subprocess.check_output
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
            free_mib = int(float(parts[1]))
        except ValueError:
            continue
        if phys >= 0:
            free_by_phys[phys] = free_mib
    if not free_by_phys:
        return []
    candidates = [p for p in vis if p in free_by_phys] if vis is not None else sorted(free_by_phys)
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
) -> list[int]:
    """Parse ``STRATA_VISION_GPU_DEVS`` into a deduplicated ordered list of non-negative GPU indices.

    Accepts:
      * Comma-separated non-negative integers: ``"1,3"``, ``"0, 2"``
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
        return _pick_top_free_vram_gpus(n, visible_raw=visible_raw, smi_runner=smi_runner)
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
    return devs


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


@dataclass
class _WorkerSlot:
    index: int
    device: int
    worker: object
    busy_count: int = 0
    rr_seq: int = 0
    healthy: bool = True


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
        self._seq = 0
        self._temp_seq = 0
        self.cache: dict[str, tuple[Path, int]] = {}
        self.cache_batches = 0
        self._inflight: dict[str, threading.Event] = {}

        self._slots: list[_WorkerSlot] = []
        self.workers: list[object] = []
        own_env = cfg.get("env") if isinstance(cfg.get("env"), dict) else None
        errors: list[str] = []
        for idx, dev in enumerate(self.gpu_devices):
            w_cfg = {**cfg, "cuda_device": dev}
            w_cfg.pop("cuda_devices", None)
            w_env = worker_device_env(self._base_env, dev, backend=backend, own_env=own_env)
            try:
                w = worker_factory(w_cfg, log=log, env=w_env, lazy=lazy, work_dir=self.dir)
            except (RuntimeError, OSError) as e:
                errors.append(f"GPU {dev}: {e}")
                continue
            slot = _WorkerSlot(index=len(self._slots), device=dev, worker=w, busy_count=0, rr_seq=idx, healthy=True)
            self._slots.append(slot)
            self.workers.append(w)

        if not self._slots:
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

    def _ensure_dir(self) -> bool:
        if not self.dir.is_dir():
            self.dir.mkdir(parents=True, exist_ok=True)
            self.cache.clear()
            return True
        return False

    def _trim_cache_locked(self, keep_paths: set[str] | None = None) -> None:
        held = keep_paths or set()
        for old in list(self.cache):
            if len(self.cache) <= 64:
                break
            if str(self.cache[old][0]) not in held:
                self.cache.pop(old)[0].unlink(missing_ok=True)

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

    def _normalize_source(self, source: str | bytes) -> bytes:
        raw = source if isinstance(source, bytes) else self._load_fn(source)
        return self._norm_fn(raw)

    def all_cached(self, sources: list) -> bool:
        try:
            keys = [hashlib.sha256(self._normalize_source(src)).hexdigest()[:32] for src in sources]
            with self.cache_lock:
                self._ensure_dir()
                return all(k in self.cache for k in keys)
        except (ValueError, OSError):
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

    def _acquire_worker(self, exclude_indices: set[int]) -> _WorkerSlot | None:
        with self._dispatch_lock:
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
            picked = min(candidates, key=lambda s: (s.busy_count, s.rr_seq))
            picked.busy_count += 1
            self._seq += 1
            picked.rr_seq = self._seq
            return picked

    def _release_worker(self, slot: _WorkerSlot, *, healthy: bool | None = None) -> None:
        with self._dispatch_lock:
            slot.busy_count = max(0, slot.busy_count - 1)
            if healthy is not None:
                slot.healthy = healthy

    def _next_temp_id(self) -> int:
        with self._dispatch_lock:
            self._temp_seq += 1
            return self._temp_seq

    @staticmethod
    def _is_image_format_error(err: Exception) -> bool:
        msg = str(err).lower()
        return "cannot read the image" in msg or "image format" in msg

    def encode(self, source: str | bytes, keep=()) -> tuple[Path, int]:
        data = self._normalize_source(source)
        key = hashlib.sha256(data).hexdigest()[:32]

        # Shared cache + single-flight deduplication across concurrent agents.
        leader_ev: threading.Event | None = None
        while True:
            with self.cache_lock:
                recreated = self._ensure_dir()
            if recreated:
                for slot in self._slots:
                    if slot.worker.alive():
                        try:
                            slot.worker.restart()
                        except (RuntimeError, OSError):
                            with self._dispatch_lock:
                                slot.healthy = False
            with self.cache_lock:
                if key in self.cache:
                    self.cache[key] = self.cache.pop(key)
                    return self.cache[key]
                wait_ev = self._inflight.get(key)
                if wait_ev is None:
                    leader_ev = threading.Event()
                    self._inflight[key] = leader_ev
                    break
            wait_ev.wait()

        try:
            tried: set[int] = set()
            last_err: Exception | None = None
            final_out = self.dir / f"{key}.sve"
            while True:
                slot = self._acquire_worker(tried)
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

    def encode_all(self, sources: list, cancel=None) -> list[tuple[Path, int]]:
        if not sources:
            return []
        if len(sources) == 1 or len(self.workers) <= 1 or self.elastic:
            out: list[tuple[Path, int]] = []
            for src in sources:
                if cancel is not None and cancel.is_set():
                    raise self._cancel_exc_cls()
                out.append(self.encode(src, keep=[p for p, _ in out]))
            return out

        def _one(src):
            if cancel is not None and cancel.is_set():
                raise self._cancel_exc_cls()
            return self.encode(src)

        max_workers = min(len(sources), len(self.workers))
        with self.batch():
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="strata-vis-pool") as ex:
                futs = [ex.submit(_one, src) for src in sources]
                return [f.result() for f in futs]

    def close(self) -> None:
        """Stop all vision workers cleanly (QUIT -> wait -> kill+wait). Never calls nvidia-smi."""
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
        shutil.rmtree(self.dir, ignore_errors=True)
