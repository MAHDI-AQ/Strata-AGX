"""serve/agx/vision_stream_prefill.py - 3-GPU / 2-GPU Streaming ViT-to-LLM Prefill Overlap.

Opt-in (`STRATA_VISION_STREAM_PREFILL=1`, default OFF; requires `STRATA_VISION_SHM_IPC=1`):
  * Instead of blocking `server.py` until ALL N images finish ViT encoding before submitting
    `GENI`, reserves SHM ring slots upfront, dispatches all uncached images across all active
    VisionPool GPU workers (e.g. `0,2,3` on 4x4090 with one GPU excluded, or `0,1`
    on 2x3090), waits ONLY for Wave 0 (`min(wave0, len(uncached))` images, ~0.25-0.40s!),
    verifies Wave 0's exact grid & `n_embd`, marks Wave 1..K slots `OWNER_STREAMING` with
    deterministic preview geometry, and returns immediately so LLM Stage-0 prefill starts on
    Wave 0 while Vision GPUs encode Waves 1..K in parallel!
  * Inside C++ `vision_shm_ipc_agx.cpp`, each Wave 1..K slot is awaited right before Stage-0
    uploads that image's tokens, verified by header + payload CRC32 + exact grid parity, and
    aborted fail-closed on any producer error, client cancellation, or geometry mismatch.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import math
import os
import threading
from typing import Any

from serve.agx import vision_batch_delta as _vbd
from serve.agx import vision_shm_ipc as _vshm


def _env_lookup(name: str, env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> str | None:
    if isinstance(cfg_env, dict) and name in cfg_env and cfg_env[name] is not None:
        return str(cfg_env[name])
    src = os.environ if env is None else env
    return src.get(name)


def vision_stream_prefill_enabled(
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> bool:
    """Opt-in (`default=0`): overlap Wave 1..K ViT encoding with LLM Stage-0 prefill over VisionShmRing."""
    raw = _env_lookup("STRATA_VISION_STREAM_PREFILL", env=env, cfg_env=cfg_env)
    if raw is None:
        return False
    return str(raw).strip().lower() in ("1", "true", "on", "yes")


def vision_stream_wave0_size(
    num_workers: int,
    *,
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> int:
    """Number of leading uncached images awaited before launching GENI prefill (default: num_workers)."""
    raw = _env_lookup("STRATA_VISION_STREAM_WAVE0", env=env, cfg_env=cfg_env)
    default_w = max(1, int(num_workers))
    if raw is None or not str(raw).strip():
        return default_w
    try:
        return max(1, min(16, int(str(raw).strip())))
    except ValueError:
        return default_w


def vision_stream_min_workers(
    *,
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> int:
    """Minimum active VisionPool GPU workers required to enable streaming ViT-to-LLM overlap (default: 2;
    opt-in `STRATA_VISION_STREAM_MIN_WORKERS=1` unlocks 1-worker strict-FIFO streaming overlap)."""
    raw = _env_lookup("STRATA_VISION_STREAM_MIN_WORKERS", env=env, cfg_env=cfg_env)
    if raw is None or not str(raw).strip():
        return 2
    try:
        val = int(str(raw).strip())
    except ValueError:
        return 2
    if val < 1:
        return 2
    return max(1, min(16, val))


def _cpp_round_half_away(x: float) -> int:
    """Match C++ `std::round(float)` (round half away from zero) for exact `smart_resize` parity."""
    return int(math.floor(x + 0.5)) if x >= 0.0 else int(math.ceil(x - 0.5))


def predict_smart_resize_grid(
    w: int,
    h: int,
    *,
    zero_downscale: bool = False,
    patch: int = 16,
    merge: int = 2,
    min_tokens: int = 4,
    max_tokens: int = 16384,
) -> tuple[int, int, int] | None:
    """Predict exact `(n_tokens, nx, ny)` matching C++ `prepared_size()` in `image_prep.cpp`."""
    if w <= 0 or h <= 0 or patch <= 0 or merge <= 0:
        return None
    align = patch * merge
    if zero_downscale:
        tw = ((w + align - 1) // align) * align
        th = ((h + align - 1) // align) * align
    else:
        patch_area = align * align
        min_px = max(0, int(min_tokens)) * patch_area
        max_px = max(0, int(max_tokens)) * patch_area
        w_bar = max(align, _cpp_round_half_away(float(w) / float(align)) * align)
        h_bar = max(align, _cpp_round_half_away(float(h) / float(align)) * align)
        area = h_bar * w_bar
        if max_px > 0 and area > max_px:
            beta = math.sqrt((float(h) * float(w)) / float(max_px))
            h_bar = max(align, int(math.floor(float(h) / beta / float(align))) * align)
            w_bar = max(align, int(math.floor(float(w) / beta / float(align))) * align)
        elif min_px > 0 and area < min_px:
            beta = math.sqrt(float(min_px) / (float(h) * float(w)))
            h_bar = int(math.ceil(float(h) * beta / float(align))) * align
            w_bar = int(math.ceil(float(w) * beta / float(align))) * align
        tw, th = w_bar, h_bar
    if tw <= 0 or th <= 0:
        return None
    nx = tw // align
    ny = th // align
    return nx * ny, nx, ny


def predict_image_grid(
    data: bytes,
    *,
    zero_downscale: bool = False,
    patch: int = 16,
    merge: int = 2,
    min_tokens: int = 4,
    max_tokens: int = 16384,
) -> tuple[int, int, int] | None:
    """Fast header-only `<0.01 ms` prediction of `(n_tokens, nx, ny)` for PNG/JPEG/BMP/GIF."""
    dims = _vbd.probe_image_dimensions(data)
    if dims is None:
        return None
    return predict_smart_resize_grid(
        dims[0],
        dims[1],
        zero_downscale=zero_downscale,
        patch=patch,
        merge=merge,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
    )


class _StreamingBatchHandle:
    """Coordinates in-flight Wave 1..K background encodes and guarantees clean cleanup/abort on drop."""

    def __init__(
        self,
        executor: ThreadPoolExecutor,
        ring: _vshm.VisionShmRing,
        cancel_ev: threading.Event,
    ):
        self._executor = executor
        self._ring = ring
        self._cancel_ev = cancel_ev
        self._futures: list[tuple[Future, _vshm.AllocatedSlot]] = []
        self._lock = threading.Lock()
        self._cleaned = False

    def add_pending(self, fut: Future, alloc: _vshm.AllocatedSlot) -> None:
        with self._lock:
            self._futures.append((fut, alloc))

    def wait_all(self, timeout: float | None = None) -> None:
        """Wait for all background Wave 1..K futures to settle (used by tests and cleanup)."""
        with self._lock:
            futs = list(self._futures)
        for fut, _alloc in futs:
            try:
                fut.result(timeout=timeout)
            except Exception:  # noqa: BLE001
                pass

    def finish_and_cleanup(self) -> None:
        with self._lock:
            if self._cleaned:
                return
            self._cleaned = True
            futs = list(self._futures)
        # Signal cancel for any still-pending tasks and abort any slots that never reached READY.
        self._cancel_ev.set()
        cancelled_allocs: list[_vshm.AllocatedSlot] = []
        for fut, alloc in futs:
            if not fut.done():
                was_cancelled = fut.cancel()
                self._ring.mark_streaming_aborted(alloc.slot_idx, alloc.generation)
                if was_cancelled:
                    cancelled_allocs.append(alloc)
        # Wait briefly for active worker threads to finish I/O before shutting down executor.
        for fut, _alloc in futs:
            if not fut.cancelled():
                try:
                    fut.result(timeout=5.0)
                except Exception:  # noqa: BLE001
                    pass
        for alloc in cancelled_allocs:
            self._ring.release_aborted_write(alloc.slot_idx, alloc.generation)
        self._executor.shutdown(wait=False, cancel_futures=True)

    def __del__(self) -> None:
        try:
            self.finish_and_cleanup()
        except Exception:  # noqa: BLE001
            pass


def try_encode_all_streaming(
    pool: Any,
    sources: list,
    *,
    cancel: threading.Event | None = None,
) -> list[tuple[Any, int]] | None:
    """Attempt streaming ViT-to-LLM overlap across `VisionPool`.

    Returns `list[(ShmSlotRef, n_tokens)]` as soon as Wave 0 finishes (while Waves 1..K continue
    encoding in parallel on GPUs `0,2,3` or `0,1`), OR returns `None` cleanly to fall back to
    standard `VisionPool.encode_all()` when ineligible (flag off, < 2 images, < 2 workers, no SHM
    ring, insufficient free slots, or non-predictable image header).
    """
    base_env = getattr(pool, "_base_env", None)
    eff_env: dict[str, str] = dict(os.environ)
    if isinstance(base_env, dict):
        for k, v in base_env.items():
            if v is not None:
                eff_env[str(k)] = str(v)
    if not vision_stream_prefill_enabled(env=eff_env):
        return None
    ring: _vshm.VisionShmRing | None = getattr(pool, "_shm_ring", None)
    if ring is None or not _vshm.vision_shm_ipc_enabled(env=eff_env):
        return None
    min_workers = vision_stream_min_workers(env=eff_env)
    if len(sources) < 2 or len(getattr(pool, "workers", ())) < min_workers:
        return None

    # 1. Normalize bytes, compute keys, check cache hits, and predict grids (< 0.5 ms total for 12 images).
    zero_ds = str(eff_env.get("STRATA_VISION_ZERO_DOWNSCALE", "")).strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )
    max_tok = int(getattr(pool, "max_tokens", 16384) or 16384)

    items: list[dict[str, Any]] = []
    uncached_indices: list[int] = []
    seen_uncached_keys: dict[str, int] = {}

    from serve.agx import gil_perf as _agx_gp
    decoded_pairs = _agx_gp.predecode_images_parallel(
        sources,
        pool._load_fn,
        pool._norm_fn,
        cancel=cancel,
        cancel_exc_cls=pool._cancel_exc_cls,
    )

    for idx, (data, key) in enumerate(decoded_pairs):
        if cancel is not None and cancel.is_set():
            raise pool._cancel_exc_cls()
        cached_hit = None
        with pool.cache_lock:
            pool._ensure_dir()
            if key in pool.cache:
                ref, n_tok = pool.cache[key]
                if isinstance(ref, _vshm.ShmSlotRef) and ref.exists():
                    pool.cache[key] = pool.cache.pop(key)
                    pool._cache_hits += 1
                    cached_hit = (ref, int(n_tok))
        if cached_hit is not None:
            items.append({"idx": idx, "key": key, "data": data, "cached": cached_hit, "dup_of": None})
            continue
        if key in seen_uncached_keys:
            items.append({"idx": idx, "key": key, "data": data, "cached": None, "dup_of": seen_uncached_keys[key]})
            continue
        pred = predict_image_grid(data, zero_downscale=zero_ds, max_tokens=max_tok)
        if pred is None:
            return None  # Unknown header format -> fall back cleanly to synchronous encode_all
        seen_uncached_keys[key] = idx
        items.append({"idx": idx, "key": key, "data": data, "cached": None, "dup_of": None, "pred": pred})
        uncached_indices.append(idx)

    wave0_n = vision_stream_wave0_size(len(pool.workers), env=eff_env)
    if len(uncached_indices) <= wave0_n:
        # Everything fits in Wave 0 alone; synchronous parallel encode_all has identical latency.
        return None

    # 2. Allocate SHM slots upfront for all unique uncached images (fail closed to normal encode_all if full).
    allocs: dict[int, _vshm.AllocatedSlot] = {}
    held_cache_strs = {str(it["cached"][0]) for it in items if it["cached"] is not None}
    for u_idx in uncached_indices:
        al = _vshm._allocate_slot_for_write(ring, run_gc_on_full=True)
        if al is None:
            with pool.cache_lock:
                if _vshm._evict_one_idle_shm_locked(pool.cache, held_cache_strs):
                    al = _vshm._allocate_slot_for_write(ring, run_gc_on_full=True)
        if al is None:
            for prev_al in allocs.values():
                ring.release_aborted_write(prev_al.slot_idx, prev_al.generation)
            return None
        allocs[u_idx] = al

    # 3. Launch all unique uncached encodes across VisionPool workers concurrently!
    internal_cancel = threading.Event()
    strict_streaming = threading.Event()
    mode_lock = threading.Lock()
    finished_tail_grids: dict[int, tuple[int, int, int]] = {}
    max_workers = min(len(uncached_indices), len(pool.workers))
    executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="strata-vis-stream")
    handle = _StreamingBatchHandle(executor, ring, internal_cancel)

    def _encode_into_slot(u_idx: int, is_wave0: bool) -> dict[str, Any]:
        it = items[u_idx]
        al = allocs[u_idx]
        pred_tok, pred_nx, pred_ny = it["pred"]
        data: bytes = it["data"]
        key: str = it["key"]

        if internal_cancel.is_set() or (cancel is not None and cancel.is_set()):
            ring.mark_streaming_aborted(al.slot_idx, al.generation)
            ring.release_aborted_write(al.slot_idx, al.generation)
            raise pool._cancel_exc_cls()

        tried: set[int] = set()
        last_err: Exception | None = None
        slot_pinned = False
        try:
            while True:
                slot = pool._acquire_worker(tried, cancel=cancel)
                if slot is None:
                    raise (last_err or ValueError("the picture reader is not running"))
                tried.add(slot.index)
                tid = pool._next_temp_id()
                img_name = f"{key}-w{slot.index}-{tid}.img"
                worker_ok = True
                try:
                    n_tokens = int(slot.worker.encode_bytes_to(data, img_name, al.uri))
                    meta = ring.verify_slot_ready(al.slot_idx, al.generation, verify_payload_crc=True)
                    actual_grid = (int(meta["n_tokens"]), int(meta["nx"]), int(meta["ny"]))
                    if not is_wave0:
                        with mode_lock:
                            enforce_strict = strict_streaming.is_set()
                            if not enforce_strict:
                                finished_tail_grids[u_idx] = actual_grid
                        if enforce_strict and actual_grid != (pred_tok, pred_nx, pred_ny):
                            raise ValueError(
                                f"streaming grid mismatch: predicted {(pred_tok, pred_nx, pred_ny)}, "
                                f"actual {actual_grid}"
                            )
                    if not _vshm._pin_cache_from_write(ring, al.slot_idx, al.generation):
                        raise RuntimeError("vision shm slot lost before cache pin")
                    slot_pinned = True
                    try:
                        ref = _vshm.ShmSlotRef(
                            ring,
                            al.slot_idx,
                            al.generation,
                            key,
                            int(meta["payload_bytes"]),
                            n_tokens,
                        )
                        with pool.cache_lock:
                            old_entry = pool.cache.get(key)
                            pool.cache[key] = (ref, n_tokens)
                            pool._cache_misses += 1
                    except BaseException:
                        ring.unpin_cache(al.slot_idx, al.generation)
                        raise
                    if old_entry is not None:
                        old_ref = old_entry[0]
                        if old_ref is not ref and hasattr(old_ref, "unlink"):
                            try:
                                old_ref.unlink(missing_ok=True)
                            except Exception:  # noqa: BLE001
                                pass
                    return {"meta": meta, "ref": ref, "n_tokens": n_tokens}
                except Exception as exc:  # noqa: BLE001
                    if (
                        pool._is_image_format_error(exc)
                        or "streaming grid mismatch" in str(exc)
                        or "vision shm slot lost before cache pin" in str(exc)
                    ):
                        raise
                    worker_ok = False
                    last_err = exc
                    continue
                finally:
                    pool._release_worker(slot, healthy=worker_ok)
        except BaseException:
            if not slot_pinned:
                ring.mark_streaming_aborted(al.slot_idx, al.generation)
                ring.release_aborted_write(al.slot_idx, al.generation)
            raise

    wave0_indices = uncached_indices[:wave0_n]
    tail_indices = uncached_indices[wave0_n:]
    wave0_set = set(wave0_indices)
    cached_n_embd = getattr(pool, "_verified_n_embd", None)
    pre_prepared_pbytes: dict[int, int] = {}

    # Race-free streaming protocol:
    #   * Warm path (`pool._verified_n_embd` already known): call `prepare_streaming_slot` on ALL
    #     Wave 1..K slots BEFORE submitting Wave 1..K futures so C++ `write_slot()` can NEVER race
    #     with Python descriptor preview writes, while Wave 1..K still launch immediately with 0 bubble!
    #   * Cold first-request path (`pool._verified_n_embd` unknown): run Wave 0 first to discover
    #     `n_embd`, then `prepare_streaming_slot` for Wave 1..K BEFORE submitting Wave 1..K futures.
    if isinstance(cached_n_embd, int) and cached_n_embd > 0:
        try:
            for u_idx in tail_indices:
                al = allocs[u_idx]
                pred_tok, pred_nx, pred_ny = items[u_idx]["pred"]
                pre_prepared_pbytes[u_idx] = ring.prepare_streaming_slot(
                    al.slot_idx,
                    al.generation,
                    pred_tok,
                    pred_nx,
                    pred_ny,
                    cached_n_embd,
                    image_key_hex=items[u_idx]["key"][:15],
                )
        except Exception:
            for prev_al in allocs.values():
                ring.release_aborted_write(prev_al.slot_idx, prev_al.generation)
            executor.shutdown(wait=False, cancel_futures=True)
            return None

    futures: dict[int, Future] = {}
    for u_idx in wave0_indices:
        futures[u_idx] = executor.submit(_encode_into_slot, u_idx, True)
    if pre_prepared_pbytes:
        for u_idx in tail_indices:
            fut = executor.submit(_encode_into_slot, u_idx, False)
            futures[u_idx] = fut
            handle.add_pending(fut, allocs[u_idx])

    # 4. Wait ONLY for Wave 0; verify exact `n_embd` and grid parity before exposing Wave 1..K slots!
    wave0_results: dict[int, dict[str, Any]] = {}
    verified_n_embd: int | None = None
    grid_matched = True
    try:
        for u_idx in wave0_indices:
            res = futures[u_idx].result()
            wave0_results[u_idx] = res
            meta = res["meta"]
            verified_n_embd = int(meta["n_embd"])
            pred_tok, pred_nx, pred_ny = items[u_idx]["pred"]
            if (int(meta["n_tokens"]), int(meta["nx"]), int(meta["ny"])) != (pred_tok, pred_nx, pred_ny):
                grid_matched = False
    except Exception:
        handle.finish_and_cleanup()
        for u_idx in tail_indices:
            if u_idx not in futures or futures[u_idx].cancelled():
                ring.release_aborted_write(allocs[u_idx].slot_idx, allocs[u_idx].generation)
        raise

    if verified_n_embd is not None and verified_n_embd > 0:
        if pre_prepared_pbytes and cached_n_embd != verified_n_embd:
            grid_matched = False
        pool._verified_n_embd = verified_n_embd

    if verified_n_embd is None or verified_n_embd <= 0 or not grid_matched:
        # Prediction differed from Wave 0 (e.g. custom min_tokens or EXIF orientation) -> wait for all cleanly!
        try:
            for u_idx in tail_indices:
                if u_idx not in futures:
                    futures[u_idx] = executor.submit(_encode_into_slot, u_idx, True)
            for u_idx in tail_indices:
                wave0_results[u_idx] = futures[u_idx].result()
        finally:
            executor.shutdown(wait=False)
        out_sync: list[tuple[Any, int]] = []
        for it in items:
            if it["cached"] is not None:
                out_sync.append(it["cached"])
            else:
                src_i = it["dup_of"] if it["dup_of"] is not None else it["idx"]
                r = wave0_results[src_i]
                out_sync.append((r["ref"], int(r["n_tokens"])))
        return out_sync

    # 5. Arm strict streaming check (atomic w/ already-finished warm tail snapshot), prepare cold tail, and return!
    stream_refs: dict[int, tuple[_vshm.ShmSlotRef, int]] = {}
    for u_idx in wave0_indices:
        r = wave0_results[u_idx]
        ref = r["ref"]
        ref.stream_handle = handle
        stream_refs[u_idx] = (ref, int(r["n_tokens"]))

    with mode_lock:
        strict_streaming.set()
        pre_finished_tail = set(finished_tail_grids.keys())

    try:
        cold_pbytes: dict[int, int] = {}
        for u_idx in tail_indices:
            if u_idx in pre_finished_tail:
                continue
            al = allocs[u_idx]
            pred_tok, pred_nx, pred_ny = items[u_idx]["pred"]
            if u_idx in pre_prepared_pbytes:
                cold_pbytes[u_idx] = pre_prepared_pbytes[u_idx]
            else:
                cold_pbytes[u_idx] = ring.prepare_streaming_slot(
                    al.slot_idx,
                    al.generation,
                    pred_tok,
                    pred_nx,
                    pred_ny,
                    verified_n_embd,
                    image_key_hex=items[u_idx]["key"][:15],
                )
        for u_idx in tail_indices:
            if u_idx in pre_finished_tail:
                r_tail = futures[u_idx].result()
                t_ref = r_tail["ref"]
                t_ref.stream_handle = handle
                stream_refs[u_idx] = (t_ref, int(r_tail["n_tokens"]))
                continue
            al = allocs[u_idx]
            pred_tok = items[u_idx]["pred"][0]
            if u_idx not in futures:
                fut = executor.submit(_encode_into_slot, u_idx, False)
                futures[u_idx] = fut
                handle.add_pending(fut, al)
            sref = _vshm.ShmSlotRef(
                ring,
                al.slot_idx,
                al.generation,
                items[u_idx]["key"],
                cold_pbytes[u_idx],
                pred_tok,
                streaming_pending=True,
                stream_handle=handle,
            )
            stream_refs[u_idx] = (sref, pred_tok)
    except Exception:
        handle.finish_and_cleanup()
        for u_idx in tail_indices:
            if u_idx not in futures or futures[u_idx].cancelled():
                ring.release_aborted_write(allocs[u_idx].slot_idx, allocs[u_idx].generation)
        raise

    result: list[tuple[Any, int]] = []
    for it in items:
        if it["cached"] is not None:
            result.append(it["cached"])
        else:
            src_i = it["dup_of"] if it["dup_of"] is not None else it["idx"]
            result.append(stream_refs[src_i])
    return result


def _refresh_env_settings(cfg: dict[str, Any] | None = None) -> None:
    pass


def install(server_ns: dict[str, Any]) -> None:
    server_ns["vision_stream_prefill_enabled"] = vision_stream_prefill_enabled
    server_ns["vision_stream_min_workers"] = vision_stream_min_workers
