"""Unit tests for protected-GPU exclusion (excluded GPU guard), incremental VisionPool streaming,
streaming ViT-to-LLM overlap over VisionShmRing, grid prediction parity, and WSL2 /dev/dxg guards."""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    import pytest
except ImportError:  # the minimal serving runtime check runs unittest with the runtime requirements only
    raise unittest.SkipTest("needs pytest (fixtures and raises)")

_TERMINAL_DIR = Path(__file__).resolve().parents[1]
if str(_TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_DIR))

from serve import vision as vision_mod  # noqa: E402
from serve.agx import vision_lazy  # noqa: E402
from serve.agx import vision_shm_ipc as vshm  # noqa: E402
from serve.agx import vision_stream_prefill as vsp  # noqa: E402


def _make_fake_png(width: int, height: int, tag: bytes = b"") -> bytes:
    """Minimal valid PNG header with exact IHDR dimensions for header-only grid prediction."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + b"\x00\x00\x00\x00" + tag


class _FakeShmWorker:
    """Mock GPU worker that writes real VisionShmRing SVE1 slots and supports per-image barrier gating."""

    def __init__(
        self,
        cfg: dict,
        *,
        log=None,
        env=None,
        lazy=False,
        work_dir: Path | None = None,
        ring_ref: list[vshm.VisionShmRing | None] | None = None,
        gate_fn=None,
        n_embd: int = 16,
        override_grid: tuple[int, int, int] | None = None,
        fail_tags: set[bytes] | None = None,
    ):
        self.cfg = cfg
        self.env = dict(env or {})
        self.dir = Path(work_dir) if work_dir is not None else Path(".")
        self.max_tokens = int(cfg.get("max_tokens") or 16384)
        self.elastic = False
        self.cpu_only = False
        self.on_cpu = False
        self.stopped = False
        self._ring_ref = ring_ref
        self._gate_fn = gate_fn
        self._n_embd = n_embd
        self._override_grid = override_grid
        self._fail_tags = fail_tags or set()
        self.encodes: list[str] = []

    def alive(self) -> bool:
        return not self.stopped

    def normalize(self, data: bytes) -> bytes:
        return data

    def close(self) -> None:
        self.stopped = True

    def shutdown(self) -> None:
        self.stopped = True

    def restart(self) -> None:
        self.stopped = False

    def encode_bytes_to(self, data: bytes, img_name: str, out_name: str) -> int:
        self.encodes.append(out_name)
        if self._gate_fn is not None:
            self._gate_fn(data, out_name)
        for bad in self._fail_tags:
            if bad in data:
                raise ValueError("the image could not be read: synthetic bad frame")
        grid = self._override_grid or vsp.predict_image_grid(data, zero_downscale=True)
        assert grid is not None
        n_tok, nx, ny = grid
        if out_name.startswith("shm://"):
            assert self._ring_ref is not None and self._ring_ref[0] is not None
            ring = self._ring_ref[0]
            _spec, slot_idx, gen = vshm.parse_shm_uri(out_name)[0]
            payload = struct.pack(f"<{n_tok * self._n_embd}f", *[float((i % 13) + 1) for i in range(n_tok * self._n_embd)])
            ring.write_slot(slot_idx, gen, payload, n_tok, nx, ny, self._n_embd)
        else:
            (self.dir / out_name).write_bytes(b"SVE1" + struct.pack("<IIII", n_tok, nx, ny, self._n_embd))
        return n_tok


# =================================================================================================
# 1. Protected GPU Exclusion (excluded GPU `0000:02:00.0` NEVER touched!)
# =================================================================================================

def test_protected_gpu_exclusion_explicit_auto_and_single() -> None:
    def _mock_smi(cmd, **_kwargs) -> str:
        q = " ".join(cmd)
        if "pci.bus_id,memory.free" in q:
            # GPU 1 (0000:02:00.0) intentionally has the HIGHEST free VRAM — MUST still be excluded!
            return (
                "0, 00000000:01:00.0, 2100\n"
                "1, 00000000:02:00.0, 9999\n"
                "2, 00000000:03:00.0, 3200\n"
                "3, 00000000:04:00.0, 2800\n"
            )
        if "pci.bus_id" in q:
            return (
                "0, 00000000:01:00.0\n"
                "1, 00000000:02:00.0\n"
                "2, 00000000:03:00.0\n"
                "3, 00000000:04:00.0\n"
            )
        return (
            "0, GPU-000, 2100\n"
            "1, GPU-111, 9999\n"
            "2, GPU-222, 3200\n"
            "3, GPU-333, 2800\n"
        )

    # Explicit dev list filtered by dev index & PCI bus ID.
    assert vision_mod.parse_vision_gpu_devs("0,1,2,3", exclude_devs_raw="1") == [0, 2, 3]
    assert vision_mod.parse_vision_gpu_devs(
        "0,1,2,3", exclude_pci_raw="0000:02:00.0", smi_runner=_mock_smi
    ) == [0, 2, 3]

    # auto:3 MUST pick [2, 3, 0] and NEVER GPU 1 even though GPU 1 has 9,999 MiB free!
    picked = vision_mod.parse_vision_gpu_devs(
        "auto:3", exclude_pci_raw="0000:02:00.0", smi_runner=_mock_smi
    )
    assert picked == [2, 3, 0]
    assert 1 not in picked

    # Single-GPU auto (`pick_max_free_vram_gpu`) MUST ALSO exclude 0000:02:00.0!
    with mock.patch.object(vision_lazy, "_subprocess_mod", return_value=SimpleNamespace(check_output=_mock_smi)):
        best = vision_lazy.pick_max_free_vram_gpu(exclude_pci_raw="0000:02:00.0")
        assert best == 2
        best_by_dev = vision_lazy.pick_max_free_vram_gpu(exclude_devs_raw="1,2")
        assert best_by_dev == 3


# =================================================================================================
# 2. Exact C++-Parity Smart-Resize & Zero-Downscale Grid Prediction
# =================================================================================================

def test_predict_smart_resize_and_png_grid_parity() -> None:
    # Zero-downscale: 1080p -> 1920x1088 (60x34=2040), 1440p -> 2560x1440 (80x45=3600), 4K -> 3840x2176 (120x68=8160).
    assert vsp.predict_smart_resize_grid(1920, 1080, zero_downscale=True) == (2040, 60, 34)
    assert vsp.predict_smart_resize_grid(2560, 1440, zero_downscale=True) == (3600, 80, 45)
    assert vsp.predict_smart_resize_grid(3840, 2160, zero_downscale=True) == (8160, 120, 68)
    assert vsp.predict_smart_resize_grid(1337, 777, zero_downscale=True) == (42 * 25, 42, 25)

    # Smart-resize with max_tokens cap (1024 tokens): 2560x1440 downscales cleanly.
    nt, nx, ny = vsp.predict_smart_resize_grid(2560, 1440, zero_downscale=False, max_tokens=1024)
    assert nt == nx * ny and nt <= 1024 and nx > 0 and ny > 0

    # Header-only PNG probe.
    png = _make_fake_png(128, 96, b"hdr-test")
    assert vsp.predict_image_grid(png, zero_downscale=True) == (12, 4, 3)
    assert vsp.predict_image_grid(b"not-an-image", zero_downscale=True) is None


# =================================================================================================
# 3. VisionPool.encode_stream() & encode_stream_waves() Incremental Prompt-Order Streaming
# =================================================================================================

def test_vision_pool_encode_stream_yields_wave0_before_wave1_finishes(tmp_path: Path) -> None:
    wave1_gate = threading.Event()
    ring_holder: list[vshm.VisionShmRing | None] = [None]

    def _gate(data: bytes, _out: str) -> None:
        if b"slow-wave1" in data:
            assert wave1_gate.wait(timeout=5.0)

    def _factory(cfg, log=None, env=None, lazy=False, work_dir=None):
        return _FakeShmWorker(cfg, log=log, env=env, lazy=lazy, work_dir=work_dir, ring_ref=ring_holder, gate_fn=_gate)

    pool = vision_mod.VisionPool(
        {"gpu": True, "max_tokens": 8192},
        [0, 2, 3],
        worker_factory=_factory,
        base_env={"STRATA_VISION_ZERO_DOWNSCALE": "1"},
        work_dir=tmp_path / "vis_stream",
        settle_s=0.0,
    )
    try:
        imgs = [
            _make_fake_png(64, 64, b"fast-w0-0"),
            _make_fake_png(64, 64, b"fast-w0-1"),
            _make_fake_png(64, 64, b"fast-w0-2"),
            _make_fake_png(64, 64, b"slow-wave1-3"),
            _make_fake_png(64, 64, b"slow-wave1-4"),
        ]
        gen = pool.encode_stream_waves(imgs, wave_size=3)
        w0 = next(gen)
        # Wave 0 MUST yield BEFORE wave1_gate is released!
        assert [idx for idx, _ref, _nt in w0] == [0, 1, 2]
        assert all(nt == 4 for _idx, _ref, nt in w0)
        wave1_gate.set()
        w1 = next(gen)
        assert [idx for idx, _ref, _nt in w1] == [3, 4]
        with pytest.raises(StopIteration):
            next(gen)
    finally:
        wave1_gate.set()
        pool.shutdown()


# =================================================================================================
# 4. Streaming Overlap (Cold & Warm Paths + ShmBatchDescriptor Lifecycle + Fail-Closed)
# =================================================================================================

def test_stream_prefill_overlap_cold_and_warm_paths(tmp_path: Path) -> None:
    wave1_gate = threading.Event()
    ring_holder: list[vshm.VisionShmRing | None] = [None]

    def _gate(data: bytes, _out: str) -> None:
        if b"tail-" in data:
            assert wave1_gate.wait(timeout=5.0)

    def _factory(cfg, log=None, env=None, lazy=False, work_dir=None):
        return _FakeShmWorker(cfg, log=log, env=env, lazy=lazy, work_dir=work_dir, ring_ref=ring_holder, gate_fn=_gate)

    base_env = {
        "STRATA_VISION_SHM_IPC": "1",
        "STRATA_VISION_STREAM_PREFILL": "1",
        "STRATA_VISION_ZERO_DOWNSCALE": "1",
        "STRATA_VISION_SHM_SLOTS": "16",
        "STRATA_VISION_SHM_SLOT_MIB": "1",
    }
    pool = vision_mod.VisionPool(
        {"gpu": True, "max_tokens": 8192},
        [0, 2, 3],
        worker_factory=_factory,
        base_env=base_env,
        work_dir=tmp_path / "vis_stream_prefill",
        settle_s=0.0,
    )
    ring_holder[0] = pool._shm_ring
    assert pool._shm_ring is not None

    try:
        # Cold request (5 unique images, 3 workers -> Wave 0 = 3 images, Wave 1 = 2 streaming images).
        cold_imgs = [
            _make_fake_png(64, 64, b"w0-a"),
            _make_fake_png(96, 64, b"w0-b"),
            _make_fake_png(64, 96, b"w0-c"),
            _make_fake_png(128, 64, b"tail-d"),
            _make_fake_png(64, 128, b"tail-e"),
        ]
        res = pool.encode_all(cold_imgs)
        assert len(res) == 5
        assert [nt for _ref, nt in res] == [4, 6, 6, 8, 8]

        # Wave 0 slots are ALREADY SLOT_READY; Wave 1 slots are SLOT_WRITING | OWNER_STREAMING!
        for i in range(3):
            ref = res[i][0]
            assert isinstance(ref, vshm.ShmSlotRef)
            assert pool._shm_ring.slot_state(ref.slot_idx)["state"] == vshm.SLOT_READY
        for i in (3, 4):
            ref = res[i][0]
            assert isinstance(ref, vshm.ShmSlotRef)
            assert ref.streaming_pending is True
            st = pool._shm_ring.slot_state(ref.slot_idx)
            assert st["state"] == vshm.SLOT_WRITING
            assert (st["owner_flags"] & vshm.OWNER_STREAMING) != 0
            assert (st["owner_flags"] & vshm.OWNER_STREAM_ABORTED) == 0

        # Bind into ShmBatchDescriptor (exact server.py path) while Wave 1 is STILL encoding!
        desc = vshm.ShmBatchDescriptor(tmp_path, 4096, lambda d, n: d / "fallback.svb", lambda dst, parts: None)
        desc.bind_slots([ref for ref, _nt in res])
        assert str(desc).startswith("shm://") and desc.stat().st_size > 0

        # Release Wave 1 gate -> background GPU workers publish READY with valid CRC32!
        wave1_gate.set()
        res[3][0].stream_handle.wait_all(timeout=5.0)
        for i in (3, 4):
            ref = res[i][0]
            meta = pool._shm_ring.verify_slot_ready(ref.slot_idx, ref.generation, verify_payload_crc=True)
            assert meta["n_tokens"] == 8 and meta["n_embd"] == 16

        desc.unlink()
        # All request leases released cleanly!
        for ref, _nt in res:
            assert pool._shm_ring.slot_state(ref.slot_idx)["owner_leases"] == 0

        # Warm request (`pool._verified_n_embd == 16` cached -> pre-prepared race-free streaming!).
        assert getattr(pool, "_verified_n_embd", None) == 16
        wave1_gate.clear()
        warm_imgs = [
            _make_fake_png(64, 64, b"warm-0"),
            _make_fake_png(64, 64, b"warm-1"),
            _make_fake_png(64, 64, b"warm-2"),
            _make_fake_png(64, 64, b"tail-warm-3"),
        ]
        res2 = pool.encode_all(warm_imgs)
        assert len(res2) == 4
        st3 = pool._shm_ring.slot_state(res2[3][0].slot_idx)
        assert st3["state"] == vshm.SLOT_WRITING and (st3["owner_flags"] & vshm.OWNER_STREAMING) != 0
        wave1_gate.set()
        res2[3][0].stream_handle.wait_all(timeout=5.0)
        meta3 = pool._shm_ring.verify_slot_ready(res2[3][0].slot_idx, res2[3][0].generation, verify_payload_crc=True)
        assert meta3["n_tokens"] == 4
    finally:
        wave1_gate.set()
        pool.shutdown()


def test_stream_prefill_fail_closed_on_error_and_mismatch(tmp_path: Path) -> None:
    ring_holder: list[vshm.VisionShmRing | None] = [None]

    # 1. Producer error on Wave 1 sets OWNER_STREAM_ABORTED cleanly.
    def _factory_err(cfg, log=None, env=None, lazy=False, work_dir=None):
        return _FakeShmWorker(
            cfg, log=log, env=env, lazy=lazy, work_dir=work_dir, ring_ref=ring_holder, fail_tags={b"poison-w1"}
        )

    base_env = {
        "STRATA_VISION_SHM_IPC": "1",
        "STRATA_VISION_STREAM_PREFILL": "1",
        "STRATA_VISION_ZERO_DOWNSCALE": "1",
        "STRATA_VISION_SHM_SLOTS": "16",
        "STRATA_VISION_SHM_SLOT_MIB": "1",
    }
    pool = vision_mod.VisionPool(
        {"gpu": True, "max_tokens": 8192},
        [0, 1],
        worker_factory=_factory_err,
        base_env=base_env,
        work_dir=tmp_path / "vis_err",
        settle_s=0.0,
    )
    ring_holder[0] = pool._shm_ring
    try:
        imgs = [
            _make_fake_png(64, 64, b"ok-0"),
            _make_fake_png(64, 64, b"ok-1"),
            _make_fake_png(64, 64, b"poison-w1"),
        ]
        res = pool.encode_all(imgs)
        # Bind request lease on slot 2 so aborted write cannot silently recycle slot before consumer sees ABORTED.
        ref2 = res[2][0]
        assert pool._shm_ring.acquire_request_lease(ref2.slot_idx, ref2.generation, allow_streaming=True)
        ref2.stream_handle.wait_all(timeout=5.0)
        st = pool._shm_ring.slot_state(ref2.slot_idx)
        assert (st["owner_flags"] & vshm.OWNER_STREAM_ABORTED) != 0 or st["state"] == vshm.SLOT_FREE
        pool._shm_ring.release_request_lease(ref2.slot_idx, ref2.generation)
    finally:
        pool.shutdown()

    # 2. Wave 0 grid mismatch falls back cleanly to synchronous full encode with actual token count!
    ring_holder2: list[vshm.VisionShmRing | None] = [None]

    def _factory_mismatch(cfg, log=None, env=None, lazy=False, work_dir=None):
        return _FakeShmWorker(
            cfg,
            log=log,
            env=env,
            lazy=lazy,
            work_dir=work_dir,
            ring_ref=ring_holder2,
            override_grid=(9, 3, 3),  # differs from predicted (4, 2, 2)!
        )

    pool2 = vision_mod.VisionPool(
        {"gpu": True, "max_tokens": 8192},
        [0, 1],
        worker_factory=_factory_mismatch,
        base_env=base_env,
        work_dir=tmp_path / "vis_mismatch",
        settle_s=0.0,
    )
    ring_holder2[0] = pool2._shm_ring
    try:
        imgs2 = [
            _make_fake_png(64, 64, b"mm-0"),
            _make_fake_png(64, 64, b"mm-1"),
            _make_fake_png(64, 64, b"mm-2"),
        ]
        res2 = pool2.encode_all(imgs2)
        assert [nt for _r, nt in res2] == [9, 9, 9]
        for ref, _nt in res2:
            assert pool2._shm_ring.slot_state(ref.slot_idx)["state"] == vshm.SLOT_READY

        # 3. Warm-path EXIF / grid mismatch (`pool2._verified_n_embd` already cached!):
        #    Tail futures launched concurrently MUST NOT crash with ValueError("streaming grid mismatch")
        #    when Wave 0 falls back synchronously!
        assert getattr(pool2, "_verified_n_embd", None) == 16
        imgs3 = [
            _make_fake_png(64, 64, b"warm-exif-0"),
            _make_fake_png(64, 64, b"warm-exif-1"),
            _make_fake_png(64, 64, b"warm-exif-2"),
            _make_fake_png(64, 64, b"warm-exif-3"),
        ]
        res3 = pool2.encode_all(imgs3)
        assert [nt for _r, nt in res3] == [9, 9, 9, 9]
        for ref, _nt in res3:
            assert pool2._shm_ring.slot_state(ref.slot_idx)["state"] == vshm.SLOT_READY
    finally:
        pool2.shutdown()


# =================================================================================================
# 5. Opt-in 1-Worker Streaming (`STRATA_VISION_STREAM_MIN_WORKERS=1`) + Strict FIFO Order
# =================================================================================================

def test_stream_prefill_one_worker_min_workers_opt_in_and_fifo_order(tmp_path: Path) -> None:
    # Default min_workers is strictly 2 (byte-identical when unset / 0 / invalid).
    assert vsp.vision_stream_min_workers(env={}) == 2
    assert vsp.vision_stream_min_workers(env={"STRATA_VISION_STREAM_MIN_WORKERS": ""}) == 2
    assert vsp.vision_stream_min_workers(env={"STRATA_VISION_STREAM_MIN_WORKERS": "0"}) == 2
    assert vsp.vision_stream_min_workers(env={"STRATA_VISION_STREAM_MIN_WORKERS": "-3"}) == 2
    assert vsp.vision_stream_min_workers(env={"STRATA_VISION_STREAM_MIN_WORKERS": "invalid"}) == 2
    assert vsp.vision_stream_min_workers(env={"STRATA_VISION_STREAM_MIN_WORKERS": "1"}) == 1
    assert vsp.vision_stream_min_workers(env={"STRATA_VISION_STREAM_MIN_WORKERS": "3"}) == 3

    # 1. With 1 worker and STRATA_VISION_STREAM_MIN_WORKERS unset -> try_encode_all_streaming declines (returns None).
    ring_off: list[vshm.VisionShmRing | None] = [None]

    def _factory_off(cfg, log=None, env=None, lazy=False, work_dir=None):
        return _FakeShmWorker(cfg, log=log, env=env, lazy=lazy, work_dir=work_dir, ring_ref=ring_off)

    pool_off = vision_mod.VisionPool(
        {"gpu": True, "max_tokens": 8192},
        [1],
        worker_factory=_factory_off,
        base_env={
            "STRATA_VISION_SHM_IPC": "1",
            "STRATA_VISION_STREAM_PREFILL": "1",
            "STRATA_VISION_ZERO_DOWNSCALE": "1",
            "STRATA_VISION_SHM_SLOTS": "16",
            "STRATA_VISION_SHM_SLOT_MIB": "1",
        },
        work_dir=tmp_path / "vis_1w_off",
        settle_s=0.0,
    )
    ring_off[0] = pool_off._shm_ring
    try:
        imgs = [_make_fake_png(64, 64, f"off-{i}".encode()) for i in range(4)]
        assert vsp.try_encode_all_streaming(pool_off, imgs) is None
    finally:
        pool_off.shutdown()

    # 2. With 1 worker and STRATA_VISION_STREAM_MIN_WORKERS=1 -> streams Wave 0 (1 image) immediately,
    #    then encodes tail images 1..3 in strict FIFO prompt order!
    tail_gate = threading.Event()
    encode_order: list[bytes] = []
    ring_on: list[vshm.VisionShmRing | None] = [None]

    def _gate_1w(data: bytes, _out: str) -> None:
        if b"fifo-tail-" in data:
            assert tail_gate.wait(timeout=5.0)
        for tag in (b"fifo-w0-0", b"fifo-tail-1", b"fifo-tail-2", b"fifo-tail-3",
                    b"warm1w-0", b"fifo-tail-w1", b"fifo-tail-w2"):
            if tag in data:
                encode_order.append(tag)
                break

    def _factory_on(cfg, log=None, env=None, lazy=False, work_dir=None):
        return _FakeShmWorker(cfg, log=log, env=env, lazy=lazy, work_dir=work_dir, ring_ref=ring_on, gate_fn=_gate_1w)

    pool_on = vision_mod.VisionPool(
        {"gpu": True, "max_tokens": 8192},
        [1],
        worker_factory=_factory_on,
        base_env={
            "STRATA_VISION_SHM_IPC": "1",
            "STRATA_VISION_STREAM_PREFILL": "1",
            "STRATA_VISION_STREAM_MIN_WORKERS": "1",
            "STRATA_VISION_ZERO_DOWNSCALE": "1",
            "STRATA_VISION_SHM_SLOTS": "16",
            "STRATA_VISION_SHM_SLOT_MIB": "1",
        },
        work_dir=tmp_path / "vis_1w_on",
        settle_s=0.0,
    )
    ring_on[0] = pool_on._shm_ring
    assert pool_on._shm_ring is not None
    try:
        cold_imgs = [
            _make_fake_png(64, 64, b"fifo-w0-0"),
            _make_fake_png(96, 64, b"fifo-tail-1"),
            _make_fake_png(64, 96, b"fifo-tail-2"),
            _make_fake_png(128, 64, b"fifo-tail-3"),
        ]
        res = pool_on.encode_all(cold_imgs)
        assert len(res) == 4
        assert [nt for _r, nt in res] == [4, 6, 6, 8]
        # Wave 0 (index 0) is already READY while tail indices 1..3 are STREAMING!
        assert pool_on._shm_ring.slot_state(res[0][0].slot_idx)["state"] == vshm.SLOT_READY
        for i in (1, 2, 3):
            ref = res[i][0]
            assert isinstance(ref, vshm.ShmSlotRef) and ref.streaming_pending is True
            st = pool_on._shm_ring.slot_state(ref.slot_idx)
            assert st["state"] == vshm.SLOT_WRITING
            assert (st["owner_flags"] & vshm.OWNER_STREAMING) != 0

        tail_gate.set()
        res[1][0].stream_handle.wait_all(timeout=5.0)
        assert encode_order == [b"fifo-w0-0", b"fifo-tail-1", b"fifo-tail-2", b"fifo-tail-3"]
        for i, expected_tok in enumerate((4, 6, 6, 8)):
            ref = res[i][0]
            meta = pool_on._shm_ring.verify_slot_ready(ref.slot_idx, ref.generation, verify_payload_crc=True)
            assert meta["n_tokens"] == expected_tok

        # Warm path (cached _verified_n_embd == 16): strict FIFO 1-worker streaming works too!
        encode_order.clear()
        tail_gate.clear()
        warm_imgs = [
            _make_fake_png(64, 64, b"warm1w-0"),
            _make_fake_png(64, 64, b"fifo-tail-w1"),
            _make_fake_png(64, 64, b"fifo-tail-w2"),
        ]
        res2 = pool_on.encode_all(warm_imgs)
        assert len(res2) == 3
        assert pool_on._shm_ring.slot_state(res2[0][0].slot_idx)["state"] == vshm.SLOT_READY
        for i in (1, 2):
            st = pool_on._shm_ring.slot_state(res2[i][0].slot_idx)
            assert st["state"] == vshm.SLOT_WRITING and (st["owner_flags"] & vshm.OWNER_STREAMING) != 0
        tail_gate.set()
        res2[1][0].stream_handle.wait_all(timeout=5.0)
        assert encode_order == [b"warm1w-0", b"fifo-tail-w1", b"fifo-tail-w2"]
    finally:
        tail_gate.set()
        pool_on.shutdown()


# =================================================================================================
# 6. WSL2 `/dev/dxg` Guard: `STRATA_VISION_CUDA_IPC` NEVER propagated under WSL2!
# =================================================================================================

def test_wsl2_dxg_guard_blocks_cuda_ipc_propagation() -> None:
    with mock.patch.dict(os.environ, {}, clear=True):
        with mock.patch.object(vshm, "is_wsl2_dxg_present", return_value=True):
            cfg = {
                "vision": {"gpu": True},
                "env": {"STRATA_VISION_SHM_IPC": "1", "STRATA_VISION_CUDA_IPC": "1"},
            }
            out = vision_lazy.apply_vision_max_tokens_cfg(cfg)
            assert out["vision"]["env"]["STRATA_VISION_SHM_IPC"] == "1"
            assert "STRATA_VISION_CUDA_IPC" not in out["vision"]["env"]
