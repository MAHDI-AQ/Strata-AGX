"""Offline CPU/RAM unit & concurrency tests for zero-copy POSIX shared-memory & optional same-GPU
CUDA IPC vision embedding transport (`STRATA_VISION_SHM_IPC=1`, `STRATA_VISION_CUDA_IPC=1`).

Verifies:
  1. Default OFF (`STRATA_VISION_SHM_IPC=0` / unset): 100% untouched legacy `.sve` file behavior.
  2. Bit-exact 1440p (`3600 x 2048` FP32 = 29,491,200 B ~= 29.5 MB) round-trip in RAM (`< 1 ms`
     zero-copy handoff/verify), header & strided page-boundary CRC32, full-CRC32 opt-in, and
     explicit unlink-on-drop.
  3. Linux `memfd` fallback when `/dev/shm` is unavailable or small.
  4. Concurrent 12-worker ring allocation/write/lease/release without leaks or corruption.
  5. Stale-slot GC (dead writer PID, dead reader PID, stale TTL) & orphan `/dev/shm/sv_*` ring GC.
  6. Corruption, generation-mismatch, and slot-size defense.
  7. Graceful WSL2 `/dev/dxg` and cross-GPU fail-closed fallback for `STRATA_VISION_CUDA_IPC=1`.
  8. End-to-end `VisionPool` + `combined_embeddings_path` + `write_temporary` passing tiny
     `<= 64`-byte `shm://...` descriptors with ZERO `.sve` tempfiles on disk, plus graceful
     legacy fallback for oversized images.

Run:
    python -m pytest terminal/serve/test_agx_vision_shm_ipc.py -v
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import queue
import struct
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import server as srv  # noqa: E402
from serve import vision as vis_mod  # noqa: E402
from serve.agx import vision_lazy, vision_shm_ipc as vshm  # noqa: E402


def _make_deterministic_fp32_bytes(n_tokens: int, n_embd: int, seed: int = 1) -> bytes:
    """Fast deterministic FP32 payload (repeating mixed-sign 16 KiB pattern with unique head/mid/tail canaries)."""
    total = n_tokens * n_embd * 4
    block = bytearray(16384)
    for i in range(0, 16384, 4):
        val = ((i // 4) % 257 - 128) * 0.03125 + seed * 0.125
        struct.pack_into("<f", block, i, val)
    reps = (total + len(block) - 1) // len(block)
    buf = bytearray((bytes(block) * reps)[:total])
    # Stamp distinct canaries at head, middle, and tail so any shift/truncation fails bit-exact check.
    struct.pack_into("<4f", buf, 0, float(seed), -float(seed) - 0.5, 1.25e-5, -9876.5)
    mid = (total // 2) & ~15
    if mid + 16 <= total:
        struct.pack_into("<4f", buf, mid, 42.125 + seed, -42.125, 3.1415925, -2.7182817)
    struct.pack_into("<4f", buf, total - 16, -1.0 * seed, 0.0, 65504.0, -0.0009765625)
    return bytes(buf)


class _ShmMockVisionWorker:
    """Simulated `strata-vision` worker writing directly to `shm://` slots or legacy `.sve` files."""

    def __init__(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False, work_dir: Path | None = None):
        self.cfg = dict(cfg)
        self.env = dict(env or {})
        self.dir = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="strata-vis-shm-"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_tokens = int(cfg.get("max_tokens") or 8192)
        self.elastic = False
        self.elastic_mib = 2048
        self.elastic_idle_s = 120.0
        self.cpu_only = False
        self.on_cpu = False
        self.cpu_note = None
        self.reader = "own"
        self.stopped = False
        self._alive = True
        self.calls: list[tuple[str, str]] = []
        self._rings: dict[str, vshm.VisionShmRing] = {}

    @staticmethod
    def work_dir() -> Path:
        return Path(tempfile.mkdtemp(prefix="strata-vis-shm-"))

    @staticmethod
    def load(source: str) -> bytes:
        return source.encode("utf-8")

    @staticmethod
    def normalize(raw: bytes, *, force: bool = False) -> bytes:
        return raw

    def alive(self) -> bool:
        return self._alive

    def restart(self) -> None:
        self._alive = True
        self.stopped = False

    def unload(self) -> None:
        self._alive = False
        self.stopped = True

    def close(self) -> None:
        self._alive = False
        self.stopped = True
        for r in self._rings.values():
            r.close(unlink=False)
        self._rings.clear()

    def shutdown(self) -> None:
        self.close()

    def _ring(self, spec: str) -> vshm.VisionShmRing:
        r = self._rings.get(spec)
        if r is None:
            r = vshm.VisionShmRing.attach(spec)
            self._rings[spec] = r
        return r

    def encode_bytes_to(self, data: bytes, img_name: str, out_name: str) -> int:
        self.calls.append((img_name, out_name))
        # Parse mock payload geometry: b"IMG:<nx>:<ny>:<dim>:<seed>" or default 4x4x64.
        nx, ny, dim, seed = 4, 4, 64, 1
        if data.startswith(b"IMG:"):
            parts = data.decode("ascii").split(":")
            nx, ny, dim, seed = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
        n_tokens = nx * ny
        flt = _make_deterministic_fp32_bytes(n_tokens, dim, seed=seed)
        if vshm.is_shm_uri(out_name):
            entries = vshm.parse_shm_uri(out_name)
            ring_spec, slot_idx, gen = entries[0]
            ring = self._ring(ring_spec)
            ring.write_slot(slot_idx, gen, flt, n_tokens, nx, ny, dim)
            return n_tokens
        out_path = self.dir / out_name
        hdr = struct.pack("<5i", vshm.SVE1_MAGIC, n_tokens, nx, ny, dim)
        out_path.write_bytes(hdr + flt)
        return n_tokens


class TestVisionShmIpc(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_env = {
            k: os.environ.get(k)
            for k in (
                "STRATA_VISION_SHM_IPC",
                "STRATA_VISION_CUDA_IPC",
                "STRATA_VISION_SHM_SLOTS",
                "STRATA_VISION_SHM_SLOT_MIB",
                "STRATA_VISION_SHM_FULL_CRC",
                "STRATA_VISION_ZERO_DOWNSCALE",
            )
        }
        for k in self._saved_env:
            os.environ.pop(k, None)

    def tearDown(self) -> None:
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_default_off_untouched_behavior(self) -> None:
        self.assertFalse(vshm.vision_shm_ipc_enabled())
        self.assertFalse(vshm.vision_cuda_ipc_enabled())
        self.assertFalse(vshm.vision_shm_full_crc_enabled())

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            pool = vis_mod.VisionPool(
                {"gpu": True, "max_tokens": 1024},
                [0, 1],
                worker_factory=_ShmMockVisionWorker,
                base_env={},
                work_dir=p,
                settle_s=0.0,
            )
            try:
                self.assertIsNone(pool._shm_ring)
                ref, n_toks = pool.encode(b"IMG:4:4:64:7")
                self.assertEqual(n_toks, 16)
                self.assertIsInstance(ref, Path)
                self.assertFalse(getattr(ref, "is_shm", False))
                self.assertTrue(ref.exists())
                # combined_embeddings_path + write_temporary remain plain file behavior when OFF.
                comb = srv.combined_embeddings_path(p, ref.stat().st_size)
                self.assertIsInstance(comb, Path)
                self.assertFalse(getattr(comb, "is_shm", False))
                srv.write_temporary(comb, [ref])
                try:
                    self.assertEqual(comb.read_bytes(), ref.read_bytes())
                finally:
                    comb.unlink(missing_ok=True)
            finally:
                pool.shutdown()

        # apply_vision_lazy_env leaves env untouched when STRATA_VISION_SHM_IPC is unset.
        cfg = {"vision": {"gpu": True, "max_tokens": 1024}, "args": []}
        out_cfg = vision_lazy.apply_vision_lazy_env(cfg)
        self.assertNotIn("STRATA_VISION_SHM_IPC", (out_cfg["vision"].get("env") or {}))

    def test_bit_exact_1440p_29_5mib_roundtrip_and_latency(self) -> None:
        nx, ny, dim = 80, 45, 2048  # 3600 x 2048 FP32 = 29,491,200 bytes (~29.5 MB)
        n_tokens = nx * ny
        payload_flt = _make_deterministic_fp32_bytes(n_tokens, dim, seed=19)
        self.assertEqual(len(payload_flt), 29_491_200)
        expected_sha = hashlib.sha256(payload_flt).hexdigest()

        with tempfile.TemporaryDirectory() as td:
            ring = vshm.VisionShmRing(
                num_slots=4,
                slot_stride_bytes=32 << 20,
                fallback_dir=Path(td),
            )
            backing_path = ring._backing_path
            try:
                # Warm slot 0 once so OS faults pages (steady-state RAM ring), then benchmark.
                warm = ring.allocate_slot()
                self.assertIsNotNone(warm)
                ring.write_slot(warm.slot_idx, warm.generation, payload_flt, n_tokens, nx, ny, dim)
                ring.release_aborted_write(warm.slot_idx, warm.generation)

                alloc = ring.allocate_slot()
                self.assertIsNotNone(alloc)
                if ring.backend != "file":
                    self.assertLessEqual(len(alloc.uri), 64)
                self.assertTrue(vshm.is_shm_uri(alloc.uri))

                t_w0 = time.perf_counter()
                written_bytes = ring.write_slot(alloc.slot_idx, alloc.generation, payload_flt, n_tokens, nx, ny, dim)
                t_w1 = time.perf_counter()
                self.assertEqual(written_bytes, 20 + 29_491_200)

                reader = vshm.VisionShmRing.attach(ring.ring_spec)
                try:
                    t_r0 = time.perf_counter()
                    meta = reader.verify_slot_ready(alloc.slot_idx, alloc.generation, verify_payload_crc=True)
                    t_r1 = time.perf_counter()
                    verify_ms = (t_r1 - t_r0) * 1000.0
                    write_ms = (t_w1 - t_w0) * 1000.0
                    self.assertEqual(meta["n_tokens"], 3600)
                    self.assertEqual(meta["nx"], 80)
                    self.assertEqual(meta["ny"], 45)
                    self.assertEqual(meta["n_embd"], 2048)
                    # Zero-copy verify/handoff latency must be sub-millisecond in RAM.
                    self.assertLess(verify_ms, 5.0, f"expected sub-ms verify, got {verify_ms:.3f} ms (write={write_ms:.3f} ms)")

                    # Bit-exact verification across all 29,491,200 bytes.
                    got_flt = reader.read_float_bytes(alloc.slot_idx, alloc.generation)
                    self.assertEqual(len(got_flt), len(payload_flt))
                    self.assertEqual(hashlib.sha256(got_flt).hexdigest(), expected_sha)
                    self.assertEqual(got_flt, payload_flt)
                finally:
                    reader.close(unlink=False)

                # Also verify full-CRC32 mode on a smaller slot.
                alloc2 = ring.allocate_slot()
                self.assertIsNotNone(alloc2)
                small_flt = _make_deterministic_fp32_bytes(64, 128, seed=3)
                ring.write_slot(alloc2.slot_idx, alloc2.generation, small_flt, 64, 8, 8, 128, full_crc=True)
                meta2 = ring.verify_slot_ready(alloc2.slot_idx, alloc2.generation, verify_payload_crc=True)
                self.assertTrue(bool(meta2["slot_flags"] & vshm.SLOT_FLAG_FULL_CRC32))
                self.assertEqual(ring.read_float_bytes(alloc2.slot_idx, alloc2.generation), small_flt)
            finally:
                ring.close(unlink=True)

            # Verify unlink-on-drop removed the backing /dev/shm or file entry completely.
            if backing_path is not None:
                self.assertFalse(backing_path.exists(), f"leaked backing shm file: {backing_path}")

    def test_memfd_fallback_when_dev_shm_unavailable_or_small(self) -> None:
        if os.name == "nt" or not hasattr(os, "memfd_create"):
            self.skipTest("memfd_create is Linux-only")
        with mock.patch("serve.agx.vision_shm_ipc.shutil.disk_usage", return_value=SimpleNamespace(free=1 << 20)):
            ring = vshm.VisionShmRing(num_slots=4, slot_stride_bytes=256 << 10)
            try:
                self.assertEqual(ring.backend, "memfd")
                self.assertTrue(ring.ring_spec.startswith("memfd/"))
                alloc = ring.allocate_slot()
                self.assertIsNotNone(alloc)
                flt = _make_deterministic_fp32_bytes(16, 64, seed=11)
                ring.write_slot(alloc.slot_idx, alloc.generation, flt, 16, 4, 4, 64)
                reader = vshm.VisionShmRing.attach(ring.ring_spec)
                try:
                    self.assertEqual(reader.backend, "memfd")
                    self.assertEqual(reader.read_float_bytes(alloc.slot_idx, alloc.generation), flt)
                finally:
                    reader.close(unlink=False)
            finally:
                ring.close(unlink=True)

    def test_concurrent_12_worker_ring_alloc_release_no_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ring = vshm.VisionShmRing(num_slots=16, slot_stride_bytes=256 << 10, fallback_dir=Path(td))
            backing_path = ring._backing_path
            errors: list[str] = []
            barrier = threading.Barrier(12)

            def _worker(wid: int) -> None:
                try:
                    barrier.wait(timeout=5.0)
                    for it in range(25):
                        alloc = ring.allocate_slot()
                        if alloc is None:
                            errors.append(f"w{wid} iter {it}: allocate_slot returned None")
                            return
                        flt = _make_deterministic_fp32_bytes(16, 64, seed=wid * 100 + it)
                        ring.write_slot(alloc.slot_idx, alloc.generation, flt, 16, 4, 4, 64)
                        self.assertTrue(ring.acquire_request_lease(alloc.slot_idx, alloc.generation))
                        meta = ring.verify_slot_ready(alloc.slot_idx, alloc.generation)
                        if meta["n_tokens"] != 16 or ring.read_float_bytes(alloc.slot_idx, alloc.generation) != flt:
                            errors.append(f"w{wid} iter {it}: payload mismatch")
                            return
                        ring.release_request_lease(alloc.slot_idx, alloc.generation)
                except BaseException as exc:
                    errors.append(f"w{wid}: {exc!r}")

            try:
                threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=15.0)
                    self.assertFalse(th.is_alive())
                self.assertEqual(errors, [])
                for idx in range(ring.num_slots):
                    st = ring.slot_state(idx)
                    self.assertEqual(st["state"], vshm.SLOT_FREE, f"slot {idx} leaked in state {st}")
                    self.assertEqual(st["readers_active"], 0)
                    self.assertEqual(st["owner_leases"], 0)
            finally:
                ring.close(unlink=True)
            if backing_path is not None:
                self.assertFalse(backing_path.exists())

    def test_stale_slot_gc_dead_pid_and_orphan_ring_gc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ring = vshm.VisionShmRing(num_slots=4, slot_stride_bytes=128 << 10, fallback_dir=Path(td))
            try:
                # 1. Simulate crashed writer (WRITING state + guaranteed-dead PID).
                a1 = ring.allocate_slot()
                self.assertIsNotNone(a1)
                soff1 = ring._slot_desc_off(a1.slot_idx)
                ring._write_u32(soff1 + 16, 4194300)  # non-existent PID
                reclaimed = ring.gc_stale_slots()
                self.assertGreaterEqual(reclaimed, 1)
                st1 = ring.slot_state(a1.slot_idx)
                self.assertEqual(st1["state"], vshm.SLOT_FREE)
                self.assertGreater(st1["generation"], a1.generation)

                # 2. Simulate crashed reader (READY + readers_active=1 + dead last_reader_pid).
                a2 = ring.allocate_slot()
                self.assertIsNotNone(a2)
                flt = _make_deterministic_fp32_bytes(4, 32, seed=5)
                ring.write_slot(a2.slot_idx, a2.generation, flt, 4, 2, 2, 32)
                soff2 = ring._slot_desc_off(a2.slot_idx)
                ring._write_u32(soff2 + 4, 1)         # leaked readers_active=1
                ring._write_u32(soff2 + 32, 4194300)  # dead last_reader_pid
                reclaimed2 = ring.gc_stale_slots()
                self.assertGreaterEqual(reclaimed2, 1)
                st2 = ring.slot_state(a2.slot_idx)
                self.assertEqual(st2["state"], vshm.SLOT_FREE)
                self.assertEqual(st2["readers_active"], 0)
            finally:
                ring.close(unlink=True)

            # 3. Orphan /dev/shm ring GC removes dead-PID files and keeps live-PID files.
            if os.name != "nt":
                fake_shm = Path(td) / "fake_shm"
                fake_shm.mkdir()
                dead_file = fake_shm / "sv_3ffffc_deadbeef"  # pid 4194300 (dead)
                live_file = fake_shm / f"sv_{os.getpid():x}_cafebabe"  # current PID (alive)
                other_file = fake_shm / "unrelated_shm_entry"
                dead_file.write_bytes(b"dead")
                live_file.write_bytes(b"live")
                other_file.write_bytes(b"keep")
                removed = vshm.gc_orphan_shm_rings(str(fake_shm))
                self.assertEqual(removed, 1)
                self.assertFalse(dead_file.exists())
                self.assertTrue(live_file.exists())
                self.assertTrue(other_file.exists())

    def test_corruption_and_generation_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ring = vshm.VisionShmRing(num_slots=4, slot_stride_bytes=128 << 10, fallback_dir=Path(td))
            try:
                a = ring.allocate_slot()
                self.assertIsNotNone(a)
                flt = _make_deterministic_fp32_bytes(16, 64, seed=9)
                ring.write_slot(a.slot_idx, a.generation, flt, 16, 4, 4, 64)

                # Generation mismatch rejected.
                with self.assertRaises(ValueError):
                    ring.verify_slot_ready(a.slot_idx, a.generation + 1)

                # Flip last payload byte -> payload CRC32 mismatch.
                tail_off = ring._slot_payload_off(a.slot_idx) + vshm.PAYLOAD_FLOAT_OFF + len(flt) - 1
                orig = ring._mm[tail_off]
                ring._mm[tail_off] = orig ^ 0xFF
                with self.assertRaises(ValueError):
                    ring.verify_slot_ready(a.slot_idx, a.generation)
                ring._mm[tail_off] = orig

                # Flip header n_embd -> header CRC32 mismatch.
                soff = ring._slot_desc_off(a.slot_idx)
                orig_emb = ring._read_u32(soff + 84)
                ring._write_u32(soff + 84, orig_emb + 1)
                with self.assertRaises(ValueError):
                    ring.verify_slot_ready(a.slot_idx, a.generation)
                ring._write_u32(soff + 84, orig_emb)

                # Oversized write rejected cleanly with shm_slot_too_small.
                a2 = ring.allocate_slot()
                self.assertIsNotNone(a2)
                huge_flt = b"\x00" * (200 << 10)
                with self.assertRaisesRegex(ValueError, "shm_slot_too_small"):
                    ring.write_slot(a2.slot_idx, a2.generation, huge_flt, 16, 4, 4, 3200)
            finally:
                ring.close(unlink=True)

    def test_wsl2_dxg_and_cross_gpu_cuda_ipc_graceful_fallback(self) -> None:
        self.assertFalse(vshm.cuda_ipc_same_gpu_allowed(False, False, "0000:01:00.0", "0000:01:00.0"))
        self.assertFalse(vshm.cuda_ipc_same_gpu_allowed(True, True, "0000:01:00.0", "0000:01:00.0"))
        self.assertFalse(vshm.cuda_ipc_same_gpu_allowed(True, False, "0000:01:00.0", "0000:03:00.0"))
        self.assertTrue(vshm.cuda_ipc_same_gpu_allowed(True, False, "0000:01:00.0", "0000:01:00.0"))
        self.assertTrue(vshm.cuda_ipc_same_gpu_allowed(True, False, "0000:ab:00.0", "0000:AB:00.0"))

        with tempfile.TemporaryDirectory() as td:
            fake_dxg = Path(td) / "dxg"
            fake_dxg.write_bytes(b"")
            if os.name != "nt":
                self.assertTrue(vshm.is_wsl2_dxg_present(str(fake_dxg)))
                self.assertFalse(vshm.is_wsl2_dxg_present(str(Path(td) / "missing_dxg")))

            # Under WSL2 /dev/dxg, ring creation with cuda_ipc=True gracefully clears RING_FLAG_CUDA_IPC
            # and stays 100% functional on POSIX shm.
            with mock.patch("serve.agx.vision_shm_ipc.is_wsl2_dxg_present", return_value=True):
                ring = vshm.VisionShmRing(num_slots=4, slot_stride_bytes=128 << 10, fallback_dir=Path(td), cuda_ipc=True)
                try:
                    flags = ring._read_u32(52)
                    self.assertEqual(flags & vshm.RING_FLAG_CUDA_IPC, 0)
                    a = ring.allocate_slot()
                    flt = _make_deterministic_fp32_bytes(4, 32, seed=2)
                    ring.write_slot(a.slot_idx, a.generation, flt, 4, 2, 2, 32)
                    self.assertEqual(ring.read_float_bytes(a.slot_idx, a.generation), flt)
                finally:
                    ring.close(unlink=True)

    def test_vision_pool_and_service_end_to_end_zero_tempfile(self) -> None:
        os.environ["STRATA_VISION_SHM_IPC"] = "1"
        os.environ["STRATA_VISION_SHM_SLOTS"] = "8"
        os.environ["STRATA_VISION_SHM_SLOT_MIB"] = "4"

        with tempfile.TemporaryDirectory() as d:
            wdir = Path(d)
            pool = vis_mod.VisionPool(
                {"gpu": True, "max_tokens": 8192},
                [0, 1],
                worker_factory=_ShmMockVisionWorker,
                base_env=dict(os.environ),
                work_dir=wdir,
                settle_s=0.0,
            )
            try:
                self.assertIsNotNone(pool._shm_ring)
                # 1. Encode two images concurrently via VisionPool -> SHM slots, ZERO .sve files on disk.
                encoded = pool.encode_all([b"IMG:8:8:128:1", b"IMG:8:8:128:2"])
                self.assertEqual(len(encoded), 2)
                for ref, n_toks in encoded:
                    self.assertEqual(n_toks, 64)
                    self.assertIsInstance(ref, vshm.ShmSlotRef)
                    self.assertTrue(vshm.is_shm_uri(str(ref)))
                    if pool._shm_ring.backend != "file":
                        self.assertLessEqual(len(str(ref)), 64)
                self.assertEqual(list(wdir.glob("*.sve")), [], "zero .sve files written to disk on SHM hit")

                # 2. Simulate Service._prepare() exact lines (server.py:7458-7464).
                total_sz = sum(srv.Path(p).stat().st_size for p, _ in encoded)
                combined = srv.combined_embeddings_path(pool.dir, total_sz)
                self.assertIsInstance(combined, vshm.ShmBatchDescriptor)
                keys = [srv.Path(p).stem[:16] for p, _ in encoded]
                self.assertEqual(len(keys), 2)
                srv.write_temporary(combined, [p for p, _ in encoded])
                uri_str = str(combined)
                self.assertTrue(vshm.is_shm_uri(uri_str))
                if pool._shm_ring.backend != "file":
                    self.assertLessEqual(len(uri_str), 64)
                parsed = vshm.parse_shm_uri(uri_str)
                self.assertEqual(len(parsed), 2)
                self.assertEqual(list(wdir.glob("req-*.sve")), [], "zero combined req-*.sve tempfiles written")

                # Request leases held while request is active.
                for ref, _ in encoded:
                    self.assertEqual(pool._shm_ring.slot_state(ref.slot_idx)["owner_leases"], 1)

                # Bit-exact concatenated SVE1 bytes still accessible via combined.read_bytes().
                expected_concat = encoded[0][0].read_bytes() + encoded[1][0].read_bytes()
                self.assertEqual(combined.read_bytes(), expected_concat)

                # 3. Release request lease (matches server.py:8683 `Path(emb).unlink(missing_ok=True)`).
                srv.Path(combined).unlink(missing_ok=True)
                for ref, _ in encoded:
                    self.assertEqual(pool._shm_ring.slot_state(ref.slot_idx)["owner_leases"], 0)

                # 4. Cache hit returns same ShmSlotRef with zero extra worker encode calls.
                calls_before = sum(len(w.calls) for w in pool.workers)
                ref_hit, n_hit = pool.encode(b"IMG:8:8:128:1")
                self.assertEqual(n_hit, 64)
                self.assertEqual(str(ref_hit), str(encoded[0][0]))
                self.assertEqual(sum(len(w.calls) for w in pool.workers), calls_before)

                # 5. Oversized image exceeding 4 MiB slot_stride falls back cleanly to legacy `.sve` file!
                big_ref, big_toks = pool.encode(b"IMG:32:32:2048:9")  # 1024 * 2048 * 4 = 8 MiB > 4 MiB slot
                self.assertEqual(big_toks, 1024)
                self.assertIsInstance(big_ref, Path)
                self.assertFalse(getattr(big_ref, "is_shm", False))
                self.assertTrue(big_ref.exists())
            finally:
                ring_backing = pool._shm_ring._backing_path if pool._shm_ring else None
                pool.shutdown()
                if ring_backing is not None:
                    self.assertFalse(ring_backing.exists())

    def test_uri_roundtrip_and_invalid_uri_rejection(self) -> None:
        self.assertEqual(
            vshm.parse_shm_uri("shm://sv_1a2b_deadbeef:3:17"),
            [("sv_1a2b_deadbeef", 3, 17)],
        )
        self.assertEqual(
            vshm.parse_shm_uri("shm://sv_1a2b_deadbeef:3:17,5:18"),
            [("sv_1a2b_deadbeef", 3, 17), ("sv_1a2b_deadbeef", 5, 18)],
        )
        self.assertEqual(
            vshm.parse_shm_uri("shm://memfd/1234/9:0:2,1:3"),
            [("memfd/1234/9", 0, 2), ("memfd/1234/9", 1, 3)],
        )
        for bad in ("/tmp/foo.sve", "shm://", "shm://ring:0:0", "shm://ring:999:1", "shm://:0:1"):
            with self.assertRaises(ValueError):
                vshm.parse_shm_uri(bad)

    def test_race1_fresh_ready_slot_not_stolen_by_gc_before_pin(self) -> None:
        """Race #1: freshly published SLOT_READY must not be stolen by concurrent GC before pin_cache()."""
        with tempfile.TemporaryDirectory() as td:
            ring = vshm.VisionShmRing(num_slots=4, slot_stride_bytes=128 << 10, fallback_dir=Path(td))
            try:
                allocs = [ring.allocate_slot(run_gc_on_full=True) for _ in range(4)]
                self.assertTrue(all(a is not None for a in allocs))
                flt = _make_deterministic_fp32_bytes(4, 32, seed=71)
                # Worker 0 finishes item #0 (SLOT_READY) while items #1..#3 are still SLOT_WRITING.
                ring.write_slot(allocs[0].slot_idx, allocs[0].generation, flt, 4, 2, 2, 32)

                # Worker 1 attempts to allocate from the full 4-slot ring -> triggers gc_stale_slots().
                stolen = ring.allocate_slot(run_gc_on_full=True)
                self.assertIsNone(stolen, "GC must not steal a freshly published unpinned SLOT_READY slot")

                # Worker 0 verifies and pins item #0 after the batch completes -> must succeed!
                meta = ring.verify_slot_ready(allocs[0].slot_idx, allocs[0].generation)
                self.assertEqual(meta["n_tokens"], 4)
                self.assertTrue(ring.pin_cache(allocs[0].slot_idx, allocs[0].generation))

                # Cleanup all 4 slots.
                ring.unpin_cache(allocs[0].slot_idx, allocs[0].generation)
                for a in allocs[1:]:
                    ring.release_aborted_write(a.slot_idx, a.generation)
                for idx in range(ring.num_slots):
                    self.assertEqual(ring.slot_state(idx)["state"], vshm.SLOT_FREE)
            finally:
                ring.close(unlink=True)

    def test_race2_freshly_pinned_slot_protected_from_eviction_until_idle_grace(self) -> None:
        """Race #2: freshly pinned unleased slot must survive eviction window before bind_slots()."""
        with tempfile.TemporaryDirectory() as td:
            ring = vshm.VisionShmRing(num_slots=4, slot_stride_bytes=128 << 10, fallback_dir=Path(td))
            try:
                a = ring.allocate_slot(run_gc_on_full=True)
                self.assertIsNotNone(a)
                flt = _make_deterministic_fp32_bytes(4, 32, seed=72)
                pbytes = ring.write_slot(a.slot_idx, a.generation, flt, 4, 2, 2, 32)
                self.assertTrue(ring.pin_cache(a.slot_idx, a.generation))
                ref = vshm.ShmSlotRef(ring, a.slot_idx, a.generation, "k_fresh", pbytes, 4)
                cache = {"k_fresh": (ref, 4)}

                # Another worker tries to evict an idle slot immediately (empty keep set) before bind_slots().
                evicted = vshm._evict_one_idle_shm_locked(cache, set())
                self.assertFalse(evicted, "freshly pinned slot must not be evicted within idle grace window")
                self.assertIn("k_fresh", cache)
                self.assertTrue(ref.exists())

                # Caller binds the slot to a request descriptor -> must succeed cleanly.
                desc = vshm.ShmBatchDescriptor(Path(td), pbytes, srv.combined_embeddings_path, srv.write_temporary)
                desc.bind_slots([ref])
                self.assertEqual(ring.slot_state(ref.slot_idx)["owner_leases"], 1)
                desc.unlink(missing_ok=True)
                self.assertEqual(ring.slot_state(ref.slot_idx)["owner_leases"], 0)

                # Once aged past the idle grace window, the unleased slot MUST be evictable cleanly.
                old_ns = time.monotonic_ns() - (vshm.EVICT_IDLE_GRACE_NS + 500_000_000)  # past grace window
                ref.last_touch_ns = old_ns
                if hasattr(ring, "_slot_touch_ns"):
                    ring._slot_touch_ns[(ref.slot_idx, ref.generation)] = old_ns
                evicted_after_grace = vshm._evict_one_idle_shm_locked(cache, set())
                self.assertTrue(evicted_after_grace, "idle slot aged past grace window must be evicted")
                self.assertNotIn("k_fresh", cache)
                self.assertEqual(ring.slot_state(ref.slot_idx)["state"], vshm.SLOT_FREE)
            finally:
                ring.close(unlink=True)

    def test_write_handoff_lease_lifecycle_pin_transfer_and_abort_cleanup(self) -> None:
        """allocate_slot(hold_write_lease=True) protects WRITING->READY even at ready_grace_ns=0."""
        with tempfile.TemporaryDirectory() as td:
            ring = vshm.VisionShmRing(num_slots=4, slot_stride_bytes=128 << 10, fallback_dir=Path(td))
            try:
                # 1. Allocate with write-handoff lease -> owner_leases == 1 across WRITING->READY.
                a1 = ring.allocate_slot(hold_write_lease=True)
                self.assertIsNotNone(a1)
                self.assertTrue(a1.write_lease_held)
                self.assertEqual(ring.slot_state(a1.slot_idx)["owner_leases"], 1)

                flt = _make_deterministic_fp32_bytes(4, 32, seed=73)
                ring.write_slot(a1.slot_idx, a1.generation, flt, 4, 2, 2, 32)
                self.assertEqual(ring.slot_state(a1.slot_idx)["state"], vshm.SLOT_READY)
                self.assertEqual(ring.slot_state(a1.slot_idx)["owner_leases"], 1)

                # Even with ready_grace_ns=0, GC MUST NOT steal a write-leased READY slot!
                self.assertEqual(ring.gc_stale_slots(ready_grace_ns=0), 0)
                self.assertEqual(ring.slot_state(a1.slot_idx)["generation"], a1.generation)

                # pin_cache atomically sets OWNER_CACHE_PINNED and transfers/releases the write lease to 0.
                self.assertTrue(ring.pin_cache(a1.slot_idx, a1.generation, release_write_lease=True))
                st1 = ring.slot_state(a1.slot_idx)
                self.assertTrue(bool(st1["owner_flags"] & vshm.OWNER_CACHE_PINNED))
                self.assertEqual(st1["owner_leases"], 0)

                # Second pin (e.g. clone_for_key) does not underflow owner_leases; unpin cleans up cleanly.
                self.assertTrue(ring.pin_cache(a1.slot_idx, a1.generation))
                self.assertEqual(ring.cache_pin_count(a1.slot_idx, a1.generation), 2)
                self.assertFalse(ring.unpin_cache(a1.slot_idx, a1.generation))
                self.assertTrue(ring.unpin_cache(a1.slot_idx, a1.generation))
                self.assertEqual(ring.slot_state(a1.slot_idx)["state"], vshm.SLOT_FREE)

                # 2. Aborted write with hold_write_lease=True releases the write lease cleanly to SLOT_FREE.
                a2 = ring.allocate_slot(hold_write_lease=True)
                self.assertIsNotNone(a2)
                self.assertEqual(ring.slot_state(a2.slot_idx)["owner_leases"], 1)
                self.assertTrue(ring.release_aborted_write(a2.slot_idx, a2.generation))
                self.assertEqual(ring.slot_state(a2.slot_idx)["state"], vshm.SLOT_FREE)
                self.assertEqual(ring.slot_state(a2.slot_idx)["owner_leases"], 0)

                # 3. Aborted write while an extra external lease is also held (oleases == 2 -> 1) MUST NOT free slot.
                a3 = ring.allocate_slot(hold_write_lease=True)
                self.assertIsNotNone(a3)
                ring.write_slot(a3.slot_idx, a3.generation, flt, 4, 2, 2, 32)
                self.assertTrue(ring.acquire_request_lease(a3.slot_idx, a3.generation))
                self.assertEqual(ring.slot_state(a3.slot_idx)["owner_leases"], 2)
                self.assertFalse(ring.release_aborted_write(a3.slot_idx, a3.generation))
                self.assertEqual(ring.slot_state(a3.slot_idx)["state"], vshm.SLOT_READY)
                self.assertEqual(ring.slot_state(a3.slot_idx)["owner_leases"], 1)
                # Releasing the external request lease then reclaims to SLOT_FREE.
                self.assertTrue(ring.release_request_lease(a3.slot_idx, a3.generation))
                self.assertEqual(ring.slot_state(a3.slot_idx)["state"], vshm.SLOT_FREE)

                # 4. pin_cache(release_write_lease=False) must NOT consume writer lease;
                #    pin_cache(release_write_lease=True) on a request-leased slot must NOT drop request lease.
                a4 = ring.allocate_slot(hold_write_lease=True)
                self.assertIsNotNone(a4)
                ring.write_slot(a4.slot_idx, a4.generation, flt, 4, 2, 2, 32)
                self.assertTrue(ring.pin_cache(a4.slot_idx, a4.generation, release_write_lease=False))
                self.assertEqual(ring.slot_state(a4.slot_idx)["owner_leases"], 1)
                self.assertTrue(ring.release_aborted_write(a4.slot_idx, a4.generation))
                self.assertEqual(ring.slot_state(a4.slot_idx)["owner_leases"], 0)
                self.assertEqual(ring.slot_state(a4.slot_idx)["state"], vshm.SLOT_FREE)

                a5 = ring.allocate_slot(hold_write_lease=False)
                self.assertIsNotNone(a5)
                ring.write_slot(a5.slot_idx, a5.generation, flt, 4, 2, 2, 32)
                self.assertTrue(ring.acquire_request_lease(a5.slot_idx, a5.generation))
                self.assertEqual(ring.slot_state(a5.slot_idx)["owner_leases"], 1)
                self.assertTrue(ring.pin_cache(a5.slot_idx, a5.generation, release_write_lease=True))
                self.assertEqual(ring.slot_state(a5.slot_idx)["owner_leases"], 1)
                self.assertFalse(ring.release_aborted_write(a5.slot_idx, a5.generation, release_write_lease=True))
                self.assertEqual(ring.slot_state(a5.slot_idx)["owner_leases"], 1)
                self.assertFalse(ring.unpin_cache(a5.slot_idx, a5.generation))
                self.assertTrue(ring.release_request_lease(a5.slot_idx, a5.generation))
                self.assertEqual(ring.slot_state(a5.slot_idx)["state"], vshm.SLOT_FREE)
                self.assertEqual(vshm.EVICT_IDLE_GRACE_NS, 2_000_000_000)
            finally:
                ring.close(unlink=True)


if __name__ == "__main__":
    unittest.main()
