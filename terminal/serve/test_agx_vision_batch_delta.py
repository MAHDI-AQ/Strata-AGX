"""Unit, concurrency, cancellation & 1-pixel sensitivity tests for
Multi-Agent Dynamic ViT Image Micro-Batching (`STRATA_VISION_DYNAMIC_BATCH=1`)
& Exact Bit-Identical 32x32 Patch-Hash Delta Cache (`STRATA_VISION_PATCH_DELTA_CACHE=1`).

Run:
    python -m pytest terminal/serve/test_agx_vision_batch_delta.py -v
"""
from __future__ import annotations

import hashlib
import os
import queue
import struct
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
import zlib

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import server as srv  # noqa: E402
from serve import vision as vis_mod  # noqa: E402
from serve.agx import vision_batch_delta as vbd  # noqa: E402
from serve.agx import vision_lazy  # noqa: E402


def _encode_png_from_rgb(width: int, height: int, rgb: bytes, *, zlib_level: int = 1) -> bytes:
    """Encode raw RGB8 buffer into a valid lossless PNG (filter 0, zero downscale/recompression)."""
    stride = width * 3
    rows = bytearray(height * (1 + stride))
    mv = memoryview(rgb)
    for y in range(height):
        dst = y * (1 + stride)
        rows[dst] = 0
        rows[dst + 1 : dst + 1 + stride] = mv[y * stride : (y + 1) * stride]

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=zlib_level)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_ui_rgb(width: int, height: int, *, seed: int = 0) -> bytearray:
    """Create a deterministic full-res UI/game RGB8 buffer with uniform IDE tiles + 1px micro-text."""
    if vbd._np is not None:
        np = vbd._np
        arr = np.empty((height, width, 3), dtype=np.uint8)
        xs = np.arange(width, dtype=np.uint32)[None, :]
        ys = np.arange(height, dtype=np.uint32)[:, None]
        arr[:, :, 0] = ((xs * 29 + ys * 13 + seed) & 0xFF).astype(np.uint8)
        arr[:, :, 1] = ((xs * 7 + ys * 41 + 55 + seed) & 0xFF).astype(np.uint8)
        arr[:, :, 2] = (((xs ^ ys) * 19 + 3 + seed) & 0xFF).astype(np.uint8)
        # Uniform IDE panel (top-left) for intra-frame 16x16 dedup
        pw = min(512, width)
        ph = min(256, height)
        arr[:ph, :pw, 0] = 24
        arr[:ph, :pw, 1] = 28
        arr[:ph, :pw, 2] = 36
        # High-contrast 1-pixel alternating micro-text strip
        if width >= 1408 and height >= 704:
            sub_x = np.arange(128, dtype=np.uint32)[None, :]
            sub_y = np.arange(64, dtype=np.uint32)[:, None]
            v = np.where((sub_x & 1) == 0, 250, 10).astype(np.uint8)
            arr[640:704, 1280:1408, 0] = v
            arr[640:704, 1280:1408, 1] = np.where((sub_y & 1) == 0, v, 255 - v).astype(np.uint8)
            arr[640:704, 1280:1408, 2] = 200
        return bytearray(arr.tobytes())

    buf = bytearray(width * height * 3)
    for y in range(height):
        for x in range(width):
            idx = (y * width + x) * 3
            buf[idx] = (x * 29 + y * 13 + seed) & 0xFF
            buf[idx + 1] = (x * 7 + y * 41 + 55 + seed) & 0xFF
            buf[idx + 2] = ((x ^ y) * 19 + 3 + seed) & 0xFF
    return buf


def _make_fast_png(width: int, height: int, *, seed: int = 0, zlib_level: int = 1) -> bytes:
    """Fast lossless RGB PNG preserving exact native dimensions (zero downscale)."""
    row0 = bytearray(width * 3)
    for x in range(min(width, 64)):
        v = 255 if ((x + seed) & 1) == 0 else 0
        row0[x * 3 : x * 3 + 3] = bytes((v, 255 - v, (seed + x) & 0xFF))
    row_rest = bytearray(width * 3)
    row_rest[0] = seed & 0xFF
    row_rest[1] = (seed >> 8) & 0xFF
    row_rest[2] = (width ^ height ^ seed) & 0xFF
    raw = b"\x00" + bytes(row0) + (b"\x00" + bytes(row_rest)) * (height - 1)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=zlib_level)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


class _BatchPipeWorkerProc:
    """Simulated `strata-vision` subprocess supporting `READY`, `ENC`, optional `ENCB`, `QUIT`."""

    def __init__(
        self,
        work_dir: Path,
        device: str,
        delay_s: float,
        tracker: dict,
        *,
        support_encb: bool = True,
        crash_first_batch_dev: str | None = None,
    ):
        self.work_dir = work_dir
        self.device = device
        self.delay_s = delay_s
        self.tracker = tracker
        self.support_encb = support_encb
        self.crash_first_batch_dev = crash_first_batch_dev
        self.alive = True
        self.returncode = None
        self._out_q: queue.Queue[str] = queue.Queue()
        self._out_q.put("READY 2048 own\n")
        self.stdin = self
        self.stdout = self

    def poll(self):
        return None if self.alive else (0 if self.returncode is None else self.returncode)

    def _encode_one(self, img_name: str, out_name: str) -> str:
        raw = (self.work_dir / img_name).read_bytes()
        if raw.startswith(b"CORRUPT"):
            return f"ERR cannot read the image {img_name}"
        dims = vbd.probe_image_dimensions(raw)
        if dims is None:
            return f"ERR cannot read the image {img_name}"
        w, h = dims
        nx = (w + 31) // 32
        ny = (h + 31) // 32
        n_tok = nx * ny
        digest = hashlib.sha256(raw).digest()
        hdr = struct.pack("<5i", 0x31455653, n_tok, nx, ny, 8)
        (self.work_dir / out_name).write_bytes(hdr + digest)
        return f"OK {n_tok} {nx} {ny} 8"

    def write(self, line: str):
        line = line.strip()
        if line == "QUIT":
            self.alive = False
            self.returncode = 0
            self._out_q.put("")
            return
        if line.startswith("ENCB "):
            if not self.support_encb:
                self._out_q.put("ERR expected: ENC <image> <output>\n")
                return
            parts = line.split()
            k = int(parts[1])
            pairs = [(parts[2 + 2 * i], parts[3 + 2 * i]) for i in range(k)]
            with self.tracker["lock"]:
                if self.crash_first_batch_dev == self.device and not self.tracker.get("crashed_once"):
                    self.tracker["crashed_once"] = True
                    self.alive = False
                    self.returncode = -11
                    self._out_q.put("")
                    return
                self.tracker["encb_batches"].append((self.device, k))
                self.tracker["active"] += 1
                self.tracker["peak"] = max(self.tracker["peak"], self.tracker["active"])
            try:
                if self.delay_s > 0:
                    time.sleep(self.delay_s)
                replies = [self._encode_one(img_n, out_n) for img_n, out_n in pairs]
            finally:
                with self.tracker["lock"]:
                    self.tracker["active"] -= 1
            self._out_q.put(f"OKB {k}\n")
            for r in replies:
                self._out_q.put(r + "\n")
            return
        if line.startswith("ENC "):
            _, img_name, out_name = line.split()
            with self.tracker["lock"]:
                self.tracker["enc_calls"].append((self.device, img_name))
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            self._out_q.put(self._encode_one(img_name, out_name) + "\n")

    def flush(self):
        pass

    def readline(self) -> str:
        return self._out_q.get(timeout=5.0)

    def wait(self, timeout=None):
        self.alive = False
        self.returncode = 0
        return 0

    def kill(self):
        self.alive = False
        self.returncode = -9
        self._out_q.put("")

    def close(self):
        pass


class TestDefaultOffAndEnvWiring(unittest.TestCase):
    def test_defaults_are_strictly_off_and_baseline_untouched(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(vbd.vision_dynamic_batch_enabled())
            self.assertFalse(vbd.vision_patch_delta_cache_enabled())
            self.assertAlmostEqual(vbd.vision_batch_window_ms(), 15.0)
            self.assertEqual(vbd.vision_batch_max_images(), 8)
            self.assertEqual(vbd.vision_batch_max_tokens(), 16384)
            self.assertEqual(vbd.vision_patch_delta_max_entries(), 256)
            cfg = {"vision": {"gpu": True, "max_tokens": 1024}}
            out = vision_lazy.apply_vision_lazy_env(cfg)
            self.assertIs(out, cfg)
            self.assertNotIn("env", cfg["vision"])

    def test_opt_in_env_propagation_to_vision_cfg(self):
        cfg = {
            "vision": {"gpu": True, "max_tokens": 2048},
            "env": {
                "STRATA_VISION_ZERO_DOWNSCALE": "1",
                "STRATA_VISION_DYNAMIC_BATCH": "1",
                "STRATA_VISION_BATCH_WINDOW_MS": "18",
                "STRATA_VISION_BATCH_MAX_IMAGES": "8",
                "STRATA_VISION_BATCH_MAX_TOKENS": "16384",
                "STRATA_VISION_PATCH_DELTA_CACHE": "1",
                "STRATA_VISION_PATCH_DELTA_MAX_ENTRIES": "128",
            },
        }
        with mock.patch.dict(os.environ, {}, clear=True):
            vision_lazy.apply_vision_lazy_env(cfg)
            venv = cfg["vision"]["env"]
            self.assertEqual(venv["STRATA_VISION_DYNAMIC_BATCH"], "1")
            self.assertEqual(venv["STRATA_VISION_BATCH_WINDOW_MS"], "18")
            self.assertEqual(venv["STRATA_VISION_BATCH_MAX_IMAGES"], "8")
            self.assertEqual(venv["STRATA_VISION_BATCH_MAX_TOKENS"], "16384")
            self.assertEqual(venv["STRATA_VISION_PATCH_DELTA_CACHE"], "1")
            self.assertEqual(venv["STRATA_VISION_PATCH_DELTA_MAX_ENTRIES"], "128")


class TestExact32x32PatchHashAnd1PxSensitivity(unittest.TestCase):
    def test_xxh3_and_fnv1a_golden_parity_with_numpy_and_cpp(self):
        self.assertEqual(vbd.fnv1a_64_bytes(b"foobar"), 0x85944171F73967E8)
        block = bytes((i * 73 + 19) & 0xFF for i in range(3072))
        h0_scalar = vbd.xxh3_64_bytes(block, 0)
        h1_scalar = vbd.xxh3_64_bytes(block, vbd._XXH_DUAL_SEED1)
        # Exact cross-language bit-for-bit parity with C++ `agx_vision_patch_delta_test.cpp`!
        self.assertEqual(h0_scalar, 0xEB64CE5067E0B4AD)
        self.assertEqual(vbd.fnv1a_64_bytes(block), 0x860818291C46D325)
        if vbd._np is not None:
            arr = vbd._np.frombuffer(block, dtype=vbd._np.uint8).reshape(1, 3072)
            self.assertEqual(int(vbd._xxh3_64_blocks_numpy(arr, 0)[0]), h0_scalar)
            self.assertEqual(int(vbd._xxh3_64_blocks_numpy(arr, vbd._XXH_DUAL_SEED1)[0]), h1_scalar)

    def test_1440p_single_1px_microtext_bitflip_caught_bit_exact(self):
        # Full native 1440p (2560x1440 = 80x45 = 3,600 exact 32x32 blocks; ZERO downscaling!)
        rgb_a = _make_ui_rgb(2560, 1440, seed=7)
        png_a = _encode_png_from_rgb(2560, 1440, bytes(rgb_a), zlib_level=1)
        # Identical pixel content encoded with a DIFFERENT zlib compression level -> raw PNG bytes differ!
        png_a_recomp = _encode_png_from_rgb(2560, 1440, bytes(rgb_a), zlib_level=6)
        self.assertNotEqual(png_a, png_a_recomp, "different zlib levels must yield distinct compressed bytes")

        # Pure-stdlib lossless decode matches native pixels byte-for-byte on 1440p!
        sw, sh, dec_stdlib = vbd.decode_lossless_rgb_native(png_a, prefer_stdlib=True)
        self.assertEqual((sw, sh), (2560, 1440))
        self.assertEqual(dec_stdlib, bytes(rgb_a))

        sig_a = vbd.analyze_frame_32x32(png_a)
        sig_a_recomp = vbd.analyze_frame_32x32(png_a_recomp)
        self.assertEqual((sig_a.src_w, sig_a.src_h), (2560, 1440))
        self.assertEqual((sig_a.aligned_w, sig_a.aligned_h), (2560, 1440))
        self.assertEqual(sig_a.total_blocks, 3600)
        self.assertEqual(sig_a.total_subpatches, 14400)
        self.assertGreater(sig_a.intra_frame_reuse_ratio, 0.03)

        # Identical pixel content across distinct PNG encodings -> FULL_FRAME_EXACT_HIT!
        rep_same = vbd.diff_frames_32x32(sig_a, sig_a_recomp)
        self.assertTrue(rep_same.full_frame_exact_match)
        self.assertEqual(rep_same.decision, vbd.REUSE_FULL_FRAME_EXACT)
        self.assertEqual(rep_same.changed_blocks, 0)
        self.assertEqual(rep_same.unchanged_blocks, 3600)

        # Flip ONE SINGLE BIT (LSB of Blue channel) of ONE PIXEL inside the 1px micro-text region!
        rgb_b = bytearray(rgb_a)
        fx, fy = 1301, 657
        rgb_b[(fy * 2560 + fx) * 3 + 2] ^= 1
        png_b = _encode_png_from_rgb(2560, 1440, bytes(rgb_b), zlib_level=1)

        sig_b = vbd.analyze_frame_32x32(png_b)
        rep_1px = vbd.diff_frames_32x32(sig_a, sig_b)
        self.assertTrue(rep_1px.same_geometry)
        self.assertFalse(rep_1px.full_frame_exact_match)
        self.assertEqual(rep_1px.decision, vbd.REUSE_PATCH_EMBED_BYPASS)
        self.assertEqual(rep_1px.changed_blocks, 1)
        self.assertEqual(rep_1px.unchanged_blocks, 3599)
        self.assertEqual(rep_1px.changed_subpatches, 1)
        self.assertEqual(rep_1px.unchanged_subpatches, 14399)
        exp_bx, exp_by = fx // 32, fy // 32
        self.assertEqual(rep_1px.changed_block_indices, (exp_by * 80 + exp_bx,))
        self.assertTrue(rep_1px.roi.valid)
        self.assertEqual((rep_1px.roi.min_bx, rep_1px.roi.max_bx), (exp_bx, exp_bx))
        self.assertEqual((rep_1px.roi.min_by, rep_1px.roi.max_by), (exp_by, exp_by))
        self.assertTrue(rep_1px.roi.px_x0 <= fx < rep_1px.roi.px_x1)
        self.assertTrue(rep_1px.roi.px_y0 <= fy < rep_1px.roi.px_y1)

        # Also verify FNV-1a mode catches a 1-pixel flip cleanly on an unaligned 1080p-style window.
        small_a = _make_ui_rgb(160, 108, seed=3)  # unaligned height 108 -> ceil 128 (top=10 black pad)
        small_b = bytearray(small_a)
        small_b[(107 * 160 + 159) * 3] ^= 1  # extreme bottom-right pixel 1-bit flip
        s_fnv_a = vbd.analyze_frame_32x32(bytes(small_a), dims=(160, 108), hash_algo="fnv1a")
        s_fnv_b = vbd.analyze_frame_32x32(bytes(small_b), dims=(160, 108), hash_algo="fnv1a")
        d_fnv = vbd.diff_frames_32x32(s_fnv_a, s_fnv_b)
        self.assertEqual(d_fnv.changed_blocks, 1)
        self.assertEqual(d_fnv.roi.px_x1, 160)
        self.assertEqual(d_fnv.roi.px_y1, 108)

    def test_ragged_vit_fa2_batch_plan_cu_seqlens(self):
        plan = vbd.build_ragged_batch_plan([(1920, 1080), (2560, 1440), (1900, 1060), (3840, 2160)])
        self.assertTrue(plan.zero_downscale_preserved)
        self.assertEqual(plan.num_images, 4)
        self.assertEqual(plan.total_tokens, 2040 + 3600 + 2040 + 8160)
        self.assertEqual(plan.total_patches, plan.total_tokens * 4)
        self.assertEqual(plan.max_seqlen_patches, 32640)
        self.assertEqual(plan.cu_seqlens_tokens, (0, 2040, 5640, 7680, 15840))
        self.assertEqual(plan.cu_seqlens_patches, (0, 8160, 22560, 30720, 63360))


class TestDynamicMicroBatchingAndCancellationSafety(unittest.TestCase):
    def _build_pool(
        self,
        *,
        devices=(0, 2),
        delay_s=0.04,
        env_overrides=None,
        support_encb=True,
        crash_first_batch_dev=None,
    ):
        tracker = {"lock": threading.Lock(), "active": 0, "peak": 0, "encb_batches": [], "enc_calls": []}
        sleeps: list[float] = []

        def fake_popen(what, args, **kwargs):
            env = kwargs.get("env") or {}
            cwd = Path(kwargs["cwd"])
            dev = str(env.get("CUDA_VISIBLE_DEVICES", "0"))
            return _BatchPipeWorkerProc(
                cwd,
                dev,
                delay_s,
                tracker,
                support_encb=support_encb,
                crash_first_batch_dev=crash_first_batch_dev,
            )

        base_env = {
            "STRATA_VISION_ZERO_DOWNSCALE": "1",
            "STRATA_VISION_DYNAMIC_BATCH": "1",
            "STRATA_VISION_BATCH_WINDOW_MS": "25",
            "STRATA_VISION_BATCH_MAX_IMAGES": "8",
            "STRATA_VISION_BATCH_MAX_TOKENS": "16384",
            "STRATA_VISION_PATCH_DELTA_CACHE": "1",
        }
        if env_overrides:
            base_env.update(env_overrides)

        vcfg = {
            "exe": "strata-vision",
            "mmproj": "mmproj.gguf",
            "model": "model.gguf",
            "gpu": True,
            "elastic": False,
            "max_tokens": 8192,
            "cache_max": 256,
        }
        with mock.patch.object(srv, "popen", side_effect=fake_popen):
            pool = vis_mod.VisionPool(
                vcfg,
                list(devices),
                worker_factory=srv.Vision,
                base_env=base_env,
                lazy=False,
                backend="cuda",
                settle_s=0.01,
                sleep_fn=sleeps.append,
                cancel_exc_cls=srv.ClientGone,
            )
        return pool, tracker, sleeps

    def test_12_agent_concurrent_micro_batching_coalescing_and_pixel_exact_dedup(self):
        pool, tracker, _ = self._build_pool(
            devices=(0, 2),
            delay_s=0.03,
            env_overrides={"STRATA_VISION_BATCH_WINDOW_MS": "30", "STRATA_VISION_BATCH_MAX_IMAGES": "8"},
        )
        try:
            # 12 distinct 1080p screenshots (2,040 tokens each -> 8 fit in max_images=8, 8*2040=16320 <= 16384!)
            pngs = [_make_fast_png(1920, 1080, seed=200 + i) for i in range(12)]
            barrier = threading.Barrier(12)
            results: list[tuple[Path, int] | None] = [None] * 12
            errors: list[BaseException] = []

            def _agent(i: int):
                try:
                    barrier.wait(timeout=5.0)
                    results[i] = pool.encode(pngs[i])
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=_agent, args=(i,), daemon=True) for i in range(12)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=8.0)
                self.assertFalse(th.is_alive())

            self.assertEqual(errors, [])
            for i, res in enumerate(results):
                self.assertIsNotNone(res)
                self.assertEqual(res[1], 2040)
                self.assertTrue(res[0].is_file())

            st = pool._agx_batch_delta.stats()
            self.assertGreaterEqual(st["encb_batches"], 1)
            self.assertEqual(st["images_coalesced"], 12)
            self.assertGreaterEqual(st["max_batch_size"], 2, f"expected ragged coalescing, got {st}")
            self.assertLessEqual(st["max_batch_size"], 8)
            self.assertTrue(len(st["last_cu_seqlens_patches"]) >= 2)
            # Every cu_seqlens step for 1080p must be exact 8,160 patches (= 4 * 2,040)!
            cu = st["last_cu_seqlens_patches"]
            for a, b in zip(cu, cu[1:]):
                self.assertEqual(b - a, 8160)

            # Warm SHA-256 full-frame exact hit bypasses batch window completely (< 5 ms)!
            t0 = time.perf_counter()
            hit_p, hit_tok = pool.encode(pngs[0])
            hit_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(hit_tok, 2040)
            self.assertEqual(hit_p, results[0][0])
            self.assertLess(hit_ms, 10.0)

            # Pixel-exact dedup across different zlib compression level (raw PNG bytes differ, RGB identical!).
            png0_recomp = _make_fast_png(1920, 1080, seed=200, zlib_level=9)
            self.assertNotEqual(png0_recomp, pngs[0])
            batches_before = pool._agx_batch_delta.stats()["batches_dispatched"]
            p_recomp, tok_recomp = pool.encode(png0_recomp)
            self.assertEqual(tok_recomp, 2040)
            self.assertEqual(p_recomp, results[0][0])
            self.assertEqual(
                pool._agx_batch_delta.stats()["batches_dispatched"],
                batches_before,
                "pixel-identical re-compressed PNG must hit PatchDeltaCache without GPU dispatch!",
            )
            self.assertGreaterEqual(pool._agx_batch_delta.stats()["patch_delta"]["pixel_exact_hits"], 1)
        finally:
            pool.shutdown()

    def test_encode_all_coalesces_multi_image_turn_and_respects_token_cap(self):
        # 6 x 1440p (3,600 tokens each = 21,600 total) under max_tokens=16384 -> max 4 per batch (14,400 <= 16,384)!
        pool, tracker, _ = self._build_pool(
            devices=(0,),
            delay_s=0.02,
            env_overrides={
                "STRATA_VISION_BATCH_WINDOW_MS": "30",
                "STRATA_VISION_BATCH_MAX_IMAGES": "8",
                "STRATA_VISION_BATCH_MAX_TOKENS": "16384",
                "STRATA_VISION_PATCH_DELTA_CACHE": "0",
            },
        )
        try:
            pngs = [_make_fast_png(2560, 1440, seed=300 + i) for i in range(6)]
            out = pool.encode_all(pngs)
            self.assertEqual([tok for _p, tok in out], [3600] * 6)
            batch_sizes = [k for _dev, k in tracker["encb_batches"]]
            self.assertEqual(sum(batch_sizes), 6)
            self.assertTrue(all(k <= 4 for k in batch_sizes), f"token cap 16384 violated: {batch_sizes}")
            self.assertIn(4, batch_sizes, f"expected 4-image ragged batch before token-cap flush, got {batch_sizes}")
        finally:
            pool.shutdown()

    def test_cancellation_isolation_and_zero_hol_blocking(self):
        # 1. Pre-dispatch cancellation: cancelled entries are pruned with ZERO wasted GPU work!
        pool, tracker, _ = self._build_pool(
            devices=(0,),
            delay_s=0.02,
            env_overrides={
                "STRATA_VISION_BATCH_WINDOW_MS": "80",
                "STRATA_VISION_PATCH_DELTA_CACHE": "0",
            },
        )
        try:
            c_cancel = threading.Event()
            c_live = threading.Event()
            png_drop = _make_fast_png(1920, 1080, seed=401)
            png_keep = _make_fast_png(1920, 1080, seed=402)
            got = {}

            def _run_drop():
                try:
                    pool.encode(png_drop, cancel=c_cancel)
                    got["drop"] = "ok"
                except srv.ClientGone:
                    got["drop"] = "cancelled"

            def _run_keep():
                got["keep"] = pool.encode(png_keep, cancel=c_live)

            t1 = threading.Thread(target=_run_drop, daemon=True)
            t2 = threading.Thread(target=_run_keep, daemon=True)
            t1.start()
            t2.start()
            time.sleep(0.015)
            t_cancel = time.perf_counter()
            c_cancel.set()
            t1.join(timeout=2.0)
            cancel_wakeup_ms = (time.perf_counter() - t_cancel) * 1000.0
            t2.join(timeout=4.0)

            self.assertEqual(got.get("drop"), "cancelled")
            self.assertLess(cancel_wakeup_ms, 50.0, "cancelled caller must wake immediately without HoL stall")
            self.assertIsNotNone(got.get("keep"))
            self.assertEqual(got["keep"][1], 2040)
            # Only the 1 live image should have been dispatched to the GPU!
            self.assertEqual(sum(k for _d, k in tracker["encb_batches"]), 1)
        finally:
            pool.shutdown()

        # 2. In-flight cancellation: cancelling during a slow GPU batch wakes caller immediately
        #    while sibling requests in the SAME ragged batch still complete cleanly!
        pool2, _tracker2, _ = self._build_pool(
            devices=(0,),
            delay_s=0.25,
            env_overrides={
                "STRATA_VISION_BATCH_WINDOW_MS": "15",
                "STRATA_VISION_PATCH_DELTA_CACHE": "0",
            },
        )
        try:
            c_mid = threading.Event()
            pngs = [_make_fast_png(1920, 1080, seed=500 + i) for i in range(4)]
            res = [None] * 4
            b = threading.Barrier(4)

            def _worker(i: int):
                b.wait(timeout=5.0)
                try:
                    res[i] = pool2.encode(pngs[i], cancel=(c_mid if i == 1 else None))
                except srv.ClientGone:
                    res[i] = "cancelled"

            ths = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(4)]
            for th in ths:
                th.start()
            time.sleep(0.06)  # batch is now in-flight inside the 250ms GPU call
            t_c = time.perf_counter()
            c_mid.set()
            ths[1].join(timeout=2.0)
            wake_ms = (time.perf_counter() - t_c) * 1000.0
            for i in (0, 2, 3):
                ths[i].join(timeout=5.0)

            self.assertEqual(res[1], "cancelled")
            self.assertLess(wake_ms, 50.0, "in-flight cancel must not block on sibling GPU completion")
            for i in (0, 2, 3):
                self.assertIsInstance(res[i], tuple)
                self.assertEqual(res[i][1], 2040)
        finally:
            pool2.shutdown()

    def test_per_item_error_isolation_worker_failover_and_enc_fallback(self):
        # 1. Per-item corrupt image fails ONLY its own caller; 3 valid siblings in the same batch succeed!
        pool, _tr, _ = self._build_pool(
            devices=(0,),
            delay_s=0.01,
            env_overrides={"STRATA_VISION_BATCH_WINDOW_MS": "25", "STRATA_VISION_PATCH_DELTA_CACHE": "0"},
        )
        try:
            bad = b"\x89PNG\r\n\x1a\nCORRUPT"  # passes normalize() PNG magic check, fails encoder decode
            # Force our fake worker to recognize CORRUPT marker
            items = [
                _make_fast_png(1920, 1080, seed=601),
                b"\x89PNG\r\n\x1a\n" + b"\x00" * 10,  # missing IHDR -> ERR cannot read the image
                _make_fast_png(1920, 1080, seed=602),
                _make_fast_png(1920, 1080, seed=603),
            ]
            b = threading.Barrier(4)
            out = [None] * 4

            def _call(i: int):
                b.wait(timeout=5.0)
                try:
                    out[i] = pool.encode(items[i])
                except Exception as exc:  # noqa: BLE001
                    out[i] = exc

            ths = [threading.Thread(target=_call, args=(i,), daemon=True) for i in range(4)]
            for th in ths:
                th.start()
            for th in ths:
                th.join(timeout=5.0)

            self.assertIsInstance(out[1], ValueError)
            for i in (0, 2, 3):
                self.assertIsInstance(out[i], tuple)
                self.assertEqual(out[i][1], 2040)
        finally:
            pool.shutdown()

        # 2. Legacy ENC-only worker automatic fallback + 2-GPU failover on worker crash
        pool_fb, tr_fb, _ = self._build_pool(
            devices=(0, 2),
            delay_s=0.01,
            support_encb=False,
            env_overrides={"STRATA_VISION_BATCH_WINDOW_MS": "15", "STRATA_VISION_PATCH_DELTA_CACHE": "0"},
        )
        try:
            outs = pool_fb.encode_all([_make_fast_png(1920, 1080, seed=700 + i) for i in range(4)])
            self.assertEqual([t for _p, t in outs], [2040] * 4)
            self.assertGreaterEqual(pool_fb._agx_batch_delta.stats()["enc_fallback_batches"], 1)
            self.assertEqual(len(tr_fb["enc_calls"]), 4)
        finally:
            pool_fb.shutdown()

        pool_fo, _tr_fo, _ = self._build_pool(
            devices=(0, 2),
            delay_s=0.01,
            crash_first_batch_dev="0",
            env_overrides={"STRATA_VISION_BATCH_WINDOW_MS": "15", "STRATA_VISION_PATCH_DELTA_CACHE": "0"},
        )
        try:
            outs = pool_fo.encode_all([_make_fast_png(1920, 1080, seed=800 + i) for i in range(4)])
            self.assertEqual([t for _p, t in outs], [2040] * 4)
        finally:
            pool_fo.shutdown()

    def test_oversize_4k_image_never_starved_or_downscaled(self):
        # 4K = 8,160 tokens > max_tokens=4096: must dispatch solo immediately at full native 8,160 tokens!
        pool, _tr, _ = self._build_pool(
            devices=(0,),
            delay_s=0.01,
            env_overrides={
                "STRATA_VISION_BATCH_WINDOW_MS": "20",
                "STRATA_VISION_BATCH_MAX_TOKENS": "4096",
                "STRATA_VISION_PATCH_DELTA_CACHE": "0",
            },
        )
        try:
            png_4k = _make_fast_png(3840, 2160, seed=900)
            _p, n_tok = pool.encode(png_4k)
            self.assertEqual(n_tok, 8160, "4K must preserve 100% native 8,160 tokens with zero downscaling")
        finally:
            pool.shutdown()

    def test_shared_shm_slot_ref_survives_key1_lru_eviction(self):
        """Pixel-exact dedup sharing an SHM slot must refcount/clone so key1 eviction never breaks key2."""
        from serve.agx import vision_shm_ipc as vshm

        rgb = _make_ui_rgb(128, 96, seed=42)
        png_k1 = _encode_png_from_rgb(128, 96, bytes(rgb), zlib_level=1)
        png_k2 = _encode_png_from_rgb(128, 96, bytes(rgb), zlib_level=6)
        self.assertNotEqual(png_k1, png_k2)

        class _ShmEncbProc(_BatchPipeWorkerProc):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._rings: dict[str, vshm.VisionShmRing] = {}

            def _encode_one(self, img_name: str, out_name: str) -> str:
                raw = (self.work_dir / img_name).read_bytes()
                dims = vbd.probe_image_dimensions(raw)
                if dims is None:
                    return f"ERR cannot read the image {img_name}"
                w, h = dims
                nx = (w + 31) // 32
                ny = (h + 31) // 32
                n_tok = nx * ny
                flt = b"\x00\x00\x80\x3f" * (n_tok * 8)
                if vshm.is_shm_uri(out_name):
                    ring_spec, slot_idx, gen = vshm.parse_shm_uri(out_name)[0]
                    ring = self._rings.get(ring_spec)
                    if ring is None:
                        ring = vshm.VisionShmRing.attach(ring_spec)
                        self._rings[ring_spec] = ring
                    ring.write_slot(slot_idx, gen, flt, n_tok, nx, ny, 8)
                    return f"OK {n_tok} {nx} {ny} 2"
                return super()._encode_one(img_name, out_name)

            def close(self):
                for r in self._rings.values():
                    r.close(unlink=False)
                self._rings.clear()

        tracker = {"lock": threading.Lock(), "active": 0, "peak": 0, "encb_batches": [], "enc_calls": []}

        def fake_popen(what, args, **kwargs):
            env = kwargs.get("env") or {}
            cwd = Path(kwargs["cwd"])
            return _ShmEncbProc(cwd, str(env.get("CUDA_VISIBLE_DEVICES", "0")), 0.002, tracker, support_encb=True)

        base_env = {
            "STRATA_VISION_ZERO_DOWNSCALE": "1",
            "STRATA_VISION_DYNAMIC_BATCH": "1",
            "STRATA_VISION_BATCH_WINDOW_MS": "5",
            "STRATA_VISION_PATCH_DELTA_CACHE": "1",
            "STRATA_VISION_SHM_IPC": "1",
            "STRATA_VISION_SHM_SLOTS": "8",
            "STRATA_VISION_SHM_SLOT_MIB": "4",
        }
        vcfg = {"exe": "strata-vision", "mmproj": "mmproj.gguf", "model": "model.gguf", "gpu": True, "elastic": False, "max_tokens": 1024, "cache_max": 16}
        with mock.patch.dict(os.environ, base_env, clear=False), mock.patch.object(srv, "popen", side_effect=fake_popen):
            pool = vis_mod.VisionPool(
                vcfg,
                [0],
                worker_factory=srv.Vision,
                base_env=base_env,
                lazy=False,
                backend="cuda",
                settle_s=0.0,
                sleep_fn=lambda _: None,
                cancel_exc_cls=srv.ClientGone,
            )
            try:
                self.assertIsNotNone(pool._shm_ring)
                ref1, n1 = pool.encode(png_k1)
                self.assertIsInstance(ref1, vshm.ShmSlotRef)
                self.assertEqual(n1, 12)
                self.assertEqual(pool._shm_ring.cache_pin_count(ref1.slot_idx, ref1.generation), 1)

                # Same decoded pixels, different PNG compression -> pixel-exact dedup hit!
                ref2, n2 = pool.encode(png_k2)
                self.assertIsInstance(ref2, vshm.ShmSlotRef)
                self.assertIsNot(ref1, ref2)
                self.assertEqual((ref1.slot_idx, ref1.generation), (ref2.slot_idx, ref2.generation))
                self.assertEqual(n2, 12)
                self.assertEqual(pool._shm_ring.cache_pin_count(ref1.slot_idx, ref1.generation), 2)
                self.assertEqual(len(tracker["encb_batches"]), 1, "second PNG must hit pixel-exact dedup without re-encoding")

                # Evict key1 -> slot MUST stay alive and valid for key2!
                ref1.unlink(missing_ok=True)
                ref1.unlink(missing_ok=True)  # idempotent double-unlink must not steal key2's pin!
                self.assertEqual(pool._shm_ring.cache_pin_count(ref2.slot_idx, ref2.generation), 1)
                self.assertTrue(ref2.exists(), "key2 ShmSlotRef must remain valid after key1 eviction")

                # Binding key2 to a request descriptor must succeed without RuntimeError.
                desc = vshm.ShmBatchDescriptor(pool.dir, ref2.payload_bytes, srv.combined_embeddings_path, srv.write_temporary)
                desc.bind_slots([ref2])
                self.assertEqual(len(desc.read_bytes()), ref2.payload_bytes)
                desc.unlink(missing_ok=True)

                # Now evict key2 -> pin count reaches 0 and slot reclaims cleanly to SLOT_FREE.
                ref2.unlink(missing_ok=True)
                self.assertEqual(pool._shm_ring.cache_pin_count(ref2.slot_idx, ref2.generation), 0)
                self.assertEqual(pool._shm_ring.slot_state(ref2.slot_idx)["state"], vshm.SLOT_FREE)
            finally:
                pool.shutdown()

    def test_concurrent_2_worker_encb_small_4_slot_shm_ring_no_slot_theft_or_eviction_race(self):
        """Deterministic 2-worker ENCB stress test on a 4-slot SHM ring (reproduces Race #1 & Race #2 before fix)."""
        from serve.agx import vision_shm_ipc as vshm

        item0_ready = threading.Event()
        w1_entered_alloc = threading.Event()

        class _ShmRaceEncbProc(_BatchPipeWorkerProc):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._rings: dict[str, vshm.VisionShmRing] = {}

            def _encode_one(self, img_name: str, out_name: str) -> str:
                raw = (self.work_dir / img_name).read_bytes()
                dims = vbd.probe_image_dimensions(raw)
                if dims is None:
                    return f"ERR cannot read the image {img_name}"
                w, h = dims
                nx = (w + 31) // 32
                ny = (h + 31) // 32
                n_tok = nx * ny
                flt = b"\x00\x00\x80\x3f" * (n_tok * 8)
                if vshm.is_shm_uri(out_name):
                    ring_spec, slot_idx, gen = vshm.parse_shm_uri(out_name)[0]
                    ring = self._rings.get(ring_spec)
                    if ring is None:
                        ring = vshm.VisionShmRing.attach(ring_spec)
                        self._rings[ring_spec] = ring
                    ring.write_slot(slot_idx, gen, flt, n_tok, nx, ny, 8)
                    return f"OK {n_tok} {nx} {ny} 8"
                return super()._encode_one(img_name, out_name)

            def write(self, line: str):
                line = line.strip()
                if line.startswith("ENCB "):
                    parts = line.split()
                    k = int(parts[1])
                    pairs = [(parts[2 + 2 * i], parts[3 + 2 * i]) for i in range(k)]
                    with self.tracker["lock"]:
                        self.tracker["encb_batches"].append((self.device, k))
                    replies = []
                    for i, (img_n, out_n) in enumerate(pairs):
                        replies.append(self._encode_one(img_n, out_n))
                        # Deterministic Race #1 window: after item #0 transitions WRITING->READY,
                        # hold while items #1..#3 encode so the peer worker allocates from the full 4-slot ring.
                        if i == 0 and k >= 2 and vshm.is_shm_uri(out_n):
                            item0_ready.set()
                            w1_entered_alloc.wait(timeout=0.06)
                            time.sleep(0.015)
                    self._out_q.put(f"OKB {k}\n")
                    for r in replies:
                        self._out_q.put(r + "\n")
                    return
                super().write(line)

            def close(self):
                for r in self._rings.values():
                    r.close(unlink=False)
                self._rings.clear()

        tracker = {"lock": threading.Lock(), "active": 0, "peak": 0, "encb_batches": [], "enc_calls": []}

        def fake_popen(what, args, **kwargs):
            env = kwargs.get("env") or {}
            cwd = Path(kwargs["cwd"])
            return _ShmRaceEncbProc(cwd, str(env.get("CUDA_VISIBLE_DEVICES", "0")), 0.005, tracker, support_encb=True)

        base_env = {
            "STRATA_VISION_ZERO_DOWNSCALE": "1",
            "STRATA_VISION_DYNAMIC_BATCH": "1",
            "STRATA_VISION_BATCH_WINDOW_MS": "12",
            "STRATA_VISION_BATCH_MAX_IMAGES": "4",
            "STRATA_VISION_BATCH_MAX_TOKENS": "16384",
            "STRATA_VISION_PATCH_DELTA_CACHE": "0",
            "STRATA_VISION_SHM_IPC": "1",
            "STRATA_VISION_SHM_SLOTS": "4",
            "STRATA_VISION_SHM_SLOT_MIB": "4",
        }
        vcfg = {
            "exe": "strata-vision",
            "mmproj": "mmproj.gguf",
            "model": "model.gguf",
            "gpu": True,
            "elastic": False,
            "max_tokens": 1024,
            "cache_max": 64,
        }
        with mock.patch.dict(os.environ, base_env, clear=False), mock.patch.object(srv, "popen", side_effect=fake_popen):
            pool = vis_mod.VisionPool(
                vcfg,
                [0, 2],
                worker_factory=srv.Vision,
                base_env=base_env,
                lazy=False,
                backend="cuda",
                settle_s=0.0,
                sleep_fn=lambda _: None,
                cancel_exc_cls=srv.ClientGone,
            )
            try:
                self.assertIsNotNone(pool._shm_ring)
                self.assertEqual(pool._shm_ring.num_slots, 4)

                # Wrap _alloc_shm_slot to signal when the second worker probes the full 4-slot ring.
                orig_alloc = pool._agx_batch_delta._alloc_shm_slot

                def _signaling_alloc(ring):
                    res = orig_alloc(ring)
                    if item0_ready.is_set():
                        w1_entered_alloc.set()
                    return res

                pool._agx_batch_delta._alloc_shm_slot = _signaling_alloc

                # Phase A (Race #1): Wave 0 fills all 4 SHM slots on worker 0; right as item #0 becomes READY,
                # Wave 1 triggers worker 1 to allocate from the full 4-slot ring.
                wave0_imgs = [_make_fast_png(128, 96, seed=1000 + i) for i in range(4)]
                wave1_imgs = [_make_fast_png(128, 96, seed=2000 + i) for i in range(4)]
                wave_out: dict[str, list[tuple[object, int]]] = {}
                wave_err: list[BaseException] = []

                def _run_wave(name: str, imgs: list[bytes], wait_for_item0: bool):
                    try:
                        if wait_for_item0:
                            item0_ready.wait(timeout=2.0)
                        encoded = pool.encode_all(imgs)
                        # Exercise Race #2 window: brief pause before bind_slots() while peer worker allocates.
                        time.sleep(0.01)
                        total_sz = sum(srv.Path(p).stat().st_size for p, _ in encoded)
                        comb = srv.combined_embeddings_path(pool.dir, total_sz)
                        srv.write_temporary(comb, [p for p, _ in encoded])
                        try:
                            raw_bytes = comb.read_bytes()
                            self.assertGreater(len(raw_bytes), 0)
                        finally:
                            srv.Path(comb).unlink(missing_ok=True)
                        wave_out[name] = encoded
                    except BaseException as exc:  # noqa: BLE001
                        wave_err.append(exc)

                t0 = threading.Thread(target=_run_wave, args=("w0", wave0_imgs, False), daemon=True)
                t1 = threading.Thread(target=_run_wave, args=("w1", wave1_imgs, True), daemon=True)
                t0.start()
                t1.start()
                t0.join(timeout=10.0)
                t1.join(timeout=10.0)
                self.assertFalse(t0.is_alive())
                self.assertFalse(t1.is_alive())
                self.assertEqual(wave_err, [], f"unexpected concurrent ENCB error: {wave_err!r}")
                self.assertEqual(len(wave_out.get("w0", [])), 4)
                self.assertEqual(len(wave_out.get("w1", [])), 4)

                # Phase B (sustained multi-round 2-worker ENCB + bind_slots stress on the 4-slot ring):
                stress_errs: list[BaseException] = []
                barrier = threading.Barrier(2)

                def _stress_worker(wid: int):
                    try:
                        barrier.wait(timeout=5.0)
                        for rnd in range(3):
                            imgs = [_make_fast_png(128, 96, seed=3000 + wid * 100 + rnd * 10 + j) for j in range(4)]
                            encoded = pool.encode_all(imgs)
                            self.assertEqual([tok for _p, tok in encoded], [12] * 4)
                            time.sleep(0.005)
                            total_sz = sum(srv.Path(p).stat().st_size for p, _ in encoded)
                            comb = srv.combined_embeddings_path(pool.dir, total_sz)
                            srv.write_temporary(comb, [p for p, _ in encoded])
                            try:
                                self.assertGreater(len(comb.read_bytes()), 0)
                            finally:
                                srv.Path(comb).unlink(missing_ok=True)
                    except BaseException as exc:  # noqa: BLE001
                        stress_errs.append(exc)

                st0 = threading.Thread(target=_stress_worker, args=(0,), daemon=True)
                st1 = threading.Thread(target=_stress_worker, args=(1,), daemon=True)
                st0.start()
                st1.start()
                st0.join(timeout=15.0)
                st1.join(timeout=15.0)
                self.assertFalse(st0.is_alive())
                self.assertFalse(st1.is_alive())
                self.assertEqual(stress_errs, [], f"unexpected stress error: {stress_errs!r}")

                # Zero leaked owner_leases across the ring once all requests have unbound!
                for idx in range(pool._shm_ring.num_slots):
                    st = pool._shm_ring.slot_state(idx)
                    self.assertEqual(st["owner_leases"], 0, f"slot {idx} leaked owner_leases: {st}")
                    self.assertEqual(st["readers_active"], 0, f"slot {idx} leaked readers_active: {st}")
            finally:
                pool.shutdown()


if __name__ == "__main__":
    unittest.main()
