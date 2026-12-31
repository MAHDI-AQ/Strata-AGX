"""Unit & concurrency tests for Full-Resolution GPU Vision & Zero-Drain Multi-Agent Serving:

  1. 100% native pixel fidelity (`STRATA_VISION_ZERO_DOWNSCALE=1`, lossless PNG pass-through,
     1080p/1440p/4K max_tokens preservation, GPU force & persistent warm workers, forbid CPU fallback).
  2. Real `serve.server.Vision` <-> `serve.vision.VisionPool` multi-GPU worker compatibility
     (`work_dir`, `encode_bytes_to`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, Anti-Xid teardown).
  3. Stage 1 out-of-lock async concurrent GPU encoding (`STRATA_VISION_ASYNC_ENCODE=1`):
     12 concurrent PNG uploads encode in parallel across GPU VisionPool workers while `Service.fifo`
     and `StrataEngine.ctl` stay locked; SHA-256 LRU cache hits in ~0 ms + single-flight dedup +
     configurable `STRATA_VISION_CACHE_MAX`.
  4. Stage 2 zero-drain trunk conditioning (`STRATA_VISION_ZERO_DRAIN_LORA` = `keep_lora`,
     `prefill_only`, `fast_d2d`): 12 concurrent vision requests admit via `BGENI` alongside active
     coding slots with zero slot drain (`_image_draining == 0`) and clean wire framing.

Run:
    python -m pytest terminal/serve/test_agx_vision_fullres_and_concurrency.py -v
"""
from __future__ import annotations

import collections
import hashlib
import os
import queue
import struct
import sys
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import server as srv  # noqa: E402
from serve import vision as vis_mod  # noqa: E402
from serve.agx import lora_api, vision_lazy  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402


def _make_lossless_png(width: int, height: int, *, seed: int = 0) -> bytes:
    """Create a valid, deterministic lossless RGB PNG with a 1-pixel micro-text canary header."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type 0 (None)
        if y < 4:
            # 1-pixel alternating high-contrast vertical micro-stems
            for x in range(width):
                v = 255 if ((x + seed) & 1) == 0 else 0
                rows.extend((v, 255 - v if (y & 1) else v, (seed + x + y) & 0xFF))
        else:
            # Fast uniform patterned scanline with unique seed marker on first pixels
            row = bytearray(width * 3)
            row[0] = seed & 0xFF
            row[1] = y & 0xFF
            row[2] = (seed ^ y) & 0xFF
            rows.extend(row)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=1)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _png_dimensions(png: bytes) -> tuple[int, int]:
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert png[12:16] == b"IHDR"
    w, h = struct.unpack(">II", png[16:24])
    return w, h


class _PipeWorkerProc:
    """Simulated `strata-vision` subprocess speaking `READY` / `ENC` / `OK` / `QUIT`."""

    def __init__(self, work_dir: Path, device: str, delay_s: float, tracker: dict):
        self.work_dir = work_dir
        self.device = device
        self.delay_s = delay_s
        self.tracker = tracker
        self.alive = True
        self.returncode = None
        self._out_q: queue.Queue[str] = queue.Queue()
        self._out_q.put("READY 2048 own\n")
        self.stdin = self
        self.stdout = self

    def poll(self):
        return None if self.alive else (0 if self.returncode is None else self.returncode)

    def write(self, line: str):
        line = line.strip()
        if line == "QUIT":
            self.alive = False
            self.returncode = 0
            self._out_q.put("")
            return
        if line.startswith("ENC "):
            _, img_name, out_name = line.split()
            img_path = self.work_dir / img_name
            raw = img_path.read_bytes()
            w, h = _png_dimensions(raw)
            # Exact Qwen4 align=32 ceil token count (zero downscale).
            nx = (w + 31) // 32
            ny = (h + 31) // 32
            n_tokens = nx * ny
            with self.tracker["lock"]:
                self.tracker["active"] += 1
                self.tracker["peak"] = max(self.tracker["peak"], self.tracker["active"])
                self.tracker["calls"].append((self.device, img_name, w, h, n_tokens))
            try:
                if self.delay_s > 0:
                    time.sleep(self.delay_s)
                # Write deterministic SVE1 payload keyed by sha256 of raw PNG bytes.
                digest = hashlib.sha256(raw).digest()
                hdr = struct.pack("<5i", 0x31455653, n_tokens, nx, ny, 8)
                (self.work_dir / out_name).write_bytes(hdr + digest)
            finally:
                with self.tracker["lock"]:
                    self.tracker["active"] -= 1
            self._out_q.put(f"OK {n_tokens} {nx} {ny} 12\n")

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


class TestZeroDownscaleAndGpuConfig(unittest.TestCase):
    def test_lossless_png_1080p_and_1440p_pass_through_unchanged(self):
        png_1080 = _make_lossless_png(1920, 1080, seed=1)
        png_1440 = _make_lossless_png(2560, 1440, seed=2)
        out_1080 = srv.Vision.normalize(png_1080)
        out_1440 = srv.Vision.normalize(png_1440)
        self.assertIs(out_1080, png_1080, "1080p PNG must pass through byte-for-byte unchanged")
        self.assertIs(out_1440, png_1440, "1440p PNG must pass through byte-for-byte unchanged")
        self.assertEqual(_png_dimensions(out_1080), (1920, 1080))
        self.assertEqual(_png_dimensions(out_1440), (2560, 1440))

    def test_zero_downscale_gpu_force_and_persistent_env_wiring(self):
        cfg = {
            "backend": "cuda",
            "vision": {
                "exe": "strata-vision",
                "mmproj": "mmproj.gguf",
                "model": "model.gguf",
                "gpu": False,
                "threads": 16,
                "max_tokens": 2048,
                "elastic": True,
            },
            "args": [],
            "env": {
                "STRATA_VISION_ZERO_DOWNSCALE": "1",
                "STRATA_VISION_GPU_FORCE": "1",
                "STRATA_VISION_PERSISTENT": "1",
                "STRATA_VISION_FORBID_CPU": "1",
                "STRATA_VISION_GPU_DEVS": "0,2",
                "STRATA_VISION_LAZY": "1",
            },
        }
        with mock.patch.dict(os.environ, {}, clear=True):
            out = vision_lazy.apply_vision_lazy_env(cfg)
            self.assertIs(out, cfg)
            vis = cfg["vision"]
            self.assertIs(vis["gpu"], True)
            self.assertIs(vis["elastic"], False, "STRATA_VISION_PERSISTENT=1 must keep warm persistent workers")
            self.assertIs(vis["forbid_cpu_fallback"], True)
            self.assertEqual(vis["cuda_devices"], [0, 2])
            self.assertGreaterEqual(vis["max_tokens"], 8192)
            self.assertEqual(vis["env"]["STRATA_VISION_ZERO_DOWNSCALE"], "1")
            self.assertEqual(vis["env"]["STRATA_VIT_SCORES"], "64")
            argv = srv.Vision.reader_args(vis)
            self.assertIn("--gpu", argv)
            self.assertIn("--max-tokens", argv)
            self.assertEqual(argv[argv.index("--max-tokens") + 1], "8192")

    def test_forbid_cpu_fallback_fails_loudly_instead_of_silently_running_cpu(self):
        vcfg = {
            "exe": "strata-vision",
            "mmproj": "mmproj.gguf",
            "model": "model.gguf",
            "gpu": True,
            "forbid_cpu_fallback": True,
        }
        with mock.patch.object(srv, "popen", side_effect=OSError("gpu context failed")):
            # Must raise SystemExit so server.py's `except (RuntimeError, OSError):` cannot degrade to text-only.
            with self.assertRaises(SystemExit):
                srv.Vision(vcfg, log=None, env={}, lazy=False)

    def test_forbid_cpu_rejects_non_gpu_config_without_gpu_force(self):
        cfg = {
            "vision": {"exe": "strata-vision", "mmproj": "m.gguf", "model": "model.gguf", "gpu": False},
            "env": {"STRATA_VISION_FORBID_CPU": "1"},
        }
        with mock.patch.dict(os.environ, {"STRATA_VISION_FORBID_CPU": "1"}, clear=False):
            os.environ.pop("STRATA_VISION_GPU_FORCE", None)
            with self.assertRaises(SystemExit):
                srv.apply_vision_lazy_env(cfg)

    def test_vision_pool_is_image_format_error_protects_healthy_workers(self):
        self.assertTrue(srv.vision_pool_api.VisionPool._is_image_format_error(ValueError("picture is over the limit of 8192")))
        self.assertTrue(srv.vision_pool_api.VisionPool._is_image_format_error(ValueError("the image could not be preprocessed (bad png)")))
        self.assertFalse(srv.vision_pool_api.VisionPool._is_image_format_error(RuntimeError("CUDA out of memory")))

    def test_async_encode_does_not_bypass_elastic_and_blocks_idle_down_while_active(self):
        from serve.agx import vision_lazy

        tok = srv.ByteTokenizer()
        eng = srv.MockEngine(tok, "ok", max_context=16384)
        svc = srv.Service(eng, tok, ChatTemplate(SERVE_DIR / "chat_template.jinja"))

        class _ElasticVis:
            elastic = True
            elastic_idle_s = 1.0
            elastic_mib = 1024

            def alive(self):
                return True

            def unload(self):
                raise AssertionError("should not unload while _active_vision_encodes > 0")

        svc.vision = _ElasticVis()
        svc.last_image_at = 0.0
        with mock.patch.dict(os.environ, {"STRATA_VISION_ASYNC_ENCODE": "1"}, clear=False):
            # Must NOT bypass fifo when elastic=True.
            svc._active_vision_encodes = 1
            self.assertEqual(svc._vision_idle_down(force=True), "busy")
            svc._active_vision_encodes = 0
            # Verify real Service._prepare wrapper does NOT bypass fifo when elastic=True.
            vision_lazy._ASYNC_VISION_TLS.bypass_turn = False
            seen = {"bypass": None}
            with svc._turn(threading.Event()):
                seen["bypass"] = bool(getattr(vision_lazy._ASYNC_VISION_TLS, "bypass_turn", False))
            self.assertFalse(seen["bypass"])
            # Also verify calling real svc._prepare with empty messages leaves _active_vision_encodes == 0
            # and never sets bypass_turn when elastic=True.
            svc._active_vision_encodes = 0
            svc._prepare([{"role": "user", "content": "hi"}], None, {"enable_thinking": False}, 8, None, {}, threading.Event(), None)
            self.assertEqual(svc._active_vision_encodes, 0)
            self.assertFalse(bool(getattr(vision_lazy._ASYNC_VISION_TLS, "bypass_turn", False)))
            # And verify a direct call to _agx_turn under a simulated bypass_turn=True for elastic=True
            # STILL acquires fifo when calling _vision_up fallback.
            class _DeadElasticVis(_ElasticVis):
                def alive(self):
                    return False

                def restart(self):
                    self.restarted_under_fifo = not svc.fifo.acquire(blocking=False)
                    if not self.restarted_under_fifo:
                        svc.fifo.release()

            dead_v = _DeadElasticVis()
            svc.vision = dead_v
            vision_lazy._ASYNC_VISION_TLS.bypass_turn = True
            try:
                svc._vision_up()
            finally:
                vision_lazy._ASYNC_VISION_TLS.bypass_turn = False
            self.assertTrue(dead_v.restarted_under_fifo)


class TestRealVisionPoolAndAsyncOutOfLockEncoding(unittest.TestCase):
    def _build_real_vision_pool(self, devices=(0, 2), delay_by_dev=None, cache_max=256):
        delay_by_dev = delay_by_dev or {}
        tracker = {"lock": threading.Lock(), "active": 0, "peak": 0, "calls": [], "envs": []}
        sleeps: list[float] = []

        def fake_popen(what, args, **kwargs):
            env = kwargs.get("env") or {}
            cwd = Path(kwargs["cwd"])
            dev = str(env.get("CUDA_VISIBLE_DEVICES", "0"))
            with tracker["lock"]:
                tracker["envs"].append(dict(env))
            return _PipeWorkerProc(cwd, dev, float(delay_by_dev.get(dev, 0.04)), tracker)

        vcfg = {
            "exe": "strata-vision",
            "mmproj": "mmproj.gguf",
            "model": "model.gguf",
            "gpu": True,
            "elastic": False,
            "max_tokens": 8192,
            "cache_max": cache_max,
            "env": {"STRATA_VISION_ZERO_DOWNSCALE": "1"},
        }
        with mock.patch.object(srv, "popen", side_effect=fake_popen):
            pool = vis_mod.VisionPool(
                vcfg,
                list(devices),
                worker_factory=srv.Vision,
                base_env={},
                lazy=False,
                backend="cuda",
                settle_s=0.05,
                sleep_fn=sleeps.append,
                cancel_exc_cls=srv.ClientGone,
            )
        return pool, tracker, sleeps

    def test_real_vision_workers_pin_pci_bus_id_and_anti_xid_shutdown(self):
        pool, tracker, sleeps = self._build_real_vision_pool(devices=(0, 2), delay_by_dev={"0": 0.0, "2": 0.0})
        try:
            self.assertEqual(len(pool.workers), 2)
            self.assertTrue(all(isinstance(w, srv.Vision) for w in pool.workers))
            self.assertTrue(all(w.dir == pool.dir for w in pool.workers))
            self.assertTrue(all(not getattr(w, "_owns_dir", True) for w in pool.workers))
            devs_seen = [e.get("CUDA_VISIBLE_DEVICES") for e in tracker["envs"]]
            orders_seen = [e.get("CUDA_DEVICE_ORDER") for e in tracker["envs"]]
            zds_seen = [e.get("STRATA_VISION_ZERO_DOWNSCALE") for e in tracker["envs"]]
            self.assertEqual(devs_seen, ["0", "2"])
            self.assertEqual(orders_seen, ["PCI_BUS_ID", "PCI_BUS_ID"])
            self.assertEqual(zds_seen, ["1", "1"])

            # Verify 1080p and 1440p encode end-to-end with native token counts (2,040 and 3,600).
            p1080, n1080 = pool.encode(_make_lossless_png(1920, 1080, seed=10))
            p1440, n1440 = pool.encode(_make_lossless_png(2560, 1440, seed=11))
            self.assertEqual(n1080, 2040)
            self.assertEqual(n1440, 3600)
            self.assertTrue(p1080.is_file() and p1440.is_file())
            work_dir = pool.dir
        finally:
            pool.shutdown()

        self.assertEqual(sleeps, [0.05], "Anti-Xid shutdown must settle after closing GPU vision workers")
        self.assertFalse(work_dir.exists(), "VisionPool.shutdown must remove shared work_dir")
        self.assertFalse(pool.alive())

    def test_12_concurrent_async_uploads_run_out_of_fifo_and_ctl_locks_with_lru_dedup(self):
        # Asymmetric worker latency (GPU 0 slower than GPU 2) also verifies work-stealing dispatch!
        pool, tracker, _ = self._build_real_vision_pool(
            devices=(0, 2),
            delay_by_dev={"0": 0.08, "2": 0.03},
            cache_max=128,
        )
        tok = srv.ByteTokenizer()
        eng = srv.MockEngine(tok, "ok", max_context=131072)
        eng.ctl = threading.Lock()
        svc = srv.Service(eng, tok, ChatTemplate(SERVE_DIR / "chat_template.jinja"), vision=pool)

        # Build 6 unique screenshots + 6 duplicate HUD screenshots (12 concurrent agents total).
        unique_pngs = [_make_lossless_png(1920, 1080 if i % 2 == 0 else 1440, seed=100 + i) for i in range(6)]
        # Make indices 1, 3, 5 actually 2560x1440
        unique_pngs = [
            _make_lossless_png(1920, 1080, seed=100 + i) if i % 2 == 0 else _make_lossless_png(2560, 1440, seed=100 + i)
            for i in range(6)
        ]
        batch_pngs = unique_pngs + [unique_pngs[0], unique_pngs[1], unique_pngs[0], unique_pngs[2], unique_pngs[0], unique_pngs[1]]
        assert len(batch_pngs) == 12

        import base64
        batch_urls = ["data:image/png;base64," + base64.b64encode(p).decode("ascii") for p in batch_pngs]

        results: list[tuple[int, int] | None] = [None] * 12
        errors: list[BaseException] = []
        barrier = threading.Barrier(12)

        def _agent(idx: int):
            try:
                msgs = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"inspect screen {idx}"},
                            {"type": "image", "source": batch_urls[idx]},
                        ],
                    }
                ]
                barrier.wait(timeout=5.0)
                ids, _th, _mn = svc.prepare(msgs, None, {"enable_thinking": False}, 64, cancel=threading.Event())
                emb_path = svc.embeddings.path
                self.assertIsNotNone(emb_path)
                self.assertTrue(emb_path.is_file())
                pad_id = tok.encode("<|image_pad|>", parse_special=True)[0]
                n_pads = sum(1 for t in ids if t == pad_id)
                results[idx] = (n_pads, emb_path.stat().st_size)
                svc.drop_embeddings()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        # Hold BOTH Service.fifo AND engine.ctl LOCKED across the entire 12-agent concurrent burst!
        try:
            with mock.patch.dict(os.environ, {"STRATA_VISION_ASYNC_ENCODE": "1"}, clear=False), \
                    svc.fifo, eng.ctl:
                t0 = time.monotonic()
                threads = [threading.Thread(target=_agent, args=(i,), daemon=True) for i in range(12)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=8.0)
                    self.assertFalse(th.is_alive(), "concurrent async vision prepare deadlocked on fifo/ctl!")
                elapsed_s = time.monotonic() - t0

                # Warm cache follow-up: repeated HUD screenshot hits SHA-256 LRU cache in ~0 ms!
                t_hit0 = time.monotonic()
                _, tok_hit = pool.encode(unique_pngs[0])
                hit_ms = (time.monotonic() - t_hit0) * 1000.0
        finally:
            pool.shutdown()

        self.assertEqual(errors, [])
        # 6 unique images encoded ONCE each despite 12 concurrent uploads (6 dedup/cache hits)!
        self.assertEqual(len(tracker["calls"]), 6, f"expected 6 unique encodes, got {len(tracker['calls'])}")
        self.assertEqual(tracker["peak"], 2, "2 GPU VisionPool workers must execute concurrently in parallel")
        self.assertEqual(tok_hit, 2040)
        self.assertLess(hit_ms, 20.0, f"LRU cache hit should be ~0 ms, took {hit_ms:.1f} ms")
        self.assertLess(elapsed_s, 1.5, f"12 concurrent encodes took too long ({elapsed_s:.2f}s)")
        for idx, res in enumerate(results):
            self.assertIsNotNone(res)
            want_toks = 2040 if _png_dimensions(batch_pngs[idx]) == (1920, 1080) else 3600
            self.assertEqual(res[0], want_toks)
        stats = pool.cache_stats()
        self.assertEqual(stats["capacity"], 128)
        self.assertEqual(stats["misses"], 6)
        self.assertGreaterEqual(stats["hits"], 7)  # 6 duplicate agents + 1 warm check

    def test_configurable_lru_cache_retains_more_than_64_entries(self):
        pool, tracker, _ = self._build_real_vision_pool(devices=(0, 2), delay_by_dev={"0": 0.0, "2": 0.0}, cache_max=96)
        try:
            for i in range(80):
                pool.encode(_make_lossless_png(64, 64, seed=i))
            self.assertEqual(len(pool.cache), 80, "cache_max=96 must retain all 80 unique images without thrashing at 64")
            before = len(tracker["calls"])
            for i in range(80):
                pool.encode(_make_lossless_png(64, 64, seed=i))
            self.assertEqual(len(tracker["calls"]), before, "all 80 cached images must hit LRU without re-encoding")
        finally:
            pool.shutdown()


class TestZeroDrainTrunkConditioningModes(unittest.TestCase):
    def _make_batched_eng(self, n_slots=24, busy_coding_slots=12):
        eng = srv.StrataEngine.__new__(srv.StrataEngine)
        eng._agx_lora_default_scale = 0.5
        eng.batch = n_slots
        eng.slot_groups = 4
        eng.slot_cv = threading.Condition()
        eng.slot_busy = [i < busy_coding_slots for i in range(n_slots)]
        eng.slot_claims = set(range(busy_coding_slots))
        eng.slot_order = list(range(n_slots))
        eng.slot_held = [[1, 2] if i < busy_coding_slots else [] for i in range(n_slots)]
        eng.slot_held_crc = [0] * n_slots
        eng.slot_last_len = [2 if i < busy_coding_slots else 0 for i in range(n_slots)]
        eng.slot_live = [{"state": "decoding"} if i < busy_coding_slots else None for i in range(n_slots)]
        eng.slot_used = [0.0] * n_slots
        eng.slot_q = [queue.Queue() for _ in range(n_slots)]
        eng.waiting = 0
        eng.wait_lens = []
        eng.arrivals = collections.deque(maxlen=64)
        eng.admitting = 0
        eng._pre_admit = 0
        eng._admit_tickets = []
        eng.ctl_epoch = 0
        eng.ctl = threading.Lock()
        eng._ctl_owner = None
        eng._ctl_fifo_q = collections.deque()
        eng._ctl_held = False
        eng._ctl_erred = False
        eng._image_draining = 0
        eng.starting = False
        eng.ended = False
        eng.closing = False
        eng.gen = 1
        eng.lines = queue.Queue()
        eng.nvme_lines = queue.Queue()
        eng.info = {}
        eng.last = None
        eng.env = {}
        eng.SLOT_PREFIX_MIN = 2
        eng.SLOT0_PREFIX_MAX = 2
        eng.SIDE_REQUEST_MIN = 4096
        eng.OWN_SLOT_WAIT_S = 1.0
        eng.alive = lambda: True
        eng.drafter_in_slot_zero = lambda: False
        eng.pen_from_key = lambda orig_len, cur_len: ""
        eng._turn_in_slot = lambda prompt: False
        eng._release_preslot = lambda cancel: None
        eng._release_base_singleflight = lambda *_a, **_kw: None
        eng._done_finish = lambda: "stop"
        eng._reap_orphan_slots = lambda: None
        eng._send_for = lambda born, cmd: None
        eng._drain_control = lambda *_a, **_kw: "DONE stop"
        eng._quarantine_control = lambda *_a, **_kw: None
        eng._apply_bdone = lambda f: setattr(eng, "last", {"finish": f[3] if len(f) > 3 else "stop"})
        eng._raise_if_closed_under = lambda *_a, **_kw: None
        eng._release_slot_when_done = lambda slot, stream, born: None
        # Simulate NVMe opts active so we prove BGENI never appends nvme_opts after embeddings!
        eng._nvme_ipc_opts = lambda *_a, **_kw: " base_save=1"
        eng.sent = []
        eng.sent_lock = threading.Lock()
        last_slot = {"slot": -1}

        def _send(cmd: str):
            with eng.sent_lock:
                eng.sent.append(cmd)
            parts = cmd.split()
            self.assertEqual(parts[0], "BGENI", f"expected zero-drain BGENI, got {cmd!r}")
            slot = int(parts[1])
            last_slot["slot"] = slot
            # Verify coding slots [0..busy_coding_slots) are STILL busy (zero coding drain!)
            self.assertTrue(all(eng.slot_busy[i] for i in range(busy_coding_slots)), "active coding slots were drained!")
            self.assertEqual(eng._image_draining, 0, "_image_draining must stay 0 in zero-drain mode")
            # Verify framing: embeddings file immediately precedes comma-separated token IDs (no nvme_opts after emb!)
            self.assertNotIn("base_save=1", parts[-2:])
            self.assertTrue(parts[-1].replace(",", "").isdigit(), f"malformed BGENI tail: {cmd!r}")
            eng.slot_q[slot].put(f"BT {slot} 99")
            eng.slot_q[slot].put(f"BDONE {slot} 1 stop")

        def _control(cancel, arrived, want_lp=False, lines_q=None, on_quiet=None, on_progress=None):
            eng._ctl_result = (last_slot["slot"], True)
            eng.last = {"finish": "stop", "reused": 0, "generated": 1}
            yield None

        eng._send = _send
        eng._control = _control
        return eng

    def test_keep_lora_and_prefill_only_and_fast_d2d_admit_12_vision_beside_12_coding_with_zero_drain(self):
        for mode, expect_scale in (("keep_lora", "lora_scale=0.5"), ("prefill_only", "lora_scale=0.0"), ("fast_d2d", "lora_scale=0.0")):
            with self.subTest(mode=mode), mock.patch.dict(
                os.environ,
                {"STRATA_VISION_ZERO_DRAIN_LORA": mode, "STRATA_PARALLEL_SOLO": "0"},
                clear=True,
            ):
                eng = self._make_batched_eng(n_slots=24, busy_coding_slots=12)
                # Confirm predicate truth table
                eff_scale = lora_api.resolve_request_lora_scale(
                    {"temperature": 0},
                    embeddings="emb.sve",
                    default_scale=0.5,
                )
                want_f = 0.5 if mode == "keep_lora" else 0.0
                self.assertAlmostEqual(eff_scale, want_f)
                self.assertFalse(
                    lora_api.needs_exclusive_lora_solo(eng, {"lora_scale": eff_scale}, embeddings="emb.sve"),
                    f"mode={mode} must NOT require exclusive solo drain",
                )
                # Text-only explicit custom scale (0.25) MUST still require exclusive solo drain for safety!
                self.assertTrue(
                    lora_api.needs_exclusive_lora_solo(eng, {"lora_scale": 0.25}, embeddings=None),
                    "non-default text-only override must keep drain safety",
                )

                barrier = threading.Barrier(12)
                errors: list[BaseException] = []
                outs: list[list[int]] = [[] for _ in range(12)]

                def _vis_req(idx: int):
                    try:
                        barrier.wait(timeout=5.0)
                        gen = eng.generate_batched(
                            [10, 20, 30],
                            8,
                            {"temperature": 0, "lora_scale": eff_scale},
                            threading.Event(),
                            embeddings=f"/dev/shm/req-{idx}.sve",
                        )
                        outs[idx] = [t for t in gen if t is not None]
                    except BaseException as exc:  # noqa: BLE001
                        errors.append(exc)

                threads = [threading.Thread(target=_vis_req, args=(i,), daemon=True) for i in range(12)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=5.0)
                    self.assertFalse(th.is_alive())

                self.assertEqual(errors, [])
                self.assertTrue(all(o == [99] for o in outs))
                self.assertEqual(len(eng.sent), 12)
                for cmd in eng.sent:
                    self.assertTrue(cmd.startswith("BGENI "), cmd)
                    self.assertIn(expect_scale, cmd, f"mode={mode} must keep {expect_scale} on BGENI wire: {cmd}")
                # All 12 coding slots remained active undisturbed the entire time!
                self.assertTrue(all(eng.slot_busy[i] for i in range(12)))
                self.assertFalse(any(eng.slot_busy[i] for i in range(12, 24)))
                self.assertEqual(eng._image_draining, 0)

    def test_custom_vision_lora_scale_env_and_default_off_backward_compat(self):
        eng = SimpleNamespace(_agx_lora_default_scale=0.5, spawn=None)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(lora_api.vision_zero_drain_mode(), "off")
            self.assertEqual(lora_api.resolve_request_lora_scale({}, embeddings="x.sve", default_scale=0.5), 0.0)
            self.assertTrue(lora_api.needs_exclusive_lora_solo(eng, {"lora_scale": 0.0}, embeddings="x.sve"))
        with mock.patch.dict(os.environ, {"STRATA_VISION_LORA_SCALE": "0.5"}, clear=True):
            self.assertEqual(lora_api.resolve_request_lora_scale({}, embeddings="x.sve", default_scale=0.5), 0.5)
            self.assertFalse(lora_api.needs_exclusive_lora_solo(eng, {"lora_scale": 0.5}, embeddings="x.sve"))
            # Must NOT strip lora_scale=0.5 when embeddings is present!
            wire = lora_api.strip_default_lora_scale_for_wire(eng, {"temperature": 0, "lora_scale": 0.5}, embeddings="x.sve")
            self.assertEqual(wire.get("lora_scale"), 0.5)
            # Text-only default scale still stripped cleanly for BADMIT cohort eligibility!
            wire_txt = lora_api.strip_default_lora_scale_for_wire(eng, {"temperature": 0, "lora_scale": 0.5}, embeddings=None)
            self.assertNotIn("lora_scale", wire_txt)


class TestVisionBatchCoalesceAndHygiene(unittest.TestCase):
    def test_skip_py_crc_and_prewarm_fhd_env_propagation_and_default_off(self):
        from serve.agx import vision_batch_delta as vbd
        from serve.agx import vision_lazy as vl

        # Default OFF: neither propagates anything when env is empty.
        with mock.patch.dict(os.environ, {}, clear=True):
            nv = {"gpu": True}
            self.assertFalse(vbd.propagate_vision_batch_delta_env(nv))
            self.assertFalse(vl.propagate_vision_pipeline_env(nv))
            self.assertNotIn("env", nv)

        # Opt-in STRATA_VISION_SHM_SKIP_PY_CRC=1 propagates even when dynamic_batch is OFF!
        with mock.patch.dict(os.environ, {"STRATA_VISION_SHM_SKIP_PY_CRC": "1"}, clear=True):
            nv = {"gpu": True}
            self.assertTrue(vbd.propagate_vision_batch_delta_env(nv))
            self.assertEqual(nv["env"]["STRATA_VISION_SHM_SKIP_PY_CRC"], "1")

        # Opt-in STRATA_VISION_PREWARM_FHD=1 propagates cleanly without clobbering existing overrides!
        with mock.patch.dict(os.environ, {"STRATA_VISION_PREWARM_FHD": "1"}, clear=True):
            nv = {"gpu": True}
            self.assertTrue(vl.propagate_vision_pipeline_env(nv))
            self.assertEqual(nv["env"]["STRATA_VISION_PREWARM_FHD"], "1")

    def test_pool_encode_to_shm_honors_skip_py_crc(self):
        from serve.agx import vision_shm_ipc as vshm

        seen_verify_flags: list[bool] = []

        class _FakeRing:
            ring_spec = "test"

            def allocate_slot(self, run_gc_on_full: bool = True):
                return SimpleNamespace(slot_idx=0, generation=1, uri="shm://test/0/1")

            def verify_slot_ready(self, slot_idx: int, generation: int, verify_payload_crc: bool = True):
                seen_verify_flags.append(bool(verify_payload_crc))
                return {"payload_bytes": 4096}

            def pin_cache(self, slot_idx: int, generation: int):
                return None

            def release_aborted_write(self, slot_idx: int, generation: int):
                return None

        worker_slot = SimpleNamespace(
            worker=SimpleNamespace(encode_bytes_to=lambda data, name, uri: 2040)
        )
        # Default (unset): verify_payload_crc MUST be True!
        pool_default = SimpleNamespace(
            _shm_ring=_FakeRing(),
            _base_env={"STRATA_VISION_SHM_IPC": "1"},
            cache_lock=threading.Lock(),
            cache={},
        )
        with mock.patch.dict(os.environ, {}, clear=True):
            res = vshm.pool_encode_to_shm(pool_default, worker_slot, b"png", "k1", "img1.png")
            self.assertIsNotNone(res)
            self.assertEqual(res[1], 2040)

        # Opt-in STRATA_VISION_SHM_SKIP_PY_CRC=1: verify_payload_crc MUST be False!
        pool_skip = SimpleNamespace(
            _shm_ring=_FakeRing(),
            _base_env={"STRATA_VISION_SHM_IPC": "1", "STRATA_VISION_SHM_SKIP_PY_CRC": "1"},
            cache_lock=threading.Lock(),
            cache={},
        )
        with mock.patch.dict(os.environ, {}, clear=True):
            res2 = vshm.pool_encode_to_shm(pool_skip, worker_slot, b"png", "k2", "img2.png")
            self.assertIsNotNone(res2)
            self.assertEqual(res2[1], 2040)

        self.assertEqual(seen_verify_flags, [True, False])

    def test_vision_gpu_devs_0_2_and_pci_exclusion_intact(self):
        from serve import vision as vis_mod

        fake_smi = lambda *_a, **_kw: (
            "0, 00000000:01:00.0\n"
            "1, 00000000:02:00.0\n"
            "2, 00000000:03:00.0\n"
            "3, 00000000:04:00.0\n"
        )
        devs = vis_mod.parse_vision_gpu_devs(
            "0,1,2",
            exclude_pci_raw="0000:02:00.0",
            smi_runner=fake_smi,
        )
        self.assertEqual(devs, [0, 2], "0000:02:00.0 (excluded GPU) must remain strictly excluded from VisionPool")

        # Thread-safe in-flight counter cleans up on exception.
        before = vis_mod.vision_inflight_count()
        try:
            with vis_mod.vision_inflight_scope():
                self.assertEqual(vis_mod.vision_inflight_count(), before + 1)
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        self.assertEqual(vis_mod.vision_inflight_count(), before)

    def test_badmit_vision_coalesce_batches_concurrent_vis12_but_zero_waits_lone_vis1(self):
        from serve import vision as vis_mod
        from serve.agx import badmit as badmit_mod

        def _make_ticket(idx: int):
            cancel = threading.Event()
            return SimpleNamespace(
                state="waiting",
                cancel=cancel,
                prompt=[10 + idx] * 2048,
                prompt_arr=None,
                plen=2048,
                embeddings=f"shm://ring/{idx}/1",
                max_new=96,
                opts=" temperature=0",
                session_id=None,
                entry=(0, time.monotonic(), 2048, 0, cancel),
                slot=None,
                pfx=0,
                held_crc=0,
                delta_prev_len=0,
                delta_prev_crc=None,
                done=threading.Event(),
                outcome=None,
            )

        def _make_eng():
            eng = srv.StrataEngine.__new__(srv.StrataEngine)
            eng.batch = 8
            eng.slot_cv = threading.Condition()
            eng.slot_busy = [False] * 8
            eng.slot_claims = set()
            eng.slot_held = [[] for _ in range(8)]
            eng.slot_held_crc = [0] * 8
            eng.slot_last_len = [0] * 8
            eng.slot_live = [None] * 8
            eng.slot_q = [queue.Queue() for _ in range(8)]
            eng.waiting = 0
            eng.arrivals = collections.deque(maxlen=64)
            eng._pre_admit = 0
            eng._admit_tickets = []
            eng._idle_coalesce_waiters = 0
            eng.info = {"badmit_vision_pack": 1}
            eng.env = {}
            eng._tok_proxy = None
            eng.session_leases = None
            eng.sent_batches = []
            eng._engine_nvme_flag = lambda *_a, **_kw: False
            eng._estimate_uncached_len = lambda prompt, session_id=None: len(prompt)
            eng._schedule_and_wake_next_locked = lambda: None
            eng._set_admit_outcome = lambda t, out: setattr(t, "outcome", out)
            def _fake_drain(pending, born, lines_q, ownership=None):
                for t in pending:
                    t.outcome = "cohort"
                return iter(())

            eng._send_batch_admit = lambda recs: eng.sent_batches.append(list(recs))
            eng._drain_admit_outcomes = _fake_drain
            eng.register_slot_grammar_ctrl = lambda *_a, **_kw: None
            eng._tier2_on_slot_overwrite = lambda *_a, **_kw: None
            eng._set_slot_held = lambda *_a, **_kw: None
            eng._bump_sched_cache_epoch = lambda *_a, **_kw: None

            def _pick_slot(_prompt, **_kw):
                for b in range(eng.batch):
                    if not eng.slot_busy[b] and b not in eng.slot_claims:
                        return b
                return None

            eng.pick_slot = _pick_slot
            return eng

        env_on = {
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BADMIT_VISION_PACK": "1",
            "STRATA_BADMIT_VISION_PACK_MAX": "4",
            "STRATA_BADMIT_VISION_COALESCE_MS": "120",
            "STRATA_BADMIT_VISION_COALESCE_GAP_MS": "15",
            "STRATA_BADMIT_ZERO_WAIT_BYPASS": "1",
        }

        def _drive_gen(g):
            try:
                while True:
                    next(g)
            except StopIteration as stop:
                return stop.value

        # 1. Lone VIS1_FHD (vision_inflight_count == 0): MUST break immediately (< 25 ms, no 120 ms wait!).
        with mock.patch.dict(os.environ, env_on, clear=True):
            badmit_mod._refresh_env_settings()
            eng_lone = _make_eng()
            t0 = _make_ticket(0)
            eng_lone._admit_tickets.append(t0)
            t_start = time.monotonic()
            batched = _drive_gen(eng_lone._admit_cohort(t0, 1, queue.Queue()))
            lone_ms = (time.monotonic() - t_start) * 1000.0
            self.assertFalse(batched, "lone VIS1_FHD falls back cleanly to single BGENI")
            self.assertLess(lone_ms, 30.0, f"lone VIS1_FHD must not stall on coalesce window, took {lone_ms:.1f} ms")
            self.assertEqual(eng_lone.sent_batches, [])

        # 2. Concurrent VIS12 (peer vision encode in-flight): ticket #1 waits for ticket #2 -> fires BGBDI cohort!
        with mock.patch.dict(os.environ, env_on, clear=True):
            badmit_mod._refresh_env_settings()
            eng_batch = _make_eng()
            t1 = _make_ticket(1)
            t2 = _make_ticket(2)
            eng_batch._admit_tickets.append(t1)

            peer_started = threading.Event()

            def _peer_runner():
                with vis_mod.vision_inflight_scope():
                    peer_started.set()
                    time.sleep(0.020)
                with eng_batch.slot_cv:
                    eng_batch._admit_tickets.append(t2)
                    eng_batch.slot_cv.notify_all()

            th = threading.Thread(target=_peer_runner, daemon=True)
            th.start()
            self.assertTrue(peer_started.wait(timeout=2.0))
            batched2 = _drive_gen(eng_batch._admit_cohort(t1, 1, queue.Queue()))
            th.join(timeout=2.0)
            self.assertTrue(batched2, "concurrent VIS12 tickets MUST coalesce into a BGBDI sp.run_multi cohort!")
            self.assertEqual(len(eng_batch.sent_batches), 1)
            self.assertEqual(len(eng_batch.sent_batches[0]), 2)
            self.assertTrue(all(rec[1].startswith("BGBDI ") for rec in eng_batch.sent_batches[0]))
            self.assertIn("emb=shm://ring/1/1", eng_batch.sent_batches[0][0][1])
            self.assertIn("emb=shm://ring/2/1", eng_batch.sent_batches[0][1][1])


if __name__ == "__main__":
    unittest.main()
