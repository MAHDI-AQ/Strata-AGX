"""serve/test_vision_pool.py - Unit tests for multi-GPU VisionPool, least-busy dispatch,
STRATA_VISION_GPU_DEVS parsing, parallel encode opt-in, and strict Anti-Xid teardown.

Runs completely offline (no GPU, no strata-vision binary required).
    python -m pytest terminal/serve/test_vision_pool.py
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    ClientGone,
    MockEngine,
    Service,
    apply_vision_lazy_env,
)
from serve.vision import (  # noqa: E402
    VisionPool,
    parse_vision_gpu_devs,
    vision_shutdown_settle_s,
    worker_device_env,
)

ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class _FakeVisionWorker:
    """In-memory mock matching serve.server.Vision's contract for VisionPool tests."""

    def __init__(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False,
                 work_dir: Path | None = None):
        self.cfg = dict(cfg)
        self.env = dict(env or {})
        self.dir = work_dir if work_dir is not None else Path(tempfile.mkdtemp(prefix="fake-vis-"))
        self.max_tokens = int(cfg.get("max_tokens") or 1024)
        self.elastic = cfg.get("elastic") is True
        self.elastic_mib = 2048
        self.elastic_idle_s = float(cfg.get("elastic_idle_s") or 120.0)
        self.cpu_only = not bool(cfg.get("gpu"))
        self.on_cpu = False
        self.cpu_note = None
        self.reader = "own"
        self.stopped = bool(lazy or self.elastic)
        self.lock = threading.RLock()
        self.encode_calls: list[tuple[str, str]] = []
        self.encode_delay_s: float = 0.0
        self.fail_next: Exception | None = None
        self.closed = False
        self.close_events: list[str] | None = None
        self.in_encode = threading.Event()
        self.release_encode: threading.Event | None = None

    @staticmethod
    def work_dir() -> Path:
        return Path(tempfile.mkdtemp(prefix="fake-vis-pool-"))

    @staticmethod
    def load(source: str) -> bytes:
        return source.encode("utf-8")

    @staticmethod
    def normalize(data: bytes, *, force: bool = False) -> bytes:
        return data

    def alive(self) -> bool:
        return not self.stopped and not self.closed

    def restart(self) -> None:
        self.stopped = False
        self.closed = False

    def unload(self) -> None:
        self.stopped = True

    def encode_bytes_to(self, data: bytes, img_name: str, out_name: str) -> int:
        with self.lock:
            self.encode_calls.append((img_name, out_name))
            self.in_encode.set()
            if self.release_encode is not None:
                self.release_encode.wait(timeout=5.0)
            if self.encode_delay_s > 0.0:
                time.sleep(self.encode_delay_s)
            if self.fail_next is not None:
                err = self.fail_next
                self.fail_next = None
                self.stopped = True
                raise err
            (self.dir / out_name).write_bytes(b"SVE:" + data[:16])
            return 128

    def close(self) -> None:
        self.closed = True
        self.stopped = True
        if self.close_events is not None:
            self.close_events.append(f"vision_close:gpu{self.cfg.get('cuda_device')}")


class TestVisionGpuDevsParsing(unittest.TestCase):
    def test_unset_and_empty_return_empty(self):
        self.assertEqual(parse_vision_gpu_devs(None), [])
        self.assertEqual(parse_vision_gpu_devs(""), [])
        self.assertEqual(parse_vision_gpu_devs("   "), [])

    def test_comma_separated_devices_deduplicated_in_order(self):
        self.assertEqual(parse_vision_gpu_devs("1,3"), [1, 3])
        self.assertEqual(parse_vision_gpu_devs(" 0 , 2 , 0 "), [0, 2])
        self.assertEqual(parse_vision_gpu_devs("-1,2"), [])
        self.assertEqual(parse_vision_gpu_devs("1,bogus"), [])

    def test_auto_n_picks_top_free_vram_respecting_cuda_visible_devices(self):
        fake_smi = "0, 5500\n1, 2500\n2, 7400\n3, 3200\n"
        runner = mock.Mock(return_value=fake_smi)
        # All visible -> top 2 are GPU 2 (7400) and GPU 0 (5500).
        self.assertEqual(parse_vision_gpu_devs("auto:2", smi_runner=runner), [2, 0])
        # Restricted visible set -> top 2 among {1, 3, 0} are GPU 0 (5500) and GPU 3 (3200).
        self.assertEqual(parse_vision_gpu_devs("auto:2", visible_raw="1,3,0", smi_runner=runner), [0, 3])
        # Empty CUDA_VISIBLE_DEVICES -> empty without calling nvidia-smi.
        runner.reset_mock()
        self.assertEqual(parse_vision_gpu_devs("auto:2", visible_raw="", smi_runner=runner), [])
        runner.assert_not_called()

    def test_apply_vision_lazy_env_populates_cuda_devices_only_when_set(self):
        cfg_off = {"vision": {"gpu": True, "elastic": False}}
        with mock.patch.dict(os.environ, {}, clear=True):
            apply_vision_lazy_env(cfg_off)
        self.assertNotIn("cuda_devices", cfg_off["vision"])

        cfg_on = {"vision": {"gpu": True, "elastic": False}}
        with mock.patch.dict(os.environ, {"STRATA_VISION_GPU_DEVS": "1,3"}, clear=True):
            apply_vision_lazy_env(cfg_on)
        self.assertEqual(cfg_on["vision"]["cuda_devices"], [1, 3])
        self.assertFalse(cfg_on["vision"]["elastic"])

        # CPU vision ignores STRATA_VISION_GPU_DEVS cleanly.
        cfg_cpu = {"vision": {"gpu": False}}
        with mock.patch.dict(os.environ, {"STRATA_VISION_GPU_DEVS": "1,3"}, clear=True):
            apply_vision_lazy_env(cfg_cpu)
        self.assertNotIn("cuda_devices", cfg_cpu["vision"])

    def test_worker_device_env_sets_pci_bus_id_and_cuda_visible_devices(self):
        e = worker_device_env({"CUDA_VISIBLE_DEVICES": "2,1,3,0", "FOO": "1"}, 3)
        self.assertEqual(e["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(e["CUDA_VISIBLE_DEVICES"], "3")
        self.assertEqual(e["FOO"], "1")


class TestVisionPoolDispatchDedupAndFailover(unittest.TestCase):
    def test_least_busy_dispatch_uses_both_workers_concurrently(self):
        created: list[_FakeVisionWorker] = []

        def factory(cfg, **kw):
            w = _FakeVisionWorker(cfg, **kw)
            created.append(w)
            return w

        factory.work_dir = _FakeVisionWorker.work_dir  # type: ignore[attr-defined]
        pool = VisionPool(
            {"gpu": True, "max_tokens": 1024},
            [1, 3],
            worker_factory=factory,
            base_env={"CUDA_VISIBLE_DEVICES": "2,1,3,0"},
            settle_s=0.0,
            cancel_exc_cls=ClientGone,
        )
        try:
            self.assertEqual(len(created), 2)
            self.assertEqual(created[0].env["CUDA_VISIBLE_DEVICES"], "1")
            self.assertEqual(created[1].env["CUDA_VISIBLE_DEVICES"], "3")
            self.assertEqual(created[0].env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
            self.assertEqual(created[1].env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")

            # Block worker 0 inside encode while submitting image 2 -> must route to idle worker 1!
            gate0 = threading.Event()
            created[0].release_encode = gate0
            res0: list[tuple[Path, int]] = []
            t0 = threading.Thread(target=lambda: res0.append(pool.encode(PNG_MAGIC + b"image-A")))
            t0.start()
            self.assertTrue(created[0].in_encode.wait(timeout=3.0))

            p1, tok1 = pool.encode(PNG_MAGIC + b"image-B")
            self.assertEqual(tok1, 128)
            self.assertTrue(p1.exists())
            self.assertEqual(len(created[1].encode_calls), 1)
            self.assertEqual(len(created[0].encode_calls), 1)

            gate0.set()
            t0.join(timeout=3.0)
            self.assertEqual(len(res0), 1)
            self.assertEqual(res0[0][1], 128)
            self.assertTrue(res0[0][0].exists())
            # Distinct .sve paths, zero temp files left behind.
            self.assertNotEqual(res0[0][0], p1)
            self.assertEqual(list(pool.dir.glob("*.tmp")), [])
        finally:
            pool.shutdown()

    def test_single_flight_deduplicates_concurrent_identical_images(self):
        created: list[_FakeVisionWorker] = []

        def factory(cfg, **kw):
            w = _FakeVisionWorker(cfg, **kw)
            w.encode_delay_s = 0.05
            created.append(w)
            return w

        factory.work_dir = _FakeVisionWorker.work_dir  # type: ignore[attr-defined]
        pool = VisionPool({"gpu": True}, [0, 2], worker_factory=factory, settle_s=0.0)
        try:
            img = PNG_MAGIC + b"same-screenshot-from-16-agents"
            results: list[tuple[Path, int]] = []
            lock = threading.Lock()

            def run_one():
                r = pool.encode(img)
                with lock:
                    results.append(r)

            threads = [threading.Thread(target=run_one) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
            self.assertEqual(len(results), 8)
            self.assertEqual(len({r[0] for r in results}), 1)
            total_worker_encodes = sum(len(w.encode_calls) for w in created)
            self.assertEqual(total_worker_encodes, 1, "identical concurrent image must encode only once")
        finally:
            pool.shutdown()

    def test_worker_failover_routes_to_healthy_peer(self):
        created: list[_FakeVisionWorker] = []

        def factory(cfg, **kw):
            w = _FakeVisionWorker(cfg, **kw)
            created.append(w)
            return w

        factory.work_dir = _FakeVisionWorker.work_dir  # type: ignore[attr-defined]
        pool = VisionPool({"gpu": True}, [1, 3], worker_factory=factory, settle_s=0.0)
        try:
            created[0].fail_next = RuntimeError("CUDA out of memory")
            out_path, toks = pool.encode(PNG_MAGIC + b"needs-failover")
            self.assertEqual(toks, 128)
            self.assertTrue(out_path.exists())
            self.assertEqual(len(created[0].encode_calls), 1)
            self.assertEqual(len(created[1].encode_calls), 1)
            self.assertFalse(created[0].alive())
            self.assertTrue(created[1].alive())
        finally:
            pool.shutdown()

    def test_parallel_encode_all_preserves_order(self):
        created: list[_FakeVisionWorker] = []

        def factory(cfg, **kw):
            w = _FakeVisionWorker(cfg, **kw)
            w.encode_delay_s = 0.02
            created.append(w)
            return w

        factory.work_dir = _FakeVisionWorker.work_dir  # type: ignore[attr-defined]
        pool = VisionPool({"gpu": True}, [1, 3], worker_factory=factory, settle_s=0.0)
        try:
            imgs = [PNG_MAGIC + f"frame-{i}".encode() for i in range(4)]
            res = pool.encode_all(imgs)
            self.assertEqual(len(res), 4)
            expected_names = [f"{__import__('hashlib').sha256(b).hexdigest()[:32]}.sve" for b in imgs]
            self.assertEqual([p.name for p, _ in res], expected_names)
            self.assertGreater(len(created[0].encode_calls), 0)
            self.assertGreater(len(created[1].encode_calls), 0)
        finally:
            pool.shutdown()


class TestVisionPoolAntiXidTeardownAndParallelFlag(unittest.TestCase):
    def test_shutdown_closes_all_workers_and_settles_strictly_before_engine_close(self):
        events: list[str] = []
        created: list[_FakeVisionWorker] = []

        def factory(cfg, **kw):
            w = _FakeVisionWorker(cfg, **kw)
            w.close_events = events
            created.append(w)
            return w

        factory.work_dir = _FakeVisionWorker.work_dir  # type: ignore[attr-defined]

        def fake_sleep(sec: float) -> None:
            events.append(f"settle:{sec:.1f}")

        pool = VisionPool(
            {"gpu": True},
            [1, 3],
            worker_factory=factory,
            base_env={},
            sleep_fn=fake_sleep,
        )
        work_dir = pool.dir
        self.assertTrue(work_dir.exists())

        def fake_engine_close() -> None:
            events.append("engine_close")

        with mock.patch("serve.vision.subprocess.check_output", side_effect=AssertionError("nvidia-smi forbidden at teardown")):
            # Mirrors server.py closers ordering: vision.shutdown ALWAYS before engine.close.
            pool.shutdown()
            fake_engine_close()

        self.assertEqual(
            events,
            ["vision_close:gpu1", "vision_close:gpu3", "settle:2.0", "engine_close"],
        )
        self.assertFalse(pool.alive())
        self.assertFalse(work_dir.exists())

    def test_shutdown_settle_env_override_and_cpu_zero_default(self):
        self.assertEqual(vision_shutdown_settle_s({}, has_gpu_workers=True), 2.0)
        self.assertEqual(vision_shutdown_settle_s({}, has_gpu_workers=False), 0.0)
        self.assertEqual(vision_shutdown_settle_s({"STRATA_VISION_SHUTDOWN_SETTLE_S": "3.5"}, has_gpu_workers=True), 3.5)
        self.assertEqual(vision_shutdown_settle_s({"STRATA_VISION_SHUTDOWN_SETTLE_S": "0"}, has_gpu_workers=True), 0.0)

    def test_service_parallel_encode_flag_opt_in_and_default_off(self):
        tok = ByteTokenizer()
        eng = MockEngine(tok, "ok", max_context=4096)
        eng.batch = 16
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        # Verify agx/service_ext.py gates STRATA_VISION_PARALLEL_ENCODE behind == "1" and VisionPool.parallel_capable.
        src = (ROOT / "serve" / "agx" / "service_ext.py").read_text(encoding="utf-8")
        self.assertIn('os.environ.get("STRATA_VISION_PARALLEL_ENCODE") == "1"', src)
        self.assertIn('getattr(self.vision, "parallel_capable", False)', src)
        self.assertIn('with (self._turn(cancel) if (images and not vision_parallel) else contextlib.nullcontext())', src)
        self.assertIsNotNone(svc)

    def test_non_owning_vision_shutdown_preserves_shared_pool_dir(self):
        """Regression test: if worker #1 fails _start() in a shared VisionPool.dir, Vision.shutdown()
        MUST NOT delete the shared work_dir out from under live worker #0."""
        from serve.server import Vision

        shared_dir = Path(tempfile.mkdtemp(prefix="strata-vision-shared-"))
        marker = shared_dir / "worker0-alive.sve"
        marker.write_bytes(b"ok")
        cfg = {"exe": "strata-vision", "mmproj": "mm.gguf", "model": "m.gguf", "gpu": True}
        try:
            with mock.patch.object(Vision, "_start", side_effect=RuntimeError("simulated GPU1 start failure")):
                with self.assertRaises(RuntimeError):
                    Vision(cfg, lazy=False, work_dir=shared_dir)
            self.assertTrue(shared_dir.exists(), "non-owning Vision.shutdown() wiped shared pool dir!")
            self.assertTrue(marker.exists(), "shared pool dir contents vanished!")

            # Meanwhile an owning Vision (work_dir=None) MUST still delete its own temp dir on shutdown().
            v_owned = Vision(cfg, lazy=True)
            owned_dir = v_owned.dir
            self.assertTrue(owned_dir.exists())
            v_owned.shutdown()
            self.assertFalse(owned_dir.exists())
        finally:
            shutil.rmtree(shared_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
