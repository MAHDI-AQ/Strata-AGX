"""AGX tests for apply_vision_lazy_env and generate_batched early close safety."""
from __future__ import annotations

import os
import threading
import unittest
from unittest import mock


class ApplyVisionLazyEnvTests(unittest.TestCase):
    def test_unset_returns_same_object(self):
        from serve.server import apply_vision_lazy_env
        cfg = {"vision": {"gpu": True}, "args": []}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_VISION_LAZY", None)
            out = apply_vision_lazy_env(cfg)
            self.assertIs(out, cfg)

    def test_gpu_true_pins_stage2_and_reserve(self):
        from serve.server import apply_vision_lazy_env
        cfg = {"vision": {"gpu": True}, "args": []}
        with mock.patch("serve.server._detect_visible_gpu_count", return_value=4), \
             mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1", "STRATA_VISION_IDLE_S": "300"}):
            out = apply_vision_lazy_env(cfg)
            self.assertTrue(out["vision"]["elastic"])
            self.assertEqual(out["vision"]["elastic_idle_s"], 300.0)
            self.assertEqual(out["vision"]["cuda_device"], 2)
            self.assertEqual(out["args"][-2:], ["--vram-reserve-mib", "1280"])

    def test_gpu_true_q4_strata_uses_vision_reserve(self):
        from serve.server import apply_vision_lazy_env
        cfg = {"vision": {"gpu": True}, "args": []}
        with mock.patch("serve.server._detect_visible_gpu_count", return_value=4), \
             mock.patch("serve.qwen4_kind.is_strata_build", return_value=True), \
             mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1", "STRATA_VISION_IDLE_S": "300"}):
            out = apply_vision_lazy_env(cfg)
            self.assertEqual(out["vision"]["cuda_device"], 2)
            self.assertEqual(out["args"][-2:], ["--vision-reserve-mib", "1280"])

    def test_gpu_true_respects_existing_reserve_flag(self):
        from serve.server import apply_vision_lazy_env
        for is_q4s, flag in ((False, "--vram-reserve-mib"), (True, "--vision-reserve-mib")):
            for existing in ([flag, "512"], [f"{flag}=512"]):
                cfg = {"vision": {"gpu": True}, "args": list(existing)}
                with mock.patch("serve.qwen4_kind.is_strata_build", return_value=is_q4s), \
                     mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1"}):
                    out = apply_vision_lazy_env(cfg)
                    self.assertEqual(out["args"], existing)

    def test_gpu_false_leaves_reserve_untouched(self):
        from serve.server import apply_vision_lazy_env
        cfg = {"vision": {"gpu": False}, "args": ["--vision-reserve-mib", "0"]}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1"}):
            out = apply_vision_lazy_env(cfg)
            self.assertTrue(out["vision"]["elastic"])
            self.assertNotIn("cuda_device", out["vision"])
            self.assertEqual(out["args"], ["--vision-reserve-mib", "0"])


class GenerateBatchedEarlyCloseTest(unittest.TestCase):
    """gen.close() (GeneratorExit) in generate_batched during slot burst with pending BDONE must not raise UnboundLocalError."""

    def test_early_close_with_pending_bdone_does_not_raise_unbound_local(self):
        from serve.test_batch_admit import _make_engine
        from serve.server import AdmitTicket

        eng = _make_engine(batch=2)
        eng.slot_busy[0] = True
        eng.slot_q[0].put("BT 0 42")
        eng.slot_q[0].put("BDONE 0 3 stop 10.0 20.0 0 0 0 0 0 0 0 0.0 0")

        def fake_take_control(*args, **kwargs):
            if False:
                yield
            return True

        eng._take_control = fake_take_control

        cancel = threading.Event()
        ticket = AdmitTicket(None, cancel, [10, 11], 2, "", None, 8, eng.gen)
        ticket.outcome = "cohort"
        ticket.slot = 0
        ticket.delta_prev_len = 0
        ticket.delta_prev_crc = None
        ticket.admit_done = None
        cancel._strata_admit_ticket = ticket
        cancel._strata_queue_deadline = None
        cancel._strata_queue_started = None

        gen = eng.generate_batched([10, 11], 8, {}, cancel)
        tok = next(gen)
        self.assertEqual(tok, 42)
        gen.close()
        self.assertFalse(eng.slot_busy[0])


if __name__ == "__main__":
    unittest.main()
