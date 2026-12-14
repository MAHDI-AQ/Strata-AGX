"""Unit tests for adaptive BYIELD request-level cap, 0.65 L_rem ratio, and mid-yield disconnect hygiene."""
import os
import queue
import threading
import unittest
from unittest.mock import patch

from terminal.serve.server import StrataEngine


class FakeEngine(StrataEngine):
    slot_read = False

    def __init__(self, batch: int = 2):
        self.batch = batch
        self.gen = 1
        self.slot_cv = threading.Condition()
        self.wait_lens = []
        self.waiting = 0
        self.ctl_epoch = 0
        self.env = {"STRATA_PARALLEL_SOLO": "0"}
        self.slot_held = [[] for _ in range(batch)]
        self.slot_held_crc = [None for _ in range(batch)]
        self.slot_held_meta = [None for _ in range(batch)]
        self.slot_prompt = [[] for _ in range(batch)]
        self.slot_busy = [False for _ in range(batch)]
        self.slot_used = [0.0 for _ in range(batch)]
        self.slot_live = [None for _ in range(batch)]
        self.slot_claims = set()
        self.slot_releasing = set()
        self.slot_q = [queue.Queue() for _ in range(batch)]
        self.lines = queue.Queue()
        self.binary_prompt = False
        self.inkling_engine = False
        self.q4s = False
        self.progress = None
        self.last = {}
        self._ctl_mode = None
        self._ctl_result = None
        self._ctl_erred = False
        self._yielded = None
        self.sent = []

    def alive(self) -> bool:
        return True

    def _estimate_uncached_len(self, prompt, session_id=None) -> int:
        return len(prompt)

    def _turn_in_slot(self, prompt) -> bool:
        return False

    def _take_control(self, cancel, plen: int, after_epoch=None, new=False, prompt=None, **kw):
        if cancel.is_set():
            return False
        if False:
            yield None
        return True

    def _release_control(self) -> None:
        pass

    def _release_base_singleflight(self, *args, **kwargs) -> None:
        pass

    def _tier2_on_slot_overwrite(self, *args, **kwargs) -> None:
        pass

    def _nvme_ipc_opts(self, *args, **kwargs) -> str:
        return ""

    def _base_prefix_key(self, *args, **kwargs) -> str:
        return ""

    def pen_from_key(self, *args, **kwargs) -> str:
        return ""

    def _done_finish(self) -> str:
        return "yield"

    def _raise_if_closed_under(self, *args, **kwargs) -> None:
        pass

    def _send_for(self, born, line: str) -> None:
        self.sent.append(line)

    def _send(self, line: str) -> None:
        self.sent.append(line)

    def pick_slot(self, prompt, session_id=None, allow_lease_steal=False, **kw):
        for b in range(self.batch):
            if not self.slot_busy[b]:
                return b
        return None


class TestAdaptiveByield(unittest.TestCase):
    def test_default_off_unchanged(self):
        eng = FakeEngine()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_QWEN4_ADAPTIVE_BYIELD", None)
            self.assertFalse(eng._adaptive_byield_enabled())
            self.assertEqual(eng._yield_cap_for(32768), eng.YIELDS_MAX)
            eng.wait_lens = [[2500]]
            # Default 2x rule: 2500 * 2 = 5000 > 4096 -> False
            self.assertFalse(eng._shorter_waiting(4096))
            eng.wait_lens = [[2048]]
            self.assertTrue(eng._shorter_waiting(4096))

    def test_adaptive_yield_cap_and_065_ratio(self):
        eng = FakeEngine()
        with patch.dict(os.environ, {"STRATA_QWEN4_ADAPTIVE_BYIELD": "1"}, clear=False):
            self.assertTrue(eng._adaptive_byield_enabled())
            # cap = min(8, max(2, ceil(init_l_rem / 4096)))
            self.assertEqual(eng._yield_cap_for(2048), 2)
            self.assertEqual(eng._yield_cap_for(8192), 2)
            self.assertEqual(eng._yield_cap_for(12288), 3)
            self.assertEqual(eng._yield_cap_for(32768), 8)
            self.assertEqual(eng._yield_cap_for(65536), 8)  # capped at 8

            # 0.65 ratio with floor 2048
            eng.wait_lens = [[1024]]
            self.assertFalse(eng._shorter_waiting(1900))  # below 2048 floor
            self.assertTrue(eng._shorter_waiting(2048))   # 1024 <= 0.65 * 2048 (1331.2)
            eng.wait_lens = [[2500]]
            self.assertTrue(eng._shorter_waiting(4096))   # 2500 <= 0.65 * 4096 (2662.4)
            eng.wait_lens = [[2700]]
            self.assertFalse(eng._shorter_waiting(4096))  # 2700 > 2662.4

    def test_disconnect_on_yield_clears_unsealed_state_and_yielded(self):
        """Client disconnects right as engine returns YIELDED + BADM 0 (line 5392 path)."""
        eng = FakeEngine(batch=2)
        prompt = list(range(10, 4106))
        cancel = threading.Event()

        def fake_control(c, on_token, stop_when=None, on_quiet=None, want_lp=False, lines_q=None):
            # Engine yielded at token 2048 into slot 0 AND client disconnected before line 5392.
            eng._set_slot_held(0, prompt[:2048])
            eng._yielded = (0, 2048)
            eng._ctl_result = (0, False)
            c.set()
            if False:
                yield None

        eng._control = fake_control

        with patch.dict(os.environ, {"STRATA_QWEN4_ADAPTIVE_BYIELD": "1"}, clear=False):
            out = list(eng.generate_batched(prompt, 32, {}, cancel))

        self.assertEqual(out, [])
        self.assertIsNone(eng._yielded)
        self.assertEqual(eng.slot_held[0], [])
        self.assertIsNone(eng.slot_held_crc[0])
        self.assertEqual(eng.slot_prompt[0], [])
        self.assertFalse(eng.slot_busy[0])
        self.assertNotIn(0, eng.slot_claims)

    def test_disconnect_between_yield_legs_clears_unsealed_prefix(self):
        """Client yields once (leg 1 populates slot_held[:2048]), then disconnects while awaiting control for leg 2."""
        eng = FakeEngine(batch=2)
        prompt = list(range(100, 4196))
        cancel = threading.Event()
        take_calls = {"n": 0}

        def fake_take_control(c, plen: int, after_epoch=None, new=False, prompt=None, **kw):
            take_calls["n"] += 1
            if take_calls["n"] >= 2:
                # Disconnect while waiting to resume after yield
                c.set()
                return False
            if False:
                yield None
            return True

        def fake_control(c, on_token, stop_when=None, on_quiet=None, want_lp=False, lines_q=None):
            eng._yielded = (0, 2048)
            eng._ctl_result = (0, False)
            if False:
                yield None

        eng._take_control = fake_take_control
        eng._control = fake_control

        with patch.dict(os.environ, {"STRATA_QWEN4_ADAPTIVE_BYIELD": "1"}, clear=False):
            out = list(eng.generate_batched(prompt, 32, {}, cancel))

        self.assertEqual(out, [])
        self.assertEqual(take_calls["n"], 2)
        self.assertIsNone(eng._yielded)
        self.assertEqual(eng.slot_held[0], [])
        self.assertIsNone(eng.slot_held_crc[0])
        self.assertEqual(eng.slot_prompt[0], [])
        self.assertFalse(eng.slot_busy[0])
        self.assertNotIn(0, eng.slot_claims)


if __name__ == "__main__":
    unittest.main()
