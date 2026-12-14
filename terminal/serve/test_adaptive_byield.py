"""Unit tests for adaptive BYIELD request-level cap, 0.65 L_rem ratio, and mid-yield disconnect hygiene."""
import os
import threading
import unittest
from unittest.mock import patch

from terminal.serve.server import StrataEngine


class FakeEngine(StrataEngine):
    def __init__(self):
        self.slot_cv = threading.Condition()
        self.wait_lens = []
        self.env = {}
        self.slot_held = [[], []]
        self.slot_held_crc = [None, None]
        self.slot_busy = [False, False]
        self.slot_claims = set()
        self.merkle_invalidated = []

    def _merkle_invalidate_slot(self, slot: int):
        self.merkle_invalidated.append(slot)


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


if __name__ == "__main__":
    unittest.main()
