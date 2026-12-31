"""Unit tests for Tier-2 L2 session_leases fallback inside `_estimate_uncached_len`."""
from __future__ import annotations

import array
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import server as srv  # noqa: E402


class _FakeLeases:
    def __init__(self, slot_map=None, tier_map=None):
        self._slots = dict(slot_map or {})
        self._tiers = dict(tier_map or {})

    def get_slot(self, session_id: str):
        return self._slots.get(session_id)

    def get_session_tier(self, session_id: str, session_key: str = ""):
        return self._tiers.get(session_id, ("not_cached", None))


def _make_engine(batch: int = 4, leases=None) -> srv.StrataEngine:
    eng = srv.StrataEngine.__new__(srv.StrataEngine)
    eng.batch = batch
    eng.slot_cv = threading.Condition()
    eng.slot_held = [[] for _ in range(batch)]
    eng.TURN_ID = 248045
    eng.BRANCH_BOUNDARY_MIN = 256
    eng.gen = 1
    eng.session_leases = leases
    return eng


class TestTier2SessionLeasesFallback(unittest.TestCase):
    def test_default_off_ignores_l2_session_leases(self):
        leases = _FakeLeases(tier_map={"s1": ("ram", {"held_count": 128000, "token_ids": []})})
        eng = _make_engine(leases=leases)
        prompt = list(range(129092))
        with mock.patch.dict(os.environ, {"STRATA_DELTA_ADMIT_TIER2": "0"}, clear=False):
            self.assertEqual(eng._estimate_uncached_len(prompt, session_id="s1"), len(prompt))

    def test_l2_ram_held_count_fallback_computes_exact_delta(self):
        leases = _FakeLeases(tier_map={"s1": ("ram", {"held_count": 128000, "token_ids": []})})
        eng = _make_engine(leases=leases)
        prompt = list(range(129092))
        with mock.patch.dict(os.environ, {"STRATA_DELTA_ADMIT_TIER2": "1"}, clear=False):
            self.assertEqual(eng._estimate_uncached_len(prompt, session_id="s1"), 1092)

    def test_l2_ram_held_count_not_used_when_prompt_shorter_or_equal(self):
        leases = _FakeLeases(tier_map={"s1": ("ram", {"held_count": 1000, "token_ids": []})})
        eng = _make_engine(leases=leases)
        with mock.patch.dict(os.environ, {"STRATA_DELTA_ADMIT_TIER2": "1"}, clear=False):
            self.assertEqual(eng._estimate_uncached_len(list(range(1000)), session_id="s1"), 1000)
            self.assertEqual(eng._estimate_uncached_len(list(range(800)), session_id="s1"), 800)

    def test_l2_ram_token_ids_exact_lcp_and_divergence(self):
        cached = list(range(1000))
        cached_arr = array.array("i", cached)
        leases = _FakeLeases(
            tier_map={
                "s1": ("ram", {"held_count": 1000, "token_ids": cached, "token_ids_arr": cached_arr}),
            }
        )
        eng = _make_engine(leases=leases)
        prompt_ext = cached + list(range(2000, 2150))
        prompt_div = cached[:600] + [999999] * 200
        prompt_unrelated = [777777] * 1200
        prompt_exact = list(cached)
        with mock.patch.dict(os.environ, {"STRATA_DELTA_ADMIT_TIER2": "1"}, clear=False):
            self.assertEqual(eng._estimate_uncached_len(prompt_ext, session_id="s1"), 150)
            self.assertEqual(eng._estimate_uncached_len(prompt_div, session_id="s1"), 200)
            # When token_ids is present and diverges at 0, do NOT falsely fall back to held_count.
            self.assertEqual(eng._estimate_uncached_len(prompt_unrelated, session_id="s1"), 1200)
            # Full exact match clamps best_k to plen - 1 -> uncached = 1.
            self.assertEqual(eng._estimate_uncached_len(prompt_exact, session_id="s1"), 1)

    def test_l2_ram_beats_shorter_vram_system_prompt_prefix(self):
        leases = _FakeLeases(tier_map={"s1": ("ram", {"held_count": 5000, "token_ids": []})})
        eng = _make_engine(leases=leases)
        # Another VRAM slot holds only a 256-token shared system prompt prefix.
        eng.slot_held[0] = list(range(256))
        prompt = list(range(5300))
        with mock.patch.dict(os.environ, {"STRATA_DELTA_ADMIT_TIER2": "1"}, clear=False):
            self.assertEqual(eng._estimate_uncached_len(prompt, session_id="s1"), 300)

    def test_nvme_and_not_cached_tiers_ignored(self):
        leases = _FakeLeases(
            tier_map={
                "s_nvme": ("nvme", {"held_count": 5000, "token_ids": []}),
                "s_none": ("not_cached", None),
            }
        )
        eng = _make_engine(leases=leases)
        prompt = list(range(6000))
        with mock.patch.dict(os.environ, {"STRATA_DELTA_ADMIT_TIER2": "1"}, clear=False):
            self.assertEqual(eng._estimate_uncached_len(prompt, session_id="s_nvme"), 6000)
            self.assertEqual(eng._estimate_uncached_len(prompt, session_id="s_none"), 6000)


if __name__ == "__main__":
    unittest.main()
