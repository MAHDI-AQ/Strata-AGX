"""Unit tests for server slot-group spread and prompt-cache safety."""
from __future__ import annotations

import collections
import os
import re
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

_TERMINAL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_TERMINAL_ROOT))
sys.path.insert(0, str(_TERMINAL_ROOT / "tools"))
from serve.frontend import ChatTemplate, literal_tags  # noqa: E402
from serve.server import ConvCacheLog, Service, StrataEngine  # noqa: E402
from strata_tokenizer import PromptEncoder  # noqa: E402


def _make_8slot_4group_engine(*, busy=None) -> StrataEngine:
    eng = StrataEngine.__new__(StrataEngine)
    eng.batch = 8
    gs = 2
    groups = 4
    eng.slot_order = [g * gs + t for t in range(gs) for g in range(groups)]
    eng.slot_group = [b // gs for b in range(eng.batch)]
    eng.slot_groups = groups
    eng.slot_gs = gs
    eng.mtp_piped = False
    eng.slot_busy = list(busy) if busy is not None else [False] * 8
    eng.slot_held = [[] for _ in range(8)]
    eng.slot_used = [0] * 8
    eng.slot_claims = set()
    return eng


class TestPickSlotGroupSpread(unittest.TestCase):
    def test_default_fills_hole_clusters_on_3_groups(self):
        # Slots 1, 3, 5 busy -> groups 0, 1, 2 busy; group 3 completely idle.
        busy = [False, True, False, True, False, True, False, False]
        eng = _make_8slot_4group_engine(busy=busy)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_PICK_SLOT_GROUP_SPREAD", None)
            slot = eng.pick_slot([100, 101, 102])
        # Default fills_hole(0)=True -> picks slot 0 in group 0 (clusters onto 3 groups)
        self.assertEqual(slot, 0)
        self.assertEqual(eng.slot_group[slot], 0)

    def test_zero_behaves_like_default(self):
        busy = [False, True, False, True, False, True, False, False]
        eng = _make_8slot_4group_engine(busy=busy)
        with mock.patch.dict(os.environ, {"STRATA_PICK_SLOT_GROUP_SPREAD": "0"}):
            slot = eng.pick_slot([100, 101, 102])
        self.assertEqual(slot, 0)

    def test_spread_enabled_picks_idle_group_3(self):
        busy = [False, True, False, True, False, True, False, False]
        eng = _make_8slot_4group_engine(busy=busy)
        with mock.patch.dict(os.environ, {"STRATA_PICK_SLOT_GROUP_SPREAD": "1"}):
            slot = eng.pick_slot([100, 101, 102])
        # Spread picks group 3 (slot 6, busy_in=0) -> all 4 groups active
        self.assertEqual(slot, 6)
        self.assertEqual(eng.slot_group[slot], 3)

    def test_four_concurrent_idle_picks_spread_across_all_4_groups(self):
        eng = _make_8slot_4group_engine()
        picked_groups = []
        with mock.patch.dict(os.environ, {"STRATA_PICK_SLOT_GROUP_SPREAD": "1"}):
            for _ in range(4):
                s = eng.pick_slot([10, 20, 30])
                self.assertIsNotNone(s)
                eng.slot_busy[s] = True
                picked_groups.append(eng.slot_group[s])
        self.assertEqual(sorted(picked_groups), [0, 1, 2, 3])

    def test_sequential_warmup_spreads_across_4_groups_even_with_mtp_piped(self):
        # 8 held slots, mtp_piped=True, busy=[False]*8, clustered LRU timestamps
        held = [[1] for _ in range(8)]
        used = [1.0, 2.0, 5.0, 6.0, 4.0, 7.0, 3.0, 8.0]

        eng_off = _make_8slot_4group_engine()
        eng_off.mtp_piped = True
        eng_off.slot_held = [list(h) for h in held]
        eng_off.slot_used = list(used)
        picks_off = []
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_PICK_SLOT_GROUP_SPREAD", None)
            for i in range(4):
                s = eng_off.pick_slot([100 + i])
                picks_off.append(s)
                eng_off.slot_used[s] = 100.0 + i
        self.assertEqual(picks_off, [0, 1, 6, 4])
        self.assertEqual(len({eng_off.slot_group[s] for s in picks_off}), 3)

        eng_on = _make_8slot_4group_engine()
        eng_on.mtp_piped = True
        eng_on.slot_held = [list(h) for h in held]
        eng_on.slot_used = list(used)
        picks_on = []
        with mock.patch.dict(os.environ, {"STRATA_PICK_SLOT_GROUP_SPREAD": "1"}):
            for i in range(4):
                s = eng_on.pick_slot([100 + i])
                picks_on.append(s)
                eng_on.slot_used[s] = 100.0 + i
        self.assertEqual(picks_on, [0, 2, 4, 6])
        self.assertEqual(sorted(eng_on.slot_group[s] for s in picks_on), [0, 1, 2, 3])


class TestMergeSafetyRegressions(unittest.TestCase):
    def test_conv_cache_log_poll_has_lock(self):
        ccl = ConvCacheLog()
        st = ccl.poll(None, None)
        self.assertIsInstance(st, dict)
        self.assertIn("refused", st)

    def test_encode_prompt_msg_cache_filters_empty_assistant_without_nameerror(self):
        svc = Service.__new__(Service)
        svc._msg_prefix_cache = {}
        svc._msg_prefix_lock = threading.Lock()
        svc.effort_end = False
        svc.template = mock.MagicMock()
        svc._prompt_msg_cache_lock = mock.MagicMock()
        svc._prompt_msg_cache_lock.__enter__ = mock.MagicMock(return_value=None)
        svc._prompt_msg_cache_lock.__exit__ = mock.MagicMock(return_value=False)
        svc.chat = mock.MagicMock()
        svc.chat.encode.return_value = [1, 2, 3]
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "next"},
        ]
        out = svc._encode_prompt_msg_cache(msgs, None, {}, False)
        self.assertIsNone(out)


class _DeterministicSpecialTok:
    """Boundary-sensitive deterministic tokenizer supporting encode_marked and PromptEncoder."""

    SPECIALS = {
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
        "<think>": 248068,
        "</think>": 248069,
        "<tool_call>": 248058,
        "</tool_call>": 248059,
    }

    def __init__(self) -> None:
        self._special_re = re.compile(
            "|".join(re.escape(k) for k in sorted(self.SPECIALS, key=len, reverse=True))
        )
        self.max_special_len = max(len(k) for k in self.SPECIALS)

    @staticmethod
    def _chunk_ids(chunk: str) -> list[int]:
        raw = chunk.encode("utf-8")
        out: list[int] = []
        i = 0
        while i < len(raw):
            if i + 1 < len(raw) and raw[i] >= 65 and raw[i + 1] >= 65:
                out.append(1000 + ((raw[i] * 31 + raw[i + 1]) % 50000))
                i += 2
            else:
                out.append(10 + raw[i])
                i += 1
        return out

    def encode_marked(self, text: str, parse_special: bool = True, plain=()) -> tuple[list[int], list[tuple[int, int]]]:
        plain_spans = sorted(plain or ())
        ids: list[int] = []
        marks: list[tuple[int, int]] = []
        if not parse_special:
            return self._chunk_ids(text), marks

        def _in_plain(pos: int) -> bool:
            return any(s <= pos < e for s, e in plain_spans)

        pos = 0
        for m in self._special_re.finditer(text):
            if _in_plain(m.start()):
                continue
            if m.start() > pos:
                ids.extend(self._chunk_ids(text[pos : m.start()]))
            ids.append(self.SPECIALS[m.group(0)])
            pos = m.end()
            marks.append((pos, len(ids)))
        if pos < len(text):
            ids.extend(self._chunk_ids(text[pos:]))
        return ids, marks

    def encode(self, text: str, parse_special: bool = True, plain=()) -> list[int]:
        ids, _ = self.encode_marked(text, parse_special=parse_special, plain=plain)
        return ids


class TestQwen4MsgPrefixCacheDialects(unittest.TestCase):
    QWEN4_TEMPLATE = _TERMINAL_ROOT / "tests" / "data" / "qwen4" / "chat_template.jinja"

    def _make_qwen4_service(self) -> Service:
        tpl = ChatTemplate(self.QWEN4_TEMPLATE)
        tok = _DeterministicSpecialTok()
        svc = Service.__new__(Service)
        svc.tok = tok
        svc.template = tpl
        svc.prompts = PromptEncoder(tok, keep=8)
        svc.literals = literal_tags(tpl.source)
        svc.effort_end = False
        svc.hy4 = False
        svc.ling32 = False
        svc.inkling = False
        svc.family = "qwen4"
        svc._msg_prefix_lock = threading.Lock()
        svc._msg_prefix_cache = collections.OrderedDict()
        svc._dummy_prefix_cache = {}
        svc._prep_hint_tls = threading.local()
        return svc

    def test_qwen4_dialect_kwargs_miss_and_hit_parity_against_uncached(self):
        cases = [
            {"reasoning_effort": "medium"},
            {"reasoning_effort": "max"},
            {"reasoning_effort": "off"},
            {"enable_thinking": False, "reasoning_effort": "low"},
            {"enable_thinking": True, "reasoning_effort": "off"},
            {"reasoning_effort": "medium", "add_generation_prompt": True},
        ]
        turn1 = [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Summarize cache prefix safety."},
        ]
        turn2 = turn1 + [
            {"role": "assistant", "reasoning_content": "Check dialect kwargs.", "content": "Normalize before hashing."},
            {"role": "user", "content": "Verify turn two cache hit."},
        ]
        for kw in cases:
            with self.subTest(kwargs=kw):
                svc_cached = self._make_qwen4_service()
                svc_ref = self._make_qwen4_service()
                with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0"}):
                    ref_t1 = svc_ref.encode_prompt(turn1, None, dict(kw), store=True)
                    ref_t2 = svc_ref.encode_prompt(turn2, None, dict(kw), store=True)
                with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "2"}):
                    got_t1 = svc_cached.encode_prompt(turn1, None, dict(kw), store=True)
                    self.assertEqual(got_t1, ref_t1)
                    self.assertEqual(len(svc_cached._msg_prefix_cache), 1)
                    self.assertEqual(len(svc_cached._dummy_prefix_cache), 0)

                    got_t2 = svc_cached.encode_prompt(turn2, None, dict(kw), store=True)
                    self.assertEqual(got_t2, ref_t2)
                    self.assertEqual(len(svc_cached._msg_prefix_cache), 2)
                    self.assertEqual(len(svc_cached._dummy_prefix_cache), 1)

    def test_qwen4_alias_medium_stored_hits_high_with_single_dummy_prefix_entry(self):
        svc = self._make_qwen4_service()
        svc_ref = self._make_qwen4_service()
        turn1 = [
            {"role": "system", "content": "System prompt."},
            {"role": "user", "content": "Turn one."},
        ]
        turn2 = turn1 + [
            {"role": "assistant", "reasoning_content": "Thought one.", "content": "Reply one."},
            {"role": "user", "content": "Turn two."},
        ]
        turn3 = turn2 + [
            {"role": "assistant", "reasoning_content": "Thought two.", "content": "Reply two."},
            {"role": "user", "content": "Turn three."},
        ]
        with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0"}):
            ref_t1 = svc_ref.encode_prompt(turn1, None, {"reasoning_effort": "medium"}, store=True)
            ref_t2 = svc_ref.encode_prompt(turn2, None, {"reasoning_effort": "high"}, store=True)
            ref_t3 = svc_ref.encode_prompt(turn3, None, {"reasoning_effort": "medium"}, store=True)

        with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "2"}):
            # Turn 1 stores normalized ("high") prefix from "medium" alias.
            got_t1 = svc.encode_prompt(turn1, None, {"reasoning_effort": "medium"}, store=True)
            self.assertEqual(got_t1, ref_t1)
            self.assertEqual(len(svc._msg_prefix_cache), 1)
            self.assertEqual(len(svc._dummy_prefix_cache), 0)

            # Turn 2 with "high" hits the turn-1 "medium" cache entry and populates 1 dummy prefix entry.
            got_t2 = svc.encode_prompt(turn2, None, {"reasoning_effort": "high"}, store=True)
            self.assertEqual(got_t2, ref_t2)
            self.assertEqual(len(svc._msg_prefix_cache), 2)
            self.assertEqual(len(svc._dummy_prefix_cache), 1)

            # Turn 3 back to "medium" hits turn-2 "high" entry and reuses the exact same dummy prefix entry.
            got_t3 = svc.encode_prompt(turn3, None, {"reasoning_effort": "medium"}, store=True)
            self.assertEqual(got_t3, ref_t3)
            self.assertEqual(len(svc._msg_prefix_cache), 3)
            self.assertEqual(len(svc._dummy_prefix_cache), 1)

    def test_inkling_bypasses_msg_prefix_cache_cleanly(self):
        svc = self._make_qwen4_service()
        svc.family = None
        svc.inkling = True
        svc.render_prompt = mock.MagicMock(return_value="<|im_start|>user\nhi<|im_end|>\n")
        msgs = [{"role": "user", "content": "hi"}]
        with mock.patch.object(svc, "_encode_prompt_msg_cache", wraps=svc._encode_prompt_msg_cache) as spy:
            with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "2"}):
                ids = svc.encode_prompt(msgs, None, {"reasoning_effort": "high"}, store=True)
            spy.assert_not_called()
        svc.render_prompt.assert_called_once()
        self.assertGreater(len(ids), 0)

    def test_hy4_and_ling32_dialect_normalization_in_msg_prefix_cache(self):
        msgs = [{"role": "user", "content": "hi"}]
        for attr, raw_kw, expected_kw in [
            ("hy4", {"reasoning_effort": "medium", "add_generation_prompt": True}, {"reasoning_effort": "high"}),
            ("hy4", {"enable_thinking": False}, {"enable_thinking": False, "reasoning_effort": "no_think"}),
            ("ling32", {"reasoning_effort": "low", "add_generation_prompt": True}, {"enable_thinking": True}),
            ("ling32", {"reasoning_effort": "off"}, {"enable_thinking": False}),
        ]:
            with self.subTest(dialect=attr, raw_kw=raw_kw):
                svc = self._make_qwen4_service()
                svc.family = None
                setattr(svc, attr, True)
                seen_kw: list[dict] = []
                def _fake_render(m, tools=None, add_generation_prompt=True, **kw):
                    seen_kw.append(dict(kw))
                    base = "<|im_start|>user\nhi<|im_end|>\n"
                    return base + ("<|im_start|>assistant\n" if add_generation_prompt else "")
                svc.template = mock.MagicMock()
                svc.template.render.side_effect = _fake_render
                with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "2"}):
                    ids = svc.encode_prompt(msgs, None, dict(raw_kw), store=True)
                self.assertGreater(len(ids), 0)
                self.assertGreaterEqual(len(seen_kw), 2)
                self.assertEqual(seen_kw[0], expected_kw)
                self.assertEqual(seen_kw[1], expected_kw)


if __name__ == "__main__":
    unittest.main()
