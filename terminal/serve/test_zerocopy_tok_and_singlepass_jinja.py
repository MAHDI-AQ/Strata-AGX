"""Unit tests for zero-copy array('i') tokenization/IPC and single-pass Jinja2 rendering."""

from __future__ import annotations

import array
import collections
import io
import os
import queue
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

_SERVE_DIR = Path(__file__).resolve().parent
_TERMINAL_DIR = _SERVE_DIR.parent
for _p in (str(_TERMINAL_DIR), str(_SERVE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serve import server  # noqa: E402
from serve.frontend import ChatTemplate, literal_tags  # noqa: E402
from tools.strata_tokenizer import PromptEncoder  # noqa: E402


class _MarkedTokenizer:
    """Deterministic special-token-aware tokenizer for unit tests."""

    SPECIALS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")

    def __init__(self) -> None:
        self.max_special_len = max(len(s) for s in self.SPECIALS)
        self._sp_ids = {s: 248000 + i for i, s in enumerate(self.SPECIALS)}

    def _tokenize(self, text: str, parse_special: bool = True, plain=()):
        plain_spans = sorted(plain or ())
        ids: list[int] = []
        marks: list[tuple[int, int]] = []
        n = len(text)
        i = 0

        def _in_plain(pos: int) -> bool:
            for s, e in plain_spans:
                if s <= pos < e:
                    return True
            return False

        while i < n:
            matched = None
            if parse_special and not _in_plain(i):
                for sp in self.SPECIALS:
                    if text.startswith(sp, i):
                        matched = sp
                        break
            if matched is not None:
                ids.append(self._sp_ids[matched])
                i += len(matched)
                marks.append((i, len(ids)))
            else:
                ids.append(100 + (ord(text[i]) % 200))
                i += 1
        return ids, marks

    def encode(self, text: str, parse_special: bool = True, plain=()):
        ids, _ = self._tokenize(text, parse_special=parse_special, plain=plain)
        return ids

    def encode_marked(self, text: str, parse_special: bool = True, plain=()):
        return self._tokenize(text, parse_special=parse_special, plain=plain)


def _make_qwen4_service(tok=None) -> server.Service:
    tpl_path = _TERMINAL_DIR / "tests" / "data" / "qwen4" / "chat_template.jinja"
    svc = server.Service.__new__(server.Service)
    svc.tok = tok if tok is not None else _MarkedTokenizer()
    svc.prompts = PromptEncoder(svc.tok, keep=4)
    svc.template = ChatTemplate(tpl_path)
    svc.literals = literal_tags(svc.template.source)
    svc.hy4 = False
    svc.ling32 = False
    svc.inkling = False
    svc.family = "qwen4"
    svc.effort_end = False
    svc._msg_prefix_lock = threading.Lock()
    svc._msg_prefix_cache = collections.OrderedDict()
    svc._dummy_prefix_cache = {}
    svc._gen_tail_cache = {}
    svc._prep_hint_tls = threading.local()
    svc.embeddings = threading.local()
    svc.vision = None
    svc.mcp = None
    svc.offline = True
    svc.fit_max_tokens = True
    svc.q4s = False
    svc.engine = types.SimpleNamespace(max_context=131072, info={}, starting=False, known_ctx=131072)
    return svc


class _FakeFuture:
    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


class _FakePool:
    def __init__(self, tok: _MarkedTokenizer):
        self._tok = tok
        self.calls = 0

    def submit(self, fn, text, args, kwargs):
        self.calls += 1
        ids, marks = self._tok.encode_marked(text, *args, **kwargs)
        return _FakeFuture((array.array("i", ids), marks))


class _SpyStdin:
    def __init__(self) -> None:
        self.buffer = io.BytesIO()
        self.writes: list[object] = []
        orig_write = self.buffer.write

        def _spy_write(b):
            self.writes.append(b)
            return orig_write(b)

        self.buffer.write = _spy_write  # type: ignore[method-assign]

    def flush(self) -> None:
        pass


class TestSinglePassJinjaRendering(unittest.TestCase):
    def test_single_pass_qwen4_warm_calls_render_once_and_bit_exact(self):
        svc = _make_qwen4_service()
        svc_ref = _make_qwen4_service()
        render_calls: list[bool] = []
        orig_render = svc.template.render

        def _counted_render(*args, **kwargs):
            render_calls.append(bool(kwargs.get("add_generation_prompt", True)))
            return orig_render(*args, **kwargs)

        svc.template.render = _counted_render  # type: ignore[method-assign]

        tools = [{"type": "function", "function": {"name": "search", "description": "Find docs", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
        conv1_t1 = [
            {"role": "system", "content": "System instructions with <think>literal</think> tag."},
            {"role": "user", "content": "First question mentioning </think> inline."},
        ]
        conv2_t1 = [
            {"role": "system", "content": "Different system prompt."},
            {"role": "user", "content": "Second cold conversation with <think>text</think>."},
        ]
        conv2_t2 = conv2_t1 + [
            {"role": "assistant", "reasoning_content": "Internal reasoning.", "content": "Answer one."},
            {"role": "user", "content": "Follow-up turn."},
        ]

        for kw in ({"reasoning_effort": "high"}, {"reasoning_effort": "off"}):
            with self.subTest(kw=kw):
                with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0", "STRATA_FAST_PROMPT_PREP": "1"}):
                    ref_c1 = svc_ref.encode_prompt(conv1_t1, tools, dict(kw), store=True)
                    ref_c2_t1 = svc_ref.encode_prompt(conv2_t1, tools, dict(kw), store=True)
                    ref_c2_t2 = svc_ref.encode_prompt(conv2_t2, tools, dict(kw), store=True)

                with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "2", "STRATA_FAST_PROMPT_PREP": "1"}):
                    # First cold call populates _gen_tail_cache
                    got_c1 = svc.encode_prompt(conv1_t1, tools, dict(kw), store=True)
                    self.assertEqual(got_c1, ref_c1)

                    # Second cold conversation (cache miss) MUST call template.render ONLY ONCE!
                    render_calls.clear()
                    got_c2_t1 = svc.encode_prompt(conv2_t1, tools, dict(kw), store=True)
                    self.assertEqual(got_c2_t1, ref_c2_t1)
                    self.assertEqual(len(render_calls), 1, f"expected 1 render on warm cold-miss, got {render_calls}")
                    self.assertIsNotNone(svc._prep_hint_tls.hint)
                    self.assertEqual(svc._prep_hint_tls.hint[3], len(got_c2_t1))

                    # Warm cache hit (after dummy_prefix warms) MUST call template.render ONLY ONCE!
                    got_c2_t2 = svc.encode_prompt(conv2_t2, tools, dict(kw), store=True)
                    self.assertEqual(got_c2_t2, ref_c2_t2)
                    conv2_t3 = conv2_t2 + [
                        {"role": "assistant", "reasoning_content": "More thought.", "content": "Answer two."},
                        {"role": "user", "content": "Third turn."},
                    ]
                    with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0"}):
                        ref_c2_t3 = svc_ref.encode_prompt(conv2_t3, tools, dict(kw), store=True)
                    render_calls.clear()
                    got_c2_t3 = svc.encode_prompt(conv2_t3, tools, dict(kw), store=True)
                    self.assertEqual(got_c2_t3, ref_c2_t3)
                    self.assertEqual(len(render_calls), 1, f"expected 1 render on warm cache-hit, got {render_calls}")

    def test_single_pass_hy4_assistant_last_role_empty_tail_parity(self):
        tpl_path = _TERMINAL_DIR / "tests" / "data" / "hy4" / "chat_template.jinja"
        if not tpl_path.is_file():
            self.skipTest("hy4 chat template fixture not present")
        svc = _make_qwen4_service()
        svc_ref = _make_qwen4_service()
        for s in (svc, svc_ref):
            s.family = None
            s.hy4 = True
            s.template = ChatTemplate(tpl_path)
            s.literals = literal_tags(s.template.source)

        msgs_user = [{"role": "user", "content": "Hello Hy4"}]
        msgs_asst = [{"role": "user", "content": "Hello Hy4"}, {"role": "assistant", "content": "Partial reply"}]
        for msgs in (msgs_user, msgs_asst):
            with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0"}):
                ref = svc_ref.encode_prompt(msgs, None, {"reasoning_effort": "high"}, store=True)
            with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "2"}):
                got = svc.encode_prompt(msgs, None, {"reasoning_effort": "high"}, store=True)
            self.assertEqual(got, ref)

    def test_non_splittable_template_fails_closed_to_exact_fallback(self):
        svc = _make_qwen4_service()
        svc.family = None

        class _MutatingTemplate:
            def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
                # Adversarial: add_generation_prompt=True mutates the body instead of appending a suffix.
                tag = "GEN" if add_generation_prompt else "HIST"
                return f"<|im_start|>{tag}:" + "|".join(m.get("content", "") for m in messages) + "<|im_end|>"

        svc.template = _MutatingTemplate()
        msgs = [{"role": "user", "content": "adversarial"}]
        with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0"}):
            ref = svc.encode_prompt(msgs, None, {}, store=False)
        with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "2"}):
            got = svc.encode_prompt(msgs, None, {}, store=True)
        self.assertEqual(got, ref)


class TestZeroCopyArrayTokenizationAndIpc(unittest.TestCase):
    def test_offload_proxy_encode_marked_array_avoids_tolist_roundtrip(self):
        base_tok = _MarkedTokenizer()
        pool = _FakePool(base_tok)
        with mock.patch.dict(os.environ, {"STRATA_TOK_OFFLOAD_MIN_CHARS": "8"}):
            proxy = server._OffloadTokenizerProxy(base_tok, pool)
        text = "<|im_start|>user\nhello zero-copy world<|im_end|>\n"

        ids_arr, marks = proxy.encode_marked_array(text, parse_special=True)
        self.assertIsInstance(ids_arr, array.array)
        self.assertEqual(ids_arr.typecode, "i")
        self.assertEqual(pool.calls, 1)
        ref_ids, ref_marks = base_tok.encode_marked(text, parse_special=True)
        self.assertEqual(ids_arr.tolist(), ref_ids)
        self.assertEqual(marks, ref_marks)

    def test_encode_prompt_and_prepare_as_array_end_to_end_bit_exact(self):
        base_tok = _MarkedTokenizer()
        pool = _FakePool(base_tok)
        with mock.patch.dict(os.environ, {"STRATA_TOK_OFFLOAD_MIN_CHARS": "8"}):
            proxy = server._OffloadTokenizerProxy(base_tok, pool)
        svc = _make_qwen4_service(tok=proxy)
        svc_ref = _make_qwen4_service()

        t1 = [{"role": "system", "content": "Sys."}, {"role": "user", "content": "Prompt turn one."}]
        t2 = t1 + [{"role": "assistant", "content": "Reply one."}, {"role": "user", "content": "Prompt turn two."}]

        with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "2", "STRATA_BINARY_IPC": "1"}):
            arr1, _, _ = svc.prepare(t1, None, {"reasoning_effort": "high"}, as_array=True)
            list1, _, _ = svc_ref.prepare(t1, None, {"reasoning_effort": "high"}, as_array=False)
            self.assertIsInstance(arr1, array.array)
            self.assertEqual(arr1.typecode, "i")
            self.assertIsInstance(list1, list)
            self.assertEqual(arr1.tolist(), list1)

            arr2, _, _ = svc.prepare(t2, None, {"reasoning_effort": "high"}, as_array=True)
            list2, _, _ = svc_ref.prepare(t2, None, {"reasoning_effort": "high"}, as_array=False)
            self.assertIsInstance(arr2, array.array)
            self.assertEqual(arr2.tolist(), list2)

            # Force prefix append preserves array('i') without TypeError
            arr_force, _, _ = svc.prepare(t1, None, {"reasoning_effort": "off"}, force="forced_call", as_array=True)
            list_force, _, _ = svc_ref.prepare(t1, None, {"reasoning_effort": "off"}, force="forced_call", as_array=False)
            self.assertIsInstance(arr_force, array.array)
            self.assertEqual(arr_force.tolist(), list_force)

            # _pack_ids_i32 returns the EXACT same array object (zero copy!)
            self.assertIs(server._pack_ids_i32(arr2), arr2)
            self.assertIs(server._select_bin_ids(arr2, None), arr2)

    def test_send_bin_and_send_batch_admit_zero_copy_memoryview_wire_exact(self):
        eng = server.StrataEngine.__new__(server.StrataEngine)
        eng.wlock = threading.Lock()
        eng.log = None
        eng.proc = types.SimpleNamespace(stdin=_SpyStdin())
        eng.exit_code = lambda: 0

        raw_list = [101, 202, 303, 404, 505, 606]
        arr = array.array("i", raw_list)
        mv_slice = memoryview(arr)[2:]

        # 1. _send_bin on array('i') matches list[int] wire bytes bit-for-bit
        eng._send_bin("BGENB 0 16", arr)
        wire_arr = eng.proc.stdin.buffer.getvalue()
        eng.proc.stdin = _SpyStdin()
        eng._send_bin("BGENB 0 16", raw_list)
        wire_list = eng.proc.stdin.buffer.getvalue()
        self.assertEqual(wire_arr, wire_list)

        # 2. _send_bin on memoryview slice passes the exact memoryview object (zero re-pack)
        eng.proc.stdin = _SpyStdin()
        eng._send_bin("BGEND 0 16 pfx=2 pfx_hash=deadbeef", mv_slice)
        wire_mv = eng.proc.stdin.buffer.getvalue()
        self.assertIs(eng.proc.stdin.writes[1], mv_slice)
        eng.proc.stdin = _SpyStdin()
        eng._send_bin("BGEND 0 16 pfx=2 pfx_hash=deadbeef", raw_list[2:])
        self.assertEqual(wire_mv, eng.proc.stdin.buffer.getvalue())

        # 3. _send_batch_admit on memoryview slice matches list wire bytes bit-for-bit
        eng.proc.stdin = _SpyStdin()
        eng._send_batch_admit([(0, "BGBD 0 16 pfx=2 pfx_hash=00000000", mv_slice)])
        badmit_mv = eng.proc.stdin.buffer.getvalue()
        self.assertIs(eng.proc.stdin.writes[2], mv_slice)
        eng.proc.stdin = _SpyStdin()
        eng._send_batch_admit([(0, "BGBD 0 16 pfx=2 pfx_hash=00000000", raw_list[2:])])
        self.assertEqual(badmit_mv, eng.proc.stdin.buffer.getvalue())

    def test_prefix_helpers_work_when_prompt_is_array_and_held_is_list(self):
        eng = server.StrataEngine.__new__(server.StrataEngine)
        eng.batch = 2
        eng.slot_held = [[10, 20, 30, server.StrataEngine.TURN_ID, 40, 50], [99, 98]]
        eng.slot_busy = [False, False]
        eng.slot_used = [1.0, 2.0]
        eng.slot_order = [0, 1]
        eng.slot_prompt = [[], []]
        eng.slot_cv = threading.Condition()
        eng.inkling_engine = False

        prompt_arr = array.array("i", [10, 20, 30, server.StrataEngine.TURN_ID, 40, 50, 60, 70])
        self.assertEqual(eng._slot_agree(0, prompt_arr, {}), 6)
        self.assertEqual(eng._slot_prefix(0, prompt_arr, {}), 6)
        self.assertEqual(eng._estimate_uncached_len(prompt_arr), 2)

        # Turn-boundary prefix match (when reply diverges after TURN_ID)
        prompt_next_turn = array.array("i", [10, 20, 30, server.StrataEngine.TURN_ID, 77, 88])
        self.assertEqual(eng._slot_agree(0, prompt_next_turn, {}), 4)
        self.assertEqual(eng._slot_prefix(0, prompt_next_turn, {}), 3)

        # _append_tokens preserves array('i')
        appended = server._append_tokens(prompt_arr, [80, 90], [100])
        self.assertIsInstance(appended, array.array)
        self.assertEqual(appended.tolist(), [10, 20, 30, server.StrataEngine.TURN_ID, 40, 50, 60, 70, 80, 90, 100])

    def test_add_generation_prompt_false_and_tools_tail_never_poison_cache(self):
        # Regression: add_generation_prompt=False must never poison _gen_tail_cache or _msg_prefix_cache.
        svc = _make_qwen4_service()
        svc_ref = _make_qwen4_service()
        m1 = [{"role": "system", "content": "Sys."}, {"role": "user", "content": "First."}]
        m2 = m1 + [{"role": "assistant", "content": "Reply."}, {"role": "user", "content": "Second."}]
        with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "2"}):
            got_false = svc.encode_prompt(m1, None, {"add_generation_prompt": False}, store=True)
            got_true = svc.encode_prompt(m1, None, {}, store=True)
            got_m2 = svc.encode_prompt(m2, None, {}, store=True)
        with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0"}):
            ref_false = svc_ref.encode_prompt(m1, None, {"add_generation_prompt": False}, store=False)
            ref_true = svc_ref.encode_prompt(m1, None, {}, store=False)
            ref_m2 = svc_ref.encode_prompt(m2, None, {}, store=False)
        self.assertEqual(got_false, ref_false)
        self.assertEqual(got_true, ref_true)
        self.assertEqual(got_m2, ref_m2)

        # Regression: tool-dependent gen tail, STRATA_MSG_PREFIX_CACHE=1 gating, and template swap.
        class _ToolTailTemplate:
            def __init__(self, tag: str) -> None:
                self.source = f"tool-tail:{tag}"
                self._tag = tag

            def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
                out = "".join(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n" for m in messages)
                if add_generation_prompt and tools:
                    out += f"<|im_start|>assistant\n[{self._tag}]\n"
                return out

        svc2 = _make_qwen4_service()
        svc2.family = None
        svc2.template = _ToolTailTemplate("A")
        tools = [{"type": "function", "function": {"name": "ping", "parameters": {}}}]
        m1_alt = [{"role": "system", "content": "Other sys."}, {"role": "user", "content": "Another turn."}]
        for mode in ("1", "2"):
            with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": mode}):
                got_no_tools = svc2.encode_prompt(m1, None, {}, store=True)
                got_with_tools = svc2.encode_prompt(m1, tools, {}, store=True)
                got_alt_tools = svc2.encode_prompt(m1_alt, tools, {}, store=True)
            with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0"}):
                ref_no_tools = svc2.encode_prompt(m1, None, {}, store=False)
                ref_with_tools = svc2.encode_prompt(m1, tools, {}, store=False)
                ref_alt_tools = svc2.encode_prompt(m1_alt, tools, {}, store=False)
            self.assertEqual(got_no_tools, ref_no_tools)
            self.assertEqual(got_with_tools, ref_with_tools)
            self.assertEqual(got_alt_tools, ref_alt_tools)

        # Swap template source on the same Service instance -> cache key must not alias.
        svc2.template = _ToolTailTemplate("B")
        with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "2"}):
            got_b = svc2.encode_prompt(m1, tools, {}, store=True)
        with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0"}):
            ref_b = svc2.encode_prompt(m1, tools, {}, store=False)
        self.assertEqual(got_b, ref_b)

    def test_focused_recovery_prompt_and_forget_prompt_accept_array_ids(self):
        from serve.server_parts.base import HIGH_EFFORT, IM_END, LOW_EFFORT, focused_recovery_prompt

        class _CodecTok:
            def __init__(self) -> None:
                self._vocab = {
                    "<|im_start|>": 1,
                    "system\n": 2,
                    HIGH_EFFORT: 3,
                    LOW_EFFORT: 4,
                    IM_END: 5,
                    "\nuser": 6,
                }
                self._rev = {v: k for k, v in self._vocab.items()}

            def encode(self, text: str, parse_special: bool = True):
                if text in self._vocab:
                    return [self._vocab[text]]
                return [ord(c) + 100 for c in text]

            def decode(self, ids):
                return "".join(self._rev[int(x)] for x in ids if int(x) in self._rev)

        ctok = _CodecTok()
        prompt_list = [1, 2, 3, 5, 6]
        gen_list = [200, 201]
        ref = focused_recovery_prompt(ctok, prompt_list, gen_list)
        got = focused_recovery_prompt(ctok, array.array("i", prompt_list), array.array("i", gen_list))
        self.assertEqual(ref, [1, 2, 4, 5, 6, 200, 201])
        self.assertEqual(got, ref)

        # PromptEncoder.forget + Service.forget_prompt must evict when given array('i')
        svc = _make_qwen4_service()
        msgs = [{"role": "user", "content": "refuse me on context overflow"}]
        with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0"}):
            ids_arr = svc.encode_prompt(msgs, None, {}, store=True, as_array=True)
        self.assertIsInstance(ids_arr, array.array)
        self.assertEqual(len(svc.prompts.entries), 1)
        svc.forget_prompt(ids_arr)
        self.assertEqual(len(svc.prompts.entries), 0)


if __name__ == "__main__":
    unittest.main()
