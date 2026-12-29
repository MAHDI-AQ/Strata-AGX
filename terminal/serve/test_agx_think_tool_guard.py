"""Comprehensive tests for Strata-AGX `<think>` Budget vs `<tool_call>` Guard (`vLLM #44676`),
Post-`</think>` Guided Schema Masking, Split-Token SSE Streaming, and `repeat_penalty = 1.0` Safety.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import unittest
from unittest import mock
import urllib.request
from pathlib import Path

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve.agx.think_tool_guard import (  # noqa: E402
    JsonRootMaskProvider,
    PostThinkSchemaMaskController,
    ThinkToolBudgetGuard,
    decode_mask_words_b64,
    encode_mask_words_b64,
    ensure_safe_repeat_penalty,
    extract_post_think_content,
    mask_allows_token,
)
from serve.frontend import ChatTemplate, JsonOutputParser  # noqa: E402
from serve.server import (  # noqa: E402
    HOLD_KEY,
    REASONING_WRAP_UP,
    ByteTokenizer,
    MockEngine,
    Service,
    StrataEngine,
    serve,
)

ROOT = TERMINAL_DIR

WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Look up weather forecast.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "units": {"type": "string"},
                    "notes": {"type": "string"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]


class ThinkToolTokenizer(ByteTokenizer):
    """ByteTokenizer with dedicated single tokens for `<think>` and `</think>`."""

    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    ALWAYS = ("<think>", "</think>")


class SplitPieceTokenizer(ByteTokenizer):
    """Tokenizer supporting custom multi-byte pieces so tests can force exact splits like `<tool_` + `call>`."""

    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    ALWAYS = ("<think>", "</think>")

    def __init__(self, extra_pieces: list[str] | None = None):
        super().__init__()
        self._extra_to_id: dict[str, int] = {}
        self._id_to_extra: dict[int, str] = {}
        base = len(self.SPECIALS) + 256
        for idx, piece in enumerate(extra_pieces or ()):
            tid = base + idx
            self._extra_to_id[piece] = tid
            self._id_to_extra[tid] = piece

    def piece_id(self, piece: str) -> int:
        return self._extra_to_id[piece]

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        buf: list[int] = []
        for tid in ids:
            if tid in self._id_to_extra:
                if buf:
                    out.append(super().decode(buf))
                    buf.clear()
                out.append(self._id_to_extra[tid])
            else:
                buf.append(tid)
        if buf:
            out.append(super().decode(buf))
        return "".join(out)


class ScriptedHoldEngine:
    """Deterministic stub engine honouring `GEN hold=N:ID` (and optional custom token splits)."""

    def __init__(
        self,
        tok,
        script_ids: list[int],
        *,
        can_hold: bool = True,
        post_wrap_reply: str = "Fallback answer.",
        wrap_up_text: str = REASONING_WRAP_UP,
    ) -> None:
        self.tok = tok
        self.max_context = 8192
        self.can_hold = can_hold
        self.can_hold_batch = False
        self.batch = 0
        self.script_ids = list(script_ids)
        self.end_ids = tok.encode("<|im_end|>", parse_special=True)
        self.think_end = tok.encode("</think>", parse_special=True)[0]
        self.wrap_ids = tok.encode(wrap_up_text, parse_special=True)
        self.post_wrap_ids = tok.encode(post_wrap_reply, parse_special=True) + self.end_ids
        self.turn: list[int] | None = None
        self.passes: list[dict] = []
        self.sampling_log: list[dict | None] = []
        self.last: dict = {}

    def _remaining(self, ids: list[int]) -> list[int]:
        full = self.script_ids + self.end_ids
        if self.turn is not None and ids[: len(self.turn)] == self.turn:
            so_far = ids[len(self.turn) :]
            if self.wrap_ids and so_far[-len(self.wrap_ids) :] == self.wrap_ids:
                return list(self.post_wrap_ids)
            if full[: len(so_far)] == so_far:
                return full[len(so_far) :]
        self.turn = list(ids)
        return full

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        ids = list(ids)
        self.sampling_log.append(dict(sampling) if isinstance(sampling, dict) else sampling)
        hold = (sampling or {}).get(HOLD_KEY) if self.can_hold else None
        out = self._remaining(ids)
        hold_n = hold[0] if hold else -1
        hold_id = hold[1] if hold else -1
        sent: list[int] = []
        finish = "length"
        row = {"prompt_len": len(ids), "hold": hold}
        self.passes.append(row)
        try:
            for t in out:
                if cancel.is_set():
                    finish = "cancel"
                    return
                cap = min(max_new, hold_n) if hold_n > 0 else max_new
                if len(sent) >= cap:
                    break
                sent.append(t)
                if hold_n > 0 and t == hold_id:
                    hold_n = -1
                if t in self.end_ids:
                    finish = "stop"
                    yield t
                    return
                yield t
            if hold_n > 0 and len(sent) >= hold_n and len(sent) < max_new:
                finish = "hold"
        finally:
            row.update(sent=len(sent), finish=finish)
            self.last = {"finish": finish, "reused": 0, "prompt_read": len(ids), "generated": len(sent)}


class TestThinkToolBudgetGuardUnit(unittest.TestCase):
    def test_implicit_tool_call_terminates_budget_immediately(self):
        guard = ThinkToolBudgetGuard(thinking=True)
        self.assertTrue(guard.in_thinking)
        self.assertTrue(guard.allow_budget_wrap())

        tr1 = guard.observe("Checking the user request.\n")
        self.assertFalse(tr1.terminated_now)
        self.assertTrue(guard.in_thinking)

        tr2 = guard.observe("<tool_call>")
        self.assertTrue(tr2.terminated_now)
        self.assertEqual(tr2.reason, "tool_call")
        self.assertEqual(tr2.opener, "<tool_call>")
        self.assertFalse(guard.in_thinking)
        self.assertTrue(guard.think_budget_terminated)
        self.assertTrue(guard.ended_by_tool_call)
        self.assertFalse(guard.allow_budget_wrap())
        self.assertTrue(guard.should_strip_engine_hold())

    def test_split_token_tool_call_sets_pending_opener_then_terminates(self):
        guard = ThinkToolBudgetGuard(thinking=True)
        guard.observe("Plan.\n")

        tr_half = guard.observe("<tool_")
        self.assertFalse(tr_half.terminated_now)
        self.assertTrue(tr_half.pending_opener)
        self.assertTrue(guard.pending_opener)
        self.assertFalse(guard.allow_budget_wrap())

        tr_rest = guard.observe("call>")
        self.assertTrue(tr_rest.terminated_now)
        self.assertEqual(tr_rest.reason, "tool_call")
        self.assertFalse(guard.pending_opener)
        self.assertTrue(guard.ended_by_tool_call)
        self.assertFalse(guard.allow_budget_wrap())

    def test_quoted_and_midsentence_tool_call_do_not_terminate_thinking(self):
        for text in (
            "I should remember `<tool_call>` syntax.\nStill thinking.",
            "Example:\n```\n<tool_call>\n{\"name\":\"x\"}\n</tool_call>\n```\nMore thought.",
            "I could run <tool_call> later if needed.",
        ):
            with self.subTest(text=text):
                guard = ThinkToolBudgetGuard(thinking=True)
                tr = guard.observe(text)
                self.assertFalse(tr.terminated_now)
                self.assertTrue(guard.in_thinking)
                self.assertFalse(guard.ended_by_tool_call)

    def test_glued_and_custom_openers_terminate_thinking(self):
        guard_glued = ThinkToolBudgetGuard(thinking=True)
        tr = guard_glued.observe("Checking tests:<tool_call>")
        self.assertTrue(tr.terminated_now)
        self.assertTrue(guard_glued.ended_by_tool_call)

        guard_custom = ThinkToolBudgetGuard(thinking=True, tool_openers=("[TOOL_CALLS]",))
        tr1 = guard_custom.observe("Step 1.\n[TOOL_")
        self.assertTrue(tr1.pending_opener)
        tr2 = guard_custom.observe("CALLS]")
        self.assertTrue(tr2.terminated_now)
        self.assertEqual(tr2.opener, "[TOOL_CALLS]")


class TestEndToEndThinkBudgetAndToolCalls(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {"STRATA_THINK_TOOL_GUARD": "1"}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _serve(self, engine, tok, *, parser_cls=None):
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        if parser_cls is not None:
            svc.parser_cls = parser_cls
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return svc, f"http://127.0.0.1:{httpd.server_address[1]}"

    def _post(self, base: str, path: str, body: dict):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            if "event-stream" in resp.headers.get("Content-Type", ""):
                return resp.status, raw
            return resp.status, json.loads(raw)

    def test_implicit_json_tool_call_inside_think_under_tight_budget_no_corrupt_json(self):
        """vLLM #44676: tight budget must NEVER inject `</think>` inside tool-call JSON arguments."""
        tok = ThinkToolTokenizer()
        script = (
            "Need weather.\n"
            "<tool_call>\n"
            '{"name": "get_weather", "arguments": {"city": "Paris", "units": "metric", '
            '"notes": "include 7-day precipitation and hourly wind profile"}}\n'
            "</tool_call>"
        )
        for can_hold in (False, True):
            with self.subTest(can_hold=can_hold):
                eng = ScriptedHoldEngine(tok, tok.encode(script, parse_special=True), can_hold=can_hold)
                _, base = self._serve(eng, tok)
                code, reply = self._post(
                    base,
                    "/v1/chat/completions",
                    {
                        "model": "m",
                        "messages": [{"role": "user", "content": "Weather in Paris?"}],
                        "tools": WEATHER_TOOLS,
                        "reasoning_budget_tokens": 25,
                        "max_tokens": 400,
                    },
                )
                self.assertEqual(code, 200)
                choice = reply["choices"][0]
                msg = choice["message"]
                self.assertEqual(choice["finish_reason"], "tool_calls")
                self.assertEqual(len(msg["tool_calls"]), 1)
                fn = msg["tool_calls"][0]["function"]
                self.assertEqual(fn["name"], "get_weather")
                args = json.loads(fn["arguments"])
                self.assertEqual(
                    args,
                    {
                        "city": "Paris",
                        "units": "metric",
                        "notes": "include 7-day precipitation and hourly wind profile",
                    },
                )
                self.assertNotIn("</think>", fn["arguments"])
                self.assertNotIn("thought about this long enough", fn["arguments"])
                self.assertEqual(msg.get("reasoning_content"), "Need weather.\n")
                if can_hold:
                    # Pass 1 hit engine hold mid-call; Pass 2 MUST strip HOLD_KEY so call completes cleanly.
                    self.assertEqual(len(eng.passes), 2)
                    self.assertIsNotNone(eng.passes[0]["hold"])
                    self.assertIsNone(eng.passes[1]["hold"])
                else:
                    self.assertEqual(len(eng.passes), 1)

    def test_implicit_xml_tool_call_inside_think_under_tight_budget(self):
        tok = ThinkToolTokenizer()
        script = (
            "Plan.\n"
            "<tool_call>\n"
            "<function=read_file>\n"
            "<parameter=path>\n"
            "terminal/serve/agx/think_tool_guard.py\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        eng = ScriptedHoldEngine(tok, tok.encode(script, parse_special=True), can_hold=True)
        _, base = self._serve(eng, tok)
        code, reply = self._post(
            base,
            "/v1/chat/completions",
            {
                "model": "m",
                "messages": [{"role": "user", "content": "Read the guard module."}],
                "tools": WEATHER_TOOLS,
                "thinking_budget": 20,
                "max_tokens": 400,
            },
        )
        self.assertEqual(code, 200)
        choice = reply["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        tc = choice["message"]["tool_calls"][0]["function"]
        self.assertEqual(tc["name"], "read_file")
        self.assertEqual(json.loads(tc["arguments"]), {"path": "terminal/serve/agx/think_tool_guard.py"})
        self.assertNotIn("</think>", tc["arguments"])

    def test_streaming_sse_split_tool_call_across_budget_boundary(self):
        """Split tokens `<tool_` + `call>` straddling `budget` must NOT inject `</think>` over SSE."""
        pieces = [
            "Check ",
            "now.\n",
            "<tool_",
            "call>",
            '\n{"name": "get_weather", ',
            '"arguments": {"city": "Tokyo", ',
            '"units": "metric"}}\n',
            "</tool_",
            "call>",
        ]
        tok = SplitPieceTokenizer(pieces)
        script_ids = [tok.piece_id(p) for p in pieces]
        # Budget = 3 hits RIGHT on token #3 (`<tool_`), before `call>` arrives on token #4!
        for can_hold in (False, True):
            with self.subTest(can_hold=can_hold):
                eng = ScriptedHoldEngine(tok, script_ids, can_hold=can_hold)
                _, base = self._serve(eng, tok, parser_cls=JsonOutputParser)
                code, raw_sse = self._post(
                    base,
                    "/v1/chat/completions",
                    {
                        "model": "m",
                        "messages": [{"role": "user", "content": "Tokyo weather?"}],
                        "tools": WEATHER_TOOLS,
                        "reasoning_budget_tokens": 3,
                        "max_tokens": 200,
                        "stream": True,
                    },
                )
                self.assertEqual(code, 200)
                self.assertIn("data: [DONE]", raw_sse)
                self.assertNotIn("</think>", raw_sse)
                self.assertNotIn("thought about this long enough", raw_sse)
                chunks = [json.loads(line[6:]) for line in raw_sse.splitlines() if line.startswith("data: {")]
                reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
                self.assertEqual(reasoning, "Check now.\n")
                acc: dict[int, dict[str, str]] = {}
                finish = None
                for c in chunks:
                    delta = c["choices"][0]["delta"]
                    for tc in delta.get("tool_calls") or []:
                        slot = acc.setdefault(tc["index"], {"name": "", "arguments": ""})
                        fn = tc.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
                    if c["choices"][0].get("finish_reason"):
                        finish = c["choices"][0]["finish_reason"]
                self.assertEqual(finish, "tool_calls")
                self.assertEqual(len(acc), 1)
                self.assertEqual(acc[0]["name"], "get_weather")
                self.assertEqual(json.loads(acc[0]["arguments"]), {"city": "Tokyo", "units": "metric"})

    def test_normal_think_truncation_unchanged_without_tool_call(self):
        tok = ThinkToolTokenizer()
        thought = "Step by step reasoning about modular arithmetic. " * 4
        script = thought + "</think>\n\nThe answer is 42."
        eng = ScriptedHoldEngine(
            tok,
            tok.encode(script, parse_special=True),
            can_hold=True,
            post_wrap_reply="The answer is 42.",
        )
        _, base = self._serve(eng, tok)
        code, reply = self._post(
            base,
            "/v1/chat/completions",
            {
                "model": "m",
                "messages": [{"role": "user", "content": "Solve it."}],
                "reasoning_budget_tokens": 20,
                "max_tokens": 400,
            },
        )
        self.assertEqual(code, 200)
        msg = reply["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], thought[:20] + REASONING_WRAP_UP.split("</think>")[0])
        self.assertEqual(msg["content"], "The answer is 42.")
        self.assertEqual(len(eng.passes), 2)

    def test_raw_completions_implicit_tool_call_terminates_budget(self):
        tok = ThinkToolTokenizer()
        script = 'Plan.\n<tool_call>\n{"name":"f","arguments":{"a":123456789}}\n</tool_call>'
        eng = ScriptedHoldEngine(tok, tok.encode(script, parse_special=True), can_hold=False)
        _, base = self._serve(eng, tok)
        code, reply = self._post(
            base,
            "/v1/completions",
            {
                "model": "m",
                "prompt": "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n",
                "reasoning_budget_tokens": 12,
                "max_tokens": 200,
            },
        )
        self.assertEqual(code, 200)
        text = reply["choices"][0]["text"]
        self.assertEqual(text, script)
        self.assertNotIn("</think>", text)

    def test_back_to_back_multiple_implicit_tool_calls_under_tight_budget(self):
        tok = ThinkToolTokenizer()
        script = (
            "Need both.\n"
            '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "read_file", "arguments": {"path": "b.py"}}\n</tool_call>'
        )
        eng = ScriptedHoldEngine(tok, tok.encode(script, parse_special=True), can_hold=True)
        _, base = self._serve(eng, tok)
        code, reply = self._post(
            base,
            "/v1/chat/completions",
            {
                "model": "m",
                "messages": [{"role": "user", "content": "Read both files."}],
                "tools": WEATHER_TOOLS,
                "reasoning_budget_tokens": 18,
                "max_tokens": 400,
            },
        )
        self.assertEqual(code, 200)
        choice = reply["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        tcs = choice["message"]["tool_calls"]
        self.assertEqual(len(tcs), 2)
        self.assertEqual([json.loads(tc["function"]["arguments"])["path"] for tc in tcs], ["a.py", "b.py"])
        for tc in tcs:
            self.assertNotIn("</think>", tc["function"]["arguments"])

    def test_quoted_tool_call_in_backticks_still_honors_think_budget(self):
        tok = ThinkToolTokenizer()
        thought = "Remember `<tool_call>` format. " + ("Still thinking deeply about steps. " * 4)
        script = thought + "</think>\n\nDone."
        eng = ScriptedHoldEngine(tok, tok.encode(script, parse_special=True), can_hold=True, post_wrap_reply="Done.")
        _, base = self._serve(eng, tok)
        code, reply = self._post(
            base,
            "/v1/chat/completions",
            {
                "model": "m",
                "messages": [{"role": "user", "content": "Explain."}],
                "tools": WEATHER_TOOLS,
                "reasoning_budget_tokens": 40,
                "max_tokens": 400,
            },
        )
        self.assertEqual(code, 200)
        msg = reply["choices"][0]["message"]
        self.assertEqual(msg["content"], "Done.")
        self.assertIn("thought about this long enough", msg["reasoning_content"])
        self.assertEqual(len(eng.passes), 2)

    def test_char_by_char_split_tool_call_across_budget_sse(self):
        tok = ThinkToolTokenizer()
        script = 'Plan.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Oslo"}}\n</tool_call>'
        # "Plan.\n" = 6 bytes; budget=7 lands squarely on '<' (first byte of '<tool_call>')!
        eng = ScriptedHoldEngine(tok, tok.encode(script, parse_special=True), can_hold=False)
        _, base = self._serve(eng, tok)
        code, raw_sse = self._post(
            base,
            "/v1/chat/completions",
            {
                "model": "m",
                "messages": [{"role": "user", "content": "Oslo weather?"}],
                "tools": WEATHER_TOOLS,
                "reasoning_budget_tokens": 7,
                "max_tokens": 300,
                "stream": True,
            },
        )
        self.assertEqual(code, 200)
        self.assertNotIn("</think>", raw_sse)
        chunks = [json.loads(line[6:]) for line in raw_sse.splitlines() if line.startswith("data: {")]
        args_str = "".join(
            (tc.get("function") or {}).get("arguments") or ""
            for c in chunks
            for tc in (c["choices"][0]["delta"].get("tool_calls") or [])
        )
        self.assertEqual(json.loads(args_str), {"city": "Oslo"})

    def test_nested_braces_and_escaped_quotes_in_json_root_mask_provider(self):
        vocab = [
            "{",                  # 0
            '"code":"if(a){\\"}\\""',  # 1
            "}",                  # 2
            "trailing_garbage",   # 3
            "<|im_end|>",         # 4
        ]
        prov = JsonRootMaskProvider(vocab, eos_ids=[4])
        self.assertTrue(prov.advance(0))
        self.assertTrue(prov.advance(1))
        # Still inside root object after escaped `}` inside string!
        self.assertIn(2, prov.allowed_tokens())
        self.assertNotIn(4, prov.allowed_tokens())
        self.assertTrue(prov.advance(2))
        # Closed: only EOS allowed, trailing garbage masked out.
        self.assertIn(4, prov.allowed_tokens())
        self.assertNotIn(3, prov.allowed_tokens())

    def test_concurrent_threads_guard_isolation(self):
        tok = ThinkToolTokenizer()
        tool_script = 'Think.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "x.py"}}\n</tool_call>'
        normal_thought = "Long analysis text here. " * 6
        normal_script = normal_thought + "</think>\n\nPlain answer."

        eng1 = ScriptedHoldEngine(tok, tok.encode(tool_script, parse_special=True), can_hold=False)
        eng2 = ScriptedHoldEngine(tok, tok.encode(normal_script, parse_special=True), can_hold=False, post_wrap_reply="Plain answer.")
        _, base1 = self._serve(eng1, tok)
        _, base2 = self._serve(eng2, tok)
        results: dict[str, dict] = {}

        def run1():
            _, results["tool"] = self._post(
                base1,
                "/v1/chat/completions",
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "Read x.py"}],
                    "tools": WEATHER_TOOLS,
                    "reasoning_budget_tokens": 10,
                    "max_tokens": 300,
                },
            )

        def run2():
            _, results["normal"] = self._post(
                base2,
                "/v1/chat/completions",
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "Analyze"}],
                    "reasoning_budget_tokens": 20,
                    "max_tokens": 300,
                },
            )

        t1 = threading.Thread(target=run1)
        t2 = threading.Thread(target=run2)
        t1.start()
        t2.start()
        t1.join(30)
        t2.join(30)
        self.assertEqual(results["tool"]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(json.loads(results["tool"]["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]), {"path": "x.py"})
        self.assertEqual(results["normal"]["choices"][0]["message"]["content"], "Plain answer.")
        self.assertIn("thought about this long enough", results["normal"]["choices"][0]["message"]["reasoning_content"])


class TestPostThinkGuidedSchemaMasking(unittest.TestCase):
    def _build_vocab(self):
        vocab = [
            "Thinking ",    # 0
            "about ",       # 1
            "{not_json}",   # 2
            "</thi",        # 3
            "nk>",          # 4
            "</think>",     # 5 (special)
            "\n",           # 6
            "{",            # 7
            '"ok":',        # 8
            "true",         # 9
            "}",            # 10
            "prose",        # 11
            "<tool_call>",  # 12
            "<|im_end|>",   # 13 (EOS)
        ]
        return vocab

    def test_schema_mask_activates_strictly_after_think_close_special_token(self):
        vocab = self._build_vocab()
        provider = JsonRootMaskProvider(vocab, eos_ids=[13])
        ctrl = PostThinkSchemaMaskController(
            thinking=True,
            vocab_size=len(vocab),
            mask_provider=provider,
            think_end_id=5,
            tool_opener_ids=(12,),
            with_tools=True,
        )
        # Inside <think>: MUST be MF cut=5,12 (never MK/MKN).
        self.assertFalse(ctrl.schema_active)
        self.assertEqual(ctrl.answer_mq(draft_ids=[0, 1]), "MF cut=5,12")
        ctrl.on_committed(0, vocab[0])
        ctrl.on_committed(2, vocab[2])  # `{not_json}` inside thinking must NOT trip JSON parser
        self.assertEqual(ctrl.phase, ctrl.PHASE_REASONING)
        self.assertEqual(ctrl.answer_mq(), "MF cut=5,12")

        # Commit `</think>` -> schema activates strictly AFTER it!
        ctrl.on_committed(5, vocab[5])
        self.assertTrue(ctrl.schema_active)
        reply = ctrl.answer_mq(draft_ids=[], supports_mkn=False)
        self.assertTrue(reply.startswith("MK "), reply)
        words = decode_mask_words_b64(reply[3:])
        self.assertTrue(mask_allows_token(words, 7))     # `{` allowed
        self.assertTrue(mask_allows_token(words, 6))     # `\n` whitespace allowed before `{`
        self.assertFalse(mask_allows_token(words, 11))   # `prose` forbidden before `{`
        self.assertFalse(mask_allows_token(words, 5))    # `</think>` forbidden inside JSON

        # Multi-row speculative MKN reply over `{`, `"ok":`, `true`, `}`:
        mkn = ctrl.answer_mq(draft_ids=[7, 8, 9, 10], supports_mkn=True)
        self.assertTrue(mkn.startswith("MKN 5 "), mkn)
        rows = mkn.split()[2:]
        self.assertEqual(len(rows), 5)
        # After `}` (row 4), ONLY EOS / whitespace are allowed (trailing prose is masked out!).
        after_close = decode_mask_words_b64(rows[4])
        self.assertTrue(mask_allows_token(after_close, 13))   # EOS allowed
        self.assertTrue(mask_allows_token(after_close, 6))    # `\n` allowed
        self.assertFalse(mask_allows_token(after_close, 11))  # trailing prose forbidden

    def test_split_think_close_text_activates_mask_strictly_after_completion(self):
        vocab = self._build_vocab()
        provider = JsonRootMaskProvider(vocab, eos_ids=[13])
        ctrl = PostThinkSchemaMaskController(
            thinking=True,
            vocab_size=len(vocab),
            mask_provider=provider,
            think_end_id=None,  # simulate multi-token `</thi` + `nk>`
        )
        ctrl.on_committed(3, "</thi")
        self.assertFalse(ctrl.schema_active)
        self.assertEqual(ctrl.answer_mq(), "MF")

        ctrl.on_committed(4, "nk>")
        self.assertTrue(ctrl.schema_active)
        self.assertTrue(ctrl.answer_mq(supports_mkn=False).startswith("MK "))

    def test_tool_call_inside_think_bypasses_schema_mask(self):
        vocab = self._build_vocab()
        provider = JsonRootMaskProvider(vocab, eos_ids=[13])
        ctrl = PostThinkSchemaMaskController(
            thinking=True,
            vocab_size=len(vocab),
            mask_provider=provider,
            think_end_id=5,
            tool_opener_ids=(12,),
            with_tools=True,
        )
        ctrl.on_committed(0, "Thinking ")
        ctrl.on_committed(12, "<tool_call>")
        self.assertEqual(ctrl.phase, ctrl.PHASE_TOOL_BYPASS)
        self.assertFalse(ctrl.schema_active)
        self.assertEqual(ctrl.answer_mq(), "MF")

    def test_bitmask_roundtrip_and_post_think_extraction(self):
        b64 = encode_mask_words_b64([0, 7, 31, 32, 63], 64)
        words = decode_mask_words_b64(b64)
        self.assertEqual(len(words), 2)
        for tid in (0, 7, 31, 32, 63):
            self.assertTrue(mask_allows_token(words, tid))
        for tid in (1, 8, 30, 33, 62):
            self.assertFalse(mask_allows_token(words, tid))
        self.assertEqual(
            extract_post_think_content('Draft {"wrong": 1} first.</think>\n{"right": 2}'),
            '{"right": 2}',
        )

    def test_http_response_format_with_thinking_containing_json_braces(self):
        tok = ThinkToolTokenizer()
        script = 'Drafting {"temp": 0} inside thinking.</think>\n{"status": "ok", "count": 3}'
        eng = MockEngine(tok, script, max_context=8192)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        schema = {
            "type": "object",
            "properties": {"status": {"type": "string"}, "count": {"type": "integer"}},
            "required": ["status", "count"],
            "additionalProperties": False,
        }
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "Return status JSON."}],
                    "reasoning_effort": "low",
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "status_out", "strict": True, "schema": schema},
                    },
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            reply = json.loads(resp.read().decode("utf-8"))
        msg = reply["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], 'Drafting {"temp": 0} inside thinking.')
        self.assertEqual(json.loads(msg["content"]), {"status": "ok", "count": 3})


class TestRepeatPenaltySafety(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {"STRATA_GUARD_JSON_REPEAT_PENALTY": "1"}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_repeat_penalty_1_0_preserved_for_tools_and_json_over_global_default(self):
        tok = ThinkToolTokenizer()
        eng = ScriptedHoldEngine(tok, tok.encode('</think>\n{"ok": true}', parse_special=True), can_hold=False)
        svc = Service(
            eng,
            tok,
            ChatTemplate(ROOT / "serve/chat_template.jinja"),
            sampling_defaults={"temperature": 0.7, "repetition_penalty": 1.15},
        )
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def send(body):
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        # 1. Structured JSON request with no explicit repeat_penalty -> pinned safely to 1.0 (off on wire).
        eng.sampling_log.clear()
        code, _ = send(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "JSON"}],
                "response_format": {"type": "json_object"},
                "reasoning_effort": "low",
            }
        )
        self.assertEqual(code, 200)
        self.assertEqual(eng.sampling_log[-1].get("repetition_penalty"), 1.0)
        self.assertNotIn("penalty_repeat=", StrataEngine.sampling_keys(eng.sampling_log[-1]))

        # 2. Tool-calling request with no explicit repeat_penalty -> pinned safely to 1.0.
        eng.sampling_log.clear()
        code, _ = send(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "Call tool"}],
                "tools": WEATHER_TOOLS,
                "reasoning_effort": "low",
            }
        )
        self.assertEqual(code, 200)
        self.assertEqual(eng.sampling_log[-1].get("repetition_penalty"), 1.0)
        self.assertNotIn("penalty_repeat=", StrataEngine.sampling_keys(eng.sampling_log[-1]))

        # 3. Plain prose chat request still inherits configured sampling_defaults repetition_penalty=1.15.
        eng.sampling_log.clear()
        code, _ = send(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "Hello"}],
                "reasoning_effort": "low",
            }
        )
        self.assertEqual(code, 200)
        self.assertEqual(eng.sampling_log[-1].get("repetition_penalty"), 1.15)
        self.assertIn("penalty_repeat=1.15", StrataEngine.sampling_keys(eng.sampling_log[-1]))

        # 4. Explicit per-request override is respected even on tool requests.
        eng.sampling_log.clear()
        code, _ = send(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "Call tool"}],
                "tools": WEATHER_TOOLS,
                "repeat_penalty": 1.05,
                "reasoning_effort": "low",
            }
        )
        self.assertEqual(code, 200)
        self.assertEqual(eng.sampling_log[-1].get("repetition_penalty"), 1.05)

    def test_ensure_safe_repeat_penalty_preserves_identity_when_no_override_needed(self):
        class _DummySvc:
            sampling_defaults = {"temperature": 0.7}
            shared = {}

        sampling = {"temperature": 0.0, "reasoning_budget_tokens": 20}
        out = ensure_safe_repeat_penalty(_DummySvc(), sampling, tools=WEATHER_TOOLS)
        self.assertIs(out, sampling)

    def test_ensure_safe_repeat_penalty_respects_model_card_sampling(self):
        from serve.server_parts import http_api

        class _CardSvc:
            model_arch = "synthetic_card_rp"
            sampling_defaults = {}
            shared = {}

        sampling = {"temperature": 0.7}
        with mock.patch.object(
            http_api,
            "model_card_sampling",
            return_value={"temperature": 0.7, "repetition_penalty": 1.12},
        ) as m_card:
            out = ensure_safe_repeat_penalty(_CardSvc(), sampling, tools=WEATHER_TOOLS, thinking=True)
            m_card.assert_called_once_with("synthetic_card_rp", True)
            self.assertEqual(out.get("repetition_penalty"), 1.0)
            # When shared explicitly resets repetition_penalty to 1.0, preserve sampling identity.
            _CardSvc.shared = {"repetition_penalty": 1.0}
            out_reset = ensure_safe_repeat_penalty(_CardSvc(), sampling, tools=WEATHER_TOOLS, thinking=True)
            self.assertIs(out_reset, sampling)


class TestDefaultOffAndGuardLatchRegressions(unittest.TestCase):
    def test_default_env_leaves_guard_repeat_penalty_and_frontend_hook_off(self):
        from serve.frontend import OutputParser
        from serve.agx.think_tool_guard import _guard_enabled, _repeat_penalty_guard_enabled

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_THINK_TOOL_GUARD", None)
            os.environ.pop("STRATA_GUARD_JSON_REPEAT_PENALTY", None)
            self.assertFalse(_guard_enabled())
            self.assertFalse(_repeat_penalty_guard_enabled())

            # OutputParser stays unwrapped and upstream-identical (isinstance / exact type).
            p = OutputParser(thinking=True, tools=WEATHER_TOOLS)
            self.assertIs(type(p), OutputParser)

            # repeat_penalty is NOT clamped when STRATA_GUARD_JSON_REPEAT_PENALTY is unset.
            class _SvcWithRp:
                sampling_defaults = {"repetition_penalty": 1.15}
                shared = {}

            s = {"temperature": 0.7}
            self.assertIs(ensure_safe_repeat_penalty(_SvcWithRp(), s, tools=WEATHER_TOOLS), s)

            # frontend.py AGX-HOOK:rcall_json stays upstream-identical when unset.
            p_json = OutputParser(thinking=True, tools=WEATHER_TOOLS, recover=True)
            evs = p_json.feed('Checking: <tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>')
            self.assertFalse(any(e.kind == "tool_call" for e in evs))

    def test_no_schemas_never_latches_ended_by_tool_call_or_spoofs_state(self):
        from serve.frontend import OutputParser
        from serve.agx.think_tool_guard import GuardedParserProxy

        inner = OutputParser(thinking=True, tools=None)
        guard = ThinkToolBudgetGuard(thinking=True, has_schemas=False)
        proxy = GuardedParserProxy(inner, guard)
        proxy.feed('Let me mention:\n<tool_call>\n{"name":"fake","arguments":{}}\n</tool_call>')
        self.assertFalse(guard.ended_by_tool_call)
        self.assertNotEqual(proxy.state, "tool_call")

    def test_rejected_tool_call_clears_latch_and_restores_reasoning_state(self):
        from serve.frontend import OutputParser
        from serve.agx.think_tool_guard import GuardedParserProxy

        inner = OutputParser(thinking=True, tools=WEATHER_TOOLS, recover=True)
        guard = ThinkToolBudgetGuard(thinking=True, has_schemas=True)
        proxy = GuardedParserProxy(inner, guard)
        # Undeclared tool name inside <tool_call>...</tool_call>: OutputParser rejects it back to reasoning.
        proxy.feed("Thinking.\n<tool_call>\n<function=undeclared_tool></function>\n</tool_call>\nMore thought.")
        self.assertEqual(inner.state, "reasoning")
        self.assertFalse(inner.pending)
        self.assertFalse(guard.ended_by_tool_call)
        self.assertTrue(guard.in_thinking)
        self.assertNotEqual(proxy.state, "tool_call")

    def test_dynamic_reasoning_now_tracks_nemochonk_dialect_after_init(self):
        from serve.frontend import NemochonkOutputParser
        from serve.agx.think_tool_guard import GuardedParserProxy

        inner = NemochonkOutputParser(thinking=True, tools=WEATHER_TOOLS)
        # Nemochonk constructs super() with thinking=False; guard must follow inner.reasoning_now dynamically.
        guard = ThinkToolBudgetGuard(thinking=False, has_schemas=True)
        proxy = GuardedParserProxy(inner, guard)
        self.assertFalse(guard.in_thinking)
        proxy.feed("[THINK]Analyzing weather")
        self.assertTrue(inner.reasoning_now)
        self.assertTrue(guard.in_thinking)
        proxy.feed("[/THINK]")
        self.assertFalse(inner.reasoning_now)
        self.assertFalse(guard.in_thinking)

    def test_xgrammar2_provider_packed_248320_vocab_mkn_and_exact_rollback(self):
        from serve.agx.think_tool_guard import (
            XGrammar2MaskProvider,
            create_post_think_mask_controller,
            encode_raw_mask_words_b64,
        )

        # Fake XGrammar 2 module exposing exact TokenizerInfo/GrammarCompiler/GrammarMatcher/allocate_token_bitmask API.
        vocab_size = 248320
        n_words = vocab_size // 32  # 7,760 uint32 words = 31,040 B

        class _FakeMatcher:
            def __init__(self):
                self.history: list[int] = []
                self.rollbacks: list[int] = []

            def fill_next_token_bitmask(self, buf, idx):
                row = buf[idx]
                for i in range(len(row)):
                    row[i] = 0
                # State-dependent allowed tokens spanning both split-head halves (0..124159 and 124160..248319).
                allowed = [10 + len(self.history), 124160 + len(self.history), 248319]
                for tid in allowed:
                    row[tid >> 5] |= 1 << (tid & 31)

            def accept_token(self, tid: int) -> bool:
                expected_first = 10 + len(self.history)
                if tid in (expected_first, 124160 + len(self.history)):
                    self.history.append(tid)
                    return True
                return False

            def rollback(self, n: int) -> None:
                self.rollbacks.append(n)
                del self.history[-n:]

        class _FakeXgr:
            last_vocab_size = None

            class TokenizerInfo:
                def __init__(self, pieces, vocab_size=None, stop_token_ids=None):
                    _FakeXgr.last_vocab_size = vocab_size

            class GrammarCompiler:
                def __init__(self, tok_info):
                    self.tok_info = tok_info

                def compile_json_schema(self, schema_str):
                    return ("compiled", schema_str)

                def compile_builtin_json_grammar(self):
                    return ("compiled", "builtin")

            @staticmethod
            def GrammarMatcher(compiled):
                return _FakeMatcher()

            @staticmethod
            def allocate_token_bitmask(batch_size, v):
                return [[0] * ((v + 31) // 32) for _ in range(batch_size)]

        ctrl = create_post_think_mask_controller(
            thinking=True,
            vocab_pieces=["{", "}", '"ok"', "</think>"],
            vocab_size=vocab_size,
            json_schema={"type": "object"},
            eos_ids=[0],
            think_end_id=3,
            xgrammar_module=_FakeXgr,
        )
        self.assertEqual(_FakeXgr.last_vocab_size, vocab_size)
        self.assertIsInstance(ctrl.mask_provider, XGrammar2MaskProvider)

        # While inside <think>, MUST emit MF cut=3 (0 bitmask overhead).
        self.assertEqual(ctrl.answer_mq(draft_ids=[10, 11]), "MF cut=3")
        # Commit </think> -> transitions strictly to post-</think> MKN with 7,760-word (31,040 B) packed masks!
        ctrl.on_committed(3, "</think>")
        self.assertTrue(ctrl.schema_active)
        mkn = ctrl.answer_mq(draft_ids=[10, 11, 999999])  # 2 valid drafts + 1 invalid -> 3 rows, rolled back cleanly!
        parts = mkn.split()
        self.assertEqual(parts[0], "MKN")
        self.assertEqual(parts[1], "3")
        self.assertEqual(len(parts), 5)
        for r_idx in range(3):
            words = decode_mask_words_b64(parts[2 + r_idx])
            self.assertEqual(len(words), n_words)
            self.assertTrue(mask_allows_token(words, 10 + r_idx))
            self.assertTrue(mask_allows_token(words, 124160 + r_idx))
            self.assertTrue(mask_allows_token(words, 248319))
            self.assertFalse(mask_allows_token(words, 500))
        # Exact rollback verified (matcher history restored back to depth 0!).
        self.assertEqual(ctrl.mask_provider._matcher.history, [])
        self.assertEqual(ctrl.mask_provider._matcher.rollbacks, [2])

        # Padding bits >= vocab_size on non-32-aligned vocab MUST be masked off fail-closed.
        odd_b64 = encode_raw_mask_words_b64([0xFFFFFFFF], 5)
        odd_words = decode_mask_words_b64(odd_b64)
        self.assertEqual(odd_words, [0b11111])

        # When xgrammar is unavailable, factory falls back cleanly to JsonRootMaskProvider.
        fallback_ctrl = create_post_think_mask_controller(
            thinking=True,
            vocab_pieces=["{", "}", "a", "</think>"],
            think_end_id=3,
            prefer_xgrammar=False,
        )
        self.assertIsInstance(fallback_ctrl.mask_provider, JsonRootMaskProvider)


class TestS63S66FrontendIntelligenceFixes(unittest.TestCase):
    """Regression & parity suite for all 5 S63/S66 `frontend.py` serving-intelligence fixes."""

    TOOLS = [
        {
            "name": "git_diff_stat",
            "description": "Show git diff stat",
            "parameters": {
                "type": "object",
                "properties": {"base": {"type": "string"}, "head": {"type": "string"}},
                "required": ["base", "head"],
            },
        }
    ]

    def _run_splits(self, text: str, *, tools=None, recover=True, steps=(1, 2, 7, 100000)):
        from serve.frontend import OutputParser

        results = []
        for step in steps:
            p = OutputParser(thinking=True, tools=tools, stream_tools=True, recover=recover)
            evs = []
            for i in range(0, max(len(text), 1), step):
                evs.extend(p.feed(text[i : i + step]))
            evs.extend(p.finish("stop"))
            results.append(
                (
                    step,
                    "".join(e.text for e in evs if e.kind == "reasoning"),
                    "".join(e.text for e in evs if e.kind == "content"),
                    [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                )
            )
        base = results[0][1:]
        for step, r, c, tcs in results[1:]:
            self.assertEqual((r, c, tcs), base, f"chunk-split drift at step={step}")
        return base

    def test_s63_midline_glued_think_transition_stripped_across_all_splits(self):
        """Mid-line `</think><think>` and boundary `</think><think>` must never leak into content."""
        # Case 1: mid-line glued `</think><think>` inside answer
        text1 = "First plan.</think>Checking.</think><think>Final answer."
        r, c, _ = self._run_splits(text1)
        self.assertEqual(r, "First plan.")
        self.assertEqual(c, "Checking.Final answer.")
        self.assertNotIn("</think>", c)
        self.assertNotIn("<think>", c)

        # Case 2: boundary glued `</think><think>` immediately after reasoning closes
        text2 = "Plan A.</think><think>Extra thought</think>\nFinal answer."
        r2, c2, _ = self._run_splits(text2)
        self.assertEqual(r2, "Plan A.")
        self.assertNotIn("</think>", c2)
        self.assertNotIn("<think>", c2)
        self.assertIn("Final answer.", c2)

        # Case 3: every single 2-way byte split on mid-line `</think><think>`
        from serve.frontend import OutputParser

        for cut in range(1, len(text1)):
            p = OutputParser(thinking=True)
            evs = p.feed(text1[:cut]) + p.feed(text1[cut:]) + p.finish("stop")
            got_c = "".join(e.text for e in evs if e.kind == "content")
            self.assertEqual(got_c, "Checking.Final answer.", f"drift at byte cut={cut}")

        # Case 4: glued `</think><tool_call>` with declared tool recovers the call cleanly
        call_xml = (
            "<tool_call>\n<function=git_diff_stat>\n"
            "<parameter=base>\nmain\n</parameter>\n"
            "<parameter=head>\nHEAD\n</parameter>\n</function>\n</tool_call>"
        )
        text3 = "Plan.</think>Let me check.</think>" + call_xml
        _r3, c3, tcs3 = self._run_splits(text3, tools=self.TOOLS)
        self.assertNotIn("</think>", c3)
        self.assertEqual(tcs3, [("git_diff_stat", {"base": "main", "head": "HEAD"})])

        # Control: mid-sentence prose mention & code/quoted `</think>` stay verbatim
        for prose in (
            "Write </think> to end the thinking.",
            'Print "</think><think>" literally.',
            "Use `</think><think>` in tests.",
            "Put thoughts in <think>...</think>.",
        ):
            _rp, cp, _ = self._run_splits("Plan.\n</think>\n\n" + prose)
            self.assertEqual(cp, prose)

    def test_s63_prose_think_pair_and_special_token_edge_cases(self):
        """Unquoted prose `<think>...</think>,` inside reasoning must stay reasoning even on special token 248069;
        backtick edge cases (`x</think>`, `draft `foo</think>`) must close cleanly."""
        from serve.frontend import OutputParser

        # Case 1: unquoted prose `<think>...</think>,` via `feed()` across chunk splits
        text = "I should put reasoning inside <think>...</think>, then answer.\n</think>\nDone."
        r, c, _ = self._run_splits(text)
        self.assertEqual(r, "I should put reasoning inside <think>...</think>, then answer.\n")
        self.assertEqual(c, "Done.")

        # Case 2: same prose `<think>...</think>,` via `feed_token(is_special=True)` (Qwen4 248069)
        p = OutputParser(thinking=True)
        evs = []
        evs += p.feed_token("I should put reasoning inside ", is_special=False)
        evs += p.feed_token("<think>", is_special=True)
        evs += p.feed_token("...", is_special=False)
        evs += p.feed_token("</think>", is_special=True)
        evs += p.feed_token(", then answer.\n", is_special=False)
        self.assertEqual(p.state, "reasoning")
        evs += p.feed_token("</think>", is_special=True)
        self.assertEqual(p.state, "content")
        evs += p.feed_token("\nDone.", is_special=False)
        evs += p.finish("stop")
        self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"),
                         "I should put reasoning inside <think>...</think>, then answer.\n")
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Done.")

        # Case 3: backtick edge cases (`x</think>` & `draft `foo</think>`) close reasoning cleanly
        for sample, want_r, want_c in (
            ("draft `x</think>\nAnswer.", "draft `x", "Answer."),
            ("draft `foo</think>Answer.", "draft `foo", "Answer."),
            ("Use `x`</think>Answer.", "Use `x`", "Answer."),
            ("`x</think>```python\nprint(1)\n```", "`x", "```python\nprint(1)\n```"),
        ):
            r_bt, c_bt, _ = self._run_splits(sample)
            self.assertEqual((r_bt, c_bt), (want_r, want_c), sample)

    def test_s63_json_tool_call_accepts_tool_key_only_when_declared_and_name_absent(self):
        from serve.frontend import json_tool_call

        schemas = {"git_diff_stat": self.TOOLS[0]}
        # Accepts `obj["tool"]` when `"name"` is absent and `"tool"` is declared
        tc = json_tool_call('{"tool": "git_diff_stat", "arguments": {"base": "main", "head": "HEAD"}}', schemas)
        self.assertIsNotNone(tc)
        self.assertEqual(tc.name, "git_diff_stat")
        self.assertEqual(tc.arguments, {"base": "main", "head": "HEAD"})

        # Rejects undeclared `"tool"` (0 false positives)
        self.assertIsNone(json_tool_call('{"tool": "unknown_tool", "arguments": {}}', schemas))
        # Rejects empty schemas
        self.assertIsNone(json_tool_call('{"tool": "git_diff_stat", "arguments": {}}', {}))
        # Never hijacks an explicit undeclared `"name"` with `"tool"`
        self.assertIsNone(json_tool_call('{"name": "undeclared", "tool": "git_diff_stat", "arguments": {}}', schemas))
        # Standard `"name"` continues to win
        tc2 = json_tool_call('{"name": "git_diff_stat", "arguments": {"base": "a", "head": "b"}}', schemas)
        self.assertIsNotNone(tc2)
        self.assertEqual(tc2.name, "git_diff_stat")

    def test_s66_enable_thinking_string_false_and_qwen4_override(self):
        import serve.frontend as fe

        prev_family = fe._FAMILY
        try:
            fe.use_family("qwen4")
            base_msgs = [{"role": "user", "content": "hi"}]
            # String `"false"` / `"0"` must turn thinking OFF via `_flag(v)`
            for raw_false in ("false", "0", "False", "off", False):
                _m, _t, kw = fe.openai_to_messages(
                    {"messages": base_msgs, "chat_template_kwargs": {"enable_thinking": raw_false}}
                )
                self.assertIs(kw.get("enable_thinking"), False, f"raw={raw_false!r}")

            # Explicit `enable_thinking: True` overrides `reasoning_effort: "off"` on qwen4
            _m, _t, kw_ovr = fe.openai_to_messages(
                {
                    "messages": base_msgs,
                    "reasoning_effort": "off",
                    "chat_template_kwargs": {"enable_thinking": True},
                }
            )
            self.assertIs(kw_ovr.get("enable_thinking"), True)

            # Preserves valid non-off `reasoning_effort: "low"` alongside `enable_thinking: True`
            _m, _t, kw_keep = fe.openai_to_messages(
                {
                    "messages": base_msgs,
                    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
                }
            )
            self.assertIs(kw_keep.get("enable_thinking"), True)
            self.assertEqual(kw_keep.get("reasoning_effort"), "low")
        finally:
            fe.use_family(prev_family)


if __name__ == "__main__":
    unittest.main()
