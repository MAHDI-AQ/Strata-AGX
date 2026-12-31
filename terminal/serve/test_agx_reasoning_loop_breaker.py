"""CPU-only tests for Strata-AGX reasoning loop breaker and sanitizer."""
from __future__ import annotations

import os
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.agx.reasoning_loop_breaker import (
    LOOP_BREAKER_CHECK_EVERY,
    MAX_LOOP_RECOVERIES,
    SANITIZE_TRIM_MARKER,
    advance_fence_parity,
    check_reasoning_loop,
    closure_text,
    detect_doorway_paralysis,
    detect_semantic_spin,
    loop_breaker_enabled,
    reasoning_word_chain,
    sanitize_historical_reasoning,
    sanitize_looped_think_enabled,
    sanitize_messages_reasoning,
)
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, focused_recovery_prompt


class SpecialTokenizer(ByteTokenizer):
    """Byte tokenizer that recognizes Qwen4 XML/chat tags as single special tokens."""

    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts, info=None):
        super().__init__(tokenizer, scripts, max_context=100000)
        self.calls = []
        self.sampling_calls = []
        self.info = dict(info or {})

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls.append((list(ids), max_new))
        self.sampling_calls.append(dict(sampling or {}))
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


class LoopBreakerDetectorTests(unittest.TestCase):
    def setUp(self):
        self.tok = SpecialTokenizer()

    def test_env_helpers_default_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_AGX_LOOP_BREAKER", None)
            os.environ.pop("STRATA_SANITIZE_LOOPED_THINK", None)
            self.assertFalse(loop_breaker_enabled())
            self.assertFalse(sanitize_looped_think_enabled())
        with mock.patch.dict(
            os.environ,
            {"STRATA_AGX_LOOP_BREAKER": "1", "STRATA_SANITIZE_LOOPED_THINK": "true"},
        ):
            self.assertTrue(loop_breaker_enabled())
            self.assertTrue(sanitize_looped_think_enabled())
        self.assertEqual(LOOP_BREAKER_CHECK_EVERY, 64)
        self.assertEqual(MAX_LOOP_RECOVERIES, 2)

    def test_mode_a_doorway_paralysis_triggers_fast_with_bare_close(self):
        doorway = (
            "Okay, everything looks verified and ready. "
            "End turn.\n"
            "I'm writing the response now.\n"
            "Let me output the response.\n"
            "This is the final answer.\n"
            "Here it is now.\n"
            "End my turn.\n"
            "Writing the response now.\n"
            "Let me write the response.\n"
            "I will output it now.\n"
        )
        ids = self.tok.encode(doorway, parse_special=False)
        # Simulate token-ID saturation (few novel tokens in last 96 vs prior 512).
        prior = list(range(1, 200))
        toks = prior + [10, 11, 12, 13, 14, 15] * 16
        hit, score = detect_doorway_paralysis(doorway, toks)
        self.assertTrue(hit)
        self.assertGreaterEqual(score, 0.5)
        mode, mscore = check_reasoning_loop(doorway, toks)
        self.assertEqual(mode, "doorway")
        self.assertGreaterEqual(mscore, 0.5)
        self.assertEqual(closure_text("doorway", "</think>"), "</think>")
        # Confirm detector can trigger on a compact (< 160-word) burst.
        self.assertLess(len(doorway.split()), 160)
        self.assertGreater(len(ids), 40)

    def test_mode_a_vetoes_code_fence_and_tool_call(self):
        base = (
            "End turn. Writing the response now. Let me output it. "
            "Final answer. Here it is. End my turn. Writing response. "
            "Let me write the response. Outputting now. Done thinking. "
        )
        for marker in ("```python\nx = 1\n", "<tool_call>\n", "<function=read_file>\n"):
            with self.subTest(marker=marker):
                hit, score = detect_doorway_paralysis(base + marker)
                self.assertFalse(hit)
                self.assertEqual(score, 0.0)

    def test_mode_b_semantic_spin_and_word_chain_action_neutral_closure(self):
        spin = (
            "Wait, let me double check the constraint carefully before making any change. "
            "Actually, let me double check the constraint carefully before doing anything. "
            "Hold on, let me double check the constraint carefully before moving forward. "
            "Again, let me double check the constraint carefully before making any change. "
        ) * 14
        # Build token stream with <= 5% novel tokens in the last 256.
        toks = list(range(1, 500)) + ([10, 11, 12, 13, 14, 15] * 60)
        mode, score = check_reasoning_loop(spin, toks)
        self.assertEqual(mode, "spin")
        self.assertGreater(score, 0.4)
        close = closure_text(mode, "</think>")
        self.assertTrue(close.endswith("</think>"))
        self.assertNotIn("give my answer", close.lower())
        self.assertNotIn("\n", close[-len("</think>") - 1:])

        chain = "maybe check verify again " * 90  # 360 words, no punctuation
        self.assertTrue(reasoning_word_chain(chain))
        self.assertEqual(check_reasoning_loop(chain, toks)[0], "word_chain")

    def test_mode_b_false_positive_shields(self):
        # 1. Repetitive DP code inside a closed fence with growing identifiers / indices.
        dp_lines = ["```python", "dp = [[0] * (n + 1) for _ in range(m + 1)]"]
        for i in range(1, 40):
            dp_lines.append(
                f"dp[{i}][j] = max(dp[{i-1}][j], dp[{i}][j-1] + weight_item_{i})"
            )
        dp_lines.append("```")
        dp_text = "\n".join(dp_lines)

        # 2. ASCII table with advancing rows and values.
        table_lines = ["| id | metric | baseline | candidate | delta |"]
        for i in range(1, 45):
            table_lines.append(f"| {i:02d} | layer_{i:02d} | {100 + i} | {110 + i * 2} | +{10 + i} |")
        table_text = "\n".join(table_lines)

        # 3. Numbered 50-step math derivation.
        math_text = "\n".join(
            f"Step {i}: compute term_{i} = sum of term_{i-1} and delta_{i} giving value {i * 7 + 3}."
            for i in range(1, 51)
        )

        # 4. Repeated JSON tool-call plans with distinct paths/arguments.
        json_text = "\n".join(
            f'{{"tool": "read_file", "path": "src/module_{i}.py", "start": {i * 10}, "end": {i * 10 + 40}}}'
            for i in range(1, 35)
        )

        # 5. Unclosed code block with growing identifier names even with low token novelty.
        unclosed = (
            "```python\n"
            + ("alpha_var beta_var gamma_var delta_var epsilon_var\n" * 20)
            + "alpha_var beta_var new_helper_one new_helper_two new_helper_three\n"
        )
        low_novel_toks = list(range(1, 500)) + ([10, 11, 12, 13] * 80)

        for name, sample, toks in (
            ("dp_code", dp_text, None),
            ("ascii_table", table_text, None),
            ("math_50_steps", math_text, None),
            ("json_tool_plans", json_text, None),
            ("unclosed_fence_growing_vars", unclosed, low_novel_toks),
        ):
            with self.subTest(case=name):
                self.assertEqual(check_reasoning_loop(sample, toks), (None, 0.0))

    def test_sanitize_historical_reasoning_and_idempotency(self):
        # Healthy 10K-char reasoning: untouched (0 bytes mutated).
        healthy = " ".join(
            f"Checking invariant_{i} in module_{i % 37} produces state_{i * 3} and confirms step {i}."
            for i in range(220)
        )
        self.assertGreater(len(healthy), 10000)
        self.assertEqual(sanitize_historical_reasoning(healthy), healthy)

        # Looped 15K-char reasoning: trimmed to pre-loop prefix + marker, strictly idempotent.
        prefix = " ".join(
            f"First verify module_{i} with input_{i} giving hash_{i * 17}."
            for i in range(120)
        ) + "\n\n"
        loop_tail = (
            "Wait, let me double check the constraint carefully before making any change. "
            "Hold on, let me double check the constraint carefully before moving forward. "
        ) * 80
        looped = prefix + loop_tail
        self.assertGreater(len(looped), 15000)
        trimmed = sanitize_historical_reasoning(looped)
        self.assertLess(len(trimmed), len(looped))
        self.assertTrue(trimmed.endswith(SANITIZE_TRIM_MARKER))
        self.assertEqual(sanitize_historical_reasoning(trimmed), trimmed)

        # Message helper preserves caller dict and sanitizes reasoning / reasoning_content independently.
        orig = {"role": "assistant", "reasoning_content": looped, "reasoning": looped, "content": "ok"}
        empty_rc = {"role": "assistant", "reasoning_content": "", "reasoning": looped, "content": "ok"}
        healthy_rc_loop_r = {"role": "assistant", "reasoning_content": healthy, "reasoning": looped, "content": "ok"}
        msgs = [{"role": "user", "content": "hi"}, orig, empty_rc, healthy_rc_loop_r]
        san_msgs = sanitize_messages_reasoning(msgs)
        self.assertIsNot(san_msgs, msgs)
        self.assertEqual(orig["reasoning_content"], looped)
        self.assertTrue(san_msgs[1]["reasoning_content"].endswith(SANITIZE_TRIM_MARKER))
        self.assertEqual(san_msgs[1]["reasoning"], san_msgs[1]["reasoning_content"])
        # Empty reasoning_content must NOT be populated from reasoning.
        self.assertEqual(san_msgs[2]["reasoning_content"], "")
        self.assertTrue(san_msgs[2]["reasoning"].endswith(SANITIZE_TRIM_MARKER))
        # Healthy reasoning_content must NOT suppress sanitizing looped reasoning.
        self.assertEqual(san_msgs[3]["reasoning_content"], healthy)
        self.assertTrue(san_msgs[3]["reasoning"].endswith(SANITIZE_TRIM_MARKER))

    def test_advance_fence_parity_across_split_chunks(self):
        is_open, carry = False, ""
        for chunk in ("hello ``", "`python\ncode\n", "`", "``\nafter ```", "open"):
            is_open, carry = advance_fence_parity(is_open, carry, chunk)
        self.assertTrue(is_open)
        is_open, carry = advance_fence_parity(is_open, carry, "```done")
        self.assertFalse(is_open)

    def test_sanitize_40k_healthy_trace_is_fast_cold_and_cached_warm(self):
        chunk = (
            "Checking invariant_{i} in module_{m} produces state_{s} and verifies step {i}.\n"
        )
        big = "".join(chunk.format(i=i, m=i % 97, s=i * 13) for i in range(2100))
        self.assertGreater(len(big), 150000)
        t0 = time.perf_counter()
        self.assertEqual(sanitize_historical_reasoning(big), big)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        self.assertEqual(sanitize_historical_reasoning(big), big)
        warm_ms = (time.perf_counter() - t1) * 1000.0
        self.assertLess(cold_ms, 50.0)
        self.assertLess(warm_ms, 5.0)


class LoopBreakerServiceIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tok = SpecialTokenizer()
        self.qwen4_tpl = Path(__file__).resolve().parents[1] / "tests" / "data" / "qwen4" / "chat_template.jinja"
        self.ct = ChatTemplate(self.qwen4_tpl)
        self.loop = "Wait let me verify the exact same point again and again. " * 250
        self.doorway_loop = (
            "Checking plan now. "
            "End turn.\n"
            "I'm writing the response now.\n"
            "Let me output it.\n"
            "This is the final answer.\n"
            "Here it is.\n"
            "End my turn.\n"
            "Writing the response now.\n"
            "Let me write the response.\n"
        ) * 20

    def _qwen4_prompt_ids(self, effort="xhigh", tools=None):
        rendered = self.ct.render(
            [{"role": "user", "content": "Inspect main.py and summarize."}],
            tools=tools,
            reasoning_effort=effort,
        )
        return self.tok.encode(rendered, parse_special=True)

    def test_qwen4_loop_breaker_preserves_turn0_xhigh_bans_reopen_and_allows_tool_call(self):
        tools = [
            {
                "name": "read_file",
                "description": "Read a file.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            }
        ]
        tpl_tools = [{"type": "function", "function": tools[0]}]
        rendered = self.ct.render(
            [{"role": "user", "content": "Inspect main.py and summarize."}],
            tools=tpl_tools,
            reasoning_effort="xhigh",
        )
        ids = self.tok.encode(rendered, parse_special=True)
        pass2 = 'Summary first.\n<tool_call>\n<function=read_file>\n<parameter=path>\nmain.py\n</parameter>\n</function>\n</tool_call>'
        engine = RecordingEngine(self.tok, [self.doorway_loop, pass2], info={"logit_bias": 1})
        service = Service(engine, self.tok, self.ct)
        service.set_family("qwen4")
        service.answer_room = False
        service.reasoning_loop_recovery = "recover"
        req_sampling = {"temperature": 1.0, "presence_penalty": 0.0, "top_p": 0.95, "top_k": 20}

        with mock.patch.dict(os.environ, {"STRATA_AGX_LOOP_BREAKER": "1"}):
            events = list(service.run(ids, True, tools, 40000, req_sampling, threading.Event()))

        self.assertEqual(len(engine.calls), 2)
        second = engine.calls[1][0]
        # Turn-0 xhigh prefix stays 100% intact (zero KV bust).
        self.assertEqual(second[:len(ids)], ids)
        second_text = self.tok.decode(second)
        self.assertIn("Reasoning effort is set to xhigh.", second_text)
        self.assertTrue(second_text.endswith("</think>"))
        # Presence penalty is NOT bumped to 1.5, and caller dict is untouched.
        self.assertEqual(engine.sampling_calls[1]["presence_penalty"], 0.0)
        self.assertEqual(req_sampling["presence_penalty"], 0.0)
        # Pass 2 bans reopening <think> (ByteTokenizer has no single-token <think>, so Qwen4 THINK_ID 248068 is used).
        from serve import qwen4_dialect
        self.assertEqual(engine.sampling_calls[1]["logit_bias"][qwen4_dialect.THINK_ID], -100.0)
        self.assertNotIn("logit_bias", req_sampling)
        # Pass 2 emits both prose and tool call cleanly.
        content = "".join(e.text or "" for k, e in events if k == "event" and e.kind == "content")
        tool_calls = [e.call for k, e in events if k == "event" and e.kind == "tool_call"]
        self.assertIn("Summary first.", content)
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0].name, "read_file")
        self.assertEqual(events[-1][1]["reasoning_recoveries"], 1)

    def test_qwen4_legacy_recovery_when_flag_off_keeps_presence_penalty(self):
        ids = self._qwen4_prompt_ids(effort="xhigh")
        engine = RecordingEngine(self.tok, [self.loop, "Done.</think>Final answer."])
        service = Service(engine, self.tok, self.ct)
        service.set_family("qwen4")
        service.answer_room = False
        service.reasoning_loop_recovery = "recover"
        req = {"temperature": 0.6, "presence_penalty": 0.0}

        with mock.patch.dict(os.environ, {"STRATA_AGX_LOOP_BREAKER": "0"}):
            events = list(service.run(ids, True, [], 40000, req, threading.Event()))

        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]["reasoning_recoveries"], 1)
        second = self.tok.decode(engine.calls[1][0])
        self.assertTrue(second.startswith("<|im_start|>system\nReasoning effort is set to low."))
        # Hook A: Qwen4 keeps presence_penalty at 0.0 even when legacy recovery fires.
        self.assertEqual(engine.sampling_calls[1]["presence_penalty"], 0.0)
        self.assertEqual(engine.sampling_calls[1]["temperature"], 1.0)

    def test_non_qwen4_legacy_recovery_still_bumps_presence_penalty_to_1_5(self):
        ids = self.tok.encode(
            "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"
            "<|im_start|>user\nTask<|im_end|>\n<|im_start|>assistant\n<think>",
            parse_special=True,
        )
        engine = RecordingEngine(self.tok, [self.loop, "Done.</think>Final answer."])
        service = Service(engine, self.tok, None)
        service.family = None
        service.answer_room = False
        service.reasoning_loop_recovery = "recover"
        req = {"temperature": 0.6, "presence_penalty": 0.0}

        with mock.patch.dict(os.environ, {"STRATA_AGX_LOOP_BREAKER": "0"}):
            list(service.run(ids, True, [], 40000, req, threading.Event()))

        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(engine.sampling_calls[1]["presence_penalty"], 1.5)
        self.assertEqual(engine.sampling_calls[1]["temperature"], 1.0)

    def test_sanitize_hook_in_prepare_and_remember_reasoning(self):
        looped = (
            " ".join(f"First analyze file_{i} value_{i} hash_{i * 11}." for i in range(120))
            + "\n\n"
            + (
                "Wait, let me double check the constraint carefully before making any change. "
                "Hold on, let me double check the constraint carefully before moving forward. "
            ) * 80
        )
        engine = RecordingEngine(self.tok, ["ok"])
        service = Service(engine, self.tok, self.ct)
        service.set_family("qwen4")
        assistant_msg = {
            "role": "assistant",
            "reasoning_content": looped,
            "reasoning": looped,
            "content": "Done.",
        }
        messages = [
            {"role": "user", "content": "First request"},
            assistant_msg,
            {"role": "user", "content": "Second request"},
        ]
        with mock.patch.dict(os.environ, {"STRATA_SANITIZE_LOOPED_THINK": "1"}):
            ids, _, _ = service.prepare(messages, [], {}, max_new=128)
            service._remember_reasoning(ids, True, "Done2.", [], looped)
        self.assertIn(SANITIZE_TRIM_MARKER, self.tok.decode(ids))
        # Original caller dict is untouched.
        self.assertEqual(assistant_msg["reasoning_content"], looped)
        stored = next(iter(service.recent_reasoning.values()))[0][1]
        self.assertTrue(stored.endswith(SANITIZE_TRIM_MARKER))

    def test_own_slot_wait_applies_to_qwen4_continuations_only_when_flag_enabled(self):
        eng = object.__new__(StrataEngine)
        eng.batch = 2
        eng.slot_order = [0, 1]
        eng.slot_busy = [True, False]
        eng.slot_prompt = [[1, 2, 3, 4], []]
        eng.slot_held = [[], []]
        eng.slot_used = [0, 0]
        eng.slot_groups = 1
        eng.slot_gs = 0
        eng.slot_group = [0, 0]
        eng.SLOT_PREFIX_MIN = 1
        eng.SIDE_REQUEST_MIN = 100
        eng.inkling_engine = False
        eng.family = "qwen4"
        eng.info = {}

        # Flag OFF: Qwen4 is 100% behavior-identical to baseline (does NOT wait).
        with mock.patch.dict(os.environ, {"STRATA_AGX_LOOP_BREAKER": "0"}):
            self.assertEqual(eng.pick_slot([1, 2, 3, 4, 5, 6], patience_until=time.monotonic() + 5.0), 1)
            eng.family = None
            self.assertEqual(eng.pick_slot([1, 2, 3, 4, 5, 6], patience_until=time.monotonic() + 5.0), 1)

        # Flag ON: continuation of busy slot 0 waits while patience has not expired, then falls back.
        eng.family = "qwen4"
        with mock.patch.dict(os.environ, {"STRATA_AGX_LOOP_BREAKER": "1"}):
            self.assertIsNone(eng.pick_slot([1, 2, 3, 4, 5, 6], patience_until=time.monotonic() + 5.0))
            self.assertEqual(eng.pick_slot([1, 2, 3, 4, 5, 6], patience_until=time.monotonic() - 1.0), 1)

    def test_200_step_monotonic_trace_does_not_trigger_under_agx_loop_breaker(self):
        # Classic repeated-template step log where legacy 12-word shingle coverage >= 0.25,
        # but integers advance monotonically across 200 steps.
        from serve.server import reasoning_repeat_coverage

        advancing = "".join(
            f"Verifying the exact same checklist condition across every single target module without any regression for step index {i}.\n"
            for i in range(1, 201)
        )
        self.assertGreaterEqual(reasoning_repeat_coverage(advancing), 0.25)
        ids = self._qwen4_prompt_ids(effort="xhigh")
        engine = RecordingEngine(self.tok, [advancing + "</think>All 200 items checked."])
        service = Service(engine, self.tok, self.ct)
        service.set_family("qwen4")
        service.answer_room = False
        service.reasoning_loop_recovery = "recover"

        with mock.patch.dict(os.environ, {"STRATA_AGX_LOOP_BREAKER": "1"}):
            events = list(service.run(ids, True, [], 40000, {}, threading.Event()))

        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]["reasoning_recoveries"], 0)

    def test_loop_wrap_resets_reasoning_buffer_and_token_offset(self):
        from serve.frontend import OutputParser

        class ReopeningParser(OutputParser):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._tail = ""

            def feed(self, text):
                self._tail = (self._tail + text)[-16:]
                if self.state == "content" and self._tail.endswith("<think>"):
                    self._tail = ""
                    self.state = "reasoning"
                    return []
                return super().feed(text)

        healthy_pass2 = (
            "<think>"
            + " ".join(f"Now checking distinct_item_{i} yielding value_{i * 19} at offset {i}." for i in range(40))
            + "</think>Done."
        )
        ids = self._qwen4_prompt_ids(effort="xhigh")
        engine = RecordingEngine(self.tok, [self.loop, healthy_pass2])
        service = Service(engine, self.tok, self.ct)
        service.set_family("qwen4")
        service.parser_cls = ReopeningParser
        service.answer_room = False
        service.reasoning_loop_recovery = "recover"

        with mock.patch.dict(os.environ, {"STRATA_AGX_LOOP_BREAKER": "1"}):
            events = list(service.run(ids, True, [], 40000, {}, threading.Event()))

        # Pass 2's healthy reasoning must NOT re-trigger on Pass 1's stale looped tail.
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]["reasoning_recoveries"], 1)

    def test_inkling_skips_agx_loop_wrap_closure_override(self):
        import contextlib
        import io
        from serve.frontend import OutputParser

        class FakeInklingParser(OutputParser):
            wrap_up = "<|end_message|>"

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._buf = ""

            def feed(self, text):
                if getattr(self, "_force_think_end", False):
                    self._buf += text
                    if self._buf.endswith(self.wrap_up):
                        self._buf = ""
                        self.state = "content"
                    return []
                return super().feed(text)

        ids = self.tok.encode("Task", parse_special=False)
        engine = RecordingEngine(self.tok, [self.loop, "Inkling final answer."])
        service = Service(engine, self.tok, None)
        service.inkling = True
        service.reasoning_budget_tokens = 0
        service.parser_cls = FakeInklingParser
        service.answer_room = False
        service.reasoning_loop_recovery = "recover"

        out = io.StringIO()
        with mock.patch.dict(os.environ, {"STRATA_AGX_LOOP_BREAKER": "1"}):
            with contextlib.redirect_stdout(out):
                events = list(service.run(ids, True, [], 40000, {}, threading.Event()))

        self.assertEqual(len(engine.calls), 2)
        second_text = self.tok.decode(engine.calls[1][0])
        self.assertIn("<|end_message|>", second_text)
        self.assertNotIn("</think>", second_text)
        self.assertNotIn("Enough verification", second_text)
        self.assertNotIn("[strata-agx]", out.getvalue())
        self.assertEqual(events[-1][1]["finish"], "stop")

    def test_mode_a_detected_before_mode_b_in_live_service(self):
        ids = self._qwen4_prompt_ids(effort="xhigh")
        engine = RecordingEngine(self.tok, [self.doorway_loop, "Final concise response."])
        service = Service(engine, self.tok, self.ct)
        service.set_family("qwen4")
        service.answer_room = False
        service.reasoning_loop_recovery = "recover"

        with mock.patch.dict(os.environ, {"STRATA_AGX_LOOP_BREAKER": "1"}):
            events = list(service.run(ids, True, [], 40000, {}, threading.Event()))

        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]["reasoning_recoveries"], 1)
        self.assertTrue(self.tok.decode(engine.calls[1][0]).endswith("</think>"))
        self.assertNotIn("Enough verification", self.tok.decode(engine.calls[1][0]))

    def test_two_recoveries_max_under_agx_loop_breaker(self):
        from serve.frontend import OutputParser

        class ReopeningParser(OutputParser):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._tail = ""

            def feed(self, text):
                self._tail = (self._tail + text)[-16:]
                if self.state == "content" and self._tail.endswith("<think>"):
                    self._tail = ""
                    self.state = "reasoning"
                    return []
                return super().feed(text)

        ids = self._qwen4_prompt_ids(effort="xhigh")
        engine = RecordingEngine(
            self.tok,
            [self.loop, "<think>" + self.loop, "<think>" + self.loop],
        )
        service = Service(engine, self.tok, self.ct)
        service.set_family("qwen4")
        service.parser_cls = ReopeningParser
        service.answer_room = False
        service.reasoning_loop_recovery = "recover"

        with mock.patch.dict(os.environ, {"STRATA_AGX_LOOP_BREAKER": "1"}):
            events = list(service.run(ids, True, [], 40000, {}, threading.Event()))

        # Exactly 2 recoveries -> 3 engine passes total (3rd loop is not recovered a 3rd time).
        self.assertEqual(len(engine.calls), 3)
        self.assertEqual(events[-1][1]["reasoning_recoveries"], 2)


if __name__ == "__main__":
    unittest.main()
