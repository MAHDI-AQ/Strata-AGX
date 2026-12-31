"""Regression tests for deterministic greedy (`temperature <= 0.0`) sampling.

Run with pure unittest (zero pytest imports):
  python -m unittest terminal/serve/test_agx_greedy_sampling.py -v
"""
from __future__ import annotations

import contextlib
import io
import sys
import threading
import unittest
from pathlib import Path

_TERMINAL_DIR = Path(__file__).resolve().parents[1]
if str(_TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_DIR))

from serve.server import (  # noqa: E402
    ByteTokenizer,
    HIGH_EFFORT,
    MockEngine,
    Service,
    StrataEngine,
)


class _Tokenizer(ByteTokenizer):
    def token_bytes(self, token: int) -> bytes:
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class _RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts):
        super().__init__(tokenizer, scripts, max_context=100000)
        self.calls: list[tuple[list[int], int]] = []
        self.sampling_calls: list[dict] = []
        self.key_lines: list[str] = []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls.append((list(ids), max_new))
        sdict = dict(sampling or {})
        self.sampling_calls.append(sdict)
        self.key_lines.append(StrataEngine.sampling_keys(sdict))
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


class TestAgxGreedySampling(unittest.TestCase):
    def test_sampling_keys_strips_stochastic_and_penalties_when_temp_le_zero(self) -> None:
        base_req = {
            "top_p": 0.8,
            "top_k": 40,
            "min_p": 0.05,
            "seed": 42,
            "presence_penalty": 1.5,
            "frequency_penalty": 0.5,
            "repetition_penalty": 1.15,
            "penalty_last_n": 128,
            "lora_scale": 0.5,
            "logprobs": True,
            "top_logprobs": 5,
            "strata_checkpoint": False,
        }
        for temp in (0, 0.0, -0.25):
            keys = StrataEngine.sampling_keys({**base_req, "temperature": temp})
            for forbidden in (
                "temperature=",
                "top_p=",
                "top_k=",
                "min_p=",
                "seed=",
                "penalty_present=",
                "penalty_freq=",
                "penalty_repeat=",
                "penalty_last_n=",
            ):
                self.assertNotIn(forbidden, keys, f"Leaked {forbidden} for temperature={temp!r}: {keys!r}")
            # Non-sampling control keys remain intact.
            self.assertIn("lora_scale=0.5", keys)
            self.assertIn("logprobs=5", keys)
            self.assertIn("ckpt=0", keys)

    def test_sampling_keys_preserves_sampled_requests(self) -> None:
        keys = StrataEngine.sampling_keys(
            {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 40,
                "min_p": 0.05,
                "seed": 42,
                "presence_penalty": 1.5,
                "repetition_penalty": 1.15,
            }
        )
        self.assertIn("temperature=0.7", keys)
        self.assertIn("top_p=0.8", keys)
        self.assertIn("top_k=40", keys)
        self.assertIn("min_p=0.05", keys)
        self.assertIn("seed=42", keys)
        self.assertIn("penalty_present=1.5", keys)
        self.assertIn("penalty_repeat=1.15", keys)

    def test_service_run_strips_inherited_server_defaults_on_greedy_request(self) -> None:
        tok = _Tokenizer()
        ids = tok.encode(
            "<|im_start|>user\nSay ok<|im_end|>\n<|im_start|>assistant\n<think>\n",
            parse_special=True,
        )
        eng = _RecordingEngine(tok, ["Done.\n</think>\nok"])
        svc = Service(
            eng,
            tok,
            None,
            sampling_defaults={
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.05,
                "presence_penalty": 1.5,
            },
        )
        svc.answer_room = False
        list(svc.run(ids, True, [], 256, {"temperature": 0.0, "seed": 42}, threading.Event()))
        self.assertEqual(len(eng.key_lines), 1)
        self.assertEqual(eng.key_lines[0], "")

    def test_greedy_eval_disables_and_logs_reasoning_loop_recovery_without_affecting_sampled(self) -> None:
        tok = _Tokenizer()
        ids = tok.encode(
            "<|im_start|>system\n"
            + HIGH_EFFORT
            + "<|im_end|>\n<|im_start|>user\nSolve this task<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n",
            parse_special=True,
        )
        loop_text = "Need maybe Agent support agent seven b. " * 700

        # 1. Explicit temperature=0.0 request: loop recovery is disabled & logged (single engine pass).
        eng_greedy = _RecordingEngine(
            tok,
            [loop_text + "\n</think>\nFinal answer.", "SHOULD_NOT_RUN"],
        )
        svc = Service(eng_greedy, tok, None)
        svc.answer_room = False
        svc.reasoning_loop_recovery = "recover"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            list(svc.run(ids, True, [], 40000, {"temperature": 0.0, "seed": 42}, threading.Event()))
        self.assertEqual(len(eng_greedy.calls), 1, "Greedy T=0.0 request must not trigger recovery second pass")
        self.assertEqual(eng_greedy.key_lines[0], "")
        self.assertEqual(getattr(svc, "_agx_greedy_loop_recovery_suppressed", 0), 1)
        self.assertIn("reasoning_loop_recovery disabled", buf.getvalue())

        # 2. Sampled request on the SAME Service instance still triggers recovery normally.
        eng_sampled = _RecordingEngine(
            tok,
            [loop_text, "Verified.\n</think>\nComplete solution."],
        )
        svc.engine = eng_sampled
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc.run(ids, True, [], 40000, {"temperature": 0.7, "top_p": 0.8}, threading.Event()))
        self.assertEqual(len(eng_sampled.calls), 2, "Sampled request must retain reasoning_loop_recovery")
        self.assertEqual(eng_sampled.sampling_calls[1]["temperature"], 1.0)
        self.assertEqual(eng_sampled.sampling_calls[1]["presence_penalty"], 1.5)

    def test_contextvar_isolation_across_interleaved_generators_threads_and_exceptions(self) -> None:
        from serve.agx import greedy_sampling as gs

        # 1. Interleaved stepping on the SAME thread: greedy disabled while sampled sees recovery enabled.
        tok = _Tokenizer()
        ids = tok.encode(
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
            parse_special=True,
        )
        svc = Service(_RecordingEngine(tok, ["Thought.\n</think>\nok"]), tok, None)
        svc.answer_room = False
        svc.reasoning_loop_recovery = "recover"
        with contextlib.redirect_stdout(io.StringIO()):
            g_greedy = svc.run(ids, True, [], 64, {"temperature": 0.0}, threading.Event())
            first_ev = next(g_greedy)
            self.assertIsNotNone(first_ev)
            # Outside next(g_greedy), ContextVar MUST be reset so concurrent callers see "recover".
            self.assertFalse(gs._GREEDY_DISABLE_RECOVERY.get())
            self.assertEqual(svc.reasoning_loop_recovery, "recover")
            g_greedy.close()
            self.assertFalse(gs._GREEDY_DISABLE_RECOVERY.get())
            self.assertEqual(svc.reasoning_loop_recovery, "recover")

        # 2. Repeated .throw() and uncaught exception in wrapped generator must never leak ContextVar.
        seen_flags: list[bool] = []

        def _inner():
            seen_flags.append(gs._GREEDY_DISABLE_RECOVERY.get())
            try:
                yield "a"
            except ValueError:
                seen_flags.append(gs._GREEDY_DISABLE_RECOVERY.get())
                try:
                    yield "b"
                except KeyError:
                    seen_flags.append(gs._GREEDY_DISABLE_RECOVERY.get())
                    raise RuntimeError("boom")

        wg = gs._wrap_greedy_gen(_inner())
        self.assertEqual(next(wg), "a")
        self.assertFalse(gs._GREEDY_DISABLE_RECOVERY.get())
        self.assertEqual(wg.throw(ValueError("e1")), "b")
        self.assertFalse(gs._GREEDY_DISABLE_RECOVERY.get())
        with self.assertRaises(RuntimeError):
            wg.throw(KeyError("e2"))
        self.assertFalse(gs._GREEDY_DISABLE_RECOVERY.get())
        self.assertEqual(seen_flags, [True, True, True])

        # 3. Multi-threaded concurrency: greedy thread never disables recovery on sampled thread.
        results: dict[str, bool] = {}

        def _run_thread(name: str, temp: float) -> None:
            loop_text = "Need maybe Agent support agent seven b. " * 700
            eng = _RecordingEngine(tok, [loop_text + "\n</think>\nAns.", "Recovered.\n</think>\nAns."])
            s_local = Service(eng, tok, None)
            s_local.answer_room = False
            s_local.reasoning_loop_recovery = "recover"
            hi_ids = tok.encode(
                "<|im_start|>system\n" + HIGH_EFFORT + "<|im_end|>\n"
                "<|im_start|>user\nTask<|im_end|>\n<|im_start|>assistant\n<think>\n",
                parse_special=True,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                list(s_local.run(hi_ids, True, [], 40000, {"temperature": temp}, threading.Event()))
            results[name] = (len(eng.calls) == 2) and (not gs._GREEDY_DISABLE_RECOVERY.get())

        t1 = threading.Thread(target=_run_thread, args=("greedy", 0.0))
        t2 = threading.Thread(target=_run_thread, args=("sampled", 0.7))
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)
        self.assertFalse(results["greedy"])
        self.assertTrue(results["sampled"])


if __name__ == "__main__":
    unittest.main()
