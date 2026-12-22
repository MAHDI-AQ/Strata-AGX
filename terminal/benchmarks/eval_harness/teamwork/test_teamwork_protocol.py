#!/usr/bin/env python3
"""Native unit & mock-server tests for the 3-peer equal-teamwork scaling harness.

Runs cleanly on native Windows and Linux via both `pytest` and `unittest`
without requiring external servers, containers, or WSL.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable
from unittest import mock

from aiohttp import web

_TERMINAL_ROOT = Path(__file__).resolve().parents[3]
if str(_TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_ROOT))

from benchmarks.eval_harness.teamwork import (
    AsyncOpenAIChatClient,
    NonRetryableHTTPError,
    SHARED_SYSTEM_PROMPT,
    TeamworkCase,
    TeamworkCaseRecord,
    TeamworkConfig,
    build_shared_problem_prefix,
    canonicalize_code,
    extract_final_answer,
    load_completed_records,
    load_completed_records_by_key,
    peer_teamwork_solver,
    render_markdown_report,
    run_adversarial_test_matrix,
    run_benchmark_teamwork,
    select_consensus,
    solve_case_teamwork,
    summarize_jsonl_file,
    summarize_records,
    verify_code_candidate,
    verify_math_script,
)
from benchmarks.eval_harness.teamwork.sandbox import (
    VerificationOutcome,
    deduplicate_peer_tests,
    math_script_substantiates_answer,
)
from benchmarks.eval_harness.teamwork.summarize_teamwork import main as summarize_cli_main


def _detect_round_from_messages(messages: list[dict[str, Any]]) -> int:
    user_text = str(messages[-1].get("content", ""))
    if "[Round 3: Blind Final Revision]" in user_text or "[Round 3: Blind Final Patch Selection]" in user_text:
        return 3
    if "[Round 2: Anonymous Adversarial Cross-Critique]" in user_text:
        return 2
    return 1


def _detect_peer_from_session(headers: Any, payload: dict[str, Any]) -> int:
    sid = headers.get("X-Session-ID") or payload.get("user") or ""
    if "peer-2" in sid:
        return 2
    if "peer-1" in sid:
        return 1
    return 0


class _MockOpenAIServer:
    """In-process async OpenAI `/v1/chat/completions` mock server with concurrency tracking."""

    def __init__(
        self,
        handler: Callable[[dict[str, Any], dict[str, str], int, int], dict[str, Any]],
        *,
        delay_s: float = 0.0,
    ) -> None:
        self._handler = handler
        self._delay_s = delay_s
        self.requests: list[dict[str, Any]] = []
        self.in_flight = 0
        self.peak_in_flight = 0
        self._runner: web.AppRunner | None = None
        self.base_url: str = ""

    async def __aenter__(self) -> _MockOpenAIServer:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self._handle_chat)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        sockets = site._server.sockets  # type: ignore[union-attr]
        port = sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def _handle_chat(self, request: web.Request) -> web.Response:
        self.in_flight += 1
        if self.in_flight > self.peak_in_flight:
            self.peak_in_flight = self.in_flight
        try:
            payload = await request.json()
            headers = dict(request.headers)
            round_num = _detect_round_from_messages(payload.get("messages", []))
            peer_idx = _detect_peer_from_session(headers, payload)
            self.requests.append(
                {
                    "round": round_num,
                    "peer_idx": peer_idx,
                    "session_id": headers.get("X-Session-ID", ""),
                    "payload": payload,
                }
            )
            if self._delay_s > 0.0:
                await asyncio.sleep(self._delay_s)
            resp_body = self._handler(payload, headers, round_num, peer_idx)
            return web.json_response(resp_body)
        finally:
            self.in_flight -= 1


def _make_chat_json(
    content: str,
    *,
    prompt_tokens: int = 1000,
    cached_tokens: int = 900,
    completion_tokens: int = 100,
    reasoning_tokens: int = 40,
    model: str = "Qwen4-35B-A3B",
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


class TestTeamworkProtocol(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_3peer_concurrency_and_shared_prefix(self) -> None:
        def responder(_payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, peer_idx: int) -> dict[str, Any]:
            if round_num == 2:
                return _make_chat_json(f"Critique from peer {peer_idx}: check edge cases.")
            return _make_chat_json(
                f"DECISION: KEPT\nJUSTIFICATION: verified\nFINAL_ANSWER: 42",
                cached_tokens=0 if (round_num == 1 and peer_idx == 0) else 950,
            )

        async with _MockOpenAIServer(responder, delay_s=0.06) as srv:
            cfg = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv.base_url,
                max_concurrent_cases=2,
                enable_sandbox_verification=False,
            )
            case = TeamworkCase(
                case_id="conc-1",
                prompt="Compute the exact answer to life, the universe, and everything.",
                domain="general",
                target="42",
            )
            async with AsyncOpenAIChatClient(base_url=cfg.base_url, model=cfg.model) as client:
                rec = await solve_case_teamwork(case, client, cfg)

            self.assertEqual(srv.peak_in_flight, 3)
            self.assertEqual(len(srv.requests), 9)
            self.assertTrue(rec.teamwork_3peer_correct)

            # Verify Round 1 shared KV prefix byte-identity and distinct session IDs
            r1_reqs = [r for r in srv.requests if r["round"] == 1]
            self.assertEqual(len(r1_reqs), 3)
            expected_prefix = build_shared_problem_prefix(case.prompt)
            session_ids = set()
            for req in r1_reqs:
                msgs = req["payload"]["messages"]
                self.assertEqual(msgs[0]["content"], SHARED_SYSTEM_PROMPT)
                self.assertTrue(msgs[1]["content"].startswith(expected_prefix))
                session_ids.add(req["session_id"])
            self.assertEqual(len(session_ids), 3)

        # Multi-case batch bounded concurrency test (2 concurrent cases * 3 peers = 6 max in-flight)
        async with _MockOpenAIServer(responder, delay_s=0.05) as srv_batch:
            cfg_batch = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv_batch.base_url,
                max_concurrent_cases=2,
                enable_sandbox_verification=False,
            )
            cases = [
                TeamworkCase(case_id=f"batch-{i}", prompt=f"Problem {i}", domain="general", target="42")
                for i in range(4)
            ]
            recs = await run_benchmark_teamwork(cases, cfg_batch)
            self.assertEqual(len(recs), 4)
            self.assertGreaterEqual(srv_batch.peak_in_flight, 4)
            self.assertLessEqual(srv_batch.peak_in_flight, 6)

    async def test_blind_isolation_anonymous_critique_and_zero_target_leakage(self) -> None:
        secret_target = "SECRET_TARGET_99942"

        def responder(_payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, peer_idx: int) -> dict[str, Any]:
            if round_num == 1:
                return _make_chat_json(
                    f"<think>PRIVATE_THOUGHT_P{peer_idx}</think>\n"
                    f"VISIBLE_DRAFT_P{peer_idx}\nFINAL_ANSWER: {secret_target}"
                )
            if round_num == 2:
                return _make_chat_json(f"CRITIQUE_TEXT_FROM_P{peer_idx}")
            return _make_chat_json(
                f"DECISION: KEPT\nJUSTIFICATION: confirmed\nFINAL_ANSWER: {secret_target}"
            )

        async with _MockOpenAIServer(responder) as srv:
            cfg = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv.base_url,
                enable_sandbox_verification=False,
            )
            case = TeamworkCase(
                case_id="iso-1",
                prompt="Solve carefully without seeing peer drafts.",
                domain="general",
                target=secret_target,
            )
            async with AsyncOpenAIChatClient(base_url=cfg.base_url, model=cfg.model) as client:
                rec = await solve_case_teamwork(case, client, cfg)
            self.assertTrue(rec.teamwork_3peer_correct)

            # Check Round 1: zero peer draft leakage and zero hidden target leakage
            for req in [r for r in srv.requests if r["round"] == 1]:
                user_msg = req["payload"]["messages"][-1]["content"]
                self.assertNotIn(secret_target, user_msg)
                self.assertNotIn("VISIBLE_DRAFT_P", user_msg)
                self.assertNotIn("Candidate X", user_msg)

            # Check Round 2: strictly anonymous [Candidate X]/[Candidate Y], no own draft, no <think> leak
            for req in [r for r in srv.requests if r["round"] == 2]:
                pidx = req["peer_idx"]
                user_msg = req["payload"]["messages"][-1]["content"]
                self.assertIn("[Candidate X]", user_msg)
                self.assertIn("[Candidate Y]", user_msg)
                self.assertNotIn(f"VISIBLE_DRAFT_P{pidx}", user_msg)
                self.assertNotIn("PRIVATE_THOUGHT_P", user_msg)
                self.assertNotIn("first_principles_formalizer", user_msg)
                self.assertNotIn("edge_case_skeptic", user_msg)
                for other in range(3):
                    if other != pidx:
                        self.assertIn(f"VISIBLE_DRAFT_P{other}", user_msg)

            # Check Round 3: peer sees own draft + other 2 critiques, never its own critique
            for req in [r for r in srv.requests if r["round"] == 3]:
                pidx = req["peer_idx"]
                user_msg = req["payload"]["messages"][-1]["content"]
                self.assertIn(f"VISIBLE_DRAFT_P{pidx}", user_msg)
                self.assertNotIn(f"CRITIQUE_TEXT_FROM_P{pidx}", user_msg)
                for other in range(3):
                    if other != pidx:
                        self.assertIn(f"CRITIQUE_TEXT_FROM_P{other}", user_msg)

    async def test_python_sandbox_timeout_and_verification_safety(self) -> None:
        # Infinite loop must be terminated cleanly within bounded wall time
        timeout_res = await asyncio.to_thread(
            verify_code_candidate,
            "while True:\n    pass\n",
            "",
            timeout_s=0.5,
        )
        self.assertFalse(timeout_res.passed)
        self.assertTrue(timeout_res.timed_out)
        self.assertLess(timeout_res.duration_ms, 5000.0)
        self.assertIn("TIMEOUT", timeout_res.to_compact_feedback())

        # Valid code + passing test
        ok_res = await asyncio.to_thread(
            verify_code_candidate,
            "def add(a, b):\n    return a + b\n",
            "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n",
            timeout_s=5.0,
        )
        self.assertTrue(ok_res.passed)
        self.assertFalse(ok_res.timed_out)

        # Failing test captures concise error
        fail_res = await asyncio.to_thread(
            verify_code_candidate,
            "def add(a, b):\n    return a - b\n",
            "assert add(2, 3) == 5\n",
            timeout_s=5.0,
        )
        self.assertFalse(fail_res.passed)
        self.assertFalse(fail_res.timed_out)
        self.assertIn("AssertionError", fail_res.error_summary)

        # Math script verification (stdlib fractions)
        math_ok = await asyncio.to_thread(
            verify_math_script,
            "assert fractions.Fraction(1, 2) + fractions.Fraction(1, 3) == fractions.Fraction(5, 6)\n",
            timeout_s=5.0,
        )
        self.assertTrue(math_ok.passed)

    async def test_consensus_3_0_unanimous_and_early_exit(self) -> None:
        def responder(_payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, _peer_idx: int) -> dict[str, Any]:
            if round_num == 2:
                return _make_chat_json("Checked boundary cases, found no defect.")
            return _make_chat_json("DECISION: KEPT\nJUSTIFICATION: solid\nFINAL_ANSWER: 137")

        async with _MockOpenAIServer(responder) as srv:
            case = TeamworkCase(case_id="u-1", prompt="Find inverse alpha.", domain="math", target="137")
            cfg_full = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv.base_url,
                early_exit_unanimous=False,
                enable_sandbox_verification=False,
            )
            async with AsyncOpenAIChatClient(base_url=cfg_full.base_url, model=cfg_full.model) as client:
                rec_full = await solve_case_teamwork(case, client, cfg_full)
            self.assertEqual(rec_full.agreement_pattern, "3-0")
            self.assertEqual(rec_full.selection_method, "unanimous_3_0")
            self.assertFalse(rec_full.early_exited)
            self.assertTrue(rec_full.single_agent_peer1_correct)
            self.assertTrue(rec_full.teamwork_3peer_correct)
            self.assertEqual(len(srv.requests), 9)

            srv.requests.clear()
            cfg_fast = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv.base_url,
                early_exit_unanimous=True,
                enable_sandbox_verification=False,
            )
            async with AsyncOpenAIChatClient(base_url=cfg_fast.base_url, model=cfg_fast.model) as client:
                rec_fast = await solve_case_teamwork(case, client, cfg_fast)
            self.assertEqual(rec_fast.agreement_pattern, "3-0")
            self.assertEqual(rec_fast.selection_method, "unanimous_early_exit")
            self.assertTrue(rec_fast.early_exited)
            self.assertEqual(len(srv.requests), 3)

    async def test_consensus_2_1_self_correction_from_wrong_peer1(self) -> None:
        # Round 1: Peer 0=10 (wrong), Peer 1=12 (right), Peer 2=10 (wrong) -> MajVote=10 (wrong), Peer1=10 (wrong)
        # Round 3: Peer 0 flips to 12 after critique, Peer 1 keeps 12, Peer 2 keeps 10 -> 2-1 teamwork wins!
        def responder(_payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, peer_idx: int) -> dict[str, Any]:
            if round_num == 1:
                ans = "12" if peer_idx == 1 else "10"
                return _make_chat_json(f"Derivation...\nFINAL_ANSWER: {ans}")
            if round_num == 2:
                return _make_chat_json("Counterexample: n=3 yields 12, not 10 (missed boundary term).")
            if peer_idx == 0:
                return _make_chat_json(
                    "DECISION: FLIPPED\nJUSTIFICATION: n=3 counterexample proved missing boundary term\nFINAL_ANSWER: 12"
                )
            if peer_idx == 1:
                return _make_chat_json(
                    "DECISION: KEPT\nJUSTIFICATION: boundary check confirmed\nFINAL_ANSWER: 12"
                )
            return _make_chat_json(
                "DECISION: KEPT\nJUSTIFICATION: keeping original\nFINAL_ANSWER: 10"
            )

        async with _MockOpenAIServer(responder) as srv:
            cfg = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv.base_url,
                enable_sandbox_verification=False,
            )
            case = TeamworkCase(case_id="rescue-1", prompt="Count valid paths.", domain="math", target="12")
            async with AsyncOpenAIChatClient(base_url=cfg.base_url, model=cfg.model) as client:
                rec = await solve_case_teamwork(case, client, cfg)

            self.assertFalse(rec.single_agent_peer1_correct)
            self.assertFalse(rec.majvote_3peer_correct)
            self.assertTrue(rec.teamwork_3peer_correct)
            self.assertEqual(rec.agreement_pattern, "2-1")
            self.assertEqual(rec.selection_method, "majority_2_1")
            self.assertEqual(rec.selected_answer, "12")
            self.assertEqual(rec.flip_wrong_to_right, 1)
            self.assertEqual(rec.flip_right_to_wrong, 0)
            self.assertTrue(rec.consensus_rescued_peer1)
            self.assertFalse(rec.consensus_regressed_peer1)

    async def test_consensus_1_1_1_code_verifier_tiebreak(self) -> None:
        # Three distinct code answers in Round 3; only Peer 1 passes public + other-peer adversarial tests.
        buggy_p0 = "def safe_max(xs):\n    return max(xs)\n"  # crashes on empty list
        correct_p1 = "def safe_max(xs):\n    return max(xs) if xs else 0\n"
        buggy_p2 = "def safe_max(xs):\n    m = 0\n    for x in xs:\n        if x > m:\n            m = x\n    return m\n"  # wrong on all-negative

        def responder(_payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, peer_idx: int) -> dict[str, Any]:
            if round_num == 1:
                code = (buggy_p0, correct_p1, buggy_p2)[peer_idx]
                return _make_chat_json(f"```python\n{code}```\nFINAL_ANSWER: impl_{peer_idx}")
            if round_num == 2:
                tests = (
                    "```python\nassert safe_max([-5, -2]) == -2\n```",
                    "```python\nassert safe_max([]) == 0\nassert safe_max([-3, -1]) == -1\n```",
                    "```python\nassert safe_max([]) == 0\n```",
                )[peer_idx]
                return _make_chat_json(f"Adversarial edge-case tests:\n{tests}")
            code = (buggy_p0, correct_p1, buggy_p2)[peer_idx]
            return _make_chat_json(
                f"DECISION: KEPT\nJUSTIFICATION: final version\n```python\n{code}```\nFINAL_ANSWER: impl_{peer_idx}"
            )

        def hidden_code_grader(_case: TeamworkCase, _ans: str, code: str) -> bool:
            res = verify_code_candidate(
                code,
                "assert safe_max([]) == 0\nassert safe_max([-10, -4]) == -4\nassert safe_max([3, 1, 9]) == 9\n",
                timeout_s=5.0,
            )
            return res.passed

        async with _MockOpenAIServer(responder) as srv:
            cfg = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv.base_url,
                enable_sandbox_verification=True,
                sandbox_timeout_s=5.0,
            )
            case = TeamworkCase(
                case_id="code-tie-1",
                prompt="Write `safe_max(xs)` returning 0 for empty list or max element otherwise.",
                domain="code",
                public_smoke_test="assert safe_max([1, 5, 2]) == 5\n",
            )
            async with AsyncOpenAIChatClient(base_url=cfg.base_url, model=cfg.model) as client:
                rec = await solve_case_teamwork(case, client, cfg, evaluator=hidden_code_grader)

            self.assertEqual(rec.agreement_pattern, "1-1-1")
            self.assertEqual(rec.selection_method, "verifier_tiebreak_1_1_1")
            self.assertEqual(rec.selected_peer_index, 1)
            self.assertFalse(rec.single_agent_peer1_correct)
            self.assertTrue(rec.teamwork_3peer_correct)
            self.assertGreaterEqual(rec.sandbox_verifications_run, 6)
            self.assertEqual(rec.sandbox_timeouts, 0)

    async def test_consensus_1_1_1_math_verifier_tiebreak(self) -> None:
        def responder(_payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, peer_idx: int) -> dict[str, Any]:
            if round_num == 1:
                ans = ("15", "16", "17")[peer_idx]
                return _make_chat_json(f"FINAL_ANSWER: {ans}")
            if round_num == 2:
                return _make_chat_json("```python\nassert 2**4 + 1 == 17\n```")
            if peer_idx == 2:
                return _make_chat_json(
                    "DECISION: KEPT\nJUSTIFICATION: script verified\n"
                    "```python\nassert 2**4 + 1 == 17\n```\nFINAL_ANSWER: 17"
                )
            wrong = "15" if peer_idx == 0 else "16"
            return _make_chat_json(
                f"DECISION: KEPT\nJUSTIFICATION: unverified\n"
                f"```python\nassert 2**4 + 1 == {wrong}\n```\nFINAL_ANSWER: {wrong}"
            )

        async with _MockOpenAIServer(responder) as srv:
            cfg = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv.base_url,
                enable_sandbox_verification=True,
                sandbox_timeout_s=5.0,
            )
            case = TeamworkCase(case_id="math-tie-1", prompt="Compute 2^4 + 1.", domain="math", target="17")
            async with AsyncOpenAIChatClient(base_url=cfg.base_url, model=cfg.model) as client:
                rec = await solve_case_teamwork(case, client, cfg)

            self.assertEqual(rec.agreement_pattern, "1-1-1")
            self.assertEqual(rec.selection_method, "verifier_tiebreak_1_1_1")
            self.assertEqual(rec.selected_peer_index, 2)
            self.assertEqual(rec.selected_answer, "17")
            self.assertFalse(rec.single_agent_peer1_correct)
            self.assertTrue(rec.teamwork_3peer_correct)

    async def test_exact_token_and_wall_multiplier_accounting(self) -> None:
        # Exact controlled token counts per (round, peer):
        # R1: Peer0 (1000p, 0c, 100comp, 40reas), Peer1 (1000p, 950c, 120comp, 50reas), Peer2 (1000p, 950c, 80comp, 30reas)
        # R2: 3 peers * (1500p, 1200c, 50comp, 20reas)
        # R3: 3 peers * (1800p, 1500c, 100comp, 40reas)
        # Total prompt = 3000 + 4500 + 5400 = 12900
        # Total cached = 1900 + 3600 + 4500 = 10000
        # Total completion = 300 + 150 + 300 = 750  (vs 1x=100 -> 7.5x)
        # Total reasoning = 120 + 60 + 120 = 300
        def responder(_payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, peer_idx: int) -> dict[str, Any]:
            if round_num == 1:
                comp = (100, 120, 80)[peer_idx]
                reas = (40, 50, 30)[peer_idx]
                cached = 0 if peer_idx == 0 else 950
                return _make_chat_json(
                    "FINAL_ANSWER: 7",
                    prompt_tokens=1000,
                    cached_tokens=cached,
                    completion_tokens=comp,
                    reasoning_tokens=reas,
                )
            if round_num == 2:
                return _make_chat_json(
                    "Check edge cases.",
                    prompt_tokens=1500,
                    cached_tokens=1200,
                    completion_tokens=50,
                    reasoning_tokens=20,
                )
            return _make_chat_json(
                "DECISION: KEPT\nJUSTIFICATION: ok\nFINAL_ANSWER: 7",
                prompt_tokens=1800,
                cached_tokens=1500,
                completion_tokens=100,
                reasoning_tokens=40,
            )

        async with _MockOpenAIServer(responder, delay_s=0.04) as srv:
            cfg = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv.base_url,
                enable_sandbox_verification=False,
            )
            case = TeamworkCase(case_id="tok-1", prompt="3 + 4?", domain="math", target="7")
            async with AsyncOpenAIChatClient(base_url=cfg.base_url, model=cfg.model) as client:
                rec = await solve_case_teamwork(case, client, cfg)

            self.assertEqual(rec.prompt_tokens, 12900)
            self.assertEqual(rec.cached_tokens, 10000)
            self.assertEqual(rec.completion_tokens, 750)
            self.assertEqual(rec.reasoning_tokens, 300)
            self.assertAlmostEqual(rec.prefill_cache_hit_rate, 10000 / 12900, places=5)
            self.assertAlmostEqual(rec.token_multiplier_vs_1x, 7.5, places=4)
            self.assertAlmostEqual(rec.total_token_multiplier_vs_1x, (12900 + 750) / 1100, places=4)
            self.assertGreater(rec.wall_ms_1x, 20.0)
            self.assertGreaterEqual(rec.wall_ms_3x, rec.wall_ms_1x * 2.0)
            self.assertAlmostEqual(rec.wall_multiplier_vs_1x, rec.wall_ms_3x / rec.wall_ms_1x, places=3)

    async def test_resumable_jsonl_checkpointing_with_truncated_tail(self) -> None:
        def responder(payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, _peer_idx: int) -> dict[str, Any]:
            if round_num == 2:
                return _make_chat_json("Adversarial check.")
            return _make_chat_json("DECISION: KEPT\nJUSTIFICATION: ok\nFINAL_ANSWER: OK")

        cases = [
            TeamworkCase(case_id=f"c{i}", prompt=f"Task {i}", domain="general", target="OK")
            for i in range(1, 5)
        ]

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "teamwork_checkpoint.jsonl"
            async with _MockOpenAIServer(responder) as srv:
                cfg = TeamworkConfig(
                    model="Qwen4-35B-A3B",
                    base_url=srv.base_url,
                    max_concurrent_cases=2,
                    enable_sandbox_verification=False,
                )
                first_recs = await run_benchmark_teamwork(cases[:2], cfg, output_jsonl=ckpt)
                self.assertEqual([r.case_id for r in first_recs], ["c1", "c2"])
                self.assertEqual(len(srv.requests), 18)  # 2 cases * 9 calls

                # Simulate crash leaving a truncated trailing line in JSONL
                with ckpt.open("a", encoding="utf-8") as fh:
                    fh.write('{"case_id": "c3", "domain": "general", "broken')

                srv.requests.clear()
                resumed_recs = await run_benchmark_teamwork(cases, cfg, output_jsonl=ckpt)
                self.assertEqual([r.case_id for r in resumed_recs], ["c1", "c2", "c3", "c4"])
                # Zero duplicate requests for c1/c2; strictly 2 remaining cases * 9 calls = 18
                self.assertEqual(len(srv.requests), 18)
                for req in srv.requests:
                    self.assertNotIn("/c1/", req["session_id"])
                    self.assertNotIn("/c2/", req["session_id"])

                # Checkpoint file on disk is clean JSONL with exactly 4 valid lines
                raw_lines = [ln for ln in ckpt.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(raw_lines), 4)
                loaded = load_completed_records(ckpt)
                self.assertEqual(sorted(loaded.keys()), ["c1", "c2", "c3", "c4"])

    async def test_guardrails_gateway_port_and_model_policy(self) -> None:
        with self.assertRaises(ValueError):
            AsyncOpenAIChatClient(base_url="http://127.0.0.1:8096/v1", model="Qwen4-35B-A3B")
        with self.assertRaises(ValueError):
            AsyncOpenAIChatClient(base_url="http://127.0.0.1:10150/v1", model="claude-3-opus")

        # Verify Inspect AI solver factory is host-import safe even when inspect_ai is absent
        solver = peer_teamwork_solver(base_url="http://127.0.0.1:10150/v1", model="Qwen4-35B-A3B")
        self.assertTrue(callable(solver))

    async def test_summarize_teamwork_stats_mcnemar_wilson_and_markdown(self) -> None:
        def _rec(
            cid: str,
            s1: bool,
            sm: bool,
            st: bool,
            *,
            pattern: str = "3-0",
            r2w: int = 0,
            w2r: int = 0,
        ) -> TeamworkCaseRecord:
            return TeamworkCaseRecord(
                case_id=cid,
                domain="code",
                mode="anti_sycophancy",
                model="Qwen4-35B-A3B",
                run_id="run-stat",
                single_agent_peer1_correct=s1,
                majvote_3peer_correct=sm,
                teamwork_3peer_correct=st,
                prompt_tokens=10000,
                cached_tokens=8800,
                completion_tokens=700,
                reasoning_tokens=300,
                prefill_cache_hit_rate=0.88,
                prompt_tokens_1x=2000,
                cached_tokens_1x=0,
                completion_tokens_1x=140,
                reasoning_tokens_1x=60,
                token_multiplier_vs_1x=5.0,
                total_token_multiplier_vs_1x=5.0,
                wall_ms_1x=1000.0,
                wall_ms_3x=2200.0,
                wall_multiplier_vs_1x=2.2,
                agreement_pattern=pattern,
                phase1_agreement_pattern=pattern,
                selection_method="majority_2_1",
                selected_peer_index=0,
                selected_answer="ok",
                selected_code="",
                early_exited=False,
                phase1_answers=["a", "a", "a"],
                phase3_answers=["a", "a", "a"],
                phase3_decisions=["KEPT", "KEPT", "KEPT"],
                flip_right_to_wrong=r2w,
                flip_wrong_to_right=w2r,
                consensus_rescued_peer1=(not s1) and st,
                consensus_regressed_peer1=s1 and (not st),
                sandbox_verifications_run=6,
                sandbox_timeouts=0,
                peer_lenses=["a", "b", "c"],
                timestamp_utc="2026-12-21T00:00:00+00:00",
            )

        # 10 cases: 1x = 4/10 (40%), MajVote = 6/10 (60%), Teamwork = 9/10 (90%) -> n10=5, n01=0 vs 1x
        lift_records = [
            _rec("c1", True, True, True, pattern="3-0"),
            _rec("c2", True, True, True, pattern="3-0"),
            _rec("c3", True, True, True, pattern="3-0"),
            _rec("c4", True, True, True, pattern="3-0"),
            _rec("c5", False, True, True, pattern="2-1", w2r=1),
            _rec("c6", False, True, True, pattern="2-1", w2r=1),
            _rec("c7", False, False, True, pattern="2-1", w2r=2),
            _rec("c8", False, False, True, pattern="1-1-1", w2r=1),
            _rec("c9", False, False, True, pattern="2-1", w2r=1),
            _rec("c10", False, False, False, pattern="1-1-1"),
        ]
        summary = summarize_records(lift_records, benchmark_name="LiveCodeBench Fresh")
        self.assertEqual(summary["single_agent_1x"]["correct"], 4)
        self.assertEqual(summary["majvote_3x"]["correct"], 6)
        self.assertEqual(summary["teamwork_3x"]["correct"], 9)
        self.assertAlmostEqual(summary["delta_vs_1x_pp"], 50.0, places=2)
        self.assertAlmostEqual(summary["delta_vs_majvote_pp"], 30.0, places=2)
        self.assertEqual(summary["mcnemar_teamwork_vs_1x"]["n10_cand_only"], 5)
        self.assertEqual(summary["mcnemar_teamwork_vs_1x"]["n01_ref_only"], 0)
        self.assertAlmostEqual(summary["mcnemar_teamwork_vs_1x"]["p_value_two_sided"], 2 * (0.5**5), places=6)
        self.assertAlmostEqual(summary["tokens"]["prefill_cache_hit_pct"], 88.0, places=2)
        self.assertAlmostEqual(summary["tokens"]["aggregate_output_token_multiplier_vs_1x"], 5.0, places=2)
        self.assertAlmostEqual(summary["latency"]["mean_wall_multiplier_vs_1x"], 2.2, places=2)
        self.assertEqual(summary["agreement_patterns"], {"3-0": 4, "2-1": 4, "1-1-1": 2})
        self.assertEqual(summary["recommendation"], "RECOMMENDED")

        # Sycophancy regression dataset must be flagged NOT RECOMMENDED openly
        reg_records = [
            _rec("r1", True, True, False, pattern="2-1", r2w=2, w2r=0),
            _rec("r2", True, True, False, pattern="2-1", r2w=1, w2r=0),
            _rec("r3", True, True, True, pattern="3-0", r2w=0, w2r=0),
        ]
        reg_summary = summarize_records(reg_records, benchmark_name="GPQA Diamond")
        self.assertIn("NOT RECOMMENDED", reg_summary["recommendation"])

        md = render_markdown_report([summary, reg_summary])
        self.assertIn("LiveCodeBench Fresh", md)
        self.assertIn("GPQA Diamond", md)
        self.assertIn("5.00x", md)
        self.assertIn("88.0%", md)
        self.assertIn("NOT RECOMMENDED", md)
        self.assertNotIn("—", md)

        # CLI end-to-end test via temporary JSONL file
        with tempfile.TemporaryDirectory() as td:
            in_jsonl = Path(td) / "lift.jsonl"
            out_json = Path(td) / "summary.json"
            out_md = Path(td) / "report.md"
            in_jsonl.write_text(
                "\n".join(json.dumps(r.to_dict()) for r in lift_records) + "\n",
                encoding="utf-8",
            )
            file_summary = summarize_jsonl_file(in_jsonl, benchmark_name="LiveCodeBench Fresh")
            self.assertEqual(file_summary["n_cases"], 10)
            rc = summarize_cli_main(
                [
                    "--input",
                    str(in_jsonl),
                    "--benchmark",
                    "LiveCodeBench Fresh",
                    "--json-out",
                    str(out_json),
                    "--markdown-out",
                    str(out_md),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            parsed_json = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed_json["recommendation"], "RECOMMENDED")

    async def test_p0_4_sandbox_env_scrub_output_cap_and_matrix_limits(self) -> None:
        from tools.eval_core.sandbox_exec import run_python_snippet, run_sandboxed_command

        with mock.patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-secret-must-not-leak",
                "HF_TOKEN": "hf-secret-must-not-leak",
                "STRATA_AUTH_SECRET": "top-secret",
            },
            clear=False,
        ):
            res = await asyncio.to_thread(
                run_python_snippet,
                "import os\n"
                "assert 'OPENAI_API_KEY' not in os.environ\n"
                "assert 'HF_TOKEN' not in os.environ\n"
                "assert 'STRATA_AUTH_SECRET' not in os.environ\n"
                "print('CLEAN_ENV_OK')\n",
                "",
                timeout_s=5.0,
            )
            self.assertTrue(res.exit_code == 0, res.stderr)
            self.assertIn("CLEAN_ENV_OK", res.stdout)

        # Fail-closed when caller attempts to inject sensitive extra_env
        with self.assertRaises(ValueError):
            run_sandboxed_command(
                [sys.executable, "-c", "pass"],
                extra_env={"MY_API_KEY": "leak"},
                timeout_s=5.0,
            )

        # Bounded stdout streaming read caps memory strictly to max_output_bytes
        flood = await asyncio.to_thread(
            run_sandboxed_command,
            [sys.executable, "-I", "-c", "import sys; sys.stdout.write('A' * 600000)"],
            timeout_s=5.0,
            max_output_bytes=262_144,
        )
        self.assertEqual(flood.exit_code, 0)
        self.assertEqual(len(flood.stdout.encode("utf-8")), 262_144)

        # Optional isolation fails closed if requested binary is missing
        with mock.patch("tools.eval_core.sandbox_exec.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                run_sandboxed_command([sys.executable, "-c", "pass"], isolation="bwrap", timeout_s=5.0)
            with self.assertRaises(RuntimeError):
                run_sandboxed_command([sys.executable, "-c", "pass"], isolation="docker", timeout_s=5.0)

        # Round 2 test block cap: 20 blocks/peer -> capped at max_tests_per_peer=5
        peer_tests = {
            0: [f"assert add(1, {i}) == {1 + i}" for i in range(20)],
            1: [f"assert add(2, {i}) == {2 + i}" for i in range(20)],
        }
        deduped = deduplicate_peer_tests(peer_tests, max_tests_per_peer=5)
        self.assertEqual(len(deduped), 10)
        self.assertEqual(sum(1 for a, _ in deduped if a == 0), 5)
        self.assertEqual(sum(1 for a, _ in deduped if a == 1), 5)

        # Matrix wall-clock budget exhaustion halts gracefully with exact counters
        slow_scores = await asyncio.to_thread(
            run_adversarial_test_matrix,
            ["def add(a, b):\n    import time; time.sleep(2.0); return a + b\n", "def add(a, b):\n    return a + b\n"],
            {0: ["assert add(1, 2) == 3"]},
            timeout_s=0.3,
            max_total_wall_s=0.5,
        )
        self.assertEqual(len(slow_scores), 2)
        self.assertGreaterEqual(slow_scores[0].executions_run, 1)
        self.assertGreaterEqual(slow_scores[0].executions_timed_out, 1)
        self.assertTrue(any(s.budget_exhausted for s in slow_scores))

    async def test_p0_6_code_domain_final_answer_does_not_collapse(self) -> None:
        impl0 = "def solve(xs):\n    return xs[0]\n"
        impl1 = "def solve(xs):\n    return max(xs) if xs else 0\n"
        impl2 = "def solve(xs):\n    return sum(xs)\n"

        # extract_final_answer must prefer the code block over FINAL_ANSWER: solve
        txt0 = f"```python\n{impl0}```\nFINAL_ANSWER: solve"
        txt1 = f"```python\n{impl1}```\nFINAL_ANSWER: solve"
        txt2 = f"```python\n{impl2}```\nFINAL_ANSWER: solve"
        self.assertIn("return xs[0]", extract_final_answer(txt0, domain="code"))
        self.assertNotEqual(canonicalize_code(impl0), canonicalize_code(impl1))
        # Comments/whitespace differences canonicalize identically
        self.assertEqual(
            canonicalize_code("def f(x):\n    return x + 1\n"),
            canonicalize_code("def f(x): # comment\n\n    return   x+1\n"),
        )

        # Three distinct implementations ALL emitting `FINAL_ANSWER: solve` must NOT
        # trigger early_exit_unanimous, must NOT report 3-0, and must NOT collapse majvote.
        def responder(_payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, peer_idx: int) -> dict[str, Any]:
            impl = (impl0, impl1, impl2)[peer_idx]
            if round_num == 2:
                return _make_chat_json("```python\nassert solve([]) == 0\n```")
            return _make_chat_json(f"```python\n{impl}```\nFINAL_ANSWER: solve")

        def grader(_case: TeamworkCase, _ans: str, code: str) -> bool:
            return "max(xs) if xs else 0" in code

        async with _MockOpenAIServer(responder) as srv:
            cfg = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv.base_url,
                early_exit_unanimous=True,
                enable_sandbox_verification=True,
                sandbox_timeout_s=5.0,
            )
            case = TeamworkCase(
                case_id="code-collapse-1",
                prompt="Implement solve(xs).",
                domain="code",
                public_smoke_test="assert solve([3]) == 3\n",
            )
            async with AsyncOpenAIChatClient(base_url=cfg.base_url, model=cfg.model) as client:
                rec = await solve_case_teamwork(case, client, cfg, evaluator=grader)

            self.assertFalse(rec.early_exited)
            self.assertEqual(rec.agreement_pattern, "1-1-1")
            self.assertEqual(rec.phase1_agreement_pattern, "1-1-1")
            self.assertEqual(rec.selected_peer_index, 1)
            self.assertFalse(rec.single_agent_peer1_correct)
            self.assertFalse(rec.majvote_3peer_correct)
            self.assertTrue(rec.teamwork_3peer_correct)
            self.assertEqual(len(srv.requests), 9)

        # Three AST-identical implementations (differing only in comments) DO early-exit 3-0.
        def same_responder(_payload: dict[str, Any], _hdrs: dict[str, str], _round_num: int, peer_idx: int) -> dict[str, Any]:
            return _make_chat_json(f"```python\n# peer {peer_idx}\ndef solve(xs):\n    return max(xs) if xs else 0\n```\nFINAL_ANSWER: solve")

        async with _MockOpenAIServer(same_responder) as srv_same:
            cfg_same = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv_same.base_url,
                early_exit_unanimous=True,
                enable_sandbox_verification=True,
                sandbox_timeout_s=5.0,
            )
            case_same = TeamworkCase(
                case_id="code-same-1",
                prompt="Implement solve(xs).",
                domain="code",
                public_smoke_test="assert solve([3]) == 3\n",
            )
            async with AsyncOpenAIChatClient(base_url=cfg_same.base_url, model=cfg_same.model) as client:
                rec_same = await solve_case_teamwork(case_same, client, cfg_same, evaluator=grader)
            self.assertTrue(rec_same.early_exited)
            self.assertEqual(rec_same.agreement_pattern, "3-0")
            self.assertEqual(len(srv_same.requests), 3)

    async def test_p1_10_round3_label_mapping_math_override_guard_and_exact_counters(self) -> None:
        # 1) Direct check: math_script_substantiates_answer rejects trivial `print("ok")`
        ok_trivial = VerificationOutcome(True, 0, False, 1.0, "ok\n", "", kind="math")
        self.assertFalse(math_script_substantiates_answer("print('ok')", ok_trivial, "42"))
        self.assertTrue(math_script_substantiates_answer("assert 6 * 7 == 42", ok_trivial, "42"))
        ok_marker_mismatch = VerificationOutcome(True, 0, False, 1.0, "VERIFIED_ANSWER: 99\n", "", kind="math")
        self.assertFalse(math_script_substantiates_answer("print('VERIFIED_ANSWER: 99')", ok_marker_mismatch, "42"))
        ok_marker_match = VerificationOutcome(True, 0, False, 1.0, "VERIFIED_ANSWER: 42\n", "", kind="math")
        self.assertTrue(math_script_substantiates_answer("print('VERIFIED_ANSWER: 42')", ok_marker_match, "42"))

        # 2) Direct check: self-authored math verification cannot override 2-1 majority by default
        res_no_override = select_consensus(
            domain="math",
            round1_answers=["10", "10", "99"],
            round3_answers=["10", "10", "99"],
            math_verifications={
                0: VerificationOutcome(False, 1, False, 1.0, "", "err", kind="math"),
                1: VerificationOutcome(False, 1, False, 1.0, "", "err", kind="math"),
                2: VerificationOutcome(True, 0, False, 1.0, "ok", "", kind="math"),
            },
            allow_math_majority_override=False,
        )
        self.assertEqual(res_no_override.selection_method, "majority_2_1")
        self.assertEqual(res_no_override.selected_answer, "10")

        # 3) End-to-end Round 3 label mapping + math override block + no literal "TIMEOUT" false positive
        def responder(_payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, peer_idx: int) -> dict[str, Any]:
            if round_num == 1:
                ans = "99" if peer_idx == 2 else "42"
                return _make_chat_json(f"DRAFT_{peer_idx}\nFINAL_ANSWER: {ans}")
            if round_num == 2:
                return _make_chat_json(f"CRITIQUE_{peer_idx}: check Candidate X and Candidate Y")
            if peer_idx == 2:
                # Minority peer emits vacuous exit-0 script; must NOT override 2-1 majority
                return _make_chat_json(
                    "DECISION: KEPT\nJUSTIFICATION: ok\n```python\nprint('ok')\n```\nFINAL_ANSWER: 99"
                )
            return _make_chat_json(
                "DECISION: KEPT\nJUSTIFICATION: verified\n```python\nassert 1 == 2\n```\nFINAL_ANSWER: 42"
            )

        async with _MockOpenAIServer(responder) as srv:
            cfg = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv.base_url,
                enable_sandbox_verification=True,
                sandbox_timeout_s=5.0,
            )
            case = TeamworkCase(case_id="lbl-1", prompt="What is 6*7?", domain="math", target="42")
            async with AsyncOpenAIChatClient(base_url=cfg.base_url, model=cfg.model) as client:
                rec = await solve_case_teamwork(case, client, cfg)

            self.assertEqual(rec.agreement_pattern, "2-1")
            self.assertEqual(rec.selection_method, "majority_2_1")
            self.assertEqual(rec.selected_answer, "42")
            self.assertTrue(rec.teamwork_3peer_correct)
            self.assertEqual(rec.sandbox_timeouts, 0)

            for req in [r for r in srv.requests if r["round"] == 3]:
                user_msg = req["payload"]["messages"][-1]["content"]
                self.assertIn("your Round 1 draft was labeled Candidate ", user_msg)

        # Literal word "TIMEOUT" in ValueError text must NOT increment sandbox_timeouts
        def timeout_text_responder(_payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, peer_idx: int) -> dict[str, Any]:
            if round_num == 2:
                return _make_chat_json("```python\nassert f(1) == 2\n```")
            return _make_chat_json(
                "```python\ndef f(x):\n    raise ValueError('TIMEOUT_CONFIG_MISSING')\n```\nFINAL_ANSWER: f"
            )

        async with _MockOpenAIServer(timeout_text_responder) as srv_t:
            cfg_t = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv_t.base_url,
                enable_sandbox_verification=True,
                sandbox_timeout_s=5.0,
            )
            case_t = TeamworkCase(
                case_id="lit-timeout-1",
                prompt="Implement f(x).",
                domain="code",
                public_smoke_test="assert f(1) == 2\n",
            )
            async with AsyncOpenAIChatClient(base_url=cfg_t.base_url, model=cfg_t.model) as client:
                rec_t = await solve_case_teamwork(case_t, client, cfg_t)
            self.assertEqual(rec_t.sandbox_timeouts, 0)
            self.assertGreaterEqual(rec_t.sandbox_verifications_run, 6)

    async def test_p1_11_resume_keys_by_model_mode_and_client_http_retries(self) -> None:
        def responder(_payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, _peer_idx: int) -> dict[str, Any]:
            if round_num == 2:
                return _make_chat_json("check.")
            return _make_chat_json("DECISION: KEPT\nJUSTIFICATION: ok\nFINAL_ANSWER: 7")

        cases = [TeamworkCase(case_id="rk1", prompt="3+4?", domain="math", target="7")]
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "resume.jsonl"
            async with _MockOpenAIServer(responder) as srv:
                cfg_a = TeamworkConfig(
                    model="Model-A",
                    mode="majvote",
                    base_url=srv.base_url,
                    enable_sandbox_verification=False,
                )
                await run_benchmark_teamwork(cases, cfg_a, output_jsonl=ckpt)
                self.assertEqual(len(srv.requests), 3)

                # Different mode must NOT falsely skip rk1
                srv.requests.clear()
                cfg_b = TeamworkConfig(
                    model="Model-A",
                    mode="anti_sycophancy",
                    base_url=srv.base_url,
                    enable_sandbox_verification=False,
                )
                await run_benchmark_teamwork(cases, cfg_b, output_jsonl=ckpt)
                self.assertEqual(len(srv.requests), 9)

                # Different model must NOT falsely skip rk1
                srv.requests.clear()
                cfg_c = TeamworkConfig(
                    model="Model-B",
                    mode="majvote",
                    base_url=srv.base_url,
                    enable_sandbox_verification=False,
                )
                await run_benchmark_teamwork(cases, cfg_c, output_jsonl=ckpt)
                self.assertEqual(len(srv.requests), 3)

                by_key, had_corrupt = load_completed_records_by_key(ckpt)
                self.assertFalse(had_corrupt)
                self.assertEqual(len(by_key), 3)
                self.assertIn(("rk1", "Model-A", "majvote"), by_key)
                self.assertIn(("rk1", "Model-A", "anti_sycophancy"), by_key)
                self.assertIn(("rk1", "Model-B", "majvote"), by_key)

        # HTTP client retry discipline: 400/401/403/404 MUST fail immediately without retrying; 429/503 DO retry.
        counts = {"400": 0, "401": 0, "404": 0, "429": 0, "503": 0}

        async def _make_app(mode: str) -> tuple[web.AppRunner, str]:
            app = web.Application()

            async def _handler(_req: web.Request) -> web.Response:
                counts[mode] += 1
                if mode in ("429", "503") and counts[mode] >= 2:
                    return web.json_response(_make_chat_json("recovered"))
                return web.Response(status=int(mode), text=f"err {mode}")

            app.router.add_post("/v1/chat/completions", _handler)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
            return runner, f"http://127.0.0.1:{port}/v1"

        for bad_code in ("400", "401", "404"):
            runner, url = await _make_app(bad_code)
            try:
                async with AsyncOpenAIChatClient(base_url=url, model="Model-X", max_retries=3, retry_backoff_s=0.05) as client:
                    with self.assertRaises(NonRetryableHTTPError) as ctx:
                        await client.chat_completion([{"role": "user", "content": "hi"}])
                    self.assertEqual(ctx.exception.status, int(bad_code))
                self.assertEqual(counts[bad_code], 1)
            finally:
                await runner.cleanup()

        for transient_code in ("429", "503"):
            runner, url = await _make_app(transient_code)
            try:
                async with AsyncOpenAIChatClient(base_url=url, model="Model-X", max_retries=2, retry_backoff_s=0.05) as client:
                    resp = await client.chat_completion([{"role": "user", "content": "hi"}])
                    self.assertEqual(resp.content, "recovered")
                self.assertEqual(counts[transient_code], 2)
            finally:
                await runner.cleanup()

    async def test_p2_3_single_mode_and_summarize_honesty(self) -> None:
        def responder(_payload: dict[str, Any], _hdrs: dict[str, str], _round_num: int, _peer_idx: int) -> dict[str, Any]:
            return _make_chat_json("FINAL_ANSWER: 99")

        async with _MockOpenAIServer(responder) as srv:
            cfg = TeamworkConfig(
                model="Qwen4-35B-A3B",
                base_url=srv.base_url,
                mode="single",
                enable_sandbox_verification=False,
            )
            case = TeamworkCase(case_id="s-1", prompt="x?", domain="math", target="99")
            async with AsyncOpenAIChatClient(base_url=cfg.base_url, model=cfg.model) as client:
                rec = await solve_case_teamwork(case, client, cfg)
            self.assertEqual(rec.agreement_pattern, "single")
            self.assertEqual(rec.phase1_agreement_pattern, "single")
            self.assertIsNone(rec.majvote_3peer_correct)

        # Missing majvote_3peer_correct must NOT be silently replaced by single_agent_peer1_correct
        single_summary = summarize_records([rec], benchmark_name="SingleOnly")
        self.assertEqual(single_summary["n_majvote_graded"], 0)
        self.assertEqual(single_summary["majvote_3x"]["total"], 0)
        self.assertIsNone(single_summary["delta_vs_majvote_pp"])
        self.assertIsNone(single_summary["mcnemar_teamwork_vs_majvote"])
        md_single = render_markdown_report([single_summary])
        self.assertIn("n/a", md_single)
        self.assertNotIn("—", md_single)

        # Accuracy regression with zero flips must NOT claim "sycophancy regression"
        reg_no_flip = TeamworkCaseRecord(
            case_id="rf1",
            domain="math",
            mode="anti_sycophancy",
            model="Qwen4-35B-A3B",
            run_id="r",
            single_agent_peer1_correct=True,
            majvote_3peer_correct=False,
            teamwork_3peer_correct=False,
            prompt_tokens=100,
            cached_tokens=0,
            completion_tokens=10,
            reasoning_tokens=0,
            prefill_cache_hit_rate=0.0,
            prompt_tokens_1x=100,
            cached_tokens_1x=0,
            completion_tokens_1x=10,
            reasoning_tokens_1x=0,
            token_multiplier_vs_1x=1.0,
            total_token_multiplier_vs_1x=1.0,
            wall_ms_1x=10.0,
            wall_ms_3x=10.0,
            wall_multiplier_vs_1x=1.0,
            agreement_pattern="2-1",
            phase1_agreement_pattern="2-1",
            selection_method="majority_2_1",
            selected_peer_index=1,
            selected_answer="wrong",
            selected_code="",
            early_exited=False,
            phase1_answers=["right", "wrong", "wrong"],
            phase3_answers=["right", "wrong", "wrong"],
            phase3_decisions=["KEPT", "KEPT", "KEPT"],
            flip_right_to_wrong=0,
            flip_wrong_to_right=0,
            consensus_rescued_peer1=False,
            consensus_regressed_peer1=True,
            sandbox_verifications_run=0,
            sandbox_timeouts=0,
            peer_lenses=["a", "b", "c"],
            timestamp_utc="2026-12-21T00:00:00+00:00",
        )
        rf_sum = summarize_records([reg_no_flip], benchmark_name="NoFlipReg")
        self.assertEqual(rf_sum["recommendation"], "NOT RECOMMENDED (accuracy regression vs 1x)")

    async def test_teamwork_cli_main_dry_run_and_end_to_end(self) -> None:
        from benchmarks.eval_harness.teamwork.__main__ import (
            load_cases_from_jsonl,
            main as teamwork_cli_main,
            resolve_api_key,
            row_to_teamwork_case,
        )

        # Multi-schema loader + anti-cheat invariant (target never appears in prompt)
        aime_case = row_to_teamwork_case(
            {"id": "aime-1", "problem": "Find x if x + 2 = 5.", "answer": "SECRET_AIME_3"},
            index=0,
            default_domain="math",
        )
        self.assertEqual(aime_case.domain, "math")
        self.assertEqual(aime_case.target, "SECRET_AIME_3")
        self.assertNotIn("SECRET_AIME_3", aime_case.prompt)

        gpqa_case = row_to_teamwork_case(
            {
                "record_id": "gpqa-1",
                "Question": "Which gas dominates Earth's atmosphere?",
                "options": ["Oxygen", "Nitrogen", "Argon", "CO2"],
                "Correct Answer": "B",
            },
            index=1,
            default_domain="general",
        )
        self.assertIn("B) Nitrogen", gpqa_case.prompt)
        self.assertEqual(gpqa_case.target, "B")

        lcb_case = row_to_teamwork_case(
            {
                "question_id": "lcb-1",
                "question_content": "Return a + b.",
                "public_test_cases": "assert add(1, 2) == 3",
            },
            index=2,
            default_domain="auto",
        )
        self.assertEqual(lcb_case.domain, "code")
        self.assertEqual(lcb_case.public_smoke_test, "assert add(1, 2) == 3")

        def responder(_payload: dict[str, Any], hdrs: dict[str, str], round_num: int, peer_idx: int) -> dict[str, Any]:
            # Verify env-file bearer token arrived on header without being printed
            self.assertEqual(hdrs.get("Authorization"), "Bearer synthetic-test-token")
            if round_num == 1:
                ans = "7" if peer_idx == 0 else "42"
                return _make_chat_json(f"Reasoning {peer_idx}\nFINAL_ANSWER: {ans}")
            if round_num == 2:
                return _make_chat_json("Check arithmetic carefully.")
            return _make_chat_json("DECISION: FLIPPED\nJUSTIFICATION: arithmetic fixed\nFINAL_ANSWER: 42")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tasks_jsonl = root / "aime2026_sample.jsonl"
            tasks_jsonl.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "a1", "problem": "Compute 6 * 7.", "answer": "42"}),
                        json.dumps({"id": "a2", "problem": "Compute 21 + 21.", "answer": "42"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            env_file = root / "gateway.env"
            env_file.write_text("OPENAI_API_KEY='synthetic-test-token'\n", encoding="utf-8")
            self.assertEqual(resolve_api_key(env_file=env_file), "synthetic-test-token")

            loaded = load_cases_from_jsonl(tasks_jsonl, default_domain="math")
            self.assertEqual(len(loaded), 2)

            out_jsonl = root / "out.jsonl"
            sum_json = root / "summary.json"
            rep_md = root / "report.md"

            # Raw engine port :8096 must be blocked
            with self.assertRaises(ValueError):
                teamwork_cli_main(
                    [
                        "--base-url",
                        "http://127.0.0.1:8096/v1",
                        "--model",
                        "Qwen4-35B-A3B",
                        "--input",
                        str(tasks_jsonl),
                        "--output",
                        str(out_jsonl),
                        "--dry-run",
                    ]
                )

            # Dry-run discloses 7 * 3 = 21 effective slots
            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_dry = teamwork_cli_main(
                    [
                        "--base-url",
                        "https://gateway.example.com:18443/v1",
                        "--model",
                        "Qwen4-35B-A3B",
                        "--suite",
                        "aime2026",
                        "--input",
                        str(tasks_jsonl),
                        "--concurrency",
                        "7",
                        "--output",
                        str(out_jsonl),
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc_dry, 0)
            plan = json.loads(buf.getvalue())
            self.assertEqual(plan["effective_concurrent_slots"], 21)
            self.assertIn("3x equal-peer", plan["test_time_compute_disclosure"])

            # End-to-end mock-HTTP run (run inside worker thread via asyncio.to_thread so server stays responsive)
            async with _MockOpenAIServer(responder) as srv:
                buf_run = io.StringIO()
                with redirect_stdout(buf_run):
                    rc = await asyncio.to_thread(
                        teamwork_cli_main,
                        [
                            "--base-url",
                            srv.base_url,
                            "--model",
                            "Qwen4-35B-A3B",
                            "--suite",
                            "aime2026",
                            "--mode",
                            "anti_sycophancy",
                            "--input",
                            str(tasks_jsonl),
                            "--concurrency",
                            "2",
                            "--no-sandbox",
                            "--env-file",
                            str(env_file),
                            "--output",
                            str(out_jsonl),
                            "--summary-json",
                            str(sum_json),
                            "--report-md",
                            str(rep_md),
                        ],
                    )
                self.assertEqual(rc, 0)
                self.assertNotIn("synthetic-test-token", buf_run.getvalue())
                summary = json.loads(sum_json.read_text(encoding="utf-8"))
                self.assertEqual(summary["n_cases"], 2)
                self.assertEqual(summary["single_agent_1x"]["pct"], 0.0)
                self.assertEqual(summary["teamwork_3x"]["pct"], 100.0)
                self.assertEqual(summary["anti_sycophancy"]["flip_wrong_to_right"], 2)
                self.assertEqual(summary["anti_sycophancy"]["flip_right_to_wrong"], 0)
                self.assertTrue(rep_md.is_file())
                self.assertIn("AIME 2026", rep_md.read_text(encoding="utf-8"))

                # Confirm summarize_teamwork.py CLI consumes __main__.py JSONL end-to-end
                cli_sum_json = root / "cli_summary.json"
                cli_rep_md = root / "cli_report.md"
                rc_sum = summarize_cli_main(
                    [
                        "--input",
                        str(out_jsonl),
                        "--benchmark",
                        "AIME 2026",
                        "--json-out",
                        str(cli_sum_json),
                        "--markdown-out",
                        str(cli_rep_md),
                    ]
                )
                self.assertEqual(rc_sum, 0)
                cli_summary = json.loads(cli_sum_json.read_text(encoding="utf-8"))
                self.assertEqual(cli_summary["teamwork_3x"]["pct"], 100.0)
                self.assertNotIn("synthetic-test-token", cli_rep_md.read_text(encoding="utf-8"))

    async def test_harbor_peer_teamwork_runner_plan_anti_cheat_and_end_to_end(self) -> None:
        from benchmarks.eval_harness.teamwork.harbor_peer_teamwork_runner import (
            build_peer_harbor_plan,
            main as harbor_tw_cli_main,
            run_harbor_peer_teamwork,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jobs_dir = root / "harbor_jobs"

            # Plan checks: 7 * 3 = 21 slots, zero secrets in argv, blocks :8096
            plan_tw = build_peer_harbor_plan(
                suite="terminal_bench_2_full",
                base_url="https://gateway.example.com:18443/v1",
                model="Qwen4-35B-A3B",
                jobs_dir=jobs_dir,
                mode="anti_sycophancy",
                execution_mode="docker",
                concurrency=7,
                n_tasks=10,
            )
            self.assertEqual(plan_tw["n_peers"], 3)
            self.assertEqual(plan_tw["effective_concurrent_slots"], 21)
            self.assertEqual(len(plan_tw["peer_jobs"]), 3)
            for pj in plan_tw["peer_jobs"]:
                self.assertNotIn("OPENAI_API_KEY=", " ".join(pj["cmd"]))

            plan_1x = build_peer_harbor_plan(
                suite="swe_bench_verified",
                base_url="https://gateway.example.com:18443/v1",
                model="Qwen4-35B-A3B",
                jobs_dir=jobs_dir / "single",
                mode="single",
                execution_mode="host",
                concurrency=4,
                n_tasks=5,
            )
            self.assertEqual(plan_1x["n_peers"], 1)
            self.assertEqual(plan_1x["effective_concurrent_slots"], 4)

            with self.assertRaises(ValueError):
                build_peer_harbor_plan(
                    suite="terminal_bench_2_full",
                    base_url="http://127.0.0.1:8096/v1",
                    model="Qwen4-35B-A3B",
                    jobs_dir=jobs_dir,
                )

            # End-to-end mock Harbor + mock HTTP R2/R3 critique verifying zero reward leakage
            seen_prompts: list[str] = []

            def responder(payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, peer_idx: int) -> dict[str, Any]:
                user_msg = str(payload["messages"][-1]["content"])
                seen_prompts.append(user_msg)
                if round_num == 2:
                    return _make_chat_json(
                        f"Defect analysis by peer {peer_idx}: fix off-by-one.",
                        prompt_tokens=600,
                        cached_tokens=500,
                        completion_tokens=120,
                    )
                # Peer 0 adopts Candidate X/Y (mapped to peer 1 or 2 which passed!)
                if peer_idx == 0:
                    return _make_chat_json(
                        "DECISION: FLIPPED\nJUSTIFICATION: peer patch fixes off-by-one\nFINAL_CANDIDATE: X",
                        prompt_tokens=700,
                        cached_tokens=600,
                        completion_tokens=150,
                    )
                return _make_chat_json(
                    "DECISION: KEPT\nJUSTIFICATION: minimal verified diff\nFINAL_CANDIDATE: KEEP",
                    prompt_tokens=700,
                    cached_tokens=600,
                    completion_tokens=100,
                )

            def fake_harbor_runner(job: dict[str, Any]) -> list[dict[str, Any]]:
                pidx = int(job["peer_index"])
                if pidx == 0:
                    return [
                        {
                            "task_id": "tb-001",
                            "passed": False,
                            "wall_ms": 1000.0,
                            "prompt_tokens": 1000,
                            "cached_tokens": 800,
                            "completion_tokens": 200,
                            "reasoning_tokens": 80,
                            "patch_text": "def f(x):\n    return x - 1  # buggy\n",
                        }
                    ]
                # Peers 1 and 2 emit identical correct patches -> 2-1 majority wins
                return [
                    {
                        "task_id": "tb-001",
                        "passed": True,
                        "wall_ms": 1100.0,
                        "prompt_tokens": 1000,
                        "cached_tokens": 900,
                        "completion_tokens": 210,
                        "reasoning_tokens": 90,
                        "patch_text": "def f(x):\n    return x + 1\n",
                    }
                ]

            out_jsonl = root / "harbor_tw.jsonl"
            sum_json = root / "harbor_tw_summary.json"
            rep_md = root / "harbor_tw_report.md"

            async with _MockOpenAIServer(responder) as srv:
                res = await run_harbor_peer_teamwork(
                    plan=plan_tw,
                    base_url=srv.base_url,
                    model="Qwen4-35B-A3B",
                    mode="anti_sycophancy",
                    suite="terminal_bench_2_full",
                    run_id="htw-test",
                    harbor_runner_fn=fake_harbor_runner,
                    output_jsonl=out_jsonl,
                    summary_json=sum_json,
                    report_md=rep_md,
                )
            self.assertEqual(res["schema_version"], "agx-harbor-teamwork-summary/v1")
            self.assertEqual(res["n_tasks"], 1)
            s = res["summary"]
            self.assertEqual(s["single_agent_1x"]["pct"], 0.0)
            self.assertEqual(s["majvote_3x"]["pct"], 100.0)
            self.assertEqual(s["teamwork_3x"]["pct"], 100.0)
            self.assertEqual(s["anti_sycophancy"]["flip_wrong_to_right"], 1)
            self.assertEqual(s["anti_sycophancy"]["flip_right_to_wrong"], 0)
            self.assertGreater(s["tokens"]["aggregate_output_token_multiplier_vs_1x"], 3.0)
            self.assertGreater(s["tokens"]["prefill_cache_hit_pct"], 80.0)

            # Anti-cheat: verifier reward words never leaked into R2/R3 critique prompts
            for ptxt in seen_prompts:
                self.assertNotIn("reward", ptxt.lower())
                self.assertNotIn("verifier_result", ptxt.lower())

            # summarize_teamwork.py CLI accepts harbor_peer_teamwork_runner JSONL
            rc_sum = summarize_cli_main(
                [
                    "--input",
                    str(out_jsonl),
                    "--benchmark",
                    "Terminal-Bench 2.0",
                ]
            )
            self.assertEqual(rc_sum, 0)

            # --from-existing-dirs CLI test with Harbor result.json + patch.diff fixtures
            peer_dirs: list[Path] = []
            for pidx in range(3):
                pdir = root / f"existing-peer-{pidx}"
                tdir = pdir / "trial-tb-002"
                (tdir / "agent").mkdir(parents=True, exist_ok=True)
                (tdir / "agent" / "patch.diff").write_text(
                    "def solve():\n    return 2\n" if pidx != 0 else "def solve():\n    return 1\n",
                    encoding="utf-8",
                )
                (tdir / "agent" / "trajectory.json").write_text(
                    json.dumps(
                        {
                            "final_message": "done",
                            "steps": [
                                {
                                    "metrics": {
                                        "prompt_tokens": 500,
                                        "cached_tokens": 400,
                                        "completion_tokens": 100,
                                        "reasoning_tokens": 30,
                                    }
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                (tdir / "result.json").write_text(
                    json.dumps(
                        {
                            "task_name": "tb-002",
                            "trial_name": f"trial-{pidx}",
                            "reward": 1.0 if pidx != 0 else 0.0,
                            "duration_sec": 2.5,
                        }
                    ),
                    encoding="utf-8",
                )
                peer_dirs.append(pdir)

            ex_jsonl = root / "existing_majvote.jsonl"
            ex_sum = root / "existing_majvote.json"
            import io
            from contextlib import redirect_stdout

            buf_ex = io.StringIO()
            with redirect_stdout(buf_ex):
                rc_ex = await asyncio.to_thread(
                    harbor_tw_cli_main,
                    [
                        "--suite",
                        "terminal_bench_2_full",
                        "--mode",
                        "majvote",
                        "--base-url",
                        "https://gateway.example.com:18443/v1",
                        "--model",
                        "Qwen4-35B-A3B",
                        "--jobs-dir",
                        str(jobs_dir),
                        "--from-existing-dirs",
                        *[str(p) for p in peer_dirs],
                        "--output-jsonl",
                        str(ex_jsonl),
                        "--summary-json",
                        str(ex_sum),
                    ],
                )
            self.assertEqual(rc_ex, 0)
            ex_payload = json.loads(ex_sum.read_text(encoding="utf-8"))
            self.assertEqual(ex_payload["summary"]["single_agent_1x"]["pct"], 0.0)
            self.assertEqual(ex_payload["summary"]["majvote_3x"]["pct"], 100.0)
            self.assertEqual(ex_payload["summary"]["agreement_patterns"]["2-1"], 1)

    async def test_redteam_regressions_lcb_r3_parser_anonymity_and_mcq(self) -> None:
        from benchmarks.eval_harness.teamwork.__main__ import (
            build_default_evaluator,
            build_lcb_smoke_test_script,
            evaluate_lcb_case,
            load_cases_from_jsonl,
            parse_lcb_public_test_cases,
            row_to_teamwork_case,
        )
        from benchmarks.eval_harness.teamwork.harbor_peer_teamwork_runner import (
            PeerHarborTrial,
            _parse_r3_peer_selection,
            _run_r2_r3_patch_critique,
            build_peer_harbor_plan,
        )

        # 1. R3 parser: strip <think>, match last bold `Candidate X`, never match "C" in "Candidate"
        idx, dec = _parse_r3_peer_selection(
            "<think>DECISION: FLIPPED\nFINAL_CANDIDATE: Y</think>\n"
            "DECISION: FLIPPED\nJUSTIFICATION: edge case\n**FINAL_CANDIDATE**: Candidate X",
            own_idx=0,
            label_to_peer={"X": 1, "Y": 2},
        )
        self.assertEqual((idx, dec), (1, "FLIPPED"))

        # Bogus/missing label must NOT record a phantom FLIPPED count
        idx_bad, dec_bad = _parse_r3_peer_selection(
            "DECISION: FLIPPED\nFINAL_CANDIDATE: Candidate Z",
            own_idx=0,
            label_to_peer={"X": 1, "Y": 2},
        )
        self.assertEqual((idx_bad, dec_bad), (0, "KEPT"))

        # 2. Stateless R3 self-contained prompt + instruction.md + empty-diff anonymity
        captured_r2_r3: list[tuple[int, int, str]] = []

        def r_handler(payload: dict[str, Any], _hdrs: dict[str, str], round_num: int, peer_idx: int) -> dict[str, Any]:
            user_txt = str(payload["messages"][-1]["content"])
            captured_r2_r3.append((round_num, peer_idx, user_txt))
            if round_num == 2:
                return _make_chat_json("Critique: verify boundary case.")
            return _make_chat_json("DECISION: KEPT\nJUSTIFICATION: sound\nFINAL_CANDIDATE: KEEP")

        peers_empty = [
            PeerHarborTrial(
                peer_index=i,
                task_id="tb-empty",
                passed=(i == 2),
                wall_ms=100.0,
                prompt_tokens=100,
                cached_tokens=80,
                completion_tokens=20,
                reasoning_tokens=5,
                patch_text="" if i != 2 else "PATCH_UNIQUE_PEER_TWO",
                trajectory_summary="",
                patch_signature=f"sig-{i}",
                instruction_text="FIX_WIDGET_SPEC_TOKEN: handle empty input cleanly.",
            )
            for i in range(3)
        ]
        async with _MockOpenAIServer(r_handler) as srv:
            async with AsyncOpenAIChatClient(base_url=srv.base_url, model="Qwen4-35B-A3B") as client:
                await _run_r2_r3_patch_critique(
                    task_id="tb-empty",
                    peers=peers_empty,
                    client=client,
                    run_id="rt",
                    seed=7,
                    max_tokens_r2=256,
                    max_tokens_r3=256,
                    peer_lenses=build_peer_harbor_plan(
                        suite="terminal_bench_2_full",
                        base_url="http://127.0.0.1:18096/v1",
                        model="Qwen4-35B-A3B",
                        jobs_dir=Path("unused"),
                        allow_isolated_test_port=True,
                    ) and __import__(
                        "benchmarks.eval_harness.teamwork.prompts", fromlist=["DEFAULT_PEER_LENSES"]
                    ).DEFAULT_PEER_LENSES,
                )

        for rnum, _pidx, txt in captured_r2_r3:
            self.assertIn("FIX_WIDGET_SPEC_TOKEN", txt)
            self.assertNotIn("for peer 0", txt)
            self.assertNotIn("for peer 1", txt)
            self.assertNotIn("for peer 2", txt)
        r3_p0 = next(txt for rnum, pidx, txt in captured_r2_r3 if rnum == 3 and pidx == 0)
        self.assertIn("[KEEP / Your Round 1 Patch]", r3_p0)
        self.assertIn("selectable]", r3_p0)
        self.assertIn("PATCH_UNIQUE_PEER_TWO", r3_p0)
        self.assertIn("Anti-sycophancy rule:", r3_p0)

        # 3. LiveCodeBench structured stdin + functional test parsing & real grading
        stdin_tc_raw = json.dumps(
            [{"input": "2 3\n", "output": "5\n", "testtype": "stdin"}]
        )
        lcb_stdin_row = {
            "question_id": "lcb-stdin-1",
            "question_content": "Read two ints and print their sum.",
            "public_test_cases": stdin_tc_raw,
            "contest_date": "2025-06-15",
            "starter_code": "",
        }
        c_stdin = row_to_teamwork_case(lcb_stdin_row, index=0, default_domain="code")
        self.assertNotIn('"testtype"', c_stdin.public_smoke_test)
        self.assertTrue(
            evaluate_lcb_case(c_stdin, "", "a, b = map(int, input().split())\nprint(a + b)\n")
        )
        self.assertFalse(
            evaluate_lcb_case(c_stdin, "", "a, b = map(int, input().split())\nprint(a - b)\n")
        )

        func_tc = [{"input": "2\n3\n", "output": "5", "testtype": "functional"}]
        func_row = {
            "question_id": "lcb-func-1",
            "question_content": "Add two ints.",
            "starter_code": "class Solution:\n    def add(self, a: int, b: int) -> int:\n        pass",
            "public_test_cases": json.dumps(func_tc),
            "contest_date": "2025-04-01",
        }
        c_func = row_to_teamwork_case(func_row, index=1, default_domain="code")
        self.assertIn("Starter code:", c_func.prompt)
        smoke_func = build_lcb_smoke_test_script(parse_lcb_public_test_cases(json.dumps(func_tc)), starter_code=func_row["starter_code"])
        self.assertIn("_AGX_ENTRY = 'add'", smoke_func)
        self.assertTrue(
            evaluate_lcb_case(c_func, "", "class Solution:\n    def add(self, a, b):\n        return a + b\n")
        )
        self.assertFalse(
            evaluate_lcb_case(c_func, "", "class Solution:\n    def add(self, a, b):\n        return a * b\n")
        )

        # Fresh contest_date cutoff filters out 2025-04-01 and keeps 2025-06-15
        with tempfile.TemporaryDirectory() as td:
            jf = Path(td) / "lcb.jsonl"
            jf.write_text(
                json.dumps(lcb_stdin_row) + "\n" + json.dumps(func_row) + "\n",
                encoding="utf-8",
            )
            fresh = load_cases_from_jsonl(jf, default_domain="code", min_contest_date="2025-05-01")
            self.assertEqual([c.case_id for c in fresh], ["lcb-stdin-1"])

        # 4. problem_idx=0 preserved, "DNA)" doesn't drop MCQ options, case-insensitive MCQ grading
        c_zero = row_to_teamwork_case({"problem_idx": 0, "problem": "1+1?", "answer": "2"}, index=9, default_domain="math")
        self.assertEqual(c_zero.case_id, "0")
        c_dna = row_to_teamwork_case(
            {"id": "mcq-dna", "question": "Which enzyme cuts DNA)?", "options": ["Opt0", "Opt1", "Opt2", "Opt3"], "answer": "D"},
            index=0,
            default_domain="general",
        )
        self.assertIn("D) Opt3", c_dna.prompt)
        ev = build_default_evaluator()
        self.assertTrue(ev(c_dna, "d", ""))
        self.assertFalse(ev(c_dna, "a", ""))

    def test_lcb_stdin_buffer_functional_preamble_and_final_answer_markdown_strip(self) -> None:
        from benchmarks.eval_harness.teamwork.__main__ import (
            _build_lcb_evaluator_script,
            build_lcb_smoke_test_script,
            evaluate_lcb_case,
            row_to_teamwork_case,
        )
        from benchmarks.eval_harness.teamwork.prompts import normalize_answer

        # (a) LCB stdin solution using `sys.stdin.buffer.read()` + `sys.exit(0)` must PASS via real subprocess stdin
        stdin_cases = [
            {"input": "10 25\n", "output": "35\n", "testtype": "stdin"},
            {"input": "100 234\n", "output": "334\n", "testtype": "stdin"},
        ]
        stdin_row = {
            "question_id": "lcb-stdin-buffer-1",
            "question_content": "Read two integers from binary stdin and print their sum.",
            "public_test_cases": json.dumps(stdin_cases),
            "contest_date": "2025-06-20",
            "starter_code": "",
        }
        c_stdin = row_to_teamwork_case(stdin_row, index=0, default_domain="code")
        buf_solution = (
            "import sys\n"
            "data = sys.stdin.buffer.read().split()\n"
            "print(int(data[0]) + int(data[1]))\n"
            "sys.exit(0)\n"
        )
        buf_solution_wrong = (
            "import sys\n"
            "data = sys.stdin.buffer.read().split()\n"
            "print(int(data[0]) - int(data[1]))\n"
        )
        self.assertTrue(evaluate_lcb_case(c_stdin, "", buf_solution))
        self.assertFalse(evaluate_lcb_case(c_stdin, "", buf_solution_wrong))
        # Standalone evaluator script and smoke harness must also avoid io.StringIO(stdin)
        eval_script = _build_lcb_evaluator_script(buf_solution, stdin_cases)
        self.assertNotIn("io.StringIO(_tc['input'])", eval_script)
        self.assertTrue(verify_code_candidate(eval_script, "", timeout_s=6.0).passed)
        # Smoke harness with `def solve()` reading `sys.stdin.buffer.read()` must PASS
        solve_buf_solution = (
            "import sys\n"
            "def solve():\n"
            "    data = sys.stdin.buffer.read().split()\n"
            "    print(int(data[0]) + int(data[1]))\n"
        )
        smoke_stdin = build_lcb_smoke_test_script(stdin_cases)
        self.assertNotIn("StringIO(_tc['input'])", smoke_stdin)
        self.assertTrue(verify_code_candidate(solve_buf_solution, smoke_stdin, timeout_s=6.0).passed)
        self.assertTrue(evaluate_lcb_case(c_stdin, "", solve_buf_solution))

        # (b) LCB functional/LeetCode solution using `List[int]`, `Optional[int]`, `defaultdict` without imports must PASS
        func_cases = [
            {"input": "[2, 7, 11, 15]\n9\n", "output": "[0, 1]", "testtype": "functional"},
            {"input": "[3, 2, 4]\n6\n", "output": "[1, 2]", "testtype": "functional"},
        ]
        func_row = {
            "question_id": "lcb-func-typing-1",
            "question_content": "Return indices of two numbers adding to target.",
            "starter_code": "class Solution:\n    def twoSum(self, nums: List[int], target: int) -> List[int]:\n        pass\n",
            "public_test_cases": json.dumps(func_cases),
            "contest_date": "2025-06-21",
        }
        c_func = row_to_teamwork_case(func_row, index=1, default_domain="code")
        typing_solution = (
            "class Solution:\n"
            "    def twoSum(self, nums: List[int], target: int) -> Optional[List[int]]:\n"
            "        seen: Dict[int, int] = defaultdict(lambda: -1)\n"
            "        for idx, val in enumerate(nums):\n"
            "            if seen[target - val] != -1:\n"
            "                return [seen[target - val], idx]\n"
            "            seen[val] = idx\n"
            "        return None\n"
        )
        typing_solution_wrong = (
            "class Solution:\n"
            "    def twoSum(self, nums: List[int], target: int) -> List[int]:\n"
            "        return [0, 0]\n"
        )
        future_typing_solution = "from __future__ import annotations\n" + typing_solution
        self.assertTrue(evaluate_lcb_case(c_func, "", typing_solution))
        self.assertTrue(evaluate_lcb_case(c_func, "", future_typing_solution))
        self.assertFalse(evaluate_lcb_case(c_func, "", typing_solution_wrong))
        # Public smoke test execution via sandbox.verify_code_candidate must also pass with List[int]
        self.assertTrue(verify_code_candidate(typing_solution, c_func.public_smoke_test, timeout_s=6.0).passed)

        # (c) FINAL_ANSWER markdown emphasis stripping while preserving math expressions
        for raw_reply in (
            "Derivation complete.\nFINAL_ANSWER: 669**",
            "Derivation complete.\nFINAL_ANSWER: **669**",
            "Derivation complete.\n**FINAL_ANSWER**: **669**",
            "Derivation complete.\n**FINAL_ANSWER:** **669**",
            "Derivation complete.\n**FINAL_ANSWER: 669**",
            "Derivation complete.\n## FINAL_ANSWER: **669**",
            "Derivation complete.\n- **FINAL_ANSWER:** `669`",
            "Derivation complete.\nFINAL_ANSWER: _669_",
            "Derivation complete.\nFINAL_ANSWER: ***669***",
        ):
            self.assertEqual(extract_final_answer(raw_reply, domain="math"), "669", msg=raw_reply)
        self.assertEqual(normalize_answer("**669**."), "669")
        self.assertEqual(normalize_answer("**$669$**"), "669")

        # Math expressions must remain intact
        self.assertEqual(extract_final_answer("FINAL_ANSWER: 2**10", domain="math"), "2**10")
        self.assertEqual(extract_final_answer("FINAL_ANSWER: **2**10**", domain="math"), "2**10")
        self.assertEqual(extract_final_answer("FINAL_ANSWER: 2*3 + 1", domain="math"), "2*3 + 1")
        self.assertEqual(extract_final_answer("FINAL_ANSWER: x_1 + y_2", domain="math"), "x_1 + y_2")
        self.assertEqual(extract_final_answer("FINAL_ANSWER: A*", domain="math"), "A*")
        self.assertEqual(extract_final_answer(r"FINAL_ANSWER: **\frac{3}{4}**", domain="math"), r"\frac{3}{4}")


if __name__ == "__main__":
    unittest.main()
