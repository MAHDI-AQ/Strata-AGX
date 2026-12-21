#!/usr/bin/env python3
"""Native unit & mock-server tests for the 3-peer equal-teamwork scaling harness.

Runs cleanly on native Windows and Linux via both `pytest` and `unittest`
without requiring external servers, containers, or WSL.
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable

from aiohttp import web

_TERMINAL_ROOT = Path(__file__).resolve().parents[3]
if str(_TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_ROOT))

from benchmarks.eval_harness.teamwork import (
    AsyncOpenAIChatClient,
    SHARED_SYSTEM_PROMPT,
    TeamworkCase,
    TeamworkCaseRecord,
    TeamworkConfig,
    build_shared_problem_prefix,
    load_completed_records,
    peer_teamwork_solver,
    render_markdown_report,
    run_benchmark_teamwork,
    solve_case_teamwork,
    summarize_jsonl_file,
    summarize_records,
    verify_code_candidate,
    verify_math_script,
)
from benchmarks.eval_harness.teamwork.summarize_teamwork import main as summarize_cli_main


def _detect_round_from_messages(messages: list[dict[str, Any]]) -> int:
    user_text = str(messages[-1].get("content", ""))
    if "[Round 3: Blind Final Revision]" in user_text:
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


if __name__ == "__main__":
    unittest.main()
