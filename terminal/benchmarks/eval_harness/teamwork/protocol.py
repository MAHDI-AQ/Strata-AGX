"""Three-Peer Equal-Teamwork Test-Time Compute Scaling Protocol.

Runs 3 strictly symmetric equal peer agents (no boss or leader model) against
any OpenAI-compatible `/v1/chat/completions` endpoint:
- Round 1: Blind independent parallel solve across 3 orthogonal cognitive lenses
  sharing a byte-identical root prompt prefix for high KV prefix-cache hit rates.
- Round 2: Anonymous, permuted adversarial cross-critique + bounded Python/SymPy
  sandbox verification for code and math tasks (strictly isolated from hidden targets).
- Round 3: Blind final revision with anti-sycophancy gate + deterministic zero-judge
  consensus / verification-weighted tie-break.

Records full per-case JSONL telemetry (`1x` Peer 1 baseline vs `3x` MajVote vs
`3x` Peer-Teamwork, token/wall multipliers, cache hits, agreement patterns, and
right->wrong / wrong->right flip counts) with resumable checkpointing.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from benchmarks.eval_harness.teamwork.client import AsyncOpenAIChatClient, ChatResponse, TokenUsage
from benchmarks.eval_harness.teamwork.consensus import (
    ConsensusResult,
    select_consensus,
    select_phase1_majority,
)
from benchmarks.eval_harness.teamwork.prompts import (
    DEFAULT_PEER_LENSES,
    PeerLens,
    anonymize_other_peers,
    build_round1_messages,
    build_round2_messages,
    build_round3_messages,
    canonicalize_code,
    extract_critique_verification_blocks,
    extract_final_answer,
    extract_revision_decision,
    normalize_answer,
    summarize_peer_sandbox_feedback,
)
from benchmarks.eval_harness.teamwork.sandbox import (
    CandidateMatrixScore,
    VerificationOutcome,
    extract_primary_python_code,
    math_script_substantiates_answer,
    run_adversarial_test_matrix,
    verify_code_candidate,
    verify_math_script,
)

EvaluatorFn = Callable[["TeamworkCase", str, str], bool]


@dataclass(frozen=True)
class TeamworkCase:
    """One benchmark item evaluated under the 3-peer equal-teamwork protocol.

    Anti-cheat invariant: `target` is NEVER serialized into peer prompts or
    sandbox verification runs. It is inspected ONLY by an optional post-hoc
    `evaluator` callback after consensus selection completes.
    """

    case_id: str
    prompt: str
    domain: str = "general"  # "code" | "math" | "general"
    target: str = ""
    public_smoke_test: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (self.case_id or "").strip():
            raise ValueError("TeamworkCase.case_id must be non-empty")
        if self.domain not in ("code", "math", "general"):
            raise ValueError(f"Unsupported domain: {self.domain!r} (expected 'code', 'math', or 'general')")


@dataclass(frozen=True)
class TeamworkConfig:
    """Execution configuration for the 3-peer equal-teamwork benchmark runner."""

    model: str
    base_url: str
    api_key: str = ""
    ca_cert_path: str | Path | None = None
    mode: str = "anti_sycophancy"  # "anti_sycophancy" | "majvote" | "single"
    n_peers: int = 3
    max_concurrent_cases: int = 5
    early_exit_unanimous: bool = False
    enable_sandbox_verification: bool = True
    sandbox_timeout_s: float = 6.0
    request_timeout_s: float = 180.0
    max_tokens_r1: int = 4096
    max_tokens_r2: int = 1024
    max_tokens_r3: int = 4096
    seed: int = 42
    run_id: str = field(default_factory=lambda: f"tw-{uuid.uuid4().hex[:10]}")
    allow_isolated_test_port: bool = False
    peer_lenses: tuple[PeerLens, PeerLens, PeerLens] = DEFAULT_PEER_LENSES

    def __post_init__(self) -> None:
        if self.mode not in ("anti_sycophancy", "majvote", "single"):
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if self.n_peers != 3:
            raise ValueError(f"Three-peer equal-teamwork protocol requires n_peers=3, got {self.n_peers}")
        if len(self.peer_lenses) != 3:
            raise ValueError("peer_lenses must contain exactly 3 PeerLens definitions")
        if self.max_concurrent_cases < 1:
            raise ValueError("max_concurrent_cases must be >= 1")
        if self.sandbox_timeout_s <= 0.0 or self.sandbox_timeout_s > 120.0:
            raise ValueError("sandbox_timeout_s must be in (0, 120]")


@dataclass(frozen=True)
class TeamworkCaseRecord:
    """Complete per-case JSONL telemetry record for 1x vs 3x test-time scaling."""

    case_id: str
    domain: str
    mode: str
    model: str
    run_id: str
    single_agent_peer1_correct: bool | None
    majvote_3peer_correct: bool | None
    teamwork_3peer_correct: bool | None
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    prefill_cache_hit_rate: float
    prompt_tokens_1x: int
    cached_tokens_1x: int
    completion_tokens_1x: int
    reasoning_tokens_1x: int
    token_multiplier_vs_1x: float
    total_token_multiplier_vs_1x: float
    wall_ms_1x: float
    wall_ms_3x: float
    wall_multiplier_vs_1x: float
    agreement_pattern: str
    phase1_agreement_pattern: str
    selection_method: str
    selected_peer_index: int
    selected_answer: str
    selected_code: str
    early_exited: bool
    phase1_answers: list[str]
    phase3_answers: list[str]
    phase3_decisions: list[str]
    flip_right_to_wrong: int
    flip_wrong_to_right: int
    consensus_rescued_peer1: bool | None
    consensus_regressed_peer1: bool | None
    sandbox_verifications_run: int
    sandbox_timeouts: int
    peer_lenses: list[str]
    timestamp_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "domain": self.domain,
            "mode": self.mode,
            "model": self.model,
            "run_id": self.run_id,
            "single_agent_peer1_correct": self.single_agent_peer1_correct,
            "majvote_3peer_correct": self.majvote_3peer_correct,
            "teamwork_3peer_correct": self.teamwork_3peer_correct,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "prefill_cache_hit_rate": round(self.prefill_cache_hit_rate, 6),
            "prompt_tokens_1x": self.prompt_tokens_1x,
            "cached_tokens_1x": self.cached_tokens_1x,
            "completion_tokens_1x": self.completion_tokens_1x,
            "reasoning_tokens_1x": self.reasoning_tokens_1x,
            "token_multiplier_vs_1x": round(self.token_multiplier_vs_1x, 4),
            "total_token_multiplier_vs_1x": round(self.total_token_multiplier_vs_1x, 4),
            "wall_ms_1x": round(self.wall_ms_1x, 3),
            "wall_ms_3x": round(self.wall_ms_3x, 3),
            "wall_multiplier_vs_1x": round(self.wall_multiplier_vs_1x, 4),
            "agreement_pattern": self.agreement_pattern,
            "phase1_agreement_pattern": self.phase1_agreement_pattern,
            "selection_method": self.selection_method,
            "selected_peer_index": self.selected_peer_index,
            "selected_answer": self.selected_answer,
            "selected_code": self.selected_code,
            "early_exited": self.early_exited,
            "phase1_answers": list(self.phase1_answers),
            "phase3_answers": list(self.phase3_answers),
            "phase3_decisions": list(self.phase3_decisions),
            "flip_right_to_wrong": self.flip_right_to_wrong,
            "flip_wrong_to_right": self.flip_wrong_to_right,
            "consensus_rescued_peer1": self.consensus_rescued_peer1,
            "consensus_regressed_peer1": self.consensus_regressed_peer1,
            "sandbox_verifications_run": self.sandbox_verifications_run,
            "sandbox_timeouts": self.sandbox_timeouts,
            "peer_lenses": list(self.peer_lenses),
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TeamworkCaseRecord:
        return cls(
            case_id=str(data["case_id"]),
            domain=str(data.get("domain", "general")),
            mode=str(data.get("mode", "anti_sycophancy")),
            model=str(data.get("model", "")),
            run_id=str(data.get("run_id", "")),
            single_agent_peer1_correct=data.get("single_agent_peer1_correct"),
            majvote_3peer_correct=data.get("majvote_3peer_correct"),
            teamwork_3peer_correct=data.get("teamwork_3peer_correct"),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            cached_tokens=int(data.get("cached_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            reasoning_tokens=int(data.get("reasoning_tokens", 0)),
            prefill_cache_hit_rate=float(data.get("prefill_cache_hit_rate", 0.0)),
            prompt_tokens_1x=int(data.get("prompt_tokens_1x", 0)),
            cached_tokens_1x=int(data.get("cached_tokens_1x", 0)),
            completion_tokens_1x=int(data.get("completion_tokens_1x", 0)),
            reasoning_tokens_1x=int(data.get("reasoning_tokens_1x", 0)),
            token_multiplier_vs_1x=float(data.get("token_multiplier_vs_1x", 1.0)),
            total_token_multiplier_vs_1x=float(data.get("total_token_multiplier_vs_1x", 1.0)),
            wall_ms_1x=float(data.get("wall_ms_1x", 0.0)),
            wall_ms_3x=float(data.get("wall_ms_3x", 0.0)),
            wall_multiplier_vs_1x=float(data.get("wall_multiplier_vs_1x", 1.0)),
            agreement_pattern=str(data.get("agreement_pattern", "1-1-1")),
            phase1_agreement_pattern=str(data.get("phase1_agreement_pattern", "1-1-1")),
            selection_method=str(data.get("selection_method", "")),
            selected_peer_index=int(data.get("selected_peer_index", 0)),
            selected_answer=str(data.get("selected_answer", "")),
            selected_code=str(data.get("selected_code", "")),
            early_exited=bool(data.get("early_exited", False)),
            phase1_answers=[str(x) for x in data.get("phase1_answers", [])],
            phase3_answers=[str(x) for x in data.get("phase3_answers", [])],
            phase3_decisions=[str(x) for x in data.get("phase3_decisions", [])],
            flip_right_to_wrong=int(data.get("flip_right_to_wrong", 0)),
            flip_wrong_to_right=int(data.get("flip_wrong_to_right", 0)),
            consensus_rescued_peer1=data.get("consensus_rescued_peer1"),
            consensus_regressed_peer1=data.get("consensus_regressed_peer1"),
            sandbox_verifications_run=int(data.get("sandbox_verifications_run", 0)),
            sandbox_timeouts=int(data.get("sandbox_timeouts", 0)),
            peer_lenses=[str(x) for x in data.get("peer_lenses", [])],
            timestamp_utc=str(data.get("timestamp_utc", "")),
        )


def default_exact_evaluator(case: TeamworkCase, answer: str, code: str = "") -> bool:
    """Default post-hoc normalized exact-match evaluator when `case.target` is supplied."""
    if not (case.target or "").strip():
        return False
    candidate = answer if answer.strip() else code
    return normalize_answer(candidate) == normalize_answer(case.target)


def _peer_session_id(config: TeamworkConfig, case_id: str, peer_idx: int) -> str:
    return f"{config.run_id}/{case_id}/peer-{peer_idx}"


async def solve_case_teamwork(
    case: TeamworkCase,
    client: AsyncOpenAIChatClient,
    config: TeamworkConfig,
    *,
    evaluator: EvaluatorFn | None = None,
) -> TeamworkCaseRecord:
    """Execute the 3-peer equal-teamwork protocol on a single benchmark case."""
    t_case_start = time.perf_counter()
    total_usage = TokenUsage()
    sandbox_verifications_run = 0
    sandbox_timeouts = 0

    # --- Round 1: Blind independent parallel solve ---
    if config.mode == "single":
        lens0 = config.peer_lenses[0]
        r1_msgs_0 = build_round1_messages(
            case.prompt,
            lens0,
            public_smoke_test=case.public_smoke_test,
        )
        r1_resp_0 = await client.chat_completion(
            r1_msgs_0,
            temperature=lens0.temperature,
            max_tokens=config.max_tokens_r1,
            seed=config.seed + lens0.seed_offset,
            session_id=_peer_session_id(config, case.case_id, 0),
        )
        r1_responses: list[ChatResponse] = [r1_resp_0, r1_resp_0, r1_resp_0]
        total_usage = r1_resp_0.usage
    else:
        r1_coros = []
        for lens in config.peer_lenses:
            msgs = build_round1_messages(
                case.prompt,
                lens,
                public_smoke_test=case.public_smoke_test,
            )
            r1_coros.append(
                client.chat_completion(
                    msgs,
                    temperature=lens.temperature,
                    max_tokens=config.max_tokens_r1,
                    seed=config.seed + lens.seed_offset,
                    session_id=_peer_session_id(config, case.case_id, lens.index),
                )
            )
        r1_responses = list(await asyncio.gather(*r1_coros))
        for resp in r1_responses:
            total_usage = total_usage + resp.usage

    usage_1x = r1_responses[0].usage
    wall_ms_1x = max(0.001, r1_responses[0].wall_ms)

    r1_texts = [resp.content for resp in r1_responses]
    r1_answers = [extract_final_answer(txt, domain=case.domain) for txt in r1_texts]
    r1_codes = [
        extract_primary_python_code(txt) if case.domain == "code" else ""
        for txt in r1_texts
    ]

    # Check optional unanimous fast-path early exit (never touches hidden target).
    early_exited = False
    if config.mode == "anti_sycophancy" and config.early_exit_unanimous:
        if case.domain == "code":
            norm_r1 = [canonicalize_code(c) for c in r1_codes]
            all_same = len(set(norm_r1)) == 1 and bool(norm_r1[0])
        else:
            norm_r1 = [normalize_answer(a or c) for a, c in zip(r1_answers, r1_codes)]
            all_same = len(set(norm_r1)) == 1 and bool(norm_r1[0])
        if all_same:
            if case.domain == "code" and config.enable_sandbox_verification and r1_codes[0]:
                smoke_res = await asyncio.to_thread(
                    verify_code_candidate,
                    r1_codes[0],
                    case.public_smoke_test,
                    timeout_s=config.sandbox_timeout_s,
                    kind="public_smoke",
                )
                sandbox_verifications_run += 1
                if smoke_res.timed_out:
                    sandbox_timeouts += 1
                early_exited = smoke_res.passed
            else:
                early_exited = True

    r3_answers = list(r1_answers)
    r3_codes = list(r1_codes)
    r3_decisions = ["KEPT", "KEPT", "KEPT"]
    r3_code_matrix: list[CandidateMatrixScore] | None = None
    r3_math_verifications: dict[int, VerificationOutcome] = {}

    if config.mode == "anti_sycophancy" and not early_exited:
        # --- Round 2: Anonymous adversarial cross-critique (parallel) ---
        r2_coros = []
        r2_maps: list[list[tuple[str, int, str]]] = []
        for lens in config.peer_lenses:
            anon_others = anonymize_other_peers(
                case.case_id,
                lens.index,
                r1_texts,
                seed=config.seed,
            )
            r2_maps.append(anon_others)
            r2_msgs = build_round2_messages(
                case.prompt,
                domain=case.domain,
                anonymized_candidates=anon_others,
                public_smoke_test=case.public_smoke_test,
            )
            r2_coros.append(
                client.chat_completion(
                    r2_msgs,
                    temperature=lens.temperature,
                    max_tokens=config.max_tokens_r2,
                    seed=config.seed + 100 + lens.seed_offset,
                    session_id=_peer_session_id(config, case.case_id, lens.index),
                )
            )
        r2_responses = list(await asyncio.gather(*r2_coros))
        for resp in r2_responses:
            total_usage = total_usage + resp.usage

        r2_texts = [resp.content for resp in r2_responses]

        # --- Optional bounded sandbox verification after Round 2 ---
        peer_tests_by_author: dict[int, list[str]] = {}
        r1_code_matrix_dicts: list[dict[str, object]] = []
        r2_math_feedback: list[tuple[str, str]] = []

        if config.enable_sandbox_verification and case.domain == "code":
            for peer_idx, critique_text in enumerate(r2_texts):
                peer_tests_by_author[peer_idx] = extract_critique_verification_blocks(critique_text)
            r1_matrix = await asyncio.to_thread(
                run_adversarial_test_matrix,
                r1_codes,
                peer_tests_by_author,
                public_smoke_test=case.public_smoke_test,
                timeout_s=config.sandbox_timeout_s,
            )
            for row in r1_matrix:
                sandbox_verifications_run += row.executions_run
                sandbox_timeouts += row.executions_timed_out
            r1_code_matrix_dicts = [row.to_dict() for row in r1_matrix]

        elif config.enable_sandbox_verification and case.domain == "math":
            for peer_idx, critique_text in enumerate(r2_texts):
                blocks = extract_critique_verification_blocks(critique_text)
                if blocks:
                    outcome = await asyncio.to_thread(
                        verify_math_script,
                        blocks[0],
                        timeout_s=config.sandbox_timeout_s,
                    )
                    sandbox_verifications_run += 1
                    if outcome.timed_out:
                        sandbox_timeouts += 1
                    r2_math_feedback.append(
                        (f"Peer Verification Script {peer_idx + 1}", outcome.to_compact_feedback())
                    )

        # --- Round 3: Blind final revision (parallel) ---
        r3_coros = []
        for lens in config.peer_lenses:
            # Each peer receives ONLY the 2 anonymous critiques produced by the OTHER 2 peers,
            # along with the anonymized label that reviewer assigned to THIS peer's Round 1 draft.
            critiques_from_others: list[str] = []
            critique_label_notes: list[str] = []
            for other_idx in range(3):
                if other_idx == lens.index:
                    continue
                critiques_from_others.append(r2_texts[other_idx])
                my_label = next(
                    (lbl for lbl, src_idx, _draft in r2_maps[other_idx] if src_idx == lens.index),
                    "",
                )
                critique_label_notes.append(my_label)
            sbx_feedback = summarize_peer_sandbox_feedback(
                lens.index,
                matrix_scores=r1_code_matrix_dicts if r1_code_matrix_dicts else None,
                math_outcomes=r2_math_feedback if r2_math_feedback else None,
            )
            r3_msgs = build_round3_messages(
                case.prompt,
                domain=case.domain,
                own_round1_draft=r1_texts[lens.index],
                peer_critiques=critiques_from_others,
                peer_critique_labels=critique_label_notes,
                sandbox_feedback=sbx_feedback,
                public_smoke_test=case.public_smoke_test,
            )
            r3_coros.append(
                client.chat_completion(
                    r3_msgs,
                    temperature=lens.temperature,
                    max_tokens=config.max_tokens_r3,
                    seed=config.seed + 200 + lens.seed_offset,
                    session_id=_peer_session_id(config, case.case_id, lens.index),
                )
            )
        r3_responses = list(await asyncio.gather(*r3_coros))
        for resp in r3_responses:
            total_usage = total_usage + resp.usage

        r3_texts = [resp.content for resp in r3_responses]
        r3_answers = [extract_final_answer(txt, domain=case.domain) for txt in r3_texts]
        r3_decisions = [extract_revision_decision(txt)[0] for txt in r3_texts]
        r3_codes = []
        for idx, txt in enumerate(r3_texts):
            if case.domain == "code":
                revised_code = extract_primary_python_code(txt)
                r3_codes.append(revised_code if revised_code else r1_codes[idx])
            else:
                r3_codes.append("")

        # --- Post-Round 3 bounded verification for deterministic consensus ---
        if config.enable_sandbox_verification and case.domain == "code":
            r3_code_matrix = await asyncio.to_thread(
                run_adversarial_test_matrix,
                r3_codes,
                peer_tests_by_author,
                public_smoke_test=case.public_smoke_test,
                timeout_s=config.sandbox_timeout_s,
            )
            for row in r3_code_matrix:
                sandbox_verifications_run += row.executions_run
                sandbox_timeouts += row.executions_timed_out
        elif config.enable_sandbox_verification and case.domain == "math":
            for idx, txt in enumerate(r3_texts):
                blocks = extract_critique_verification_blocks(txt)
                if blocks:
                    outcome = await asyncio.to_thread(
                        verify_math_script,
                        blocks[-1],
                        timeout_s=config.sandbox_timeout_s,
                    )
                    sandbox_verifications_run += 1
                    if outcome.timed_out:
                        sandbox_timeouts += 1
                    # Require substantive check matching the peer's own FINAL_ANSWER;
                    # still never allowed to override a 2-1 peer majority (self-authored).
                    substantiated = math_script_substantiates_answer(
                        blocks[-1],
                        outcome,
                        r3_answers[idx],
                    )
                    if outcome.passed and not substantiated:
                        outcome = VerificationOutcome(
                            passed=False,
                            exit_code=outcome.exit_code,
                            timed_out=False,
                            duration_ms=outcome.duration_ms,
                            stdout=outcome.stdout,
                            stderr=outcome.stderr,
                            kind=outcome.kind,
                            error_summary="Self-authored math script did not verify FINAL_ANSWER",
                        )
                    r3_math_verifications[idx] = outcome

    # --- Deterministic consensus selection ---
    if config.mode == "single":
        single_ans = r1_answers[0] if r1_answers[0].strip() else r1_codes[0]
        consensus = ConsensusResult(
            selected_answer=single_ans,
            selected_code=r1_codes[0],
            selected_peer_index=0,
            agreement_pattern="single",
            selection_method="single_agent_1x",
            vote_counts={canonicalize_code(single_ans) if case.domain == "code" else normalize_answer(single_ans): 1},
            phase1_majority_answer=single_ans,
            phase1_agreement_pattern="single",
        )
        p1_winner_idx = 0
    else:
        _p1_ans, _p1_pat, p1_winner_idx = select_phase1_majority(
            r1_answers,
            round1_codes=r1_codes,
            domain=case.domain,
        )
        consensus = select_consensus(
            domain=case.domain,
            round1_answers=r1_answers,
            round3_answers=r3_answers,
            round1_codes=r1_codes,
            round3_codes=r3_codes,
            code_matrix_scores=r3_code_matrix,
            math_verifications=r3_math_verifications if r3_math_verifications else None,
            allow_math_majority_override=False,
            early_exited=early_exited,
        )

    wall_ms_3x = max(wall_ms_1x, (time.perf_counter() - t_case_start) * 1000.0)
    if config.mode == "single":
        wall_ms_3x = wall_ms_1x

    comp_1x = max(1, usage_1x.completion_tokens)
    tot_1x = max(1, usage_1x.total_tokens)
    token_mult = total_usage.completion_tokens / comp_1x if usage_1x.completion_tokens > 0 else 1.0
    total_token_mult = total_usage.total_tokens / tot_1x if usage_1x.total_tokens > 0 else 1.0
    wall_mult = wall_ms_3x / wall_ms_1x

    # --- Strictly post-hoc grading (never visible to peers or sandbox!) ---
    eff_evaluator = evaluator
    if eff_evaluator is None and (case.target or "").strip():
        eff_evaluator = default_exact_evaluator

    peer1_correct: bool | None = None
    majvote_correct: bool | None = None
    teamwork_correct: bool | None = None
    flip_r2w = 0
    flip_w2r = 0
    rescued_peer1: bool | None = None
    regressed_peer1: bool | None = None

    if eff_evaluator is not None:
        r1_evals = [bool(eff_evaluator(case, r1_answers[i], r1_codes[i])) for i in range(3)]
        r3_evals = [bool(eff_evaluator(case, r3_answers[i], r3_codes[i])) for i in range(3)]

        peer1_correct = r1_evals[0]
        if config.mode == "single":
            majvote_correct = None
        else:
            p1_maj_code = r1_codes[p1_winner_idx] if case.domain == "code" else ""
            majvote_correct = bool(eff_evaluator(case, consensus.phase1_majority_answer, p1_maj_code))
        teamwork_correct = bool(eff_evaluator(case, consensus.selected_answer, consensus.selected_code))

        if config.mode != "single":
            for i in range(3):
                if r1_evals[i] and not r3_evals[i]:
                    flip_r2w += 1
                elif (not r1_evals[i]) and r3_evals[i]:
                    flip_w2r += 1

        rescued_peer1 = (not peer1_correct) and teamwork_correct
        regressed_peer1 = peer1_correct and (not teamwork_correct)

    return TeamworkCaseRecord(
        case_id=case.case_id,
        domain=case.domain,
        mode=config.mode,
        model=config.model,
        run_id=config.run_id,
        single_agent_peer1_correct=peer1_correct,
        majvote_3peer_correct=majvote_correct,
        teamwork_3peer_correct=teamwork_correct,
        prompt_tokens=total_usage.prompt_tokens,
        cached_tokens=total_usage.cached_tokens,
        completion_tokens=total_usage.completion_tokens,
        reasoning_tokens=total_usage.reasoning_tokens,
        prefill_cache_hit_rate=total_usage.cache_hit_ratio,
        prompt_tokens_1x=usage_1x.prompt_tokens,
        cached_tokens_1x=usage_1x.cached_tokens,
        completion_tokens_1x=usage_1x.completion_tokens,
        reasoning_tokens_1x=usage_1x.reasoning_tokens,
        token_multiplier_vs_1x=token_mult,
        total_token_multiplier_vs_1x=total_token_mult,
        wall_ms_1x=wall_ms_1x,
        wall_ms_3x=wall_ms_3x,
        wall_multiplier_vs_1x=wall_mult,
        agreement_pattern=consensus.agreement_pattern,
        phase1_agreement_pattern=consensus.phase1_agreement_pattern,
        selection_method=consensus.selection_method,
        selected_peer_index=consensus.selected_peer_index,
        selected_answer=consensus.selected_answer,
        selected_code=consensus.selected_code,
        early_exited=early_exited,
        phase1_answers=r1_answers,
        phase3_answers=r3_answers,
        phase3_decisions=r3_decisions,
        flip_right_to_wrong=flip_r2w,
        flip_wrong_to_right=flip_w2r,
        consensus_rescued_peer1=rescued_peer1,
        consensus_regressed_peer1=regressed_peer1,
        sandbox_verifications_run=sandbox_verifications_run,
        sandbox_timeouts=sandbox_timeouts,
        peer_lenses=[lens.name for lens in config.peer_lenses],
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )


def _record_resume_key(rec: TeamworkCaseRecord) -> tuple[str, str, str]:
    return (rec.case_id, rec.model, rec.mode)


def load_completed_records_by_key(
    jsonl_path: str | Path,
) -> tuple[dict[tuple[str, str, str], TeamworkCaseRecord], bool]:
    """Load completed case records keyed by `(case_id, model, mode)`.

    Returns `(records_by_key, had_corrupt_or_truncated_line)`. Tolerates a truncated
    trailing line after an interrupted process so resumable runs never lose work.
    """
    path = Path(jsonl_path)
    completed: dict[tuple[str, str, str], TeamworkCaseRecord] = {}
    had_corrupt = False
    if not path.is_file():
        return completed, False
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
            if isinstance(payload, Mapping) and payload.get("case_id"):
                rec = TeamworkCaseRecord.from_dict(payload)
                completed[_record_resume_key(rec)] = rec
            else:
                had_corrupt = True
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            had_corrupt = True
            continue
    return completed, had_corrupt


def load_completed_records(jsonl_path: str | Path) -> dict[str, TeamworkCaseRecord]:
    """Load valid completed case records from a checkpoint JSONL file keyed by `case_id`."""
    by_key, _ = load_completed_records_by_key(jsonl_path)
    completed: dict[str, TeamworkCaseRecord] = {}
    for (_cid, _model, _mode), rec in by_key.items():
        completed[rec.case_id] = rec
    return completed


def _rewrite_clean_checkpoint(
    path: Path,
    records: Mapping[Any, TeamworkCaseRecord],
) -> None:
    """Atomically rewrite a checkpoint file via unique temp filename + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            for rec in records.values():
                fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _append_record_line_sync(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


async def run_benchmark_teamwork(
    cases: Sequence[TeamworkCase],
    config: TeamworkConfig,
    *,
    output_jsonl: str | Path | None = None,
    evaluator: EvaluatorFn | None = None,
    client: AsyncOpenAIChatClient | None = None,
) -> list[TeamworkCaseRecord]:
    """Run 3-peer teamwork across a batch of cases with concurrency bounds and JSONL resume.

    Resume matching keys strictly on `(case_id, model, mode)` so incompatible runs
    never mix or falsely skip unfinished cases.
    """
    completed_by_key: dict[tuple[str, str, str], TeamworkCaseRecord] = {}
    out_path: Path | None = Path(output_jsonl) if output_jsonl is not None else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.is_file():
            completed_by_key, had_corrupt = await asyncio.to_thread(load_completed_records_by_key, out_path)
            if had_corrupt:
                await asyncio.to_thread(_rewrite_clean_checkpoint, out_path, completed_by_key)

    pending_cases = [
        c for c in cases if (c.case_id, config.model, config.mode) not in completed_by_key
    ]
    owns_client = client is None
    active_client = client or AsyncOpenAIChatClient(
        base_url=config.base_url,
        model=config.model,
        api_key=config.api_key,
        ca_cert_path=config.ca_cert_path,
        timeout_s=config.request_timeout_s,
        allow_isolated_test_port=config.allow_isolated_test_port,
    )

    sem = asyncio.Semaphore(config.max_concurrent_cases)
    write_lock = asyncio.Lock()

    async def _run_one(case: TeamworkCase) -> TeamworkCaseRecord:
        async with sem:
            rec = await solve_case_teamwork(case, active_client, config, evaluator=evaluator)
            if out_path is not None:
                line = json.dumps(rec.to_dict(), ensure_ascii=False) + "\n"
                async with write_lock:
                    await asyncio.to_thread(_append_record_line_sync, out_path, line)
            completed_by_key[_record_resume_key(rec)] = rec
            return rec

    errors: list[BaseException] = []
    try:
        if pending_cases:
            results = await asyncio.gather(
                *(_run_one(c) for c in pending_cases),
                return_exceptions=True,
            )
            for res in results:
                if isinstance(res, BaseException):
                    errors.append(res)
    finally:
        if owns_client:
            await active_client.close()

    if errors:
        raise errors[0]

    return [
        completed_by_key[(c.case_id, config.model, config.mode)]
        for c in cases
        if (c.case_id, config.model, config.mode) in completed_by_key
    ]


# ---------------------------------------------------------------------------
# Optional Inspect AI Solver Adapter (host-import safe when inspect_ai absent)
# ---------------------------------------------------------------------------
try:
    from inspect_ai.solver import Solver, TaskState, Generate, solver as inspect_solver

    INSPECT_AI_AVAILABLE = True
except ImportError:  # pragma: no cover - host fallback when inspect_ai is absent
    INSPECT_AI_AVAILABLE = False
    Solver = Any  # type: ignore[misc, assignment]
    TaskState = Any  # type: ignore[misc, assignment]
    Generate = Any  # type: ignore[misc, assignment]

    def inspect_solver(fn: Callable[..., Any]) -> Callable[..., Any]:  # type: ignore[misc]
        fn._is_inspect_solver = True  # type: ignore[attr-defined]
        return fn


def peer_teamwork_solver(
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    ca_cert_path: str | Path | None = None,
    domain: str = "general",
    mode: str = "anti_sycophancy",
    early_exit_unanimous: bool = False,
    enable_sandbox_verification: bool = True,
    sandbox_timeout_s: float = 6.0,
    max_tokens_r1: int = 4096,
    max_tokens_r2: int = 1024,
    max_tokens_r3: int = 4096,
    seed: int = 42,
    allow_isolated_test_port: bool = False,
) -> Solver:
    """Create a drop-in Inspect AI compatible 3-peer equal-teamwork solver."""
    cfg = TeamworkConfig(
        model=model,
        base_url=base_url,
        api_key=api_key,
        ca_cert_path=ca_cert_path,
        mode=mode,
        early_exit_unanimous=early_exit_unanimous,
        enable_sandbox_verification=enable_sandbox_verification,
        sandbox_timeout_s=sandbox_timeout_s,
        max_tokens_r1=max_tokens_r1,
        max_tokens_r2=max_tokens_r2,
        max_tokens_r3=max_tokens_r3,
        seed=seed,
        allow_isolated_test_port=allow_isolated_test_port,
    )

    @inspect_solver
    def _factory() -> Any:
        async def _solve(state: TaskState, _generate: Generate) -> TaskState:
            prompt_text = str(getattr(state, "input_text", "") or getattr(state, "input", ""))
            sample_id = str(getattr(state, "sample_id", "") or uuid.uuid4().hex[:8])
            meta = getattr(state, "metadata", None)
            smoke = str(meta.get("public_smoke_test", "")) if isinstance(meta, Mapping) else ""
            case_domain = str(meta.get("teamwork_domain", domain)) if isinstance(meta, Mapping) else domain

            case = TeamworkCase(
                case_id=sample_id,
                prompt=prompt_text,
                domain=case_domain if case_domain in ("code", "math", "general") else domain,
                public_smoke_test=smoke,
            )
            async with AsyncOpenAIChatClient(
                base_url=cfg.base_url,
                model=cfg.model,
                api_key=cfg.api_key,
                ca_cert_path=cfg.ca_cert_path,
                timeout_s=cfg.request_timeout_s,
                allow_isolated_test_port=cfg.allow_isolated_test_port,
            ) as client:
                rec = await solve_case_teamwork(case, client, cfg)

            final_text = rec.selected_code if (case.domain == "code" and rec.selected_code) else rec.selected_answer
            output_obj = getattr(state, "output", None)
            if output_obj is not None and hasattr(output_obj, "completion"):
                output_obj.completion = final_text
            if isinstance(meta, dict):
                meta["teamwork_telemetry"] = rec.to_dict()
            return state

        return _solve

    return _factory()
