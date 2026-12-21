"""Three-Peer Equal-Teamwork Test-Time Compute Scaling Subpackage.

Provides an isolated, zero-boss, 3-equal-peer evaluation protocol designed to
leverage high-concurrency OpenAI-compatible inference pools with shared prompt
prefix caching, anonymous adversarial cross-critique, bounded sandbox
verification, deterministic zero-judge consensus, and full 1x-vs-3x cost and
accuracy telemetry.
"""
from benchmarks.eval_harness.teamwork.client import (
    AsyncOpenAIChatClient,
    ChatResponse,
    NonRetryableHTTPError,
    TokenUsage,
)
from benchmarks.eval_harness.teamwork.consensus import (
    ConsensusResult,
    classify_agreement_pattern,
    select_consensus,
    select_phase1_majority,
)
from benchmarks.eval_harness.teamwork.prompts import (
    DEFAULT_PEER_LENSES,
    SHARED_SYSTEM_PROMPT,
    PeerLens,
    anonymize_other_peers,
    build_round1_messages,
    build_round2_messages,
    build_round3_messages,
    build_shared_problem_prefix,
    canonicalize_code,
    extract_final_answer,
    normalize_answer,
)
from benchmarks.eval_harness.teamwork.protocol import (
    INSPECT_AI_AVAILABLE,
    TeamworkCase,
    TeamworkCaseRecord,
    TeamworkConfig,
    default_exact_evaluator,
    load_completed_records,
    load_completed_records_by_key,
    peer_teamwork_solver,
    run_benchmark_teamwork,
    solve_case_teamwork,
)
from benchmarks.eval_harness.teamwork.sandbox import (
    CandidateMatrixScore,
    VerificationOutcome,
    run_adversarial_test_matrix,
    verify_code_candidate,
    verify_math_script,
)
from benchmarks.eval_harness.teamwork.summarize_teamwork import (
    render_markdown_report,
    summarize_jsonl_file,
    summarize_records,
)

__all__ = [
    "AsyncOpenAIChatClient",
    "CandidateMatrixScore",
    "ChatResponse",
    "ConsensusResult",
    "DEFAULT_PEER_LENSES",
    "INSPECT_AI_AVAILABLE",
    "NonRetryableHTTPError",
    "PeerLens",
    "SHARED_SYSTEM_PROMPT",
    "TeamworkCase",
    "TeamworkCaseRecord",
    "TeamworkConfig",
    "TokenUsage",
    "VerificationOutcome",
    "anonymize_other_peers",
    "build_round1_messages",
    "build_round2_messages",
    "build_round3_messages",
    "build_shared_problem_prefix",
    "canonicalize_code",
    "classify_agreement_pattern",
    "default_exact_evaluator",
    "extract_final_answer",
    "load_completed_records",
    "load_completed_records_by_key",
    "normalize_answer",
    "peer_teamwork_solver",
    "render_markdown_report",
    "run_adversarial_test_matrix",
    "run_benchmark_teamwork",
    "select_consensus",
    "select_phase1_majority",
    "solve_case_teamwork",
    "summarize_jsonl_file",
    "summarize_records",
    "verify_code_candidate",
    "verify_math_script",
]
