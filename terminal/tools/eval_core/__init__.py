"""Core evaluation, streaming telemetry, statistical inference, sandboxing, and receipt validation for Strata-AGX."""
from __future__ import annotations

from .http_sse_client import (
    SSECompletionResult,
    StreamStallTimeoutError,
    post_json,
    stream_chat_sse,
)
from .receipt_schema import (
    RECEIPT_SCHEMA_VERSION,
    ReceiptValidationError,
    build_eval_receipt,
    validate_eval_receipt,
    write_eval_receipt,
)
from .sandbox_exec import (
    SandboxResult,
    compile_and_run_cpp,
    run_python_snippet,
    run_sandboxed_command,
)
from .stats_bootstrap import (
    aba_verdict,
    benjamini_hochberg,
    chi2_gof_and_tvd,
    cluster_bootstrap_ci,
    mcnemar_exact,
    paired_bootstrap_ci,
    wilson_score_ci,
)
from .thinking_parser import (
    ParsedThinkingResult,
    budget_band_verdict,
    detect_repetition_loop,
    parse_thinking_output,
)

__all__ = [
    "RECEIPT_SCHEMA_VERSION",
    "ParsedThinkingResult",
    "ReceiptValidationError",
    "SSECompletionResult",
    "SandboxResult",
    "StreamStallTimeoutError",
    "aba_verdict",
    "benjamini_hochberg",
    "budget_band_verdict",
    "build_eval_receipt",
    "chi2_gof_and_tvd",
    "cluster_bootstrap_ci",
    "compile_and_run_cpp",
    "detect_repetition_loop",
    "mcnemar_exact",
    "paired_bootstrap_ci",
    "parse_thinking_output",
    "post_json",
    "run_python_snippet",
    "run_sandboxed_command",
    "stream_chat_sse",
    "validate_eval_receipt",
    "wilson_score_ci",
    "write_eval_receipt",
]
