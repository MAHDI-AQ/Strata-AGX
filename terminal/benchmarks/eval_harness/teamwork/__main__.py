#!/usr/bin/env python3
"""CLI entrypoint for the Wave 11 3-Peer Equal-Teamwork Benchmark Runner.

Executes the 3-peer equal-teamwork protocol (`blind R1 -> anonymized R2 ->
anti-sycophancy R3 + deterministic zero-judge consensus`, plus `majvote` and
`single` ablations) over any OpenAI-compatible `--base-url` gateway on JSONL
benchmark files (AIME 2026, LiveCodeBench, HLE, GPQA, or generic teamwork
JSONL), emitting resumable `TeamworkCaseRecord` JSONL compatible with
`summarize_teamwork.py`.

Discloses `3x` test-time compute explicitly (effective concurrent slots,
output token multiplier, total token multiplier, wall-time multiplier, prefix
cache hit rate, and `R->W` / `W->R` flip audit).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

_TERMINAL_ROOT = Path(__file__).resolve().parents[3]
if str(_TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_ROOT))

from benchmarks.eval_harness.teamwork.protocol import (
    TeamworkCase,
    TeamworkCaseRecord,
    TeamworkConfig,
    run_benchmark_teamwork,
)
from benchmarks.eval_harness.teamwork.summarize_teamwork import (
    render_markdown_report,
    summarize_records,
)

try:
    from benchmarks.eval_harness.dataset_loader import assert_no_banned_model_identifier
except ImportError:  # pragma: no cover - standalone fallback
    import re

    _FALLBACK_BANNED = re.compile(r"(claude|anthropic|sonnet|opus|haiku)", re.IGNORECASE)

    def assert_no_banned_model_identifier(model_name: str) -> str:
        cleaned = (model_name or "").strip()
        if not cleaned or _FALLBACK_BANNED.search(cleaned):
            raise ValueError(f"Model identifier rejected by policy: {model_name!r}")
        return cleaned


try:
    from benchmarks.serving_eval.agx_stateful_goodput_sweep import validate_gateway_base_url
except ImportError:  # pragma: no cover - standalone fallback
    import urllib.parse

    def validate_gateway_base_url(base_url: str, *, allow_isolated_test_port: bool = False) -> str:
        parsed = urllib.parse.urlsplit((base_url or "").strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid gateway base_url: {base_url!r}")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if port == 8096:
            raise ValueError("Raw engine port 8096 is blocked; route through the serving gateway")
        if port == 18096 and not allow_isolated_test_port:
            raise ValueError("Isolated port 18096 requires allow_isolated_test_port=True")
        return base_url.rstrip("/")


SUITE_DEFAULT_DOMAINS: dict[str, str] = {
    "aime2026": "math",
    "math": "math",
    "livecodebench_fresh": "code",
    "lcb_fresh": "code",
    "livecodebench": "code",
    "code": "code",
    "hle": "general",
    "gpqa": "general",
    "gpqa_diamond": "general",
    "general": "general",
}

SUITE_DISPLAY_NAMES: dict[str, str] = {
    "aime2026": "AIME 2026",
    "livecodebench_fresh": "LiveCodeBench (fresh)",
    "lcb_fresh": "LiveCodeBench (fresh)",
    "livecodebench": "LiveCodeBench",
    "hle": "HLE (text-only)",
    "gpqa": "GPQA Diamond",
    "gpqa_diamond": "GPQA Diamond",
    "general": "General",
    "math": "Math",
    "code": "Code",
}


def load_env_file(env_file: str | Path) -> dict[str, str]:
    """Parse a simple `KEY=VALUE` env file without echoing secret values."""
    path = Path(env_file)
    if not path.is_file():
        raise FileNotFoundError(f"Env file does not exist: {path}")
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def resolve_api_key(
    *,
    explicit_key: str = "",
    api_key_env: str = "OPENAI_API_KEY",
    env_file: str | Path | None = None,
) -> str:
    """Resolve gateway bearer token strictly from env-file / environment / explicit arg."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    if env_file is not None:
        env_map = load_env_file(env_file)
        candidate = env_map.get(api_key_env) or env_map.get("OPENAI_API_KEY") or env_map.get("GPUSTACK_API_KEY") or ""
        if candidate.strip():
            return candidate.strip()
    return (os.environ.get(api_key_env) or "").strip()


def _format_gpqa_choices(row: Mapping[str, Any]) -> str:
    """Format MCQ options when a GPQA-style row includes separate choice fields."""
    if isinstance(row.get("options"), list) and row["options"]:
        opts = row["options"]
        labels = "ABCDEFGHIJ"
        lines = [f"{labels[i] if i < len(labels) else i + 1}) {opt}" for i, opt in enumerate(opts)]
        return "\n".join(lines)
    if isinstance(row.get("choices"), Mapping):
        return "\n".join(f"{k}) {v}" for k, v in row["choices"].items())
    return ""


def _build_public_smoke_test(row: Mapping[str, Any]) -> str:
    raw = row.get("public_smoke_test")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    raw_tc = row.get("public_test_cases")
    if isinstance(raw_tc, str) and raw_tc.strip():
        return raw_tc.strip()
    return ""


def _infer_row_domain(row: Mapping[str, Any], default_domain: str) -> str:
    if default_domain in ("code", "math", "general"):
        return default_domain
    explicit = str(row.get("domain") or "").strip().lower()
    if explicit in ("code", "math", "general"):
        return explicit
    if row.get("question_content") or row.get("public_test_cases") or row.get("public_smoke_test"):
        return "code"
    if row.get("problem_idx") is not None or ("problem" in row and "question" not in row):
        return "math"
    return "general"


def row_to_teamwork_case(
    row: Mapping[str, Any],
    *,
    index: int,
    default_domain: str = "auto",
) -> TeamworkCase:
    """Convert one benchmark JSONL row into an anti-cheat isolated `TeamworkCase`.

    Supports native teamwork JSONL (`case_id`, `prompt`, `target`, `domain`,
    `public_smoke_test`), AIME 2026 (`id`/`problem_idx`, `problem`, `answer`),
    LiveCodeBench (`question_id`, `question_content`, `public_test_cases`),
    HLE (`id`, `question`, `answer`), and GPQA (`record_id`/`question_id`,
    `question`/`Question`, `answer`/`Correct Answer`).
    """
    raw_id = (
        row.get("case_id")
        or row.get("id")
        or row.get("question_id")
        or row.get("record_id")
        or row.get("problem_idx")
        or row.get("task_id")
    )
    case_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else f"case-{index:04d}"

    raw_prompt = (
        row.get("prompt")
        or row.get("question_content")
        or row.get("problem")
        or row.get("question")
        or row.get("Question")
        or ""
    )
    prompt = str(raw_prompt).strip()
    if not prompt:
        raise ValueError(f"Row {case_id!r} is missing a non-empty prompt/question/problem field")

    # Append MCQ options if present and not already embedded in the prompt.
    choices_block = _format_gpqa_choices(row)
    if choices_block and choices_block not in prompt and "A)" not in prompt:
        prompt = f"{prompt}\n\nChoices:\n{choices_block}"

    raw_target = row.get("target")
    if raw_target is None:
        raw_target = row.get("answer")
    if raw_target is None:
        raw_target = row.get("Correct Answer")
    target = "" if raw_target is None else str(raw_target).strip()

    domain = _infer_row_domain(row, default_domain)
    public_smoke_test = _build_public_smoke_test(row)

    metadata: dict[str, Any] = {}
    raw_meta = row.get("metadata")
    if isinstance(raw_meta, Mapping):
        metadata.update(dict(raw_meta))
    for key in ("source", "suite", "contest_date", "difficulty", "category"):
        if key in row and key not in metadata:
            metadata[key] = row[key]

    return TeamworkCase(
        case_id=case_id,
        prompt=prompt,
        domain=domain,
        target=target,
        public_smoke_test=public_smoke_test,
        metadata=metadata,
    )


def load_cases_from_jsonl(
    jsonl_path: str | Path,
    *,
    default_domain: str = "auto",
    limit: int | None = None,
) -> list[TeamworkCase]:
    """Load `TeamworkCase` items from a benchmark JSONL file."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Task JSONL file does not exist: {path}")
    cases: list[TeamworkCase] = []
    cap = int(limit) if limit is not None and int(limit) > 0 else None
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if not isinstance(payload, Mapping):
                raise ValueError(f"{path}:{line_no}: expected JSON object per line")
            cases.append(row_to_teamwork_case(payload, index=len(cases), default_domain=default_domain))
            if cap is not None and len(cases) >= cap:
                break
    if not cases:
        raise ValueError(f"No benchmark cases found in {path}")
    return cases


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.eval_harness.teamwork",
        description=(
            "Run the Wave 11 3-peer equal-teamwork protocol (blind R1 -> anonymized R2 -> "
            "anti-sycophancy R3 + deterministic consensus) over an OpenAI-compatible gateway."
        ),
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL") or os.environ.get("STRATA_BASE_URL") or "",
        help="OpenAI-compatible serving gateway base URL (e.g. https://gateway.example.com:18443/v1).",
    )
    parser.add_argument("--model", required=True, help="Served model identifier.")
    parser.add_argument("--input", required=True, type=Path, help="Input JSONL benchmark task file.")
    parser.add_argument(
        "--suite",
        default="general",
        choices=tuple(sorted(SUITE_DEFAULT_DOMAINS.keys())),
        help="Benchmark suite tag (sets default domain and display label).",
    )
    parser.add_argument(
        "--domain",
        default="auto",
        choices=("auto", "code", "math", "general"),
        help="Override task domain ('auto' infers from --suite or JSONL row).",
    )
    parser.add_argument(
        "--mode",
        default="anti_sycophancy",
        choices=("anti_sycophancy", "majvote", "single"),
        help="Execution mode: 3-peer anti_sycophancy, 3-peer majvote ablation, or 1x single baseline.",
    )
    parser.add_argument(
        "--concurrency",
        "--max-concurrent-cases",
        dest="max_concurrent_cases",
        type=int,
        default=7,
        help="Max concurrent cases (7 * 3 peers = 21 active gateway slots on a 24-slot pool).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of cases to run.")
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output resumable TeamworkCaseRecord JSONL path (summarize_teamwork.py compatible).",
    )
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional JSON summary output path.")
    parser.add_argument("--report-md", type=Path, default=None, help="Optional Markdown report output path.")
    parser.add_argument("--benchmark-name", default="", help="Optional benchmark display label override.")
    parser.add_argument("--api-key", default="", help="Bearer API key (prefer --env-file or --api-key-env).")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the gateway bearer token.")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional env file holding OPENAI_API_KEY.")
    parser.add_argument("--ca-cert", type=Path, default=None, help="Optional TLS CA certificate path.")
    parser.add_argument("--request-timeout-s", type=float, default=180.0)
    parser.add_argument("--sandbox-timeout-s", type=float, default=6.0)
    parser.add_argument("--no-sandbox", action="store_true", help="Disable bounded sandbox verification.")
    parser.add_argument("--early-exit-unanimous", action="store_true", help="Short-circuit R2/R3 on unanimous R1.")
    parser.add_argument("--max-tokens-r1", type=int, default=4096)
    parser.add_argument("--max-tokens-r2", type=int, default=1024)
    parser.add_argument("--max-tokens-r3", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default="", help="Optional run identifier prefix for peer session IDs.")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--allow-isolated-test-port", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration, load cases, and emit plan JSON without making HTTP requests.",
    )
    return parser


def build_plan_payload(
    *,
    cases: Sequence[TeamworkCase],
    config: TeamworkConfig,
    output_path: Path,
    benchmark_name: str,
) -> dict[str, Any]:
    """Build dry-run plan JSON with explicit 3x test-time compute slot disclosure."""
    peers_per_case = 1 if config.mode == "single" else config.n_peers
    effective_slots = config.max_concurrent_cases * peers_per_case
    return {
        "schema_version": "agx-teamwork-plan/v1",
        "benchmark": benchmark_name,
        "mode": config.mode,
        "model": config.model,
        "base_url": config.base_url,
        "run_id": config.run_id,
        "n_cases": len(cases),
        "n_peers_per_case": peers_per_case,
        "max_concurrent_cases": config.max_concurrent_cases,
        "effective_concurrent_slots": effective_slots,
        "test_time_compute_disclosure": (
            "1x single-agent baseline"
            if config.mode == "single"
            else "3x equal-peer test-time compute (blind R1 -> anonymized R2 -> R3 consensus)"
            if config.mode == "anti_sycophancy"
            else "3x majority-vote ablation (blind R1 only)"
        ),
        "enable_sandbox_verification": config.enable_sandbox_verification,
        "early_exit_unanimous": config.early_exit_unanimous,
        "peer_lenses": [
            {"index": lens.index, "name": lens.name, "temperature": lens.temperature}
            for lens in config.peer_lenses
        ],
        "output_jsonl": str(output_path),
    }


def _write_summary_outputs(
    records: Sequence[TeamworkCaseRecord],
    *,
    benchmark_name: str,
    model_label: str,
    bootstrap_resamples: int,
    seed: int,
    summary_json: Path | None,
    report_md: Path | None,
) -> dict[str, Any]:
    summary = summarize_records(
        records,
        benchmark_name=benchmark_name,
        model_label=model_label,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if report_md is not None:
        report_md.parent.mkdir(parents=True, exist_ok=True)
        report_md.write_text(render_markdown_report([summary]), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if not (args.base_url or "").strip():
        parser.error("--base-url is required (or set OPENAI_BASE_URL / STRATA_BASE_URL)")

    clean_url = validate_gateway_base_url(
        args.base_url,
        allow_isolated_test_port=bool(args.allow_isolated_test_port),
    )
    clean_model = assert_no_banned_model_identifier(args.model)

    default_domain = args.domain
    if default_domain == "auto":
        default_domain = SUITE_DEFAULT_DOMAINS.get(args.suite, "auto")

    cases = load_cases_from_jsonl(args.input, default_domain=default_domain, limit=args.limit)
    benchmark_name = (args.benchmark_name or "").strip() or SUITE_DISPLAY_NAMES.get(args.suite, args.input.stem)
    run_id = (args.run_id or "").strip() or f"tw-{uuid.uuid4().hex[:10]}"

    api_key = ""
    if not args.dry_run:
        api_key = resolve_api_key(
            explicit_key=args.api_key,
            api_key_env=args.api_key_env,
            env_file=args.env_file,
        )

    config = TeamworkConfig(
        model=clean_model,
        base_url=clean_url,
        api_key=api_key,
        ca_cert_path=args.ca_cert,
        mode=args.mode,
        n_peers=3,
        max_concurrent_cases=int(args.max_concurrent_cases),
        early_exit_unanimous=bool(args.early_exit_unanimous),
        enable_sandbox_verification=not bool(args.no_sandbox),
        sandbox_timeout_s=float(args.sandbox_timeout_s),
        request_timeout_s=float(args.request_timeout_s),
        max_tokens_r1=int(args.max_tokens_r1),
        max_tokens_r2=int(args.max_tokens_r2),
        max_tokens_r3=int(args.max_tokens_r3),
        seed=int(args.seed),
        run_id=run_id,
        allow_isolated_test_port=bool(args.allow_isolated_test_port),
    )

    if args.dry_run:
        plan = build_plan_payload(
            cases=cases,
            config=config,
            output_path=args.output,
            benchmark_name=benchmark_name,
        )
        print(json.dumps(plan, indent=2))
        return 0

    records = asyncio.run(
        run_benchmark_teamwork(
            cases,
            config,
            output_jsonl=args.output,
        )
    )
    summary = _write_summary_outputs(
        records,
        benchmark_name=benchmark_name,
        model_label=clean_model,
        bootstrap_resamples=int(args.bootstrap_resamples),
        seed=int(args.seed),
        summary_json=args.summary_json,
        report_md=args.report_md,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
