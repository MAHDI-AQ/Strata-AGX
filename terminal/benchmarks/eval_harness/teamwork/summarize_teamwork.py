#!/usr/bin/env python3
"""Statistical aggregator and transparent Markdown reporter for 3-peer teamwork runs.

Reads per-case JSONL telemetry produced by `protocol.py` and computes:
- Exact Wilson 95% confidence intervals for `1x Single`, `3x MajVote`, and `3x Peer-Teamwork`
- Exact two-sided paired McNemar tests (`n11`, `n10`, `n01`, `n00`, `p_value_two_sided`)
- Paired bootstrap 95% CIs on accuracy lift (`delta_pp`)
- Full compute & latency multipliers (output token multiplier, total token multiplier,
  wall-time multiplier, and prompt prefix-cache hit percentage)
- Anti-sycophancy audit (`flip_right_to_wrong` vs `flip_wrong_to_right`) with open
  `NOT RECOMMENDED` disclosure whenever sycophancy net-regresses accuracy.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_TERMINAL_ROOT = Path(__file__).resolve().parents[3]
if str(_TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_ROOT))

from benchmarks.eval_harness.teamwork.protocol import TeamworkCaseRecord, load_completed_records

try:
    from benchmarks.serving_eval.agx_stateful_goodput_sweep import wilson_ci_95
except ImportError:  # pragma: no cover - standalone fallback

    def wilson_ci_95(successes: int, total: int) -> tuple[float, float, float]:
        if total <= 0:
            return 0.0, 0.0, 0.0
        z = 1.959963984540054
        z2 = z * z
        p = successes / total
        denom = 1.0 + z2 / total
        center = (p + z2 / (2.0 * total)) / denom
        half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
        return max(0.0, center - half), min(1.0, center + half), half


try:
    from benchmarks.eval_harness.scorecard_stats import exact_mcnemar_two_sided, paired_bootstrap_ci
except ImportError:  # pragma: no cover - standalone fallback
    import random

    def exact_mcnemar_two_sided(cand_pass: Sequence[bool], ref_pass: Sequence[bool]) -> dict[str, Any]:
        if len(cand_pass) != len(ref_pass) or not cand_pass:
            raise ValueError("McNemar requires equal non-empty paired boolean sequences")
        n11 = n10 = n01 = n00 = 0
        for c, r in zip(cand_pass, ref_pass):
            cb, rb = bool(c), bool(r)
            if cb and rb:
                n11 += 1
            elif cb and not rb:
                n10 += 1
            elif not cb and rb:
                n01 += 1
            else:
                n00 += 1
        discordant = n10 + n01
        if discordant == 0:
            p_two = 1.0
            p_reg = 1.0
        else:
            k_min = min(n10, n01)
            lg_n = math.lgamma(discordant + 1)
            n_ln2 = discordant * math.log(2.0)

            def _pmf(k: int) -> float:
                lp = lg_n - math.lgamma(k + 1) - math.lgamma(discordant - k + 1) - n_ln2
                return math.exp(lp) if lp > -745.0 else 0.0

            p_two = min(1.0, 2.0 * math.fsum(_pmf(k) for k in range(k_min + 1)))
            p_reg = min(1.0, math.fsum(_pmf(k) for k in range(n10 + 1)))
        n = len(cand_pass)
        return {
            "n_pairs": n,
            "n11": n11,
            "n10_cand_only": n10,
            "n01_ref_only": n01,
            "n00": n00,
            "cand_rate": (n11 + n10) / n,
            "ref_rate": (n11 + n01) / n,
            "delta_rate": ((n11 + n10) - (n11 + n01)) / n,
            "p_value_two_sided": p_two,
            "p_value_regression_one_sided": p_reg,
        }

    def paired_bootstrap_ci(
        values_cand: Sequence[float],
        values_ref: Sequence[float],
        *,
        stat_fn: str = "mean_diff",
        n_resamples: int = 2000,
        seed: int = 42,
    ) -> dict[str, float]:
        if len(values_cand) != len(values_ref) or not values_cand:
            raise ValueError("paired_bootstrap_ci requires equal non-empty sequences")
        pairs = [(float(c), float(r)) for c, r in zip(values_cand, values_ref)]
        n = len(pairs)
        est = math.fsum(c - r for c, r in pairs) / n
        rng = random.Random(seed)
        reps = sorted(math.fsum(c - r for c, r in rng.choices(pairs, k=n)) / n for _ in range(n_resamples))
        lo = reps[int(0.025 * (n_resamples - 1))]
        hi = reps[int(0.975 * (n_resamples - 1))]
        p_reg = (sum(1 for x in reps if x >= 0.0) + 1.0) / (n_resamples + 1.0)
        return {"estimate": est, "ci_low": lo, "ci_high": hi, "p_value_regression": p_reg}


def _rate_block(outcomes: Sequence[bool]) -> dict[str, Any]:
    n = len(outcomes)
    k = sum(1 for x in outcomes if x)
    rate = (k / n) if n > 0 else 0.0
    ci_lo, ci_hi, half = wilson_ci_95(k, n)
    return {
        "correct": k,
        "total": n,
        "rate": round(rate, 6),
        "pct": round(rate * 100.0, 2),
        "wilson_ci95_low_pct": round(ci_lo * 100.0, 2),
        "wilson_ci95_high_pct": round(ci_hi * 100.0, 2),
        "wilson_half_width_pct": round(half * 100.0, 2),
    }


def _classify_recommendation(
    *,
    delta_vs_1x_pp: float,
    delta_vs_majvote_pp: float | None,
    total_flip_r2w: int,
    total_flip_w2r: int,
    graded_cases: int,
) -> str:
    if graded_cases <= 0:
        return "UNGRADED"
    if total_flip_r2w > total_flip_w2r:
        return "NOT RECOMMENDED (sycophancy regression)"
    if delta_vs_1x_pp < 0.0:
        return "NOT RECOMMENDED (accuracy regression vs 1x)"
    if delta_vs_majvote_pp is not None and delta_vs_majvote_pp < 0.0:
        return "USE 3x MAJVOTE (debate underperformed majority vote)"
    if delta_vs_1x_pp > 0.0:
        return "RECOMMENDED"
    return "NEUTRAL (no accuracy lift over 1x)"


def summarize_records(
    records: Sequence[TeamworkCaseRecord],
    *,
    benchmark_name: str = "Matched Benchmark",
    model_label: str = "",
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute full paired statistical & compute-multiplier summary over case records."""
    if not records:
        raise ValueError("Cannot summarize an empty sequence of TeamworkCaseRecord")

    n_total = len(records)
    resolved_model = model_label.strip() or records[0].model or "Unknown Model"

    graded = [
        r
        for r in records
        if r.single_agent_peer1_correct is not None and r.teamwork_3peer_correct is not None
    ]
    n_graded = len(graded)

    single_outcomes = [bool(r.single_agent_peer1_correct) for r in graded]
    teamwork_outcomes = [bool(r.teamwork_3peer_correct) for r in graded]
    majvote_graded = [r for r in graded if r.majvote_3peer_correct is not None]
    n_majvote_graded = len(majvote_graded)
    majvote_outcomes = [bool(r.majvote_3peer_correct) for r in majvote_graded]
    majvote_paired_teamwork = [bool(r.teamwork_3peer_correct) for r in majvote_graded]

    single_stats = _rate_block(single_outcomes)
    majvote_stats = _rate_block(majvote_outcomes)
    teamwork_stats = _rate_block(teamwork_outcomes)

    mcnemar_vs_1x: dict[str, Any] | None = None
    mcnemar_vs_majvote: dict[str, Any] | None = None
    boot_vs_1x: dict[str, float] | None = None
    boot_vs_majvote: dict[str, float] | None = None

    if n_graded > 0:
        mcnemar_vs_1x = exact_mcnemar_two_sided(teamwork_outcomes, single_outcomes)
        boot_vs_1x = paired_bootstrap_ci(
            [1.0 if x else 0.0 for x in teamwork_outcomes],
            [1.0 if x else 0.0 for x in single_outcomes],
            stat_fn="mean_diff",
            n_resamples=bootstrap_resamples,
            seed=seed,
        )
    if n_majvote_graded > 0:
        mcnemar_vs_majvote = exact_mcnemar_two_sided(majvote_paired_teamwork, majvote_outcomes)
        boot_vs_majvote = paired_bootstrap_ci(
            [1.0 if x else 0.0 for x in majvote_paired_teamwork],
            [1.0 if x else 0.0 for x in majvote_outcomes],
            stat_fn="mean_diff",
            n_resamples=bootstrap_resamples,
            seed=seed + 1,
        )

    delta_vs_1x_pp = round(teamwork_stats["pct"] - single_stats["pct"], 2) if n_graded > 0 else 0.0
    delta_vs_majvote_pp = (
        round(_rate_block(majvote_paired_teamwork)["pct"] - majvote_stats["pct"], 2)
        if n_majvote_graded > 0
        else None
    )

    # Token & latency accounting
    sum_prompt = sum(r.prompt_tokens for r in records)
    sum_cached = sum(r.cached_tokens for r in records)
    sum_completion = sum(r.completion_tokens for r in records)
    sum_reasoning = sum(r.reasoning_tokens for r in records)
    sum_prompt_1x = sum(r.prompt_tokens_1x for r in records)
    sum_completion_1x = sum(r.completion_tokens_1x for r in records)

    cache_hit_pct = (sum_cached / sum_prompt * 100.0) if sum_prompt > 0 else 0.0
    agg_output_token_mult = (sum_completion / sum_completion_1x) if sum_completion_1x > 0 else 1.0
    agg_total_token_mult = (
        (sum_prompt + sum_completion) / (sum_prompt_1x + sum_completion_1x)
        if (sum_prompt_1x + sum_completion_1x) > 0
        else 1.0
    )

    wall_1x_vals = [r.wall_ms_1x for r in records]
    wall_3x_vals = [r.wall_ms_3x for r in records]
    wall_mult_vals = [r.wall_multiplier_vs_1x for r in records]
    tok_mult_vals = [r.token_multiplier_vs_1x for r in records]

    mean_wall_1x_s = statistics.fmean(wall_1x_vals) / 1000.0
    mean_wall_3x_s = statistics.fmean(wall_3x_vals) / 1000.0
    mean_wall_mult = statistics.fmean(wall_mult_vals)
    median_wall_mult = statistics.median(wall_mult_vals)
    mean_tok_mult = statistics.fmean(tok_mult_vals)
    median_tok_mult = statistics.median(tok_mult_vals)

    patterns = {"3-0": 0, "2-1": 0, "1-1-1": 0}
    for r in records:
        patterns[r.agreement_pattern] = patterns.get(r.agreement_pattern, 0) + 1

    total_flip_r2w = sum(r.flip_right_to_wrong for r in records)
    total_flip_w2r = sum(r.flip_wrong_to_right for r in records)
    total_rescued_p1 = sum(1 for r in records if r.consensus_rescued_peer1 is True)
    total_regressed_p1 = sum(1 for r in records if r.consensus_regressed_peer1 is True)
    early_exit_count = sum(1 for r in records if r.early_exited)
    total_sandbox_runs = sum(r.sandbox_verifications_run for r in records)
    total_sandbox_timeouts = sum(r.sandbox_timeouts for r in records)

    recommendation = _classify_recommendation(
        delta_vs_1x_pp=delta_vs_1x_pp,
        delta_vs_majvote_pp=delta_vs_majvote_pp,
        total_flip_r2w=total_flip_r2w,
        total_flip_w2r=total_flip_w2r,
        graded_cases=n_graded,
    )

    return {
        "benchmark": benchmark_name,
        "model": resolved_model,
        "n_cases": n_total,
        "n_graded": n_graded,
        "n_majvote_graded": n_majvote_graded,
        "single_agent_1x": single_stats,
        "majvote_3x": majvote_stats,
        "teamwork_3x": teamwork_stats,
        "delta_vs_1x_pp": delta_vs_1x_pp,
        "delta_vs_majvote_pp": delta_vs_majvote_pp,
        "mcnemar_teamwork_vs_1x": mcnemar_vs_1x,
        "mcnemar_teamwork_vs_majvote": mcnemar_vs_majvote,
        "bootstrap_delta_vs_1x": boot_vs_1x,
        "bootstrap_delta_vs_majvote": boot_vs_majvote,
        "tokens": {
            "prompt_tokens": sum_prompt,
            "cached_tokens": sum_cached,
            "completion_tokens": sum_completion,
            "reasoning_tokens": sum_reasoning,
            "prefill_cache_hit_pct": round(cache_hit_pct, 2),
            "aggregate_output_token_multiplier_vs_1x": round(agg_output_token_mult, 3),
            "aggregate_total_token_multiplier_vs_1x": round(agg_total_token_mult, 3),
            "mean_case_token_multiplier_vs_1x": round(mean_tok_mult, 3),
            "median_case_token_multiplier_vs_1x": round(median_tok_mult, 3),
        },
        "latency": {
            "mean_wall_1x_s": round(mean_wall_1x_s, 3),
            "mean_wall_3x_s": round(mean_wall_3x_s, 3),
            "mean_wall_multiplier_vs_1x": round(mean_wall_mult, 3),
            "median_wall_multiplier_vs_1x": round(median_wall_mult, 3),
        },
        "agreement_patterns": patterns,
        "anti_sycophancy": {
            "flip_right_to_wrong": total_flip_r2w,
            "flip_wrong_to_right": total_flip_w2r,
            "consensus_rescued_peer1": total_rescued_p1,
            "consensus_regressed_peer1": total_regressed_p1,
            "early_exit_count": early_exit_count,
            "early_exit_pct": round(early_exit_count / n_total * 100.0, 2),
        },
        "sandbox": {
            "verifications_run": total_sandbox_runs,
            "timeouts": total_sandbox_timeouts,
        },
        "recommendation": recommendation,
    }


def _fmt_signed_pp(val: float) -> str:
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.2f} pp"


def render_markdown_report(summaries: Sequence[Mapping[str, Any]]) -> str:
    """Render a transparent public-ready Markdown report table (zero missing-dash cells)."""
    lines = [
        "# Test-Time Compute Scaling: 1x Single-Agent vs 3 Equal Peer Agents",
        "",
        "Three equal peer agents (zero boss/leader model) solve each task blindly in parallel, "
        "perform anonymous adversarial cross-critique with bounded sandbox verification, and "
        "finalize via deterministic consensus. Both wall-time and output-token compute multipliers "
        "are disclosed alongside paired McNemar significance and Wilson 95% confidence intervals.",
        "",
        "| Benchmark | Model | Cases | 1x Single (95% CI) | 3x MajVote (95% CI) | 3x Peer-Teamwork (95% CI) | Delta vs 1x (McNemar p) | Delta vs MajVote (McNemar p) | Wall Time (1x -> 3x, Mult.) | Output Token Mult. | Prefill Cache Hit % | Flips (R->W / W->R) | Agreement (3-0 / 2-1 / 1-1-1) | Status |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for s in summaries:
        s1 = s["single_agent_1x"]
        sm = s["majvote_3x"]
        st = s["teamwork_3x"]
        mc1 = s.get("mcnemar_teamwork_vs_1x") or {}
        mcm = s.get("mcnemar_teamwork_vs_majvote") or {}
        tok = s["tokens"]
        lat = s["latency"]
        anti = s["anti_sycophancy"]
        ag = s["agreement_patterns"]

        p1_str = f"{mc1['p_value_two_sided']:.4f}" if "p_value_two_sided" in mc1 else "n/a"
        pm_str = f"{mcm['p_value_two_sided']:.4f}" if "p_value_two_sided" in mcm else "n/a"

        s1_cell = f"{s1['pct']:.1f}% [{s1['wilson_ci95_low_pct']:.1f}, {s1['wilson_ci95_high_pct']:.1f}]"
        sm_cell = (
            f"{sm['pct']:.1f}% [{sm['wilson_ci95_low_pct']:.1f}, {sm['wilson_ci95_high_pct']:.1f}]"
            if sm.get("total", 0) > 0
            else "n/a"
        )
        st_cell = f"{st['pct']:.1f}% [{st['wilson_ci95_low_pct']:.1f}, {st['wilson_ci95_high_pct']:.1f}]"
        d1_cell = f"{_fmt_signed_pp(s['delta_vs_1x_pp'])} (p={p1_str})"
        dm_cell = (
            f"{_fmt_signed_pp(s['delta_vs_majvote_pp'])} (p={pm_str})"
            if s.get("delta_vs_majvote_pp") is not None
            else "n/a"
        )
        wall_cell = (
            f"{lat['mean_wall_1x_s']:.2f}s -> {lat['mean_wall_3x_s']:.2f}s "
            f"({lat['mean_wall_multiplier_vs_1x']:.2f}x)"
        )
        tok_cell = f"{tok['aggregate_output_token_multiplier_vs_1x']:.2f}x"
        cache_cell = f"{tok['prefill_cache_hit_pct']:.1f}%"
        flips_cell = f"{anti['flip_right_to_wrong']} / {anti['flip_wrong_to_right']}"
        ag_cell = f"{ag.get('3-0', 0)} / {ag.get('2-1', 0)} / {ag.get('1-1-1', 0)}"

        lines.append(
            f"| {s['benchmark']} | {s['model']} | {s['n_cases']} | {s1_cell} | {sm_cell} | "
            f"{st_cell} | {d1_cell} | {dm_cell} | {wall_cell} | {tok_cell} | {cache_cell} | "
            f"{flips_cell} | {ag_cell} | {s['recommendation']} |"
        )

    lines.append("")
    return "\n".join(lines)


def summarize_jsonl_file(
    jsonl_path: str | Path,
    *,
    benchmark_name: str | None = None,
    model_label: str = "",
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Load a checkpoint JSONL file and return its summary dictionary."""
    path = Path(jsonl_path)
    records = list(load_completed_records(path).values())
    if not records:
        raise ValueError(f"No valid TeamworkCaseRecord entries found in {path}")
    return summarize_records(
        records,
        benchmark_name=benchmark_name or path.stem,
        model_label=model_label,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate 3-peer equal-teamwork benchmark JSONL into stats and Markdown."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more per-case teamwork JSONL files.",
    )
    parser.add_argument("--benchmark", default="", help="Optional benchmark label (single-input runs).")
    parser.add_argument("--model", default="", help="Optional display model label override.")
    parser.add_argument("--json-out", default="", help="Optional path to write JSON summary.")
    parser.add_argument("--markdown-out", default="", help="Optional path to write Markdown table.")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = parser.parse_args(argv)

    summaries: list[dict[str, Any]] = []
    for raw_path in args.input:
        bench_name = args.benchmark if (args.benchmark and len(args.input) == 1) else None
        summaries.append(
            summarize_jsonl_file(
                raw_path,
                benchmark_name=bench_name,
                model_label=args.model,
                bootstrap_resamples=args.bootstrap_resamples,
            )
        )

    md = render_markdown_report(summaries)
    if args.json_out:
        out_j = Path(args.json_out)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        payload: Any = summaries[0] if len(summaries) == 1 else {"runs": summaries}
        out_j.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        out_m = Path(args.markdown_out)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
