#!/usr/bin/env python3
"""5-Metric Zero-LLM-Judge Deterministic Tier 2/3 Statistical Scorecard for Strata-AGX.

Implements `@strategist` `#181` contract:
1. Executed Task `pass@1` -> exact two-sided McNemar (`n10`, `n01`) + paired bootstrap
   95% CI on `delta_pass_at_1` (non-inferiority margin `-2.0%`).
2. Strict Tool / JSON Schema Adherence -> deterministic `jsonschema` + tool validation,
   exact two-sided McNemar + Wilson 95% CI.
3. `<think>` Budget Stability Ratio -> paired bootstrap 95% CI on reasoning-token ratio
   within `[0.80x, 1.25x]`, `finish_reason == "stop"` rate, `0` collapse/loops.
4. Long-Context Retrieval (`openai/mrcr`, RULER, NoLiMa, LoCoDiff across `20k..480k`) ->
   paired McNemar & bootstrap strictly over the **common `(task_id, rung, concurrency)`**
   intersection (`L330`).
5. End-to-End Task Goodput / Wall-Time Efficiency -> paired bootstrap 95% CI on
   `log(T_ref / T_cand)` mapped to throughput ratio (non-inferiority `-3.0%`).
- Multiplicity: Benjamini-Hochberg FDR (`q = 0.05`) across secondary/bucket regression
  p-values; hard safety/correctness invariants remain strictly **unadjusted** (any
  single violation = instant `NO_GO`).
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from benchmarks.serving_eval.agx_stateful_goodput_sweep import wilson_ci_95

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if q <= 0.0:
        return float(sorted_vals[0])
    if q >= 1.0:
        return float(sorted_vals[-1])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    return float(sorted_vals[lo]) * (1.0 - (pos - lo)) + float(sorted_vals[hi]) * (pos - lo)


def exact_mcnemar_two_sided(cand_pass: Sequence[bool], ref_pass: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired binary outcomes."""
    if len(cand_pass) != len(ref_pass) or not cand_pass:
        raise ValueError("McNemar requires equal non-empty paired boolean sequences")
    n11 = n10 = n01 = n00 = 0
    for c, r in zip(cand_pass, ref_pass):
        cb, rb = bool(c), bool(r)
        if cb and rb:
            n11 += 1
        elif cb and not rb:
            n10 += 1  # candidate passed, reference failed
        elif not cb and rb:
            n01 += 1  # candidate failed, reference passed
        else:
            n00 += 1

    discordant = n10 + n01
    if discordant == 0:
        p_two = 1.0
        p_reg_one_sided = 1.0
    else:
        k_min = min(n10, n01)
        lg_n = math.lgamma(discordant + 1)
        n_ln2 = discordant * math.log(2.0)

        def _binom_pmf(k: int) -> float:
            log_p = lg_n - math.lgamma(k + 1) - math.lgamma(discordant - k + 1) - n_ln2
            return math.exp(log_p) if log_p > -745.0 else 0.0

        tail = math.fsum(_binom_pmf(k) for k in range(k_min + 1))
        p_two = min(1.0, 2.0 * tail)
        # One-sided p-value testing candidate regression (n01 > n10, i.e., P(X <= n10) under Bin(discordant, 0.5))
        if n10 >= discordant // 2 and (2 * n10 >= discordant):
            # Complement avoids summing > half of symmetric binomial when n10 > n01
            upper_excl = math.fsum(_binom_pmf(k) for k in range(discordant - n10))
            p_reg_one_sided = min(1.0, max(0.0, 1.0 - upper_excl))
        else:
            p_reg_one_sided = min(1.0, math.fsum(_binom_pmf(k) for k in range(n10 + 1)))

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
        "p_value_regression_one_sided": p_reg_one_sided,
    }


def paired_bootstrap_ci(
    values_cand: Sequence[float],
    values_ref: Sequence[float],
    *,
    stat_fn: str = "mean_diff",
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI supporting `mean_diff`, `median_ratio`, and `exp_mean_log_ratio`."""
    if len(values_cand) != len(values_ref) or not values_cand:
        raise ValueError("paired_bootstrap_ci requires equal non-empty sequences")
    n = len(values_cand)
    pairs = [(float(c), float(r)) for c, r in zip(values_cand, values_ref)]

    def _compute(sample_pairs: Sequence[tuple[float, float]]) -> float:
        if stat_fn == "mean_diff":
            return math.fsum(c - r for c, r in sample_pairs) / len(sample_pairs)
        if stat_fn == "mean_ratio":
            num = math.fsum(c for c, _ in sample_pairs)
            den = max(1e-9, math.fsum(r for _, r in sample_pairs))
            return num / den
        if stat_fn == "exp_mean_log_ratio":
            # Throughput efficiency ratio = T_ref / T_cand -> exp(mean(log(T_ref / T_cand)))
            logs = [math.log(max(1e-9, r) / max(1e-9, c)) for c, r in sample_pairs]
            return math.exp(math.fsum(logs) / len(logs))
        raise ValueError(f"Unsupported stat_fn: {stat_fn!r}")

    est = _compute(pairs)
    rng = random.Random(seed)
    reps = sorted(_compute(rng.choices(pairs, k=n)) for _ in range(n_resamples))
    # One-sided bootstrap p-value for H0: theta >= theta_0 vs regression H1: theta < theta_0.
    # Small p_reg occurs iff almost all bootstrap replicates lie strictly below baseline_null.
    baseline_null = 0.0 if stat_fn == "mean_diff" else 1.0
    non_regressed_count = sum(1 for x in reps if x >= baseline_null)
    p_reg = (non_regressed_count + 1.0) / (n_resamples + 1.0)
    return {
        "estimate": est,
        "ci_low": _percentile(reps, 0.025),
        "ci_high": _percentile(reps, 0.975),
        "p_value_regression": p_reg,
    }


def benjamini_hochberg_fdr(
    named_pvalues: Mapping[str, float],
    *,
    q: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Apply Benjamini-Hochberg step-up FDR procedure at level `q` across secondary tests."""
    if not named_pvalues:
        return {}
    m = len(named_pvalues)
    ranked = sorted(((k, min(1.0, max(0.0, float(p)))) for k, p in named_pvalues.items()), key=lambda kv: kv[1])
    q_vals = [0.0] * m
    prev = 1.0
    for idx in range(m - 1, -1, -1):
        rank_1 = idx + 1
        adj = min(prev, ranked[idx][1] * m / rank_1)
        q_vals[idx] = adj
        prev = adj

    max_reject_idx = -1
    for idx, (_name, p_raw) in enumerate(ranked):
        crit = (idx + 1) * q / m
        if p_raw <= crit:
            max_reject_idx = idx

    out: dict[str, dict[str, Any]] = {}
    for idx, (name, p_raw) in enumerate(ranked):
        out[name] = {
            "p_value": p_raw,
            "q_value": q_vals[idx],
            "fdr_significant_regression": idx <= max_reject_idx,
        }
    return out


def detect_thinking_collapse_or_loop(text: str, *, ngram_n: int = 8, max_repeats: int = 6) -> bool:
    """Deterministic zero-LLM-judge loop/collapse detector over reasoning or visible output."""
    words = (text or "").split()
    if len(words) < ngram_n * max_repeats:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - ngram_n + 1):
        gram = tuple(words[i : i + ngram_n])
        c = counts.get(gram, 0) + 1
        if c >= max_repeats:
            return True
        counts[gram] = c
    return False


def extract_thinking_tokens_and_body(raw_output: str, explicit_reasoning_tokens: int | None = None) -> tuple[int, str, bool]:
    """Parse `<think>...</think>` AND truncated unclosed `<think>...` tails deterministically."""
    text = raw_output or ""
    matches = _THINK_RE.findall(text)
    rem = _THINK_RE.sub("", text)
    unclosed_words = 0
    open_idx = rem.find("<think>")
    if open_idx != -1:
        unclosed_tail = rem[open_idx + len("<think>") :]
        unclosed_words = len(unclosed_tail.split())
        stripped = rem[:open_idx].strip()
    else:
        stripped = rem.strip()

    if explicit_reasoning_tokens is not None and explicit_reasoning_tokens >= 0:
        r_toks = int(explicit_reasoning_tokens)
    else:
        r_toks = sum(len(m.split()) for m in matches) + unclosed_words
    collapsed = detect_thinking_collapse_or_loop(text)
    return r_toks, stripped, collapsed


def _validate_schema_instance(instance: Any, schema: Mapping[str, Any]) -> bool:
    """Validate `instance` via `jsonschema.Draft202012Validator` when installed, with strict stdlib fallback."""
    try:
        import jsonschema

        jsonschema.Draft202012Validator(dict(schema)).validate(instance)
        return True
    except ImportError:
        pass
    except Exception:
        return False

    return _stdlib_validate_schema_node(instance, schema)


def _stdlib_validate_schema_node(val: Any, schema: Mapping[str, Any]) -> bool:
    expected_type = schema.get("type")
    if expected_type is not None:
        allowed_types = (expected_type,) if isinstance(expected_type, str) else tuple(expected_type)
        type_ok = False
        for t in allowed_types:
            if t == "object" and isinstance(val, Mapping):
                type_ok = True
            elif t == "array" and isinstance(val, list):
                type_ok = True
            elif t == "string" and isinstance(val, str):
                type_ok = True
            elif t == "boolean" and isinstance(val, bool):
                type_ok = True
            elif t == "integer" and type(val) is int:
                type_ok = True
            elif t == "number" and (type(val) in (int, float) and math.isfinite(float(val))):
                type_ok = True
            elif t == "null" and val is None:
                type_ok = True
        if not type_ok:
            return False

    if "const" in schema and val != schema["const"]:
        return False
    if "enum" in schema and val not in schema["enum"]:
        return False

    if isinstance(val, Mapping):
        for req_k in schema.get("required") or ():
            if req_k not in val:
                return False
        props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
        addl = schema.get("additionalProperties", True)
        for k, v in val.items():
            if k in props and isinstance(props[k], Mapping):
                if not _stdlib_validate_schema_node(v, props[k]):
                    return False
            elif addl is False:
                return False
            elif isinstance(addl, Mapping) and not _stdlib_validate_schema_node(v, addl):
                return False

    if isinstance(val, list):
        if "minItems" in schema and len(val) < int(schema["minItems"]):
            return False
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            if not all(_stdlib_validate_schema_node(item, item_schema) for item in val):
                return False

    return True


def validate_strict_json_or_tool_call(
    output_payload: Mapping[str, Any],
    *,
    expected_schema: Mapping[str, Any] | None = None,
    allowed_tool_names: Sequence[str] | None = None,
    tool_schemas: Mapping[str, Mapping[str, Any]] | None = None,
    expect_irrelevance: bool = False,
) -> bool:
    """Deterministic Draft 2020-12 JSON Schema & OpenAI tool-call argument validator."""
    raw_text_for_loop = str(output_payload.get("content") or "")
    if raw_text_for_loop and detect_thinking_collapse_or_loop(raw_text_for_loop):
        return False

    tool_calls = output_payload.get("tool_calls")
    if expect_irrelevance:
        if isinstance(tool_calls, list) and len(tool_calls) > 0:
            return False
        _, body_no_think, collapsed = extract_thinking_tokens_and_body(raw_text_for_loop)
        if collapsed:
            return False
        cand = body_no_think.strip()
        if cand:
            try:
                parsed = json.loads(cand)
                if isinstance(parsed, Mapping) and parsed.get("name"):
                    return False
                if isinstance(parsed, list) and parsed and any(isinstance(x, Mapping) and x.get("name") for x in parsed):
                    return False
            except (TypeError, ValueError):
                pass
        return True

    if allowed_tool_names:
        if not isinstance(tool_calls, list) or not tool_calls:
            return False
        allowed = set(allowed_tool_names)
        for tc in tool_calls:
            if not isinstance(tc, Mapping):
                return False
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
            name = fn.get("name")
            raw_args = fn.get("arguments", "{}")
            if name not in allowed:
                return False
            if isinstance(raw_args, str) and detect_thinking_collapse_or_loop(raw_args):
                return False
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except (TypeError, ValueError):
                return False
            if not isinstance(parsed_args, Mapping):
                return False
            target_schema = (
                tool_schemas[name]
                if tool_schemas is not None and name in tool_schemas
                else expected_schema
            )
            if target_schema is not None and not _validate_schema_instance(parsed_args, target_schema):
                return False
        return True

    if expected_schema is not None:
        raw_text = raw_text_for_loop.strip()
        _, body_no_think, collapsed = extract_thinking_tokens_and_body(raw_text)
        if collapsed or not body_no_think:
            return False
        try:
            instance = json.loads(body_no_think)
        except (TypeError, ValueError):
            return False
        return _validate_schema_instance(instance, expected_schema)
    return True


def _require_zero_invariant(hard_invariants: Mapping[str, Any], key: str) -> bool:
    """Fail closed (`False`) if a required hard-safety key is missing, `None`, boolean, or non-zero."""
    if not isinstance(hard_invariants, Mapping) or key not in hard_invariants:
        return False
    val = hard_invariants[key]
    if val is None or isinstance(val, bool):
        return False
    try:
        return float(val) == 0.0 and int(val) == 0
    except (TypeError, ValueError):
        return False


def evaluate_tier2_five_metric_scorecard(
    *,
    exec_pairs: Sequence[Mapping[str, Any]],
    schema_pairs: Sequence[Mapping[str, Any]],
    thinking_pairs: Sequence[Mapping[str, Any]],
    longctx_cand: Sequence[Mapping[str, Any]],
    longctx_ref: Sequence[Mapping[str, Any]],
    walltime_pairs: Sequence[Mapping[str, Any]],
    hard_invariants: Mapping[str, int | float | bool],
    fdr_q: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute the 5-Metric Zero-LLM-Judge Tier 2 Scorecard + BH-FDR + Unadjusted Hard Gates."""
    # 1. Executed Task pass@1
    m1_mcnemar = exact_mcnemar_two_sided(
        [bool(x["cand_pass"]) for x in exec_pairs],
        [bool(x["ref_pass"]) for x in exec_pairs],
    )
    m1_boot = paired_bootstrap_ci(
        [1.0 if x["cand_pass"] else 0.0 for x in exec_pairs],
        [1.0 if x["ref_pass"] else 0.0 for x in exec_pairs],
        stat_fn="mean_diff",
        seed=seed,
    )
    m1_non_inf = m1_boot["ci_low"] >= -0.02
    m1_regressed = (m1_boot["estimate"] < -0.02) or (
        m1_boot["ci_high"] < 0.0 and m1_mcnemar["p_value_regression_one_sided"] <= 0.05
    )
    m1_pass = not m1_regressed

    # 2. Strict Tool / JSON Schema Adherence
    m2_mcnemar = exact_mcnemar_two_sided(
        [bool(x["cand_adherent"]) for x in schema_pairs],
        [bool(x["ref_adherent"]) for x in schema_pairs],
    )
    cand_adh_ok = sum(1 for x in schema_pairs if x["cand_adherent"])
    w_lo, w_hi, _ = wilson_ci_95(cand_adh_ok, len(schema_pairs))
    m2_pass = m2_mcnemar["delta_rate"] >= -0.01

    # 3. <think> Budget Stability Ratio & Collapse==0
    cand_think = [max(1.0, float(x["cand_reasoning_tokens"])) for x in thinking_pairs]
    ref_think = [max(1.0, float(x["ref_reasoning_tokens"])) for x in thinking_pairs]
    m3_ratio_ci = paired_bootstrap_ci(cand_think, ref_think, stat_fn="mean_ratio", seed=seed)
    stop_rate = sum(1 for x in thinking_pairs if x.get("cand_finish_reason") == "stop") / max(1, len(thinking_pairs))
    collapse_cnt = sum(1 for x in thinking_pairs if bool(x.get("cand_collapsed")))
    m3_pass = (0.80 <= m3_ratio_ci["estimate"] <= 1.25) and (collapse_cnt == 0) and (stop_rate >= 0.95)

    # 4. Long-Context Retrieval strictly over common (task_id, rung, concurrency) intersection (L330)
    cand_by_key = {(str(x["task_id"]), int(x["rung"]), int(x.get("concurrency", 1))): bool(x["passed"]) for x in longctx_cand}
    ref_by_key = {(str(x["task_id"]), int(x["rung"]), int(x.get("concurrency", 1))): bool(x["passed"]) for x in longctx_ref}
    common_keys = sorted(set(cand_by_key) & set(ref_by_key))
    if not common_keys:
        raise ValueError("L330 violation: empty common (task_id, rung, concurrency) intersection for long-context retrieval")
    lc_cand_vec = [cand_by_key[k] for k in common_keys]
    lc_ref_vec = [ref_by_key[k] for k in common_keys]
    m4_mcnemar = exact_mcnemar_two_sided(lc_cand_vec, lc_ref_vec)
    m4_boot = paired_bootstrap_ci(
        [1.0 if v else 0.0 for v in lc_cand_vec],
        [1.0 if v else 0.0 for v in lc_ref_vec],
        stat_fn="mean_diff",
        seed=seed,
    )
    m4_non_inf = m4_boot["ci_low"] >= -0.02
    m4_regressed = (m4_boot["estimate"] < -0.02) or (
        m4_boot["ci_high"] < 0.0 and m4_mcnemar["p_value_regression_one_sided"] <= 0.05
    )
    m4_pass = not m4_regressed

    # Per-rung secondary p-values for BH-FDR multiplicity control
    rung_buckets: dict[int, list[tuple[bool, bool]]] = {}
    for (_tid, rung, _conc), c_ok, r_ok in zip(common_keys, lc_cand_vec, lc_ref_vec):
        rung_buckets.setdefault(rung, []).append((c_ok, r_ok))
    secondary_pvals: dict[str, float] = {
        "m1_exec_pass_at_1": m1_mcnemar["p_value_regression_one_sided"],
        "m2_schema_adherence": m2_mcnemar["p_value_regression_one_sided"],
        "m4_longctx_overall": m4_mcnemar["p_value_regression_one_sided"],
    }
    for rung, pairs in sorted(rung_buckets.items()):
        sub_mc = exact_mcnemar_two_sided([p[0] for p in pairs], [p[1] for p in pairs])
        secondary_pvals[f"longctx_rung_{rung}"] = sub_mc["p_value_regression_one_sided"]

    # 5. End-to-End Task Goodput / Wall-Time Efficiency
    m5_ratio = paired_bootstrap_ci(
        [float(x["cand_wall_s"]) for x in walltime_pairs],
        [float(x["ref_wall_s"]) for x in walltime_pairs],
        stat_fn="exp_mean_log_ratio",
        seed=seed,
    )
    secondary_pvals["m5_walltime_efficiency"] = m5_ratio["p_value_regression"]
    m5_non_inf = m5_ratio["ci_low"] >= 0.97
    m5_regressed = (m5_ratio["estimate"] < 0.97) or (
        m5_ratio["ci_high"] < 1.0 and m5_ratio["p_value_regression"] <= 0.05
    )
    m5_pass = not m5_regressed

    bh_fdr = benjamini_hochberg_fdr(secondary_pvals, q=fdr_q)
    any_fdr_regression = any(v["fdr_significant_regression"] for v in bh_fdr.values())

    # Unadjusted Hard Safety & Correctness Gates (fail-closed on missing/None; single violation = instant NO_GO)
    hard_checks = {
        "zero_new_xids": _require_zero_invariant(hard_invariants, "new_xids"),
        "zero_cross_agent_leaks": _require_zero_invariant(hard_invariants, "cross_agent_leaks"),
        "zero_nonfinite": _require_zero_invariant(hard_invariants, "nonfinite"),
        "zero_sm89_disallowed_spills": _require_zero_invariant(hard_invariants, "sm89_disallowed_spills"),
        "zero_banned_tokens": _require_zero_invariant(hard_invariants, "banned_tokens"),
        "zero_dropped_usage_rows": _require_zero_invariant(hard_invariants, "dropped_usage_rows"),
        "zero_thinking_collapse_loops": collapse_cnt == 0,
        "zero_missing_dataset_cache": _require_zero_invariant(hard_invariants, "missing_dataset_cache"),
    }
    hard_ok = all(hard_checks.values())
    all_metrics_ok = m1_pass and m2_pass and m3_pass and m4_pass and m5_pass and (not any_fdr_regression)
    verdict = "PASS" if (hard_ok and all_metrics_ok) else "NO_GO"

    return {
        "verdict": verdict,
        "hard_invariants_unadjusted": hard_checks,
        "metrics": {
            "executed_pass_at_1": {
                **m1_mcnemar,
                "bootstrap_diff_ci": m1_boot,
                "non_inferiority_proven": m1_non_inf,
                "passed": m1_pass,
            },
            "strict_tool_json_adherence": {
                **m2_mcnemar,
                "cand_wilson_ci_low": w_lo,
                "cand_wilson_ci_high": w_hi,
                "passed": m2_pass,
            },
            "thinking_budget_stability": {
                "ratio_bootstrap_ci": m3_ratio_ci,
                "finish_reason_stop_rate": stop_rate,
                "collapse_count": collapse_cnt,
                "passed": m3_pass,
            },
            "long_context_retrieval": {
                **m4_mcnemar,
                "common_intersection_count": len(common_keys),
                "dropped_cand_only": len(cand_by_key) - len(common_keys),
                "dropped_ref_only": len(ref_by_key) - len(common_keys),
                "bootstrap_diff_ci": m4_boot,
                "non_inferiority_proven": m4_non_inf,
                "passed": m4_pass,
            },
            "task_goodput_efficiency": {
                **m5_ratio,
                "non_inferiority_proven": m5_non_inf,
                "passed": m5_pass,
            },
        },
        "bh_fdr_q05": bh_fdr,
    }
def wilson_ci(successes: int, total: int) -> dict[str, float]:
    """Wilson score 95% confidence interval returning estimate and bounds."""
    if total <= 0:
        return {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "successes": 0, "total": 0}
    lo, hi, _hw = wilson_ci_95(int(successes), int(total))
    est = int(successes) / int(total)
    return {
        "estimate": float(est),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "successes": int(successes),
        "total": int(total),
    }


def clustered_se_mean(values: Sequence[float], cluster_ids: Sequence[Any]) -> dict[str, Any]:
    """Liang-Zeger cluster-robust standard error of the sample mean (for epochs>1 / multi-turn)."""
    if len(values) != len(cluster_ids) or not values:
        raise ValueError("clustered_se_mean requires equal non-empty values and cluster_ids")
    n_obs = len(values)
    vals = [float(v) for v in values]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("clustered_se_mean received non-finite value")
    mean = math.fsum(vals) / n_obs

    clusters: dict[Any, list[float]] = {}
    for v, cid in zip(vals, cluster_ids):
        clusters.setdefault(cid, []).append(v)

    g = len(clusters)
    if g <= 1:
        return {
            "mean": mean,
            "se": 0.0,
            "ci_low": mean,
            "ci_high": mean,
            "n_obs": n_obs,
            "n_clusters": g,
        }

    sum_u2 = math.fsum((math.fsum(c_vals) - len(c_vals) * mean) ** 2 for c_vals in clusters.values())
    var_mean = (g / (g - 1)) * (sum_u2 / (n_obs * n_obs))
    se = math.sqrt(max(0.0, var_mean))
    z = 1.959963984540054
    return {
        "mean": mean,
        "se": se,
        "ci_low": mean - z * se,
        "ci_high": mean + z * se,
        "n_obs": n_obs,
        "n_clusters": g,
    }


def cluster_bootstrap_ci(
    values: Sequence[float],
    cluster_ids: Sequence[Any],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Cluster-level bootstrap confidence interval (resampling whole item/session clusters)."""
    if len(values) != len(cluster_ids) or not values:
        raise ValueError("cluster_bootstrap_ci requires equal non-empty values and cluster_ids")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    vals = [float(v) for v in values]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("cluster_bootstrap_ci received non-finite value")

    sums: dict[Any, float] = {}
    counts: dict[Any, int] = {}
    for v, cid in zip(vals, cluster_ids):
        sums[cid] = sums.get(cid, 0.0) + v
        counts[cid] = counts.get(cid, 0) + 1
    cluster_stats = [(sums[cid], counts[cid]) for cid in sums]
    g = len(cluster_stats)
    n_obs = len(vals)
    est = math.fsum(vals) / n_obs

    rng = random.Random(seed)
    reps: list[float] = []
    for _ in range(n_resamples):
        drawn = rng.choices(cluster_stats, k=g)
        tot_s = math.fsum(s for s, _ in drawn)
        tot_n = sum(n for _, n in drawn)
        reps.append(tot_s / max(1, tot_n))
    reps_sorted = sorted(reps)
    rep_mean = math.fsum(reps_sorted) / n_resamples
    boot_var = math.fsum((r - rep_mean) ** 2 for r in reps_sorted) / max(1, n_resamples - 1)
    return {
        "mean": est,
        "se": math.sqrt(max(0.0, boot_var)),
        "ci_low": _percentile(reps_sorted, alpha / 2.0),
        "ci_high": _percentile(reps_sorted, 1.0 - alpha / 2.0),
        "n_obs": n_obs,
        "n_clusters": g,
        "n_resamples": n_resamples,
    }


def pass_hat_k(c: int, n: int, k: int) -> float:
    """Unbiased combinatorial Pass^k: P(all k sampled trials pass) = C(c, k) / C(n, k)."""
    if n < 1 or k < 1 or k > n or c < 0 or c > n:
        raise ValueError(f"Invalid parameters for pass_hat_k: c={c}, n={n}, k={k}")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def pass_at_k(c: int, n: int, k: int) -> float:
    """Unbiased combinatorial pass@k: P(at least 1 of k sampled trials passes) = 1 - C(n-c, k) / C(n, k)."""
    if n < 1 or k < 1 or k > n or c < 0 or c > n:
        raise ValueError(f"Invalid parameters for pass_at_k: c={c}, n={n}, k={k}")
    if (n - c) < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def rmsce(
    confidences: Sequence[float],
    outcomes: Sequence[bool | int | float],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Equal-mass binned Root Mean Squared Calibration Error (RMSCE) for HLE confidence calibration."""
    if len(confidences) != len(outcomes) or not confidences:
        raise ValueError("rmsce requires equal non-empty confidences and outcomes")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    pairs: list[tuple[float, float]] = []
    for p_raw, y_raw in zip(confidences, outcomes):
        p = float(p_raw)
        y = (1.0 if y_raw else 0.0) if isinstance(y_raw, bool) else float(y_raw)
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"Confidence must be finite in [0.0, 1.0], got {p_raw!r}")
        if not math.isfinite(y) or y < 0.0 or y > 1.0:
            raise ValueError(f"Outcome must be finite in [0.0, 1.0], got {y_raw!r}")
        pairs.append((p, y))

    pairs.sort(key=lambda xy: xy[0])
    n_obs = len(pairs)
    m_bins = min(n_bins, n_obs)
    base, rem = divmod(n_obs, m_bins)

    idx = 0
    weighted_sq = 0.0
    weighted_abs = 0.0
    for b in range(m_bins):
        size = base + (1 if b < rem else 0)
        chunk = pairs[idx : idx + size]
        idx += size
        mean_p = math.fsum(p for p, _ in chunk) / size
        mean_y = math.fsum(y for _, y in chunk) / size
        diff = abs(mean_y - mean_p)
        weight = size / n_obs
        weighted_sq += weight * (diff * diff)
        weighted_abs += weight * diff

    return {
        "rmsce": math.sqrt(weighted_sq),
        "ece": weighted_abs,
        "n_obs": n_obs,
        "n_bins": m_bins,
        "mean_confidence": math.fsum(p for p, _ in pairs) / n_obs,
        "accuracy": math.fsum(y for _, y in pairs) / n_obs,
    }
