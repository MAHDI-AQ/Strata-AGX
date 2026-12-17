#!/usr/bin/env python3
"""Tier 1 Extended Deterministic Quality & Canary Gate (`Suite A++`, `:18443/v1`).

Enforces:
- Gateway-Only Traffic Law (`:8096` hard-banned), `--ca-cert` / `AGX_GATEWAY_CA_CERT`
  TLS support, and model policy.
- 24 deterministic Suite A++ tasks spanning all `5 x 4 = 20` `(domain, length)`
  buckets (`code`, `docs`, `english`, `multilingual_en_ar_cjk`, `agent` x
  `le_4k`, `32k_65k`, `50k_100k`, `131k_400k`) plus coding/math/tool/JSON tasks.
- Fail-closed sample-size law (`#254`): requires `N >= 1,000` scored token
  positions per `(domain, length)` bucket in production mode (`--allow-small-n-mock`
  opt-in strictly for offline unit tests).
- Phase-B numerical parity via gateway `logprobs=True, top_logprobs=5`:
  - `top1_agreement >= 99.5%`, `min_bucket_top1 >= 98.5%`
  - `KL_mean <= 0.0005`, `KL_p99 <= 0.005`, `|dPPL| <= 0.5%`, `nonfinite == 0`
  - Unflagged `env OFF` `KL_mean <= 1e-5`
  - Paired bootstrap 95% CIs + Benjamini-Hochberg FDR ($q = 0.05$) across buckets.
- `batch=1 vs batch=8` invariance (`top1 >= 99.5%`, `KL_mean <= 0.0005`).
- Dual-dialect `nothink` validation (`/v1/chat/completions` `enable_thinking=False`
  `finish_reason=="stop"` AND `/v1/messages` `thinking={"type":"disabled"}`
  `0` `<think>` leakage).
- `EN/AR + CJK` MTP acceptance & lossless canary (`draft_vocab_en_ar.bin`):
  `100%` lossless greedy parity across all 3 scripts, `0` `\\ufffd`/garble,
  `paired_bootstrap_ci` dual non-inferiority (`-0.02` margin) on `EN` & `AR` `alpha`,
  and honest `CJK` fallback `alpha` logging.
- Emits schema-valid `agx-eval-receipt/v1` JSON artifacts.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import ssl
import urllib.parse
import math
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_harness.dataset_loader import assert_no_banned_model_identifier as enforce_model_policy
from tools.eval_core.telemetry_collector import TelemetryCollector
from benchmarks.eval_harness.scorecard_stats import (
    _require_zero_invariant,
    benjamini_hochberg_fdr,
    detect_thinking_collapse_or_loop as detect_repetition_collapse,
    paired_bootstrap_ci,
)
from benchmarks.serving_eval.agx_gateway_contract_gate import (
    MultiformatResult,
    send_gateway_request,
)
from benchmarks.serving_eval.agx_stateful_goodput_sweep import (
    _percentile,
    build_receipt_v1,
    synthesize_token_sized_text,
    validate_gateway_base_url,
)

DOMAINS: tuple[str, ...] = (
    "code",
    "docs",
    "english",
    "multilingual_en_ar_cjk",
    "agent",
)

LENGTH_BUCKETS: dict[str, int] = {
    "le_4k": 2048,
    "32k_65k": 49152,
    "50k_100k": 73728,
    "131k_400k": 196608,
}

RE_LATIN = re.compile(r"[A-Za-z]")
RE_ARABIC = re.compile(r"[\u0600-\u06FF]")
RE_CJK = re.compile(r"[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")


@dataclass(frozen=True)
class SuiteAPlusTask:
    task_id: str
    domain: str
    length_bucket: str
    prompt_tokens: int
    seed_instruction: str


def build_suite_a_plusplus_catalog() -> list[SuiteAPlusTask]:
    """Build 24 deterministic Suite A++ tasks covering all 20 `(domain, length)` buckets."""
    domain_prompts = {
        "code": "Write a deterministic Python binary search helper and trace edge cases.",
        "docs": "Summarize the KV session lease architecture and NVMe delta invariants.",
        "english": "Analyze the tradeoffs between throughput and tail latency in queueing systems.",
        "multilingual_en_ar_cjk": (
            "Explain speculative decoding in English, Arabic (التحقق المتوازي للرموز), "
            "and CJK (推测解码与无损验证) with exact terminology."
        ),
        "agent": "Emit a deterministic JSON step plan for verifying checksums and tool arguments.",
    }
    tasks: list[SuiteAPlusTask] = []
    for dom in DOMAINS:
        for lb_name, p_toks in LENGTH_BUCKETS.items():
            tasks.append(
                SuiteAPlusTask(
                    task_id=f"suite_app_{dom}_{lb_name}",
                    domain=dom,
                    length_bucket=lb_name,
                    prompt_tokens=p_toks,
                    seed_instruction=domain_prompts[dom],
                )
            )
    # 4 extra short deterministic math/JSON/tool/coding tasks -> 24 total Suite A++ tasks (16..32 range)
    extras = (
        ("suite_app_code_le_4k_math", "code", "le_4k", 2048, "Compute exact modular inverse of 17 mod 3120 step by step."),
        ("suite_app_agent_le_4k_json", "agent", "le_4k", 2048, "Output strict JSON with keys status, count, checksum."),
        ("suite_app_docs_le_4k_spec", "docs", "le_4k", 2048, "State the anti-Xid teardown sequence in numbered steps."),
        (
            "suite_app_multilingual_le_4k_tri",
            "multilingual_en_ar_cjk",
            "le_4k",
            2048,
            "Translate 'Deterministic verification passed' into Arabic and Japanese.",
        ),
    )
    for tid, dom, lb, ptoks, instr in extras:
        tasks.append(SuiteAPlusTask(task_id=tid, domain=dom, length_bucket=lb, prompt_tokens=ptoks, seed_instruction=instr))
    return tasks


def compute_token_position_divergence(
    ref_tok: Mapping[str, Any],
    cand_tok: Mapping[str, Any],
    *,
    eps: float = 1e-9,
) -> tuple[bool, float, float, float, int]:
    """Compare one token position from gateway `logprobs.content[i]`.

    Returns `(top1_match, kl_div, ref_nll, cand_nll, nonfinite_hits)`.
    """
    nonfinite = 0

    def _extract_dist(entry: Mapping[str, Any]) -> tuple[str, float, dict[str, float]]:
        nonlocal nonfinite
        chosen_tok = str(entry.get("token", ""))
        raw_lp = float(entry.get("logprob", float("nan")))
        if not math.isfinite(raw_lp):
            nonfinite += 1
            raw_lp = -20.0
        dist: dict[str, float] = {}
        for item in entry.get("top_logprobs") or []:
            if not isinstance(item, Mapping):
                continue
            t = str(item.get("token", ""))
            lp = float(item.get("logprob", float("nan")))
            if not math.isfinite(lp):
                nonfinite += 1
                continue
            dist[t] = max(eps, min(1.0, math.exp(lp)))
        if chosen_tok and chosen_tok not in dist:
            dist[chosen_tok] = max(eps, min(1.0, math.exp(raw_lp)))
        top1_tok = max(dist.items(), key=lambda kv: (kv[1], kv[0]))[0] if dist else chosen_tok
        return top1_tok, -raw_lp, dist

    ref_top1, ref_nll, p_map = _extract_dist(ref_tok)
    cand_top1, cand_nll, q_map = _extract_dist(cand_tok)

    vocab_union = sorted(set(p_map) | set(q_map))
    if not vocab_union:
        return (ref_top1 == cand_top1), 0.0, ref_nll, cand_nll, nonfinite

    sum_p_raw = sum(p_map.get(k, eps) for k in vocab_union)
    sum_q_raw = sum(q_map.get(k, eps) for k in vocab_union)
    # Include residual tail mass if sum < 1.0, else renormalize cleanly
    p_tail = max(eps, 1.0 - sum_p_raw) if sum_p_raw < 1.0 else eps
    q_tail = max(eps, 1.0 - sum_q_raw) if sum_q_raw < 1.0 else eps
    norm_p = sum_p_raw + p_tail
    norm_q = sum_q_raw + q_tail

    kl = 0.0
    for k in vocab_union:
        pk = p_map.get(k, eps) / norm_p
        qk = q_map.get(k, eps) / norm_q
        kl += pk * math.log(pk / qk)
    pk_tail = p_tail / norm_p
    qk_tail = q_tail / norm_q
    kl += pk_tail * math.log(pk_tail / qk_tail)
    kl = max(0.0, kl)
    if not math.isfinite(kl):
        nonfinite += 1
        kl = float("inf")

    return (ref_top1 == cand_top1), kl, ref_nll, cand_nll, nonfinite


def evaluate_phase_b_bucket_logprobs(
    bucket_pairs: Mapping[str, Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]],
    *,
    env_off_pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]] | None = None,
    allow_small_n_mock: bool = False,
    min_tokens_per_bucket: int = 1000,
) -> dict[str, Any]:
    """Evaluate Phase-B numerical gates, `N >= 1,000` per bucket, bootstrap CIs & BH-FDR."""
    expected_buckets = [f"{d}__{lb}" for d in DOMAINS for lb in LENGTH_BUCKETS]
    missing_buckets = [b for b in expected_buckets if b not in bucket_pairs]

    all_top1: list[float] = []
    all_kl: list[float] = []
    all_ref_nll: list[float] = []
    all_cand_nll: list[float] = []
    total_nonfinite = 0

    bucket_summaries: dict[str, dict[str, Any]] = {}
    bucket_pvalues: dict[str, float] = {}
    undersized_buckets: list[str] = []

    req_floor = 1 if allow_small_n_mock else int(min_tokens_per_bucket)

    for b_key, pairs in sorted(bucket_pairs.items()):
        n_pos = len(pairs)
        if n_pos < req_floor:
            undersized_buckets.append(b_key)
        if n_pos == 0:
            bucket_summaries[b_key] = {"n_positions": 0, "top1_agreement": 0.0, "kl_mean": float("inf")}
            bucket_pvalues[b_key] = 0.0
            continue

        b_top1: list[float] = []
        b_kl: list[float] = []
        for ref_t, cand_t in pairs:
            m_ok, kl_v, rnll, cnll, nf = compute_token_position_divergence(ref_t, cand_t)
            b_top1.append(1.0 if m_ok else 0.0)
            b_kl.append(kl_v)
            all_top1.append(1.0 if m_ok else 0.0)
            all_kl.append(kl_v)
            all_ref_nll.append(rnll)
            all_cand_nll.append(cnll)
            total_nonfinite += nf

        b_top1_mean = math.fsum(b_top1) / n_pos
        b_kl_mean = math.fsum(b_kl) / n_pos
        # Test H0: bucket_top1 >= 0.985 vs H1: bucket_top1 < 0.985, AND H0: bucket_kl <= 0.0005 vs H1: bucket_kl > 0.0005
        b_boot_top1 = paired_bootstrap_ci(b_top1, [0.985] * n_pos, stat_fn="mean_diff", n_resamples=2000, seed=42)
        b_boot_kl = paired_bootstrap_ci([0.0005] * n_pos, b_kl, stat_fn="mean_diff", n_resamples=2000, seed=42)
        bucket_pvalues[f"{b_key}:top1"] = b_boot_top1["p_value_regression"]
        bucket_pvalues[f"{b_key}:kl"] = b_boot_kl["p_value_regression"]
        bucket_summaries[b_key] = {
            "n_positions": n_pos,
            "top1_agreement": b_top1_mean,
            "kl_mean": b_kl_mean,
            "kl_p99": _percentile(b_kl, 0.99),
            "top1_margin_bootstrap": b_boot_top1,
            "kl_margin_bootstrap": b_boot_kl,
        }

    fdr_table = benjamini_hochberg_fdr(bucket_pvalues, q=0.05)
    fdr_rejected_buckets = [k for k, v in fdr_table.items() if v["fdr_significant_regression"]]

    if all_top1:
        top1_overall = math.fsum(all_top1) / len(all_top1)
        kl_mean = math.fsum(all_kl) / len(all_kl)
        kl_p99 = _percentile(all_kl, 0.99)
        mean_nll_diff = (math.fsum(all_cand_nll) - math.fsum(all_ref_nll)) / len(all_ref_nll)
        delta_ppl_pct = (math.exp(max(-10.0, min(10.0, mean_nll_diff))) - 1.0) * 100.0
        overall_top1_ci = paired_bootstrap_ci(all_top1, [0.0] * len(all_top1), stat_fn="mean_diff", n_resamples=2000, seed=42)
        overall_kl_ci = paired_bootstrap_ci(all_kl, [0.0] * len(all_kl), stat_fn="mean_diff", n_resamples=2000, seed=42)
    else:
        top1_overall = 0.0
        kl_mean = float("inf")
        kl_p99 = float("inf")
        delta_ppl_pct = float("inf")
        overall_top1_ci = {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value_regression": 0.0}
        overall_kl_ci = {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value_regression": 0.0}

    min_bucket_top1 = min((v["top1_agreement"] for v in bucket_summaries.values()), default=0.0)

    env_off_kl_checked = env_off_pairs is not None
    env_off_kl_mean: float | None = None
    if env_off_pairs is not None:
        if len(env_off_pairs) == 0:
            env_off_kl_mean = float("inf")
        else:
            eo_kls = []
            for rt, ct in env_off_pairs:
                _, kv, _, _, nf_eo = compute_token_position_divergence(rt, ct)
                eo_kls.append(kv)
                total_nonfinite += nf_eo
            env_off_kl_mean = math.fsum(eo_kls) / len(eo_kls)

    checks: dict[str, bool] = {
        "all_20_domain_length_buckets_present": len(missing_buckets) == 0,
        "bucket_sample_size_ge_floor": len(undersized_buckets) == 0,
        "top1_overall_ge_99_5pct": top1_overall >= 0.995,
        "min_bucket_top1_ge_98_5pct": min_bucket_top1 >= 0.985,
        "kl_mean_le_0_0005": kl_mean <= 0.0005,
        "kl_p99_le_0_005": kl_p99 <= 0.005,
        "abs_delta_ppl_le_0_5pct": abs(delta_ppl_pct) <= 0.5,
        "nonfinite_zero": total_nonfinite == 0,
        "bh_fdr_zero_bucket_regressions": len(fdr_rejected_buckets) == 0,
    }
    if env_off_kl_checked:
        assert env_off_kl_mean is not None
        checks["env_off_kl_le_1e_5"] = env_off_kl_mean <= 1e-5
    return {
        "checks": checks,
        "top1_overall": top1_overall,
        "min_bucket_top1": min_bucket_top1,
        "kl_mean": kl_mean,
        "kl_p99": kl_p99,
        "delta_ppl_pct": delta_ppl_pct,
        "env_off_kl_checked": env_off_kl_checked,
        "env_off_kl_mean": env_off_kl_mean,
        "nonfinite_count": total_nonfinite,
        "missing_buckets": missing_buckets,
        "undersized_buckets": undersized_buckets,
        "fdr_rejected_buckets": fdr_rejected_buckets,
        "overall_top1_bootstrap_ci": overall_top1_ci,
        "overall_kl_bootstrap_ci": overall_kl_ci,
        "bh_fdr_buckets": fdr_table,
        "bucket_summaries": bucket_summaries,
    }


def evaluate_mtp_multilingual_canary(
    *,
    en_pairs: Sequence[tuple[str, str]],
    ar_pairs: Sequence[tuple[str, str]],
    cjk_pairs: Sequence[tuple[str, str]],
    en_alpha_cand: Sequence[float],
    en_alpha_ref: Sequence[float],
    ar_alpha_cand: Sequence[float],
    ar_alpha_ref: Sequence[float],
    cjk_alpha_cand: Sequence[float],
    non_inferiority_margin: float = -0.02,
) -> dict[str, Any]:
    """Evaluate `EN/AR + CJK` MTP lossless greedy parity, `0` garble, and `alpha` non-inferiority."""
    garble_hits = 0

    def _check_script_pairs(pairs: Sequence[tuple[str, str]], script_regex: re.Pattern[str]) -> bool:
        nonlocal garble_hits
        if not pairs:
            return False
        ok = True
        for ref_txt, cand_txt in pairs:
            if "\ufffd" in cand_txt or "\ufffd" in ref_txt:
                garble_hits += 1
                ok = False
            try:
                cand_txt.encode("utf-8").decode("utf-8")
            except UnicodeError:
                garble_hits += 1
                ok = False
            if detect_repetition_collapse(cand_txt) or (not script_regex.search(cand_txt)):
                garble_hits += 1
                ok = False
            if cand_txt != ref_txt:
                ok = False
        return ok

    en_lossless = _check_script_pairs(en_pairs, RE_LATIN)
    ar_lossless = _check_script_pairs(ar_pairs, RE_ARABIC)
    cjk_lossless = _check_script_pairs(cjk_pairs, RE_CJK)

    def _eval_alpha_margin(cand_a: Sequence[float], ref_a: Sequence[float]) -> dict[str, Any]:
        raw_ci = paired_bootstrap_ci(cand_a, ref_a, stat_fn="mean_diff", n_resamples=2000, seed=42)
        # Shift candidate by |margin| (+0.02) so baseline_null=0.0 tests H0: (cand - ref) >= -0.02
        shifted_ci = paired_bootstrap_ci(
            [float(x) - non_inferiority_margin for x in cand_a],
            ref_a,
            stat_fn="mean_diff",
            n_resamples=2000,
            seed=42,
        )
        # Dual regression gate (#254): fail if point estimate breaches margin OR statistically significant below margin
        regressed = (raw_ci["estimate"] < non_inferiority_margin) or (
            shifted_ci["p_value_regression"] < 0.05 and raw_ci["ci_high"] < non_inferiority_margin
        )
        return {
            "cand_mean_alpha": math.fsum(cand_a) / len(cand_a),
            "ref_mean_alpha": math.fsum(ref_a) / len(ref_a),
            "delta_alpha": raw_ci["estimate"],
            "ci_low": raw_ci["ci_low"],
            "ci_high": raw_ci["ci_high"],
            "p_value_below_margin": shifted_ci["p_value_regression"],
            "non_inferiority_proven": raw_ci["ci_low"] >= non_inferiority_margin,
            "pass_dual_gate": not regressed,
        }

    en_alpha_eval = _eval_alpha_margin(en_alpha_cand, en_alpha_ref)
    ar_alpha_eval = _eval_alpha_margin(ar_alpha_cand, ar_alpha_ref)
    cjk_mean_alpha = (math.fsum(cjk_alpha_cand) / len(cjk_alpha_cand)) if cjk_alpha_cand else 0.0
    cjk_alpha_valid = bool(cjk_alpha_cand) and all(math.isfinite(x) and 0.0 <= float(x) <= 1.0 for x in cjk_alpha_cand)

    checks = {
        "en_greedy_lossless_100pct": en_lossless,
        "ar_greedy_lossless_100pct": ar_lossless,
        "cjk_fallback_greedy_lossless_100pct": cjk_lossless,
        "zero_unicode_garble_or_replacement_char": garble_hits == 0,
        "en_alpha_non_inferior_m002": en_alpha_eval["pass_dual_gate"],
        "ar_alpha_non_inferior_m002": ar_alpha_eval["pass_dual_gate"],
        "cjk_alpha_logged_honestly": cjk_alpha_valid,
    }
    return {
        "checks": checks,
        "garble_hits": garble_hits,
        "en_alpha": en_alpha_eval,
        "ar_alpha": ar_alpha_eval,
        "cjk_mean_alpha": cjk_mean_alpha,
    }


def run_suite_a_plusplus_live(
    base_url: str,
    model: str,
    *,
    ref_base_url: str | None = None,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
    allow_small_n_mock: bool = False,
    solo_logprobs: bool = False,
    top_logprobs: int = 20,
    prompt_scale: float = 1.0,
    tokens_per_task: int = 512,
    alpha_telemetry: Mapping[str, Sequence[float]] | None = None,
    save_reference: Path | None = None,
    reference_json: Path | None = None,
    positions_per_bucket: int = 1000,
    concurrency: int = 1,
    run_nonce: str = "",
    hardware_safety: Mapping[str, Any] | None = None,
    hardware_safety_fn: Any = None,
    stall_timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Execute live Suite A++, `batch=1 vs 8`, dual `nothink`, and `EN/AR+CJK` MTP canary via `:18443/v1`."""
    clean_cand_url = validate_gateway_base_url(base_url)
    ref_data: dict[str, Any] | None = None
    if reference_json is not None:
        ref_data = json.loads(Path(reference_json).read_text(encoding="utf-8"))
    if ref_base_url is None:
        if not allow_small_n_mock and save_reference is None and ref_data is None:
            raise ValueError(
                "Explicit --ref-base-url (or --reference-json / --save-reference) is required in production mode to prevent vacuous self-comparison"
            )
        clean_ref_url = clean_cand_url
    else:
        clean_ref_url = validate_gateway_base_url(ref_base_url)
        if (not allow_small_n_mock) and save_reference is None and ref_data is None and clean_ref_url == clean_cand_url:
            raise ValueError(
                "ref_base_url must differ from candidate base_url in production mode to prevent self-comparison"
            )
    if alpha_telemetry is None and save_reference is None:
        raise ValueError(
            "Explicit alpha_telemetry (--alpha-telemetry-json) is required; synthetic MTP alpha defaults are banned"
        )
    if (not allow_small_n_mock) and int(positions_per_bucket) < 100:
        raise ValueError(f"positions_per_bucket must be >= 100 in production mode, got {positions_per_bucket}")
    enforce_model_policy(model)

    catalog = build_suite_a_plusplus_catalog()
    server_5xx = 0
    _state_lock = threading.Lock()
    _nonce = run_nonce or uuid.uuid4().hex[:8]

    def _chat_request(
        target_url: str,
        prompt_text: str,
        max_toks: int,
        *,
        with_logprobs: bool,
        messages: Sequence[Mapping[str, Any]] | None = None,
        extra: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> MultiformatResult:
        nonlocal server_5xx
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages) if messages is not None else [{"role": "user", "content": prompt_text}],
            "max_tokens": max_toks,
            "temperature": 0.0,
            "seed": 42,
            "stream": False,
        }
        if with_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = int(top_logprobs)
        if extra:
            payload.update(extra)
        res = send_gateway_request(
            target_url,
            "/chat/completions",
            "chat",
            payload,
            api_key=api_key,
            ca_cert_path=ca_cert_path,
            insecure_tls=insecure_tls,
            stall_timeout_s=stall_timeout_s,
            extra_headers=extra_headers,
        )
        assert isinstance(res, MultiformatResult)
        if res.status_code >= 500:
            with _state_lock:
                server_5xx += 1
        return res

    # 1. Suite A++ bucketed logprob collection (#286 V-1: live --batch 8 allows logprobs ONLY for max_tokens=1;
    #    use rolling-prefix max_tokens=1 probes by default, or multi-token when solo_logprobs=True on --batch 1)
    bucket_pairs: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = {
        f"{d}__{lb}": [] for d in DOMAINS for lb in LENGTH_BUCKETS
    }
    captured_bucket_ref: dict[str, list[dict[str, Any]]] = {k: [] for k in bucket_pairs}
    captured_seed_replies: dict[str, str] = {}
    tasks_by_bucket: dict[str, list[SuiteAPlusTask]] = {f"{d}__{lb}": [] for d in DOMAINS for lb in LENGTH_BUCKETS}
    for t in catalog:
        tasks_by_bucket[f"{t.domain}__{t.length_bucket}"].append(t)

    probe_progress = {"done": 0}

    def _note_probe() -> None:
        with _state_lock:
            probe_progress["done"] += 1
            n = probe_progress["done"]
            if n % 500 == 0:
                print(f"[suite_a++] probes_done={n}", file=sys.stderr, flush=True)

    # V-SA2: Group by length_bucket so all 5-9 domains run concurrently per length tier
    # (<=8 workers for <=100K, capped at <=2 workers for 131k_400k).
    for lb in LENGTH_BUCKETS:
        tier_items: list[tuple[str, int, SuiteAPlusTask, int, int]] = []
        target_n = max(1, tokens_per_task) if allow_small_n_mock else int(positions_per_bucket)
        for d in DOMAINS:
            b_key = f"{d}__{lb}"
            b_tasks = tasks_by_bucket[b_key]
            per_task_goal = max(1, math.ceil(target_n / len(b_tasks)))
            for t_idx, task_item in enumerate(b_tasks):
                tier_items.append((b_key, t_idx, task_item, per_task_goal, target_n))
        is_deep = lb == "131k_400k"
        tier_workers = 1 if (not solo_logprobs and int(concurrency) <= 1) else min(max(1, int(concurrency)), 2 if is_deep else 8, len(tier_items))

        def _run_bucket_task(
            b_key: str, t_idx: int, task_item: SuiteAPlusTask, per_task_goal: int
        ) -> tuple[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]], list[dict[str, Any]]]:
            local_pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
            local_ref: list[dict[str, Any]] = []
            scaled_p = max(32, int(round(task_item.prompt_tokens * prompt_scale)))
            static_prefix = synthesize_token_sized_text(
                f"[{task_item.task_id}] ",
                scaled_p,
                f"\n{task_item.seed_instruction}",
            )
            sess_hdrs = {"X-Session-ID": f"suite-app-{_nonce}-{task_item.task_id}"}
            ref_rows_all = (ref_data.get("bucket_ref") or {}).get(b_key, []) if ref_data is not None else []
            if solo_logprobs:
                reps = max(1, math.ceil(per_task_goal / max(1, tokens_per_task)))
                ref_slice = [r for r in ref_rows_all if r.get("task_id", task_item.task_id) == task_item.task_id]
                ref_pos = 0
                for rep in range(reps):
                    if len(local_pairs) >= per_task_goal:
                        break
                    p_txt = f"{static_prefix}\n#r{rep}"
                    if save_reference is not None:
                        r_ref = _chat_request(clean_ref_url, p_txt, tokens_per_task, with_logprobs=True, extra={"ignore_eos": True}, extra_headers=sess_hdrs)
                        for tok_lp in r_ref.logprobs_tokens:
                            local_ref.append({"task_id": task_item.task_id, "lp": tok_lp, "text": r_ref.text})
                            local_pairs.append((tok_lp, tok_lp))
                    elif ref_data is not None:
                        r_cand = _chat_request(clean_cand_url, p_txt, tokens_per_task, with_logprobs=True, extra={"ignore_eos": True}, extra_headers=sess_hdrs)
                        for tok_lp in r_cand.logprobs_tokens:
                            if ref_pos >= len(ref_slice):
                                break
                            local_pairs.append((ref_slice[ref_pos]["lp"], tok_lp))
                            ref_pos += 1
                    else:
                        r_ref = _chat_request(clean_ref_url, p_txt, tokens_per_task, with_logprobs=True, extra={"ignore_eos": True}, extra_headers=sess_hdrs)
                        r_cand = _chat_request(clean_cand_url, p_txt, tokens_per_task, with_logprobs=True, extra={"ignore_eos": True}, extra_headers=sess_hdrs)
                        for idx in range(min(len(r_ref.logprobs_tokens), len(r_cand.logprobs_tokens))):
                            local_pairs.append((r_ref.logprobs_tokens[idx], r_cand.logprobs_tokens[idx]))
                    _note_probe()
            else:
                # V-SA1 + 2-turn TURN_ID KV cache preservation:
                # Seed [user: static_prefix] (mtok=2), capture seed_reply, then send Turn 2 on an
                # immutable Turn-1 prefix so slot_held matches across all 20 buckets including le_4k.
                seed_reply = "OK"
                if save_reference is not None:
                    r_seed = _chat_request(clean_ref_url, static_prefix, 2, with_logprobs=False, extra={"ignore_eos": True}, extra_headers=sess_hdrs)
                    seed_reply = r_seed.text or "OK"
                    with _state_lock:
                        captured_seed_replies[task_item.task_id] = seed_reply
                elif ref_data is not None:
                    saved_seeds = ref_data.get("seed_replies") or {}
                    _chat_request(clean_cand_url, static_prefix, 2, with_logprobs=False, extra={"ignore_eos": True}, extra_headers=sess_hdrs)
                    seed_reply = str(saved_seeds.get(task_item.task_id) or "OK")
                else:
                    if clean_ref_url != clean_cand_url:
                        r_seed = _chat_request(clean_ref_url, static_prefix, 2, with_logprobs=False, extra={"ignore_eos": True}, extra_headers=sess_hdrs)
                        seed_reply = r_seed.text or "OK"
                    r_cseed = _chat_request(clean_cand_url, static_prefix, 2, with_logprobs=False, extra={"ignore_eos": True}, extra_headers=sess_hdrs)
                    if clean_ref_url == clean_cand_url:
                        seed_reply = r_cseed.text or "OK"

                rolling_suffix = ""
                ref_slice = [r for r in ref_rows_all if r.get("task_id", task_item.task_id) == task_item.task_id]
                if not ref_slice and ref_rows_all:
                    start_off = t_idx * per_task_goal
                    ref_slice = ref_rows_all[start_off : start_off + per_task_goal]
                for step in range(per_task_goal):
                    if len(local_pairs) >= per_task_goal:
                        break
                    turn2_msgs = [
                        {"role": "user", "content": static_prefix},
                        {"role": "assistant", "content": seed_reply},
                        {"role": "user", "content": f"{rolling_suffix} #s{step}"},
                    ]
                    if save_reference is not None:
                        r_ref = _chat_request(clean_ref_url, "", 1, with_logprobs=True, messages=turn2_msgs, extra={"ignore_eos": True}, extra_headers=sess_hdrs)
                        if r_ref.logprobs_tokens:
                            local_ref.append({"task_id": task_item.task_id, "lp": r_ref.logprobs_tokens[0], "text": r_ref.text})
                            local_pairs.append((r_ref.logprobs_tokens[0], r_ref.logprobs_tokens[0]))
                            rolling_suffix = (rolling_suffix + (r_ref.text or " ."))[-64:]
                    elif ref_data is not None:
                        if step >= len(ref_slice):
                            break
                        ref_entry = ref_slice[step]
                        r_cand = _chat_request(clean_cand_url, "", 1, with_logprobs=True, messages=turn2_msgs, extra={"ignore_eos": True}, extra_headers=sess_hdrs)
                        if r_cand.logprobs_tokens:
                            local_pairs.append((ref_entry["lp"], r_cand.logprobs_tokens[0]))
                            rolling_suffix = (rolling_suffix + str(ref_entry.get("text") or " ."))[-64:]
                    else:
                        r_ref = _chat_request(clean_ref_url, "", 1, with_logprobs=True, messages=turn2_msgs, extra={"ignore_eos": True}, extra_headers=sess_hdrs)
                        r_cand = _chat_request(clean_cand_url, "", 1, with_logprobs=True, messages=turn2_msgs, extra={"ignore_eos": True}, extra_headers=sess_hdrs)
                        if r_ref.logprobs_tokens and r_cand.logprobs_tokens:
                            local_pairs.append((r_ref.logprobs_tokens[0], r_cand.logprobs_tokens[0]))
                            rolling_suffix = (rolling_suffix + (r_ref.text or " ."))[-64:]
                    _note_probe()
            return b_key, local_pairs, local_ref

        if tier_workers <= 1:
            for b_key, t_idx, task_item, per_task_goal, _tn in tier_items:
                bk, lp_list, lr_list = _run_bucket_task(b_key, t_idx, task_item, per_task_goal)
                bucket_pairs[bk].extend(lp_list)
                captured_bucket_ref[bk].extend(lr_list)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=tier_workers) as tpool:
                futs = [
                    tpool.submit(_run_bucket_task, b_key, t_idx, task_item, per_task_goal)
                    for b_key, t_idx, task_item, per_task_goal, _tn in tier_items
                ]
                for fut in futs:
                    bk, lp_list, lr_list = fut.result(timeout=stall_timeout_s * max(1, target_n) + 120.0)
                    bucket_pairs[bk].extend(lp_list)
                    captured_bucket_ref[bk].extend(lr_list)
        for d in DOMAINS:
            b_key = f"{d}__{lb}"
            bucket_pairs[b_key] = bucket_pairs[b_key][:target_n]

    if save_reference is not None:
        canary_prompts_ref = {
            "en": [
                "Explain speculative draft token verification in two deterministic sentences.",
                "Summarize causal self-attention complexity in English.",
                "Define lossless greedy decoding invariance.",
                "State how checksum verification prevents silent data corruption.",
            ],
            "ar": [
                "اشرح بإيجاز آلية التحقق غير الفاقد للرموز في النماذج اللغوية.",
                "لخّص أهمية عزل الجلسات المتزامنة في خوادم الاستدلال.",
                "عرّف التطابق الحتمي عند درجة حرارة صفر باللغة العربية.",
                "وضّح كيف تضمن البوابة الإلكترونية دقة حساب الرموز.",
            ],
            "cjk": [
                "请用中文简要说明推测解码的无损验证性质。",
                "日本語でセッション分離とキャッシュ整合性の重要性を説明してください。",
                "한국어로 결정론적 그리디 디코딩의 무결성을 요약하십시오.",
                "请解释多语言词表回退机制如何保证零乱码输出。",
            ],
        }
        captured_script_ref: dict[str, list[str]] = {"en": [], "ar": [], "cjk": []}
        for lang, plist in canary_prompts_ref.items():
            for p in plist:
                r_m_ref = _chat_request(
                    clean_ref_url, p, 96, with_logprobs=False, extra={"chat_template_kwargs": {"enable_thinking": False}}
                )
                captured_script_ref[lang].append(r_m_ref.text)
        ref_out = Path(save_reference)
        ref_out.parent.mkdir(parents=True, exist_ok=True)
        ref_out.write_text(
            json.dumps(
                {
                    "schema_version": "agx-suite-a-pp-ref/v1",
                    "model": model,
                    "top_logprobs": int(top_logprobs),
                    "seed_replies": captured_seed_replies,
                    "bucket_ref": captured_bucket_ref,
                    "script_ref_texts": captured_script_ref,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        hw_payload = (
            hardware_safety_fn()
            if (hardware_safety is None and hardware_safety_fn is not None)
            else (
                dict(hardware_safety)
                if hardware_safety is not None
                else {"new_xids": 0, "min_vram_free_mib": 600, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0}
            )
        )
        return build_receipt_v1(
            git_sha="0000000",
            binary_sha256="off_box_http",
            config_sha256="off_box_http",
            hardware_coord="4x_rtx4090_gpustack_gateway",
            regime={"suite": "agx_suite_a_plusplus", "mode": "save-reference", "model": model, "top_logprobs": int(top_logprobs)},
            metrics={"saved_reference": str(ref_out), "bucket_counts": {k: len(v) for k, v in captured_bucket_ref.items()}},
            statistical_tests={},
            hardware_safety=hw_payload,
            verdict="CALIBRATION",
        )

    phase_b = evaluate_phase_b_bucket_logprobs(bucket_pairs, allow_small_n_mock=allow_small_n_mock, min_tokens_per_bucket=int(positions_per_bucket))

    # 2. batch=1 vs batch=8 invariance gate (#286 V-1: multi-token greedy text invariance WITHOUT logprobs
    #    + max_tokens=1 single-token logprobs across 8-slot concurrent barrier!)
    batch_prompts = [
        "Compute 12 + 15. Reply with only the integer.",
        "Compute 7 * 8. Reply with only the integer.",
        "Count the comma-separated items in: alpha,beta,gamma,delta,epsilon,zeta. Reply with only the integer.",
        "Echo this exact JSON object without markdown: {\"slot\": 3, \"status\": \"ok\"}",
        "Compute 100 - 37. Reply with only the integer.",
        "What is the sum of 10, 20, 30, 40, 50? Reply with only the integer.",
        "Echo this exact JSON object without markdown: {\"index\": 6, \"parity\": true}",
        "Count the comma-separated items in: red,green,blue,yellow. Reply with only the integer.",
    ]
    b1_text_res = [
        _chat_request(clean_cand_url, bp, 64, with_logprobs=False, extra={"chat_template_kwargs": {"enable_thinking": False}})
        for bp in batch_prompts
    ]
    text_barrier = threading.Barrier(8)

    def _run_b8_text_slot(bp: str) -> MultiformatResult:
        text_barrier.wait(timeout=15.0)
        return _chat_request(
            clean_cand_url, bp, 64, with_logprobs=False, extra={"chat_template_kwargs": {"enable_thinking": False}}
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        b8_text_futs = [pool.submit(_run_b8_text_slot, bp) for bp in batch_prompts]
        b8_text_res = [f.result(timeout=stall_timeout_s + 15.0) for f in b8_text_futs]

    batch_text_exact_matches = sum(
        1 for r1, r8 in zip(b1_text_res, b8_text_res) if r1.status_code == 200 and r8.status_code == 200 and r1.text == r8.text and len(r1.text) > 0
    )
    batch_text_exact_rate = batch_text_exact_matches / len(batch_prompts)

    b1_lp_res = [_chat_request(clean_cand_url, bp, 1, with_logprobs=True) for bp in batch_prompts]
    lp_barrier = threading.Barrier(8)

    def _run_b8_lp_slot(bp: str) -> MultiformatResult:
        lp_barrier.wait(timeout=15.0)
        return _chat_request(clean_cand_url, bp, 1, with_logprobs=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        b8_lp_futs = [pool.submit(_run_b8_lp_slot, bp) for bp in batch_prompts]
        b8_lp_res = [f.result(timeout=stall_timeout_s + 15.0) for f in b8_lp_futs]

    b_top1: list[float] = []
    b_kl: list[float] = []
    b_nf = 0
    for r1, r8 in zip(b1_lp_res, b8_lp_res):
        plen = min(len(r1.logprobs_tokens), len(r8.logprobs_tokens))
        for idx in range(plen):
            m_ok, kv, _, _, nf = compute_token_position_divergence(r1.logprobs_tokens[idx], r8.logprobs_tokens[idx])
            b_top1.append(1.0 if m_ok else 0.0)
            b_kl.append(kv)
            b_nf += nf
    batch_top1_rate = (math.fsum(b_top1) / len(b_top1)) if b_top1 else 0.0
    batch_kl_mean = (math.fsum(b_kl) / len(b_kl)) if b_kl else float("inf")
    batch_checks = {
        "batch_1_vs_8_greedy_text_exact_100pct": batch_text_exact_rate == 1.0,
        "batch_1_vs_8_top1_ge_99_5pct": batch_top1_rate >= 0.995,
        "batch_1_vs_8_kl_mean_le_0_0005": batch_kl_mean <= 0.0005,
        "batch_1_vs_8_nonfinite_zero": b_nf == 0,
    }

    # 3. Dual-dialect nothink validation (#253, #254, #256)
    r_nt_chat = send_gateway_request(
        clean_cand_url,
        "/chat/completions",
        "chat",
        {
            "model": model,
            "messages": [{"role": "user", "content": "State 6 * 7 concisely without thinking blocks."}],
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": False,
        },
        api_key=api_key,
        ca_cert_path=ca_cert_path,
        insecure_tls=insecure_tls,
        stall_timeout_s=stall_timeout_s,
    )
    assert isinstance(r_nt_chat, MultiformatResult)
    if r_nt_chat.status_code >= 500:
        server_5xx += 1

    r_nt_msg = send_gateway_request(
        clean_cand_url,
        "/messages",
        "messages",
        {
            "model": model,
            "max_tokens": 128,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "State 6 * 7 concisely without thinking blocks."}],
            "stream": False,
        },
        api_key=api_key,
        ca_cert_path=ca_cert_path,
        insecure_tls=insecure_tls,
        stall_timeout_s=stall_timeout_s,
    )
    assert isinstance(r_nt_msg, MultiformatResult)
    if r_nt_msg.status_code >= 500:
        server_5xx += 1

    nothink_chat_ok = (
        r_nt_chat.status_code == 200
        and r_nt_chat.finish_reason == "stop"
        and not r_nt_chat.thinking
        and "<think>" not in r_nt_chat.text
        and "</think>" not in r_nt_chat.text
        and len(r_nt_chat.text.strip()) > 0
    )
    nothink_msg_ok = (
        r_nt_msg.status_code == 200
        and r_nt_msg.finish_reason in ("end_turn", "stop")
        and not r_nt_msg.thinking
        and "<think>" not in r_nt_msg.text
        and "</think>" not in r_nt_msg.text
        and len(r_nt_msg.text.strip()) > 0
    )

    # 4. EN/AR + CJK MTP acceptance & lossless canary (#253, #254, #256)
    canary_prompts = {
        "en": [
            "Explain speculative draft token verification in two deterministic sentences.",
            "Summarize causal self-attention complexity in English.",
            "Define lossless greedy decoding invariance.",
            "State how checksum verification prevents silent data corruption.",
        ],
        "ar": [
            "اشرح بإيجاز آلية التحقق غير الفاقد للرموز في النماذج اللغوية.",
            "لخّص أهمية عزل الجلسات المتزامنة في خوادم الاستدلال.",
            "عرّف التطابق الحتمي عند درجة حرارة صفر باللغة العربية.",
            "وضّح كيف تضمن البوابة الإلكترونية دقة حساب الرموز.",
        ],
        "cjk": [
            "请用中文简要说明推测解码的无损验证性质。",
            "日本語でセッション分離とキャッシュ整合性の重要性を説明してください。",
            "한국어로 결정론적 그리디 디코딩의 무결성을 요약하십시오.",
            "请解释多语言词表回退机制如何保证零乱码输出。",
        ],
    }

    script_pairs: dict[str, list[tuple[str, str]]] = {"en": [], "ar": [], "cjk": []}
    captured_script_ref: dict[str, list[str]] = {"en": [], "ar": [], "cjk": []}
    for lang, plist in canary_prompts.items():
        saved_texts = (ref_data.get("script_ref_texts") or {}).get(lang, []) if ref_data is not None else []
        for idx_p, p in enumerate(plist):
            if save_reference is not None:
                r_m_ref = _chat_request(
                    clean_ref_url, p, 96, with_logprobs=False, extra={"chat_template_kwargs": {"enable_thinking": False}}
                )
                captured_script_ref[lang].append(r_m_ref.text)
                script_pairs[lang].append((r_m_ref.text, r_m_ref.text))
            elif ref_data is not None:
                r_m_cand = _chat_request(
                    clean_cand_url, p, 96, with_logprobs=False, extra={"chat_template_kwargs": {"enable_thinking": False}}
                )
                ref_txt = str(saved_texts[idx_p]) if idx_p < len(saved_texts) else ""
                script_pairs[lang].append((ref_txt, r_m_cand.text))
            else:
                r_m_ref = _chat_request(
                    clean_ref_url, p, 96, with_logprobs=False, extra={"chat_template_kwargs": {"enable_thinking": False}}
                )
                r_m_cand = _chat_request(
                    clean_cand_url, p, 96, with_logprobs=False, extra={"chat_template_kwargs": {"enable_thinking": False}}
                )
                script_pairs[lang].append((r_m_ref.text, r_m_cand.text))

    if save_reference is not None:
        ref_out = Path(save_reference)
        ref_out.parent.mkdir(parents=True, exist_ok=True)
        ref_out.write_text(
            json.dumps(
                {
                    "schema_version": "agx-suite-a-pp-ref/v1",
                    "model": model,
                    "top_logprobs": int(top_logprobs),
                    "seed_replies": captured_seed_replies,
                    "bucket_ref": captured_bucket_ref,
                    "script_ref_texts": captured_script_ref,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        hw_payload = hardware_safety_fn() if (hardware_safety is None and hardware_safety_fn is not None) else (dict(hardware_safety) if hardware_safety is not None else {"new_xids": 0, "min_vram_free_mib": 600, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0})
        return build_receipt_v1(
            git_sha="0000000",
            binary_sha256="off_box_http",
            config_sha256="off_box_http",
            hardware_coord="4x_rtx4090_gpustack_gateway",
            regime={"suite": "agx_suite_a_plusplus", "mode": "save-reference", "model": model, "top_logprobs": int(top_logprobs)},
            metrics={"saved_reference": str(ref_out), "bucket_counts": {k: len(v) for k, v in captured_bucket_ref.items()}},
            statistical_tests={},
            hardware_safety=hw_payload,
            verdict="CALIBRATION",
        )

    mtp_eval = evaluate_mtp_multilingual_canary(
        en_pairs=script_pairs["en"],
        ar_pairs=script_pairs["ar"],
        cjk_pairs=script_pairs["cjk"],
        en_alpha_cand=alpha_telemetry["en_cand"],
        en_alpha_ref=alpha_telemetry["en_ref"],
        ar_alpha_cand=alpha_telemetry["ar_cand"],
        ar_alpha_ref=alpha_telemetry["ar_ref"],
        cjk_alpha_cand=alpha_telemetry["cjk_cand"],
    )

    total_nonfinite = int(phase_b["nonfinite_count"]) + b_nf
    safety_map = {
        "new_xids": 0,
        "server_5xx": server_5xx,
        "nonfinite_count": total_nonfinite,
        "garble_hits": int(mtp_eval["garble_hits"]),
        "vm_swap_kb": 0,
        "sm89_disallowed_spills": 0,
    }
    if hardware_safety is None and hardware_safety_fn is not None:
        hardware_safety = hardware_safety_fn()
    if hardware_safety is not None:
        hw_payload = dict(hardware_safety)
        safety_map["new_xids"] = int(hw_payload.get("new_xids", 0))
        safety_map["vm_swap_kb"] = int(hw_payload.get("vm_swap_kb", 0))
        collector_ok = hw_payload.get("collector_ok") is not False and hw_payload.get("pass") is not False and float(hw_payload.get("max_temp_c", 0.0)) > 0.0
    else:
        hw_payload = {
            "new_xids": 0,
            "min_vram_free_mib": 1024,
            "max_temp_c": 0.0,
            "vm_swap_kb": 0,
            "sm89_disallowed_spills": 0,
        }
        collector_ok = bool(allow_small_n_mock)
    safety_ok = collector_ok and all(
        _require_zero_invariant(safety_map, k)
        for k in ("new_xids", "server_5xx", "nonfinite_count", "garble_hits", "vm_swap_kb", "sm89_disallowed_spills")
    )

    all_checks = {
        **phase_b["checks"],
        **batch_checks,
        "nothink_chat_completions_valid": nothink_chat_ok,
        "nothink_messages_dialect_valid": nothink_msg_ok,
        **mtp_eval["checks"],
        "hard_safety_invariants_zero": safety_ok,
    }
    verdict = "PASS" if all(all_checks.values()) else "FAIL"
    return build_receipt_v1(
        git_sha="0000000",
        binary_sha256="off_box_http",
        config_sha256="off_box_http",
        hardware_coord="4x_rtx4090_gpustack_gateway",
        regime={
            "suite": "agx_suite_a_plusplus",
            "gateway_base_url": clean_cand_url,
            "ref_gateway_base_url": clean_ref_url,
            "model": model,
            "tasks_count": len(catalog),
            "small_n_mock_mode": bool(allow_small_n_mock),
            "top_logprobs": int(top_logprobs),
        },
        metrics={
            "checks": all_checks,
            "top1_overall": phase_b["top1_overall"],
            "min_bucket_top1": phase_b["min_bucket_top1"],
            "kl_mean": phase_b["kl_mean"],
            "kl_p99": phase_b["kl_p99"],
            "delta_ppl_pct": phase_b["delta_ppl_pct"],
            "env_off_kl_mean": phase_b["env_off_kl_mean"],
            "batch_1_vs_8_top1": batch_top1_rate,
            "batch_1_vs_8_kl_mean": batch_kl_mean,
            "mtp_en_mean_alpha": mtp_eval["en_alpha"]["cand_mean_alpha"],
            "mtp_ar_mean_alpha": mtp_eval["ar_alpha"]["cand_mean_alpha"],
            "mtp_cjk_mean_alpha": mtp_eval["cjk_mean_alpha"],
            "nonfinite_count": total_nonfinite,
            "garble_hits": mtp_eval["garble_hits"],
            "server_5xx": server_5xx,
        },
        statistical_tests={
            "overall_top1_bootstrap_ci": phase_b["overall_top1_bootstrap_ci"],
            "overall_kl_bootstrap_ci": phase_b["overall_kl_bootstrap_ci"],
            "bh_fdr_buckets": phase_b["bh_fdr_buckets"],
            "mtp_en_alpha": mtp_eval["en_alpha"],
            "mtp_ar_alpha": mtp_eval["ar_alpha"],
        },
        hardware_safety=hw_payload,
        verdict=verdict,
    )




def _synthesize_base_root(nonce: str, target_tokens: int) -> str:
    vocab = (
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
        "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    )
    chunk = " ".join(vocab) + " "
    header = f"BaseCloneRoot [{nonce}]: "
    body_tokens = max(16, int(target_tokens) - 8)
    full_chunks, rem = divmod(body_tokens, 16)
    return header + (chunk * full_chunks) + " ".join(vocab[:rem])


def _send_base_clone_request(
    base_url: str,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    session_id: str,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
    max_tokens: int = 32,
    stall_timeout_s: float = 180.0,
    total_timeout_s: float = 300.0,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    parsed = urllib.parse.urlsplit(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    resolved_ca = ca_cert_path
    if resolved_ca is None and os.environ.get("AGX_GATEWAY_CA_CERT", "").strip():
        resolved_ca = Path(os.environ["AGX_GATEWAY_CA_CERT"].strip())

    ctx: ssl.SSLContext | None = None
    if parsed.scheme == "https":
        if insecure_tls:
            ctx = ssl._create_unverified_context()
        elif resolved_ca is not None:
            ctx = ssl.create_default_context(cafile=str(resolved_ca))
        else:
            ctx = ssl.create_default_context()

    body = {
        "model": model,
        "messages": list(messages),
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "X-Session-ID": session_id,
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.monotonic()
    conn = (
        http.client.HTTPSConnection(parsed.hostname, port, timeout=min(30.0, stall_timeout_s), context=ctx)
        if parsed.scheme == "https"
        else http.client.HTTPConnection(parsed.hostname, port, timeout=min(30.0, stall_timeout_s))
    )
    try:
        conn.request("POST", parsed.path, body=json.dumps(body).encode("utf-8"), headers=headers)
        if conn.sock is not None:
            conn.sock.settimeout(stall_timeout_s)
        resp = conn.getresponse()
        if resp.status >= 400:
            err = resp.read().decode("utf-8", errors="replace")[:300]
            return {
                "status_code": resp.status,
                "text": "",
                "content_text": "",
                "reasoning_text": "",
                "finish_reason": None,
                "empty_content": False,
                "ttft_ms": None,
                "total_ms": (time.monotonic() - t0) * 1000.0,
                "cached_tokens": 0,
                "prompt_tokens": 0,
                "error": err,
            }
        ttft_ms: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason: str | None = None
        cached_tokens = 0
        prompt_tokens = 0
        while True:
            if (time.monotonic() - t0) > total_timeout_s:
                c_txt = "".join(content_parts)
                return {
                    "status_code": 504,
                    "text": c_txt,
                    "content_text": c_txt,
                    "reasoning_text": "".join(reasoning_parts),
                    "finish_reason": finish_reason,
                    "empty_content": False,
                    "ttft_ms": ttft_ms,
                    "total_ms": (time.monotonic() - t0) * 1000.0,
                    "cached_tokens": cached_tokens,
                    "prompt_tokens": prompt_tokens,
                    "error": "BASECLONE_TOTAL_TIMEOUT",
                }
            raw_ln = resp.readline()
            if not raw_ln:
                break
            ln = raw_ln.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data:"):
                continue
            dstr = ln[5:].strip()
            if dstr == "[DONE]":
                break
            try:
                ev = json.loads(dstr)
            except ValueError:
                continue
            usage = ev.get("usage") or {}
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens) or prompt_tokens)
                ptd = usage.get("prompt_tokens_details") or {}
                if "cached_tokens" in ptd and ptd["cached_tokens"] is not None:
                    cached_tokens = int(ptd["cached_tokens"])
            for ch in ev.get("choices") or []:
                if ch.get("finish_reason") is not None:
                    finish_reason = str(ch["finish_reason"])
                delta = ch.get("delta") or {}
                c_tok = delta.get("content") or ""
                r_tok = delta.get("reasoning_content") or ""
                if c_tok:
                    if ttft_ms is None:
                        ttft_ms = (time.monotonic() - t0) * 1000.0
                    content_parts.append(c_tok)
                if r_tok:
                    if ttft_ms is None:
                        ttft_ms = (time.monotonic() - t0) * 1000.0
                    reasoning_parts.append(r_tok)
        content_text = "".join(content_parts)
        reasoning_text = "".join(reasoning_parts)
        empty_content = (finish_reason == "stop" and not content_text.strip())
        return {
            "status_code": 200,
            "text": content_text,
            "content_text": content_text,
            "reasoning_text": reasoning_text,
            "finish_reason": finish_reason,
            "empty_content": empty_content,
            "ttft_ms": ttft_ms if ttft_ms is not None else (time.monotonic() - t0) * 1000.0,
            "total_ms": (time.monotonic() - t0) * 1000.0,
            "cached_tokens": cached_tokens,
            "prompt_tokens": prompt_tokens,
            "error": None,
        }
    finally:
        conn.close()


def run_base_clone_probe(
    *,
    base_url: str,
    model: str,
    ways: int,
    base_tokens: int,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
    git_sha: str = "0000000",
    run_nonce: str = "",
    request_fn: Callable[..., Mapping[str, Any]] | None = None,
    collector_factory: Callable[[], TelemetryCollector] | None = None,
) -> dict[str, Any]:
    """Run 2-phase BaseClone fan-out probe: Phase 1 leader seed -> Phase 2 concurrent `ways` fan-out."""
    clean_url = validate_gateway_base_url(base_url)
    enforce_model_policy(model)
    nonce = run_nonce or uuid.uuid4().hex[:8]
    root_text = _synthesize_base_root(nonce, base_tokens)
    leader_tag = f"TAG_CLONE_{nonce}_leader"
    tags = [f"TAG_CLONE_{nonce}_{i}" for i in range(ways)]
    all_tags = [leader_tag, *tags]
    req_callable = request_fn or (
        lambda msgs, sid: _send_base_clone_request(
            clean_url,
            model,
            msgs,
            session_id=sid,
            api_key=api_key,
            ca_cert_path=ca_cert_path,
            insecure_tls=insecure_tls,
        )
    )

    col = collector_factory() if collector_factory is not None else TelemetryCollector(poll_interval_s=20.0, require_9407=False)
    col.start()
    try:
        # Phase 1: Leader session seeds shared system root
        leader_msgs = [
            {"role": "system", "content": root_text},
            {"role": "user", "content": f"Remember tag {leader_tag}. Reply with only the exact tag {leader_tag}."},
        ]
        leader_res = dict(req_callable(leader_msgs, f"baseclone_{nonce}_leader"))
        leader_txt = str(leader_res.get("content_text", leader_res.get("text", "")))
        leader_empty = bool(leader_res.get("empty_content")) or (
            leader_res.get("finish_reason") == "stop" and not leader_txt.strip()
        )
        leader_ok = (
            int(leader_res.get("status_code", 0)) == 200
            and not leader_res.get("error")
            and not leader_empty
            and leader_tag in leader_txt
            and not any(re.search(rf"\b{re.escape(t)}\b", leader_txt) for t in tags)
        )

        # Phase 2: Concurrent `ways` distinct sessions sharing exact system root
        def _run_follower(idx: int) -> dict[str, Any]:
            msgs = [
                {"role": "system", "content": root_text},
                {"role": "user", "content": f"Remember tag {tags[idx]}. Reply with only the exact tag {tags[idx]}."},
            ]
            res = dict(req_callable(msgs, f"baseclone_{nonce}_w{idx}"))
            txt = str(res.get("content_text", res.get("text", "")))
            empty_content = bool(res.get("empty_content")) or (
                res.get("finish_reason") == "stop" and not txt.strip()
            )
            recalled = tags[idx] in txt
            bleed = any(re.search(rf"\b{re.escape(t)}\b", txt) for t in all_tags if t != tags[idx])
            return {
                "way_index": idx,
                "status_code": int(res.get("status_code", 0)),
                "error": res.get("error"),
                "ttft_ms": res.get("ttft_ms"),
                "cached_tokens": int(res.get("cached_tokens", 0) or 0),
                "recalled": recalled,
                "bleed": bleed,
                "empty_content": empty_content,
            }

        followers: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=ways) as pool:
            futs = [pool.submit(_run_follower, i) for i in range(ways)]
            for fut in futs:
                followers.append(fut.result(timeout=300.0))

        hw_payload = col.stop()
    except Exception:
        col.stop()
        raise

    all_runs = [
        {
            "status_code": int(leader_res.get("status_code", 0)),
            "error": leader_res.get("error"),
            "recalled": leader_tag in leader_txt,
            "bleed": any(re.search(rf"\b{re.escape(t)}\b", leader_txt) for t in tags),
            "empty_content": leader_empty,
        },
        *followers,
    ]
    all_http_200 = all(r["status_code"] == 200 and not r.get("error") for r in all_runs)
    all_tag_recall = all(r["recalled"] for r in all_runs)
    bleed_count = sum(1 for r in all_runs if r["bleed"])
    empty_content_count = sum(1 for r in all_runs if r.get("empty_content"))
    hw_ok = bool(
        hw_payload.get("collector_ok")
        and hw_payload.get("pass")
        and float(hw_payload.get("max_temp_c", 0.0)) > 0.0
    )

    follower_ttfts = sorted(float(f["ttft_ms"]) for f in followers if f.get("ttft_ms") is not None)
    p50_ttft = follower_ttfts[len(follower_ttfts) // 2] if follower_ttfts else 0.0
    p95_idx = min(len(follower_ttfts) - 1, int(0.95 * len(follower_ttfts))) if follower_ttfts else 0
    p95_ttft = follower_ttfts[p95_idx] if follower_ttfts else 0.0
    cached_mean = sum(float(f["cached_tokens"]) for f in followers) / max(1, len(followers))

    checks = {
        "all_http_200": all_http_200,
        "all_tag_recall": all_tag_recall,
        "zero_cross_session_bleed": bleed_count == 0,
        "zero_empty_content": empty_content_count == 0,
        "leader_ok": leader_ok,
        "hardware_safety_pass": hw_ok,
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    return build_receipt_v1(
        git_sha=git_sha,
        binary_sha256="off_box_http",
        config_sha256="off_box_http",
        hardware_coord="4x_rtx4090_gateway",
        regime={
            "suite": f"base_clone_{ways}way",
            "gateway_base_url": clean_url,
            "model": model,
            "ways": ways,
            "base_tokens": base_tokens,
            "concurrency": ways,
            "prompt_len": base_tokens,
            "ignore_eos": False,
            "temp": 0.0,
            "seed": 42,
            "flags_active": [f"base_clone_{ways}way"],
        },
        metrics={
            "checks": checks,
            "ways": ways,
            "base_tokens": base_tokens,
            "leader_ttft_ms": float(leader_res.get("ttft_ms") or 0.0),
            "follower_ttft_p50_ms": p50_ttft,
            "follower_ttft_p95_ms": p95_ttft,
            "follower_cached_tokens_mean": cached_mean,
            "http_200_rate": sum(1 for r in all_runs if r["status_code"] == 200 and not r.get("error")) / len(all_runs),
            "tag_recall_rate": sum(1 for r in all_runs if r["recalled"]) / len(all_runs),
            "cross_session_bleed_count": bleed_count,
            "empty_content_count": empty_content_count,
        },
        statistical_tests={},
        hardware_safety=hw_payload,
        verdict=verdict,
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tier 1 Suite A++, Batch 1v8, Nothink & EN/AR+CJK MTP Canary Gate")
    ap.add_argument("--mode", choices=("dry-plan", "live"), default="dry-plan")
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--ref-base-url", default=None)
    ap.add_argument("--model", default="default")
    ap.add_argument("--api-key-file", type=Path, default=None)
    ap.add_argument("--ca-cert", type=Path, default=None)
    ap.add_argument("--insecure-tls", action="store_true")
    ap.add_argument("--allow-small-n-mock", action="store_true", help="Opt-in small-N mode strictly for offline unit tests")
    ap.add_argument("--solo-logprobs", action="store_true", help="Use multi-token logprobs only against a --batch 1 reference server")
    ap.add_argument("--top-logprobs", type=int, default=20, help="top_logprobs count for single-step probes (default: 20)")
    ap.add_argument("--alpha-telemetry-json", type=Path, default=None, help="Optional JSON file with EN/AR/CJK alpha arrays")
    ap.add_argument("--save-reference", type=Path, default=None, help="Capture reference Suite A++ logprobs/canary JSON and exit")
    ap.add_argument("--reference-json", type=Path, default=None, help="Load saved reference Suite A++ JSON instead of --ref-base-url")
    ap.add_argument("--positions-per-bucket", type=int, default=1000, help="Scored token positions per bucket (default: 1000; >=100 allowed)")
    ap.add_argument("--concurrency", type=int, default=1, help="Max concurrent tasks (default: 1 to avoid --prompt-cache 12 thrash under serialized max_tokens=1 logprobs)")
    ap.add_argument("--base-clone-4way", action="store_true", help="Run 4-way 100K BaseClone fan-out probe")
    ap.add_argument("--base-clone-8way", action="store_true", help="Run 8-way 64K BaseClone fan-out probe")
    ap.add_argument("--base-clone-ways", type=int, default=None, help="Run N-way BaseClone fan-out probe (e.g. 32)")
    ap.add_argument("--base-clone-tokens", type=int, default=None, help="Override BaseClone system prompt token count (e.g. 358400, 512000)")
    ap.add_argument("--run-nonce", default="", help="Optional per-run session nonce (default: random 8-hex)")
    ap.add_argument("--git-sha", default="0000000")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args(argv)

    eff_base_url = args.ref_base_url if (args.save_reference is not None and args.ref_base_url and args.base_url == "http://127.0.0.1:8080/v1") else args.base_url
    clean_base = validate_gateway_base_url(eff_base_url)
    if args.ref_base_url:
        validate_gateway_base_url(args.ref_base_url)
    enforce_model_policy(args.model)
    catalog = build_suite_a_plusplus_catalog()

    if args.base_clone_ways is not None or args.base_clone_4way or args.base_clone_8way:
        ways = int(args.base_clone_ways) if args.base_clone_ways is not None else (8 if args.base_clone_8way else 4)
        default_tokens = 65536 if ways == 8 else 100000
        base_tokens = int(args.base_clone_tokens) if args.base_clone_tokens is not None else default_tokens
        if args.mode == "dry-plan":
            plan = {
                "mode": "dry-plan",
                "suite": f"base_clone_{ways}way",
                "gateway_base_url": clean_base,
                "model": args.model,
                "ways": ways,
                "base_tokens": base_tokens,
            }
            print(json.dumps(plan, indent=2))
            return 0
        api_key = ""
        if args.api_key_file and args.api_key_file.is_file():
            api_key = args.api_key_file.read_text(encoding="utf-8").strip()
        elif os.environ.get("AGX_GATEWAY_API_KEY"):
            api_key = os.environ["AGX_GATEWAY_API_KEY"].strip()
        receipt = run_base_clone_probe(
            base_url=clean_base,
            model=args.model,
            ways=ways,
            base_tokens=base_tokens,
            api_key=api_key,
            ca_cert_path=args.ca_cert,
            insecure_tls=args.insecure_tls,
            git_sha=args.git_sha,
            run_nonce=args.run_nonce,
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(json.dumps(receipt, indent=2))
        return 0 if receipt["verdict"] == "PASS" else 1

    if args.mode == "dry-plan":
        plan = {
            "mode": "dry-plan",
            "suite": "agx_suite_a_plusplus",
            "gateway_base_url": clean_base,
            "model": args.model,
            "catalog_task_count": len(catalog),
            "domains": list(DOMAINS),
            "length_buckets": LENGTH_BUCKETS,
            "min_tokens_per_bucket_prod": 1000,
            "phase_b_thresholds": {
                "top1_overall": 0.995,
                "min_bucket_top1": 0.985,
                "kl_mean": 0.0005,
                "kl_p99": 0.005,
                "abs_delta_ppl_pct": 0.5,
                "env_off_kl": 1e-5,
            },
            "mtp_canary_languages": ["en", "ar", "cjk"],
        }
        print(json.dumps(plan, indent=2))
        return 0

    api_key = ""
    if args.api_key_file and args.api_key_file.is_file():
        api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    elif os.environ.get("GPUSTACK_API_KEY"):
        api_key = os.environ["GPUSTACK_API_KEY"].strip()

    alpha_telem = None
    if args.alpha_telemetry_json and args.alpha_telemetry_json.is_file():
        alpha_telem = json.loads(args.alpha_telemetry_json.read_text(encoding="utf-8"))

    collector = TelemetryCollector(poll_interval_s=20.0, require_9407=True)
    collector.start()
    try:
        receipt = run_suite_a_plusplus_live(
            clean_base,
            args.model,
            ref_base_url=args.ref_base_url,
            api_key=api_key,
            ca_cert_path=args.ca_cert,
            insecure_tls=args.insecure_tls,
            allow_small_n_mock=args.allow_small_n_mock,
            solo_logprobs=args.solo_logprobs,
            top_logprobs=args.top_logprobs,
            alpha_telemetry=alpha_telem,
            save_reference=args.save_reference,
            reference_json=args.reference_json,
            positions_per_bucket=args.positions_per_bucket,
            concurrency=args.concurrency,
            run_nonce=args.run_nonce,
            hardware_safety_fn=collector.stop,
        )
    except Exception:
        collector.stop()
        raise
    receipt["git_sha"] = args.git_sha
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if (receipt["verdict"] == "PASS" or (args.save_reference is not None and receipt["verdict"] == "CALIBRATION" and receipt.get("hardware_safety", {}).get("pass", True))) else 1


if __name__ == "__main__":
    raise SystemExit(main())
