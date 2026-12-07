#!/usr/bin/env python3
"""1-to-1 Native vs Strata-AGX Greedy Parity & Logprob KL Divergence Comparator.

Enforces:
- Greedy decoding contract: `temperature=0.0`, `seed=42`, `logprobs=True`, `top_logprobs=5`.
- Gateway-Only Traffic Law on Strata-AGX (`validate_gateway_base_url` rejects `:8096`).
- PERMANENT MODEL BAN (`assert_no_banned_model_identifier`).
- Supports `--mode dry-plan` (offline config & contract validation) and `--mode live`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import ssl
import sys
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.eval_harness.dataset_loader import assert_no_banned_model_identifier
from benchmarks.serving_eval.agx_stateful_goodput_sweep import validate_gateway_base_url

DEFAULT_PROMPTS: tuple[str, ...] = (
    # Math
    "Compute 17 * 23 and give only the integer.",
    "What is the greatest common divisor of 84 and 126? Reply with only the integer.",
    "Evaluate (2^5 + 18) / 5. Reply with only the integer.",
    # Python code
    "Write a Python function `def add(a: int, b: int) -> int:` returning `a + b`.",
    "Write a Python function `def is_palindrome(s: str) -> bool:` returning True if `s` equals its reverse, else False.",
    "Write a Python function `def factorial(n: int) -> int:` returning `n!` for non-negative integers.",
    # Reasoning
    "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Answer only Yes or No.",
    "Alice is taller than Bob, and Bob is taller than Carol. Who is the shortest? Answer with one word.",
    "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Reply with only the integer.",
    # Structured JSON
    'Return a valid JSON object with keys "language" set to "Python" and "version" set to 3, and nothing else.',
    "Return a valid JSON array containing the first 5 prime numbers in ascending order, and nothing else.",
    'Return a valid JSON object with keys "city" set to "Tokyo" and "country" set to "Japan", and nothing else.',
    # Multilingual & factual
    "What is the capital of France? Answer in one word.",
    "Translate the English word 'water' into Spanish. Reply with only the single Spanish word.",
    "Translate the English word 'book' into Japanese (kanji). Reply with only the single character.",
)


def _extract_token_dist(pos_entry: Mapping[str, Any]) -> tuple[str, float, dict[str, float]]:
    """Extract (top1_token, top1_logprob, token->prob_map) from an OpenAI logprobs position."""
    top1_tok = str(pos_entry.get("token") or "")
    top1_lp = float(pos_entry.get("logprob", 0.0))
    if not math.isfinite(top1_lp):
        raise ValueError(f"Non-finite top1 logprob: {top1_lp!r}")
    dist: dict[str, float] = {}
    for cand in pos_entry.get("top_logprobs") or ():
        if isinstance(cand, Mapping) and "token" in cand and "logprob" in cand:
            cand_lp = float(cand["logprob"])
            if not math.isfinite(cand_lp):
                raise ValueError(f"Non-finite candidate logprob: {cand_lp!r}")
            dist[str(cand["token"])] = math.exp(cand_lp)
    if top1_tok and top1_tok not in dist:
        dist[top1_tok] = math.exp(top1_lp)
    return top1_tok, top1_lp, dist


def compute_token_kl_divergence(
    ref_dist: Mapping[str, float],
    agx_dist: Mapping[str, float],
    *,
    eps: float = 1e-12,
) -> float:
    """Compute smoothed KL(P_ref || P_agx) over the union of top-k token probabilities."""
    keys = set(ref_dist.keys()) | set(agx_dist.keys())
    if not keys:
        return 0.0
    p_raw: dict[str, float] = {}
    q_raw: dict[str, float] = {}
    for k in keys:
        pv = float(ref_dist.get(k, 0.0))
        qv = float(agx_dist.get(k, 0.0))
        if not math.isfinite(pv) or not math.isfinite(qv):
            raise ValueError(f"Non-finite probability for token {k!r}: p={pv!r}, q={qv!r}")
        p_raw[k] = max(eps, pv)
        q_raw[k] = max(eps, qv)
    p_sum = math.fsum(p_raw.values())
    q_sum = math.fsum(q_raw.values())
    if not (math.isfinite(p_sum) and p_sum > 0.0 and math.isfinite(q_sum) and q_sum > 0.0):
        raise ValueError("Non-finite probability sum in KL divergence")
    kl = 0.0
    for k in keys:
        p = p_raw[k] / p_sum
        q = q_raw[k] / q_sum
        kl += p * math.log(p / q)
    if not math.isfinite(kl):
        raise ValueError(f"Non-finite KL divergence: {kl!r}")
    return max(0.0, kl)


def compare_greedy_outputs(
    ref_records: Sequence[Mapping[str, Any]],
    agx_records: Sequence[Mapping[str, Any]],
    *,
    min_top1_agreement: float = 0.95,
    max_kl_divergence: float = 0.05,
) -> dict[str, Any]:
    """Compare paired reference vs Strata-AGX greedy responses (top-1 agreement & logprob KL)."""
    if len(ref_records) != len(agx_records) or not ref_records:
        raise ValueError("ref_records and agx_records must be non-empty and equal length")

    total_tokens = 0
    matched_tokens = 0
    nonfinite_count = 0
    length_mismatch_count = 0
    kl_values: list[float] = []
    abs_lp_diffs: list[float] = []
    exact_text_matches = 0
    per_prompt: list[dict[str, Any]] = []

    for idx, (ref, agx) in enumerate(zip(ref_records, agx_records)):
        ref_txt = str(ref.get("text") or "")
        agx_txt = str(agx.get("text") or "")
        text_match = ref_txt == agx_txt
        if text_match:
            exact_text_matches += 1

        ref_lps = list(ref.get("logprobs") or ())
        agx_lps = list(agx.get("logprobs") or ())
        if len(ref_lps) != len(agx_lps):
            length_mismatch_count += 1
        n_pos = min(len(ref_lps), len(agx_lps))
        p_matched = 0
        p_nonfinite = 0
        p_kls: list[float] = []

        for r_pos, a_pos in zip(ref_lps[:n_pos], agx_lps[:n_pos]):
            total_tokens += 1
            try:
                r_tok, r_lp, r_dist = _extract_token_dist(r_pos)
                a_tok, a_lp, a_dist = _extract_token_dist(a_pos)
                kl = compute_token_kl_divergence(r_dist, a_dist)
            except ValueError:
                nonfinite_count += 1
                p_nonfinite += 1
                continue
            if r_tok == a_tok:
                matched_tokens += 1
                p_matched += 1
            kl_values.append(kl)
            p_kls.append(kl)
            abs_lp_diffs.append(abs(r_lp - a_lp))

        per_prompt.append({
            "prompt_index": idx,
            "aligned_tokens": n_pos,
            "nonfinite_tokens": p_nonfinite,
            "top1_agreement": (p_matched / n_pos) if n_pos else 0.0,
            "mean_kl_divergence": (math.fsum(p_kls) / len(p_kls)) if p_kls else (float("inf") if p_nonfinite else 0.0),
            "exact_text_match": text_match,
        })

    top1_agreement = (matched_tokens / total_tokens) if total_tokens else 0.0
    mean_kl = (math.fsum(kl_values) / len(kl_values)) if kl_values else 0.0
    max_kl = max(kl_values) if kl_values else 0.0
    mean_lp_diff = (math.fsum(abs_lp_diffs) / len(abs_lp_diffs)) if abs_lp_diffs else 0.0
    exact_rate = exact_text_matches / len(ref_records)
    verdict = (
        "PASS"
        if (
            total_tokens > 0
            and nonfinite_count == 0
            and length_mismatch_count == 0
            and top1_agreement >= min_top1_agreement
            and mean_kl <= max_kl_divergence
        )
        else "FAIL"
    )

    agx_sources = sorted(
        {str(r.get("logprobs_source_field")) for r in agx_records if r.get("logprobs_source_field")}
    )
    logprobs_source_field = agx_sources[0] if len(agx_sources) == 1 else (",".join(agx_sources) if agx_sources else "content")
    return {
        "schema_version": "agx-native-parity-report/v1",
        "num_prompts": len(ref_records),
        "total_aligned_tokens": total_tokens,
        "logprobs_source_field": logprobs_source_field,
        "nonfinite_count": nonfinite_count,
        "length_mismatch_count": length_mismatch_count,
        "top1_token_agreement": top1_agreement,
        "mean_kl_divergence": mean_kl,
        "max_kl_divergence": max_kl,
        "mean_abs_logprob_diff": mean_lp_diff,
        "exact_text_match_rate": exact_rate,
        "thresholds": {
            "min_top1_agreement": min_top1_agreement,
            "max_kl_divergence": max_kl_divergence,
        },
        "verdict": verdict,
        "per_prompt": per_prompt,
    }


def _query_openai_greedy(
    base_url: str,
    model: str,
    prompt: str,
    *,
    api_key: str,
    max_tokens: int = 128,
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": int(max_tokens),
        "logprobs": True,
        "top_logprobs": 5,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "agx-parity-comparator/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    ca_file = str(ca_cert_path) if ca_cert_path else (os.environ.get("AGX_GATEWAY_CA_CERT") or os.environ.get("SSL_CERT_FILE"))
    open_kwargs: dict[str, Any] = {"timeout": timeout_s}
    if insecure_tls:
        open_kwargs["context"] = ssl._create_unverified_context()
    elif ca_file:
        ctx = ssl.create_default_context()
        ctx.load_verify_locations(cafile=ca_file)
        open_kwargs["context"] = ctx
    with urllib.request.urlopen(req, **open_kwargs) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    choice = (payload.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    lp_obj = choice.get("logprobs") or {}
    if lp_obj.get("content"):
        lps = lp_obj["content"]
        lp_source = "content"
    elif lp_obj.get("reasoning_content"):
        lps = lp_obj["reasoning_content"]
        lp_source = "reasoning_content"
    else:
        lps = []
        lp_source = "none"
    return {"text": str(msg.get("content") or ""), "logprobs": lps, "logprobs_source_field": lp_source}


def build_parity_dry_plan(
    *,
    ref_base_url: str,
    ref_model: str,
    agx_base_url: str,
    agx_model: str,
    prompts: Sequence[str] = DEFAULT_PROMPTS,
    max_tokens: int = 128,
    min_top1_agreement: float = 0.95,
    max_kl_divergence: float = 0.05,
) -> dict[str, Any]:
    """Validate endpoints, models, and greedy parameters without issuing network requests."""
    clean_ref_model = assert_no_banned_model_identifier(ref_model)
    clean_agx_model = assert_no_banned_model_identifier(agx_model)
    clean_agx_url = validate_gateway_base_url(agx_base_url)
    clean_ref_url = ref_base_url.strip().rstrip("/")
    if not clean_ref_url.startswith(("http://", "https://")):
        raise ValueError(f"Invalid ref_base_url: {ref_base_url!r}")
    return {
        "schema_version": "agx-native-parity-plan/v1",
        "mode": "dry-plan",
        "ref_endpoint": {"base_url": clean_ref_url, "model": clean_ref_model},
        "agx_endpoint": {"base_url": clean_agx_url, "model": clean_agx_model},
        "decoding_contract": {
            "temperature": 0.0,
            "seed": 42,
            "logprobs": True,
            "top_logprobs": 5,
            "max_tokens": int(max_tokens),
        },
        "thresholds": {
            "min_top1_agreement": float(min_top1_agreement),
            "max_kl_divergence": float(max_kl_divergence),
        },
        "num_prompts": len(prompts),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="1-to-1 Native vs Strata-AGX greedy parity comparator")
    parser.add_argument("--mode", choices=("dry-plan", "live"), default="dry-plan")
    parser.add_argument("--ref-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--ref-model", default="qwen3-32b-native")
    parser.add_argument("--agx-base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    parser.add_argument("--agx-model", default="qwen3-32b-agx")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--min-top1-agreement", type=float, default=0.95)
    parser.add_argument("--max-kl-divergence", type=float, default=0.05)
    parser.add_argument("--prompts-file", type=Path, default=None)
    parser.add_argument("--save-reference", type=Path, default=None, help="Record reference greedy outputs to JSON and exit")
    parser.add_argument("--reference-json", type=Path, default=None, help="Load saved reference greedy outputs from JSON instead of querying --ref-base-url")
    parser.add_argument("--api-key-file", type=Path, default=None, help="File containing gateway API key")
    parser.add_argument("--ca-cert", type=Path, default=None, help="Path to gateway CA cert")
    parser.add_argument("--insecure-tls", action="store_true", help="Allow unverified TLS for local/lab gateway")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write JSON report")
    args = parser.parse_args(argv)

    prompts = list(DEFAULT_PROMPTS)
    if args.prompts_file is not None:
        prompts = [ln for ln in args.prompts_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    plan = build_parity_dry_plan(
        ref_base_url=args.ref_base_url,
        ref_model=args.ref_model,
        agx_base_url=args.agx_base_url,
        agx_model=args.agx_model,
        prompts=prompts,
        max_tokens=args.max_tokens,
        min_top1_agreement=args.min_top1_agreement,
        max_kl_divergence=args.max_kl_divergence,
    )
    if args.mode == "dry-plan":
        print(json.dumps(plan, indent=2))
        return 0

    prompts_sha256 = hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest()
    file_key = args.api_key_file.read_text(encoding="utf-8").strip() if (args.api_key_file and args.api_key_file.is_file()) else ""
    ref_key = file_key or os.environ.get("REF_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    agx_key = file_key or os.environ.get("AGX_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    if args.save_reference is not None:
        ref_records = [
            _query_openai_greedy(plan["ref_endpoint"]["base_url"], plan["ref_endpoint"]["model"], p, api_key=ref_key, max_tokens=args.max_tokens, ca_cert_path=args.ca_cert, insecure_tls=args.insecure_tls)
            for p in prompts
        ]
        args.save_reference.parent.mkdir(parents=True, exist_ok=True)
        args.save_reference.write_text(
            json.dumps(
                {
                    "model": plan["ref_endpoint"]["model"],
                    "prompts_sha256": prompts_sha256,
                    "max_tokens": int(args.max_tokens),
                    "records": ref_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved {len(ref_records)} reference records to {args.save_reference}")
        return 0

    if args.reference_json is not None:
        loaded = json.loads(args.reference_json.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict) or "records" not in loaded:
            raise ValueError("Reference JSON must be an object containing prompts_sha256, max_tokens, and records")
        if loaded.get("prompts_sha256") != prompts_sha256:
            raise ValueError(
                f"Reference JSON prompts_sha256 mismatch: expected {prompts_sha256}, got {loaded.get('prompts_sha256')!r}"
            )
        if loaded.get("max_tokens") != int(args.max_tokens):
            raise ValueError(
                f"Reference JSON max_tokens mismatch: expected {int(args.max_tokens)}, got {loaded.get('max_tokens')!r}"
            )
        ref_records = loaded["records"]
    else:
        ref_records = [
            _query_openai_greedy(plan["ref_endpoint"]["base_url"], plan["ref_endpoint"]["model"], p, api_key=ref_key, max_tokens=args.max_tokens, ca_cert_path=args.ca_cert, insecure_tls=args.insecure_tls)
            for p in prompts
        ]
    agx_records = [
        _query_openai_greedy(plan["agx_endpoint"]["base_url"], plan["agx_endpoint"]["model"], p, api_key=agx_key, max_tokens=args.max_tokens, ca_cert_path=args.ca_cert, insecure_tls=args.insecure_tls)
        for p in prompts
    ]
    report = compare_greedy_outputs(
        ref_records,
        agx_records,
        min_top1_agreement=args.min_top1_agreement,
        max_kl_divergence=args.max_kl_divergence,
    )
    out_json = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_json + "\n", encoding="utf-8")
    print(out_json)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
