#!/usr/bin/env python3
"""Strata-AGX Extended Mathematical KL, Row-Invariant Reduction, 40-Layer MoE Router-Flip,
and Cross-Node (`sm_89` vs `sm_86`) Numerical Fidelity Harness.

Zero hardcoded LAN IPs, hostnames, or credentials: all endpoints/keys are parameterized
via CLI flags or environment variables (`STRATA_KL_URL`, `STRATA_KL_API_KEY`, etc.).

Subcommands:
  - `capture`         : Capture Suite A-Extended (`T in {48, 64, 128, 256, 512}`) top-20 logprobs
                        (supports structured `strata_kl_suite_a_v2` FP32 ground-truth provenance envelope).
  - `compare`         : Compare candidate vs reference snapshots with `T < 256` short-prompt precision gate
                        and `forward_kl` / `reverse_kl` / `sym_kl` reporting.
  - `fp32-split-eval` : Evaluate candidate `--layer-split` snapshots against an FP32 ground-truth reference
                        with `prompt_set_sha256`, short-prompt `9/9`, and per-GPU VRAM floor/target gates.
  - `row-invariant`   : Verify logit/logprob invariance between solo (`c=1`) and concurrent/batched (`c=N`).
  - `router-flips`    : Analyze 40-layer cumulative MoE router-flip telemetry (`L00..L39`, `NE=256, K=8`).
  - `cross-node`      : Check `sm_89` (`BF16 PLE + W8A8`) vs `sm_86` (`Q8_0 PLE + K_GRP=32`) agreement
                        across `32K / 128K / 262K` contexts (logprobs + greedy output + needle parity).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
import re
import ssl
import statistics
import subprocess
import sys
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Callable, Sequence

SUITE_A_V2_SCHEMA = "strata_kl_suite_a_v2"
DEFAULT_VRAM_HARD_FLOOR_MIB = 600.0
DEFAULT_VRAM_TARGET_MIB = 1200.0

OTHER_FLOOR = 1e-7
PROB_EPS = 1e-12
LEGACY_FLOOR_LP = -30.0

DEFAULT_URL = os.environ.get("STRATA_KL_URL", "http://127.0.0.1:8080/v1/chat/completions")
DEFAULT_MODEL = os.environ.get("STRATA_KL_MODEL", "model")

DOMAINS: tuple[tuple[str, str], ...] = (
    ("code", "Inspect this systems synchronization trace and identify the invariant broken by non-atomic lock release: "),
    ("math", "Evaluate the modular congruence recurrence across sequential state transitions and summarize the steady value: "),
    ("ops", "Audit the GPU memory allocation ledger for slab fragmentation, page alignment, and eviction boundary violations: "),
)

FILLER_SENTENCES: tuple[str, ...] = (
    "Each transaction writes an ordered record with monotonic epoch counter and checksum verification before advancing the tail pointer.",
    "Workers pin resident tensors across four NUMA-aligned streams while isolating scratch allocations from active decode slots.",
    "When batch occupancy crosses threshold sixty-four, matrix cores tile input rows into aligned blocks with zero register spilling.",
    "Cache invalidation sweeps verify page-table generation tags and skip partial tail slices without disturbing pinned sink pages.",
)

# Calibrated word counts targeting actual prompt token buckets {48, 64, 128, 256, 512}.
SUITE_A_BUCKETS: tuple[tuple[int, int], ...] = (
    (48, 22),
    (64, 48),
    (128, 96),
    (256, 200),
    (512, 410),
)

DEFAULT_CROSS_NODE_CONTEXTS: tuple[int, ...] = (32768, 131072, 262144)


# ----------------------------------------------------------------------------
# Exact Statistical / Divergence Primitives
# ----------------------------------------------------------------------------

def legacy_union_sym_kl(p_lp: dict[str, float], q_lp: dict[str, float]) -> float:
    """Diagnostic-only legacy union-over-top20 symmetric KL with `-30.0` floor (NEVER gate on this)."""
    keys = set(p_lp) | set(q_lp)
    if not keys:
        return 0.0
    pw = {k: math.exp(float(p_lp.get(k, LEGACY_FLOOR_LP))) for k in keys}
    qw = {k: math.exp(float(q_lp.get(k, LEGACY_FLOOR_LP))) for k in keys}
    sp, sq = sum(pw.values()), sum(qw.values())
    if sp <= 0.0 or sq <= 0.0:
        return 0.0
    p = {k: v / sp for k, v in pw.items()}
    q = {k: v / sq for k, v in qw.items()}
    kl_pq = sum(p[k] * math.log(max(p[k], PROB_EPS) / max(q[k], PROB_EPS)) for k in keys)
    kl_qp = sum(q[k] * math.log(max(q[k], PROB_EPS) / max(p[k], PROB_EPS)) for k in keys)
    return 0.5 * (kl_pq + kl_qp)


def censored_sym_kl(base_lp: dict[str, float], cand_lp: dict[str, float]) -> dict[str, Any]:
    """Exact censored-tail symmetric KL, JS divergence, TV distance, and |d_logprob| over top-K maps.

    Uses `common = keys(base_lp) & keys(cand_lp)` plus one `<OTHER>` residual mass bucket
    (`max(1e-7, 1 - sum_common)`), eliminating rank-20/21 truncation artifacts.
    """
    common = sorted(set(base_lp) & set(cand_lp))
    p_base = {t: math.exp(float(base_lp[t])) for t in common}
    p_cand = {t: math.exp(float(cand_lp[t])) for t in common}

    sum_base = sum(p_base.values())
    sum_cand = sum(p_cand.values())
    if sum_base > 1.0:
        p_base = {t: v / sum_base for t, v in p_base.items()}
        sum_base = 1.0
    if sum_cand > 1.0:
        p_cand = {t: v / sum_cand for t, v in p_cand.items()}
        sum_cand = 1.0

    tail_mass_base = max(0.0, 1.0 - sum_base)
    tail_mass_cand = max(0.0, 1.0 - sum_cand)
    p_other_base = max(OTHER_FLOOR, tail_mass_base)
    p_other_cand = max(OTHER_FLOOR, tail_mass_cand)

    kl_pq = sum(p_base[t] * math.log(max(p_base[t], PROB_EPS) / max(p_cand[t], PROB_EPS)) for t in common)
    kl_qp = sum(p_cand[t] * math.log(max(p_cand[t], PROB_EPS) / max(p_base[t], PROB_EPS)) for t in common)
    common_kl = 0.5 * (kl_pq + kl_qp)

    other_pq = p_other_base * math.log(p_other_base / p_other_cand)
    other_qp = p_other_cand * math.log(p_other_cand / p_other_base)
    other_kl = 0.5 * (other_pq + other_qp)
    total_kl = common_kl + other_kl

    # Jensen-Shannon divergence and Total Variation over `common U {<OTHER>}`.
    js_sum = 0.0
    tv_sum = 0.0
    for t in common:
        pb, pc = max(p_base[t], PROB_EPS), max(p_cand[t], PROB_EPS)
        m = 0.5 * (pb + pc)
        js_sum += 0.5 * (pb * math.log(pb / m) + pc * math.log(pc / m))
        tv_sum += abs(p_base[t] - p_cand[t])
    m_other = 0.5 * (p_other_base + p_other_cand)
    js_sum += 0.5 * (p_other_base * math.log(p_other_base / m_other) + p_other_cand * math.log(p_other_cand / m_other))
    tv_sum += abs(tail_mass_base - tail_mass_cand)

    abs_dlps = [abs(float(base_lp[t]) - float(cand_lp[t])) for t in common]
    max_abs_dlp = max(abs_dlps) if abs_dlps else float("inf")
    med_abs_dlp = statistics.median(abs_dlps) if abs_dlps else float("inf")

    fwd_kl = kl_pq + other_pq
    rev_kl = kl_qp + other_qp
    return {
        "sym_kl": total_kl,
        "forward_kl": fwd_kl,
        "reverse_kl": rev_kl,
        "kl_pq": fwd_kl,
        "kl_qp": rev_kl,
        "js_div": js_sum,
        "tv_dist": 0.5 * tv_sum,
        "common_count": len(common),
        "common_kl": common_kl,
        "other_kl": other_kl,
        "tail_mass_base": tail_mass_base,
        "tail_mass_cand": tail_mass_cand,
        "max_abs_dlp": max_abs_dlp,
        "med_abs_dlp": med_abs_dlp,
        "legacy_union_kl": legacy_union_sym_kl(base_lp, cand_lp),
    }


# ----------------------------------------------------------------------------
# HTTP / OpenAI Client Helpers (Parameterized, Zero Hardcoded Secrets/IPs)
# ----------------------------------------------------------------------------

def resolve_api_key(api_key: str = "", api_key_file: str = "", env_var: str = "STRATA_KL_API_KEY") -> str:
    if api_key:
        return api_key.strip()
    if api_key_file:
        return Path(api_key_file).read_text(encoding="utf-8").strip()
    return os.environ.get(env_var, "").strip()


def normalize_chat_url(url: str) -> str:
    u = url.strip().rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return u + "/chat/completions"
    return u + "/v1/chat/completions"


def post_chat_completion(
    url: str,
    model: str,
    payload: dict[str, Any],
    *,
    api_key: str = "",
    timeout_s: float = 180.0,
    insecure: bool = False,
    session_id: str | None = None,
) -> dict[str, Any]:
    target = normalize_chat_url(url)
    parsed = urllib.parse.urlparse(target)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Unsupported endpoint URL: {url!r}")
    body = {"model": model, **payload}
    headers = {
        "Content-Type": "application/json",
        "X-Session-ID": session_id or f"agx-kl-{uuid.uuid4().hex[:10]}",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if parsed.scheme == "https":
        ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            parsed.hostname, parsed.port or 443, context=ctx, timeout=timeout_s
        )
    else:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout_s)
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    try:
        conn.request("POST", path, body=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} from {target}: {raw[:300]}")
        return json.loads(raw)
    finally:
        conn.close()


def extract_first_token_logprobs(resp: dict[str, Any]) -> tuple[str, dict[str, float], int]:
    ch = resp["choices"][0]
    lp_block = ch.get("logprobs") or {}
    entries = lp_block.get("content") or lp_block.get("reasoning_content") or []
    top = entries[0].get("top_logprobs") or [] if entries else []
    lp_map = {str(t["token"]): float(t["logprob"]) for t in top if "token" in t and "logprob" in t}
    top1 = str(top[0]["token"]) if top else str((ch.get("message") or {}).get("content") or "")
    ptok = int((resp.get("usage") or {}).get("prompt_tokens") or 0)
    return top1, lp_map, ptok


# ----------------------------------------------------------------------------
# 1. Suite A Extended KL & `T < 256` Short-Prompt Precision Gate
# ----------------------------------------------------------------------------

def make_suite_a_prompt(domain_prefix: str, target_words: int, sample_idx: int) -> str:
    words: list[str] = []
    idx = sample_idx
    while len(words) < target_words:
        words.extend(FILLER_SENTENCES[idx % len(FILLER_SENTENCES)].split())
        idx += 1
    body = " ".join(words[:target_words])
    return f"{domain_prefix}[probe-{sample_idx}] {body}\nRespond concisely with one token."


def compute_suite_a_prompt_set_sha256(buckets: Sequence[tuple[int, int]] = SUITE_A_BUCKETS) -> str:
    """Compute a deterministic SHA-256 over the canonical ordered Suite A-Extended prompt set."""
    h = hashlib.sha256()
    for bucket, target_words in buckets:
        for idx, (dom, prefix) in enumerate(DOMAINS):
            pid = f"T{int(bucket)}_{dom}"
            prompt = make_suite_a_prompt(prefix, int(target_words), int(bucket) * 10 + idx)
            h.update(f"{pid}\n{prompt}\n---\n".encode("utf-8"))
    return h.hexdigest()


def normalize_vram_snapshot(raw: Any) -> dict[str, Any]:
    """Normalize per-GPU VRAM telemetry from JSON or nvidia-smi into canonical structure."""
    gpus: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        if isinstance(raw.get("gpus"), list):
            for idx, item in enumerate(raw["gpus"]):
                free_mib = float(item["free_mib"])
                entry: dict[str, Any] = {"index": int(item.get("index", idx)), "free_mib": round(free_mib, 2)}
                if "used_mib" in item and item["used_mib"] is not None:
                    entry["used_mib"] = round(float(item["used_mib"]), 2)
                if "total_mib" in item and item["total_mib"] is not None:
                    entry["total_mib"] = round(float(item["total_mib"]), 2)
                gpus.append(entry)
        elif isinstance(raw.get("free_mib"), list):
            for idx, val in enumerate(raw["free_mib"]):
                gpus.append({"index": idx, "free_mib": round(float(val), 2)})
        elif raw and all(str(k).isdigit() for k in raw.keys()):
            for k in sorted(raw.keys(), key=lambda x: int(x)):
                v = raw[k]
                free_mib = float(v["free_mib"]) if isinstance(v, dict) else float(v)
                gpus.append({"index": int(k), "free_mib": round(free_mib, 2)})
        else:
            raise ValueError("Unsupported VRAM snapshot JSON schema.")
    elif isinstance(raw, list):
        for idx, item in enumerate(raw):
            if isinstance(item, dict):
                free_mib = float(item["free_mib"])
                entry = {"index": int(item.get("index", idx)), "free_mib": round(free_mib, 2)}
                if "used_mib" in item and item["used_mib"] is not None:
                    entry["used_mib"] = round(float(item["used_mib"]), 2)
                if "total_mib" in item and item["total_mib"] is not None:
                    entry["total_mib"] = round(float(item["total_mib"]), 2)
                gpus.append(entry)
            else:
                gpus.append({"index": idx, "free_mib": round(float(item), 2)})
    else:
        raise ValueError("Unsupported VRAM snapshot type.")

    if not gpus:
        raise ValueError("VRAM snapshot contains zero GPUs.")
    gpus.sort(key=lambda g: g["index"])
    min_free = min(g["free_mib"] for g in gpus)
    return {
        "gpus": gpus,
        "gpu_count": len(gpus),
        "min_free_mib": round(min_free, 2),
        "hard_floor_600_pass": min_free >= DEFAULT_VRAM_HARD_FLOOR_MIB,
        "target_1200_pass": min_free >= DEFAULT_VRAM_TARGET_MIB,
    }


def query_nvidia_smi_vram(*, timeout_s: float = 10.0) -> dict[str, Any]:
    """Query live per-GPU free/used/total VRAM (MiB) via `nvidia-smi`."""
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=True,
    )
    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        gpus.append(
            {
                "index": int(parts[0]),
                "free_mib": float(parts[1]),
                "used_mib": float(parts[2]),
                "total_mib": float(parts[3]),
            }
        )
    return normalize_vram_snapshot({"gpus": gpus})


def build_suite_a_envelope(
    rows: Sequence[dict[str, Any]],
    *,
    model: str = "",
    ground_truth_fp32: bool = False,
    handoff_mode: str = "",
    pf_handoff_bf16: int = 0,
    dec_handoff_bf16: int = 0,
    pf_p2p_direct: int = 0,
    layer_split: str = "",
    prompt_set_sha256: str = "",
    vram_snapshot: Any | None = None,
    buckets: Sequence[tuple[int, int]] = SUITE_A_BUCKETS,
) -> dict[str, Any]:
    """Wrap Suite A-Extended rows in a `strata_kl_suite_a_v2` provenance envelope.

    Enforces `pf_p2p_direct == 0`, `pf_handoff_bf16 == 0`, and `dec_handoff_bf16 == 0`
    whenever `ground_truth_fp32=True` (preventing FP32 P2P direct handoff mismatch in reference snapshots).
    """
    pf_bf16 = int(pf_handoff_bf16)
    dec_bf16 = int(dec_handoff_bf16)
    p2p_dir = int(pf_p2p_direct)
    mode = handoff_mode.strip()

    if ground_truth_fp32:
        if p2p_dir != 0:
            raise ValueError(
                f"FP32 ground-truth capture requires pf_p2p_direct == 0 (got {p2p_dir}); "
                "refusing capture to prevent P2P handoff drift."
            )
        if pf_bf16 != 0 or dec_bf16 != 0:
            raise ValueError(
                f"FP32 ground-truth capture requires pf_handoff_bf16 == 0 and dec_handoff_bf16 == 0 "
                f"(got pf={pf_bf16}, dec={dec_bf16})."
            )
        if not mode:
            mode = "fp32"
        if mode.lower() not in ("fp32", "fp32-0ulp"):
            raise ValueError(f"FP32 ground-truth capture requires fp32 handoff_mode (got {mode!r}).")
    else:
        if not mode:
            mode = "bf16" if (pf_bf16 > 0 or dec_bf16 > 0) else "fp32"

    vram_norm = normalize_vram_snapshot(vram_snapshot) if vram_snapshot is not None else None
    return {
        "schema": SUITE_A_V2_SCHEMA,
        "ground_truth_fp32": bool(ground_truth_fp32),
        "handoff_mode": mode,
        "pf_handoff_bf16": pf_bf16,
        "dec_handoff_bf16": dec_bf16,
        "pf_p2p_direct": p2p_dir,
        "layer_split": str(layer_split),
        "prompt_set_sha256": prompt_set_sha256 or compute_suite_a_prompt_set_sha256(buckets),
        "vram_snapshot": vram_norm,
        "model": str(model),
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rows": list(rows),
    }


def extract_suite_a_snapshot(data: Any) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Load either a legacy bare list snapshot or a `strata_kl_suite_a_v2` provenance envelope."""
    if isinstance(data, list):
        return list(data), None
    if isinstance(data, dict) and isinstance(data.get("rows"), list):
        return list(data["rows"]), data
    raise ValueError("Suite A snapshot must be a JSON list of rows or a strata_kl_suite_a_v2 envelope object.")


def capture_suite_a(
    url: str,
    model: str,
    *,
    api_key: str = "",
    insecure: bool = False,
    timeout_s: float = 180.0,
    buckets: Sequence[tuple[int, int]] = SUITE_A_BUCKETS,
    transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bucket, target_words in buckets:
        for idx, (dom, prefix) in enumerate(DOMAINS):
            prompt = make_suite_a_prompt(prefix, target_words, bucket * 10 + idx)
            payload = {
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": 1,
                "repetition_penalty": 1.0,
                "stream": False,
                "logprobs": True,
                "top_logprobs": 20,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            resp = (
                transport(payload)
                if transport is not None
                else post_chat_completion(url, model, payload, api_key=api_key, timeout_s=timeout_s, insecure=insecure)
            )
            top1, lp_map, ptok = extract_first_token_logprobs(resp)
            rows.append(
                {
                    "id": f"T{bucket}_{dom}",
                    "bucket": int(bucket),
                    "domain": dom,
                    "prompt_tokens": ptok,
                    "top1": top1,
                    "top_lp": lp_map,
                }
            )
    return rows


def compare_suite_a(
    ref: Sequence[dict[str, Any]] | dict[str, Any],
    cand: Sequence[dict[str, Any]] | dict[str, Any],
    *,
    short_threshold_tokens: int = 256,
    short_max_kl: float = 0.005,
    short_mean_kl: float = 0.001,
    short_min_top1: float = 1.0,
    overall_max_kl: float = 0.02,
    overall_mean_kl: float = 0.005,
    overall_min_top1: float = 0.90,
) -> dict[str, Any]:
    """Compare Suite A-Extended snapshots and evaluate the `T < 256` short-prompt precision gate."""
    ref_rows, _ = extract_suite_a_snapshot(ref)
    cand_rows, _ = extract_suite_a_snapshot(cand)
    if not cand_rows:
        raise ValueError("Candidate snapshot list is empty.")
    ref_map = {str(r["id"]): r for r in ref_rows}
    per_prompt: list[dict[str, Any]] = []
    per_bucket: dict[str, dict[str, Any]] = {}

    short_kls: list[float] = []
    short_fwd_kls: list[float] = []
    short_rev_kls: list[float] = []
    short_top1 = 0
    long_kls: list[float] = []
    long_fwd_kls: list[float] = []
    long_rev_kls: list[float] = []
    long_top1 = 0
    all_kls: list[float] = []
    all_fwd_kls: list[float] = []
    all_rev_kls: list[float] = []
    all_js: list[float] = []
    all_dlps: list[float] = []
    top1_ok = 0

    for r in cand_rows:
        pid = str(r["id"])
        if pid not in ref_map:
            raise KeyError(f"Prompt id {pid!r} missing from reference snapshot.")
        rr = ref_map[pid]
        diag = censored_sym_kl(rr["top_lp"], r["top_lp"])
        t1 = rr["top1"] == r["top1"]
        if t1:
            top1_ok += 1

        bucket = int(r["bucket"])
        ptok = int(r.get("prompt_tokens") or bucket)
        is_short = bucket < short_threshold_tokens

        all_kls.append(diag["sym_kl"])
        all_fwd_kls.append(diag["forward_kl"])
        all_rev_kls.append(diag["reverse_kl"])
        all_js.append(diag["js_div"])
        if math.isfinite(diag["max_abs_dlp"]):
            all_dlps.append(diag["max_abs_dlp"])
        if is_short:
            short_kls.append(diag["sym_kl"])
            short_fwd_kls.append(diag["forward_kl"])
            short_rev_kls.append(diag["reverse_kl"])
            if t1:
                short_top1 += 1
        else:
            long_kls.append(diag["sym_kl"])
            long_fwd_kls.append(diag["forward_kl"])
            long_rev_kls.append(diag["reverse_kl"])
            if t1:
                long_top1 += 1

        per_prompt.append(
            {
                "id": pid,
                "bucket": bucket,
                "regime": "short_lt_256" if is_short else "long_ge_256",
                "prompt_tokens": ptok,
                "top1_match": t1,
                "top1_base": rr["top1"],
                "top1_cand": r["top1"],
                "forward_kl": round(diag["forward_kl"], 6),
                "reverse_kl": round(diag["reverse_kl"], 6),
                "sym_kl": round(diag["sym_kl"], 6),
                "js_div": round(diag["js_div"], 6),
                "tv_dist": round(diag["tv_dist"], 6),
                "common_count": diag["common_count"],
                "max_abs_dlp": round(diag["max_abs_dlp"], 6) if math.isfinite(diag["max_abs_dlp"]) else None,
                "legacy_union_kl": round(diag["legacy_union_kl"], 6),
            }
        )

        bkey = str(bucket)
        ent = per_bucket.setdefault(
            bkey, {"kls": [], "fwd_kls": [], "rev_kls": [], "top1_ok": 0, "n": 0, "ptoks": []}
        )
        ent["kls"].append(diag["sym_kl"])
        ent["fwd_kls"].append(diag["forward_kl"])
        ent["rev_kls"].append(diag["reverse_kl"])
        ent["ptoks"].append(ptok)
        ent["n"] += 1
        if t1:
            ent["top1_ok"] += 1

    bucket_summary = {
        b: {
            "prompt_tokens": ent["ptoks"],
            "top1_match": f"{ent['top1_ok']}/{ent['n']}",
            "max_kl": round(max(ent["kls"]), 6),
            "mean_kl": round(sum(ent["kls"]) / ent["n"], 6),
            "max_sym_kl": round(max(ent["kls"]), 6),
            "mean_sym_kl": round(sum(ent["kls"]) / ent["n"], 6),
            "max_forward_kl": round(max(ent["fwd_kls"]), 6),
            "mean_forward_kl": round(sum(ent["fwd_kls"]) / ent["n"], 6),
            "max_reverse_kl": round(max(ent["rev_kls"]), 6),
            "mean_reverse_kl": round(sum(ent["rev_kls"]) / ent["n"], 6),
        }
        for b, ent in per_bucket.items()
    }

    total_n = len(cand_rows)
    overall_max = max(all_kls)
    overall_mean = sum(all_kls) / total_n
    overall_max_fwd = max(all_fwd_kls)
    overall_mean_fwd = sum(all_fwd_kls) / total_n
    overall_max_rev = max(all_rev_kls)
    overall_mean_rev = sum(all_rev_kls) / total_n
    overall_top1_rate = top1_ok / total_n

    short_n = len(short_kls)
    short_max = max(short_kls) if short_kls else 0.0
    short_mean = (sum(short_kls) / short_n) if short_n else 0.0
    short_max_fwd = max(short_fwd_kls) if short_fwd_kls else 0.0
    short_mean_fwd = (sum(short_fwd_kls) / short_n) if short_n else 0.0
    short_max_rev = max(short_rev_kls) if short_rev_kls else 0.0
    short_mean_rev = (sum(short_rev_kls) / short_n) if short_n else 0.0
    short_top1_rate = (short_top1 / short_n) if short_n else 1.0

    long_n = len(long_kls)
    long_max = max(long_kls) if long_kls else 0.0
    long_mean = (sum(long_kls) / long_n) if long_n else 0.0
    long_max_fwd = max(long_fwd_kls) if long_fwd_kls else 0.0
    long_mean_fwd = (sum(long_fwd_kls) / long_n) if long_n else 0.0
    long_max_rev = max(long_rev_kls) if long_rev_kls else 0.0
    long_mean_rev = (sum(long_rev_kls) / long_n) if long_n else 0.0

    failures: list[str] = []
    if short_n > 0:
        if short_max > short_max_kl:
            failures.append(f"short-prompt (T<{short_threshold_tokens}) max_kl={short_max:.6f} > {short_max_kl}")
        if short_mean > short_mean_kl:
            failures.append(f"short-prompt (T<{short_threshold_tokens}) mean_kl={short_mean:.6f} > {short_mean_kl}")
        if short_top1_rate < short_min_top1:
            failures.append(f"short-prompt (T<{short_threshold_tokens}) top1={short_top1}/{short_n} < {short_min_top1:.3f}")
    if overall_max > overall_max_kl:
        failures.append(f"overall max_kl={overall_max:.6f} > {overall_max_kl}")
    if overall_mean > overall_mean_kl:
        failures.append(f"overall mean_kl={overall_mean:.6f} > {overall_mean_kl}")
    if overall_top1_rate < overall_min_top1:
        failures.append(f"overall top1={top1_ok}/{total_n} < {overall_min_top1:.3f}")

    return {
        "metric": "censored_tail_sym_kl_other_bucket",
        "pass": len(failures) == 0,
        "failures": failures,
        "total_top1_match": f"{top1_ok}/{total_n}",
        "overall_max_kl": round(overall_max, 6),
        "overall_mean_kl": round(overall_mean, 6),
        "overall_max_sym_kl": round(overall_max, 6),
        "overall_mean_sym_kl": round(overall_mean, 6),
        "overall_max_forward_kl": round(overall_max_fwd, 6),
        "overall_mean_forward_kl": round(overall_mean_fwd, 6),
        "overall_max_reverse_kl": round(overall_max_rev, 6),
        "overall_mean_reverse_kl": round(overall_mean_rev, 6),
        "overall_max_js": round(max(all_js), 6),
        "overall_max_abs_dlp": round(max(all_dlps), 6) if all_dlps else None,
        "short_prompt_gate": {
            "threshold_tokens": short_threshold_tokens,
            "count": short_n,
            "top1_match": f"{short_top1}/{short_n}",
            "max_kl": round(short_max, 6),
            "mean_kl": round(short_mean, 6),
            "max_sym_kl": round(short_max, 6),
            "mean_sym_kl": round(short_mean, 6),
            "max_forward_kl": round(short_max_fwd, 6),
            "mean_forward_kl": round(short_mean_fwd, 6),
            "max_reverse_kl": round(short_max_rev, 6),
            "mean_reverse_kl": round(short_mean_rev, 6),
            "pass": short_max <= short_max_kl and short_mean <= short_mean_kl and short_top1_rate >= short_min_top1,
        },
        "long_tc_regime": {
            "count": long_n,
            "top1_match": f"{long_top1}/{long_n}",
            "max_kl": round(long_max, 6),
            "mean_kl": round(long_mean, 6),
            "max_sym_kl": round(long_max, 6),
            "mean_sym_kl": round(long_mean, 6),
            "max_forward_kl": round(long_max_fwd, 6),
            "mean_forward_kl": round(long_mean_fwd, 6),
            "max_reverse_kl": round(long_max_rev, 6),
            "mean_reverse_kl": round(long_mean_rev, 6),
        },
        "per_bucket": bucket_summary,
        "per_prompt": per_prompt,
    }


def validate_fp32_ground_truth_ref(ref_meta: dict[str, Any] | None) -> list[str]:
    """Validate that a Suite A reference snapshot is a true FP32 ground-truth capture."""
    errs: list[str] = []
    if ref_meta is None:
        return ["reference snapshot is a bare list without strata_kl_suite_a_v2 FP32 ground-truth provenance"]
    if ref_meta.get("schema") != SUITE_A_V2_SCHEMA:
        errs.append(f"reference schema={ref_meta.get('schema')!r} != {SUITE_A_V2_SCHEMA!r}")
    if ref_meta.get("ground_truth_fp32") is not True:
        errs.append("reference ground_truth_fp32 is not true")
    if int(ref_meta.get("pf_p2p_direct", -1)) != 0:
        errs.append(f"reference pf_p2p_direct={ref_meta.get('pf_p2p_direct')!r} != 0 (P2P ground-truth trap)")
    if int(ref_meta.get("pf_handoff_bf16", -1)) != 0:
        errs.append(f"reference pf_handoff_bf16={ref_meta.get('pf_handoff_bf16')!r} != 0")
    if int(ref_meta.get("dec_handoff_bf16", -1)) != 0:
        errs.append(f"reference dec_handoff_bf16={ref_meta.get('dec_handoff_bf16')!r} != 0")
    return errs


def evaluate_fp32_splits(
    ref_data: Any,
    candidates: Sequence[tuple[str, Any, Any | None]],
    *,
    allow_non_fp32_ref: bool = False,
    short_threshold_tokens: int = 256,
    short_max_kl: float = 0.005,
    short_mean_kl: float = 0.001,
    short_min_top1: float = 1.0,
    overall_max_kl: float = 0.02,
    overall_mean_kl: float = 0.005,
    overall_min_top1: float = 0.90,
    vram_hard_floor_mib: float = DEFAULT_VRAM_HARD_FLOOR_MIB,
    vram_target_mib: float = DEFAULT_VRAM_TARGET_MIB,
    require_vram: bool = False,
) -> dict[str, Any]:
    """Evaluate one or more candidate layer-split snapshots against an FP32 ground-truth reference."""
    ref_rows, ref_meta = extract_suite_a_snapshot(ref_data)
    ref_errors = validate_fp32_ground_truth_ref(ref_meta)
    if ref_errors and not allow_non_fp32_ref:
        raise ValueError("Invalid FP32 ground-truth reference: " + "; ".join(ref_errors))

    ref_sha = str(ref_meta.get("prompt_set_sha256") or "") if ref_meta else ""
    results: list[dict[str, Any]] = []

    for split_hint, cand_data, vram_override in candidates:
        cand_rows, cand_meta = extract_suite_a_snapshot(cand_data)
        split_name = str(split_hint or (cand_meta.get("layer_split") if cand_meta else "") or "unspecified")
        cand_sha = str(cand_meta.get("prompt_set_sha256") or "") if cand_meta else ""

        cmp_res = compare_suite_a(
            ref_rows,
            cand_rows,
            short_threshold_tokens=short_threshold_tokens,
            short_max_kl=short_max_kl,
            short_mean_kl=short_mean_kl,
            short_min_top1=short_min_top1,
            overall_max_kl=overall_max_kl,
            overall_mean_kl=overall_mean_kl,
            overall_min_top1=overall_min_top1,
        )
        failures = list(cmp_res["failures"])

        sha_match: bool | None = None
        if ref_sha and cand_sha:
            sha_match = (ref_sha == cand_sha)
            if not sha_match:
                failures.append(f"prompt_set_sha256 mismatch (ref={ref_sha[:12]} != cand={cand_sha[:12]})")

        short_gate = cmp_res["short_prompt_gate"]
        if short_gate["count"] < 9:
            failures.append(f"short-prompt coverage {short_gate['count']}/9 < 9/9")

        raw_vram = vram_override if vram_override is not None else (cand_meta.get("vram_snapshot") if cand_meta else None)
        vram_norm = normalize_vram_snapshot(raw_vram) if raw_vram is not None else None
        min_free_mib: float | None = None
        vram_floor_pass: bool | None = None
        vram_target_pass = False
        if vram_norm is not None:
            min_free_mib = float(vram_norm["min_free_mib"])
            vram_floor_pass = min_free_mib >= vram_hard_floor_mib
            vram_target_pass = min_free_mib >= vram_target_mib
            if not vram_floor_pass:
                failures.append(
                    f"per-GPU min_free_mib={min_free_mib:.2f} < hard floor {vram_hard_floor_mib:.2f} MiB"
                )
        elif require_vram:
            vram_floor_pass = False
            failures.append("missing per-GPU VRAM snapshot (--vram-json / --query-nvidia-smi / envelope.vram_snapshot)")

        results.append(
            {
                "layer_split": split_name,
                "pass": len(failures) == 0,
                "failures": failures,
                "prompt_set_sha256_match": sha_match,
                "handoff_mode": (cand_meta.get("handoff_mode") if cand_meta else None),
                "pf_handoff_bf16": (cand_meta.get("pf_handoff_bf16") if cand_meta else None),
                "dec_handoff_bf16": (cand_meta.get("dec_handoff_bf16") if cand_meta else None),
                "pf_p2p_direct": (cand_meta.get("pf_p2p_direct") if cand_meta else None),
                "total_top1_match": cmp_res["total_top1_match"],
                "short_prompt_top1_match": short_gate["top1_match"],
                "short_prompt_pass": bool(short_gate["pass"] and short_gate["count"] >= 9),
                "overall_max_sym_kl": cmp_res["overall_max_sym_kl"],
                "overall_mean_sym_kl": cmp_res["overall_mean_sym_kl"],
                "overall_max_forward_kl": cmp_res["overall_max_forward_kl"],
                "overall_mean_forward_kl": cmp_res["overall_mean_forward_kl"],
                "overall_max_reverse_kl": cmp_res["overall_max_reverse_kl"],
                "overall_mean_reverse_kl": cmp_res["overall_mean_reverse_kl"],
                "min_free_mib": min_free_mib,
                "vram_floor_mib": vram_hard_floor_mib,
                "vram_target_mib": vram_target_mib,
                "vram_floor_pass": vram_floor_pass,
                "vram_target_pass": vram_target_pass,
                "vram_snapshot": vram_norm,
                "comparison": cmp_res,
            }
        )

    results.sort(
        key=lambda e: (
            not e["pass"],
            not e["vram_target_pass"],
            -(e["min_free_mib"] if e["min_free_mib"] is not None else -1.0),
            e["overall_max_sym_kl"],
            e["layer_split"],
        )
    )

    all_pass = bool(results) and all(r["pass"] for r in results)
    return {
        "gate": "fp32_split_eval",
        "schema": SUITE_A_V2_SCHEMA,
        "pass": all_pass,
        "allow_non_fp32_ref": bool(allow_non_fp32_ref),
        "ref_ground_truth_fp32": bool(ref_meta.get("ground_truth_fp32")) if ref_meta else False,
        "ref_layer_split": (ref_meta.get("layer_split") if ref_meta else None),
        "ref_prompt_set_sha256": ref_sha or None,
        "vram_hard_floor_mib": vram_hard_floor_mib,
        "vram_target_mib": vram_target_mib,
        "evaluated_count": len(results),
        "passing_count": sum(1 for r in results if r["pass"]),
        "leaderboard": results,
    }


def render_fp32_split_leaderboard_md(report: dict[str, Any]) -> str:
    """Render deterministic Markdown leaderboard for `fp32-split-eval`."""
    lines = [
        "# FP32 Ground-Truth Layer-Split Evaluation Leaderboard",
        "",
        f"- Reference FP32 Ground Truth: `{report.get('ref_ground_truth_fp32')}`"
        f" (split=`{report.get('ref_layer_split') or 'n/a'}`,"
        f" prompt_set_sha256=`{(report.get('ref_prompt_set_sha256') or 'n/a')[:12]}`)",
        f"- VRAM Hard Floor: `>= {report.get('vram_hard_floor_mib', DEFAULT_VRAM_HARD_FLOOR_MIB):.0f} MiB` |"
        f" Target: `>= {report.get('vram_target_mib', DEFAULT_VRAM_TARGET_MIB):.0f} MiB`",
        "",
        "| Split | Status | Short (T<256) | Top-1 | Max Sym KL | Mean Sym KL | Max Fwd KL | Max Rev KL | Min Free VRAM (MiB) | 1200 MiB Target |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in report.get("leaderboard") or []:
        status = "PASS" if row["pass"] else "FAIL"
        short_str = f"{row['short_prompt_top1_match']} ({'PASS' if row['short_prompt_pass'] else 'FAIL'})"
        vram_str = f"{row['min_free_mib']:.1f}" if row["min_free_mib"] is not None else "n/a"
        tgt_str = (
            "PASS" if row["vram_target_pass"] else ("MISS" if row["min_free_mib"] is not None else "n/a")
        )
        lines.append(
            f"| `{row['layer_split']}` | **{status}** | {short_str} | {row['total_top1_match']}"
            f" | {row['overall_max_sym_kl']:.6f} | {row['overall_mean_sym_kl']:.6f}"
            f" | {row['overall_max_forward_kl']:.6f} | {row['overall_max_reverse_kl']:.6f}"
            f" | {vram_str} | {tgt_str} |"
        )
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------
# 2. Row-Invariant Reduction Check (Solo vs Concurrent / Batched Cohort)
# ----------------------------------------------------------------------------

def check_row_invariance(
    solo_rows: Sequence[dict[str, Any]],
    batch_rows: Sequence[dict[str, Any]],
    *,
    max_kl: float = 1e-4,
    max_abs_dlp: float = 0.01,
    require_top1_exact: bool = True,
) -> dict[str, Any]:
    """Check token-row numerical invariance between solo (`c=1`) and concurrent/batched evaluation."""
    if not solo_rows or not batch_rows:
        raise ValueError("solo_rows and batch_rows must both be non-empty.")
    solo_map = {str(r["id"]): r for r in solo_rows}
    results: list[dict[str, Any]] = []
    worst_kl = 0.0
    worst_dlp = 0.0
    top1_matches = 0
    exact_lp_matches = 0

    for br in batch_rows:
        pid = str(br["id"])
        if pid not in solo_map:
            raise KeyError(f"Batch prompt id {pid!r} missing from solo snapshot.")
        sr = solo_map[pid]
        diag = censored_sym_kl(sr["top_lp"], br["top_lp"])
        t1 = sr["top1"] == br["top1"]
        exact_lp = sr["top_lp"] == br["top_lp"]
        if t1:
            top1_matches += 1
        if exact_lp:
            exact_lp_matches += 1
        worst_kl = max(worst_kl, diag["sym_kl"])
        if math.isfinite(diag["max_abs_dlp"]):
            worst_dlp = max(worst_dlp, diag["max_abs_dlp"])
        results.append(
            {
                "id": pid,
                "top1_match": t1,
                "exact_logprobs": exact_lp,
                "sym_kl": round(diag["sym_kl"], 8),
                "max_abs_dlp": round(diag["max_abs_dlp"], 8) if math.isfinite(diag["max_abs_dlp"]) else None,
            }
        )

    n = len(results)
    failures: list[str] = []
    if worst_kl > max_kl:
        failures.append(f"row-invariant max_kl={worst_kl:.8f} > {max_kl}")
    if worst_dlp > max_abs_dlp:
        failures.append(f"row-invariant max_abs_dlp={worst_dlp:.8f} > {max_abs_dlp}")
    if require_top1_exact and top1_matches < n:
        failures.append(f"row-invariant top1_match={top1_matches}/{n} < 100%")

    return {
        "gate": "row_invariant_reduction",
        "pass": len(failures) == 0,
        "failures": failures,
        "count": n,
        "top1_match": f"{top1_matches}/{n}",
        "exact_logprobs_match": f"{exact_lp_matches}/{n}",
        "max_kl": round(worst_kl, 8),
        "max_abs_dlp": round(worst_dlp, 8),
        "per_prompt": results,
    }


def run_live_row_invariance(
    url: str,
    model: str,
    *,
    api_key: str = "",
    insecure: bool = False,
    timeout_s: float = 180.0,
    concurrency: int = 4,
    transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prompts = [
        (f"RI_{i}", make_suite_a_prompt(DOMAINS[i % len(DOMAINS)][1], 64 + 32 * (i % 4), 700 + i))
        for i in range(max(2, concurrency))
    ]

    def _call(pid: str, prompt: str) -> dict[str, Any]:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 1,
            "repetition_penalty": 1.0,
            "stream": False,
            "logprobs": True,
            "top_logprobs": 20,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp = (
            transport(payload)
            if transport is not None
            else post_chat_completion(url, model, payload, api_key=api_key, timeout_s=timeout_s, insecure=insecure)
        )
        top1, lp_map, ptok = extract_first_token_logprobs(resp)
        return {"id": pid, "prompt_tokens": ptok, "top1": top1, "top_lp": lp_map}

    solo_rows = [_call(pid, p) for pid, p in prompts]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        futs = [pool.submit(_call, pid, p) for pid, p in prompts]
        batch_rows = [f.result() for f in futs]
    return solo_rows, batch_rows


# ----------------------------------------------------------------------------
# 3. 40-Layer Cumulative MoE Router-Flip Telemetry Analyzer
# ----------------------------------------------------------------------------

_ROUTER_TRACE_RE = re.compile(
    r"ROUTER\s+L=(\d+)\s+T=(\d+)\s+ids=([0-9,]+)(?:\s+w=([0-9eE.+\-,]+))?"
)


def parse_router_trace_text(text: str) -> dict[str, Any]:
    """Parse stderr/trace lines of form `ROUTER L=0 T=0 ids=1,2,3,4,5,6,7,8 w=0.2,...` into JSON schema."""
    by_layer: dict[int, dict[int, dict[str, Any]]] = {}
    for line in text.splitlines():
        m = _ROUTER_TRACE_RE.search(line)
        if not m:
            continue
        layer = int(m.group(1))
        tok = int(m.group(2))
        ids = [int(x) for x in m.group(3).split(",") if x]
        weights = [float(x) for x in m.group(4).split(",") if x] if m.group(4) else []
        by_layer.setdefault(layer, {})[tok] = {"token_idx": tok, "topk_ids": ids, "topk_weights": weights}
    layers = [
        {"layer": lyr, "tokens": [by_layer[lyr][t] for t in sorted(by_layer[lyr])]}
        for lyr in sorted(by_layer)
    ]
    return {"layers": layers}


def load_router_telemetry(path: str | Path) -> dict[str, Any]:
    raw = Path(path).read_text(encoding="utf-8")
    stripped = raw.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        data = json.loads(raw)
        return {"layers": data} if isinstance(data, list) else data
    return parse_router_trace_text(raw)


def analyze_moe_router_flips(
    base_data: dict[str, Any],
    cand_data: dict[str, Any],
    *,
    expected_layers: int = 40,
    top_k: int = 8,
    max_total_flips: int = 0,
    max_flip_rate: float = 0.0,
    max_cum_rel_l2: float = 1e-3,
) -> dict[str, Any]:
    """Analyze cumulative MoE router-flip drift across layers (`L00..L39`, `NE=256, top_k=8`).

    Computes per-layer and cumulative top-K set flips (symmetric diff / 2), top-1 flips,
    order flips, Jaccard similarity, gating weight L1 drift, logit relative L2 error,
    first divergence layer, and late-vs-early cascade amplification factor.
    """
    base_layers = {int(entry["layer"]): entry.get("tokens") or [] for entry in (base_data.get("layers") or [])}
    cand_layers = {int(entry["layer"]): entry.get("tokens") or [] for entry in (cand_data.get("layers") or [])}
    common_layers = sorted(set(base_layers) & set(cand_layers))
    if not common_layers:
        raise ValueError("No overlapping MoE layers found between base and candidate telemetry.")

    per_layer: list[dict[str, Any]] = []
    total_flips = 0
    total_slots = 0
    total_top1_flips = 0
    total_order_flips = 0
    first_div_layer: int | None = None
    cum_sq_err = 0.0
    cum_sq_ref = 0.0
    max_weight_l1_all = 0.0
    max_logit_abs_all = 0.0

    for lyr in common_layers:
        btoks = base_layers[lyr]
        ctoks = cand_layers[lyr]
        nt = min(len(btoks), len(ctoks))
        lyr_flips = 0
        lyr_slots = 0
        lyr_top1 = 0
        lyr_order = 0
        jaccards: list[float] = []
        lyr_wl1 = 0.0
        lyr_sq_err = 0.0
        lyr_sq_ref = 0.0
        lyr_max_logit = 0.0

        for idx in range(nt):
            b_ids = [int(x) for x in (btoks[idx].get("topk_ids") or [])][:top_k]
            c_ids = [int(x) for x in (ctoks[idx].get("topk_ids") or [])][:top_k]
            k_eff = max(len(b_ids), len(c_ids), 1)
            sb, sc = set(b_ids), set(c_ids)
            flips = len(sb ^ sc) // 2 + (len(sb ^ sc) % 2)
            lyr_flips += flips
            lyr_slots += k_eff
            if b_ids and c_ids and b_ids[0] != c_ids[0]:
                lyr_top1 += 1
            if b_ids != c_ids:
                lyr_order += 1
            union = len(sb | sc)
            jaccards.append((len(sb & sc) / union) if union else 1.0)

            bw = btoks[idx].get("topk_weights") or []
            cw = ctoks[idx].get("topk_weights") or []
            if bw and cw:
                bmap = {b_ids[i]: float(bw[i]) for i in range(min(len(b_ids), len(bw)))}
                cmap = {c_ids[i]: float(cw[i]) for i in range(min(len(c_ids), len(cw)))}
                wl1 = sum(abs(bmap.get(e, 0.0) - cmap.get(e, 0.0)) for e in (set(bmap) | set(cmap)))
                lyr_wl1 = max(lyr_wl1, wl1)

            blog = btoks[idx].get("logits") or []
            clog = ctoks[idx].get("logits") or []
            if blog and clog and len(blog) == len(clog):
                for bv, cv in zip(blog, clog):
                    d = float(cv) - float(bv)
                    lyr_sq_err += d * d
                    lyr_sq_ref += float(bv) * float(bv)
                    lyr_max_logit = max(lyr_max_logit, abs(d))

        if lyr_flips > 0 and first_div_layer is None:
            first_div_layer = lyr
        total_flips += lyr_flips
        total_slots += lyr_slots
        total_top1_flips += lyr_top1
        total_order_flips += lyr_order
        cum_sq_err += lyr_sq_err
        cum_sq_ref += lyr_sq_ref
        max_weight_l1_all = max(max_weight_l1_all, lyr_wl1)
        max_logit_abs_all = max(max_logit_abs_all, lyr_max_logit)
        lyr_rel_l2 = math.sqrt(lyr_sq_err / lyr_sq_ref) if lyr_sq_ref > 0.0 else 0.0

        per_layer.append(
            {
                "layer": lyr,
                "tokens": nt,
                "top_k_flips": lyr_flips,
                "flip_rate": round(lyr_flips / max(1, lyr_slots), 6),
                "top1_flips": lyr_top1,
                "order_flips": lyr_order,
                "mean_jaccard": round(sum(jaccards) / max(1, len(jaccards)), 6),
                "max_weight_l1": round(lyr_wl1, 6),
                "rel_l2": round(lyr_rel_l2, 6),
                "max_logit_abs": round(lyr_max_logit, 6),
            }
        )

    flip_rate = total_flips / max(1, total_slots)
    cum_rel_l2 = math.sqrt(cum_sq_err / cum_sq_ref) if cum_sq_ref > 0.0 else 0.0
    q = max(1, len(per_layer) // 4)
    early_flips = sum(x["top_k_flips"] for x in per_layer[:q])
    late_flips = sum(x["top_k_flips"] for x in per_layer[-q:])
    amplification = (late_flips / max(1, early_flips)) if late_flips > 0 else 0.0

    failures: list[str] = []
    if total_flips > max_total_flips:
        failures.append(f"total_router_flips={total_flips} > {max_total_flips}")
    if flip_rate > max_flip_rate:
        failures.append(f"router_flip_rate={flip_rate:.6f} > {max_flip_rate}")
    if cum_sq_ref > 0.0 and cum_rel_l2 > max_cum_rel_l2:
        failures.append(f"cum_logit_rel_l2={cum_rel_l2:.6f} > {max_cum_rel_l2}")

    return {
        "gate": "moe_40layer_router_flips",
        "pass": len(failures) == 0,
        "failures": failures,
        "layers_analyzed": len(common_layers),
        "expected_layers": expected_layers,
        "layer_coverage_complete": len(common_layers) >= expected_layers,
        "total_flips": total_flips,
        "total_expert_slots": total_slots,
        "flip_rate": round(flip_rate, 6),
        "top1_flips": total_top1_flips,
        "order_flips": total_order_flips,
        "first_divergence_layer": first_div_layer,
        "late_vs_early_amplification": round(amplification, 3),
        "max_weight_l1": round(max_weight_l1_all, 6),
        "max_logit_abs": round(max_logit_abs_all, 6),
        "cum_rel_l2": round(cum_rel_l2, 6),
        "per_layer": per_layer,
    }


# ----------------------------------------------------------------------------
# 4. Cross-Node `sm_89` (BF16 PLE + W8A8) vs `sm_86` (Q8_0 PLE + K_GRP=32)
#    Agreement Checker at `32K / 128K / 262K`
# ----------------------------------------------------------------------------

def build_long_context_probe(target_tokens: int, *, seed_tag: int = 1, chars_per_token: float = 4.2) -> tuple[str, str]:
    """Build deterministic long-context prompt targeting `target_tokens` with an embedded needle."""
    needle = f"COBALT-SIGMA-{target_tokens}-{seed_tag * 733 % 997:03d}"
    header = (
        "You are verifying long-context numerical fidelity across GPU architectures. "
        "Read the full telemetry log below and answer with ONLY the exact verification code.\n\n"
    )
    footer = "\n\nQuestion: What is the exact VERIFICATION_CODE recorded in the telemetry log? Reply with the code only."
    needle_line = f"[TELEMETRY-ANCHOR] VERIFICATION_CODE={needle} CHECKSUM_STATUS=OK\n"
    budget_chars = max(256, int(target_tokens * chars_per_token) - len(header) - len(footer) - len(needle_line))

    chunks: list[str] = []
    cur_len = 0
    idx = seed_tag * 17
    needle_pos = budget_chars // 2
    inserted = False
    while cur_len < budget_chars:
        if not inserted and cur_len >= needle_pos:
            chunks.append(needle_line)
            cur_len += len(needle_line)
            inserted = True
        sent = f"[seg-{idx:06d}] {FILLER_SENTENCES[idx % len(FILLER_SENTENCES)]}\n"
        chunks.append(sent)
        cur_len += len(sent)
        idx += 1
    if not inserted:
        chunks.append(needle_line)
    return header + "".join(chunks) + footer, needle


def _common_prefix_ratio(a: str, b: str) -> float:
    ta, tb = a.split(), b.split()
    if not ta and not tb:
        return 1.0
    denom = max(len(ta), len(tb), 1)
    k = 0
    for xa, xb in zip(ta, tb):
        if xa != xb:
            break
        k += 1
    return k / denom


def _token_jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def capture_cross_node_endpoint(
    url: str,
    model: str,
    contexts: Sequence[int],
    *,
    node_label: str = "node",
    api_key: str = "",
    insecure: bool = False,
    timeout_s: float = 300.0,
    max_tokens: int = 32,
    transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for idx, ctx in enumerate(contexts):
        prompt, needle = build_long_context_probe(int(ctx), seed_tag=idx + 1)
        lp_payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 1,
            "repetition_penalty": 1.0,
            "stream": False,
            "logprobs": True,
            "top_logprobs": 20,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        gen_payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": int(max_tokens),
            "repetition_penalty": 1.0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        r_lp = (
            transport(lp_payload)
            if transport is not None
            else post_chat_completion(url, model, lp_payload, api_key=api_key, timeout_s=timeout_s, insecure=insecure)
        )
        r_gen = (
            transport(gen_payload)
            if transport is not None
            else post_chat_completion(url, model, gen_payload, api_key=api_key, timeout_s=timeout_s, insecure=insecure)
        )
        top1, lp_map, ptok = extract_first_token_logprobs(r_lp)
        gen_text = str((r_gen["choices"][0].get("message") or {}).get("content") or "").strip()
        rows.append(
            {
                "id": f"ctx_{int(ctx)}",
                "target_context": int(ctx),
                "prompt_tokens": ptok,
                "expected_needle": needle,
                "top1": top1,
                "top_lp": lp_map,
                "output_text": gen_text,
                "needle_hit": needle in gen_text,
            }
        )
    return {"node_label": node_label, "model": model, "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": rows}


def compare_cross_node(
    node_a: dict[str, Any],
    node_b: dict[str, Any],
    *,
    max_kl: float = 0.15,
    mean_kl: float = 0.05,
    min_needle_agreement: float = 1.0,
    min_top1_rate: float = 0.667,
    min_prefix_ratio: float = 0.50,
) -> dict[str, Any]:
    """Compare `sm_89` (`BF16 PLE + W8A8`) vs `sm_86` (`Q8_0 PLE + K_GRP=32`) snapshots at `32K/128K/262K`."""
    rows_a = {str(r["id"]): r for r in (node_a.get("rows") or [])}
    rows_b = {str(r["id"]): r for r in (node_b.get("rows") or [])}
    common_ids = sorted(set(rows_a) & set(rows_b), key=lambda k: int(rows_a[k].get("target_context", 0)))
    if not common_ids:
        raise ValueError("No overlapping context probes between node A and node B.")

    per_ctx: list[dict[str, Any]] = []
    kls: list[float] = []
    top1_ok = 0
    needle_both_ok = 0
    prefix_ratios: list[float] = []

    for cid in common_ids:
        ra, rb = rows_a[cid], rows_b[cid]
        diag = censored_sym_kl(ra.get("top_lp") or {}, rb.get("top_lp") or {})
        t1 = ra.get("top1") == rb.get("top1")
        out_a = str(ra.get("output_text") or "").strip()
        out_b = str(rb.get("output_text") or "").strip()
        needle = str(ra.get("expected_needle") or rb.get("expected_needle") or "")
        na = bool(ra.get("needle_hit")) if "needle_hit" in ra else (needle in out_a if needle else True)
        nb = bool(rb.get("needle_hit")) if "needle_hit" in rb else (needle in out_b if needle else True)
        pr = _common_prefix_ratio(out_a, out_b)
        jac = _token_jaccard(out_a, out_b)

        kls.append(diag["sym_kl"])
        prefix_ratios.append(pr)
        if t1:
            top1_ok += 1
        if na and nb:
            needle_both_ok += 1

        per_ctx.append(
            {
                "id": cid,
                "target_context": int(ra.get("target_context", 0)),
                "prompt_tokens_a": int(ra.get("prompt_tokens", 0)),
                "prompt_tokens_b": int(rb.get("prompt_tokens", 0)),
                "sym_kl": round(diag["sym_kl"], 6),
                "js_div": round(diag["js_div"], 6),
                "med_abs_dlp": round(diag["med_abs_dlp"], 6) if math.isfinite(diag["med_abs_dlp"]) else None,
                "top1_match": t1,
                "exact_output_match": out_a == out_b,
                "common_prefix_ratio": round(pr, 4),
                "token_jaccard": round(jac, 4),
                "needle_a_ok": na,
                "needle_b_ok": nb,
                "both_needles_ok": na and nb,
            }
        )

    n = len(per_ctx)
    worst_kl = max(kls)
    avg_kl = sum(kls) / n
    top1_rate = top1_ok / n
    needle_rate = needle_both_ok / n
    min_pr = min(prefix_ratios)

    failures: list[str] = []
    if worst_kl > max_kl:
        failures.append(f"cross-node max_kl={worst_kl:.6f} > {max_kl}")
    if avg_kl > mean_kl:
        failures.append(f"cross-node mean_kl={avg_kl:.6f} > {mean_kl}")
    if needle_rate < min_needle_agreement:
        failures.append(f"cross-node needle_agreement={needle_both_ok}/{n} < {min_needle_agreement:.3f}")
    if top1_rate < min_top1_rate:
        failures.append(f"cross-node top1_rate={top1_ok}/{n} < {min_top1_rate:.3f}")
    if min_pr < min_prefix_ratio:
        failures.append(f"cross-node min_prefix_ratio={min_pr:.4f} < {min_prefix_ratio}")

    return {
        "gate": "cross_node_sm89_vs_sm86",
        "pass": len(failures) == 0,
        "failures": failures,
        "node_a": node_a.get("node_label", "sm89"),
        "node_b": node_b.get("node_label", "sm86"),
        "contexts_checked": n,
        "max_kl": round(worst_kl, 6),
        "mean_kl": round(avg_kl, 6),
        "top1_match": f"{top1_ok}/{n}",
        "needle_agreement": f"{needle_both_ok}/{n}",
        "min_prefix_ratio": round(min_pr, 4),
        "per_context": per_ctx,
    }


# ----------------------------------------------------------------------------
# CLI Entrypoint
# ----------------------------------------------------------------------------

def _write_json(path: str | None, payload: Any) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Strata-AGX Extended KL & Numerical Fidelity Harness.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capture", help="Capture Suite A-Extended top-20 logprobs snapshot.")
    p_cap.add_argument("--url", "--base-url", dest="url", default=DEFAULT_URL)
    p_cap.add_argument("--model", default=DEFAULT_MODEL)
    p_cap.add_argument("--api-key", default="")
    p_cap.add_argument("--api-key-file", default="")
    p_cap.add_argument("--insecure", action="store_true")
    p_cap.add_argument("--timeout", type=float, default=180.0)
    p_cap.add_argument("--save", required=True)
    p_cap.add_argument("--envelope", action="store_true", help="Write structured strata_kl_suite_a_v2 provenance envelope.")
    p_cap.add_argument("--fp32-ground-truth", action="store_true", help="Mark capture as FP32 ground truth (enforces pf_p2p_direct==0 & BF16 handoffs==0).")
    p_cap.add_argument("--handoff-mode", default="")
    p_cap.add_argument("--pf-handoff-bf16", type=int, default=0)
    p_cap.add_argument("--dec-handoff-bf16", type=int, default=0)
    p_cap.add_argument("--pf-p2p-direct", type=int, default=0)
    p_cap.add_argument("--layer-split", default="")
    p_cap.add_argument("--vram-json", default="")
    p_cap.add_argument("--query-nvidia-smi", action="store_true")

    p_cmp = sub.add_parser("compare", help="Compare Suite A-Extended snapshots with short-prompt T<256 gate.")
    p_cmp.add_argument("--ref", required=True)
    p_cmp.add_argument("--cand", required=True)
    p_cmp.add_argument("--short-max-kl", type=float, default=0.005)
    p_cmp.add_argument("--short-mean-kl", type=float, default=0.001)
    p_cmp.add_argument("--short-min-top1", type=float, default=1.0)
    p_cmp.add_argument("--max-kl", type=float, default=0.02)
    p_cmp.add_argument("--mean-kl", type=float, default=0.005)
    p_cmp.add_argument("--min-top1", type=float, default=0.90)
    p_cmp.add_argument("--output-json", default="")

    p_fse = sub.add_parser(
        "fp32-split-eval",
        help="Evaluate candidate layer splits against an FP32 ground-truth Suite A snapshot.",
    )
    p_fse.add_argument("--ref", required=True, help="FP32 ground-truth Suite A v2 reference JSON.")
    p_fse.add_argument(
        "--cand",
        action="append",
        required=True,
        help="Candidate snapshot path or `split=path` (repeatable across candidate splits).",
    )
    p_fse.add_argument("--allow-non-fp32-ref", action="store_true", help="Explicitly allow non-FP32 reference snapshots.")
    p_fse.add_argument("--vram-json", default="", help="Optional VRAM JSON (per-GPU list/dict or split->VRAM map).")
    p_fse.add_argument("--query-nvidia-smi", action="store_true", help="Query live nvidia-smi VRAM for candidates lacking VRAM snapshots.")
    p_fse.add_argument("--require-vram", action="store_true", help="Fail if any candidate lacks a VRAM snapshot.")
    p_fse.add_argument("--vram-floor-mib", type=float, default=DEFAULT_VRAM_HARD_FLOOR_MIB)
    p_fse.add_argument("--vram-target-mib", type=float, default=DEFAULT_VRAM_TARGET_MIB)
    p_fse.add_argument("--short-max-kl", type=float, default=0.005)
    p_fse.add_argument("--short-mean-kl", type=float, default=0.001)
    p_fse.add_argument("--short-min-top1", type=float, default=1.0)
    p_fse.add_argument("--max-kl", type=float, default=0.02)
    p_fse.add_argument("--mean-kl", type=float, default=0.005)
    p_fse.add_argument("--min-top1", type=float, default=0.90)
    p_fse.add_argument("--output-json", default="")
    p_fse.add_argument("--output-md", default="")

    p_ri = sub.add_parser("row-invariant", help="Row-invariant reduction check (solo vs concurrent batch).")
    p_ri.add_argument("--url", "--base-url", dest="url", default=DEFAULT_URL)
    p_ri.add_argument("--model", default=DEFAULT_MODEL)
    p_ri.add_argument("--api-key", default="")
    p_ri.add_argument("--api-key-file", default="")
    p_ri.add_argument("--insecure", action="store_true")
    p_ri.add_argument("--timeout", type=float, default=180.0)
    p_ri.add_argument("--concurrency", type=int, default=4)
    p_ri.add_argument("--solo-json", default="")
    p_ri.add_argument("--batch-json", default="")
    p_ri.add_argument("--max-kl", type=float, default=1e-4)
    p_ri.add_argument("--max-abs-dlp", type=float, default=0.01)
    p_ri.add_argument("--output-json", default="")

    p_rf = sub.add_parser("router-flips", help="40-layer cumulative MoE router-flip telemetry analyzer.")
    p_rf.add_argument("--base", required=True)
    p_rf.add_argument("--cand", required=True)
    p_rf.add_argument("--expected-layers", type=int, default=40)
    p_rf.add_argument("--top-k", type=int, default=8)
    p_rf.add_argument("--max-total-flips", type=int, default=0)
    p_rf.add_argument("--max-flip-rate", type=float, default=0.0)
    p_rf.add_argument("--max-cum-rel-l2", type=float, default=1e-3)
    p_rf.add_argument("--output-json", default="")

    p_cn = sub.add_parser("cross-node", help="Cross-node sm_89 vs sm_86 agreement checker at 32K/128K/262K.")
    p_cn.add_argument("--node-a-url", default=os.environ.get("STRATA_NODE_A_URL", ""))
    p_cn.add_argument("--node-b-url", default=os.environ.get("STRATA_NODE_B_URL", ""))
    p_cn.add_argument("--node-a-model", default=DEFAULT_MODEL)
    p_cn.add_argument("--node-b-model", default=DEFAULT_MODEL)
    p_cn.add_argument("--node-a-label", default="sm89-bf16-ple-w8a8")
    p_cn.add_argument("--node-b-label", default="sm86-q8-ple-kgrp32")
    p_cn.add_argument("--node-a-api-key", default="")
    p_cn.add_argument("--node-b-api-key", default="")
    p_cn.add_argument("--node-a-api-key-file", default="")
    p_cn.add_argument("--node-b-api-key-file", default="")
    p_cn.add_argument("--node-a-json", default="")
    p_cn.add_argument("--node-b-json", default="")
    p_cn.add_argument("--contexts", default="32768,131072,262144")
    p_cn.add_argument("--max-tokens", type=int, default=32)
    p_cn.add_argument("--insecure", action="store_true")
    p_cn.add_argument("--timeout", type=float, default=300.0)
    p_cn.add_argument("--max-kl", type=float, default=0.15)
    p_cn.add_argument("--mean-kl", type=float, default=0.05)
    p_cn.add_argument("--min-needle-agreement", type=float, default=1.0)
    p_cn.add_argument("--min-top1-rate", type=float, default=0.667)
    p_cn.add_argument("--min-prefix-ratio", type=float, default=0.50)
    p_cn.add_argument("--output-json", default="")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "capture":
        want_envelope = bool(
            args.envelope
            or args.fp32_ground_truth
            or args.handoff_mode
            or args.pf_handoff_bf16
            or args.dec_handoff_bf16
            or args.pf_p2p_direct
            or args.layer_split
            or args.vram_json
            or args.query_nvidia_smi
        )
        # Validate FP32 ground-truth guard BEFORE spending time running HTTP capture.
        if args.fp32_ground_truth:
            build_suite_a_envelope(
                [],
                model=args.model,
                ground_truth_fp32=True,
                handoff_mode=args.handoff_mode,
                pf_handoff_bf16=args.pf_handoff_bf16,
                dec_handoff_bf16=args.dec_handoff_bf16,
                pf_p2p_direct=args.pf_p2p_direct,
                layer_split=args.layer_split,
            )
        key = resolve_api_key(args.api_key, args.api_key_file)
        rows = capture_suite_a(args.url, args.model, api_key=key, insecure=args.insecure, timeout_s=args.timeout)
        if want_envelope:
            vram_snap = None
            if args.vram_json:
                vram_snap = json.loads(Path(args.vram_json).read_text(encoding="utf-8"))
            elif args.query_nvidia_smi:
                vram_snap = query_nvidia_smi_vram()
            out_obj: Any = build_suite_a_envelope(
                rows,
                model=args.model,
                ground_truth_fp32=args.fp32_ground_truth,
                handoff_mode=args.handoff_mode,
                pf_handoff_bf16=args.pf_handoff_bf16,
                dec_handoff_bf16=args.dec_handoff_bf16,
                pf_p2p_direct=args.pf_p2p_direct,
                layer_split=args.layer_split,
                vram_snapshot=vram_snap,
            )
            _write_json(args.save, out_obj)
            print(
                json.dumps(
                    {
                        "schema": SUITE_A_V2_SCHEMA,
                        "captured": len(rows),
                        "ground_truth_fp32": out_obj["ground_truth_fp32"],
                        "layer_split": out_obj["layer_split"],
                        "prompt_set_sha256": out_obj["prompt_set_sha256"],
                        "save": args.save,
                    },
                    indent=2,
                )
            )
        else:
            _write_json(args.save, rows)
            print(json.dumps({"captured": len(rows), "save": args.save}, indent=2))
        return 0

    if args.cmd == "compare":
        ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
        cand = json.loads(Path(args.cand).read_text(encoding="utf-8"))
        res = compare_suite_a(
            ref,
            cand,
            short_max_kl=args.short_max_kl,
            short_mean_kl=args.short_mean_kl,
            short_min_top1=args.short_min_top1,
            overall_max_kl=args.max_kl,
            overall_mean_kl=args.mean_kl,
            overall_min_top1=args.min_top1,
        )
        _write_json(args.output_json or None, res)
        print(json.dumps(res, indent=2))
        return 0 if res["pass"] else 1

    if args.cmd == "fp32-split-eval":
        ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
        vram_file_obj = json.loads(Path(args.vram_json).read_text(encoding="utf-8")) if args.vram_json else None
        live_vram = query_nvidia_smi_vram() if args.query_nvidia_smi else None

        cand_specs: list[tuple[str, Any, Any | None]] = []
        for raw_spec in args.cand:
            if "=" in raw_spec and not Path(raw_spec).exists():
                split_hint, path_str = raw_spec.split("=", 1)
            else:
                split_hint, path_str = "", raw_spec
            cand_obj = json.loads(Path(path_str).read_text(encoding="utf-8"))
            eff_split = split_hint or (cand_obj.get("layer_split") if isinstance(cand_obj, dict) else "") or Path(path_str).stem
            vram_override = None
            if isinstance(vram_file_obj, dict) and eff_split in vram_file_obj and "gpus" not in vram_file_obj:
                vram_override = vram_file_obj[eff_split]
            elif vram_file_obj is not None and ("gpus" in vram_file_obj or isinstance(vram_file_obj, list) or "free_mib" in vram_file_obj):
                vram_override = vram_file_obj
            elif live_vram is not None and not (isinstance(cand_obj, dict) and cand_obj.get("vram_snapshot")):
                vram_override = live_vram
            cand_specs.append((str(eff_split), cand_obj, vram_override))

        report = evaluate_fp32_splits(
            ref,
            cand_specs,
            allow_non_fp32_ref=args.allow_non_fp32_ref,
            short_max_kl=args.short_max_kl,
            short_mean_kl=args.short_mean_kl,
            short_min_top1=args.short_min_top1,
            overall_max_kl=args.max_kl,
            overall_mean_kl=args.mean_kl,
            overall_min_top1=args.min_top1,
            vram_hard_floor_mib=args.vram_floor_mib,
            vram_target_mib=args.vram_target_mib,
            require_vram=args.require_vram,
        )
        md = render_fp32_split_leaderboard_md(report)
        _write_json(args.output_json or None, report)
        if args.output_md:
            mp = Path(args.output_md)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(md, encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if report["pass"] else 1

    if args.cmd == "row-invariant":
        if args.solo_json and args.batch_json:
            solo = json.loads(Path(args.solo_json).read_text(encoding="utf-8"))
            batch = json.loads(Path(args.batch_json).read_text(encoding="utf-8"))
        else:
            key = resolve_api_key(args.api_key, args.api_key_file)
            solo, batch = run_live_row_invariance(
                args.url, args.model, api_key=key, insecure=args.insecure, timeout_s=args.timeout, concurrency=args.concurrency
            )
        res = check_row_invariance(solo, batch, max_kl=args.max_kl, max_abs_dlp=args.max_abs_dlp)
        _write_json(args.output_json or None, res)
        print(json.dumps(res, indent=2))
        return 0 if res["pass"] else 1

    if args.cmd == "router-flips":
        base = load_router_telemetry(args.base)
        cand = load_router_telemetry(args.cand)
        res = analyze_moe_router_flips(
            base,
            cand,
            expected_layers=args.expected_layers,
            top_k=args.top_k,
            max_total_flips=args.max_total_flips,
            max_flip_rate=args.max_flip_rate,
            max_cum_rel_l2=args.max_cum_rel_l2,
        )
        _write_json(args.output_json or None, res)
        print(json.dumps(res, indent=2))
        return 0 if res["pass"] else 1

    if args.cmd == "cross-node":
        contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
        if args.node_a_json:
            na = json.loads(Path(args.node_a_json).read_text(encoding="utf-8"))
        else:
            if not args.node_a_url:
                raise SystemExit("--node-a-url or --node-a-json is required")
            ka = resolve_api_key(args.node_a_api_key, args.node_a_api_key_file, env_var="STRATA_NODE_A_API_KEY")
            na = capture_cross_node_endpoint(
                args.node_a_url,
                args.node_a_model,
                contexts,
                node_label=args.node_a_label,
                api_key=ka,
                insecure=args.insecure,
                timeout_s=args.timeout,
                max_tokens=args.max_tokens,
            )
        if args.node_b_json:
            nb = json.loads(Path(args.node_b_json).read_text(encoding="utf-8"))
        else:
            if not args.node_b_url:
                raise SystemExit("--node-b-url or --node-b-json is required")
            kb = resolve_api_key(args.node_b_api_key, args.node_b_api_key_file, env_var="STRATA_NODE_B_API_KEY")
            nb = capture_cross_node_endpoint(
                args.node_b_url,
                args.node_b_model,
                contexts,
                node_label=args.node_b_label,
                api_key=kb,
                insecure=args.insecure,
                timeout_s=args.timeout,
                max_tokens=args.max_tokens,
            )
        res = compare_cross_node(
            na,
            nb,
            max_kl=args.max_kl,
            mean_kl=args.mean_kl,
            min_needle_agreement=args.min_needle_agreement,
            min_top1_rate=args.min_top1_rate,
            min_prefix_ratio=args.min_prefix_ratio,
        )
        _write_json(args.output_json or None, res)
        print(json.dumps(res, indent=2))
        return 0 if res["pass"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
