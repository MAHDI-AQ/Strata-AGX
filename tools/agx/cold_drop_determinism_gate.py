#!/usr/bin/env python3
"""Strata-AGX `8/8` Cold-Drop Bitwise Determinism Gate (`L328`).

Fires `N` independent greedy (`temperature=0, seed=42, repetition_penalty=1.0`) requests
and asserts `N/N` (`8/8`) identical SHA-256 outputs, detecting silent zero-Xid non-ECC
GDDR6X bitflips under underclocked / memory-offset profiles (e.g. `-250 MHz` on multi-GPU
Ada `4x4090` or Ampere `2x3090`).

Zero hardcoded LAN IPs, hostnames, or credentials: all endpoints/keys are passed via CLI
arguments or environment variables (`STRATA_GATE_URL`, `STRATA_GATE_API_KEY`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import ssl
import sys
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_URL = os.environ.get("STRATA_GATE_URL", "http://127.0.0.1:8080/v1/chat/completions")
DEFAULT_MODEL = os.environ.get("STRATA_GATE_MODEL", "model")

_FILLER = (
    "Subsystem audit record: verify lock-free ring buffer head/tail indices, page-aligned DMA transfers, "
    "deterministic FP32 accumulator ordering, and zero-Xid VRAM margin across all pipeline stages.",
    "Numerical trace block: check modular invariants, matrix tile alignment, and cache line residency "
    "under concurrent admission without altering greedy argmax selection.",
)


def resolve_api_key(api_key: str = "", api_key_file: str = "") -> str:
    if api_key:
        return api_key.strip()
    if api_key_file:
        return Path(api_key_file).read_text(encoding="utf-8").strip()
    return os.environ.get("STRATA_GATE_API_KEY", "").strip()


def normalize_chat_url(url: str) -> str:
    u = url.strip().rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return u + "/chat/completions"
    return u + "/v1/chat/completions"


def build_cold_drop_prompt(target_tokens: int = 512) -> str:
    """Deterministic multi-domain prompt sized to exercise target VRAM footprint."""
    header = (
        "Perform a deterministic step-by-step audit of the following log and output a concise, "
        "numbered 5-point technical summary followed by the exact checksum token `AUDIT-OK-42`.\n\n"
    )
    target_chars = max(128, int(target_tokens * 4.0) - len(header))
    parts: list[str] = []
    cur = 0
    idx = 0
    while cur < target_chars:
        line = f"[{idx:05d}] {_FILLER[idx % len(_FILLER)]}\n"
        parts.append(line)
        cur += len(line)
        idx += 1
    return header + "".join(parts)


def canonical_response_digest(resp: dict[str, Any]) -> dict[str, Any]:
    """Compute deterministic SHA-256 digests over canonical response fields."""
    choices = resp.get("choices") or []
    if not choices:
        raise ValueError("Response contains no choices")
    ch0 = choices[0]
    msg = ch0.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    tool_calls = msg.get("tool_calls") or []
    finish_reason = str(ch0.get("finish_reason") or "")

    canonical_obj = {
        "content": content,
        "reasoning_content": reasoning,
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
    }
    canonical_bytes = json.dumps(canonical_obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    sha256_canonical = hashlib.sha256(canonical_bytes).hexdigest()
    sha256_content = hashlib.sha256(content.encode("utf-8")).hexdigest()
    usage = resp.get("usage") or {}
    return {
        "sha256": sha256_canonical,
        "content_sha256": sha256_content,
        "finish_reason": finish_reason,
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
        "tool_call_count": len(tool_calls),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "content": content,
        "reasoning_content": reasoning,
    }


def _first_divergence(a: str, b: str, *, radius: int = 24) -> dict[str, Any] | None:
    if a == b:
        return None
    lim = min(len(a), len(b))
    pos = lim
    for i in range(lim):
        if a[i] != b[i]:
            pos = i
            break
    lo = max(0, pos - radius)
    return {
        "char_offset": pos,
        "ref_excerpt": a[lo : pos + radius],
        "cand_excerpt": b[lo : pos + radius],
    }


def post_cold_drop_request(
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
        "X-Session-ID": session_id or f"cold-drop-{uuid.uuid4().hex[:12]}",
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
            raise RuntimeError(f"HTTP {resp.status}: {raw[:300]}")
        return json.loads(raw)
    finally:
        conn.close()


def evaluate_runs(
    records: Sequence[dict[str, Any]],
    *,
    expected_runs: int = 8,
    node_label: str = "node",
    mem_offset_mhz: int = -250,
    allow_empty_output: bool = False,
) -> dict[str, Any]:
    """Evaluate `N/N` (`8/8`) bitwise SHA-256 determinism across completed run records."""
    failures: list[str] = []
    errors = [r for r in records if r.get("error")]
    valid = [r for r in records if not r.get("error")]

    if len(records) < expected_runs:
        failures.append(f"only {len(records)}/{expected_runs} runs recorded")
    if errors:
        failures.append(f"{len(errors)}/{len(records)} runs failed with errors")
    if not allow_empty_output:
        empties = [
            r["run_index"]
            for r in valid
            if int(r.get("content_chars", 0)) == 0
            and int(r.get("reasoning_chars", 0)) == 0
            and int(r.get("tool_call_count", 0)) == 0
        ]
        if empties:
            failures.append(f"empty outputs in runs {empties}")

    hash_counts: dict[str, int] = {}
    for r in valid:
        h = str(r["sha256"])
        hash_counts[h] = hash_counts.get(h, 0) + 1

    canonical_hash = max(hash_counts, key=lambda h: hash_counts[h]) if hash_counts else ""
    matching = hash_counts.get(canonical_hash, 0) if canonical_hash else 0
    unique_hashes = len(hash_counts)

    divergences: list[dict[str, Any]] = []
    if valid and unique_hashes > 1:
        ref_rec = next(r for r in valid if r["sha256"] == canonical_hash)
        ref_text = str(ref_rec.get("content") or "") + "\n" + str(ref_rec.get("reasoning_content") or "")
        for r in valid:
            if r["sha256"] != canonical_hash:
                cand_text = str(r.get("content") or "") + "\n" + str(r.get("reasoning_content") or "")
                divergences.append(
                    {
                        "run_index": r["run_index"],
                        "sha256": r["sha256"],
                        "expected_sha256": canonical_hash,
                        "finish_reason": r.get("finish_reason"),
                        "diff": _first_divergence(ref_text, cand_text),
                    }
                )
        failures.append(
            f"NON-DETERMINISM / POSSIBLE GDDR6X BITFLIP: {matching}/{expected_runs} matched "
            f"({unique_hashes} unique SHA-256 digests)"
        )
    elif matching < expected_runs:
        failures.append(f"determinism count {matching}/{expected_runs} < {expected_runs}/{expected_runs}")

    sanitized_runs = [
        {k: v for k, v in r.items() if k not in ("content", "reasoning_content")}
        for r in records
    ]
    return {
        "gate": "cold_drop_determinism_l328",
        "pass": len(failures) == 0,
        "node_label": node_label,
        "mem_offset_mhz": mem_offset_mhz,
        "expected_runs": expected_runs,
        "completed_runs": len(valid),
        "matching_runs": matching,
        "determinism_ratio": f"{matching}/{expected_runs}",
        "unique_hashes": unique_hashes,
        "canonical_sha256": canonical_hash,
        "failures": failures,
        "divergences": divergences,
        "runs": sanitized_runs,
    }


def run_cold_drop_gate(
    url: str,
    model: str,
    *,
    runs: int = 8,
    concurrency: int = 1,
    seed: int = 42,
    max_tokens: int = 128,
    prompt_tokens: int = 512,
    prompt_text: str | None = None,
    enable_thinking: bool = False,
    disable_checkpoint: bool = True,
    api_key: str = "",
    insecure: bool = False,
    timeout_s: float = 180.0,
    node_label: str = "node",
    mem_offset_mhz: int = -250,
    transport: Callable[[dict[str, Any], int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    prompt = prompt_text if prompt_text is not None else build_cold_drop_prompt(prompt_tokens)
    base_payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": int(seed),
        "max_tokens": int(max_tokens),
        "repetition_penalty": 1.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    if disable_checkpoint:
        base_payload["strata_checkpoint"] = False

    def _one(run_idx: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            payload = dict(base_payload)
            resp = (
                transport(payload, run_idx)
                if transport is not None
                else post_cold_drop_request(
                    url,
                    model,
                    payload,
                    api_key=api_key,
                    timeout_s=timeout_s,
                    insecure=insecure,
                    session_id=f"cold-drop-{run_idx}-{uuid.uuid4().hex[:8]}",
                )
            )
            dig = canonical_response_digest(resp)
            dig["run_index"] = run_idx
            dig["elapsed_s"] = round(time.perf_counter() - t0, 3)
            return dig
        except Exception as exc:  # noqa: BLE001
            return {
                "run_index": run_idx,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "error": f"{type(exc).__name__}: {exc}",
            }

    workers = max(1, min(int(concurrency), int(runs)))
    if workers == 1:
        records = [_one(i) for i in range(runs)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_one, i) for i in range(runs)]
            records = [f.result() for f in futs]
        records.sort(key=lambda r: int(r["run_index"]))

    report = evaluate_runs(
        records,
        expected_runs=runs,
        node_label=node_label,
        mem_offset_mhz=mem_offset_mhz,
    )
    report["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["seed"] = int(seed)
    report["temperature"] = 0.0
    report["repetition_penalty"] = 1.0
    report["max_tokens"] = int(max_tokens)
    report["concurrency"] = workers
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Strata-AGX 8/8 Cold-Drop Bitwise Determinism Gate (L328).")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--insecure", action="store_true")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--keep-checkpoint", action="store_true", help="Do not set strata_checkpoint=false.")
    ap.add_argument("--node-label", default="gpu-node")
    ap.add_argument("--mem-offset-mhz", type=int, default=-250)
    ap.add_argument("--offline-json", default="", help="Re-evaluate a saved run-records JSON file offline.")
    ap.add_argument("--output-json", default="", help="Write sealed gate receipt JSON to this path.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.offline_json:
        raw = json.loads(Path(args.offline_json).read_text(encoding="utf-8"))
        records = raw["runs"] if isinstance(raw, dict) and "runs" in raw else raw
        report = evaluate_runs(
            records,
            expected_runs=args.runs,
            node_label=args.node_label,
            mem_offset_mhz=args.mem_offset_mhz,
        )
    else:
        key = resolve_api_key(args.api_key, args.api_key_file)
        report = run_cold_drop_gate(
            args.url,
            args.model,
            runs=args.runs,
            concurrency=args.concurrency,
            seed=args.seed,
            max_tokens=args.max_tokens,
            prompt_tokens=args.prompt_tokens,
            enable_thinking=args.enable_thinking,
            disable_checkpoint=not args.keep_checkpoint,
            api_key=key,
            insecure=args.insecure,
            timeout_s=args.timeout,
            node_label=args.node_label,
            mem_offset_mhz=args.mem_offset_mhz,
        )
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
