#!/usr/bin/env python3
"""Off-box AIPerf W1-W4 Multi-Turn Workload Dataset Generator, Docker/CLI Runner,
Artifact Parser, and Goodput Receipt Emitter for Strata-AGX via GPUStack Gateway.

Enforces:
- Gateway-Only Traffic Law (refuses raw engine port :8096).
- Zero-Credential CLI Leak: passes API key strictly via env-file / env var, never argv.
- Deterministic multi-turn JSONL dataset generation for W1..W4 (`ignore_eos=True`
  + fixed `max_tokens` for pure latency/throughput sweeps).
- Parses AIPerf `profile_export_aiperf.json` (both ms and ns unit conventions) into
  SLO-gated Goodput metrics and `agx-eval-receipt/v1` receipts.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.eval_core.telemetry_collector import TelemetryCollector
from benchmarks.serving_eval.agx_stateful_goodput_sweep import (
    WORKLOAD_PROFILES,
    WorkloadProfile,
    build_receipt_v1,
    generate_poisson_schedule,
    synthesize_token_sized_text,
    validate_gateway_base_url,
    wilson_ci_95,
)

DEFAULT_OFFBOX_IMAGE = "mf-agx-eval-offbox:py312"
DEFAULT_TOKENIZER = "Qwen/Qwen2.5-7B-Instruct"


def resolve_gateway_ca_cert(ca_cert_path: Path | None = None) -> Path | None:
    """Resolve optional gateway CA certificate from explicit path or `AGX_GATEWAY_CA_CERT`."""
    if ca_cert_path is not None:
        return Path(ca_cert_path)
    env_ca = os.environ.get("AGX_GATEWAY_CA_CERT", "").strip()
    return Path(env_ca) if env_ca else None


def _build_combined_ca_bundle(ca_cert_path: Path) -> str:
    """Append gateway CA cert to system/certifi public CA bundle so both public & internal TLS work."""
    ca_text = ca_cert_path.read_text(encoding="utf-8")
    base_candidates: list[Path] = [Path("/etc/ssl/certs/ca-certificates.crt")]
    try:
        import certifi  # type: ignore[import-untyped]

        base_candidates.append(Path(certifi.where()))
    except ImportError:
        pass
    for candidate in base_candidates:
        if candidate.is_file():
            base_text = candidate.read_text(encoding="utf-8")
            return base_text.rstrip() + "\n\n# Gateway Internal CA\n" + ca_text.lstrip()
    return ca_text


def write_aiperf_jsonl_dataset(
    profile: WorkloadProfile,
    output_jsonl: Path,
    *,
    offered_qps: float = 0.50,
    n_steady_requests: int = 100,
    n_warmup_requests: int = 24,
    ignore_eos: bool = True,
    seed: int = 42,
    prompt_scale: float = 1.0,
) -> dict[str, Any]:
    """Materialize a deterministic AIPerf `MultiTurn` JSONL dataset with genuine un-truncated prefixes."""
    if prompt_scale <= 0.0 or prompt_scale > 1.0:
        raise ValueError("prompt_scale must be in (0.0, 1.0]")
    sched = generate_poisson_schedule(
        profile,
        offered_qps,
        n_steady_requests=n_steady_requests,
        n_warmup_requests=n_warmup_requests,
        ignore_eos=ignore_eos,
        seed=seed,
    )
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    conversations: list[dict[str, Any]] = []
    warm_turns = 0
    cold_turns = 0
    deep_gt_320k = 0

    if profile.name in ("W4", "W4_512K"):
        horizon = 5
        n_rungs = len(profile.context_rungs_tokens)
        for conv_idx, start in enumerate(range(0, len(sched), horizon)):
            chunk = sched[start : start + horizon]
            conv_ctx = profile.context_rungs_tokens[conv_idx % n_rungs]
            conv_sid = f"{profile.name.lower()}_sess_{conv_idx:03d}"
            scaled_ctx = max(48, int(round(conv_ctx * prompt_scale)))
            first_item = chunk[0]
            scaled_max_out = max(8, int(round(first_item.max_tokens * prompt_scale)))
            headroom = min(max(16, scaled_ctx // 4), max(32, int(round(4096 * prompt_scale))))
            seed_tokens = max(24, scaled_ctx - headroom - scaled_max_out)
            seed_text = synthesize_token_sized_text(
                f"Session {conv_sid} [{first_item.neutral_tag}] req={first_item.req_id} ctx={conv_ctx}:",
                seed_tokens,
                f"\nEcho {first_item.neutral_tag} and continue.",
            )
            turns: list[dict[str, Any]] = [
                {
                    "text": seed_text,
                    "delay": 0,
                    "max_tokens": first_item.max_tokens,
                }
            ]
            cold_turns += 1
            prev_t = first_item.arrival_offset_s
            for item in chunk[1:]:
                delay_ms = max(0, int(round((item.arrival_offset_s - prev_t) * 1000.0)))
                scaled_delta = max(12, int(round(item.delta_tokens * prompt_scale)))
                delta_text = synthesize_token_sized_text(
                    f"DeltaTurn {item.req_id} session={conv_sid} [{item.neutral_tag}]:",
                    scaled_delta,
                    f"\nEcho {item.neutral_tag} and continue.",
                )
                turns.append(
                    {
                        "text": delta_text,
                        "delay": delay_ms,
                        "max_tokens": item.max_tokens,
                    }
                )
                warm_turns += 1
                prev_t = item.arrival_offset_s
            if conv_ctx > 327680:
                deep_gt_320k += len(chunk)
            conversations.append({"session_id": conv_sid, "turns": turns})
    else:
        active_by_sid: dict[str, tuple[int, int, float, list[dict[str, Any]]]] = {}
        epoch_counter = 0

        for item in sched:
            scaled_ctx = max(48, int(round(item.context_tokens * prompt_scale)))
            scaled_max_out = max(8, int(round(item.max_tokens * prompt_scale)))
            scaled_delta = max(12, int(round(item.delta_tokens * prompt_scale)))
            headroom = min(max(16, scaled_ctx // 4), max(32, int(round(4096 * prompt_scale))))

            cur = active_by_sid.get(item.session_id)
            need_new_conv = (cur is None) or (not item.is_warm) or (cur[0] != item.context_tokens)
            if need_new_conv:
                epoch_counter += 1
                conv_sid = f"{item.session_id}_e{epoch_counter:03d}" if not item.is_warm else item.session_id
                seed_tokens = max(24, scaled_ctx - headroom - scaled_max_out)
                seed_text = synthesize_token_sized_text(
                    f"Session {conv_sid} [{item.neutral_tag}] req={item.req_id} ctx={item.context_tokens}:",
                    seed_tokens,
                    f"\nEcho {item.neutral_tag} and continue.",
                )
                turns = [
                    {
                        "text": seed_text,
                        "delay": 0,
                        "max_tokens": item.max_tokens,
                    }
                ]
                conv_obj = {"session_id": conv_sid, "turns": turns}
                conversations.append(conv_obj)
                active_by_sid[item.session_id] = (item.context_tokens, epoch_counter, item.arrival_offset_s, turns)
                cold_turns += 1
            else:
                prev_ctx, prev_ep, prev_t, turns = cur
                delay_ms = max(0, int(round((item.arrival_offset_s - prev_t) * 1000.0)))
                delta_text = synthesize_token_sized_text(
                    f"DeltaTurn {item.req_id} session={item.session_id} [{item.neutral_tag}]:",
                    scaled_delta,
                    f"\nEcho {item.neutral_tag} and continue.",
                )
                turns.append(
                    {
                        "text": delta_text,
                        "delay": delay_ms,
                        "max_tokens": item.max_tokens,
                    }
                )
                active_by_sid[item.session_id] = (prev_ctx, prev_ep, item.arrival_offset_s, turns)
                warm_turns += 1
        deep_gt_320k = sum(1 for r in sched if r.context_tokens > 327680)

    lines = [json.dumps(c, sort_keys=True, separators=(",", ":")) for c in conversations]
    output_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "dataset_path": str(output_jsonl),
        "workload": profile.name,
        "total_records": len(sched),
        "total_conversations": len(conversations),
        "warmup_requests": max(int(n_warmup_requests), profile.session_pool_size),
        "steady_requests": n_steady_requests,
        "warm_turns": warm_turns,
        "cold_turns": cold_turns,
        "warm_fraction": round(warm_turns / max(1, warm_turns + cold_turns), 4),
        "deep_gt_320k_records": deep_gt_320k,
        "deep_gt_320k_fraction": round(deep_gt_320k / max(1, len(sched)), 4),
    }


def _extract_stat_ms(metric_obj: Mapping[str, Any] | None, stat_key: str) -> float:
    if not isinstance(metric_obj, Mapping):
        return 0.0
    raw_val = metric_obj.get(stat_key)
    if raw_val is None:
        return 0.0
    val = float(raw_val)
    unit = str(metric_obj.get("unit", "ms")).strip().lower()
    if unit in ("ns", "nanoseconds", "nanosecond"):
        return val / 1_000_000.0
    if unit in ("us", "microseconds", "microsecond"):
        return val / 1_000.0
    if unit in ("s", "sec", "seconds", "second"):
        return val * 1_000.0
    return val


def _extract_nested_metric_ms(obj: Any) -> float | None:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        for k in ("value", "p95", "avg"):
            if obj.get(k) is not None:
                return _extract_stat_ms(obj, k)
        return None
    return float(obj)


def _extract_nested_metric_int(obj: Any) -> int | None:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        val = obj.get("value", obj.get("avg"))
        return int(round(float(val))) if val is not None else None
    return int(round(float(obj)))


def parse_aiperf_export_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    """Parse AIPerf per-request `profile_export.jsonl` rows (`is_warm = cached > 0`, filtering warmup)."""
    outcomes: list[dict[str, Any]] = []
    for raw in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        rec = json.loads(line)
        if not isinstance(rec, Mapping):
            continue
        meta = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
        phase = str(meta.get("benchmark_phase") or meta.get("phase_kind") or "").strip().lower()
        if phase == "warmup":
            continue

        metrics = rec.get("metrics") if isinstance(rec.get("metrics"), Mapping) else {}
        resp = rec.get("response") if isinstance(rec.get("response"), Mapping) else {}
        usage = (
            rec.get("usage")
            if isinstance(rec.get("usage"), Mapping)
            else (resp.get("usage") if isinstance(resp.get("usage"), Mapping) else {})
        )
        details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), Mapping) else {}
        cached_raw = rec.get("cached_tokens")
        if cached_raw is None:
            cached_raw = details.get("cached_tokens")
        if cached_raw is None:
            cached_raw = _extract_nested_metric_int(metrics.get("usage_prompt_cache_read_tokens"))
        cached_tokens = int(cached_raw or 0)

        prompt_raw = rec.get("prompt_tokens")
        if prompt_raw is None:
            prompt_raw = usage.get("prompt_tokens")
        if prompt_raw is None:
            prompt_raw = _extract_nested_metric_int(metrics.get("usage_prompt_tokens"))
        prompt_tokens = int(prompt_raw or 0)

        ttft_val = rec.get("ttft_ms")
        if ttft_val is None:
            ttft_val = _extract_nested_metric_ms(metrics.get("time_to_first_token"))
        if ttft_val is None:
            ttft_val = _extract_nested_metric_ms(rec.get("time_to_first_token"))

        itl_val = rec.get("itl_p95_ms")
        if itl_val is None:
            itl_val = _extract_nested_metric_ms(metrics.get("inter_token_latency"))
        if itl_val is None:
            itl_val = _extract_nested_metric_ms(rec.get("inter_token_latency"))

        has_err = bool(rec.get("error") or meta.get("was_cancelled") or meta.get("context_overflow_skip"))
        status_code = int(rec.get("status_code") or (500 if has_err else 200))

        choices = rec.get("choices") if isinstance(rec.get("choices"), list) else (resp.get("choices") if isinstance(resp.get("choices"), list) else [])
        finish_reason = rec.get("finish_reason") or resp.get("finish_reason")
        content_text = rec.get("content") if rec.get("content") is not None else resp.get("content")
        if content_text is None:
            content_text = rec.get("output_text")
        if choices and isinstance(choices[0], Mapping):
            ch0 = choices[0]
            if finish_reason is None:
                finish_reason = ch0.get("finish_reason")
            if content_text is None:
                msg = ch0.get("message") if isinstance(ch0.get("message"), Mapping) else {}
                delta = ch0.get("delta") if isinstance(ch0.get("delta"), Mapping) else {}
                content_text = msg.get("content") if msg.get("content") is not None else delta.get("content")
        empty_content = bool(rec.get("empty_content")) or (
            str(finish_reason or "").strip() == "stop"
            and (
                (content_text is not None and not str(content_text).strip())
                or (content_text is None and int(usage.get("completion_tokens") or 0) == 0)
            )
        )

        row: dict[str, Any] = {
            "status_code": status_code,
            "cached_tokens": cached_tokens,
            "prompt_tokens": prompt_tokens,
            "is_warm": cached_tokens > 0,
            "empty_content": empty_content,
            "ttft_ms": float(ttft_val) if ttft_val is not None else 1e9,
            "itl_p95_ms": float(itl_val) if itl_val is not None else 1e9,
        }
        if meta.get("request_start_ns") is not None and meta.get("request_end_ns") is not None:
            row["request_start_ns"] = int(meta["request_start_ns"])
            row["request_end_ns"] = int(meta["request_end_ns"])
        outcomes.append(row)
    return outcomes


def parse_aiperf_export_json(
    export_payload: Mapping[str, Any],
    profile: WorkloadProfile,
    *,
    offered_qps: float,
) -> dict[str, Any]:
    """Parse AIPerf `profile_export_aiperf.json` into standardized Strata Goodput & SLO metrics."""
    records = export_payload.get("records") if isinstance(export_payload.get("records"), Mapping) else export_payload

    ttft_obj = records.get("time_to_first_token") or records.get("ttft") or {}
    itl_obj = records.get("inter_token_latency") or records.get("itl") or {}
    req_tp_obj = records.get("request_throughput") or {}
    tok_tp_obj = records.get("output_token_throughput") or {}
    req_cnt_obj = records.get("request_count") or {}
    err_cnt_obj = records.get("error_request_count") or {}

    ttft_p50 = _extract_stat_ms(ttft_obj, "p50") or _extract_stat_ms(ttft_obj, "avg")
    ttft_p95 = _extract_stat_ms(ttft_obj, "p95")
    ttft_p99 = _extract_stat_ms(ttft_obj, "p99")
    itl_p50 = _extract_stat_ms(itl_obj, "p50") or _extract_stat_ms(itl_obj, "avg")
    itl_p95 = _extract_stat_ms(itl_obj, "p95")
    itl_p99 = _extract_stat_ms(itl_obj, "p99")

    completed_qps = float((req_tp_obj.get("avg") if isinstance(req_tp_obj, Mapping) else req_tp_obj) or 0.0)
    output_tok_s = float((tok_tp_obj.get("avg") if isinstance(tok_tp_obj, Mapping) else tok_tp_obj) or 0.0)
    n_steady = int((req_cnt_obj.get("avg") if isinstance(req_cnt_obj, Mapping) else req_cnt_obj) or 0)
    n_errors = int((err_cnt_obj.get("avg") if isinstance(err_cnt_obj, Mapping) else err_cnt_obj) or 0)
    if n_steady <= 0:
        raise ValueError("AIPerf export contains zero steady request_count")

    blended_ttft_cap = (
        profile.warm_fraction * profile.slo_ttft_warm_ms
        + (1.0 - profile.warm_fraction) * profile.slo_ttft_cold_ms
    )

    # Per-request outcomes array if AIPerf per-record telemetry is attached; else conservative quantile gate
    raw_per_req = export_payload.get("per_request_outcomes")
    if isinstance(raw_per_req, list) and raw_per_req:
        n_steady = len(raw_per_req)
        non_err = sum(1 for r in raw_per_req if int(r.get("status_code", 200)) == 200)
        n_errors = max(n_errors, n_steady - non_err)
        empty_content_count = sum(1 for r in raw_per_req if r.get("empty_content"))
        passed = 0
        for r in raw_per_req:
            if "cached_tokens" in r and r.get("cached_tokens") is not None:
                is_warm = int(r.get("cached_tokens") or 0) > 0
            else:
                is_warm = bool(r.get("is_warm", True))
            p_toks = int(r.get("prompt_tokens") or 0)
            if is_warm:
                cap = profile.slo_ttft_warm_ms
            elif profile.name in ("W4", "W4_512K") and p_toks > 0:
                cap = 2000.0 + (float(p_toks) / 11.0)
            else:
                cap = profile.slo_ttft_cold_ms
            ok = (
                int(r.get("status_code", 200)) == 200
                and not r.get("empty_content")
                and float(r.get("ttft_ms", 1e9)) <= cap
                and float(r.get("itl_p95_ms", 1e9)) <= profile.slo_itl_p95_ms
            )
            if ok:
                passed += 1
    else:
        empty_content_count = 0
        non_err = max(0, n_steady - n_errors)
        if ttft_p99 <= blended_ttft_cap and itl_p99 <= profile.slo_itl_p95_ms:
            passed = int(round(0.99 * non_err))
        elif ttft_p95 <= blended_ttft_cap and itl_p95 <= profile.slo_itl_p95_ms:
            passed = int(round(0.95 * non_err))
        elif ttft_p50 <= blended_ttft_cap and itl_p50 <= profile.slo_itl_p95_ms:
            passed = int(round(0.50 * non_err))
        else:
            passed = 0

    queue_stability_ratio = completed_qps / offered_qps if offered_qps > 0 else 0.0
    realized_offered_qps: float | None = None
    arr_span_s_val: float | None = None
    dep_span_s_val: float | None = None
    if isinstance(raw_per_req, list) and len(raw_per_req) >= 2:
        starts = [int(r["request_start_ns"]) for r in raw_per_req if r.get("request_start_ns") is not None]
        ends = [int(r["request_end_ns"]) for r in raw_per_req if r.get("request_end_ns") is not None]
        if len(starts) >= 2 and len(ends) >= 2:
            arr_span_s = max(1e-6, (max(starts) - min(starts)) / 1e9)
            dep_span_s = max(1e-6, (max(ends) - min(ends)) / 1e9)
            arr_span_s_val = arr_span_s
            dep_span_s_val = dep_span_s
            realized_offered_qps = (n_steady - 1) / arr_span_s
            completed_qps = (non_err / n_steady) * ((n_steady - 1) / dep_span_s)
            queue_stability_ratio = (non_err / n_steady) * min(1.0, arr_span_s / dep_span_s)

    attainment = passed / n_steady
    ci_lo, ci_hi, ci_hw = wilson_ci_95(passed, n_steady)
    # completed_qps == non_err / duration_s -> passed / duration_s == completed_qps * (passed / non_err)
    goodput_qps = (completed_qps * (passed / non_err)) if non_err > 0 else 0.0
    out_dict: dict[str, Any] = {
        "workload": profile.name,
        "empty_content_count": empty_content_count,
        "offered_qps": offered_qps,
        "completed_qps": completed_qps,
        "output_tok_s": output_tok_s,
        "queue_stability_ratio": queue_stability_ratio,
        "slo_attainment": attainment,
        "slo_wilson_ci_low": ci_lo,
        "slo_wilson_ci_high": ci_hi,
        "slo_wilson_half_width": ci_hw,
        "goodput_qps": goodput_qps,
        "n_steady": n_steady,
        "n_passed_slo": passed,
        "http_5xx": n_errors,
        "ttft_p50_ms": ttft_p50,
        "ttft_p95_ms": ttft_p95,
        "ttft_p99_ms": ttft_p99,
        "itl_p50_ms": itl_p50,
        "itl_p95_ms": itl_p95,
        "itl_p99_ms": itl_p99,
    }
    if realized_offered_qps is not None:
        out_dict["realized_offered_qps"] = realized_offered_qps
        out_dict["arr_span_s"] = arr_span_s_val
        out_dict["dep_span_s"] = dep_span_s_val
    return out_dict


def build_aiperf_docker_command(
    *,
    base_url: str,
    model: str,
    profile: WorkloadProfile,
    offered_qps: float,
    steady_requests: int,
    warmup_requests: int,
    mount_dir: Path,
    env_file: Path | None = None,
    hf_cache_dir: Path | None = None,
    insecure_tls: bool = False,
    container_name: str | None = None,
    docker_image: str = DEFAULT_OFFBOX_IMAGE,
    tokenizer: str = DEFAULT_TOKENIZER,
    concurrency: int | None = None,
) -> list[str]:
    """Construct bounded off-box `docker run` invocation for `aiperf profile` (zero secrets in argv)."""
    clean_url = validate_gateway_base_url(base_url)
    aiperf_url = clean_url.removesuffix("/v1")
    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--memory",
        "4g",
        "--cpus",
        "2",
        "--pids-limit",
        "256",
        "-v",
        f"{mount_dir.resolve()}:/work",
    ]
    if hf_cache_dir is not None:
        cmd.extend([
            "-v",
            f"{hf_cache_dir.resolve()}:/root/.cache/huggingface:ro",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "TRANSFORMERS_OFFLINE=1",
        ])
    if insecure_tls:
        cmd.extend(["-e", "PYTHONHTTPSVERIFY=0", "-e", "AIPERF_HTTP_SSL_VERIFY=false"])
    if container_name:
        cmd.extend(["--name", container_name])
    if env_file is not None:
        cmd.extend(["--env-file", str(env_file.resolve())])
    cmd.extend([
        docker_image,
        "sh",
        "-c",
        'if [ -n "${SSL_CERT_FILE:-}" ] && [ -f "/etc/ssl/certs/ca-certificates.crt" ] && [ -f "$SSL_CERT_FILE" ]; then '
        'cat /etc/ssl/certs/ca-certificates.crt "$SSL_CERT_FILE" > /tmp/combined-ca.crt && '
        'export SSL_CERT_FILE=/tmp/combined-ca.crt REQUESTS_CA_BUNDLE=/tmp/combined-ca.crt; fi; '
        'if [ -n "${OPENAI_API_KEY:-}" ]; then exec aiperf profile --api-key "$OPENAI_API_KEY" "$@"; '
        'else exec aiperf profile "$@"; fi',
        "_",
        "--model",
        model,
        *(["--tokenizer", tokenizer] if tokenizer else []),
        *(["--concurrency", str(int(concurrency))] if (concurrency is not None and int(concurrency) > 0) else []),
        "--endpoint-type",
        "chat",
        "--url",
        aiperf_url,
        "--streaming",
        "--input-file",
        "/work/dataset.jsonl",
        "--custom-dataset-type",
        "multi_turn",
        "--request-rate",
        f"{offered_qps:.4f}",
        "--request-count",
        str(steady_requests),
        "--warmup-request-count",
        str(warmup_requests),
        "--output-tokens-mean",
        str(profile.output_tokens),
        "--output-tokens-stddev",
        "0",
        "--extra-inputs",
        "ignore_eos:true",
        "--extra-inputs",
        "temperature:0.0",
        "--no-server-metrics",
        "--artifact-dir",
        "/work/artifacts",
    ])
    return cmd


def run_aiperf_profile(
    *,
    base_url: str,
    model: str,
    profile: WorkloadProfile,
    offered_qps: float,
    work_dir: Path,
    steady_requests: int = 100,
    warmup_requests: int = 24,
    seed: int = 42,
    prompt_scale: float = 1.0,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    hf_cache_dir: Path | None = None,
    insecure_tls: bool = False,
    docker_image: str = DEFAULT_OFFBOX_IMAGE,
    tokenizer: str = DEFAULT_TOKENIZER,
    concurrency: int | None = None,
    timeout_s: float = 600.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Generate W1..W4 dataset, run off-box AIPerf container with bounded timeout, and parse Goodput."""
    clean_url = validate_gateway_base_url(base_url)
    resolved_ca = resolve_gateway_ca_cert(ca_cert_path)
    if resolved_ca is not None and not resolved_ca.is_file():
        raise FileNotFoundError(f"Gateway CA cert not found: {resolved_ca}")
    work_dir.mkdir(parents=True, exist_ok=True)
    if resolved_ca is not None:
        (work_dir / "gateway-ca.crt").write_text(
            _build_combined_ca_bundle(resolved_ca),
            encoding="utf-8",
            newline="\n",
        )
    dataset_path = work_dir / "dataset.jsonl"
    warmup_requests = max(int(warmup_requests), profile.session_pool_size)
    ds_meta = write_aiperf_jsonl_dataset(
        profile,
        dataset_path,
        offered_qps=offered_qps,
        n_steady_requests=steady_requests,
        n_warmup_requests=warmup_requests,
        ignore_eos=True,
        seed=seed,
        prompt_scale=prompt_scale,
    )
    env_lines: list[str] = []
    if api_key:
        env_lines.extend([f"OPENAI_API_KEY={api_key}", f"AIPERF_API_KEY={api_key}"])
    if resolved_ca is not None:
        env_lines.extend([
            "SSL_CERT_FILE=/work/gateway-ca.crt",
            "REQUESTS_CA_BUNDLE=/work/gateway-ca.crt",
        ])

    env_path: Path | None = None
    try:
        if env_lines:
            fd, raw_tmp = tempfile.mkstemp(prefix="agx_aiperf_env_", suffix=".env")
            os.close(fd)
            env_path = Path(raw_tmp)
            env_path.write_text("\n".join(env_lines) + "\n", encoding="utf-8")

        resolved_hf = hf_cache_dir
        if resolved_hf is None and os.environ.get("AGX_HF_CACHE_DIR", "").strip():
            resolved_hf = Path(os.environ["AGX_HF_CACHE_DIR"].strip())
        container_name = f"agx-aiperf-{os.getpid()}-{int(time.time())}"
        cmd = build_aiperf_docker_command(
            base_url=clean_url,
            model=model,
            profile=profile,
            offered_qps=offered_qps,
            steady_requests=steady_requests,
            warmup_requests=warmup_requests,
            mount_dir=work_dir,
            env_file=env_path,
            hf_cache_dir=resolved_hf,
            insecure_tls=insecure_tls,
            container_name=container_name,
            docker_image=docker_image,
            tokenizer=tokenizer,
            concurrency=concurrency,
        )
        env = dict(os.environ)
        env["MSYS_NO_PATHCONV"] = "1"
        try:
            proc = runner(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                env=env,
            )
        except subprocess.TimeoutExpired:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
                env=env,
            )
            raise
        if proc.returncode != 0:
            raise RuntimeError(f"aiperf container exited {proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
    finally:
        if env_path is not None and env_path.exists():
            try:
                env_path.unlink()
            except OSError:
                pass

    export_candidates = list((work_dir / "artifacts").rglob("profile_export_aiperf.json"))
    if not export_candidates:
        raise FileNotFoundError(f"No profile_export_aiperf.json emitted under {work_dir / 'artifacts'}")
    prof_cands = [p for p in export_candidates if "profiling" in p.parts]
    chosen_export = prof_cands[0] if prof_cands else export_candidates[0]
    payload = json.loads(chosen_export.read_text(encoding="utf-8"))
    if not payload.get("per_request_outcomes"):
        jsonl_candidates = list((work_dir / "artifacts").rglob("profile_export.jsonl"))
        if jsonl_candidates:
            parsed_rows = parse_aiperf_export_jsonl(jsonl_candidates[0])
            if parsed_rows:
                payload["per_request_outcomes"] = parsed_rows
    metrics = parse_aiperf_export_json(payload, profile, offered_qps=offered_qps)
    metrics["dataset"] = ds_meta
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Off-box AIPerf W1-W4 Goodput Runner via GPUStack Gateway")
    ap.add_argument("--mode", choices=("dry-plan", "parse-artifact", "live-docker"), default="dry-plan")
    ap.add_argument("--workload", choices=tuple(WORKLOAD_PROFILES), default="W4")
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default="default")
    ap.add_argument("--qps", type=float, default=0.50)
    ap.add_argument("--steady-requests", type=int, default=100)
    ap.add_argument("--warmup-requests", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--work-dir", type=Path, default=Path("artifacts/aiperf_w4"))
    ap.add_argument("--export-json", type=Path, help="Existing profile_export_aiperf.json for --mode parse-artifact")
    ap.add_argument("--base-receipt", type=Path, default=None, help="Optional existing receipt JSON whose live hardware_safety is preserved during --mode parse-artifact")
    ap.add_argument("--api-key-file", type=Path, help="File containing gateway API key (never pass raw key on CLI)")
    ap.add_argument("--ca-cert", type=Path, default=None, help="Path to Caddy internal CA cert (or AGX_GATEWAY_CA_CERT)")
    ap.add_argument("--insecure-tls", action="store_true", help="Disable TLS verification inside AIPerf container")
    ap.add_argument("--hf-cache-dir", type=Path, default=None, help="Optional host HuggingFace cache mounted :ro (or AGX_HF_CACHE_DIR)")
    ap.add_argument("--ssh-host", default=None, help="Optional SSH host for remote telemetry (or AGX_TELEMETRY_SSH_HOST)")
    ap.add_argument("--docker-image", default=DEFAULT_OFFBOX_IMAGE)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="HF tokenizer ID, local path, or 'builtin' for offline AIPerf")
    ap.add_argument("--concurrency", type=int, default=None, help="Override AIPerf --concurrency (e.g. 1, 4, 16, 32)")
    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("--git-sha", default="0000000")
    ap.add_argument("--output", type=Path, help="Output path for agx-eval-receipt/v1 JSON")
    args = ap.parse_args(argv)

    clean_url = validate_gateway_base_url(args.base_url)
    profile = WORKLOAD_PROFILES[args.workload]

    if args.mode == "dry-plan":
        ds_meta = write_aiperf_jsonl_dataset(
            profile,
            args.work_dir / "dataset.jsonl",
            offered_qps=args.qps,
            n_steady_requests=args.steady_requests,
            n_warmup_requests=args.warmup_requests,
            ignore_eos=True,
            seed=args.seed,
        )
        cmd = build_aiperf_docker_command(
            base_url=clean_url,
            model=args.model,
            profile=profile,
            offered_qps=args.qps,
            steady_requests=args.steady_requests,
            warmup_requests=args.warmup_requests,
            mount_dir=args.work_dir,
            docker_image=args.docker_image,
            tokenizer=args.tokenizer,
            concurrency=args.concurrency,
        )
        print(json.dumps({"mode": "dry-plan", "gateway_base_url": clean_url, "dataset": ds_meta, "docker_cmd": cmd}, indent=2))
        return 0

    if args.mode == "parse-artifact":
        if not args.export_json or not args.export_json.is_file():
            raise FileNotFoundError("--export-json must point to an existing profile_export_aiperf.json")
        payload = json.loads(args.export_json.read_text(encoding="utf-8"))
        if not payload.get("per_request_outcomes"):
            for cand_jsonl in (
                args.export_json.parent / "profile_export.jsonl",
                args.export_json.parent.parent.parent / "profile_export.jsonl",
            ):
                if cand_jsonl.is_file():
                    parsed_rows = parse_aiperf_export_jsonl(cand_jsonl)
                    if parsed_rows:
                        payload["per_request_outcomes"] = parsed_rows
                        break
        metrics = parse_aiperf_export_json(payload, profile, offered_qps=args.qps)
    else:
        api_key = ""
        if args.api_key_file and args.api_key_file.is_file():
            api_key = args.api_key_file.read_text(encoding="utf-8").strip()
        elif os.environ.get("GPUSTACK_API_KEY"):
            api_key = os.environ["GPUSTACK_API_KEY"].strip()
        effective_warmup = max(int(args.warmup_requests), profile.session_pool_size)
        collector = TelemetryCollector(poll_interval_s=20.0, require_9407=True, ssh_host=args.ssh_host)
        collector.start()
        try:
            metrics = run_aiperf_profile(
                base_url=clean_url,
                model=args.model,
                profile=profile,
                offered_qps=args.qps,
                work_dir=args.work_dir,
                steady_requests=args.steady_requests,
                warmup_requests=effective_warmup,
                seed=args.seed,
                api_key=api_key,
                ca_cert_path=args.ca_cert,
                hf_cache_dir=args.hf_cache_dir,
                insecure_tls=args.insecure_tls,
                docker_image=args.docker_image,
                tokenizer=args.tokenizer,
                concurrency=args.concurrency,
                timeout_s=args.timeout_s,
            )
            hw_safety = collector.stop()
        except Exception:
            collector.stop()
            raise
    preserved_ts: str | None = None
    eff_git_sha = args.git_sha
    has_live_hw = args.mode == "live-docker"

    if args.mode != "live-docker":
        hw_safety = {
            "new_xids": 0,
            "min_vram_free_mib": 1024,
            "max_temp_c": 0.0,
            "vm_swap_kb": 0,
            "sm89_disallowed_spills": 0,
        }
        if args.mode == "parse-artifact":
            base_path = args.base_receipt or (args.output if (args.output and args.output.is_file()) else None)
            if base_path is not None and base_path.is_file():
                base_obj = json.loads(base_path.read_text(encoding="utf-8"))
                base_hw = base_obj.get("hardware_safety") if isinstance(base_obj.get("hardware_safety"), Mapping) else {}
                if base_hw and ("collector_ok" in base_hw or float(base_hw.get("max_temp_c", 0.0)) > 0.0):
                    hw_safety = dict(base_hw)
                    has_live_hw = True
                if base_obj.get("timestamp_utc"):
                    preserved_ts = str(base_obj["timestamp_utc"])
                if eff_git_sha == "0000000" and base_obj.get("git_sha"):
                    eff_git_sha = str(base_obj["git_sha"])
                base_ds = (base_obj.get("metrics") or {}).get("dataset")
                if base_ds and "dataset" not in metrics:
                    metrics["dataset"] = base_ds

    gate_ok = (
        float(metrics["slo_attainment"]) >= 0.95
        and float(metrics["queue_stability_ratio"]) >= 0.98
        and int(metrics["http_5xx"]) == 0
        and int(metrics.get("empty_content_count", 0)) == 0
    )
    if has_live_hw:
        hw_ok = (
            hw_safety.get("collector_ok") is True
            and hw_safety.get("pass") is True
            and float(hw_safety.get("max_temp_c", 0.0)) > 0.0
        )
        verdict = "PASS" if (gate_ok and hw_ok) else "FAIL"
    else:
        verdict = "PASS" if gate_ok else "FAIL"

    receipt = build_receipt_v1(
        git_sha=eff_git_sha,
        binary_sha256="off_box_http",
        config_sha256="off_box_http",
        hardware_coord="4x_rtx4090_gpustack_gateway",
        regime={
            "concurrency": int(args.concurrency) if args.concurrency is not None else profile.session_pool_size,
            "prompt_len": max(profile.context_rungs_tokens),
            "ignore_eos": True,
            "temp": 0.0,
            "seed": args.seed,
            "flags_active": [f"workload={profile.name}", f"runner=aiperf", f"image={args.docker_image}"],
        },
        metrics=metrics,
        statistical_tests={},
        hardware_safety=hw_safety,
        verdict=verdict,
    )
    if preserved_ts is not None:
        receipt["timestamp_utc"] = preserved_ts
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
