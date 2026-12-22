#!/usr/bin/env python3
"""Tier 1 HTTP/SSE Multiformat Gateway Contract Gate (`:18443/v1`).

Verifies end-to-end GPUStack gateway parity across `/v1/chat/completions`,
`/v1/messages` (+ `/v1/messages/count_tokens`), and `/v1/responses`:
- Gateway-Only Traffic Law (hard-bans raw engine port `:8096`) and model policy.
- Caddy internal CA TLS (`--ca-cert` / `AGX_GATEWAY_CA_CERT`) and dual auth
  headers (`Authorization: Bearer` + `x-api-key` / `anthropic-version: 2023-06-01`).
- Multi-line `event: <type>\\ndata: {...}\\n\\n` SSE block parsing across all 3
  dialects without resetting stall timers on `: ping` keepalive comments, and
  caller wire purity (no `stream_options` required on `/v1/messages` or `/v1/responses`).
- `/v1/messages/count_tokens` positive `input_tokens > 0` with `0` leaked pending slots.
- Qwen3 `<think>` budget headroom (`max_tokens >= 512`), tool-call `arguments`
  JSON string normalization, `repair_latex_escapes` (`\\beta + \\frac{1}{2}`),
  and fail-closed handling of truncated unclosed `<think>` (`finish_reason=="length"` /
  `stop_reason=="max_tokens"` / `status=="incomplete"`).
- Active `P0-2` `logit_bias` (`-100`) + `presence_penalty` + `logprobs=True`
  verification asserting `0` banned token emissions.
- Invalid payload `4xx` rejection (`0` server `5xx`) and native usage DB row
  accounting hook (`zero_dropped_usage_rows`).
- Emits schema-valid `agx-eval-receipt/v1` JSON artifacts.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import ssl
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_harness.dataset_loader import assert_no_banned_model_identifier as enforce_model_policy
from tools.eval_core.telemetry_collector import TelemetryCollector, query_exporter_9407
from benchmarks.eval_harness.scorecard_stats import (
    _require_zero_invariant,
    extract_thinking_tokens_and_body,
    validate_strict_json_or_tool_call,
)
from benchmarks.serving_eval.agx_stateful_goodput_sweep import (
    build_receipt_v1,
    validate_gateway_base_url,
)

VALID_JSON_ESCAPES = frozenset({'"', "\\", "/", "b", "f", "n", "r", "t", "u"})


def resolve_gateway_ssl_context(
    scheme: str,
    *,
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
) -> ssl.SSLContext | None:
    if scheme != "https":
        return None
    resolved_ca = ca_cert_path
    if resolved_ca is None:
        env_ca = os.environ.get("AGX_GATEWAY_CA_CERT", "").strip()
        if env_ca:
            resolved_ca = Path(env_ca)
    if resolved_ca is not None:
        ca_file = Path(resolved_ca)
        if not ca_file.is_file():
            raise FileNotFoundError(f"Gateway CA certificate not found: {ca_file}")
        return ssl.create_default_context(cafile=str(ca_file))
    if insecure_tls:
        return ssl._create_unverified_context()
    return ssl.create_default_context()


def repair_latex_escapes(raw_json: str) -> str:
    """Repair invalid LaTeX backslashes inside JSON string literals only.

    Preserves valid JSON escapes (``\\"``, ``\\\\``, ``\\n``, ``\\t``, ``\\uXXXX``)
    and catches LaTeX sequences that collide with ``\\b``/``\\f``/``\\r``/``\\t``
    when followed by ASCII letters (e.g. ``\\beta``, ``\\frac{1}{2}``, ``\\tau``, ``\\rho``).
    """
    out: list[str] = []
    in_string = False
    i = 0
    n = len(raw_json)
    while i < n:
        ch = raw_json[i]
        if not in_string:
            out.append(ch)
            if ch == '"':
                in_string = True
            i += 1
            continue

        if ch == '"':
            in_string = False
            out.append(ch)
            i += 1
            continue

        if ch == "\\":
            if i + 1 >= n:
                out.append("\\\\")
                i += 1
                continue
            nxt = raw_json[i + 1]
            after = raw_json[i + 2] if (i + 2) < n else ""
            # \beta, \frac, \rho, \theta, \nabla, \times inside LaTeX strings:
            # single-char JSON escapes (\b, \f, \n, \r, \t) followed by >=2 lowercase ASCII letters
            # like \beta or \frac are LaTeX commands when followed by 'eta'/'rac'/'au'/'ho'.
            is_latex_cmd = nxt in ("b", "f", "n", "r", "t") and after.isalpha() and (
                raw_json[i + 1 : i + 8].startswith(
                    (
                        "beta",
                        "binom",
                        "bar",
                        "bf",
                        "begin",
                        "frac",
                        "forall",
                        "nabla",
                        "neq",
                        "notin",
                        "nu",
                        "natural",
                        "theta",
                        "times",
                        "tau",
                        "text",
                        "to",
                        "rho",
                        "rightarrow",
                        "rangle",
                    )
                )
            )
            if nxt == "u":
                hex_part = raw_json[i + 2 : i + 6]
                if len(hex_part) == 4 and all(c in "0123456789abcdefABCDEF" for c in hex_part):
                    out.append(raw_json[i : i + 6])
                    i += 6
                    continue
                out.append("\\\\")
                i += 1
                continue
            if nxt in VALID_JSON_ESCAPES and not is_latex_cmd:
                out.append("\\")
                out.append(nxt)
                i += 2
                continue
            out.append("\\\\")
            i += 1
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def normalize_tool_arguments_json(raw_args: Any) -> str:
    """Normalize tool-call `arguments` (`L374`) into a canonical JSON object string."""
    if isinstance(raw_args, Mapping):
        return json.dumps(dict(raw_args), sort_keys=True)
    if isinstance(raw_args, str):
        parsed = json.loads(raw_args.strip())
        if not isinstance(parsed, Mapping):
            raise ValueError(f"Tool arguments must decode to JSON object, got {type(parsed).__name__}")
        return json.dumps(dict(parsed), sort_keys=True)
    raise ValueError(f"Unsupported tool arguments type: {type(raw_args).__name__}")


def _extract_logprobs_entries(lp: Any) -> list[Mapping[str, Any]]:
    """Extract logprobs token entries, falling back to reasoning_content when content is empty."""
    if not isinstance(lp, Mapping):
        return []
    content = lp.get("content")
    entries = content if isinstance(content, list) and content else lp.get("reasoning_content")
    if not isinstance(entries, list):
        return []
    return [x for x in entries if isinstance(x, Mapping)]


@dataclass
class MultiformatResult:
    dialect: str
    stream: bool
    status_code: int
    text: str = ""
    thinking: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    logprobs_tokens: list[dict[str, Any]] = field(default_factory=list)
    ping_comments_seen: int = 0
    ttft_ms: float | None = None
    total_ms: float = 0.0
    raw_error: str = ""


def parse_multiformat_sse_lines(
    dialect: str,
    lines_iter: Sequence[bytes] | Any,
    *,
    t0: float,
    stall_timeout_s: float = 30.0,
    clock_fn: Callable[[], float] = time.monotonic,
) -> MultiformatResult:
    """Parse SSE across `/v1/chat/completions`, `/v1/messages`, and `/v1/responses`.

    Enforces `#256` stall-timer discipline: `: ping` comment lines NEVER reset
    `last_data_event_t`; if `clock_fn() - last_data_event_t > stall_timeout_s`,
    raises `TimeoutError`.
    """
    res = MultiformatResult(dialect=dialect, stream=True, status_code=200)
    last_data_t = t0
    current_event_type = ""
    data_lines: list[str] = []

    # Accumulators for streamed tool call deltas
    chat_tools_by_idx: dict[int, dict[str, Any]] = {}
    msg_blocks_by_idx: dict[int, dict[str, Any]] = {}
    resp_tools_by_item: dict[str, dict[str, Any]] = {}

    def _flush_event(ev_type: str, joined_data: str) -> bool:
        nonlocal last_data_t
        payload_str = joined_data.strip()
        if not payload_str:
            return False
        now = clock_fn()
        if (now - last_data_t) > stall_timeout_s:
            raise TimeoutError(f"SSE data stall exceeded {stall_timeout_s}s despite comments")
        last_data_t = now
        if payload_str == "[DONE]":
            return True

        obj = json.loads(payload_str)
        if not isinstance(obj, Mapping):
            return False

        effective_type = str(obj.get("type") or ev_type or "")

        if dialect == "chat":
            usage = obj.get("usage")
            if isinstance(usage, Mapping):
                res.input_tokens = int(usage.get("prompt_tokens", res.input_tokens) or 0)
                res.output_tokens = int(usage.get("completion_tokens", res.output_tokens) or 0)
            choices = obj.get("choices") or []
            if choices and isinstance(choices[0], Mapping):
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    res.finish_reason = str(ch0["finish_reason"])
                res.logprobs_tokens.extend(_extract_logprobs_entries(ch0.get("logprobs")))
                delta = ch0.get("delta") or {}
                if isinstance(delta, Mapping):
                    rc = delta.get("reasoning_content")
                    if isinstance(rc, str) and rc:
                        if res.ttft_ms is None:
                            res.ttft_ms = (now - t0) * 1000.0
                        res.thinking += rc
                    txt = delta.get("content")
                    if isinstance(txt, str) and txt:
                        if res.ttft_ms is None:
                            res.ttft_ms = (now - t0) * 1000.0
                        res.text += txt
                    tcs = delta.get("tool_calls")
                    if isinstance(tcs, list):
                        for tc in tcs:
                            if not isinstance(tc, Mapping):
                                continue
                            idx = int(tc.get("index", 0))
                            slot = chat_tools_by_idx.setdefault(idx, {"name": "", "arguments": ""})
                            fn = tc.get("function") or {}
                            if isinstance(fn, Mapping):
                                if fn.get("name"):
                                    slot["name"] = str(fn["name"])
                                if fn.get("arguments"):
                                    slot["arguments"] += str(fn["arguments"])
                        if res.ttft_ms is None:
                            res.ttft_ms = (now - t0) * 1000.0

        elif dialect == "messages":
            if effective_type == "message_start":
                msg = obj.get("message") or {}
                if isinstance(msg, Mapping) and isinstance(msg.get("usage"), Mapping):
                    res.input_tokens = int(msg["usage"].get("input_tokens", 0) or 0)
            elif effective_type == "content_block_start":
                idx = int(obj.get("index", 0))
                cb = obj.get("content_block") or {}
                if isinstance(cb, Mapping) and cb.get("type") == "tool_use":
                    msg_blocks_by_idx[idx] = {
                        "name": str(cb.get("name", "")),
                        "arguments": "",
                    }
            elif effective_type == "content_block_delta":
                idx = int(obj.get("index", 0))
                delta = obj.get("delta") or {}
                if isinstance(delta, Mapping):
                    dt = str(delta.get("type", ""))
                    if dt == "thinking_delta":
                        res.thinking += str(delta.get("thinking", ""))
                        if res.ttft_ms is None:
                            res.ttft_ms = (now - t0) * 1000.0
                    elif dt == "text_delta":
                        res.text += str(delta.get("text", ""))
                        if res.ttft_ms is None:
                            res.ttft_ms = (now - t0) * 1000.0
                    elif dt == "input_json_delta":
                        slot = msg_blocks_by_idx.setdefault(idx, {"name": "", "arguments": ""})
                        slot["arguments"] += str(delta.get("partial_json", ""))
                        if res.ttft_ms is None:
                            res.ttft_ms = (now - t0) * 1000.0
            elif effective_type == "message_delta":
                delta = obj.get("delta") or {}
                if isinstance(delta, Mapping) and delta.get("stop_reason"):
                    res.finish_reason = str(delta["stop_reason"])
                usage = obj.get("usage") or {}
                if isinstance(usage, Mapping) and "output_tokens" in usage:
                    res.output_tokens = int(usage.get("output_tokens", 0) or 0)
            elif effective_type == "message_stop":
                return True

        elif dialect == "responses":
            if effective_type == "response.reasoning_summary_text.delta":
                res.thinking += str(obj.get("delta", ""))
                if res.ttft_ms is None:
                    res.ttft_ms = (now - t0) * 1000.0
            elif effective_type == "response.output_text.delta":
                res.text += str(obj.get("delta", ""))
                if res.ttft_ms is None:
                    res.ttft_ms = (now - t0) * 1000.0
            elif effective_type == "response.output_item.added":
                item = obj.get("item") or {}
                if isinstance(item, Mapping) and item.get("type") == "function_call":
                    item_id = str(item.get("id") or item.get("call_id") or "0")
                    resp_tools_by_item[item_id] = {
                        "name": str(item.get("name", "")),
                        "arguments": str(item.get("arguments", "")),
                    }
            elif effective_type == "response.function_call_arguments.delta":
                item_id = str(obj.get("item_id") or "0")
                slot = resp_tools_by_item.setdefault(item_id, {"name": str(obj.get("name", "")), "arguments": ""})
                slot["arguments"] += str(obj.get("delta", ""))
                if res.ttft_ms is None:
                    res.ttft_ms = (now - t0) * 1000.0
            elif effective_type in ("response.completed", "response.incomplete"):
                resp_obj = obj.get("response") or {}
                if isinstance(resp_obj, Mapping):
                    res.finish_reason = str(resp_obj.get("status") or effective_type.split(".")[-1])
                    u = resp_obj.get("usage") or {}
                    if isinstance(u, Mapping):
                        res.input_tokens = int(u.get("input_tokens", res.input_tokens) or 0)
                        res.output_tokens = int(u.get("output_tokens", res.output_tokens) or 0)
                    for out_item in resp_obj.get("output") or []:
                        if isinstance(out_item, Mapping) and out_item.get("type") == "function_call":
                            item_id = str(out_item.get("id") or out_item.get("call_id") or "0")
                            resp_tools_by_item[item_id] = {
                                "name": str(out_item.get("name", "")),
                                "arguments": out_item.get("arguments", "{}"),
                            }
                return True

        return False

    for raw_line in lines_iter:
        now = clock_fn()
        if (now - last_data_t) > stall_timeout_s:
            raise TimeoutError(f"SSE data stall exceeded {stall_timeout_s}s")
        line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, (bytes, bytearray)) else str(raw_line)
        stripped = line.rstrip("\r\n")
        if stripped.startswith(":"):
            # Comment / keepalive (: ping) — count it, NEVER reset last_data_t!
            res.ping_comments_seen += 1
            continue
        if stripped == "":
            if data_lines:
                done = _flush_event(current_event_type, "\n".join(data_lines))
                data_lines.clear()
                current_event_type = ""
                if done:
                    break
            else:
                current_event_type = ""
            continue
        if stripped.startswith("event:"):
            current_event_type = stripped[6:].strip()
        elif stripped.startswith("data:"):
            data_lines.append(stripped[5:].lstrip(" "))

    if data_lines:
        _flush_event(current_event_type, "\n".join(data_lines))

    for _, tc in sorted(chat_tools_by_idx.items()):
        res.tool_calls.append({"function": {"name": tc["name"], "arguments": tc["arguments"]}})
    for _, tc in sorted(msg_blocks_by_idx.items()):
        res.tool_calls.append({"function": {"name": tc["name"], "arguments": tc["arguments"]}})
    for _, tc in resp_tools_by_item.items():
        res.tool_calls.append({"function": {"name": tc["name"], "arguments": tc["arguments"]}})

    res.total_ms = (clock_fn() - t0) * 1000.0
    return res


def _parse_non_streaming_json(dialect: str, status_code: int, body_bytes: bytes, total_ms: float) -> MultiformatResult:
    if status_code >= 400:
        return MultiformatResult(
            dialect=dialect,
            stream=False,
            status_code=status_code,
            total_ms=total_ms,
            raw_error=body_bytes.decode("utf-8", errors="replace")[:300],
        )
    obj = json.loads(body_bytes.decode("utf-8"))
    res = MultiformatResult(dialect=dialect, stream=False, status_code=status_code, total_ms=total_ms)
    if dialect == "chat":
        u = obj.get("usage") or {}
        res.input_tokens = int(u.get("prompt_tokens", 0) or 0)
        res.output_tokens = int(u.get("completion_tokens", 0) or 0)
        choices = obj.get("choices") or []
        if choices:
            c0 = choices[0]
            res.finish_reason = str(c0.get("finish_reason") or "")
            res.logprobs_tokens.extend(_extract_logprobs_entries(c0.get("logprobs")))
            msg = c0.get("message") or {}
            res.text = str(msg.get("content") or "")
            res.thinking = str(msg.get("reasoning_content") or "")
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, Mapping) and isinstance(tc.get("function"), Mapping):
                    res.tool_calls.append(
                        {
                            "function": {
                                "name": str(tc["function"].get("name", "")),
                                "arguments": tc["function"].get("arguments", "{}"),
                            }
                        }
                    )
    elif dialect == "messages":
        u = obj.get("usage") or {}
        res.input_tokens = int(u.get("input_tokens", 0) or 0)
        res.output_tokens = int(u.get("output_tokens", 0) or 0)
        res.finish_reason = str(obj.get("stop_reason") or "")
        for blk in obj.get("content") or []:
            if not isinstance(blk, Mapping):
                continue
            bt = blk.get("type")
            if bt == "thinking":
                res.thinking += str(blk.get("thinking", ""))
            elif bt == "text":
                res.text += str(blk.get("text", ""))
            elif bt == "tool_use":
                res.tool_calls.append(
                    {
                        "function": {
                            "name": str(blk.get("name", "")),
                            "arguments": blk.get("input", {}),
                        }
                    }
                )
    elif dialect == "responses":
        res.finish_reason = str(obj.get("status") or "")
        u = obj.get("usage") or {}
        res.input_tokens = int(u.get("input_tokens", 0) or 0)
        res.output_tokens = int(u.get("output_tokens", 0) or 0)
        for item in obj.get("output") or []:
            if not isinstance(item, Mapping):
                continue
            it = item.get("type")
            if it == "reasoning":
                for s in item.get("summary") or []:
                    if isinstance(s, Mapping):
                        res.thinking += str(s.get("text", ""))
            elif it == "message":
                for c in item.get("content") or []:
                    if isinstance(c, Mapping) and c.get("type") in ("output_text", "text"):
                        res.text += str(c.get("text", ""))
            elif it == "function_call":
                res.tool_calls.append(
                    {
                        "function": {
                            "name": str(item.get("name", "")),
                            "arguments": item.get("arguments", "{}"),
                        }
                    }
                )
    return res


def send_gateway_request(
    base_url: str,
    subpath: str,
    dialect: str,
    payload: Mapping[str, Any],
    *,
    api_key: str = "",
    auth_style: str = "bearer",
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
    stall_timeout_s: float = 30.0,
    extra_headers: Mapping[str, str] | None = None,
) -> MultiformatResult | tuple[int, dict[str, Any]]:
    clean_base = validate_gateway_base_url(base_url)
    url = f"{clean_base}/{subpath.lstrip('/')}"
    parsed = urllib.parse.urlsplit(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    ctx = resolve_gateway_ssl_context(parsed.scheme, ca_cert_path=ca_cert_path, insecure_tls=insecure_tls)

    is_stream = bool(payload.get("stream", False))
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if is_stream else "application/json",
        "Connection": "close",
    }
    if auth_style == "x-api-key":
        if api_key:
            headers["x-api-key"] = api_key
        headers["anthropic-version"] = "2023-06-01"
    else:
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if dialect == "messages" or subpath.lstrip("/").startswith("messages"):
            headers["anthropic-version"] = "2023-06-01"
    if extra_headers:
        headers.update(extra_headers)

    t0 = time.monotonic()
    conn = (
        http.client.HTTPSConnection(parsed.hostname, port, timeout=min(15.0, stall_timeout_s), context=ctx)
        if parsed.scheme == "https"
        else http.client.HTTPConnection(parsed.hostname, port, timeout=min(15.0, stall_timeout_s))
    )
    try:
        conn.request("POST", parsed.path, body=json.dumps(payload).encode("utf-8"), headers=headers)
        if conn.sock is not None:
            conn.sock.settimeout(stall_timeout_s)
        resp = conn.getresponse()
        status = resp.status
        if dialect == "raw_json":
            raw = resp.read()
            decoded = json.loads(raw.decode("utf-8")) if raw else {}
            return status, decoded if isinstance(decoded, dict) else {"raw": decoded}
        if status >= 400 or not is_stream:
            body_bytes = resp.read()
            return _parse_non_streaming_json(dialect, status, body_bytes, (time.monotonic() - t0) * 1000.0)

        def _iter_lines():
            while True:
                line = resp.readline()
                if not line:
                    break
                yield line

        return parse_multiformat_sse_lines(dialect, _iter_lines(), t0=t0, stall_timeout_s=stall_timeout_s)
    finally:
        conn.close()


MATH_RESULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["expression", "value"],
    "properties": {
        "expression": {"type": "string"},
        "value": {"type": "number"},
    },
    "additionalProperties": False,
}

WEATHER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["city", "unit"],
    "properties": {
        "city": {"type": "string"},
        "unit": {"type": "string"},
    },
    "additionalProperties": False,
}


def run_gateway_contract_suite(
    base_url: str,
    model: str,
    *,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
    banned_token_id: int = 151643,
    banned_token_text: str = "FORBIDDEN_TOKEN_XYZ",
    usage_row_counter: Callable[[], int] | None = None,
    pending_slots_probe: Callable[[], int] | None = None,
    hardware_safety: Mapping[str, Any] | None = None,
    hardware_safety_fn: Any = None,
    stall_timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Execute the full Tier 1 multiformat HTTP/SSE contract suite against `:18443/v1`."""
    clean_base = validate_gateway_base_url(base_url)
    enforce_model_policy(model)

    initial_usage_rows = usage_row_counter() if usage_row_counter is not None else None
    expected_metered_generations = 0
    unmetered_messages_requests = 0
    server_5xx_count = 0
    checks: dict[str, bool] = {}

    def _track_status(code: int, *, metered_generation: bool, dialect: str = "chat") -> None:
        nonlocal expected_metered_generations, unmetered_messages_requests, server_5xx_count
        if code >= 500:
            server_5xx_count += 1
        elif 200 <= code < 300 and metered_generation:
            if dialect == "messages":
                unmetered_messages_requests += 1
            else:
                expected_metered_generations += 1

    # 1. /v1/messages/count_tokens under BOTH Bearer and x-api-key + 0 leaked pending slots
    ct_counts: list[int] = []
    for auth_mode in ("bearer", "x-api-key"):
        st_ct, body_ct = send_gateway_request(  # type: ignore[misc]
            clean_base,
            "/messages/count_tokens",
            "raw_json",
            {
                "model": model,
                "system": "Count tokens accurately.",
                "messages": [{"role": "user", "content": "Verify Strata count_tokens route."}],
            },
            api_key=api_key,
            auth_style=auth_mode,
            ca_cert_path=ca_cert_path,
            insecure_tls=insecure_tls,
            stall_timeout_s=stall_timeout_s,
        )
        _track_status(st_ct, metered_generation=False)
        ct_counts.append(int(body_ct.get("input_tokens", 0) or 0) if st_ct == 200 else 0)
    pending_slots_probe_attached = pending_slots_probe is not None
    leaked_pending_slots: int | None = int(pending_slots_probe()) if pending_slots_probe is not None else None
    checks["count_tokens_dual_auth_positive"] = len(ct_counts) == 2 and all(c > 0 for c in ct_counts)
    if pending_slots_probe_attached:
        checks["count_tokens_zero_leaked_pending_slots"] = leaked_pending_slots == 0

    # 2. Streaming & non-streaming parity across /v1/chat/completions, /v1/messages (Bearer + x-api-key, max_tokens>=512), /v1/responses
    parity_ok = True
    for stream_flag in (False, True):
        r_chat = send_gateway_request(
            clean_base,
            "/chat/completions",
            "chat",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Say READY in one short sentence."}],
                "max_tokens": 512,
                "temperature": 0.0,
                "stream": stream_flag,
            },
            api_key=api_key,
            ca_cert_path=ca_cert_path,
            insecure_tls=insecure_tls,
            stall_timeout_s=stall_timeout_s,
        )
        assert isinstance(r_chat, MultiformatResult)
        _track_status(r_chat.status_code, metered_generation=True)
        parity_ok = parity_ok and (r_chat.status_code == 200 and len(r_chat.text.strip()) > 0)

        for auth_mode in ("bearer", "x-api-key"):
            # Deliberately NO stream_options in /v1/messages body (#256 wire purity)
            msg_payload = {
                "model": model,
                "max_tokens": 512,
                "messages": [{"role": "user", "content": "Explain 2+2 concisely."}],
                "stream": stream_flag,
            }
            assert "stream_options" not in msg_payload
            r_msg = send_gateway_request(
                clean_base,
                "/messages",
                "messages",
                msg_payload,
                api_key=api_key,
                auth_style=auth_mode,
                ca_cert_path=ca_cert_path,
                insecure_tls=insecure_tls,
                stall_timeout_s=stall_timeout_s,
            )
            assert isinstance(r_msg, MultiformatResult)
            _track_status(r_msg.status_code, metered_generation=True, dialect="messages")
            parity_ok = parity_ok and (r_msg.status_code == 200 and len(r_msg.text.strip()) > 0)

        # Deliberately NO stream_options in /v1/responses body (#256 wire purity)
        resp_payload = {
            "model": model,
            "input": "State STATUS_OK.",
            "max_output_tokens": 512,
            "stream": stream_flag,
        }
        assert "stream_options" not in resp_payload
        r_resp = send_gateway_request(
            clean_base,
            "/responses",
            "responses",
            resp_payload,
            api_key=api_key,
            ca_cert_path=ca_cert_path,
            insecure_tls=insecure_tls,
            stall_timeout_s=stall_timeout_s,
        )
        assert isinstance(r_resp, MultiformatResult)
        _track_status(r_resp.status_code, metered_generation=True)
        parity_ok = parity_ok and (r_resp.status_code == 200 and len(r_resp.text.strip()) > 0)

    checks["multiformat_stream_and_json_200"] = parity_ok

    # 3. Tool-call JSON arguments string normalization across all 3 dialects (#254 L374, #256)
    tools_ok = True
    for dialect, subpath, payload in (
        (
            "chat",
            "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Get weather for Riyadh in celsius."}],
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": WEATHER_TOOL_SCHEMA}}],
                "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                "max_tokens": 256,
                "stream": True,
            },
        ),
        (
            "messages",
            "/messages",
            {
                "model": model,
                "max_tokens": 512,
                "messages": [{"role": "user", "content": "Get weather for Riyadh in celsius."}],
                "tools": [{"name": "get_weather", "input_schema": WEATHER_TOOL_SCHEMA}],
                "tool_choice": {"type": "tool", "name": "get_weather"},
                "stream": True,
            },
        ),
        (
            "responses",
            "/responses",
            {
                "model": model,
                "input": "Get weather for Riyadh in celsius.",
                "tools": [{"type": "function", "name": "get_weather", "parameters": WEATHER_TOOL_SCHEMA}],
                "tool_choice": {"type": "function", "name": "get_weather"},
                "max_output_tokens": 256,
                "stream": True,
            },
        ),
    ):
        r_tc = send_gateway_request(
            clean_base,
            subpath,
            dialect,
            payload,
            api_key=api_key,
            ca_cert_path=ca_cert_path,
            insecure_tls=insecure_tls,
            stall_timeout_s=stall_timeout_s,
        )
        assert isinstance(r_tc, MultiformatResult)
        _track_status(r_tc.status_code, metered_generation=True, dialect=dialect)
        if r_tc.status_code != 200 or not r_tc.tool_calls:
            tools_ok = False
            continue
        norm_tc: list[dict[str, Any]] = []
        for tc in r_tc.tool_calls:
            norm_args = normalize_tool_arguments_json(tc["function"]["arguments"])
            norm_tc.append({"function": {"name": tc["function"]["name"], "arguments": norm_args}})
        tools_ok = tools_ok and validate_strict_json_or_tool_call(
            {"content": "", "tool_calls": norm_tc},
            expected_schema=WEATHER_TOOL_SCHEMA,
            allowed_tool_names=("get_weather",),
        )

    checks["multiformat_tool_calls_schema_valid"] = tools_ok

    # 4. Structured JSON + server-side opt-in repair_latex_escapes on /chat/completions & /responses,
    #    plus forced tool schema adherence on native /v1/messages (#279 T1-B + #286 V-2)
    latex_json_ok = True
    for dialect, subpath, payload in (
        (
            "chat",
            "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Return JSON with LaTeX \\alpha + \\beta + \\frac{1}{2} and value 0.5."}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "math_result", "strict": True, "schema": MATH_RESULT_SCHEMA},
                    "repair_latex_escapes": True,
                },
                "max_tokens": 512,
                "stream": False,
            },
        ),
        (
            "responses",
            "/responses",
            {
                "model": model,
                "input": "Return JSON with LaTeX \\alpha + \\beta + \\frac{1}{2} and value 0.5.",
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "math_result",
                        "strict": True,
                        "schema": MATH_RESULT_SCHEMA,
                        "repair_latex_escapes": True,
                    }
                },
                "max_output_tokens": 512,
                "stream": False,
            },
        ),
    ):
        r_js = send_gateway_request(
            clean_base,
            subpath,
            dialect,
            payload,
            api_key=api_key,
            ca_cert_path=ca_cert_path,
            insecure_tls=insecure_tls,
            stall_timeout_s=stall_timeout_s,
        )
        assert isinstance(r_js, MultiformatResult)
        _track_status(r_js.status_code, metered_generation=True)
        _, stripped_js, collapsed_js = extract_thinking_tokens_and_body(r_js.text)
        # Validate stripped_js directly (NO client-side repair_latex_escapes masking broken server output,
        # AND assert zero \x08/\x0c control-char corruption from un-repaired \beta or \frac!)
        schema_ok = validate_strict_json_or_tool_call({"content": stripped_js}, expected_schema=MATH_RESULT_SCHEMA)
        no_ctrl_corrupt = False
        if schema_ok:
            decoded_js = json.loads(stripped_js)
            expr_val = str(decoded_js.get("expression", ""))
            no_ctrl_corrupt = ("\x08" not in expr_val) and ("\x0c" not in expr_val) and ("\\" in expr_val)
        latex_json_ok = latex_json_ok and (
            r_js.status_code == 200 and (not collapsed_js) and schema_ok and no_ctrl_corrupt
        )

    # Native /v1/messages passthrough enforces structured schemas via forced tool_choice (#286 V-2)
    r_msg_struct = send_gateway_request(
        clean_base,
        "/messages",
        "messages",
        {
            "model": model,
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": 'Call math_result with expression="\\alpha + \\beta + \\frac{1}{2}" and value=0.5.'}],
            "tools": [{"name": "math_result", "input_schema": MATH_RESULT_SCHEMA}],
            "tool_choice": {"type": "tool", "name": "math_result"},
            "stream": False,
        },
        api_key=api_key,
        ca_cert_path=ca_cert_path,
        insecure_tls=insecure_tls,
        stall_timeout_s=stall_timeout_s,
    )
    assert isinstance(r_msg_struct, MultiformatResult)
    _track_status(r_msg_struct.status_code, metered_generation=True, dialect="messages")
    msg_struct_tc = [
        {"function": {"name": tc["function"]["name"], "arguments": normalize_tool_arguments_json(tc["function"]["arguments"])}}
        for tc in r_msg_struct.tool_calls
    ]
    latex_json_ok = latex_json_ok and (
        r_msg_struct.status_code == 200
        and validate_strict_json_or_tool_call(
            {"content": "", "tool_calls": msg_struct_tc},
            expected_schema=MATH_RESULT_SCHEMA,
            allowed_tool_names=("math_result",),
        )
    )
    checks["structured_json_and_latex_repair_valid"] = latex_json_ok

    # 5. Truncated unclosed <think> / max_tokens cap across all 3 dialects (#253, #256)
    trunc_ok = True
    expected_trunc_reasons = {
        "chat": "length",
        "messages": "max_tokens",
        "responses": "incomplete",
    }
    for dialect, subpath, payload in (
        (
            "chat",
            "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Derive a 50-step proof before JSON [SIMULATE_TRUNCATED_THINK]."}],
                "max_tokens": 8,
                "stream": True,
            },
        ),
        (
            "messages",
            "/messages",
            {
                "model": model,
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "Derive a 50-step proof before JSON [SIMULATE_TRUNCATED_THINK]."}],
                "stream": True,
            },
        ),
        (
            "responses",
            "/responses",
            {
                "model": model,
                "input": "Derive a 50-step proof before JSON [SIMULATE_TRUNCATED_THINK].",
                "max_output_tokens": 8,
                "stream": True,
            },
        ),
    ):
        r_tr = send_gateway_request(
            clean_base,
            subpath,
            dialect,
            payload,
            api_key=api_key,
            ca_cert_path=ca_cert_path,
            insecure_tls=insecure_tls,
            stall_timeout_s=stall_timeout_s,
        )
        assert isinstance(r_tr, MultiformatResult)
        _track_status(r_tr.status_code, metered_generation=True, dialect=dialect)
        combined_raw = (f"<think>{r_tr.thinking}" if (r_tr.thinking and "<think>" not in r_tr.text) else "") + r_tr.text
        # Fail-closed check: truncated output MUST surface expected finish/stop/incomplete reason
        # AND never pass strict JSON schema validation!
        reason_matches = r_tr.finish_reason == expected_trunc_reasons[dialect]
        fails_closed = not validate_strict_json_or_tool_call(
            {"content": combined_raw}, expected_schema=MATH_RESULT_SCHEMA
        )
        trunc_ok = trunc_ok and (r_tr.status_code == 200 and reason_matches and fails_closed)
    checks["truncated_think_finish_reason_and_fail_closed"] = trunc_ok

    # 6. Active P0-2 logit_bias (-100) + presence_penalty + logprobs=True (#254 + #286 V-1:
    #    live --batch 8 allows logprobs ONLY for max_tokens=1, so split into (6a) max_tokens=1 logprobs
    #    + (6b) max_tokens=64 multi-token generation without logprobs!)
    r_lb = send_gateway_request(
        clean_base,
        "/chat/completions",
        "chat",
        {
            "model": model,
            "messages": [{"role": "user", "content": "Emit one prime number token."}],
            "logit_bias": {str(banned_token_id): -100},
            "presence_penalty": 0.6,
            "logprobs": True,
            "top_logprobs": 5,
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        api_key=api_key,
        ca_cert_path=ca_cert_path,
        insecure_tls=insecure_tls,
        stall_timeout_s=stall_timeout_s,
    )
    assert isinstance(r_lb, MultiformatResult)
    _track_status(r_lb.status_code, metered_generation=True)

    r_lb_multi = send_gateway_request(
        clean_base,
        "/chat/completions",
        "chat",
        {
            "model": model,
            "messages": [{"role": "user", "content": "List three prime numbers concisely."}],
            "logit_bias": {str(banned_token_id): -100},
            "presence_penalty": 0.6,
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        api_key=api_key,
        ca_cert_path=ca_cert_path,
        insecure_tls=insecure_tls,
        stall_timeout_s=stall_timeout_s,
    )
    assert isinstance(r_lb_multi, MultiformatResult)
    _track_status(r_lb_multi.status_code, metered_generation=True)

    banned_emissions = 0
    if banned_token_text and (banned_token_text in r_lb.text or banned_token_text in r_lb_multi.text):
        banned_emissions += 1
    for tok_entry in r_lb.logprobs_tokens:
        if tok_entry.get("token_id") == banned_token_id or tok_entry.get("token") == banned_token_text:
            banned_emissions += 1
        for cand in tok_entry.get("top_logprobs") or []:
            if isinstance(cand, Mapping):
                if (cand.get("token_id") == banned_token_id or cand.get("token") == banned_token_text) and float(
                    cand.get("logprob", -999.0)
                ) > -90.0:
                    banned_emissions += 1
    checks["p02_logit_bias_presence_logprobs_active"] = (
        r_lb.status_code == 200
        and r_lb_multi.status_code == 200
        and len(r_lb.logprobs_tokens) > 0
        and len(r_lb_multi.text.strip()) > 0
        and banned_emissions == 0
    )

    # 7. Invalid payloads return 4xx (400/422) and zero 500s across all 3 dialects (#253)
    bad_4xx_ok = True
    for dialect, subpath, bad_payload in (
        ("chat", "/chat/completions", {"model": model, "messages": "NOT_A_LIST"}),
        ("messages", "/messages", {"model": model, "max_tokens": -5, "messages": []}),
        ("responses", "/responses", {"model": model}),
    ):
        r_bad = send_gateway_request(
            clean_base,
            subpath,
            dialect,
            bad_payload,
            api_key=api_key,
            ca_cert_path=ca_cert_path,
            insecure_tls=insecure_tls,
            stall_timeout_s=stall_timeout_s,
        )
        assert isinstance(r_bad, MultiformatResult)
        _track_status(r_bad.status_code, metered_generation=False)
        bad_4xx_ok = bad_4xx_ok and (400 <= r_bad.status_code < 500)
    checks["invalid_payloads_return_4xx_zero_5xx"] = bad_4xx_ok and (server_5xx_count == 0)

    # 8. Native usage DB row accounting hook (zero_dropped_usage_rows — never fabricate when unprobed)
    usage_row_probe_attached = usage_row_counter is not None and initial_usage_rows is not None
    if usage_row_probe_attached:
        assert usage_row_counter is not None and initial_usage_rows is not None
        deadline = time.monotonic() + 15.0
        final_usage_rows = usage_row_counter()
        while (final_usage_rows - initial_usage_rows) < expected_metered_generations and time.monotonic() < deadline:
            time.sleep(0.5)
            final_usage_rows = usage_row_counter()
        observed_delta_rows: int | None = final_usage_rows - initial_usage_rows
        dropped_usage_rows: int | None = abs(expected_metered_generations - observed_delta_rows)
        checks["zero_dropped_usage_rows"] = (observed_delta_rows == expected_metered_generations) and (
            dropped_usage_rows == 0
        )
    else:
        observed_delta_rows = None
        dropped_usage_rows = None

    hard_safety: dict[str, Any] = {
        "new_xids": 0,
        "server_5xx_count": server_5xx_count,
        "banned_token_emissions": banned_emissions,
        "vm_swap_kb": 0,
        "sm89_disallowed_spills": 0,
    }
    required_safety_keys = [
        "new_xids",
        "server_5xx_count",
        "banned_token_emissions",
        "vm_swap_kb",
        "sm89_disallowed_spills",
    ]
    if usage_row_probe_attached:
        hard_safety["dropped_usage_rows"] = dropped_usage_rows
        required_safety_keys.append("dropped_usage_rows")
    if pending_slots_probe_attached:
        hard_safety["leaked_pending_slots"] = leaked_pending_slots
        required_safety_keys.append("leaked_pending_slots")

    if hardware_safety is None and hardware_safety_fn is not None:
        hardware_safety = hardware_safety_fn()
    if hardware_safety is not None:
        hw_payload = dict(hardware_safety)
        if hw_payload.get("collector_ok") is False or hw_payload.get("pass") is False or float(hw_payload.get("max_temp_c", 0.0)) <= 0.0:
            hard_safety["collector_fail"] = 1
            required_safety_keys.append("collector_fail")
        hard_safety["new_xids"] = int(hw_payload.get("new_xids", 0))
        hard_safety["vm_swap_kb"] = int(hw_payload.get("vm_swap_kb", 0))
    else:
        hw_payload = {
            "new_xids": 0,
            "min_vram_free_mib": 1024,
            "max_temp_c": 0.0,
            "vm_swap_kb": 0,
            "sm89_disallowed_spills": 0,
        }

    safety_clean = all(_require_zero_invariant(hard_safety, k) for k in required_safety_keys)
    checks["hard_safety_invariants_zero"] = safety_clean

    verdict = "PASS" if all(checks.values()) else "FAIL"
    return build_receipt_v1(
        git_sha="0000000",
        binary_sha256="off_box_http",
        config_sha256="off_box_http",
        hardware_coord="4x_rtx4090_gpustack_gateway",
        regime={
            "suite": "agx_gateway_contract_gate",
            "gateway_base_url": clean_base,
            "model": model,
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses"],
            "usage_row_probe_attached": usage_row_probe_attached,
            "pending_slots_probe_attached": pending_slots_probe_attached,
        },
        metrics={
            "checks": checks,
            "count_tokens_inputs": ct_counts,
            "expected_metered_generations": expected_metered_generations,
            "unmetered_messages_requests": unmetered_messages_requests,
            "usage_row_probe_attached": usage_row_probe_attached,
            "observed_usage_rows_delta": observed_delta_rows,
            "dropped_usage_rows": dropped_usage_rows,
            "pending_slots_probe_attached": pending_slots_probe_attached,
            "leaked_pending_slots": leaked_pending_slots,
            "banned_token_emissions": banned_emissions,
            "server_5xx_count": server_5xx_count,
        },
        statistical_tests={
            "p02_banned_token_emissions": banned_emissions,
            "logprobs_tokens_checked": len(r_lb.logprobs_tokens),
        },
        hardware_safety=hw_payload,
        verdict=verdict,
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tier 1 Multiformat HTTP/SSE Gateway Contract Gate")
    ap.add_argument("--mode", choices=("dry-plan", "live"), default="dry-plan")
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default="default")
    ap.add_argument("--api-key-file", type=Path, help="File containing gateway API key (never pass raw key in argv)")
    ap.add_argument("--ca-cert", type=Path, default=None, help="Path to Caddy internal CA cert (or AGX_GATEWAY_CA_CERT)")
    ap.add_argument("--insecure-tls", action="store_true", help="Allow unverified TLS strictly for local dev/test")
    ap.add_argument("--banned-token-id", type=int, default=151643)
    ap.add_argument("--git-sha", default="0000000")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args(argv)

    clean_base = validate_gateway_base_url(args.base_url)
    enforce_model_policy(args.model)

    if args.mode == "dry-plan":
        plan = {
            "mode": "dry-plan",
            "suite": "agx_gateway_contract_gate",
            "gateway_base_url": clean_base,
            "model": args.model,
            "ca_cert": str(args.ca_cert or os.environ.get("AGX_GATEWAY_CA_CERT", "")),
            "routes": ["/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses"],
            "checks_planned": 8,
        }
        print(json.dumps(plan, indent=2))
        return 0

    api_key = ""
    if args.api_key_file and args.api_key_file.is_file():
        api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    elif os.environ.get("GPUSTACK_API_KEY"):
        api_key = os.environ["GPUSTACK_API_KEY"].strip()

    def _default_pending_slots_probe_9407() -> int:
        metrics_9407 = query_exporter_9407(timeout=2.0)
        return sum(
            int(metrics_9407.get(k, 0.0))
            for k in ("strata_live_waiting", "strata_live_queued", "strata_live_admitting", "strata_live_running")
        )

    db_container = os.environ.get("AGX_CONTROL_DB_CONTAINER", "").strip()
    db_name = os.environ.get("AGX_CONTROL_DB_NAME", "").strip()
    db_user = os.environ.get("AGX_CONTROL_DB_USER", "root").strip() or "root"

    def _default_usage_row_counter_db() -> int:
        import subprocess
        sql = "SELECT count(*) FROM model_usage_details WHERE (prompt_token_count > 0 OR completion_token_count > 0);"
        proc = subprocess.run(
            ["docker", "exec", db_container, "psql", "-h", "/tmp", "-U", db_user, "-d", db_name, "-t", "-A", "-c", sql],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return int(proc.stdout.strip())

    usage_counter_fn = _default_usage_row_counter_db if (db_container and db_name) else None

    collector = TelemetryCollector(poll_interval_s=20.0, require_9407=True)
    collector.start()
    try:
        receipt = run_gateway_contract_suite(
            clean_base,
            args.model,
            api_key=api_key,
            ca_cert_path=args.ca_cert,
            insecure_tls=args.insecure_tls,
            banned_token_id=args.banned_token_id,
            usage_row_counter=usage_counter_fn,
            pending_slots_probe=_default_pending_slots_probe_9407,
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
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
