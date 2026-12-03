"""Bounded HTTP & SSE streaming client with TTFT/ITL/TPOT telemetry and stall watchdogs.

Supports OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and
Anthropic `/v1/messages` SSE streams using Python's standard library (zero external
runtime dependency, zero hardcoded hosts/IPs).
"""
from __future__ import annotations

import http.client
import json
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Mapping


class StreamStallTimeoutError(TimeoutError):
    """Raised when an SSE stream makes zero token/event progress within `stall_timeout_s`."""


@dataclass
class SSECompletionResult:
    status_code: int
    content: str
    reasoning_content: str
    tool_calls: list[dict[str, Any]]
    finish_reason: str | None
    ttft_ms: float | None
    total_ms: float
    itl_ms: list[float] = field(default_factory=list)
    tpot_ms: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    raw_chunks: int = 0
    response_id: str | None = None
    error: dict[str, Any] | None = None


def _make_ssl_context(verify_tls: bool) -> ssl.SSLContext:
    if verify_tls:
        return ssl.create_default_context()
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = 60.0,
    verify_tls: bool = True,
) -> tuple[int, dict[str, Any], float]:
    """Execute a bounded non-streaming JSON POST returning (status_code, parsed_json, latency_ms)."""
    body = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    ctx = _make_ssl_context(verify_tls) if url.lower().startswith("https://") else None
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s, context=ctx) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return resp.status, (json.loads(raw) if raw.strip() else {}), elapsed_ms
    except urllib.error.HTTPError as err:
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        raw = err.read().decode("utf-8", errors="replace") if err.fp else ""
        try:
            parsed = json.loads(raw) if raw.strip() else {"error": {"message": str(err)}}
        except ValueError:
            parsed = {"error": {"message": raw or str(err)}}
        return err.code, parsed, elapsed_ms


def stream_chat_sse(
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    connect_timeout_s: float = 10.0,
    stall_timeout_s: float = 30.0,
    total_timeout_s: float = 90.0,
    verify_tls: bool = True,
) -> SSECompletionResult:
    """Stream an OpenAI or Anthropic SSE request with exact TTFT, ITL, TPOT, and stall watchdog."""
    parsed_url = urllib.parse.urlsplit(url)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.hostname:
        raise ValueError(f"Invalid HTTP(S) URL: {url}")

    req_body = dict(payload)
    req_body.setdefault("stream", True)
    encoded = json.dumps(req_body, ensure_ascii=False).encode("utf-8")

    port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
    path = parsed_url.path or "/"
    if parsed_url.query:
        path = f"{path}?{parsed_url.query}"

    req_headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }
    if headers:
        req_headers.update(headers)

    t_start = time.monotonic()
    if parsed_url.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            parsed_url.hostname,
            port,
            timeout=min(connect_timeout_s, stall_timeout_s),
            context=_make_ssl_context(verify_tls),
        )
    else:
        conn = http.client.HTTPConnection(
            parsed_url.hostname,
            port,
            timeout=min(connect_timeout_s, stall_timeout_s),
        )

    try:
        conn.request("POST", path, body=encoded, headers=req_headers)
        if conn.sock is not None:
            conn.sock.settimeout(stall_timeout_s)
        resp = conn.getresponse()
        status = resp.status
        ctype = (resp.getheader("Content-Type") or "").lower()

        if status >= 400 or "event-stream" not in ctype:
            raw = resp.read().decode("utf-8", errors="replace")
            total_ms = (time.monotonic() - t_start) * 1000.0
            try:
                obj = json.loads(raw) if raw.strip() else {}
            except ValueError:
                obj = {"error": {"message": raw}}
            if status >= 400:
                err_obj = obj.get("error") if isinstance(obj.get("error"), dict) else {"message": raw}
                return SSECompletionResult(
                    status_code=status,
                    content="",
                    reasoning_content="",
                    tool_calls=[],
                    finish_reason=None,
                    ttft_ms=None,
                    total_ms=total_ms,
                    error=err_obj,
                )
            # Non-SSE JSON fallback
            choice = (obj.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            return SSECompletionResult(
                status_code=status,
                content=msg.get("content") or choice.get("text") or "",
                reasoning_content=msg.get("reasoning_content") or "",
                tool_calls=list(msg.get("tool_calls") or []),
                finish_reason=choice.get("finish_reason"),
                ttft_ms=total_ms,
                total_ms=total_ms,
                usage=dict(obj.get("usage") or {}),
                raw_chunks=1,
                response_id=obj.get("id"),
            )

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_by_idx: dict[int, dict[str, Any]] = {}
        itl_ms: list[float] = []
        ttft_ms: float | None = None
        last_token_t: float | None = None
        finish_reason: str | None = None
        usage: dict[str, Any] = {}
        resp_id: str | None = None
        stream_err: dict[str, Any] | None = None
        raw_chunks = 0
        last_progress_t = time.monotonic()

        while True:
            now_before = time.monotonic()
            if (now_before - t_start) > total_timeout_s:
                raise TimeoutError(f"SSE stream exceeded total_timeout_s={total_timeout_s}s")
            if (now_before - last_progress_t) > stall_timeout_s:
                raise StreamStallTimeoutError(f"SSE stream stalled > {stall_timeout_s}s without progress")
            if conn.sock is not None:
                rem = max(0.05, min(stall_timeout_s - (now_before - last_progress_t), total_timeout_s - (now_before - t_start)))
                conn.sock.settimeout(rem)
            try:
                raw_line = resp.fp.readline()
            except socket.timeout as exc:
                if (time.monotonic() - t_start) >= total_timeout_s:
                    raise TimeoutError(f"SSE stream exceeded total_timeout_s={total_timeout_s}s") from exc
                raise StreamStallTimeoutError(f"SSE stream stalled > {stall_timeout_s}s waiting for chunk") from exc

            if not raw_line:
                break
            now = time.monotonic()
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                last_progress_t = now
                break
            try:
                evt = json.loads(data_str)
            except ValueError:
                continue
            if not isinstance(evt, dict):
                continue

            last_progress_t = now

            raw_chunks += 1
            if evt.get("id") and not resp_id:
                resp_id = str(evt["id"])
            if isinstance(evt.get("error"), dict):
                stream_err = evt["error"]
            if isinstance(evt.get("usage"), dict) and evt["usage"]:
                usage.update(evt["usage"])

            emitted_token = False
            # OpenAI chat / completion chunk
            choices = evt.get("choices")
            if isinstance(choices, list) and choices:
                ch0 = choices[0] or {}
                if ch0.get("finish_reason"):
                    finish_reason = ch0["finish_reason"]
                delta = ch0.get("delta") if isinstance(ch0.get("delta"), dict) else {}
                c_piece = delta.get("content") if "content" in delta else ch0.get("text")
                r_piece = delta.get("reasoning_content") or delta.get("reasoning")
                if c_piece:
                    content_parts.append(str(c_piece))
                    emitted_token = True
                if r_piece:
                    reasoning_parts.append(str(r_piece))
                    emitted_token = True
                for tc in delta.get("tool_calls") or ():
                    idx = int(tc.get("index", 0))
                    slot = tool_by_idx.setdefault(
                        idx,
                        {"id": tc.get("id") or "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                        emitted_token = True
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
                        emitted_token = True

            # OpenAI /v1/responses & Anthropic /v1/messages delta compatibility
            etype = evt.get("type") or ""
            if etype == "response.output_text.delta" and evt.get("delta"):
                content_parts.append(str(evt["delta"]))
                emitted_token = True
            elif etype == "content_block_delta":
                blk_delta = evt.get("delta") or {}
                if blk_delta.get("type") == "text_delta" and blk_delta.get("text"):
                    content_parts.append(str(blk_delta["text"]))
                    emitted_token = True
                elif blk_delta.get("type") == "thinking_delta" and blk_delta.get("thinking"):
                    reasoning_parts.append(str(blk_delta["thinking"]))
                    emitted_token = True
            elif etype == "message_delta":
                md = evt.get("delta") or {}
                if md.get("stop_reason"):
                    finish_reason = str(md["stop_reason"])

            if emitted_token:
                if ttft_ms is None:
                    ttft_ms = (now - t_start) * 1000.0
                elif last_token_t is not None:
                    itl_ms.append((now - last_token_t) * 1000.0)
                last_token_t = now

        total_ms = (time.monotonic() - t_start) * 1000.0
        tpot_ms = (sum(itl_ms) / len(itl_ms)) if itl_ms else None
        tool_calls = [tool_by_idx[k] for k in sorted(tool_by_idx)]
        return SSECompletionResult(
            status_code=status,
            content="".join(content_parts),
            reasoning_content="".join(reasoning_parts),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            itl_ms=itl_ms,
            tpot_ms=tpot_ms,
            usage=usage,
            raw_chunks=raw_chunks,
            response_id=resp_id,
            error=stream_err,
        )
    finally:
        conn.close()
