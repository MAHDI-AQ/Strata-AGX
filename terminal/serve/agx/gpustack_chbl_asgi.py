# -*- coding: utf-8 -*-
"""Drop-in ASGI 3.0 middleware and multi-target route adapter for heterogeneous CHBL routing.

Works with FastAPI / Starlette / Uvicorn gateways (including OpenAI-compatible
multi-target routes mixing local model instances and external provider targets)
using only the Python standard library.
"""

from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import logging
import math
import os
import posixpath
import re
import threading
import urllib.parse
from typing import Any, Awaitable, Callable, Mapping, Sequence

from serve.agx.chbl_router import (
    CHBLRouter,
    FAILOVER_HTTP_STATUSES,
    NoHealthyBackendError,
    RetryableUpstreamError,
    RouteDecision,
    RouterBackend,
    estimate_prompt_tokens,
    extract_sticky_routing_key,
)

logger = logging.getLogger("strata.agx.gpustack_chbl_asgi")

DEFAULT_ROUTED_PATHS = frozenset(
    (
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/responses",
        "/v1-openai/chat/completions",
        "/v1-openai/completions",
        "/v1-openai/responses",
    )
)

DEFAULT_WARM_PATHS = frozenset(("/v1/cache/warm", "/v1-openai/cache/warm"))
DEFAULT_STATUS_PATHS = frozenset(("/v1/router/status",))
DEFAULT_ASGI_ZERO_PARSE_MIN_BYTES = 65536
DEFAULT_ASGI_MAX_BODY_MIB_LEGACY = 16
DEFAULT_ASGI_MAX_BODY_MIB_ZERO_PARSE = 64

_JSON_WS_BYTES = frozenset(b" \t\r\n")
_STRUCT_TOKEN_RE = re.compile(rb'["{}\[\]]')
_MAX_SLICE_PARSE_BYTES = 524288
_MAX_SCALAR_PARSE_BYTES = 8192
_MAX_LEADING_SYS_MSG_BYTES = 262144


def asgi_zero_parse_route_enabled() -> bool:
    """Opt-in (`default=0`): bypass full `json.loads()` on large vision/text ASGI bodies (`STRATA_ASGI_ZERO_PARSE_ROUTE=1`)."""
    raw = os.environ.get("STRATA_ASGI_ZERO_PARSE_ROUTE", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def asgi_zero_parse_min_bytes() -> int:
    """Minimum body byte size before engaging zero-parse ASGI scanning (`STRATA_ASGI_ZERO_PARSE_MIN_BYTES`, default 65536)."""
    raw = os.environ.get("STRATA_ASGI_ZERO_PARSE_MIN_BYTES", "").strip()
    if not raw:
        return DEFAULT_ASGI_ZERO_PARSE_MIN_BYTES
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_ASGI_ZERO_PARSE_MIN_BYTES


def asgi_max_body_bytes(default_bytes: int | None = None, *, zero_parse: bool | None = None) -> int:
    """Resolve effective ASGI body cap (`STRATA_ASGI_MAX_BODY_MIB`; 0 = legacy 16 MiB or 64 MiB when zero-parse ON)."""
    raw = os.environ.get("STRATA_ASGI_MAX_BODY_MIB", "").strip()
    if raw:
        try:
            mib = int(raw)
            if mib > 0:
                return max(65536, min(1024, mib) * 1024 * 1024)
        except ValueError:
            pass
    if default_bytes is not None:
        return max(65536, int(default_bytes))
    zp_on = asgi_zero_parse_route_enabled() if zero_parse is None else bool(zero_parse)
    mib_default = DEFAULT_ASGI_MAX_BODY_MIB_ZERO_PARSE if zp_on else DEFAULT_ASGI_MAX_BODY_MIB_LEGACY
    return mib_default * 1024 * 1024


def _refresh_env_settings(cfg: dict[str, Any] | None = None) -> None:
    """Propagate `STRATA_ASGI_*` entries from `cfg['env']` without clobbering shell overrides."""
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k in (
            "STRATA_ASGI_ZERO_PARSE_ROUTE",
            "STRATA_ASGI_ZERO_PARSE_MIN_BYTES",
            "STRATA_ASGI_MAX_BODY_MIB",
        ):
            v = cfg["env"].get(k)
            if v is not None:
                os.environ.setdefault(k, str(v))


def _skip_ws(buf: bytes, pos: int, n: int) -> int:
    while pos < n and buf[pos] in _JSON_WS_BYTES:
        pos += 1
    return pos


def _skip_json_string(buf: bytes, start_quote: int, n: int) -> int:
    """Given `buf[start_quote] == ord('"')`, return index right after closing quote, or -1 if unclosed."""
    i = start_quote + 1
    while i < n:
        q = buf.find(b'"', i)
        if q < 0:
            return -1
        bs = 0
        j = q - 1
        while j > start_quote and buf[j] == 92:  # '\\'
            bs += 1
            j -= 1
        if (bs & 1) == 0:
            return q + 1
        i = q + 1
    return -1


def _skip_json_primitive(buf: bytes, start: int, n: int) -> int:
    """Advance across a JSON number/bool/null token; return end index or -1 if invalid."""
    if start >= n:
        return -1
    b0 = buf[start]
    if b0 == 116:  # 't'
        return start + 4 if buf[start : start + 4] == b"true" else -1
    if b0 == 102:  # 'f'
        return start + 5 if buf[start : start + 5] == b"false" else -1
    if b0 == 110:  # 'n'
        return start + 4 if buf[start : start + 4] == b"null" else -1
    if b0 == 45 or 48 <= b0 <= 57:  # '-' or '0'..'9'
        p = start + 1
        while p < n and buf[p] in b"0123456789.eE+-":
            p += 1
        return p
    return -1


def _bounded_content_fingerprint(buf: bytes, start: int, end: int) -> str:
    """Deterministic O(1) bounded SHA-256 fingerprint for oversized (>256 KiB) JSON values."""
    span = max(0, end - start)
    h = hashlib.sha256()
    h.update(f"strata-zp-fp-v1:{span}:".encode("ascii"))
    if span <= 12288:
        h.update(buf[start:end])
    else:
        mid = start + (span >> 1) - 2048
        h.update(buf[start : start + 4096])
        h.update(buf[mid : mid + 4096])
        h.update(buf[end - 4096 : end])
    return h.hexdigest()


def _scan_nested_value(
    buf: bytes,
    start: int,
    n: int,
    *,
    hops: list[int],
    max_struct_hops: int,
    inspect_vision_and_text: bool = False,
    capture_leading_sys_msgs: bool = False,
) -> tuple[int, bool, int, int, list[dict[str, Any]], tuple[int, int] | None] | None:
    """Scan a JSON value starting at `start` (`{`, `[`, `"`, or primitive) in C-speed.

    Returns `(end_pos, has_vision, image_count, text_bytes, leading_sys_msgs, first_elem_span)`
    or `None` on malformed JSON or `max_struct_hops` exhaustion (fail-closed).
    """
    if start >= n:
        return None
    b0 = buf[start]
    if b0 == 34:  # '"'
        hops[0] += 1
        if hops[0] > max_struct_hops:
            return None
        end = _skip_json_string(buf, start, n)
        if end < 0:
            return None
        tbytes = 0
        has_vis = False
        img_cnt = 0
        if inspect_vision_and_text:
            slen = end - start - 2
            if slen >= 11 and buf[start + 1 : start + 12] == b"data:image/":
                has_vis = True
                img_cnt = 1 if slen >= 4096 else max(1, buf[start + 1 : end - 1].count(b"data:image/"))
            elif slen >= 11 and b"data:image/" in buf[start + 1 : end - 1]:
                has_vis = True
                img_cnt = max(1, buf[start + 1 : end - 1].count(b"data:image/"))
                tbytes = slen
            else:
                tbytes = slen
        return (end, has_vis, img_cnt, tbytes, [], None)
    if b0 not in (123, 91):  # not '{' or '['
        end = _skip_json_primitive(buf, start, n)
        if end < 0:
            return None
        return (end, False, 0, 0, [], None)

    # Container (`{` or `[`) scan using C-accelerated `_STRUCT_TOKEN_RE` + `bytes.find('"')`.
    stack: list[int] = [b0]
    obj_counted_img: list[bool] = [False]
    last_key_at_depth: list[bytes] = [b""]
    frame_key: list[bytes] = [b""]
    hops[0] += 1
    if hops[0] > max_struct_hops:
        return None

    has_vis = False
    img_cnt = 0
    text_bytes = 0
    leading_sys_msgs: list[dict[str, Any]] = []
    still_leading_sys = bool(capture_leading_sys_msgs and b0 == 91)
    top_elem_start = -1
    first_elem_span: tuple[int, int] | None = None
    seen_first_elem = False

    pos = start + 1
    while stack:
        m = _STRUCT_TOKEN_RE.search(buf, pos)
        if m is None:
            return None
        hops[0] += 1
        if hops[0] > max_struct_hops:
            return None
        tok_pos = m.start()
        tok = buf[tok_pos]
        if tok == 34:  # '"'
            end_q = _skip_json_string(buf, tok_pos, n)
            if end_q < 0:
                return None
            if inspect_vision_and_text:
                after_ws = _skip_ws(buf, end_q, n)
                is_key = stack[-1] == 123 and after_ws < n and buf[after_ws] == 58  # ':'
                if is_key:
                    raw_k = buf[tok_pos:end_q]
                    last_key_at_depth[-1] = raw_k
                    if raw_k in (b'"image_url"', b'"input_image"'):
                        val_p = _skip_ws(buf, after_ws + 1, n)
                        if val_p < n and buf[val_p] in (123, 34):  # '{' or '"'
                            has_vis = True
                            if not obj_counted_img[-1]:
                                obj_counted_img[-1] = True
                                img_cnt += 1
                else:
                    lk = last_key_at_depth[-1] if stack[-1] == 123 else b""
                    slen = end_q - tok_pos - 2
                    if lk == b'"type"' and slen <= 16:
                        raw_v = buf[tok_pos:end_q]
                        if raw_v in (b'"image"', b'"image_url"', b'"input_image"'):
                            has_vis = True
                            if not obj_counted_img[-1]:
                                obj_counted_img[-1] = True
                                img_cnt += 1
                    elif lk == b'"media_type"' and slen <= 32:
                        if buf[tok_pos : tok_pos + 7] == b'"image/':
                            has_vis = True
                            if not obj_counted_img[-1]:
                                obj_counted_img[-1] = True
                                img_cnt += 1
                    elif slen >= 11 and buf[tok_pos + 1 : tok_pos + 12] == b"data:image/":
                        n_du = 1 if slen >= 4096 else max(1, buf[tok_pos + 1 : end_q - 1].count(b"data:image/"))
                        has_vis = True
                        if not obj_counted_img[-1]:
                            obj_counted_img[-1] = True
                            img_cnt += n_du
                        elif n_du > 1:
                            img_cnt += n_du - 1
                    elif lk in (b'"url"', b'"data"', b'"image_url"', b'"input_image"') and slen >= 512:
                        # Skip large base64/data blobs from text token estimation.
                        pass
                    elif slen >= 11 and b"data:image/" in buf[tok_pos + 1 : end_q - 1]:
                        n_du = max(1, buf[tok_pos + 1 : end_q - 1].count(b"data:image/"))
                        has_vis = True
                        if not obj_counted_img[-1]:
                            obj_counted_img[-1] = True
                            img_cnt += n_du
                        elif n_du > 1:
                            img_cnt += n_du - 1
                        text_bytes += slen
                    else:
                        text_bytes += slen
                    if stack[-1] == 123:
                        last_key_at_depth[-1] = b""
            pos = end_q
        elif tok == 123:  # '{'
            if (still_leading_sys or (capture_leading_sys_msgs and b0 == 91 and not seen_first_elem)) and len(stack) == 1:
                top_elem_start = tok_pos
            parent_k = last_key_at_depth[-1] if stack[-1] == 123 else b""
            stack.append(123)
            obj_counted_img.append(obj_counted_img[-1])
            last_key_at_depth.append(b"")
            frame_key.append(parent_k)
            pos = tok_pos + 1
        elif tok == 91:  # '['
            if still_leading_sys and len(stack) == 1:
                still_leading_sys = False
            if capture_leading_sys_msgs and b0 == 91 and not seen_first_elem and len(stack) == 1:
                top_elem_start = tok_pos
            stack.append(91)
            obj_counted_img.append(obj_counted_img[-1])
            last_key_at_depth.append(b"")
            frame_key.append(b"")
            pos = tok_pos + 1
        elif tok == 125:  # '}'
            if stack[-1] != 123:
                return None
            stack.pop()
            child_counted = obj_counted_img.pop()
            last_key_at_depth.pop()
            popped_k = frame_key.pop()
            # Propagate image count from nested `source`/`image_url`/`input_image` child object up to
            # its parent content block so reverse-key payloads (`{"source": {...}, "type": "image"}`) count once.
            if child_counted and stack and stack[-1] == 123 and popped_k in (
                b'"source"',
                b'"image_url"',
                b'"input_image"',
            ):
                obj_counted_img[-1] = True
            pos = tok_pos + 1
            if capture_leading_sys_msgs and b0 == 91 and len(stack) == 1 and top_elem_start >= 0:
                if not seen_first_elem:
                    first_elem_span = (top_elem_start, pos)
                    seen_first_elem = True
                if still_leading_sys:
                    span_len = pos - top_elem_start
                    if span_len <= _MAX_LEADING_SYS_MSG_BYTES:
                        elem_raw = buf[top_elem_start:pos]
                        if b'"system"' in elem_raw or b'"developer"' in elem_raw:
                            try:
                                parsed_msg = json.loads(elem_raw.decode("utf-8"))
                            except Exception:
                                return None
                            if isinstance(parsed_msg, dict) and str(parsed_msg.get("role") or "").lower() in (
                                "system",
                                "developer",
                            ):
                                leading_sys_msgs.append(parsed_msg)
                            else:
                                still_leading_sys = False
                        else:
                            still_leading_sys = False
                    else:
                        still_leading_sys = False
                top_elem_start = -1
        elif tok == 93:  # ']'
            if stack[-1] != 91:
                return None
            stack.pop()
            obj_counted_img.pop()
            last_key_at_depth.pop()
            frame_key.pop()
            pos = tok_pos + 1
            if capture_leading_sys_msgs and b0 == 91 and len(stack) == 1 and not seen_first_elem and top_elem_start >= 0:
                first_elem_span = (top_elem_start, pos)
                seen_first_elem = True
                top_elem_start = -1
    return (pos, has_vis, img_cnt, text_bytes, leading_sys_msgs, first_elem_span)


def extract_routing_fields_zero_parse(
    raw_body: bytes,
    *,
    max_struct_hops: int = 8192,
    bytes_per_token: float = 3.6,
    tokens_per_image: int = 512,
) -> dict[str, Any] | None:
    """C-speed depth-1 byte-scanner extracting routing & prefix fields without `json.loads()` on multi-MB bodies.

    Returns a dict with:
      - ``model`` (str | None), ``stream`` (bool | None), ``has_vision`` (bool),
        ``image_count`` (int), ``estimated_tokens`` (int),
      - ``routing_body``: minimal dict compatible with `extract_sticky_routing_key()` & `CHBLRouter`.

    Fails closed (returns ``None``) on malformed JSON, non-object top-level JSON, trailing junk,
    oversized prefix slices, or structural hop exhaustion so callers fall back to `json.loads()`.
    Never mutates ``raw_body``.
    """
    if not raw_body:
        return None
    buf = raw_body
    n = len(buf)
    pos = 3 if buf.startswith(b"\xef\xbb\xbf") else 0
    pos = _skip_ws(buf, pos, n)
    if pos >= n or buf[pos] != 123:  # must start with '{'
        return None

    pos += 1
    hops = [1]
    pos = _skip_ws(buf, pos, n)
    if pos >= n:
        return None

    routing_body: dict[str, Any] = {}
    model_val: str | None = None
    stream_val: bool | None = None
    explicit_est_tok: int | None = None
    has_vision = False
    image_count = 0
    text_bytes = 0

    if buf[pos] == 125:  # empty object '{}'
        pos = _skip_ws(buf, pos + 1, n)
        if pos != n:
            return None
        return {
            "model": None,
            "stream": None,
            "has_vision": False,
            "image_count": 0,
            "estimated_tokens": 0,
            "routing_body": routing_body,
        }

    while True:
        if pos >= n or buf[pos] != 34:  # expect '"' key
            return None
        hops[0] += 1
        if hops[0] > max_struct_hops:
            return None
        k_end = _skip_json_string(buf, pos, n)
        if k_end < 0:
            return None
        key_raw = buf[pos:k_end]
        if b"\\" in key_raw:
            try:
                key = json.loads(key_raw.decode("utf-8"))
            except Exception:
                return None
        else:
            try:
                key = key_raw[1:-1].decode("utf-8")
            except UnicodeDecodeError:
                return None

        pos = _skip_ws(buf, k_end, n)
        if pos >= n or buf[pos] != 58:  # ':'
            return None
        pos = _skip_ws(buf, pos + 1, n)
        if pos >= n:
            return None

        v_start = pos
        if key in ("model", "prompt_cache_key", "session_id", "conversation_id"):
            if buf[v_start] == 34:
                hops[0] += 1
                if hops[0] > max_struct_hops:
                    return None
                v_end = _skip_json_string(buf, v_start, n)
                if v_end < 0 or (v_end - v_start) > _MAX_SCALAR_PARSE_BYTES:
                    return None
                try:
                    val = json.loads(buf[v_start:v_end].decode("utf-8"))
                except Exception:
                    return None
                routing_body[key] = val
                if key == "model" and isinstance(val, str):
                    model_val = val
                pos = v_end
            else:
                res = _scan_nested_value(buf, v_start, n, hops=hops, max_struct_hops=max_struct_hops)
                if res is None:
                    return None
                pos = res[0]
        elif key == "stream":
            res = _scan_nested_value(buf, v_start, n, hops=hops, max_struct_hops=max_struct_hops)
            if res is None:
                return None
            v_end = res[0]
            raw_sv = buf[v_start:v_end]
            if raw_sv == b"true":
                stream_val = True
                routing_body["stream"] = True
            elif raw_sv == b"false":
                stream_val = False
                routing_body["stream"] = False
            pos = v_end
        elif key == "estimated_prompt_tokens":
            res = _scan_nested_value(buf, v_start, n, hops=hops, max_struct_hops=max_struct_hops)
            if res is None:
                return None
            v_end = res[0]
            if (v_end - v_start) <= 32:
                try:
                    iv = json.loads(buf[v_start:v_end].decode("utf-8"))
                    if isinstance(iv, int) and not isinstance(iv, bool) and iv >= 0:
                        explicit_est_tok = iv
                        routing_body["estimated_prompt_tokens"] = iv
                except Exception:
                    return None
            pos = v_end
        elif key in ("conversation", "metadata"):
            res = _scan_nested_value(buf, v_start, n, hops=hops, max_struct_hops=max_struct_hops)
            if res is None:
                return None
            v_end = res[0]
            if (v_end - v_start) <= _MAX_SCALAR_PARSE_BYTES:
                try:
                    routing_body[key] = json.loads(buf[v_start:v_end].decode("utf-8"))
                except Exception:
                    return None
            pos = v_end
        elif key in ("system", "instructions", "tools"):
            res = _scan_nested_value(
                buf, v_start, n, hops=hops, max_struct_hops=max_struct_hops, inspect_vision_and_text=True
            )
            if res is None:
                return None
            v_end, hv, ic, tb, _, _ = res
            if (v_end - v_start) > _MAX_SLICE_PARSE_BYTES:
                return None
            try:
                routing_body[key] = json.loads(buf[v_start:v_end].decode("utf-8"))
            except Exception:
                return None
            if key != "tools":
                if hv:
                    has_vision = True
                image_count += ic
            text_bytes += tb
            pos = v_end
        elif key in ("messages", "input", "prompt"):
            res = _scan_nested_value(
                buf,
                v_start,
                n,
                hops=hops,
                max_struct_hops=max_struct_hops,
                inspect_vision_and_text=True,
                capture_leading_sys_msgs=(key == "messages"),
            )
            if res is None:
                return None
            v_end, hv, ic, tb, sys_msgs, first_elem_span = res
            if hv:
                has_vision = True
            image_count += ic
            text_bytes += tb
            if key == "messages":
                if sys_msgs:
                    routing_body["messages"] = sys_msgs
                elif first_elem_span is not None:
                    f_s, f_e = first_elem_span
                    if (not hv) and (f_e - f_s) <= 32768:
                        try:
                            routing_body["messages"] = [json.loads(buf[f_s:f_e].decode("utf-8"))]
                        except Exception:
                            return None
                    else:
                        routing_body["messages"] = [
                            {"_strata_zero_parse_fp": _bounded_content_fingerprint(buf, f_s, f_e)}
                        ]
            else:
                if (not hv) and (v_end - v_start) <= 32768:
                    try:
                        routing_body[key] = json.loads(buf[v_start:v_end].decode("utf-8"))
                    except Exception:
                        return None
                else:
                    routing_body[key] = {"_strata_zero_parse_fp": _bounded_content_fingerprint(buf, v_start, v_end)}
            pos = v_end
        else:
            res = _scan_nested_value(buf, v_start, n, hops=hops, max_struct_hops=max_struct_hops)
            if res is None:
                return None
            pos = res[0]

        pos = _skip_ws(buf, pos, n)
        if pos >= n:
            return None
        sep = buf[pos]
        if sep == 44:  # ','
            pos = _skip_ws(buf, pos + 1, n)
            if pos >= n or buf[pos] == 125:  # reject trailing comma
                return None
            continue
        if sep == 125:  # '}'
            pos = _skip_ws(buf, pos + 1, n)
            if pos != n:  # reject trailing junk
                return None
            break
        return None

    if explicit_est_tok is not None:
        est_tok = explicit_est_tok
    else:
        bpt = max(1.0, float(bytes_per_token))
        tok_from_bytes = int(math.ceil(text_bytes / bpt)) if text_bytes > 0 else 0
        est_tok = tok_from_bytes + (image_count * max(0, int(tokens_per_image)))

    if has_vision:
        routing_body["_strata_has_vision"] = True
    return {
        "model": model_val,
        "stream": stream_val,
        "has_vision": has_vision,
        "image_count": image_count,
        "estimated_tokens": est_tok,
        "routing_body": routing_body,
    }


def _decode_asgi_headers(raw_headers: Sequence[tuple[bytes, bytes]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in raw_headers:
        ks = k.decode("latin-1").lower()
        vs = v.decode("latin-1").strip()
        if ks not in out:
            out[ks] = vs
    return out


async def _read_asgi_body(receive: Callable[[], Awaitable[dict[str, Any]]], *, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        msg = await receive()
        mtype = msg.get("type")
        if mtype == "http.request":
            part = msg.get("body") or b""
            total += len(part)
            if total > max_bytes:
                raise ValueError(f"request body exceeds CHBL middleware buffer cap ({max_bytes} bytes)")
            chunks.append(part)
            if not msg.get("more_body", False):
                break
        elif mtype == "http.disconnect":
            break
    return b"".join(chunks)


class _PostStreamTransportError(RuntimeError):
    """Wraps a transport/upstream error raised after response headers were already sent."""

    def __init__(self, orig: BaseException) -> None:
        super().__init__(str(orig))
        self.orig = orig


def _replay_receive(
    body: bytes,
    orig_receive: Callable[[], Awaitable[dict[str, Any]]] | None = None,
) -> Callable[[], Awaitable[dict[str, Any]]]:
    sent = False

    async def _recv() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        if orig_receive is not None:
            return await orig_receive()
        return {"type": "http.disconnect"}

    return _recv


async def _send_json_response(
    send: Callable[[dict[str, Any]], Awaitable[None]],
    status: int,
    payload: Mapping[str, Any],
    *,
    extra_headers: Mapping[str, str] | None = None,
) -> None:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    hdrs: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(raw)).encode("ascii")),
    ]
    if extra_headers:
        for k, v in extra_headers.items():
            hdrs.append((k.lower().encode("latin-1"), str(v).encode("latin-1")))
    await send({"type": "http.response.start", "status": int(status), "headers": hdrs})
    await send({"type": "http.response.body", "body": raw, "more_body": False})


_INTERNAL_ROUTING_HEADERS = frozenset(
    (
        b"x-strata-target-url",
        b"x-strata-routed-node",
        b"x-strata-route-reason",
        b"x-strata-sticky-source",
        b"x-strata-pin-version",
        b"x-strata-topology-epoch",
        b"x-strata-failover-from",
    )
)


def _header_key_lower_bytes(k: Any) -> bytes:
    if isinstance(k, bytes):
        return k.strip().lower()
    if isinstance(k, (bytearray, memoryview)):
        return bytes(k).strip().lower()
    return str(k).encode("latin-1").strip().lower()


def _strip_internal_headers(
    raw_headers: Sequence[tuple[Any, Any]],
    extra_keys: frozenset[bytes] | set[bytes] = frozenset(),
) -> list[tuple[Any, Any]]:
    strip_keys = _INTERNAL_ROUTING_HEADERS | extra_keys if extra_keys else _INTERNAL_ROUTING_HEADERS
    return [(k, v) for k, v in raw_headers if _header_key_lower_bytes(k) not in strip_keys]


def _normalize_api_keys(api_key: str | Sequence[str] | None) -> tuple[str, ...]:
    if api_key is None:
        return ()
    if isinstance(api_key, str):
        return tuple(k.strip() for k in api_key.split(",") if k.strip())
    out: list[str] = []
    for item in api_key:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
    return tuple(out)


def _const_time_str_eq(a: str, b: str) -> bool:
    return hmac.compare_digest(
        a.encode("utf-8", errors="surrogatepass"),
        b.encode("utf-8", errors="surrogatepass"),
    )


def _canonicalize_asgi_path(raw_path: str) -> str:
    if not raw_path:
        return ""
    unquoted = urllib.parse.unquote(str(raw_path))
    collapsed = re.sub(r"/{2,}", "/", unquoted)
    normed = posixpath.normpath(collapsed)
    if normed.startswith("//"):
        normed = "/" + normed.lstrip("/")
    elif not normed.startswith("/"):
        normed = "/" + normed
    return "" if normed == "/" else normed.rstrip("/")


def _extract_request_api_key(headers: Mapping[str, str]) -> str:
    auth = headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return (headers.get("x-api-key") or "").strip()


class CHBLASGIMiddleware:
    """ASGI 3.0 middleware adding CHBL 24:12 sticky routing, `/v1/cache/warm`, and zero-502 CAS failover.

    Two operating modes:
    1. **Standalone / Sidecar Forwarding (`forward_fn` provided):**
       Directly dispatches inference requests to the selected ``RouterBackend``
       via ``await forward_fn(backend, decision, scope, body_bytes, send)`` with
       automatic pre-stream ``CAS Re-pin`` failover on transport errors or 502/503/504.
    2. **Pass-Through Gateway Middleware (`forward_fn=None`):**
       Wraps an existing ASGI app (e.g. FastAPI), injecting the CHBL routing
       decision into ``scope["state"]["chbl_decision"]`` and request/response
       headers, while retrying pre-stream 502/503/504 responses transparently!
    """

    def __init__(
        self,
        app: Callable[..., Awaitable[None]] | None,
        router: CHBLRouter,
        *,
        forward_fn: Callable[
            [RouterBackend, RouteDecision, dict[str, Any], bytes, Callable[[dict[str, Any]], Awaitable[None]]],
            Awaitable[None],
        ]
        | None = None,
        warm_fn: Callable[[RouterBackend, Mapping[str, Any]], dict[str, Any]] | None = None,
        routed_paths: frozenset[str] = DEFAULT_ROUTED_PATHS,
        warm_paths: frozenset[str] = DEFAULT_WARM_PATHS,
        status_paths: frozenset[str] = DEFAULT_STATUS_PATHS,
        max_body_bytes: int | None = None,
        api_key: str | Sequence[str] | None = None,
        auth_fn: Callable[[dict[str, Any], Mapping[str, str]], bool | Awaitable[bool]] | None = None,
        allow_unauthenticated_control: bool = False,
    ) -> None:
        self.app = app
        self.router = router
        self.forward_fn = forward_fn
        self.warm_fn = warm_fn
        self.routed_paths = frozenset(_canonicalize_asgi_path(p) for p in routed_paths)
        self.warm_paths = frozenset(_canonicalize_asgi_path(p) for p in warm_paths)
        self.status_paths = frozenset(_canonicalize_asgi_path(p) for p in status_paths)
        self._explicit_max_body_bytes = max(65536, int(max_body_bytes)) if max_body_bytes is not None else None
        self._explicit_api_keys = _normalize_api_keys(api_key)
        self.auth_fn = auth_fn
        self.allow_unauthenticated_control = bool(allow_unauthenticated_control)
        if asgi_zero_parse_route_enabled():
            try:
                from serve.agx import _emit_flag_banner_once
                _emit_flag_banner_once("STRATA_ASGI_ZERO_PARSE_ROUTE")
            except Exception:
                pass

    def _effective_api_keys(self) -> tuple[str, ...]:
        if self._explicit_api_keys:
            return self._explicit_api_keys
        env_raw = (os.environ.get("STRATA_ROUTER_API_KEY") or os.environ.get("STRATA_API_KEY") or "").strip()
        return _normalize_api_keys(env_raw) if env_raw else ()

    async def _authorize_control(
        self,
        scope: dict[str, Any],
        headers: Mapping[str, str],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> bool:
        if self.auth_fn is not None:
            res = self.auth_fn(scope, headers)
            if inspect.isawaitable(res):
                res = await res
            if bool(res):
                return True
            await _send_json_response(
                send,
                401,
                {"error": {"type": "authentication_error", "message": "missing or wrong API key"}},
            )
            return False

        keys = self._effective_api_keys()
        if keys:
            given = _extract_request_api_key(headers)
            if given and any(_const_time_str_eq(given, k) for k in keys):
                return True
            await _send_json_response(
                send,
                401,
                {"error": {"type": "authentication_error", "message": "missing or wrong API key"}},
            )
            return False

        if self.allow_unauthenticated_control:
            return True

        await _send_json_response(
            send,
            401,
            {
                "error": {
                    "type": "authentication_error",
                    "message": "control endpoint requires authentication (configure api_key, STRATA_ROUTER_API_KEY, or auth_fn)",
                }
            },
        )
        return False

    @property
    def max_body_bytes(self) -> int:
        return asgi_max_body_bytes(self._explicit_max_body_bytes)

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        if scope.get("type") != "http":
            if self.app is not None:
                await self.app(scope, receive, send)
            return

        path = _canonicalize_asgi_path(scope.get("path") or "")
        method = str(scope.get("method") or "GET").upper()

        if method == "GET" and path in self.status_paths:
            headers = _decode_asgi_headers(scope.get("headers") or ())
            if not await self._authorize_control(scope, headers, send):
                return
            await _send_json_response(send, 200, self.router.stats_snapshot())
            return

        if method == "POST" and path in self.warm_paths:
            headers = _decode_asgi_headers(scope.get("headers") or ())
            if not await self._authorize_control(scope, headers, send):
                return
            await self._handle_warm(scope, receive, send)
            return

        if method == "POST" and path in self.routed_paths:
            await self._handle_routed_inference(scope, receive, send)
            return

        if self.app is not None:
            raw_headers = scope.get("headers") or ()
            clean_headers = _strip_internal_headers(raw_headers)
            if len(clean_headers) != len(raw_headers):
                scope = {**scope, "headers": clean_headers}
            await self.app(scope, receive, send)
            return
        await _send_json_response(send, 404, {"error": {"type": "not_found_error", "message": "not found"}})

    async def _handle_warm(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        raw_headers = scope.get("headers") or ()
        headers = _decode_asgi_headers(raw_headers)
        try:
            raw_body = await _read_asgi_body(receive, max_bytes=self.max_body_bytes)
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            if not isinstance(payload, dict):
                raise ValueError("warm payload must be a JSON object")
        except Exception as exc:
            await _send_json_response(
                send,
                400,
                {"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
            return

        try:
            receipt = await self.router.warm_fleet_async(payload, headers=headers, warm_fn=self.warm_fn)
        except NoHealthyBackendError as exc:
            await _send_json_response(
                send,
                503,
                {"error": {"type": "server_error", "message": str(exc)}},
            )
            return

        code = 200 if receipt.warmed_nodes else 503
        await _send_json_response(send, code, receipt.to_dict())

    async def _handle_routed_inference(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        raw_headers = list(scope.get("headers") or ())
        headers = _decode_asgi_headers(raw_headers)
        try:
            raw_body = await _read_asgi_body(receive, max_bytes=self.max_body_bytes)
        except ValueError as exc:
            await _send_json_response(
                send,
                413,
                {"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
            return

        body_json: dict[str, Any] | None = None
        zp_est_tok: int | None = None
        zp_has_vision: bool | None = None
        if raw_body:
            if asgi_zero_parse_route_enabled() and len(raw_body) >= asgi_zero_parse_min_bytes():
                zp = extract_routing_fields_zero_parse(raw_body)
                if zp is not None:
                    body_json = zp["routing_body"]
                    zp_est_tok = int(zp["estimated_tokens"])
                    zp_has_vision = bool(zp["has_vision"])
            if body_json is None:
                try:
                    parsed = json.loads(raw_body.decode("utf-8"))
                    if isinstance(parsed, dict):
                        body_json = parsed
                except Exception:
                    body_json = None

        any_response_started = False

        async def _dispatch_once(backend: RouterBackend, decision: RouteDecision) -> None:
            nonlocal any_response_started
            response_started = False
            buffered_error_status: int | None = None

            async def _guarded_send(message: dict[str, Any]) -> None:
                nonlocal any_response_started, response_started, buffered_error_status
                if message.get("type") == "http.response.start":
                    status_code = int(message.get("status", 200))
                    if not response_started and status_code in FAILOVER_HTTP_STATUSES:
                        buffered_error_status = status_code
                        return
                    response_started = True
                    any_response_started = True
                    hdrs = list(message.get("headers") or ())
                    for hk, hv in decision.response_headers().items():
                        hdrs.append((hk.lower().encode("latin-1"), hv.encode("latin-1")))
                    await send({**message, "headers": hdrs})
                    return
                if buffered_error_status is not None:
                    return
                await send(message)

            try:
                dec_hdrs = decision.response_headers()
                extra_strip = {hk.lower().encode("latin-1") for hk in dec_hdrs}
                clean_raw_headers = _strip_internal_headers(raw_headers, extra_strip)
                if self.forward_fn is not None:
                    fwd_scope = {**scope, "headers": clean_raw_headers}
                    await self.forward_fn(backend, decision, fwd_scope, raw_body, _guarded_send)
                elif self.app is not None:
                    attempt_headers = list(clean_raw_headers)
                    for hk, hv in dec_hdrs.items():
                        attempt_headers.append((hk.lower().encode("latin-1"), hv.encode("latin-1")))
                    attempt_headers.append((b"x-strata-target-url", backend.url.encode("latin-1")))
                    attempt_state = dict(scope.get("state") or {})
                    attempt_state["chbl_decision"] = decision
                    attempt_state["chbl_backend"] = backend
                    attempt_scope = {**scope, "headers": attempt_headers, "state": attempt_state}
                    await self.app(attempt_scope, _replay_receive(raw_body, receive), _guarded_send)
                else:
                    raise RuntimeError("CHBLASGIMiddleware requires either `app` or `forward_fn`")
            except (ConnectionError, TimeoutError, OSError, RetryableUpstreamError) as exc:
                if response_started:
                    raise _PostStreamTransportError(exc) from exc
                raise

            if buffered_error_status is not None:
                raise RetryableUpstreamError(
                    f"backend {backend.node_id} returned HTTP {buffered_error_status}",
                    status_code=buffered_error_status,
                    node_id=backend.node_id,
                )

        try:
            await self.router.execute_with_failover_async(
                headers,
                body_json,
                _dispatch_once,
                estimated_tokens=zp_est_tok,
                has_vision=zp_has_vision,
            )
        except _PostStreamTransportError as exc:
            raise exc.orig
        except NoHealthyBackendError as exc:
            if any_response_started:
                raise
            await _send_json_response(
                send,
                503,
                {"error": {"type": "server_error", "message": str(exc)}},
            )
        except RetryableUpstreamError as exc:
            if any_response_started:
                raise
            await _send_json_response(
                send,
                exc.status_code or 503,
                {"error": {"type": "server_error", "message": str(exc)}},
            )


class GPUStackRouteAdapter:
    """Drop-in multi-target route adapter unifying local `model_id` and external `provider_id` targets.

    Replaces stateless ``random.choices(route_targets, weights=...)`` and fixes mixed
    routes where local-model target resolution previously excluded external-provider
    targets from the same route.
    """

    def __init__(
        self,
        *,
        bounded_load_factor: float = 1.25,
        warm_wait_s: float = 3.0,
        cold_prefill_token_threshold: int = 65536,
        shared_prefix_zero_wait: bool | None = None,
        warm_wait_min_tokens: int | None = None,
        cold_proportional_fill: bool | None = None,
        cold_proportional_max_tokens: int | None = None,
        vision_fast_tier: bool | None = None,
        vision_reserve_slots: int | None = None,
        ect_enabled: bool | None = None,
        ect_alpha: float | None = None,
        ect_migration_penalty_ms: float | None = None,
        ect_hol_weight: float | None = None,
        ect_hol_cap_ms: float | None = None,
        fast_queue_fraction: float | None = None,
        default_out_tokens: int | None = None,
        pin_ttl_s: float | None = None,
        first_user_turn_sticky: bool | None = None,
        active_pin_window_s: float | None = None,
    ) -> None:
        self._bounded_load_factor = float(bounded_load_factor)
        self._warm_wait_s = float(warm_wait_s)
        self._cold_prefill_token_threshold = int(cold_prefill_token_threshold)
        self._shared_prefix_zero_wait = shared_prefix_zero_wait
        self._warm_wait_min_tokens = warm_wait_min_tokens
        self._cold_proportional_fill = cold_proportional_fill
        self._cold_proportional_max_tokens = cold_proportional_max_tokens
        self._vision_fast_tier = vision_fast_tier
        self._vision_reserve_slots = vision_reserve_slots
        self._ect_enabled = ect_enabled
        self._ect_alpha = ect_alpha
        self._ect_migration_penalty_ms = ect_migration_penalty_ms
        self._ect_hol_weight = ect_hol_weight
        self._ect_hol_cap_ms = ect_hol_cap_ms
        self._fast_queue_fraction = fast_queue_fraction
        self._default_out_tokens = default_out_tokens
        self._pin_ttl_s = pin_ttl_s
        self._first_user_turn_sticky = first_user_turn_sticky
        self._active_pin_window_s = active_pin_window_s
        self._lock = threading.Lock()
        self._routers: dict[str, CHBLRouter] = {}
        self._fingerprints: dict[str, tuple[tuple[str, int, float, str, bool], ...]] = {}
        self._aliases: dict[str, str] = {}

    @staticmethod
    def canonical_route_key(
        route_name: str,
        *,
        canonical_name: str | None = None,
        route_id: int | str | None = None,
    ) -> str:
        """Resolve one canonical router key so route aliases share a single CHBLRouter instance."""
        if isinstance(canonical_name, str) and canonical_name.strip():
            return canonical_name.strip()
        if route_id is not None and str(route_id).strip():
            return f"route-{route_id}"
        return (route_name or "").strip()

    def register_alias(self, alias: str, canonical_key: str) -> None:
        a = (alias or "").strip()
        c = (canonical_key or "").strip()
        if a and c and a != c:
            with self._lock:
                self._aliases[a] = c

    def resolve_route_key(self, name: str) -> str:
        k = (name or "").strip()
        with self._lock:
            return self._aliases.get(k, k)

    def get_router(self, route_name: str) -> CHBLRouter | None:
        """Public thread-safe accessor returning the live canonical ``CHBLRouter`` for ``route_name`` or alias."""
        raw = (route_name or "").strip()
        with self._lock:
            key = self._aliases.get(raw, raw)
            return self._routers.get(key)

    def list_routers(self) -> dict[str, CHBLRouter]:
        """Public thread-safe accessor returning a snapshot mapping of canonical route keys to routers."""
        with self._lock:
            return dict(self._routers)

    def list_aliases(self) -> dict[str, str]:
        """Public thread-safe accessor returning a snapshot mapping of registered route aliases."""
        with self._lock:
            return dict(self._aliases)

    @staticmethod
    def probe_router_target(router: CHBLRouter, node_id: str, ok: bool) -> Any:
        """Safe wrapper calling `CHBLRouter.probe_node` with exact keyword-only `(backend) -> bool` signature."""
        healthy = bool(ok)
        return router.probe_node(node_id, probe_fn=lambda _backend, _ok=healthy: _ok)

    def all_status_snapshots(self) -> dict[str, Any]:
        """Return canonical route snapshots plus alias mappings without duplicating router state."""
        with self._lock:
            routers = dict(self._routers)
            aliases = dict(self._aliases)
        return {
            "object": "strata.chbl.router.status",
            "routes": {name: r.stats_snapshot() for name, r in routers.items()},
            "aliases": aliases,
        }

    @staticmethod
    def build_backends_from_targets(
        targets: Sequence[Mapping[str, Any]],
        *,
        default_total_slots: int = 36,
    ) -> list[RouterBackend]:
        """Convert unified route target records (local model + external provider) into ``RouterBackend``s."""
        active = [t for t in targets if str(t.get("state", "ACTIVE")).upper() == "ACTIVE"]
        if not active:
            return []
        total_w = sum(max(1, int(t.get("weight") or 1)) for t in active)
        backends: list[RouterBackend] = []
        for idx, t in enumerate(active):
            tid = str(t.get("id") or f"target-{idx}")
            weight = max(1, int(t.get("weight") or 1))
            explicit_slots = t.get("slots")
            if isinstance(explicit_slots, int) and explicit_slots > 0:
                slots = explicit_slots
            else:
                slots = max(1, int(round(default_total_slots * (weight / float(total_w)))))
            is_local = t.get("model_id") is not None and t.get("provider_id") is None
            target_kind = "local_model" if is_local else "external_provider"
            default_pf = 4.0 if is_local else 1.0
            pf = float(t.get("prefill_speed_factor") or default_pf)
            url = str(t.get("url") or f"http://127.0.0.1:{8096 + idx}")
            backends.append(
                RouterBackend(
                    node_id=str(t.get("node_id") or f"target-{tid}"),
                    url=url,
                    slots=slots,
                    weight=slots,
                    prefill_speed_factor=pf,
                    queue_cap=t.get("queue_cap"),
                    pf_tok_s=t.get("pf_tok_s"),
                    dec_tok_s_agg=t.get("dec_tok_s_agg"),
                    dec_tok_s_c1=t.get("dec_tok_s_c1"),
                    vit_ms_per_img=t.get("vit_ms_per_img"),
                    vram_resident_tokens=int(t.get("vram_resident_tokens") or 0),
                    profile_matched_by=str(t.get("profile_matched_by") or "none"),
                    supports_vision=bool(t.get("supports_vision", True)),
                    target_kind=target_kind,
                    target_meta={
                        "target_id": t.get("id"),
                        "model_id": t.get("model_id"),
                        "provider_id": t.get("provider_id"),
                        "overridden_model_name": t.get("overridden_model_name"),
                        "weight": weight,
                    },
                )
            )
        return backends

    def get_or_sync_router(
        self,
        route_name: str,
        targets: Sequence[Mapping[str, Any]],
        *,
        default_total_slots: int = 36,
        canonical_name: str | None = None,
        route_id: int | str | None = None,
    ) -> CHBLRouter:
        """Return a stable ``CHBLRouter`` keyed by canonical route identity (deduplicating aliases)."""
        backends = self.build_backends_from_targets(targets, default_total_slots=default_total_slots)
        if not backends:
            raise NoHealthyBackendError(f"route {route_name!r} has no active targets")
        fp = tuple((b.node_id, b.slots, b.prefill_speed_factor, b.url, bool(b.supports_vision)) for b in backends)
        key = self.canonical_route_key(route_name, canonical_name=canonical_name, route_id=route_id)
        raw_alias = (route_name or "").strip()
        with self._lock:
            if raw_alias and raw_alias != key:
                self._aliases[raw_alias] = key
            if self._fingerprints.get(key) != fp or key not in self._routers:
                self._routers[key] = CHBLRouter(
                    backends,
                    bounded_load_factor=self._bounded_load_factor,
                    warm_wait_s=self._warm_wait_s,
                    cold_prefill_token_threshold=self._cold_prefill_token_threshold,
                    shared_prefix_zero_wait=self._shared_prefix_zero_wait,
                    warm_wait_min_tokens=self._warm_wait_min_tokens,
                    cold_proportional_fill=self._cold_proportional_fill,
                    cold_proportional_max_tokens=self._cold_proportional_max_tokens,
                    vision_fast_tier=self._vision_fast_tier,
                    vision_reserve_slots=self._vision_reserve_slots,
                    ect_enabled=self._ect_enabled,
                    ect_alpha=self._ect_alpha,
                    ect_migration_penalty_ms=self._ect_migration_penalty_ms,
                    ect_hol_weight=self._ect_hol_weight,
                    ect_hol_cap_ms=self._ect_hol_cap_ms,
                    fast_queue_fraction=self._fast_queue_fraction,
                    default_out_tokens=self._default_out_tokens,
                    pin_ttl_s=self._pin_ttl_s,
                    first_user_turn_sticky=self._first_user_turn_sticky,
                    active_pin_window_s=self._active_pin_window_s,
                )
                self._fingerprints[key] = fp
            return self._routers[key]

    def select_target_decision(
        self,
        route_name: str,
        targets: Sequence[Mapping[str, Any]],
        headers: Any,
        body: Mapping[str, Any] | None,
        *,
        default_total_slots: int = 36,
        canonical_name: str | None = None,
        route_id: int | str | None = None,
    ):
        """Acquire a CHBL sticky lease for a unified mixed route (caller must release lease)."""
        router = self.get_or_sync_router(
            route_name,
            targets,
            default_total_slots=default_total_slots,
            canonical_name=canonical_name,
            route_id=route_id,
        )
        return router.acquire(headers, body)


__all__ = [
    "CHBLASGIMiddleware",
    "DEFAULT_ASGI_MAX_BODY_MIB_LEGACY",
    "DEFAULT_ASGI_MAX_BODY_MIB_ZERO_PARSE",
    "DEFAULT_ASGI_ZERO_PARSE_MIN_BYTES",
    "DEFAULT_ROUTED_PATHS",
    "DEFAULT_STATUS_PATHS",
    "DEFAULT_WARM_PATHS",
    "GPUStackRouteAdapter",
    "asgi_max_body_bytes",
    "asgi_zero_parse_min_bytes",
    "asgi_zero_parse_route_enabled",
    "estimate_prompt_tokens",
    "extract_routing_fields_zero_parse",
    "extract_sticky_routing_key",
]
