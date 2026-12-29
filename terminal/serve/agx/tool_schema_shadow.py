"""Opt-in Per-Request Tool-Schema Shadow Seeder (`STRATA_TOOL_SHADOW=1`, default 0).

Extracts deterministic tool-call scaffolding from request `tools` (both Hermes/OpenAI JSON and
Qwen4 native XML dialects via `toolformat.tool_format`), encodes it with dialect-aware special
tokens (`parse_special=True` — NEVER `parse_special=False`!), caches per-schema IDs in a bounded
LRU (`<= 256` entries, zero `json.dumps(..., sort_keys=True)` / `sha256` GIL stalls), and forwards
sideband `tool_ids=` on `BADMIT`/`BGEN`/`GEN` headers with ZERO `server.py` hunks and ZERO logit
mutation (`KL == 0.0` lossless).
"""
from __future__ import annotations

from collections import OrderedDict
import os
import threading
from typing import Any
import zlib

from serve import toolformat

MAX_TOOL_SHADOW_TOKENS = 1024
MAX_CACHE_ENTRIES = 256
SEGMENT_BREAK = -1  # Mapped to kShadowSentinel in C++ SuffixDrafter::set_tool_schema_tokens

_SERVER_NS: dict[str, Any] = {}
_TOOL_SHADOW_ON: bool = False
_CACHE_LOCK = threading.Lock()
_SCHEMA_CACHE: OrderedDict[tuple[Any, ...], list[int]] = OrderedDict()


def tool_shadow_enabled() -> bool:
    """True when opt-in `STRATA_TOOL_SHADOW=1` is enabled (default False)."""
    if "STRATA_TOOL_SHADOW" in os.environ:
        return os.environ["STRATA_TOOL_SHADOW"].strip() == "1"
    return _TOOL_SHADOW_ON


def _refresh_env_settings(cfg: dict[str, Any] | None = None) -> None:
    global _TOOL_SHADOW_ON
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        v = cfg["env"].get("STRATA_TOOL_SHADOW")
        if v is not None:
            os.environ.setdefault("STRATA_TOOL_SHADOW", str(v))
    _TOOL_SHADOW_ON = os.environ.get("STRATA_TOOL_SHADOW", "0").strip() == "1"
    if _SERVER_NS:
        _SERVER_NS["TOOL_SHADOW"] = _TOOL_SHADOW_ON


def clear_schema_cache() -> None:
    """Clear the bounded tool-schema token cache (used by tests)."""
    with _CACHE_LOCK:
        _SCHEMA_CACHE.clear()


def schema_cache_size() -> int:
    """Current number of entries in the bounded tool-schema LRU cache (<= 256)."""
    with _CACHE_LOCK:
        return len(_SCHEMA_CACHE)


def _normalize_tool_specs(tools: Any) -> list[tuple[str, list[tuple[str, str]]]]:
    """Extract ordered `(tool_name, [(param_name, json_type), ...])` with `required` params first.

    Handles OpenAI nested (`{"type": "function", "function": {...}}`), flat (`{"name": ...}`),
    and Anthropic (`{"name": ..., "input_schema": {...}}`) schemas, including 0-arg and 1-arg tools.
    """
    if not isinstance(tools, (list, tuple)) or not tools:
        return []
    out: list[tuple[str, list[tuple[str, str]]]] = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        params = fn.get("parameters")
        if not isinstance(params, dict):
            params = fn.get("input_schema")
        props = params.get("properties") if isinstance(params, dict) else None
        req_raw = params.get("required") if isinstance(params, dict) else None
        req_order: list[str] = [r for r in req_raw if isinstance(r, str) and r] if isinstance(req_raw, list) else []
        ordered_params: list[tuple[str, str]] = []
        seen: set[str] = set()
        if isinstance(props, dict):
            def _ptype(k: str) -> str:
                spec = props.get(k)
                if isinstance(spec, dict):
                    t = spec.get("type")
                    if isinstance(t, str) and t:
                        return t
                    if isinstance(t, list):
                        for elem in t:
                            if isinstance(elem, str) and elem != "null":
                                return elem
                return "string"

            for rk in req_order:
                if rk in props and rk not in seen:
                    seen.add(rk)
                    ordered_params.append((rk, _ptype(rk)))
            for pk in props.keys():
                if isinstance(pk, str) and pk and pk not in seen:
                    seen.add(pk)
                    ordered_params.append((pk, _ptype(pk)))
        else:
            for rk in req_order:
                if rk not in seen:
                    seen.add(rk)
                    ordered_params.append((rk, "string"))
        out.append((name, ordered_params))
    return out


def _json_val_open(ptype: str) -> str:
    if ptype == "string":
        return '"'
    if ptype == "array":
        return "["
    if ptype == "object":
        return "{"
    return ""


def _json_val_close(ptype: str) -> str:
    if ptype == "string":
        return '"'
    if ptype == "array":
        return "]"
    if ptype == "object":
        return "}"
    return ""


def build_tool_schema_segments(tools: Any, dialect: str) -> list[str]:
    """Build deterministic scaffold segments for `tools` in `dialect` (`"xml"` or `"json"`)."""
    specs = _normalize_tool_specs(tools)
    if not specs:
        return []
    d = (dialect or "").strip().lower()
    if d not in ("xml", "json"):
        return []

    segments: list[str] = []
    seen_seg: set[str] = set()

    def _add(seg: str) -> None:
        if seg and seg not in seen_seg:
            seen_seg.add(seg)
            segments.append(seg)

    if d == "xml":
        # Qwen4 native XML dialect (`qwen4_dialect.py:13`):
        # <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>
        for name, params in specs:
            if not params:
                _add(f"<tool_call>\n<function={name}>\n</function>\n</tool_call>")
                continue
            p0 = params[0][0]
            _add(f"<tool_call>\n<function={name}>\n<parameter={p0}>\n")
            for idx in range(len(params) - 1):
                p_next = params[idx + 1][0]
                _add(f"\n</parameter>\n<parameter={p_next}>\n")
            _add("\n</parameter>\n</function>\n</tool_call>")
        return segments

    # Hermes / OpenAI JSON dialect:
    # <tool_call>\n{"name": "NAME", "arguments": {"P1": "...", "P2": "..."}}\n</tool_call>
    for name, params in specs:
        if not params:
            _add(f'<tool_call>\n{{"name": "{name}", "arguments": {{}}}}\n</tool_call>')
            _add(f'<tool_call>\n{{"name":"{name}","arguments":{{}}}}\n</tool_call>')
            continue
        p0, t0 = params[0]
        v0 = _json_val_open(t0)
        _add(f'<tool_call>\n{{"name": "{name}", "arguments": {{"{p0}": {v0}')
        _add(f'<tool_call>\n{{"name":"{name}","arguments":{{"{p0}":{v0}')
        for idx in range(len(params) - 1):
            _, t_prev = params[idx]
            p_next, t_next = params[idx + 1]
            c_prev = _json_val_close(t_prev)
            v_next = _json_val_open(t_next)
            _add(f'{c_prev}, "{p_next}": {v_next}')
            _add(f'{c_prev},"{p_next}":{v_next}')
        c_last = _json_val_close(params[-1][1])
        _add(f"{c_last}}}}}\n</tool_call>")
    return segments


def _fast_cache_key(
    tok: Any,
    dialect: str,
    tools: Any,
    raw_tools_bytes: bytes | bytearray | memoryview | str | None = None,
    max_tokens: int = MAX_TOOL_SHADOW_TOKENS,
) -> tuple[Any, ...]:
    """Low-GIL O(1)/lightweight cache key (raw-byte crc32+adler32 when provided, else tiny schema tuple).

    Avoids `json.dumps(..., sort_keys=True)` and `sha256` over large tool descriptions on every SUS24 request.
    """
    tok_id = id(tok)
    if raw_tools_bytes is not None:
        b = raw_tools_bytes.encode("utf-8") if isinstance(raw_tools_bytes, str) else bytes(raw_tools_bytes)
        return ("raw", tok_id, dialect, max_tokens, len(b), zlib.crc32(b) & 0xFFFFFFFF, zlib.adler32(b) & 0xFFFFFFFF)
    specs = _normalize_tool_specs(tools)
    fp = tuple((name, tuple(params)) for name, params in specs)
    return ("spec", tok_id, dialect, max_tokens, fp)


def _encode_segment_dialect_aware(tok: Any, seg: str) -> list[int]:
    """Encode a single scaffold segment with dialect-aware special tokens (`parse_special=True`).

    NEVER passes `parse_special=False`, so `<tool_call>` / `</tool_call>` resolve to their exact
    single special token IDs instead of splitting into BPE byte fragments!
    """
    enc = getattr(tok, "encode", None)
    if not callable(enc):
        return []
    try:
        raw_ids = enc(seg, parse_special=True)
    except TypeError:
        try:
            raw_ids = enc(seg, add_special_tokens=False)
        except TypeError:
            raw_ids = enc(seg)
    if not raw_ids:
        return []
    out: list[int] = []
    for t in raw_ids:
        if isinstance(t, bool) or not isinstance(t, int) or t < 0:
            continue
        out.append(int(t))
    return out


def detect_tool_dialect(template_source: str | None) -> str:
    """Detect `"xml"` or `"json"` from chat template source via `toolformat.tool_format`."""
    if not isinstance(template_source, str) or not template_source:
        return "none"
    return toolformat.tool_format(template_source)


def encode_tool_schema_ids(
    tok: Any,
    tools: Any,
    dialect: str,
    *,
    max_tokens: int = MAX_TOOL_SHADOW_TOKENS,
    raw_tools_bytes: bytes | bytearray | memoryview | str | None = None,
) -> list[int]:
    """Encode tool-schema scaffolding into `<= max_tokens` IDs (with `-1` segment breaks) using LRU<=256."""
    if tok is None or not tools:
        return []
    d = (dialect or "").strip().lower()
    if d not in ("xml", "json"):
        return []
    cap = max(1, min(int(max_tokens), MAX_TOOL_SHADOW_TOKENS))
    key = _fast_cache_key(tok, d, tools, raw_tools_bytes=raw_tools_bytes, max_tokens=cap)

    with _CACHE_LOCK:
        cached = _SCHEMA_CACHE.get(key)
        if cached is not None:
            _SCHEMA_CACHE.move_to_end(key)
            return list(cached)

    segments = build_tool_schema_segments(tools, d)
    if not segments:
        return []

    out: list[int] = []
    for seg in segments:
        ids = _encode_segment_dialect_aware(tok, seg)
        if not ids:
            continue
        need = len(ids) + (1 if out else 0)
        if len(out) + need > cap:
            if not out:
                out.extend(ids[:cap])
            break
        if out:
            out.append(SEGMENT_BREAK)
        out.extend(ids)

    if not out:
        return []

    with _CACHE_LOCK:
        _SCHEMA_CACHE[key] = list(out)
        _SCHEMA_CACHE.move_to_end(key)
        while len(_SCHEMA_CACHE) > MAX_CACHE_ENTRIES:
            _SCHEMA_CACHE.popitem(last=False)
    return out


def format_tool_ids_wire(sampling: dict[str, Any] | None, *, max_tokens: int = MAX_TOOL_SHADOW_TOKENS) -> str:
    """Format ` tool_ids=<t0,t1,...>` sideband wire option when `STRATA_TOOL_SHADOW=1` is active."""
    if not tool_shadow_enabled() or not isinstance(sampling, dict):
        return ""
    raw = sampling.get("strata_tool_shadow")
    if not isinstance(raw, (list, tuple)) or not raw:
        return ""
    cap = max(1, min(int(max_tokens), MAX_TOOL_SHADOW_TOKENS))
    clean: list[str] = []
    for t in raw:
        if len(clean) >= cap:
            break
        if isinstance(t, bool) or not isinstance(t, int) or t < SEGMENT_BREAK:
            return ""
        clean.append(str(t))
    if not clean:
        return ""
    return " tool_ids=" + ",".join(clean)


def install(server_ns: dict[str, Any]) -> None:
    """Install `Service.run` tool-schema shadow hook cleanly (0 `server.py` hunks, 0 logit mutation!)."""
    global _SERVER_NS
    _SERVER_NS = server_ns
    _refresh_env_settings()

    Service = server_ns.get("Service")
    if Service is None or getattr(Service, "_agx_tool_shadow_installed", False):
        return

    orig_run = Service.run

    def _agx_tool_shadow_service_run(self, ids, thinking, tools, max_new, sampling, cancel, *args, **kwargs):
        if tool_shadow_enabled() and isinstance(sampling, dict) and not sampling.get("strata_tool_shadow"):
            tc = sampling.get("tool_choice")
            if tc != "none":
                eff_tools = tools if tools else sampling.get("tools")
                if eff_tools:
                    tmpl_src = getattr(getattr(self, "template", None), "source", "")
                    dialect = detect_tool_dialect(tmpl_src)
                    raw_bytes = sampling.get("_raw_tools_bytes")
                    tool_ids = encode_tool_schema_ids(
                        getattr(self, "tok", None),
                        eff_tools,
                        dialect,
                        raw_tools_bytes=raw_bytes,
                    )
                    if tool_ids:
                        sampling = {**sampling, "strata_tool_shadow": tool_ids}
        return orig_run(self, ids, thinking, tools, max_new, sampling, cancel, *args, **kwargs)

    Service.run = _agx_tool_shadow_service_run
    Service._agx_tool_shadow_installed = True
