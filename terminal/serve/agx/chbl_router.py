# -*- coding: utf-8 -*-
"""Heterogeneous Consistent-Hashed Bounded-Load (CHBL) KV-Sticky Prefix Router.

Designed for heterogeneous multi-node Strata-AGX serving clusters (for example a
24-slot fast-prefill primary node paired with a 12-slot secondary worker node):

1. Sticky Key Precedence:
   ``X-Strata-Session-Id`` / ``x-session-id`` (and standard session headers)
   > ``prompt_cache_key``
   > canonical ``[system + tools]`` prefix SHA-256 hash.
2. Consistent-Hashed Bounded-Load (CHBL) Ring:
   Weighted virtual nodes proportional to slot capacity with bounded load factor
   ``c=1.25`` for cold placement, plus a short per-node warm-slot wait queue
   (2-6s default) so already-pinned sessions wait briefly for a warm slot instead
   of jumping cold across nodes.
3. Asymmetric Cold-Prefill Tiering:
   Cold (unpinned) prompts estimated above ``cold_prefill_token_threshold``
   (default 65,536 tokens) route preferentially to the highest prefill-speed
   healthy tier and CAS-pin there; warm pinned sessions stay pinned on their
   existing node even as conversation context grows past 64K.
4. Instant Graceful N <-> M Failover (CAS Re-pin) & Hysteresis Circuit Breaker:
   Active health probes + circuit breaker (``HEALTHY -> OPEN -> HALF_OPEN -> HEALTHY``)
   with atomic Compare-And-Swap session re-pinning and immediate warm-waiter
   wakeup so node pause/drop causes zero 502 hangs or flapping and re-expands
   cleanly when the node returns.
5. Fleet-Level ``/v1/cache/warm`` Wave Fork-Warming:
   Single-flight deduplication per ``(node_id, prefix_key)`` fans out exactly
   one warm request per healthy node in parallel before high-concurrency waves.
"""

from __future__ import annotations

import asyncio
import bisect
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import logging
import math
import os
import threading
import time
from typing import Any, Awaitable, Callable, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None

logger = logging.getLogger("strata.agx.chbl_router")

STICKY_SESSION_HEADERS: tuple[str, ...] = (
    "X-Strata-Session-Id",
    "x-session-id",
    "X-Session-Id",
    "X-Session-ID",
    "OpenAI-Conversation-Id",
    "X-Claude-Code-Session-Id",
    "X-Opencode-Session-Id",
    "X-Session-Affinity",
    "session-id",
)

DEFAULT_BOUNDED_LOAD_FACTOR = 1.25
DEFAULT_WARM_WAIT_S = 3.0
DEFAULT_COLD_PREFILL_TOKENS = 65536
DEFAULT_SHARED_PREFIX_ZERO_WAIT = False
DEFAULT_WARM_WAIT_MIN_TOKENS = 0
DEFAULT_COLD_PROPORTIONAL_FILL = False
DEFAULT_COLD_PROPORTIONAL_MAX_TOKENS = 8192
DEFAULT_VISION_FAST_TIER = False
DEFAULT_VISION_RESERVE_SLOTS = 0
DEFAULT_ECT_ENABLED = False
DEFAULT_ECT_ALPHA = 0.2
DEFAULT_ECT_MIGRATION_PENALTY_MS = 250.0
DEFAULT_ECT_HOL_WEIGHT = 0.08
DEFAULT_ECT_HOL_CAP_MS = 1500.0
DEFAULT_FAST_QUEUE_FRACTION = 0.15
DEFAULT_OUT_TOKENS = 512
DEFAULT_PIN_TTL_S = 1800.0
DEFAULT_PIN_MAX_ENTRIES = 8192
DEFAULT_FIRST_USER_STICKY = False
DEFAULT_ACTIVE_PIN_WINDOW_S = 0.0
DEFAULT_VNODE_SCALE = 8
DEFAULT_FAILURE_THRESHOLD = 2
DEFAULT_RECOVERY_SUCCESSES = 2
DEFAULT_OPEN_COOLDOWN_S = 5.0
DEFAULT_WARM_CACHE_TTL_S = 600.0
DEFAULT_CACHE_SNAPSHOT_TTL_S = 30.0
DEFAULT_ECT_L2_BASE_MS = 15.0
DEFAULT_ECT_L2_MS_PER_TOK = 0.00055
DEFAULT_ECT_L3_BASE_MS = 35.0
DEFAULT_ECT_L3_MS_PER_TOK = 0.0014
BLOOM256_BYTES = 256
BLOOM256_BITS = 2048
BLOOM256_PROBES = 4
FAILOVER_HTTP_STATUSES = frozenset((502, 503, 504))

PRIORITY_HEADERS: tuple[str, ...] = (
    "X-Strata-Priority",
    "X-Priority",
    "X-Request-Priority",
)
BACKGROUND_PRIORITY_VALUES: frozenset[str] = frozenset(
    ("background", "batch", "low", "bulk", "auxiliary")
)

_PROFILE_CACHE_LOCK = threading.Lock()
_PROFILE_LKG_CACHE: dict[str, tuple[tuple[int, int], int, dict[str, Any]]] = {}


def _normalize_match_url(url: str) -> str:
    s = (url or "").strip().rstrip("/")
    if not s:
        return ""
    try:
        p = urllib.parse.urlsplit(s)
        if p.scheme and p.netloc:
            return f"{p.scheme.lower()}://{p.netloc.lower()}"
    except Exception:
        pass
    return s.lower()


def load_chbl_profile(path: str | None = None) -> tuple[dict[str, Any], int]:
    """Load and validate an external JSON router profile with Last-Known-Good (mtime, size) caching.

    Returns ``(profile_dict, generation)``. Malformed JSON logs a warning and preserves the
    last-known-good snapshot so transient file edits never disrupt live routing.
    """
    eff_path = (path if path is not None else os.environ.get("STRATA_CHBL_PROFILE_PATH", "")).strip()
    if not eff_path:
        return {}, 0
    try:
        st = os.stat(eff_path)
        sig = (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        with _PROFILE_CACHE_LOCK:
            cached = _PROFILE_LKG_CACHE.get(eff_path)
            return (cached[2], cached[1]) if cached is not None else ({}, 0)

    with _PROFILE_CACHE_LOCK:
        cached = _PROFILE_LKG_CACHE.get(eff_path)
        if cached is not None and cached[0] == sig:
            return cached[2], cached[1]
        prev_gen = cached[1] if cached is not None else 0

    try:
        with open(eff_path, "rb") as f:
            raw = f.read()
        data = _orjson.loads(raw) if _orjson is not None else json.loads(raw.decode("utf-8", errors="replace"))
        if not isinstance(data, dict):
            raise ValueError("router profile root must be a JSON object")
        gen = prev_gen + 1
        with _PROFILE_CACHE_LOCK:
            _PROFILE_LKG_CACHE[eff_path] = (sig, gen, data)
        return data, gen
    except Exception as exc:
        logger.warning("CHBL profile load failed for %s (%s); keeping last-known-good profile", eff_path, exc)
        with _PROFILE_CACHE_LOCK:
            cached = _PROFILE_LKG_CACHE.get(eff_path)
            return (cached[2], cached[1]) if cached is not None else ({}, 0)


def match_backend_profile(
    profile: Mapping[str, Any] | None,
    *,
    node_id: str = "",
    url: str = "",
    target_kind: str = "",
) -> tuple[dict[str, Any], str]:
    """Match per-backend profile overrides by precedence: ``node_id`` > ``match_url`` > ``match_kind``."""
    if not isinstance(profile, Mapping):
        return {}, "none"
    entries = profile.get("backends")
    if not isinstance(entries, list):
        return {}, "none"
    nid_norm = (node_id or "").strip()
    url_norm = _normalize_match_url(url)
    kind_norm = (target_kind or "").strip().lower()

    for entry in entries:
        if isinstance(entry, Mapping) and nid_norm and str(entry.get("node_id") or "").strip() == nid_norm:
            return dict(entry), "node_id"
    if url_norm:
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            murl = _normalize_match_url(str(entry.get("match_url") or entry.get("url") or ""))
            if murl and murl == url_norm:
                return dict(entry), "match_url"
    if kind_norm:
        for entry in entries:
            if isinstance(entry, Mapping) and str(entry.get("match_kind") or "").strip().lower() == kind_norm:
                return dict(entry), "match_kind"
    return {}, "none"


class NodeHealthState(str, Enum):
    """Per-backend circuit breaker state."""

    HEALTHY = "healthy"
    HALF_OPEN = "half_open"
    OPEN = "open"
    DRAINING = "draining"


class NoHealthyBackendError(RuntimeError):
    """Raised when no healthy backend node is available to serve a request."""


class RetryableUpstreamError(RuntimeError):
    """Pre-stream transport or 5xx error eligible for transparent CAS Re-pin failover."""

    def __init__(self, message: str, *, status_code: int | None = None, node_id: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.node_id = node_id


_MAX_WARM_PREFIXES_PER_BACKEND = 4096
_MAX_HTTP_RESPONSE_BYTES = 1_048_576


def _record_warm_prefix(backend: RouterBackend, prefix_key: str, now: float, ttl_s: float) -> None:
    """Record a warm prefix timestamp on `backend` with TTL sweep and bounded capacity."""
    wp = backend.warm_prefixes
    wp.pop(prefix_key, None)
    wp[prefix_key] = now
    if len(wp) > _MAX_WARM_PREFIXES_PER_BACKEND:
        if ttl_s > 0.0:
            cutoff = now - ttl_s
            stale = [k for k, ts in wp.items() if ts < cutoff]
            for k in stale:
                wp.pop(k, None)
        while len(wp) > _MAX_WARM_PREFIXES_PER_BACKEND:
            oldest_k = next(iter(wp))
            wp.pop(oldest_k, None)


def _canonical_json_bytes(obj: Any) -> bytes:
    if _orjson is not None:
        try:
            return _orjson.dumps(obj, option=_orjson.OPT_SORT_KEYS)
        except TypeError:
            pass
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")


def _strip_volatile_cache_fields(obj: Any) -> Any:
    """Strip ephemeral per-request metadata (e.g. cache_control) without altering prompt content."""
    if isinstance(obj, dict):
        return {
            k: _strip_volatile_cache_fields(v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
            if k != "cache_control"
        }
    if isinstance(obj, list):
        return [_strip_volatile_cache_fields(v) for v in obj]
    return obj


def _canonicalize_tool_list(tools: Sequence[Any] | None) -> list[Any]:
    """Deterministically normalize and sort tool definitions so tool dict order never breaks prefix hashing."""
    if not tools:
        return []
    cleaned = [_strip_volatile_cache_fields(t) for t in tools]

    def _tool_key(item: Any) -> tuple[str, bytes]:
        if isinstance(item, dict):
            fn = item.get("function") if isinstance(item.get("function"), dict) else item
            name = str(fn.get("name") or item.get("name") or "")
            return (name, _canonical_json_bytes(item))
        return ("", _canonical_json_bytes(item))

    return sorted(cleaned, key=_tool_key)


def _header_lookup(headers: Any, names: Sequence[str]) -> str:
    """Case-insensitive header lookup supporting dict, list-of-pairs, and ASGI raw header tuples."""
    if headers is None:
        return ""
    lower_map: dict[str, str] = {}
    if isinstance(headers, Mapping):
        for k, v in headers.items():
            if v is not None:
                sk = k.decode("latin-1") if isinstance(k, (bytes, bytearray)) else str(k)
                sv = v.decode("latin-1") if isinstance(v, (bytes, bytearray)) else str(v)
                sv = sv.strip()
                if sv and sk.lower() not in lower_map:
                    lower_map[sk.lower()] = sv
    else:
        items = headers.items() if hasattr(headers, "items") else headers
        try:
            for k, v in items:
                if v is not None:
                    sk = k.decode("latin-1") if isinstance(k, (bytes, bytearray)) else str(k)
                    sv = v.decode("latin-1") if isinstance(v, (bytes, bytearray)) else str(v)
                    sv = sv.strip()
                    if sv and sk.lower() not in lower_map:
                        lower_map[sk.lower()] = sv
        except TypeError:
            pass
    for name in names:
        val = lower_map.get(name.lower())
        if val:
            return val
    return ""


def _extract_system_and_tools_prefix(body: Mapping[str, Any] | None) -> tuple[list[Any], list[Any]]:
    """Extract canonical leading system/developer prompt + tools across OpenAI, Responses, and Anthropic payloads."""
    if not isinstance(body, Mapping):
        return [], []
    sys_parts: list[Any] = []

    # Top-level Anthropic `system` or OpenAI Responses `instructions`.
    top_system = body.get("system")
    if top_system:
        sys_parts.append({"role": "system", "content": _strip_volatile_cache_fields(top_system)})
    instructions = body.get("instructions")
    if instructions:
        sys_parts.append({"role": "developer", "content": _strip_volatile_cache_fields(instructions)})

    messages = body.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() in ("system", "developer"):
                sys_parts.append(_strip_volatile_cache_fields(dict(msg)))
            else:
                break

    raw_tools = body.get("tools")
    tools = _canonicalize_tool_list(raw_tools) if isinstance(raw_tools, list) else []
    return sys_parts, tools


def canonical_prefix_sha256(body: Mapping[str, Any] | None) -> str:
    """Compute a deterministic SHA-256 hash over canonical ``[system + tools]`` prefix.

    Returns an empty string when the payload contains neither system/developer
    messages, instructions, nor tool schemas.
    """
    sys_parts, tools = _extract_system_and_tools_prefix(body)
    if not sys_parts and not tools:
        return ""
    h = hashlib.sha256()
    h.update(b"strata-chbl-prefix-v1\x00")
    h.update(_canonical_json_bytes({"system": sys_parts, "tools": tools}))
    return h.hexdigest()


@dataclass(frozen=True)
class StickyKeyResult:
    """Resolved sticky routing key and canonical prefix fingerprint."""

    sticky_key: str
    source: str
    prefix_sha256: str
    raw_key: str


def _extract_first_non_system_message(body: Mapping[str, Any] | None) -> Any:
    """Return the canonicalized first non-system/developer message (or prompt/input) for conversation identity."""
    if not isinstance(body, Mapping):
        return None
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, Mapping):
                role = str(m.get("role") or "").strip().lower()
                if role in ("system", "developer"):
                    continue
                return _strip_volatile_cache_fields(m)
            elif m is not None:
                return _strip_volatile_cache_fields(m)
    inp = body.get("input")
    if isinstance(inp, list) and inp:
        for item in inp:
            if isinstance(item, Mapping):
                role = str(item.get("role") or "").strip().lower()
                if role in ("system", "developer"):
                    continue
                return _strip_volatile_cache_fields(item)
            elif item is not None:
                return _strip_volatile_cache_fields(item)
    elif inp is not None:
        return _strip_volatile_cache_fields(inp)
    if body.get("prompt") is not None:
        return _strip_volatile_cache_fields(body.get("prompt"))
    return None


def extract_sticky_routing_key(
    headers: Any,
    body: Mapping[str, Any] | None,
    *,
    first_user_turn_sticky: bool = False,
) -> StickyKeyResult:
    """Resolve the sticky routing key using strict precedence:

    1. Explicit session headers (``X-Strata-Session-Id``, ``x-session-id``, etc.)
    2. Request body ``prompt_cache_key`` (then explicit ``session_id`` / ``metadata.session_id`` / ``conversation``)
    3. Optional ``[system + tools + first_user_turn]`` conversation hash when ``first_user_turn_sticky=True``
       (keeps ``prefix_sha256`` strictly ``[system + tools]`` for shared-prefix cache checks)
    4. Canonical ``[system + tools]`` prefix SHA-256 hash
    5. Fallback canonical hash of first user turn / prompt / input
    """
    prefix_sha = canonical_prefix_sha256(body)

    hdr_val = _header_lookup(headers, STICKY_SESSION_HEADERS)
    if hdr_val:
        return StickyKeyResult(
            sticky_key=f"hdr:{hdr_val}",
            source="header",
            prefix_sha256=prefix_sha,
            raw_key=hdr_val,
        )

    if isinstance(body, Mapping):
        pck = body.get("prompt_cache_key")
        if isinstance(pck, str) and pck.strip():
            val = pck.strip()
            return StickyKeyResult(
                sticky_key=f"pck:{val}",
                source="prompt_cache_key",
                prefix_sha256=prefix_sha,
                raw_key=val,
            )

        for field_name in ("session_id", "conversation_id"):
            fv = body.get(field_name)
            if isinstance(fv, str) and fv.strip():
                val = fv.strip()
                return StickyKeyResult(
                    sticky_key=f"body:{val}",
                    source=field_name,
                    prefix_sha256=prefix_sha,
                    raw_key=val,
                )

        conv = body.get("conversation")
        if isinstance(conv, str) and conv.strip():
            val = conv.strip()
            return StickyKeyResult(
                sticky_key=f"conv:{val}",
                source="conversation",
                prefix_sha256=prefix_sha,
                raw_key=val,
            )
        if isinstance(conv, Mapping) and isinstance(conv.get("id"), str) and conv["id"].strip():
            val = conv["id"].strip()
            return StickyKeyResult(
                sticky_key=f"conv:{val}",
                source="conversation",
                prefix_sha256=prefix_sha,
                raw_key=val,
            )

        meta = body.get("metadata")
        if isinstance(meta, Mapping):
            msid = meta.get("session_id")
            if isinstance(msid, str) and msid.strip():
                val = msid.strip()
                return StickyKeyResult(
                    sticky_key=f"meta:{val}",
                    source="metadata.session_id",
                    prefix_sha256=prefix_sha,
                    raw_key=val,
                )

    if prefix_sha:
        if first_user_turn_sticky:
            first_turn = _extract_first_non_system_message(body)
            if first_turn is not None:
                conv_digest = hashlib.sha256(
                    b"strata-chbl-conv-prefix-v1\x00"
                    + prefix_sha.encode("ascii")
                    + b"\x00"
                    + _canonical_json_bytes(first_turn)
                ).hexdigest()
                return StickyKeyResult(
                    sticky_key=f"convpfx:{conv_digest}",
                    source="conv_prefix_sha256",
                    prefix_sha256=prefix_sha,
                    raw_key=conv_digest,
                )
        return StickyKeyResult(
            sticky_key=f"pfx:{prefix_sha}",
            source="prefix_sha256",
            prefix_sha256=prefix_sha,
            raw_key=prefix_sha,
        )

    # Fallback: hash leading user message or prompt/input so stateless multi-turn still clusters.
    fallback_obj: Any = None
    if isinstance(body, Mapping):
        msgs = body.get("messages")
        if isinstance(msgs, list) and msgs:
            fallback_obj = _strip_volatile_cache_fields(msgs[0])
        elif body.get("input") is not None:
            fallback_obj = _strip_volatile_cache_fields(body.get("input"))
        elif body.get("prompt") is not None:
            fallback_obj = _strip_volatile_cache_fields(body.get("prompt"))
        else:
            fallback_obj = _strip_volatile_cache_fields(dict(body))
    digest = hashlib.sha256(b"strata-chbl-content-v1\x00" + _canonical_json_bytes(fallback_obj)).hexdigest()
    return StickyKeyResult(
        sticky_key=f"cnt:{digest}",
        source="content_sha256",
        prefix_sha256=prefix_sha,
        raw_key=digest,
    )


def estimate_prompt_tokens(
    body: Mapping[str, Any] | None,
    headers: Any = None,
    *,
    bytes_per_token: float = 3.6,
    tokens_per_image: int = 512,
) -> int:
    """Fast O(N) byte/token heuristic for asymmetric cold-prefill routing without needing a tokenizer."""
    hdr_hint = _header_lookup(headers, ("X-Strata-Estimated-Tokens", "X-Prompt-Tokens"))
    if hdr_hint:
        try:
            v = int(hdr_hint)
            if v >= 0:
                return v
        except ValueError:
            pass

    if not isinstance(body, Mapping):
        return 0

    explicit = body.get("estimated_prompt_tokens")
    if isinstance(explicit, int) and not isinstance(explicit, bool) and explicit >= 0:
        return explicit

    text_bytes = 0
    image_count = 0
    stack: list[tuple[Any, bool]] = []
    for k in ("system", "instructions", "tools", "messages", "input", "prompt"):
        if k in body and body[k] is not None:
            stack.append((body[k], k != "tools"))

    while stack:
        cur, count_images = stack.pop()
        if isinstance(cur, str):
            text_bytes += len(cur.encode("utf-8", errors="ignore"))
        elif isinstance(cur, (bytes, bytearray)):
            text_bytes += len(cur)
        elif isinstance(cur, Mapping):
            if count_images:
                ptype = str(cur.get("type") or "").lower()
                if ptype in ("image", "image_url", "input_image") or "image_url" in cur or "input_image" in cur:
                    image_count += 1
                    continue
            for v in cur.values():
                if v is not None:
                    stack.append((v, count_images))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, count_images))

    bpt = max(1.0, float(bytes_per_token))
    tok_from_bytes = int(math.ceil(text_bytes / bpt)) if text_bytes > 0 else 0
    return tok_from_bytes + (image_count * max(0, int(tokens_per_image)))


def detect_vision_payload(
    body: Mapping[str, Any] | None,
    headers: Any = None,
) -> bool:
    """Fast detection of multimodal vision payloads (OpenAI `image_url`, Responses `input_image`, Anthropic `image`).

    Inspects only message/input/prompt/content/images fields so OpenAI tool schemas declaring
    ``image_url`` or ``input_image`` parameters on text-only requests never false-positive.
    """
    hdr_vis = _header_lookup(headers, ("X-Strata-Has-Vision",))
    if hdr_vis and hdr_vis.strip().lower() in ("1", "true", "yes", "on"):
        return True
    if not isinstance(body, Mapping):
        return False
    if body.get("_strata_has_vision") is True:
        return True
    if body.get("images"):
        return True
    stack: list[Any] = []
    for k in ("messages", "input", "prompt", "content"):
        if k in body and body[k] is not None:
            stack.append(body[k])
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            if "data:image/" in cur:
                return True
        elif isinstance(cur, Mapping):
            ptype = str(cur.get("type") or "").lower()
            if ptype in ("image", "image_url", "input_image") or "image_url" in cur or "input_image" in cur:
                return True
            src = cur.get("source")
            if isinstance(src, Mapping):
                mt = str(src.get("media_type") or "").lower()
                if mt.startswith("image/"):
                    return True
            for v in cur.values():
                if isinstance(v, (str, Mapping, list, tuple)):
                    stack.append(v)
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                if isinstance(item, (str, Mapping, list, tuple)):
                    stack.append(item)
    return False


def bloom256_encode_keys(keys: Sequence[str]) -> bytes:
    """Build a 256 B (2,048-bit, k=4 SHA-256 probe) Bloom filter matching C++ `CacheDigestBloom256`."""
    buf = bytearray(BLOOM256_BYTES)
    for k in keys:
        if not k:
            continue
        digest = hashlib.sha256(str(k).encode("utf-8", "surrogatepass")).digest()
        for i in range(BLOOM256_PROBES):
            bit = (digest[i * 2] | (digest[i * 2 + 1] << 8)) & (BLOOM256_BITS - 1)
            buf[bit >> 3] |= 1 << (bit & 7)
    return bytes(buf)


def bloom256_decode(raw: Any) -> bytes:
    if isinstance(raw, (bytes, bytearray, memoryview)):
        b = bytes(raw)
        return b if len(b) == BLOOM256_BYTES else b""
    if not isinstance(raw, str):
        return b""
    s = raw.strip()
    if len(s) == BLOOM256_BYTES * 2:
        try:
            b = bytes.fromhex(s)
            return b if len(b) == BLOOM256_BYTES else b""
        except ValueError:
            return b""
    return b""


def bloom256_contains(bloom: bytes, key: str) -> bool:
    if not key or len(bloom) != BLOOM256_BYTES:
        return False
    digest = hashlib.sha256(key.encode("utf-8", "surrogatepass")).digest()
    for i in range(BLOOM256_PROBES):
        bit = (digest[i * 2] | (digest[i * 2 + 1] << 8)) & (BLOOM256_BITS - 1)
        if not (bloom[bit >> 3] & (1 << (bit & 7))):
            return False
    return True


def _probe_keys_for_request(sticky_key: str, prefix_sha256: str) -> tuple[str, ...]:
    out: list[str] = []
    if sticky_key:
        out.append(sticky_key)
        for pfx in ("hdr:", "pck:", "pfx:"):
            if sticky_key.startswith(pfx) and len(sticky_key) > len(pfx):
                raw = sticky_key[len(pfx):]
                if raw not in out:
                    out.append(raw)
                break
    if prefix_sha256 and prefix_sha256 not in out:
        out.append(prefix_sha256)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class CacheSnapshot:
    """Immutable lock-free snapshot of a backend node's live L1/L2/L3 Bloom cache state."""

    epoch: int = 0
    updated_at: float = 0.0
    compat_key: str = ""
    combined_bloom: bytes = b""
    l1_bloom: bytes = b""
    l2_bloom: bytes = b""
    l3_bloom: bytes = b""
    evicted_keys: frozenset[str] = frozenset()

    def is_live(self, now: float, max_age_s: float = DEFAULT_CACHE_SNAPSHOT_TTL_S) -> bool:
        if not (self.combined_bloom or self.l1_bloom or self.l2_bloom or self.l3_bloom):
            return False
        if max_age_s > 0.0 and self.updated_at > 0.0 and (now - self.updated_at) > max_age_s:
            return False
        return True

    def classify_tier(
        self,
        probe_keys: Sequence[str],
        *,
        now: float,
        max_age_s: float = DEFAULT_CACHE_SNAPSHOT_TTL_S,
    ) -> str:
        if not probe_keys or not self.is_live(now, max_age_s=max_age_s):
            return "COLD"
        evicted = bool(self.evicted_keys) and any(k in self.evicted_keys for k in probe_keys if k)
        if not evicted and self.l1_bloom and any(bloom256_contains(self.l1_bloom, k) for k in probe_keys):
            return "L1"
        if not evicted and self.l2_bloom and any(bloom256_contains(self.l2_bloom, k) for k in probe_keys):
            return "L2"
        if self.l3_bloom and any(bloom256_contains(self.l3_bloom, k) for k in probe_keys):
            return "L3"
        if (
            not evicted
            and not self.l1_bloom
            and not self.l2_bloom
            and not self.l3_bloom
            and self.combined_bloom
            and any(bloom256_contains(self.combined_bloom, k) for k in probe_keys)
        ):
            return "L3"
        return "COLD"


_EMPTY_CACHE_SNAPSHOT = CacheSnapshot()


@dataclass
class NodePerfState:
    """Live EWMA performance state per backend node for Roofline-ECT cost routing."""

    pf_tok_s: float = 10000.0
    dec_tok_s_agg: float = 600.0
    dec_tok_s_c1: float = 100.0
    slots: int = 12
    vit_ms_per_img: float = 400.0
    queue_wait_ms: float = 0.0
    samples: int = 0

    def update_ewma(
        self,
        *,
        alpha: float = DEFAULT_ECT_ALPHA,
        pf_tok_s: float | None = None,
        dec_tok_s_agg: float | None = None,
        dec_tok_s_c1: float | None = None,
        vit_ms_per_img: float | None = None,
        queue_wait_ms: float | None = None,
    ) -> None:
        a = min(1.0, max(0.01, float(alpha)))
        updated = False

        def _winsor(raw_v: float, cur_v: float, lo: float, hi: float) -> float:
            v = min(hi, max(lo, float(raw_v)))
            if self.samples >= 2 and cur_v > 0.0:
                v = min(cur_v * 4.0, max(cur_v * 0.25, v))
            return v

        if pf_tok_s is not None and math.isfinite(pf_tok_s) and pf_tok_s > 0.0:
            val = _winsor(pf_tok_s, self.pf_tok_s, 200.0, 250000.0)
            self.pf_tok_s = (1.0 - a) * self.pf_tok_s + a * val
            updated = True
        if dec_tok_s_agg is not None and math.isfinite(dec_tok_s_agg) and dec_tok_s_agg > 0.0:
            val = _winsor(dec_tok_s_agg, self.dec_tok_s_agg, 10.0, 50000.0)
            self.dec_tok_s_agg = (1.0 - a) * self.dec_tok_s_agg + a * val
            updated = True
        if dec_tok_s_c1 is not None and math.isfinite(dec_tok_s_c1) and dec_tok_s_c1 > 0.0:
            val = _winsor(dec_tok_s_c1, self.dec_tok_s_c1, 5.0, 2000.0)
            if self.dec_tok_s_c1 > 0.0:
                self.dec_tok_s_c1 = (1.0 - a) * self.dec_tok_s_c1 + a * val
            else:
                self.dec_tok_s_c1 = val
            updated = True
        if self.dec_tok_s_c1 > 0.0 and self.dec_tok_s_agg < self.dec_tok_s_c1:
            self.dec_tok_s_agg = self.dec_tok_s_c1
        if vit_ms_per_img is not None and math.isfinite(vit_ms_per_img) and vit_ms_per_img >= 0.0:
            val = min(60000.0, max(0.0, float(vit_ms_per_img)))
            self.vit_ms_per_img = (1.0 - a) * self.vit_ms_per_img + a * val
            updated = True
        if queue_wait_ms is not None and math.isfinite(queue_wait_ms) and queue_wait_ms >= 0.0:
            self.queue_wait_ms = (1.0 - a) * self.queue_wait_ms + a * float(queue_wait_ms)
            updated = True
        if updated:
            self.samples += 1

    def dec_slot_rate(self, active_slots: int) -> float:
        """2-anchor Hockney-Jesshope Roofline saturation decode rate (tok/s/slot).

        Matches memory-bandwidth ceiling ``dec_tok_s_c1`` at ``k=1`` and saturated
        throughput ``dec_tok_s_agg / slots`` at ``k=slots``, with ``b <= 4*slots``
        so near-equal anchors never flatten into load-blind pileups.
        """
        k = float(max(1, int(active_slots)))
        agg = max(1e-3, float(self.dec_tok_s_agg))
        c1 = float(self.dec_tok_s_c1 or 0.0)
        s = float(max(1, int(self.slots or 1)))
        if c1 <= 0.0 or s <= 1.0:
            return max(1e-3, agg / k)
        r_s = agg / s
        if c1 <= r_s + 1e-6:
            return max(1e-3, min(c1, agg / k))
        b = max(0.0, min(4.0 * s, (agg - c1) / (c1 - r_s)))
        d_inf = c1 * (1.0 + b)
        return max(1e-3, d_inf / (k + b))

    def to_dict(self) -> dict[str, Any]:
        return {
            "pf_tok_s": round(self.pf_tok_s, 1),
            "dec_tok_s_agg": round(self.dec_tok_s_agg, 1),
            "dec_tok_s_c1": round(self.dec_tok_s_c1, 1),
            "vit_ms_per_img": round(self.vit_ms_per_img, 1),
            "queue_wait_ms": round(self.queue_wait_ms, 2),
            "samples": self.samples,
        }


@dataclass
class RouterBackend:
    """Descriptor and live mutable health/load state for one serving backend node."""

    node_id: str
    url: str
    slots: int
    weight: int | None = None
    prefill_speed_factor: float = 1.0
    vnode_scale: int = DEFAULT_VNODE_SCALE
    max_inflight: int | None = None
    queue_cap: int | None = None
    pf_tok_s: float | None = None
    dec_tok_s_agg: float | None = None
    dec_tok_s_c1: float | None = None
    vit_ms_per_img: float | None = None
    vram_resident_tokens: int = 0
    profile_matched_by: str = "none"
    queue_wait_ms: float = 0.0
    health_path: str = "/health"
    warm_path: str = "/v1/cache/warm"
    target_kind: str = "http"
    supports_vision: bool = True
    target_meta: dict[str, Any] = field(default_factory=dict)

    # Mutable runtime state protected by CHBLRouter._lock.
    inflight: int = 0
    waiting_warm: int = 0
    health: NodeHealthState = NodeHealthState.HEALTHY
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    opened_at: float = 0.0
    last_probe_at: float = 0.0
    last_error: str = ""
    total_routed: int = 0
    total_failovers_out: int = 0
    total_failovers_in: int = 0
    warm_prefixes: dict[str, float] = field(default_factory=dict)
    cache_snapshot: CacheSnapshot = field(default_factory=lambda: _EMPTY_CACHE_SNAPSHOT)
    perf: NodePerfState = field(init=False)

    def __post_init__(self) -> None:
        if self.slots <= 0:
            raise ValueError(f"RouterBackend({self.node_id!r}): slots must be > 0, got {self.slots}")
        if self.weight is None:
            self.weight = int(self.slots)
        elif self.weight <= 0:
            raise ValueError(f"RouterBackend({self.node_id!r}): weight must be > 0, got {self.weight}")
        if self.max_inflight is None:
            self.max_inflight = int(self.slots)
        elif self.max_inflight <= 0:
            raise ValueError(f"RouterBackend({self.node_id!r}): max_inflight must be > 0, got {self.max_inflight}")
        if self.queue_cap is not None and self.queue_cap < 0:
            raise ValueError(f"RouterBackend({self.node_id!r}): queue_cap must be >= 0, got {self.queue_cap}")
        if self.prefill_speed_factor <= 0.0:
            raise ValueError(f"RouterBackend({self.node_id!r}): prefill_speed_factor must be > 0")
        self.url = self.url.rstrip("/")
        # Hardware-agnostic neutral priors (smooth in slots S and prefill_speed_factor f; zero hardcoded rig constants).
        f = max(0.1, float(self.prefill_speed_factor))
        s_f = float(max(1, int(self.slots)))
        eff_pf = float(self.pf_tok_s) if self.pf_tok_s is not None else (10000.0 * f)
        if self.dec_tok_s_agg is not None:
            eff_dec = max(1.0, float(self.dec_tok_s_agg))
            if self.dec_tok_s_c1 is not None:
                eff_c1 = min(eff_dec, max(0.0, float(self.dec_tok_s_c1)))
            else:
                eff_c1 = 0.0
        else:
            neutral_c1 = 100.0 * math.sqrt(f)
            eff_c1 = float(self.dec_tok_s_c1) if self.dec_tok_s_c1 is not None else neutral_c1
            eff_dec = max(eff_c1, eff_c1 * (1.0 + 0.45 * max(0.0, s_f - 1.0)))
        eff_vit = float(self.vit_ms_per_img) if self.vit_ms_per_img is not None else (400.0 / math.sqrt(f))
        self.perf = NodePerfState(
            pf_tok_s=eff_pf,
            dec_tok_s_agg=eff_dec,
            dec_tok_s_c1=eff_c1,
            slots=int(self.slots),
            vit_ms_per_img=eff_vit,
            queue_wait_ms=max(0.0, float(self.queue_wait_ms)),
        )

    @property
    def is_routable(self) -> bool:
        return self.health == NodeHealthState.HEALTHY


@dataclass
class SessionPin:
    """CAS-versioned sticky session pin."""

    session_key: str
    node_id: str
    pin_version: int
    topology_epoch: int
    created_at: float
    last_used_at: float
    prefix_sha256: str = ""


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision metadata returned alongside an acquired slot lease."""

    backend: RouterBackend
    sticky_key: str
    sticky_source: str
    prefix_sha256: str
    reason: str
    estimated_tokens: int
    waited_s: float
    pin_version: int
    topology_epoch: int
    failover_from: str | None = None

    def response_headers(self) -> dict[str, str]:
        hdrs = {
            "X-Strata-Routed-Node": self.backend.node_id,
            "X-Strata-Sticky-Source": self.sticky_source,
            "X-Strata-Route-Reason": self.reason,
            "X-Strata-Topology-Epoch": str(self.topology_epoch),
        }
        if self.failover_from:
            hdrs["X-Strata-Failover-From"] = self.failover_from
        return hdrs


class RouteLease:
    """RAII slot lease ensuring backend inflight accounting always releases cleanly."""

    def __init__(self, router: "CHBLRouter", decision: RouteDecision) -> None:
        self._router = router
        self.decision = decision
        self._released = False

    @property
    def backend(self) -> RouterBackend:
        return self.decision.backend

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._router._release_slot(self.decision.backend.node_id)

    def __enter__(self) -> "RouteLease":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    async def __aenter__(self) -> "RouteLease":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self.release()


@dataclass(frozen=True)
class WarmNodeReceipt:
    """Per-node result for a fleet `/v1/cache/warm` call."""

    node_id: str
    ok: bool
    deduped: bool
    cache_hit: bool
    elapsed_ms: float
    prompt_tokens: int = 0
    status_code: int = 200
    error: str = ""


@dataclass(frozen=True)
class FleetWarmReceipt:
    """Aggregate result for a fleet `/v1/cache/warm` fan-out."""

    prefix_key: str
    warmed_nodes: tuple[str, ...]
    failed_nodes: tuple[str, ...]
    deduped: bool
    elapsed_ms: float
    results: tuple[WarmNodeReceipt, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "object": "cache.warm.fleet",
            "prefix_key": self.prefix_key,
            "status": "warmed" if self.warmed_nodes else "failed",
            "warmed_nodes": list(self.warmed_nodes),
            "failed_nodes": list(self.failed_nodes),
            "deduped": self.deduped,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "nodes": [
                {
                    "node_id": r.node_id,
                    "ok": r.ok,
                    "deduped": r.deduped,
                    "cache_hit": r.cache_hit,
                    "elapsed_ms": round(r.elapsed_ms, 2),
                    "prompt_tokens": r.prompt_tokens,
                    "status_code": r.status_code,
                    **({"error": r.error} if r.error else {}),
                }
                for r in self.results
            ],
        }


class _FleetWarmFlight:
    """Single-flight state for one `(node_id, prefix_key)` warm request."""

    __slots__ = ("event", "receipt")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.receipt: WarmNodeReceipt | None = None


class _AsyncWarmFlight:
    """Native asyncio single-flight state for one `(node_id, prefix_key)` warm request."""

    __slots__ = ("event", "receipt")

    def __init__(self) -> None:
        self.event = asyncio.Event()
        self.receipt: WarmNodeReceipt | None = None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _ring_hash64(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8", errors="ignore")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


class CHBLRouter:
    """Heterogeneous Consistent-Hashed Bounded-Load KV-Sticky Prefix Router."""

    def __init__(
        self,
        backends: Sequence[RouterBackend],
        *,
        bounded_load_factor: float = DEFAULT_BOUNDED_LOAD_FACTOR,
        warm_wait_s: float = DEFAULT_WARM_WAIT_S,
        cold_prefill_token_threshold: int = DEFAULT_COLD_PREFILL_TOKENS,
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
        pin_max_entries: int = DEFAULT_PIN_MAX_ENTRIES,
        first_user_turn_sticky: bool | None = None,
        active_pin_window_s: float | None = None,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        recovery_successes: int = DEFAULT_RECOVERY_SUCCESSES,
        open_cooldown_s: float = DEFAULT_OPEN_COOLDOWN_S,
        warm_cache_ttl_s: float = DEFAULT_WARM_CACHE_TTL_S,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not backends:
            raise ValueError("CHBLRouter requires at least one RouterBackend")
        if bounded_load_factor < 1.0:
            raise ValueError(f"bounded_load_factor must be >= 1.0, got {bounded_load_factor}")
        if warm_wait_s < 0.0:
            raise ValueError(f"warm_wait_s must be >= 0.0, got {warm_wait_s}")

        self._clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._node_conds: dict[str, threading.Condition] = {}
        self._async_waiters: dict[str, collections.deque[tuple[asyncio.AbstractEventLoop, asyncio.Event]]] = {}
        self._backends: dict[str, RouterBackend] = {}
        self._backend_order: list[str] = []
        for b in backends:
            if b.node_id in self._backends:
                raise ValueError(f"duplicate node_id: {b.node_id!r}")
            self._backends[b.node_id] = b
            self._backend_order.append(b.node_id)
            self._node_conds[b.node_id] = threading.Condition(self._lock)
            self._async_waiters[b.node_id] = collections.deque()

        self.bounded_load_factor = float(bounded_load_factor)
        self.warm_wait_s = float(warm_wait_s)
        self.cold_prefill_token_threshold = int(cold_prefill_token_threshold)
        self.shared_prefix_zero_wait = (
            _env_bool("STRATA_CHBL_SHARED_PREFIX_ZERO_WAIT", DEFAULT_SHARED_PREFIX_ZERO_WAIT)
            if shared_prefix_zero_wait is None
            else bool(shared_prefix_zero_wait)
        )
        self.warm_wait_min_tokens = (
            _env_int("STRATA_CHBL_WARM_WAIT_MIN_TOKENS", DEFAULT_WARM_WAIT_MIN_TOKENS, minimum=0)
            if warm_wait_min_tokens is None
            else max(0, int(warm_wait_min_tokens))
        )
        self.cold_proportional_fill = (
            _env_bool("STRATA_CHBL_COLD_PROPORTIONAL_FILL", DEFAULT_COLD_PROPORTIONAL_FILL)
            if cold_proportional_fill is None
            else bool(cold_proportional_fill)
        )
        self.cold_proportional_max_tokens = (
            _env_int("STRATA_CHBL_COLD_PROPORTIONAL_MAX_TOKENS", DEFAULT_COLD_PROPORTIONAL_MAX_TOKENS, minimum=0)
            if cold_proportional_max_tokens is None
            else max(0, int(cold_proportional_max_tokens))
        )
        self.vision_fast_tier = (
            _env_bool("STRATA_CHBL_VISION_FAST_TIER", DEFAULT_VISION_FAST_TIER)
            if vision_fast_tier is None
            else bool(vision_fast_tier)
        )
        if self.vision_fast_tier:
            try:
                from serve.agx import _emit_flag_banner_once
                _emit_flag_banner_once("STRATA_CHBL_VISION_FAST_TIER")
            except Exception:
                pass
        self.vision_reserve_slots = (
            _env_int("STRATA_CHBL_VISION_RESERVE_SLOTS", DEFAULT_VISION_RESERVE_SLOTS, minimum=0)
            if vision_reserve_slots is None
            else max(0, int(vision_reserve_slots))
        )
        self.ect_enabled = (
            _env_bool("STRATA_CHBL_ECT_ENABLED", DEFAULT_ECT_ENABLED)
            if ect_enabled is None
            else bool(ect_enabled)
        )
        raw_alpha = (
            float(os.environ.get("STRATA_CHBL_ECT_ALPHA", str(DEFAULT_ECT_ALPHA)))
            if ect_alpha is None
            else float(ect_alpha)
        )
        self.ect_alpha = min(1.0, max(0.01, raw_alpha))
        raw_mig = (
            float(os.environ.get("STRATA_CHBL_ECT_MIGRATION_PENALTY_MS", str(DEFAULT_ECT_MIGRATION_PENALTY_MS)))
            if ect_migration_penalty_ms is None
            else float(ect_migration_penalty_ms)
        )
        self.ect_migration_penalty_ms = max(0.0, raw_mig)
        raw_hol_w = (
            float(os.environ.get("STRATA_CHBL_ECT_HOL_WEIGHT", str(DEFAULT_ECT_HOL_WEIGHT)))
            if ect_hol_weight is None
            else float(ect_hol_weight)
        )
        self.ect_hol_weight = max(0.0, raw_hol_w)
        raw_hol_c = (
            float(os.environ.get("STRATA_CHBL_ECT_HOL_CAP_MS", str(DEFAULT_ECT_HOL_CAP_MS)))
            if ect_hol_cap_ms is None
            else float(ect_hol_cap_ms)
        )
        self.ect_hol_cap_ms = max(0.0, raw_hol_c)
        raw_fq = (
            float(os.environ.get("STRATA_CHBL_FAST_QUEUE_FRACTION", str(DEFAULT_FAST_QUEUE_FRACTION)))
            if fast_queue_fraction is None
            else float(fast_queue_fraction)
        )
        self.fast_queue_fraction = max(0.0, raw_fq)
        self.default_out_tokens = (
            _env_int("STRATA_CHBL_DEFAULT_OUT_TOKENS", DEFAULT_OUT_TOKENS, minimum=1)
            if default_out_tokens is None
            else max(1, int(default_out_tokens))
        )
        self.pin_ttl_s = (
            float(os.environ.get("STRATA_CHBL_PIN_TTL_S", str(DEFAULT_PIN_TTL_S)))
            if pin_ttl_s is None
            else float(pin_ttl_s)
        )
        self.pin_max_entries = max(16, int(pin_max_entries))
        self.first_user_turn_sticky = (
            _env_bool("STRATA_CHBL_FIRST_USER_STICKY", DEFAULT_FIRST_USER_STICKY)
            if first_user_turn_sticky is None
            else bool(first_user_turn_sticky)
        )
        raw_apw = (
            float(os.environ.get("STRATA_CHBL_ACTIVE_PIN_WINDOW_S", str(DEFAULT_ACTIVE_PIN_WINDOW_S)))
            if active_pin_window_s is None
            else float(active_pin_window_s)
        )
        self.active_pin_window_s = max(0.0, raw_apw)
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_successes = max(1, int(recovery_successes))
        self.open_cooldown_s = max(0.0, float(open_cooldown_s))
        self.warm_cache_ttl_s = max(1.0, float(warm_cache_ttl_s))

        self._topology_epoch: int = 1
        self._ring_points: list[int] = []
        self._ring_nodes: list[str] = []
        self._rebuild_ring_locked()

        self._pins: collections.OrderedDict[str, SessionPin] = collections.OrderedDict()
        self._warm_flights: dict[tuple[str, str], _FleetWarmFlight] = {}
        self._async_warm_flights: dict[tuple[str, str], _AsyncWarmFlight] = {}
        self._probe_stop = threading.Event()
        self._probe_thread: threading.Thread | None = None

        # Telemetry counters.
        self._stats_lock = threading.Lock()
        self._stats: dict[str, int] = collections.Counter()

    @property
    def topology_epoch(self) -> int:
        with self._lock:
            return self._topology_epoch

    @property
    def total_healthy_slots(self) -> int:
        with self._lock:
            return sum(b.slots for b in self._backends.values() if b.is_routable)

    def backends(self) -> list[RouterBackend]:
        with self._lock:
            return [self._backends[nid] for nid in self._backend_order]

    def list_backends(self) -> list[RouterBackend]:
        """Public thread-safe accessor returning backends in deterministic registration order."""
        return self.backends()

    def backend_targets(self) -> dict[str, RouterBackend]:
        """Public thread-safe snapshot mapping ``node_id -> RouterBackend``."""
        with self._lock:
            return {nid: self._backends[nid] for nid in self._backend_order}

    def get_backend(self, node_id: str) -> RouterBackend | None:
        with self._lock:
            return self._backends.get(node_id)

    def get_pin(self, sticky_key: str) -> SessionPin | None:
        with self._lock:
            pin = self._pins.get(sticky_key)
            if pin is None:
                return None
            return SessionPin(
                session_key=pin.session_key,
                node_id=pin.node_id,
                pin_version=pin.pin_version,
                topology_epoch=pin.topology_epoch,
                created_at=pin.created_at,
                last_used_at=pin.last_used_at,
                prefix_sha256=pin.prefix_sha256,
            )

    def stats_snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            nodes = {
                nid: {
                    "url": b.url,
                    "slots": b.slots,
                    "inflight": b.inflight,
                    "waiting_warm": b.waiting_warm,
                    "recent_active_pins": self._recent_active_pin_count_locked(nid, now),
                    "health": b.health.value,
                    "supports_vision": bool(b.supports_vision),
                    "prefill_speed_factor": b.prefill_speed_factor,
                    "vram_resident_tokens": int(b.vram_resident_tokens or 0),
                    "profile_matched_by": b.profile_matched_by,
                    "perf": b.perf.to_dict(),
                    "consecutive_failures": b.consecutive_failures,
                    "consecutive_successes": b.consecutive_successes,
                    "total_routed": b.total_routed,
                    "total_failovers_out": b.total_failovers_out,
                    "total_failovers_in": b.total_failovers_in,
                    "warm_prefixes": len(b.warm_prefixes),
                }
                for nid, b in self._backends.items()
            }
            pin_count = len(self._pins)
            epoch = self._topology_epoch
            healthy_slots = sum(b.slots for b in self._backends.values() if b.is_routable)
        with self._stats_lock:
            counters = dict(self._stats)
        return {
            "topology_epoch": epoch,
            "healthy_slots": healthy_slots,
            "active_pins": pin_count,
            "bounded_load_factor": self.bounded_load_factor,
            "warm_wait_s": self.warm_wait_s,
            "cold_prefill_token_threshold": self.cold_prefill_token_threshold,
            "shared_prefix_zero_wait": self.shared_prefix_zero_wait,
            "warm_wait_min_tokens": self.warm_wait_min_tokens,
            "cold_proportional_fill": self.cold_proportional_fill,
            "cold_proportional_max_tokens": self.cold_proportional_max_tokens,
            "vision_fast_tier": self.vision_fast_tier,
            "vision_reserve_slots": self.vision_reserve_slots,
            "ect_enabled": self.ect_enabled,
            "ect_alpha": self.ect_alpha,
            "ect_migration_penalty_ms": self.ect_migration_penalty_ms,
            "ect_hol_weight": self.ect_hol_weight,
            "ect_hol_cap_ms": self.ect_hol_cap_ms,
            "fast_queue_fraction": self.fast_queue_fraction,
            "default_out_tokens": self.default_out_tokens,
            "pin_ttl_s": self.pin_ttl_s,
            "first_user_turn_sticky": self.first_user_turn_sticky,
            "active_pin_window_s": self.active_pin_window_s,
            "counters": counters,
            "nodes": nodes,
        }

    def _inc_stat(self, key: str, delta: int = 1) -> None:
        with self._stats_lock:
            self._stats[key] = self._stats.get(key, 0) + delta

    def _rebuild_ring_locked(self) -> None:
        pairs: list[tuple[int, str]] = []
        for nid in self._backend_order:
            b = self._backends[nid]
            if not b.is_routable:
                continue
            vnode_count = max(1, int(b.weight or b.slots) * max(1, int(b.vnode_scale)))
            for idx in range(vnode_count):
                pt = _ring_hash64(f"{nid}#vnode#{idx}")
                pairs.append((pt, nid))
        pairs.sort(key=lambda item: (item[0], item[1]))
        self._ring_points = [p[0] for p in pairs]
        self._ring_nodes = [p[1] for p in pairs]

    def _ring_preference_order_locked(self, key: str, *, exclude: set[str] | None = None) -> list[RouterBackend]:
        """Return healthy backends in clockwise CHBL ring order starting from ``hash(key)``."""
        if not self._ring_points:
            return []
        excl = exclude or set()
        h = _ring_hash64(key)
        idx = bisect.bisect_left(self._ring_points, h)
        n = len(self._ring_points)
        ordered: list[RouterBackend] = []
        seen: set[str] = set()
        for step in range(n):
            nid = self._ring_nodes[(idx + step) % n]
            if nid in seen or nid in excl:
                continue
            b = self._backends[nid]
            if b.is_routable:
                seen.add(nid)
                ordered.append(b)
                if len(seen) >= len(self._backends) - len(excl):
                    break
        return ordered

    def _cold_cap_locked(self, backend: RouterBackend, healthy: Sequence[RouterBackend]) -> int:
        """Compute Google CHBL weighted bounded-load cap for cold (unpinned) placement."""
        total_slots = sum(b.slots for b in healthy)
        if total_slots <= 0:
            return 0
        total_inflight_next = sum(b.inflight for b in healthy) + 1
        share = backend.slots / float(total_slots)
        raw_cap = int(math.ceil(self.bounded_load_factor * share * total_inflight_next))
        return min(int(backend.max_inflight or backend.slots), max(1, raw_cap))

    def _evict_expired_pins_locked(self, now: float) -> None:
        if self.pin_ttl_s > 0:
            cutoff = now - self.pin_ttl_s
            while self._pins:
                oldest_key, oldest_pin = next(iter(self._pins.items()))
                if oldest_pin.last_used_at < cutoff:
                    self._pins.pop(oldest_key, None)
                else:
                    break
        while len(self._pins) > self.pin_max_entries:
            self._pins.popitem(last=False)

    def _upsert_pin_locked(
        self,
        session_key: str,
        node_id: str,
        *,
        now: float,
        prefix_sha256: str = "",
    ) -> SessionPin:
        existing = self._pins.get(session_key)
        if existing is not None:
            if existing.node_id != node_id:
                existing.node_id = node_id
                existing.pin_version += 1
                existing.topology_epoch = self._topology_epoch
            existing.last_used_at = now
            if prefix_sha256:
                existing.prefix_sha256 = prefix_sha256
            self._pins.move_to_end(session_key)
            return existing
        pin = SessionPin(
            session_key=session_key,
            node_id=node_id,
            pin_version=1,
            topology_epoch=self._topology_epoch,
            created_at=now,
            last_used_at=now,
            prefix_sha256=prefix_sha256,
        )
        self._pins[session_key] = pin
        self._evict_expired_pins_locked(now)
        return pin

    def cas_repin_session(
        self,
        session_key: str,
        *,
        expected_node_id: str | None,
        new_node_id: str,
        expected_pin_version: int | None = None,
        prefix_sha256: str = "",
    ) -> tuple[bool, SessionPin]:
        """Atomic Compare-And-Swap session re-pinning for race-free failover & recovery.

        Succeeds if and only if the current pin matches ``expected_node_id`` (and
        ``expected_pin_version`` when provided), or if no pin exists when
        ``expected_node_id is None``. Returns ``(swapped, current_pin)``.
        """
        now = self._clock()
        with self._lock:
            if new_node_id not in self._backends:
                raise KeyError(f"unknown backend node_id: {new_node_id!r}")
            cur = self._pins.get(session_key)
            if cur is None:
                if expected_node_id is not None or (expected_pin_version is not None and expected_pin_version != 0):
                    # No existing pin matches the expected state: fail without mutating self._pins.
                    return False, SessionPin(
                        session_key=session_key,
                        node_id=expected_node_id or "",
                        pin_version=0,
                        topology_epoch=self._topology_epoch,
                        created_at=now,
                        last_used_at=now,
                        prefix_sha256=prefix_sha256,
                    )
                pin = SessionPin(
                    session_key=session_key,
                    node_id=new_node_id,
                    pin_version=1,
                    topology_epoch=self._topology_epoch,
                    created_at=now,
                    last_used_at=now,
                    prefix_sha256=prefix_sha256,
                )
                self._pins[session_key] = pin
                self._evict_expired_pins_locked(now)
                return True, SessionPin(**pin.__dict__)

            if expected_node_id is not None and cur.node_id != expected_node_id:
                return False, SessionPin(**cur.__dict__)
            if expected_pin_version is not None and cur.pin_version != expected_pin_version:
                return False, SessionPin(**cur.__dict__)

            old_node = cur.node_id
            cur.node_id = new_node_id
            cur.pin_version += 1
            cur.topology_epoch = self._topology_epoch
            cur.last_used_at = now
            if prefix_sha256:
                cur.prefix_sha256 = prefix_sha256
            self._pins.move_to_end(session_key)
            if old_node != new_node_id:
                if old_node in self._backends:
                    self._backends[old_node].total_failovers_out += 1
                    self._notify_node_waiters_locked(old_node, wake_all=True)
                self._backends[new_node_id].total_failovers_in += 1
                self._inc_stat("cas_repins")
            return True, SessionPin(**cur.__dict__)

    def _notify_node_waiters_locked(self, node_id: str, *, wake_all: bool = False) -> None:
        cond = self._node_conds.get(node_id)
        if cond is not None:
            if wake_all:
                cond.notify_all()
            else:
                cond.notify(1)
        q = self._async_waiters.get(node_id)
        if not q:
            return
        if wake_all:
            while q:
                loop, ev = q.popleft()
                try:
                    loop.call_soon_threadsafe(ev.set)
                except RuntimeError:
                    pass
        else:
            while q:
                loop, ev = q.popleft()
                if ev.is_set():
                    continue
                try:
                    loop.call_soon_threadsafe(ev.set)
                    break
                except RuntimeError:
                    continue

    def _transition_health_locked(self, backend: RouterBackend, new_state: NodeHealthState, *, reason: str = "") -> bool:
        if backend.health == new_state:
            return False
        prev = backend.health
        backend.health = new_state
        if new_state == NodeHealthState.OPEN:
            backend.opened_at = self._clock()
            backend.consecutive_successes = 0
        elif new_state == NodeHealthState.HEALTHY:
            backend.consecutive_failures = 0
            backend.last_error = ""
        if reason:
            backend.last_error = reason
        if (prev == NodeHealthState.HEALTHY) != (new_state == NodeHealthState.HEALTHY):
            self._topology_epoch += 1
            self._rebuild_ring_locked()
            self._inc_stat("topology_transitions")
        # Always wake sync & async warm-slot waiters on health drop.
        if new_state != NodeHealthState.HEALTHY:
            self._notify_node_waiters_locked(backend.node_id, wake_all=True)
        return True

    def mark_node_unhealthy(self, node_id: str, *, reason: str = "unhealthy") -> bool:
        """Immediately trip a node's circuit breaker to OPEN and wake all warm-slot waiters."""
        with self._lock:
            b = self._backends.get(node_id)
            if b is None:
                raise KeyError(f"unknown backend node_id: {node_id!r}")
            b.consecutive_failures = max(b.consecutive_failures + 1, self.failure_threshold)
            return self._transition_health_locked(b, NodeHealthState.OPEN, reason=reason)

    def drain_node(self, node_id: str, *, reason: str = "operator_drain") -> bool:
        """Gracefully pause/drain a worker node with zero 502s."""
        with self._lock:
            b = self._backends.get(node_id)
            if b is None:
                raise KeyError(f"unknown backend node_id: {node_id!r}")
            return self._transition_health_locked(b, NodeHealthState.DRAINING, reason=reason)

    def restore_node(self, node_id: str) -> bool:
        """Immediately restore a drained/paused node to HEALTHY (24 -> 36 re-expansion)."""
        with self._lock:
            b = self._backends.get(node_id)
            if b is None:
                raise KeyError(f"unknown backend node_id: {node_id!r}")
            b.consecutive_successes = self.recovery_successes
            return self._transition_health_locked(b, NodeHealthState.HEALTHY)

    def record_success(self, node_id: str) -> None:
        """Record a successful dispatch or health probe on ``node_id`` with hysteresis."""
        now = self._clock()
        with self._lock:
            b = self._backends.get(node_id)
            if b is None:
                return
            b.last_probe_at = now
            if b.health == NodeHealthState.DRAINING:
                return
            b.consecutive_failures = 0
            b.consecutive_successes += 1
            if b.health == NodeHealthState.OPEN:
                if (now - b.opened_at) >= self.open_cooldown_s:
                    if self.recovery_successes <= 1:
                        self._transition_health_locked(b, NodeHealthState.HEALTHY)
                    else:
                        self._transition_health_locked(b, NodeHealthState.HALF_OPEN)
            elif b.health == NodeHealthState.HALF_OPEN:
                if b.consecutive_successes >= self.recovery_successes:
                    self._transition_health_locked(b, NodeHealthState.HEALTHY)

    def record_failure(
        self,
        node_id: str,
        *,
        status_code: int | None = None,
        reason: str = "",
        trip_immediately: bool = False,
    ) -> bool:
        """Record a transport or 5xx failure; trips breaker to OPEN once threshold is met."""
        now = self._clock()
        with self._lock:
            b = self._backends.get(node_id)
            if b is None:
                return False
            b.last_probe_at = now
            b.consecutive_successes = 0
            b.consecutive_failures += 1
            err = reason or (f"http_{status_code}" if status_code is not None else "transport_error")
            b.last_error = err
            if b.health == NodeHealthState.DRAINING:
                return False
            if trip_immediately or b.health == NodeHealthState.HALF_OPEN or b.consecutive_failures >= self.failure_threshold:
                return self._transition_health_locked(b, NodeHealthState.OPEN, reason=err)
            return False

    def probe_node(
        self,
        node_id: str,
        *,
        probe_fn: Callable[[RouterBackend], bool] | None = None,
        timeout_s: float = 1.5,
    ) -> bool:
        """Run one active health check against ``node_id`` and update circuit breaker state."""
        b = self.get_backend(node_id)
        if b is None:
            raise KeyError(f"unknown backend node_id: {node_id!r}")
        if b.health == NodeHealthState.DRAINING:
            return False

        def _default_http_probe(target: RouterBackend) -> bool:
            req = urllib.request.Request(f"{target.url}{target.health_path}", method="GET")
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    status_ok = 200 <= int(resp.status) < 400
                    if status_ok:
                        try:
                            raw = resp.read(_MAX_HTTP_RESPONSE_BYTES)
                            if raw:
                                parsed = json.loads(raw.decode("utf-8", errors="replace"))
                                if isinstance(parsed, Mapping):
                                    self.update_backend_cache_snapshot(target.node_id, parsed)
                        except Exception:
                            pass
                    return status_ok
            except Exception:
                return False

        fn = probe_fn or _default_http_probe
        ok = False
        err_msg = ""
        try:
            ok = bool(fn(b))
        except Exception as exc:
            ok = False
            err_msg = f"{type(exc).__name__}: {exc}"

        if ok:
            self.record_success(node_id)
            return True
        self.record_failure(node_id, reason=err_msg or "health_probe_failed")
        return False

    def probe_all(
        self,
        *,
        probe_fn: Callable[[RouterBackend], bool] | None = None,
        timeout_s: float = 1.5,
    ) -> dict[str, bool]:
        """Probe all non-draining backends and return ``{node_id: ok}``."""
        results: dict[str, bool] = {}
        for b in self.backends():
            if b.health == NodeHealthState.DRAINING:
                results[b.node_id] = False
                continue
            results[b.node_id] = self.probe_node(b.node_id, probe_fn=probe_fn, timeout_s=timeout_s)
        return results

    def start_health_probes(
        self,
        *,
        interval_s: float = 2.0,
        timeout_s: float = 1.5,
        probe_fn: Callable[[RouterBackend], bool] | None = None,
    ) -> None:
        """Start an optional background health-probe daemon thread."""
        with self._lock:
            if self._probe_thread is not None and self._probe_thread.is_alive():
                return
            self._probe_stop.clear()

            def _loop() -> None:
                while not self._probe_stop.wait(max(0.05, float(interval_s))):
                    try:
                        self.probe_all(probe_fn=probe_fn, timeout_s=timeout_s)
                    except Exception:  # pragma: no cover
                        logger.debug("health probe iteration failed", exc_info=True)

            t = threading.Thread(target=_loop, name="strata-chbl-health-probe", daemon=True)
            self._probe_thread = t
            t.start()

    def stop_health_probes(self, timeout_s: float = 2.0) -> None:
        self._probe_stop.set()
        t = self._probe_thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)
        self._probe_thread = None

    def _release_slot(self, node_id: str) -> None:
        with self._lock:
            b = self._backends.get(node_id)
            if b is None:
                return
            if b.inflight > 0:
                b.inflight -= 1
            self._notify_node_waiters_locked(node_id, wake_all=False)

    def _effective_warm_wait_locked(
        self,
        sk: StickyKeyResult,
        est_tok: int,
        base_wait: float,
        pinned_node_id: str,
        excl: set[str],
    ) -> float:
        """Compute effective warm-slot wait duration, bypassing wait when a healthy peer has free
        physical capacity and shared-prefix zero-wait or short-prompt ROI gating applies."""
        if base_wait <= 0.0:
            return 0.0
        has_free_alt = any(
            b.is_routable
            and b.node_id != pinned_node_id
            and b.node_id not in excl
            and b.inflight < (b.max_inflight or b.slots)
            for b in self._backends.values()
        )
        if not has_free_alt:
            return base_wait
        if self.shared_prefix_zero_wait and sk.source in ("prefix_sha256", "content_sha256"):
            self._inc_stat("shared_prefix_zero_wait_bypasses")
            return 0.0
        if self.warm_wait_min_tokens > 0 and est_tok < self.warm_wait_min_tokens:
            self._inc_stat("short_prompt_zero_wait_bypasses")
            return 0.0
        return base_wait

    def update_backend_cache_snapshot(
        self,
        node_id: str,
        health_payload: Mapping[str, Any] | None,
        *,
        now: float | None = None,
    ) -> CacheSnapshot | None:
        """Ingest `/health` `cache_digest` + `cache_tier_digests` + `evicted_keys` into a lock-free `CacheSnapshot`."""
        if not isinstance(health_payload, Mapping):
            return None
        raw_combined = bloom256_decode(health_payload.get("cache_digest"))
        tiers = health_payload.get("cache_tier_digests")
        raw_l1 = bloom256_decode(tiers.get("l1")) if isinstance(tiers, Mapping) else b""
        raw_l2 = bloom256_decode(tiers.get("l2")) if isinstance(tiers, Mapping) else b""
        raw_l3 = bloom256_decode(tiers.get("l3")) if isinstance(tiers, Mapping) else b""
        raw_ev = health_payload.get("evicted_keys")
        ev_list: list[str] = []
        if isinstance(raw_ev, (list, tuple, set, frozenset)):
            ev_list = [str(x).strip() for x in raw_ev if x and str(x).strip() and str(x).strip() != "none"]
        elif isinstance(raw_ev, str) and raw_ev.strip() and raw_ev.strip() != "none":
            ev_list = [x.strip() for x in raw_ev.split(",") if x.strip()]
        if not (raw_combined or raw_l1 or raw_l2 or raw_l3 or ev_list):
            return None

        ts = self._clock() if now is None else float(now)
        snap = CacheSnapshot(
            epoch=int(health_payload.get("cache_epoch") or 0),
            updated_at=ts,
            compat_key=str(health_payload.get("compat_key") or "").strip(),
            combined_bloom=raw_combined,
            l1_bloom=raw_l1,
            l2_bloom=raw_l2,
            l3_bloom=raw_l3,
            evicted_keys=frozenset(ev_list),
        )
        with self._lock:
            b = self._backends.get(node_id)
            if b is None:
                return None
            b.cache_snapshot = snap
            if snap.evicted_keys:
                for ek in snap.evicted_keys:
                    b.warm_prefixes.pop(ek, None)
                    for cand_k in (ek, f"hdr:{ek}", f"pck:{ek}", f"pfx:{ek}"):
                        pin = self._pins.get(cand_k)
                        if pin is not None and pin.node_id == node_id:
                            if not (snap.l3_bloom and bloom256_contains(snap.l3_bloom, ek)):
                                self._pins.pop(cand_k, None)
        self._inc_stat("cache_snapshot_updates")
        return snap

    def backend_cache_tier(
        self,
        node_id: str,
        sticky_key: str = "",
        prefix_sha256: str = "",
        *,
        now: float | None = None,
    ) -> str:
        b = self._backends.get(node_id)
        if b is None:
            return "COLD"
        ts = self._clock() if now is None else float(now)
        return b.cache_snapshot.classify_tier(
            _probe_keys_for_request(sticky_key, prefix_sha256),
            now=ts,
            max_age_s=DEFAULT_CACHE_SNAPSHOT_TTL_S,
        )

    def record_perf(
        self,
        node_id: str,
        *,
        pf_tok_s: float | None = None,
        dec_tok_s_agg: float | None = None,
        dec_tok_s_c1: float | None = None,
        vit_ms_per_img: float | None = None,
        queue_wait_ms: float | None = None,
        alpha: float | None = None,
    ) -> NodePerfState | None:
        """Update live EWMA telemetry for ``node_id`` under router lock."""
        with self._lock:
            b = self._backends.get(node_id)
            if b is None:
                return None
            b.perf.update_ewma(
                alpha=self.ect_alpha if alpha is None else alpha,
                pf_tok_s=pf_tok_s,
                dec_tok_s_agg=dec_tok_s_agg,
                dec_tok_s_c1=dec_tok_s_c1,
                vit_ms_per_img=vit_ms_per_img,
                queue_wait_ms=queue_wait_ms,
            )
            return NodePerfState(**b.perf.__dict__)

    def observe_lease_perf(
        self,
        lease: RouteLease,
        *,
        ok: bool = True,
        t_start: float,
        t_first: float | None = None,
        t_end: float | None = None,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        active_slots: float = 1.0,
        has_vision: bool = False,
        image_count: int = 0,
    ) -> NodePerfState | None:
        """Dual-anchor Roofline EWMA update from completed request timings with cold-only prefill gating."""
        if not ok:
            return None
        now = self._clock() if t_end is None else float(t_end)
        ttft_s = max(0.0, float(t_first) - float(t_start)) if t_first is not None else max(0.0, now - float(t_start))
        dec_s = max(0.0, now - float(t_first)) if t_first is not None else 0.0
        pf_obs: float | None = None
        dec_agg_obs: float | None = None
        dec_c1_obs: float | None = None
        vit_obs: float | None = None

        route_reason = str(getattr(lease.decision, "reason", "") or "")
        is_warm_reason = route_reason.startswith("pinned_warm") or route_reason.startswith("ect_cache_") or route_reason.startswith("cache_digest_")
        cold_delta = max(0, int(prompt_tokens) - max(0, int(cached_tokens)))
        if has_vision and image_count >= 1 and ttft_s >= 0.02:
            vit_obs = min(60000.0, max(5.0, (ttft_s * 1000.0) / float(image_count)))
        elif (
            t_first is not None
            and not is_warm_reason
            and cold_delta >= 4096
            and (prompt_tokens <= 0 or cached_tokens <= 0.10 * prompt_tokens)
            and ttft_s >= 0.05
        ):
            pf_obs = min(250000.0, max(200.0, float(cold_delta) / ttft_s))

        slots_f = float(max(1, int(lease.backend.slots or 1)))
        eff_slots_f = max(1.0, min(slots_f, float(active_slots or 1.0)))
        if completion_tokens >= 32 and dec_s >= 0.15 and eff_slots_f <= 1.5:
            dec_c1_obs = min(2000.0, max(5.0, float(completion_tokens) / dec_s))
        min_sat_slots = max(min(4.0, slots_f), 0.60 * slots_f)
        if completion_tokens >= 32 and dec_s >= 0.10 and eff_slots_f >= min_sat_slots:
            dec_agg_obs = min(50000.0, max(10.0, (float(completion_tokens) / dec_s) * eff_slots_f))

        if pf_obs is None and dec_agg_obs is None and dec_c1_obs is None and vit_obs is None:
            return None
        return self.record_perf(
            lease.backend.node_id,
            pf_tok_s=pf_obs,
            dec_tok_s_agg=dec_agg_obs,
            dec_tok_s_c1=dec_c1_obs,
            vit_ms_per_img=vit_obs,
        )

    def _recent_active_pin_count_locked(self, node_id: str, now: float) -> int:
        """Count distinct pins touched on ``node_id`` within ``active_pin_window_s``."""
        win = self.active_pin_window_s
        if win <= 0.0 or not self._pins:
            return 0
        cutoff = now - win
        count = 0
        for pin in reversed(self._pins.values()):
            if pin.last_used_at < cutoff:
                break
            if pin.node_id == node_id:
                count += 1
        return count

    def _cold_effective_occupancy_locked(self, backend: RouterBackend, now: float) -> int:
        if self.active_pin_window_s <= 0.0:
            return backend.inflight
        return max(backend.inflight, self._recent_active_pin_count_locked(backend.node_id, now))

    def _has_free_physical_peer_locked(
        self,
        node_id: str,
        *,
        exclude: set[str] | None = None,
        now: float | None = None,
        use_active_pins: bool = False,
    ) -> bool:
        excl = exclude or set()
        eff_now = self._clock() if (use_active_pins and now is None) else (now or 0.0)
        for b in self._backends.values():
            if not b.is_routable or b.node_id == node_id or b.node_id in excl:
                continue
            occ = self._cold_effective_occupancy_locked(b, eff_now) if use_active_pins else b.inflight
            if occ < int(b.max_inflight or b.slots):
                return True
        return False

    def _vision_reserve_for_locked(
        self,
        backend: RouterBackend,
        healthy: Sequence[RouterBackend],
        *,
        has_vision: bool,
        exclude: set[str] | None = None,
        now: float | None = None,
        use_active_pins: bool = False,
    ) -> int:
        """Soft-degrading vision reserve on the fast tier; yields to 0 once peers saturate."""
        if has_vision or self.vision_reserve_slots <= 0 or not self.vision_fast_tier or not backend.supports_vision:
            return 0
        phys = int(backend.max_inflight or backend.slots)
        if phys <= self.vision_reserve_slots or len(healthy) < 2:
            return 0
        max_speed = max(b.prefill_speed_factor for b in healthy)
        min_speed = min(b.prefill_speed_factor for b in healthy)
        is_fast = backend.prefill_speed_factor >= max_speed - 1e-6 and (
            max_speed > min_speed + 1e-6
            or any(not b.supports_vision for b in healthy if b.node_id != backend.node_id)
        )
        if not is_fast or not self._has_free_physical_peer_locked(
            backend.node_id, exclude=exclude, now=now, use_active_pins=use_active_pins
        ):
            return 0
        return min(self.vision_reserve_slots, phys - 1)

    def _placement_cap_locked(
        self,
        backend: RouterBackend,
        healthy: Sequence[RouterBackend],
        *,
        has_vision: bool = False,
        exclude: set[str] | None = None,
        now: float | None = None,
        use_active_pins: bool = False,
    ) -> int:
        phys = int(backend.max_inflight or backend.slots)
        reserve = self._vision_reserve_for_locked(
            backend,
            healthy,
            has_vision=has_vision,
            exclude=exclude,
            now=now,
            use_active_pins=use_active_pins,
        )
        return max(1, phys - reserve)

    def _tiered_restore_cost_ms(
        self,
        backend: RouterBackend,
        tier: str,
        estimated_tokens: int,
    ) -> float:
        toks = max(0, int(estimated_tokens))
        est_pf_tok_s = max(1.0, float(backend.perf.pf_tok_s))
        cold_pf_ms = 1000.0 * (toks / est_pf_tok_s)
        if tier == "L1":
            return 0.0
        if tier == "L2":
            return min(cold_pf_ms, DEFAULT_ECT_L2_BASE_MS + toks * DEFAULT_ECT_L2_MS_PER_TOK)
        if tier == "L3":
            return min(cold_pf_ms, DEFAULT_ECT_L3_BASE_MS + toks * DEFAULT_ECT_L3_MS_PER_TOK)
        return cold_pf_ms

    def _ect_cost_ms_locked(
        self,
        backend: RouterBackend,
        *,
        cold_tokens: int,
        out_tokens: int,
        image_count: int,
        is_unpinned: bool,
        prefix_sha256: str,
        now: float,
        sticky_key: str = "",
    ) -> float:
        p = backend.perf
        toks = max(0, int(cold_tokens))
        tier = backend.cache_snapshot.classify_tier(
            _probe_keys_for_request(sticky_key, prefix_sha256),
            now=now,
            max_age_s=DEFAULT_CACHE_SNAPSHOT_TTL_S,
        )
        pf_ms = self._tiered_restore_cost_ms(backend, tier, toks)
        cache_hit = tier != "COLD"
        vit_ms = max(0, int(image_count)) * max(0.0, p.vit_ms_per_img)
        dec_rate = p.dec_slot_rate(backend.inflight + 1)
        if backend.vram_resident_tokens > 0 and toks > backend.vram_resident_tokens:
            vram_frac = float(backend.vram_resident_tokens) / float(toks)
            dec_rate = max(1e-3, dec_rate * max(0.25, vram_frac * vram_frac))
        dec_ms = 1000.0 * (max(0, int(out_tokens)) / dec_rate)
        warm_hit = False
        if prefix_sha256:
            ts = backend.warm_prefixes.get(prefix_sha256)
            if ts is not None and (now - ts) < self.warm_cache_ttl_s:
                warm_hit = True
        mig_ms = self.ect_migration_penalty_ms if (is_unpinned and not warm_hit and not cache_hit) else 0.0
        hol_tax_ms = 0.0
        if self.ect_hol_weight > 0.0 and self.ect_hol_cap_ms > 0.0 and backend.inflight > 0:
            admit_ms = pf_ms + vit_ms
            if admit_ms > 0.0:
                hol_tax_ms = min(self.ect_hol_cap_ms, self.ect_hol_weight * float(backend.inflight) * admit_ms)
        return max(0.0, p.queue_wait_ms) + pf_ms + vit_ms + dec_ms + mig_ms + hol_tax_ms

    def ect_cost_ms(
        self,
        node_id: str,
        *,
        cold_tokens: int,
        out_tokens: int | None = None,
        image_count: int = 0,
        is_unpinned: bool = True,
        prefix_sha256: str = "",
        sticky_key: str = "",
    ) -> float:
        """Public thread-safe Roofline-ECT cost estimate in milliseconds for ``node_id``."""
        with self._lock:
            b = self._backends.get(node_id)
            if b is None:
                raise KeyError(f"unknown backend node_id: {node_id!r}")
            eff_out = self.default_out_tokens if out_tokens is None else max(0, int(out_tokens))
            return self._ect_cost_ms_locked(
                b,
                cold_tokens=cold_tokens,
                out_tokens=eff_out,
                image_count=image_count,
                is_unpinned=is_unpinned,
                prefix_sha256=prefix_sha256,
                now=self._clock(),
                sticky_key=sticky_key,
            )

    def _pick_alternate_locked(
        self,
        sticky_key: str,
        *,
        exclude: set[str],
        prefer_fast_prefill: bool,
        allow_over_cold_cap: bool = True,
        cold_proportional: bool = False,
        fast_reason: str = "cold_prefill_fast_tier",
        prefix_sha256: str = "",
        estimated_tokens: int = 0,
        out_tokens: int | None = None,
        has_vision: bool = False,
        image_count: int = 0,
        use_ect: bool = False,
        is_background: bool = False,
    ) -> tuple[RouterBackend | None, str]:
        """Select the best healthy alternate node respecting live L1/L2/L3 cache digests, priority lanes, Roofline-ECT, and CHBL."""
        healthy = [b for b in self._backends.values() if b.is_routable and b.node_id not in exclude]
        if not healthy:
            return None, ""

        all_healthy = [b for b in self._backends.values() if b.is_routable]
        now_sel = self._clock()
        probe_keys = _probe_keys_for_request(sticky_key, prefix_sha256)
        cache_hits: list[tuple[float, int, RouterBackend, str]] = []
        if fast_reason != "vision_fast_tier" and not has_vision:
            for cand in healthy:
                if cand.inflight >= self._placement_cap_locked(cand, all_healthy, has_vision=False, exclude=exclude):
                    continue
                tier = cand.cache_snapshot.classify_tier(
                    probe_keys, now=now_sel, max_age_s=DEFAULT_CACHE_SNAPSHOT_TTL_S
                )
                if tier != "COLD":
                    cost = self._tiered_restore_cost_ms(cand, tier, estimated_tokens)
                    cache_hits.append((cost, cand.inflight, cand, tier))
        if cache_hits and not (use_ect and self.ect_enabled):
            cache_hits.sort(key=lambda item: (item[0], item[1], item[2].node_id))
            best_cand, best_tier = cache_hits[0][2], cache_hits[0][3]
            return best_cand, f"cache_digest_{best_tier.lower()}"

        if is_background and not has_vision and not prefer_fast_prefill and not cache_hits and len(healthy) >= 2:
            max_speed = max(b.prefill_speed_factor for b in healthy)
            min_speed = min(b.prefill_speed_factor for b in healthy)
            if max_speed > min_speed + 1e-6:
                sec_cands = [
                    b
                    for b in healthy
                    if b.prefill_speed_factor < max_speed - 1e-6
                    and b.inflight < self._placement_cap_locked(b, all_healthy, has_vision=False, exclude=exclude)
                ]
                if sec_cands:
                    best_sec = min(sec_cands, key=lambda b: (b.inflight / float(b.max_inflight or b.slots), b.inflight, b.node_id))
                    return best_sec, "background_secondary_tier"

        if prefer_fast_prefill and not (cache_hits and use_ect and self.ect_enabled):
            fast_sorted = sorted(
                healthy,
                key=lambda b: (-b.prefill_speed_factor, b.inflight / float(b.max_inflight or b.slots), b.node_id),
            )
            top_speed = fast_sorted[0].prefill_speed_factor
            max_cfg_speed = max(b.prefill_speed_factor for b in self._backends.values())
            tier_healthy = (fast_reason != "vision_fast_tier") or (top_speed >= max_cfg_speed - 1e-6)
            if tier_healthy:
                fast_tier = [b for b in fast_sorted if b.prefill_speed_factor >= top_speed - 1e-6]
                is_vis_fast = has_vision or fast_reason == "vision_fast_tier"
                use_pin_occ = (not is_vis_fast) and self.active_pin_window_s > 0.0
                for cand in fast_tier:
                    occ = self._cold_effective_occupancy_locked(cand, now_sel) if use_pin_occ else cand.inflight
                    if occ < self._placement_cap_locked(
                        cand,
                        all_healthy,
                        has_vision=is_vis_fast,
                        exclude=exclude,
                        now=now_sel,
                        use_active_pins=use_pin_occ,
                    ):
                        return cand, fast_reason

        ring_order = self._ring_preference_order_locked(sticky_key, exclude=exclude)
        if not ring_order:
            ring_order = healthy

        if use_ect and self.ect_enabled:
            eff_out = self.default_out_tokens if out_tokens is None else max(0, int(out_tokens))
            pin_avail = (
                [
                    (idx, cand)
                    for idx, cand in enumerate(ring_order)
                    if self._cold_effective_occupancy_locked(cand, now_sel) < self._placement_cap_locked(
                        cand,
                        all_healthy,
                        has_vision=has_vision,
                        exclude=exclude,
                        now=now_sel,
                        use_active_pins=True,
                    )
                ]
                if self.active_pin_window_s > 0.0
                else []
            )
            phys_avail = pin_avail or [
                (idx, cand)
                for idx, cand in enumerate(ring_order)
                if cand.inflight < self._placement_cap_locked(cand, all_healthy, has_vision=has_vision, exclude=exclude)
            ]
            pool = phys_avail if phys_avail else list(enumerate(ring_order))
            _, best = min(
                pool,
                key=lambda item: (
                    self._ect_cost_ms_locked(
                        item[1],
                        cold_tokens=estimated_tokens,
                        out_tokens=eff_out,
                        image_count=image_count,
                        is_unpinned=True,
                        prefix_sha256=prefix_sha256,
                        now=now_sel,
                        sticky_key=sticky_key,
                    ),
                    item[0],
                    item[1].node_id,
                ),
            )
            hit_tier = best.cache_snapshot.classify_tier(probe_keys, now=now_sel, max_age_s=DEFAULT_CACHE_SNAPSHOT_TTL_S)
            if hit_tier != "COLD":
                return best, f"ect_cache_{hit_tier.lower()}"
            return best, "ect_primary"

        if cold_proportional:
            free_cands = [
                (idx, cand)
                for idx, cand in enumerate(ring_order)
                if cand.inflight < self._placement_cap_locked(cand, all_healthy, has_vision=has_vision, exclude=exclude)
            ]
            if free_cands:
                _, best = min(
                    free_cands,
                    key=lambda item: (
                        item[1].inflight / float(item[1].max_inflight or item[1].slots),
                        item[1].inflight,
                        item[0],
                    ),
                )
                return best, "chbl_cold_proportional"

        # Pass 1: Respect Google CHBL bounded load cap.
        for idx, cand in enumerate(ring_order):
            cap = min(
                self._cold_cap_locked(cand, all_healthy),
                self._placement_cap_locked(cand, all_healthy, has_vision=has_vision, exclude=exclude),
            )
            if cand.inflight < cap:
                reason = "chbl_primary" if idx == 0 else "chbl_bounded_overflow"
                return cand, reason

        if not allow_over_cold_cap:
            return None, ""

        # Pass 2: Any backend with a free physical slot (preferring clockwise ring order).
        for idx, cand in enumerate(ring_order):
            if cand.inflight < self._placement_cap_locked(cand, all_healthy, has_vision=has_vision, exclude=exclude):
                reason = "chbl_primary" if idx == 0 else "chbl_bounded_overflow"
                return cand, reason

        # Pass 3: All physical slots saturated; pick least-loaded relative to slot capacity.
        least = min(ring_order, key=lambda b: (b.inflight / float(b.max_inflight or b.slots), b.inflight, b.node_id))
        return least, "chbl_saturated_least_loaded"

    def acquire(
        self,
        headers: Any = None,
        body: Mapping[str, Any] | None = None,
        *,
        exclude_nodes: Sequence[str] | None = None,
        warm_wait_s: float | None = None,
        failover_from: str | None = None,
        estimated_tokens: int | None = None,
        has_vision: bool | None = None,
        image_count: int = 0,
        output_tokens: int | None = None,
    ) -> RouteLease:
        """Select a backend node and acquire a tracked slot lease (sync, thread-safe)."""
        sk = extract_sticky_routing_key(headers, body, first_user_turn_sticky=self.first_user_turn_sticky)
        est_tok = estimate_prompt_tokens(body, headers) if estimated_tokens is None else max(0, int(estimated_tokens))
        is_background = _header_lookup(headers, PRIORITY_HEADERS).lower() in BACKGROUND_PRIORITY_VALUES
        excl = set(exclude_nodes or ())
        base_wait = self.warm_wait_s if warm_wait_s is None else max(0.0, float(warm_wait_s))
        is_large_cold = est_tok > self.cold_prefill_token_threshold
        is_vision_req = (
            bool(has_vision)
            if has_vision is not None
            else detect_vision_payload(body, headers)
        )
        is_vision_fast = bool(self.vision_fast_tier and is_vision_req)

        start_t = self._clock()
        with self._lock:
            now = start_t
            self._evict_expired_pins_locked(now)
            pin = self._pins.get(sk.sticky_key)
            if is_vision_req:
                for b in self._backends.values():
                    if not b.supports_vision:
                        excl.add(b.node_id)

            # Case 1: Session already has a pin.
            if pin is not None and pin.node_id not in excl:
                pinned_node = self._backends.get(pin.node_id)
                if pinned_node is not None and pinned_node.is_routable:
                    cap = pinned_node.max_inflight or pinned_node.slots
                    if pinned_node.inflight < cap:
                        pinned_node.inflight += 1
                        pinned_node.total_routed += 1
                        pin.last_used_at = now
                        self._pins.move_to_end(sk.sticky_key)
                        self._inc_stat("pinned_warm_hits")
                        dec = RouteDecision(
                            backend=pinned_node,
                            sticky_key=sk.sticky_key,
                            sticky_source=sk.source,
                            prefix_sha256=sk.prefix_sha256,
                            reason="pinned_warm",
                            estimated_tokens=est_tok,
                            waited_s=0.0,
                            pin_version=pin.pin_version,
                            topology_epoch=self._topology_epoch,
                            failover_from=failover_from,
                        )
                        return RouteLease(self, dec)

                    eff_wait = self._effective_warm_wait_locked(sk, est_tok, base_wait, pinned_node.node_id, excl)

                    # Short warm-slot wait queue instead of jumping cold across nodes!
                    if eff_wait > 0.0:
                        cond = self._node_conds[pinned_node.node_id]
                        deadline = now + eff_wait
                        pinned_node.waiting_warm += 1
                        try:
                            while pinned_node.is_routable and pinned_node.inflight >= cap:
                                rem = deadline - self._clock()
                                if rem <= 0.0:
                                    break
                                cond.wait(timeout=rem)
                        finally:
                            pinned_node.waiting_warm = max(0, pinned_node.waiting_warm - 1)

                        now = self._clock()
                        cur_pin = self._pins.get(sk.sticky_key)
                        if cur_pin is not None and cur_pin.node_id != pinned_node.node_id:
                            # CAS-repinned to another node while waiting: follow the updated pin!
                            new_node = self._backends.get(cur_pin.node_id)
                            if new_node is not None and new_node.is_routable:
                                cur_pin.last_used_at = now
                                self._pins.move_to_end(sk.sticky_key)
                                new_node.inflight += 1
                                new_node.total_routed += 1
                                self._inc_stat("pinned_warm_waited_hits")
                                dec = RouteDecision(
                                    backend=new_node,
                                    sticky_key=sk.sticky_key,
                                    sticky_source=sk.source,
                                    prefix_sha256=sk.prefix_sha256,
                                    reason="pinned_warm_waited",
                                    estimated_tokens=est_tok,
                                    waited_s=max(0.0, now - start_t),
                                    pin_version=cur_pin.pin_version,
                                    topology_epoch=self._topology_epoch,
                                    failover_from=failover_from,
                                )
                                return RouteLease(self, dec)
                            pin = cur_pin
                            excl.add(cur_pin.node_id)
                            failover_from = failover_from or cur_pin.node_id
                        else:
                            if pinned_node.is_routable and pinned_node.inflight < cap:
                                if cur_pin is None:
                                    cur_pin = self._upsert_pin_locked(
                                        sk.sticky_key,
                                        pinned_node.node_id,
                                        now=now,
                                        prefix_sha256=sk.prefix_sha256,
                                    )
                                else:
                                    cur_pin.last_used_at = now
                                    self._pins.move_to_end(sk.sticky_key)
                                pinned_node.inflight += 1
                                pinned_node.total_routed += 1
                                self._inc_stat("pinned_warm_waited_hits")
                                dec = RouteDecision(
                                    backend=pinned_node,
                                    sticky_key=sk.sticky_key,
                                    sticky_source=sk.source,
                                    prefix_sha256=sk.prefix_sha256,
                                    reason="pinned_warm_waited",
                                    estimated_tokens=est_tok,
                                    waited_s=max(0.0, now - start_t),
                                    pin_version=cur_pin.pin_version,
                                    topology_epoch=self._topology_epoch,
                                    failover_from=failover_from,
                                )
                                return RouteLease(self, dec)

                            # Either warm wait timed out while still full, or pinned_node died mid-wait!
                            if not pinned_node.is_routable:
                                excl.add(pinned_node.node_id)
                                failover_from = failover_from or pinned_node.node_id
                            else:
                                # Spill over cleanly to another healthy node with capacity.
                                alt_excl = set(excl)
                                alt_excl.add(pinned_node.node_id)
                                alt, _ = self._pick_alternate_locked(
                                    sk.sticky_key,
                                    exclude=alt_excl,
                                    prefer_fast_prefill=False,
                                    allow_over_cold_cap=True,
                                )
                                if alt is not None and alt.inflight < (alt.max_inflight or alt.slots):
                                    alt.inflight += 1
                                    alt.total_routed += 1
                                    self._inc_stat("pinned_spillovers")
                                    eff_pin_ver = cur_pin.pin_version if cur_pin is not None else pin.pin_version
                                    dec = RouteDecision(
                                        backend=alt,
                                        sticky_key=sk.sticky_key,
                                        sticky_source=sk.source,
                                        prefix_sha256=sk.prefix_sha256,
                                        reason="pinned_spillover",
                                        estimated_tokens=est_tok,
                                        waited_s=max(0.0, self._clock() - start_t),
                                        pin_version=eff_pin_ver,
                                        topology_epoch=self._topology_epoch,
                                        failover_from=failover_from,
                                    )
                                    return RouteLease(self, dec)
                                # Alternate also full: keep on pinned node rather than cold jump.
                                now = self._clock()
                                if cur_pin is None:
                                    cur_pin = self._upsert_pin_locked(
                                        sk.sticky_key,
                                        pinned_node.node_id,
                                        now=now,
                                        prefix_sha256=sk.prefix_sha256,
                                    )
                                else:
                                    cur_pin.last_used_at = now
                                    self._pins.move_to_end(sk.sticky_key)
                                pinned_node.inflight += 1
                                pinned_node.total_routed += 1
                                self._inc_stat("pinned_warm_hits")
                                dec = RouteDecision(
                                    backend=pinned_node,
                                    sticky_key=sk.sticky_key,
                                    sticky_source=sk.source,
                                    prefix_sha256=sk.prefix_sha256,
                                    reason="pinned_warm_waited",
                                    estimated_tokens=est_tok,
                                    waited_s=max(0.0, now - start_t),
                                    pin_version=cur_pin.pin_version,
                                    topology_epoch=self._topology_epoch,
                                    failover_from=failover_from,
                                )
                                return RouteLease(self, dec)
                    else:
                        # eff_wait <= 0.0 and pinned node is full: follow same failover/spillover rules.
                        alt_excl = set(excl)
                        alt_excl.add(pinned_node.node_id)
                        alt, _ = self._pick_alternate_locked(
                            sk.sticky_key,
                            exclude=alt_excl,
                            prefer_fast_prefill=False,
                            allow_over_cold_cap=True,
                        )
                        if alt is not None and alt.inflight < (alt.max_inflight or alt.slots):
                            alt.inflight += 1
                            alt.total_routed += 1
                            self._inc_stat("pinned_spillovers")
                            dec = RouteDecision(
                                backend=alt,
                                sticky_key=sk.sticky_key,
                                sticky_source=sk.source,
                                prefix_sha256=sk.prefix_sha256,
                                reason="pinned_spillover",
                                estimated_tokens=est_tok,
                                waited_s=0.0,
                                pin_version=pin.pin_version,
                                topology_epoch=self._topology_epoch,
                                failover_from=failover_from,
                            )
                            return RouteLease(self, dec)
                        pin.last_used_at = self._clock()
                        self._pins.move_to_end(sk.sticky_key)
                        pinned_node.inflight += 1
                        pinned_node.total_routed += 1
                        self._inc_stat("pinned_warm_hits")
                        dec = RouteDecision(
                            backend=pinned_node,
                            sticky_key=sk.sticky_key,
                            sticky_source=sk.source,
                            prefix_sha256=sk.prefix_sha256,
                            reason="pinned_warm_waited",
                            estimated_tokens=est_tok,
                            waited_s=0.0,
                            pin_version=pin.pin_version,
                            topology_epoch=self._topology_epoch,
                            failover_from=failover_from,
                        )
                        return RouteLease(self, dec)
                else:
                    # Pinned node is unhealthy/draining -> CAS Re-pin failover!
                    excl.add(pin.node_id)
                    failover_from = failover_from or pin.node_id

            # Case 2: Failover re-pin for previously pinned unhealthy/excluded session, or fresh cold session.
            if is_vision_req:
                for b in self._backends.values():
                    if not b.supports_vision:
                        excl.add(b.node_id)
            prefer_fast = bool((is_large_cold or is_vision_fast) and pin is None)
            fast_reason = "vision_fast_tier" if is_vision_fast else "cold_prefill_fast_tier"
            use_cold_prop = bool(
                self.cold_proportional_fill
                and not self.ect_enabled
                and pin is None
                and not prefer_fast
                and est_tok < self.cold_proportional_max_tokens
            )
            chosen, reason = self._pick_alternate_locked(
                sk.sticky_key,
                exclude=excl,
                prefer_fast_prefill=prefer_fast,
                allow_over_cold_cap=True,
                cold_proportional=use_cold_prop,
                fast_reason=fast_reason,
                prefix_sha256=sk.prefix_sha256,
                estimated_tokens=est_tok,
                out_tokens=output_tokens,
                has_vision=is_vision_req,
                image_count=max(int(image_count), 1 if is_vision_req else 0),
                use_ect=bool(pin is None and self.ect_enabled),
                is_background=bool(pin is None and is_background),
            )
            if chosen is None:
                raise NoHealthyBackendError("no healthy backend nodes available in CHBLRouter")

            now = self._clock()
            if pin is not None:
                _, updated_pin = self.cas_repin_session(
                    sk.sticky_key,
                    expected_node_id=pin.node_id,
                    new_node_id=chosen.node_id,
                    expected_pin_version=pin.pin_version,
                    prefix_sha256=sk.prefix_sha256,
                )
                pin_ver = updated_pin.pin_version
                if failover_from:
                    reason = "cas_repin_failover"
            else:
                new_pin = self._upsert_pin_locked(
                    sk.sticky_key,
                    chosen.node_id,
                    now=now,
                    prefix_sha256=sk.prefix_sha256,
                )
                pin_ver = new_pin.pin_version
                if reason == "vision_fast_tier":
                    self._inc_stat("vision_fast_tier_routes")
                elif reason == "background_secondary_tier":
                    self._inc_stat("background_tier_routes")
                elif reason in ("ect_primary", "ect_cache_l1", "ect_cache_l2", "ect_cache_l3"):
                    self._inc_stat("ect_routes")
                elif reason == "cold_prefill_fast_tier":
                    self._inc_stat("cold_prefill_fast_tier_routes")
                elif reason == "chbl_cold_proportional":
                    self._inc_stat("chbl_cold_proportional_routes")
                elif reason == "chbl_bounded_overflow":
                    self._inc_stat("chbl_bounded_overflows")
                else:
                    self._inc_stat("chbl_primary_routes")

            chosen.inflight += 1
            chosen.total_routed += 1
            dec = RouteDecision(
                backend=chosen,
                sticky_key=sk.sticky_key,
                sticky_source=sk.source,
                prefix_sha256=sk.prefix_sha256,
                reason=reason,
                estimated_tokens=est_tok,
                waited_s=0.0,
                pin_version=pin_ver,
                topology_epoch=self._topology_epoch,
                failover_from=failover_from,
            )
            return RouteLease(self, dec)

    async def acquire_async(
        self,
        headers: Any = None,
        body: Mapping[str, Any] | None = None,
        *,
        exclude_nodes: Sequence[str] | None = None,
        warm_wait_s: float | None = None,
        failover_from: str | None = None,
        estimated_tokens: int | None = None,
        has_vision: bool | None = None,
        image_count: int = 0,
        output_tokens: int | None = None,
    ) -> RouteLease:
        """Zero-bounce async acquisition: inline on fast paths (zero `asyncio.to_thread`), native
        `asyncio.Event` wakeup on warm-slot waits without blocking the event loop."""
        sk = extract_sticky_routing_key(headers, body, first_user_turn_sticky=self.first_user_turn_sticky)
        est_tok = estimate_prompt_tokens(body, headers) if estimated_tokens is None else max(0, int(estimated_tokens))
        is_background = _header_lookup(headers, PRIORITY_HEADERS).lower() in BACKGROUND_PRIORITY_VALUES
        excl = set(exclude_nodes or ())
        base_wait = self.warm_wait_s if warm_wait_s is None else max(0.0, float(warm_wait_s))
        eff_wait = base_wait
        is_large_cold = est_tok > self.cold_prefill_token_threshold
        is_vision_req = (
            bool(has_vision)
            if has_vision is not None
            else detect_vision_payload(body, headers)
        )
        is_vision_fast = bool(self.vision_fast_tier and is_vision_req)

        start_t = self._clock()
        pinned_wait_node: RouterBackend | None = None
        pinned_wait_cap = 0
        pinned_wait_pin: SessionPin | None = None

        with self._lock:
            now = start_t
            self._evict_expired_pins_locked(now)
            pin = self._pins.get(sk.sticky_key)
            if is_vision_req:
                for b in self._backends.values():
                    if not b.supports_vision:
                        excl.add(b.node_id)

            # Fast Path 1: Session already has a pin.
            if pin is not None and pin.node_id not in excl:
                pinned_node = self._backends.get(pin.node_id)
                if pinned_node is not None and pinned_node.is_routable:
                    cap = pinned_node.max_inflight or pinned_node.slots
                    if pinned_node.inflight < cap:
                        pinned_node.inflight += 1
                        pinned_node.total_routed += 1
                        pin.last_used_at = now
                        self._pins.move_to_end(sk.sticky_key)
                        self._inc_stat("pinned_warm_hits")
                        dec = RouteDecision(
                            backend=pinned_node,
                            sticky_key=sk.sticky_key,
                            sticky_source=sk.source,
                            prefix_sha256=sk.prefix_sha256,
                            reason="pinned_warm",
                            estimated_tokens=est_tok,
                            waited_s=0.0,
                            pin_version=pin.pin_version,
                            topology_epoch=self._topology_epoch,
                            failover_from=failover_from,
                        )
                        return RouteLease(self, dec)

                    eff_wait = self._effective_warm_wait_locked(sk, est_tok, base_wait, pinned_node.node_id, excl)

                    if eff_wait > 0.0:
                        pinned_wait_node = pinned_node
                        pinned_wait_cap = cap
                        pinned_wait_pin = pin
                        pinned_node.waiting_warm += 1
                    else:
                        alt_excl = set(excl)
                        alt_excl.add(pinned_node.node_id)
                        alt, _ = self._pick_alternate_locked(
                            sk.sticky_key,
                            exclude=alt_excl,
                            prefer_fast_prefill=False,
                            allow_over_cold_cap=True,
                        )
                        if alt is not None and alt.inflight < (alt.max_inflight or alt.slots):
                            alt.inflight += 1
                            alt.total_routed += 1
                            self._inc_stat("pinned_spillovers")
                            dec = RouteDecision(
                                backend=alt,
                                sticky_key=sk.sticky_key,
                                sticky_source=sk.source,
                                prefix_sha256=sk.prefix_sha256,
                                reason="pinned_spillover",
                                estimated_tokens=est_tok,
                                waited_s=0.0,
                                pin_version=pin.pin_version,
                                topology_epoch=self._topology_epoch,
                                failover_from=failover_from,
                            )
                            return RouteLease(self, dec)
                        pin.last_used_at = self._clock()
                        self._pins.move_to_end(sk.sticky_key)
                        pinned_node.inflight += 1
                        pinned_node.total_routed += 1
                        self._inc_stat("pinned_warm_hits")
                        dec = RouteDecision(
                            backend=pinned_node,
                            sticky_key=sk.sticky_key,
                            sticky_source=sk.source,
                            prefix_sha256=sk.prefix_sha256,
                            reason="pinned_warm_waited",
                            estimated_tokens=est_tok,
                            waited_s=0.0,
                            pin_version=pin.pin_version,
                            topology_epoch=self._topology_epoch,
                            failover_from=failover_from,
                        )
                        return RouteLease(self, dec)
                else:
                    excl.add(pin.node_id)
                    failover_from = failover_from or pin.node_id

            # Fast Path 2: Cold session or unhealthy-pin failover (zero await, zero thread bounce).
            if pinned_wait_node is None:
                if is_vision_req:
                    for b in self._backends.values():
                        if not b.supports_vision:
                            excl.add(b.node_id)
                prefer_fast = bool((is_large_cold or is_vision_fast) and pin is None)
                fast_reason = "vision_fast_tier" if is_vision_fast else "cold_prefill_fast_tier"
                use_cold_prop = bool(
                    self.cold_proportional_fill
                    and not self.ect_enabled
                    and pin is None
                    and not prefer_fast
                    and est_tok < self.cold_proportional_max_tokens
                )
                chosen, reason = self._pick_alternate_locked(
                    sk.sticky_key,
                    exclude=excl,
                    prefer_fast_prefill=prefer_fast,
                    allow_over_cold_cap=True,
                    cold_proportional=use_cold_prop,
                    fast_reason=fast_reason,
                    prefix_sha256=sk.prefix_sha256,
                    estimated_tokens=est_tok,
                    out_tokens=output_tokens,
                    has_vision=is_vision_req,
                    image_count=max(int(image_count), 1 if is_vision_req else 0),
                    use_ect=bool(pin is None and self.ect_enabled),
                    is_background=bool(pin is None and is_background),
                )
                if chosen is None:
                    raise NoHealthyBackendError("no healthy backend nodes available in CHBLRouter")

                now = self._clock()
                if pin is not None:
                    _, updated_pin = self.cas_repin_session(
                        sk.sticky_key,
                        expected_node_id=pin.node_id,
                        new_node_id=chosen.node_id,
                        expected_pin_version=pin.pin_version,
                        prefix_sha256=sk.prefix_sha256,
                    )
                    pin_ver = updated_pin.pin_version
                    if failover_from:
                        reason = "cas_repin_failover"
                else:
                    new_pin = self._upsert_pin_locked(
                        sk.sticky_key,
                        chosen.node_id,
                        now=now,
                        prefix_sha256=sk.prefix_sha256,
                    )
                    pin_ver = new_pin.pin_version
                    if reason == "vision_fast_tier":
                        self._inc_stat("vision_fast_tier_routes")
                    elif reason == "cold_prefill_fast_tier":
                        self._inc_stat("cold_prefill_fast_tier_routes")
                    elif reason == "chbl_cold_proportional":
                        self._inc_stat("chbl_cold_proportional_routes")
                    elif reason == "chbl_bounded_overflow":
                        self._inc_stat("chbl_bounded_overflows")
                    else:
                        self._inc_stat("chbl_primary_routes")

                chosen.inflight += 1
                chosen.total_routed += 1
                dec = RouteDecision(
                    backend=chosen,
                    sticky_key=sk.sticky_key,
                    sticky_source=sk.source,
                    prefix_sha256=sk.prefix_sha256,
                    reason=reason,
                    estimated_tokens=est_tok,
                    waited_s=0.0,
                    pin_version=pin_ver,
                    topology_epoch=self._topology_epoch,
                    failover_from=failover_from,
                )
                return RouteLease(self, dec)

        # Native asyncio warm-slot wait (no thread-pool hop; wakes immediately on release/unhealthy/CAS-repin).
        assert pinned_wait_node is not None and pinned_wait_pin is not None
        loop = asyncio.get_running_loop()
        deadline = start_t + eff_wait
        waiter_entry: tuple[asyncio.AbstractEventLoop, asyncio.Event] | None = None
        try:
            while True:
                with self._lock:
                    cur_pin = self._pins.get(sk.sticky_key)
                    if cur_pin is not None and cur_pin.node_id != pinned_wait_node.node_id:
                        break
                    if not pinned_wait_node.is_routable or pinned_wait_node.inflight < pinned_wait_cap:
                        break
                    rem = deadline - self._clock()
                    if rem <= 0.0:
                        break
                    ev = asyncio.Event()
                    waiter_entry = (loop, ev)
                    self._async_waiters[pinned_wait_node.node_id].append(waiter_entry)
                try:
                    await asyncio.wait_for(ev.wait(), timeout=rem)
                except asyncio.TimeoutError:
                    with self._lock:
                        q = self._async_waiters.get(pinned_wait_node.node_id)
                        if q is not None and waiter_entry is not None:
                            try:
                                q.remove(waiter_entry)
                            except ValueError:
                                pass
                    waiter_entry = None
                    break
                finally:
                    if waiter_entry is not None:
                        with self._lock:
                            q = self._async_waiters.get(pinned_wait_node.node_id)
                            if q is not None:
                                try:
                                    q.remove(waiter_entry)
                                except ValueError:
                                    pass
                        waiter_entry = None
        finally:
            with self._lock:
                pinned_wait_node.waiting_warm = max(0, pinned_wait_node.waiting_warm - 1)

        with self._lock:
            now = self._clock()
            cur_pin = self._pins.get(sk.sticky_key)
            pin = pinned_wait_pin
            if cur_pin is not None and cur_pin.node_id != pinned_wait_node.node_id:
                new_node = self._backends.get(cur_pin.node_id)
                if new_node is not None and new_node.is_routable:
                    cur_pin.last_used_at = now
                    self._pins.move_to_end(sk.sticky_key)
                    new_node.inflight += 1
                    new_node.total_routed += 1
                    self._inc_stat("pinned_warm_waited_hits")
                    dec = RouteDecision(
                        backend=new_node,
                        sticky_key=sk.sticky_key,
                        sticky_source=sk.source,
                        prefix_sha256=sk.prefix_sha256,
                        reason="pinned_warm_waited",
                        estimated_tokens=est_tok,
                        waited_s=max(0.0, now - start_t),
                        pin_version=cur_pin.pin_version,
                        topology_epoch=self._topology_epoch,
                        failover_from=failover_from,
                    )
                    return RouteLease(self, dec)
                pin = cur_pin
                excl.add(cur_pin.node_id)
                failover_from = failover_from or cur_pin.node_id
            else:
                if pinned_wait_node.is_routable and pinned_wait_node.inflight < pinned_wait_cap:
                    if cur_pin is None:
                        cur_pin = self._upsert_pin_locked(
                            sk.sticky_key,
                            pinned_wait_node.node_id,
                            now=now,
                            prefix_sha256=sk.prefix_sha256,
                        )
                    else:
                        cur_pin.last_used_at = now
                        self._pins.move_to_end(sk.sticky_key)
                    pinned_wait_node.inflight += 1
                    pinned_wait_node.total_routed += 1
                    self._inc_stat("pinned_warm_waited_hits")
                    dec = RouteDecision(
                        backend=pinned_wait_node,
                        sticky_key=sk.sticky_key,
                        sticky_source=sk.source,
                        prefix_sha256=sk.prefix_sha256,
                        reason="pinned_warm_waited",
                        estimated_tokens=est_tok,
                        waited_s=max(0.0, now - start_t),
                        pin_version=cur_pin.pin_version,
                        topology_epoch=self._topology_epoch,
                        failover_from=failover_from,
                    )
                    return RouteLease(self, dec)

                if not pinned_wait_node.is_routable:
                    excl.add(pinned_wait_node.node_id)
                    failover_from = failover_from or pinned_wait_node.node_id
                else:
                    alt_excl = set(excl)
                    alt_excl.add(pinned_wait_node.node_id)
                    alt, _ = self._pick_alternate_locked(
                        sk.sticky_key,
                        exclude=alt_excl,
                        prefer_fast_prefill=False,
                        allow_over_cold_cap=True,
                    )
                    if alt is not None and alt.inflight < (alt.max_inflight or alt.slots):
                        alt.inflight += 1
                        alt.total_routed += 1
                        self._inc_stat("pinned_spillovers")
                        eff_pin_ver = cur_pin.pin_version if cur_pin is not None else pin.pin_version
                        dec = RouteDecision(
                            backend=alt,
                            sticky_key=sk.sticky_key,
                            sticky_source=sk.source,
                            prefix_sha256=sk.prefix_sha256,
                            reason="pinned_spillover",
                            estimated_tokens=est_tok,
                            waited_s=max(0.0, self._clock() - start_t),
                            pin_version=eff_pin_ver,
                            topology_epoch=self._topology_epoch,
                            failover_from=failover_from,
                        )
                        return RouteLease(self, dec)
                    now = self._clock()
                    if cur_pin is None:
                        cur_pin = self._upsert_pin_locked(
                            sk.sticky_key,
                            pinned_wait_node.node_id,
                            now=now,
                            prefix_sha256=sk.prefix_sha256,
                        )
                    else:
                        cur_pin.last_used_at = now
                        self._pins.move_to_end(sk.sticky_key)
                    pinned_wait_node.inflight += 1
                    pinned_wait_node.total_routed += 1
                    self._inc_stat("pinned_warm_hits")
                    dec = RouteDecision(
                        backend=pinned_wait_node,
                        sticky_key=sk.sticky_key,
                        sticky_source=sk.source,
                        prefix_sha256=sk.prefix_sha256,
                        reason="pinned_warm_waited",
                        estimated_tokens=est_tok,
                        waited_s=max(0.0, now - start_t),
                        pin_version=cur_pin.pin_version,
                        topology_epoch=self._topology_epoch,
                        failover_from=failover_from,
                    )
                    return RouteLease(self, dec)

            chosen, reason = self._pick_alternate_locked(
                sk.sticky_key,
                exclude=excl,
                prefer_fast_prefill=False,
                allow_over_cold_cap=True,
                prefix_sha256=sk.prefix_sha256,
                estimated_tokens=est_tok,
            )
            if chosen is None:
                raise NoHealthyBackendError("no healthy backend nodes available in CHBLRouter")
            now = self._clock()
            _, updated_pin = self.cas_repin_session(
                sk.sticky_key,
                expected_node_id=pin.node_id,
                new_node_id=chosen.node_id,
                expected_pin_version=pin.pin_version,
                prefix_sha256=sk.prefix_sha256,
            )
            if failover_from:
                reason = "cas_repin_failover"
            chosen.inflight += 1
            chosen.total_routed += 1
            dec = RouteDecision(
                backend=chosen,
                sticky_key=sk.sticky_key,
                sticky_source=sk.source,
                prefix_sha256=sk.prefix_sha256,
                reason=reason,
                estimated_tokens=est_tok,
                waited_s=max(0.0, now - start_t),
                pin_version=updated_pin.pin_version,
                topology_epoch=self._topology_epoch,
                failover_from=failover_from,
            )
            return RouteLease(self, dec)

    acquire_with_warm_wait_async = acquire_async

    def execute_with_failover(
        self,
        headers: Any,
        body: Mapping[str, Any] | None,
        dispatch_fn: Callable[[RouterBackend, RouteDecision], Any],
        *,
        max_attempts: int | None = None,
        warm_wait_s: float | None = None,
        estimated_tokens: int | None = None,
        has_vision: bool | None = None,
    ) -> tuple[Any, RouteDecision]:
        """Execute ``dispatch_fn(backend, decision)`` with automatic zero-502 ``CAS Re-pin`` failover."""
        tried: list[str] = []
        limit = max(1, int(max_attempts if max_attempts is not None else len(self._backends)))
        last_exc: Exception | None = None
        failover_from: str | None = None

        for _attempt in range(limit):
            lease = self.acquire(
                headers,
                body,
                exclude_nodes=tried,
                warm_wait_s=warm_wait_s,
                failover_from=failover_from,
                estimated_tokens=estimated_tokens,
                has_vision=has_vision,
            )
            dec = lease.decision
            backend = lease.backend
            try:
                result = dispatch_fn(backend, dec)
            except RetryableUpstreamError as exc:
                lease.release()
                if getattr(exc, "response_started", False):
                    raise
                self.record_failure(
                    backend.node_id,
                    status_code=exc.status_code,
                    reason=str(exc),
                    trip_immediately=True,
                )
                tried.append(backend.node_id)
                failover_from = backend.node_id
                last_exc = exc
                self._inc_stat("failover_retries")
                continue
            except (ConnectionError, TimeoutError, OSError) as exc:
                lease.release()
                if getattr(exc, "response_started", False):
                    raise
                self.record_failure(
                    backend.node_id,
                    reason=f"{type(exc).__name__}: {exc}",
                    trip_immediately=True,
                )
                tried.append(backend.node_id)
                failover_from = backend.node_id
                last_exc = exc
                self._inc_stat("failover_retries")
                continue
            except Exception:
                lease.release()
                raise
            else:
                lease.release()
                self.record_success(backend.node_id)
                return result, dec

        if last_exc is not None:
            raise last_exc
        raise NoHealthyBackendError("all backend failover attempts exhausted")

    async def execute_with_failover_async(
        self,
        headers: Any,
        body: Mapping[str, Any] | None,
        dispatch_fn: Callable[[RouterBackend, RouteDecision], Awaitable[Any]],
        *,
        max_attempts: int | None = None,
        warm_wait_s: float | None = None,
        estimated_tokens: int | None = None,
        has_vision: bool | None = None,
    ) -> tuple[Any, RouteDecision]:
        """Async version of ``execute_with_failover`` for FastAPI / ASGI gateways."""
        tried: list[str] = []
        limit = max(1, int(max_attempts if max_attempts is not None else len(self._backends)))
        last_exc: Exception | None = None
        failover_from: str | None = None

        for _attempt in range(limit):
            lease = await self.acquire_with_warm_wait_async(
                headers,
                body,
                exclude_nodes=tried,
                warm_wait_s=warm_wait_s,
                failover_from=failover_from,
                estimated_tokens=estimated_tokens,
                has_vision=has_vision,
            )
            dec = lease.decision
            backend = lease.backend
            try:
                result = await dispatch_fn(backend, dec)
            except RetryableUpstreamError as exc:
                lease.release()
                if getattr(exc, "response_started", False):
                    raise
                self.record_failure(
                    backend.node_id,
                    status_code=exc.status_code,
                    reason=str(exc),
                    trip_immediately=True,
                )
                tried.append(backend.node_id)
                failover_from = backend.node_id
                last_exc = exc
                self._inc_stat("failover_retries")
                continue
            except (ConnectionError, TimeoutError, OSError) as exc:
                lease.release()
                if getattr(exc, "response_started", False):
                    raise
                self.record_failure(
                    backend.node_id,
                    reason=f"{type(exc).__name__}: {exc}",
                    trip_immediately=True,
                )
                tried.append(backend.node_id)
                failover_from = backend.node_id
                last_exc = exc
                self._inc_stat("failover_retries")
                continue
            except Exception:
                lease.release()
                raise
            else:
                lease.release()
                self.record_success(backend.node_id)
                return result, dec

        if last_exc is not None:
            raise last_exc
        raise NoHealthyBackendError("all async backend failover attempts exhausted")

    def _warm_one_node(
        self,
        backend: RouterBackend,
        prefix_key: str,
        payload: Mapping[str, Any],
        warm_fn: Callable[[RouterBackend, Mapping[str, Any]], dict[str, Any]],
        *,
        ttl_s: float,
    ) -> WarmNodeReceipt:
        t0 = self._clock()
        now = t0
        flight_key = (backend.node_id, prefix_key)
        is_leader = False
        flight: _FleetWarmFlight

        with self._lock:
            warmed_at = backend.warm_prefixes.get(prefix_key)
            if warmed_at is not None and (now - warmed_at) < ttl_s:
                self._inc_stat("warm_cache_hits")
                return WarmNodeReceipt(
                    node_id=backend.node_id,
                    ok=True,
                    deduped=True,
                    cache_hit=True,
                    elapsed_ms=0.0,
                    status_code=200,
                )
            existing = self._warm_flights.get(flight_key)
            if existing is not None:
                flight = existing
            else:
                flight = _FleetWarmFlight()
                self._warm_flights[flight_key] = flight
                is_leader = True

        if not is_leader:
            flight.event.wait(timeout=30.0)
            elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
            self._inc_stat("warm_singleflight_deduped")
            if flight.receipt is not None:
                return WarmNodeReceipt(
                    node_id=backend.node_id,
                    ok=flight.receipt.ok,
                    deduped=True,
                    cache_hit=flight.receipt.cache_hit,
                    elapsed_ms=elapsed_ms,
                    prompt_tokens=flight.receipt.prompt_tokens,
                    status_code=flight.receipt.status_code,
                    error=flight.receipt.error,
                )
            return WarmNodeReceipt(
                node_id=backend.node_id,
                ok=False,
                deduped=True,
                cache_hit=False,
                elapsed_ms=elapsed_ms,
                status_code=504,
                error="warm leader timed out",
            )

        receipt: WarmNodeReceipt | None = None
        try:
            resp = warm_fn(backend, payload)
            elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
            ok = bool(resp.get("ok", True)) if isinstance(resp, Mapping) else True
            ptoks = int(resp.get("prompt_tokens", 0) or 0) if isinstance(resp, Mapping) else 0
            status_code = int(resp.get("status_code", 200 if ok else 502)) if isinstance(resp, Mapping) else 200
            err = str(resp.get("error", "")) if isinstance(resp, Mapping) else ""
            if ok:
                with self._lock:
                    _record_warm_prefix(backend, prefix_key, self._clock(), ttl_s)
                self.record_success(backend.node_id)
                self._inc_stat("warm_leader_executions")
            else:
                self.record_failure(backend.node_id, status_code=status_code, reason=err or "warm_failed")
            receipt = WarmNodeReceipt(
                node_id=backend.node_id,
                ok=ok,
                deduped=False,
                cache_hit=False,
                elapsed_ms=elapsed_ms,
                prompt_tokens=ptoks,
                status_code=status_code,
                error=err,
            )
        except Exception as exc:
            elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
            self.record_failure(backend.node_id, reason=f"{type(exc).__name__}: {exc}")
            receipt = WarmNodeReceipt(
                node_id=backend.node_id,
                ok=False,
                deduped=False,
                cache_hit=False,
                elapsed_ms=elapsed_ms,
                status_code=502,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            with self._lock:
                self._warm_flights.pop(flight_key, None)
            flight.receipt = receipt
            flight.event.set()
        return receipt

    def warm_fleet(
        self,
        payload: Mapping[str, Any],
        *,
        headers: Any = None,
        warm_fn: Callable[[RouterBackend, Mapping[str, Any]], dict[str, Any]] | None = None,
        timeout_s: float = 15.0,
        ttl_s: float | None = None,
    ) -> FleetWarmReceipt:
        """Fan out single-flight ``/v1/cache/warm`` to every healthy backend node in parallel."""
        t0 = self._clock()
        sk = extract_sticky_routing_key(headers, payload)
        prefix_key = sk.prefix_sha256 or sk.sticky_key
        eff_ttl = self.warm_cache_ttl_s if ttl_s is None else max(0.0, float(ttl_s))

        with self._lock:
            targets = [b for b in self._backends.values() if b.is_routable]
        if not targets:
            raise NoHealthyBackendError("no healthy backend nodes available for /v1/cache/warm")

        def _default_http_warm(target: RouterBackend, body: Mapping[str, Any]) -> dict[str, Any]:
            raw = _canonical_json_bytes(dict(body))
            req = urllib.request.Request(
                f"{target.url}{target.warm_path}",
                data=raw,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = json.loads(resp.read(_MAX_HTTP_RESPONSE_BYTES).decode("utf-8", errors="replace") or "{}")
                    return {
                        "ok": 200 <= int(resp.status) < 300,
                        "status_code": int(resp.status),
                        "prompt_tokens": int(data.get("prompt_tokens", 0) or 0),
                    }
            except urllib.error.HTTPError as exc:
                return {"ok": False, "status_code": int(exc.code), "error": str(exc)}

        fn = warm_fn or _default_http_warm
        receipts: list[WarmNodeReceipt] = []
        if len(targets) == 1:
            receipts.append(self._warm_one_node(targets[0], prefix_key, payload, fn, ttl_s=eff_ttl))
        else:
            with ThreadPoolExecutor(max_workers=len(targets), thread_name_prefix="strata-warm") as pool:
                futs = [pool.submit(self._warm_one_node, b, prefix_key, payload, fn, ttl_s=eff_ttl) for b in targets]
                for fut in as_completed(futs):
                    receipts.append(fut.result())

        # Keep deterministic backend order in response.
        order_idx = {nid: i for i, nid in enumerate(self._backend_order)}
        receipts.sort(key=lambda r: order_idx.get(r.node_id, 999))
        warmed = tuple(r.node_id for r in receipts if r.ok)
        failed = tuple(r.node_id for r in receipts if not r.ok)
        all_deduped = bool(receipts) and all(r.deduped for r in receipts)
        return FleetWarmReceipt(
            prefix_key=prefix_key,
            warmed_nodes=warmed,
            failed_nodes=failed,
            deduped=all_deduped,
            elapsed_ms=max(0.0, (self._clock() - t0) * 1000.0),
            results=tuple(receipts),
        )

    async def _warm_one_node_async(
        self,
        backend: RouterBackend,
        prefix_key: str,
        payload: Mapping[str, Any],
        warm_fn_async: Callable[[RouterBackend, Mapping[str, Any]], Awaitable[dict[str, Any]]],
        *,
        ttl_s: float,
    ) -> WarmNodeReceipt:
        t0 = self._clock()
        now = t0
        flight_key = (backend.node_id, prefix_key)
        is_leader = False
        flight: _AsyncWarmFlight

        with self._lock:
            warmed_at = backend.warm_prefixes.get(prefix_key)
            if warmed_at is not None and (now - warmed_at) < ttl_s:
                self._inc_stat("warm_cache_hits")
                return WarmNodeReceipt(
                    node_id=backend.node_id,
                    ok=True,
                    deduped=True,
                    cache_hit=True,
                    elapsed_ms=0.0,
                    status_code=200,
                )
            existing = self._async_warm_flights.get(flight_key)
            if existing is not None:
                flight = existing
            else:
                flight = _AsyncWarmFlight()
                self._async_warm_flights[flight_key] = flight
                is_leader = True

        if not is_leader:
            try:
                await asyncio.wait_for(flight.event.wait(), timeout=30.0)
            except asyncio.TimeoutError:
                elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
                self._inc_stat("warm_singleflight_deduped")
                return WarmNodeReceipt(
                    node_id=backend.node_id,
                    ok=False,
                    deduped=True,
                    cache_hit=False,
                    elapsed_ms=elapsed_ms,
                    status_code=504,
                    error="warm leader timed out",
                )
            elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
            self._inc_stat("warm_singleflight_deduped")
            if flight.receipt is not None:
                return WarmNodeReceipt(
                    node_id=backend.node_id,
                    ok=flight.receipt.ok,
                    deduped=True,
                    cache_hit=flight.receipt.cache_hit,
                    elapsed_ms=elapsed_ms,
                    prompt_tokens=flight.receipt.prompt_tokens,
                    status_code=flight.receipt.status_code,
                    error=flight.receipt.error,
                )
            return WarmNodeReceipt(
                node_id=backend.node_id,
                ok=False,
                deduped=True,
                cache_hit=False,
                elapsed_ms=elapsed_ms,
                status_code=504,
                error="warm leader returned no receipt",
            )

        receipt: WarmNodeReceipt | None = None
        try:
            resp = await warm_fn_async(backend, payload)
            elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
            ok = bool(resp.get("ok", True)) if isinstance(resp, Mapping) else True
            ptoks = int(resp.get("prompt_tokens", 0) or 0) if isinstance(resp, Mapping) else 0
            status_code = int(resp.get("status_code", 200 if ok else 502)) if isinstance(resp, Mapping) else 200
            err = str(resp.get("error", "")) if isinstance(resp, Mapping) else ""
            if ok:
                with self._lock:
                    _record_warm_prefix(backend, prefix_key, self._clock(), ttl_s)
                self.record_success(backend.node_id)
                self._inc_stat("warm_leader_executions")
            else:
                self.record_failure(backend.node_id, status_code=status_code, reason=err or "warm_failed")
            receipt = WarmNodeReceipt(
                node_id=backend.node_id,
                ok=ok,
                deduped=False,
                cache_hit=False,
                elapsed_ms=elapsed_ms,
                prompt_tokens=ptoks,
                status_code=status_code,
                error=err,
            )
        except Exception as exc:
            elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
            self.record_failure(backend.node_id, reason=f"{type(exc).__name__}: {exc}")
            receipt = WarmNodeReceipt(
                node_id=backend.node_id,
                ok=False,
                deduped=False,
                cache_hit=False,
                elapsed_ms=elapsed_ms,
                status_code=502,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            with self._lock:
                self._async_warm_flights.pop(flight_key, None)
            flight.receipt = receipt
            flight.event.set()
        return receipt

    async def warm_fleet_async(
        self,
        payload: Mapping[str, Any],
        *,
        headers: Any = None,
        warm_fn: Callable[[RouterBackend, Mapping[str, Any]], dict[str, Any]] | None = None,
        warm_fn_async: Callable[[RouterBackend, Mapping[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        timeout_s: float = 15.0,
        ttl_s: float | None = None,
    ) -> FleetWarmReceipt:
        """Async fleet warm fan-out; runs native ``asyncio.gather`` when ``warm_fn_async`` is supplied."""
        if warm_fn_async is not None:
            t0 = self._clock()
            sk = extract_sticky_routing_key(headers, payload)
            prefix_key = sk.prefix_sha256 or sk.sticky_key
            eff_ttl = self.warm_cache_ttl_s if ttl_s is None else max(0.0, float(ttl_s))
            with self._lock:
                targets = [b for b in self._backends.values() if b.is_routable]
            if not targets:
                raise NoHealthyBackendError("no healthy backend nodes available for /v1/cache/warm")
            receipts = list(
                await asyncio.gather(
                    *(
                        self._warm_one_node_async(b, prefix_key, payload, warm_fn_async, ttl_s=eff_ttl)
                        for b in targets
                    )
                )
            )
            order_idx = {nid: i for i, nid in enumerate(self._backend_order)}
            receipts.sort(key=lambda r: order_idx.get(r.node_id, 999))
            warmed = tuple(r.node_id for r in receipts if r.ok)
            failed = tuple(r.node_id for r in receipts if not r.ok)
            all_deduped = bool(receipts) and all(r.deduped for r in receipts)
            return FleetWarmReceipt(
                prefix_key=prefix_key,
                warmed_nodes=warmed,
                failed_nodes=failed,
                deduped=all_deduped,
                elapsed_ms=max(0.0, (self._clock() - t0) * 1000.0),
                results=tuple(receipts),
            )
        return await asyncio.to_thread(
            self.warm_fleet,
            payload,
            headers=headers,
            warm_fn=warm_fn,
            timeout_s=timeout_s,
            ttl_s=ttl_s,
        )


def build_heterogeneous_router(
    *,
    primary_url: str = "http://127.0.0.1:8096",
    primary_slots: int = 24,
    primary_prefill_factor: float = 4.0,
    secondary_url: str | None = "http://127.0.0.1:8098",
    secondary_slots: int = 12,
    secondary_prefill_factor: float = 1.0,
    bounded_load_factor: float | None = None,
    warm_wait_s: float | None = None,
    cold_prefill_token_threshold: int | None = None,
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
    profile_path: str | None = None,
) -> CHBLRouter:
    """Construct a heterogeneous primary+secondary router, optionally configured from a JSON profile."""
    prof, _ = load_chbl_profile(profile_path)
    rcfg = prof.get("router") if isinstance(prof.get("router"), Mapping) else {}

    def _rf(key: str, explicit: Any, env_key: str, default: float) -> float:
        if explicit is not None:
            return float(explicit)
        if key in rcfg and rcfg[key] is not None:
            return float(rcfg[key])
        return float(os.environ.get(env_key, str(default)))

    def _ri(key: str, explicit: Any, env_key: str, default: int) -> int:
        if explicit is not None:
            return int(explicit)
        if key in rcfg and rcfg[key] is not None:
            return int(rcfg[key])
        return int(os.environ.get(env_key, str(default)))

    def _rb(key: str, explicit: bool | None) -> bool | None:
        if explicit is not None:
            return bool(explicit)
        if key in rcfg and rcfg[key] is not None:
            return bool(rcfg[key])
        return None

    c_val = _rf("bounded_load_factor", bounded_load_factor, "STRATA_CHBL_BOUNDED_LOAD", DEFAULT_BOUNDED_LOAD_FACTOR)
    wait_val = _rf("warm_wait_s", warm_wait_s, "STRATA_CHBL_WARM_WAIT_S", DEFAULT_WARM_WAIT_S)
    pf_val = _ri("cold_prefill_token_threshold", cold_prefill_token_threshold, "STRATA_CHBL_COLD_PREFILL_TOKENS", DEFAULT_COLD_PREFILL_TOKENS)

    def _mk_node(nid: str, url: str, slots: int, pf_factor: float, kind: str) -> RouterBackend:
        bp, matched_by = match_backend_profile(prof, node_id=nid, url=url, target_kind=kind)
        return RouterBackend(
            node_id=nid,
            url=url,
            slots=int(bp.get("slots") or slots),
            weight=int(bp["weight"]) if bp.get("weight") is not None else None,
            prefill_speed_factor=float(bp.get("prefill_speed_factor") or pf_factor),
            pf_tok_s=bp.get("pf_tok_s"),
            dec_tok_s_agg=bp.get("dec_tok_s_agg"),
            dec_tok_s_c1=bp.get("dec_tok_s_c1"),
            vit_ms_per_img=bp.get("vit_ms_per_img"),
            vram_resident_tokens=int(bp.get("vram_resident_tokens") or 0),
            profile_matched_by=matched_by,
            supports_vision=bool(bp.get("supports_vision", True)),
            target_kind=kind,
        )

    nodes = [_mk_node("primary", primary_url, primary_slots, primary_prefill_factor, "local_model")]
    if secondary_url:
        nodes.append(_mk_node("secondary", secondary_url, secondary_slots, secondary_prefill_factor, "external_provider"))
    return CHBLRouter(
        nodes,
        bounded_load_factor=c_val,
        warm_wait_s=wait_val,
        cold_prefill_token_threshold=pf_val,
        shared_prefix_zero_wait=_rb("shared_prefix_zero_wait", shared_prefix_zero_wait),
        warm_wait_min_tokens=int(rcfg["warm_wait_min_tokens"]) if (warm_wait_min_tokens is None and "warm_wait_min_tokens" in rcfg) else warm_wait_min_tokens,
        cold_proportional_fill=_rb("cold_proportional_fill", cold_proportional_fill),
        cold_proportional_max_tokens=int(rcfg["cold_proportional_max_tokens"]) if (cold_proportional_max_tokens is None and "cold_proportional_max_tokens" in rcfg) else cold_proportional_max_tokens,
        vision_fast_tier=_rb("vision_fast_tier", vision_fast_tier),
        vision_reserve_slots=int(rcfg["vision_reserve_slots"]) if (vision_reserve_slots is None and "vision_reserve_slots" in rcfg) else vision_reserve_slots,
        ect_enabled=_rb("ect_enabled", ect_enabled),
        ect_alpha=float(rcfg["ect_alpha"]) if (ect_alpha is None and "ect_alpha" in rcfg) else ect_alpha,
        ect_migration_penalty_ms=float(rcfg["ect_migration_penalty_ms"]) if (ect_migration_penalty_ms is None and "ect_migration_penalty_ms" in rcfg) else ect_migration_penalty_ms,
        ect_hol_weight=float(rcfg["ect_hol_weight"]) if (ect_hol_weight is None and "ect_hol_weight" in rcfg) else ect_hol_weight,
        ect_hol_cap_ms=float(rcfg["ect_hol_cap_ms"]) if (ect_hol_cap_ms is None and "ect_hol_cap_ms" in rcfg) else ect_hol_cap_ms,
        fast_queue_fraction=float(rcfg["fast_queue_fraction"]) if (fast_queue_fraction is None and "fast_queue_fraction" in rcfg) else fast_queue_fraction,
        default_out_tokens=int(rcfg["default_out_tokens"]) if (default_out_tokens is None and "default_out_tokens" in rcfg) else default_out_tokens,
        pin_ttl_s=float(rcfg["pin_ttl_s"]) if (pin_ttl_s is None and "pin_ttl_s" in rcfg) else pin_ttl_s,
        first_user_turn_sticky=_rb("first_user_turn_sticky", first_user_turn_sticky),
        active_pin_window_s=float(rcfg["active_pin_window_s"]) if (active_pin_window_s is None and "active_pin_window_s" in rcfg) else active_pin_window_s,
    )


def _refresh_env_settings(cfg: dict[str, Any] | None = None) -> None:
    """Propagate CHBL router `STRATA_CHBL_*` entries from `cfg['env']` without clobbering shell overrides."""
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k, v in cfg["env"].items():
            if v is not None and str(k).startswith("STRATA_CHBL_"):
                os.environ.setdefault(str(k), str(v))


__all__ = [
    "CHBLRouter",
    "DEFAULT_ACTIVE_PIN_WINDOW_S",
    "DEFAULT_BOUNDED_LOAD_FACTOR",
    "DEFAULT_COLD_PREFILL_TOKENS",
    "DEFAULT_COLD_PROPORTIONAL_FILL",
    "DEFAULT_COLD_PROPORTIONAL_MAX_TOKENS",
    "DEFAULT_ECT_ALPHA",
    "DEFAULT_ECT_ENABLED",
    "DEFAULT_ECT_HOL_CAP_MS",
    "DEFAULT_ECT_HOL_WEIGHT",
    "DEFAULT_ECT_MIGRATION_PENALTY_MS",
    "DEFAULT_FAST_QUEUE_FRACTION",
    "DEFAULT_FIRST_USER_STICKY",
    "DEFAULT_OUT_TOKENS",
    "DEFAULT_SHARED_PREFIX_ZERO_WAIT",
    "DEFAULT_VISION_FAST_TIER",
    "DEFAULT_VISION_RESERVE_SLOTS",
    "DEFAULT_WARM_WAIT_MIN_TOKENS",
    "DEFAULT_WARM_WAIT_S",
    "FAILOVER_HTTP_STATUSES",
    "FleetWarmReceipt",
    "NoHealthyBackendError",
    "NodeHealthState",
    "NodePerfState",
    "PRIORITY_HEADERS",
    "RetryableUpstreamError",
    "RouteDecision",
    "RouteLease",
    "RouterBackend",
    "STICKY_SESSION_HEADERS",
    "SessionPin",
    "StickyKeyResult",
    "WarmNodeReceipt",
    "build_heterogeneous_router",
    "canonical_prefix_sha256",
    "detect_vision_payload",
    "estimate_prompt_tokens",
    "extract_sticky_routing_key",
    "load_chbl_profile",
    "match_backend_profile",
]
