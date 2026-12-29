# -*- coding: utf-8 -*-
"""
Unified Session Lease Router, Content-Addressed Hash v2 & Zero-Radix Base-Prefix Extraction (Levers 3 & 4).

Strictly opt-in via environment flags (all default 0):
- STRATA_UNIFIED_SESSION_LEASE=1     : unified session routing across /v1/chat/completions,
  /v1/responses (with persistent response_lineage.sqlite), and /v1/messages.
- STRATA_SESSION_HASH_V2=1           : collision-free Turn-1 UUIDv4 + post-turn token-prefix alias.
- STRATA_BASE_PREFIX_CLONE=1         : zero-radix immutable base_<key> extraction & singleflight.
- STRATA_BASE_MIN_TOKENS=2048        : minimum static root token count for base prefix capture/clone.
- STRATA_CANONICAL_TOOLS=0           : deterministic alphabetical tool schema sorting pre-render.
- STRATA_NVME_PREHYDRATE_OVERLAP=0   : speculative NVME_HYDRATE_START overlap before svc.prepare().
"""

from __future__ import annotations

import array
import bisect
import collections
import contextlib
import copy
import hashlib
import json
import logging
import math
try:
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None
import os
import queue
import re
import sqlite3
import sys
import threading
import time
import uuid
import zlib
from dataclasses import dataclass
from typing import Any, Sequence

from serve.nvme_reaper import (
    env_flag,
    env_int,
    normalize_nvme_key,
    prune_lineage_sqlite,
    resolve_nvme_v2_dir,
    session_hash64,
    tokens_hash64,
)

logger = logging.getLogger("strata.session_router")

_ANTHROPIC_USER_SESSION_RE = re.compile(r"(?:^|_)session_([A-Za-z0-9._-]+)$")

_PREFIX_TOKEN_CACHE_MAX = 256
_PREFIX_TOKEN_CACHE_LOCK = threading.Lock()
_PREFIX_TOKEN_CACHE: collections.OrderedDict[tuple[str, str, str], tuple[int, ...]] = collections.OrderedDict()

_BASE_PREFIX_CACHE_MAX = 256
_BASE_PREFIX_CACHE_LOCK = threading.Lock()
_BASE_PREFIX_CACHE: collections.OrderedDict[tuple[str, str, str], tuple[str, int, tuple[int, ...], int, int]] = collections.OrderedDict()

_GEN_SUFFIX_CACHE_MAX = 128
_GEN_SUFFIX_CACHE_LOCK = threading.Lock()
_GEN_SUFFIX_CACHE: collections.OrderedDict[tuple[int, int, str], tuple[str, list[int], list[int]]] = collections.OrderedDict()


def _fast_json_bytes(obj: Any) -> bytes:
    if _orjson is not None:
        try:
            return _orjson.dumps(obj, option=_orjson.OPT_SORT_KEYS)
        except TypeError:
            pass
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")


class _RequestHashMemo:
    """Per-request lock-free memoization for message-history canonical digests.

    Pinned string/object references are released automatically when the enclosing
    `request_hash_scope()` exits, preventing `id()` reuse and eliminating redundant
    full-history serialization/hashing across resolve_session, extract_base_prefix,
    _encode_messages_no_gen_prompt, and record_turn_lineage.
    """

    __slots__ = ("msg_digests", "tk_digests", "_pinned", "msg_hits", "msg_misses", "tk_hits", "tk_misses")

    def __init__(self) -> None:
        self.msg_digests: dict[tuple, bytes] = {}
        self.tk_digests: dict[tuple, bytes] = {}
        self._pinned: list[Any] = []
        self.msg_hits: int = 0
        self.msg_misses: int = 0
        self.tk_hits: int = 0
        self.tk_misses: int = 0


_REQUEST_HASH_LOCAL = threading.local()


def get_active_request_hash_memo() -> _RequestHashMemo | None:
    stack = getattr(_REQUEST_HASH_LOCAL, "stack", None)
    return stack[-1] if stack else None


@contextlib.contextmanager
def request_hash_scope():
    """Scope per-message canonical hash memoization to a single request lifecycle."""
    stack = getattr(_REQUEST_HASH_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _REQUEST_HASH_LOCAL.stack = stack
    memo = _RequestHashMemo()
    stack.append(memo)
    try:
        yield memo
    finally:
        stack.pop()
        memo.msg_digests.clear()
        memo.tk_digests.clear()
        memo._pinned.clear()


def _immutable_fast_key(obj: Any, memo: _RequestHashMemo, depth: int = 0) -> tuple | None:
    """Return a mutation-safe structural key for dicts/lists of immutable leaves within a request scope.

    Strings are keyed by `(str, id(s))` while pinned in `memo._pinned` for the request
    lifetime so their address cannot be recycled and in-place dict replacement always misses.
    """
    if depth > 4:
        return None
    t = type(obj)
    if t is str:
        memo._pinned.append(obj)
        return ("s", id(obj))
    if obj is None or t is bool or t is int:
        return ("p", t, obj)
    if t is float:
        if math.isnan(obj):
            return None
        if obj == 0.0:
            return ("p", float, 0.0, math.copysign(1.0, obj))
        return ("p", float, obj)
    if t is dict:
        if len(obj) > 16:
            return None
        items = []
        for k, v in obj.items():
            if type(k) is not str:
                return None
            vk = _immutable_fast_key(v, memo, depth + 1)
            if vk is None:
                return None
            items.append((k, vk))
        items.sort(key=lambda kv: kv[0])
        return ("d", tuple(items))
    if t is list or t is tuple:
        if len(obj) > 16:
            return None
        parts = []
        for elem in obj:
            ek = _immutable_fast_key(elem, memo, depth + 1)
            if ek is None:
                return None
            parts.append(ek)
        return ("l", tuple(parts))
    return None


def _msg_digest(msg: Any, memo: _RequestHashMemo | None = None) -> bytes:
    fk = _immutable_fast_key(msg, memo) if memo is not None else None
    if fk is not None:
        hit = memo.msg_digests.get(fk)
        if hit is not None:
            memo.msg_hits += 1
            return hit
    digest = hashlib.sha256(_fast_json_bytes(msg)).digest()
    if memo is not None:
        memo.msg_misses += 1
        if fk is not None:
            memo.msg_digests[fk] = digest
    return digest


def _tools_kw_digest(tools: list[dict] | None, kw: dict | None, memo: _RequestHashMemo | None = None) -> bytes:
    tools_seq = tools or []
    kw_dict = kw or {}
    fk = None
    if memo is not None:
        kw_key = _immutable_fast_key(kw_dict, memo)
        if kw_key is not None:
            if not tools_seq:
                fk = ("tk", (), kw_key)
            else:
                # Key each tool entry cleanly so large tool lists are only serialized once per request.
                t_keys = []
                ok = True
                for item in tools_seq:
                    ik = _immutable_fast_key(item, memo)
                    if ik is None:
                        ok = False
                        break
                    t_keys.append(ik)
                if ok:
                    fk = ("tk", tuple(t_keys), kw_key)
        if fk is not None:
            hit = memo.tk_digests.get(fk)
            if hit is not None:
                memo.tk_hits += 1
                return hit
    digest = hashlib.sha256(_fast_json_bytes({"t": tools_seq, "k": kw_dict})).digest()
    if memo is not None:
        memo.tk_misses += 1
        if fk is not None:
            memo.tk_digests[fk] = digest
    return digest


def _canonical_prefix_hasher(
    messages: Sequence[dict],
    tools: list[dict] | None,
    kw: dict | None,
    memo: _RequestHashMemo | None = None,
):
    if memo is None:
        memo = get_active_request_hash_memo()
    h = hashlib.sha256()
    h.update(b"strata-canon-v2\x00")
    h.update(_tools_kw_digest(tools, kw, memo))
    h.update(b"\x00")
    for m in messages:
        h.update(_msg_digest(m, memo))
    return h


def _canonical_messages_sha(
    messages: Sequence[dict],
    tools: list[dict] | None,
    kw: dict | None,
    memo: _RequestHashMemo | None = None,
) -> str:
    return _canonical_prefix_hasher(messages, tools, kw, memo=memo).hexdigest()


def clear_router_caches() -> None:
    """Clear in-memory prefix/base memoization caches (primarily for tests)."""
    with _PREFIX_TOKEN_CACHE_LOCK:
        _PREFIX_TOKEN_CACHE.clear()
    with _BASE_PREFIX_CACHE_LOCK:
        _BASE_PREFIX_CACHE.clear()
    with _GEN_SUFFIX_CACHE_LOCK:
        _GEN_SUFFIX_CACHE.clear()

_EXPLICIT_HEADERS = (
    "X-Strata-Session-Id",
    "X-Session-Id",
    "X-Session-ID",
    "OpenAI-Conversation-Id",
    "X-Claude-Code-Session-Id",
    "X-Opencode-Session-Id",
    "X-Session-Affinity",
    "X-Project-ID",
    "X-Project-Id",
    "X-Project",
    "X-Workspace-Root",
    "X-Workspace",
    "session-id",
)


def tokens_to_le_bytes(tokens: Sequence[int]) -> bytes:
    """Serialize token IDs as little-endian int32 bytes matching C++."""
    if not tokens:
        return b""
    if isinstance(tokens, array.array) and tokens.typecode in ("i", "I"):
        if sys.byteorder != "little":
            cp = array.array(tokens.typecode, tokens)
            cp.byteswap()
            return cp.tobytes()
        return tokens.tobytes()
    arr = array.array("i", tokens)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def crc32_prefix(tokens: Sequence[int]) -> int:
    """Compute unsigned 32-bit CRC32 matching C++ batch_crc32_prefix."""
    if not tokens:
        return 0
    return int(zlib.crc32(tokens_to_le_bytes(tokens)) & 0xFFFFFFFF)


def parse_cache_role(headers: Any, req: dict | None = None) -> str:
    """Parse `X-Strata-Cache-Role` header (or request `cache_role` / `strata_cache_role`).
    Returns `'ephemeral'` for one-shot/eval requests that must bypass Tier 2/NVMe persistence,
    else `'session'` (default, byte-identical to baseline).
    """
    raw = header_get(headers, "X-Strata-Cache-Role", "X-Cache-Role")
    if not raw and isinstance(req, dict):
        for k in ("strata_cache_role", "cache_role"):
            v = req.get(k)
            if isinstance(v, str) and v.strip():
                raw = v.strip()
                break
    return "ephemeral" if raw.strip().lower() == "ephemeral" else "session"


def header_get(headers: Any, *names: str) -> str:
    """Case-insensitive HTTP header lookup supporting dict and email.message.Message."""
    if headers is None:
        return ""
    for name in names:
        try:
            val = headers.get(name)
            if val:
                return str(val).strip()
        except Exception:
            pass
    try:
        items = headers.items() if hasattr(headers, "items") else ()
        lower_map = {str(k).lower(): str(v).strip() for k, v in items if v}
        for name in names:
            val = lower_map.get(name.lower())
            if val:
                return val
    except Exception:
        pass
    return ""


def tenant_fingerprint(headers: Any) -> str:
    """Return a non-secret 16-hex tenant fingerprint derived from auth/tenant headers."""
    raw = header_get(headers, "X-Tenant-Id", "X-Strata-Tenant", "X-API-Key", "Authorization")
    if not raw:
        return "default"
    return hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]


def model_fingerprint(svc: Any) -> str:
    """Return a stable model fingerprint for alias and base_key isolation."""
    model = str(getattr(svc, "model", "") or "")
    engine = getattr(svc, "engine", None)
    mpath = str(getattr(engine, "model_path", "") or "")
    raw = f"{model}\x00{mpath}"
    return hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]


def template_fingerprint(svc: Any, kwargs: dict | None = None) -> str:
    """Return a fingerprint covering template identity and rendering kwargs."""
    tpl = getattr(svc, "template", None)
    raw_tpl = str(getattr(tpl, "source", "") or getattr(tpl, "raw", "") or type(tpl).__name__)
    kw = kwargs or {}
    kw_part = json.dumps(
        {
            "enable_thinking": kw.get("enable_thinking", True),
            "reasoning_effort": kw.get("reasoning_effort", "xhigh"),
        },
        sort_keys=True,
    )
    return hashlib.sha256(f"{raw_tpl}\x00{kw_part}".encode("utf-8", errors="ignore")).hexdigest()[:16]


def _sort_json_obj_recursive(obj: Any) -> Any:
    """Losslessly canonicalize dict key ordering recursively while preserving list element order."""
    if isinstance(obj, dict):
        return {k: _sort_json_obj_recursive(obj[k]) for k in sorted(obj.keys(), key=str)}
    if isinstance(obj, list):
        return [_sort_json_obj_recursive(v) for v in obj]
    return obj


def canonicalize_tools(tools: list[dict] | None) -> list[dict] | None:
    """Sort tool schemas deterministically by name (and canonicalize nested schema dict keys
    losslessly inside <tools>...</tools> only; never rewrites client prompt sections)
    when STRATA_CANONICAL_TOOLS=1."""
    if not tools or not env_flag("STRATA_CANONICAL_TOOLS", "0"):
        return tools

    canon_list = [_sort_json_obj_recursive(t) if isinstance(t, dict) else t for t in tools]

    def _tool_sort_key(tool: dict) -> tuple[str, bytes]:
        if not isinstance(tool, dict):
            return ("", str(tool).encode("utf-8", errors="ignore"))
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = str(fn.get("name") or tool.get("name") or "")
        return (name, _fast_json_bytes(tool))

    return sorted(canon_list, key=_tool_sort_key)


def canonicalize_tool_arguments(args: Any) -> Any:
    """#8563 lossless deterministic tool-argument key ordering (opt-in STRATA_CANONICAL_TOOLS=1).
    Preserves all values, types, and list ordering; sorts object keys deterministically so
    replayed tool calls from clients with unstable dict order produce byte-identical prompts."""
    if not env_flag("STRATA_CANONICAL_TOOLS", "0"):
        return args
    if isinstance(args, dict):
        return _sort_json_obj_recursive(args)
    if isinstance(args, str):
        s = args.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
            except ValueError:
                return args
            if isinstance(parsed, dict):
                return json.dumps(_sort_json_obj_recursive(parsed), ensure_ascii=False, separators=(",", ":"))
    return args


def canonicalize_think_replay(messages: list[dict] | None) -> list[dict] | None:
    """#8562 lossless </think> replay canonicalization (opt-in STRATA_CANONICAL_TOOLS=1).
    Normalizes OpenAI/Anthropic client replays where an assistant message embeds `<think>...</think>`
    inline in `content` (without `reasoning_content`) into consistent `reasoning_content` + `content`
    form without dropping or altering any reasoning text or client prose."""
    if not messages or not env_flag("STRATA_CANONICAL_TOOLS", "0"):
        return messages
    out: list[dict] = []
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        if m.get("role") == "assistant" and not m.get("reasoning_content"):
            content = m.get("content")
            if isinstance(content, str):
                stripped = content.lstrip()
                if stripped.startswith("<think>") and "</think>" in stripped:
                    i = stripped.index("<think>") + len("<think>")
                    j = stripped.index("</think>")
                    rc = stripped[i:j]
                    rest = stripped[j + len("</think>"):]
                    if rest.startswith("\n") and not rest.startswith("\n\n"):
                        rest = rest[1:]
                    nm = dict(m)
                    nm["reasoning_content"] = rc
                    nm["content"] = rest
                    out.append(nm)
                    continue
        out.append(m)
    return out


MERKLE_CHUNK_TOKENS = 2048


def compute_merkle_h0(
    model_sha256: str,
    kv_tag: str = "kv_q4_0",
    idx_tag: str = "qsa_idx_fp16",
    abi_tag: str = "layer_split_abi_v1",
) -> bytes:
    """Domain-separated Merkle root seed matching C++ conv_cache::merkle_h0 byte-for-byte."""
    h = hashlib.sha256()
    h.update(model_sha256.encode("utf-8"))
    h.update(kv_tag.encode("utf-8"))
    h.update(idx_tag.encode("utf-8"))
    h.update(abi_tag.encode("utf-8"))
    return h.digest()


def compute_merkle_ladder(
    h0: bytes,
    full_ids: Sequence[int],
    chunk_tokens: int = MERKLE_CHUNK_TOKENS,
    *,
    full_ids_mv: memoryview | None = None,
) -> list[str]:
    """Compute 2,048-token Merkle SHA-256 ladder [H_1..H_K] over int32_le rendered token IDs.
    Matches C++ strata::program::conv_cache::merkle_ladder byte-for-byte."""
    if not full_ids or chunk_tokens <= 0 or len(full_ids) < chunk_tokens:
        return []
    k_max = len(full_ids) // chunk_tokens
    cur = h0
    out: list[str] = []
    mv = full_ids_mv
    if mv is None and env_flag("STRATA_BIN_TOKEN_IPC", "0") and sys.byteorder == "little" and array.array("i").itemsize == 4:
        try:
            arr = full_ids if (isinstance(full_ids, array.array) and full_ids.typecode == "i") else array.array("i", full_ids)
            mv = memoryview(arr).cast("B")
        except (TypeError, OverflowError):
            mv = None
    if mv is not None and len(mv) >= k_max * chunk_tokens * 4:
        chunk_bytes = chunk_tokens * 4
        for k in range(k_max):
            off = k * chunk_bytes
            h = hashlib.sha256()
            h.update(cur)
            h.update(mv[off : off + chunk_bytes])
            cur = h.digest()
            out.append(cur.hex())
        return out
    for k in range(k_max):
        chunk = full_ids[k * chunk_tokens : (k + 1) * chunk_tokens]
        h = hashlib.sha256()
        h.update(cur)
        h.update(tokens_to_le_bytes(chunk))
        cur = h.digest()
        out.append(cur.hex())
    return out


_MSG_MAGIC_ZLIB = b"\x00STRATA_ZLIB1:"
_MSG_MAGIC_ZSTD = b"\x00STRATA_ZSTD1:"
_MEM_RESPONSES_DEFAULT_MAX_MIB = 64
_NON_RESPONSES_ENDPOINTS = frozenset(
    ("openai", "anthropic", "chat", "chat_completions", "messages", "/v1/chat/completions", "/v1/messages")
)
_RESPONSES_ENDPOINTS = frozenset(("responses", "/v1/responses"))
_NON_RESPONSES_ID_PREFIXES = ("chatcmpl", "msg_", "cmpl-")


def _zstd_decompress(data: bytes) -> bytes:
    try:
        from compression import zstd as _stdlib_zstd  # type: ignore[import-not-found]
        return _stdlib_zstd.decompress(data)
    except Exception:
        pass
    try:
        import zstandard as _zstd_pkg  # type: ignore[import-not-found]
        return _zstd_pkg.ZstdDecompressor().decompress(data)
    except Exception as exc:
        raise RuntimeError("zstd decompressor unavailable for STRATA_ZSTD1 lineage payload") from exc


def _encode_messages_payload(messages: list[dict] | None) -> bytes | None:
    """Serialize and zlib-compress /v1/responses messages with a magic prefix (transparent on read)."""
    if messages is None:
        return None
    raw = _fast_json_bytes(messages)
    return _MSG_MAGIC_ZLIB + zlib.compress(raw, level=3)


def _decode_messages_payload(raw: Any) -> list[dict] | None:
    """Decode compressed (zlib/zstd) or legacy uncompressed JSON messages_json column values."""
    if raw is None or raw == "" or raw == b"":
        return None
    if isinstance(raw, memoryview):
        raw = bytes(raw)
    _loads = _orjson.loads if _orjson is not None else json.loads
    if isinstance(raw, (bytes, bytearray)):
        b = bytes(raw)
        if b.startswith(_MSG_MAGIC_ZLIB):
            return _loads(zlib.decompress(b[len(_MSG_MAGIC_ZLIB):]))
        if b.startswith(_MSG_MAGIC_ZSTD):
            return _loads(_zstd_decompress(b[len(_MSG_MAGIC_ZSTD):]))
        return _loads(b)
    if isinstance(raw, str):
        return _loads(raw)
    return None


_MAX_RESPONSE_OBJ_BYTES = 2 * 1024 * 1024


def _encode_response_object_payload(obj: dict | None, max_bytes: int = _MAX_RESPONSE_OBJ_BYTES) -> bytes | None:
    """Serialize and zlib-compress a /v1/responses object, skipping payloads above max_bytes."""
    if not isinstance(obj, dict):
        return None
    raw = _fast_json_bytes(obj)
    if len(raw) > max_bytes:
        logger.debug("Skipping response_json persistence: payload %d bytes > cap %d", len(raw), max_bytes)
        return None
    return _MSG_MAGIC_ZLIB + zlib.compress(raw, level=3)


def _decode_response_object_payload(raw: Any) -> dict | None:
    """Decode compressed (zlib/zstd) or plain JSON response_json column values."""
    val = _decode_messages_payload(raw)
    return val if isinstance(val, dict) else None


def _messages_to_input_items(messages: list[dict] | None) -> list[dict]:
    """Convert stored chat-template messages into OpenAI Responses input_items list entries."""
    items: list[dict] = []
    if not isinstance(messages, list):
        return items
    for idx, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        if role == "tool":
            call_id = str(m.get("_call_id") or m.get("tool_call_id") or f"call_{idx}")
            content = m.get("content")
            if isinstance(content, str):
                output: Any = content
            elif isinstance(content, list):
                texts = [str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text")]
                output = "\n".join(texts) if texts else content
            else:
                output = "" if content is None else str(content)
            items.append({
                "id": f"fco_{idx}",
                "type": "function_call_output",
                "call_id": call_id,
                "output": output,
            })
            continue
        if role == "assistant" and isinstance(m.get("tool_calls"), list):
            for c_idx, tc in enumerate(m["tool_calls"]):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                args = fn.get("arguments", {})
                args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                call_id = str(tc.get("_call_id") or tc.get("id") or f"call_{idx}_{c_idx}")
                items.append({
                    "id": f"fc_{idx}_{c_idx}",
                    "type": "function_call",
                    "call_id": call_id,
                    "name": str(fn.get("name") or ""),
                    "arguments": args_str,
                })
        content = m.get("content")
        part_type = "output_text" if role == "assistant" else "input_text"
        parts: list[dict] = []
        if isinstance(content, str):
            if content or role != "assistant" or not m.get("tool_calls"):
                parts.append({"type": part_type, "text": content})
        elif isinstance(content, list):
            for p in content:
                if not isinstance(p, dict):
                    continue
                pk = p.get("type")
                if pk in ("text", "input_text", "output_text"):
                    parts.append({"type": part_type, "text": str(p.get("text") or "")})
                elif pk in ("image", "image_url"):
                    parts.append(dict(p))
        if parts:
            items.append({
                "id": f"msg_{idx}",
                "type": "message",
                "role": role,
                "content": parts,
            })
    return items


def _should_store_response_messages(
    endpoint: str = "",
    response_id: str = "",
    store_messages: bool | None = None,
) -> bool:
    """Keep messages_json blobs ONLY for /v1/responses replay; skip stateless chat/messages endpoints."""
    if store_messages is not None:
        return bool(store_messages)
    ep = (endpoint or "").strip().lower()
    if ep in _NON_RESPONSES_ENDPOINTS:
        return False
    if ep in _RESPONSES_ENDPOINTS:
        return True
    if response_id and response_id.startswith(_NON_RESPONSES_ID_PREFIXES):
        return False
    return True


def _estimate_obj_bytes(obj: Any) -> int:
    """Iterative approximate heap-byte estimator for _mem_responses byte-budget accounting."""
    total = 0
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, (bool, int, float)):
            total += 28
        elif isinstance(cur, str):
            total += 49 + len(cur)
        elif isinstance(cur, (bytes, bytearray, memoryview)):
            total += 33 + len(cur)
        elif isinstance(cur, dict):
            total += 240
            for k, v in cur.items():
                stack.append(k)
                stack.append(v)
        elif isinstance(cur, (list, tuple)):
            total += 64 + 8 * len(cur)
            stack.extend(cur)
        else:
            total += 64
    return total


class ResponseLineageStore:
    """Persistent SQLite WAL store with write-through RAM overlay and bounded async SQLite commit worker."""

    _MEM_MAX = 1024
    _MEM_RESPONSES_MAX_BYTES = _MEM_RESPONSES_DEFAULT_MAX_MIB * 1024 * 1024
    _QUEUE_MAX = 2048

    def __init__(
        self,
        root_dir: str | None = None,
        db_path: str | None = None,
        *,
        max_mem_response_bytes: int | None = None,
        ttl_sec: float | None = None,
        compat_key: str = "",
    ) -> None:
        from serve.nvme_reaper import namespace_root, normalize_compat_key

        self.root_dir = root_dir or resolve_nvme_v2_dir()
        self.compat_key = normalize_compat_key(compat_key)
        self._explicit_db_path = db_path is not None
        self.db_path = db_path or os.path.join(
            namespace_root(self.root_dir, self.compat_key),
            "response_lineage.sqlite",
        )
        if max_mem_response_bytes is not None:
            self.max_mem_response_bytes = max(0, int(max_mem_response_bytes))
        else:
            cap_mib = max(0, env_int("STRATA_LINEAGE_MEM_MAX_MIB", _MEM_RESPONSES_DEFAULT_MAX_MIB))
            self.max_mem_response_bytes = cap_mib * 1024 * 1024
        if ttl_sec is not None:
            self.ttl_sec = float(ttl_sec)
        elif os.environ.get("STRATA_LINEAGE_TTL_SEC", "").strip():
            self.ttl_sec = float(env_int("STRATA_LINEAGE_TTL_SEC", 604800))
        else:
            self.ttl_sec = float(env_int("STRATA_NVME_TTL_SEC", 604800))
        self.max_db_responses = max(16, env_int("STRATA_RESPONSES_STORE_MAX_ITEMS", 4096))
        self._resp_write_count = 0
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._mem_lock = threading.Lock()
        self._mem_responses: collections.OrderedDict[str, dict] = collections.OrderedDict()
        self._mem_response_sizes: dict[str, int] = {}
        self._mem_response_bytes: int = 0
        self._mem_conversations: collections.OrderedDict[str, dict] = collections.OrderedDict()
        self._mem_aliases: collections.OrderedDict[str, dict] = collections.OrderedDict()
        self._write_q: queue.Queue = queue.Queue(maxsize=self._QUEUE_MAX)
        self._worker: threading.Thread | None = None
        self._closed = False

    def set_compat_key(self, compat_key: str) -> None:
        """Rebind lineage SQLite DB to <root>/<compat_key>/response_lineage.sqlite cleanly.

        Flushes queued writes and clears in-memory overlays so prod -> test -> prod
        switches keep each namespace's lineage completely isolated and intact.
        """
        from serve.nvme_reaper import namespace_root, normalize_compat_key

        ck = normalize_compat_key(compat_key)
        if ck == self.compat_key:
            return
        if not self._closed:
            self.flush(timeout=2.0)
        with self._lock:
            if self._closed:
                return
            self.compat_key = ck
            if not self._explicit_db_path:
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                    self._conn = None
                self.db_path = os.path.join(namespace_root(self.root_dir, ck), "response_lineage.sqlite")
        if not self._explicit_db_path:
            with self._mem_lock:
                self._mem_responses.clear()
                self._mem_response_sizes.clear()
                self._mem_response_bytes = 0
                self._mem_conversations.clear()
                self._mem_aliases.clear()

    @property
    def mem_response_bytes(self) -> int:
        with self._mem_lock:
            return self._mem_response_bytes

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
        conn.execute("PRAGMA auto_vacuum=INCREMENTAL;")
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=2000;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS response_lineage (
                response_id TEXT PRIMARY KEY,
                session_key TEXT NOT NULL,
                session_id TEXT NOT NULL,
                seq_len INTEGER NOT NULL,
                prompt_crc32 INTEGER NOT NULL DEFAULT 0,
                messages_json TEXT,
                response_json TEXT,
                updated_at REAL NOT NULL
            )
            """
        )
        rl_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(response_lineage)").fetchall()}
        if "response_json" not in rl_cols:
            conn.execute("ALTER TABLE response_lineage ADD COLUMN response_json TEXT")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_lineage (
                conversation_id TEXT PRIMARY KEY,
                session_key TEXT NOT NULL,
                session_id TEXT NOT NULL,
                last_response_id TEXT NOT NULL DEFAULT '',
                seq_len INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alias_lineage (
                alias_hash TEXT PRIMARY KEY,
                session_key TEXT NOT NULL,
                session_id TEXT NOT NULL,
                seq_len INTEGER NOT NULL,
                prefix_crc32 INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_response_lineage_updated_at ON response_lineage(updated_at);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_conversation_lineage_updated_at ON conversation_lineage(updated_at);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_alias_lineage_updated_at ON alias_lineage(updated_at);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_alias_lineage_session_key ON alias_lineage(session_key);")
        conn.commit()
        self._conn = conn
        return conn

    def _mem_put(self, table: collections.OrderedDict[str, dict], key: str, value: dict) -> None:
        with self._mem_lock:
            table[key] = value
            table.move_to_end(key)
            while len(table) > self._MEM_MAX:
                table.popitem(last=False)

    def _mem_put_response(self, key: str, value: dict) -> None:
        est = _estimate_obj_bytes(value)
        with self._mem_lock:
            old_sz = self._mem_response_sizes.pop(key, None)
            if old_sz is not None:
                self._mem_response_bytes = max(0, self._mem_response_bytes - old_sz)
                self._mem_responses.pop(key, None)
            if self.max_mem_response_bytes <= 0 or est > self.max_mem_response_bytes:
                return
            self._mem_responses[key] = value
            self._mem_responses.move_to_end(key)
            self._mem_response_sizes[key] = est
            self._mem_response_bytes += est
            while (
                len(self._mem_responses) > self._MEM_MAX
                or self._mem_response_bytes > self.max_mem_response_bytes
            ):
                ev_k, _ = self._mem_responses.popitem(last=False)
                ev_sz = self._mem_response_sizes.pop(ev_k, 0)
                self._mem_response_bytes = max(0, self._mem_response_bytes - ev_sz)

    def _mem_get(self, table: collections.OrderedDict[str, dict], key: str) -> dict | None:
        with self._mem_lock:
            hit = table.get(key)
            if hit is not None:
                if self.ttl_sec > 0 and (time.time() - float(hit.get("updated_at", 0.0))) > self.ttl_sec:
                    table.pop(key, None)
                    if table is self._mem_responses:
                        ev_sz = self._mem_response_sizes.pop(key, 0)
                        self._mem_response_bytes = max(0, self._mem_response_bytes - ev_sz)
                    return None
                table.move_to_end(key)
                return dict(hit)
            return None

    def _apply_sql_batch(self, batch: list[tuple]) -> None:
        if not batch:
            return
        # Serialize potentially multi-megabyte message histories OUTSIDE self._lock so concurrent
        # HTTP request threads calling get_alias/get_response/get_conversation never stall on JSON.
        prepared: list[tuple] = []
        for item in batch:
            if item[0] == "response":
                if len(item) >= 9:
                    _, response_id, session_key, session_id, seq_len, prompt_crc32, messages, response_obj, now = item
                else:
                    _, response_id, session_key, session_id, seq_len, prompt_crc32, messages, now = item
                    response_obj = None
                msg_json = _encode_messages_payload(messages)
                resp_json = _encode_response_object_payload(response_obj)
                prepared.append(("response", response_id, session_key, session_id, int(seq_len), int(prompt_crc32), msg_json, resp_json, now))
            else:
                prepared.append(item)
        with self._lock:
            if self._closed:
                return
            conn = self._ensure_conn()
            wrote_resp_obj = False
            for item in prepared:
                op = item[0]
                if op == "response":
                    _, response_id, session_key, session_id, seq_len, prompt_crc32, msg_json, resp_json, now = item
                    conn.execute(
                        """
                        INSERT INTO response_lineage(response_id, session_key, session_id, seq_len, prompt_crc32, messages_json, response_json, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(response_id) DO UPDATE SET
                            session_key=excluded.session_key,
                            session_id=excluded.session_id,
                            seq_len=excluded.seq_len,
                            prompt_crc32=excluded.prompt_crc32,
                            messages_json=excluded.messages_json,
                            response_json=COALESCE(excluded.response_json, response_lineage.response_json),
                            updated_at=excluded.updated_at
                        """,
                        (response_id, session_key, session_id, seq_len, prompt_crc32, msg_json, resp_json, now),
                    )
                    if resp_json is not None:
                        self._resp_write_count += 1
                        wrote_resp_obj = True
                elif op == "conversation":
                    _, conversation_id, session_key, session_id, last_response_id, seq_len, now = item
                    conn.execute(
                        """
                        INSERT INTO conversation_lineage(conversation_id, session_key, session_id, last_response_id, seq_len, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(conversation_id) DO UPDATE SET
                            session_key=excluded.session_key,
                            session_id=excluded.session_id,
                            last_response_id=excluded.last_response_id,
                            seq_len=excluded.seq_len,
                            updated_at=excluded.updated_at
                        """,
                        (conversation_id, session_key, session_id, last_response_id, int(seq_len), now),
                    )
                elif op == "alias":
                    _, alias_hash, session_key, session_id, seq_len, prefix_crc32, now = item
                    conn.execute(
                        """
                        INSERT INTO alias_lineage(alias_hash, session_key, session_id, seq_len, prefix_crc32, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(alias_hash) DO UPDATE SET
                            session_key=excluded.session_key,
                            session_id=excluded.session_id,
                            seq_len=excluded.seq_len,
                            prefix_crc32=excluded.prefix_crc32,
                            updated_at=excluded.updated_at
                        """,
                        (alias_hash, session_key, session_id, int(seq_len), int(prefix_crc32), now),
                    )
            if wrote_resp_obj and self.max_db_responses > 0 and (self._resp_write_count % 64 == 0):
                conn.execute(
                    """
                    DELETE FROM response_lineage
                    WHERE response_id IN (
                        SELECT response_id FROM response_lineage
                        WHERE response_json IS NOT NULL
                        ORDER BY updated_at DESC
                        LIMIT -1 OFFSET ?
                    )
                    """,
                    (self.max_db_responses,),
                )
            conn.commit()

    def _worker_loop(self) -> None:
        while True:
            item = self._write_q.get()
            batch: list[tuple] = []
            waiters: list[threading.Event] = []
            stop = False
            while True:
                kind = item[0]
                if kind == "flush":
                    waiters.append(item[1])
                elif kind == "stop":
                    waiters.append(item[1])
                    stop = True
                elif kind == "call":
                    try:
                        item[1]()
                    except Exception:
                        logger.debug("ResponseLineageStore background call failed", exc_info=True)
                else:
                    batch.append(item)
                if stop or len(batch) >= 128:
                    break
                try:
                    item = self._write_q.get_nowait()
                except queue.Empty:
                    break
            if batch:
                try:
                    self._apply_sql_batch(batch)
                except Exception:
                    logger.warning("ResponseLineageStore async SQLite commit failed", exc_info=True)
            for ev in waiters:
                ev.set()
            if stop:
                return

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        with self._mem_lock:
            if self._closed:
                return
            if self._worker is None or not self._worker.is_alive():
                t = threading.Thread(target=self._worker_loop, daemon=True, name="strata-lineage-writer")
                t.start()
                self._worker = t

    def _enqueue(self, item: tuple) -> None:
        if self._closed:
            return
        self._ensure_worker()
        try:
            self._write_q.put_nowait(item)
        except queue.Full:
            if item[0] not in ("flush", "stop", "call"):
                try:
                    self._apply_sql_batch([item])
                except Exception:
                    logger.warning("ResponseLineageStore sync fallback commit failed", exc_info=True)

    def submit_background(self, fn: Any) -> None:
        """Run a lightweight non-blocking post-turn hook (e.g. reaper mtime touch) on the lineage worker."""
        if self._closed:
            return
        self._enqueue(("call", fn))

    def flush(self, timeout: float = 5.0) -> bool:
        t = self._worker
        if t is None or not t.is_alive():
            return True
        ev = threading.Event()
        deadline = time.monotonic() + max(0.05, float(timeout))
        put_to = max(0.05, deadline - time.monotonic())
        try:
            self._write_q.put(("flush", ev), timeout=put_to)
        except queue.Full:
            return False
        rem = max(0.0, deadline - time.monotonic())
        return ev.wait(timeout=rem)

    def put_response(
        self,
        response_id: str,
        session_key: str,
        session_id: str,
        seq_len: int,
        prompt_crc32: int = 0,
        messages: list[dict] | None = None,
        *,
        endpoint: str = "",
        store_messages: bool | None = None,
        response_obj: dict | None = None,
    ) -> None:
        if not response_id or (not session_key and response_obj is None):
            return
        eff_skey = session_key or f"resp:{response_id}"
        now = time.time()
        keep_msgs = _should_store_response_messages(endpoint, response_id, store_messages)
        msgs_copy = list(messages) if (keep_msgs and messages is not None) else None
        resp_copy = None
        if isinstance(response_obj, dict):
            raw_obj = _fast_json_bytes(response_obj)
            if len(raw_obj) <= _MAX_RESPONSE_OBJ_BYTES:
                resp_copy = copy.deepcopy(response_obj)
        entry = {
            "response_id": response_id,
            "session_key": eff_skey,
            "session_id": session_id,
            "seq_len": int(seq_len),
            "prompt_crc32": int(prompt_crc32),
            "messages": msgs_copy,
            "updated_at": now,
        }
        if resp_copy is not None:
            entry["response_obj"] = resp_copy
        self._mem_put_response(response_id, entry)
        self._enqueue(("response", response_id, eff_skey, session_id, int(seq_len), int(prompt_crc32), msgs_copy, resp_copy, now))

    def get_response_object(self, response_id: str) -> dict | None:
        if not response_id:
            return None
        hit = self._mem_get(self._mem_responses, response_id)
        if hit is not None and isinstance(hit.get("response_obj"), dict):
            return copy.deepcopy(hit["response_obj"])
        w = self._worker
        if not self._closed and w is not None and w.is_alive() and w is not threading.current_thread():
            self.flush(timeout=1.0)
        with self._lock:
            if self._closed:
                return None
            conn = self._ensure_conn()
            row = conn.execute(
                "SELECT session_key, session_id, seq_len, prompt_crc32, messages_json, response_json, updated_at FROM response_lineage WHERE response_id=?",
                (response_id,),
            ).fetchone()
        if not row or not row[5]:
            return None
        updated_at = float(row[6])
        if self.ttl_sec > 0 and (time.time() - updated_at) > self.ttl_sec:
            return None
        try:
            obj = _decode_response_object_payload(row[5])
        except Exception:
            return None
        if not isinstance(obj, dict):
            return None
        msgs = None
        if row[4]:
            try:
                msgs = _decode_messages_payload(row[4])
            except Exception:
                msgs = None
        self._mem_put_response(
            response_id,
            {
                "response_id": response_id,
                "session_key": row[0],
                "session_id": row[1],
                "seq_len": int(row[2]),
                "prompt_crc32": int(row[3]),
                "messages": msgs,
                "response_obj": copy.deepcopy(obj),
                "updated_at": updated_at,
            },
        )
        return copy.deepcopy(obj)

    def get_response_input_items(self, response_id: str) -> list[dict] | None:
        row = self.get_response(response_id)
        if row is None:
            return None
        return _messages_to_input_items(row.get("messages"))

    def delete_response(self, response_id: str) -> bool:
        if not response_id:
            return False
        w = self._worker
        if not self._closed and w is not None and w.is_alive() and w is not threading.current_thread():
            self.flush(timeout=2.0)
        existed_mem = False
        with self._mem_lock:
            if response_id in self._mem_responses:
                self._mem_responses.pop(response_id, None)
                ev_sz = self._mem_response_sizes.pop(response_id, 0)
                self._mem_response_bytes = max(0, self._mem_response_bytes - ev_sz)
                existed_mem = True
        existed_db = False
        with self._lock:
            if not self._closed:
                conn = self._ensure_conn()
                cur = conn.execute("DELETE FROM response_lineage WHERE response_id=?", (response_id,))
                conn.commit()
                existed_db = cur.rowcount > 0
        return existed_mem or existed_db

    def get_response(self, response_id: str) -> dict | None:
        if not response_id:
            return None
        hit = self._mem_get(self._mem_responses, response_id)
        if hit is not None:
            if hit.get("messages") is not None:
                hit["messages"] = list(hit["messages"])
            return hit
        w = self._worker
        if not self._closed and w is not None and w.is_alive() and w is not threading.current_thread():
            self.flush(timeout=1.0)
        with self._lock:
            if self._closed:
                return None
            conn = self._ensure_conn()
            row = conn.execute(
                "SELECT session_key, session_id, seq_len, prompt_crc32, messages_json, updated_at FROM response_lineage WHERE response_id=?",
                (response_id,),
            ).fetchone()
        if not row:
            return None
        updated_at = float(row[5])
        if self.ttl_sec > 0 and (time.time() - updated_at) > self.ttl_sec:
            return None
        msgs = None
        if row[4]:
            try:
                msgs = _decode_messages_payload(row[4])
            except Exception:
                msgs = None
        res = {
            "response_id": response_id,
            "session_key": row[0],
            "session_id": row[1],
            "seq_len": int(row[2]),
            "prompt_crc32": int(row[3]),
            "messages": msgs,
            "updated_at": updated_at,
        }
        self._mem_put_response(response_id, res)
        out = dict(res)
        if out.get("messages") is not None:
            out["messages"] = list(out["messages"])
        return out

    def put_conversation(
        self,
        conversation_id: str,
        session_key: str,
        session_id: str,
        last_response_id: str = "",
        seq_len: int = 0,
    ) -> None:
        if not conversation_id or not session_key:
            return
        now = time.time()
        self._mem_put(
            self._mem_conversations,
            conversation_id,
            {
                "conversation_id": conversation_id,
                "session_key": session_key,
                "session_id": session_id,
                "last_response_id": last_response_id,
                "seq_len": int(seq_len),
                "updated_at": now,
            },
        )
        self._enqueue(("conversation", conversation_id, session_key, session_id, last_response_id, int(seq_len), now))

    def get_conversation(self, conversation_id: str) -> dict | None:
        if not conversation_id:
            return None
        hit = self._mem_get(self._mem_conversations, conversation_id)
        if hit is not None:
            return hit
        with self._lock:
            if self._closed:
                return None
            conn = self._ensure_conn()
            row = conn.execute(
                "SELECT session_key, session_id, last_response_id, seq_len, updated_at FROM conversation_lineage WHERE conversation_id=?",
                (conversation_id,),
            ).fetchone()
        if not row:
            return None
        res = {
            "conversation_id": conversation_id,
            "session_key": row[0],
            "session_id": row[1],
            "last_response_id": row[2],
            "seq_len": int(row[3]),
            "updated_at": float(row[4]),
        }
        self._mem_put(self._mem_conversations, conversation_id, res)
        return dict(res)

    def put_alias(
        self,
        alias_hash: str,
        session_key: str,
        session_id: str,
        seq_len: int,
        prefix_crc32: int = 0,
    ) -> None:
        if not alias_hash or not session_key:
            return
        now = time.time()
        self._mem_put(
            self._mem_aliases,
            alias_hash,
            {
                "alias_hash": alias_hash,
                "session_key": session_key,
                "session_id": session_id,
                "seq_len": int(seq_len),
                "prefix_crc32": int(prefix_crc32),
                "updated_at": now,
            },
        )
        self._enqueue(("alias", alias_hash, session_key, session_id, int(seq_len), int(prefix_crc32), now))

    def get_alias(self, alias_hash: str) -> dict | None:
        if not alias_hash:
            return None
        hit = self._mem_get(self._mem_aliases, alias_hash)
        if hit is not None:
            return hit
        with self._lock:
            if self._closed:
                return None
            conn = self._ensure_conn()
            row = conn.execute(
                "SELECT session_key, session_id, seq_len, prefix_crc32, updated_at FROM alias_lineage WHERE alias_hash=?",
                (alias_hash,),
            ).fetchone()
        if not row:
            return None
        res = {
            "alias_hash": alias_hash,
            "session_key": row[0],
            "session_id": row[1],
            "seq_len": int(row[2]),
            "prefix_crc32": int(row[3]),
            "updated_at": float(row[4]),
        }
        self._mem_put(self._mem_aliases, alias_hash, res)
        return dict(res)

    def prune_expired(
        self,
        *,
        ttl_sec: float | None = None,
        max_rows: int = 50000,
        vacuum_pages: int = 500,
        now: float | None = None,
        active_keys: Sequence[str] | set[str] | None = None,
        reaped_keys: Sequence[str] | set[str] | None = None,
        surviving_keys: Sequence[str] | set[str] | None = None,
        orphan_alias_grace_sec: float | None = None,
    ) -> dict:
        """Flush queued writes, prune expired/orphan rows + incremental_vacuum, and evict stale RAM entries."""
        self.flush(timeout=2.0)
        eff_ttl = float(self.ttl_sec if ttl_sec is None else ttl_sec)
        cur_time = time.time() if now is None else float(now)
        with self._lock:
            if self._closed:
                return {}
            conn = self._ensure_conn()
            stats = prune_lineage_sqlite(
                self.db_path,
                ttl_sec=eff_ttl,
                max_rows=max_rows,
                vacuum_pages=vacuum_pages,
                now=cur_time,
                active_keys=active_keys,
                reaped_keys=reaped_keys,
                surviving_keys=surviving_keys,
                orphan_alias_grace_sec=orphan_alias_grace_sec,
                conn=conn,
            )
        if eff_ttl > 0:
            cutoff = cur_time - eff_ttl
            with self._mem_lock:
                for k in [k for k, v in self._mem_responses.items() if float(v.get("updated_at", 0.0)) < cutoff]:
                    self._mem_responses.pop(k, None)
                    ev_sz = self._mem_response_sizes.pop(k, 0)
                    self._mem_response_bytes = max(0, self._mem_response_bytes - ev_sz)
                for k in [k for k, v in self._mem_conversations.items() if float(v.get("updated_at", 0.0)) < cutoff]:
                    self._mem_conversations.pop(k, None)
                for k in [k for k, v in self._mem_aliases.items() if float(v.get("updated_at", 0.0)) < cutoff]:
                    self._mem_aliases.pop(k, None)
        return stats

    def close(self, timeout: float = 5.0) -> None:
        t = self._worker
        drained = True
        if t is not None and t.is_alive():
            ev = threading.Event()
            deadline = time.monotonic() + max(0.1, float(timeout))
            try:
                self._write_q.put(("stop", ev), timeout=max(0.05, deadline - time.monotonic()))
                drained = ev.wait(timeout=max(0.05, deadline - time.monotonic()))
            except queue.Full:
                drained = False
            t.join(timeout=max(0.05, min(1.0, deadline - time.monotonic())))
        if not drained:
            # Bounded fallback: commit any remaining queued SQLite items before marking closed.
            rem_batch: list[tuple] = []
            while True:
                try:
                    item = self._write_q.get_nowait()
                except queue.Empty:
                    break
                if item[0] in ("response", "conversation", "alias"):
                    rem_batch.append(item)
                elif item[0] in ("flush", "stop"):
                    item[1].set()
            if rem_batch:
                try:
                    self._apply_sql_batch(rem_batch)
                except Exception:
                    logger.warning("ResponseLineageStore close fallback commit failed", exc_info=True)
        self._closed = True
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None


class InflightBaseHandle:
    """Singleflight promise + mid-flight follower atomic capture latch for inflight_base[H_k]
    with single-sibling leader promotion on abort/disconnect (zero stampede, zero hang)."""

    __slots__ = (
        "key",
        "event",
        "_lock",
        "_capture_requested",
        "_target_chunk",
        "_current_chunk",
        "completed",
        "cached_tokens",
        "aborted",
        "_waiters",
        "_sf",
    )

    def __init__(self, key: str, current_chunk: int = 0, sf: "BasePrefixSingleflight | None" = None) -> None:
        self.key = key
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._capture_requested = False
        self._target_chunk = 0
        self._current_chunk = int(current_chunk)
        self.completed = False
        self.cached_tokens = 0
        self.aborted = False
        self._waiters: collections.deque[tuple[threading.Event, threading.Event | None, list[str]]] = collections.deque()
        self._sf = sf

    @property
    def capture_requested(self) -> bool:
        with self._lock:
            return self._capture_requested

    @property
    def target_chunk(self) -> int:
        with self._lock:
            return self._target_chunk

    def advance_chunk(self, chunk_idx: int) -> None:
        with self._lock:
            if chunk_idx > self._current_chunk:
                self._current_chunk = int(chunk_idx)

    def request_capture(self, target_chunk: int) -> bool:
        """Follower arriving mid-prefill flips the atomic capture bit for any upcoming k* > current_chunk."""
        with self._lock:
            if target_chunk <= self._current_chunk:
                return False
            self._capture_requested = True
            if self._target_chunk == 0 or target_chunk < self._target_chunk:
                self._target_chunk = int(target_chunk)
            return True

    def consume_capture_bit(self, chunk_idx: int) -> bool:
        with self._lock:
            if not self._capture_requested:
                return False
            if self._target_chunk > 0 and chunk_idx < self._target_chunk:
                return False
            self._capture_requested = False
            self._target_chunk = 0
            return True

    def complete(self, cached_tokens: int) -> None:
        with self._lock:
            self.completed = True
            self.cached_tokens = int(cached_tokens)
            self.aborted = False
            waiters = list(self._waiters)
            self._waiters.clear()
        for wev, _wcancel, wstate in waiters:
            wstate[:] = ["completed"]
            wev.set()
        self.event.set()

    def abort(self) -> None:
        with self._lock:
            self.aborted = True
            waiters = list(self._waiters)
            self._waiters.clear()
        for wev, _wcancel, wstate in waiters:
            wstate[:] = ["aborted"]
            wev.set()
        self.event.set()

    def promote_one_waiter(self) -> bool:
        """Promote at most one non-cancelled waiting sibling to become the new leader.
        Returns True when a sibling took over (handle remains live); False when none remain."""
        with self._lock:
            if self.completed or self.aborted:
                return False
            while self._waiters:
                wev, wcancel, wstate = self._waiters.popleft()
                if wcancel is not None and wcancel.is_set():
                    wstate[:] = ["cancelled"]
                    wev.set()
                    continue
                wstate[:] = ["promoted"]
                wev.set()
                return True
            return False

    def _handoff_abandoned_promotion(self) -> None:
        """Release leadership cleanly if this waiter was promoted right as it cancelled/timed out."""
        sf = self._sf
        if sf is not None:
            sf.finish_leader(self.key, ok=False, promote_on_abort=True)
        elif not self.promote_one_waiter():
            self.abort()

    def wait_or_promote(self, timeout_s: float = 30.0, cancel: threading.Event | None = None) -> tuple[str, int]:
        """Bounded-timeout, cancel-safe wait supporting single-sibling leader promotion.
        Returns ('completed', cached_tokens), ('promoted', 0), ('cancelled', 0), ('timeout', 0), or ('aborted', 0)."""
        wev = threading.Event()
        wstate: list[str] = []
        entry = (wev, cancel, wstate)
        with self._lock:
            if self.completed and not self.aborted:
                return "completed", int(self.cached_tokens)
            if self.aborted:
                return "aborted", 0
            self._waiters.append(entry)
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while not wev.is_set():
            leave_reason = ""
            if cancel is not None and cancel.is_set():
                leave_reason = "cancelled"
            else:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    leave_reason = "timeout"
            if leave_reason:
                was_promoted = False
                was_completed = False
                completed_toks = 0
                with self._lock:
                    try:
                        self._waiters.remove(entry)
                        return leave_reason, 0
                    except ValueError:
                        st_race = wstate[0] if wstate else ""
                        if st_race == "promoted":
                            was_promoted = True
                        elif st_race != "cancelled" and leave_reason != "cancelled" and (st_race == "completed" or (self.completed and not self.aborted)):
                            was_completed = True
                            completed_toks = int(self.cached_tokens)
                if was_promoted:
                    self._handoff_abandoned_promotion()
                    return leave_reason, 0
                if was_completed:
                    return "completed", completed_toks
                return leave_reason, 0
            wev.wait(timeout=min(0.05, rem))
        with self._lock:
            try:
                self._waiters.remove(entry)
            except ValueError:
                pass
            st = wstate[0] if wstate else ("completed" if (self.completed and not self.aborted) else "aborted")
            toks_out = int(self.cached_tokens)
        if st == "completed":
            return "completed", toks_out
        if st == "promoted" and cancel is not None and cancel.is_set():
            self._handoff_abandoned_promotion()
            return "cancelled", 0
        return st, 0

    def wait(self, timeout_s: float = 30.0, cancel: threading.Event | None = None) -> bool:
        """Bounded-timeout, cancel-safe wait for leader capture completion."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while not self.event.is_set():
            if cancel is not None and cancel.is_set():
                return False
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return False
            self.event.wait(timeout=min(0.05, rem))
        return bool(self.completed and not self.aborted)


class BasePrefixSingleflight:
    """Per-base_key singleflight guard + inflight_base[H_k] promise/capture coordinator."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: set[str] = set()
        self._handles: dict[str, InflightBaseHandle] = {}

    def try_acquire(self, base_key: str) -> bool:
        k = normalize_nvme_key(base_key)
        if not k:
            return False
        with self._lock:
            if k in self._inflight:
                return False
            self._inflight.add(k)
            return True

    def release(self, base_key: str) -> None:
        k = normalize_nvme_key(base_key)
        if not k:
            return
        with self._lock:
            self._inflight.discard(k)
            h = self._handles.pop(k, None)
        if h is not None and not h.event.is_set():
            h.abort()

    def acquire_or_join(
        self,
        base_key: str,
        *,
        target_chunk: int = 1,
        current_chunk: int = 0,
    ) -> tuple[str, InflightBaseHandle | None]:
        """Cohort singleflight: first arrival becomes leader owning `inflight_base[H_k]`;
        concurrent followers join the handle and flip its mid-flight capture bit for `target_chunk`."""
        k = normalize_nvme_key(base_key)
        if not k:
            return "none", None
        with self._lock:
            existing = self._handles.get(k)
            if existing is not None:
                existing.request_capture(target_chunk)
                return "follower", existing
            handle = InflightBaseHandle(k, current_chunk=current_chunk, sf=self)
            self._handles[k] = handle
            self._inflight.add(k)
            return "leader", handle

    def finish_leader(self, base_key: str, cached_tokens: int = 0, *, ok: bool = True, promote_on_abort: bool = False) -> None:
        k = normalize_nvme_key(base_key)
        if not k:
            return
        with self._lock:
            handle = self._handles.get(k)
            if handle is not None and (not ok) and promote_on_abort:
                if handle.promote_one_waiter():
                    return
            self._inflight.discard(k)
            handle = self._handles.pop(k, None)
        if handle is not None:
            if ok:
                handle.complete(cached_tokens)
            else:
                handle.abort()

    def acquire_or_join_hierarchy(
        self,
        keys: Sequence[str],
        *,
        target_chunks: Sequence[int] | None = None,
        current_chunk: int = 0,
    ) -> tuple[str, InflightBaseHandle | None, str, tuple[str, ...]]:
        """L0 -> L1 -> L2 hierarchical singleflight deduplication.

        Given ordered prefix keys `[L0, L1, L2]` (coarsest to deepest):
        - If any level is already inflight, join the DEEPEST inflight level so forked
          agents share the deepest prefix work without stampeding.
        - Otherwise, atomically claim leadership of all distinct non-empty levels in
          canonical L0->L1->L2 order (deadlock-free).
        Returns `(role, handle, matched_key, owned_keys)`.
        """
        norm_pairs: list[tuple[str, int]] = []
        seen: set[str] = set()
        for idx, raw_k in enumerate(keys):
            nk = normalize_nvme_key(raw_k)
            if not nk or nk in seen:
                continue
            seen.add(nk)
            tc = int(target_chunks[idx]) if (target_chunks is not None and idx < len(target_chunks)) else 1
            norm_pairs.append((nk, max(1, tc)))
        if not norm_pairs:
            return "none", None, "", ()
        with self._lock:
            for nk, tc in reversed(norm_pairs):
                existing = self._handles.get(nk)
                if existing is not None:
                    existing.request_capture(tc)
                    return "follower", existing, nk, ()
            owned: list[str] = []
            deepest_handle: InflightBaseHandle | None = None
            for nk, _tc in norm_pairs:
                h = InflightBaseHandle(nk, current_chunk=current_chunk, sf=self)
                self._handles[nk] = h
                self._inflight.add(nk)
                owned.append(nk)
                deepest_handle = h
            return "leader", deepest_handle, owned[-1], tuple(owned)

    def finish_hierarchy(
        self,
        owned_keys: Sequence[str],
        cached_tokens_map: dict[str, int] | None = None,
        *,
        ok: bool = True,
        default_tokens: int = 0,
        promote_on_abort: bool = True,
    ) -> None:
        """Complete or abort/promote all levels owned by a hierarchical leader."""
        cmap = cached_tokens_map or {}
        for raw_k in owned_keys:
            nk = normalize_nvme_key(raw_k)
            if not nk:
                continue
            toks = int(cmap.get(raw_k, cmap.get(nk, default_tokens)) if ok else 0)
            self.finish_leader(nk, cached_tokens=toks, ok=ok, promote_on_abort=promote_on_abort)

    def hierarchy_guard(
        self,
        owned_keys: Sequence[str],
        *,
        promote_on_abort: bool = True,
    ) -> "SingleflightHierarchyGuard":
        return SingleflightHierarchyGuard(self, owned_keys, promote_on_abort=promote_on_abort)


class SingleflightHierarchyGuard:
    """RAII guard ensuring leader disconnect/exception promotes 1 sibling instead of hanging or stampeding."""

    def __init__(
        self,
        sf: BasePrefixSingleflight,
        owned_keys: Sequence[str],
        *,
        promote_on_abort: bool = True,
    ) -> None:
        self._sf = sf
        self._owned_keys = tuple(owned_keys)
        self._promote_on_abort = bool(promote_on_abort)
        self._finished = False

    def finish(self, cached_tokens_map: dict[str, int] | None = None, *, ok: bool = True, default_tokens: int = 0) -> None:
        if self._finished:
            return
        self._finished = True
        self._sf.finish_hierarchy(
            self._owned_keys,
            cached_tokens_map,
            ok=ok,
            default_tokens=default_tokens,
            promote_on_abort=self._promote_on_abort,
        )

    def __enter__(self) -> "SingleflightHierarchyGuard":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self._finished:
            self.finish(ok=False)
        return False


@dataclass(slots=True)
class SessionResolution:
    session_id: str
    session_key: str
    source: str
    expected_seq: int = 0
    expected_crc32: int = 0
    is_turn1: bool = False
    previous_messages: list[dict] | None = None
    conversation_id: str = ""
    previous_response_id: str = ""
    endpoint: str = ""
    store_response: bool = True
    expected_turn_k: int = 0
    expected_turn_crc32: int = 0
    cache_role: str = "session"


@dataclass(slots=True)
class BasePrefixInfo:
    base_key: str
    root_len: int
    root_ids: list[int]
    root_hash64: int = 0
    root_crc32: int = 0
    merkle_hashes: tuple[str, ...] = ()
    semantic_roots: tuple[int, ...] = ()
    tail_anchor_len: int = 0


def _msg_has_media(msg: Any) -> bool:
    if not isinstance(msg, dict):
        return False
    content = msg.get("content")
    if not isinstance(content, list):
        return False
    for item in content:
        if isinstance(item, dict) and (
            "image" in item or "image_url" in item or "video" in item or item.get("type") in ("image", "video")
        ):
            return True
    return False


def _encode_short_piece(svc: Any, text: str, plain: tuple = ()) -> list[int]:
    """Encode a short O(completion_tokens) string directly via svc.tok without 400K PromptEncoder scans."""
    tok = getattr(svc, "tok", None)
    if tok is None:
        return []
    if plain:
        return list(tok.encode(text, parse_special=True, plain=plain))
    return list(tok.encode(text, parse_special=True))


def _strip_gen_prompt_tokens(
    svc: Any,
    messages: list[dict],
    kwargs: dict | None,
    prompt_tokens: Sequence[int],
) -> tuple[str, list[int], Sequence[int]] | None:
    """
    Strip the rendered generation-prompt suffix from `prompt_tokens` in O(1) so post-turn HashV2
    lineage never re-renders or re-tokenizes the 400K conversation prefix.
    Returns (dummy_hist_str, dummy_hist_ids, hist_tokens_slice) or None when fallback is required.
    """
    tpl = getattr(svc, "template", None)
    tok = getattr(svc, "tok", None)
    if tpl is None or tok is None or not messages or not prompt_tokens:
        return None
    last_msg = messages[-1]
    if not isinstance(last_msg, dict) or last_msg.get("role") not in ("user", "tool"):
        return None
    kw = dict(kwargs or {})
    if getattr(svc, "effort_end", False):
        effort = kw.get("reasoning_effort")
        off = kw.get("enable_thinking") is False
        if off or effort not in (None, "", "xhigh", "high"):
            return None
    if kw.get("preserve_thinking") is False:
        has_query = False
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str) and not (c.strip().startswith("<tool_response>") and c.strip().endswith("</tool_response>")):
                    has_query = True
                    break
        if not has_query:
            return None
    if any(_msg_has_media(m) for m in messages):
        return None

    tfp = template_fingerprint(svc, kw)
    gkey = (id(tpl), id(tok), tfp)
    with _GEN_SUFFIX_CACHE_LOCK:
        cached = _GEN_SUFFIX_CACHE.get(gkey)
        if cached is not None:
            _GEN_SUFFIX_CACHE.move_to_end(gkey)
    if cached is None:
        dummy = [{"role": "user", "content": "x"}]
        kw_no_gen = dict(kw)
        kw_no_gen["add_generation_prompt"] = False
        kw_gen = dict(kw)
        kw_gen["add_generation_prompt"] = True
        try:
            d_hist = tpl.render(dummy, tools=None, **kw_no_gen)
            d_full = tpl.render(dummy, tools=None, **kw_gen)
        except Exception:
            return None
        if not d_full.startswith(d_hist):
            return None
        gen_str = d_full[len(d_hist):]
        d_hist_ids = _encode_short_piece(svc, d_hist)
        d_full_ids = _encode_short_piece(svc, d_full)
        gen_ids = _encode_short_piece(svc, gen_str) if gen_str else []
        if d_hist_ids + gen_ids != d_full_ids:
            return None
        cached = (d_hist, d_hist_ids, gen_ids)
        with _GEN_SUFFIX_CACHE_LOCK:
            _GEN_SUFFIX_CACHE[gkey] = cached
            _GEN_SUFFIX_CACHE.move_to_end(gkey)
            while len(_GEN_SUFFIX_CACHE) > _GEN_SUFFIX_CACHE_MAX:
                _GEN_SUFFIX_CACHE.popitem(last=False)

    d_hist, d_hist_ids, gen_ids = cached
    glen = len(gen_ids)
    if glen == 0:
        return d_hist, d_hist_ids, prompt_tokens
    if len(prompt_tokens) <= glen:
        return None
    if list(prompt_tokens[-glen:]) != gen_ids:
        return None
    return d_hist, d_hist_ids, prompt_tokens[:-glen]


def _encode_assistant_variant_tail(
    svc: Any,
    d_hist: str,
    d_hist_ids: list[int],
    kwargs: dict | None,
    variant: dict,
) -> list[int] | None:
    """Encode a single assistant message variant in O(completion_tokens) with boundary merge verification."""
    if _msg_has_media(variant):
        return None
    tpl = getattr(svc, "template", None)
    if tpl is None:
        return None
    kw_no_gen = dict(kwargs or {})
    kw_no_gen["add_generation_prompt"] = False
    dummy_msg = {"role": "user", "content": "x"}
    literals = getattr(svc, "literals", None) or ()
    try:
        if literals:
            from serve.frontend import mark_think_literals, unmark_think_literals
            marked_var, _, changed = mark_think_literals([variant], None, literals)
            d_both = tpl.render([dummy_msg] + marked_var, tools=None, **kw_no_gen)
            if not d_both.startswith(d_hist):
                return None
            var_str = d_both[len(d_hist):]
            plain = ()
            if changed:
                var_str, plain_list = unmark_think_literals(var_str, literals)
                plain = tuple(plain_list)
            var_ids = _encode_short_piece(svc, var_str, plain=plain)
        else:
            d_both = tpl.render([dummy_msg, variant], tools=None, **kw_no_gen)
            if not d_both.startswith(d_hist):
                return None
            var_str = d_both[len(d_hist):]
            var_ids = _encode_short_piece(svc, var_str)
    except Exception:
        return None

    if not var_ids:
        return None
    # Verify zero BPE merge across the message boundary on a tiny prefix (< 16 chars).
    probe_head = var_str[:32]
    if _encode_short_piece(svc, d_hist + probe_head) != d_hist_ids + _encode_short_piece(svc, probe_head):
        return None
    return var_ids


def _encode_with_svc_cache(svc: Any, rendered: str, plain: tuple = (), *, store: bool = False) -> list[int]:
    """Tokenize via Service.prompts (PromptEncoder) with optional store reuse when available."""
    prompts = getattr(svc, "prompts", None)
    if prompts is not None:
        return list(prompts.encode(rendered, plain=plain, store=store))
    tok = getattr(svc, "tok", None)
    if tok is None:
        return []
    if plain:
        return list(tok.encode(rendered, parse_special=True, plain=plain))
    return list(tok.encode(rendered, parse_special=True))


def _slice_prefix_through_last_assistant(
    svc: Any,
    msgs: list[dict],
    last_asst_idx: int,
    kwargs: dict | None,
    prompt_tokens: Sequence[int],
) -> list[int] | None:
    """Extract tokens of `msgs[:last_asst_idx + 1]` (add_generation_prompt=False) from `prompt_tokens` in O(tail)."""
    tpl = getattr(svc, "template", None)
    tok = getattr(svc, "tok", None)
    if tpl is None or tok is None or not prompt_tokens or last_asst_idx < 0:
        return None
    if last_asst_idx >= len(msgs) - 1:
        return None
    tail_msgs = msgs[last_asst_idx + 1:]
    if any(_msg_has_media(m) for m in msgs):
        return None
    kw = dict(kwargs or {})
    if getattr(svc, "effort_end", False):
        effort = kw.get("reasoning_effort")
        off = kw.get("enable_thinking") is False
        if off or effort not in (None, "", "xhigh", "high"):
            return None
    dummy = [{"role": "user", "content": "x"}]
    kw_no_gen = dict(kw)
    kw_no_gen["add_generation_prompt"] = False
    kw_gen = dict(kw)
    kw_gen["add_generation_prompt"] = True
    literals = getattr(svc, "literals", None) or ()
    try:
        if literals:
            from serve.frontend import mark_think_literals, unmark_think_literals
            m_base, _, ch_base = mark_think_literals(dummy, None, literals)
            d_base = tpl.render(m_base, tools=None, **kw_no_gen)
            plain_base: tuple = ()
            if ch_base:
                d_base, plain_base = unmark_think_literals(d_base, literals)
            m_ext, _, ch_ext = mark_think_literals(dummy + list(tail_msgs), None, literals)
            d_ext = tpl.render(m_ext, tools=None, **kw_gen)
            plain_ext: tuple = ()
            if ch_ext:
                d_ext, plain_ext = unmark_think_literals(d_ext, literals)
            if plain_base:
                return None
            plain_tail = plain_ext
        else:
            d_base = tpl.render(dummy, tools=None, **kw_no_gen)
            d_ext = tpl.render(dummy + list(tail_msgs), tools=None, **kw_gen)
            plain_tail = ()
    except Exception:
        return None
    if not d_ext.startswith(d_base):
        return None
    tail_str = d_ext[len(d_base):]
    if not tail_str:
        return None
    d_base_ids = _encode_short_piece(svc, d_base)
    tail_ids = _encode_short_piece(svc, tail_str, plain=plain_tail)
    d_ext_ids = _encode_short_piece(svc, d_ext, plain=plain_tail)
    if d_base_ids + tail_ids != d_ext_ids:
        return None
    tlen = len(tail_ids)
    if tlen <= 0 or len(prompt_tokens) <= tlen:
        return None
    if list(prompt_tokens[-tlen:]) != tail_ids:
        return None
    return list(prompt_tokens[:-tlen])


def _encode_messages_no_gen_prompt(
    svc: Any,
    messages: list[dict],
    tools: list[dict] | None,
    kwargs: dict | None,
    *,
    store_prompt_cache: bool = False,
) -> list[int]:
    """Render and tokenize `messages` with add_generation_prompt=False using LRU memo + PromptEncoder."""
    tpl = getattr(svc, "template", None)
    tok = getattr(svc, "tok", None)
    if tpl is None or tok is None:
        return []
    kw = dict(kwargs or {})
    kw["add_generation_prompt"] = False
    mfp = model_fingerprint(svc)
    tfp = template_fingerprint(svc, kw)
    canonical_sha = _canonical_messages_sha(messages, tools, kw)
    ckey = (mfp, tfp, canonical_sha)
    with _PREFIX_TOKEN_CACHE_LOCK:
        cached = _PREFIX_TOKEN_CACHE.get(ckey)
        if cached is not None:
            _PREFIX_TOKEN_CACHE.move_to_end(ckey)
            return list(cached)

    literals = getattr(svc, "literals", None) or ()
    try:
        if literals:
            from serve.frontend import mark_think_literals, unmark_think_literals
            marked, marked_tools, changed = mark_think_literals(messages, tools, literals)
            rendered = tpl.render(marked, tools=marked_tools, **kw)
            plain = ()
            if changed:
                rendered, plain = unmark_think_literals(rendered, literals)
            ids = _encode_with_svc_cache(svc, rendered, plain=plain, store=store_prompt_cache)
        else:
            rendered = tpl.render(messages, tools=tools, **kw)
            ids = _encode_with_svc_cache(svc, rendered, store=store_prompt_cache)
    except Exception:
        logger.warning("_encode_messages_no_gen_prompt failed", exc_info=True)
        return []

    if ids:
        with _PREFIX_TOKEN_CACHE_LOCK:
            _PREFIX_TOKEN_CACHE[ckey] = tuple(ids)
            _PREFIX_TOKEN_CACHE.move_to_end(ckey)
            while len(_PREFIX_TOKEN_CACHE) > _PREFIX_TOKEN_CACHE_MAX:
                _PREFIX_TOKEN_CACHE.popitem(last=False)
    return ids


def compute_prefix_alias(tenant_fp: str, model_fp: str, prefix_tokens: Sequence[int]) -> str:
    """Compute collision-free SHA256 alias over (tenant_fp, model_fp, tokens_through_assistant_k)."""
    h = hashlib.sha256()
    h.update(b"strata-alias-v2\x00")
    h.update(tenant_fp.encode("utf-8"))
    h.update(b"\x00")
    h.update(model_fp.encode("utf-8"))
    h.update(b"\x00")
    h.update(tokens_to_le_bytes(prefix_tokens))
    return h.hexdigest()


def _extract_explicit_raw(headers: Any, req: dict | None, endpoint: str) -> tuple[str, str]:
    """Extract raw explicit session identifier and its source."""
    hdr = header_get(headers, *_EXPLICIT_HEADERS)
    if hdr:
        return hdr, "header"
    if not isinstance(req, dict):
        return "", ""

    if endpoint == "responses":
        cm = req.get("client_metadata")
        if isinstance(cm, dict):
            csid = str(cm.get("session_id") or "").strip()
            ctid = str(cm.get("thread_id") or "").strip()
            if csid and ctid:
                return f"codex:{csid}:{ctid}", "client_metadata"
            if csid:
                return csid, "client_metadata"
        conv = req.get("conversation")
        conv_id = ""
        if isinstance(conv, str):
            conv_id = conv.strip()
        elif isinstance(conv, dict):
            conv_id = str(conv.get("id") or "").strip()
        if conv_id:
            return f"conv:{conv_id}", "conversation"

    meta = req.get("metadata")
    if isinstance(meta, dict):
        msid = str(meta.get("session_id") or "").strip()
        if msid:
            return msid, "metadata.session_id"
        muid = str(meta.get("user_id") or "").strip()
        if muid:
            m = _ANTHROPIC_USER_SESSION_RE.search(muid)
            if m:
                return f"session_{m.group(1)}", "metadata.user_id"
            return muid, "metadata.user_id"

    for field in ("project_id", "project", "session_id", "prompt_cache_key", "user"):
        val = str(req.get(field) or "").strip()
        if val:
            return val, field
    return "", ""


def _legacy_hash_v1(messages: list[dict] | None) -> str:
    if not messages or not (os.environ.get("STRATA_CONVERSATION_CACHE_DIR") or env_flag("STRATA_SESSION_HASH", "0")):
        return ""
    try:
        sys_lead = ""
        usr_lead = ""
        for m in messages:
            role = m.get("role")
            if role == "system" and not sys_lead:
                content = m.get("content")
                if isinstance(content, str):
                    sys_lead = content[:256]
                elif isinstance(content, list):
                    sys_lead = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))[:256]
            elif role == "user" and not usr_lead:
                content = m.get("content")
                if isinstance(content, str):
                    usr_lead = content[:256]
                elif isinstance(content, list):
                    usr_lead = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))[:256]
            if sys_lead and usr_lead:
                break
        if sys_lead or usr_lead:
            key = f"{sys_lead}\x00{usr_lead}"
            return "hash-" + hashlib.sha256(key.encode("utf-8", errors="ignore")).hexdigest()[:16]
    except Exception:
        pass
    return ""


def resolve_and_acquire_session(
    svc: Any,
    headers: Any,
    req: dict | None,
    endpoint: str,
    *,
    messages: list[dict] | None = None,
    tools: list[dict] | None = None,
    kwargs: dict | None = None,
    lineage_store: ResponseLineageStore | None = None,
    allow_hash_v2: bool = True,
    prompt_tokens: Sequence[int] | None = None,
) -> SessionResolution:
    """
    Unified session resolution across /v1/chat/completions ('openai'), /v1/responses ('responses'),
    and /v1/messages ('anthropic').
    """
    unified_on = env_flag("STRATA_UNIFIED_SESSION_LEASE", "0")
    hash_v2_on = env_flag("STRATA_SESSION_HASH_V2", "0")
    req_dict = req if isinstance(req, dict) else {}
    store_resp = (req_dict.get("store") is not False) if endpoint == "responses" else False
    msgs = messages or []
    last_asst_idx = max(
        (i for i, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "assistant"),
        default=-1,
    )

    # Priority 1a: /v1/responses previous_response_id lineage chain.
    prev_resp_id = str(req_dict.get("previous_response_id") or "").strip() if endpoint == "responses" else ""
    resp_store_on = env_flag("STRATA_RESPONSES_STORE", "0")
    if (unified_on or resp_store_on) and prev_resp_id and lineage_store is not None:
        row = lineage_store.get_response(prev_resp_id)
        if row is not None:
            return SessionResolution(
                session_id=row["session_id"],
                session_key=row["session_key"],
                source="previous_response_id",
                expected_seq=row["seq_len"],
                expected_crc32=row["prompt_crc32"],
                previous_messages=row.get("messages"),
                previous_response_id=prev_resp_id,
                endpoint=endpoint,
                store_response=store_resp,
            )

    # Priority 1b: Explicit headers / conversation / metadata / prompt_cache_key.
    raw_sid, src = _extract_explicit_raw(headers, req_dict, endpoint)
    conv_id = ""
    if endpoint == "responses":
        conv = req_dict.get("conversation")
        if isinstance(conv, str):
            conv_id = conv.strip()
        elif isinstance(conv, dict):
            conv_id = str(conv.get("id") or "").strip()
        if unified_on and conv_id and lineage_store is not None and not header_get(headers, *_EXPLICIT_HEADERS):
            crow = lineage_store.get_conversation(conv_id)
            if crow is not None:
                return SessionResolution(
                    session_id=crow["session_id"],
                    session_key=crow["session_key"],
                    source="conversation",
                    expected_seq=crow["seq_len"],
                    conversation_id=conv_id,
                    previous_response_id=prev_resp_id,
                    endpoint=endpoint,
                    store_response=store_resp,
                )

    if raw_sid:
        skey = normalize_nvme_key(raw_sid)
        return SessionResolution(
            session_id=raw_sid,
            session_key=skey,
            source=src,
            is_turn1=(last_asst_idx < 0),
            conversation_id=conv_id,
            previous_response_id=prev_resp_id,
            endpoint=endpoint,
            store_response=store_resp,
        )

    # Priority 2: STRATA_SESSION_HASH_V2 (collision-proof Turn-1 UUIDv4 + post-turn token prefix alias).
    if hash_v2_on and allow_hash_v2:
        if last_asst_idx < 0:
            skey = hashlib.sha256(uuid.uuid4().bytes).hexdigest()
            return SessionResolution(
                session_id=f"v2-{skey[:16]}",
                session_key=skey,
                source="hash_v2_turn1",
                is_turn1=True,
                conversation_id=conv_id,
                previous_response_id=prev_resp_id,
                endpoint=endpoint,
                store_response=store_resp,
            )
        prehydrate_v2 = env_flag("STRATA_HASH_V2_PREHYDRATE", "0")
        prefix_tokens: list[int] | None = None
        if prehydrate_v2 and prompt_tokens:
            prefix_tokens = _slice_prefix_through_last_assistant(
                svc, msgs, last_asst_idx, kwargs, prompt_tokens
            )
            if prefix_tokens:
                kw_ng = dict(kwargs or {})
                kw_ng["add_generation_prompt"] = False
                mfp_c = model_fingerprint(svc)
                tfp_c = template_fingerprint(svc, kw_ng)
                c_sha = _canonical_messages_sha(msgs[: last_asst_idx + 1], tools, kw_ng)
                ckey_c = (mfp_c, tfp_c, c_sha)
                with _PREFIX_TOKEN_CACHE_LOCK:
                    _PREFIX_TOKEN_CACHE[ckey_c] = tuple(prefix_tokens)
                    _PREFIX_TOKEN_CACHE.move_to_end(ckey_c)
                    while len(_PREFIX_TOKEN_CACHE) > _PREFIX_TOKEN_CACHE_MAX:
                        _PREFIX_TOKEN_CACHE.popitem(last=False)
        if not prefix_tokens:
            prefix_tokens = _encode_messages_no_gen_prompt(
                svc,
                msgs[: last_asst_idx + 1],
                tools,
                kwargs,
                store_prompt_cache=prehydrate_v2,
            )
        if prefix_tokens:
            tfp = tenant_fingerprint(headers)
            mfp = model_fingerprint(svc)
            alias_h = compute_prefix_alias(tfp, mfp, prefix_tokens)
            if lineage_store is not None:
                hit = lineage_store.get_alias(alias_h)
                turn_k_on = env_flag("STRATA_TURN_K_LINEAGE", "0")
                tk_hit = None
                if turn_k_on and last_asst_idx > 0:
                    tk_toks = _encode_messages_no_gen_prompt(
                        svc, msgs[:last_asst_idx], tools, kwargs, store_prompt_cache=False
                    )
                    if tk_toks:
                        tk_hit = lineage_store.get_alias(compute_prefix_alias(tfp, mfp, tk_toks))
                if hit is not None:
                    exp_tk = int(tk_hit["seq_len"]) if (tk_hit is not None and tk_hit["session_key"] == hit["session_key"]) else 0
                    exp_tk_crc = int(tk_hit["prefix_crc32"]) if (exp_tk > 0 and tk_hit is not None) else 0
                    return SessionResolution(
                        session_id=hit["session_id"],
                        session_key=hit["session_key"],
                        source="hash_v2_alias",
                        expected_seq=hit["seq_len"],
                        expected_crc32=hit["prefix_crc32"],
                        conversation_id=conv_id,
                        previous_response_id=prev_resp_id,
                        endpoint=endpoint,
                        store_response=store_resp,
                        expected_turn_k=exp_tk,
                        expected_turn_crc32=exp_tk_crc,
                    )
                if tk_hit is not None:
                    return SessionResolution(
                        session_id=tk_hit["session_id"],
                        session_key=tk_hit["session_key"],
                        source="hash_v2_turn_k_alias",
                        expected_seq=tk_hit["seq_len"],
                        expected_crc32=tk_hit["prefix_crc32"],
                        conversation_id=conv_id,
                        previous_response_id=prev_resp_id,
                        endpoint=endpoint,
                        store_response=store_resp,
                        expected_turn_k=int(tk_hit["seq_len"]),
                        expected_turn_crc32=int(tk_hit["prefix_crc32"]),
                    )
        skey = hashlib.sha256(uuid.uuid4().bytes).hexdigest()
        return SessionResolution(
            session_id=f"v2-{skey[:16]}",
            session_key=skey,
            source="hash_v2_miss",
            conversation_id=conv_id,
            previous_response_id=prev_resp_id,
            endpoint=endpoint,
            store_response=store_resp,
        )

    # Fallback: legacy STRATA_SESSION_HASH=1 behavior when hash_v2 is off.
    legacy = _legacy_hash_v1(messages)
    if legacy:
        return SessionResolution(
            session_id=legacy,
            session_key=normalize_nvme_key(legacy),
            source="hash_v1",
            is_turn1=(last_asst_idx < 0),
            conversation_id=conv_id,
            previous_response_id=prev_resp_id,
            endpoint=endpoint,
            store_response=store_resp,
        )
    if prev_resp_id:
        skey = normalize_nvme_key(f"resp:{prev_resp_id}")
        return SessionResolution(
            session_id=f"resp-{skey[:16]}",
            session_key=skey,
            source="previous_response_id_fallback",
            previous_response_id=prev_resp_id,
            endpoint=endpoint,
            store_response=store_resp,
        )
    if (unified_on or resp_store_on) and endpoint == "responses" and (allow_hash_v2 or not hash_v2_on):
        skey = hashlib.sha256(uuid.uuid4().bytes).hexdigest()
        return SessionResolution(
            session_id=f"resp-{skey[:16]}",
            session_key=skey,
            source="responses_turn1",
            is_turn1=True,
            conversation_id=conv_id,
            previous_response_id=prev_resp_id,
            endpoint=endpoint,
            store_response=store_resp,
        )
    return SessionResolution(session_id="", session_key="", source="none", endpoint=endpoint, store_response=store_resp)


def _compute_prefix_alias_bytes(tenant_fp: str, model_fp: str, prefix_bytes: bytes, suffix_bytes: bytes = b"") -> str:
    h = hashlib.sha256()
    h.update(b"strata-alias-v2\x00")
    h.update(tenant_fp.encode("utf-8"))
    h.update(b"\x00")
    h.update(model_fp.encode("utf-8"))
    h.update(b"\x00")
    if prefix_bytes:
        h.update(prefix_bytes)
    if suffix_bytes:
        h.update(suffix_bytes)
    return h.hexdigest()


def record_turn_lineage(
    svc: Any,
    headers: Any,
    resolution: SessionResolution,
    *,
    messages: list[dict] | None,
    tools: list[dict] | None,
    kwargs: dict | None,
    prompt_tokens: Sequence[int],
    generated_tokens: Sequence[int],
    assistant_message: dict | None = None,
    response_id: str = "",
    lineage_store: ResponseLineageStore | None = None,
    reaper: Any = None,
    endpoint: str = "",
    store_messages: bool | None = None,
    cache_role: str = "session",
    response_obj: dict | None = None,
) -> None:
    """Register post-turn response_id, conversation_id, and O(completion_tokens) hash_v2 aliases."""
    if cache_role == "ephemeral" or getattr(resolution, "cache_role", "session") == "ephemeral":
        return
    if not resolution.session_key:
        return
    plen = len(prompt_tokens)
    glen = len(generated_tokens)
    full_len = plen + glen
    hash_v2_on = env_flag("STRATA_SESSION_HASH_V2", "0")

    prompt_bytes = b""
    gen_bytes = b""
    full_crc = 0
    if lineage_store is not None and (response_id or hash_v2_on):
        prompt_bytes = tokens_to_le_bytes(prompt_tokens)
        gen_bytes = tokens_to_le_bytes(generated_tokens)
        if prompt_bytes or gen_bytes:
            c = zlib.crc32(prompt_bytes)
            if gen_bytes:
                c = zlib.crc32(gen_bytes, c)
            full_crc = int(c & 0xFFFFFFFF)

    if lineage_store is not None:
        try:
            norm_asst = (
                _normalize_assistant_message(assistant_message, tools)
                if isinstance(assistant_message, dict)
                else assistant_message
            )
            if response_id:
                eff_ep = endpoint or getattr(resolution, "endpoint", "") or ""
                if store_messages is not None:
                    keep_msgs = bool(store_messages)
                elif eff_ep.strip().lower() in _RESPONSES_ENDPOINTS:
                    keep_msgs = bool(getattr(resolution, "store_response", True))
                else:
                    keep_msgs = _should_store_response_messages(eff_ep, response_id)
                updated_msgs = None
                if keep_msgs:
                    updated_msgs = list(messages or [])
                    if norm_asst is not None:
                        updated_msgs.append(norm_asst)
                lineage_store.put_response(
                    response_id,
                    resolution.session_key,
                    resolution.session_id,
                    full_len,
                    prompt_crc32=full_crc,
                    messages=updated_msgs,
                    endpoint=eff_ep,
                    store_messages=keep_msgs,
                    response_obj=response_obj,
                )
            if resolution.conversation_id:
                lineage_store.put_conversation(
                    resolution.conversation_id,
                    resolution.session_key,
                    resolution.session_id,
                    last_response_id=response_id,
                    seq_len=full_len,
                )
            if hash_v2_on:
                tfp = tenant_fingerprint(headers)
                mfp = model_fingerprint(svc)
                # Register alias for the rendered history including the assistant turn in O(completion_tokens).
                if messages is not None and isinstance(norm_asst, dict):
                    stripped_ctx = _strip_gen_prompt_tokens(svc, messages, kwargs, prompt_tokens)
                    hist_bytes = b""
                    hist_crc = 0
                    if stripped_ctx is not None:
                        d_hist, d_hist_ids, hist_toks = stripped_ctx
                        hist_len_bytes = len(hist_toks) * 4
                        hist_bytes = prompt_bytes[:hist_len_bytes] if len(prompt_bytes) >= hist_len_bytes else tokens_to_le_bytes(hist_toks)
                        hist_crc = zlib.crc32(hist_bytes) if hist_bytes else 0
                    prehydrate_v2 = env_flag("STRATA_HASH_V2_PREHYDRATE", "0")
                    kw_no_gen_lin: dict | None = None
                    tfp_no_gen_lin = ""
                    if prehydrate_v2:
                        kw_no_gen_lin = dict(kwargs or {})
                        kw_no_gen_lin["add_generation_prompt"] = False
                        tfp_no_gen_lin = template_fingerprint(svc, kw_no_gen_lin)
                    base_lin_hasher = None
                    active_memo = get_active_request_hash_memo()
                    for variant in _assistant_variants(norm_asst, tools, _already_normalized=True):
                        var_ids = (
                            _encode_assistant_variant_tail(svc, stripped_ctx[0], stripped_ctx[1], kwargs, variant)
                            if stripped_ctx is not None
                            else None
                        )
                        if var_ids is not None:
                            var_bytes = tokens_to_le_bytes(var_ids)
                            ah = _compute_prefix_alias_bytes(tfp, mfp, hist_bytes, var_bytes)
                            rcrc = int(zlib.crc32(var_bytes, hist_crc) & 0xFFFFFFFF)
                            lineage_store.put_alias(
                                ah,
                                resolution.session_key,
                                resolution.session_id,
                                full_len,
                                prefix_crc32=rcrc,
                            )
                            if prehydrate_v2 and stripped_ctx is not None and kw_no_gen_lin is not None:
                                if base_lin_hasher is None:
                                    base_lin_hasher = _canonical_prefix_hasher(messages, tools, kw_no_gen_lin, memo=active_memo)
                                vh = base_lin_hasher.copy()
                                vh.update(_msg_digest(variant, active_memo))
                                c_sha = vh.hexdigest()
                                ckey = (mfp, tfp_no_gen_lin, c_sha)
                                full_prefix_tup = tuple(stripped_ctx[2]) + tuple(var_ids)
                                with _PREFIX_TOKEN_CACHE_LOCK:
                                    _PREFIX_TOKEN_CACHE[ckey] = full_prefix_tup
                                    _PREFIX_TOKEN_CACHE.move_to_end(ckey)
                                    while len(_PREFIX_TOKEN_CACHE) > _PREFIX_TOKEN_CACHE_MAX:
                                        _PREFIX_TOKEN_CACHE.popitem(last=False)
                        else:
                            rendered_tokens = _encode_messages_no_gen_prompt(svc, list(messages) + [variant], tools, kwargs)
                            if rendered_tokens:
                                rbytes = tokens_to_le_bytes(rendered_tokens)
                                ah = _compute_prefix_alias_bytes(tfp, mfp, rbytes)
                                lineage_store.put_alias(
                                    ah,
                                    resolution.session_key,
                                    resolution.session_id,
                                    full_len,
                                    prefix_crc32=int(zlib.crc32(rbytes) & 0xFFFFFFFF),
                                )
                # Opt-in STRATA_TURN_K_LINEAGE=1 (turn-checkpoint rehydrate continuity): register pre-<think>
                # turn_k prompt checkpoint alias so evicted sessions rehydrate cleanly to turn_k.
                if env_flag("STRATA_TURN_K_LINEAGE", "0") and messages is not None:
                    tk_bytes = b""
                    tk_len = 0
                    tk_crc = 0
                    if stripped_ctx is not None and hist_bytes:
                        tk_len = len(stripped_ctx[2])
                        tk_bytes = hist_bytes
                        tk_crc = int(hist_crc & 0xFFFFFFFF)
                    else:
                        tk_toks = _encode_messages_no_gen_prompt(svc, list(messages), tools, kwargs)
                        if tk_toks:
                            tk_len = len(tk_toks)
                            tk_bytes = tokens_to_le_bytes(tk_toks)
                            tk_crc = int(zlib.crc32(tk_bytes) & 0xFFFFFFFF) if tk_bytes else 0
                    if 0 < tk_len <= plen and tk_bytes:
                        ah_tk = _compute_prefix_alias_bytes(tfp, mfp, tk_bytes)
                        lineage_store.put_alias(
                            ah_tk,
                            resolution.session_key,
                            resolution.session_id,
                            tk_len,
                            prefix_crc32=tk_crc,
                        )
                # Also register exact token-level alias for raw token-stream continuations.
                if full_len > 0:
                    ah_tok = _compute_prefix_alias_bytes(tfp, mfp, prompt_bytes, gen_bytes)
                    lineage_store.put_alias(
                        ah_tok,
                        resolution.session_key,
                        resolution.session_id,
                        full_len,
                        prefix_crc32=full_crc,
                    )
        except Exception:
            logger.warning("record_turn_lineage post-turn registration failed", exc_info=True)

    if reaper is not None:
        skey = resolution.session_key
        if lineage_store is not None and hasattr(lineage_store, "submit_background"):
            lineage_store.submit_background(lambda _r=reaper, _k=skey: _r.touch_key(_k, is_base=False))
        else:
            try:
                reaper.touch_key(skey, is_base=False)
            except Exception:
                logger.debug("reaper.touch_key failed", exc_info=True)


def _normalize_assistant_message(msg: dict, tools: list[dict] | None = None) -> dict:
    """Normalize wire-format assistant messages (e.g. OpenAI JSON-string tool_calls[].function.arguments,
    content=None) into template-ready dict mappings matching serve.frontend.openai_to_messages without
    mutating the caller's response object."""
    norm = dict(msg)
    if norm.get("content") is None:
        norm["content"] = ""
    raw_calls = norm.get("tool_calls")
    if isinstance(raw_calls, list) and raw_calls:
        from serve.frontend import declared_parameters, tool_arguments
        norm_calls: list[dict] = []
        for c in raw_calls:
            if not isinstance(c, dict):
                continue
            fn = c.get("function", c)
            if not isinstance(fn, dict):
                continue
            fn_name = fn.get("name")
            fn_args = fn.get("arguments")
            parsed_args = (
                fn_args
                if isinstance(fn_args, dict)
                else tool_arguments(fn_args, declared_parameters(tools, fn_name))
            )
            norm_calls.append({"function": {"name": fn_name, "arguments": parsed_args}})
        norm["tool_calls"] = norm_calls
    return norm


def _assistant_variants(msg: dict, tools: list[dict] | None = None, *, _already_normalized: bool = False) -> list[dict]:
    """Return normalized full assistant message and reasoning-stripped copy (for OpenAI clients)."""
    norm = msg if _already_normalized else _normalize_assistant_message(msg, tools)
    out = [norm]
    if norm.get("reasoning_content"):
        stripped = {k: v for k, v in norm.items() if k != "reasoning_content"}
        out.append(stripped)
    return out


def _anthropic_block_has_cache_control(blk: Any) -> bool:
    """Return True if an Anthropic block (or nested tool_result.content[] block) carries cache_control."""
    if not isinstance(blk, dict):
        return False
    if isinstance(blk.get("cache_control"), dict):
        return True
    if blk.get("type") == "tool_result":
        nested = blk.get("content")
        if isinstance(nested, list):
            for nb in nested:
                if isinstance(nb, dict) and isinstance(nb.get("cache_control"), dict):
                    return True
    return False


def _anthropic_emitted_counts(rm: dict) -> tuple[int, int, bool]:
    """Mirror frontend.anthropic_to_messages emission count for one raw Anthropic message.
    Returns (tool_result_count, total_emitted_count, has_residual_message)."""
    content = rm.get("content")
    if isinstance(content, str):
        return 0, 1, True
    if not isinstance(content, list):
        return 0, 0, False
    has_tr = any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
    has_img = any(isinstance(b, dict) and b.get("type") in ("image", "image_url") for b in content)
    if rm.get("role") == "user" and has_img and not has_tr:
        return 0, 1, True
    tr_count = 0
    has_residual = False
    for b in content:
        if not isinstance(b, dict):
            continue
        kind = b.get("type")
        if kind == "tool_result":
            tr_count += 1
        elif kind in ("text", "image", "image_url", "thinking", "tool_use"):
            has_residual = True
        elif kind == "tool_addition" and rm.get("role") == "system":
            if isinstance(b.get("tool"), dict) and b["tool"].get("name"):
                has_residual = True
    return tr_count, tr_count + (1 if has_residual else 0), has_residual


def _anthropic_cache_control_cut(req: dict, messages: list[dict]) -> list[dict] | None:
    """Extract prefix up to the last valid Anthropic cache_control breakpoint (up to Anthropic's 4-breakpoint limit).
    Correctly aligns emitted counts when tool_result blocks expand to multiple role='tool' messages,
    handles nested tool_result.content[] cache_control, top-level/system/tools-only cache_control,
    and falls back to the previous breakpoint or system prefix when cache_control sits on the final message."""
    raw_msgs = req.get("messages")
    lead_sys = 0
    while lead_sys < len(messages) and isinstance(messages[lead_sys], dict) and messages[lead_sys].get("role") == "system":
        lead_sys += 1

    top_cc = isinstance(req.get("cache_control"), dict)
    bp_count = 0
    sys_has_cc = False
    sys_val = req.get("system")
    if isinstance(sys_val, list):
        for blk in sys_val:
            if isinstance(blk, dict) and isinstance(blk.get("cache_control"), dict):
                sys_has_cc = True
                bp_count += 1
    tools_has_cc = False
    tools_val = req.get("tools")
    if isinstance(tools_val, list):
        for tool in tools_val:
            if isinstance(tool, dict) and isinstance(tool.get("cache_control"), dict):
                tools_has_cc = True
                bp_count += 1

    valid_cuts: list[int] = []
    if sys_has_cc or tools_has_cc:
        if lead_sys > 0:
            valid_cuts.append(lead_sys)

    if isinstance(raw_msgs, list):
        emitted_cursor = lead_sys
        for rm in raw_msgs:
            if not isinstance(rm, dict):
                continue
            tr_count, total_emitted, has_residual = _anthropic_emitted_counts(rm)
            content = rm.get("content")
            if isinstance(content, list):
                tr_seen = 0
                raw_msg_bp_cuts: list[int] = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    is_tr = blk.get("type") == "tool_result"
                    if is_tr:
                        tr_seen += 1
                    if _anthropic_block_has_cache_control(blk):
                        bp_count += 1
                        if bp_count > 4:
                            logger.warning("Anthropic request has %d cache_control breakpoints (>4); ignoring extras", bp_count)
                            continue
                        if is_tr and not has_residual:
                            raw_msg_bp_cuts.append(emitted_cursor + tr_seen)
                        elif is_tr and has_residual:
                            raw_msg_bp_cuts.append(emitted_cursor + min(tr_seen, tr_count))
                        else:
                            raw_msg_bp_cuts.append(emitted_cursor + total_emitted)
                for c in raw_msg_bp_cuts:
                    if 0 < c < len(messages):
                        valid_cuts.append(c)
            emitted_cursor += total_emitted

    if valid_cuts:
        cut = max(valid_cuts)
        return messages[:cut] if 0 < cut < len(messages) else None
    if top_cc and lead_sys > 0 and lead_sys < len(messages):
        return messages[:lead_sys]
    return None


def _fast_cut_root_ids_from_hint(
    svc: Any,
    root_msgs: list[dict],
    tools: list[dict] | None,
    kw: dict,
    full_ids: Sequence[int],
    prepared_hint: tuple | None,
) -> list[int] | None:
    """Fail-closed O(1)-tokenization cut of `root_msgs` using (hist_str, hist_plain, hist_marks)
    from svc.prepare(). Returns None on any non-boundary or ambiguous template so the caller
    falls back cleanly to full `_encode_messages_no_gen_prompt`."""
    if not prepared_hint or len(prepared_hint) < 3:
        return None
    hint_str, hint_plain, hint_marks = prepared_hint[0], prepared_hint[1], prepared_hint[2]
    if not isinstance(hint_str, str) or not hint_marks:
        return None
    tpl = getattr(svc, "template", None)
    tok = getattr(svc, "tok", None)
    if tpl is None or tok is None:
        return None
    literals = getattr(svc, "literals", None) or ()
    try:
        if literals:
            from serve.frontend import mark_think_literals, unmark_think_literals
            marked, marked_tools, changed = mark_think_literals(root_msgs, tools, literals)
            root_str = tpl.render(marked, tools=marked_tools, **kw)
            root_plain: tuple = ()
            if changed:
                root_str, rp_list = unmark_think_literals(root_str, literals)
                root_plain = tuple(rp_list)
        else:
            root_str = tpl.render(root_msgs, tools=tools, **kw)
            root_plain = ()
    except Exception:
        return None

    cut_c = len(root_str)
    if cut_c <= 0 or cut_c > len(hint_str) or not hint_str.startswith(root_str):
        return None

    hp = tuple(hint_plain or ())
    if hp:
        for s_i, e_i in hp:
            if s_i < cut_c < e_i:
                return None
        prefix_plain = tuple((s_i, e_i) for s_i, e_i in hp if e_i <= cut_c)
        if prefix_plain != root_plain:
            return None
    elif root_plain:
        return None

    # Locate the last special-token boundary (char_end, tok_end) at or before cut_c.
    mark_chars = [m[0] for m in hint_marks]
    idx = bisect.bisect_right(mark_chars, cut_c) - 1
    if idx < 0:
        return None
    m_char, m_tok = hint_marks[idx]
    if m_tok <= 0 or m_tok > len(full_ids):
        return None

    # Case A: root_str terminates directly on a special-token match (zero trailing chars).
    if m_char == cut_c:
        return list(full_ids[:m_tok])

    # Case B: tiny trailing delimiter (e.g. '\n' between <|im_end|> and <|im_start|>) strictly isolated
    # between the special token ending at m_char and a special token starting right at cut_c (or EOF).
    tail_len = cut_c - m_char
    if tail_len <= 0 or tail_len > 32:
        return None
    if hp and any(s_i < cut_c and e_i > m_char for s_i, e_i in hp):
        return None

    raw_tok = getattr(tok, "_tok", tok)
    special_re = getattr(raw_tok, "_special_re", None)
    clean_right_boundary = (cut_c == len(hint_str))
    if not clean_right_boundary:
        if hp and any(s_i <= cut_c < e_i for s_i, e_i in hp):
            return None
        if special_re is not None and (idx + 1) < len(hint_marks):
            next_m_char = hint_marks[idx + 1][0]
            m_next = special_re.match(hint_str, cut_c)
            clean_right_boundary = (
                m_next is not None
                and m_next.start() == cut_c
                and m_next.end() == next_m_char
            )
        else:
            # Fail closed when we cannot prove the next special-token boundary starts at cut_c.
            return None
    if not clean_right_boundary:
        return None

    tail_str = root_str[m_char:cut_c]
    try:
        tail_ids = raw_tok.encode(tail_str, parse_special=True)
    except Exception:
        return None
    end_tok = m_tok + len(tail_ids)
    if end_tok > len(full_ids):
        return None
    if list(full_ids[m_tok:end_tok]) != list(tail_ids):
        return None
    return list(full_ids[:end_tok])


def extract_base_prefix(
    svc: Any,
    req: dict | None,
    messages: list[dict],
    tools: list[dict] | None,
    kwargs: dict | None,
    full_ids: Sequence[int],
    endpoint: str,
    *,
    prepared_hint: tuple | None = None,
    full_ids_mv: memoryview | None = None,
    cache_role: str = "session",
) -> BasePrefixInfo | None:
    """
    Extract canonical static root prefix (system+tools / instructions+tools / Anthropic cache_control).
    Gates on root_len >= STRATA_BASE_MIN_TOKENS, len(full_ids) > root_len, and exact token prefix parity.
    """
    merkle_on = env_flag("STRATA_MERKLE_CACHE", "0")
    if not env_flag("STRATA_BASE_PREFIX_CLONE", "0") and not merkle_on:
        return None
    if not messages or not full_ids:
        return None
    default_min = 256 if merkle_on else 2048
    min_tokens = max(1, env_int("STRATA_BASE_MIN_TOKENS", default_min))

    root_msgs: list[dict] | None = None
    if endpoint == "anthropic" and isinstance(req, dict):
        root_msgs = _anthropic_cache_control_cut(req, messages)
    if root_msgs is None:
        lead = 0
        while lead < len(messages) and isinstance(messages[lead], dict) and messages[lead].get("role") in ("system", "developer"):
            lead += 1
        root_msgs = messages[:lead] if lead > 0 else []

    if not root_msgs and not tools:
        return None
    tpl = getattr(svc, "template", None)
    tok = getattr(svc, "tok", None)
    if tpl is None or tok is None:
        return None

    mfp = model_fingerprint(svc)
    tfp = template_fingerprint(svc, kwargs)
    kw = dict(kwargs or {})
    kw["add_generation_prompt"] = False
    root_canon_sha = _canonical_messages_sha(root_msgs, tools, kw)
    b_cache_key = (mfp, tfp, root_canon_sha)

    with _BASE_PREFIX_CACHE_LOCK:
        cached_base = _BASE_PREFIX_CACHE.get(b_cache_key)
        if cached_base is not None:
            _BASE_PREFIX_CACHE.move_to_end(b_cache_key)

    _tail_anchor_len = 0
    if env_flag("STRATA_TAIL_CHUNK_ANCHOR", "0") and cache_role != "ephemeral":
        _cand_tail = (len(full_ids) // MERKLE_CHUNK_TOKENS) * MERKLE_CHUNK_TOKENS
        if MERKLE_CHUNK_TOKENS <= _cand_tail < len(full_ids):
            _tail_anchor_len = _cand_tail

    def _build_merkle_and_roots(root_len_val: int) -> tuple[tuple[str, ...], tuple[int, ...]]:
        if not merkle_on:
            return (), ()
        eng_obj = getattr(svc, "engine", None)
        eng_h0 = getattr(eng_obj, "merkle_h0_bytes", None)
        if isinstance(eng_h0, (bytes, bytearray)) and len(eng_h0) == 32:
            h0 = bytes(eng_h0)
        else:
            kv_tag = str(getattr(eng_obj, "kv_tag", "") or "kv_q4_0")
            idx_tag = "qsa_idx_fp16" if os.environ.get("STRATA_QSA_IDX_FP16", "1").strip() == "1" else "qsa_idx_fp32"
            abi_tag = str(getattr(eng_obj, "layer_split_abi", "") or "layer_split_abi_v1")
            h0 = compute_merkle_h0(mfp, kv_tag=kv_tag, idx_tag=idx_tag, abi_tag=abi_tag)
        m_hashes = tuple(compute_merkle_ladder(h0, full_ids, MERKLE_CHUNK_TOKENS, full_ids_mv=full_ids_mv))
        sem_roots: list[int] = []
        if 256 <= root_len_val < len(full_ids):
            aligned = root_len_val & ~3
            if aligned >= 4:
                sem_roots.append(aligned)
        if _tail_anchor_len > 0 and _tail_anchor_len not in sem_roots:
            sem_roots.append(_tail_anchor_len)
        return m_hashes, tuple(sem_roots)

    if cached_base is not None:
        base_key, root_len, root_ids_tup, root_hash64, root_crc32 = cached_base
        if root_len < min_tokens or len(full_ids) <= root_len:
            if merkle_on and len(full_ids) >= MERKLE_CHUNK_TOKENS:
                m_hashes, sem_roots = _build_merkle_and_roots(0)
                if m_hashes:
                    k_len = len(m_hashes) * MERKLE_CHUNK_TOKENS
                    if k_len >= len(full_ids):
                        k_len = (len(m_hashes) - 1) * MERKLE_CHUNK_TOKENS
                        m_hashes = m_hashes[:-1]
                    if k_len > 0 and m_hashes:
                        sub_ids = list(full_ids[:k_len])
                        if env_flag("STRATA_BIN_TOKEN_IPC", "0") and full_ids_mv is not None and len(full_ids_mv) >= k_len * 4:
                            sub_mv = full_ids_mv[: k_len * 4]
                            sub_h64 = session_hash64(sub_mv, 0)
                            sub_crc = int(zlib.crc32(sub_mv) & 0xFFFFFFFF)
                        else:
                            sub_bytes = tokens_to_le_bytes(sub_ids)
                            sub_h64 = tokens_hash64(sub_bytes) if env_flag("STRATA_BIN_TOKEN_IPC", "0") else tokens_hash64(sub_ids)
                            sub_crc = int(zlib.crc32(sub_bytes) & 0xFFFFFFFF) if sub_bytes else 0
                        return BasePrefixInfo(
                            base_key=m_hashes[-1],
                            root_len=k_len,
                            root_ids=sub_ids,
                            root_hash64=sub_h64,
                            root_crc32=sub_crc,
                            merkle_hashes=m_hashes,
                            semantic_roots=sem_roots,
                            tail_anchor_len=_tail_anchor_len,
                        )
            return None
        if tuple(full_ids[:root_len]) != root_ids_tup:
            return None
        m_hashes, sem_roots = _build_merkle_and_roots(root_len)
        return BasePrefixInfo(
            base_key=base_key,
            root_len=root_len,
            root_ids=list(root_ids_tup),
            root_hash64=root_hash64,
            root_crc32=root_crc32,
            merkle_hashes=m_hashes,
            semantic_roots=sem_roots,
            tail_anchor_len=_tail_anchor_len,
        )

    literals = getattr(svc, "literals", None) or ()
    used_fast_cut = False
    try:
        if root_msgs:
            root_ids = None
            if env_flag("STRATA_FAST_PROMPT_PREP", "0") and prepared_hint is not None:
                root_ids = _fast_cut_root_ids_from_hint(svc, root_msgs, tools, kw, full_ids, prepared_hint)
                if root_ids is not None:
                    used_fast_cut = True
            if root_ids is None:
                root_ids = _encode_messages_no_gen_prompt(svc, root_msgs, tools, kw)
        elif tools:
            probe_marker = "__STRATA_BASE_PROBE__"
            probe_msgs = [{"role": "user", "content": probe_marker}]
            if literals:
                from serve.frontend import mark_think_literals, unmark_think_literals
                marked, marked_tools, changed = mark_think_literals(probe_msgs, tools, literals)
                rendered = tpl.render(marked, tools=marked_tools, **kw)
                if changed:
                    rendered, _ = unmark_think_literals(rendered, literals)
            else:
                rendered = tpl.render(probe_msgs, tools=tools, **kw)
            cut_pos = rendered.find("<|im_start|>user\n" + probe_marker)
            if cut_pos <= 0:
                return None
            root_str = rendered[:cut_pos]
            root_ids = _encode_with_svc_cache(svc, root_str)
        else:
            return None
    except Exception:
        logger.debug("extract_base_prefix failed", exc_info=True)
        return None

    root_len = len(root_ids)
    root_ids_tup = tuple(root_ids)
    can_slice_mv = (
        env_flag("STRATA_BIN_TOKEN_IPC", "0")
        and full_ids_mv is not None
        and root_len > 0
        and len(full_ids_mv) >= root_len * 4
        and (used_fast_cut or tuple(full_ids[:root_len]) == root_ids_tup)
    )
    if can_slice_mv:
        root_mv = full_ids_mv[: root_len * 4]
        root_hash64 = session_hash64(root_mv, 0)
        root_crc32 = int(zlib.crc32(root_mv) & 0xFFFFFFFF)
        h = hashlib.sha256()
        h.update(b"strata-base-v2\x00")
        h.update(mfp.encode("utf-8"))
        h.update(b"\x00")
        h.update(tfp.encode("utf-8"))
        h.update(b"\x00")
        h.update(root_mv)
        base_key = h.hexdigest()
    else:
        root_bytes = tokens_to_le_bytes(root_ids_tup)
        root_hash64 = tokens_hash64(root_bytes) if env_flag("STRATA_BIN_TOKEN_IPC", "0") else tokens_hash64(root_ids_tup)
        root_crc32 = int(zlib.crc32(root_bytes) & 0xFFFFFFFF) if root_bytes else 0
        h = hashlib.sha256()
        h.update(b"strata-base-v2\x00")
        h.update(mfp.encode("utf-8"))
        h.update(b"\x00")
        h.update(tfp.encode("utf-8"))
        h.update(b"\x00")
        h.update(root_bytes)
        base_key = h.hexdigest()

    with _BASE_PREFIX_CACHE_LOCK:
        _BASE_PREFIX_CACHE[b_cache_key] = (base_key, root_len, root_ids_tup, root_hash64, root_crc32)
        _BASE_PREFIX_CACHE.move_to_end(b_cache_key)
        while len(_BASE_PREFIX_CACHE) > _BASE_PREFIX_CACHE_MAX:
            _BASE_PREFIX_CACHE.popitem(last=False)

    if root_len < min_tokens or len(full_ids) <= root_len:
        if merkle_on and len(full_ids) >= MERKLE_CHUNK_TOKENS:
            m_hashes, sem_roots = _build_merkle_and_roots(0)
            if m_hashes:
                k_len = len(m_hashes) * MERKLE_CHUNK_TOKENS
                if k_len >= len(full_ids):
                    k_len = (len(m_hashes) - 1) * MERKLE_CHUNK_TOKENS
                    m_hashes = m_hashes[:-1]
                if k_len > 0 and m_hashes:
                    sub_ids = list(full_ids[:k_len])
                    if env_flag("STRATA_BIN_TOKEN_IPC", "0") and full_ids_mv is not None and len(full_ids_mv) >= k_len * 4:
                        sub_mv = full_ids_mv[: k_len * 4]
                        sub_h64 = session_hash64(sub_mv, 0)
                        sub_crc = int(zlib.crc32(sub_mv) & 0xFFFFFFFF)
                    else:
                        sub_bytes = tokens_to_le_bytes(sub_ids)
                        sub_h64 = tokens_hash64(sub_bytes) if env_flag("STRATA_BIN_TOKEN_IPC", "0") else tokens_hash64(sub_ids)
                        sub_crc = int(zlib.crc32(sub_bytes) & 0xFFFFFFFF) if sub_bytes else 0
                    return BasePrefixInfo(
                        base_key=m_hashes[-1],
                        root_len=k_len,
                        root_ids=sub_ids,
                        root_hash64=sub_h64,
                        root_crc32=sub_crc,
                        merkle_hashes=m_hashes,
                        semantic_roots=sem_roots,
                        tail_anchor_len=_tail_anchor_len,
                    )
        return None
    if tuple(full_ids[:root_len]) != root_ids_tup:
        # BPE cross-boundary merge detected: fail closed (do not capture/clone stale base).
        return None
    m_hashes, sem_roots = _build_merkle_and_roots(root_len)
    return BasePrefixInfo(
        base_key=base_key,
        root_len=root_len,
        root_ids=list(root_ids_tup),
        root_hash64=root_hash64,
        root_crc32=root_crc32,
        merkle_hashes=m_hashes,
        semantic_roots=sem_roots,
        tail_anchor_len=_tail_anchor_len,
    )


# Heterogeneous CHBL KV-sticky prefix router & ASGI/gateway re-exports.
from serve.agx.chbl_router import (  # noqa: E402
    CHBLRouter,
    DEFAULT_BOUNDED_LOAD_FACTOR,
    DEFAULT_COLD_PREFILL_TOKENS,
    DEFAULT_WARM_WAIT_S,
    FAILOVER_HTTP_STATUSES,
    FleetWarmReceipt,
    NoHealthyBackendError,
    NodeHealthState,
    RetryableUpstreamError,
    RouteDecision,
    RouteLease,
    RouterBackend,
    STICKY_SESSION_HEADERS,
    SessionPin,
    StickyKeyResult,
    WarmNodeReceipt,
    build_heterogeneous_router,
    canonical_prefix_sha256,
    estimate_prompt_tokens,
    extract_sticky_routing_key,
)
from serve.agx.gpustack_chbl_asgi import (  # noqa: E402
    CHBLASGIMiddleware,
    GPUStackRouteAdapter,
)

