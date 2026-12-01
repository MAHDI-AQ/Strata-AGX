# -*- coding: utf-8 -*-
"""
Unified Session Lease Router, Content-Addressed Hash v2 & Zero-Radix Base-Prefix Extraction (Levers 3 & 4).

Strictly opt-in via environment flags (all default 0):
- STRATA_UNIFIED_SESSION_LEASE=1 : unified session routing across /v1/chat/completions,
  /v1/responses (with persistent response_lineage.sqlite), and /v1/messages.
- STRATA_SESSION_HASH_V2=1       : collision-free Turn-1 UUIDv4 + post-turn token-prefix alias.
- STRATA_BASE_PREFIX_CLONE=1     : zero-radix immutable base_<key> extraction & singleflight.
- STRATA_BASE_MIN_TOKENS=2048    : minimum static root token count for base prefix capture/clone.
- STRATA_CANONICAL_TOOLS=0       : deterministic alphabetical tool schema sorting pre-render.
"""

from __future__ import annotations

import array
import collections
import hashlib
import json
import logging
try:
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None
import os
import re
import sqlite3
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Sequence

from serve.nvme_reaper import env_flag, env_int, normalize_nvme_key, resolve_nvme_v2_dir

logger = logging.getLogger("strata.session_router")

_ANTHROPIC_USER_SESSION_RE = re.compile(r"(?:^|_)session_([A-Za-z0-9._-]+)$")

_PREFIX_TOKEN_CACHE_MAX = 256
_PREFIX_TOKEN_CACHE_LOCK = threading.Lock()
_PREFIX_TOKEN_CACHE: collections.OrderedDict[tuple[str, str, str], tuple[int, ...]] = collections.OrderedDict()

_BASE_PREFIX_CACHE_MAX = 256
_BASE_PREFIX_CACHE_LOCK = threading.Lock()
_BASE_PREFIX_CACHE: collections.OrderedDict[tuple[str, str, str], tuple[str, int, tuple[int, ...]]] = collections.OrderedDict()


def _fast_json_bytes(obj: Any) -> bytes:
    if _orjson is not None:
        return _orjson.dumps(obj, option=_orjson.OPT_SORT_KEYS)
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")


def clear_router_caches() -> None:
    """Clear in-memory prefix/base memoization caches (primarily for tests)."""
    with _PREFIX_TOKEN_CACHE_LOCK:
        _PREFIX_TOKEN_CACHE.clear()
    with _BASE_PREFIX_CACHE_LOCK:
        _BASE_PREFIX_CACHE.clear()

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
    arr = array.array("i", (int(t) for t in tokens))
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def crc32_prefix(tokens: Sequence[int]) -> int:
    """Compute unsigned 32-bit CRC32 matching C++ batch_crc32_prefix."""
    if not tokens:
        return 0
    return int(__import__("zlib").crc32(tokens_to_le_bytes(tokens)) & 0xFFFFFFFF)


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


def canonicalize_tools(tools: list[dict] | None) -> list[dict] | None:
    """Sort tool schemas deterministically by name when STRATA_CANONICAL_TOOLS=1."""
    if not tools or not env_flag("STRATA_CANONICAL_TOOLS", "0"):
        return tools

    def _tool_sort_key(tool: dict) -> tuple[str, str]:
        if not isinstance(tool, dict):
            return ("", str(tool))
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = str(fn.get("name") or tool.get("name") or "")
        return (name, json.dumps(tool, sort_keys=True, ensure_ascii=False, default=str))

    return sorted(list(tools), key=_tool_sort_key)


class ResponseLineageStore:
    """Persistent SQLite WAL store for /v1/responses lineage and hash_v2 token-prefix aliases."""

    def __init__(self, root_dir: str | None = None, db_path: str | None = None) -> None:
        self.root_dir = root_dir or resolve_nvme_v2_dir()
        self.db_path = db_path or os.path.join(self.root_dir, "response_lineage.sqlite")
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS response_lineage (
                response_id TEXT PRIMARY KEY,
                session_key TEXT NOT NULL,
                session_id TEXT NOT NULL,
                seq_len INTEGER NOT NULL,
                prompt_crc32 INTEGER NOT NULL DEFAULT 0,
                messages_json TEXT,
                updated_at REAL NOT NULL
            )
            """
        )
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
        conn.commit()
        self._conn = conn
        return conn

    def put_response(
        self,
        response_id: str,
        session_key: str,
        session_id: str,
        seq_len: int,
        prompt_crc32: int = 0,
        messages: list[dict] | None = None,
    ) -> None:
        if not response_id or not session_key:
            return
        msg_json = json.dumps(messages, ensure_ascii=False) if messages is not None else None
        now = time.time()
        with self._lock:
            conn = self._ensure_conn()
            conn.execute(
                """
                INSERT INTO response_lineage(response_id, session_key, session_id, seq_len, prompt_crc32, messages_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(response_id) DO UPDATE SET
                    session_key=excluded.session_key,
                    session_id=excluded.session_id,
                    seq_len=excluded.seq_len,
                    prompt_crc32=excluded.prompt_crc32,
                    messages_json=excluded.messages_json,
                    updated_at=excluded.updated_at
                """,
                (response_id, session_key, session_id, int(seq_len), int(prompt_crc32), msg_json, now),
            )
            conn.commit()

    def get_response(self, response_id: str) -> dict | None:
        if not response_id:
            return None
        with self._lock:
            conn = self._ensure_conn()
            row = conn.execute(
                "SELECT session_key, session_id, seq_len, prompt_crc32, messages_json, updated_at FROM response_lineage WHERE response_id=?",
                (response_id,),
            ).fetchone()
        if not row:
            return None
        msgs = None
        if row[4]:
            try:
                msgs = json.loads(row[4])
            except Exception:
                msgs = None
        return {
            "response_id": response_id,
            "session_key": row[0],
            "session_id": row[1],
            "seq_len": int(row[2]),
            "prompt_crc32": int(row[3]),
            "messages": msgs,
            "updated_at": float(row[5]),
        }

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
        with self._lock:
            conn = self._ensure_conn()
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
            conn.commit()

    def get_conversation(self, conversation_id: str) -> dict | None:
        if not conversation_id:
            return None
        with self._lock:
            conn = self._ensure_conn()
            row = conn.execute(
                "SELECT session_key, session_id, last_response_id, seq_len, updated_at FROM conversation_lineage WHERE conversation_id=?",
                (conversation_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "conversation_id": conversation_id,
            "session_key": row[0],
            "session_id": row[1],
            "last_response_id": row[2],
            "seq_len": int(row[3]),
            "updated_at": float(row[4]),
        }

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
        with self._lock:
            conn = self._ensure_conn()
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
            conn.commit()

    def get_alias(self, alias_hash: str) -> dict | None:
        if not alias_hash:
            return None
        with self._lock:
            conn = self._ensure_conn()
            row = conn.execute(
                "SELECT session_key, session_id, seq_len, prefix_crc32, updated_at FROM alias_lineage WHERE alias_hash=?",
                (alias_hash,),
            ).fetchone()
        if not row:
            return None
        return {
            "alias_hash": alias_hash,
            "session_key": row[0],
            "session_id": row[1],
            "seq_len": int(row[2]),
            "prefix_crc32": int(row[3]),
            "updated_at": float(row[4]),
        }

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None


class BasePrefixSingleflight:
    """Per-base_key singleflight guard preventing duplicate concurrent cold base captures."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: set[str] = set()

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


@dataclass(slots=True)
class BasePrefixInfo:
    base_key: str
    root_len: int
    root_ids: list[int]


def _encode_with_svc_cache(svc: Any, rendered: str, plain: tuple = ()) -> list[int]:
    """Tokenize via Service.prompts (PromptEncoder) with store=False when available."""
    prompts = getattr(svc, "prompts", None)
    if prompts is not None:
        return list(prompts.encode(rendered, plain=plain, store=False))
    tok = getattr(svc, "tok", None)
    if tok is None:
        return []
    if plain:
        return list(tok.encode(rendered, parse_special=True, plain=plain))
    return list(tok.encode(rendered, parse_special=True))


def _encode_messages_no_gen_prompt(svc: Any, messages: list[dict], tools: list[dict] | None, kwargs: dict | None) -> list[int]:
    """Render and tokenize `messages` with add_generation_prompt=False using LRU memo + PromptEncoder."""
    tpl = getattr(svc, "template", None)
    tok = getattr(svc, "tok", None)
    if tpl is None or tok is None:
        return []
    kw = dict(kwargs or {})
    kw["add_generation_prompt"] = False
    mfp = model_fingerprint(svc)
    tfp = template_fingerprint(svc, kw)
    canonical_sha = hashlib.sha256(_fast_json_bytes({"m": messages, "t": tools or [], "k": kw})).hexdigest()
    ckey = (mfp, tfp, canonical_sha)
    with _PREFIX_TOKEN_CACHE_LOCK:
        cached = _PREFIX_TOKEN_CACHE.get(ckey)
        if cached is not None:
            _PREFIX_TOKEN_CACHE.move_to_end(ckey)
            return list(cached)

    literals = getattr(svc, "literals", None) or ()
    if literals:
        from serve.frontend import mark_think_literals, unmark_think_literals
        marked, marked_tools, changed = mark_think_literals(messages, tools, literals)
        rendered = tpl.render(marked, tools=marked_tools, **kw)
        plain = ()
        if changed:
            rendered, plain = unmark_think_literals(rendered, literals)
        ids = _encode_with_svc_cache(svc, rendered, plain=plain)
    else:
        rendered = tpl.render(messages, tools=tools, **kw)
        ids = _encode_with_svc_cache(svc, rendered)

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
) -> SessionResolution:
    """
    Unified session resolution across /v1/chat/completions ('openai'), /v1/responses ('responses'),
    and /v1/messages ('anthropic').
    """
    unified_on = env_flag("STRATA_UNIFIED_SESSION_LEASE", "0")
    hash_v2_on = env_flag("STRATA_SESSION_HASH_V2", "0")
    req_dict = req if isinstance(req, dict) else {}

    # Priority 1a: /v1/responses previous_response_id lineage chain.
    prev_resp_id = str(req_dict.get("previous_response_id") or "").strip() if endpoint == "responses" else ""
    if unified_on and prev_resp_id and lineage_store is not None:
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
                )

    if raw_sid:
        skey = normalize_nvme_key(raw_sid)
        return SessionResolution(
            session_id=raw_sid,
            session_key=skey,
            source=src,
            conversation_id=conv_id,
            previous_response_id=prev_resp_id,
        )

    # Priority 2: STRATA_SESSION_HASH_V2 (collision-proof Turn-1 UUIDv4 + post-turn token prefix alias).
    if hash_v2_on and allow_hash_v2:
        msgs = messages or []
        last_asst_idx = max((i for i, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "assistant"), default=-1)
        if last_asst_idx < 0:
            skey = hashlib.sha256(uuid.uuid4().bytes).hexdigest()
            return SessionResolution(
                session_id=f"v2-{skey[:16]}",
                session_key=skey,
                source="hash_v2_turn1",
                is_turn1=True,
                conversation_id=conv_id,
                previous_response_id=prev_resp_id,
            )
        prefix_tokens = _encode_messages_no_gen_prompt(svc, msgs[: last_asst_idx + 1], tools, kwargs)
        if prefix_tokens:
            tfp = tenant_fingerprint(headers)
            mfp = model_fingerprint(svc)
            alias_h = compute_prefix_alias(tfp, mfp, prefix_tokens)
            if lineage_store is not None:
                hit = lineage_store.get_alias(alias_h)
                if hit is not None:
                    return SessionResolution(
                        session_id=hit["session_id"],
                        session_key=hit["session_key"],
                        source="hash_v2_alias",
                        expected_seq=hit["seq_len"],
                        expected_crc32=hit["prefix_crc32"],
                        conversation_id=conv_id,
                        previous_response_id=prev_resp_id,
                    )
        skey = hashlib.sha256(uuid.uuid4().bytes).hexdigest()
        return SessionResolution(
            session_id=f"v2-{skey[:16]}",
            session_key=skey,
            source="hash_v2_miss",
            conversation_id=conv_id,
            previous_response_id=prev_resp_id,
        )

    # Fallback: legacy STRATA_SESSION_HASH=1 behavior when hash_v2 is off.
    legacy = _legacy_hash_v1(messages)
    if legacy:
        return SessionResolution(
            session_id=legacy,
            session_key=normalize_nvme_key(legacy),
            source="hash_v1",
            conversation_id=conv_id,
            previous_response_id=prev_resp_id,
        )
    if prev_resp_id:
        skey = normalize_nvme_key(f"resp:{prev_resp_id}")
        return SessionResolution(
            session_id=f"resp-{skey[:16]}",
            session_key=skey,
            source="previous_response_id_fallback",
            previous_response_id=prev_resp_id,
        )
    if unified_on and endpoint == "responses" and (allow_hash_v2 or not hash_v2_on):
        skey = hashlib.sha256(uuid.uuid4().bytes).hexdigest()
        return SessionResolution(
            session_id=f"resp-{skey[:16]}",
            session_key=skey,
            source="responses_turn1",
            is_turn1=True,
            conversation_id=conv_id,
            previous_response_id=prev_resp_id,
        )
    return SessionResolution(session_id="", session_key="", source="none")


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
) -> None:
    """Register post-turn response_id, conversation_id, and hash_v2 aliases + throttled mtime touch."""
    if not resolution.session_key:
        return
    full_tokens = list(prompt_tokens) + list(generated_tokens)
    full_crc = crc32_prefix(full_tokens)

    if lineage_store is not None:
        if response_id:
            updated_msgs = list(messages or [])
            if assistant_message is not None:
                updated_msgs.append(assistant_message)
            lineage_store.put_response(
                response_id,
                resolution.session_key,
                resolution.session_id,
                len(full_tokens),
                prompt_crc32=full_crc,
                messages=updated_msgs,
            )
        if resolution.conversation_id:
            lineage_store.put_conversation(
                resolution.conversation_id,
                resolution.session_key,
                resolution.session_id,
                last_response_id=response_id,
                seq_len=len(full_tokens),
            )
        if env_flag("STRATA_SESSION_HASH_V2", "0"):
            tfp = tenant_fingerprint(headers)
            mfp = model_fingerprint(svc)
            # Register alias for the rendered history including the assistant turn (matches Turn k+1 lookup).
            if messages is not None and assistant_message is not None:
                for variant in _assistant_variants(assistant_message):
                    rendered_tokens = _encode_messages_no_gen_prompt(svc, list(messages) + [variant], tools, kwargs)
                    if rendered_tokens:
                        ah = compute_prefix_alias(tfp, mfp, rendered_tokens)
                        lineage_store.put_alias(
                            ah,
                            resolution.session_key,
                            resolution.session_id,
                            len(full_tokens),
                            prefix_crc32=crc32_prefix(rendered_tokens),
                        )
            # Also register exact token-level alias for raw token-stream continuations.
            if full_tokens:
                ah_tok = compute_prefix_alias(tfp, mfp, full_tokens)
                lineage_store.put_alias(
                    ah_tok,
                    resolution.session_key,
                    resolution.session_id,
                    len(full_tokens),
                    prefix_crc32=full_crc,
                )

    if reaper is not None:
        try:
            reaper.touch_key(resolution.session_key, is_base=False)
        except Exception:
            pass


def _assistant_variants(msg: dict) -> list[dict]:
    """Return both full assistant message and reasoning-stripped copy (for OpenAI clients)."""
    out = [msg]
    if msg.get("reasoning_content"):
        stripped = {k: v for k, v in msg.items() if k != "reasoning_content"}
        out.append(stripped)
    return out


def _anthropic_cache_control_cut(req: dict, messages: list[dict]) -> list[dict] | None:
    """Extract prefix up to last Anthropic cache_control block when located inside messages."""
    raw_msgs = req.get("messages")
    if not isinstance(raw_msgs, list):
        return None
    # Count leading system messages added by anthropic_to_messages.
    lead_sys = 0
    while lead_sys < len(messages) and messages[lead_sys].get("role") == "system":
        lead_sys += 1
    last_cc_raw_idx = -1
    for idx, rm in enumerate(raw_msgs):
        if not isinstance(rm, dict):
            continue
        content = rm.get("content")
        if isinstance(content, list):
            if any(isinstance(b, dict) and b.get("cache_control") is not None for b in content):
                last_cc_raw_idx = idx
    if last_cc_raw_idx < 0 or last_cc_raw_idx >= len(raw_msgs) - 1:
        return None
    cut = min(len(messages) - 1, lead_sys + last_cc_raw_idx + 1)
    return messages[:cut] if cut > 0 else None


def extract_base_prefix(
    svc: Any,
    req: dict | None,
    messages: list[dict],
    tools: list[dict] | None,
    kwargs: dict | None,
    full_ids: Sequence[int],
    endpoint: str,
) -> BasePrefixInfo | None:
    """
    Extract canonical static root prefix (system+tools / instructions+tools / Anthropic cache_control).
    Gates on root_len >= STRATA_BASE_MIN_TOKENS, len(full_ids) > root_len, and exact token prefix parity.
    """
    if not env_flag("STRATA_BASE_PREFIX_CLONE", "0"):
        return None
    if not messages or not full_ids:
        return None
    min_tokens = max(1, env_int("STRATA_BASE_MIN_TOKENS", 2048))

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
    root_canon_sha = hashlib.sha256(_fast_json_bytes({"m": root_msgs, "t": tools or [], "k": kw})).hexdigest()
    b_cache_key = (mfp, tfp, root_canon_sha)

    with _BASE_PREFIX_CACHE_LOCK:
        cached_base = _BASE_PREFIX_CACHE.get(b_cache_key)
        if cached_base is not None:
            _BASE_PREFIX_CACHE.move_to_end(b_cache_key)

    if cached_base is not None:
        base_key, root_len, root_ids_tup = cached_base
        if root_len < min_tokens or len(full_ids) <= root_len:
            return None
        if tuple(full_ids[:root_len]) != root_ids_tup:
            return None
        return BasePrefixInfo(base_key=base_key, root_len=root_len, root_ids=list(root_ids_tup))

    literals = getattr(svc, "literals", None) or ()
    try:
        if root_msgs:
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
        return None

    root_len = len(root_ids)
    root_ids_tup = tuple(root_ids)
    h = hashlib.sha256()
    h.update(b"strata-base-v2\x00")
    h.update(mfp.encode("utf-8"))
    h.update(b"\x00")
    h.update(tfp.encode("utf-8"))
    h.update(b"\x00")
    h.update(tokens_to_le_bytes(root_ids_tup))
    base_key = h.hexdigest()

    with _BASE_PREFIX_CACHE_LOCK:
        _BASE_PREFIX_CACHE[b_cache_key] = (base_key, root_len, root_ids_tup)
        _BASE_PREFIX_CACHE.move_to_end(b_cache_key)
        while len(_BASE_PREFIX_CACHE) > _BASE_PREFIX_CACHE_MAX:
            _BASE_PREFIX_CACHE.popitem(last=False)

    if root_len < min_tokens or len(full_ids) <= root_len:
        return None
    if tuple(full_ids[:root_len]) != root_ids_tup:
        # BPE cross-boundary merge detected: fail closed (do not capture/clone stale base).
        return None
    return BasePrefixInfo(base_key=base_key, root_len=root_len, root_ids=list(root_ids_tup))
