"""3-tier KV cache lifecycle, SessionLeaseRegistry, Tier-2 shadow index, NVMe IPC (`CONV_DROP`/`SLOT_DROP`), and Anti-Xid close."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import hmac
import logging
import os
import queue
import struct
import subprocess
import threading
import time
from typing import Any
import uuid
import zlib

from serve.agx.ipc_zerocopy import prefix_eq_zero_copy, to_i32_array
from serve.nvme_reaper import (
    DailyTbwBudget,
    normalize_compat_key as _normalize_compat_key,
    normalize_nvme_key as _normalize_nvme_key,
    session_path as _nvme_session_path,
    tokens_hash64 as _tokens_hash64,
    tokens_prefix64_hash64 as _tokens_prefix64_hash64,
)

logger = logging.getLogger("strata.agx.nvme_tier")

_IDLE_SHADOW_SYNC_ENV = "STRATA_NVME_IDLE_SHADOW_SYNC"
_IDLE_SHADOW_SYNC_ALIAS = "STRATA_IDLE_SHADOW_SYNC"
_GB_DEC = 1_000_000_000
_GIB_BIN = 1 << 30
BLOOM256_BYTES = 256
BLOOM256_BITS = 2048
BLOOM256_PROBES = 4


def health_cache_digest_enabled() -> bool:
    """Opt-in `/health` 256 B Bloom `cache_digest` + `evicted_keys` piggyback.

    Active when `STRATA_HEALTH_CACHE_DIGEST=1`, or automatically alongside
    `STRATA_NVME_PERSIST=1` unless explicitly disabled (`STRATA_HEALTH_CACHE_DIGEST=0`).
    """
    raw = os.environ.get("STRATA_HEALTH_CACHE_DIGEST")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in ("1", "true", "on", "yes")
    return os.environ.get("STRATA_NVME_PERSIST", "0").strip() == "1"


def bloom256_add_key(buf: bytearray, key: str) -> None:
    """Insert UTF-8 `key` into a 256 B Bloom filter (bit-exact w/ C++ `CacheDigestBloom256`)."""
    if not key or len(buf) != BLOOM256_BYTES:
        return
    digest = hashlib.sha256(key.encode("utf-8", "surrogatepass")).digest()
    for i in range(BLOOM256_PROBES):
        bit = (digest[i * 2] | (digest[i * 2 + 1] << 8)) & (BLOOM256_BITS - 1)
        buf[bit >> 3] |= 1 << (bit & 7)


def bloom256_build(keys) -> bytes:
    """Build a 256 B Bloom filter over an iterable of string keys."""
    buf = bytearray(BLOOM256_BYTES)
    for k in keys:
        if k:
            bloom256_add_key(buf, str(k))
    return bytes(buf)


def bloom256_or(a: bytes, b: bytes) -> bytes:
    """Bitwise OR of two 256 B Bloom digests (either may be empty)."""
    if len(a) != BLOOM256_BYTES:
        return b if len(b) == BLOOM256_BYTES else bytes(BLOOM256_BYTES)
    if len(b) != BLOOM256_BYTES:
        return a
    return bytes(x | y for x, y in zip(a, b))


def bloom256_to_hex(raw: bytes) -> str:
    return (raw if len(raw) == BLOOM256_BYTES else bytes(BLOOM256_BYTES)).hex()


def bloom256_from_hex(text: str) -> bytes | None:
    if not isinstance(text, str) or len(text) != BLOOM256_BYTES * 2:
        return None
    try:
        raw = bytes.fromhex(text)
        return raw if len(raw) == BLOOM256_BYTES else None
    except ValueError:
        return None


def bloom256_contains(raw: bytes, key: str) -> bool:
    if not key or len(raw) != BLOOM256_BYTES:
        return False
    digest = hashlib.sha256(key.encode("utf-8", "surrogatepass")).digest()
    for i in range(BLOOM256_PROBES):
        bit = (digest[i * 2] | (digest[i * 2 + 1] << 8)) & (BLOOM256_BITS - 1)
        if not (raw[bit >> 3] & (1 << (bit & 7))):
            return False
    return True


def _nvme_env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip() == "1"


def _nvme_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_first_nvme(*names: str) -> str | None:
    for name in names:
        if name in os.environ and os.environ[name].strip() != "":
            return os.environ[name].strip()
    return None


def _idle_shadow_sync_enabled() -> bool:
    raw = _env_first_nvme(_IDLE_SHADOW_SYNC_ENV, _IDLE_SHADOW_SYNC_ALIAS)
    if raw is None:
        return False
    return raw == "1"


def _tbw_soft_gb() -> int | None:
    raw = _env_first_nvme("STRATA_NVME_TBW_SOFT_GB", "STRATA_TBW_SOFT_GB_DAY")
    if raw is None:
        return None
    try:
        v = int(raw)
        return v if v > 0 else 0
    except ValueError:
        return None


def _tbw_hard_bytes() -> int | None:
    raw_gb = os.environ.get("STRATA_NVME_TBW_HARD_GB", "").strip()
    if raw_gb:
        try:
            v = int(raw_gb)
            return max(0, v) * _GB_DEC
        except ValueError:
            pass
    raw_gib = os.environ.get("STRATA_NVME_DAILY_BUDGET_GIB", "").strip()
    if raw_gib:
        try:
            v = int(raw_gib)
            return max(0, v) * _GIB_BIN
        except ValueError:
            pass
    return None


def _shadow_idle_threshold_sec() -> float:
    return float(max(1, _nvme_env_int("STRATA_NVME_SHADOW_IDLE_SEC", 300)))


def _shadow_min_delta_tokens() -> int:
    return max(1, _nvme_env_int("STRATA_NVME_SHADOW_MIN_DELTA_TOKENS", 1024))


def _tier2_delta_admit_on() -> bool:
    return _nvme_env_flag("STRATA_DELTA_ADMIT_TIER2", "0")


def _tier2_delta_ttl_s() -> float:
    try:
        return max(1.0, float(os.environ.get("STRATA_DELTA_ADMIT_TIER2_TTL_S", "600") or 600))
    except ValueError:
        return 600.0


def _tier2_prefix64_blake2b(tokens) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    n = min(64, len(tokens))
    for i in range(n):
        h.update(struct.pack("<q", int(tokens[i])))
    return h.digest()


@dataclass(slots=True)
class Tier2ShadowEntry:
    cached_len: int
    prefix64_blake2b: bytes
    anchors: tuple[int, int, int, int]
    parked_mono_s: float
    est_mib: float
    engine_epoch: int


class SessionLeaseRegistry:
    """Thread-safe 3-Tier session hierarchy ('Never-Evict-to-the-Void').

    Tier 1: Hot VRAM (Standardized 10-minute lease TTL = 600s)
    Tier 2: Warm Host RAM (Displaced or expired VRAM leases stay cached in RAM)
    Tier 3: Cold Persistent NVMe (<cache_dir>/<session_id>.strsess via O_DIRECT IO)
    """

    def __init__(
        self,
        default_ttl: float = 600.0,
        cache_dir: str | None = None,
        compat_key: str = "",
        tbw_budget: DailyTbwBudget | None = None,
        max_leases: int | None = None,
    ):
        if cache_dir is None:
            cache_dir = os.environ.get("STRATA_CONVERSATION_CACHE_DIR") or os.path.join(
                os.path.expanduser("~"), ".cache", "strata", "conversation_cache"
            )
        self.lock = threading.Lock()
        self.default_ttl = max(0.0, float(default_ttl))
        default_ram_ttl = 604800.0 if _idle_shadow_sync_enabled() else 1800.0
        self.ram_ttl = float(_nvme_env_int("STRATA_RAM_TTL_SEC", int(default_ram_ttl)))
        self.compat_key = _normalize_compat_key(compat_key)
        self.cache_dir = cache_dir
        self.max_leases = max(
            16,
            int(max_leases if max_leases is not None else _nvme_env_int("STRATA_SESSION_LEASES_MAX", 4096)),
        )
        self.leases: OrderedDict[str, dict] = OrderedDict()
        self._key_to_sid: dict[str, str] = {}
        self._hydrating_keys: set[str] = set()
        self._recent_evicted: list[str] = []
        self._digest_epoch: int = 0
        self.tbw_budget = tbw_budget if tbw_budget is not None else DailyTbwBudget(cache_dir)
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
        except Exception:
            pass

    def _evict_excess_leases_locked(self) -> None:
        while len(self.leases) > self.max_leases:
            victim_sid: str | None = None
            for cand_sid, cand_info in self.leases.items():
                if cand_info.get("tier") != "vram":
                    victim_sid = cand_sid
                    break
            if victim_sid is None:
                victim_sid = next(iter(self.leases))
            removed = self.leases.pop(victim_sid, None)
            if isinstance(removed, dict):
                sk = removed.get("session_key") or _normalize_nvme_key(victim_sid)
                if sk and self._key_to_sid.get(sk) == victim_sid:
                    self._key_to_sid.pop(sk, None)
                self._record_evicted_locked(victim_sid)

    def set_compat_key(self, compat_key: str) -> None:
        ck = _normalize_compat_key(compat_key)
        with self.lock:
            if ck != self.compat_key and self.compat_key != "":
                self.leases.clear()
                self._key_to_sid.clear()
                self._hydrating_keys.clear()
            self.compat_key = ck

    def record_shadow_activity(self, session_id: str, seq_len: int, *, now: float | None = None) -> None:
        cur = time.time() if now is None else float(now)
        with self.lock:
            lease = self.leases.get(session_id)
            if lease is None:
                return
            lease["last_active_ts"] = cur
            lease["current_seq"] = max(int(lease.get("current_seq", 0)), int(seq_len))
            if int(seq_len) > int(lease.get("held_count", 0)):
                lease["held_count"] = int(seq_len)

    def eligible_shadow_sync_sessions(
        self,
        *,
        now: float | None = None,
        idle_sec: float | None = None,
        min_delta_tokens: int | None = None,
    ) -> list[dict]:
        """Return dirty Tier-2 RAM sessions eligible for idle shadow sync (oldest-idle first)."""
        if not _idle_shadow_sync_enabled():
            return []
        cur = time.time() if now is None else float(now)
        req_idle = _shadow_idle_threshold_sec() if idle_sec is None else float(idle_sec)
        req_delta = _shadow_min_delta_tokens() if min_delta_tokens is None else int(min_delta_tokens)
        out: list[dict] = []
        with self.lock:
            for sid, lease in self.leases.items():
                if lease.get("tier") != "ram":
                    continue
                cur_seq = int(lease.get("current_seq", lease.get("held_count", 0)) or 0)
                clean_seq = int(lease.get("nvme_clean_seq", 0) or 0)
                if cur_seq <= clean_seq or (cur_seq - clean_seq) < req_delta:
                    continue
                last_act = float(lease.get("last_active_ts", lease.get("last_accessed", 0.0)) or 0.0)
                if last_act <= 0.0 or cur < last_act or (cur - last_act) < req_idle:
                    continue
                out.append({
                    "session_id": sid,
                    "session_key": lease.get("session_key", ""),
                    "current_seq": cur_seq,
                    "nvme_clean_seq": clean_seq,
                    "delta_tokens": cur_seq - clean_seq,
                    "last_active_ts": last_act,
                    "est_bytes": int(lease.get("est_bytes", 0) or 0),
                })
        out.sort(key=lambda item: item["last_active_ts"])
        return out

    def mark_shadow_synced(
        self,
        session_id: str,
        synced_seq: int,
        *,
        reserved_est: int = 0,
        actual_written: int = 0,
        now: float | None = None,
    ) -> bool:
        """Record completed shadow sync while keeping the session HOT in Tier-2 RAM."""
        updated = False
        try:
            with self.lock:
                lease = self.leases.get(session_id)
                if lease is not None:
                    lease["nvme_clean_seq"] = max(int(lease.get("nvme_clean_seq", 0) or 0), int(synced_seq))
                    lease["clean_on_nvme"] = True
                    updated = True
        finally:
            self.tbw_budget.commit_reservation(reserved_est, actual_written, now_s=now)
        return updated

    def mark_hydrating(self, session_key: str, active: bool) -> None:
        k = _normalize_nvme_key(session_key)
        if not k:
            return
        with self.lock:
            if active:
                self._hydrating_keys.add(k)
            else:
                self._hydrating_keys.discard(k)

    def sync_cpp_evictions(self, evicted_keys: list[str] | tuple[str, ...]) -> int:
        """Synchronize SessionLeaseRegistry with C++ ConversationCache RAM evictions."""
        if not evicted_keys:
            return 0
        now = time.time()
        updated = 0
        sess_ttl = float(_nvme_env_int("STRATA_NVME_SESSION_TTL_SEC", _nvme_env_int("STRATA_NVME_TTL_SEC", 86400)))
        with self.lock:
            for raw_k in evicted_keys:
                k = _normalize_nvme_key(raw_k)
                if not k:
                    continue
                sid = self._key_to_sid.get(k)
                lease = self.leases.get(sid) if sid else self.leases.get(k)
                if lease is not None and lease.get("tier") == "ram":
                    lease["tier"] = "nvme"
                    lease["slot"] = None
                    lease["expires_at"] = now + sess_ttl
                    lease["last_accessed"] = now
                    updated += 1
                    self._record_evicted_locked(raw_k)
                    if sid:
                        self._record_evicted_locked(sid)
        return updated

    def _record_evicted_locked(self, key: str) -> None:
        if not key:
            return
        if key not in self._recent_evicted:
            self._recent_evicted.append(key)
            if len(self._recent_evicted) > 64:
                del self._recent_evicted[:-64]
        self._digest_epoch += 1

    def tier_keys_snapshot(self) -> tuple[list[str], list[str], list[str], list[str], int]:
        """Return `(l1_vram_keys, l2_ram_keys, l3_nvme_keys, recent_evicted, epoch)` lock-safely."""
        now = time.time()
        l1: list[str] = []
        l2: list[str] = []
        l3: list[str] = []
        with self.lock:
            for sid, info in self.leases.items():
                tier = info.get("tier", "vram")
                exp = float(info.get("expires_at", 0.0) or 0.0)
                if exp > 0.0 and exp <= now and tier == "vram":
                    tier = "ram"
                cands = [sid]
                sk = info.get("session_key") or ""
                if sk and sk != sid:
                    cands.append(sk)
                ph = info.get("prompt_hash") or ""
                if ph and ph not in cands:
                    cands.append(ph)
                if tier == "vram":
                    l1.extend(cands)
                elif tier == "ram":
                    l2.extend(cands)
                elif tier == "nvme":
                    l3.extend(cands)
            evicted = list(self._recent_evicted)
            epoch = int(self._digest_epoch) + len(self.leases)
        return l1, l2, l3, evicted, epoch

    def active_nvme_keys(self) -> set[str]:
        """Return normalized 64-hex keys currently active in VRAM/RAM/hydration (protected from reaper)."""
        now = time.time()
        with self.lock:
            keys = set(self._hydrating_keys)
            for sid, info in self.leases.items():
                tier = info.get("tier", "vram")
                if tier == "vram" or (tier == "ram" and info.get("expires_at", 0) > now):
                    sk = info.get("session_key") or _normalize_nvme_key(sid)
                    if sk:
                        keys.add(sk)
            return keys

    def acquire(
        self,
        session_id: str,
        slot: int,
        ttl: float | None = None,
        held_count: int = 0,
        prompt_hash: str = "",
        token_ids: list | None = None,
        session_key: str = "",
    ) -> dict:
        if not session_id or slot is None:
            return {}
        ttl = ttl if ttl is not None else self.default_ttl
        now = time.time()
        expires_at = now + ttl
        with self.lock:
            old = self.leases.get(session_id)
            if old and old.get("slot") != slot and old.get("tier") == "vram":
                logger.info("Session lease re-assignment: session=%s slot %s->%s", session_id, old.get("slot"), slot)

            for sid, info in list(self.leases.items()):
                if sid != session_id and info.get("slot") == slot and info.get("tier") == "vram":
                    info["tier"] = "ram"
                    info["slot"] = None
                    info["expires_at"] = now + self.ram_ttl

            norm_key = (
                _normalize_nvme_key(session_key)
                if session_key
                else (old.get("session_key") if old else "") or _normalize_nvme_key(session_id)
            )
            lease = {
                "session_id": session_id,
                "session_key": norm_key,
                "tier": "vram",
                "slot": slot,
                "expires_at": expires_at,
                "held_count": int(held_count),
                "prompt_hash": str(prompt_hash),
                "token_ids": list(token_ids) if token_ids else (old.get("token_ids", []) if old else []),
                "token_ids_arr": (to_i32_array(token_ids) if token_ids else (old.get("token_ids_arr") if old else None)),
                "last_accessed": now,
            }
            self.leases[session_id] = lease
            self.leases.move_to_end(session_id)
            if norm_key:
                self._key_to_sid[norm_key] = session_id
            self._evict_excess_leases_locked()
            return lease

    def demote_to_ram(self, session_id: str) -> dict | None:
        now = time.time()
        with self.lock:
            lease = self.leases.get(session_id)
            if not lease:
                return None
            lease["tier"] = "ram"
            lease["slot"] = None
            lease["expires_at"] = now + self.ram_ttl
            lease["last_accessed"] = now
            self.leases.move_to_end(session_id)
            return lease

    def demote_to_nvme(self, session_id: str) -> dict | None:
        now = time.time()
        sess_ttl = float(_nvme_env_int("STRATA_NVME_SESSION_TTL_SEC", _nvme_env_int("STRATA_NVME_TTL_SEC", 86400)))
        with self.lock:
            lease = self.leases.get(session_id)
            if not lease:
                return None
            token_ids = lease.get("token_ids", [])
            tokens = lease.get("held_count", len(token_ids))
            try:
                if not _nvme_env_flag("STRATA_NVME_PERSIST", "0"):
                    from serve import nvme_session_streamer
                    nvme_session_streamer.write_session_checkpoint(
                        session_id=session_id,
                        num_tokens=tokens,
                        token_ids=token_ids,
                        payload_size=2 * 1024 * 1024,
                    )
                lease["tier"] = "nvme"
                lease["slot"] = None
                if _nvme_env_flag("STRATA_NVME_PERSIST", "0"):
                    lease["token_ids"] = []
                lease["expires_at"] = now + (sess_ttl if _nvme_env_flag("STRATA_NVME_PERSIST", "0") else 86400.0 * 30)
                lease["last_accessed"] = now
                self.leases.move_to_end(session_id)
                return lease
            except Exception as exc:
                logger.error("Failed to offload session %s to NVMe: %s", session_id, exc)
                return None

    def release(self, session_id: str) -> dict | None:
        if not session_id:
            return None
        if not _nvme_env_flag("STRATA_NVME_PERSIST", "0"):
            return self.demote_to_nvme(session_id)
        now = time.time()
        with self.lock:
            lease = self.leases.get(session_id)
            if not lease:
                return None
            if lease.get("tier") == "vram":
                lease["tier"] = "ram"
                lease["slot"] = None
                lease["expires_at"] = now + self.ram_ttl
            lease["last_accessed"] = now
            return lease

    def get_slot(self, session_id: str) -> int | None:
        if not session_id:
            return None
        now = time.time()
        with self.lock:
            lease = self.leases.get(session_id)
            if not lease:
                return None
            if lease.get("tier", "vram") == "vram":
                if lease["expires_at"] <= now:
                    lease["tier"] = "ram"
                    lease["slot"] = None
                    lease["expires_at"] = now + self.ram_ttl
                    return None
                return lease.get("slot")
            return None

    def cleanup_expired(self) -> int:
        now = time.time()
        cleaned = 0
        sess_ttl = float(_nvme_env_int("STRATA_NVME_SESSION_TTL_SEC", _nvme_env_int("STRATA_NVME_TTL_SEC", 86400)))
        with self.lock:
            for sid, info in list(self.leases.items()):
                tier = info.get("tier", "vram")
                if info.get("expires_at", 0) <= now:
                    if tier == "vram":
                        info["tier"] = "ram"
                        info["slot"] = None
                        info["expires_at"] = now + self.ram_ttl
                        cleaned += 1
                    elif tier == "ram":
                        persist_v2 = _nvme_env_flag("STRATA_NVME_PERSIST", "0")
                        token_ids = [] if persist_v2 else list(info.get("token_ids", []))
                        tokens = info.get("held_count", len(info.get("token_ids", [])))
                        info["tier"] = "nvme"
                        if persist_v2:
                            info["token_ids"] = []
                        info["expires_at"] = now + (sess_ttl if persist_v2 else 86400.0 * 30)
                        cleaned += 1
                        if not persist_v2:
                            def _offload_nvme(_sid=sid, _tokens=tokens, _tids=token_ids):
                                try:
                                    from serve import nvme_session_streamer
                                    nvme_session_streamer.write_session_checkpoint(
                                        session_id=_sid,
                                        num_tokens=_tokens,
                                        token_ids=_tids,
                                        payload_size=2 * 1024 * 1024,
                                    )
                                except Exception as exc:
                                    logger.error("Background offload to NVMe failed for %s: %s", _sid, exc)
                            threading.Thread(target=_offload_nvme, daemon=True).start()
                    elif tier == "nvme":
                        self.leases.pop(sid, None)
                        sk = info.get("session_key") or _normalize_nvme_key(sid)
                        if sk and self._key_to_sid.get(sk) == sid:
                            self._key_to_sid.pop(sk, None)
                        cleaned += 1
        return cleaned

    def get_leased_slots(self) -> dict[int, str]:
        now = time.time()
        with self.lock:
            active = {}
            for sid, info in list(self.leases.items()):
                if info.get("tier") == "vram" and info.get("slot") is not None:
                    if info.get("expires_at", 0) > now:
                        active[info["slot"]] = sid
                    else:
                        info["tier"] = "ram"
                        info["slot"] = None
                        info["expires_at"] = now + self.ram_ttl
            return active

    def get_leased_slots_last_accessed(self) -> dict[int, float]:
        now = time.time()
        with self.lock:
            out: dict[int, float] = {}
            for _sid, info in list(self.leases.items()):
                if info.get("tier") == "vram" and info.get("slot") is not None:
                    if info.get("expires_at", 0) > now:
                        la = info.get("last_accessed")
                        if la is not None:
                            out[int(info["slot"])] = float(la)
                    else:
                        info["tier"] = "ram"
                        info["slot"] = None
                        info["expires_at"] = now + self.ram_ttl
            return out

    def get_session_tier(self, session_id: str, session_key: str = "") -> tuple[str, dict | None]:
        if not session_id and not session_key:
            return "not_cached", None
        now = time.time()
        lease = None
        if session_id:
            with self.lock:
                lease = self.leases.get(session_id)
                if lease:
                    tier = lease.get("tier", "vram")
                    if tier == "vram" and lease.get("expires_at", 0) > now and lease.get("slot") is not None:
                        return "vram", lease
                    elif tier == "ram" or (tier == "vram" and lease.get("expires_at", 0) <= now):
                        return "ram", lease
                    elif tier == "nvme" and lease.get("expires_at", 0) > now:
                        return "nvme", lease
        try:
            if _nvme_env_flag("STRATA_NVME_PERSIST", "0"):
                from serve.nvme_reaper import resolve_nvme_v2_dir
                v2_dir = resolve_nvme_v2_dir()
                lease_key = lease.get("session_key", "") if isinstance(lease, dict) else ""
                for probe_key in (session_key, lease_key, session_id):
                    if not probe_key:
                        continue
                    v2_path = _nvme_session_path(v2_dir, probe_key, compat_key=self.compat_key)
                    if not v2_path:
                        continue
                    for cand in (v2_path, f"{v2_path}.gdn.slots", f"{v2_path}.qsa.delta"):
                        if os.path.isfile(cand):
                            return "nvme", {"file_path": cand, "compat_key": self.compat_key}
            elif session_id:
                from serve import nvme_session_streamer
                if nvme_session_streamer.has_session(session_id):
                    meta = nvme_session_streamer.get_session_metadata(session_id)
                    if meta is not None:
                        if _nvme_env_flag("STRATA_CACHE_COMPAT_NS", "0") and (
                            not isinstance(meta, dict)
                            or not self.compat_key
                            or meta.get("compat_key") != self.compat_key
                            or meta.get("has_real_kv_state") is not True
                        ):
                            return "not_cached", None
                        return "nvme", meta
        except Exception:
            pass
        return "not_cached", None

    def commit_nvme_promotion(self, staged: dict[str, Any], engine) -> bool:
        """Commit a staged NVMe promotion while `engine.slot_cv` is held and generation/cancel are verified."""
        if not isinstance(staged, dict) or not staged:
            return False
        mode = staged.get("mode")
        session_id = staged.get("session_id")
        slot = staged.get("slot")
        if not session_id or slot is None:
            return False
        slot_i = int(slot)
        if mode == "persist":
            self.acquire(
                session_id,
                slot_i,
                held_count=int(staged.get("held_count", 0) or 0),
                session_key=str(staged.get("session_key", "") or ""),
            )
            return True
        if mode == "streamer":
            tids = staged.get("token_ids", [])
            if hasattr(engine, "slot_held") and 0 <= slot_i < len(engine.slot_held):
                if hasattr(engine, "_set_slot_held"):
                    engine._set_slot_held(slot_i, tids)
                else:
                    engine.slot_held[slot_i] = tids
            if hasattr(engine, "slot_used") and 0 <= slot_i < len(engine.slot_used):
                engine.slot_used[slot_i] = time.time()
            self.acquire(
                session_id,
                slot_i,
                held_count=int(staged.get("held_count", len(tids)) or 0),
                token_ids=tids,
            )
            return True
        return False

    def promote_from_nvme(
        self,
        session_id: str,
        slot: int,
        engine,
        *,
        cancel: Any = None,
        staged_out: dict[str, Any] | None = None,
    ) -> bool:
        if cancel is not None and cancel.is_set():
            return False
        orig_gen = getattr(engine, "gen", None)
        if _nvme_env_flag("STRATA_NVME_PERSIST", "0"):
            with self.lock:
                lease = self.leases.get(session_id)
                skey = (lease.get("session_key") if isinstance(lease, dict) else "") or _normalize_nvme_key(session_id)
                held = int(lease.get("held_count", 0)) if isinstance(lease, dict) else 0
            st, toks = engine.nvme_pre_admit_hydrate(skey, cancel=cancel)
            if getattr(engine, "gen", None) != orig_gen or (cancel is not None and cancel.is_set()):
                return False
            if st in ("HIT_RAM", "READY"):
                stage = {
                    "mode": "persist",
                    "session_id": session_id,
                    "slot": slot,
                    "held_count": toks or held,
                    "session_key": skey,
                }
                if staged_out is not None:
                    staged_out.clear()
                    staged_out.update(stage)
                    return True
                return self.commit_nvme_promotion(stage, engine)
            return False
        try:
            from serve import nvme_session_streamer
            if not nvme_session_streamer.has_session(session_id):
                return False
            if cancel is not None and cancel.is_set():
                return False
            data = nvme_session_streamer.read_session_checkpoint(session_id)
            if not data:
                return False
            if getattr(engine, "gen", None) != orig_gen or (cancel is not None and cancel.is_set()):
                return False
            meta = data["metadata"]
            tids = data.get("token_ids", [])
            if _nvme_env_flag("STRATA_CACHE_COMPAT_NS", "0") and (
                not self.compat_key
                or meta.get("compat_key") != self.compat_key
                or meta.get("has_real_kv_state") is not True
            ):
                return False
            stage = {
                "mode": "streamer",
                "session_id": session_id,
                "slot": slot,
                "held_count": meta.get("num_tokens", len(tids)),
                "token_ids": tids,
            }
            if staged_out is not None:
                staged_out.clear()
                staged_out.update(stage)
                return True
            return self.commit_nvme_promotion(stage, engine)
        except Exception as exc:
            logger.error("Failed to promote session %s from NVMe: %s", session_id, exc)
            return False

    def get_lease(self, session_id: str) -> dict | None:
        with self.lock:
            return self.leases.get(session_id)

    def touch(self, session_id: str, ttl: float | None = None) -> dict | None:
        if not session_id:
            return None
        ttl = ttl if ttl is not None else self.default_ttl
        now = time.time()
        with self.lock:
            lease = self.leases.get(session_id)
            if lease:
                lease["expires_at"] = now + ttl
                lease["last_accessed"] = now
                self.leases.move_to_end(session_id)
            return lease


def conv_drop(engine: Any, key_or_id: str, *, timeout: float = 10.0) -> dict[str, Any]:
    """Send `CONV_DROP <key_or_id>` to the engine and parse `OK CONV_DROP ...` / `ERR CONV_DROP ...`."""
    raw_key = str(key_or_id or "").strip()
    if not raw_key or any(c.isspace() for c in raw_key):
        raise ValueError(f"conv_drop: invalid key_or_id {key_or_id!r}")
    reply = engine._nvme_ipc(f"CONV_DROP {raw_key}", timeout=timeout)
    if reply.startswith("OK CONV_DROP"):
        parts = reply.split()
        status = parts[3] if len(parts) >= 4 else "dropped"
        # Clean up Python-side Tier-2 shadow & lease state when dropped
        if hasattr(engine, "_tier2_shadow_delete"):
            engine._tier2_shadow_delete(raw_key)
        leases = getattr(engine, "session_leases", None)
        if leases is not None:
            with leases.lock:
                sid = leases._key_to_sid.pop(raw_key, None) or raw_key
                leases.leases.pop(sid, None)
        return {"ok": True, "key": parts[2] if len(parts) >= 3 else raw_key, "status": status, "raw": reply}
    return {"ok": False, "key": raw_key, "status": "error", "raw": reply}


def slot_drop(engine: Any, slot: int, *, timeout: float = 10.0) -> dict[str, Any]:
    """Send `SLOT_DROP <slot>` to the engine and parse `OK SLOT_DROP ...` / `ERR SLOT_DROP ...`."""
    if isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
        raise ValueError(f"slot_drop: invalid slot {slot!r}")
    reply = engine._nvme_ipc(f"SLOT_DROP {slot}", timeout=timeout)
    if reply.startswith("OK SLOT_DROP"):
        if hasattr(engine, "slot_held") and 0 <= slot < len(engine.slot_held):
            if hasattr(engine, "_set_slot_held"):
                engine._set_slot_held(slot, [])
            else:
                engine.slot_held[slot] = []
        return {"ok": True, "slot": slot, "raw": reply}
    return {"ok": False, "slot": slot, "raw": reply}


_SERVER_NS: dict[str, Any] = {}
_TIER2_STATE_INIT_LOCK = threading.Lock()


def _refresh_env_settings(cfg: dict | None = None) -> None:
    """Sync NVMe/tier-2 env settings into server namespace after `cfg['env']` propagation."""
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k in (
            "STRATA_NVME_PERSIST",
            "STRATA_NVME_DELTA_V2",
            "STRATA_NVME_DELTA_V3",
            "STRATA_NVME_LZ4",
            "STRATA_HEALTH_CACHE_DIGEST",
            "STRATA_L2_GDN_COMPRESS",
            "STRATA_L2_GDN_COMPRESS_MIN_TOKENS",
            "STRATA_L2_PARK_MIN_TOKENS",
            "STRATA_PLE_COPY_POOL",
            "STRATA_NVME_TBW_SOFT_GB",
            "STRATA_TBW_SOFT_GB_DAY",
            "STRATA_NVME_TBW_HARD_GB",
            "STRATA_NVME_DAILY_BUDGET_GIB",
            "STRATA_NVME_WRITE_QUEUE_MIB",
            "STRATA_NVME_REAPER",
            "STRATA_DELTA_ADMIT_TIER2",
            "STRATA_DELTA_ADMIT_TIER2_TTL_S",
            "STRATA_NVME_IDLE_SHADOW_SYNC",
            "STRATA_IDLE_SHADOW_SYNC",
            "STRATA_NVME_SHADOW_IDLE_SEC",
            "STRATA_NVME_SHADOW_MIN_DELTA_TOKENS",
            "STRATA_NVME_SINGLEFLIGHT",
            "STRATA_SINGLEFLIGHT_HIERARCHY",
            "STRATA_SCHED_FAIR_MAX_COLD",
            "STRATA_CONVERSATION_CACHE_DIR",
            "STRATA_ENGINE_QUIT_WAIT_S",
            "STRATA_ENGINE_TERM_WAIT_S",
            "STRATA_ENGINE_KILL_WAIT_S",
        ):
            if k in cfg["env"] and cfg["env"][k] is not None:
                os.environ.setdefault(k, str(cfg["env"][k]))
    ns = _SERVER_NS
    ns["NVME_PERSIST"] = _nvme_env_flag("STRATA_NVME_PERSIST", "0")
    ns["DELTA_ADMIT_TIER2"] = _tier2_delta_admit_on()
    ns["DELTA_ADMIT_TIER2_TTL_S"] = _tier2_delta_ttl_s()
    ns["NVME_IDLE_SHADOW_SYNC"] = _idle_shadow_sync_enabled()
    ns["NVME_TBW_SOFT_GB"] = _tbw_soft_gb()
    ns["NVME_TBW_HARD_BYTES"] = _tbw_hard_bytes()
    ns["NVME_SHADOW_IDLE_SEC"] = _shadow_idle_threshold_sec()
    ns["NVME_SHADOW_MIN_DELTA_TOKENS"] = _shadow_min_delta_tokens()
    ns["NVME_SINGLEFLIGHT"] = _nvme_env_flag("STRATA_NVME_SINGLEFLIGHT", "0")
    ns["SINGLEFLIGHT_HIERARCHY"] = _nvme_env_flag("STRATA_SINGLEFLIGHT_HIERARCHY", "0")
    ns["SCHED_FAIR_MAX_COLD"] = _nvme_env_flag("STRATA_SCHED_FAIR_MAX_COLD", "0")
    ns["CONVERSATION_CACHE_DIR"] = os.environ.get("STRATA_CONVERSATION_CACHE_DIR")


def install(server_ns: dict[str, Any]) -> None:
    """Install 3-tier NVMe IPC, Tier-2 shadow, CONV_DROP/SLOT_DROP, and Anti-Xid close onto server.py."""
    global _SERVER_NS
    _SERVER_NS = server_ns
    _refresh_env_settings()
    server_ns["SessionLeaseRegistry"] = SessionLeaseRegistry
    server_ns["Tier2ShadowEntry"] = Tier2ShadowEntry
    server_ns["_nvme_env_flag"] = _nvme_env_flag
    server_ns["_nvme_env_int"] = _nvme_env_int
    server_ns["_tier2_delta_admit_on"] = _tier2_delta_admit_on
    server_ns["_tier2_delta_ttl_s"] = _tier2_delta_ttl_s
    server_ns["_tier2_prefix64_blake2b"] = _tier2_prefix64_blake2b
    server_ns["conv_drop"] = conv_drop
    server_ns["slot_drop"] = slot_drop

    StrataEngine = server_ns["StrataEngine"]
    Service = server_ns["Service"]
    FATAL_PREFIXES = server_ns["FATAL_PREFIXES"]
    EngineStuck = server_ns["EngineStuck"]
    btrace = server_ns.get("btrace", lambda *_a, **_kw: None)
    parse_batch_window_sample = server_ns["parse_batch_window_sample"]
    parse_stage_in_flight_sample = server_ns["parse_stage_in_flight_sample"]

    orig_engine_init = StrataEngine.__init__

    def _agx_engine_init(self, *args, **kwargs):
        if "nvme_lines" not in self.__dict__:
            self.nvme_lines = queue.Queue()
        if "_tier2_ram_shadow" not in self.__dict__:
            self.__dict__["_tier2_ram_shadow"] = OrderedDict()
        if "_tier2_shadow_lock" not in self.__dict__:
            self.__dict__["_tier2_shadow_lock"] = threading.RLock()
        orig_engine_init(self, *args, **kwargs)
        if "nvme_lines" not in self.__dict__:
            self.nvme_lines = queue.Queue()

    StrataEngine.__init__ = _agx_engine_init

    def _nvme_reply_matches(cmd_head: str, cmd_arg: str, line: str) -> bool:
        if cmd_head == "NVME_CACHE_STATUS":
            return line.startswith("NVME_CACHE_STATUS ")
        if cmd_head == "NVME_FLUSH_ALL":
            return line.startswith("NVME_FLUSH_ALL ")
        if cmd_head in ("NVME_HYDRATE_START", "NVME_CLONE_BASE"):
            if line.startswith("QUEUED "):
                parts = line.split()
                return not cmd_arg or (len(parts) >= 2 and parts[1] == cmd_arg)
            return line.startswith(("HIT_RAM ", "FAILED ")) or line == "MISS"
        if cmd_head == "NVME_HYDRATE_POLL":
            return line.startswith(("READY ", "FAILED ")) or line == "PENDING"
        if cmd_head == "CONV_DROP":
            if line.startswith("ERR CONV_DROP"):
                parts = line.split()
                if cmd_arg and len(parts) >= 3 and parts[2] not in ("missing_key", "missing_slot", "invalid_slot", "unsupported", "busy"):
                    return parts[2] == cmd_arg
                return True
            if not line.startswith("OK CONV_DROP"):
                return False
            parts = line.split()
            return not cmd_arg or len(parts) < 3 or parts[2] == cmd_arg
        if cmd_head == "SLOT_DROP":
            if line.startswith("ERR SLOT_DROP"):
                parts = line.split()
                if cmd_arg and len(parts) >= 3 and parts[2] not in ("missing_key", "missing_slot", "invalid_slot", "unsupported", "busy"):
                    return parts[2] == cmd_arg
                return True
            if not line.startswith("OK SLOT_DROP"):
                return False
            parts = line.split()
            return not cmd_arg or len(parts) < 3 or parts[2] == cmd_arg
        return True

    def _nvme_ipc(self, cmd: str, timeout: float = 30.0) -> str:
        nvme_q = getattr(self, "nvme_lines", None)
        if nvme_q is None or not self.alive():
            return "MISS"
        parts = cmd.split()
        cmd_head = parts[0] if parts else ""
        cmd_arg = parts[1] if len(parts) > 1 else ""
        lock = self.__dict__.setdefault("_nvme_cmd_lock", threading.Lock())
        with lock:
            while not nvme_q.empty():
                try:
                    nvme_q.get_nowait()
                except queue.Empty:
                    break
                pending = int(self.__dict__.get("_nvme_ipc_pending_orphans", 0) or 0)
                if pending > 0:
                    pending -= 1
                    self.__dict__["_nvme_ipc_pending_orphans"] = pending
                    if pending == 0:
                        self.__dict__["_nvme_ipc_desync"] = False
            self._send(cmd)
            deadline = time.monotonic() + max(0.0, float(timeout))
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    pending = int(self.__dict__.get("_nvme_ipc_pending_orphans", 0) or 0) + 1
                    self.__dict__["_nvme_ipc_pending_orphans"] = pending
                    self.__dict__["_nvme_ipc_desync"] = True
                    self.__dict__["_nvme_ipc_desync_count"] = int(
                        self.__dict__.get("_nvme_ipc_desync_count", 0) or 0
                    ) + 1
                    return "FAILED timeout"
                try:
                    line = nvme_q.get(timeout=rem)
                except queue.Empty:
                    pending = int(self.__dict__.get("_nvme_ipc_pending_orphans", 0) or 0) + 1
                    self.__dict__["_nvme_ipc_pending_orphans"] = pending
                    self.__dict__["_nvme_ipc_desync"] = True
                    self.__dict__["_nvme_ipc_desync_count"] = int(
                        self.__dict__.get("_nvme_ipc_desync_count", 0) or 0
                    ) + 1
                    return "FAILED timeout"
                if line is None:
                    return "FAILED engine_died"
                sline = line.strip()
                if _nvme_reply_matches(cmd_head, cmd_arg, sline):
                    return sline
                # Drain mismatched stale reply from an earlier timed-out command and keep waiting.
                pending = int(self.__dict__.get("_nvme_ipc_pending_orphans", 0) or 0)
                if pending > 0:
                    pending -= 1
                    self.__dict__["_nvme_ipc_pending_orphans"] = pending
                    if pending == 0:
                        self.__dict__["_nvme_ipc_desync"] = False

    def _engine_nvme_flag(self, name: str, default: str = "0") -> bool:
        raw = os.environ.get(name)
        if raw is None:
            raw = (getattr(self, "env", None) or {}).get(name)
        if raw is None:
            return default.strip() == "1"
        return str(raw).strip() == "1"

    def _dispatch_nvme_hydrate_done(self, sline: str) -> None:
        parts = sline.split()
        if len(parts) < 3:
            return
        req_id, st = parts[1], parts[2]
        try:
            toks = int(parts[3]) if len(parts) >= 4 else 0
        except ValueError:
            toks = 0
        lock = self.__dict__.get("_nvme_hydrate_lock")
        waiters = self.__dict__.get("_nvme_hydrate_waiters")
        if lock is not None and waiters is not None:
            with lock:
                entry = waiters.get(req_id)
                if entry is not None:
                    entry[1][:] = [(st, toks)]
                    entry[0].set()

    def _fail_all_nvme_hydrate_waiters(self) -> None:
        lock = self.__dict__.get("_nvme_hydrate_lock")
        waiters = self.__dict__.get("_nvme_hydrate_waiters")
        if lock is not None and waiters is not None:
            with lock:
                for ev, slot_res in waiters.values():
                    if not slot_res:
                        slot_res[:] = [("FAILED", 0)]
                    ev.set()

    def nvme_cache_status(self, force: bool = False, min_interval: float = 2.0, timeout: float = 5.0) -> dict | None:
        if not (self._engine_nvme_flag("STRATA_NVME_PERSIST", "0") or health_cache_digest_enabled()):
            return None
        if getattr(self, "nvme_lines", None) is None or not self.alive():
            return None
        status_lock = self.__dict__.setdefault("_nvme_status_lock", threading.Lock())
        with status_lock:
            now = time.monotonic()
            last = float(self.__dict__.get("_nvme_status_last", 0.0) or 0.0)
            if not force and (now - last) < min_interval:
                return None
            self._nvme_status_last = now
        reply = self._nvme_ipc("NVME_CACHE_STATUS", timeout=timeout)
        if not reply.startswith("NVME_CACHE_STATUS "):
            return None
        out: dict[str, object] = {}
        evicted: list[str] = []
        for kv in reply.split()[1:]:
            k, eq, v = kv.partition("=")
            if not eq:
                continue
            if k == "evicted_keys":
                if v and v != "none":
                    evicted = [x.strip() for x in v.split(",") if x.strip()]
                out[k] = evicted
            elif k == "cache_digest":
                out[k] = v.strip().lower()
            elif v.isdigit():
                out[k] = int(v)
            else:
                out[k] = v
        self.__dict__["_last_nvme_status"] = dict(out)
        self.__dict__["_last_nvme_status_mono"] = time.monotonic()
        leases = getattr(self, "session_leases", None)
        ck_raw = out.get("compat_key")
        ck = _normalize_compat_key(str(ck_raw)) if ck_raw else ""
        if ck:
            if leases is not None and hasattr(leases, "set_compat_key"):
                leases.set_compat_key(ck)
            reaper = getattr(self, "nvme_reaper", None)
            if reaper is not None and hasattr(reaper, "set_active_compat_key"):
                reaper.set_active_compat_key(ck)
            lstore = getattr(self, "lineage_store", None)
            if lstore is not None and hasattr(lstore, "set_compat_key"):
                lstore.set_compat_key(ck)
        if leases is not None and evicted and hasattr(leases, "sync_cpp_evictions"):
            leases.sync_cpp_evictions(evicted)
        if evicted and hasattr(self, "_bump_sched_cache_epoch") and os.environ.get("STRATA_SCHED_FAIR_MAX_COLD", "0").strip() == "1":
            self._bump_sched_cache_epoch(wake=True)
        return out

    def _register_nvme_hydrate_waiter(self, req_id: str) -> tuple[threading.Event, list]:
        ev = threading.Event()
        slot_res: list = []
        lock = self.__dict__.setdefault("_nvme_hydrate_lock", threading.Lock())
        waiters = self.__dict__.setdefault("_nvme_hydrate_waiters", {})
        with lock:
            waiters[req_id] = (ev, slot_res)
        return ev, slot_res

    def _pop_nvme_hydrate_waiter(self, req_id: str) -> None:
        lock = self.__dict__.get("_nvme_hydrate_lock")
        waiters = self.__dict__.get("_nvme_hydrate_waiters")
        if lock is not None and waiters is not None:
            with lock:
                waiters.pop(req_id, None)

    def _await_nvme_hydrate(
        self,
        req_id: str,
        *,
        ev: threading.Event,
        slot_res: list,
        cancel: threading.Event | None = None,
        timeout_s: float = 30.0,
    ) -> tuple[str, int]:
        push_on = self._engine_nvme_flag("STRATA_NVME_HYDRATE_PUSH", "0")
        deadline = time.monotonic() + max(0.5, timeout_s)
        try:
            if push_on:
                while True:
                    if ev.is_set() and slot_res:
                        st, toks = slot_res[0]
                        return ("READY", int(toks)) if st == "READY" else ("FAILED", 0)
                    if (cancel is not None and cancel.is_set()) or not self.alive():
                        return "FAILED", 0
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return "FAILED", 0
                    ev.wait(timeout=min(0.05, rem))
            else:
                while time.monotonic() < deadline:
                    if ev.is_set() and slot_res:
                        st, toks = slot_res[0]
                        return ("READY", int(toks)) if st == "READY" else ("FAILED", 0)
                    if (cancel is not None and cancel.is_set()) or not self.alive():
                        return "FAILED", 0
                    poll = self._nvme_ipc(f"NVME_HYDRATE_POLL {req_id}", timeout=5.0)
                    if poll.startswith("READY "):
                        try:
                            toks = int(poll.split()[1])
                        except (IndexError, ValueError):
                            toks = 0
                        return "READY", toks
                    if poll == "PENDING":
                        time.sleep(0.001)
                        continue
                    return "FAILED", 0
                return "FAILED", 0
        finally:
            self._pop_nvme_hydrate_waiter(req_id)

    def _nvme_pre_admit_hydrate_once(
        self,
        session_key: str,
        *,
        base_key: str = "",
        base_len: int = 0,
        expect_seq: int = -1,
        expect_sha: str = "",
        prompt_len: int = -1,
        expect_prefix_hash: int = 0,
        expect_hash64: int = 0,
        cancel: threading.Event | None = None,
        is_base_clone: bool = False,
        timeout_s: float = 30.0,
    ) -> tuple[str, int]:
        req_id = uuid.uuid4().hex[:12]
        if is_base_clone and base_key:
            cmd = f"NVME_CLONE_BASE {req_id} {session_key} {base_key}"
            if base_len > 0:
                cmd += f" expect_len={int(base_len)}"
        else:
            cmd = f"NVME_HYDRATE_START {req_id} {session_key}"
            if base_key:
                cmd += f" base={base_key}"
            if expect_seq >= 0:
                cmd += f" expect_seq={int(expect_seq)}"
            if expect_sha:
                cmd += f" expect_sha={expect_sha}"
        if prompt_len >= 0:
            cmd += f" prompt_len={int(prompt_len)}"
        if expect_prefix_hash:
            cmd += f" expect_prefix_hash={int(expect_prefix_hash)}"
        if expect_hash64:
            cmd += f" expect_hash64={int(expect_hash64)}"
        ev, slot_res = self._register_nvme_hydrate_waiter(req_id)
        resp = self._nvme_ipc(cmd, timeout=min(10.0, timeout_s))
        if resp.startswith("HIT_RAM "):
            self._pop_nvme_hydrate_waiter(req_id)
            try:
                toks = int(resp.split()[1])
            except (IndexError, ValueError):
                toks = 0
            return "HIT_RAM", toks
        if resp == "MISS" or not resp.startswith("QUEUED "):
            self._pop_nvme_hydrate_waiter(req_id)
            return ("MISS", 0) if resp == "MISS" else ("FAILED", 0)
        return self._await_nvme_hydrate(req_id, ev=ev, slot_res=slot_res, cancel=cancel, timeout_s=timeout_s)

    def _finish_nvme_sf(self, sf_key: str, sf_entry: dict, res_pair: tuple[str, int] | None) -> None:
        sf_lock = self.__dict__.setdefault("_nvme_sf_lock", threading.Lock())
        sf_map = self.__dict__.setdefault("_nvme_sf_inflight", {})
        with sf_lock:
            if res_pair is None:
                while sf_entry["waiters"]:
                    wev, wcancel, wstate = sf_entry["waiters"].popleft()
                    if wcancel is not None and wcancel.is_set():
                        wstate[:] = ["cancelled"]
                        wev.set()
                        continue
                    wstate[:] = ["promoted"]
                    wev.set()
                    return
            sf_entry["res"] = res_pair if res_pair is not None else ("FAILED", 0)
            sf_entry["done"] = True
            if sf_map.get(sf_key) is sf_entry:
                sf_map.pop(sf_key, None)
            waiters = list(sf_entry["waiters"])
            sf_entry["waiters"].clear()
        sf_entry["ev"].set()
        for wev, _wc, wstate in waiters:
            wstate[:] = ["done"]
            wev.set()

    def nvme_pre_admit_hydrate(
        self,
        session_key: str,
        *,
        base_key: str = "",
        base_len: int = 0,
        expect_seq: int = -1,
        expect_sha: str = "",
        prompt_len: int = -1,
        expect_prefix_hash: int = 0,
        expect_hash64: int = 0,
        cancel: threading.Event | None = None,
        is_base_clone: bool = False,
        timeout_s: float = 30.0,
    ) -> tuple[str, int]:
        sf_on = os.environ.get("STRATA_NVME_SINGLEFLIGHT", "0").strip() == "1" or os.environ.get("STRATA_SINGLEFLIGHT_HIERARCHY", "0").strip() == "1"
        sf_key = ""
        sf_entry = None
        if sf_on:
            if is_base_clone and base_key:
                sf_key = f"base:{base_key}:{int(base_len)}"
            elif session_key:
                sf_key = f"sess:{session_key}:{int(expect_seq)}"
        if sf_key:
            from collections import deque
            sf_lock = self.__dict__.setdefault("_nvme_sf_lock", threading.Lock())
            sf_map = self.__dict__.setdefault("_nvme_sf_inflight", {})
            while True:
                with sf_lock:
                    existing = sf_map.get(sf_key)
                    if existing is None:
                        sf_entry = {"ev": threading.Event(), "res": None, "waiters": deque(), "done": False}
                        sf_map[sf_key] = sf_entry
                        break
                    wev = threading.Event()
                    wstate: list[str] = []
                    w_item = (wev, cancel, wstate)
                    existing["waiters"].append(w_item)
                deadline_sf = time.monotonic() + max(0.5, timeout_s)
                while not wev.is_set() and not existing["ev"].is_set():
                    if cancel is not None and cancel.is_set():
                        rem_sf = -1.0
                    else:
                        rem_sf = deadline_sf - time.monotonic()
                    if rem_sf <= 0:
                        was_promoted_on_exit = False
                        with sf_lock:
                            try:
                                existing["waiters"].remove(w_item)
                                return "FAILED", 0
                            except ValueError:
                                was_promoted_on_exit = bool(wstate and wstate[0] == "promoted")
                        if was_promoted_on_exit:
                            self._finish_nvme_sf(sf_key, existing, None)
                        return "FAILED", 0
                    wev.wait(timeout=min(0.05, rem_sf))
                with sf_lock:
                    try:
                        existing["waiters"].remove(w_item)
                    except ValueError:
                        pass
                    was_promoted = bool(wstate and wstate[0] == "promoted")
                    was_cancelled = bool(wstate and wstate[0] == "cancelled")
                if was_promoted:
                    if cancel is not None and cancel.is_set():
                        self._finish_nvme_sf(sf_key, existing, None)
                        return "FAILED", 0
                    sf_entry = existing
                    break
                if was_cancelled or (cancel is not None and cancel.is_set()):
                    return "FAILED", 0
                res_sf = existing.get("res")
                if res_sf is not None:
                    st_sf, toks_sf = res_sf
                    if is_base_clone and base_key and st_sf in ("HIT_RAM", "READY") and toks_sf > 0:
                        return ("HIT_RAM", int(toks_sf))
                    return str(st_sf), int(toks_sf)
                return "FAILED", 0
        try:
            res_pair = self._nvme_pre_admit_hydrate_once(
                session_key,
                base_key=base_key,
                base_len=base_len,
                expect_seq=expect_seq,
                expect_sha=expect_sha,
                prompt_len=prompt_len,
                expect_prefix_hash=expect_prefix_hash,
                expect_hash64=expect_hash64,
                cancel=cancel,
                is_base_clone=is_base_clone,
                timeout_s=timeout_s,
            )
        except BaseException:
            if sf_entry is not None:
                self._finish_nvme_sf(sf_key, sf_entry, None)
            raise
        if sf_entry is not None:
            ok_pub = res_pair[0] in ("HIT_RAM", "READY", "MISS")
            self._finish_nvme_sf(sf_key, sf_entry, res_pair if ok_pub else None)
        return res_pair

    def _tier2_shadow_state(self):
        shadow = self.__dict__.get("_tier2_ram_shadow")
        lock = self.__dict__.get("_tier2_shadow_lock")
        if shadow is not None and lock is not None:
            return shadow, lock
        with _TIER2_STATE_INIT_LOCK:
            shadow = self.__dict__.get("_tier2_ram_shadow")
            if shadow is None:
                shadow = OrderedDict()
                self.__dict__["_tier2_ram_shadow"] = shadow
            lock = self.__dict__.get("_tier2_shadow_lock")
            if lock is None:
                lock = threading.RLock()
                self.__dict__["_tier2_shadow_lock"] = lock
            return shadow, lock

    def _tier2_shadow_key(self, session_id_or_key: str | None) -> str:
        if not session_id_or_key:
            return ""
        norm = _normalize_nvme_key(session_id_or_key)
        return norm or str(session_id_or_key).strip()

    def _tier2_shadow_limits(self) -> tuple[int, float]:
        info = getattr(self, "info", None) or {}
        try:
            slots = max(1, int(info.get("conversation_cache_slots") or 24))
        except (TypeError, ValueError):
            slots = 24
        try:
            mib = max(64.0, float(info.get("conversation_cache_mib") or 40960.0))
        except (TypeError, ValueError):
            mib = 40960.0
        return slots, mib

    def _tier2_shadow_park(self, session_id_or_key: str | None, tokens: list[int], *, est_mib: float | None = None) -> None:
        if not _tier2_delta_admit_on() or not tokens:
            return
        key = self._tier2_shadow_key(session_id_or_key)
        if not key:
            return
        shadow, lock = self._tier2_shadow_state()
        max_slots, max_mib = self._tier2_shadow_limits()
        entry_mib = float(est_mib) if est_mib is not None else max(1.0, len(tokens) * 0.08)
        k = len(tokens)
        anchors = (
            (int(tokens[k - 1]), int(tokens[k - 2]), int(tokens[k >> 1]), int(tokens[(k * 3) >> 2]))
            if k >= 64
            else (0, 0, 0, 0)
        )
        entry = Tier2ShadowEntry(
            cached_len=k,
            prefix64_blake2b=_tier2_prefix64_blake2b(tokens),
            anchors=anchors,
            parked_mono_s=time.monotonic(),
            est_mib=entry_mib,
            engine_epoch=int(getattr(self, "gen", 0) or 0),
        )
        with lock:
            shadow.pop(key, None)
            shadow[key] = entry
            shadow.move_to_end(key)
            total_mib = sum(e.est_mib for e in shadow.values())
            evicted = 0
            while shadow and (len(shadow) > max_slots or total_mib > max_mib):
                _, popped = shadow.popitem(last=False)
                total_mib -= popped.est_mib
                evicted += 1
            if evicted:
                self.__dict__["_tier2_explicit_evictions"] = self.__dict__.get("_tier2_explicit_evictions", 0) + evicted
        if hasattr(self, "_bump_sched_cache_epoch") and os.environ.get("STRATA_SCHED_FAIR_MAX_COLD", "0").strip() == "1":
            self._bump_sched_cache_epoch(wake=True)

    def _tier2_on_slot_overwrite(
        self,
        slot: int,
        held_snap: list[int],
        new_session_id_or_key: str | None,
        *,
        defer_park: bool = False,
    ) -> tuple[str, list[int]] | None:
        if not _tier2_delta_admit_on():
            return None
        skey_now = self._tier2_shadow_key(new_session_id_or_key)
        slot_skeys = self.__dict__.setdefault("_slot_last_session_key", {})
        prev_skey = slot_skeys.get(slot)
        to_park: tuple[str, list[int]] | None = None
        if held_snap and prev_skey and prev_skey != skey_now:
            if defer_park:
                to_park = (prev_skey, held_snap)
            else:
                self._tier2_shadow_park(prev_skey, held_snap)
        if skey_now:
            slot_skeys[slot] = skey_now
        else:
            slot_skeys.pop(slot, None)
        return to_park

    def _tier2_shadow_delete(self, session_id_or_key: str | None) -> bool:
        if not _tier2_delta_admit_on():
            return False
        key = self._tier2_shadow_key(session_id_or_key)
        if not key:
            return False
        shadow, lock = self._tier2_shadow_state()
        with lock:
            removed = shadow.pop(key, None) is not None
        if removed and hasattr(self, "_bump_sched_cache_epoch") and os.environ.get("STRATA_SCHED_FAIR_MAX_COLD", "0").strip() == "1":
            self._bump_sched_cache_epoch(wake=True)
        return removed

    def _tier2_shadow_reconcile_evictions(self, evictions_total: int) -> int:
        if not _tier2_delta_admit_on():
            return 0
        shadow, lock = self._tier2_shadow_state()
        with lock:
            last_seen = int(self.__dict__.get("_tier2_last_evictions_total", 0))
            reset_cleared = False
            popped = 0
            if evictions_total < last_seen:
                self.__dict__["_tier2_last_evictions_total"] = evictions_total
                self.__dict__["_tier2_explicit_evictions"] = 0
                shadow.clear()
                reset_cleared = True
            else:
                delta = evictions_total - last_seen
                self.__dict__["_tier2_last_evictions_total"] = evictions_total
                explicit = int(self.__dict__.get("_tier2_explicit_evictions", 0))
                accounted = min(delta, explicit)
                self.__dict__["_tier2_explicit_evictions"] = max(0, explicit - accounted)
                unaccounted = delta - accounted
                while unaccounted > 0 and shadow:
                    shadow.popitem(last=False)
                    unaccounted -= 1
                    popped += 1
        if (popped > 0 or reset_cleared) and hasattr(self, "_bump_sched_cache_epoch") and os.environ.get("STRATA_SCHED_FAIR_MAX_COLD", "0").strip() == "1":
            self._bump_sched_cache_epoch(wake=True)
        return popped

    def _tier2_shadow_lookup_lcp(self, session_id_or_key: str | None, prompt: list[int]) -> int:
        if not _tier2_delta_admit_on() or not prompt:
            return 0
        key = self._tier2_shadow_key(session_id_or_key)
        if not key:
            return 0
        shadow, lock = self._tier2_shadow_state()
        cur_epoch = int(getattr(self, "gen", 0) or 0)
        ttl_s = _tier2_delta_ttl_s()
        now_mono = time.monotonic()
        with lock:
            entry = shadow.get(key)
            if entry is None:
                return 0
            if entry.engine_epoch != cur_epoch or (now_mono - entry.parked_mono_s) > ttl_s:
                shadow.pop(key, None)
                return 0
        plen = len(prompt)
        if entry.cached_len < 64 and plen < 64:
            return 0
        if entry.cached_len >= 64 and (plen < 64 or _tier2_prefix64_blake2b(prompt[:64]) != entry.prefix64_blake2b):
            return 0
        k = entry.cached_len
        if k < 64 or k >= plen:
            return 0
        a0, a1, a2, a3 = entry.anchors
        if (
            int(prompt[k - 1]) == a0
            and int(prompt[k - 2]) == a1
            and int(prompt[k >> 1]) == a2
            and int(prompt[(k * 3) >> 2]) == a3
        ):
            return k
        return 0

    def _pre_admit_nvme(self, prompt: list[int], cancel: threading.Event | None) -> None:
        if cancel is None or not self._engine_nvme_flag("STRATA_NVME_PERSIST", "0"):
            return
        if getattr(cancel, "_strata_cache_bypass", False):
            setattr(cancel, "_strata_nvme_hydrated_tokens", 0)
            return
        if getattr(self, "nvme_lines", None) is None:
            return
        is_ephemeral = bool(getattr(cancel, "_strata_ephemeral", False))
        session_id = "" if is_ephemeral else (getattr(cancel, "_strata_session_id", "") or "")
        session_key = "" if is_ephemeral else (getattr(cancel, "_strata_nvme_key", "") or (_normalize_nvme_key(session_id) if session_id else ""))
        base_key = getattr(cancel, "_strata_base_key", "") or ""
        base_len = int(getattr(cancel, "_strata_base_len", 0) or 0)
        base_hash64 = int(getattr(cancel, "_strata_base_hash64", 0) or 0)
        reaper = getattr(self, "nvme_reaper", None)
        leases = getattr(self, "session_leases", None)
        if not session_key and not base_key:
            return
        if not session_key and base_key:
            session_key = _normalize_nvme_key(f"anon-{uuid.uuid4().hex}")
            setattr(cancel, "_strata_nvme_key", session_key)
        plen = len(prompt)
        min_hydrate_tokens = max(0, _nvme_env_int("STRATA_NVME_HYDRATE_MIN_PROMPT_TOKENS", 512))
        if plen < min_hydrate_tokens:
            setattr(cancel, "_strata_nvme_hydrated_tokens", 0)
            return
        p64 = _tokens_prefix64_hash64(prompt)
        if leases is not None and hasattr(leases, "mark_hydrating") and session_key:
            leases.mark_hydrating(session_key, True)
        try:
            is_turn1 = True if is_ephemeral else bool(getattr(cancel, "_strata_is_turn1", False))
            is_base_clone = bool(is_turn1 and base_key)
            if is_ephemeral and not is_base_clone:
                setattr(cancel, "_strata_nvme_hydrated_tokens", 0)
                return
            expect_h64 = (base_hash64 if (is_base_clone and base_hash64) else (_tokens_hash64(prompt[:base_len]) if (is_base_clone and 0 < base_len <= plen) else 0))
            status, toks = self.nvme_pre_admit_hydrate(
                session_key,
                base_key=base_key,
                base_len=base_len,
                prompt_len=plen,
                expect_prefix_hash=p64,
                expect_hash64=expect_h64,
                cancel=cancel,
                is_base_clone=is_base_clone,
            )
            if status in ("HIT_RAM", "READY") and toks > 0:
                setattr(cancel, "_strata_nvme_hydrated_tokens", toks)
                if status == "HIT_RAM":
                    setattr(cancel, "_strata_tier2_ram_hit", True)
                if is_base_clone or (base_key and base_len > 0 and toks == base_len):
                    setattr(cancel, "_strata_base_cloned_tokens", toks)
                if reaper is not None:
                    if base_key and toks == base_len:
                        reaper.touch_key(base_key, is_base=True)
                    elif not is_ephemeral and session_key:
                        reaper.touch_key(session_key, is_base=False)
                return
            setattr(cancel, "_strata_nvme_hydrated_tokens", 0)
        finally:
            if leases is not None and hasattr(leases, "mark_hydrating") and session_key:
                leases.mark_hydrating(session_key, False)

    @staticmethod
    def _nvme_ipc_opts(
        cancel: threading.Event | None,
        *,
        is_badmit: bool = False,
        include_base_save: bool = True,
        include_base_clone: bool = True,
    ) -> str:
        if cancel is None or not _nvme_env_flag("STRATA_NVME_PERSIST", "0"):
            return ""
        parts = []
        is_ephemeral = bool(getattr(cancel, "_strata_ephemeral", False))
        nkey = "" if is_ephemeral else (getattr(cancel, "_strata_nvme_key", "") or "")
        if nkey:
            parts.append(f"nvme_key={nkey}")
        if is_badmit:
            parts.append("allow_nvme=0")
        if include_base_clone and _nvme_env_flag("STRATA_BASE_CLONE_DIRECT", "0"):
            bkey_direct = _normalize_nvme_key(getattr(cancel, "_strata_base_key", "") or "")
            blen_direct = int(getattr(cancel, "_strata_base_len", 0) or 0)
            hyd_direct = int(getattr(cancel, "_strata_nvme_hydrated_tokens", 0) or 0)
            if bkey_direct and blen_direct > 0 and hyd_direct == blen_direct:
                parts.append(f"base_key={bkey_direct}")
        if include_base_save and not is_ephemeral:
            bkey = getattr(cancel, "_strata_base_save_key", "") or ""
            blen = int(getattr(cancel, "_strata_base_save_len", 0) or 0)
            if bkey and blen > 0:
                parts.append(f"base_save_key={bkey} base_save_len={blen}")
        if not is_ephemeral and _nvme_env_flag("STRATA_TAIL_CHUNK_ANCHOR", "0") and _nvme_env_flag("STRATA_TAIL_CHUNK_ANCHOR_WIRE", "0"):
            t_anc = int(getattr(cancel, "_strata_tail_anchor_len", 0) or 0)
            if t_anc > 0:
                parts.append(f"tail_anchor={t_anc}")
        return (" " + " ".join(parts)) if parts else ""

    @staticmethod
    def _release_base_singleflight(eng_or_self, cancel: threading.Event | None, *, ok: bool = True) -> None:
        if cancel is None or not getattr(cancel, "_strata_base_singleflight_owned", False):
            return
        bkey = getattr(cancel, "_strata_base_save_key", "") or ""
        blen = int(getattr(cancel, "_strata_base_save_len", 0) or 0)
        sf = getattr(eng_or_self, "base_singleflight", None) or eng_or_self.__dict__.get("_base_singleflight")
        owned_keys = getattr(cancel, "_strata_sf_owned_keys", None)
        if sf is not None and owned_keys and hasattr(sf, "finish_hierarchy"):
            sf.finish_hierarchy(owned_keys, ok=ok, default_tokens=(blen if ok else 0), promote_on_abort=True)
            setattr(cancel, "_strata_sf_owned_keys", None)
        elif sf is not None and bkey:
            if hasattr(sf, "finish_leader"):
                sf.finish_leader(bkey, cached_tokens=blen if ok else 0, ok=ok)
            else:
                sf.release(bkey)
        setattr(cancel, "_strata_base_singleflight_owned", False)

    def _agx_pump(self):
        proc, lines = self.proc, self.lines
        nvme_lines = getattr(self, "nvme_lines", None)
        slot_q = self.slot_q
        slot_busy = self.slot_busy
        dsv41_multi = getattr(self, "dsv41_multi", 0) > 1
        dsv41_rids = getattr(self, "_dsv41_rids", {})
        log = getattr(self, "log", None)
        line = None
        for line in proc.stdout:
            if line.startswith("ERR ") and log not in (None, subprocess.DEVNULL):
                try:
                    log.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} native {line.rstrip()}\n")
                    log.flush()
                except (OSError, ValueError):
                    pass
            if line.startswith(FATAL_PREFIXES):
                if self.proc is proc:
                    self.silent_note = "Unrecoverable native verification failure: " + line[4:].strip()
                    self.ended = True
                try:
                    proc.terminate()
                except OSError:
                    pass
                break
            if line.startswith(("INFO expert_slots=", "INFO pcie_frac=")):
                if self.proc is proc:
                    self._update_info(line)
                continue
            if line.startswith("BSTAT"):
                sample = parse_batch_window_sample(line)
                if sample is not None and self.proc is proc:
                    self.terminal_batch_sample = {**sample, "observed_monotonic": time.monotonic()}
                continue
            if line.startswith("PSTAT"):
                sample = parse_stage_in_flight_sample(line)
                if sample is not None and self.proc is proc:
                    self.terminal_stage_sample = {**sample, "observed_monotonic": time.monotonic()}
                continue
            if dsv41_multi and self._route_dsv41_multi(line, slot_q, slot_busy, dsv41_rids):
                continue
            if line.startswith(("BT ", "BDONE ")) and slot_q:
                try:
                    b = int(line.split()[1])
                    if b < 0 or b >= len(slot_q):
                        continue
                    if not slot_busy[b]:
                        self.stale_frames = getattr(self, "stale_frames", 0) + 1
                        btrace("stale frame dropped", line.strip()[:60])
                        continue
                    slot_q[b].put(line)
                    continue
                except (IndexError, ValueError):
                    pass
            sline = line.rstrip("\r\n")
            if sline.startswith("NVME_HYDRATE_DONE "):
                self._dispatch_nvme_hydrate_done(sline)
                continue
            if nvme_lines is not None and (
                sline.startswith((
                    "NVME_CACHE_STATUS ",
                    "NVME_FLUSH_ALL ",
                    "HIT_RAM ",
                    "QUEUED ",
                    "READY ",
                    "FAILED ",
                    "OK CONV_DROP",
                    "ERR CONV_DROP",
                    "OK SLOT_DROP",
                    "ERR SLOT_DROP",
                ))
                or sline in ("MISS", "PENDING")
            ):
                nvme_lines.put(line)
                continue
            lines.put(line)
        if self.proc is proc:
            self.ended = True
            rc = proc.poll() if hasattr(proc, "poll") else getattr(proc, "returncode", None)
            if rc is not None:
                self._last_exit_code = rc
            if line and line.startswith("ERR"):
                self.last_err = line[4:].strip()
        lines.put(None)
        if nvme_lines is not None:
            nvme_lines.put(None)
        for q in slot_q:
            q.put(None)
        self._fail_all_nvme_hydrate_waiters()

    def _agx_close(self, deadline: float | None = None):
        if self.proc is None:
            return
        eff_deadline = deadline if deadline is not None else (time.monotonic() + 105.0)
        wlock = getattr(self, "wlock", None)

        def _stdin_send(payload: str | None, *, close_stdin: bool = False) -> None:
            stdin_obj = getattr(self.proc, "stdin", None)
            if stdin_obj is None:
                return
            if wlock is not None:
                with wlock:
                    if payload is not None:
                        stdin_obj.write(payload)
                        stdin_obj.flush()
                    if close_stdin:
                        stdin_obj.close()
            else:
                if payload is not None:
                    stdin_obj.write(payload)
                    stdin_obj.flush()
                if close_stdin:
                    stdin_obj.close()

        try:
            if self.proc.poll() is None:
                cur_quit_wait = server_ns.get("ENGINE_QUIT_WAIT_S", 20)
                cur_term_wait = server_ns.get("ENGINE_TERM_WAIT_S", 5)
                cur_kill_wait = server_ns.get("ENGINE_KILL_WAIT_S", 20)
                term_env = os.environ.get("STRATA_ENGINE_TERM_WAIT_S", "").strip()
                if term_env.isdigit():
                    cur_term_wait = max(1, int(term_env))
                kill_env = os.environ.get("STRATA_ENGINE_KILL_WAIT_S", "").strip()
                if kill_env.isdigit():
                    cur_kill_wait = max(1, int(kill_env))
                try:
                    self.closing = True
                    pump = getattr(self, "pump", None)
                    quit_env = os.environ.get("STRATA_ENGINE_QUIT_WAIT_S", "").strip()
                    if quit_env.isdigit():
                        quit_wait = max(1, int(quit_env))
                    elif _nvme_env_flag("STRATA_NVME_PERSIST", "0") and cur_quit_wait == 20:
                        quit_wait = 30
                    else:
                        quit_wait = cur_quit_wait
                    term_reserve = float(cur_term_wait)
                    quit_reserve = min(float(quit_wait), 30.0)
                    can_flush_nvme = (
                        _nvme_env_flag("STRATA_NVME_PERSIST", "0")
                        and getattr(self, "nvme_lines", None) is not None
                        and not getattr(self, "ended", False)
                        and ((pump is not None and pump.is_alive()) or "_send" in getattr(self, "__dict__", {}))
                    )
                    if can_flush_nvme:
                        try:
                            _stdin_send("STOP\n")
                        except (OSError, AttributeError, ValueError):
                            pass
                        try:
                            rem_for_flush = max(1.0, (eff_deadline - time.monotonic()) - quit_reserve - term_reserve)
                            cfg_flush = max(1.0, float(_nvme_env_int("STRATA_NVME_SHUTDOWN_FLUSH_TIMEOUT_S", 90)))
                            flush_timeout = min(100.0, cfg_flush, rem_for_flush)
                            self._nvme_ipc("NVME_FLUSH_ALL", timeout=flush_timeout)
                        except Exception:
                            pass
                        _stdin_send("QUIT\n", close_stdin=True)
                    else:
                        _stdin_send("STOP\nQUIT\n", close_stdin=True)
                    rem_for_quit = max(1.0, (eff_deadline - time.monotonic()) - term_reserve)
                    eff_quit_wait = min(float(quit_wait), rem_for_quit)
                    self.proc.wait(timeout=eff_quit_wait)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    self.proc.terminate()
                    rem_for_term = max(1.0, eff_deadline - time.monotonic())
                    self.proc.wait(timeout=min(float(cur_term_wait), rem_for_term))
        except subprocess.TimeoutExpired:
            self.proc.kill()
            try:
                kill_wait = server_ns.get("ENGINE_KILL_WAIT_S", 20)
                kill_env = os.environ.get("STRATA_ENGINE_KILL_WAIT_S", "").strip()
                if kill_env.isdigit():
                    kill_wait = max(1, int(kill_env))
                self.proc.wait(timeout=kill_wait)
            except subprocess.TimeoutExpired:
                raise EngineStuck("Strata is still releasing GPU/RAM; retry unloading after it exits") from None
        except OSError:
            pass
        finally:
            if self.proc.poll() is not None:
                self._last_exit_code = getattr(self.proc, "returncode", None)
                if self.pump is not None and self.pump.ident is not None:
                    self.pump.join(timeout=2)
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass
                self.proc.stdout.close()
                if self.log not in (None, subprocess.DEVNULL):
                    self.log.close()
                self.proc = None
                self.ended = True
                self.progress, self.last = None, {}
                self.progress_ms, self.reused = 0, 0

    StrataEngine._nvme_ipc = _nvme_ipc
    StrataEngine._engine_nvme_flag = _engine_nvme_flag
    StrataEngine._dispatch_nvme_hydrate_done = _dispatch_nvme_hydrate_done
    StrataEngine._fail_all_nvme_hydrate_waiters = _fail_all_nvme_hydrate_waiters
    StrataEngine.nvme_cache_status = nvme_cache_status
    StrataEngine._register_nvme_hydrate_waiter = _register_nvme_hydrate_waiter
    StrataEngine._pop_nvme_hydrate_waiter = _pop_nvme_hydrate_waiter
    StrataEngine._await_nvme_hydrate = _await_nvme_hydrate
    StrataEngine._nvme_pre_admit_hydrate_once = _nvme_pre_admit_hydrate_once
    StrataEngine._finish_nvme_sf = _finish_nvme_sf
    StrataEngine.nvme_pre_admit_hydrate = nvme_pre_admit_hydrate
    StrataEngine._tier2_shadow_state = _tier2_shadow_state
    StrataEngine._tier2_shadow_key = _tier2_shadow_key
    StrataEngine._tier2_shadow_limits = _tier2_shadow_limits
    StrataEngine._tier2_shadow_park = _tier2_shadow_park
    StrataEngine._tier2_on_slot_overwrite = _tier2_on_slot_overwrite
    StrataEngine._tier2_shadow_delete = _tier2_shadow_delete
    StrataEngine._tier2_shadow_reconcile_evictions = _tier2_shadow_reconcile_evictions
    StrataEngine._tier2_shadow_lookup_lcp = _tier2_shadow_lookup_lcp
    StrataEngine._pre_admit_nvme = _pre_admit_nvme
    StrataEngine._nvme_ipc_opts = _nvme_ipc_opts
    StrataEngine._release_base_singleflight = _release_base_singleflight
    StrataEngine.conv_drop = lambda self, key_or_id, timeout=10.0: conv_drop(self, key_or_id, timeout=timeout)
    StrataEngine.slot_drop = lambda self, slot, timeout=10.0: slot_drop(self, slot, timeout=timeout)
    StrataEngine._pump = _agx_pump
    StrataEngine.close = _agx_close

    orig_service_init = Service.__init__

    def _agx_nvme_service_init(self, *args, **kwargs):
        orig_service_init(self, *args, **kwargs)
        from serve.nvme_reaper import NvmeReaper
        from serve.session_router import ResponseLineageStore
        existing_leases = getattr(self.engine, "session_leases", None)
        self.nvme_reaper = NvmeReaper(active_keys_fn=None)
        if existing_leases is not None:
            self.session_leases = existing_leases
            self.session_leases.tbw_budget = self.nvme_reaper.tbw_budget
        else:
            self.session_leases = SessionLeaseRegistry(
                default_ttl=180.0,
                cache_dir=self.nvme_reaper.root_dir,
                tbw_budget=self.nvme_reaper.tbw_budget,
            )
        self.nvme_reaper._active_keys_fn = self.session_leases.active_nvme_keys
        self.lineage_store = ResponseLineageStore(root_dir=self.nvme_reaper.root_dir)
        from serve.session_router import BasePrefixSingleflight
        self.base_singleflight = BasePrefixSingleflight()
        if self.engine is not None:
            try:
                self.engine.nvme_reaper = self.nvme_reaper
                self.engine.lineage_store = self.lineage_store
                self.engine.base_singleflight = self.base_singleflight
            except Exception:
                pass
        if _nvme_env_flag("STRATA_NVME_REAPER", "0"):
            self.nvme_reaper.start()

    Service.__init__ = _agx_nvme_service_init

    def build_health_cache_digest(svc: Any) -> dict[str, Any]:
        """Build compact `/health` cache digest payload (`256 B` Bloom + per-tier Blooms + `evicted_keys`)."""
        l1_keys: list[str] = []
        l2_keys: list[str] = []
        l3_keys: list[str] = []
        evicted: list[str] = []
        epoch = 0
        compat_key = ""

        leases = getattr(svc, "session_leases", None)
        if leases is not None and hasattr(leases, "tier_keys_snapshot"):
            try:
                l1_keys, l2_keys, l3_keys, lease_ev, lease_ep = leases.tier_keys_snapshot()
                evicted.extend(lease_ev)
                epoch += int(lease_ep)
                compat_key = str(getattr(leases, "compat_key", "") or "")
            except Exception:
                pass

        # Include warm Tier-2 RAM shadow keys from engine if present (under shadow lock).
        eng = getattr(svc, "engine", None)
        cpp_bloom = bytes(BLOOM256_BYTES)
        if eng is not None:
            eng_dict = getattr(eng, "__dict__", {})
            t2_map = eng_dict.get("_tier2_ram_shadow")
            if isinstance(t2_map, dict):
                t2_lock = eng_dict.get("_tier2_shadow_lock")
                if t2_lock is not None:
                    with t2_lock:
                        l2_keys.extend(str(k) for k in t2_map.keys() if k)
                else:
                    l2_keys.extend(str(k) for k in list(t2_map.keys()) if k)
            # Refresh C++ `conv_nvme_cache_status_agx()` at most every min_interval (bounded timeout so /health never stalls).
            st = None
            try:
                if hasattr(eng, "nvme_cache_status") and (
                    _nvme_env_flag("STRATA_NVME_PERSIST", "0")
                    or (hasattr(eng, "_engine_nvme_flag") and eng._engine_nvme_flag("STRATA_NVME_PERSIST", "0"))
                    or health_cache_digest_enabled()
                ):
                    st = eng.nvme_cache_status(force=False, min_interval=1.0, timeout=0.5)
            except Exception:
                st = None
            if not isinstance(st, dict):
                cached = getattr(eng, "__dict__", {}).get("_last_nvme_status")
                if isinstance(cached, dict):
                    st = cached
            if isinstance(st, dict):
                raw_hex = st.get("cache_digest")
                if isinstance(raw_hex, str):
                    dec = bloom256_from_hex(raw_hex)
                    if dec is not None:
                        cpp_bloom = dec
                cpp_ev = st.get("evicted_keys")
                if isinstance(cpp_ev, (list, tuple)):
                    for ek in cpp_ev:
                        if ek and ek not in evicted:
                            evicted.append(str(ek))
                if isinstance(st.get("cache_epoch"), int):
                    epoch += int(st["cache_epoch"])
                if not compat_key and isinstance(st.get("compat_key"), str) and st["compat_key"] != "none":
                    compat_key = st["compat_key"]

        l1_b = bloom256_build(l1_keys)
        l2_b = bloom256_build(l2_keys)
        l3_b = bloom256_or(bloom256_build(l3_keys), cpp_bloom)
        combined_b = bloom256_or(bloom256_or(l1_b, l2_b), l3_b)
        out: dict[str, Any] = {
            "cache_digest": bloom256_to_hex(combined_b),
            "cache_tier_digests": {
                "l1": bloom256_to_hex(l1_b),
                "l2": bloom256_to_hex(l2_b),
                "l3": bloom256_to_hex(l3_b),
            },
            "evicted_keys": evicted[-64:],
            "cache_epoch": int(epoch),
        }
        if compat_key:
            out["compat_key"] = compat_key
        return out

    server_ns["build_health_cache_digest"] = build_health_cache_digest

    orig_make_handler = server_ns.get("make_handler")
    v1_aliases = server_ns.get("V1_V1_ALIASES") or {}
    key_matches_fn = server_ns.get("key_matches")
    if callable(orig_make_handler):
        def _agx_health_make_handler(svc):
            BaseHandler = orig_make_handler(svc)

            def _telemetry_key_ok(handler) -> bool:
                api_k = getattr(svc, "api_key", None)
                tel_k = getattr(svc, "telemetry_key", None)
                if not api_k and not tel_k:
                    return True
                hdrs = getattr(handler, "headers", None)
                if hdrs is None:
                    return False
                auth = hdrs.get("Authorization", "") or ""
                given = auth[7:].strip() if auth.lower().startswith("bearer ") else (hdrs.get("x-api-key", "") or "").strip()
                if not given:
                    return False
                if callable(key_matches_fn):
                    return bool((api_k and key_matches_fn(given, api_k)) or (tel_k and key_matches_fn(given, tel_k)))
                given_bytes = given.encode("utf-8", errors="surrogatepass")
                for cfg_k in (api_k, tel_k):
                    if isinstance(cfg_k, str) and cfg_k and hmac.compare_digest(
                        given_bytes, cfg_k.encode("utf-8", errors="surrogatepass")
                    ):
                        return True
                return False

            class AgxHealthCacheDigestHandler(BaseHandler):
                def do_GET(self):
                    path = self.path.split("?")[0].rstrip("/")
                    path = v1_aliases.get(path, path)
                    if path in ("/health", "/api/health") and health_cache_digest_enabled():
                        thermal_fn = getattr(svc, "is_thermal_draining", None)
                        thermal_drain = bool(thermal_fn()) if callable(thermal_fn) else False
                        slock = getattr(svc, "status_lock", None)
                        if slock is not None:
                            with slock:
                                manual_draining = bool(getattr(svc, "draining", False))
                                inflight = int(getattr(svc, "admission_reserved", 0) or 0)
                        else:
                            manual_draining = bool(getattr(svc, "draining", False))
                            inflight = int(getattr(svc, "admission_reserved", 0) or 0)
                        payload = {
                            "status": "ok",
                            "max_context": svc.reported_ctx(),
                            "model": svc.model,
                            "family": svc.family,
                            "images": svc.has_vision(),
                            "api_key": bool(svc.api_key),
                            "image_generation": svc.images is not None,
                            "loaded": svc.loaded(),
                            "service": "strata",
                            "draining": bool(manual_draining or thermal_drain),
                            "thermal_drain": bool(thermal_drain),
                            "inflight": inflight,
                        }
                        eng_obj = getattr(svc, "engine", None)
                        pc_stats_fn = getattr(eng_obj, "get_packed_conveyor_stats", None) if eng_obj is not None else None
                        if callable(pc_stats_fn):
                            pc_snap = pc_stats_fn()
                            if pc_snap is not None:
                                payload["packed_conveyor"] = pc_snap
                        if _telemetry_key_ok(self):
                            payload.update(build_health_cache_digest(svc))
                        self._json(200, payload)
                        return
                    return super().do_GET()

            AgxHealthCacheDigestHandler.__name__ = BaseHandler.__name__
            return AgxHealthCacheDigestHandler

        server_ns["make_handler"] = _agx_health_make_handler
