# -*- coding: utf-8 -*-
"""
NVMe v2 Persistent Context Cache Reaper & Catalog Manager (Lever 2).

Manages <v2_root>/{sessions/<2hex>/<64hex>.strsess, bases/b_<64hex>.strsess, tmp/*.tmp}:
- Startup os.scandir catalog (< 200 ms) + dead-PID tmp/*.tmp orphan sweep.
- Background reaper (STRATA_NVME_REAPER=1):
  1. Split TTLs on st_mtime: bases/ 7-day TTL (STRATA_NVME_BASE_TTL_SEC=604800) vs
     sessions/ 1-day TTL (STRATA_NVME_SESSION_TTL_SEC=86400; STRATA_NVME_TTL_SEC fallback).
  2. Watermark LRU (STRATA_NVME_HIGH_GIB=700 -> STRATA_NVME_LOW_GIB=600) evicting
     sessions/ before bases/, oldest st_mtime first.
  3. statvfs emergency free-space floor (STRATA_NVME_MIN_FREE_GIB=350).
- Safe POSIX flock + inode verification protocol preventing unlink/renameat races.
- Throttled (<= 1/60s) mtime touch on RAM/VRAM/NVMe hits for ext4 noatime LRU accuracy.
"""

from __future__ import annotations

import array
import ctypes
import errno
try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None
import hashlib
import json
import logging
import os
import re
import sqlite3
import stat
import struct
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

logger = logging.getLogger("strata.nvme_reaper")

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX16_RE = re.compile(r"^[0-9a-fA-F]{16}$")
_HEX2_RE = re.compile(r"^[0-9a-fA-F]{2}$")
_GIB = 1024 ** 3
_COMPAT_KEY_DOMAIN = b"strata-compat-v1\x00"
_TBW_STATE_FILENAME = "tbw_governor_state.json"  # C++ writer (Python reads read-only)
_TBW_PY_STATE_FILENAME = "tbw_governor_py.json"  # Python writer (atomic replace, no C++ clobber)
_TBW_WINDOW_SEC = 86400.0
_TBW_BUCKET_SEC = 3600.0
_GB_DEC = 1_000_000_000

_SH_P1 = 0x9E3779B185EBCA87
_SH_P2 = 0xC2B2AE3D27D4EB4F
_SH_P3 = 0x165667B19E3779F9
_SH_P4 = 0x85EBCA77C2B2AE63
_SH_P5 = 0x27D4EB2F165667C5
_U64 = 0xFFFFFFFFFFFFFFFF

STRSESS_V2_MAGIC = b"STRSESS\x02"
STRSESS_V2_VERSION = 2
STRSESS_V2_HEADER_BYTES = 12288
STRSESS_V2_FOOTER_BYTES = 4096
STRSESS_V2_ALIGN_BYTES = 4096


def _rotl64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & _U64


def _round1(acc: int, w: int) -> int:
    return (_rotl64((acc + w * _SH_P2) & _U64, 31) * _SH_P1) & _U64


_UNPACK_4Q = struct.Struct("<4Q").iter_unpack
_UNPACK_1Q = struct.Struct("<Q").unpack_from
_PACK_64I = struct.Struct("<64i").pack


_NVME_STREAMER_SO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libnvme_streamer.so")
_C_HASH64_UNLOADED = object()
_C_HASH64_PTR_FN = _C_HASH64_UNLOADED
_C_HASH64_BYTES_FN = _C_HASH64_UNLOADED


def _load_c_session_hash64():
    global _C_HASH64_PTR_FN, _C_HASH64_BYTES_FN
    if _C_HASH64_PTR_FN is not _C_HASH64_UNLOADED:
        return _C_HASH64_PTR_FN, _C_HASH64_BYTES_FN
    _C_HASH64_PTR_FN = None
    _C_HASH64_BYTES_FN = None
    if os.name == "nt":
        return None, None
    so_path = _NVME_STREAMER_SO
    if not os.path.exists(so_path):
        return None, None
    try:
        lib = ctypes.CDLL(so_path)
        sym = getattr(lib, "strata_session_hash64", None)
        if sym is None:
            return None, None
        # Two typed function pointers referencing the exact same C symbol:
        # ptr_fn accepts c_void_p (zero-copy writable memoryview / bytearray / array("i")),
        # bytes_fn accepts c_char_p (zero-copy immutable bytes, including embedded NULs since C uses size_t n).
        ptr_fn = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64)(
            ctypes.cast(sym, ctypes.c_void_p).value
        )
        bytes_fn = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64)(
            ctypes.cast(sym, ctypes.c_void_p).value
        )
        # Keep library handle alive for process lifetime.
        ptr_fn._lib_ref = lib
        bytes_fn._lib_ref = lib
        _C_HASH64_PTR_FN = ptr_fn
        _C_HASH64_BYTES_FN = bytes_fn
    except (OSError, AttributeError, ValueError):
        _C_HASH64_PTR_FN = None
        _C_HASH64_BYTES_FN = None
    return _C_HASH64_PTR_FN, _C_HASH64_BYTES_FN


def _session_hash64_c(data: bytes | bytearray | memoryview, seed: int = 0) -> int | None:
    ptr_fn, bytes_fn = _load_c_session_hash64()
    if ptr_fn is None:
        return None
    u_seed = seed & _U64
    if isinstance(data, bytes):
        n = len(data)
        return int(ptr_fn(None, 0, u_seed)) if n == 0 else int(bytes_fn(data, n, u_seed))
    mv = memoryview(data)
    if mv.format != "B":
        mv = mv.cast("B")
    n = len(mv)
    if n == 0:
        return int(ptr_fn(None, 0, u_seed))
    if not mv.readonly and mv.c_contiguous:
        cbuf = (ctypes.c_char * n).from_buffer(mv)
        return int(ptr_fn(ctypes.addressof(cbuf), n, u_seed))
    raw = mv.tobytes()
    return int(bytes_fn(raw, n, u_seed))


def _session_hash64_py(data: bytes | bytearray | memoryview, seed: int = 0) -> int:
    """Pure-Python bit-exact port of C++ strata::core::session_hash64 (SessionHasher)."""
    mv = memoryview(data)
    if mv.format != "B":
        mv = mv.cast("B")
    n = len(mv)
    p1 = _SH_P1
    p2 = _SH_P2
    p3 = _SH_P3
    p4 = _SH_P4
    p5 = _SH_P5
    u64 = _U64
    l0 = (seed + p1 + p2) & u64
    l1 = (seed + p2) & u64
    l2 = seed & u64
    l3 = (seed - p1) & u64
    blk_end = n & ~31
    if blk_end:
        for w0, w1, w2, w3 in _UNPACK_4Q(mv[:blk_end]):
            x0 = (l0 + w0 * p2) & u64
            l0 = (((x0 << 31) | (x0 >> 33)) & u64) * p1 & u64
            x1 = (l1 + w1 * p2) & u64
            l1 = (((x1 << 31) | (x1 >> 33)) & u64) * p1 & u64
            x2 = (l2 + w2 * p2) & u64
            l2 = (((x2 << 31) | (x2 >> 33)) & u64) * p1 & u64
            x3 = (l3 + w3 * p2) & u64
            l3 = (((x3 << 31) | (x3 >> 33)) & u64) * p1 & u64
    h = (_rotl64(l0, 1) + _rotl64(l1, 7) + _rotl64(l2, 12) + _rotl64(l3, 18)) & u64
    for lane in (l0, l1, l2, l3):
        h ^= _round1(0, lane)
        h = (h * p1 + p4) & u64
    h = (h + n) & u64
    off = blk_end
    while off + 8 <= n:
        (w,) = _UNPACK_1Q(mv, off)
        h ^= _round1(0, w)
        h = (_rotl64(h, 27) * p1 + p4) & u64
        off += 8
    while off < n:
        h ^= (mv[off] * p5) & u64
        h = (_rotl64(h, 11) * p1) & u64
        off += 1
    h ^= h >> 33
    h = (h * p2) & u64
    h ^= h >> 29
    h = (h * p3) & u64
    h ^= h >> 32
    return h


def session_hash64(data: bytes | bytearray | memoryview, seed: int = 0) -> int:
    """Bit-exact C++ strata::core::session_hash64; uses C fast-path when STRATA_BIN_TOKEN_IPC=1."""
    if os.environ.get("STRATA_BIN_TOKEN_IPC", "0").strip() == "1":
        res = _session_hash64_c(data, seed)
        if res is not None:
            return res
    return _session_hash64_py(data, seed)


_EMPTY_HASH64 = _session_hash64_py(b"", 0)


def tokens_prefix64_hash64(tokens: Sequence[int]) -> int:
    """Compute C++ prefix64_hash64 over up to the first 64 int32 token IDs (< 0.05 ms)."""
    n = min(64, len(tokens))
    if n <= 0:
        return _EMPTY_HASH64
    head = tokens[:n]
    if n == 64:
        return session_hash64(_PACK_64I(*head), 0)
    return session_hash64(struct.pack(f"<{n}i", *head), 0)


def tokens_hash64(tokens: Sequence[int] | bytes | bytearray | memoryview) -> int:
    """Compute C++ token_hash64 over int32 token IDs (or pre-packed little-endian int32 byte buffer)."""
    if isinstance(tokens, (bytes, bytearray, memoryview)):
        mv = memoryview(tokens)
        if mv.format != "B":
            mv = mv.cast("B")
        return _EMPTY_HASH64 if len(mv) == 0 else session_hash64(mv, 0)
    n = len(tokens)
    if n <= 0:
        return _EMPTY_HASH64
    if sys.byteorder == "little":
        if isinstance(tokens, array.array) and tokens.typecode in ("i", "I"):
            return session_hash64(memoryview(tokens).cast("B"), 0)
        return session_hash64(memoryview(array.array("i", tokens)).cast("B"), 0)
    return session_hash64(struct.pack(f"<{n}i", *tokens), 0)


@dataclass(slots=True)
class StrsessV2HeaderInfo:
    seq_len: int
    total_file_bytes: int
    token_hash64: int
    prefix64_hash64: int
    model_fp: int = 0
    config_fp: int = 0


def probe_strsess_v2_header(path: str, *, verify_checksum: bool = True) -> StrsessV2HeaderInfo | None:
    """Read and validate the 12 KiB STRSESS v2 header without touching KV payload."""
    try:
        st = os.stat(path, follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        return None
    size = int(st.st_size)
    if size < STRSESS_V2_HEADER_BYTES + STRSESS_V2_FOOTER_BYTES or (size % STRSESS_V2_ALIGN_BYTES) != 0:
        return None
    try:
        with open(path, "rb") as f:
            hdr = bytearray(f.read(STRSESS_V2_HEADER_BYTES))
    except OSError:
        return None
    if len(hdr) != STRSESS_V2_HEADER_BYTES or hdr[:8] != STRSESS_V2_MAGIC:
        return None
    version, hsize = struct.unpack_from("<II", hdr, 8)
    if version != STRSESS_V2_VERSION or hsize != STRSESS_V2_HEADER_BYTES:
        return None
    (model_fp,) = struct.unpack_from("<Q", hdr, 24)
    (config_fp,) = struct.unpack_from("<Q", hdr, 32)
    (seq_len,) = struct.unpack_from("<Q", hdr, 40)
    (total_file_bytes,) = struct.unpack_from("<Q", hdr, 64)
    (token_h64,) = struct.unpack_from("<Q", hdr, 184)
    (prefix64_h64,) = struct.unpack_from("<Q", hdr, 224)
    (hdr_hash,) = struct.unpack_from("<Q", hdr, 248)
    if total_file_bytes != size:
        return None
    if verify_checksum:
        hdr[248:256] = b"\x00" * 8
        if session_hash64(hdr, 0) != hdr_hash:
            return None
    return StrsessV2HeaderInfo(
        seq_len=int(seq_len),
        total_file_bytes=int(total_file_bytes),
        token_hash64=int(token_h64),
        prefix64_hash64=int(prefix64_h64),
        model_fp=int(model_fp),
        config_fp=int(config_fp),
    )


def env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip() == "1"


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def resolve_nvme_v2_dir() -> str:
    """Resolve persistent NVMe v2 root matching C++ NvmePersistStore."""
    explicit = os.environ.get("STRATA_NVME_PERSIST_DIR", "").strip()
    if explicit:
        return explicit
    base = os.environ.get("STRATA_CONVERSATION_CACHE_DIR", "").strip()
    if base:
        return os.path.join(base, "v2")
    return os.path.join(os.path.expanduser("~"), ".cache", "strata", "conversation_cache", "v2")


def normalize_nvme_key(raw: str) -> str:
    """Normalize a session or base key identically to C++ NvmePersistStore::normalize_key."""
    if not raw:
        return ""
    if "/" in raw or "\\" in raw or ".." in raw:
        return ""
    s = raw
    if s.startswith("b_") and len(s) == 66:
        s = s[2:]
    elif s.startswith("base_") and len(s) == 69:
        s = s[5:]
    if _HEX64_RE.match(s):
        return s.lower()
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def normalize_compat_key(raw: str | None) -> str:
    """Return lowercase 16-hex compatibility namespace key, or empty string if invalid."""
    if not raw:
        return ""
    s = str(raw).strip()
    if "/" in s or "\\" in s or ".." in s:
        return ""
    return s.lower() if _HEX16_RE.match(s) else ""


_ROPE_TYPE_MAP = {"none": 0, "linear": 1, "yarn": 2}
_ROPE_FLOAT_FIELDS = (
    "freq_base",
    "factor",
    "freq_scale",
    "orig_ctx",
    "ext_factor",
    "attn_factor",
    "beta_fast",
    "beta_slow",
)


def _normalize_rope_tuple(rope: dict | Sequence[object] | None) -> tuple[int, float, float, float, float, float, float, float, float]:
    if rope is None:
        return (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if isinstance(rope, dict):
        raw_t = rope.get("type", 0)
        if isinstance(raw_t, str):
            ts = raw_t.strip().lower()
            if ts in _ROPE_TYPE_MAP:
                r_type = _ROPE_TYPE_MAP[ts]
            else:
                r_type = int(ts, 0) if ts else 0
        else:
            r_type = int(raw_t)
        vals = []
        for field in _ROPE_FLOAT_FIELDS:
            if field in rope:
                vals.append(float(rope[field]))
            elif field == "factor" and "scale" in rope:
                vals.append(float(rope["scale"]))
            else:
                vals.append(0.0)
        return (r_type, vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7])
    seq = tuple(rope)
    if len(seq) != 9:
        raise ValueError(f"rope sequence must have 9 items (type + 8 f64 fields), got {len(seq)}")
    return (
        int(seq[0]),
        float(seq[1]),
        float(seq[2]),
        float(seq[3]),
        float(seq[4]),
        float(seq[5]),
        float(seq[6]),
        float(seq[7]),
        float(seq[8]),
    )


def compute_compat_config_fingerprint(
    *,
    snapshot_format_version: int = 3,
    engine_version: str = "",
    backend: str = "cuda",
    kv: str = "",
    max_context: int = 0,
    kv_resident: int = 0,
    mtp_window: int = 0,
    kv_rot: int | bool = 0,
    qsa_idx_fp16: bool = False,
    gdn_state_dtype: int = 0,
    head_dim: int = 0,
    n_layers: int = 0,
    rope: dict | Sequence[object] | None = None,
    cvec: int | str = 0,
    layer_split: Sequence[int] = (),
    switches: dict[str, object] | Sequence[tuple[str, object]] = (),
    lora_stack: Sequence[tuple[str, int]] = (),
) -> int:
    """Compute Class-A-only 64-bit compatibility config fingerprint matching C++ COMPAT01.

    Strictly excludes Class B runtime knobs (TTLs, budgets, batch sizes, sampling,
    power limits, logging) and includes engine_version only when snapshot_format_version == 0.
    """
    h = hashlib.sha256()
    h.update(b"COMPAT01")

    def _u64(v: int) -> None:
        h.update(struct.pack("<Q", int(v) & _U64))

    def _f64(v: float) -> None:
        h.update(struct.pack("<d", float(v)))

    def _str(s: str) -> None:
        b = str(s).encode("utf-8")
        _u64(len(b))
        if b:
            h.update(b)

    ver = int(snapshot_format_version)
    _u64(ver)
    if ver == 0:
        _str(engine_version)
    _str(backend)
    _str(kv)
    _u64(max_context)
    _u64(kv_resident)
    _u64(mtp_window)
    _u64(1 if kv_rot else 0)
    _u64(1 if qsa_idx_fp16 else 0)
    _u64(gdn_state_dtype)
    _u64(head_dim)
    _u64(n_layers)

    rope_t = _normalize_rope_tuple(rope)
    _u64(rope_t[0])
    for rv in rope_t[1:]:
        _f64(rv)

    if isinstance(cvec, str):
        cs = cvec.strip()
        cvec_u64 = int(cs, 0) if cs else 0
    else:
        cvec_u64 = int(cvec)
    _u64(cvec_u64)

    _u64(len(layer_split))
    for ls in layer_split:
        _u64(int(ls))

    raw_sw = switches.items() if isinstance(switches, dict) else switches
    sw_items = sorted((str(k), int(v)) for k, v in raw_sw)
    _u64(len(sw_items))
    for sk, sv in sw_items:
        _str(sk)
        _u64(sv)

    # Canonicalize multi-LoRA stack lexicographically by (sha256_hex, scale_f32_bits).
    lora_items = sorted((str(sha).lower(), int(bits) & 0xFFFFFFFF) for sha, bits in lora_stack)
    _u64(len(lora_items))
    for lsha, lbits in lora_items:
        _str(lsha)
        _u64(lbits)
    return struct.unpack_from("<Q", h.digest(), 0)[0]


def compute_cache_compat_key_hex16(model_fp: int, compat_config_fp: int) -> str:
    """Compute lowercase 16-hex compatibility namespace key matching C++."""
    payload = _COMPAT_KEY_DOMAIN + struct.pack("<QQ", int(model_fp) & _U64, int(compat_config_fp) & _U64)
    return hashlib.sha256(payload).hexdigest()[:16]


def namespace_root(root: str, compat_key: str = "") -> str:
    ck = normalize_compat_key(compat_key)
    return os.path.join(root, ck) if ck else root


def session_path(root: str, raw_key: str, compat_key: str = "") -> str:
    k = normalize_nvme_key(raw_key)
    if not k:
        return ""
    return os.path.join(namespace_root(root, compat_key), "sessions", k[:2], f"{k}.strsess")


def base_path(root: str, raw_key: str, compat_key: str = "") -> str:
    k = normalize_nvme_key(raw_key)
    if not k:
        return ""
    return os.path.join(namespace_root(root, compat_key), "bases", f"b_{k}.strsess")


def session_shard_lock(root: str, raw_key: str, compat_key: str = "") -> str:
    k = normalize_nvme_key(raw_key)
    if not k:
        return ""
    return os.path.join(namespace_root(root, compat_key), "sessions", k[:2], ".shard.lock")


def base_shard_lock(root: str, compat_key: str = "") -> str:
    return os.path.join(namespace_root(root, compat_key), "bases", ".shard.lock")


def is_pid_alive(pid: int) -> bool:
    """Return True if a process with PID `pid` exists on this host."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        return exc.errno != errno.ESRCH


@dataclass(slots=True)
class NvmeCatalogEntry:
    key: str
    kind: str  # "session" or "base"
    path: str
    shard_dir: str
    shard_lock_path: str
    name: str
    size: int
    mtime: float
    ino: int
    extra_files: tuple[tuple[str, str, int, int], ...] = ()  # linked delta V2 sidecars: ((name, path, size, ino), ...)
    compat_key: str = ""  # empty for legacy flat layout; 16-hex for namespaced dir


class DailyTbwBudget:
    """Atomic rolling-24h NVMe TBW token bucket persisted at <base_root>/tbw_governor_py.json.

    Reads C++ TbwGovernor's <base_root>/tbw_governor_state.json read-only (list-of-objects
    schema) and sums both ledgers so Python never clobbers C++ state or under-counts writes.
    Background writes ('idle_shadow', 'base') pause cleanly once rolling 24h bytes plus
    in-flight reservations would exceed the daily budget. Urgent writes ('eviction',
    'shutdown') always bypass the pause gate and still debit actual written bytes.
    """

    def __init__(
        self,
        base_root: str,
        *,
        daily_budget_gib: int | None = None,
        state_path: str | None = None,
        cpp_state_path: str | None = None,
    ) -> None:
        self.base_root = base_root
        self.state_path = state_path or os.path.join(base_root, _TBW_PY_STATE_FILENAME)
        if cpp_state_path is not None:
            self.cpp_state_path = cpp_state_path
        elif os.path.basename(self.state_path) != _TBW_STATE_FILENAME:
            self.cpp_state_path = os.path.join(os.path.dirname(self.state_path) or base_root, _TBW_STATE_FILENAME)
        else:
            self.cpp_state_path = ""
        if daily_budget_gib is None:
            raw_hard_gb = os.environ.get("STRATA_NVME_TBW_HARD_GB", "").strip()
            raw_gib = os.environ.get("STRATA_NVME_DAILY_BUDGET_GIB", "").strip()
            raw_soft_gb = os.environ.get("STRATA_NVME_TBW_SOFT_GB", "").strip() or os.environ.get("STRATA_TBW_SOFT_GB_DAY", "").strip()
            if raw_hard_gb.isdigit() and int(raw_hard_gb) > 0:
                self.daily_budget_bytes = int(raw_hard_gb) * _GB_DEC
            elif raw_hard_gb == "0":
                self.daily_budget_bytes = 0
            elif raw_gib.isdigit() and int(raw_gib) > 0:
                self.daily_budget_bytes = int(raw_gib) * _GIB
            elif raw_gib == "0":
                self.daily_budget_bytes = 0
            elif raw_soft_gb.isdigit() and int(raw_soft_gb) > 0:
                self.daily_budget_bytes = max(200 * _GB_DEC, int(raw_soft_gb) * _GB_DEC)
            else:
                self.daily_budget_bytes = 0
        else:
            self.daily_budget_bytes = max(0, int(daily_budget_gib)) * _GIB
        self._lock = threading.Lock()
        self._persist_lock = threading.Lock()
        self._buckets: dict[int, int] = {}
        self._cpp_buckets: dict[int, int] = {}
        self._cpp_stat_sig: tuple[int, int, int] | None = None
        self._reserved_bytes: int = 0
        self._paused_count: int = 0
        self._base_written_bytes: int = 0
        self.load_state()

    @staticmethod
    def _prune_map(buckets: dict[int, int], now_s: float) -> None:
        cur_bucket = int(now_s // _TBW_BUCKET_SEC)
        min_bucket = cur_bucket - int(_TBW_WINDOW_SEC // _TBW_BUCKET_SEC) + 1
        stale = [b for b in buckets if b < min_bucket]
        for b in stale:
            buckets.pop(b, None)

    def _prune_locked(self, now_s: float) -> None:
        self._prune_map(self._buckets, now_s)
        self._prune_map(self._cpp_buckets, now_s)

    @staticmethod
    def _parse_cpp_buckets(data: object) -> dict[int, int]:
        loaded: dict[int, int] = {}
        if not isinstance(data, dict):
            return loaded
        raw_buckets = data.get("buckets")
        if isinstance(raw_buckets, list):
            for item in raw_buckets:
                if not isinstance(item, dict):
                    continue
                try:
                    uh = int(item.get("unix_hour", -1))
                    by = int(item.get("bytes", 0) or 0)
                    if uh >= 0 and by > 0:
                        loaded[uh] = loaded.get(uh, 0) + by
                except (TypeError, ValueError):
                    continue
        return loaded

    def _refresh_cpp_state(self, *, force: bool = False) -> None:
        if not self.cpp_state_path:
            return
        try:
            st = os.stat(self.cpp_state_path)
            sig = (int(st.st_mtime_ns), int(st.st_size), int(st.st_ino))
        except OSError:
            with self._lock:
                self._cpp_stat_sig = None
                self._cpp_buckets = {}
            return
        with self._lock:
            if not force and self._cpp_stat_sig == sig:
                return
        try:
            with open(self.cpp_state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            parsed = self._parse_cpp_buckets(data)
        except Exception:
            with self._lock:
                self._cpp_stat_sig = sig
                self._cpp_buckets = {}
            return
        with self._lock:
            self._cpp_stat_sig = sig
            self._cpp_buckets = parsed

    def load_state(self) -> None:
        if self.state_path and os.path.isfile(self.state_path):
            try:
                with open(self.state_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    raw_buckets = data.get("buckets")
                    loaded: dict[int, int] = {}
                    if isinstance(raw_buckets, dict):
                        for bk, bv in raw_buckets.items():
                            try:
                                bki = int(bk)
                                bvi = int(bv)
                                if bvi > 0:
                                    loaded[bki] = bvi
                            except (TypeError, ValueError):
                                continue
                    elif isinstance(raw_buckets, list):
                        loaded = self._parse_cpp_buckets(data)
                    with self._lock:
                        self._buckets = loaded
                        self._paused_count = max(0, int(data.get("paused_count", 0) or 0))
                        self._base_written_bytes = max(0, int(data.get("base_written_bytes", 0) or 0))
            except Exception:
                # Corrupt or unreadable ledger never blocks startup or writes.
                pass
        self._refresh_cpp_state(force=True)

    def save_state(self) -> bool:
        if not self.state_path:
            return False
        tmp_path = ""
        with self._persist_lock:
            with self._lock:
                payload = {
                    "version": 1,
                    "daily_budget_bytes": self.daily_budget_bytes,
                    "buckets": {str(k): v for k, v in sorted(self._buckets.items())},
                    "paused_count": self._paused_count,
                    "base_written_bytes": self._base_written_bytes,
                }
            try:
                parent = os.path.dirname(self.state_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                tmp_path = f"{self.state_path}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, sort_keys=True)
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except OSError:
                        pass
                os.replace(tmp_path, self.state_path)
                tmp_path = ""
                return True
            except OSError:
                if tmp_path:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                return False

    def rolling_used_bytes(self, now_s: float | None = None) -> int:
        cur = time.time() if now_s is None else float(now_s)
        self._refresh_cpp_state()
        with self._lock:
            self._prune_locked(cur)
            return sum(self._buckets.values()) + sum(self._cpp_buckets.values())

    def try_reserve(self, reason: str, est_bytes: int, now_s: float | None = None) -> bool:
        cur = time.time() if now_s is None else float(now_s)
        est = max(0, int(est_bytes))
        r = str(reason or "").strip().lower()
        bypass = r in ("eviction", "shutdown")
        self._refresh_cpp_state()
        with self._lock:
            self._prune_locked(cur)
            if not bypass and self.daily_budget_bytes > 0:
                used = sum(self._buckets.values()) + sum(self._cpp_buckets.values())
                if used + self._reserved_bytes + est > self.daily_budget_bytes:
                    self._paused_count += 1
                    return False
            self._reserved_bytes += est
            return True

    def commit_reservation(
        self,
        reserved_est: int,
        actual_written: int,
        now_s: float | None = None,
        *,
        is_base: bool = False,
        persist: bool = True,
    ) -> None:
        cur = time.time() if now_s is None else float(now_s)
        rel = max(0, int(reserved_est))
        act = max(0, int(actual_written))
        with self._lock:
            self._prune_locked(cur)
            self._reserved_bytes = max(0, self._reserved_bytes - rel)
            if act > 0:
                b = int(cur // _TBW_BUCKET_SEC)
                self._buckets[b] = self._buckets.get(b, 0) + act
                if is_base:
                    self._base_written_bytes += act
        if persist and act > 0:
            self.save_state()

    def status(self, now_s: float | None = None) -> dict:
        cur = time.time() if now_s is None else float(now_s)
        self._refresh_cpp_state()
        with self._lock:
            self._prune_locked(cur)
            py_used = sum(self._buckets.values())
            cpp_used = sum(self._cpp_buckets.values())
            used = py_used + cpp_used
            reserved = self._reserved_bytes
            budget = self.daily_budget_bytes
            paused = self._paused_count
        return {
            "used_bytes": used,
            "py_used_bytes": py_used,
            "cpp_used_bytes": cpp_used,
            "reserved_bytes": reserved,
            "budget_bytes": budget,
            "paused_count": paused,
            "utilization": (float(used) / float(budget)) if budget > 0 else 0.0,
        }


def idle_shadow_sync_enabled() -> bool:
    return env_flag("STRATA_IDLE_SHADOW_SYNC", "0")


def shadow_idle_threshold_sec() -> float:
    return float(max(0, env_int("STRATA_NVME_SHADOW_IDLE_SEC", 1500)))


def shadow_min_delta_tokens() -> int:
    return max(1, env_int("STRATA_NVME_SHADOW_MIN_DELTA_TOKENS", 16384))


def validate_or_quarantine_session_file(
    path: str,
    *,
    root_dir: str = "",
    compat_key: str = "",
    expected_model_fp: int | None = None,
    expected_config_fp: int | None = None,
    now: float | None = None,
) -> tuple[str, StrsessV2HeaderInfo | None]:
    """Validate a STRSESS v2 checkpoint file without ever crashing.

    Returns:
      ("ok", info)       - valid and compatible
      ("miss", None)     - file does not exist
      ("mismatch", info) - valid CRC/magic, but model_fp/config_fp differs (left untouched!)
      ("corrupt", None)  - bad magic/version/size/header checksum (quarantined to <ns>/tmp/ or unlinked)
    """
    if not path or not os.path.exists(path):
        return "miss", None
    info = probe_strsess_v2_header(path, verify_checksum=True)
    if info is None:
        cur = int(time.time() if now is None else now)
        ns = namespace_root(root_dir, compat_key) if root_dir else os.path.dirname(os.path.dirname(os.path.dirname(path)))
        tmp_dir = os.path.join(ns, "tmp") if ns else ""
        quarantined = False
        if tmp_dir:
            try:
                os.makedirs(tmp_dir, exist_ok=True)
                q_path = os.path.join(tmp_dir, f"corrupt_{os.path.basename(path)}_{cur}")
                os.replace(path, q_path)
                quarantined = True
            except OSError:
                quarantined = False
        if not quarantined:
            try:
                os.unlink(path)
            except OSError:
                pass
        logger.warning("Quarantined corrupt NVMe session checkpoint: %s", path)
        return "corrupt", None
    if expected_model_fp is not None and info.model_fp != int(expected_model_fp):
        logger.info("NVMe session model_fp mismatch (leaving untouched, returning MISS): %s", path)
        return "mismatch", info
    if expected_config_fp is not None and info.config_fp != int(expected_config_fp):
        logger.info("NVMe session config_fp mismatch (leaving untouched, returning MISS): %s", path)
        return "mismatch", info
    return "ok", info



def prune_lineage_sqlite(
    db_path: str,
    *,
    ttl_sec: float = 604800.0,
    max_rows: int = 50000,
    max_delete_per_pass: int = 2000,
    vacuum_pages: int = 500,
    now: float | None = None,
    active_keys: Iterable[str] | None = None,
    reaped_keys: Iterable[str] | None = None,
    surviving_keys: Iterable[str] | None = None,
    orphan_alias_grace_sec: float | None = None,
    conn: sqlite3.Connection | None = None,
) -> dict:
    """
    Bounded, non-blocking TTL + orphan-alias + row-cap pruner and incremental_vacuum pass
    for response_lineage.sqlite.

    Deletes rows in small committed chunks so live WAL readers/writers are never stalled.
    """
    stats = {
        "deleted_responses": 0,
        "deleted_conversations": 0,
        "deleted_aliases": 0,
        "deleted_orphan_aliases": 0,
        "auto_vacuum_mode": 0,
        "freelist_before": 0,
        "freelist_after": 0,
        "vacuumed_pages": 0,
    }
    own_conn = conn is None
    if own_conn and (not db_path or not os.path.exists(db_path)):
        return stats

    def _norm_key_set(keys: Iterable[str] | None) -> set[str]:
        out: set[str] = set()
        if keys is None:
            return out
        for k in keys:
            if not k:
                continue
            sk = str(k)
            out.add(sk)
            nk = normalize_nvme_key(sk)
            if nk:
                out.add(nk)
        return out

    pinned = _norm_key_set(active_keys)
    reaped = _norm_key_set(reaped_keys)
    surviving = _norm_key_set(surviving_keys) if surviving_keys is not None else None

    def _is_pinned(sk: str) -> bool:
        if not pinned or not sk:
            return False
        if sk in pinned:
            return True
        nk = normalize_nvme_key(sk)
        return bool(nk and nk in pinned)

    def _chunk_delete(c: sqlite3.Connection, table: str, pk_col: str, pks: list[str], chunk_size: int = 250) -> int:
        deleted = 0
        for i in range(0, len(pks), chunk_size):
            batch = pks[i : i + chunk_size]
            if not batch:
                continue
            placeholders = ",".join("?" for _ in batch)
            cur_del = c.execute(f"DELETE FROM {table} WHERE {pk_col} IN ({placeholders})", batch)
            c.commit()
            deleted += max(0, int(cur_del.rowcount or 0))
        return deleted

    c = conn
    try:
        if own_conn:
            c = sqlite3.connect(db_path, timeout=2.0)
            c.execute("PRAGMA busy_timeout=2000;")
        assert c is not None

        tables = {
            row[0]
            for row in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        cur_time = time.time() if now is None else float(now)
        ttl = float(ttl_sec)
        cutoff = (cur_time - ttl) if ttl > 0 else None
        budget = max(1, int(max_delete_per_pass))
        chunk_cap = max(1, min(250, budget))

        # 1) Bounded 7-day TTL expiry across all lineage tables (preserving pinned active sessions).
        table_specs = (
            ("response_lineage", "response_id", "deleted_responses"),
            ("conversation_lineage", "conversation_id", "deleted_conversations"),
            ("alias_lineage", "alias_hash", "deleted_aliases"),
        )
        if cutoff is not None:
            for tbl, pk_col, stat_key in table_specs:
                if tbl not in tables:
                    continue
                rows = c.execute(
                    f"SELECT {pk_col}, session_key FROM {tbl} WHERE updated_at < ? ORDER BY updated_at ASC LIMIT ?",
                    (cutoff, budget),
                ).fetchall()
                to_del = [r[0] for r in rows if not _is_pinned(str(r[1] or ""))]
                if to_del:
                    stats[stat_key] += _chunk_delete(c, tbl, pk_col, to_del, chunk_cap)

        # 2) Orphan alias cleanup:
        #    (a) aliases whose session file was just reaped from NVMe (not pinned),
        #    (b) dangling aliases older than grace window with no live session/response/conversation.
        if "alias_lineage" in tables:
            rem_budget = max(0, budget - stats["deleted_aliases"])
            if rem_budget > 0 and reaped:
                orphan_pks: list[str] = []
                for sk in sorted(reaped):
                    if _is_pinned(sk):
                        continue
                    rows = c.execute(
                        "SELECT alias_hash FROM alias_lineage WHERE session_key = ? LIMIT ?",
                        (sk, rem_budget - len(orphan_pks)),
                    ).fetchall()
                    orphan_pks.extend(r[0] for r in rows)
                    if len(orphan_pks) >= rem_budget:
                        break
                if orphan_pks:
                    n_del = _chunk_delete(c, "alias_lineage", "alias_hash", orphan_pks, chunk_cap)
                    stats["deleted_orphan_aliases"] += n_del
                    rem_budget = max(0, rem_budget - n_del)

            if rem_budget > 0 and surviving is not None:
                grace = (
                    float(orphan_alias_grace_sec)
                    if orphan_alias_grace_sec is not None
                    else (min(ttl, 86400.0) if ttl > 0 else 86400.0)
                )
                orphan_cutoff = cur_time - max(0.0, grace)
                conds = ["a.updated_at < ?"]
                if "response_lineage" in tables:
                    conds.append("NOT EXISTS (SELECT 1 FROM response_lineage r WHERE r.session_key = a.session_key)")
                if "conversation_lineage" in tables:
                    conds.append("NOT EXISTS (SELECT 1 FROM conversation_lineage cv WHERE cv.session_key = a.session_key)")
                sql = (
                    "SELECT a.alias_hash, a.session_key FROM alias_lineage a "
                    f"WHERE {' AND '.join(conds)} ORDER BY a.updated_at ASC LIMIT ?"
                )
                rows = c.execute(sql, (orphan_cutoff, rem_budget)).fetchall()
                to_del = []
                for ah, sk in rows:
                    s_sk = str(sk or "")
                    if _is_pinned(s_sk):
                        continue
                    nk = normalize_nvme_key(s_sk)
                    if s_sk in surviving or (nk and nk in surviving):
                        continue
                    to_del.append(ah)
                if to_del:
                    stats["deleted_orphan_aliases"] += _chunk_delete(c, "alias_lineage", "alias_hash", to_del, chunk_cap)

        # 3) Bounded row cap per table so unbounded traffic cannot grow SQLite indefinitely.
        row_cap = max(0, int(max_rows))
        if row_cap > 0:
            for tbl, pk_col, stat_key in table_specs:
                if tbl not in tables:
                    continue
                cnt_row = c.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
                total_rows = int(cnt_row[0]) if cnt_row else 0
                if total_rows > row_cap:
                    excess = min(total_rows - row_cap, budget)
                    rows = c.execute(
                        f"SELECT {pk_col}, session_key FROM {tbl} ORDER BY updated_at ASC LIMIT ?",
                        (excess,),
                    ).fetchall()
                    to_del = [r[0] for r in rows if not _is_pinned(str(r[1] or ""))]
                    if to_del:
                        stats[stat_key] += _chunk_delete(c, tbl, pk_col, to_del, chunk_cap)

        # 4) Incremental vacuum & non-blocking passive WAL checkpoint.
        av_row = c.execute("PRAGMA auto_vacuum;").fetchone()
        auto_vacuum_mode = int(av_row[0]) if av_row else 0
        fl_before_row = c.execute("PRAGMA freelist_count;").fetchone()
        freelist_before = int(fl_before_row[0]) if fl_before_row else 0
        stats["auto_vacuum_mode"] = auto_vacuum_mode
        stats["freelist_before"] = freelist_before

        v_pages = max(0, int(vacuum_pages))
        if auto_vacuum_mode == 2 and freelist_before > 0 and v_pages > 0:
            c.commit()
            c.execute(f"PRAGMA incremental_vacuum({v_pages});").fetchall()

        fl_after_row = c.execute("PRAGMA freelist_count;").fetchone()
        freelist_after = int(fl_after_row[0]) if fl_after_row else 0
        stats["freelist_after"] = freelist_after
        stats["vacuumed_pages"] = max(0, freelist_before - freelist_after)

        total_deleted = (
            stats["deleted_responses"]
            + stats["deleted_conversations"]
            + stats["deleted_aliases"]
            + stats["deleted_orphan_aliases"]
        )
        if total_deleted > 0 or stats["vacuumed_pages"] > 0:
            try:
                c.execute("PRAGMA wal_checkpoint(PASSIVE);").fetchall()
            except sqlite3.OperationalError:
                pass
    finally:
        if own_conn and c is not None:
            try:
                c.close()
            except Exception:
                pass
    return stats


class NvmeReaper:
    """Startup catalog scanner, orphan sweeper, mtime touch tracker, and TTL/LRU reaper."""

    def __init__(
        self,
        root_dir: str | None = None,
        *,
        ttl_sec: float | None = None,
        base_ttl_sec: float | None = None,
        session_ttl_sec: float | None = None,
        high_bytes: int | None = None,
        low_bytes: int | None = None,
        min_free_bytes: int | None = None,
        interval_sec: float | None = None,
        touch_min_interval_sec: float | None = None,
        pid_alive_fn: Callable[[int], bool] | None = None,
        active_keys_fn: Callable[[], Iterable[str]] | None = None,
        lineage_db_path: str | None = None,
        lineage_ttl_sec: float | None = None,
        lineage_max_rows: int | None = None,
        lineage_vacuum_pages: int = 500,
        compat_key: str = "",
        inactive_ns_ttl_sec: float | None = None,
        daily_budget_gib: int | None = None,
        tbw_budget: DailyTbwBudget | None = None,
    ) -> None:
        self.root_dir = root_dir or resolve_nvme_v2_dir()
        self.active_compat_key = normalize_compat_key(compat_key)
        self._explicit_lineage_db_path = lineage_db_path is not None
        self.inactive_ns_ttl_sec = (
            float(inactive_ns_ttl_sec)
            if inactive_ns_ttl_sec is not None
            else float(env_int("STRATA_NVME_INACTIVE_NS_TTL_SEC", 2592000))
        )
        self.tbw_budget = (
            tbw_budget
            if tbw_budget is not None
            else DailyTbwBudget(self.root_dir, daily_budget_gib=daily_budget_gib)
        )
        self.ttl_sec = float(ttl_sec) if ttl_sec is not None else float(env_int("STRATA_NVME_TTL_SEC", 604800))
        if base_ttl_sec is not None:
            self.base_ttl_sec = float(base_ttl_sec)
        elif os.environ.get("STRATA_NVME_BASE_TTL_SEC", "").strip():
            self.base_ttl_sec = float(env_int("STRATA_NVME_BASE_TTL_SEC", 604800))
        else:
            self.base_ttl_sec = float(self.ttl_sec)
        if session_ttl_sec is not None:
            self.session_ttl_sec = float(session_ttl_sec)
        elif os.environ.get("STRATA_NVME_SESSION_TTL_SEC", "").strip():
            self.session_ttl_sec = float(env_int("STRATA_NVME_SESSION_TTL_SEC", 86400))
        elif ttl_sec is not None or os.environ.get("STRATA_NVME_TTL_SEC", "").strip():
            self.session_ttl_sec = float(self.ttl_sec)
        else:
            self.session_ttl_sec = 86400.0
        _p1_watermarks = (
            os.environ.get("STRATA_NVME_DELTA_V2", "0").strip() == "1"
            or os.environ.get("STRATA_SEGPOOL_V2", "0").strip() == "1"
            or os.environ.get("STRATA_MERKLE_CACHE", "0").strip() == "1"
        )
        _def_high_gib = 200 if _p1_watermarks else 700
        _def_low_gib = 180 if _p1_watermarks else 600
        self.high_bytes = (
            int(high_bytes)
            if high_bytes is not None
            else (
                env_int("STRATA_NVME_HIGH_BYTES", _def_high_gib * _GIB)
                if os.environ.get("STRATA_NVME_HIGH_BYTES", "").strip()
                else env_int("STRATA_NVME_HIGH_GIB", _def_high_gib) * _GIB
            )
        )
        self.low_bytes = (
            int(low_bytes)
            if low_bytes is not None
            else (
                env_int("STRATA_NVME_LOW_BYTES", _def_low_gib * _GIB)
                if os.environ.get("STRATA_NVME_LOW_BYTES", "").strip()
                else env_int("STRATA_NVME_LOW_GIB", _def_low_gib) * _GIB
            )
        )
        self.min_free_bytes = (
            int(min_free_bytes)
            if min_free_bytes is not None
            else (
                env_int("STRATA_NVME_MIN_FREE_BYTES", 350 * _GIB)
                if os.environ.get("STRATA_NVME_MIN_FREE_BYTES", "").strip()
                else env_int("STRATA_NVME_MIN_FREE_GIB", 350) * _GIB
            )
        )
        self.interval_sec = (
            float(interval_sec) if interval_sec is not None else env_float("STRATA_NVME_REAPER_INTERVAL_SEC", 300.0)
        )
        self.touch_min_interval_sec = (
            float(touch_min_interval_sec)
            if touch_min_interval_sec is not None
            else env_float("STRATA_NVME_TOUCH_MIN_INTERVAL_SEC", 60.0)
        )
        self._pid_alive = pid_alive_fn or is_pid_alive
        self._active_keys_fn = active_keys_fn
        self.lineage_db_path = lineage_db_path or os.path.join(
            namespace_root(self.root_dir, self.active_compat_key),
            "response_lineage.sqlite",
        )
        if lineage_ttl_sec is not None:
            self.lineage_ttl_sec = float(lineage_ttl_sec)
        elif os.environ.get("STRATA_LINEAGE_TTL_SEC", "").strip():
            self.lineage_ttl_sec = float(env_int("STRATA_LINEAGE_TTL_SEC", int(self.ttl_sec)))
        else:
            self.lineage_ttl_sec = float(self.ttl_sec)
        self.lineage_max_rows = (
            max(0, int(lineage_max_rows))
            if lineage_max_rows is not None
            else max(0, env_int("STRATA_LINEAGE_MAX_ROWS", 50000))
        )
        self.lineage_vacuum_pages = max(0, int(lineage_vacuum_pages))

        self._touch_lock = threading.Lock()
        self._last_touch: dict[str, float] = {}
        self._hdr_lock = threading.Lock()
        self._hdr_cache: dict[str, tuple[int, int, int, StrsessV2HeaderInfo | None]] = {}

        self._run_lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._wake_ev = threading.Event()
        self._thread: threading.Thread | None = None

        self.last_scan_ms: float = 0.0
        self.last_stats: dict = {
            "sessions": 0,
            "bases": 0,
            "total_bytes": 0,
            "swept_tmp": 0,
            "reaped_ttl": 0,
            "reaped_lru": 0,
            "reaped_bytes": 0,
        }

    def set_active_compat_key(self, compat_key: str) -> None:
        """Bind reaper to an active 16-hex compatibility namespace without touching siblings."""
        ck = normalize_compat_key(compat_key)
        with self._hdr_lock:
            self.active_compat_key = ck
            self._hdr_cache.clear()
        if not self._explicit_lineage_db_path:
            self.lineage_db_path = os.path.join(namespace_root(self.root_dir, ck), "response_lineage.sqlite")

    def ensure_dirs(self) -> None:
        for sub in ("sessions", "bases", "tmp"):
            os.makedirs(os.path.join(self.root_dir, sub), exist_ok=True)
        if self.active_compat_key:
            ns = namespace_root(self.root_dir, self.active_compat_key)
            for sub in ("sessions", "bases", "tmp"):
                os.makedirs(os.path.join(ns, sub), exist_ok=True)

    def _sweep_tmp_dir(self, tmp_dir: str, *, cur: float, min_age_sec: float, min_tmp_age_sec: float | None) -> int:
        if not os.path.isdir(tmp_dir):
            return 0
        swept = 0
        shard_lock = os.path.join(tmp_dir, ".shard.lock")
        try:
            with os.scandir(tmp_dir) as it:
                for entry in it:
                    if not entry.name.endswith(".tmp"):
                        continue
                    try:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    age = cur - float(st.st_mtime)
                    head = entry.name.split("_", 1)[0]
                    remove = False
                    verify_before = None
                    if head.isdigit():
                        pid = int(head)
                        if not self._pid_alive(pid):
                            if min_tmp_age_sec is not None:
                                if age >= min_age_sec:
                                    remove = True
                                    verify_before = cur - min_age_sec
                            else:
                                remove = True
                    elif age >= min_age_sec:
                        remove = True
                        verify_before = cur - min_age_sec
                    if remove:
                        cat = NvmeCatalogEntry(
                            key=entry.name,
                            kind="tmp",
                            path=entry.path,
                            shard_dir=tmp_dir,
                            shard_lock_path=shard_lock,
                            name=entry.name,
                            size=int(st.st_size),
                            mtime=float(st.st_mtime),
                            ino=int(st.st_ino),
                        )
                        if self._safe_unlink(cat, verify_expired_before=verify_before):
                            swept += 1
        except OSError:
            pass
        return swept

    def sweep_tmp_orphans(self, now: float | None = None, *, min_tmp_age_sec: float | None = None) -> int:
        """Sweep dead-PID or stale (mtime > 30m) orphan *.tmp files in active root/tmp/ ONLY
        using .shard.lock + flock + fstat inode guard (never touches sibling compat namespaces)."""
        cur = time.time() if now is None else now
        if min_tmp_age_sec is not None:
            min_age_sec = float(min_tmp_age_sec)
        elif "STRATA_NVME_TMP_MIN_AGE_SEC" in os.environ:
            min_age_sec = env_float("STRATA_NVME_TMP_MIN_AGE_SEC", 1800.0)
        else:
            min_age_sec = env_float("STRATA_NVME_TMP_ORPHAN_AGE_S", 1800.0)  # 30 minutes
        swept = self._sweep_tmp_dir(
            os.path.join(self.root_dir, "tmp"),
            cur=cur,
            min_age_sec=min_age_sec,
            min_tmp_age_sec=min_tmp_age_sec,
        )
        if self.active_compat_key:
            ns_tmp = os.path.join(namespace_root(self.root_dir, self.active_compat_key), "tmp")
            swept += self._sweep_tmp_dir(
                ns_tmp,
                cur=cur,
                min_age_sec=min_age_sec,
                min_tmp_age_sec=min_tmp_age_sec,
            )
        return swept

    def _scan_namespace(self, ns_root: str, compat_key: str, entries: list[NvmeCatalogEntry]) -> int:
        total_bytes = 0
        sessions_dir = os.path.join(ns_root, "sessions")
        if os.path.isdir(sessions_dir):
            try:
                with os.scandir(sessions_dir) as shard_it:
                    for shard in shard_it:
                        if not _HEX2_RE.match(shard.name):
                            continue
                        try:
                            if not shard.is_dir(follow_symlinks=False):
                                continue
                        except OSError:
                            continue
                        lock_path = os.path.join(shard.path, ".shard.lock")
                        try:
                            # Group legacy .strsess and Delta V2/V3 (.strsess.gdn.slots, .strsess.qsa.delta)
                            # files by normalized 64-hex session key so disk accounting, TTL, and LRU
                            # reaping treat all linked files for a session atomically.
                            grouped: dict[str, list[tuple[int, str, str, int, float, int]]] = {}
                            with os.scandir(shard.path) as file_it:
                                for f in file_it:
                                    name = f.name
                                    prio = -1
                                    if len(name) == 72 and name.endswith(".strsess"):
                                        prio = 0
                                    elif len(name) == 82 and name.endswith(".strsess.gdn.slots"):
                                        prio = 1
                                    elif len(name) == 82 and name.endswith(".strsess.qsa.delta"):
                                        prio = 2
                                    else:
                                        continue
                                    key = name[:64]
                                    if not _HEX64_RE.match(key):
                                        continue
                                    try:
                                        st = f.stat(follow_symlinks=False)
                                    except OSError:
                                        continue
                                    grouped.setdefault(key.lower(), []).append(
                                        (prio, name, f.path, int(st.st_size), float(st.st_mtime), int(st.st_ino))
                                    )
                            for k_low, parts in grouped.items():
                                parts.sort(key=lambda item: item[0])
                                _, p_name, p_path, _, _, p_ino = parts[0]
                                grp_size = sum(it[3] for it in parts)
                                grp_mtime = max(it[4] for it in parts)
                                extras = tuple((it[1], it[2], it[3], it[5]) for it in parts[1:])
                                entries.append(
                                    NvmeCatalogEntry(
                                        key=k_low,
                                        kind="session",
                                        path=p_path,
                                        shard_dir=shard.path,
                                        shard_lock_path=lock_path,
                                        name=p_name,
                                        size=grp_size,
                                        mtime=grp_mtime,
                                        ino=p_ino,
                                        extra_files=extras,
                                        compat_key=compat_key,
                                    )
                                )
                                total_bytes += grp_size
                        except OSError:
                            continue
            except OSError:
                pass

        bases_dir = os.path.join(ns_root, "bases")
        if os.path.isdir(bases_dir):
            lock_path = os.path.join(bases_dir, ".shard.lock")
            try:
                with os.scandir(bases_dir) as file_it:
                    for f in file_it:
                        name = f.name
                        if not (name.startswith("b_") and name.endswith(".strsess") and len(name) == 74):
                            continue
                        key = name[2:66]
                        if not _HEX64_RE.match(key):
                            continue
                        try:
                            st = f.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        entries.append(
                            NvmeCatalogEntry(
                                key=key.lower(),
                                kind="base",
                                path=f.path,
                                shard_dir=bases_dir,
                                shard_lock_path=lock_path,
                                name=name,
                                size=int(st.st_size),
                                mtime=float(st.st_mtime),
                                ino=int(st.st_ino),
                                compat_key=compat_key,
                            )
                        )
                        total_bytes += int(st.st_size)
            except OSError:
                pass
        return total_bytes

    def scan_catalog(self) -> tuple[list[NvmeCatalogEntry], int]:
        """Fast os.scandir + stat catalog across legacy flat root and every <16hex>/ compat namespace."""
        t0 = time.perf_counter()
        entries: list[NvmeCatalogEntry] = []
        total_bytes = self._scan_namespace(self.root_dir, "", entries)

        if os.path.isdir(self.root_dir):
            try:
                with os.scandir(self.root_dir) as ns_it:
                    for ns in ns_it:
                        if not _HEX16_RE.match(ns.name):
                            continue
                        try:
                            if not ns.is_dir(follow_symlinks=False):
                                continue
                        except OSError:
                            continue
                        total_bytes += self._scan_namespace(ns.path, ns.name.lower(), entries)
            except OSError:
                pass

        self.last_scan_ms = (time.perf_counter() - t0) * 1000.0
        return entries, total_bytes

    def _prune_empty_inactive_namespace(self, compat_key: str) -> bool:
        """Remove an inactive <16hex>/ directory only after all its sessions/bases aged out."""
        ck = normalize_compat_key(compat_key)
        with self._hdr_lock:
            if not ck or ck == self.active_compat_key:
                return False
        ns_dir = os.path.join(self.root_dir, ck)
        if not os.path.isdir(ns_dir):
            return False
        sub_entries: list[NvmeCatalogEntry] = []
        self._scan_namespace(ns_dir, ck, sub_entries)
        if sub_entries:
            return False
        sessions_dir = os.path.join(ns_dir, "sessions")
        if os.path.isdir(sessions_dir):
            try:
                for shard in list(os.scandir(sessions_dir)):
                    if shard.is_dir(follow_symlinks=False) and _HEX2_RE.match(shard.name):
                        names = set(os.listdir(shard.path))
                        if names <= {".shard.lock"}:
                            if ".shard.lock" in names:
                                try:
                                    os.unlink(os.path.join(shard.path, ".shard.lock"))
                                except OSError:
                                    pass
                            try:
                                os.rmdir(shard.path)
                            except OSError:
                                pass
                if not os.listdir(sessions_dir):
                    os.rmdir(sessions_dir)
            except OSError:
                pass
        bases_dir = os.path.join(ns_dir, "bases")
        if os.path.isdir(bases_dir):
            try:
                names = set(os.listdir(bases_dir))
                if names <= {".shard.lock"}:
                    if ".shard.lock" in names:
                        try:
                            os.unlink(os.path.join(bases_dir, ".shard.lock"))
                        except OSError:
                            pass
                    os.rmdir(bases_dir)
            except OSError:
                pass
        tmp_dir = os.path.join(ns_dir, "tmp")
        if os.path.isdir(tmp_dir):
            try:
                names = set(os.listdir(tmp_dir))
                if names <= {".shard.lock", ".tmp.lock"}:
                    for lf in names:
                        try:
                            os.unlink(os.path.join(tmp_dir, lf))
                        except OSError:
                            pass
                    os.rmdir(tmp_dir)
            except OSError:
                pass
        prunable_meta = {
            "compat_meta.json",
            "response_lineage.sqlite",
            "response_lineage.sqlite-wal",
            "response_lineage.sqlite-shm",
        }
        try:
            with self._hdr_lock:
                if ck == self.active_compat_key:
                    return False
                remaining = set(os.listdir(ns_dir))
                if remaining <= prunable_meta:
                    for mf in remaining:
                        try:
                            os.unlink(os.path.join(ns_dir, mf))
                        except FileNotFoundError:
                            pass
                    os.rmdir(ns_dir)
                    return True
        except OSError:
            pass
        return False

    def touch_key(self, raw_key: str, *, is_base: bool = False, now: float | None = None) -> bool:
        """Throttled (<= 1/60s) mtime touch on RAM/VRAM/NVMe hits for ext4 noatime LRU."""
        k = normalize_nvme_key(raw_key)
        if not k:
            return False
        cur = time.time() if now is None else float(now)
        cache_id = ("b:" if is_base else "s:") + k
        with self._touch_lock:
            prev = self._last_touch.get(cache_id)
            if prev is not None and (cur - prev) < self.touch_min_interval_sec:
                return False
            self._last_touch[cache_id] = cur
            if len(self._last_touch) > 8192:
                # Trim oldest entries without unbounded memory growth.
                oldest = next(iter(self._last_touch))
                self._last_touch.pop(oldest, None)

        path = (
            base_path(self.root_dir, k, compat_key=self.active_compat_key)
            if is_base
            else session_path(self.root_dir, k, compat_key=self.active_compat_key)
        )
        if not path:
            return False
        candidates = (path,) if is_base else (path, f"{path}.gdn.slots", f"{path}.qsa.delta")
        touched = False
        for cp in candidates:
            if not os.path.exists(cp):
                continue
            try:
                os.utime(cp, None)
                touched = True
            except OSError:
                continue
        return touched

    def probe_key_header(self, raw_key: str, *, is_base: bool = False) -> StrsessV2HeaderInfo | None:
        """Cached os.stat + 12 KiB STRSESS v2 header probe keyed by (ino, mtime_ns, size)."""
        k = normalize_nvme_key(raw_key)
        if not k:
            return None
        path = (
            base_path(self.root_dir, k, compat_key=self.active_compat_key)
            if is_base
            else session_path(self.root_dir, k, compat_key=self.active_compat_key)
        )
        if not path:
            return None
        try:
            st = os.stat(path, follow_symlinks=False)
        except OSError:
            with self._hdr_lock:
                self._hdr_cache.pop(path, None)
            return None
        sig = (int(st.st_ino), int(st.st_mtime_ns), int(st.st_size))
        with self._hdr_lock:
            cached = self._hdr_cache.get(path)
            if cached is not None and cached[:3] == sig:
                return cached[3]
        info = probe_strsess_v2_header(path)
        with self._hdr_lock:
            if len(self._hdr_cache) >= 4096:
                self._hdr_cache.pop(next(iter(self._hdr_cache)), None)
            self._hdr_cache[path] = (sig[0], sig[1], sig[2], info)
        return info

    def _safe_unlink(self, entry: NvmeCatalogEntry, *, verify_expired_before: float | None = None) -> bool:
        """
        Race-safe unlink matching C++ NvmePersistStore:
        1. open(entry.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        2. flock(fd, LOCK_EX | LOCK_NB)  -- skips active readers/writers
        3. flock(.shard.lock, LOCK_EX)   -- serializes against writer renameat
        4. fstat(fd).st_ino == stat(entry.path).st_ino (and mtime still expired if TTL)
        5. unlink(entry.path) + fsync(shard_dir)
        """
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        targets: list[tuple[str, str]] = [(entry.name, entry.path)]
        for ex_name, ex_path, _, _ in entry.extra_files:
            targets.append((ex_name, ex_path))
        fds: list[int] = []
        lock_fd = -1
        dir_fd = -1
        try:
            for _, t_path in targets:
                try:
                    t_fd = os.open(t_path, flags)
                except OSError:
                    return False
                fds.append(t_fd)
                if fcntl is not None:
                    try:
                        fcntl.flock(t_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError:
                        return False

            lock_flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
            lock_fd = os.open(entry.shard_lock_path, lock_flags, 0o600)
            if fcntl is not None:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)

            use_dir_fd = os.name != "nt" and os.stat in os.supports_dir_fd and os.unlink in os.supports_dir_fd
            if use_dir_fd:
                try:
                    dir_fd = os.open(entry.shard_dir, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
                except OSError:
                    return False

            for (t_name, t_path), t_fd in zip(targets, fds):
                st_fd = os.fstat(t_fd)
                try:
                    st_path = (
                        os.stat(t_name, dir_fd=dir_fd, follow_symlinks=False)
                        if dir_fd >= 0
                        else os.stat(t_path, follow_symlinks=False)
                    )
                except OSError:
                    return False
                if st_fd.st_ino != st_path.st_ino or st_fd.st_dev != st_path.st_dev:
                    # A writer replaced the path with a new inode; never delete the new file.
                    return False
                if verify_expired_before is not None and st_fd.st_mtime >= verify_expired_before:
                    # Touched concurrently before lock acquired.
                    return False

            if os.name == "nt":
                # Windows forbids unlinking a file with an open descriptor without FILE_SHARE_DELETE.
                for t_fd in reversed(fds):
                    if t_fd >= 0:
                        try:
                            os.close(t_fd)
                        except OSError:
                            pass
                fds.clear()

            for t_name, t_path in targets:
                if dir_fd >= 0:
                    os.unlink(t_name, dir_fd=dir_fd)
                else:
                    os.unlink(t_path)
            if dir_fd >= 0:
                try:
                    os.fsync(dir_fd)
                except OSError:
                    pass
            return True
        except OSError:
            return False
        finally:
            if lock_fd >= 0:
                if fcntl is not None:
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                try:
                    os.close(lock_fd)
                except OSError:
                    pass
            if dir_fd >= 0:
                try:
                    os.close(dir_fd)
                except OSError:
                    pass
            for t_fd in reversed(fds):
                if t_fd >= 0:
                    if fcntl is not None:
                        try:
                            fcntl.flock(t_fd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                    try:
                        os.close(t_fd)
                    except OSError:
                        pass

    def run_reap_pass(
        self,
        *,
        active_keys: Iterable[str] | None = None,
        now: float | None = None,
        statvfs_fn: Callable[[str], object] | None = None,
    ) -> dict:
        """Execute startup/periodic orphan sweep, TTL pass, and watermark/statvfs LRU pass."""
        with self._run_lock:
            self.ensure_dirs()
            cur = time.time() if now is None else float(now)
            swept_tmp = self.sweep_tmp_orphans(now=cur)
            entries, total_bytes = self.scan_catalog()

            pinned: set[str] = set()
            if active_keys is not None:
                for k in active_keys:
                    nk = normalize_nvme_key(k)
                    if nk:
                        pinned.add(nk)
            if self._active_keys_fn is not None:
                try:
                    for k in self._active_keys_fn() or ():
                        nk = normalize_nvme_key(k)
                        if nk:
                            pinned.add(nk)
                except Exception:
                    pass

            reaped_ttl = 0
            reaped_lru = 0
            reaped_bytes = 0
            reaped_session_keys: set[str] = set()
            surviving: list[NvmeCatalogEntry] = []

            # Pass 1: Active namespace uses split TTLs (bases/ 7d vs sessions/ 1d by default)
            # + respects pinned keys; inactive namespaces use inactive_ns_ttl_sec (default 30d)
            # so prod->test->prod never deletes valid sibling caches on startup.
            active_base_cutoff = cur - self.base_ttl_sec if self.base_ttl_sec > 0 else None
            active_session_cutoff = cur - self.session_ttl_sec if self.session_ttl_sec > 0 else None
            inactive_cutoff = cur - self.inactive_ns_ttl_sec if self.inactive_ns_ttl_sec > 0 else None
            touched_inactive_ns: set[str] = set()
            for e in entries:
                is_active_ns = e.compat_key == self.active_compat_key
                if is_active_ns:
                    cutoff = active_base_cutoff if e.kind == "base" else active_session_cutoff
                else:
                    cutoff = inactive_cutoff
                is_pinned = is_active_ns and e.key in pinned
                if cutoff is not None and not is_pinned and e.mtime < cutoff:
                    if self._safe_unlink(e, verify_expired_before=cutoff):
                        reaped_ttl += 1
                        reaped_bytes += e.size
                        total_bytes = max(0, total_bytes - e.size)
                        if e.kind == "session" and is_active_ns:
                            reaped_session_keys.add(e.key)
                        if not is_active_ns and e.compat_key:
                            touched_inactive_ns.add(e.compat_key)
                        continue
                surviving.append(e)

            # Pass 2: High/Low watermark LRU + statvfs free-space floor
            # Evict inactive namespaces BEFORE active namespace, and sessions before bases.
            sv_fn = statvfs_fn if statvfs_fn is not None else getattr(os, "statvfs", None)
            free_bytes: int | None = None
            if sv_fn is not None:
                try:
                    sv = sv_fn(self.root_dir)
                    free_bytes = int(sv.f_bavail) * int(sv.f_frsize)
                except OSError:
                    free_bytes = None

            over_high = self.high_bytes > 0 and total_bytes > self.high_bytes
            under_floor = free_bytes is not None and self.min_free_bytes > 0 and free_bytes < self.min_free_bytes
            unlinked_paths: set[str] = set()

            if over_high or under_floor:
                candidates = [
                    e for e in surviving
                    if not (e.compat_key == self.active_compat_key and e.key in pinned)
                ]
                candidates.sort(
                    key=lambda e: (
                        0 if e.compat_key != self.active_compat_key else 1,
                        0 if e.kind == "session" else 1,
                        e.mtime,
                        e.name,
                    )
                )
                for e in candidates:
                    need_water = self.high_bytes > 0 and total_bytes > self.low_bytes
                    need_floor = free_bytes is not None and self.min_free_bytes > 0 and free_bytes < self.min_free_bytes
                    if not (need_water or need_floor):
                        break
                    if self._safe_unlink(e):
                        unlinked_paths.add(e.path)
                        reaped_lru += 1
                        reaped_bytes += e.size
                        total_bytes = max(0, total_bytes - e.size)
                        if e.kind == "session" and e.compat_key == self.active_compat_key:
                            reaped_session_keys.add(e.key)
                        if e.compat_key != self.active_compat_key and e.compat_key:
                            touched_inactive_ns.add(e.compat_key)
                        if free_bytes is not None:
                            free_bytes += e.size

            for ns_ck in touched_inactive_ns:
                self._prune_empty_inactive_namespace(ns_ck)

            remaining = [e for e in surviving if e.path not in unlinked_paths]
            surviving_session_keys = {
                e.key for e in remaining
                if e.kind == "session" and e.compat_key == self.active_compat_key
            }
            lineage_pruned = None
            if self.lineage_db_path and os.path.exists(self.lineage_db_path):
                try:
                    lineage_pruned = self.prune_lineage_db(
                        now=cur,
                        active_keys=pinned,
                        reaped_keys=reaped_session_keys,
                        surviving_keys=surviving_session_keys,
                    )
                except Exception as exc:
                    logger.warning("NVMe reaper lineage SQLite prune failed: %s", exc)
            stats = {
                "sessions": sum(1 for e in remaining if e.kind == "session"),
                "bases": sum(1 for e in remaining if e.kind == "base"),
                "total_bytes": total_bytes,
                "swept_tmp": swept_tmp,
                "reaped_ttl": reaped_ttl,
                "reaped_lru": reaped_lru,
                "reaped_bytes": reaped_bytes,
                "scan_ms": round(self.last_scan_ms, 2),
                "free_bytes": free_bytes,
            }
            if lineage_pruned is not None:
                stats["lineage_pruned"] = lineage_pruned
            self.last_stats = stats
            return stats

    def prune_lineage_db(
        self,
        *,
        now: float | None = None,
        active_keys: Iterable[str] | None = None,
        reaped_keys: Iterable[str] | None = None,
        surviving_keys: Iterable[str] | None = None,
        orphan_alias_grace_sec: float | None = None,
    ) -> dict:
        """Run bounded TTL + orphan-alias pruning and incremental_vacuum on response_lineage.sqlite."""
        return prune_lineage_sqlite(
            self.lineage_db_path,
            ttl_sec=self.lineage_ttl_sec,
            max_rows=self.lineage_max_rows,
            vacuum_pages=self.lineage_vacuum_pages,
            now=now,
            active_keys=active_keys,
            reaped_keys=reaped_keys,
            surviving_keys=surviving_keys,
            orphan_alias_grace_sec=orphan_alias_grace_sec,
        )

    def start(self) -> None:
        """Start background reaper daemon thread (only when STRATA_NVME_REAPER=1)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_ev.clear()
        self._wake_ev.clear()
        # Run startup catalog + tmp orphan sweep immediately.
        try:
            self.ensure_dirs()
            self.sweep_tmp_orphans()
            self.scan_catalog()
        except Exception as exc:
            logger.warning("NVMe reaper startup scan failed: %s", exc)

        def _loop() -> None:
            while not self._stop_ev.is_set():
                try:
                    self.run_reap_pass()
                except Exception as exc:
                    logger.warning("NVMe reaper pass failed: %s", exc)
                self._wake_ev.wait(timeout=max(1.0, self.interval_sec))
                self._wake_ev.clear()

        self._thread = threading.Thread(target=_loop, daemon=True, name="strata-nvme-reaper")
        self._thread.start()

    def wake(self) -> None:
        self._wake_ev.set()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_ev.set()
        self._wake_ev.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
