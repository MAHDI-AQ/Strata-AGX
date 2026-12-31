"""Zero-Copy Parallel Shared-Memory Grammar Bitmask Pool (`STRATA_SHM_GRAMMAR_MASK=1`).

Eliminates per-step base64 encoding/decoding and multi-megabyte ASCII pipe traffic during
constrained decoding while keeping `terminal/serve/server.py` at zero new upstream hunks.

Binary ABI matches `engine/include/strata/agx/shm_grammar_mask.hpp` bit-for-bit:
  - 256 B global header (`magic = 0x4B534D57u`, `version = 1`, 4 x 64 B cachelines)
  - 128 B cacheline-split per-slot control block (`ShmGrammarSlotCtrl`):
      CL0 [0..63]   server-owned: `<QQIIII8i` (`published_seq`, `req_gen`, `phase`,
                    `num_rows`, `active_buf`, `n_cut_ids`, `cut_ids[8]`)
      CL1 [64..127] engine-owned: `<QQII10i` (`consumed_seq`, `engine_req_gen`,
                    `draft_count`, `engine_flags`, `draft_ids[10]`)
  - Double-buffered (`buf in {0, 1}`) 64 B-aligned bitmask slab (`31,040 B/row` for 248,320 vocab).

Platform & Lifecycle Safety:
  - POSIX `shm_open` (`0o600`, `O_CREAT|O_EXCL`) + immediate `shm_unlink()` once child emits
    `INFO shm_grammar_mask=1` (+ Linux `memfd_create` fallback + `weakref.finalize` + `atexit`).
  - Fail-closed on Windows (`sys.platform == "win32"`): `shm_grammar_mask_supported() == False`
    and `ShmGrammarMaskPool.try_create()` returns `None` -> automatic byte-identical stdio fallback.
"""
from __future__ import annotations

import atexit
import concurrent.futures
import ctypes
import errno as _errno
import mmap
import os
import platform
import secrets
import struct
import sys
import threading
import weakref
from typing import Any, Callable, Mapping, Sequence

_NP_SENTINEL = object()
_NP_CACHE: Any = _NP_SENTINEL


def _get_np():
    global _NP_CACHE
    if _NP_CACHE is _NP_SENTINEL:
        try:
            import numpy as _np_mod  # type: ignore[import-not-found]
            _NP_CACHE = _np_mod
        except Exception:
            _NP_CACHE = None
    return _NP_CACHE


def __getattr__(name: str):
    if name == "_np":
        return _get_np()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

SHM_GRAMMAR_MASK_MAGIC = 0x4B534D57  # "WMSK" little-endian
SHM_GRAMMAR_MASK_VERSION = 1
SHM_GRAMMAR_MASK_HEADER_BYTES = 256
SHM_GRAMMAR_MASK_SLOT_CTRL_BYTES = 128
SHM_GRAMMAR_MASK_DEFAULT_SLOTS = 64
SHM_GRAMMAR_MASK_MAX_SLOTS_CAP = 64
SHM_GRAMMAR_MASK_DEFAULT_ROWS = 8
SHM_GRAMMAR_MASK_MAX_ROWS_CAP = 32
SHM_GRAMMAR_MASK_DEFAULT_VOCAB = 248320
SHM_GRAMMAR_MASK_MAX_CUT_IDS = 8
SHM_GRAMMAR_MASK_MAX_DRAFT_IDS = 10

PHASE_FREE = 0
PHASE_MASKED = 1
PHASE_CUT_ONLY = 2
PHASE_ERROR = 3

HDR_FLAG_MEMFD_BACKED = 1 << 0

# Exact cacheline-aligned struct definitions matching `shm_grammar_mask.hpp`:
#   Header CL0 [0..63]   = 8*I + 2*Q + 4*I = 64 bytes
#   Header CL1 [64..127] = 2*I + 2*Q + 40x = 64 bytes (server_closed, reserved, server_exchanges, server_errors)
#   Header CL2 [128..191]= 2*I + 3*Q + 32x = 64 bytes (engine_closed, reserved, engine_exchanges, stale_gen_drops, fallbacks)
_HDR_CL0_STRUCT = struct.Struct("<IIIIIIIIQQIIII")
_HDR_CL1_STRUCT = struct.Struct("<IIQQ")
_HDR_CL2_STRUCT = struct.Struct("<IIQQQ")
_SLOT_CL0_STRUCT = struct.Struct("<QQIIII8i")   # 64 B: server-owned
_SLOT_CL1_STRUCT = struct.Struct("<QQII10i")    # 64 B: engine-owned

assert _HDR_CL0_STRUCT.size == 64
assert _SLOT_CL0_STRUCT.size == 64
assert _SLOT_CL1_STRUCT.size == 64

_SERVER_NS: dict[str, Any] = {}
_LIVE_POOLS: "weakref.WeakSet[ShmGrammarMaskPool]" = weakref.WeakSet()
_POSIX_RT_LIB: Any = None
_LIBC_SYSCALL: Any = None
_POSIX_RT_LOCK = threading.Lock()


def _detect_sys_memfd_create() -> int | None:
    if not sys.platform.startswith("linux"):
        return None
    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64"):
        return 319
    if mach in ("aarch64", "arm64"):
        return 279
    return None


_SYS_MEMFD_CREATE = _detect_sys_memfd_create()


def shm_grammar_mask_supported() -> bool:
    """True only on POSIX platforms supporting `shm_open` / `memfd_create` (False on Windows)."""
    return sys.platform != "win32"


def shm_grammar_mask_enabled() -> bool:
    raw = os.environ.get("STRATA_SHM_GRAMMAR_MASK", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def shm_grammar_mask_max_slots() -> int:
    raw = os.environ.get("STRATA_SHM_GRAMMAR_MASK_MAX_SLOTS", "").strip()
    if not raw:
        return SHM_GRAMMAR_MASK_DEFAULT_SLOTS
    try:
        v = int(raw)
    except ValueError:
        return SHM_GRAMMAR_MASK_DEFAULT_SLOTS
    return max(1, min(SHM_GRAMMAR_MASK_MAX_SLOTS_CAP, v))


def shm_grammar_mask_max_rows() -> int:
    raw = os.environ.get("STRATA_SHM_GRAMMAR_MASK_MAX_ROWS", "").strip()
    if not raw:
        return SHM_GRAMMAR_MASK_DEFAULT_ROWS
    try:
        v = int(raw)
    except ValueError:
        return SHM_GRAMMAR_MASK_DEFAULT_ROWS
    return max(1, min(SHM_GRAMMAR_MASK_MAX_ROWS_CAP, v))


def shm_grammar_mask_threads(n_active: int = 16) -> int:
    raw = os.environ.get("STRATA_SHM_GRAMMAR_MASK_THREADS", "").strip()
    if raw:
        try:
            v = int(raw)
            if v > 0:
                return max(1, min(32, v))
        except ValueError:
            pass
    return max(1, min(16, int(n_active or 1)))


def aligned_words_per_row(vocab_size: int = SHM_GRAMMAR_MASK_DEFAULT_VOCAB) -> int:
    v = int(vocab_size) if vocab_size and vocab_size > 0 else SHM_GRAMMAR_MASK_DEFAULT_VOCAB
    raw_words = (v + 31) // 32
    return ((raw_words + 15) // 16) * 16


def compute_slab_offset(max_slots: int) -> int:
    raw = SHM_GRAMMAR_MASK_HEADER_BYTES + int(max_slots) * SHM_GRAMMAR_MASK_SLOT_CTRL_BYTES
    return (raw + 63) & ~63


def compute_total_bytes(
    max_slots: int = SHM_GRAMMAR_MASK_DEFAULT_SLOTS,
    max_rows: int = SHM_GRAMMAR_MASK_DEFAULT_ROWS,
    vocab_size: int = SHM_GRAMMAR_MASK_DEFAULT_VOCAB,
) -> int:
    slots = max(1, min(SHM_GRAMMAR_MASK_MAX_SLOTS_CAP, int(max_slots)))
    rows = max(1, min(SHM_GRAMMAR_MASK_MAX_ROWS_CAP, int(max_rows)))
    words = aligned_words_per_row(vocab_size)
    stride = words * 4
    return compute_slab_offset(slots) + slots * 2 * rows * stride


def _load_posix_rt() -> Any:
    global _POSIX_RT_LIB
    with _POSIX_RT_LOCK:
        if _POSIX_RT_LIB is not None:
            return _POSIX_RT_LIB
        if not shm_grammar_mask_supported():
            raise OSError(_errno.ENOSYS, "POSIX shm unsupported on this platform")
        for lib_name in ("librt.so.1", "libc.so.6", None):
            try:
                lib = ctypes.CDLL(lib_name, use_errno=True)
                if hasattr(lib, "shm_open") and hasattr(lib, "shm_unlink"):
                    lib.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
                    lib.shm_open.restype = ctypes.c_int
                    lib.shm_unlink.argtypes = [ctypes.c_char_p]
                    lib.shm_unlink.restype = ctypes.c_int
                    _POSIX_RT_LIB = lib
                    return lib
            except OSError:
                continue
        raise OSError(_errno.ENOSYS, "unable to locate shm_open/shm_unlink")


def _posix_shm_open(name: str, flags: int, mode: int = 0o600) -> int:
    lib = _load_posix_rt()
    fd = int(lib.shm_open(name.encode("ascii"), int(flags), int(mode)))
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), name)
    return fd


def _posix_shm_unlink(name: str) -> None:
    if not name or not shm_grammar_mask_supported():
        return
    try:
        lib = _load_posix_rt()
        rc = int(lib.shm_unlink(name.encode("ascii")))
        if rc != 0:
            err = ctypes.get_errno()
            if err != _errno.ENOENT:
                raise OSError(err, os.strerror(err), name)
    except OSError:
        pass


def _load_libc_syscall() -> Any:
    global _LIBC_SYSCALL
    with _POSIX_RT_LOCK:
        if _LIBC_SYSCALL is not None:
            return _LIBC_SYSCALL
        if not shm_grammar_mask_supported():
            return None
        for lib_name in (None, "libc.so.6", "librt.so.1"):
            try:
                lib = ctypes.CDLL(lib_name, use_errno=True)
                if hasattr(lib, "syscall"):
                    sc = lib.syscall
                    sc.restype = ctypes.c_long
                    _LIBC_SYSCALL = sc
                    return sc
            except OSError:
                continue
        return None


def _create_memfd(label: str = "strata_grammar_mask", *, inheritable: bool = False) -> int:
    if not sys.platform.startswith("linux"):
        raise OSError(_errno.ENOSYS, "memfd_create unsupported on this platform")
    flags = 0 if inheritable else getattr(os, "MFD_CLOEXEC", 1)
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create(label, flags)
        if inheritable:
            os.set_inheritable(fd, True)
        return fd
    sc = _load_libc_syscall()
    if sc is not None and _SYS_MEMFD_CREATE is not None:
        ctypes.set_errno(0)
        fd = int(
            sc(
                ctypes.c_long(_SYS_MEMFD_CREATE),
                ctypes.c_char_p(label.encode("utf-8")),
                ctypes.c_uint(flags),
            )
        )
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), label)
        if inheritable:
            os.set_inheritable(fd, True)
        return fd
    raise OSError(_errno.ENOSYS, "memfd_create unavailable on this platform")


def _cleanup_pool_resources(
    state: dict[str, Any],
) -> None:
    mm = state.get("mm")
    fd = state.get("fd", -1)
    shm_name = state.get("shm_name")
    owns_name = state.get("owns_name", False)
    if mm is not None:
        try:
            struct.pack_into("<I", mm, 64, 1)  # server_closed = 1
        except Exception:
            pass
        try:
            mm.close()
        except Exception:
            pass
        state["mm"] = None
    if isinstance(fd, int) and fd >= 0:
        try:
            os.close(fd)
        except OSError:
            pass
        state["fd"] = -1
    if owns_name and shm_name:
        _posix_shm_unlink(shm_name)
        state["owns_name"] = False


def _atexit_cleanup_all() -> None:
    for pool in list(_LIVE_POOLS):
        try:
            pool.close()
        except Exception:
            pass


atexit.register(_atexit_cleanup_all)


# ---------------------------------------------------------------------------
# Wire Codecs (`MQS`/`MKS` Solo & `MQB`/`MKB` Batched)
# ---------------------------------------------------------------------------

def parse_mqs_line(line: str) -> tuple[int, int, int] | None:
    """Parse `MQS <slot> <req_gen> <T>` -> `(slot, req_gen, window_t)` or `None`."""
    parts = line.strip().split()
    if len(parts) != 4 or parts[0] != "MQS":
        return None
    try:
        return (int(parts[1]), int(parts[2]), int(parts[3]))
    except ValueError:
        return None


def format_mks_line(slot: int, req_gen: int, seq: int) -> str:
    return f"MKS {int(slot)} {int(req_gen)} {int(seq)}\n"


def parse_mqb_line(line: str) -> tuple[int, list[tuple[int, int]]] | None:
    """Parse `MQB <gid> <n> <slot0>:<gen0> ...` -> `(gid, [(slot, req_gen), ...])` or `None`."""
    parts = line.strip().split()
    if len(parts) < 3 or parts[0] != "MQB":
        return None
    try:
        gid = int(parts[1])
        n = int(parts[2])
        if n != len(parts) - 3 or n < 0 or n > SHM_GRAMMAR_MASK_MAX_SLOTS_CAP:
            return None
        items: list[tuple[int, int]] = []
        for tok in parts[3:]:
            s_str, g_str = tok.split(":", 1)
            items.append((int(s_str), int(g_str)))
        return (gid, items)
    except ValueError:
        return None


def format_mkb_line(gid: int, slot_seqs: Sequence[tuple[int, int]]) -> str:
    body = " ".join(f"{int(s)}:{int(q)}" for s, q in slot_seqs)
    return f"MKB {int(gid)} {len(slot_seqs)} {body}\n" if body else f"MKB {int(gid)} 0\n"


# ---------------------------------------------------------------------------
# ShmGrammarMaskPool (POSIX shm / memfd / in-memory loopback for tests)
# ---------------------------------------------------------------------------

class ShmGrammarMaskPool:
    """Double-buffered, cacheline-split shared-memory grammar bitmask pool."""

    def __init__(
        self,
        *,
        buf: Any,
        max_slots: int,
        max_rows_per_slot: int,
        vocab_size: int,
        backend: str,
        fd: int = -1,
        shm_name: str | None = None,
        owns_name: bool = False,
        mm: mmap.mmap | None = None,
    ) -> None:
        self._buf = buf
        self._mm = mm
        self._fd = int(fd)
        self.shm_name = shm_name
        self.backend = backend
        self.max_slots = int(max_slots)
        self.max_rows_per_slot = int(max_rows_per_slot)
        self.vocab_size = int(vocab_size)
        self.raw_words_per_row = (self.vocab_size + 31) // 32
        self.words_per_row = aligned_words_per_row(self.vocab_size)
        self.row_stride_bytes = self.words_per_row * 4
        self.slab_offset = compute_slab_offset(self.max_slots)
        self.total_bytes = compute_total_bytes(self.max_slots, self.max_rows_per_slot, self.vocab_size)
        self._closed = False
        self._hdr_lock = threading.Lock()
        self._slot_locks = [threading.Lock() for _ in range(self.max_slots)]
        self._state = {"mm": mm, "fd": int(fd), "shm_name": shm_name, "owns_name": bool(owns_name)}
        self._finalizer = weakref.finalize(self, _cleanup_pool_resources, self._state)
        _LIVE_POOLS.add(self)

        # Pre-slice zero-copy NumPy int32 row views (or raw memoryview fallback when numpy unavailable).
        self._mv = memoryview(self._buf)
        np = _get_np()
        if np is not None:
            slab_mv = self._mv[self.slab_offset : self.total_bytes]
            self._np_slab = np.frombuffer(slab_mv, dtype=np.int32).reshape(
                self.max_slots, 2, self.max_rows_per_slot, self.words_per_row
            )
        else:
            self._np_slab = None

    @classmethod
    def _init_region_bytes(
        cls,
        buf: Any,
        *,
        max_slots: int,
        max_rows: int,
        vocab_size: int,
        hdr_flags: int = 0,
    ) -> None:
        words = aligned_words_per_row(vocab_size)
        stride = words * 4
        slab_off = compute_slab_offset(max_slots)
        total = compute_total_bytes(max_slots, max_rows, vocab_size)
        mv = memoryview(buf)
        mv[:slab_off] = b"\x00" * slab_off
        _HDR_CL0_STRUCT.pack_into(
            buf,
            0,
            SHM_GRAMMAR_MASK_MAGIC,
            SHM_GRAMMAR_MASK_VERSION,
            max_slots,
            max_rows,
            vocab_size,
            words,
            stride,
            SHM_GRAMMAR_MASK_HEADER_BYTES,
            slab_off,
            total,
            os.getpid() & 0xFFFFFFFF,
            0,
            hdr_flags,
            0,
        )
        # Initialize each slot's `active_buf = 1` so first publish toggles 1 -> 0.
        for s in range(max_slots):
            ctrl_off = SHM_GRAMMAR_MASK_HEADER_BYTES + s * SHM_GRAMMAR_MASK_SLOT_CTRL_BYTES
            _SLOT_CL0_STRUCT.pack_into(buf, ctrl_off, 0, 0, PHASE_FREE, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    @classmethod
    def create_in_memory(
        cls,
        *,
        max_slots: int = 8,
        max_rows: int = 8,
        vocab_size: int = SHM_GRAMMAR_MASK_DEFAULT_VOCAB,
    ) -> "ShmGrammarMaskPool":
        """Create an in-memory ABI-identical pool (cross-platform unit testing, zero `/dev/shm`)."""
        slots = max(1, min(SHM_GRAMMAR_MASK_MAX_SLOTS_CAP, int(max_slots)))
        rows = max(1, min(SHM_GRAMMAR_MASK_MAX_ROWS_CAP, int(max_rows)))
        v = int(vocab_size) if vocab_size > 0 else SHM_GRAMMAR_MASK_DEFAULT_VOCAB
        total = compute_total_bytes(slots, rows, v)
        raw = bytearray(total)
        cls._init_region_bytes(raw, max_slots=slots, max_rows=rows, vocab_size=v, hdr_flags=0)
        return cls(
            buf=raw,
            max_slots=slots,
            max_rows_per_slot=rows,
            vocab_size=v,
            backend="memory",
        )

    @classmethod
    def try_create(
        cls,
        *,
        max_slots: int | None = None,
        max_rows: int | None = None,
        vocab_size: int = SHM_GRAMMAR_MASK_DEFAULT_VOCAB,
        backend: str = "shm",
        allow_memfd_fallback: bool = True,
    ) -> "ShmGrammarMaskPool | None":
        """Fail-closed POSIX shared-memory pool creation (`None` on Windows or OS failure)."""
        if not shm_grammar_mask_supported():
            return None
        slots = max(1, min(SHM_GRAMMAR_MASK_MAX_SLOTS_CAP, int(max_slots or shm_grammar_mask_max_slots())))
        rows = max(1, min(SHM_GRAMMAR_MASK_MAX_ROWS_CAP, int(max_rows or shm_grammar_mask_max_rows())))
        v = int(vocab_size) if vocab_size > 0 else SHM_GRAMMAR_MASK_DEFAULT_VOCAB
        total = compute_total_bytes(slots, rows, v)

        fd = -1
        shm_name: str | None = None
        owns_name = False
        hdr_flags = 0
        used_backend = "posix_shm"

        try:
            if backend == "memfd":
                fd = _create_memfd(inheritable=True)
                hdr_flags = HDR_FLAG_MEMFD_BACKED
                used_backend = "memfd"
            else:
                shm_name = f"/strata_gmask_{os.getpid()}_{secrets.token_hex(6)}"
                try:
                    fd = _posix_shm_open(shm_name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                    owns_name = True
                except OSError:
                    shm_name = None
                    if not allow_memfd_fallback:
                        return None
                    fd = _create_memfd(inheritable=True)
                    hdr_flags = HDR_FLAG_MEMFD_BACKED
                    used_backend = "memfd"
            os.ftruncate(fd, total)
            mm = mmap.mmap(fd, total, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            cls._init_region_bytes(mm, max_slots=slots, max_rows=rows, vocab_size=v, hdr_flags=hdr_flags)
            return cls(
                buf=mm,
                max_slots=slots,
                max_rows_per_slot=rows,
                vocab_size=v,
                backend=used_backend,
                fd=fd,
                shm_name=shm_name,
                owns_name=owns_name,
                mm=mm,
            )
        except Exception:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if owns_name and shm_name:
                _posix_shm_unlink(shm_name)
            return None

    def child_env_overrides(self) -> dict[str, str]:
        env_out = {
            "STRATA_SHM_GRAMMAR_MASK": "1",
            "STRATA_SHM_GRAMMAR_MASK_MAX_SLOTS": str(self.max_slots),
            "STRATA_SHM_GRAMMAR_MASK_MAX_ROWS": str(self.max_rows_per_slot),
        }
        if self.backend == "memfd" and self._fd >= 0:
            env_out["STRATA_SHM_GRAMMAR_MASK_FD"] = str(self._fd)
        elif self.shm_name:
            env_out["STRATA_SHM_GRAMMAR_MASK_NAME"] = self.shm_name
        return env_out

    def unlink(self) -> None:
        if self._state.get("owns_name") and self.shm_name:
            _posix_shm_unlink(self.shm_name)
            self._state["owns_name"] = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._np_slab = None
        try:
            self._mv.release()
        except Exception:
            pass
        if self._finalizer.alive:
            self._finalizer()
        else:
            _cleanup_pool_resources(self._state)

    def _slot_ctrl_offset(self, slot: int) -> int:
        if slot < 0 or slot >= self.max_slots:
            raise IndexError(f"slot {slot} out of range [0, {self.max_slots})")
        return SHM_GRAMMAR_MASK_HEADER_BYTES + slot * SHM_GRAMMAR_MASK_SLOT_CTRL_BYTES

    def _row_view(self, slot: int, buf_idx: int, row: int) -> Any:
        if self._np_slab is not None:
            return self._np_slab[slot, buf_idx, row]
        idx = (slot * 2 + buf_idx) * self.max_rows_per_slot + row
        off = self.slab_offset + idx * self.row_stride_bytes
        return self._mv[off : off + self.row_stride_bytes].cast("i")

    def read_engine_query(self, slot: int) -> tuple[int, list[int], int]:
        """Read engine-written CL1 `(engine_req_gen, draft_ids, engine_flags)` for `slot`."""
        off = self._slot_ctrl_offset(slot) + 64
        vals = _SLOT_CL1_STRUCT.unpack_from(self._buf, off)
        engine_req_gen = int(vals[1])
        draft_count = min(int(vals[2]), SHM_GRAMMAR_MASK_MAX_DRAFT_IDS)
        engine_flags = int(vals[3])
        drafts = [int(vals[4 + i]) for i in range(draft_count)]
        return (engine_req_gen, drafts, engine_flags)

    def write_engine_query(
        self,
        slot: int,
        req_gen: int,
        draft_ids: Sequence[int] = (),
        engine_flags: int = 0,
    ) -> None:
        """Write engine CL1 query fields (mirroring C++ `write_engine_query`, useful in tests)."""
        off = self._slot_ctrl_offset(slot) + 64
        cons_seq = struct.unpack_from("<Q", self._buf, off)[0]
        nd = min(len(draft_ids), SHM_GRAMMAR_MASK_MAX_DRAFT_IDS, max(0, self.max_rows_per_slot - 1))
        padded = [int(draft_ids[i]) if i < nd else 0 for i in range(SHM_GRAMMAR_MASK_MAX_DRAFT_IDS)]
        _SLOT_CL1_STRUCT.pack_into(self._buf, off, cons_seq, int(req_gen), nd, int(engine_flags), *padded)

    def can_write_slot(self, slot: int, *, strict_ack: bool = False) -> bool:
        """Check ping-pong overwrite guard (`consumed_seq >= published_seq` if strict, else delta <= 1)."""
        if self._closed:
            return False
        off = self._slot_ctrl_offset(slot)
        pub_seq = struct.unpack_from("<Q", self._buf, off)[0]
        cons_seq = struct.unpack_from("<Q", self._buf, off + 64)[0]
        if strict_ack:
            return cons_seq >= pub_seq
        return pub_seq <= cons_seq + 1

    def _zero_row_tail(self, slot: int, buf_idx: int, row: int) -> None:
        if self.raw_words_per_row >= self.words_per_row:
            return
        rv = self._row_view(slot, buf_idx, row)
        if self._np_slab is not None:
            rv[self.raw_words_per_row :] = 0
        else:
            mv = memoryview(rv).cast("B").cast("I")
            for wi in range(self.raw_words_per_row, len(mv)):
                mv[wi] = 0

    def begin_slot_write(self, slot: int, num_rows: int) -> tuple[int, list[Any]]:
        """Select inactive ping-pong buffer `active_buf ^ 1` and return zero-copy row views."""
        if self._closed:
            raise RuntimeError("ShmGrammarMaskPool is closed")
        off = self._slot_ctrl_offset(slot)
        pub_seq, _rg, _ph, _nr, active_buf, _nc = struct.unpack_from("<QQIIII", self._buf, off)
        cons_seq = struct.unpack_from("<Q", self._buf, off + 64)[0]
        if pub_seq > cons_seq + 1:
            raise RuntimeError(f"slot {slot} ping-pong overflow: published={pub_seq} consumed={cons_seq}")
        next_buf = (int(active_buf) ^ 1) & 1
        n = max(1, min(int(num_rows), self.max_rows_per_slot))
        views = [self._row_view(slot, next_buf, r) for r in range(n)]
        return (next_buf, views)

    def _commit_slot_meta(
        self,
        slot: int,
        req_gen: int,
        phase: int,
        num_rows: int,
        active_buf: int,
        cut_ids: Sequence[int] = (),
    ) -> int:
        off = self._slot_ctrl_offset(slot)
        prev_seq = struct.unpack_from("<Q", self._buf, off)[0]
        cons_seq = struct.unpack_from("<Q", self._buf, off + 64)[0]
        if prev_seq > cons_seq + 1:
            with self._hdr_lock:
                errs = struct.unpack_from("<Q", self._buf, 80)[0]
                struct.pack_into("<Q", self._buf, 80, errs + 1)
            raise RuntimeError(f"slot {slot} ping-pong overflow: published={prev_seq} consumed={cons_seq}")
        n_cut = min(len(cut_ids), SHM_GRAMMAR_MASK_MAX_CUT_IDS)
        cuts = [int(cut_ids[i]) if i < n_cut else 0 for i in range(SHM_GRAMMAR_MASK_MAX_CUT_IDS)]
        # Write payload metadata first, then stamp `published_seq` LAST.
        struct.pack_into(
            "<QIIII8i",
            self._buf,
            off + 8,
            int(req_gen),
            int(phase),
            int(num_rows),
            int(active_buf) & 1,
            n_cut,
            *cuts,
        )
        next_seq = int(prev_seq) + 1
        struct.pack_into("<Q", self._buf, off, next_seq)
        # Bump server_exchanges counter (CL1 offset 72) under lock for multi-thread accuracy.
        with self._hdr_lock:
            ex = struct.unpack_from("<Q", self._buf, 72)[0]
            struct.pack_into("<Q", self._buf, 72, ex + 1)
        return next_seq

    def commit_slot_masked(self, slot: int, req_gen: int, buf_idx: int, num_rows: int) -> int:
        n_rows = int(num_rows)
        if n_rows < 1 or n_rows > self.max_rows_per_slot:
            raise ValueError(f"invalid num_rows={num_rows}")
        if not self.can_write_slot(slot):
            off = self._slot_ctrl_offset(slot)
            pub_seq = struct.unpack_from("<Q", self._buf, off)[0]
            cons_seq = struct.unpack_from("<Q", self._buf, off + 64)[0]
            with self._hdr_lock:
                errs = struct.unpack_from("<Q", self._buf, 80)[0]
                struct.pack_into("<Q", self._buf, 80, errs + 1)
            raise RuntimeError(f"slot {slot} ping-pong overflow: published={pub_seq} consumed={cons_seq}")
        b_idx = int(buf_idx) & 1
        for r in range(n_rows):
            self._zero_row_tail(slot, b_idx, r)
        return self._commit_slot_meta(slot, req_gen, PHASE_MASKED, n_rows, b_idx)

    def publish_free(self, slot: int, req_gen: int) -> int:
        off = self._slot_ctrl_offset(slot)
        active_buf = struct.unpack_from("<I", self._buf, off + 24)[0]
        return self._commit_slot_meta(slot, req_gen, PHASE_FREE, 0, (int(active_buf) ^ 1) & 1)

    def publish_cut_only(self, slot: int, req_gen: int, cut_ids: Sequence[int]) -> int:
        off = self._slot_ctrl_offset(slot)
        active_buf = struct.unpack_from("<I", self._buf, off + 24)[0]
        return self._commit_slot_meta(
            slot, req_gen, PHASE_CUT_ONLY, 0, (int(active_buf) ^ 1) & 1, cut_ids=cut_ids
        )

    def publish_error(self, slot: int, req_gen: int) -> int:
        off = self._slot_ctrl_offset(slot)
        active_buf = struct.unpack_from("<I", self._buf, off + 24)[0]
        with self._hdr_lock:
            errs = struct.unpack_from("<Q", self._buf, 80)[0]
            struct.pack_into("<Q", self._buf, 80, errs + 1)
        return self._commit_slot_meta(slot, req_gen, PHASE_ERROR, 0, (int(active_buf) ^ 1) & 1)

    def acquire_slot_for_engine(
        self,
        slot: int,
        expected_req_gen: int,
        expected_seq: int,
    ) -> dict[str, Any]:
        """Mirror C++ `acquire_published_slot` fail-closed validation (used in cross-platform tests)."""
        off = self._slot_ctrl_offset(slot)
        vals = _SLOT_CL0_STRUCT.unpack_from(self._buf, off)
        pub_seq, req_gen, phase, num_rows, active_buf, n_cut = vals[:6]
        cuts = list(vals[6 : 6 + min(n_cut, SHM_GRAMMAR_MASK_MAX_CUT_IDS)])
        if pub_seq == 0 or pub_seq != expected_seq:
            raise ValueError(f"published_seq mismatch: got {pub_seq}, want {expected_seq}")
        if req_gen != expected_req_gen:
            drops = struct.unpack_from("<Q", self._buf, 144)[0]
            struct.pack_into("<Q", self._buf, 144, drops + 1)
            raise ValueError(f"stale req_gen dropped: got {req_gen}, want {expected_req_gen}")
        if active_buf not in (0, 1) or phase == PHASE_ERROR or phase > PHASE_ERROR:
            raise ValueError(f"invalid phase={phase} or active_buf={active_buf}")
        rows_words: list[list[int]] = []
        if phase == PHASE_MASKED:
            if num_rows < 1 or num_rows > self.max_rows_per_slot:
                raise ValueError(f"invalid num_rows={num_rows}")
            for r in range(num_rows):
                rv = self._row_view(slot, active_buf, r)
                mv_u32 = memoryview(rv).cast("B").cast("I")
                rows_words.append([int(mv_u32[i]) for i in range(self.words_per_row)])
        return {
            "seq": pub_seq,
            "req_gen": req_gen,
            "phase": phase,
            "num_rows": num_rows,
            "active_buf": active_buf,
            "cut_ids": cuts if phase == PHASE_CUT_ONLY else [],
            "rows_words": rows_words,
        }

    def ack_consumed(self, slot: int, seq: int) -> None:
        off = self._slot_ctrl_offset(slot) + 64
        struct.pack_into("<Q", self._buf, off, int(seq))


# ---------------------------------------------------------------------------
# 3-Tier Zero-Copy Parallel Dispatcher (BatchGrammarMatcher / ThreadPool / Cached)
# ---------------------------------------------------------------------------

class ParallelGrammarMaskDispatcher:
    """Multi-core parallel grammar bitmask publisher over a `ShmGrammarMaskPool`.

    Dispatches across 3 zero-copy tiers:
      - Tier 1: `xgrammar` `BatchGrammarMatcher.batch_fill_next_token_bitmask` for single-row
        uniform `XGrammar2MaskProvider` cohorts (GIL released in C++).
      - Tier 2: `ThreadPoolExecutor` across disjoint slots for multi-row speculative `MKN` or
        heterogeneous providers (zero lock contention; each slot writes strictly to its own SHM slice).
      - Tier 3: Pre-baked cached `bytes` memcpy (`JsonRootMaskProvider.fill_into_buffer`).
    """

    def __init__(
        self,
        pool: ShmGrammarMaskPool,
        *,
        max_threads: int | None = None,
        batch_matcher: Any = None,
    ) -> None:
        self.pool = pool
        self.max_threads = max(1, min(32, int(max_threads if max_threads is not None else shm_grammar_mask_threads(pool.max_slots))))
        self._batch_matcher = batch_matcher
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._exec_lock = threading.Lock()
        self._t1_scratch: Any = None
        self._t1_scratch_lock = threading.Lock()
        self.t1_scratch_allocs = 0
        self.tier1_batches = 0
        self.tier2_batches = 0

    def _acquire_t1_scratch(self, n_rows: int) -> Any:
        """Return a reusable `(n_rows, words_per_row)` int32 scratch view (zero per-step realloc)."""
        need = max(1, int(n_rows))
        cols = self.pool.words_per_row
        buf = self._t1_scratch
        if buf is None or buf.shape[0] < need or buf.shape[1] != cols:
            np = _get_np()
            cap = max(need, 8)
            buf = np.zeros((cap, cols), dtype=np.int32)
            self._t1_scratch = buf
            self.t1_scratch_allocs += 1
        view = buf[:need]
        view.fill(0)
        return view

    def _get_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        with self._exec_lock:
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self.max_threads,
                    thread_name_prefix="strata-gmask",
                )
            return self._executor

    def close(self) -> None:
        with self._exec_lock:
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=False)
                self._executor = None

    def answer_mqs(
        self,
        slot: int,
        req_gen: int,
        controller: Any,
        *,
        window_t: int = 1,
        supports_mkn: bool = True,
    ) -> str:
        """Handle one Phase-A solo `MQS <slot> <req_gen> <T>` and return `MKS <slot> <req_gen> <seq>\\n`."""
        eng_gen, drafts, _flags = self.pool.read_engine_query(slot)
        max_drafts = min(SHM_GRAMMAR_MASK_MAX_DRAFT_IDS, max(0, self.pool.max_rows_per_slot - 1))
        lim = min(max_drafts, max(0, int(window_t) - 1))
        eff_drafts = drafts[:lim] if (eng_gen == req_gen and lim > 0) else ()
        seq = controller.fill_shm_slot(
            self.pool, slot, req_gen, draft_ids=eff_drafts, supports_mkn=supports_mkn
        )
        return format_mks_line(slot, req_gen, seq)

    def answer_mqb(
        self,
        gid: int,
        slot_requests: Sequence[tuple[int, int, Any]],
        *,
        supports_mkn: bool = True,
    ) -> str:
        """Handle one Phase-B batched `MQB` across `N` active slots in parallel and return `MKB ...\\n`.

        `slot_requests` is a sequence of `(slot, req_gen, controller)`.
        """
        if not slot_requests:
            return format_mkb_line(gid, ())

        # Partition slots: check eligibility for Tier 1 `BatchGrammarMatcher` (single-row schema-active).
        tier1_items: list[tuple[int, int, Any, int, Any]] = []
        fallback_items: list[tuple[int, int, Any, Sequence[int]]] = []
        max_drafts = min(SHM_GRAMMAR_MASK_MAX_DRAFT_IDS, max(0, self.pool.max_rows_per_slot - 1))
        for slot, req_gen, ctrl in slot_requests:
            eng_gen, drafts, _flags = self.pool.read_engine_query(slot)
            eff_drafts = drafts[:max_drafts] if (supports_mkn and eng_gen == req_gen and max_drafts > 0) else ()
            prov = getattr(ctrl, "mask_provider", None)
            matcher = getattr(prov, "_matcher", None) if prov is not None else None
            if (
                self._batch_matcher is not None
                and getattr(ctrl, "schema_active", False)
                and not eff_drafts
                and matcher is not None
                and _get_np() is not None
            ):
                buf_idx, views = self.pool.begin_slot_write(slot, 1)
                tier1_items.append((slot, req_gen, ctrl, buf_idx, views[0]))
            else:
                fallback_items.append((slot, req_gen, ctrl, eff_drafts))

        seqs_by_slot: dict[int, int] = {}

        # Tier 1: Zero-copy BatchGrammarMatcher across uniform schema-active slots using reusable `_t1_scratch`!
        if tier1_items:
            self.tier1_batches += 1
            matchers = [item[2].mask_provider._matcher for item in tier1_items]
            n_t1 = len(tier1_items)
            with self._t1_scratch_lock:
                batch_buf = self._acquire_t1_scratch(n_t1)
                target_buf: Any = batch_buf
                try:
                    import torch  # type: ignore[import-not-found]
                    target_buf = torch.from_numpy(batch_buf)
                except Exception:
                    target_buf = batch_buf
                try:
                    self._batch_matcher.batch_fill_next_token_bitmask(matchers, target_buf)
                except TypeError:
                    self._batch_matcher.batch_fill_next_token_bitmask(matchers, batch_buf)
                for idx, (slot, req_gen, ctrl, buf_idx, dst_view) in enumerate(tier1_items):
                    ctrl.mq_count += 1
                    ctrl.mk_count += 1
                    dst_view[:] = batch_buf[idx]
                    nw = min(
                        int(getattr(ctrl.mask_provider, "n_words", self.pool.raw_words_per_row)),
                        self.pool.raw_words_per_row,
                    )
                    if nw < self.pool.words_per_row:
                        dst_view[nw:] = 0
                    seqs_by_slot[slot] = self.pool.commit_slot_masked(slot, req_gen, buf_idx, 1)

        # Tier 2 / Tier 3: Disjoint-slot ThreadPoolExecutor (multi-row speculative MKN or mixed controllers).
        if fallback_items:
            if len(fallback_items) == 1 or self.max_threads <= 1:
                for slot, req_gen, ctrl, eff_drafts in fallback_items:
                    seqs_by_slot[slot] = ctrl.fill_shm_slot(
                        self.pool, slot, req_gen, draft_ids=eff_drafts, supports_mkn=supports_mkn
                    )
            else:
                self.tier2_batches += 1
                ex = self._get_executor()

                def _run_one(item: tuple[int, int, Any, Sequence[int]]) -> tuple[int, int]:
                    sl, rg, ct, dr = item
                    sq = ct.fill_shm_slot(
                        self.pool, sl, rg, draft_ids=dr, supports_mkn=supports_mkn
                    )
                    return (sl, sq)

                futs = [ex.submit(_run_one, it) for it in fallback_items]
                for fut in futs:
                    sl, sq = fut.result()
                    seqs_by_slot[sl] = sq

        ordered = [(slot, seqs_by_slot[slot]) for slot, _rg, _ctrl in slot_requests]
        return format_mkb_line(gid, ordered)


# ---------------------------------------------------------------------------
# Sidecar Installation (`0` server.py hunks!)
# ---------------------------------------------------------------------------

def _refresh_env_settings(cfg: dict[str, Any] | None = None) -> None:
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k in (
            "STRATA_SHM_GRAMMAR_MASK",
            "STRATA_SHM_GRAMMAR_MASK_MAX_SLOTS",
            "STRATA_SHM_GRAMMAR_MASK_MAX_ROWS",
            "STRATA_SHM_GRAMMAR_MASK_THREADS",
        ):
            v = cfg["env"].get(k)
            if v is not None:
                os.environ.setdefault(k, str(v))
    if _SERVER_NS:
        _SERVER_NS["SHM_GRAMMAR_MASK"] = shm_grammar_mask_enabled()


def install(server_ns: dict[str, Any]) -> None:
    """Idempotently install opt-in SHM grammar mask pool hooks onto `serve.server` (0 server.py hunks)."""
    global _SERVER_NS
    if server_ns.get("_agx_shm_grammar_mask_installed"):
        _SERVER_NS = server_ns
        return
    _SERVER_NS = server_ns
    _refresh_env_settings()

    server_ns["ShmGrammarMaskPool"] = ShmGrammarMaskPool
    server_ns["ParallelGrammarMaskDispatcher"] = ParallelGrammarMaskDispatcher
    server_ns["_shm_grammar_mask_enabled"] = shm_grammar_mask_enabled
    server_ns["_shm_grammar_mask_supported"] = shm_grammar_mask_supported

    StrataEngine = server_ns.get("StrataEngine")
    if StrataEngine is not None:
        orig_init = StrataEngine.__init__
        orig_close = getattr(StrataEngine, "close", None)

        def _agx_shm_gmask_engine_init(self, *args, **kwargs):
            if not shm_grammar_mask_enabled() or not shm_grammar_mask_supported():
                return orig_init(self, *args, **kwargs)
            lazy = kwargs.get("lazy", args[5] if len(args) > 5 else False)
            if lazy:
                return orig_init(self, *args, **kwargs)

            # Close any prior pool/dispatcher cleanly when `StrataEngine.__init__` retries recursively.
            prev_disp = getattr(self, "_shm_grammar_mask_dispatcher", None)
            prev_pool = getattr(self, "_shm_grammar_mask_pool", None)
            self._shm_grammar_mask_dispatcher = None
            self._shm_grammar_mask_pool = None
            if prev_disp is not None:
                prev_disp.close()
            if prev_pool is not None:
                prev_pool.close()

            vocab_sz = int(kwargs.get("vocab_size", SHM_GRAMMAR_MASK_DEFAULT_VOCAB) or SHM_GRAMMAR_MASK_DEFAULT_VOCAB)
            pool = ShmGrammarMaskPool.try_create(
                max_slots=shm_grammar_mask_max_slots(),
                max_rows=shm_grammar_mask_max_rows(),
                vocab_size=vocab_sz,
                backend="shm",
                allow_memfd_fallback=False,
            )
            if pool is None:
                return orig_init(self, *args, **kwargs)

            args_list = list(args)
            orig_env = kwargs.get("env") if "env" in kwargs else (args_list[4] if len(args_list) > 4 else None)
            child_env = dict(os.environ if orig_env is None else orig_env)
            child_env.pop("STRATA_SHM_GRAMMAR_MASK_FD", None)
            child_env.pop("STRATA_SHM_GRAMMAR_MASK_NAME", None)
            child_env.update(pool.child_env_overrides())
            if "env" in kwargs or len(args_list) <= 4:
                kwargs["env"] = child_env
            else:
                args_list[4] = child_env

            disp = ParallelGrammarMaskDispatcher(pool)
            self._shm_grammar_mask_pool = pool
            self._shm_grammar_mask_dispatcher = disp
            try:
                ret = orig_init(self, *args_list, **kwargs)
            except Exception:
                if getattr(self, "_shm_grammar_mask_pool", None) is pool:
                    self._shm_grammar_mask_pool = None
                    self._shm_grammar_mask_dispatcher = None
                disp.close()
                pool.close()
                raise

            # If a recursive retry replaced this attempt's pool, close only our superseded local resources.
            if getattr(self, "_shm_grammar_mask_pool", None) is not pool:
                disp.close()
                pool.close()
                return ret

            # Unlink POSIX shm immediately if child attached, else fail closed cleanly.
            if getattr(self, "info", {}).get("shm_grammar_mask") == 1:
                pool.unlink()
            else:
                self._shm_grammar_mask_pool = None
                self._shm_grammar_mask_dispatcher = None
                disp.close()
                pool.close()
            return ret

        StrataEngine.__init__ = _agx_shm_gmask_engine_init

        if callable(orig_close):
            def _agx_shm_gmask_engine_close(self, *args, **kwargs):
                try:
                    return orig_close(self, *args, **kwargs)
                finally:
                    disp = getattr(self, "_shm_grammar_mask_dispatcher", None)
                    pool = getattr(self, "_shm_grammar_mask_pool", None)
                    self._shm_grammar_mask_dispatcher = None
                    self._shm_grammar_mask_pool = None
                    if disp is not None:
                        disp.close()
                    if pool is not None:
                        pool.close()

            StrataEngine.close = _agx_shm_gmask_engine_close

    server_ns["_agx_shm_grammar_mask_installed"] = True
