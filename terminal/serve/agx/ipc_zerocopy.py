"""Compact int32 token array helpers (`memoryview` slices), binary IPC (`GENB`/`BGENB`/`BGEND`), and
lock-free SPSC shared-memory token ring (`STRATA_SHM_TOKEN_RING=1`).

The C++ producer writes lock-free to POSIX `mmap` shared memory outside the Python GIL, and
`wait_for_data()` releases the GIL while blocked in kernel `eventfd`/`futex` wait; Python
`memoryview` + `struct.Struct.iter_unpack` batch draining and `slot_q` dispatch execute under the GIL.
"""
from __future__ import annotations

import array
import atexit
import collections
import ctypes
import errno as _errno
import mmap
import os
import platform
import queue
import select
import struct
import sys
import threading
import time
import weakref
import zlib
from typing import Any, Iterable, Sequence


def to_i32_array(seq: Any) -> array.array | None:
    """Return a 4-byte signed int32 array.array('i') for zero-copy memoryview prefix ops."""
    if seq is None or array.array("i").itemsize != 4:
        return None
    if isinstance(seq, array.array) and seq.typecode == "i":
        return seq
    try:
        return array.array("i", seq)
    except (OverflowError, TypeError, ValueError):
        return None


def pack_ids_i32(ids: Any) -> array.array | None:
    """Pack token IDs as little-endian int32 array for binary IPC."""
    if sys.byteorder != "little" or array.array("i").itemsize != 4:
        return None
    if isinstance(ids, array.array) and ids.typecode == "i":
        return ids
    try:
        return array.array("i", ids)
    except (TypeError, OverflowError, ValueError):
        return None


def bin_token_ipc_enabled() -> bool:
    return os.environ.get("STRATA_BIN_TOKEN_IPC", "0").strip() == "1"


def zero_copy_ids_enabled() -> bool:
    return (
        array.array("i").itemsize == 4
        and (os.environ.get("STRATA_BINARY_IPC", "0") == "1" or bin_token_ipc_enabled())
    )


def select_bin_ids(prompt: Any, cancel: Any):
    if isinstance(prompt, array.array) and prompt.typecode == "i":
        return prompt
    if not bin_token_ipc_enabled():
        return prompt
    pre = getattr(cancel, "_strata_prompt_arr", None)
    if pre is not None and isinstance(pre, array.array) and pre.typecode == "i" and len(pre) == len(prompt):
        return pre
    return prompt


def append_tokens(seq: Any, *tails: Any):
    if isinstance(seq, array.array) and seq.typecode == "i":
        out = array.array("i", seq)
        for tail in tails:
            if tail:
                out.extend(tail)
        return out
    out = list(seq)
    for tail in tails:
        if tail:
            out.extend(tail)
    return out


def concat_i32_prefix(prefix: Any, cut_n: int, suffix: Any):
    if isinstance(prefix, array.array) and prefix.typecode == "i":
        out = prefix[:cut_n]
        if suffix:
            out.extend(suffix)
        return out
    if isinstance(suffix, array.array) and suffix.typecode == "i" and array.array("i").itemsize == 4:
        arr = to_i32_array(prefix[:cut_n])
        if arr is not None:
            if suffix:
                arr.extend(suffix)
            return arr
    return list(prefix[:cut_n]) + list(suffix)


def encode_marked_i32(tok: Any, text: str, **kwargs):
    if hasattr(tok, "encode_marked_array"):
        return tok.encode_marked_array(text, **kwargs)
    ids, marks = tok.encode_marked(text, **kwargs)
    arr = to_i32_array(ids)
    return (arr if arr is not None else ids), marks


def lcp_len_zero_copy(a: Any, b: Any, *, mv_a: memoryview | None = None, mv_b: memoryview | None = None) -> int:
    """O(log N) binary-search LCP via zero-copy memoryview(array('i'))[lo:mid]."""
    la = len(mv_a) if mv_a is not None else len(a)
    lb = len(mv_b) if mv_b is not None else len(b)
    lim = min(la, lb)
    if lim <= 0:
        return 0
    v0_a = mv_a[0] if mv_a is not None else a[0]
    v0_b = mv_b[0] if mv_b is not None else b[0]
    if v0_a != v0_b:
        return 0
    if mv_a is None:
        src_a = a if (isinstance(a, array.array) and a.typecode == "i") else (a[:lim] if la > lim else a)
        arr_a = to_i32_array(src_a)
        if arr_a is not None:
            mv_a = memoryview(arr_a)
    if mv_b is None:
        src_b = b if (isinstance(b, array.array) and b.typecode == "i") else (b[:lim] if lb > lim else b)
        arr_b = to_i32_array(src_b)
        if arr_b is not None:
            mv_b = memoryview(arr_b)
    if mv_a is not None and mv_b is not None:
        if mv_a[:lim] == mv_b[:lim]:
            return lim
        lo, hi = 1, lim - 1
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if mv_a[lo:mid] == mv_b[lo:mid]:
                lo = mid
            else:
                hi = mid - 1
        return lo
    pfx = 1
    while pfx < lim and a[pfx] == b[pfx]:
        pfx += 1
    return pfx


def prefix_eq_zero_copy(a: Any, b: Any, length: int, *, mv_a: memoryview | None = None, mv_b: memoryview | None = None) -> bool:
    """Zero-copy exact prefix equality on the first `length` tokens."""
    if length <= 0:
        return True
    la = len(mv_a) if mv_a is not None else len(a)
    lb = len(mv_b) if mv_b is not None else len(b)
    if la < length or lb < length:
        return False
    if (mv_a[0] if mv_a is not None else a[0]) != (mv_b[0] if mv_b is not None else b[0]):
        return False
    if (mv_a[length - 1] if mv_a is not None else a[length - 1]) != (mv_b[length - 1] if mv_b is not None else b[length - 1]):
        return False
    if mv_a is None:
        src_a = a if (isinstance(a, array.array) and a.typecode == "i") else (a[:length] if la > length else a)
        arr_a = to_i32_array(src_a)
        if arr_a is not None:
            mv_a = memoryview(arr_a)
    if mv_b is None:
        src_b = b if (isinstance(b, array.array) and b.typecode == "i") else (b[:length] if lb > length else b)
        arr_b = to_i32_array(src_b)
        if arr_b is not None:
            mv_b = memoryview(arr_b)
    if mv_a is not None and mv_b is not None:
        return mv_a[:length] == mv_b[:length]
    return list(a[:length]) == list(b[:length])


def prefix_crc32_zero_copy(seq: Any, length: int, *, mv: memoryview | None = None) -> int:
    """Zero-copy CRC32 matching C++ batch_crc32_prefix over the first `length` int32 tokens."""
    if length <= 0:
        return 0
    if mv is None:
        src = seq if (isinstance(seq, array.array) and seq.typecode == "i") else (seq[:length] if len(seq) > length else seq)
        arr = to_i32_array(src)
        if arr is not None:
            mv = memoryview(arr)
    if mv is not None:
        return int(zlib.crc32(mv[:length].cast("B")) & 0xFFFFFFFF)
    return int(zlib.crc32(array.array("i", seq[:length]).tobytes()) & 0xFFFFFFFF)


# =================================================================================================
# Lock-Free SPSC Shared-Memory Token Ring (`STRATA_SHM_TOKEN_RING=1`, default=0)
# Matches `engine/include/strata/agx/shm_token_ring.hpp` wire ABI bit-for-bit.
# =================================================================================================

SHM_MAGIC = 0x47525453  # "STRG" little-endian
SHM_VERSION = 1
SHM_HEADER_BYTES = 256
SHM_RECORD_BYTES = 24
SHM_DEFAULT_CAPACITY = 65536
SHM_MIN_CAPACITY = 64
SHM_MAX_CAPACITY = 1 << 20

SHM_FLAG_TOKEN = 1 << 0
SHM_FLAG_HAS_LOGPROB = 1 << 1
SHM_FLAG_EOS = 1 << 2
SHM_FLAG_SLOT_DONE = 1 << 3
SHM_FLAG_NONFINITE = 1 << 4
SHM_FLAG_FLUSH_HINT = 1 << 5
SHM_FLAG_BATCH_END = 1 << 6

SHM_HDR_HAS_EVENTFD = 1 << 0
SHM_HDR_MEMFD_BACKED = 1 << 1
SHM_HDR_FUTEX_WAKE = 1 << 2

# Compact 24 B record: (slot_id, tok_id, flags, logprob_f32, seq_no)
SHM_RECORD_STRUCT = struct.Struct("<iiIfQ")
SHM_HEADER_CL0_STRUCT = struct.Struct("<IIIIIIIIQI")

# Cacheline-isolated header offsets (bytes) and word indices into cast('Q') / cast('I') views.
SHM_HEAD_OFFSET = 64
SHM_PRODUCER_SEQ_OFFSET = 72
SHM_DROPPED_OFFSET = 80
SHM_PRODUCER_CLOSED_OFFSET = 88
SHM_PRODUCER_WAKE_COUNT_OFFSET = 92

SHM_TAIL_OFFSET = 128
SHM_CONSUMER_SLEEPING_OFFSET = 136
SHM_FUTEX_WORD_OFFSET = 140
SHM_CONSUMER_CLOSED_OFFSET = 144
SHM_CONSUMER_BATCHES_OFFSET = 152

SHM_BP_WAITS_OFFSET = 192
SHM_PROD_WRITTEN_OFFSET = 200
SHM_CONS_READ_OFFSET = 208

_U64_HEAD = SHM_HEAD_OFFSET // 8
_U64_PROD_SEQ = SHM_PRODUCER_SEQ_OFFSET // 8
_U64_DROPPED = SHM_DROPPED_OFFSET // 8
_U32_PROD_CLOSED = SHM_PRODUCER_CLOSED_OFFSET // 4
_U32_PROD_WAKES = SHM_PRODUCER_WAKE_COUNT_OFFSET // 4

_U64_TAIL = SHM_TAIL_OFFSET // 8
_U32_CONS_SLEEP = SHM_CONSUMER_SLEEPING_OFFSET // 4
_U32_FUTEX_WORD = SHM_FUTEX_WORD_OFFSET // 4
_U32_CONS_CLOSED = SHM_CONSUMER_CLOSED_OFFSET // 4
_U64_CONS_BATCHES = SHM_CONSUMER_BATCHES_OFFSET // 8

_U64_BP_WAITS = SHM_BP_WAITS_OFFSET // 8
_U64_PROD_WRITTEN = SHM_PROD_WRITTEN_OFFSET // 8
_U64_CONS_READ = SHM_CONS_READ_OFFSET // 8

_FUTEX_WAIT = 0
_FUTEX_WAKE = 1


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


def _detect_sys_futex() -> int | None:
    if not sys.platform.startswith("linux"):
        return None
    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64"):
        return 202
    if mach in ("aarch64", "arm64"):
        return 98
    return None


def _detect_sys_memfd_create() -> int | None:
    if not sys.platform.startswith("linux"):
        return None
    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64"):
        return 319
    if mach in ("aarch64", "arm64"):
        return 279
    return None


_SYS_FUTEX = _detect_sys_futex()
_SYS_MEMFD_CREATE = _detect_sys_memfd_create()
_POSIX_LIB_LOCK = threading.Lock()
_POSIX_SHM_OPEN = None
_POSIX_SHM_UNLINK = None
_LIBC_EVENTFD = None
_LIBC_SYSCALL = None
_POSIX_PROBED = False

_SHM_SEQ_LOCK = threading.Lock()
_SHM_SEQ_COUNTER = 0
_ACTIVE_SHM_LOCK = threading.Lock()
_ACTIVE_SHM_NAMES: set[str] = set()


def _probe_posix_rt() -> None:
    global _POSIX_SHM_OPEN, _POSIX_SHM_UNLINK, _LIBC_EVENTFD, _LIBC_SYSCALL, _POSIX_PROBED
    if _POSIX_PROBED:
        return
    with _POSIX_LIB_LOCK:
        if _POSIX_PROBED:
            return
        if sys.platform != "win32":
            for lib_name in (None, "librt.so.1", "libc.so.6"):
                try:
                    lib = ctypes.CDLL(lib_name, use_errno=True)
                except OSError:
                    continue
                if _LIBC_SYSCALL is None and hasattr(lib, "syscall"):
                    sc = lib.syscall
                    sc.restype = ctypes.c_long
                    _LIBC_SYSCALL = sc
                if _LIBC_EVENTFD is None and hasattr(lib, "eventfd"):
                    ef = lib.eventfd
                    ef.argtypes = [ctypes.c_uint, ctypes.c_int]
                    ef.restype = ctypes.c_int
                    _LIBC_EVENTFD = ef
                if _POSIX_SHM_OPEN is None and hasattr(lib, "shm_open") and hasattr(lib, "shm_unlink"):
                    so = lib.shm_open
                    so.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
                    so.restype = ctypes.c_int
                    su = lib.shm_unlink
                    su.argtypes = [ctypes.c_char_p]
                    su.restype = ctypes.c_int
                    _POSIX_SHM_OPEN = so
                    _POSIX_SHM_UNLINK = su
        _POSIX_PROBED = True


def _create_memfd(label: str = "strata_agx_tok_ring", inheritable: bool = False) -> int:
    if not sys.platform.startswith("linux"):
        raise OSError(_errno.ENOSYS, "memfd_create unsupported on this platform")
    mflags = 0 if inheritable else getattr(os, "MFD_CLOEXEC", 1)
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create(label, mflags)
        if inheritable:
            os.set_inheritable(fd, True)
        return fd
    _probe_posix_rt()
    if _LIBC_SYSCALL is not None and _SYS_MEMFD_CREATE is not None:
        ctypes.set_errno(0)
        fd = int(_LIBC_SYSCALL(ctypes.c_long(_SYS_MEMFD_CREATE), ctypes.c_char_p(label.encode("utf-8")), ctypes.c_uint(mflags)))
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), label)
        if inheritable:
            os.set_inheritable(fd, True)
        return fd
    raise OSError(_errno.ENOSYS, "memfd_create unavailable on this platform")


def _posix_shm_open(name: str, oflag: int, mode: int = 0o600) -> int:
    _probe_posix_rt()
    if _POSIX_SHM_OPEN is not None:
        ctypes.set_errno(0)
        fd = int(_POSIX_SHM_OPEN(name.encode("utf-8"), int(oflag), int(mode)))
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), name)
        return fd
    if sys.platform.startswith("linux") and name.startswith("/") and "/" not in name[1:]:
        return os.open("/dev/shm" + name, oflag, mode)
    raise OSError(_errno.ENOSYS, "shm_open unavailable on this platform", name)


def _posix_shm_unlink(name: str) -> bool:
    if not name or not name.startswith("/") or "/" in name[1:]:
        return False
    _probe_posix_rt()
    if _POSIX_SHM_UNLINK is not None:
        rc = int(_POSIX_SHM_UNLINK(name.encode("utf-8")))
        return rc == 0
    if sys.platform.startswith("linux"):
        try:
            os.unlink("/dev/shm" + name)
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return False
    return False


def _cleanup_all_active_shm() -> None:
    with _ACTIVE_SHM_LOCK:
        names = list(_ACTIVE_SHM_NAMES)
        _ACTIVE_SHM_NAMES.clear()
    for nm in names:
        try:
            _posix_shm_unlink(nm)
        except Exception:
            pass


atexit.register(_cleanup_all_active_shm)


def _finalize_shm_ring(name_box: list[str]) -> None:
    if name_box and name_box[0]:
        nm = name_box[0]
        name_box[0] = ""
        with _ACTIVE_SHM_LOCK:
            _ACTIVE_SHM_NAMES.discard(nm)
        try:
            _posix_shm_unlink(nm)
        except Exception:
            pass


def shm_token_ring_enabled() -> bool:
    """Opt-in lock-free SPSC shared-memory token IPC ring (`STRATA_SHM_TOKEN_RING=1`, default=0)."""
    return os.environ.get("STRATA_SHM_TOKEN_RING", "0").strip() == "1"


def shm_token_ring_supported() -> bool:
    """True when the host OS supports POSIX shared memory / memfd mmap IPC (False on Windows)."""
    return sys.platform != "win32" and sys.byteorder == "little"


def sanitize_shm_ring_capacity(requested: int | None = None) -> int:
    if requested is None or requested <= 0:
        return SHM_DEFAULT_CAPACITY
    if requested <= SHM_MIN_CAPACITY:
        return SHM_MIN_CAPACITY
    if requested >= SHM_MAX_CAPACITY:
        return SHM_MAX_CAPACITY
    if (requested & (requested - 1)) == 0:
        return int(requested)
    cap = SHM_MIN_CAPACITY
    while cap < requested and cap < SHM_MAX_CAPACITY:
        cap <<= 1
    return cap


def shm_token_ring_capacity() -> int:
    raw = os.environ.get("STRATA_SHM_TOKEN_RING_CAPACITY", "").strip()
    if not raw:
        return SHM_DEFAULT_CAPACITY
    try:
        return sanitize_shm_ring_capacity(int(raw))
    except ValueError:
        return SHM_DEFAULT_CAPACITY


def shm_ring_region_bytes(capacity: int) -> int:
    return SHM_HEADER_BYTES + int(capacity) * SHM_RECORD_BYTES


def _valid_shm_name(name: str) -> bool:
    return bool(name) and 2 <= len(name) <= 255 and name[0] == "/" and "/" not in name[1:] and "\x00" not in name


def _next_unique_shm_name(prefix: str = "strata_agx_tok") -> str:
    global _SHM_SEQ_COUNTER
    with _SHM_SEQ_LOCK:
        _SHM_SEQ_COUNTER += 1
        seq = _SHM_SEQ_COUNTER
    return f"/{prefix}_{os.getpid()}_{seq}_{int(time.monotonic_ns() & 0xFFFFF):x}"


def _create_eventfd(inheritable: bool = False) -> int:
    if not sys.platform.startswith("linux"):
        return -1
    flags = getattr(os, "EFD_NONBLOCK", 0o4000)
    if not inheritable:
        flags |= getattr(os, "EFD_CLOEXEC", 0o2000000)
    if hasattr(os, "eventfd"):
        try:
            fd = os.eventfd(0, flags)
            if inheritable:
                os.set_inheritable(fd, True)
            return fd
        except OSError:
            return -1
    _probe_posix_rt()
    if _LIBC_EVENTFD is not None:
        ctypes.set_errno(0)
        fd = int(_LIBC_EVENTFD(0, int(flags)))
        if fd >= 0:
            if inheritable:
                os.set_inheritable(fd, True)
            return fd
    return -1


class ShmTokenRing:
    """Lock-free SPSC shared-memory token ring matching `strata::agx::ShmTokenRing` ABI.

    Provides direct `mmap` `memoryview` + `struct.Struct('<iiIfQ').iter_unpack` batch draining
    with cacheline-isolated 64 B head/tail cursors, `eventfd` / `SYS_futex` adaptive wake
    (releasing the GIL during kernel wait; Python batch unpack executes under the GIL),
    `memfd_create` fallback, and guaranteed `/dev/shm` cleanup via `unlink()`, `close()`,
    `weakref.finalize`, and `atexit`.
    """

    def __init__(
        self,
        *,
        mm: mmap.mmap,
        shm_fd: int,
        capacity: int,
        backend: str,
        shm_name: str = "",
        owns_shm_name: bool = False,
        owns_shm_fd: bool = True,
        event_fd: int = -1,
        owns_event_fd: bool = False,
        as_producer: bool = False,
    ) -> None:
        self._mm: mmap.mmap | None = mm
        self._shm_fd = int(shm_fd)
        self._event_fd = int(event_fd)
        self._owns_shm_fd = bool(owns_shm_fd)
        self._owns_event_fd = bool(owns_event_fd)
        self._shm_name = shm_name
        self._name_box = [shm_name if owns_shm_name else ""]
        self._backend = backend
        self._capacity = int(capacity)
        self._mask = self._capacity - 1
        self._as_producer = bool(as_producer)
        self._closed = False

        self._mv: memoryview | None = memoryview(mm)
        self._mv_u64: memoryview | None = self._mv[:SHM_HEADER_BYTES].cast("Q")
        self._mv_u32: memoryview | None = self._mv[:SHM_HEADER_BYTES].cast("I")
        self._ring_mv: memoryview | None = self._mv[SHM_HEADER_BYTES : SHM_HEADER_BYTES + self._capacity * SHM_RECORD_BYTES]

        self._cached_head: int = int(self._mv_u64[_U64_HEAD])
        self._cached_tail: int = int(self._mv_u64[_U64_TAIL])
        self._next_seq: int = int(self._mv_u64[_U64_PROD_SEQ])

        # Full hardware memory barrier primitive (used ONLY on idle sleep transition, never hot path).
        self._barrier_lock = threading.Lock()
        self._wait_lock = threading.Lock()
        self._wait_cv = threading.Condition(self._wait_lock)
        self._active_waiters = 0
        self._futex_addr: int | None = None
        if _SYS_FUTEX is not None and _LIBC_SYSCALL is not None:
            try:
                buf_u32 = ctypes.c_uint32.from_buffer(mm, SHM_FUTEX_WORD_OFFSET)
                self._futex_ref = buf_u32
                self._futex_addr = ctypes.addressof(buf_u32)
            except (TypeError, ValueError):
                self._futex_ref = None
                self._futex_addr = None
        else:
            self._futex_ref = None

        self._poll = None
        if self._event_fd >= 0 and hasattr(select, "poll"):
            p = select.poll()
            p.register(self._event_fd, select.POLLIN)
            self._poll = p

        if owns_shm_name and shm_name:
            with _ACTIVE_SHM_LOCK:
                _ACTIVE_SHM_NAMES.add(shm_name)
        self._finalizer = weakref.finalize(self, _finalize_shm_ring, self._name_box)

    @classmethod
    def create(
        cls,
        capacity: int | None = None,
        *,
        name: str | None = None,
        backend: str = "auto",
        use_eventfd: bool = True,
        inheritable_fds: bool = False,
    ) -> "ShmTokenRing":
        """Create a new shared-memory ring (`backend='auto'` tries POSIX shm then `memfd_create`)."""
        if not shm_token_ring_supported():
            raise OSError(_errno.ENOSYS, "SHM token ring unsupported on this platform")

        cap = sanitize_shm_ring_capacity(capacity)
        total_bytes = shm_ring_region_bytes(cap)
        mode_l = (backend or "auto").strip().lower()
        if mode_l not in ("auto", "shm", "memfd"):
            raise ValueError(f"unsupported SHM ring backend: {backend!r}")

        shm_fd = -1
        shm_name = ""
        owns_shm_name = False
        chosen_backend = ""
        hdr_flags = SHM_HDR_FUTEX_WAKE if sys.platform.startswith("linux") else 0

        if mode_l in ("auto", "shm"):
            cand_name = name or _next_unique_shm_name()
            if not _valid_shm_name(cand_name):
                raise ValueError(f"invalid POSIX shm name: {cand_name!r}")
            oflags = os.O_CREAT | os.O_EXCL | os.O_RDWR
            if not inheritable_fds:
                oflags |= getattr(os, "O_CLOEXEC", 0)
            try:
                shm_fd = _posix_shm_open(cand_name, oflags, 0o600)
                if inheritable_fds:
                    os.set_inheritable(shm_fd, True)
                shm_name = cand_name
                owns_shm_name = True
                chosen_backend = "posix_shm"
            except OSError:
                if mode_l == "shm":
                    raise
                shm_fd = -1

        if shm_fd < 0 and mode_l in ("auto", "memfd"):
            shm_fd = _create_memfd("strata_agx_tok_ring", inheritable=inheritable_fds)
            chosen_backend = "memfd"
            hdr_flags |= SHM_HDR_MEMFD_BACKED

        efd = -1
        if use_eventfd:
            efd = _create_eventfd(inheritable=inheritable_fds)
            if efd >= 0:
                hdr_flags |= SHM_HDR_HAS_EVENTFD

        try:
            os.ftruncate(shm_fd, total_bytes)
            mm = mmap.mmap(shm_fd, total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        except Exception:
            if efd >= 0:
                try:
                    os.close(efd)
                except OSError:
                    pass
            try:
                os.close(shm_fd)
            except OSError:
                pass
            if owns_shm_name and shm_name:
                _posix_shm_unlink(shm_name)
            raise

        # Initialize 256 B cacheline-isolated control header.
        mm[:SHM_HEADER_BYTES] = b"\x00" * SHM_HEADER_BYTES
        SHM_HEADER_CL0_STRUCT.pack_into(
            mm,
            0,
            SHM_MAGIC,
            SHM_VERSION,
            cap,
            cap - 1,
            SHM_RECORD_BYTES,
            SHM_HEADER_BYTES,
            0,
            os.getpid(),
            time.monotonic_ns(),
            hdr_flags,
        )
        return cls(
            mm=mm,
            shm_fd=shm_fd,
            capacity=cap,
            backend=chosen_backend,
            shm_name=shm_name,
            owns_shm_name=owns_shm_name,
            owns_shm_fd=True,
            event_fd=efd,
            owns_event_fd=(efd >= 0),
            as_producer=False,
        )

    @classmethod
    def try_create(
        cls,
        capacity: int | None = None,
        *,
        name: str | None = None,
        backend: str = "auto",
        use_eventfd: bool = True,
        inheritable_fds: bool = False,
    ) -> "ShmTokenRing | None":
        """Fail-closed ring factory: returns None on Windows or any init failure."""
        if not shm_token_ring_supported():
            return None
        try:
            return cls.create(
                capacity,
                name=name,
                backend=backend,
                use_eventfd=use_eventfd,
                inheritable_fds=inheritable_fds,
            )
        except (OSError, ValueError):
            return None

    @classmethod
    def attach(
        cls,
        *,
        name: str | None = None,
        fd: int | None = None,
        event_fd: int = -1,
        as_producer: bool = False,
        take_fd_ownership: bool | None = None,
    ) -> "ShmTokenRing":
        """Attach to an existing POSIX shm or memfd ring and strictly validate header ABI."""
        if not shm_token_ring_supported():
            raise OSError(_errno.ENOSYS, "SHM token ring unsupported on this platform")
        if fd is None:
            if not name or not _valid_shm_name(name):
                raise ValueError(f"invalid POSIX shm name: {name!r}")
            oflags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
            shm_fd = _posix_shm_open(name, oflags, 0)
            owns_fd = True if take_fd_ownership is None else bool(take_fd_ownership)
            shm_name = name
        else:
            shm_fd = int(fd)
            if shm_fd < 0:
                raise ValueError("invalid shm fd")
            owns_fd = False if take_fd_ownership is None else bool(take_fd_ownership)
            shm_name = name or ""

        try:
            st = os.fstat(shm_fd)
            if st.st_size < SHM_HEADER_BYTES:
                raise ValueError("SHM ring backing file smaller than header")
            mm = mmap.mmap(shm_fd, st.st_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        except Exception:
            if owns_fd:
                try:
                    os.close(shm_fd)
                except OSError:
                    pass
            raise

        try:
            magic, version, cap, mask, rec_sz, hdr_sz, _ppid, _cpid, _cns, hflags = SHM_HEADER_CL0_STRUCT.unpack_from(mm, 0)
            if magic != SHM_MAGIC:
                raise ValueError(f"SHM ring magic mismatch: 0x{magic:08x}")
            if version != SHM_VERSION:
                raise ValueError(f"SHM ring version mismatch: {version}")
            if hdr_sz != SHM_HEADER_BYTES or rec_sz != SHM_RECORD_BYTES:
                raise ValueError(f"SHM ring ABI size mismatch: hdr={hdr_sz} rec={rec_sz}")
            if cap < SHM_MIN_CAPACITY or cap > SHM_MAX_CAPACITY or (cap & (cap - 1)) != 0 or mask != cap - 1:
                raise ValueError(f"SHM ring invalid capacity={cap} mask={mask}")
            if st.st_size < shm_ring_region_bytes(cap):
                raise ValueError("SHM ring backing file truncated")
            backend = "memfd" if (hflags & SHM_HDR_MEMFD_BACKED) else "posix_shm"
        except Exception:
            mm.close()
            if owns_fd:
                try:
                    os.close(shm_fd)
                except OSError:
                    pass
            raise

        return cls(
            mm=mm,
            shm_fd=shm_fd,
            capacity=cap,
            backend=backend,
            shm_name=shm_name,
            owns_shm_name=False,
            owns_shm_fd=owns_fd,
            event_fd=event_fd,
            owns_event_fd=False,
            as_producer=as_producer,
        )

    @property
    def is_open(self) -> bool:
        return not self._closed and self._mm is not None

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def shm_name(self) -> str:
        return self._shm_name

    @property
    def shm_fd(self) -> int:
        return self._shm_fd

    @property
    def event_fd(self) -> int:
        return self._event_fd

    @property
    def available(self) -> int:
        if self._closed or self._mv_u64 is None:
            return 0
        h = int(self._mv_u64[_U64_HEAD])
        t = int(self._mv_u64[_U64_TAIL])
        return max(0, h - t)

    @property
    def producer_closed(self) -> bool:
        return self._closed or self._mv_u32 is None or int(self._mv_u32[_U32_PROD_CLOSED]) != 0

    @property
    def consumer_closed(self) -> bool:
        return self._closed or self._mv_u32 is None or int(self._mv_u32[_U32_CONS_CLOSED]) != 0

    def stats(self) -> dict[str, int | str]:
        if self._closed or self._mv_u64 is None or self._mv_u32 is None:
            return {"open": 0, "backend": self._backend}
        return {
            "open": 1,
            "backend": self._backend,
            "capacity": self._capacity,
            "head": int(self._mv_u64[_U64_HEAD]),
            "tail": int(self._mv_u64[_U64_TAIL]),
            "producer_seq": int(self._mv_u64[_U64_PROD_SEQ]),
            "dropped_or_fallback": int(self._mv_u64[_U64_DROPPED]),
            "producer_wake_count": int(self._mv_u32[_U32_PROD_WAKES]),
            "consumer_batches": int(self._mv_u64[_U64_CONS_BATCHES]),
            "producer_backpressure_waits": int(self._mv_u64[_U64_BP_WAITS]),
            "producer_tokens_written": int(self._mv_u64[_U64_PROD_WRITTEN]),
            "consumer_tokens_read": int(self._mv_u64[_U64_CONS_READ]),
        }

    def child_env_overrides(self) -> dict[str, str]:
        """Environment variables to hand to child `strata-host` so it attaches to this ring."""
        env: dict[str, str] = {"STRATA_SHM_TOKEN_RING": "1"}
        if self._backend == "memfd" or not self._shm_name:
            env["STRATA_SHM_TOKEN_RING_FD"] = str(self._shm_fd)
        else:
            env["STRATA_SHM_TOKEN_RING_NAME"] = self._shm_name
        if self._event_fd >= 0:
            env["STRATA_SHM_TOKEN_RING_EVENTFD"] = str(self._event_fd)
        return env

    def pass_fds(self) -> tuple[int, ...]:
        fds: list[int] = []
        if self._backend == "memfd" and self._shm_fd >= 0:
            fds.append(self._shm_fd)
        if self._event_fd >= 0:
            fds.append(self._event_fd)
        return tuple(fds)

    def _memory_barrier(self) -> None:
        # Acquiring/releasing a pthread mutex issues a full hardware barrier (LOCK/DMB) on sleep transitions.
        self._barrier_lock.acquire()
        self._barrier_lock.release()

    _CLOSE_WAIT_TIMEOUT_S: float = 2.0

    def _wake_consumer_locked(self, *, force: bool = False, wake_all: bool = False) -> None:
        mv_u32 = self._mv_u32
        if (not force and self._closed) or mv_u32 is None:
            return
        event_fd = self._event_fd
        futex_addr = self._futex_addr
        try:
            mv_u32[_U32_PROD_WAKES] = (int(mv_u32[_U32_PROD_WAKES]) + 1) & 0xFFFFFFFF
            if event_fd >= 0:
                try:
                    os.write(event_fd, b"\x01\x00\x00\x00\x00\x00\x00\x00")
                except OSError:
                    pass
            if futex_addr is not None and _SYS_FUTEX is not None and _LIBC_SYSCALL is not None:
                mv_u32[_U32_FUTEX_WORD] = (int(mv_u32[_U32_FUTEX_WORD]) + 1) & 0xFFFFFFFF
                wake_n = 0x7FFFFFFF if wake_all else 1
                _LIBC_SYSCALL(
                    _SYS_FUTEX,
                    ctypes.c_void_p(futex_addr),
                    ctypes.c_int(_FUTEX_WAKE),
                    ctypes.c_int(wake_n),
                    None,
                    None,
                    0,
                )
        except (TypeError, ValueError, OSError):
            pass

    def _wake_consumer(self, *, force: bool = False, wake_all: bool = False) -> None:
        with self._wait_lock:
            self._wake_consumer_locked(force=force, wake_all=wake_all)

    def push(
        self,
        slot_id: int,
        tok_id: int,
        flags: int = SHM_FLAG_TOKEN,
        logprob_f32: float = 0.0,
        seq_no: int = 0,
        *,
        timeout_s: float = 5.0,
    ) -> bool:
        return self.push_batch(((slot_id, tok_id, flags, logprob_f32, seq_no),), timeout_s=timeout_s) == 1

    def push_batch(
        self,
        records: Sequence[tuple[int, int, int, float, int]],
        *,
        timeout_s: float = 5.0,
    ) -> int:
        """Push a batch of `(slot_id, tok_id, flags, logprob_f32, seq_no)` tuples into the ring."""
        if self._closed or self._mv_u64 is None or self._mv_u32 is None or self._ring_mv is None:
            return 0
        total = len(records)
        if total == 0:
            return 0
        mv_u64 = self._mv_u64
        mv_u32 = self._mv_u32
        ring_mv = self._ring_mv
        cap = self._capacity
        mask = self._mask
        pack_into = SHM_RECORD_STRUCT.pack_into

        written = 0
        head = int(mv_u64[_U64_HEAD])
        deadline = time.monotonic() + max(0.0, float(timeout_s))

        while written < total:
            free_slots = cap - (head - self._cached_tail)
            if free_slots <= 0:
                self._cached_tail = int(mv_u64[_U64_TAIL])
                free_slots = cap - (head - self._cached_tail)
            if free_slots <= 0:
                mv_u64[_U64_BP_WAITS] = int(mv_u64[_U64_BP_WAITS]) + 1
                while free_slots <= 0:
                    if int(mv_u32[_U32_CONS_CLOSED]) != 0 or time.monotonic() >= deadline:
                        mv_u64[_U64_DROPPED] = int(mv_u64[_U64_DROPPED]) + (total - written)
                        return written
                    time.sleep(0.0001)
                    self._cached_tail = int(mv_u64[_U64_TAIL])
                    free_slots = cap - (head - self._cached_tail)

            chunk = min(free_slots, total - written)
            for i in range(chunk):
                slot_id, tok_id, flags, lp, seq = records[written + i]
                if seq == 0:
                    self._next_seq += 1
                    seq = self._next_seq
                elif seq > self._next_seq:
                    self._next_seq = seq
                off = ((head + i) & mask) * SHM_RECORD_BYTES
                pack_into(ring_mv, off, slot_id, tok_id, flags, lp, seq)

            head += chunk
            written += chunk
            mv_u64[_U64_PROD_SEQ] = self._next_seq
            mv_u64[_U64_PROD_WRITTEN] = int(mv_u64[_U64_PROD_WRITTEN]) + chunk
            self._memory_barrier()
            mv_u64[_U64_HEAD] = head
            self._memory_barrier()
            if int(mv_u32[_U32_CONS_SLEEP]) != 0:
                self._wake_consumer()

        return written

    def drain_batch(self, max_items: int = 4096) -> list[tuple[int, int, int, float, int]]:
        """Zero-syscall batch drain directly from shared mmap via `memoryview` + `iter_unpack`."""
        if self._closed or self._mv_u64 is None or self._ring_mv is None or max_items <= 0:
            return []
        mv_u64 = self._mv_u64
        tail = int(mv_u64[_U64_TAIL])
        avail = self._cached_head - tail
        if avail <= 0:
            self._cached_head = int(mv_u64[_U64_HEAD])
            avail = self._cached_head - tail
            if avail <= 0:
                return []

        n = avail if avail < max_items else max_items
        cap = self._capacity
        start = tail & self._mask
        first = n if (start + n) <= cap else (cap - start)
        ring_mv = self._ring_mv
        iter_unpack = SHM_RECORD_STRUCT.iter_unpack

        byte_start = start * SHM_RECORD_BYTES
        byte_end = (start + first) * SHM_RECORD_BYTES
        out = list(iter_unpack(ring_mv[byte_start:byte_end]))
        if first < n:
            rem_bytes = (n - first) * SHM_RECORD_BYTES
            out.extend(iter_unpack(ring_mv[0:rem_bytes]))

        mv_u64[_U64_TAIL] = tail + n
        mv_u64[_U64_CONS_READ] = int(mv_u64[_U64_CONS_READ]) + n
        mv_u64[_U64_CONS_BATCHES] = int(mv_u64[_U64_CONS_BATCHES]) + 1
        return out

    def wait_for_data(
        self,
        *,
        spin_iters: int = 64,
        timeout_ms: float = 20.0,
    ) -> bool:
        """Non-popping adaptive spin + GIL-releasing kernel `eventfd`/`futex` wait.

        NEVER advances `tail` or mutates `_cached_head`, so a background pump thread can
        wait without holding `_drain_lock` and without racing with synchronous `drain_now()`.
        """
        with self._wait_lock:
            if self._closed or self._mv_u64 is None or self._mv_u32 is None:
                return False
            self._active_waiters += 1
            mv_u64 = self._mv_u64
            mv_u32 = self._mv_u32
            poll_obj = self._poll
            event_fd = self._event_fd
            futex_addr = self._futex_addr

        try:
            if int(mv_u64[_U64_HEAD]) != int(mv_u64[_U64_TAIL]):
                return True

            # Phase 1: short user-space spin to absorb active decode bursts with zero syscalls.
            for _ in range(max(0, int(spin_iters))):
                if int(mv_u64[_U64_HEAD]) != int(mv_u64[_U64_TAIL]):
                    return True
                if self._closed or int(mv_u32[_U32_PROD_CLOSED]) != 0 or int(mv_u32[_U32_CONS_CLOSED]) != 0:
                    return int(mv_u64[_U64_HEAD]) != int(mv_u64[_U64_TAIL])

            # Phase 2: Dekker sleep protocol (releases GIL during kernel wait).
            futex_epoch = int(mv_u32[_U32_FUTEX_WORD])
            mv_u32[_U32_CONS_SLEEP] = 1
            self._memory_barrier()

            if (
                self._closed
                or int(mv_u64[_U64_HEAD]) != int(mv_u64[_U64_TAIL])
                or int(mv_u32[_U32_PROD_CLOSED]) != 0
                or int(mv_u32[_U32_CONS_CLOSED]) != 0
            ):
                mv_u32[_U32_CONS_SLEEP] = 0
                return int(mv_u64[_U64_HEAD]) != int(mv_u64[_U64_TAIL])

            try:
                t_ms = max(0.0, float(timeout_ms))
                if poll_obj is not None and event_fd >= 0:
                    events = poll_obj.poll(t_ms)
                    if events:
                        try:
                            os.read(event_fd, 8)
                        except OSError:
                            pass
                elif futex_addr is not None and _SYS_FUTEX is not None and _LIBC_SYSCALL is not None:
                    sec = int(t_ms // 1000.0)
                    nsec = int((t_ms - sec * 1000.0) * 1_000_000.0)
                    ts = _Timespec(sec, nsec)
                    # ctypes releases the Python GIL for the entire FUTEX_WAIT kernel sleep!
                    _LIBC_SYSCALL(
                        _SYS_FUTEX,
                        ctypes.c_void_p(futex_addr),
                        ctypes.c_int(_FUTEX_WAIT),
                        ctypes.c_uint32(futex_epoch),
                        ctypes.byref(ts),
                        None,
                        0,
                    )
                elif t_ms > 0.0:
                    time.sleep(min(t_ms / 1000.0, 0.002))
            finally:
                mv_u32[_U32_CONS_SLEEP] = 0

            if self._closed:
                return False
            return int(mv_u64[_U64_HEAD]) != int(mv_u64[_U64_TAIL])
        finally:
            with self._wait_lock:
                self._active_waiters = max(0, self._active_waiters - 1)
                if self._active_waiters == 0:
                    self._wait_cv.notify_all()
                    if self._closed:
                        self._release_resources_locked()

    def drain_batch_wait(
        self,
        max_items: int = 4096,
        *,
        spin_iters: int = 64,
        timeout_ms: float = 20.0,
    ) -> list[tuple[int, int, int, float, int]]:
        """Adaptive spin + GIL-releasing kernel `eventfd`/`futex` wait batch drain."""
        batch = self.drain_batch(max_items)
        if batch or self._closed or self._mv_u64 is None or self._mv_u32 is None:
            return batch
        self.wait_for_data(spin_iters=spin_iters, timeout_ms=timeout_ms)
        return self.drain_batch(max_items)

    def mark_producer_closed(self) -> None:
        if self._closed or self._mv_u32 is None:
            return
        self._mv_u32[_U32_PROD_CLOSED] = 1
        self._memory_barrier()
        if int(self._mv_u32[_U32_CONS_SLEEP]) != 0:
            self._wake_consumer()

    def mark_consumer_closed(self) -> None:
        if self._closed or self._mv_u32 is None:
            return
        self._mv_u32[_U32_CONS_CLOSED] = 1

    def unlink(self) -> bool:
        """Idempotently unlink `/dev/shm/<name>` while keeping active mmap handles valid."""
        nm = self._name_box[0] if self._name_box else ""
        if not nm:
            return False
        self._name_box[0] = ""
        with _ACTIVE_SHM_LOCK:
            _ACTIVE_SHM_NAMES.discard(nm)
        return _posix_shm_unlink(nm)

    def _release_resources_locked(self) -> None:
        """Release memoryviews, mmap, and owned FDs while `_wait_lock` is held and `_active_waiters == 0`."""
        if self._active_waiters > 0:
            return
        self._futex_addr = None
        self._futex_ref = None
        self._poll = None

        for attr in ("_mv_u64", "_mv_u32", "_ring_mv", "_mv"):
            mv = getattr(self, attr, None)
            setattr(self, attr, None)
            if mv is not None:
                try:
                    mv.release()
                except Exception:
                    pass

        mm = self._mm
        self._mm = None
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass

        if self._owns_shm_fd and self._shm_fd >= 0:
            try:
                os.close(self._shm_fd)
            except OSError:
                pass
            self._shm_fd = -1
        if self._owns_event_fd and self._event_fd >= 0:
            try:
                os.close(self._event_fd)
            except OSError:
                pass
            self._event_fd = -1

    def close(self) -> None:
        with self._wait_lock:
            if self._closed:
                if self._active_waiters == 0:
                    self._release_resources_locked()
                return
            self._closed = True
            try:
                mv_u32 = self._mv_u32
                if mv_u32 is not None:
                    if self._as_producer:
                        mv_u32[_U32_PROD_CLOSED] = 1
                    else:
                        mv_u32[_U32_CONS_CLOSED] = 1
                    self._memory_barrier()
                self._wake_consumer_locked(force=True, wake_all=True)
            except Exception:
                pass

            # Wait for any in-flight `wait_for_data()` futex/eventfd sleep to exit BEFORE unmapping `mm`.
            deadline = time.monotonic() + float(getattr(self, "_CLOSE_WAIT_TIMEOUT_S", 2.0))
            while self._active_waiters > 0 and time.monotonic() < deadline:
                self._wake_consumer_locked(force=True, wake_all=True)
                self._wait_cv.wait(timeout=0.05)

            # Never release `_mv_u32`/`_mm` (or close owned fds) while `_active_waiters > 0`;
            # if a waiter is still blocked past `deadline`, the last exiting waiter runs teardown.
            if self._active_waiters == 0:
                self._release_resources_locked()

        self.unlink()

    def __enter__(self) -> "ShmTokenRing":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class _FastSlotQueue:
    """Lightweight `collections.deque` + `Event` slot queue avoiding `queue.Queue`'s per-token Condition overhead."""

    __slots__ = ("_dq", "_lock", "_ev")

    def __init__(self) -> None:
        self._dq: collections.deque[Any] = collections.deque()
        self._lock = threading.Lock()
        self._ev = threading.Event()

    def put(self, item: Any, *_args: Any, **_kwargs: Any) -> None:
        with self._lock:
            was_empty = not self._dq
            self._dq.append(item)
            if was_empty:
                self._ev.set()

    def get_nowait(self) -> Any:
        with self._lock:
            if not self._dq:
                raise queue.Empty
            item = self._dq.popleft()
            if not self._dq:
                self._ev.clear()
            return item

    def get(self, block: bool = True, timeout: float | None = None) -> Any:
        with self._lock:
            if self._dq:
                item = self._dq.popleft()
                if not self._dq:
                    self._ev.clear()
                return item
        if not block:
            raise queue.Empty
        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        while True:
            rem = None if deadline is None else max(0.0, deadline - time.monotonic())
            if deadline is not None and rem <= 0.0:
                with self._lock:
                    if self._dq:
                        item = self._dq.popleft()
                        if not self._dq:
                            self._ev.clear()
                        return item
                raise queue.Empty
            self._ev.wait(timeout=rem)
            with self._lock:
                if self._dq:
                    item = self._dq.popleft()
                    if not self._dq:
                        self._ev.clear()
                    return item
                self._ev.clear()

    def empty(self) -> bool:
        with self._lock:
            return not self._dq


class _BarrierSlotQueueProxy:
    """Thin proxy over a `StrataEngine.slot_q[b]` ensuring SHM tokens drain BEFORE `BDONE`/`None`."""

    __slots__ = ("_inner", "_bridge")

    def __init__(self, inner: Any, bridge: "ShmTokenPumpBridge") -> None:
        self._inner = inner
        self._bridge = bridge

    def put(self, item: Any, *args: Any, **kwargs: Any) -> None:
        if item is None or (isinstance(item, str) and item.startswith("BDONE ")):
            self._bridge.drain_now()
        self._inner.put(item, *args, **kwargs)

    def put_raw(self, item: Any) -> None:
        self._inner.put(item)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class ShmTokenPumpBridge:
    """Background Python drainer routing SHM ring batches into `StrataEngine.slot_q`.

    Releases the GIL only while blocked in `wait_for_data()` (kernel `eventfd`/`futex` wait);
    ring batch unpacking and `slot_q` dispatch run in Python under the GIL. Guarantees strict
    causal ordering with stdout `BDONE` lines via `drain_now()`. When `binary_dispatch=True`,
    pushes compact `int` / `tuple[int, ...]` batches per slot directly (eliminating per-token
    `f"BT {slot} {tok}\\n"` re-stringification and reducing queue lock acquisitions).
    """

    def __init__(
        self,
        ring: ShmTokenRing,
        slot_q: list[Any],
        slot_busy: list[bool],
        *,
        on_stale: Any = None,
        binary_dispatch: bool = False,
    ) -> None:
        self.ring = ring
        self._slot_q = slot_q
        self._slot_busy = slot_busy
        self._on_stale = on_stale
        self._binary_dispatch = bool(binary_dispatch)
        self._drain_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.tokens_dispatched = 0
        self.stale_dropped = 0

    def _dispatch_batch_locked(self, batch: list[tuple[int, int, int, float, int]]) -> int:
        if not batch:
            return 0
        sq = self._slot_q
        sb = self._slot_busy
        n_slots = len(sq)
        sent = 0
        if self._binary_dispatch:
            # Group per-slot int tokens so one queue lock/notify delivers up to 4-24 tokens at once.
            per_slot: dict[int, list[int]] = {}
            for slot_id, tok_id, flags, _lp, _seq in batch:
                if (flags & SHM_FLAG_TOKEN) == 0:
                    continue
                if 0 <= slot_id < n_slots:
                    if not sb[slot_id]:
                        self.stale_dropped += 1
                        if callable(self._on_stale):
                            self._on_stale(slot_id, tok_id)
                        continue
                    lst = per_slot.get(slot_id)
                    if lst is None:
                        per_slot[slot_id] = [tok_id]
                    else:
                        lst.append(tok_id)
                    sent += 1
            for slot_id, toks in per_slot.items():
                q = sq[slot_id]
                payload: int | tuple[int, ...] = toks[0] if len(toks) == 1 else tuple(toks)
                if isinstance(q, _BarrierSlotQueueProxy):
                    q.put_raw(payload)
                else:
                    q.put(payload)
            self.tokens_dispatched += sent
            return sent
        for slot_id, tok_id, flags, _lp, _seq in batch:
            if (flags & SHM_FLAG_TOKEN) == 0:
                continue
            if 0 <= slot_id < n_slots:
                if not sb[slot_id]:
                    self.stale_dropped += 1
                    if callable(self._on_stale):
                        self._on_stale(slot_id, tok_id)
                    continue
                q = sq[slot_id]
                line = f"BT {slot_id} {tok_id}\n"
                if isinstance(q, _BarrierSlotQueueProxy):
                    q.put_raw(line)
                else:
                    q.put(line)
                sent += 1
        self.tokens_dispatched += sent
        return sent

    def drain_now(self) -> int:
        """Synchronously drain all committed SHM tokens up to current `head` (BDONE barrier)."""
        total = 0
        with self._drain_lock:
            while self.ring.is_open:
                batch = self.ring.drain_batch(4096)
                if not batch:
                    break
                total += self._dispatch_batch_locked(batch)
        return total

    def start(self) -> "ShmTokenPumpBridge":
        t = threading.Thread(target=self._run, daemon=True, name="strata-shm-token-pump")
        self._thread = t
        t.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set() and self.ring.is_open:
            with self._drain_lock:
                batch = self.ring.drain_batch(4096)
                if batch:
                    self._dispatch_batch_locked(batch)
                    continue
            if self.ring.producer_closed and self.ring.available == 0:
                break
            # Sleep without advancing `tail` and without holding `_drain_lock` so
            # `drain_now()` (BDONE barrier) never blocks on sleep and never races on SPSC `tail`.
            self.ring.wait_for_data(spin_iters=64, timeout_ms=10.0)
        self.drain_now()

    def stop(self, *, close_ring: bool = True) -> None:
        self._stop.set()
        if self.ring.is_open:
            self.ring.mark_consumer_closed()
            self.ring._wake_consumer()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)
            if t.is_alive():
                self.ring._wake_consumer(force=True, wake_all=True)
                t.join(timeout=1.0)
        self.drain_now()
        if close_ring:
            self.ring.close()


_SERVER_NS: dict[str, Any] = {}


def _refresh_env_settings(cfg: dict | None = None) -> None:
    """Sync IPC env flags into the server namespace after `cfg['env']` propagation."""
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k in (
            "STRATA_BINARY_IPC",
            "STRATA_BIN_TOKEN_IPC",
            "STRATA_FAST_BINARY_PREFIX",
            "STRATA_SLOT_HELD_FAST_META",
            "STRATA_SHM_TOKEN_RING",
            "STRATA_SHM_TOKEN_RING_CAPACITY",
        ):
            if k in cfg["env"] and cfg["env"][k] is not None:
                os.environ.setdefault(k, str(cfg["env"][k]))
    ns = _SERVER_NS
    ns["BINARY_IPC"] = os.environ.get("STRATA_BINARY_IPC", "0").strip() == "1"
    ns["BIN_TOKEN_IPC"] = bin_token_ipc_enabled()
    ns["FAST_BINARY_PREFIX"] = os.environ.get("STRATA_FAST_BINARY_PREFIX", "0").strip() == "1"
    ns["SLOT_HELD_FAST_META"] = os.environ.get("STRATA_SLOT_HELD_FAST_META", "0").strip() == "1"
    ns["SHM_TOKEN_RING"] = shm_token_ring_enabled()


def install(server_ns: dict[str, Any]) -> None:
    """Install zero-copy token helpers, binary IPC methods, and opt-in SHM ring onto server namespace."""
    global _SERVER_NS
    _SERVER_NS = server_ns
    _refresh_env_settings()
    server_ns["_to_i32_array"] = to_i32_array
    server_ns["_pack_ids_i32"] = pack_ids_i32
    server_ns["_bin_token_ipc_enabled"] = bin_token_ipc_enabled
    server_ns["_zero_copy_ids_enabled"] = zero_copy_ids_enabled
    server_ns["_select_bin_ids"] = select_bin_ids
    server_ns["_append_tokens"] = append_tokens
    server_ns["_concat_i32_prefix"] = concat_i32_prefix
    server_ns["_encode_marked_i32"] = encode_marked_i32
    server_ns["_lcp_len_zero_copy"] = lcp_len_zero_copy
    server_ns["_prefix_eq_zero_copy"] = prefix_eq_zero_copy
    server_ns["_prefix_crc32_zero_copy"] = prefix_crc32_zero_copy
    server_ns["_shm_token_ring_enabled"] = shm_token_ring_enabled
    server_ns["_shm_token_ring_supported"] = shm_token_ring_supported
    server_ns["ShmTokenRing"] = ShmTokenRing
    server_ns["ShmTokenPumpBridge"] = ShmTokenPumpBridge

    StrataEngine = server_ns["StrataEngine"]
    EngineClosing = server_ns["EngineClosing"]
    btrace = server_ns.get("btrace", lambda *_a, **_kw: None)

    orig_engine_init = StrataEngine.__init__

    def _agx_shm_engine_init(self, *args, **kwargs):
        # Default OFF (STRATA_SHM_TOKEN_RING=0): direct passthrough (single env lookup at init).
        if not shm_token_ring_enabled():
            return orig_engine_init(self, *args, **kwargs)
        lazy = kwargs.get("lazy", args[5] if len(args) > 5 else False)
        if lazy:
            return orig_engine_init(self, *args, **kwargs)

        # Fail-closed ring creation (falls back cleanly to STRATA_BIN_TOKEN_IPC / text pipe on Windows or failure).
        ring = ShmTokenRing.try_create(
            capacity=shm_token_ring_capacity(),
            backend="shm",
            use_eventfd=False,  # server.py popen() uses POSIX shm + cross-process futex wake without pass_fds
        )
        if ring is None:
            return orig_engine_init(self, *args, **kwargs)

        # Inject child SHM ring env without mutating caller's dict.
        args_list = list(args)
        orig_env = kwargs.get("env") if "env" in kwargs else (args_list[4] if len(args_list) > 4 else None)
        child_env = dict(os.environ if orig_env is None else orig_env)
        child_env.update(ring.child_env_overrides())
        if "env" in kwargs or len(args_list) <= 4:
            kwargs["env"] = child_env
        else:
            args_list[4] = child_env

        ready_ev = threading.Event()

        def _shm_pump_wrapper():
            bridge = None
            try:
                try:
                    if getattr(self, "info", {}).get("shm_token_ring") == 1 and getattr(self, "slot_q", None):
                        # Both parent and child already mapped the shm object: unlink immediately (zero /dev/shm leak).
                        ring.unlink()
                        bridge = ShmTokenPumpBridge(
                            ring,
                            self.slot_q,
                            self.slot_busy,
                            on_stale=lambda b, tok: (
                                setattr(self, "stale_frames", getattr(self, "stale_frames", 0) + 1),
                                btrace("stale shm token dropped", f"slot={b} tok={tok}"),
                            ),
                            binary_dispatch=True,
                        )
                        for idx in range(len(self.slot_q)):
                            self.slot_q[idx] = _BarrierSlotQueueProxy(_FastSlotQueue(), bridge)
                        self._shm_token_bridge = bridge
                        bridge.start()
                    else:
                        # Child engine did not activate SHM ring -> fail closed cleanly to pipe.
                        ring.close()
                finally:
                    ready_ev.set()
                return type(self)._pump(self)
            finally:
                ready_ev.set()
                if bridge is not None:
                    bridge.stop(close_ring=True)
                    self._shm_token_bridge = None
                else:
                    ring.close()

        self._shm_token_ring = ring
        self._pump = _shm_pump_wrapper
        try:
            res = orig_engine_init(self, *args_list, **kwargs)
            ready_ev.wait(timeout=10.0)
            return res
        except Exception:
            ready_ev.set()
            ring.close()
            self._shm_token_ring = None
            if "_pump" in self.__dict__:
                del self.__dict__["_pump"]
            raise

    StrataEngine.__init__ = _agx_shm_engine_init

    def _send_bin(self, head: str, ids):
        n = len(ids)
        btrace("send_bin>", f"{head[:48]} n={n}")
        if isinstance(ids, memoryview):
            payload = ids.cast("B")
        elif isinstance(ids, array.array) and ids.typecode == "i":
            payload = memoryview(ids).cast("B")
        else:
            arr = array.array("i", ids)
            payload = memoryview(arr).cast("B")
        hdr = f"{head} bin={n}\n".encode("utf-8")
        try:
            with self.wlock:
                raw = self.proc.stdin.buffer
                raw.write(hdr)
                if n > 0:
                    raw.write(payload)
                raw.flush()
        except (OSError, AttributeError, ValueError):
            if getattr(self, "closing", False):
                raise EngineClosing("this instance is draining; retry against the next instance") from None
            raise self._engine_died() from None

    def _ensure_slot_held_crc(self, slot: int) -> list[tuple[int, int] | None]:
        n = max(1, int(getattr(self, "batch", 0) or 1), slot + 1)
        cache = self.__dict__.get("slot_held_crc")
        if cache is None:
            cache = [None] * n
            self.slot_held_crc = cache
        elif len(cache) < n:
            cache.extend([None] * (n - len(cache)))
        return cache

    def _ensure_slot_held_meta(self, slot: int) -> list[tuple[int, int, int, int] | None]:
        n = max(1, int(getattr(self, "batch", 0) or 1), slot + 1)
        cache = self.__dict__.get("slot_held_meta")
        if cache is None:
            cache = [None] * n
            self.slot_held_meta = cache
        elif len(cache) < n:
            cache.extend([None] * (n - len(cache)))
        return cache

    @staticmethod
    def _scan_last_turn_idx(tokens: list[int], turn_id: int, start_floor: int = 0, fallback: int = 0, end_ceil: int | None = None) -> int:
        if not tokens or turn_id < 0:
            return fallback
        hi = len(tokens) - 1 if end_ceil is None else min(len(tokens) - 1, int(end_ceil))
        lo = max(0, int(start_floor))
        for k in range(hi, lo - 1, -1):
            if tokens[k] == turn_id:
                return k
        return fallback

    def _ensure_slot_prompt(self, slot: int) -> list[list[int]]:
        n = max(1, int(getattr(self, "batch", 0) or 1), slot + 1)
        sp = self.__dict__.get("slot_prompt")
        if sp is None:
            sp = [[] for _ in range(n)]
            self.slot_prompt = sp
        elif len(sp) < n:
            sp.extend([[] for _ in range(n - len(sp))])
        return sp

    def _ensure_slot_held_arr(self, slot: int) -> list[tuple[object, array.array] | None]:
        n = max(1, int(getattr(self, "batch", 0) or 1), slot + 1)
        cache = self.__dict__.get("slot_held_arr")
        if cache is None:
            cache = [None] * n
            self.slot_held_arr = cache
        elif len(cache) < n:
            cache.extend([None] * (n - len(cache)))
        return cache

    def _get_slot_held_mv(self, slot: int, held_snap: list[int]) -> memoryview | None:
        if not held_snap:
            return None
        cache = self._ensure_slot_held_arr(slot)
        cached = cache[slot]
        if cached is not None and cached[0] is held_snap and len(cached[1]) == len(held_snap):
            return memoryview(cached[1])
        arr = to_i32_array(held_snap)
        if arr is None:
            return None
        cache[slot] = (held_snap, arr)
        return memoryview(arr)

    def _set_slot_held(
        self,
        slot: int,
        tokens: list[int],
        prev_len: int = 0,
        prev_crc: int | None = None,
        *,
        raw_crc: int | None = None,
        turn_k: int | None = None,
    ) -> None:
        self.slot_held[slot] = tokens
        crc_cache = self._ensure_slot_held_crc(slot)
        meta_cache = self._ensure_slot_held_meta(slot)
        arr_cache = self._ensure_slot_held_arr(slot)
        if not tokens:
            crc_cache[slot] = None
            meta_cache[slot] = None
            arr_cache[slot] = None
            return
        mv_tok = None
        if os.environ.get("STRATA_FAST_BINARY_PREFIX", "0").strip() == "1" or os.environ.get("STRATA_SLOT_HELD_FAST_META", "0").strip() == "1":
            arr = to_i32_array(tokens)
            if arr is not None:
                arr_cache[slot] = (tokens, arr)
                mv_tok = memoryview(arr)
            else:
                arr_cache[slot] = None
        else:
            arr_cache[slot] = None
        if os.environ.get("STRATA_SLOT_HELD_FAST_META", "0").strip() != "1":
            crc_cache[slot] = None
            meta_cache[slot] = None
            return
        n = len(tokens)
        p64 = 0
        if n >= 64:
            # Lightweight 64-token prefix fingerprint matching nvme_reaper.tokens_prefix64_hash64 when available
            try:
                from serve.nvme_reaper import tokens_prefix64_hash64
                p64 = tokens_prefix64_hash64(tokens)
            except Exception:
                p64 = 0
        if raw_crc is not None:
            h = int(raw_crc) & 0xFFFFFFFF
        elif (
            prev_crc is not None
            and 0 < prev_len <= n
            and mv_tok is not None
            and array.array("i").itemsize == 4
        ):
            # Incremental CRC32 over only the newly appended suffix tokens (O(delta) instead of O(N))!
            h = (
                int(prev_crc) & 0xFFFFFFFF
                if prev_len == n
                else (zlib.crc32(mv_tok.cast("B")[prev_len * 4 : n * 4], int(prev_crc) & 0xFFFFFFFF) & 0xFFFFFFFF)
            )
        else:
            h = prefix_crc32_zero_copy(tokens, n, mv=mv_tok)
        if turn_k is None:
            turn_id = getattr(self, "TURN_ID", -1)
            turn_k = _scan_last_turn_idx(tokens, turn_id) if turn_id >= 0 else 0
        crc_cache[slot] = (n, h, tokens)
        meta_cache[slot] = (n, p64, h, int(turn_k), tokens)

    def _get_slot_held_meta(self, slot: int, held_snap: list[int]) -> tuple[int, int, int, int]:
        n = len(held_snap)
        if n == 0:
            return (0, 0, 0, 0)
        cache = self._ensure_slot_held_meta(slot)
        cached = cache[slot]
        if isinstance(cached, tuple) and len(cached) >= 5 and cached[0] == n and cached[4] is held_snap:
            return (cached[0], cached[1], cached[2], cached[3])
        mv_tok = self._get_slot_held_mv(slot, held_snap)
        p64 = 0
        if n >= 64:
            try:
                from serve.nvme_reaper import tokens_prefix64_hash64
                p64 = tokens_prefix64_hash64(held_snap)
            except Exception:
                p64 = 0
        h = prefix_crc32_zero_copy(held_snap, n, mv=mv_tok)
        turn_id = getattr(self, "TURN_ID", -1)
        tk = _scan_last_turn_idx(held_snap, turn_id) if turn_id >= 0 else 0
        meta = (n, p64, h, tk)
        cache[slot] = (n, p64, h, tk, held_snap)
        self._ensure_slot_held_crc(slot)[slot] = (n, h, held_snap)
        return meta

    def _get_slot_held_crc(self, slot: int, held_snap: list[int]) -> int:
        n = len(held_snap)
        if n == 0:
            return 0
        if os.environ.get("STRATA_SLOT_HELD_FAST_META", "0").strip() == "1":
            return self._get_slot_held_meta(slot, held_snap)[2]
        cache = self._ensure_slot_held_crc(slot)
        cached = cache[slot]
        if isinstance(cached, tuple) and len(cached) >= 3 and cached[0] == n and cached[2] is held_snap:
            return cached[1]
        mv_tok = self._get_slot_held_mv(slot, held_snap)
        h = prefix_crc32_zero_copy(held_snap, n, mv=mv_tok)
        cache[slot] = (n, h, held_snap)
        return h

    def _agx_bdone_after_eos(self, slot: int, wait_s: float = 2.0, q=None):
        """Binary-dispatch-safe `_bdone_after_eos` (skips `int`/`tuple[int,...]` SHM token batches)."""
        if q is None and slot >= len(self.slot_q):
            return None
        q = self.slot_q[slot] if q is None else q
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            try:
                line = q.get(timeout=max(0.05, end - time.monotonic()))
            except queue.Empty:
                return None
            if line is None:
                return None
            if isinstance(line, str) and line.startswith("BDONE "):
                return line
        return None

    def _agx_release_slot_when_done(self, slot: int, stream: list[int] | None = None, born: int | None = None):
        """Binary-dispatch-safe `_release_slot_when_done` handling `int`, `tuple[int,...]`, and `str` frames."""
        if slot >= len(self.slot_q):
            return
        if born is not None and self.gen != born:
            return
        born = self.gen if born is None else born
        EngineDied = server_ns["EngineDied"]
        try:
            self._send(f"BSTOP {slot}")
        except EngineDied:
            pass
        q, busy, held = self.slot_q[slot], self.slot_busy, self.slot_held
        releasing, claims = self.slot_releasing, self.slot_claims
        if self.gen != born:
            return
        with self.slot_cv:
            releasing.add(slot)
            claims.discard(slot)

        def wait():
            end = time.monotonic() + self.QUARANTINE_S
            tail = list(stream or [])
            confirmed = False
            while time.monotonic() < end:
                try:
                    line = q.get(timeout=5.0)
                except queue.Empty:
                    if self.gen != born or not self.alive():
                        break
                    continue
                if line is None:
                    tail = []
                    break
                end = time.monotonic() + self.QUARANTINE_S
                if type(line) is int:
                    tail.append(line)
                elif type(line) is tuple:
                    tail.extend(line)
                elif isinstance(line, str):
                    if line.startswith("BT "):
                        try:
                            tail.append(int(line.split()[2]))
                        except (IndexError, ValueError):
                            tail = []
                    if line.startswith("BDONE "):
                        confirmed = True
                        if line.split()[3:4] == ["nonfinite"]:
                            tail = []
                        break
            if not confirmed:
                tail = []
                self._end_out_of_step(born, "the engine did not end a stopped batch slot (BSTOP) in time")
            new_held = tail[:-1] if stream and tail else []
            with self.slot_cv:
                if self.gen == born and self.slot_held is held:
                    if hasattr(self, "_set_slot_held"):
                        self._set_slot_held(slot, new_held)
                    else:
                        held[slot] = new_held
                elif slot < len(held):
                    held[slot] = new_held
                if slot < len(busy):
                    busy[slot] = False
                releasing.discard(slot)
                self.slot_cv.notify_all()

        threading.Thread(target=wait, daemon=True).start()

    StrataEngine._send_bin = _send_bin
    StrataEngine._ensure_slot_held_crc = _ensure_slot_held_crc
    StrataEngine._ensure_slot_held_meta = _ensure_slot_held_meta
    StrataEngine._scan_last_turn_idx = _scan_last_turn_idx
    StrataEngine._ensure_slot_prompt = _ensure_slot_prompt
    StrataEngine._ensure_slot_held_arr = _ensure_slot_held_arr
    StrataEngine._get_slot_held_mv = _get_slot_held_mv
    StrataEngine._set_slot_held = _set_slot_held
    StrataEngine._get_slot_held_meta = _get_slot_held_meta
    StrataEngine._get_slot_held_crc = _get_slot_held_crc
    StrataEngine._bdone_after_eos = _agx_bdone_after_eos
    StrataEngine._release_slot_when_done = _agx_release_slot_when_done
    server_ns["_FastSlotQueue"] = _FastSlotQueue
