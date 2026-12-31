"""Zero-copy POSIX shared-memory ring (`shm_open`/`/dev/shm` + Linux `memfd` fallback) and optional
same-GPU `cudaIpcMemHandle_t` descriptor coordination for `strata-vision -> strata-host` embedding
transport (`STRATA_VISION_SHM_IPC=1`, default OFF).

Binary ABI matches `engine/include/strata/agx/vision_shm_ipc.hpp` byte-for-byte:
  - 4096-byte ring header (`magic='SVR1'`, version=1, CRC32 over immutable bytes [0..64))
  - 256-byte cacheline-isolated per-slot descriptors (`magic='SVS1'`, atomic state/generation,
    disjoint C++ `readers_active` vs Python `owner_leases`, header + strided page-boundary CRC32,
    and optional same-GPU 64-byte `cudaIpcMemHandle_t` + PCI Bus ID metadata)
  - 4096-byte page-aligned slot payloads with 20-byte `SVE1` header at +44 and 64-byte aligned
    `float32[n_tokens][n_embd]` starting at +64.
"""
from __future__ import annotations

import atexit
import mmap
import os
from pathlib import Path
import secrets
import shutil
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any
import weakref
import zlib

# =================================================================================================
# 1. Binary ABI Constants (Bit-Exact Parity with `vision_shm_ipc.hpp`)
# =================================================================================================

RING_MAGIC = 0x53565231          # 'SVR1'
SLOT_MAGIC = 0x53565331          # 'SVS1'
SVE1_MAGIC = 0x31455653          # 'SVE1'
RING_VERSION = 1

RING_HEADER_BYTES = 4096
SLOT_DESC_BYTES = 256
PAGE_BYTES = 4096
SVE1_HEADER_BYTES = 20
PAYLOAD_SVE1_OFF = 44
PAYLOAD_FLOAT_OFF = 64
MAX_SLOTS = 128
DEFAULT_SLOTS = 16
DEFAULT_SLOT_MIB = 36
ZERO_DOWNSCALE_SLOT_MIB = 68
SAMPLE_STRIDE = 1 << 20          # 1 MiB
SAMPLE_CHUNK = 4096              # 4 KiB
STALE_WRITE_NS = 30 * 1_000_000_000
STALE_READ_NS = 60 * 1_000_000_000
STALE_READY_GRACE_NS = 5 * 1_000_000_000
EVICT_IDLE_GRACE_NS = 2_000_000_000

RING_FLAG_MEMFD = 1 << 0
RING_FLAG_CUDA_IPC = 1 << 1
RING_FLAG_FILE = 1 << 2

SLOT_FREE = 0
SLOT_WRITING = 1
SLOT_READY = 2
SLOT_RECLAIMING = 3

OWNER_CACHE_PINNED = 1 << 0
OWNER_STREAMING = 1 << 1
OWNER_STREAM_ABORTED = 1 << 2

SLOT_FLAG_HAS_SHM_PAYLOAD = 1 << 0
SLOT_FLAG_HAS_CUDA_IPC = 1 << 1
SLOT_FLAG_FULL_CRC32 = 1 << 2
SLOT_FLAG_CUDA_IPC_ONLY = 1 << 3

# Ring header static block [0..64):
# magic(I), version(I), num_slots(I), header_bytes(I), slot_stride(Q), total_bytes(Q),
# data_offset(Q), ring_uuid(Q), owner_pid(I), flags(I), created_ns(Q)
_RING_STATIC_STRUCT = struct.Struct("<IIIIQQQQIIQ")
assert _RING_STATIC_STRUCT.size == 64

# Slot control fields (cacheline 0 [0..44)):
# state(I), readers_active(I), generation(Q), writer_pid(I), owner_flags(I),
# updated_ns(Q), last_reader_pid(I), slot_idx(I), owner_leases(I)
_SLOT_CTRL_STRUCT = struct.Struct("<IIQIIQIII")
assert _SLOT_CTRL_STRUCT.size == 44

# Slot metadata [64..128):
# slot_magic(I), slot_flags(I), n_tokens(i), nx(i), ny(i), n_embd(i),
# payload_bytes(Q), payload_sample_crc32(I), header_crc32(I), payload_offset(Q), image_key_hex(16s)
_SLOT_META_STRUCT = struct.Struct("<IIiiiiQIIQ16s")
assert _SLOT_META_STRUCT.size == 64

# Slot CUDA IPC metadata [128..232):
# cuda_ipc_handle(64s), cuda_pci_bus_id(16s), cuda_byte_offset(Q), cuda_alloc_bytes(Q),
# cuda_device_ord(i), cuda_ipc_pid(I)
_SLOT_CUDA_STRUCT = struct.Struct("<64s16sQQiI")
assert _SLOT_CUDA_STRUCT.size == 104

_SVE1_HDR_STRUCT = struct.Struct("<5i")
_U32_STRUCT = struct.Struct("<I")
_U64_STRUCT = struct.Struct("<Q")

_SERVER_NS: dict[str, Any] = {}
_ACTIVE_RINGS: "weakref.WeakSet[VisionShmRing]" = weakref.WeakSet()
_DIR_TO_RING: dict[str, "VisionShmRing"] = {}
_DIR_RING_LOCK = threading.Lock()


# =================================================================================================
# 2. Environment Helpers, Hardware Guards & CRC32 (Bit-Exact with C++)
# =================================================================================================

def _truthy_env(name: str, env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    if env is not None:
        raw = env.get(name)
        if raw is None and isinstance(cfg_env, dict) and cfg_env.get(name) is not None:
            raw = str(cfg_env[name])
    elif isinstance(cfg_env, dict) and name in cfg_env and cfg_env[name] is not None:
        raw = str(cfg_env[name])
    else:
        raw = os.environ.get(name)
    if raw is None:
        return False
    return str(raw).strip().lower() in ("1", "true", "on", "yes")


def _int_env(
    name: str,
    default: int,
    *,
    lo: int,
    hi: int,
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> int:
    if env is not None:
        raw = env.get(name)
        if raw is None and isinstance(cfg_env, dict) and cfg_env.get(name) is not None:
            raw = str(cfg_env[name])
    elif isinstance(cfg_env, dict) and name in cfg_env and cfg_env[name] is not None:
        raw = str(cfg_env[name])
    else:
        raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(lo, min(hi, int(str(raw).strip())))
    except ValueError:
        return default


def vision_shm_ipc_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): zero-copy POSIX shared-memory vision embedding ring."""
    return _truthy_env("STRATA_VISION_SHM_IPC", env=env, cfg_env=cfg_env)


def vision_cuda_ipc_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): same-GPU `cudaIpcMemHandle_t` fast path (fail-closed to POSIX shm)."""
    return _truthy_env("STRATA_VISION_CUDA_IPC", env=env, cfg_env=cfg_env)


def vision_shm_full_crc_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): full-payload IEEE CRC32 instead of fast strided canary CRC32."""
    return _truthy_env("STRATA_VISION_SHM_FULL_CRC", env=env, cfg_env=cfg_env)


def vision_shm_slots(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> int:
    return _int_env("STRATA_VISION_SHM_SLOTS", DEFAULT_SLOTS, lo=4, hi=MAX_SLOTS, env=env, cfg_env=cfg_env)


def vision_shm_slot_mib(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> int:
    zero_ds = _truthy_env("STRATA_VISION_ZERO_DOWNSCALE", env=env, cfg_env=cfg_env)
    default_mib = ZERO_DOWNSCALE_SLOT_MIB if zero_ds else DEFAULT_SLOT_MIB
    return _int_env("STRATA_VISION_SHM_SLOT_MIB", default_mib, lo=4, hi=512, env=env, cfg_env=cfg_env)


def is_wsl2_dxg_present(dxg_path: str = "/dev/dxg") -> bool:
    """True under WSL2 where `/dev/dxg` exposes paravirtualized WDDM GPUs (CUDA IPC unsupported)."""
    if os.name == "nt":
        return False
    try:
        return os.path.exists(dxg_path)
    except OSError:
        return False


def cuda_ipc_same_gpu_allowed(
    cuda_ipc_opt_in: bool,
    wsl2_dxg_present: bool,
    producer_pci_bus_id: str,
    consumer_pci_bus_id: str,
) -> bool:
    """Pure fail-closed policy gate matching C++ `vision_cuda_ipc_same_gpu_allowed`."""
    if not cuda_ipc_opt_in or wsl2_dxg_present:
        return False
    p = (producer_pci_bus_id or "").strip().lower()
    c = (consumer_pci_bus_id or "").strip().lower()
    return bool(p and c and p == c)


def _align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        return pid == os.getpid()
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def compute_ring_header_crc32(buf: Any) -> int:
    mv = memoryview(buf)
    try:
        return int(zlib.crc32(mv[:64]) & 0xFFFFFFFF)
    finally:
        mv.release()


def compute_payload_crc32(payload_sve1: Any, payload_bytes: int | None = None, *, full_crc: bool = False) -> int:
    """Bit-exact parity with C++ `vision_shm_compute_payload_crc32`."""
    mv = memoryview(payload_sve1)
    try:
        n = len(mv) if payload_bytes is None else int(payload_bytes)
        if n <= 0:
            return 0
        if full_crc or n <= 2 * SAMPLE_CHUNK:
            return int(zlib.crc32(mv[:n]) & 0xFFFFFFFF)
        crc = zlib.crc32(mv[:SAMPLE_CHUNK], 0)
        off = SAMPLE_STRIDE
        while off + SAMPLE_CHUNK < n:
            crc = zlib.crc32(mv[off : off + SAMPLE_CHUNK], crc)
            off += SAMPLE_STRIDE
        mid = (n // 2) & ~3
        mid_len = min(SAMPLE_CHUNK, n - mid)
        crc = zlib.crc32(mv[mid : mid + mid_len], crc)
        tail_off = n - SAMPLE_CHUNK
        crc = zlib.crc32(mv[tail_off:n], crc)
        return int(crc & 0xFFFFFFFF)
    finally:
        mv.release()


def compute_slot_header_crc32(slot_buf: Any, generation: int) -> int:
    """Bit-exact parity with C++ `vision_shm_compute_slot_header_crc32`."""
    mv = memoryview(slot_buf)
    try:
        crc = zlib.crc32(mv[64:100], 0)
        crc = zlib.crc32(_U64_STRUCT.pack(generation), crc)
        crc = zlib.crc32(mv[104:128], crc)
        crc = zlib.crc32(mv[128:232], crc)
        return int(crc & 0xFFFFFFFF)
    finally:
        mv.release()


# =================================================================================================
# 3. Compact `shm://` URI Formatter & Parser
# =================================================================================================

def is_shm_uri(s: Any) -> bool:
    return isinstance(s, str) and s.startswith("shm://") and len(s) > 6


def format_slot_uri(ring_spec: str, slot_idx: int, generation: int) -> str:
    return f"shm://{ring_spec}:{int(slot_idx)}:{int(generation)}"


def format_batch_uri(refs: list["ShmSlotRef"]) -> str:
    if not refs:
        return ""
    parts: list[str] = []
    prev_ring: str | None = None
    for ref in refs:
        if prev_ring is None or ref.ring.ring_spec != prev_ring:
            parts.append(format_slot_uri(ref.ring.ring_spec, ref.slot_idx, ref.generation))
            prev_ring = ref.ring.ring_spec
        else:
            parts.append(f"{ref.slot_idx}:{ref.generation}")
    return ",".join(parts)


def parse_shm_uri(uri: str) -> list[tuple[str, int, int]]:
    if not is_shm_uri(uri):
        raise ValueError(f"not a shm:// URI: {uri!r}")
    out: list[tuple[str, int, int]] = []
    last_ring: str | None = None
    for item in uri.split(","):
        if not item:
            raise ValueError("empty slot entry in shm:// URI")
        if item.startswith("shm://"):
            tail = item[6:]
            c2 = tail.rfind(":")
            c1 = tail.rfind(":", 0, c2) if c2 > 0 else -1
            if c1 <= 0 or c2 <= c1 + 1:
                raise ValueError(f"malformed shm:// URI: {item!r}")
            ring_spec = tail[:c1]
            if not ring_spec.startswith(("memfd/", "file/")):
                ring_spec = ring_spec.lstrip("/")
            sidx = int(tail[c1 + 1 : c2])
            gen = int(tail[c2 + 1 :])
            if not ring_spec or sidx < 0 or sidx >= MAX_SLOTS or gen <= 0:
                raise ValueError(f"invalid slot/generation in shm:// URI: {item!r}")
            last_ring = ring_spec
            out.append((ring_spec, sidx, gen))
        else:
            if last_ring is None or ":" not in item:
                raise ValueError(f"malformed shorthand slot entry: {item!r}")
            s_str, g_str = item.split(":", 1)
            sidx, gen = int(s_str), int(g_str)
            if sidx < 0 or sidx >= MAX_SLOTS or gen <= 0:
                raise ValueError(f"invalid shorthand slot/generation: {item!r}")
            out.append((last_ring, sidx, gen))
    return out


# =================================================================================================
# 4. Lock-Free / Crash-Safe POSIX Shared-Memory Ring (`VisionShmRing`)
# =================================================================================================

def gc_orphan_shm_rings(shm_dir: str = "/dev/shm") -> int:
    """Unlink any `/dev/shm/sv_<dead_pid_hex>_*` rings left behind by crashed server processes."""
    if os.name == "nt":
        return 0
    root = Path(shm_dir)
    if not root.is_dir():
        return 0
    removed = 0
    try:
        entries = list(os.scandir(root))
    except OSError:
        return 0
    for ent in entries:
        name = ent.name
        if not name.startswith("sv_"):
            continue
        rest = name[3:]
        pid_hex, sep, _tail = rest.partition("_")
        if not sep or not pid_hex:
            continue
        try:
            owner_pid = int(pid_hex, 16)
        except ValueError:
            continue
        if owner_pid > 0 and not _pid_alive(owner_pid):
            try:
                os.unlink(ent.path)
                removed += 1
            except OSError:
                pass
    return removed


class AllocatedSlot:
    __slots__ = ("ring", "slot_idx", "generation", "uri", "write_lease_held")

    def __init__(
        self,
        ring: "VisionShmRing",
        slot_idx: int,
        generation: int,
        uri: str,
        *,
        write_lease_held: bool = False,
    ):
        self.ring = ring
        self.slot_idx = slot_idx
        self.generation = generation
        self.uri = uri
        self.write_lease_held = bool(write_lease_held)


class VisionShmRing:
    """Fixed-slot POSIX `/dev/shm` ring with Linux `memfd` fallback and explicit unlink-on-drop."""

    def __init__(
        self,
        *,
        num_slots: int = DEFAULT_SLOTS,
        slot_stride_bytes: int = DEFAULT_SLOT_MIB << 20,
        prefer_memfd: bool = False,
        shm_dir: str = "/dev/shm",
        fallback_dir: Path | None = None,
        cuda_ipc: bool = False,
        explicit_name: str | None = None,
    ):
        if num_slots < 1 or num_slots > MAX_SLOTS:
            raise ValueError(f"num_slots must be in [1, {MAX_SLOTS}], got {num_slots}")
        self._lock = threading.RLock()
        self._closed = False
        self.num_slots = int(num_slots)
        self.slot_stride = _align_up(max(int(slot_stride_bytes), 65536), PAGE_BYTES)
        self.header_bytes = _align_up(RING_HEADER_BYTES + self.num_slots * SLOT_DESC_BYTES, PAGE_BYTES)
        self.data_offset = self.header_bytes
        self.total_bytes = self.data_offset + self.num_slots * self.slot_stride
        self.backend = "unknown"
        self.ring_spec = ""
        self._backing_path: Path | None = None
        self._memfd: int | None = None
        self._mm: mmap.mmap | None = None
        self._is_owner = True
        self._alloc_cursor = 0
        self._cache_pin_counts: dict[tuple[int, int], int] = {}
        self._write_leases: set[tuple[int, int]] = set()
        self._slot_touch_ns: dict[tuple[int, int], int] = {}

        fd = -1
        rflags = 0
        if cuda_ipc and not is_wsl2_dxg_present():
            rflags |= RING_FLAG_CUDA_IPC

        # 1. Try POSIX `/dev/shm` first (direct `shm_open` ABI equivalent on Linux).
        if os.name != "nt" and not prefer_memfd:
            shm_root = Path(shm_dir)
            if shm_root.is_dir() and os.access(shm_root, os.W_OK):
                try:
                    free_b = shutil.disk_usage(shm_root).free
                except OSError:
                    free_b = 0
                if free_b >= self.total_bytes + (32 << 20):
                    name = explicit_name or f"sv_{os.getpid():x}_{secrets.token_hex(4)}"
                    path = shm_root / name
                    try:
                        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                        self._backing_path = path
                        self.ring_spec = name
                        self.backend = "posix_shm"
                    except OSError:
                        fd = -1

        # 2. Linux `memfd_create` fallback (unaffected by small Docker `/dev/shm` mounts).
        if fd < 0 and os.name != "nt" and hasattr(os, "memfd_create"):
            try:
                mfd_flags = getattr(os, "MFD_CLOEXEC", 0)
                fd = os.memfd_create("strata_vis_ring", mfd_flags)
                self._memfd = fd
                self.ring_spec = f"memfd/{os.getpid()}/{fd}"
                self.backend = "memfd"
                rflags |= RING_FLAG_MEMFD
            except OSError:
                fd = -1

        # 3. Portable file-backed mmap fallback (Windows or restricted containers).
        if fd < 0:
            base_dir = Path(fallback_dir) if fallback_dir is not None else Path(tempfile.gettempdir())
            base_dir.mkdir(parents=True, exist_ok=True)
            name = explicit_name or f"sv_{os.getpid():x}_{secrets.token_hex(4)}.ring"
            path = base_dir / name
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            self._backing_path = path
            self.ring_spec = f"file/{path}"
            self.backend = "file"
            rflags |= RING_FLAG_FILE

        try:
            os.ftruncate(fd, self.total_bytes)
            self._mm = mmap.mmap(fd, self.total_bytes, access=mmap.ACCESS_WRITE)
        except Exception:
            if self._memfd is None:
                os.close(fd)
            else:
                os.close(self._memfd)
                self._memfd = None
            self._unlink_backing()
            raise
        if self._memfd is None:
            os.close(fd)

        # Initialize ring header + slot table.
        self._mm[: self.header_bytes] = b"\x00" * self.header_bytes
        self.ring_uuid = (secrets.randbits(64) or 1)
        now_ns = time.monotonic_ns()
        _RING_STATIC_STRUCT.pack_into(
            self._mm,
            0,
            RING_MAGIC,
            RING_VERSION,
            self.num_slots,
            self.header_bytes,
            self.slot_stride,
            self.total_bytes,
            self.data_offset,
            self.ring_uuid,
            os.getpid(),
            rflags,
            now_ns,
        )
        hdr_crc = compute_ring_header_crc32(self._mm)
        _U32_STRUCT.pack_into(self._mm, 88, hdr_crc)

        for idx in range(self.num_slots):
            soff = self._slot_desc_off(idx)
            _U32_STRUCT.pack_into(self._mm, soff + 36, idx)
            _U64_STRUCT.pack_into(self._mm, soff + 104, self.data_offset + idx * self.slot_stride)

        _ACTIVE_RINGS.add(self)

    @classmethod
    def attach(cls, ring_spec: str, *, shm_dir: str = "/dev/shm") -> "VisionShmRing":
        """Attach to an existing ring created by another process (for tests & verification)."""
        obj = cls.__new__(cls)
        obj._lock = threading.RLock()
        obj._closed = False
        obj._is_owner = False
        obj._backing_path = None
        obj._memfd = None
        obj._mm = None
        obj._alloc_cursor = 0
        obj._cache_pin_counts = {}
        obj._write_leases = set()
        obj._slot_touch_ns = {}
        obj.ring_spec = ring_spec

        if ring_spec.startswith("memfd/"):
            _, pid_s, fd_s = ring_spec.split("/", 2)
            open_path = f"/proc/{int(pid_s)}/fd/{int(fd_s)}"
            obj.backend = "memfd"
        elif ring_spec.startswith("file/"):
            open_path = ring_spec[5:]
            obj.backend = "file"
        else:
            open_path = str(Path(shm_dir) / ring_spec.lstrip("/"))
            obj.backend = "posix_shm"

        fd = os.open(open_path, os.O_RDWR)
        try:
            size = os.fstat(fd).st_size
            if size < RING_HEADER_BYTES:
                raise ValueError("ring file smaller than header")
            mm = mmap.mmap(fd, size, access=mmap.ACCESS_WRITE)
        finally:
            os.close(fd)

        (
            magic,
            ver,
            num_slots,
            header_bytes,
            slot_stride,
            total_bytes,
            data_offset,
            ring_uuid,
            _owner_pid,
            _flags,
            _created_ns,
        ) = _RING_STATIC_STRUCT.unpack_from(mm, 0)
        hdr_crc = _U32_STRUCT.unpack_from(mm, 88)[0]
        if (
            magic != RING_MAGIC
            or ver != RING_VERSION
            or num_slots < 1
            or num_slots > MAX_SLOTS
            or hdr_crc != compute_ring_header_crc32(mm)
            or total_bytes > size
            or data_offset + num_slots * slot_stride > total_bytes
        ):
            mm.close()
            raise ValueError("vision shm ring header magic/CRC/bounds validation failed")

        obj._mm = mm
        obj.num_slots = int(num_slots)
        obj.header_bytes = int(header_bytes)
        obj.slot_stride = int(slot_stride)
        obj.total_bytes = int(total_bytes)
        obj.data_offset = int(data_offset)
        obj.ring_uuid = int(ring_uuid)
        return obj

    def _slot_desc_off(self, idx: int) -> int:
        return RING_HEADER_BYTES + int(idx) * SLOT_DESC_BYTES

    def _slot_payload_off(self, idx: int) -> int:
        return self.data_offset + int(idx) * self.slot_stride

    def _read_u32(self, off: int) -> int:
        return _U32_STRUCT.unpack_from(self._mm, off)[0]

    def _write_u32(self, off: int, val: int) -> None:
        _U32_STRUCT.pack_into(self._mm, off, int(val) & 0xFFFFFFFF)

    def _read_u64(self, off: int) -> int:
        return _U64_STRUCT.unpack_from(self._mm, off)[0]

    def _write_u64(self, off: int, val: int) -> None:
        _U64_STRUCT.pack_into(self._mm, off, int(val) & 0xFFFFFFFFFFFFFFFF)

    def slot_state(self, idx: int) -> dict[str, int]:
        with self._lock:
            if self._closed or self._mm is None:
                raise RuntimeError("vision shm ring is closed")
            soff = self._slot_desc_off(idx)
            st, ract, gen, wpid, oflags, upd, lrpid, sidx, oleases = _SLOT_CTRL_STRUCT.unpack_from(self._mm, soff)
            return {
                "state": st,
                "readers_active": ract,
                "generation": gen,
                "writer_pid": wpid,
                "owner_flags": oflags,
                "updated_ns": upd,
                "last_reader_pid": lrpid,
                "slot_idx": sidx,
                "owner_leases": oleases,
            }

    def gc_stale_slots(
        self,
        *,
        stale_write_ns: int = STALE_WRITE_NS,
        stale_read_ns: int = STALE_READ_NS,
        ready_grace_ns: int = STALE_READY_GRACE_NS,
    ) -> int:
        """Reclaim slots stuck by dead writers/readers or expired TTLs."""
        with self._lock:
            if self._closed or self._mm is None:
                return 0
            now = time.monotonic_ns()
            reclaimed = 0
            for idx in range(self.num_slots):
                soff = self._slot_desc_off(idx)
                st, ract, gen, wpid, oflags, upd, lrpid, _sidx, oleases = _SLOT_CTRL_STRUCT.unpack_from(self._mm, soff)
                if st == SLOT_WRITING:
                    dead_writer = wpid > 0 and not _pid_alive(wpid)
                    expired = now > upd and (now - upd) > stale_write_ns
                    if dead_writer or expired:
                        if ract > 0:
                            self._write_u32(soff + 20, oflags | OWNER_STREAM_ABORTED)
                            continue
                        self._cache_pin_counts.pop((idx, gen), None)
                        self._slot_touch_ns.pop((idx, gen), None)
                        self._write_leases.discard((idx, gen))
                        self._write_u32(soff + 0, SLOT_RECLAIMING)
                        self._write_u32(soff + 4, 0)
                        self._write_u32(soff + 16, 0)
                        self._write_u32(soff + 20, 0)
                        self._write_u32(soff + 40, 0)
                        self._write_u64(soff + 8, (gen + 1) or 1)
                        self._write_u64(soff + 24, now)
                        self._write_u32(soff + 0, SLOT_FREE)
                        reclaimed += 1
                elif st == SLOT_READY:
                    cleared_stale_reader = False
                    if ract > 0:
                        dead_reader = lrpid > 0 and not _pid_alive(lrpid)
                        expired = now > upd and (now - upd) > stale_read_ns
                        if dead_reader or expired:
                            self._write_u32(soff + 4, 0)
                            ract = 0
                            cleared_stale_reader = True
                    if ract == 0 and (oflags & OWNER_CACHE_PINNED) == 0 and oleases == 0:
                        ready_old_enough = cleared_stale_reader or ready_grace_ns <= 0 or (
                            upd > 0 and now >= upd and (now - upd) >= ready_grace_ns
                        )
                        if not ready_old_enough:
                            continue
                        self._write_u32(soff + 0, SLOT_RECLAIMING)
                        if self._read_u32(soff + 4) == 0:
                            self._cache_pin_counts.pop((idx, gen), None)
                            self._slot_touch_ns.pop((idx, gen), None)
                            self._write_leases.discard((idx, gen))
                            self._write_u64(soff + 8, (gen + 1) or 1)
                            self._write_u64(soff + 24, now)
                            self._write_u32(soff + 0, SLOT_FREE)
                            reclaimed += 1
                        else:
                            self._write_u32(soff + 0, SLOT_READY)
            return reclaimed

    def allocate_slot(
        self,
        *,
        run_gc_on_full: bool = True,
        hold_write_lease: bool = False,
    ) -> AllocatedSlot | None:
        with self._lock:
            if self._closed or self._mm is None:
                return None
            now = time.monotonic_ns()
            me = os.getpid()

            def _try_claim() -> AllocatedSlot | None:
                start = self._alloc_cursor
                self._alloc_cursor = (self._alloc_cursor + 1) % self.num_slots
                self._write_u64(64, self._alloc_cursor)
                for step in range(self.num_slots):
                    idx = (start + step) % self.num_slots
                    soff = self._slot_desc_off(idx)
                    st = self._read_u32(soff + 0)
                    if st != SLOT_FREE:
                        continue
                    if self._read_u32(soff + 4) != 0 or self._read_u32(soff + 40) != 0:
                        continue
                    gen = (self._read_u64(soff + 8) + 1) & 0xFFFFFFFFFFFFFFFF
                    if gen == 0:
                        gen = 1
                    self._write_u32(soff + 0, SLOT_WRITING)
                    self._write_u64(soff + 8, gen)
                    self._write_u32(soff + 16, me)
                    self._write_u32(soff + 20, 0)
                    self._write_u64(soff + 24, now)
                    self._write_u32(soff + 40, 1 if hold_write_lease else 0)
                    if hold_write_lease:
                        self._write_leases.add((idx, gen))
                    else:
                        self._write_leases.discard((idx, gen))
                    uri = format_slot_uri(self.ring_spec, idx, gen)
                    return AllocatedSlot(self, idx, gen, uri, write_lease_held=hold_write_lease)
                return None

            alloc = _try_claim()
            if alloc is not None:
                return alloc
            if run_gc_on_full and self.gc_stale_slots() > 0:
                return _try_claim()
            return None

    def write_slot(
        self,
        slot_idx: int,
        generation: int,
        float_bytes: bytes | bytearray | memoryview,
        n_tokens: int,
        nx: int,
        ny: int,
        n_embd: int,
        *,
        image_key_hex: str = "",
        full_crc: bool = False,
        cuda_ipc_handle: bytes | None = None,
        cuda_pci_bus_id: str = "",
    ) -> int:
        """Write exact SVE1 header + FP32 embedding bytes into a WRITING slot and publish READY."""
        with self._lock:
            if self._closed or self._mm is None:
                raise RuntimeError("vision shm ring is closed")
            if slot_idx < 0 or slot_idx >= self.num_slots:
                raise IndexError("slot_idx out of range")
            if n_tokens < 1 or nx < 1 or ny < 1 or nx * ny != n_tokens or n_embd < 1:
                raise ValueError("invalid embedding dimensions")
            expected_float_bytes = n_tokens * n_embd * 4
            mv_in = memoryview(float_bytes).cast("B")
            try:
                if len(mv_in) != expected_float_bytes:
                    raise ValueError(f"float_bytes len {len(mv_in)} != {expected_float_bytes}")
                if PAYLOAD_FLOAT_OFF + expected_float_bytes > self.slot_stride:
                    raise ValueError(
                        f"shm_slot_too_small: need {PAYLOAD_FLOAT_OFF + expected_float_bytes}, stride={self.slot_stride}"
                    )
                soff = self._slot_desc_off(slot_idx)
                if self._read_u32(soff + 0) != SLOT_WRITING or self._read_u64(soff + 8) != generation:
                    raise RuntimeError("slot not in WRITING state for expected generation")

                poff = self._slot_payload_off(slot_idx)
                sve1_off = poff + PAYLOAD_SVE1_OFF
                flt_off = poff + PAYLOAD_FLOAT_OFF
                payload_bytes = SVE1_HEADER_BYTES + expected_float_bytes

                _SVE1_HDR_STRUCT.pack_into(self._mm, sve1_off, SVE1_MAGIC, n_tokens, nx, ny, n_embd)
                self._mm[flt_off : flt_off + expected_float_bytes] = mv_in
            finally:
                mv_in.release()

            mm_mv = memoryview(self._mm)
            try:
                p_crc = compute_payload_crc32(mm_mv[sve1_off : sve1_off + payload_bytes], payload_bytes, full_crc=full_crc)
                sflags = SLOT_FLAG_HAS_SHM_PAYLOAD | (SLOT_FLAG_FULL_CRC32 if full_crc else 0)
                key_b = image_key_hex.encode("ascii", "ignore")[:15].ljust(16, b"\x00")
                _SLOT_META_STRUCT.pack_into(
                    self._mm,
                    soff + 64,
                    SLOT_MAGIC,
                    sflags,
                    n_tokens,
                    nx,
                    ny,
                    n_embd,
                    payload_bytes,
                    p_crc,
                    0,
                    poff,
                    key_b,
                )
                if cuda_ipc_handle and len(cuda_ipc_handle) == 64:
                    pci_b = cuda_pci_bus_id.encode("ascii", "ignore")[:15].ljust(16, b"\x00")
                    _SLOT_CUDA_STRUCT.pack_into(
                        self._mm, soff + 128, cuda_ipc_handle, pci_b, 0, expected_float_bytes, 0, os.getpid()
                    )
                    self._write_u32(soff + 68, sflags | SLOT_FLAG_HAS_CUDA_IPC)
                else:
                    self._mm[soff + 128 : soff + 232] = b"\x00" * 104
                h_crc = compute_slot_header_crc32(mm_mv[soff : soff + SLOT_DESC_BYTES], generation)
                self._write_u32(soff + 100, h_crc)
            finally:
                mm_mv.release()

            self._write_u64(soff + 24, time.monotonic_ns())
            self._write_u32(soff + 0, SLOT_READY)
            return payload_bytes

    def verify_slot_ready(self, slot_idx: int, generation: int, *, verify_payload_crc: bool = True) -> dict[str, Any]:
        with self._lock:
            if self._closed or self._mm is None:
                raise RuntimeError("vision shm ring is closed")
            if slot_idx < 0 or slot_idx >= self.num_slots:
                raise ValueError("slot_idx out of range")
            soff = self._slot_desc_off(slot_idx)
            if self._read_u32(soff + 0) != SLOT_READY or self._read_u64(soff + 8) != generation:
                raise ValueError("slot not READY or generation mismatch")
            (
                smagic,
                sflags,
                n_tokens,
                nx,
                ny,
                n_embd,
                payload_bytes,
                p_crc,
                h_crc,
                poff,
                key_b,
            ) = _SLOT_META_STRUCT.unpack_from(self._mm, soff + 64)
            if smagic != SLOT_MAGIC:
                raise ValueError("slot magic mismatch")
            mm_mv = memoryview(self._mm)
            try:
                if h_crc != compute_slot_header_crc32(mm_mv[soff : soff + SLOT_DESC_BYTES], generation):
                    raise ValueError("slot header CRC32 mismatch")
                expected_poff = self._slot_payload_off(slot_idx)
                expected_payload = SVE1_HEADER_BYTES + n_tokens * n_embd * 4
                if (
                    n_tokens < 1
                    or nx < 1
                    or ny < 1
                    or nx * ny != n_tokens
                    or n_embd < 1
                    or poff != expected_poff
                    or payload_bytes != expected_payload
                    or PAYLOAD_FLOAT_OFF + n_tokens * n_embd * 4 > self.slot_stride
                ):
                    raise ValueError("slot geometry or payload bounds invalid")
                sve1_off = poff + PAYLOAD_SVE1_OFF
                sm, sn, snx, sny, sd = _SVE1_HDR_STRUCT.unpack_from(self._mm, sve1_off)
                if sm != SVE1_MAGIC or sn != n_tokens or snx != nx or sny != ny or sd != n_embd:
                    raise ValueError("SVE1 header mismatch")
                if verify_payload_crc:
                    full_crc = bool(sflags & SLOT_FLAG_FULL_CRC32)
                    got_crc = compute_payload_crc32(
                        mm_mv[sve1_off : sve1_off + payload_bytes], payload_bytes, full_crc=full_crc
                    )
                    if got_crc != p_crc:
                        raise ValueError("slot payload CRC32 mismatch")
            finally:
                mm_mv.release()
            return {
                "slot_idx": slot_idx,
                "generation": generation,
                "n_tokens": n_tokens,
                "nx": nx,
                "ny": ny,
                "n_embd": n_embd,
                "payload_bytes": payload_bytes,
                "slot_flags": sflags,
                "image_key_hex": key_b.split(b"\x00", 1)[0].decode("ascii", "ignore"),
            }

    def read_sve1_bytes(self, slot_idx: int, generation: int) -> bytes:
        with self._lock:
            meta = self.verify_slot_ready(slot_idx, generation, verify_payload_crc=False)
            sve1_off = self._slot_payload_off(slot_idx) + PAYLOAD_SVE1_OFF
            return bytes(self._mm[sve1_off : sve1_off + meta["payload_bytes"]])

    def read_float_bytes(self, slot_idx: int, generation: int) -> bytes:
        with self._lock:
            meta = self.verify_slot_ready(slot_idx, generation, verify_payload_crc=False)
            flt_off = self._slot_payload_off(slot_idx) + PAYLOAD_FLOAT_OFF
            nbytes = meta["n_tokens"] * meta["n_embd"] * 4
            return bytes(self._mm[flt_off : flt_off + nbytes])

    def is_slot_valid(self, slot_idx: int, generation: int, *, allow_streaming: bool = False) -> bool:
        with self._lock:
            if self._closed or self._mm is None or slot_idx < 0 or slot_idx >= self.num_slots:
                return False
            soff = self._slot_desc_off(slot_idx)
            if self._read_u64(soff + 8) != generation:
                return False
            st = self._read_u32(soff + 0)
            if st == SLOT_READY:
                return True
            if allow_streaming and st == SLOT_WRITING:
                oflags = self._read_u32(soff + 20)
                return bool(oflags & OWNER_STREAMING) and not bool(oflags & OWNER_STREAM_ABORTED)
            return False

    def prepare_streaming_slot(
        self,
        slot_idx: int,
        generation: int,
        n_tokens: int,
        nx: int,
        ny: int,
        n_embd: int,
        *,
        image_key_hex: str = "",
    ) -> int:
        """Populate preview geometry and mark `OWNER_STREAMING` on a `WRITING` slot for streaming overlap."""
        with self._lock:
            if self._closed or self._mm is None:
                raise RuntimeError("vision shm ring is closed")
            if slot_idx < 0 or slot_idx >= self.num_slots:
                raise IndexError("slot_idx out of range")
            if n_tokens < 1 or nx < 1 or ny < 1 or nx * ny != n_tokens or n_embd < 1:
                raise ValueError("invalid streaming preview dimensions")
            float_bytes = int(n_tokens) * int(n_embd) * 4
            if PAYLOAD_FLOAT_OFF + float_bytes > self.slot_stride:
                raise ValueError(
                    f"shm_slot_too_small: need {PAYLOAD_FLOAT_OFF + float_bytes}, stride={self.slot_stride}"
                )
            soff = self._slot_desc_off(slot_idx)
            if self._read_u64(soff + 8) != generation:
                raise RuntimeError("streaming slot generation mismatch")
            st = self._read_u32(soff + 0)
            payload_bytes = SVE1_HEADER_BYTES + float_bytes
            if st == SLOT_READY:
                return payload_bytes
            if st != SLOT_WRITING:
                raise RuntimeError(f"streaming slot in unexpected state {st}")
            poff = self._slot_payload_off(slot_idx)
            key_b = image_key_hex.encode("ascii", "ignore")[:15].ljust(16, b"\x00")
            _SLOT_META_STRUCT.pack_into(
                self._mm,
                soff + 64,
                SLOT_MAGIC,
                0,
                int(n_tokens),
                int(nx),
                int(ny),
                int(n_embd),
                int(payload_bytes),
                0,
                0,
                int(poff),
                key_b,
            )
            oflags = (self._read_u32(soff + 20) | OWNER_STREAMING) & ~OWNER_STREAM_ABORTED
            self._write_u32(soff + 20, oflags)
            self._write_u64(soff + 24, time.monotonic_ns())
            return payload_bytes

    def mark_streaming_aborted(self, slot_idx: int, generation: int) -> None:
        """Signal abort to any C++ consumer waiting on a streaming slot."""
        with self._lock:
            if self._closed or self._mm is None or slot_idx < 0 or slot_idx >= self.num_slots:
                return
            soff = self._slot_desc_off(slot_idx)
            if self._read_u64(soff + 8) != generation:
                return
            oflags = self._read_u32(soff + 20) | OWNER_STREAM_ABORTED
            self._write_u32(soff + 20, oflags)

    def cache_pin_count(self, slot_idx: int, generation: int) -> int:
        with self._lock:
            return int(self._cache_pin_counts.get((int(slot_idx), int(generation)), 0))

    def slot_last_touch_ns(self, slot_idx: int, generation: int) -> int:
        with self._lock:
            return int(self._slot_touch_ns.get((int(slot_idx), int(generation)), 0))

    def pin_cache(
        self,
        slot_idx: int,
        generation: int,
        *,
        release_write_lease: bool = False,
    ) -> bool:
        with self._lock:
            if not self.is_slot_valid(slot_idx, generation):
                return False
            k = (int(slot_idx), int(generation))
            self._cache_pin_counts[k] = self._cache_pin_counts.get(k, 0) + 1
            soff = self._slot_desc_off(slot_idx)
            oflags = self._read_u32(soff + 20)
            self._write_u32(soff + 20, oflags | OWNER_CACHE_PINNED)
            self._slot_touch_ns[k] = time.monotonic_ns()
            if release_write_lease and k in self._write_leases:
                self._write_leases.discard(k)
                cur = self._read_u32(soff + 40)
                if cur > 0:
                    self._write_u32(soff + 40, cur - 1)
            return True

    def unpin_cache(self, slot_idx: int, generation: int) -> bool:
        with self._lock:
            if self._closed or self._mm is None or slot_idx < 0 or slot_idx >= self.num_slots:
                return False
            soff = self._slot_desc_off(slot_idx)
            k = (int(slot_idx), int(generation))
            if self._read_u64(soff + 8) != generation:
                self._cache_pin_counts.pop(k, None)
                self._slot_touch_ns.pop(k, None)
                self._write_leases.discard(k)
                return False
            cur = self._cache_pin_counts.get(k, 0)
            if cur > 1:
                self._cache_pin_counts[k] = cur - 1
                return False
            self._cache_pin_counts.pop(k, None)
            oflags = self._read_u32(soff + 20) & ~OWNER_CACHE_PINNED
            self._write_u32(soff + 20, oflags)
            return self._maybe_reclaim_locked(slot_idx, generation)

    def acquire_request_lease(self, slot_idx: int, generation: int, *, allow_streaming: bool = False) -> bool:
        with self._lock:
            if not self.is_slot_valid(slot_idx, generation, allow_streaming=allow_streaming):
                return False
            soff = self._slot_desc_off(slot_idx)
            self._write_u32(soff + 40, self._read_u32(soff + 40) + 1)
            return True

    def release_request_lease(self, slot_idx: int, generation: int) -> bool:
        with self._lock:
            if self._closed or self._mm is None or slot_idx < 0 or slot_idx >= self.num_slots:
                return False
            soff = self._slot_desc_off(slot_idx)
            if self._read_u64(soff + 8) != generation:
                return False
            cur = self._read_u32(soff + 40)
            self._write_u32(soff + 40, max(0, cur - 1))
            return self._maybe_reclaim_locked(slot_idx, generation)

    def release_aborted_write(
        self,
        slot_idx: int,
        generation: int,
        *,
        release_write_lease: bool = False,
    ) -> bool:
        with self._lock:
            if self._closed or self._mm is None or slot_idx < 0 or slot_idx >= self.num_slots:
                return False
            soff = self._slot_desc_off(slot_idx)
            if self._read_u64(soff + 8) != generation:
                return False
            st = self._read_u32(soff + 0)
            if st not in (SLOT_WRITING, SLOT_READY):
                return False
            k = (int(slot_idx), int(generation))
            oleases = self._read_u32(soff + 40)
            had_write_lease = k in self._write_leases
            if had_write_lease:
                self._write_leases.discard(k)
                if oleases > 0:
                    oleases -= 1
                    self._write_u32(soff + 40, oleases)
            if self._read_u32(soff + 4) != 0 or oleases != 0:
                if st == SLOT_WRITING:
                    self._write_u32(soff + 20, self._read_u32(soff + 20) | OWNER_STREAM_ABORTED)
                return False
            self._cache_pin_counts.pop(k, None)
            self._slot_touch_ns.pop(k, None)
            self._write_u32(soff + 0, SLOT_RECLAIMING)
            self._write_u32(soff + 20, 0)
            self._write_u32(soff + 16, 0)
            self._write_u32(soff + 40, 0)
            self._write_u64(soff + 8, ((generation + 1) & 0xFFFFFFFFFFFFFFFF) or 1)
            self._write_u64(soff + 24, time.monotonic_ns())
            self._write_u32(soff + 0, SLOT_FREE)
            return True

    def _maybe_reclaim_locked(self, slot_idx: int, generation: int) -> bool:
        soff = self._slot_desc_off(slot_idx)
        if self._read_u32(soff + 0) != SLOT_READY or self._read_u64(soff + 8) != generation:
            return False
        if (
            (self._read_u32(soff + 20) & OWNER_CACHE_PINNED) != 0
            or self._read_u32(soff + 40) != 0
            or self._read_u32(soff + 4) != 0
        ):
            return False
        self._write_u32(soff + 0, SLOT_RECLAIMING)
        if self._read_u32(soff + 4) != 0:
            self._write_u32(soff + 0, SLOT_READY)
            return False
        k = (int(slot_idx), int(generation))
        self._slot_touch_ns.pop(k, None)
        self._write_leases.discard(k)
        self._write_u64(soff + 8, ((generation + 1) & 0xFFFFFFFFFFFFFFFF) or 1)
        self._write_u32(soff + 16, 0)
        self._write_u64(soff + 24, time.monotonic_ns())
        self._write_u32(soff + 0, SLOT_FREE)
        return True

    def _unlink_backing(self) -> None:
        if self._backing_path is not None:
            try:
                self._backing_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._backing_path = None

    def close(self, *, unlink: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._mm is not None:
                try:
                    self._mm.close()
                except Exception:  # noqa: BLE001
                    pass
                self._mm = None
            if self._memfd is not None:
                try:
                    os.close(self._memfd)
                except OSError:
                    pass
                self._memfd = None
            if unlink and self._is_owner:
                self._unlink_backing()

    def __del__(self) -> None:
        try:
            self.close(unlink=True)
        except Exception:  # noqa: BLE001
            pass


def _atexit_cleanup_rings() -> None:
    for ring in list(_ACTIVE_RINGS):
        try:
            ring.close(unlink=True)
        except Exception:  # noqa: BLE001
            pass


atexit.register(_atexit_cleanup_rings)


# =================================================================================================
# 5. Zero-Copy Descriptor Objects (`ShmSlotRef` & `ShmBatchDescriptor`)
# =================================================================================================

class ShmSlotRef(os.PathLike):
    """Lightweight Path-compatible handle representing a single cached image slot in `VisionShmRing`."""

    is_shm = True

    def __init__(
        self,
        ring: VisionShmRing,
        slot_idx: int,
        generation: int,
        key: str,
        payload_bytes: int,
        n_tokens: int,
        *,
        streaming_pending: bool = False,
        stream_handle: Any = None,
    ):
        self.ring = ring
        self.slot_idx = int(slot_idx)
        self.generation = int(generation)
        self.key = str(key)
        self.payload_bytes = int(payload_bytes)
        self.n_tokens = int(n_tokens)
        self.streaming_pending = bool(streaming_pending)
        self.stream_handle = stream_handle
        self.uri = format_slot_uri(ring.ring_spec, self.slot_idx, self.generation)
        self.last_touch_ns = time.monotonic_ns()
        self._ref_lock = threading.Lock()
        self._unpinned = False

    def touch(self) -> None:
        now = time.monotonic_ns()
        self.last_touch_ns = now
        if isinstance(self.ring, VisionShmRing):
            with self.ring._lock:
                self.ring._slot_touch_ns[(self.slot_idx, self.generation)] = now

    def clone_for_key(self, new_key: str) -> "ShmSlotRef | None":
        """Acquire an independent cache-pin reference to the same valid SHM slot for another cache key."""
        if not self.ring.pin_cache(self.slot_idx, self.generation):
            return None
        return ShmSlotRef(
            self.ring,
            self.slot_idx,
            self.generation,
            new_key,
            self.payload_bytes,
            self.n_tokens,
        )

    @property
    def stem(self) -> str:
        return self.key

    @property
    def name(self) -> str:
        return f"{self.key}.sve"

    def stat(self) -> SimpleNamespace:
        return SimpleNamespace(st_size=self.payload_bytes)

    def exists(self) -> bool:
        return self.ring.is_slot_valid(self.slot_idx, self.generation, allow_streaming=self.streaming_pending)

    def read_bytes(self) -> bytes:
        return self.ring.read_sve1_bytes(self.slot_idx, self.generation)

    def unlink(self, missing_ok: bool = False) -> None:
        with self._ref_lock:
            if self._unpinned:
                return
            self._unpinned = True
        self.ring.unpin_cache(self.slot_idx, self.generation)

    def __fspath__(self) -> str:
        return self.uri

    def __str__(self) -> str:
        return self.uri

    def __repr__(self) -> str:
        return f"ShmSlotRef({self.uri!r}, tokens={self.n_tokens}, bytes={self.payload_bytes})"


class ShmBatchDescriptor(os.PathLike):
    """Request-scoped zero-copy descriptor replacing `combined_embeddings_path` + `write_temporary`."""

    is_shm = True

    def __init__(self, vision_dir: Path, nbytes: int, orig_combined_fn, orig_write_fn):
        self._vision_dir = Path(vision_dir)
        self._nbytes = int(nbytes)
        self._orig_combined_fn = orig_combined_fn
        self._orig_write_fn = orig_write_fn
        self._leased: list[ShmSlotRef] = []
        self._fallback_path: Path | None = None
        self._released = False
        self.uri = ""

    def bind_slots(self, slots: list[ShmSlotRef]) -> None:
        acquired: list[ShmSlotRef] = []
        try:
            for ref in slots:
                if not ref.ring.acquire_request_lease(
                    ref.slot_idx, ref.generation, allow_streaming=bool(getattr(ref, "streaming_pending", False))
                ):
                    raise RuntimeError(f"vision shm slot {ref.uri} no longer valid")
                acquired.append(ref)
        except Exception:
            for ref in acquired:
                ref.ring.release_request_lease(ref.slot_idx, ref.generation)
            raise
        self._leased = acquired
        self.uri = format_batch_uri(acquired)

    def materialize_to_file(self, parts: list[Any]) -> None:
        """Fallback materialization when any image in a request used legacy `.sve` files."""
        dest = self._orig_combined_fn(self._vision_dir, self._nbytes)
        self._fallback_path = dest
        self.uri = str(dest)
        if all(not isinstance(p, ShmSlotRef) for p in parts):
            self._orig_write_fn(dest, parts)
            return
        # Mixed SHM + file fallback: write contiguous SVE1 records to temporary file.
        tmp = dest.with_suffix(".tmp")
        with open(tmp, "wb") as out_f:
            for p in parts:
                if isinstance(p, ShmSlotRef):
                    out_f.write(p.read_bytes())
                else:
                    with open(p, "rb") as in_f:
                        shutil.copyfileobj(in_f, out_f, 1 << 20)
        os.replace(tmp, dest)

    def read_bytes(self) -> bytes:
        if self._fallback_path is not None:
            return self._fallback_path.read_bytes()
        return b"".join(ref.read_bytes() for ref in self._leased)

    def write_bytes(self, data: bytes) -> int:
        if self._fallback_path is None:
            self._fallback_path = self._orig_combined_fn(self._vision_dir, len(data))
            self.uri = str(self._fallback_path)
        return self._fallback_path.write_bytes(data)

    def stat(self) -> SimpleNamespace:
        if self._fallback_path is not None:
            return self._fallback_path.stat()
        return SimpleNamespace(st_size=sum(r.payload_bytes for r in self._leased))

    def unlink(self, missing_ok: bool = False) -> None:
        if self._released:
            return
        self._released = True
        handles_seen: set[int] = set()
        for ref in self._leased:
            sh = getattr(ref, "stream_handle", None)
            if sh is not None and id(sh) not in handles_seen:
                handles_seen.add(id(sh))
                try:
                    sh.finish_and_cleanup()
                except Exception:  # noqa: BLE001
                    pass
        for ref in self._leased:
            try:
                ref.ring.release_request_lease(ref.slot_idx, ref.generation)
            except Exception:  # noqa: BLE001
                pass
        self._leased.clear()
        if self._fallback_path is not None:
            self._fallback_path.unlink(missing_ok=missing_ok)

    def __fspath__(self) -> str:
        return self.uri

    def __str__(self) -> str:
        return self.uri

    def __repr__(self) -> str:
        return f"ShmBatchDescriptor({self.uri!r})"


# =================================================================================================
# 6. VisionPool / Vision Integration & Zero-Hunk `server.py` Sidecar Wiring
# =================================================================================================

def register_ring_for_dir(work_dir: Path, ring: VisionShmRing) -> None:
    with _DIR_RING_LOCK:
        _DIR_TO_RING[str(Path(work_dir))] = ring


def unregister_ring_for_dir(work_dir: Path, ring: VisionShmRing | None = None) -> None:
    with _DIR_RING_LOCK:
        k = str(Path(work_dir))
        if ring is None or _DIR_TO_RING.get(k) is ring:
            _DIR_TO_RING.pop(k, None)


def get_ring_for_dir(work_dir: Path) -> VisionShmRing | None:
    with _DIR_RING_LOCK:
        return _DIR_TO_RING.get(str(Path(work_dir)))


def create_ring_for_vision(
    work_dir: Path,
    *,
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> VisionShmRing | None:
    """Create & register a `VisionShmRing` when `STRATA_VISION_SHM_IPC=1`, else return None."""
    if not vision_shm_ipc_enabled(env=env, cfg_env=cfg_env):
        return None
    gc_orphan_shm_rings()
    ring = VisionShmRing(
        num_slots=vision_shm_slots(env=env, cfg_env=cfg_env),
        slot_stride_bytes=vision_shm_slot_mib(env=env, cfg_env=cfg_env) << 20,
        fallback_dir=work_dir,
        cuda_ipc=vision_cuda_ipc_enabled(env=env, cfg_env=cfg_env),
    )
    register_ring_for_dir(work_dir, ring)
    return ring


def _allocate_slot_for_write(ring: Any, *, run_gc_on_full: bool = True) -> Any:
    if isinstance(ring, VisionShmRing):
        return ring.allocate_slot(run_gc_on_full=run_gc_on_full, hold_write_lease=True)
    return ring.allocate_slot(run_gc_on_full=run_gc_on_full)


def _pin_cache_from_write(ring: Any, slot_idx: int, generation: int) -> bool:
    if isinstance(ring, VisionShmRing):
        return ring.pin_cache(slot_idx, generation, release_write_lease=True)
    res = ring.pin_cache(slot_idx, generation)
    return True if res is None else bool(res)


def _evict_one_idle_shm_locked(
    cache: dict[str, tuple[Any, int]],
    keep_strs: set[str],
    *,
    min_idle_ns: int = EVICT_IDLE_GRACE_NS,
) -> bool:
    now_ns = time.monotonic_ns() if min_idle_ns > 0 else 0
    for k in list(cache):
        ref = cache[k][0]
        if not isinstance(ref, ShmSlotRef):
            continue
        if str(ref) in keep_strs:
            continue
        st = ref.ring.slot_state(ref.slot_idx)
        if st["generation"] != ref.generation:
            cache.pop(k, None)
            continue
        if st["owner_leases"] == 0 and st["readers_active"] == 0:
            if min_idle_ns > 0:
                touch_getter = getattr(ref.ring, "slot_last_touch_ns", None)
                ring_touch_ns = int(touch_getter(ref.slot_idx, ref.generation)) if callable(touch_getter) else 0
                touch_ns = max(int(getattr(ref, "last_touch_ns", 0) or 0), ring_touch_ns)
                if touch_ns > 0 and (now_ns - touch_ns) < min_idle_ns:
                    continue
            cache.pop(k, None)
            ref.unlink(missing_ok=True)
            if ref.ring.slot_state(ref.slot_idx)["state"] == SLOT_FREE:
                return True
    return False


def pool_encode_to_shm(
    pool: Any,
    worker_slot: Any,
    data: bytes,
    key: str,
    img_name: str,
    keep: Any = (),
) -> tuple[ShmSlotRef, int] | None:
    """Attempt zero-copy SHM encode on `VisionPool`. Returns None to fall back cleanly to `.sve`."""
    ring: VisionShmRing | None = getattr(pool, "_shm_ring", None)
    if ring is None or not vision_shm_ipc_enabled(env=getattr(pool, "_base_env", None)):
        return None

    keep_strs = {str(p) for p in (keep or ())}
    alloc = _allocate_slot_for_write(ring, run_gc_on_full=True)
    if alloc is None:
        with pool.cache_lock:
            if _evict_one_idle_shm_locked(pool.cache, keep_strs):
                alloc = _allocate_slot_for_write(ring, run_gc_on_full=True)
    if alloc is None:
        return None

    try:
        n_tokens = int(worker_slot.worker.encode_bytes_to(data, img_name, alloc.uri))
        skip_py_crc = _truthy_env(
            "STRATA_VISION_SHM_SKIP_PY_CRC",
            env=getattr(pool, "_base_env", None),
        ) or _truthy_env("STRATA_VISION_SHM_SKIP_PY_CRC")
        meta = ring.verify_slot_ready(alloc.slot_idx, alloc.generation, verify_payload_crc=(not skip_py_crc))
        if not _pin_cache_from_write(ring, alloc.slot_idx, alloc.generation):
            raise RuntimeError("vision shm slot lost before cache pin")
        ref = ShmSlotRef(
            ring,
            alloc.slot_idx,
            alloc.generation,
            key,
            int(meta["payload_bytes"]),
            n_tokens,
        )
        return ref, n_tokens
    except Exception as exc:
        ring.release_aborted_write(alloc.slot_idx, alloc.generation)
        msg = str(exc).lower()
        if "shm_slot_too_small" in msg:
            return None  # oversized image gracefully falls back to legacy `.sve` file
        raise


def _refresh_env_settings(cfg: dict[str, Any] | None = None) -> None:
    ns = _SERVER_NS
    if not ns:
        return
    cfg_env = cfg.get("env") if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict) else None
    ns["VISION_SHM_IPC"] = vision_shm_ipc_enabled(cfg_env=cfg_env)
    ns["VISION_CUDA_IPC"] = vision_cuda_ipc_enabled(cfg_env=cfg_env)


def install(server_ns: dict[str, Any]) -> None:
    """Install zero-copy vision SHM descriptor hooks onto `serve.server` with 0 hunks in `server.py`."""
    global _SERVER_NS
    _SERVER_NS = server_ns
    if server_ns.get("_agx_vision_shm_ipc_installed"):
        _refresh_env_settings()
        return

    orig_path_cls = server_ns["Path"]
    orig_combined = server_ns["combined_embeddings_path"]
    orig_write_tmp = server_ns["write_temporary"]
    Vision = server_ns.get("Vision")

    base_path_type = type(orig_path_cls())

    class _ShmAwarePath(base_path_type):
        def __new__(cls, *args, **kwargs):
            if len(args) == 1 and not kwargs and isinstance(args[0], (ShmSlotRef, ShmBatchDescriptor)):
                return args[0]
            return super().__new__(cls, *args, **kwargs)

    def _agx_combined_embeddings_path(vision_dir: Path, nbytes: int):
        if vision_shm_ipc_enabled() and get_ring_for_dir(vision_dir) is not None:
            return ShmBatchDescriptor(vision_dir, nbytes, orig_combined, orig_write_tmp)
        return orig_combined(vision_dir, nbytes)

    def _agx_write_temporary(path: Any, parts: list[Any]) -> None:
        if isinstance(path, ShmBatchDescriptor):
            if parts and all(isinstance(p, ShmSlotRef) for p in parts):
                path.bind_slots(parts)
                return
            path.materialize_to_file(parts)
            return
        if any(isinstance(p, ShmSlotRef) for p in parts):
            tmp = orig_path_cls(path).with_suffix(".tmp")
            with open(tmp, "wb") as out_f:
                for p in parts:
                    if isinstance(p, ShmSlotRef):
                        out_f.write(p.read_bytes())
                    else:
                        with open(p, "rb") as in_f:
                            shutil.copyfileobj(in_f, out_f, 1 << 20)
            os.replace(tmp, path)
            return
        orig_write_tmp(path, parts)

    if Vision is not None and not getattr(Vision, "_agx_shm_wrapped", False):
        orig_v_init = Vision.__init__
        orig_v_encode = Vision.encode
        orig_v_shutdown = Vision.shutdown

        def _agx_v_init(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False, **kwargs):
            orig_v_init(self, cfg, log=log, env=env, lazy=lazy, **kwargs)
            self._agx_shm_env = dict(env) if env is not None else None
            # Only standalone Vision (owns its dir) allocates its own ring; VisionPool shares one ring.
            if getattr(self, "_owns_dir", True) and vision_shm_ipc_enabled(env=env):
                self._shm_ring = create_ring_for_vision(self.dir, env=env)
            else:
                self._shm_ring = None

        def _agx_v_encode(self, source: str | bytes, keep=()):
            from serve import vision as _vis_mod
            with _vis_mod.vision_inflight_scope():
                ring: VisionShmRing | None = getattr(self, "_shm_ring", None)
                inst_env = getattr(self, "_agx_shm_env", None)
                if ring is None or not vision_shm_ipc_enabled(env=inst_env):
                    return orig_v_encode(self, source, keep=keep)
                import hashlib
                data = self.normalize(source if isinstance(source, bytes) else self.load(source))
                key = hashlib.sha256(data).hexdigest()[:32]
                with self.lock:
                    if self._ensure_dir() and self.alive():
                        self.restart()
                    if key in self.cache:
                        self.cache[key] = self.cache.pop(key)
                        hit_ref = self.cache[key][0]
                        if isinstance(hit_ref, ShmSlotRef):
                            hit_ref.touch()
                        return self.cache[key]
                    if self.proc is None or self.proc.stdin is None:
                        raise ValueError("the picture reader is not running")
                    keep_strs = {str(p) for p in keep}
                    alloc = _allocate_slot_for_write(ring, run_gc_on_full=True)
                    if alloc is None and _evict_one_idle_shm_locked(self.cache, keep_strs):
                        alloc = _allocate_slot_for_write(ring, run_gc_on_full=True)
                    if alloc is None:
                        return orig_v_encode(self, data, keep=keep)
                    try:
                        n_tokens = int(self.encode_bytes_to(data, f"{key}.img", alloc.uri))
                        skip_py_crc = _truthy_env("STRATA_VISION_SHM_SKIP_PY_CRC", env=inst_env)
                        meta = ring.verify_slot_ready(
                            alloc.slot_idx, alloc.generation, verify_payload_crc=(not skip_py_crc)
                        )
                        if not _pin_cache_from_write(ring, alloc.slot_idx, alloc.generation):
                            raise RuntimeError("vision shm slot lost before cache pin")
                        ref = ShmSlotRef(ring, alloc.slot_idx, alloc.generation, key, int(meta["payload_bytes"]), n_tokens)
                    except Exception as exc:
                        ring.release_aborted_write(alloc.slot_idx, alloc.generation)
                        if "shm_slot_too_small" in str(exc).lower():
                            return orig_v_encode(self, data, keep=keep)
                        raise
                    self.cache[key] = (ref, n_tokens)
                    if not self.cache_batches:
                        held = keep_strs | {str(ref)}
                        limit = int(getattr(self, "cache_max", 64) or 64)
                        for old in list(self.cache):
                            if len(self.cache) <= limit:
                                break
                            if str(self.cache[old][0]) not in held:
                                self.cache.pop(old)[0].unlink(missing_ok=True)
                    return self.cache[key]

        def _agx_v_shutdown(self):
            ring = getattr(self, "_shm_ring", None)
            self._shm_ring = None
            try:
                return orig_v_shutdown(self)
            finally:
                if ring is not None:
                    unregister_ring_for_dir(self.dir, ring)
                    ring.close(unlink=True)

        Vision.__init__ = _agx_v_init
        Vision.encode = _agx_v_encode
        Vision.shutdown = _agx_v_shutdown
        Vision._agx_shm_wrapped = True

    server_ns["Path"] = _ShmAwarePath
    server_ns["combined_embeddings_path"] = _agx_combined_embeddings_path
    server_ns["write_temporary"] = _agx_write_temporary
    server_ns["vision_shm_ipc"] = sys.modules[__name__]
    server_ns["_agx_vision_shm_ipc_installed"] = True
    _refresh_env_settings()
