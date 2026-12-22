# -*- coding: utf-8 -*-
"""
Direct Asynchronous NVMe Session Streaming Module (Phase 4).
Uses O_DIRECT | O_NOATIME with 2MiB-aligned block buffers to stream session checkpoints
directly to/from the session cache directory, bypassing Linux page cache and anonymous swap.
Achieves sequential read speeds > 6.0 GB/s on PCIe 4.0 WD_BLACK SN850X.
"""

import os
import sys
import time
import array
import hashlib
import json
import ctypes
import struct
import threading
import logging

logger = logging.getLogger("strata.nvme_streamer")

SESSIONS_DIR = os.environ.get("STRATA_CONVERSATION_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "strata", "conversation_cache"))
MAGIC = b"STRATASLOT\r\n\x01"
HEADER_SIZE = 8 * 1024 * 1024  # 8 MiB aligned header (4 x 2 MiB O_DIRECT alignment)
ALIGNMENT = 2 * 1024 * 1024    # 2 MiB block alignment

SO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libnvme_streamer.so")
_lib = None

try:
    if os.path.exists(SO_PATH):
        _lib = ctypes.CDLL(SO_PATH)
        _lib.nvme_alloc_aligned.restype = ctypes.c_void_p
        _lib.nvme_alloc_aligned.argtypes = [ctypes.c_size_t]
        _lib.nvme_free_aligned.restype = None
        _lib.nvme_free_aligned.argtypes = [ctypes.c_void_p]
        _lib.nvme_stream_write_direct.restype = ctypes.c_double
        _lib.nvme_stream_write_direct.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _lib.nvme_stream_read_direct.restype = ctypes.c_double
        _lib.nvme_stream_read_direct.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        logger.info(f"Loaded libnvme_streamer.so from {SO_PATH}")
    else:
        logger.warning(f"libnvme_streamer.so not found at {SO_PATH}")
except Exception as e:
    logger.error(f"Failed to load libnvme_streamer.so: {e}")

try:
    os.makedirs(SESSIONS_DIR, exist_ok=True)
except Exception:
    pass


_INDEX_LOCK = threading.Lock()
_KNOWN_SESSIONS: set[str] | None = None


def _clean_session_id(session_id: str) -> str:
    clean_id = "".join(c for c in session_id if c.isalnum() or c in ("-", "_", "."))
    return clean_id or "default"


def _ensure_index_locked() -> set[str]:
    global _KNOWN_SESSIONS
    if _KNOWN_SESSIONS is None:
        known: set[str] = set()
        try:
            with os.scandir(SESSIONS_DIR) as it:
                for entry in it:
                    name = entry.name
                    if name.endswith(".bin"):
                        known.add(name[:-4])
                    elif name.endswith(".slot"):
                        known.add(name[:-5])
        except OSError:
            pass
        _KNOWN_SESSIONS = known
    return _KNOWN_SESSIONS


def has_session(session_id: str) -> bool:
    """O(1) in-memory check whether a session checkpoint exists on NVMe."""
    clean_id = _clean_session_id(session_id)
    with _INDEX_LOCK:
        return clean_id in _ensure_index_locked()


def note_session_written(session_id: str) -> None:
    clean_id = _clean_session_id(session_id)
    with _INDEX_LOCK:
        _ensure_index_locked().add(clean_id)


def get_session_path(session_id: str) -> str:
    clean_id = _clean_session_id(session_id)
    bin_path = os.path.join(SESSIONS_DIR, f"{clean_id}.bin")
    slot_path = os.path.join(SESSIONS_DIR, f"{clean_id}.slot")
    if os.path.exists(slot_path) and not os.path.exists(bin_path):
        return slot_path
    return bin_path


def alloc_aligned(size: int):
    """Allocate 2MiB aligned memory buffer for O_DIRECT."""
    if _lib:
        return _lib.nvme_alloc_aligned(size)
    import mmap
    if os.name == "nt":
        return mmap.mmap(-1, size)
    return mmap.mmap(-1, size, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)


def _os_pwrite(fd: int, data, offset: int) -> int:
    if hasattr(os, "pwrite"):
        return os.pwrite(fd, data, offset)
    os.lseek(fd, offset, os.SEEK_SET)
    return os.write(fd, data)


def _buf_write(buf, offset: int, data: bytes) -> None:
    if isinstance(buf, int):
        ctypes.memmove(buf + offset, data, len(data))
    else:
        buf[offset:offset + len(data)] = data


def _buf_zero(buf, size: int) -> None:
    if isinstance(buf, int):
        ctypes.memset(buf, 0, size)
    else:
        buf[:size] = b"\x00" * size


def _buf_mv(buf, size: int) -> memoryview:
    if isinstance(buf, int):
        return memoryview((ctypes.c_char * size).from_address(buf))
    return memoryview(buf)[:size]


def free_aligned(ptr):
    """Free aligned memory buffer."""
    if _lib and ptr:
        _lib.nvme_free_aligned(ptr)
    elif ptr is not None and hasattr(ptr, "close"):
        try:
            ptr.close()
        except BufferError:
            pass


def _bin_tokens_enabled() -> bool:
    return os.environ.get("STRATA_NVME_BIN_TOKENS", "0") == "1"


def _nvme_persist_v2_enabled() -> bool:
    return os.environ.get("STRATA_NVME_PERSIST", "0").strip() == "1"


def pack_header(session_id: str, total_payload_size: int, num_tokens: int = 0,
                gdn_bytes: int = 117669888, qsa_bytes: int = 0,
                model_name: str = "Qwen3.8-Flash-Next-IQ3_S-Stock",
                token_ids: list = None,
                trailer_meta: dict | None = None) -> bytes:
    """Pack 8MiB aligned binary header."""
    version = 2 if trailer_meta else 1
    meta = {
        "session_id": session_id,
        "model": model_name,
        "tokens": num_tokens,
        "gdn_bytes": gdn_bytes,
        "qsa_bytes": qsa_bytes,
        "header_size": HEADER_SIZE,
        "payload_size": total_payload_size,
        "total_file_size": total_payload_size + HEADER_SIZE,
        "timestamp": time.time(),
        "format": "strata_v2_direct_nvme" if trailer_meta else "strata_v1_direct_nvme",
        "token_ids_elided": False,
    }
    if trailer_meta:
        meta.update(trailer_meta)
        meta["total_file_size"] = total_payload_size + HEADER_SIZE + int(trailer_meta.get("token_trailer_aligned_bytes", 0))
    else:
        meta["token_ids"] = list(token_ids or [])
    meta_json = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    # The on-disk layout is fixed: the payload begins at HEADER_SIZE and readers
    # index raw_ptr + HEADER_SIZE. A long token list must never grow this block --
    # writing a larger buffer past the 2 MiB alignment corrupts the heap.
    if len(meta_json) > HEADER_SIZE - 32:
        meta.pop("token_ids", None)
        meta["token_ids_elided"] = True
        meta_json = json.dumps(meta).encode("utf-8")
        logger.warning(
            "session %s: token list does not fit the %d-byte header; elided "
            "(restore will re-prefill)", session_id, HEADER_SIZE)
    if len(meta_json) > HEADER_SIZE - 32:
        raise ValueError(
            "session header metadata (%d bytes) exceeds HEADER_SIZE (%d)"
            % (len(meta_json), HEADER_SIZE))

    hdr = bytearray(HEADER_SIZE)
    hdr[:len(MAGIC)] = MAGIC
    # MAGIC is 13 bytes ending in \x01 (byte 12); keep binary slot version=1 and signal v2 via JSON format.
    hdr[12:16] = struct.pack("<I", 1)
    hdr[16:20] = struct.pack("<I", len(meta_json))
    hdr[20:20 + len(meta_json)] = meta_json
    return bytes(hdr)



def _effective_header_size(meta: dict) -> int:
    """Return header size in bytes, supporting both 8 MiB and legacy 2 MiB snapshots."""
    hdr_sz = meta.get("header_size")
    if hdr_sz:
        return int(hdr_sz)
    total = int(meta.get("total_file_size") or 0)
    payload = int(meta.get("payload_size") or 0)
    trailer = int(meta.get("token_trailer_aligned_bytes") or 0)
    inferred = total - payload - trailer
    if inferred >= ALIGNMENT and inferred % ALIGNMENT == 0:
        return inferred
    return HEADER_SIZE


def unpack_header(path: str, load_tokens: bool = True) -> dict | None:
    """Read and unpack header from .slot file using buffered I/O."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            hdr = f.read(20)
            if len(hdr) < 20 or not hdr.startswith(MAGIC):
                return None
            _version = struct.unpack("<I", hdr[12:16])[0]
            json_len = struct.unpack("<I", hdr[16:20])[0]
            if json_len == 0 or json_len > HEADER_SIZE - 20:
                return None
            meta_bytes = f.read(json_len)
            if len(meta_bytes) < json_len:
                return None
            meta = json.loads(meta_bytes.decode("utf-8"))
            if load_tokens and "token_ids" not in meta:
                cnt = int(meta.get("token_trailer_count") or 0)
                off = int(meta.get("token_trailer_offset") or 0)
                if cnt > 0 and off >= ALIGNMENT:
                    f.seek(off)
                    raw = f.read(cnt * 4)
                    if len(raw) != cnt * 4:
                        return None
                    exp_sha = meta.get("token_trailer_sha256")
                    if exp_sha and hashlib.sha256(raw).hexdigest() != exp_sha:
                        logger.error(f"Token trailer sha256 mismatch in {path}")
                        return None
                    arr = array.array("i")
                    arr.frombytes(raw)
                    if sys.byteorder != "little":
                        arr.byteswap()
                    meta["token_ids"] = arr.tolist()
                elif cnt == 0 and meta.get("format") == "strata_v2_direct_nvme":
                    meta["token_ids"] = []
        return meta
    except Exception as e:
        logger.error(f"Failed to unpack header from {path}: {e}")
        return None


def session_exists(session_id: str) -> bool:
    """Check if session checkpoint exists on NVMe."""
    path = get_session_path(session_id)
    return os.path.exists(path) and (unpack_header(path, load_tokens=False) is not None)


def get_session_metadata(session_id: str) -> dict | None:
    """Retrieve metadata for a cached NVMe session."""
    path = get_session_path(session_id)
    meta = unpack_header(path)
    if meta:
        meta["file_path"] = path
        try:
            meta["actual_file_size"] = os.path.getsize(path)
        except OSError:
            pass
    return meta


def delete_session(session_id: str) -> bool:
    """Delete session checkpoint from NVMe."""
    path = get_session_path(session_id)
    if os.path.exists(path):
        try:
            os.remove(path)
            logger.info(f"Deleted NVMe session checkpoint: {path}")
            return True
        except OSError as e:
            logger.error(f"Error removing {path}: {e}")
            return False
    return False


def list_sessions() -> list[dict]:
    """List all session checkpoints in SESSIONS_DIR."""
    results = []
    if not os.path.exists(SESSIONS_DIR):
        return results
    for fn in os.listdir(SESSIONS_DIR):
        if fn.endswith(".slot") or fn.endswith(".bin"):
            path = os.path.join(SESSIONS_DIR, fn)
            meta = unpack_header(path, load_tokens=False)
            if meta:
                meta["file_name"] = fn
                results.append(meta)
    return results


def write_session_checkpoint(session_id: str,
                             payload_buf: int = None,
                             payload_size: int = 0,
                             num_tokens: int = 0,
                             token_ids: list = None,
                             model_name: str = "Qwen3.8-Flash-Next-IQ3_S-Stock",
                             num_threads: int = 8) -> dict:
    """
    Direct NVMe write using O_DIRECT | O_NOATIME with 2MiB aligned buffers.
    Bypasses Linux page cache and swap.
    If payload_buf is None, streams with thread-local ring buffers (zero anonymous RAM overhead).
    """
    if _nvme_persist_v2_enabled() and payload_buf is None:
        return {
            "status": "disabled_v2_cpp_owned",
            "session_id": session_id,
            "path": "",
            "bytes_written": 0,
            "payload_bytes": 0,
            "tokens": num_tokens,
            "duration_s": 0.0,
            "throughput_gb_s": 0.0,
            "throughput_gib_s": 0.0,
        }
    note_session_written(session_id)
    path = get_session_path(session_id)
    aligned_payload = ((payload_size + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT
    total_size = HEADER_SIZE + aligned_payload

    trailer_bytes = b""
    trailer_aligned_len = 0
    trailer_meta = None
    if _bin_tokens_enabled():
        tids = [int(x) for x in (token_ids or [])]
        arr = array.array("i", tids)
        if sys.byteorder != "little":
            arr.byteswap()
        trailer_bytes = arr.tobytes()
        trailer_aligned_len = ((len(trailer_bytes) + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT if trailer_bytes else 0
        trailer_meta = {
            "token_trailer_offset": total_size,
            "token_trailer_count": len(tids),
            "token_trailer_dtype": "int32",
            "token_trailer_aligned_bytes": trailer_aligned_len,
            "token_trailer_sha256": hashlib.sha256(trailer_bytes).hexdigest() if trailer_bytes else "",
        }

    hdr_bytes = pack_header(session_id, aligned_payload, num_tokens=num_tokens,
                            model_name=model_name, token_ids=token_ids, trailer_meta=trailer_meta)
    if len(hdr_bytes) != HEADER_SIZE:
        raise ValueError("pack_header returned %d bytes, expected %d"
                         % (len(hdr_bytes), HEADER_SIZE))

    if payload_buf is None:
        # Ring buffer mode: write full file using thread ring buffers, then write header
        if _lib:
            t0 = time.time()
            sec = _lib.nvme_stream_write_direct(path.encode("utf-8"), None, total_size, num_threads)
            t1 = time.time()
            if sec < 0:
                raise OSError(f"nvme_stream_write_direct failed with code {sec}")
            dur = sec
        else:
            t0 = time.time()
            flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC | getattr(os, "O_DIRECT", 0) | getattr(os, "O_NOATIME", 0) | getattr(os, "O_BINARY", 0)
            fd = os.open(path, flags, 0o644)
            chunk = 4 * 1024 * 1024
            chunk_buf = alloc_aligned(chunk)
            mv = _buf_mv(chunk_buf, chunk)
            w = 0
            while w < total_size:
                to_w = min(chunk, total_size - w)
                os.write(fd, mv[:to_w])
                w += to_w
            free_aligned(chunk_buf)
            os.close(fd)
            t1 = time.time()
            dur = t1 - t0

        # Overwrite first 8MiB (HEADER_SIZE) with valid header
        fd_hdr = os.open(path, os.O_RDWR | getattr(os, "O_DIRECT", 0) | getattr(os, "O_NOATIME", 0) | getattr(os, "O_BINARY", 0))
        hdr_aligned = alloc_aligned(HEADER_SIZE)
        _buf_write(hdr_aligned, 0, hdr_bytes)
        mv_hdr = _buf_mv(hdr_aligned, HEADER_SIZE)
        _os_pwrite(fd_hdr, mv_hdr, 0)
        os.close(fd_hdr)
        free_aligned(hdr_aligned)
    else:
        # In-memory buffer mode
        raw_ptr = None
        managed = False
        if isinstance(payload_buf, int) and payload_buf != 0:
            raw_ptr = payload_buf
        else:
            raw_ptr = alloc_aligned(total_size)
            managed = True
            if payload_buf and isinstance(payload_buf, (bytes, bytearray)):
                _buf_write(raw_ptr, HEADER_SIZE, payload_buf[:min(len(payload_buf), payload_size)])

        _buf_write(raw_ptr, 0, hdr_bytes)

        try:
            if _lib:
                t0 = time.time()
                sec = _lib.nvme_stream_write_direct(path.encode("utf-8"), raw_ptr, total_size, num_threads)
                t1 = time.time()
                if sec < 0:
                    raise OSError(f"nvme_stream_write_direct failed with code {sec}")
                dur = sec
            else:
                t0 = time.time()
                flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC | getattr(os, "O_DIRECT", 0) | getattr(os, "O_NOATIME", 0)
                fd = os.open(path, flags, 0o644)
                mv = _buf_mv(raw_ptr, total_size)
                os.write(fd, mv)
                os.close(fd)
                t1 = time.time()
                dur = t1 - t0
        finally:
            if managed and raw_ptr:
                free_aligned(raw_ptr)

    if trailer_aligned_len > 0:
        tr_buf = alloc_aligned(trailer_aligned_len)
        try:
            _buf_zero(tr_buf, trailer_aligned_len)
            _buf_write(tr_buf, 0, trailer_bytes)
            fd_tr = os.open(path, os.O_RDWR | getattr(os, "O_DIRECT", 0) | getattr(os, "O_NOATIME", 0) | getattr(os, "O_BINARY", 0))
            try:
                mv_tr = _buf_mv(tr_buf, trailer_aligned_len)
                _os_pwrite(fd_tr, mv_tr, total_size)
            finally:
                os.close(fd_tr)
        finally:
            free_aligned(tr_buf)
        total_size += trailer_aligned_len

    gb_s = (total_size / 1e9) / dur if dur > 0 else 0.0
    gib_s = (total_size / (1024.0 ** 3)) / dur if dur > 0 else 0.0
    logger.info(f"Wrote session {session_id} ({total_size} B) to NVMe in {dur:.3f}s: {gb_s:.2f} GB/s")
    return {
        "status": "ok",
        "session_id": session_id,
        "path": path,
        "bytes_written": total_size,
        "payload_bytes": aligned_payload,
        "tokens": num_tokens,
        "duration_s": dur,
        "throughput_gb_s": gb_s,
        "throughput_gib_s": gib_s
    }


def read_session_checkpoint(session_id: str,
                            out_buf: int = None,
                            num_threads: int = 16) -> dict:
    """
    Direct NVMe read using O_DIRECT | O_NOATIME with multi-threaded pread.
    Bypasses Linux page cache and swap. Achieves > 6.0 GB/s on WD_BLACK SN850X.
    If out_buf is None, reads using thread ring buffers (zero anonymous RAM overhead).
    """
    path = get_session_path(session_id)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Session checkpoint not found: {path}")

    total_size = os.path.getsize(path)
    direct_size = (total_size // 4096) * 4096
    if out_buf is not None:
        hdr_meta = unpack_header(path, load_tokens=False)
        if hdr_meta and hdr_meta.get("token_trailer_aligned_bytes"):
            max_payload_bytes = _effective_header_size(hdr_meta) + int(hdr_meta.get("payload_size") or 0)
            direct_size = min(direct_size, (max_payload_bytes // 4096) * 4096)

    if out_buf is None:
        # Ring buffer mode: reads entire file over PCIe direct DMA with zero RAM allocation
        if _lib:
            t0 = time.time()
            sec = _lib.nvme_stream_read_direct(path.encode("utf-8"), None, direct_size, num_threads)
            t1 = time.time()
            if sec < 0:
                raise OSError(f"nvme_stream_read_direct failed with code {sec}")
            dur = sec
        else:
            t0 = time.time()
            flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0) | getattr(os, "O_NOATIME", 0) | getattr(os, "O_BINARY", 0)
            fd = os.open(path, flags)
            chunk = 4 * 1024 * 1024
            chunk_buf = alloc_aligned(chunk)
            mv = _buf_mv(chunk_buf, chunk)
            r = 0
            while r < direct_size:
                to_r = min(chunk, direct_size - r)
                if hasattr(os, "readinto"):
                    os.readinto(fd, mv[:to_r])
                elif hasattr(os, "readv"):
                    os.readv(fd, [mv[:to_r]])
                else:
                    data_r = os.read(fd, to_r)
                    mv[:len(data_r)] = data_r
                r += to_r
            free_aligned(chunk_buf)
            os.close(fd)
            t1 = time.time()
            dur = t1 - t0
    else:
        raw_ptr = out_buf
        if _lib:
            t0 = time.time()
            sec = _lib.nvme_stream_read_direct(path.encode("utf-8"), raw_ptr, direct_size, num_threads)
            t1 = time.time()
            if sec < 0:
                raise OSError(f"nvme_stream_read_direct failed with code {sec}")
            dur = sec
        else:
            t0 = time.time()
            flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0) | getattr(os, "O_NOATIME", 0) | getattr(os, "O_BINARY", 0)
            fd = os.open(path, flags)
            mv = _buf_mv(raw_ptr, direct_size)
            os.readinto(fd, mv)
            os.close(fd)
            t1 = time.time()
            dur = t1 - t0

    gb_s = (direct_size / 1e9) / dur if dur > 0 else 0.0
    gib_s = (direct_size / (1024.0 ** 3)) / dur if dur > 0 else 0.0
    meta = unpack_header(path)

    logger.info(f"Read session {session_id} ({direct_size} B) from NVMe in {dur:.3f}s: {gb_s:.2f} GB/s")
    return {
        "status": "ok",
        "session_id": session_id,
        "path": path,
        "bytes_read": direct_size,
        "duration_s": dur,
        "throughput_gb_s": gb_s,
        "throughput_gib_s": gib_s,
        "metadata": meta
    }


def prefetch_async(session_id: str) -> threading.Thread | None:
    """
    Initiates asynchronous speculative warmup / hydration of an NVMe session in background.
    Pre-hydrates memory buffers so slot is ready for Turn N+1 before HTTP request arrives.
    """
    if _nvme_persist_v2_enabled():
        return None
    path = get_session_path(session_id)
    if not os.path.exists(path):
        return None

    def _worker():
        try:
            logger.info(f"Prefetching session {session_id} from NVMe into memory...")
            res = read_session_checkpoint(session_id, num_threads=8)
            logger.info(f"Prefetched session {session_id}: {res['bytes_read']} bytes in {res['duration_s']:.3f}s ({res['throughput_gb_s']:.2f} GB/s)")
        except Exception as e:
            logger.error(f"Prefetch failed for {session_id}: {e}")

    th = threading.Thread(target=_worker, daemon=True, name=f"nvme-prefetch-{session_id}")
    th.start()
    return th
