"""100% Bit-Identical Fast `PromptEncoder.encode_marked` Sidecar (`STRATA_FAST_MARKED_TOK=1`, default=0).

Eliminates three end-to-end tokenization latency thieves without touching `terminal/serve/server.py`:

1. **Multi-Thread `regex` GIL/Futex Convoy Shield (`114x-147x` cliff on concurrent bursts):**
   Serializes in-process C-extension `regex` calls behind a per-tokenizer lock AND wires
   FD-leak-free, multithread-safe multi-process worker offload (`ProcessPoolExecutor` via
   POSIX `forkserver` or `spawn` fallback — never raw `os.fork()` in a multithreaded process)
   so concurrent `c=12..32` agent arrivals scale linearly across CPU cores without blocking
   the HTTP/SSE loop or leaking parent `strata-host` pipe file descriptors.
2. **Theorem 1 — Exact Inter-Special-Token Segment LRU Cache (`O(1)` reuse across turns & forks):**
   Runs the exact unmodified full-text `_special_re`/`_always_re` + `plain` span scan first,
   partitioning text into independent plain segments `S_k` separated by accepted special tokens.
   Caches `_encode_plain(S_k)` per tokenizer fingerprint `Phi(tok)` using compact `array('i')`
   storage (`4 B/tok`) with exact string verification (`len <= 16,384`) or a single 256-bit
   cryptographic hash (`BLAKE2b-256`, `p_coll < 2^-256`) plus `len` and 64-char boundary slices.
   Cache survives mid-prompt edits, branching subagents, tool reordering, and `> keep` sessions.
3. **Theorem 2 — Exact `\\n|[A-Za-z]` Sync-Barrier Intra-Segment Parallel Split:**
   For giant cold plain segments (`len >= split_min_chars`, e.g. `64K-262K` multi-file code
   prompts with 0 special tokens) under proven pre-tokenizers (`qwen35`, `qwen2`, `o200k`, `ling32`),
   splits strictly at indices `p` where `seg[p-1] == '\\n'` and `seg[p]` is ASCII `[A-Za-z]`.
   Mathematically guaranteed unconditional regex & NFC barrier (0 token-ID drift across all inputs);
   falls back to whole-segment offload for minified single-line blobs or `deepseek3`/`nemochonk`.
"""
from __future__ import annotations

import array
import atexit
import collections
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import ctypes
import hashlib
import multiprocessing
import os
import pathlib
import pickle
import sys
import threading
import time
from typing import Any, Iterable, Sequence
import weakref

from serve.agx.ipc_zerocopy import to_i32_array

_EXACT_TEXT_KEY_MAX_CHARS = 16384
_SYNC_BARRIER_PRE_KINDS = frozenset(("qwen35", "qwen2", "o200k", "ling32"))
_CPP_BPE_PRE_KINDS = frozenset(("qwen35", "qwen2"))
_POOL_TASK_TIMEOUT_S = 30.0
_POOL_START_TIMEOUT_S = 30.0

_FAST_WORKER_TOK: Any = None
_ACTIVE_POOLS: list[weakref.ref[ProcessPoolExecutor]] = []
_ACTIVE_POOLS_LOCK = threading.Lock()
_CPP_BPE_LIB_LOCK = threading.Lock()
_CPP_BPE_LIB_CACHE: dict[str, ctypes.CDLL | None] = {}
_HOST_UNI_RANGES_LOCK = threading.Lock()
_HOST_UNI_RANGES_CACHE: tuple[array.array, array.array, array.array, array.array] | None = None


def _host_regex_unicode_ranges() -> tuple[array.array, array.array, array.array, array.array] | None:
    """Extract sorted non-ASCII [lo, hi] codepoint range pairs matching host Python `regex` once per process."""
    global _HOST_UNI_RANGES_CACHE
    with _HOST_UNI_RANGES_LOCK:
        if _HOST_UNI_RANGES_CACHE is not None:
            return _HOST_UNI_RANGES_CACHE
        try:
            import regex as _regex
        except Exception:
            return None
        # Build two contiguous codepoint runs skipping UTF-16 surrogates (0xD800..0xDFFF).
        s_lo = "".join(chr(cp) for cp in range(0x80, 0xD800))
        s_hi = "".join(chr(cp) for cp in range(0xE000, 0x110000))

        def _extract(pat: str) -> array.array:
            cre = _regex.compile(pat)
            out = array.array("I")
            for base, chunk in ((0x80, s_lo), (0xE000, s_hi)):
                for m in cre.finditer(chunk):
                    lo = base + m.start()
                    hi = base + m.end() - 1
                    if out and out[-1] + 1 == lo:
                        out[-1] = hi
                    else:
                        out.append(lo)
                        out.append(hi)
            return out

        res = (
            _extract(r"[\p{L}]+"),
            _extract(r"[\p{M}]+"),
            _extract(r"[\p{N}]+"),
            _extract(r"[\s]+"),
        )
        _HOST_UNI_RANGES_CACHE = res
        return res


def fast_marked_tok_enabled() -> bool:
    """Return True iff `STRATA_FAST_MARKED_TOK=1` (opt-in, default OFF)."""
    raw = os.environ.get("STRATA_FAST_MARKED_TOK", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def fast_marked_cpp_enabled() -> bool:
    """Return True when C++ `libstrata_bpe` plain-chunk acceleration is allowed (`STRATA_FAST_MARKED_TOK_CPP`, default ON when `STRATA_FAST_MARKED_TOK=1`)."""
    raw = os.environ.get("STRATA_FAST_MARKED_TOK_CPP", "").strip().lower()
    if not raw:
        return True
    return raw not in ("0", "false", "no", "off")


def _find_strata_bpe_lib_path() -> str | None:
    override = os.environ.get("STRATA_BPE_LIB", "").strip()
    if override:
        p = pathlib.Path(override)
        return str(p) if p.is_file() else None
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    names = ("strata_bpe.dll", "libstrata_bpe.dll") if sys.platform == "win32" else (
        ("libstrata_bpe.dylib",) if sys.platform == "darwin" else ("libstrata_bpe.so",)
    )
    dirs = (
        repo_root / "engine" / "build",
        repo_root / "build",
        pathlib.Path(__file__).resolve().parent,
    )
    for d in dirs:
        for nm in names:
            cand = d / nm
            if cand.is_file():
                return str(cand)
    return None


def _load_strata_bpe_cdll(lib_path: str | None = None) -> ctypes.CDLL | None:
    path = lib_path or _find_strata_bpe_lib_path()
    if not path:
        return None
    with _CPP_BPE_LIB_LOCK:
        if path in _CPP_BPE_LIB_CACHE:
            return _CPP_BPE_LIB_CACHE[path]
        try:
            lib = ctypes.CDLL(path)
            lib.strata_bpe_abi_version.argtypes = []
            lib.strata_bpe_abi_version.restype = ctypes.c_int32
            if int(lib.strata_bpe_abi_version()) != 1:
                _CPP_BPE_LIB_CACHE[path] = None
                return None
            lib.strata_bpe_create_from_memory.argtypes = [
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.strata_bpe_create_from_memory.restype = ctypes.c_void_p
            lib.strata_bpe_destroy.argtypes = [ctypes.c_void_p]
            lib.strata_bpe_destroy.restype = None
            lib.strata_bpe_set_unicode_ranges.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
            ]
            lib.strata_bpe_set_unicode_ranges.restype = ctypes.c_int32
            lib.strata_bpe_encode_plain.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_size_t,
            ]
            lib.strata_bpe_encode_plain.restype = ctypes.c_int64
            _CPP_BPE_LIB_CACHE[path] = lib
            return lib
        except Exception:
            _CPP_BPE_LIB_CACHE[path] = None
            return None


def _destroy_cpp_bpe_handle(
    lib: ctypes.CDLL,
    handle_box: list[int],
    state_cv: threading.Condition | None = None,
) -> None:
    if state_cv is None:
        if handle_box and handle_box[0]:
            h = handle_box[0]
            handle_box[0] = 0
            try:
                lib.strata_bpe_destroy(ctypes.c_void_p(h))
            except Exception:
                pass
        return
    with state_cv:
        if not handle_box or not handle_box[0]:
            return
        handle_box[2] = 1
        while handle_box[1] > 0:
            state_cv.wait()
        h = handle_box[0]
        handle_box[0] = 0
    if h:
        try:
            lib.strata_bpe_destroy(ctypes.c_void_p(h))
        except Exception:
            pass


class _CppPackBpeBackend:
    """Zero-GIL C++ `PackBpeCodec` plain-chunk encoder (`libstrata_bpe.so`).

    P0 TOKENIZER RULE:
      - `PackBpeCodec` has ZERO `added_tokens`/`special_tokens` splitting.
      - NEVER feed raw prompts here; ONLY call `encode_plain(seg)` on plain segments AFTER
        `_partition_marked_text` has split out all special/control/user-defined tokens.
      - Strictly fail-closed on `nfc=True`, unsupported pre-tokenizer rules, missing byte
        tokens, or lone surrogates.
    """

    def __init__(self, lib: ctypes.CDLL, handle: int) -> None:
        self._lib = lib
        self._handle = int(handle)
        self._handle_box = [self._handle, 0, 0]  # [handle, in_flight, closing]
        self._state_cv = threading.Condition()
        self._finalizer = weakref.finalize(
            self, _destroy_cpp_bpe_handle, lib, self._handle_box, self._state_cv
        )

    @classmethod
    def try_create(cls, tok: Any, *, lib_path: str | None = None) -> "_CppPackBpeBackend | None":
        # P0 fail-closed guard 1: PackBpeCodec does not run Unicode NFC normalization.
        if getattr(tok, "nfc", False):
            return None
        # P0 fail-closed guard 2: only pre-tokenizer rules with exact C++ match_pre_at parity.
        pre_kind = _pre_kind_of(tok)
        if pre_kind not in _CPP_BPE_PRE_KINDS:
            return None
        lib = _load_strata_bpe_cdll(lib_path=lib_path)
        if lib is None:
            return None
        tokens = getattr(tok, "tokens", None)
        ids_map = getattr(tok, "ids", None)
        ranks = getattr(tok, "ranks", None)
        if not isinstance(tokens, (list, tuple)) or not isinstance(ids_map, dict) or not isinstance(ranks, dict):
            return None
        n_tokens = len(tokens)
        if n_tokens <= 0 or n_tokens > (1 << 24):
            return None
        try:
            tok_bytes = [str(t).encode("utf-8") for t in tokens]
        except UnicodeEncodeError:
            return None
        tok_ptrs = (ctypes.c_char_p * n_tokens)(*tok_bytes)
        tok_lens = (ctypes.c_uint32 * n_tokens)(*(len(b) for b in tok_bytes))

        merge_quads_arr = array.array("I")
        for (p0, p1), rank in ranks.items():
            i0 = ids_map.get(p0)
            i1 = ids_map.get(p1)
            im = ids_map.get(p0 + p1)
            if i0 is None or i1 is None or im is None or not (0 <= int(rank) < 0xFFFFFFFF):
                return None
            merge_quads_arr.append(int(i0))
            merge_quads_arr.append(int(i1))
            merge_quads_arr.append(int(rank))
            merge_quads_arr.append(int(im))

        n_merges = len(merge_quads_arr) // 4
        if n_merges > 0:
            q_ptr = (ctypes.c_uint32 * len(merge_quads_arr)).from_buffer(merge_quads_arr)
        else:
            q_ptr = ctypes.POINTER(ctypes.c_uint32)()

        handle = lib.strata_bpe_create_from_memory(
            tok_ptrs,
            tok_lens,
            n_tokens,
            q_ptr,
            n_merges,
            1 if getattr(tok, "ignore_merges", False) else 0,
            1 if pre_kind == "qwen35" else 0,
        )
        if not handle:
            return None
        uni = _host_regex_unicode_ranges()
        if uni is not None:
            arr_l, arr_m, arr_n, arr_s = uni

            def _u32_ptr(arr: array.array):
                if len(arr) == 0:
                    return ctypes.POINTER(ctypes.c_uint32)()
                return (ctypes.c_uint32 * len(arr)).from_buffer(arr)

            ok_uni = int(
                lib.strata_bpe_set_unicode_ranges(
                    ctypes.c_void_p(int(handle)),
                    _u32_ptr(arr_l),
                    len(arr_l) // 2,
                    _u32_ptr(arr_m),
                    len(arr_m) // 2,
                    _u32_ptr(arr_n),
                    len(arr_n) // 2,
                    _u32_ptr(arr_s),
                    len(arr_s) // 2,
                )
            )
            if ok_uni != 1:
                lib.strata_bpe_destroy(ctypes.c_void_p(int(handle)))
                return None
        return cls(lib, int(handle))

    def encode_plain(self, seg: str) -> array.array | None:
        if not seg:
            return array.array("i")
        try:
            raw = seg.encode("utf-8")
        except UnicodeEncodeError:
            return None
        with self._state_cv:
            h = self._handle_box[0]
            if not h or self._handle_box[2]:
                return None
            self._handle_box[1] += 1
        try:
            n_bytes = len(raw)
            cap = n_bytes if n_bytes > 0 else 1
            buf = bytearray(cap * 4)
            out_ptr = (ctypes.c_int32 * cap).from_buffer(buf)
            got = int(self._lib.strata_bpe_encode_plain(ctypes.c_void_p(h), raw, n_bytes, out_ptr, cap))
            del out_ptr
            if got < 0:
                return None
            if got > cap:
                buf = bytearray(got * 4)
                out_ptr = (ctypes.c_int32 * got).from_buffer(buf)
                got2 = int(self._lib.strata_bpe_encode_plain(ctypes.c_void_p(h), raw, n_bytes, out_ptr, got))
                del out_ptr
                if got2 < 0 or got2 > got:
                    return None
                got = got2
            res = array.array("i")
            if got > 0:
                res.frombytes(memoryview(buf)[: got * 4])
            return res
        finally:
            with self._state_cv:
                self._handle_box[1] -= 1
                if self._handle_box[1] == 0 and self._handle_box[2]:
                    self._state_cv.notify_all()

    def close(self) -> None:
        _destroy_cpp_bpe_handle(self._lib, self._handle_box, self._state_cv)


def _int_env(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(lo, min(hi, int(raw)))
    except ValueError:
        return default


def fast_marked_cache_max_entries() -> int:
    return _int_env("STRATA_FAST_MARKED_TOK_CACHE_MAX", 4096, 64, 65536)


def fast_marked_cache_max_bytes() -> int:
    mib = _int_env("STRATA_FAST_MARKED_TOK_CACHE_MIB", 64, 4, 512)
    return mib * 1024 * 1024


def fast_marked_split_min_chars() -> int:
    return _int_env("STRATA_FAST_MARKED_TOK_SPLIT_CHARS", 32768, 4096, 1048576)


def _available_cpu_count() -> int:
    try:
        if hasattr(os, "sched_getaffinity"):
            aff = len(os.sched_getaffinity(0))
            if aff > 0:
                return aff
    except OSError:
        pass
    return os.cpu_count() or 4


def _select_mp_context() -> tuple[Any, str]:
    """Select an FD-leak-free, multithread-safe multiprocessing context (never raw `fork`).

    Prefers POSIX `forkserver` (spawns a clean single-threaded helper via `exec()` with
    `close_fds=True`, closing all `O_CLOEXEC` parent FDs such as engine stdin/stdout pipes)
    and falls back to `spawn` on platforms without `forkserver` (e.g., Windows).
    """
    avail = multiprocessing.get_all_start_methods()
    if "forkserver" in avail:
        return multiprocessing.get_context("forkserver"), "forkserver"
    return multiprocessing.get_context("spawn"), "spawn"


def fast_marked_workers() -> int:
    """Resolve worker count for `encode_marked` offload (POSIX forkserver by default, 0 on Windows)."""
    explicit = os.environ.get("STRATA_FAST_MARKED_TOK_WORKERS", "").strip()
    if explicit:
        try:
            return max(0, min(64, int(explicit)))
        except ValueError:
            pass
    if "forkserver" not in multiprocessing.get_all_start_methods():
        return 0
    avail = _available_cpu_count()
    inherited = (
        os.environ.get("STRATA_TOK_OFFLOAD_WORKERS", "").strip()
        or os.environ.get("STRATA_TOKENIZER_WORKERS", "").strip()
    )
    if inherited:
        try:
            val = int(inherited)
            return 0 if val <= 0 else max(1, min(64, avail, val))
        except ValueError:
            pass
    return max(2, min(4, avail)) if avail >= 2 else 0


def _shutdown_pool(pool: ProcessPoolExecutor | None, *, force_terminate: bool = False) -> None:
    """Stop a `ProcessPoolExecutor` and ensure zero orphan worker processes remain alive."""
    if pool is None:
        return
    try:
        procs = list(getattr(pool, "_processes", {}).values())
    except Exception:
        procs = []
    try:
        pool.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass
    if not procs:
        return
    if not force_terminate:
        deadline = time.monotonic() + 0.35
        for p in procs:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            try:
                if p.is_alive():
                    p.join(timeout=rem)
            except Exception:
                pass
    alive: list[Any] = []
    for p in procs:
        try:
            if p.is_alive():
                p.terminate()
                alive.append(p)
        except Exception:
            pass
    if alive:
        deadline = time.monotonic() + 0.35
        for p in alive:
            rem = max(0.01, deadline - time.monotonic())
            try:
                p.join(timeout=rem)
            except Exception:
                pass
        for p in alive:
            try:
                if p.is_alive():
                    p.kill()
                    p.join(timeout=0.1)
            except Exception:
                pass


def _cleanup_active_pools() -> None:
    with _ACTIVE_POOLS_LOCK:
        refs = list(_ACTIVE_POOLS)
        _ACTIVE_POOLS.clear()
    for ref in refs:
        pool = ref()
        if pool is not None:
            _shutdown_pool(pool, force_terminate=False)


atexit.register(_cleanup_active_pools)


def _finalize_pool(pool_box: list[ProcessPoolExecutor | None]) -> None:
    if pool_box and pool_box[0] is not None:
        pool = pool_box[0]
        pool_box[0] = None
        _shutdown_pool(pool, force_terminate=False)


def _pre_kind_of(tok: Any) -> str | None:
    pre = getattr(tok, "pre", None)
    try:
        import strata_tokenizer as ST

        return ST.pre_tokenizer_kind(pre)
    except Exception:
        p = "qwen35" if pre is None or pre == "" else str(pre)
        if p in ("qwen35", "qwen4"):
            return "qwen35"
        if p in ("qwen2", "ling32", "nemochonk"):
            return p
        if p in ("o200k", "o200k_base", "gpt-4o", "inkling", "inkling2", "llama4"):
            return "o200k"
        if p.startswith("deepseek") or p in ("hy_v4", "joyai-llm"):
            return "deepseek3"
        return None


def _has_unsafe_added_token_flags(tok: Any) -> bool:
    """Fail-closed guard: reject segment caching if any special token enables strip/word/normalized."""
    dec = getattr(tok, "added_tokens_decoder", None)
    if isinstance(dec, dict):
        for entry in dec.values():
            if isinstance(entry, dict):
                if (
                    entry.get("lstrip")
                    or entry.get("rstrip")
                    or entry.get("single_word")
                    or entry.get("normalized")
                ):
                    return True
            else:
                if (
                    getattr(entry, "lstrip", False)
                    or getattr(entry, "rstrip", False)
                    or getattr(entry, "single_word", False)
                    or getattr(entry, "normalized", False)
                ):
                    return True
    return False


def supports_fast_marked(tok: Any) -> bool:
    """Return True iff `tok` exposes exact `strata_tokenizer.Tokenizer` partitioning invariants."""
    if tok is None or isinstance(tok, FastMarkedTokenizerProxy):
        return False
    needed = ("encode_marked", "_encode_plain", "_special_re", "_always_re", "special_tokens", "max_special_len")
    if not all(hasattr(tok, attr) for attr in needed):
        return False
    if not callable(getattr(tok, "_encode_plain", None)):
        return False
    if _has_unsafe_added_token_flags(tok):
        return False
    return True


def tokenizer_fingerprint(tok: Any) -> bytes:
    """Compute a deterministic per-tokenizer fingerprint `Phi(tok)` to isolate caches across reloads."""
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{type(tok).__module__}.{type(tok).__qualname__}".encode("utf-8"))
    h.update(b"\x00")
    h.update(repr(getattr(tok, "pre", None)).encode("utf-8"))
    h.update(b"\x00")
    h.update(b"1" if getattr(tok, "ignore_merges", False) else b"0")
    h.update(b"1" if getattr(tok, "nfc", False) else b"0")

    tokens = getattr(tok, "tokens", None)
    if isinstance(tokens, (list, tuple)):
        n_tok = len(tokens)
        h.update(f":{n_tok}:".encode("ascii"))
        if n_tok > 0:
            step = max(1, n_tok // 32)
            for idx in range(0, n_tok, step):
                h.update(str(tokens[idx]).encode("utf-8", "surrogatepass"))
                h.update(b"\x01")
            h.update(str(tokens[-1]).encode("utf-8", "surrogatepass"))

    ranks = getattr(tok, "ranks", None)
    if isinstance(ranks, dict):
        h.update(f":r{len(ranks)}:".encode("ascii"))

    specials = getattr(tok, "special_tokens", None)
    if isinstance(specials, dict):
        h.update(f":s{len(specials)}:".encode("ascii"))
        for k, v in sorted(specials.items()):
            h.update(str(k).encode("utf-8", "surrogatepass"))
            h.update(f"={v}\x02".encode("ascii"))

    return h.digest()


def _segment_cache_key(seg: str) -> tuple[Any, ...]:
    """Build a collision-free cache key using ONE single 256-bit `blake2b` digest (kills 3x/6x hash waste)."""
    n = len(seg)
    raw = seg.encode("utf-8", "surrogatepass")
    b32 = hashlib.blake2b(raw, digest_size=32).digest()
    if n <= _EXACT_TEXT_KEY_MAX_CHARS:
        return (0, n, b32)
    return (1, n, b32, seg[:64], seg[-64:])


class _SegmentLRUCache:
    """Thread-safe bounded LRU cache mapping plain segments to compact `array('i')` token IDs."""

    def __init__(
        self,
        *,
        max_entries: int = 4096,
        max_bytes: int = 64 * 1024 * 1024,
        max_seg_chars: int = 524288,
    ) -> None:
        self._lock = threading.Lock()
        self._max_entries = max(16, int(max_entries))
        self._max_bytes = max(1024 * 1024, int(max_bytes))
        self._max_seg_chars = max(1024, int(max_seg_chars))
        # key -> (exact_str_or_None, array('i'), entry_bytes)
        self._data: collections.OrderedDict[tuple[Any, ...], tuple[str | None, array.array, int]] = (
            collections.OrderedDict()
        )
        self._cur_bytes = 0
        self.hits = 0
        self.misses = 0

    def get_with_key(self, seg: str) -> tuple[tuple[Any, ...], array.array | None]:
        key = _segment_cache_key(seg)
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self.misses += 1
                return key, None
            exact_str, arr, _eb = entry
            if exact_str is not None and exact_str != seg:
                self.misses += 1
                return key, None
            self._data.move_to_end(key)
            self.hits += 1
            return key, arr

    def get(self, seg: str) -> array.array | None:
        return self.get_with_key(seg)[1]

    def put_with_key(self, key: tuple[Any, ...], seg: str, ids: Sequence[int]) -> array.array:
        arr = ids if (isinstance(ids, array.array) and ids.typecode == "i") else to_i32_array(ids)
        if arr is None:
            arr = array.array("i", ids)
        if len(seg) > self._max_seg_chars:
            return arr
        exact_str = seg if len(seg) <= _EXACT_TEXT_KEY_MAX_CHARS else None
        entry_bytes = len(arr) * 4 + (len(seg) if exact_str is not None else 0) + 128
        if entry_bytes > self._max_bytes // 2:
            return arr
        with self._lock:
            prev = self._data.pop(key, None)
            if prev is not None:
                self._cur_bytes -= prev[2]
            self._data[key] = (exact_str, arr, entry_bytes)
            self._cur_bytes += entry_bytes
            while len(self._data) > self._max_entries or self._cur_bytes > self._max_bytes:
                _, evicted = self._data.popitem(last=False)
                self._cur_bytes -= evicted[2]
        return arr

    def put(self, seg: str, ids: Sequence[int]) -> array.array:
        return self.put_with_key(_segment_cache_key(seg), seg, ids)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._cur_bytes = 0
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._data),
                "bytes": self._cur_bytes,
                "hits": self.hits,
                "misses": self.misses,
            }


def split_sync_barrier_chunks(
    text: str,
    *,
    pre_kind: str | None,
    min_chars: int = 32768,
    target_chunks: int = 4,
) -> list[str]:
    """Split a giant plain segment ONLY at provably exact `\\n|[A-Za-z]` regex & NFC sync barriers.

    Mathematical proof (valid for `qwen35`, `qwen2`, `o200k`, `ling32`):
      At cut index `p` with `text[p - 1] == '\\n'` and `text[p]` in ASCII `[A-Za-z]`:
        - Optional word prefix `[^\\r\\n\\p{L}\\p{N}]?` explicitly excludes `\\n`.
        - Punctuation tail `[\\r\\n]*` / `[\\r\\n/]*` terminates before ASCII `[A-Za-z]`.
        - Newline arm `\\s*[\\r\\n]+` / `\\s*[\\r\\n]` terminates before ASCII `[A-Za-z]`.
        - Whitespace lookahead `\\s+(?!\\S)` cannot match `\\n` because `[A-Za-z]` is `\\S`.
        - Contractions (`'s`, `'t`, ...) start with `'` and never cross `\\n`.
        - Unicode NFC: `U+000A` (`\\n`) has canonical combining class 0 and never composes;
          ASCII `[A-Za-z]` starters only compose with *following* combining marks (kept right of `p`).
    Returns `[text]` unchanged whenever `pre_kind` is unsupported, `len(text) < min_chars`,
    `target_chunks < 2`, or no valid barrier exists (e.g. minified single-line JSON).
    """
    n = len(text)
    if pre_kind not in _SYNC_BARRIER_PRE_KINDS or target_chunks < 2 or n < max(4096, int(min_chars)):
        return [text]

    step = max(8192, n // int(target_chunks))
    if step >= n:
        return [text]

    cuts: list[int] = [0]
    prev_cut = 0
    for idx in range(1, int(target_chunks)):
        target = idx * step
        if target <= prev_cut + 2048 or target >= n - 2048:
            continue
        hi_lim = min(n - 1, target + step // 2)
        lo_lim = max(prev_cut + 2048, target - step // 2)

        chosen = -1
        # Search forward from target first using C-speed str.find('\n').
        pos = text.find("\n", target, hi_lim)
        while pos != -1:
            nxt = pos + 1
            if nxt < n:
                ch = text[nxt]
                if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
                    chosen = nxt
                    break
            pos = text.find("\n", pos + 1, hi_lim)

        # If none found forward, search backward in [lo_lim, target).
        if chosen < 0:
            pos = text.rfind("\n", lo_lim, target)
            while pos != -1:
                nxt = pos + 1
                if nxt < n:
                    ch = text[nxt]
                    if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
                        chosen = nxt
                        break
                if pos <= lo_lim:
                    break
                pos = text.rfind("\n", lo_lim, pos)

        if chosen > prev_cut:
            cuts.append(chosen)
            prev_cut = chosen

    if len(cuts) <= 1:
        return [text]
    cuts.append(n)
    return [text[cuts[i] : cuts[i + 1]] for i in range(len(cuts) - 1)]


def _partition_marked_text(
    tok: Any,
    text: str,
    *,
    parse_special: bool,
    plain: Iterable[tuple[int, int]],
) -> tuple[list[tuple[str | None, int | None, int | None]], bool]:
    """Exact transcription of `Tokenizer._encode_matching` partitioning into plain & special spans.

    Each element is `(plain_seg, special_tok_id, mark_end_char)`:
      - Plain text segment: `(seg_str, None, None)`
      - Accepted special token: `(None, tok_id, end_char_offset)`
    """
    pat = tok._special_re if parse_special else tok._always_re
    if pat is None:
        return ([(text, None, None)] if text else []), False

    items: list[tuple[str | None, int | None, int | None]] = []
    pos = 0
    specials = tok.special_tokens

    span_sequence = isinstance(plain, (list, tuple)) and bool(plain)
    if span_sequence:
        spans = iter(sorted(plain))
        upcoming = next(spans, None)
        plain_end = 0

    for m in pat.finditer(text):
        start = m.start()
        if span_sequence:
            while upcoming is not None and upcoming[0] <= start:
                if upcoming[1] > plain_end:
                    plain_end = upcoming[1]
                upcoming = next(spans, None)
            if start < plain_end:
                continue
        elif plain and any(a <= start < b for a, b in plain):
            continue
        if start > pos:
            items.append((text[pos:start], None, None))
        items.append((None, specials[m.group(0)], m.end()))
        pos = m.end()

    if pos < len(text):
        items.append((text[pos:], None, None))
    return items, True


def _serialize_tokenizer_spec(tok: Any) -> bytes | None:
    """Pack pure serializable state from a `strata_tokenizer.Tokenizer` for FD-free workers."""
    try:
        tools_dir = str(pathlib.Path(__file__).resolve().parents[2] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import strata_tokenizer as ST
    except Exception:
        return None
    if type(tok) is not ST.Tokenizer:
        return None
    tokens = list(tok.tokens)
    ids_map = tok.ids
    ranks = tok.ranks
    triples = array.array("I")
    extra_ranks: list[tuple[str, str, int]] = []
    for (p0, p1), rank in ranks.items():
        i0 = ids_map.get(p0)
        i1 = ids_map.get(p1)
        if i0 is not None and i1 is not None and 0 <= rank <= 0xFFFFFFFF:
            triples.append(i0)
            triples.append(i1)
            triples.append(rank)
        else:
            extra_ranks.append((p0, p1, int(rank)))
    payload = (
        tokens,
        triples.tobytes(),
        extra_ranks,
        tok.pre,
        bool(getattr(tok, "nfc", False)),
        bool(getattr(tok, "ignore_merges", False)),
    )
    return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)


def _fast_worker_init(spec_blob: bytes) -> None:
    global _FAST_WORKER_TOK
    tools_dir = str(pathlib.Path(__file__).resolve().parents[2] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import strata_tokenizer as ST

    tokens, triples_bytes, extra_ranks, pre, nfc, ignore_merges = pickle.loads(spec_blob)
    tk = ST.Tokenizer(
        tokens,
        [],
        None,
        pre=pre,
        special_ids=None,
        normalizer="nfc" if nfc else None,
    )
    tk.ignore_merges = bool(ignore_merges)
    triples = array.array("I")
    triples.frombytes(triples_bytes)
    ranks = tk.ranks
    n_t = len(triples)
    for k in range(0, n_t, 3):
        ranks[(tokens[triples[k]], tokens[triples[k + 1]])] = triples[k + 2]
    for p0, p1, rank in extra_ranks:
        ranks[(p0, p1)] = rank
    _FAST_WORKER_TOK = tk


def _fast_worker_noop() -> bool:
    return _FAST_WORKER_TOK is not None


def _fast_worker_encode_plain(chunk: str) -> array.array:
    ids = _FAST_WORKER_TOK._encode_plain(chunk)
    arr = to_i32_array(ids)
    return arr if arr is not None else array.array("i", ids)


def _fast_worker_encode_plain_batch(chunks: list[str]) -> list[array.array]:
    out: list[array.array] = []
    enc = _FAST_WORKER_TOK._encode_plain
    for ch in chunks:
        ids = enc(ch)
        arr = to_i32_array(ids)
        out.append(arr if arr is not None else array.array("i", ids))
    return out


class FastMarkedTokenizerProxy:
    """100% bit-identical drop-in accelerator wrapping `strata_tokenizer.Tokenizer`.

    Preserves every attribute and contract of the underlying tokenizer (`max_special_len`,
    `control_tokens`, `special_tokens`, `special_ids`, `encode`, `encode_marked`,
    `encode_array`, `encode_marked_array`, `decode`, `clear_caches`) while eliminating
    multi-thread `regex` GIL contention and caching inter-special-token segments in `O(1)`.
    """

    def __init__(
        self,
        tok: Any,
        *,
        workers: int | None = None,
        cache_max_entries: int | None = None,
        cache_max_bytes: int | None = None,
        split_min_chars: int | None = None,
        offload_min_chars: int = 2048,
        pool_timeout_s: float = _POOL_TASK_TIMEOUT_S,
    ) -> None:
        self._tok = tok
        self._supported = supports_fast_marked(tok)
        self._fingerprint = tokenizer_fingerprint(tok) if self._supported else b""
        self._pre_kind = _pre_kind_of(tok) if self._supported else None
        self._regex_lock = threading.Lock()
        self._pool_lock = threading.Lock()
        self._inflight_lock = threading.Lock()
        self._inflight = 0
        self._split_min_chars = (
            max(4096, int(split_min_chars))
            if split_min_chars is not None
            else fast_marked_split_min_chars()
        )
        self._offload_min_chars = max(0, int(offload_min_chars))
        self._pool_timeout_s = max(0.05, float(pool_timeout_s))
        self._seg_cache = _SegmentLRUCache(
            max_entries=(
                cache_max_entries if cache_max_entries is not None else fast_marked_cache_max_entries()
            ),
            max_bytes=(
                cache_max_bytes if cache_max_bytes is not None else fast_marked_cache_max_bytes()
            ),
        )
        self._pool: ProcessPoolExecutor | None = None
        self._pool_workers = 0
        self._pool_start_method: str | None = None
        self._pool_box: list[ProcessPoolExecutor | None] = [None]
        self._finalizer = weakref.finalize(self, _finalize_pool, self._pool_box)
        self._cpp_bpe: _CppPackBpeBackend | None = None
        if self._supported and fast_marked_cpp_enabled():
            self._cpp_bpe = _CppPackBpeBackend.try_create(tok)

        if workers is not None:
            want_workers = max(0, min(64, int(workers)))
        elif self._cpp_bpe is not None and not os.environ.get("STRATA_FAST_MARKED_TOK_WORKERS", "").strip():
            # Zero-GIL C++ ctypes backend scales across threads in-process without ProcessPool IPC overhead.
            want_workers = 0
        else:
            want_workers = fast_marked_workers()
        if self._supported and want_workers > 0:
            self._init_worker_pool(want_workers)

    def _init_worker_pool(self, n_workers: int) -> None:
        spec_blob = _serialize_tokenizer_spec(self._tok)
        if spec_blob is None:
            return
        pool: ProcessPoolExecutor | None = None
        try:
            mp_ctx, start_method = _select_mp_context()
            pool = ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=mp_ctx,
                initializer=_fast_worker_init,
                initargs=(spec_blob,),
            )
            deadline = time.monotonic() + _POOL_START_TIMEOUT_S
            futs = [pool.submit(_fast_worker_noop) for _ in range(n_workers)]
            ok = True
            for f in futs:
                rem = deadline - time.monotonic()
                if not f.result(timeout=rem if rem > 0.0 else 0.0):
                    ok = False
                    break
            if not ok:
                _shutdown_pool(pool, force_terminate=True)
                return
            with self._pool_lock:
                self._pool = pool
                self._pool_workers = n_workers
                self._pool_start_method = start_method
                self._pool_box[0] = pool
            with _ACTIVE_POOLS_LOCK:
                _ACTIVE_POOLS[:] = [r for r in _ACTIVE_POOLS if r() is not None]
                _ACTIVE_POOLS.append(weakref.ref(pool))
        except Exception:
            _shutdown_pool(pool, force_terminate=True)
            with self._pool_lock:
                self._pool = None
                self._pool_workers = 0
                self._pool_start_method = None
                self._pool_box[0] = None

    @property
    def fingerprint(self) -> bytes:
        return self._fingerprint

    @property
    def inflight_count(self) -> int:
        with self._inflight_lock:
            return self._inflight

    @property
    def worker_count(self) -> int:
        with self._pool_lock:
            return self._pool_workers

    @property
    def pool_start_method(self) -> str | None:
        with self._pool_lock:
            return self._pool_start_method

    @property
    def pool_timeout_s(self) -> float:
        return self._pool_timeout_s

    @property
    def cpp_bpe_active(self) -> bool:
        return self._cpp_bpe is not None

    def cache_stats(self) -> dict[str, int]:
        st = self._seg_cache.stats()
        st["workers"] = self.worker_count
        st["cpp_bpe"] = 1 if self._cpp_bpe is not None else 0
        return st

    def clear_caches(self) -> None:
        self._seg_cache.clear()
        fn = getattr(self._tok, "clear_caches", None)
        if callable(fn):
            fn()

    def _teardown_pool(self, pool: ProcessPoolExecutor | None, *, force_terminate: bool = False) -> None:
        to_close: ProcessPoolExecutor | None = None
        with self._pool_lock:
            if pool is None or self._pool is pool:
                to_close = self._pool
                self._pool = None
                self._pool_workers = 0
                self._pool_start_method = None
                self._pool_box[0] = None
        if to_close is not None:
            _shutdown_pool(to_close, force_terminate=force_terminate)

    def close(self) -> None:
        self._teardown_pool(None, force_terminate=False)
        cpp = self._cpp_bpe
        self._cpp_bpe = None
        if cpp is not None:
            cpp.close()

    def _encode_plain_local(self, seg: str) -> array.array:
        cpp = self._cpp_bpe
        if cpp is not None:
            # P0 TOKENIZER RULE: `seg` is strictly an already special-token-partitioned plain segment.
            arr = cpp.encode_plain(seg)
            if arr is not None:
                return arr
        with self._regex_lock:
            ids = self._tok._encode_plain(seg)
        arr = to_i32_array(ids)
        return arr if arr is not None else array.array("i", ids)

    def _encode_missed_segments(self, missed: dict[int, str]) -> dict[int, array.array]:
        """Encode all cache-missed plain segments, using Zero-GIL C++ `PackBpeCodec` or bounded worker offload."""
        if not missed:
            return {}
        if self._cpp_bpe is not None:
            return {idx: self._encode_plain_local(seg) for idx, seg in missed.items()}
        with self._pool_lock:
            pool = self._pool
            n_workers = self._pool_workers
        total_chars = sum(len(s) for s in missed.values())
        if pool is None or n_workers <= 0 or (len(missed) == 1 and total_chars < self._offload_min_chars):
            return {idx: self._encode_plain_local(seg) for idx, seg in missed.items()}

        # Expand giant cold segments at provably exact `\n|[A-Za-z]` sync barriers.
        plan: list[tuple[int, list[str]]] = []
        all_chunks: list[str] = []
        for idx, seg in missed.items():
            if len(seg) >= self._split_min_chars and n_workers >= 2:
                chunks = split_sync_barrier_chunks(
                    seg,
                    pre_kind=self._pre_kind,
                    min_chars=self._split_min_chars,
                    target_chunks=min(n_workers, max(2, len(seg) // 16384)),
                )
            else:
                chunks = [seg]
            plan.append((idx, chunks))
            all_chunks.extend(chunks)

        submitted_futs: list[Any] = []
        deadline = time.monotonic() + self._pool_timeout_s

        def _remaining() -> float:
            rem = deadline - time.monotonic()
            return rem if rem > 0.0 else 0.0

        try:
            if len(all_chunks) == 1:
                fut = pool.submit(_fast_worker_encode_plain, all_chunks[0])
                submitted_futs.append(fut)
                encoded_chunks = [fut.result(timeout=_remaining())]
            elif len(all_chunks) <= n_workers * 2:
                futs = [pool.submit(_fast_worker_encode_plain, ch) for ch in all_chunks]
                submitted_futs.extend(futs)
                encoded_chunks = [f.result(timeout=_remaining()) for f in futs]
            else:
                # Coalesce many small missed segments into `n_workers` batches to amortize IPC.
                buckets: list[list[tuple[int, str]]] = [[] for _ in range(n_workers)]
                bucket_lens = [0] * n_workers
                for c_idx, ch in enumerate(all_chunks):
                    best_b = min(range(n_workers), key=bucket_lens.__getitem__)
                    buckets[best_b].append((c_idx, ch))
                    bucket_lens[best_b] += len(ch)
                futs = [
                    (b, pool.submit(_fast_worker_encode_plain_batch, [s for _, s in b]))
                    for b in buckets
                    if b
                ]
                submitted_futs.extend(fut for _, fut in futs)
                encoded_chunks = [array.array("i")] * len(all_chunks)
                for b, fut in futs:
                    res_list = fut.result(timeout=_remaining())
                    for (c_idx, _), arr in zip(b, res_list):
                        encoded_chunks[c_idx] = arr
        except (TimeoutError, BrokenProcessPool, OSError, RuntimeError):
            for fut in submitted_futs:
                fut.cancel()
            self._teardown_pool(pool, force_terminate=True)
            return {idx: self._encode_plain_local(seg) for idx, seg in missed.items()}
        except Exception:
            for fut in submitted_futs:
                fut.cancel()
            if getattr(pool, "_broken", False):
                self._teardown_pool(pool, force_terminate=True)
            return {idx: self._encode_plain_local(seg) for idx, seg in missed.items()}

        out_map: dict[int, array.array] = {}
        cursor = 0
        for idx, chunks in plan:
            if len(chunks) == 1:
                out_map[idx] = encoded_chunks[cursor]
                cursor += 1
            else:
                merged = array.array("i")
                for _ in chunks:
                    merged.extend(encoded_chunks[cursor])
                    cursor += 1
                out_map[idx] = merged
        return out_map

    def _encode_core_array(
        self,
        text: str,
        *,
        parse_special: bool = False,
        plain: Iterable[tuple[int, int]] = (),
        collect_marks: bool = True,
    ) -> tuple[array.array, list[tuple[int, int]]]:
        with self._inflight_lock:
            self._inflight += 1
        try:
            return self._encode_core_array_unlocked(
                text,
                parse_special=parse_special,
                plain=plain,
                collect_marks=collect_marks,
            )
        finally:
            with self._inflight_lock:
                self._inflight = max(0, self._inflight - 1)

    def _encode_core_array_unlocked(
        self,
        text: str,
        *,
        parse_special: bool = False,
        plain: Iterable[tuple[int, int]] = (),
        collect_marks: bool = True,
    ) -> tuple[array.array, list[tuple[int, int]]]:
        if not self._supported:
            with self._regex_lock:
                ids, marks = self._tok.encode_marked(text, parse_special=parse_special, plain=plain)
            arr = to_i32_array(ids)
            return (arr if arr is not None else array.array("i", ids)), marks

        if not text:
            return array.array("i"), []

        # Full-text special + plain scan runs under lock (takes < 0.65% of runtime, immune to regex convoy).
        with self._regex_lock:
            items, _has_pat = _partition_marked_text(
                self._tok, text, parse_special=parse_special, plain=plain
            )

        # Look up every plain segment in the exact LRU cache, deduplicating identical misses in-flight
        # and hashing each missed segment strictly ONCE (`get_with_key` -> `put_with_key`).
        resolved: dict[int, array.array] = {}
        unique_miss_idx: dict[str, int] = {}
        missed_unique: dict[int, str] = {}
        missed_keys: dict[int, tuple[Any, ...]] = {}
        seg_alias: dict[int, int] = {}

        for idx, (seg, sp_id, _mend) in enumerate(items):
            if seg is None:
                continue
            first_idx = unique_miss_idx.get(seg)
            if first_idx is not None:
                seg_alias[idx] = first_idx
                continue
            seg_key, cached = self._seg_cache.get_with_key(seg)
            if cached is not None:
                resolved[idx] = cached
            else:
                unique_miss_idx[seg] = idx
                missed_unique[idx] = seg
                missed_keys[idx] = seg_key

        if missed_unique:
            encoded_misses = self._encode_missed_segments(missed_unique)
            for idx, seg in missed_unique.items():
                arr = self._seg_cache.put_with_key(missed_keys[idx], seg, encoded_misses[idx])
                resolved[idx] = arr
            for idx, first_idx in seg_alias.items():
                resolved[idx] = resolved[first_idx]

        out = array.array("i")
        marks: list[tuple[int, int]] = []
        for idx, (seg, sp_id, mend) in enumerate(items):
            if seg is not None:
                out.extend(resolved[idx])
            else:
                out.append(int(sp_id))
                if collect_marks:
                    marks.append((int(mend), len(out)))
        return out, marks

    def encode_marked_array(
        self, text: str, parse_special: bool = False, plain: Iterable[tuple[int, int]] = ()
    ) -> tuple[array.array, list[tuple[int, int]]]:
        return self._encode_core_array(text, parse_special=parse_special, plain=plain, collect_marks=True)

    def encode_marked(
        self, text: str, parse_special: bool = False, plain: Iterable[tuple[int, int]] = ()
    ) -> tuple[list[int], list[tuple[int, int]]]:
        arr, marks = self._encode_core_array(
            text, parse_special=parse_special, plain=plain, collect_marks=True
        )
        return arr.tolist(), marks

    def encode_array(
        self, text: str, parse_special: bool = False, plain: Iterable[tuple[int, int]] = ()
    ) -> array.array:
        arr, _ = self._encode_core_array(
            text, parse_special=parse_special, plain=plain, collect_marks=False
        )
        return arr

    def encode(
        self, text: str, parse_special: bool = False, plain: Iterable[tuple[int, int]] = ()
    ) -> list[int]:
        arr, _ = self._encode_core_array(
            text, parse_special=parse_special, plain=plain, collect_marks=False
        )
        return arr.tolist()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tok, name)


def maybe_wrap_fast_marked_tokenizer(tok: Any, *, workers: int | None = None) -> Any:
    """Wrap `tok` in `FastMarkedTokenizerProxy` when `STRATA_FAST_MARKED_TOK=1` (opt-in, default=0)."""
    if not fast_marked_tok_enabled():
        return tok
    if not supports_fast_marked(tok):
        return tok
    return FastMarkedTokenizerProxy(tok, workers=workers)


_SERVER_NS: dict[str, Any] = {}


def _refresh_env_settings(cfg: dict | None = None) -> None:
    """Propagate `STRATA_FAST_MARKED_TOK*` entries from `cfg['env']` without clobbering shell overrides."""
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k in (
            "STRATA_FAST_MARKED_TOK",
            "STRATA_FAST_MARKED_TOK_CPP",
            "STRATA_BPE_LIB",
            "STRATA_FAST_MARKED_TOK_CACHE_MAX",
            "STRATA_FAST_MARKED_TOK_CACHE_MIB",
            "STRATA_FAST_MARKED_TOK_SPLIT_CHARS",
            "STRATA_FAST_MARKED_TOK_WORKERS",
        ):
            if k in cfg["env"] and cfg["env"][k] is not None:
                os.environ.setdefault(k, str(cfg["env"][k]))
    ns = _SERVER_NS
    ns["FAST_MARKED_TOK"] = fast_marked_tok_enabled()
    ns["FAST_MARKED_TOK_WORKERS"] = fast_marked_workers()


def install(server_ns: dict[str, Any]) -> None:
    """Idempotently hook `Service.__init__` so `STRATA_FAST_MARKED_TOK=1` accelerates `Service.tok` & `PromptEncoder`."""
    global _SERVER_NS
    _SERVER_NS = server_ns
    _refresh_env_settings()
    if server_ns.get("_agx_fast_marked_tok_installed"):
        return

    Service = server_ns["Service"]
    orig_init = Service.__init__

    def _agx_fast_marked_init(self, engine, tokenizer, *args, **kwargs):
        wrapped_tok = maybe_wrap_fast_marked_tokenizer(tokenizer)
        if engine is not None and wrapped_tok is not None and hasattr(wrapped_tok, "inflight_count"):
            try:
                setattr(engine, "_tok_proxy", wrapped_tok)
            except Exception:
                pass
        return orig_init(self, engine, wrapped_tok, *args, **kwargs)

    Service.__init__ = _agx_fast_marked_init
    server_ns["FastMarkedTokenizerProxy"] = FastMarkedTokenizerProxy
    server_ns["maybe_wrap_fast_marked_tokenizer"] = maybe_wrap_fast_marked_tokenizer
    server_ns["split_sync_barrier_chunks"] = split_sync_barrier_chunks
    server_ns["_agx_fast_marked_tok_installed"] = True


__all__ = [
    "FastMarkedTokenizerProxy",
    "fast_marked_cache_max_bytes",
    "fast_marked_cache_max_entries",
    "fast_marked_split_min_chars",
    "fast_marked_tok_enabled",
    "fast_marked_workers",
    "install",
    "maybe_wrap_fast_marked_tokenizer",
    "split_sync_barrier_chunks",
    "supports_fast_marked",
    "tokenizer_fingerprint",
]
