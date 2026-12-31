"""Strata-AGX Python GIL & Serving-Plane Optimizations.

Installed via `serve.agx.install_agx_extensions(server_ns)` with ZERO upstream `server.py` hooks:
  - **S2 (`Service._note` / `_progress`):** Lock-free per-slot stats mutation on private `st`
    (0 global `status_lock` locks/token), throttled `time.monotonic()` rate sampling (every 16
    tokens or 50 ms), conditional `tail` slicing only when API monitor is active, and 1 Hz
    aggregated `_progress` printing.
  - **S4 (`gc.freeze()` + GC Tuning):** One-shot post-load `gc.collect(); gc.freeze();
    gc.set_threshold(50000, 20, 20)` removing 250K-entry vocab/ranks dicts from Gen2 sweeps.
  - **A3 (Parallel Single-Pass Vision Base64 + SHA-256):** Eliminates redundant 2x-4x decode +
    SHA-256 passes on `12x1440p` Vision (`_vision_all_cached` -> `encode_all` -> `VisionPool` /
    `VisionBatchDeltaCoordinator` / `vision_stream_prefill`), using C-GIL-releasing parallel
    `ThreadPoolExecutor` + request-scoped TLS pre-decode cache cleared in `finally`.
  - **A4 (Thread-Safe `_remember_reasoning` / `_restore_reasoning`):** Protects `recent_reasoning`
    with a dedicated lock, keys by 16-byte `blake2b` digest under a 32 MiB byte cap, and gates
    the O(4096) `os.path.commonprefix` miss log strictly on `STRATA_DEBUG=1`.
  - **A5 (`PromptEncoder` Slot-Aware Capacity):** Raises default `keep=4` -> `keep=max(keep, 32)`
    when `STRATA_FAST_PROMPT_PREP=1` or `STRATA_MSG_PREFIX_CACHE=1|2`.
"""
from __future__ import annotations

import array
import bisect
import codecs
import collections
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
import re
import threading
import time
from typing import Any, Callable
import uuid

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None


_SERVER_NS: dict[str, Any] = {}
_GC_FREEZE_LOCK = threading.Lock()
_GC_FROZEN_ONCE = False

_VISION_POOL_LOCK = threading.Lock()
_VISION_PREP_POOL: ThreadPoolExecutor | None = None
_VISION_PREDECODE_TLS = threading.local()

_REASONING_CACHE_MAX_BYTES = 32 * 1024 * 1024  # 32 MiB RAM cap for recent_reasoning
_REASONING_CACHE_MAX_ENTRIES = 4096

# ---------------------------------------------------------------------------
# S4: Incremental O(delta) `reasoning_repeat_coverage` (dual-64-bit rolling hash)
# ---------------------------------------------------------------------------
_WORD_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_WORD_CHAR_RE = re.compile(r"\w")
_GRAM_WIDTH = 12
_GRAM_WINDOW = 2000
_HASH_MASK64 = (1 << 64) - 1
_HASH_BASE1 = 0x9E3779B185EBCA87
_HASH_BASE2 = 0xC2B2AE3D27D4EB4F
_HASH_POW1 = pow(_HASH_BASE1, _GRAM_WIDTH - 1, 1 << 64)
_HASH_POW2 = pow(_HASH_BASE2, _GRAM_WIDTH - 1, 1 << 64)
_REPEAT_CACHE_TLS = threading.local()


def _mix_word_id(wid: int) -> tuple[int, int]:
    x = ((wid + 1) * 0xBF58476D1CE4E5B9) & _HASH_MASK64
    x = ((x ^ (x >> 30)) * 0x94D049BB133111EB) & _HASH_MASK64
    h1 = (x ^ (x >> 31)) | 1
    y = ((wid + 0x9E3779B97F4A7C15) * 0xD6E8FEB86659FD93) & _HASH_MASK64
    y = ((y ^ (y >> 29)) * 0xA0761D6478BD642F) & _HASH_MASK64
    h2 = (y ^ (y >> 32)) | 1
    return h1, h2


class IncrementalRepeatTracker:
    """O(delta) incremental 12-word repeat-coverage tracker using dual-64-bit rolling hashes."""

    __slots__ = (
        "_vocab",
        "_words",
        "_grams",
        "_counts",
        "_h1",
        "_h2",
        "_max_words",
        "_max_grams",
        "_tail_word",
        "_text_len",
    )

    def __init__(self, max_words: int = 30000) -> None:
        self._vocab: dict[str, tuple[int, int]] = {}
        self._words: collections.deque[tuple[int, int]] = collections.deque()
        self._grams: collections.deque[int] = collections.deque()
        self._counts: dict[int, int] = {}
        self._h1 = 0
        self._h2 = 0
        self._max_words = max(_GRAM_WINDOW, int(max_words))
        self._max_grams = self._max_words - _GRAM_WIDTH + 1
        self._tail_word = ""
        self._text_len = 0

    def _word_pair(self, w: str) -> tuple[int, int]:
        pair = self._vocab.get(w)
        if pair is None:
            pair = _mix_word_id(len(self._vocab))
            self._vocab[w] = pair
        return pair

    def _push_word(self, w: str) -> None:
        pair = self._word_pair(w)
        p1, p2 = pair
        words = self._words
        if len(words) < _GRAM_WIDTH - 1:
            self._h1 = (self._h1 * _HASH_BASE1 + p1) & _HASH_MASK64
            self._h2 = (self._h2 * _HASH_BASE2 + p2) & _HASH_MASK64
            words.append(pair)
            return
        if len(words) == _GRAM_WIDTH - 1:
            self._h1 = (self._h1 * _HASH_BASE1 + p1) & _HASH_MASK64
            self._h2 = (self._h2 * _HASH_BASE2 + p2) & _HASH_MASK64
            words.append(pair)
        else:
            drop1, drop2 = words[-_GRAM_WIDTH]
            self._h1 = (((self._h1 - drop1 * _HASH_POW1) & _HASH_MASK64) * _HASH_BASE1 + p1) & _HASH_MASK64
            self._h2 = (((self._h2 - drop2 * _HASH_POW2) & _HASH_MASK64) * _HASH_BASE2 + p2) & _HASH_MASK64
            words.append(pair)
            if len(words) > self._max_words:
                words.popleft()
        g = (self._h1 << 64) | self._h2
        grams = self._grams
        counts = self._counts
        grams.append(g)
        counts[g] = counts.get(g, 0) + 1
        if len(grams) > self._max_grams:
            old_g = grams.popleft()
            nv = counts[old_g] - 1
            if nv <= 0:
                del counts[old_g]
            else:
                counts[old_g] = nv

    def _pop_last_word(self) -> None:
        words = self._words
        if not words:
            return
        n_before = len(words)
        words.pop()
        if n_before >= _GRAM_WIDTH and self._grams:
            last_g = self._grams.pop()
            nv = self._counts[last_g] - 1
            if nv <= 0:
                del self._counts[last_g]
            else:
                self._counts[last_g] = nv
        h1 = 0
        h2 = 0
        start = max(0, len(words) - _GRAM_WIDTH)
        for idx in range(start, len(words)):
            p1, p2 = words[idx]
            h1 = (h1 * _HASH_BASE1 + p1) & _HASH_MASK64
            h2 = (h2 * _HASH_BASE2 + p2) & _HASH_MASK64
        self._h1 = h1
        self._h2 = h2

    def feed(self, delta: str) -> None:
        if not delta:
            return
        self._text_len += len(delta)
        low = delta.lower()
        if self._tail_word and _WORD_CHAR_RE.match(low[0]):
            self._pop_last_word()
            low = self._tail_word + low
        tokens = _WORD_TOKEN_RE.findall(low)
        for tok in tokens:
            self._push_word(tok)
        if tokens and _WORD_CHAR_RE.match(low[-1]):
            self._tail_word = tokens[-1]
        else:
            self._tail_word = ""

    def coverage(self) -> float:
        n_words = len(self._words)
        if n_words < _GRAM_WINDOW:
            return 0.0
        grams = self._grams
        counts = self._counts
        n_grams = len(grams)
        start = max(0, n_words - _GRAM_WINDOW)
        covered = 0
        cover_until = -1
        for i in range(start, n_grams):
            if counts[grams[i]] >= 3:
                end_i = i + _GRAM_WIDTH
                if end_i > cover_until:
                    if i >= cover_until:
                        covered += _GRAM_WIDTH
                    else:
                        covered += end_i - cover_until
                    cover_until = end_i
        return covered / (n_words - start)


def _detach_str(s: str) -> str:
    """Return a fresh `str` object that never aliases the caller's buffer (keeps `Py_REFCNT == 1`)."""
    if not s:
        return ""
    return (" " + s)[1:]


def _make_text_fingerprint(text: str) -> tuple[int, str, str, int, str]:
    """O(1) non-aliasing `(len, head64, tail64, mid_off, mid32)` fingerprint for incremental repeat checks.

    Never stores a strong reference to `text`, so CPython's `reasoning_text += ev.text` in
    `server.py` keeps `Py_REFCNT(reasoning_text) == 1` and grows in-place (`O(N)` instead of `O(N^2)`).
    """
    n = len(text)
    head64 = text[:64] if n > 64 else _detach_str(text)
    tail64 = text[n - 64 :] if n > 64 else _detach_str(text)
    mid_off = n >> 1
    mid_end = mid_off + 32 if mid_off + 32 < n else n
    mid32 = text[mid_off:mid_end] if (mid_end - mid_off) < n else _detach_str(text)
    return (n, head64, tail64, mid_off, mid32)


def _make_incremental_repeat_coverage(loop_tail_chars: int, loop_tail_period: int, loop_history_words: int):
    def _agx_reasoning_repeat_coverage(text: str) -> float:
        tail = text[-loop_tail_chars:].lower()
        if len(tail) == loop_tail_chars and any(tail[p:] == tail[:-p] for p in range(1, loop_tail_period + 1)):
            return 1.0
        fp = getattr(_REPEAT_CACHE_TLS, "fp", None)
        tracker: IncrementalRepeatTracker | None = getattr(_REPEAT_CACHE_TLS, "tracker", None)
        cur_len = len(text)
        if fp is not None and tracker is not None:
            prev_len, prev_head, prev_tail, prev_mid_off, prev_mid = fp
            if (
                cur_len >= prev_len
                and text[: prev_len if prev_len < 64 else 64] == prev_head
                and text[prev_len - 64 if prev_len > 64 else 0 : prev_len] == prev_tail
                and text[prev_mid_off : prev_mid_off + 32 if prev_mid_off + 32 < prev_len else prev_len] == prev_mid
            ):
                if cur_len > prev_len:
                    tracker.feed(text[prev_len:])
                    _REPEAT_CACHE_TLS.fp = _make_text_fingerprint(text)
                return tracker.coverage()
        tracker = IncrementalRepeatTracker(loop_history_words)
        tracker.feed(text)
        _REPEAT_CACHE_TLS.fp = _make_text_fingerprint(text)
        _REPEAT_CACHE_TLS.tracker = tracker
        if hasattr(_REPEAT_CACHE_TLS, "text"):
            try:
                delattr(_REPEAT_CACHE_TLS, "text")
            except Exception:
                pass
        return tracker.coverage()

    return _agx_reasoning_repeat_coverage


# ---------------------------------------------------------------------------
# A2: `Detokenizer` ASCII LUT + `ToolMarkupHold` `'<' not in text` fast path
# ---------------------------------------------------------------------------
def _build_ascii_lut(tok: Any) -> list[str | None] | None:
    cached = getattr(tok, "_agx_ascii_lut", None)
    if cached is not None:
        return cached
    tokens = getattr(tok, "tokens", None)
    tb = getattr(tok, "token_bytes", None)
    if not isinstance(tokens, (list, tuple)) or not callable(tb):
        return None
    n = len(tokens)
    if n <= 0 or n > 1_048_576:
        return None
    lut: list[str | None] = [None] * n
    try:
        for tid in range(n):
            raw = tb(tid)
            if isinstance(raw, (bytes, bytearray)) and raw.isascii():
                lut[tid] = raw.decode("ascii")
    except Exception:
        return None
    try:
        setattr(tok, "_agx_ascii_lut", lut)
    except Exception:
        pass
    return lut


def _patch_prompt_encoder_compact() -> None:
    """A5: Patch `strata_tokenizer.PromptEncoder` to store compact `array('i')` instead of `list[int]`."""
    try:
        import strata_tokenizer as _st
    except Exception:
        return
    PE = getattr(_st, "PromptEncoder", None)
    if PE is None or getattr(PE, "_agx_compact_i32", False):
        return
    common_prefix_len = _st.common_prefix_len
    plain_agree_until = _st.plain_agree_until

    def _to_compact(seq):
        if array.array("i").itemsize != 4:
            return list(seq)
        if isinstance(seq, array.array) and seq.typecode == "i":
            return seq
        try:
            return array.array("i", seq)
        except (OverflowError, TypeError, ValueError):
            return list(seq)

    def _encode_core(self, text: str, plain=(), store: bool = True):
        plain = tuple(sorted(plain))
        with self.lock:
            entries = self.entries
        margin = self.tok.max_special_len - 1
        src, cut_k, best_cut = None, -1, -1
        tlen = len(text)
        for e in entries:
            if best_cut >= 0:
                et = e[0]
                need = best_cut + margin + 1
                if len(et) < need or tlen < need or et[best_cut] != text[best_cut]:
                    continue
            same = plain_agree_until(e[1], plain, common_prefix_len(e[0], text))
            k = bisect.bisect_right(e[3], same - margin) - 1
            if k >= 0 and (src is None or e[3][k] > best_cut):
                src, cut_k = e, k
                best_cut = e[3][k]
        enc_arr = getattr(self.tok, "encode_marked_array", None)
        if src is None:
            raw_ids, marks = (
                enc_arr(text, parse_special=True, plain=plain)
                if callable(enc_arr)
                else self.tok.encode_marked(text, parse_special=True, plain=plain)
            )
            ids = _to_compact(raw_ids)
            ends, counts = [m[0] for m in marks], [m[1] for m in marks]
            self.last_reused = 0
        else:
            c, n = src[3][cut_k], src[4][cut_k]
            rest = tuple((max(x - c, 0), y - c) for x, y in plain if y > c)
            tail, marks = (
                enc_arr(text[c:], parse_special=True, plain=rest)
                if callable(enc_arr)
                else self.tok.encode_marked(text[c:], parse_special=True, plain=rest)
            )
            base_ids = src[2]
            if isinstance(base_ids, array.array) and base_ids.typecode == "i":
                ids = base_ids[:n]
                if tail:
                    try:
                        ids.extend(tail)
                    except (OverflowError, TypeError, ValueError):
                        ids = ids.tolist() + list(tail)
            else:
                ids = list(base_ids[:n]) + (tail.tolist() if isinstance(tail, array.array) else list(tail))
            ends = src[3][:cut_k + 1] + [c + m[0] for m in marks]
            counts = src[4][:cut_k + 1] + [n + m[1] for m in marks]
            self.last_reused = c
        if not store:
            return ids
        old = src if src is not None and 2 * src[3][cut_k] > len(src[0]) else None
        with self.lock:
            self.entries = [(text, plain, ids, ends, counts)] + [e for e in self.entries if e is not old][:self.keep - 1]
        return ids

    def encode_array(self, text: str, plain=(), store: bool = True):
        ids = _encode_core(self, text, plain=plain, store=store)
        if isinstance(ids, array.array) and ids.typecode == "i":
            return array.array("i", ids) if store else ids
        return _to_compact(ids)

    def encode(self, text: str, plain=(), store: bool = True) -> list[int]:
        ids = _encode_core(self, text, plain=plain, store=store)
        return ids.tolist() if isinstance(ids, array.array) else list(ids)

    def forget(self, ids) -> None:
        target_arr = _to_compact(ids)
        target_list = ids.tolist() if isinstance(ids, array.array) else list(ids)

        def _same(stored) -> bool:
            if type(stored) is type(target_arr):
                return stored == target_arr
            return (stored.tolist() if isinstance(stored, array.array) else stored) == target_list

        with self.lock:
            self.entries = [e for e in self.entries if not _same(e[2])]

    PE._encode_core = _encode_core
    PE.encode_array = encode_array
    PE.encode = encode
    PE.forget = forget
    PE._agx_compact_i32 = True


def lockfree_stats_enabled() -> bool:
    """Lock-free per-slot `_note` / `_progress` (default ON unless `STRATA_LOCKFREE_STATS=0`)."""
    raw = os.environ.get("STRATA_LOCKFREE_STATS")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in ("1", "true", "on", "yes")
    return True


def gc_freeze_enabled() -> bool:
    """Opt-in post-load `gc.freeze()` + Gen0/1/2 threshold tuning (`STRATA_PY_GC_FREEZE=1`,
    or enabled automatically when `STRATA_FAST_PROMPT_PREP=1` / `STRATA_SSE_FAST_BATCH=1`
    unless explicitly set to `0`)."""
    raw = os.environ.get("STRATA_PY_GC_FREEZE")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in ("1", "true", "on", "yes")
    return (
        os.environ.get("STRATA_FAST_PROMPT_PREP", "0").strip() == "1"
        or os.environ.get("STRATA_SSE_FAST_BATCH", "0").strip() == "1"
    )


def maybe_freeze_gc_once() -> bool:
    """Run `gc.collect(); gc.freeze(); gc.set_threshold(50000, 20, 20)` once post-load."""
    global _GC_FROZEN_ONCE
    if not gc_freeze_enabled():
        return False
    with _GC_FREEZE_LOCK:
        if _GC_FROZEN_ONCE:
            return False
        _GC_FROZEN_ONCE = True
    try:
        gc.collect()
        if hasattr(gc, "freeze"):
            gc.freeze()
        gc.set_threshold(50000, 20, 20)
        return True
    except Exception:
        return False


def _get_vision_prep_pool() -> ThreadPoolExecutor:
    global _VISION_PREP_POOL
    pool = _VISION_PREP_POOL
    if pool is not None:
        return pool
    with _VISION_POOL_LOCK:
        if _VISION_PREP_POOL is None:
            n_workers = min(12, max(2, os.cpu_count() or 4))
            _VISION_PREP_POOL = ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="strata-vis-prep")
        return _VISION_PREP_POOL


def _tls_predecode_map() -> dict[int, tuple[Any, bytes, str]] | None:
    return getattr(_VISION_PREDECODE_TLS, "map", None)


def lookup_predecoded_image(src: Any) -> tuple[bytes, str] | None:
    """Return `(normalized_bytes, sha256_key_32)` if `src` was already decoded on this request thread."""
    cmap = _tls_predecode_map()
    if not cmap:
        return None
    entry = cmap.get(id(src))
    if entry is not None and entry[0] is src:
        return entry[1], entry[2]
    return None


def store_predecoded_image(src: Any, data: bytes, key: str) -> None:
    cmap = _tls_predecode_map()
    if cmap is not None:
        cmap[id(src)] = (src, data, key)


def predecode_images_parallel(
    sources: list[Any],
    load_fn: Callable[[str], bytes],
    norm_fn: Callable[[bytes], bytes],
    cancel: threading.Event | None = None,
    cancel_exc_cls: type[BaseException] = RuntimeError,
) -> list[tuple[bytes, str]]:
    """Decode, normalize, and SHA-256 hash `sources` ONCE, in parallel across C GIL-releasing workers."""
    if not sources:
        return []
    n = len(sources)
    results: list[tuple[bytes, str] | None] = [None] * n
    missing: list[int] = []
    for idx, src in enumerate(sources):
        hit = lookup_predecoded_image(src)
        if hit is not None:
            results[idx] = hit
        else:
            missing.append(idx)

    if not missing:
        return [r for r in results if r is not None]

    def _one(src: Any) -> tuple[bytes, str]:
        if cancel is not None and cancel.is_set():
            raise cancel_exc_cls()
        raw = src if isinstance(src, bytes) else load_fn(src)
        data = norm_fn(raw)
        key = hashlib.sha256(data).hexdigest()[:32]
        return data, key

    if len(missing) == 1:
        idx = missing[0]
        res = _one(sources[idx])
        results[idx] = res
        store_predecoded_image(sources[idx], res[0], res[1])
    else:
        pool = _get_vision_prep_pool()
        futs = [(idx, pool.submit(_one, sources[idx])) for idx in missing]
        first_exc: BaseException | None = None
        for idx, fut in futs:
            try:
                res = fut.result()
                results[idx] = res
                store_predecoded_image(sources[idx], res[0], res[1])
            except BaseException as exc:  # noqa: BLE001
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc

    return [r for r in results if r is not None]


def _reasoning_digest(key: str) -> bytes:
    return hashlib.blake2b(key.encode("utf-8", "surrogatepass"), digest_size=16).digest()


def orjson_http_enabled() -> bool:
    """Opt-in C-speed `orjson` HTTP JSON codec (`STRATA_ORJSON_HTTP=1`, or with fast prompt/SSE)."""
    if _orjson is None:
        return False
    raw = os.environ.get("STRATA_ORJSON_HTTP")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in ("1", "true", "on", "yes")
    return (
        os.environ.get("STRATA_FAST_PROMPT_PREP", "0").strip() == "1"
        or os.environ.get("STRATA_SSE_FAST_BATCH", "0").strip() == "1"
    )


def fast_json_dumps_bytes(obj: Any) -> bytes:
    """Serialize JSON to UTF-8 bytes using `orjson` when enabled, with fail-closed stdlib fallback."""
    if orjson_http_enabled() and _orjson is not None:
        try:
            return _orjson.dumps(obj)
        except (TypeError, ValueError):
            pass
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def fast_json_loads(raw: bytes | bytearray | memoryview | str) -> Any:
    """Parse JSON using `orjson` when enabled, with fail-closed stdlib fallback."""
    if orjson_http_enabled() and _orjson is not None:
        try:
            return _orjson.loads(raw)
        except (TypeError, ValueError):
            pass
    if isinstance(raw, (bytes, bytearray, memoryview)):
        raw = bytes(raw).decode("utf-8")
    return json.loads(raw)


def _extract_engine_batch_size(engine: Any) -> int:
    """Best-effort detection of configured engine `--batch` slot count."""
    if engine is None:
        return 0
    for attr in ("batch", "batch_size", "slots"):
        val = getattr(engine, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    slot_q = getattr(engine, "slot_q", None)
    if isinstance(slot_q, (list, tuple)) and len(slot_q) > 0:
        return len(slot_q)
    spawn = getattr(engine, "spawn", None)
    if spawn and len(spawn) > 1 and isinstance(spawn[1], (list, tuple)):
        args = spawn[1]
        for idx, tok in enumerate(args):
            if tok == "--batch" and idx + 1 < len(args):
                try:
                    n = int(args[idx + 1])
                    if n > 0:
                        return n
                except ValueError:
                    pass
            elif isinstance(tok, str) and tok.startswith("--batch="):
                try:
                    n = int(tok.split("=", 1)[1])
                    if n > 0:
                        return n
                except ValueError:
                    pass
    return 0


def resolve_prompt_encoder_keep(engine: Any, current_keep: int) -> int:
    """Compute target `PromptEncoder.keep = max(64, batch * 2)` under multi-slot / AGX fast prep."""
    base = max(1, int(current_keep or 4))
    explicit = os.environ.get("STRATA_PROMPT_ENCODER_KEEP", "").strip()
    if explicit:
        try:
            v = int(explicit)
            if v > 0:
                return max(base, v)
        except ValueError:
            pass
    batch = _extract_engine_batch_size(engine)
    fast_active = (
        batch >= 2
        or os.environ.get("STRATA_FAST_PROMPT_PREP", "0").strip() == "1"
        or os.environ.get("STRATA_MSG_PREFIX_CACHE", "0").strip() in ("1", "2")
        or os.environ.get("STRATA_FAST_MARKED_TOK", "0").strip() == "1"
        or os.environ.get("STRATA_NVME_PERSIST", "0").strip() == "1"
    )
    if fast_active:
        return max(base, 64, batch * 2)
    return base


def _refresh_env_settings(cfg: dict | None = None) -> None:
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k in (
            "STRATA_LOCKFREE_STATS",
            "STRATA_PY_GC_FREEZE",
            "STRATA_DEBUG",
            "STRATA_PROMPT_ENCODER_KEEP",
            "STRATA_ORJSON_HTTP",
        ):
            if k in cfg["env"] and cfg["env"][k] is not None:
                os.environ.setdefault(k, str(cfg["env"][k]))
    ns = _SERVER_NS
    ns["LOCKFREE_STATS"] = lockfree_stats_enabled()
    ns["PY_GC_FREEZE"] = gc_freeze_enabled()
    ns["ORJSON_HTTP"] = orjson_http_enabled()


def install(server_ns: dict[str, Any]) -> None:
    """Install S2, S4, A3, A4, A5 optimizations onto `serve.server` cleanly."""
    global _SERVER_NS
    _SERVER_NS = server_ns
    _refresh_env_settings()
    if server_ns.get("_agx_gil_perf_installed"):
        return

    Service = server_ns["Service"]
    Vision = server_ns["Vision"]
    ClientGone = server_ns["ClientGone"]
    RATE_MIN_SPAN_S = server_ns["RATE_MIN_SPAN_S"]

    # ------------------------------------------------------------------
    # A5 + A4 init attributes on Service.__init__
    # ------------------------------------------------------------------
    orig_init = Service.__init__

    def _agx_gil_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._reasoning_lock = threading.Lock()
        self._reasoning_bytes = 0
        self._reasoning_raw_keys: dict[bytes, str] = {}
        self._progress_print_lock = threading.Lock()
        self._last_global_progress_mono = 0.0
        prompts = getattr(self, "prompts", None)
        if prompts is not None and hasattr(prompts, "keep"):
            prompts.keep = resolve_prompt_encoder_keep(getattr(self, "engine", None), int(prompts.keep))

    Service.__init__ = _agx_gil_init

    # ------------------------------------------------------------------
    # S2: Lock-Free Per-Slot Stats (`Service._note` / `_progress`)
    # ------------------------------------------------------------------
    orig_note = Service._note
    orig_progress = Service._progress

    def _agx_note(self, n, evs, st=None, rate=None):
        if st is None or not lockfree_stats_enabled():
            return orig_note(self, n, evs, st, rate)
        # Private per-request dict `st`: zero global `status_lock` contention!
        st["generated"] = n
        is_first = st.get("first_token") is None
        if is_first:
            now_wall = time.time()
            st["first_token"] = now_wall
            st["_rate_mono"] = time.monotonic()
            (self.rate if rate is None else rate).append((now_wall, n))
        elif (n & 15) == 0:
            now_mono = time.monotonic()
            if now_mono - st.get("_rate_mono", 0.0) >= 0.05:
                st["_rate_mono"] = now_mono
                (self.rate if rate is None else rate).append((time.time(), n))
        if evs:
            want_tail = getattr(self, "monitor", None) is not None
            for ev in evs:
                kind = ev.kind
                if kind == "reasoning":
                    st["phase"] = "thinking"
                elif kind == "content":
                    st["phase"] = "answering"
                elif kind == "tool_start":
                    st["phase"], st["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif kind == "tool_call":
                    st["phase"] = "tool call complete"
                if want_tail and ev.text:
                    st["tail"] = ((st.get("tail") or "") + ev.text)[-600:]

    def _agx_progress(self, last_print, every=1.0, st=None):
        if st is None or not lockfree_stats_enabled():
            return orig_progress(self, last_print, every=every, st=st)
        now = time.time()
        if now - last_print < every:
            return last_print
        # Under concurrent multi-slot load (24-36 slots), aggregate stdout progress lines to <= 1 Hz.
        if len(getattr(self, "live_reqs", ())) > 1 and last_print > 0:
            now_m = time.monotonic()
            plock = getattr(self, "_progress_print_lock", None)
            if plock is not None:
                with plock:
                    if now_m - getattr(self, "_last_global_progress_mono", 0.0) < every:
                        return now
                    self._last_global_progress_mono = now_m
        el = now - st.get("started", now)
        ft = st.get("first_token")
        if ft is None:
            pr = getattr(self.engine, "progress", None)
            done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{st.get('prompt_tokens', 0):,}"
            print(f"[strata] reading the prompt: {done} tokens, {el:.0f} s so far", flush=True)
        else:
            rate_val = st["generated"] / max(RATE_MIN_SPAN_S, now - ft)
            limit = (
                f"budget {st['thinking_budget']} (max {st.get('max_tokens')})"
                if st.get("phase") == "thinking" and st.get("thinking_budget")
                else f"max {st.get('max_tokens')}"
            )
            print(
                f"[strata] {st.get('phase')}: {st['generated']} of {limit} tokens, {rate_val:.1f} tok/s, {el:.0f} s",
                flush=True,
            )
        return now

    Service._note = _agx_note
    Service._progress = _agx_progress

    # ------------------------------------------------------------------
    # S4: Post-load `gc.freeze()` + GC Tuning
    # ------------------------------------------------------------------
    orig_load = Service.load

    def _agx_load_with_gc_freeze(self, *args, **kwargs):
        res = orig_load(self, *args, **kwargs)
        maybe_freeze_gc_once()
        return res

    Service.load = _agx_load_with_gc_freeze

    # ------------------------------------------------------------------
    # A4: Thread-safe 16B blake2b `recent_reasoning` (32 MiB cap, debug-gated miss log)
    # ------------------------------------------------------------------
    def _agx_remember_reasoning(self, ids, thinking, content, calls, reasoning):
        key = self._answer_key(content, calls)
        if key and not reasoning and thinking:
            print(f"[strata] reasoning not remembered: the reply ({len(key)} chars) had no thinking", flush=True)
        if not key or not reasoning:
            return
        from serve.agx.reasoning_loop_breaker import (
            sanitize_historical_reasoning as _san_hist,
            sanitize_looped_think_enabled as _san_on,
        )
        if _san_on():
            reasoning = _san_hist(reasoning)
        dkey = _reasoning_digest(key)
        ctx_tail = self.tok.decode(ids[-160:])
        debug_on = os.environ.get("STRATA_DEBUG") == "1"
        lock = getattr(self, "_reasoning_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._reasoning_lock = lock
        with lock:
            # Re-sync byte counter if external code (e.g. tests) called `recent_reasoning.clear()`.
            if not self.recent_reasoning:
                self._reasoning_bytes = 0
                raw_map = getattr(self, "_reasoning_raw_keys", None)
                if raw_map is not None:
                    raw_map.clear()
            written = self.recent_reasoning.get(dkey)
            if written is None:
                written = []
                self.recent_reasoning[dkey] = written
            added_bytes = len(ctx_tail) + len(reasoning) + 64
            written.append((ctx_tail, reasoning))
            self._reasoning_bytes = getattr(self, "_reasoning_bytes", 0) + added_bytes
            if len(written) > 32:
                evicted = written[:-32]
                del written[:-32]
                for ec, er in evicted:
                    self._reasoning_bytes = max(0, self._reasoning_bytes - (len(ec) + len(er) + 64))
            self.recent_reasoning.move_to_end(dkey)
            if debug_on:
                raw_map = getattr(self, "_reasoning_raw_keys", None)
                if raw_map is None:
                    raw_map = {}
                    self._reasoning_raw_keys = raw_map
                raw_map[dkey] = key[:2048]
            while (
                len(self.recent_reasoning) > _REASONING_CACHE_MAX_ENTRIES
                or self._reasoning_bytes > _REASONING_CACHE_MAX_BYTES
            ) and len(self.recent_reasoning) > 1:
                old_k, old_entries = self.recent_reasoning.popitem(last=False)
                for oc, or_ in old_entries:
                    self._reasoning_bytes = max(0, self._reasoning_bytes - (len(oc) + len(or_) + 64))
                raw_map = getattr(self, "_reasoning_raw_keys", None)
                if raw_map is not None:
                    raw_map.pop(old_k, None)

    def _agx_restore_reasoning(self, messages, log=True):
        if not self.recent_reasoning:
            return
        lock = getattr(self, "_reasoning_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._reasoning_lock = lock
        debug_on = os.environ.get("STRATA_DEBUG") == "1"
        for i, m in enumerate(messages):
            if m.get("role") != "assistant" or (m.get("reasoning_content") or "").strip():
                continue
            key = self._answer_key(m.get("content"), m.get("tool_calls"))
            if not key:
                continue
            dkey = _reasoning_digest(key)
            with lock:
                entries = self.recent_reasoning.get(dkey)
                entries_snap = list(entries) if entries else None
                if entries_snap is not None:
                    self.recent_reasoning.move_to_end(dkey)
            r = self._reasoning_for(entries_snap, messages[i - 1] if i else None)
            if r:
                from serve.agx.reasoning_loop_breaker import (
                    sanitize_historical_reasoning as _san_hist,
                    sanitize_looped_think_enabled as _san_on,
                )
                m["reasoning_content"] = _san_hist(r) if _san_on() else r
            elif debug_on and log and m is messages[-2 if len(messages) > 1 else -1]:
                with lock:
                    raw_map = getattr(self, "_reasoning_raw_keys", None)
                    candidates = list(raw_map.values()) if raw_map else []
                    n_cached = len(self.recent_reasoning)
                if candidates:
                    best = max(candidates, key=lambda k: len(os.path.commonprefix([k, key])))
                    n = len(os.path.commonprefix([best, key]))
                    print(
                        f"[strata] reasoning not restored: the previous answer ({len(key)} chars) matches none of the "
                        f"last {n_cached}; nearest ({len(best)} chars) differs at char {n}: "
                        f"sent {key[n:n + 40]!r}, written {best[n:n + 40]!r}",
                        flush=True,
                    )

    Service._remember_reasoning = _agx_remember_reasoning
    Service._restore_reasoning = _agx_restore_reasoning

    # ------------------------------------------------------------------
    # A3: Single-Pass Parallel Vision Base64 + SHA-256 Pre-Decode
    # ------------------------------------------------------------------
    orig_prepare = Service._prepare

    def _agx_prepare_vision_scope(self, messages, tools, kwargs, max_new, force, req, cancel, retained):
        prev_map = getattr(_VISION_PREDECODE_TLS, "map", None)
        _VISION_PREDECODE_TLS.map = {}
        try:
            return orig_prepare(self, messages, tools, kwargs, max_new, force, req, cancel, retained)
        finally:
            _VISION_PREDECODE_TLS.map = prev_map

    Service._prepare = _agx_prepare_vision_scope

    orig_vision_all_cached = Service._vision_all_cached

    def _agx_vision_all_cached(self, sources: list, *, strict: bool = True) -> bool:
        v = self.vision
        if v is None:
            return False
        # When in a live `_prepare` scope and `v` is non-elastic or already alive, `_vision_up()` is a pure no-op.
        # Pre-decode/hash in parallel ONCE (populating TLS for `encode_all`) if strict validation or elastic check needed,
        # or short-circuit redundant cache-lock checks when `_vision_up()` will do nothing!
        in_prep = _tls_predecode_map() is not None
        if in_prep and (not getattr(v, "elastic", False) or (hasattr(v, "alive") and v.alive())):
            # `encode_all()` runs on the very next line and validates/decodes in parallel once.
            return True
        return orig_vision_all_cached(self, sources, strict=strict)

    Service._vision_all_cached = _agx_vision_all_cached

    orig_vis_all_cached = Vision.all_cached

    def _agx_vis_all_cached(self, sources: list, *, strict: bool = False) -> bool:
        try:
            decoded = predecode_images_parallel(sources, self.load, self.normalize)
            with self.lock:
                self._ensure_dir()
                return all(key in self.cache for _data, key in decoded)
        except (ValueError, OSError):
            if strict:
                raise
            return False

    Vision.all_cached = _agx_vis_all_cached

    orig_vis_encode_all = Vision.encode_all

    def _agx_vis_encode_all(self, sources: list, cancel=None) -> list:
        if len(sources) >= 2 and "encode" not in getattr(self, "__dict__", {}):
            # Speculatively pre-decode + normalize + SHA-256 in parallel once; defer any errors
            # to the sequential loop so cancel-between-pictures and error ordering stay 100% exact.
            try:
                decoded = predecode_images_parallel(
                    sources, self.load, self.normalize, cancel=cancel, cancel_exc_cls=ClientGone
                )
                for src, (data, key) in zip(sources, decoded):
                    store_predecoded_image(src, data, key)
            except (ValueError, OSError):
                pass
        return orig_vis_encode_all(self, sources, cancel=cancel)

    Vision.encode_all = _agx_vis_encode_all

    orig_vis_encode = Vision.encode

    def _agx_vis_encode(self, source, keep=()):
        hit = lookup_predecoded_image(source)
        if hit is not None:
            data, _key = hit
            # Passing normalized `bytes` avoids re-decoding base64; Vision.normalize() is O(1) magic check on PNG/JPEG.
            return orig_vis_encode(self, data, keep=keep)
        return orig_vis_encode(self, source, keep=keep)

    Vision.encode = _agx_vis_encode

    # ------------------------------------------------------------------
    # S4: Incremental `reasoning_repeat_coverage` installed into `server` & `server_parts.base`
    # ------------------------------------------------------------------
    try:
        from serve.server_parts import base as _srv_base
        inc_cov = _make_incremental_repeat_coverage(
            _srv_base.LOOP_TAIL_CHARS,
            _srv_base.LOOP_TAIL_PERIOD,
            _srv_base.LOOP_HISTORY_WORDS,
        )
        _srv_base.reasoning_repeat_coverage = inc_cov
        _srv_base.IncrementalRepeatTracker = IncrementalRepeatTracker
        server_ns["reasoning_repeat_coverage"] = inc_cov
        server_ns["IncrementalRepeatTracker"] = IncrementalRepeatTracker
    except Exception:
        pass

    # ------------------------------------------------------------------
    # A2: Fast `Detokenizer` ASCII LUT & `ToolMarkupHold` `'<' not in text`
    # ------------------------------------------------------------------
    try:
        from serve.server_parts import core as _srv_core
        Detok = _srv_core.Detokenizer
        if not getattr(Detok, "_agx_ascii_fast", False):
            orig_detok_init = Detok.__init__
            orig_detok_push = Detok.push

            def _agx_detok_init(self, tok):
                orig_detok_init(self, tok)
                self._has_pending = False
                self._ascii_lut = _build_ascii_lut(tok) if self.inc is not None else None

            def _agx_detok_pending(self) -> bool:
                if self.inc is not None:
                    return self._has_pending
                return self.tok.decode(self.ids).endswith("\ufffd")

            def _agx_detok_push(self, t: int) -> str:
                if self.inc is not None:
                    if not self._has_pending:
                        lut = self._ascii_lut
                        if lut is not None and 0 <= t < len(lut):
                            s = lut[t]
                            if s is not None:
                                return s
                        raw = self.tok.token_bytes(t)
                        if raw.isascii():
                            return raw.decode("ascii")
                        out = self.inc.decode(raw)
                        self._has_pending = bool(self.inc.getstate()[0])
                        return out
                    out = self.inc.decode(self.tok.token_bytes(t))
                    self._has_pending = bool(self.inc.getstate()[0])
                    return out
                return orig_detok_push(self, t)

            Detok.__init__ = _agx_detok_init
            Detok.pending = _agx_detok_pending
            Detok.push = _agx_detok_push
            Detok._agx_ascii_fast = True

        TMH = _srv_core.ToolMarkupHold
        if not getattr(TMH, "_agx_lt_fast", False):
            orig_tmh_opener = TMH._opener

            def _agx_tmh_send(self, ev):
                text = ev.text
                if text:
                    self.sent.append(text)
                    self.prev = (self.prev + text)[-16:]
                    if "`" in text:
                        self.fences += text.count("```")
                return ev

            def _agx_tmh_opener(self, text: str) -> int:
                if "<" not in text:
                    return -1
                return orig_tmh_opener(self, text)

            TMH._send = _agx_tmh_send
            TMH._opener = _agx_tmh_opener
            TMH._agx_lt_fast = True
    except Exception:
        pass

    # ------------------------------------------------------------------
    # A5: Compact `array('i')` PromptEncoder + Optional `orjson` Handler._json fast path
    # ------------------------------------------------------------------
    _patch_prompt_encoder_compact()

    orig_make_handler = server_ns.get("make_handler")
    v1_aliases = server_ns.get("V1_V1_ALIASES") or {}
    anthropic_error_type = server_ns.get("anthropic_error_type")
    if callable(orig_make_handler):
        def _agx_orjson_make_handler(svc):
            BaseHandler = orig_make_handler(svc)

            class AgxOrjsonHandler(BaseHandler):
                def _json(self, code, obj, headers=None, retry_after=None):
                    if not orjson_http_enabled() or _orjson is None:
                        return super()._json(code, obj, headers=headers, retry_after=retry_after)
                    raw_path = getattr(self, "path", "") or ""
                    path = raw_path.split("?")[0].rstrip("/")
                    rec = getattr(self, "record", None)
                    if (
                        code >= 400
                        and isinstance(obj, dict)
                        and isinstance(obj.get("error"), dict)
                        and v1_aliases.get(path, path) in ("/v1/messages", "/v1/messages/count_tokens")
                    ):
                        request_id = "req_" + (rec["id"] if isinstance(rec, dict) and "id" in rec else uuid.uuid4().hex[:12])
                        err_type = (
                            anthropic_error_type(code, obj["error"].get("type"))
                            if callable(anthropic_error_type)
                            else obj["error"].get("type")
                        )
                        error = {**obj["error"], "type": err_type}
                        obj = {"type": "error", **obj, "error": error, "request_id": request_id}
                        headers = {**(headers or {}), "request-id": request_id}
                    try:
                        body = _orjson.dumps(obj)
                    except (TypeError, ValueError):
                        return super()._json(code, obj, headers=headers, retry_after=retry_after)
                    if rec is not None:
                        if len(body) > 1_048_576:
                            raw_txt = body[:1_048_576].decode("utf-8", errors="replace")
                            resp_text, resp_truncated = raw_txt[:262144], True
                        elif hasattr(svc, "_bounded_pretty_json"):
                            resp_text, resp_truncated = svc._bounded_pretty_json(obj)
                        else:
                            resp_text, resp_truncated = body.decode("utf-8", errors="replace"), False
                        slock = getattr(svc, "status_lock", None)
                        if slock is not None:
                            with slock:
                                rec["http_status"] = code
                                rec.update(response=resp_text, response_truncated=resp_truncated)
                                if isinstance(obj, dict):
                                    for key in ("error", "usage", "timings"):
                                        if key in obj:
                                            rec[key] = obj[key]
                        else:
                            rec["http_status"] = code
                            rec.update(response=resp_text, response_truncated=resp_truncated)
                            if isinstance(obj, dict):
                                for key in ("error", "usage", "timings"):
                                    if key in obj:
                                        rec[key] = obj[key]
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    for k, v in (headers or {}).items():
                        self.send_header(k, str(v))
                    if retry_after is not None:
                        self.send_header("Retry-After", str(retry_after))
                    cors_fn = getattr(self, "_cors", None)
                    if callable(cors_fn):
                        cors_fn()
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            AgxOrjsonHandler.__name__ = BaseHandler.__name__
            return AgxOrjsonHandler

        server_ns["make_handler"] = _agx_orjson_make_handler

    server_ns["predecode_images_parallel"] = predecode_images_parallel
    server_ns["lookup_predecoded_image"] = lookup_predecoded_image
    server_ns["store_predecoded_image"] = store_predecoded_image
    server_ns["maybe_freeze_gc_once"] = maybe_freeze_gc_once
    server_ns["fast_json_dumps_bytes"] = fast_json_dumps_bytes
    server_ns["fast_json_loads"] = fast_json_loads
    server_ns["resolve_prompt_encoder_keep"] = resolve_prompt_encoder_keep
    server_ns["_agx_gil_perf_installed"] = True
