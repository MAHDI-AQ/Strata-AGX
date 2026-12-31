"""Strata-AGX reasoning loop breaker and historical reasoning sanitizer.

Implements two fast, low-false-positive online detectors for `<think>` loops
plus a backward-compatible word-chain detector and an idempotent sanitizer for
completed historical assistant reasoning blocks:

- Mode A (`doorway`): detects doorway paralysis where the model repeatedly
  announces it will emit the final answer without actually closing `</think>`.
  Closes thinking with a bare closing tag (`</think>`) to preserve the last
  thought without biasing away from `<tool_call>`.
- Mode B (`spin` / `word_chain`): detects semantic spinning via zlib ratio,
  3-word shingle coverage, or unpunctuated word chains, shielded by both a
  novel-token velocity collapse gate and monotonic/open-code-fence vetoes.
  Closes thinking with an action-neutral transition plus `</think>`.

Both runtime switches default OFF (`0`) so upstream behavior stays unchanged
unless explicitly enabled via `STRATA_AGX_LOOP_BREAKER=1` or
`STRATA_SANITIZE_LOOPED_THINK=1`.
"""
from __future__ import annotations

import bisect
import collections
import hashlib
import os
import re
import threading
import zlib
from typing import Sequence

LOOP_BREAKER_CHECK_EVERY = 64
MAX_LOOP_RECOVERIES = 2

SANITIZE_TRIM_MARKER = "[repetitive tail trimmed]"

_TRUTHY = ("1", "true", "yes", "on")

_WORD_CHAIN_TAIL_CHARS = 16384
_WORD_CHAIN_MIN_WORDS = 300
_WORD_CHAIN_SPLIT_RE = re.compile(r"[\n.!?;:()\[\]{}]")

_DOORWAY_TAIL_CHARS = 1400
_DOORWAY_MIN_WORDS = 40
_DOORWAY_LAST_CLAUSES = 10
_DOORWAY_MIN_MATCHED_CLAUSES = 5
_DOORWAY_RECENT_TOKS = 96
_DOORWAY_PRIOR_TOKS = 512
_DOORWAY_MAX_NOVEL_TOK_RATIO = 0.22
_DOORWAY_MAX_UNIQUE_WORD_RATIO = 0.55

_CLAUSE_SPLIT_RE = re.compile(r"[.!?\n\[\]]+")
_EXIT_INTENT_RE = re.compile(
    r"(?:"
    r"end\s+(?:my\s+)?turn"
    r"|(?:write|writing|output|outputting|give|giving|send|sending|produce|deliver)\s+"
    r"(?:the\s+|this\s+|my\s+)?(?:final\s+)?(?:response|answer|reply|output|it|now)"
    r"|here\s+it\s+is"
    r"|final\s+answer"
    r"|outputting\s+now"
    r"|writing\s+now"
    r"|writing\s+response"
    r"|stop\s+deliberating"
    r"|no\s+more\s+deliberation"
    r"|done\s+thinking"
    r"|time\s+to\s+(?:answer|respond|write|output)"
    r"|(?:let\s+me|i(?:'ll|\s+will|\s+am\s+going\s+to|'m\s+going\s+to|\s+need\s+to))\s+"
    r"(?:just\s+)?(?:write|output|send|give|stop\s+and\s+(?:just\s+)?write)"
    r")",
    re.IGNORECASE,
)

_SPIN_TAIL_CHARS = 1600
_SPIN_MIN_WORDS = 240
_SPIN_ZLIB_RATIO_THRESHOLD = 4.2
_SPIN_SHINGLE_WINDOW_WORDS = 600
_SPIN_SHINGLE_MIN_COVERAGE = 0.45
_SPIN_MIN_TOKS = 384
_SPIN_RECENT_TOKS = 256
_SPIN_PRIOR_TOKS = 1024
_SPIN_MAX_NOVEL_TOK_RATIO = 0.05
_SPIN_WORD_RECENT = 200
_SPIN_WORD_PRIOR = 800
_SPIN_MAX_NOVEL_WORD_RATIO = 0.045
_SPIN_MIN_INCREASING_INTS = 5
_SPIN_FENCE_FALLBACK_CHARS = 32768

_NORM_WORD_RE = re.compile(r"[a-z0-9']+")
_INT_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+)(?![A-Za-z0-9_])")
_IDENT_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{3,}")

_SANITIZE_MIN_LEN = 4096
_SANITIZE_SCAN_START = 2048
_SANITIZE_SCAN_STEP = 512
_SANITIZE_BACKOFF_STEP = 2048
_SANITIZE_WALKBACK = 800
_SANITIZE_MIN_KEEP = 512
_SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")

_SANITIZE_CACHE_MAX = 2048
_SANITIZE_CACHE: collections.OrderedDict[tuple[int, bytes], str | None] = collections.OrderedDict()
_SANITIZE_CACHE_LOCK = threading.Lock()


def advance_fence_parity(is_open: bool, carry: str, chunk: str) -> tuple[bool, str]:
    """Incrementally track triple-backtick code-fence parity across streamed chunks.

    Returns `(updated_is_open, updated_carry)` in O(len(chunk)) time without
    rescanning earlier reasoning text.
    """
    if not chunk:
        return is_open, carry
    s = carry + chunk
    i = 0
    n = len(s)
    while True:
        j = s.find("```", i)
        if j < 0:
            break
        is_open = not is_open
        i = j + 3
    return is_open, s[max(i, n - 2):]


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in _TRUTHY


def loop_breaker_enabled() -> bool:
    """Return True when `STRATA_AGX_LOOP_BREAKER` is enabled (default OFF)."""
    return _env_flag("STRATA_AGX_LOOP_BREAKER")


def sanitize_looped_think_enabled() -> bool:
    """Return True when `STRATA_SANITIZE_LOOPED_THINK` is enabled (default OFF)."""
    return _env_flag("STRATA_SANITIZE_LOOPED_THINK")


def reasoning_word_chain(text: str) -> bool:
    """Return True if the trailing 16384 chars hold a >= 300-word unpunctuated chain."""
    if not text:
        return False
    tail = text[-_WORD_CHAIN_TAIL_CHARS:]
    for segment in _WORD_CHAIN_SPLIT_RE.split(tail):
        if len(segment.split()) >= _WORD_CHAIN_MIN_WORDS:
            return True
    return False


def _has_increasing_progression(values: list[int], min_len: int = _SPIN_MIN_INCREASING_INTS) -> bool:
    """Return True if `values` contains a strictly increasing subsequence of length >= min_len."""
    if len(values) < min_len:
        return False
    tails: list[int] = []
    for v in values:
        pos = bisect.bisect_left(tails, v)
        if pos == len(tails):
            tails.append(v)
            if len(tails) >= min_len:
                return True
        else:
            tails[pos] = v
    return False


def _shingle_3_coverage(words: list[str]) -> float:
    """Share of words covered by 3-word shingles occurring at least 3 times."""
    if len(words) < 3:
        return 0.0
    grams = [(words[i], words[i + 1], words[i + 2]) for i in range(len(words) - 2)]
    counts = collections.Counter(grams)
    covered: set[int] = set()
    for i, gram in enumerate(grams):
        if counts[gram] >= 3:
            covered.add(i)
            covered.add(i + 1)
            covered.add(i + 2)
    return len(covered) / len(words)


def detect_doorway_paralysis(
    text: str,
    recent_token_ids: Sequence[int] | None = None,
) -> tuple[bool, float]:
    """Mode A detector: repeated exit-intent clauses inside `<think>` without closing.

    Returns `(triggered, score)` where `score` is the fraction of inspected
    trailing clauses matching exit-intent phrasing.
    """
    if not text:
        return False, 0.0
    tail = text[-_DOORWAY_TAIL_CHARS:]
    if "```" in tail or "<tool_call>" in tail or "<function=" in tail:
        return False, 0.0
    if len(tail.split()) < _DOORWAY_MIN_WORDS:
        return False, 0.0
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(tail) if c.strip()][-_DOORWAY_LAST_CLAUSES:]
    if len(clauses) < _DOORWAY_MIN_MATCHED_CLAUSES:
        return False, 0.0
    matched = sum(1 for c in clauses if _EXIT_INTENT_RE.search(c))
    if matched < _DOORWAY_MIN_MATCHED_CLAUSES:
        return False, 0.0

    tok_low = False
    if recent_token_ids is not None and len(recent_token_ids) >= _DOORWAY_RECENT_TOKS:
        last = recent_token_ids[-_DOORWAY_RECENT_TOKS:]
        prior = recent_token_ids[-(_DOORWAY_RECENT_TOKS + _DOORWAY_PRIOR_TOKS):-_DOORWAY_RECENT_TOKS]
        novel_ratio = len(set(last) - set(prior)) / float(_DOORWAY_RECENT_TOKS)
        tok_low = novel_ratio <= _DOORWAY_MAX_NOVEL_TOK_RATIO

    clause_words = _NORM_WORD_RE.findall(" ".join(clauses).lower())
    tail_words_norm = _NORM_WORD_RE.findall(tail.lower())
    c_uniq = len(set(clause_words)) / float(len(clause_words)) if clause_words else 1.0
    t_uniq = len(set(tail_words_norm)) / float(len(tail_words_norm)) if tail_words_norm else 1.0
    word_low = bool(clause_words or tail_words_norm) and (
        min(c_uniq, t_uniq) <= _DOORWAY_MAX_UNIQUE_WORD_RATIO
    )
    if not (tok_low or word_low):
        return False, 0.0
    return True, round(matched / float(len(clauses)), 4)


def detect_semantic_spin(
    text: str,
    recent_token_ids: Sequence[int] | None = None,
    *,
    fence_open: bool | None = None,
) -> tuple[bool, float]:
    """Mode B detector: repetitive spin guarded by novelty collapse and progression vetoes.

    Returns `(triggered, score)`.
    """
    if not text:
        return False, 0.0
    is_word_chain = reasoning_word_chain(text)
    tail = text[-_SPIN_TAIL_CHARS:]
    tail_words = tail.split()
    if not is_word_chain and len(tail_words) < _SPIN_MIN_WORDS:
        return False, 0.0

    # Gate 1: Redundancy (zlib compression ratio, 3-word shingle coverage, or word chain).
    zlib_ratio = 0.0
    if len(tail_words) >= _SPIN_MIN_WORDS:
        raw = tail.encode("utf-8", errors="ignore")
        if raw:
            comp = zlib.compress(raw, level=1)
            zlib_ratio = len(raw) / float(max(1, len(comp)))
    w600 = _NORM_WORD_RE.findall(text[-12000:].lower())[-_SPIN_SHINGLE_WINDOW_WORDS:]
    shingle_cov = _shingle_3_coverage(w600) if len(w600) >= _SPIN_MIN_WORDS else 0.0
    gate1 = (
        zlib_ratio >= _SPIN_ZLIB_RATIO_THRESHOLD
        or shingle_cov >= _SPIN_SHINGLE_MIN_COVERAGE
        or is_word_chain
    )
    if not gate1:
        return False, 0.0

    # Gate 2: Novel-token velocity collapse (false-positive shield for code/math/tables).
    if recent_token_ids is not None:
        if len(recent_token_ids) < _SPIN_MIN_TOKS:
            return False, 0.0
        last = recent_token_ids[-_SPIN_RECENT_TOKS:]
        prior = recent_token_ids[-(_SPIN_RECENT_TOKS + _SPIN_PRIOR_TOKS):-_SPIN_RECENT_TOKS]
        novel = len(set(last) - set(prior)) / float(_SPIN_RECENT_TOKS)
        if novel > _SPIN_MAX_NOVEL_TOK_RATIO:
            return False, 0.0
    else:
        words = _NORM_WORD_RE.findall(text[-16000:].lower())[-(_SPIN_WORD_RECENT + _SPIN_WORD_PRIOR):]
        if len(words) < _SPIN_MIN_WORDS:
            return False, 0.0
        last_w = words[-_SPIN_WORD_RECENT:]
        prior_w = words[:-_SPIN_WORD_RECENT]
        novel_w = len(set(last_w) - set(prior_w)) / float(_SPIN_WORD_RECENT)
        if novel_w > _SPIN_MAX_NOVEL_WORD_RATIO:
            return False, 0.0

    # Gate 3: Monotonic progression and unbalanced open code-fence vetoes.
    last_200_text = " ".join(tail_words[-_SPIN_WORD_RECENT:])
    ints = [int(m) for m in _INT_RE.findall(last_200_text)]
    if _has_increasing_progression(ints, _SPIN_MIN_INCREASING_INTS):
        return False, 0.0

    is_fence_open = (
        fence_open
        if fence_open is not None
        else (text[-_SPIN_FENCE_FALLBACK_CHARS:].count("```") % 2 == 1)
    )
    if is_fence_open:
        mid = len(tail) // 2
        first_ids = set(_IDENT_RE.findall(tail[:mid]))
        second_ids = set(_IDENT_RE.findall(tail[mid:]))
        if len(second_ids - first_ids) > 0:
            return False, 0.0

    score = max(shingle_cov, min(1.0, zlib_ratio / 10.0), 1.0 if is_word_chain else 0.0)
    return True, round(score, 4)


def check_reasoning_loop(
    text: str,
    recent_token_ids: Sequence[int] | None = None,
    *,
    fence_open: bool | None = None,
) -> tuple[str | None, float]:
    """Run Mode A (`doorway`) then Mode B (`spin` / `word_chain`) loop checks.

    Returns `(mode, score)` or `(None, 0.0)`.
    """
    hit, score = detect_doorway_paralysis(text, recent_token_ids)
    if hit:
        return "doorway", score
    hit, score = detect_semantic_spin(text, recent_token_ids, fence_open=fence_open)
    if hit:
        return ("word_chain" if reasoning_word_chain(text) else "spin"), score
    return None, 0.0


def closure_text(mode: str, think_end: str = "</think>") -> str:
    """Return the minimal closure text injected to end a looped `<think>` block."""
    if mode == "doorway":
        return think_end
    return "\n\nEnough verification; proceeding now." + think_end


def _find_clean_cut(text: str, detect_pos: int) -> int:
    """Walk back from `detect_pos` to a clean paragraph or sentence boundary."""
    target = max(_SANITIZE_MIN_KEEP, detect_pos - _SANITIZE_WALKBACK)
    window = text[_SANITIZE_MIN_KEEP:target + 1]
    para = window.rfind("\n\n")
    if para >= 0:
        return _SANITIZE_MIN_KEEP + para
    sent_end = -1
    for m in _SENTENCE_END_RE.finditer(window):
        sent_end = m.start() + 1
    if sent_end >= 0:
        return _SANITIZE_MIN_KEEP + sent_end
    ws = window.rfind(" ")
    if ws >= 0:
        return _SANITIZE_MIN_KEEP + ws
    return target


def _find_loop_onset(text: str) -> int:
    """Locate an onset offset in `text` (which already triggered at the tail)."""
    # Walk back in bounded steps to find a clean pre-loop boundary, then refine by 512 chars.
    hi = len(text)
    lo = _SANITIZE_SCAN_START
    pos = max(_SANITIZE_SCAN_START, hi - _SANITIZE_BACKOFF_STEP)
    while pos >= _SANITIZE_SCAN_START:
        if check_reasoning_loop(text[:pos])[0] is None:
            lo = pos
            break
        hi = pos
        if pos == _SANITIZE_SCAN_START:
            return _SANITIZE_SCAN_START
        pos = max(_SANITIZE_SCAN_START, pos - _SANITIZE_BACKOFF_STEP)
    for step_pos in range(lo + _SANITIZE_SCAN_STEP, hi + 1, _SANITIZE_SCAN_STEP):
        if check_reasoning_loop(text[:step_pos])[0] is not None:
            return step_pos
    return hi


def sanitize_historical_reasoning(text: str) -> str:
    """Trim a repetitive tail from completed historical assistant reasoning.

    Uses a single O(1)-tail check on healthy text (plus a bounded thread-safe
    blake2b memo cache storing None for unchanged entries) and only searches
    backward for the onset when a loop is actually detected. Strictly idempotent
    (`S(S(x)) == S(x)`) and leaves healthy or short text byte-for-byte unchanged.
    """
    if not isinstance(text, str) or len(text) <= _SANITIZE_MIN_LEN:
        return text
    if text.rstrip().endswith(SANITIZE_TRIM_MARKER):
        return text

    cache_key = (len(text), hashlib.blake2b(text.encode("utf-8", "ignore"), digest_size=16).digest())
    with _SANITIZE_CACHE_LOCK:
        if cache_key in _SANITIZE_CACHE:
            _SANITIZE_CACHE.move_to_end(cache_key)
            cached = _SANITIZE_CACHE[cache_key]
            return text if cached is None else cached

    mode, _ = check_reasoning_loop(text)
    if mode is None:
        result: str | None = None
    else:
        onset = _find_loop_onset(text)
        cut = _find_clean_cut(text, onset)
        result = text[:cut].rstrip() + "\n" + SANITIZE_TRIM_MARKER

    with _SANITIZE_CACHE_LOCK:
        _SANITIZE_CACHE[cache_key] = result
        _SANITIZE_CACHE.move_to_end(cache_key)
        while len(_SANITIZE_CACHE) > _SANITIZE_CACHE_MAX:
            _SANITIZE_CACHE.popitem(last=False)
    return text if result is None else result


def sanitize_messages_reasoning(messages: list[dict]) -> list[dict]:
    """Return a shallow-copied message list with looped historical assistant reasoning trimmed.

    Sanitizes `reasoning_content` and `reasoning` independently when each is a
    non-empty string, leaving non-assistant and unaffected messages untouched.
    """
    out = None
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        copied = None
        for field in ("reasoning_content", "reasoning"):
            val = msg.get(field)
            if not isinstance(val, str) or not val:
                continue
            cleaned = sanitize_historical_reasoning(val)
            if cleaned != val:
                if copied is None:
                    copied = dict(msg)
                copied[field] = cleaned
        if copied is not None:
            if out is None:
                out = list(messages)
            out[idx] = copied
    return messages if out is None else out


def install(server_ns: dict) -> None:
    """Install historical reasoning sanitizer and continuation-wait wrappers onto `serve.server`.

    Keeps upstream `terminal/serve/server.py` hook count minimal by wrapping
    `Service._prepare`, `Service._remember_reasoning`, `Service._restore_reasoning`,
    and `StrataEngine.pick_slot` from the sidecar module.
    """
    svc_cls = server_ns.get("Service")
    if svc_cls is not None and not getattr(svc_cls, "_agx_loop_breaker_installed", False):
        orig_prepare = svc_cls._prepare
        orig_remember = svc_cls._remember_reasoning
        orig_restore = svc_cls._restore_reasoning

        def _agx_prepare(self, messages, tools, kwargs, max_new, force, req, cancel, retained):
            if sanitize_looped_think_enabled():
                messages = sanitize_messages_reasoning(messages)
            return orig_prepare(self, messages, tools, kwargs, max_new, force, req, cancel, retained)

        def _agx_remember(self, ids, thinking, content, calls, reasoning):
            if reasoning and sanitize_looped_think_enabled():
                reasoning = sanitize_historical_reasoning(reasoning)
            return orig_remember(self, ids, thinking, content, calls, reasoning)

        def _agx_restore(self, messages, log=True):
            orig_restore(self, messages, log=log)
            if sanitize_looped_think_enabled() and isinstance(messages, list):
                for m in messages:
                    if not isinstance(m, dict) or m.get("role") != "assistant":
                        continue
                    for field in ("reasoning_content", "reasoning"):
                        val = m.get(field)
                        if isinstance(val, str) and val:
                            cleaned = sanitize_historical_reasoning(val)
                            if cleaned != val:
                                m[field] = cleaned

        svc_cls._prepare = _agx_prepare
        svc_cls._remember_reasoning = _agx_remember
        svc_cls._restore_reasoning = _agx_restore
        svc_cls._agx_loop_breaker_installed = True

    eng_cls = server_ns.get("StrataEngine")
    if eng_cls is not None and not getattr(eng_cls, "_agx_loop_breaker_pick_installed", False):
        orig_pick_slot = eng_cls.pick_slot
        import time as _time

        def _agx_pick_slot(self, prompt, patience_until=None):
            if (
                patience_until is not None
                and not getattr(self, "inkling_engine", False)
                and _time.monotonic() < patience_until
                and loop_breaker_enabled()
            ):
                for b in range(self.batch):
                    sp = self.slot_prompt[b]
                    if self.slot_busy[b] and sp and len(prompt) > len(sp) and prompt[:len(sp)] == sp:
                        return None
            return orig_pick_slot(self, prompt, patience_until=patience_until)

        eng_cls.pick_slot = _agx_pick_slot
        eng_cls._agx_loop_breaker_pick_installed = True

