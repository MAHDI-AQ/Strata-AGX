"""Thinking-trace parser, repetition-loop detector, and Pillar 3 budget-band evaluator."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass(frozen=True)
class ParsedThinkingResult:
    thinking_text: str
    answer_text: str
    has_think_tags: bool
    think_closed: bool
    unclosed_think: bool
    reasoning_tokens: int
    answer_tokens: int
    loop_detected: bool
    loop_snippet: str | None = None


_WORD_OR_PUNCT_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _estimate_tokens(text: str, token_counter: Callable[[str], int] | None = None) -> int:
    if not text:
        return 0
    if token_counter is not None:
        return int(token_counter(text))
    return len(_WORD_OR_PUNCT_RE.findall(text))


def detect_repetition_loop(
    text: str,
    *,
    ngram_words: int = 8,
    min_consecutive_repeats: int = 6,
) -> tuple[bool, str | None]:
    """Detect degenerate consecutive n-gram or line repetition collapse (Pillar 3 loop == 0 gate)."""
    if not text:
        return False, None

    # 1. Consecutive identical non-trivial lines (>= 12 chars) repeated >= min_consecutive_repeats times
    prev_line = None
    run_len = 0
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if len(ln) < 12:
            prev_line = None
            run_len = 0
            continue
        if ln == prev_line:
            run_len += 1
            if run_len >= min_consecutive_repeats:
                return True, ln[:80]
        else:
            prev_line = ln
            run_len = 1

    # 2. Contiguous word n-gram repeats: [w_{i}..w_{i+k-1}] == [w_{i+k}..w_{i+2k-1}] repeated consecutively
    words = text.split()
    k = max(3, int(ngram_words))
    needed = k * min_consecutive_repeats
    if len(words) < needed:
        return False, None

    for offset in range(k):
        prev_gram: tuple[str, ...] | None = None
        streak = 0
        for pos in range(offset, len(words) - k + 1, k):
            gram = tuple(words[pos : pos + k])
            if gram == prev_gram:
                streak += 1
                if streak >= min_consecutive_repeats:
                    return True, " ".join(gram)[:80]
            else:
                prev_gram = gram
                streak = 1
    return False, None


def parse_thinking_output(
    raw_content: str,
    *,
    reasoning_content: str | None = None,
    usage_reasoning_tokens: int | None = None,
    usage_completion_tokens: int | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> ParsedThinkingResult:
    """Split `<think>...</think>` (or prompt-opened `...</think>`) and `reasoning_content` from final answer."""
    s = raw_content or ""
    think_chunks: list[str] = []
    if reasoning_content:
        think_chunks.append(reasoning_content)

    has_tags = False
    unclosed = False
    buf: list[str] = []
    i, n = 0, len(s)
    while i < n:
        open_idx = s.find("<think>", i)
        if open_idx == -1:
            buf.append(s[i:])
            break
        has_tags = True
        buf.append(s[i:open_idx])
        close_idx = s.find("</think>", open_idx + 7)
        if close_idx == -1:
            unclosed = True
            think_chunks.append(s[open_idx + 7 :])
            break
        think_chunks.append(s[open_idx + 7 : close_idx])
        i = close_idx + 8

    remainder = "" if unclosed else "".join(buf)
    if not unclosed and "</think>" in remainder and not remainder.lstrip().startswith(("{", "```")):
        has_tags = True
        close_pos = remainder.rfind("</think>")
        think_chunks.append(remainder[:close_pos])
        remainder = remainder[close_pos + 8 :]

    thinking_joined = "\n".join(c for c in think_chunks if c).strip()
    answer_clean = "" if unclosed else remainder.strip()

    r_toks = (
        int(usage_reasoning_tokens)
        if usage_reasoning_tokens is not None
        else _estimate_tokens(thinking_joined, token_counter)
    )
    a_toks = _estimate_tokens(answer_clean, token_counter)
    if usage_completion_tokens is not None and usage_reasoning_tokens is not None:
        a_toks = max(0, int(usage_completion_tokens) - int(usage_reasoning_tokens))

    loop_hit, snippet = detect_repetition_loop(thinking_joined + "\n" + answer_clean)
    return ParsedThinkingResult(
        thinking_text=thinking_joined,
        answer_text=answer_clean,
        has_think_tags=has_tags or bool(reasoning_content),
        think_closed=(not unclosed) if (has_tags or bool(reasoning_content)) else True,
        unclosed_think=unclosed,
        reasoning_tokens=r_toks,
        answer_tokens=a_toks,
        loop_detected=loop_hit,
        loop_snippet=snippet,
    )


def _percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(float(v) for v in vals)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] * (1.0 - (pos - lo)) + s[hi] * (pos - lo)


def budget_band_verdict(
    candidate_reasoning_tokens: Sequence[int | float],
    baseline_reasoning_tokens: Sequence[int | float],
    *,
    band: tuple[float, float] = (0.80, 1.25),
) -> dict:
    """Evaluate Pillar 3 Suite B++ reasoning-token stability band ([0.80x, 1.25x] vs baseline)."""
    if not candidate_reasoning_tokens or not baseline_reasoning_tokens:
        raise ValueError("budget_band_verdict requires non-empty candidate and baseline token counts")
    cand_med = _percentile(candidate_reasoning_tokens, 0.50)
    base_med = _percentile(baseline_reasoning_tokens, 0.50)
    if base_med <= 0.0:
        ratio = 1.0 if cand_med == 0.0 else math.inf
    else:
        ratio = cand_med / base_med
    within = band[0] <= ratio <= band[1]
    return {
        "cand_median": cand_med,
        "cand_p10": _percentile(candidate_reasoning_tokens, 0.10),
        "cand_p90": _percentile(candidate_reasoning_tokens, 0.90),
        "base_median": base_med,
        "base_p10": _percentile(baseline_reasoning_tokens, 0.10),
        "base_p90": _percentile(baseline_reasoning_tokens, 0.90),
        "median_ratio": ratio,
        "band_low": band[0],
        "band_high": band[1],
        "within_band": within,
    }
