"""Strata-AGX `<think>` Budget vs `<tool_call>` Safety Guard (`vLLM #44676`),
Post-`</think>` Guided Schema Mask Controller (`MQ`/`MF`/`MK`/`MKN`), and
`repeat_penalty = 1.0` JSON/Code Default Safety Sidecar.

Keeps all safety logic cleanly inside `terminal/serve/agx/` without adding new
upstream hunks to `terminal/serve/server.py`.
"""
from __future__ import annotations

import base64
import contextvars
import os
import re
import struct
import threading
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from serve.frontend import CALL_START, Event, OutputParser, THINK_END

# Default tool-call openers by model family / dialect.
FAMILY_TOOL_OPENERS: dict[str, tuple[str, ...]] = {
    "qwen4": (CALL_START,),
    "qwen": (CALL_START,),
    "ling32": (CALL_START,),
    "hy4": ("<tool_calls:opensource>", "<tool_call:opensource>", CALL_START),
    "hy4-flash": ("<tool_calls:", "<tool_call:", CALL_START),
    "nemochonk": ("[TOOL_CALLS]", CALL_START),
    "deepseek41": ("<\uff5cDSML\uff5c calls>", CALL_START),
    "inkling2": ("<|content_invoke_tool_json|>", CALL_START),
    "muse": ("<atem:function_calls>", "<atem:invoke ", CALL_START),
}

_DEFAULT_OPENERS: tuple[str, ...] = (CALL_START,)

# Active per-request guard context (thread- and coroutine-isolated via ContextVar).
_ACTIVE_GUARD_CTX: contextvars.ContextVar["_RequestGuardContext | None"] = contextvars.ContextVar(
    "strata_agx_think_tool_guard_ctx",
    default=None,
)
_CREATING_INNER: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "strata_agx_think_tool_creating_inner",
    default=False,
)


def _guard_enabled() -> bool:
    raw = os.environ.get("STRATA_THINK_TOOL_GUARD", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _repeat_penalty_guard_enabled() -> bool:
    raw = os.environ.get("STRATA_GUARD_JSON_REPEAT_PENALTY", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def configured_tool_openers(family: str | None = None) -> tuple[str, ...]:
    """Return configured tool-call openers (honoring `STRATA_THINK_TOOL_OPENERS` override)."""
    override = os.environ.get("STRATA_THINK_TOOL_OPENERS", "").strip()
    if override:
        parts = tuple(p for p in (x.strip() for x in override.split(",")) if p)
        if parts:
            return parts
    if family and family in FAMILY_TOOL_OPENERS:
        return FAMILY_TOOL_OPENERS[family]
    return _DEFAULT_OPENERS


def _longest_partial_suffix(text: str, markers: Sequence[str]) -> int:
    """Return length of the longest strict prefix of any marker at the end of `text`."""
    best = 0
    for marker in markers:
        limit = min(len(text), len(marker) - 1)
        for size in range(limit, best, -1):
            if text.endswith(marker[:size]):
                best = size
                break
    return best


def _opener_context_ok(prefix_before_tag: str, *, fence: str, ticks: int, indented: bool) -> bool:
    """True when a tool-call opener at the end of `prefix_before_tag` is an actual call, not a quote.

    Mirrors `OutputParser._opener_ok` / `_inline_open` so mid-sentence prose mentions
    (`I could run <tool_call>`) and code-fenced / inline-backtick examples stay reasoning text,
    while line-start openers, openers behind a closing tag (`>`) or behind sentence punctuation
    (`.`, `:`, `!`, `?`) immediately count as an implicit end of `<think>`.
    """
    if fence or indented:
        return False
    last_nl = prefix_before_tag.rfind("\n")
    cur_line = prefix_before_tag[last_nl + 1:] if last_nl >= 0 else prefix_before_tag
    if (ticks + cur_line.count("`")) % 2 == 1:
        return False
    if not cur_line.strip():
        return True
    # Glued directly to prose/tag (no trailing space, e.g. `...tests:<tool_call>`, `</tag><tool_call>`)
    if not cur_line[-1:].isspace():
        return True
    # Space after sentence-ending punctuation (`Checking: <tool_call>`, `Done. <tool_call>`)
    return cur_line.rstrip()[-1:] in (".", ":", "!", "?", ">")


@dataclass
class GuardTransition:
    """Result of observing one streamed text piece."""

    terminated_now: bool = False
    reason: str | None = None  # "tool_call" | "think_end" | None
    opener: str | None = None
    pending_opener: bool = False


_NOOP_TRANSITION = GuardTransition()
_PENDING_TRANSITION = GuardTransition(pending_opener=True)


class ThinkToolBudgetGuard:
    """Incremental `<think>` budget vs `<tool_call>` implicit-end guard (`vLLM #44676`).

    Tracks arbitrary streaming token splits (e.g. `<tool_` + `call>`, `</thi` + `nk>`).
    As soon as an unquoted tool-call opener arrives before `</think>`, think-budget
    counting terminates immediately so `</think>` / wrap-up text is NEVER force-injected
    into tool-call JSON or XML arguments.
    """

    def __init__(
        self,
        *,
        thinking: bool = True,
        think_end: str = THINK_END,
        tool_openers: Sequence[str] = _DEFAULT_OPENERS,
        enabled: bool = True,
        has_schemas: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.has_schemas = bool(has_schemas)
        self.think_end = think_end or THINK_END
        self.tool_openers = tuple(dict.fromkeys(o for o in tool_openers if o)) or _DEFAULT_OPENERS
        self._markers: tuple[str, ...] = tuple(dict.fromkeys((self.think_end, *self.tool_openers)))

        self.in_thinking: bool = bool(thinking)
        self.think_budget_terminated: bool = not bool(thinking)
        self.ended_by_tool_call: bool = False
        self.ended_by_think_close: bool = False
        self.implicit_end_opener: str | None = None
        self.pending_opener: bool = False

        self._tail: str = ""
        # Lightweight CommonMark code-context tracker across lines (O(1) list parts, zero O(N^2) concat).
        self._fence: str = ""
        self._ticks: int = 0
        self._line_parts: list[str] = []
        self._prev_blank: bool = False
        self._indented: bool = False
        self._all_lt_markers: bool = all("<" in m for m in self._markers) and all(m.startswith("<") for m in self._markers)

    @property
    def _line(self) -> str:
        if len(self._line_parts) > 1:
            self._line_parts = ["".join(self._line_parts)]
        return self._line_parts[0] if self._line_parts else ""

    @_line.setter
    def _line(self, value: str) -> None:
        self._line_parts = [value] if value else []

    def _track_text(self, text: str) -> None:
        if not text:
            return
        if "\n" not in text:
            self._line_parts.append(text)
            if len(self._line_parts) >= 64:
                self._line_parts = ["".join(self._line_parts)]
            return
        parts = text.split("\n")
        for idx, part in enumerate(parts):
            if idx < len(parts) - 1:
                line = (self._line + part) if self._line_parts else part
                self._line_parts.clear()
                s = line.lstrip()
                was_fenced = bool(self._fence)
                if self._fence:
                    run = len(s) - len(s.lstrip(self._fence[0]))
                    if run >= len(self._fence):
                        self._fence = ""
                elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                    self._fence = s[0] * (len(s) - len(s.lstrip(s[0])))
                elif not s:
                    self._ticks = 0
                elif self._ticks % 2:
                    self._ticks = (self._ticks + line.count("`")) % 2
                else:
                    self._ticks = (
                        1
                        if line.count("`") % 2 and line[line.rfind("`") + 1:].strip()[:1] in ("", "<")
                        else 0
                    )
                if was_fenced or self._fence:
                    self._prev_blank = self._indented = False
                elif not s:
                    self._prev_blank = True
                elif line.startswith(("    ", "\t")):
                    self._indented = self._prev_blank or self._indented
                    self._prev_blank = False
                else:
                    self._prev_blank = self._indented = False
            elif part:
                self._line_parts.append(part)

    def _in_indented(self) -> bool:
        return (self._prev_blank or self._indented) and self._line.startswith(("    ", "\t"))

    def _snapshot(self) -> tuple[str, int, str, bool, bool]:
        return (self._fence, self._ticks, self._line, self._prev_blank, self._indented)

    def _restore(self, snap: tuple[str, int, str, bool, bool]) -> None:
        self._fence, self._ticks, line, self._prev_blank, self._indented = snap
        self._line = line

    def _is_quoted_think_end(self, buf: str, pos: int) -> bool:
        """Conservative check for a quoted `</think>` inside inline code/string/fence or prose `<think>...</think>`."""
        snap = self._snapshot()
        self._track_text(buf[:pos])
        in_fence = bool(self._fence)
        ticks = self._ticks
        line = self._line
        self._restore(snap)
        if in_fence:
            return True
        if (ticks + line.count("`")) % 2 == 1:
            return True
        after = buf[pos + len(self.think_end):]
        # Paired literal `<think>...</think>` prose reference on current line
        open_pos = line.rfind("<think>")
        if open_pos >= 0 and open_pos > line.rfind(self.think_end) and line[:open_pos].strip():
            if after and after[0] not in "\r\n":
                return True
        before = line[-1:] if line else ""
        if before in ('"', "'", "`"):
            # Odd quote/backtick before `</think>` with non-newline after indicates quotation.
            if before == "`" and line.endswith("```"):
                return False
            if line.count(before) % 2 == 1 and (not after or after[0] not in "\r\n"):
                return True
        return False

    def observe(self, piece: str, *, is_special_think_end: bool = False) -> GuardTransition:
        """Ingest one streamed text delta and update think-budget termination state."""
        if not self.enabled or not self.in_thinking:
            self.pending_opener = False
            return _NOOP_TRANSITION
        if not piece:
            return _PENDING_TRANSITION if self.pending_opener else _NOOP_TRANSITION
        if self._all_lt_markers and not self._tail and "<" not in piece:
            self._track_text(piece)
            self.pending_opener = False
            return _NOOP_TRANSITION

        buf = self._tail + piece
        self._tail = ""

        # Scan earliest unquoted marker (`</think>` or any configured tool-call opener).
        scan_pos = 0
        while scan_pos < len(buf):
            earliest_idx = -1
            earliest_marker = ""
            earliest_is_think = False
            for marker in self._markers:
                idx = buf.find(marker, scan_pos)
                if idx >= 0 and (earliest_idx < 0 or idx < earliest_idx):
                    earliest_idx = idx
                    earliest_marker = marker
                    earliest_is_think = (marker == self.think_end)
            if earliest_idx < 0:
                break

            prefix = buf[:earliest_idx]
            if earliest_is_think:
                if is_special_think_end or not self._is_quoted_think_end(buf, earliest_idx):
                    self._track_text(buf[:earliest_idx + len(earliest_marker)])
                    self.in_thinking = False
                    self.think_budget_terminated = True
                    self.ended_by_think_close = True
                    self.pending_opener = False
                    return GuardTransition(terminated_now=True, reason="think_end", opener=earliest_marker)
                # Quoted `</think>`: continue scanning after it.
                scan_pos = earliest_idx + len(earliest_marker)
                continue

            # Candidate tool-call opener inside `<think>` before `</think>`.
            if not self.has_schemas:
                # No declared tool schemas: never latch ended_by_tool_call on prose/tag mentions.
                scan_pos = earliest_idx + len(earliest_marker)
                continue
            snap = self._snapshot()
            self._track_text(prefix)
            ok = _opener_context_ok(
                self._line,
                fence=self._fence,
                ticks=self._ticks,
                indented=self._in_indented(),
            )
            self._restore(snap)
            if ok:
                self._track_text(buf[:earliest_idx + len(earliest_marker)])
                self.in_thinking = False
                self.think_budget_terminated = True
                self.ended_by_tool_call = True
                self.implicit_end_opener = earliest_marker
                self.pending_opener = False
                return GuardTransition(terminated_now=True, reason="tool_call", opener=earliest_marker)

            # Quoted or mid-sentence mention of `<tool_call>` stays reasoning text.
            scan_pos = earliest_idx + len(earliest_marker)

        # No complete unquoted marker yet; hold any trailing partial prefix (e.g. `<tool_`).
        keep = _longest_partial_suffix(buf, self._markers)
        commit_len = len(buf) - keep
        if commit_len > 0:
            self._track_text(buf[:commit_len])
        self._tail = buf[commit_len:]
        if keep > 0:
            # Only treat trailing partial prefix as pending if we are not inside a code fence/backtick span.
            self.pending_opener = _opener_context_ok(
                self._line,
                fence=self._fence,
                ticks=self._ticks,
                indented=self._in_indented(),
            ) or self.think_end.startswith(self._tail)
        else:
            self.pending_opener = False
        return _PENDING_TRANSITION if self.pending_opener else _NOOP_TRANSITION

    def clear_tool_call_latch(self) -> None:
        """Reset `ended_by_tool_call` if the wrapped parser rejected a candidate tag back to reasoning."""
        if self.ended_by_tool_call:
            self.ended_by_tool_call = False
            self.implicit_end_opener = None
            if not self.ended_by_think_close:
                self.in_thinking = True
                self.think_budget_terminated = False

    def allow_budget_wrap(self) -> bool:
        """True only while thinking is still open and no split opener/closer is buffered."""
        return self.in_thinking and not self.think_budget_terminated and not self.pending_opener

    def should_strip_engine_hold(self) -> bool:
        """True once `<tool_call>` terminated thinking so continuation passes strip `HOLD_KEY`."""
        return self.enabled and self.has_schemas and self.ended_by_tool_call


class GuardedParserProxy:
    """Transparent wrapper around Strata output parsers enforcing `vLLM #44676` safety.

    Inside the wrapped parser (`_inner`), all native `OutputParser` state transitions
    (`rcall`, `pending`, `_release`, `finish`) run unchanged. Externally, `Service._run`
    observes:
      - `clean == False` while a split opener like `<tool_` is buffered, preventing
        mid-tag `</think>` wrap-up injection.
      - `state == "tool_call"` (and `reasoning_now == False`) as soon as an unquoted
        tool-call opener arrives inside `<think>` before `</think>`, immediately
        terminating think-budget counting and blocking wrap-up / loop-wrap / EOS-ban
        from corrupting tool-call JSON arguments.
    """

    __slots__ = ("_inner", "_guard")

    def __init__(self, inner: Any, guard: ThinkToolBudgetGuard) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_guard", guard)

    @property
    def guard(self) -> ThinkToolBudgetGuard:
        return object.__getattribute__(self, "_guard")

    @property
    def inner(self) -> Any:
        return object.__getattribute__(self, "_inner")

    @property
    def state(self) -> str:
        inner = object.__getattribute__(self, "_inner")
        guard = object.__getattribute__(self, "_guard")
        st = inner.state
        has_tools = bool(inner.schemas) if hasattr(inner, "schemas") else True
        if guard.ended_by_tool_call and has_tools and st in ("reasoning", "rcall"):
            return "tool_call"
        return st

    @state.setter
    def state(self, value: str) -> None:
        object.__getattribute__(self, "_inner").state = value

    @property
    def clean(self) -> bool:
        inner = object.__getattribute__(self, "_inner")
        guard = object.__getattribute__(self, "_guard")
        if guard.pending_opener:
            return False
        return bool(inner.clean)

    @property
    def reasoning_now(self) -> bool:
        inner = object.__getattribute__(self, "_inner")
        guard = object.__getattribute__(self, "_guard")
        has_tools = bool(inner.schemas) if hasattr(inner, "schemas") else True
        if guard.ended_by_tool_call and has_tools:
            return False
        return bool(getattr(inner, "reasoning_now", False))

    def _prepare_guard_before_feed(self, inner: Any, guard: ThinkToolBudgetGuard, text: str, *, is_special_think_end: bool) -> bool:
        guard.has_schemas = bool(inner.schemas) if hasattr(inner, "schemas") else True
        was_dynamic_reasoning = bool(getattr(inner, "reasoning_now", False))
        if not guard.ended_by_tool_call and not guard.ended_by_think_close and was_dynamic_reasoning and not guard.in_thinking:
            guard.in_thinking = True
            guard.think_budget_terminated = False
        guard.observe(text, is_special_think_end=is_special_think_end)
        return was_dynamic_reasoning

    def _reconcile_guard_after_feed(self, inner: Any, guard: ThinkToolBudgetGuard, was_dynamic_reasoning: bool) -> None:
        if not guard.has_schemas and guard.ended_by_tool_call:
            guard.clear_tool_call_latch()
            return
        inner_rn = bool(getattr(inner, "reasoning_now", False))
        # Only tool-parsing OutputParsers (`hasattr(inner, "schemas")`) can reject an apparent `<tool_call>`.
        if guard.ended_by_tool_call and hasattr(inner, "schemas"):
            inner_state = getattr(inner, "state", "")
            inner_pending = bool(getattr(inner, "pending", None))
            inner_rkind = bool(getattr(inner, "rkind", ""))
            inner_buf = str(getattr(inner, "buf", "") or "")
            if (
                (inner_state == "reasoning" or inner_rn)
                and not inner_pending
                and not inner_rkind
                and not any(op in inner_buf for op in guard.tool_openers)
            ):
                guard.clear_tool_call_latch()
        elif not guard.ended_by_tool_call and not guard.ended_by_think_close:
            if inner_rn and not guard.in_thinking:
                guard.in_thinking = True
                guard.think_budget_terminated = False
            elif was_dynamic_reasoning and not guard.pending_opener and not inner_rn:
                if not getattr(inner, "pending", None):
                    guard.in_thinking = False

    def _try_fast_plain_feed(self, inner: Any, guard: ThinkToolBudgetGuard, piece: str) -> list[Any] | None:
        """Guarded O(1) plain-token fast path for `OutputParser` inside `GuardedParserProxy`.

        Strictly enforces the P0 parser guardrails:
          - Fires ONLY when `type(inner) is OutputParser`, `not _held`, `not buf`, `not pending`,
            `state in ('content', 'reasoning')`, and `piece` contains none of `'<'`, `'\\n'`, or ``'`'``.
          - ALWAYS invokes `guard.observe(piece)` so `<think>` / `answer_room` tracking never drifts.
        """
        if (
            type(inner) is not OutputParser
            or not piece
            or "<" in piece
            or "\n" in piece
            or "`" in piece
            or inner._held
            or inner.buf
            or inner.pending
            or guard.ended_by_tool_call
            or guard.pending_opener
            or guard._tail
            or not guard._all_lt_markers
        ):
            return None
        st = inner.state
        if st == "reasoning":
            guard.has_schemas = bool(inner.schemas)
            if not guard.ended_by_think_close and not guard.in_thinking:
                guard.in_thinking = True
                guard.think_budget_terminated = False
            guard.observe(piece, is_special_think_end=False)
            return [Event("reasoning", inner._track(piece))]
        if (
            st == "content"
            and not guard.in_thinking
            and not getattr(inner, "_strip_glued_think", False)
            and not inner.lead
            and (not (inner.recover and inner.schemas) or bool(piece.strip(" \t")))
        ):
            guard.has_schemas = bool(inner.schemas)
            guard.observe(piece, is_special_think_end=False)
            return [Event("content", inner._track(piece))]
        return None

    def feed(self, delta: str):
        inner = object.__getattribute__(self, "_inner")
        guard = object.__getattribute__(self, "_guard")
        fast = self._try_fast_plain_feed(inner, guard, delta)
        if fast is not None:
            return fast
        was_dyn = self._prepare_guard_before_feed(inner, guard, delta, is_special_think_end=False)
        events = inner.feed(delta)
        self._reconcile_guard_after_feed(inner, guard, was_dyn)
        return events

    def feed_token(self, piece: str, *, is_special: bool = False):
        inner = object.__getattribute__(self, "_inner")
        guard = object.__getattribute__(self, "_guard")
        if not is_special:
            fast = self._try_fast_plain_feed(inner, guard, piece)
            if fast is not None:
                return fast
        is_te = bool(is_special and guard.think_end in piece)
        was_dyn = self._prepare_guard_before_feed(inner, guard, piece, is_special_think_end=is_te)
        fn = getattr(inner, "feed_token", None)
        events = fn(piece, is_special=is_special) if callable(fn) else inner.feed(piece)
        self._reconcile_guard_after_feed(inner, guard, was_dyn)
        return events

    def finish(self, reason: str | None = None):
        return object.__getattribute__(self, "_inner").finish(reason)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_inner"), name, value)


# ----------------------------------------------------------------------------
# Post-</think> Guided Schema Mask Controller (`MQ` / `MF` / `MK` / `MKN`)
# ----------------------------------------------------------------------------

def encode_raw_mask_words_b64(words: Sequence[int], vocab_size: int) -> str:
    """Encode already-packed uint32 bitmask words (`ceil(vocab_size/32)`) directly to base64.

    Zero-expansion fast path for `XGrammar 2` (`allocate_token_bitmask` / `fill_next_token_bitmask`)
    so `248,320`-token masks serialize only `7,760` `uint32` words (`31,040 B`) instead of expanding
    into a 248K Python `list[int]`. Also masks off any padding bits `>= vocab_size` fail-closed.
    """
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    n_words = (vocab_size + 31) // 32
    padded = [0] * n_words
    lim = min(n_words, len(words))
    for i in range(lim):
        padded[i] = int(words[i]) & 0xFFFFFFFF
    rem = vocab_size & 31
    if rem:
        padded[n_words - 1] &= (1 << rem) - 1
    raw = struct.pack(f"<{n_words}I", *padded)
    return base64.b64encode(raw).decode("ascii")


def encode_mask_words_b64(allowed_ids: Iterable[int], vocab_size: int) -> str:
    """Encode allowed token IDs as little-endian uint32 bitmask base64 (`token_mask.hpp`)."""
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    n_words = (vocab_size + 31) // 32
    words = [0] * n_words
    for tid in allowed_ids:
        if 0 <= tid < vocab_size:
            words[tid >> 5] |= 1 << (tid & 31)
    raw = struct.pack(f"<{n_words}I", *words)
    return base64.b64encode(raw).decode("ascii")


def decode_mask_words_b64(b64_text: str) -> list[int]:
    """Decode a base64 token mask back into little-endian uint32 words (`mask_b64_words`)."""
    raw = base64.b64decode(b64_text.encode("ascii"))
    if len(raw) % 4 != 0:
        raise ValueError("mask byte length is not a multiple of 4")
    n_words = len(raw) // 4
    return list(struct.unpack(f"<{n_words}I", raw))


def mask_allows_token(words: Sequence[int], token_id: int) -> bool:
    """Mirror `strata::core::mask_allows`."""
    w = token_id >> 5
    return token_id >= 0 and w < len(words) and bool((words[w] >> (token_id & 31)) & 1)


def extract_post_think_content(text: str, *, think_end: str = THINK_END) -> str:
    """Return strictly post-`</think>` content when raw text still carries a reasoning block."""
    if not text or think_end not in text:
        return text
    idx = text.rfind(think_end)
    return text[idx + len(think_end):].lstrip("\r\n")


class JsonRootMaskProvider:
    """Pure-Python deterministic JSON-object token mask provider for offline & unit verification.

    Enforces valid JSON-object opening (`{` + optional leading whitespace) strictly after
    `</think>`, then tracks brace depth & string escaping so trailing garbage after the
    closing `}` is masked out (only whitespace / EOS allowed once depth returns to 0).
    Can be replaced by any `xgrammar` / `llguidance` provider implementing `allowed_tokens()`
    and `advance(token_id, piece)`.
    """

    def __init__(
        self,
        vocab_pieces: Sequence[str],
        eos_ids: Sequence[int] = (),
        *,
        allow_whitespace_before_open: bool = True,
    ) -> None:
        self.vocab_pieces = list(vocab_pieces)
        self.vocab_size = len(self.vocab_pieces)
        self.eos_ids = set(int(i) for i in eos_ids if 0 <= int(i) < self.vocab_size)
        self.allow_ws = bool(allow_whitespace_before_open)
        self._started = False
        self._closed = False
        self._depth = 0
        self._in_str = False
        self._esc = False

    def _clone_state(self) -> tuple[bool, bool, int, bool, bool]:
        return (self._started, self._closed, self._depth, self._in_str, self._esc)

    def _restore_state(self, st: tuple[bool, bool, int, bool, bool]) -> None:
        self._started, self._closed, self._depth, self._in_str, self._esc = st

    def _piece_ok(self, tid: int, piece: str) -> bool:
        if self._closed:
            return tid in self.eos_ids or (bool(piece) and piece.isspace())
        if not self._started:
            s = piece.lstrip() if self.allow_ws else piece
            if not s:
                return bool(piece) and self.allow_ws
            return s.startswith("{")
        if tid in self.eos_ids:
            return False
        # Inside JSON object: forbid raw think tags from leaking into JSON structure.
        if THINK_END in piece or "<think>" in piece:
            return False
        return True

    def allowed_tokens(self) -> list[int]:
        return [tid for tid, piece in enumerate(self.vocab_pieces) if self._piece_ok(tid, piece)]

    def _mask_cache_bytes(self, vocab_size: int | None = None, words_per_row: int | None = None) -> bytes:
        v = int(vocab_size if vocab_size is not None else self.vocab_size)
        nw = int(words_per_row if words_per_row is not None else ((v + 31) // 32))
        key = (self._started, self._closed, self.allow_ws, v, nw)
        cache = self.__dict__.setdefault("_mask_bytes_cache", {})
        cached = cache.get(key)
        if cached is not None:
            return cached
        words = [0] * nw
        for tid, piece in enumerate(self.vocab_pieces):
            if tid < v and self._piece_ok(tid, piece):
                words[tid >> 5] |= 1 << (tid & 31)
        packed = struct.pack(f"<{nw}I", *words)
        cache[key] = packed
        return packed

    def fill_into_buffer(self, dst_i32_view: Any, *, vocab_size: int | None = None) -> int:
        """Zero-copy fill directly into a writable int32/uint32/byte buffer (cached packed bitmask)."""
        v = int(vocab_size if vocab_size is not None else self.vocab_size)
        req_words = (v + 31) // 32
        mv = memoryview(dst_i32_view).cast("B")
        nw = len(mv) // 4
        if v <= 0 or nw < req_words:
            raise ValueError(f"destination bitmask buffer too small: need >= {req_words} words, got {nw}")
        packed = self._mask_cache_bytes(vocab_size=v, words_per_row=nw)
        mv[: len(packed)] = packed
        return nw

    def try_speculate_into_buffer(
        self,
        draft_ids: Sequence[int],
        row_views: Sequence[Any],
        *,
        vocab_size: int | None = None,
    ) -> int:
        """Fill row 0 + speculative draft rows directly into pre-allocated SHM row buffers."""
        if not row_views:
            return 0
        snap = self._clone_state()
        filled = 0
        try:
            self.fill_into_buffer(row_views[0], vocab_size=vocab_size)
            filled = 1
            for did in draft_ids:
                if filled >= len(row_views):
                    break
                if not self.advance(int(did)):
                    break
                self.fill_into_buffer(row_views[filled], vocab_size=vocab_size)
                filled += 1
        finally:
            self._restore_state(snap)
        return filled

    def advance(self, token_id: int, piece: str | None = None) -> bool:
        if piece is None:
            if not (0 <= token_id < self.vocab_size):
                return False
            piece = self.vocab_pieces[token_id]
        if not self._piece_ok(token_id, piece):
            return False
        if token_id in self.eos_ids:
            return True
        for ch in piece:
            if not self._started:
                if ch.isspace():
                    continue
                if ch == "{":
                    self._started = True
                    self._depth = 1
                else:
                    return False
                continue
            if self._closed:
                if ch.isspace():
                    continue
                return False
            if self._in_str:
                if self._esc:
                    self._esc = False
                elif ch == "\\":
                    self._esc = True
                elif ch == '"':
                    self._in_str = False
            else:
                if ch == '"':
                    self._in_str = True
                elif ch == "{":
                    self._depth += 1
                elif ch == "}":
                    self._depth -= 1
                    if self._depth == 0:
                        self._closed = True
        return True

    def try_speculate_rows(self, draft_ids: Sequence[int]) -> list[list[int]]:
        """Compute multi-row allowed token lists for speculative `MKN` verification."""
        snap = self._clone_state()
        rows: list[list[int]] = []
        try:
            rows.append(self.allowed_tokens())
            for did in draft_ids:
                if not self.advance(int(did)):
                    break
                rows.append(self.allowed_tokens())
        finally:
            self._restore_state(snap)
        return rows


class PostThinkSchemaMaskController:
    """Enforces that guided grammar / JSON schema masking activates strictly AFTER `</think>`.

    Protocol contract (matches `engine/include/strata/core/token_mask.hpp`):
      - While `phase == "reasoning"`: answers `MQ` with `MF cut=<think_end_id[,tool_call_id]>`
        (unconstrained reasoning, cutting speculative drafts at `</think>` so post-`</think>`
        tokens never escape unconstrained).
      - Strictly after `</think>` is committed: transitions to `phase == "schema_active"` and
        emits `MK <b64>` (1 row) or `MKN <n> <b0> ...` (multi-row speculative drafts).
      - If `with_tools=True` and an unquoted tool-call opener arrives (before or after
        `</think>`): transitions to `phase == "tool_bypass"` and emits `MF` so tool calls
        are never corrupted by final-answer JSON schema masks.
    """

    PHASE_REASONING = "reasoning"
    PHASE_SCHEMA_ACTIVE = "schema_active"
    PHASE_TOOL_BYPASS = "tool_bypass"

    def __init__(
        self,
        *,
        thinking: bool,
        vocab_size: int,
        mask_provider: Any,
        think_end: str = THINK_END,
        think_end_id: int | None = None,
        tool_openers: Sequence[str] = _DEFAULT_OPENERS,
        tool_opener_ids: Sequence[int] = (),
        with_tools: bool = False,
        max_mkn_rows: int = 16,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.mask_provider = mask_provider
        self.think_end = think_end or THINK_END
        self.think_end_id = int(think_end_id) if think_end_id is not None and think_end_id >= 0 else None
        self.tool_opener_ids = tuple(int(i) for i in tool_opener_ids if int(i) >= 0)
        self.with_tools = bool(with_tools)
        self.max_mkn_rows = max(1, int(max_mkn_rows))
        self._guard = ThinkToolBudgetGuard(
            thinking=thinking,
            think_end=self.think_end,
            tool_openers=tool_openers,
            enabled=True,
        )
        self.phase: str = self.PHASE_REASONING if thinking else self.PHASE_SCHEMA_ACTIVE
        self.mq_count: int = 0
        self.mf_count: int = 0
        self.mk_count: int = 0

    @property
    def schema_active(self) -> bool:
        return self.phase == self.PHASE_SCHEMA_ACTIVE

    def cut_ids(self) -> list[int]:
        ids: list[int] = []
        if self.think_end_id is not None:
            ids.append(self.think_end_id)
        if self.with_tools:
            for tid in self.tool_opener_ids:
                if tid not in ids:
                    ids.append(tid)
        return ids

    def on_committed(self, token_id: int, piece: str) -> str:
        """Advance state machine for one committed token; returns the current phase."""
        if self.phase == self.PHASE_TOOL_BYPASS:
            return self.phase

        if self.phase == self.PHASE_REASONING:
            if self.with_tools and token_id in self.tool_opener_ids:
                self.phase = self.PHASE_TOOL_BYPASS
                self._guard.in_thinking = False
                self._guard.think_budget_terminated = True
                self._guard.ended_by_tool_call = True
                return self.phase
            is_te = self.think_end_id is not None and token_id == self.think_end_id
            tr = self._guard.observe(piece, is_special_think_end=is_te)
            if is_te or tr.reason == "think_end":
                self.phase = self.PHASE_SCHEMA_ACTIVE
                # If a non-empty suffix followed `</think>` in the same piece, advance provider on it.
                if self.think_end in piece:
                    after = piece[piece.index(self.think_end) + len(self.think_end):]
                    if after and hasattr(self.mask_provider, "advance"):
                        self.mask_provider.advance(token_id, after)
            elif tr.reason == "tool_call" and self.with_tools:
                self.phase = self.PHASE_TOOL_BYPASS
            return self.phase

        # phase == PHASE_SCHEMA_ACTIVE
        if self.with_tools and (
            token_id in self.tool_opener_ids
            or any(op in piece for op in self._guard.tool_openers)
        ):
            self.phase = self.PHASE_TOOL_BYPASS
            return self.phase
        if hasattr(self.mask_provider, "advance"):
            self.mask_provider.advance(token_id, piece)
        return self.phase

    def answer_mq(self, draft_ids: Sequence[int] = (), *, supports_mkn: bool = True) -> str:
        """Produce exact `token_mask.hpp` protocol reply (`MF`, `MF cut=...`, `MK`, or `MKN`)."""
        self.mq_count += 1
        if self.phase == self.PHASE_REASONING:
            self.mf_count += 1
            cuts = self.cut_ids()
            return ("MF cut=" + ",".join(str(c) for c in cuts)) if cuts else "MF"
        if self.phase == self.PHASE_TOOL_BYPASS:
            self.mf_count += 1
            return "MF"

        # Strictly post-</think> schema-active state!
        self.mk_count += 1
        if supports_mkn and draft_ids and hasattr(self.mask_provider, "try_speculate_mask_words"):
            trimmed = list(draft_ids)[: max(0, self.max_mkn_rows - 1)]
            word_rows = self.mask_provider.try_speculate_mask_words(trimmed)
            if len(word_rows) > 1:
                encoded = [encode_raw_mask_words_b64(r, self.vocab_size) for r in word_rows]
                return f"MKN {len(encoded)} " + " ".join(encoded)
            if word_rows:
                return "MK " + encode_raw_mask_words_b64(word_rows[0], self.vocab_size)
        if supports_mkn and draft_ids and hasattr(self.mask_provider, "try_speculate_rows"):
            trimmed = list(draft_ids)[: max(0, self.max_mkn_rows - 1)]
            rows = self.mask_provider.try_speculate_rows(trimmed)
            if len(rows) > 1:
                encoded = [encode_mask_words_b64(r, self.vocab_size) for r in rows]
                return f"MKN {len(encoded)} " + " ".join(encoded)
            if rows:
                return "MK " + encode_mask_words_b64(rows[0], self.vocab_size)
        if hasattr(self.mask_provider, "allowed_mask_words"):
            return "MK " + encode_raw_mask_words_b64(self.mask_provider.allowed_mask_words(), self.vocab_size)
        allowed = self.mask_provider.allowed_tokens()
        return "MK " + encode_mask_words_b64(allowed, self.vocab_size)

    def fill_shm_slot(
        self,
        pool: Any,
        slot: int,
        req_gen: int,
        draft_ids: Sequence[int] = (),
        *,
        supports_mkn: bool = True,
    ) -> int:
        """Zero-copy equivalent of `answer_mq()` writing directly into a shared-memory mask pool slot."""
        self.mq_count += 1
        if self.phase == self.PHASE_REASONING:
            self.mf_count += 1
            cuts = self.cut_ids()
            if cuts:
                return int(pool.publish_cut_only(slot, req_gen, cuts))
            return int(pool.publish_free(slot, req_gen))
        if self.phase == self.PHASE_TOOL_BYPASS:
            self.mf_count += 1
            return int(pool.publish_free(slot, req_gen))

        self.mk_count += 1
        max_rows = max(1, min(int(self.max_mkn_rows), int(pool.max_rows_per_slot)))
        clamped_drafts = list(draft_ids)[: min(10, max(0, max_rows - 1))] if (supports_mkn and draft_ids) else []
        want_rows = min(max_rows, 1 + len(clamped_drafts)) if clamped_drafts else 1
        buf_idx, row_views = pool.begin_slot_write(slot, want_rows)
        n_filled = 0
        if supports_mkn and clamped_drafts and hasattr(self.mask_provider, "try_speculate_into_buffer"):
            trimmed = clamped_drafts[: max(0, len(row_views) - 1)]
            n_filled = int(self.mask_provider.try_speculate_into_buffer(trimmed, row_views))
        elif hasattr(self.mask_provider, "fill_into_buffer"):
            self.mask_provider.fill_into_buffer(row_views[0])
            n_filled = 1
        else:
            # Generic provider fallback: fill directly without base64 encode/decode.
            if supports_mkn and clamped_drafts and hasattr(self.mask_provider, "try_speculate_mask_words"):
                trimmed = clamped_drafts[: max(0, len(row_views) - 1)]
                wrows = self.mask_provider.try_speculate_mask_words(trimmed)
            elif hasattr(self.mask_provider, "allowed_mask_words"):
                wrows = [self.mask_provider.allowed_mask_words()]
            else:
                n_w = (self.vocab_size + 31) // 32
                w0 = [0] * n_w
                for tid in self.mask_provider.allowed_tokens():
                    if 0 <= tid < self.vocab_size:
                        w0[tid >> 5] |= 1 << (tid & 31)
                wrows = [w0]
            for r_idx, words in enumerate(wrows[: len(row_views)]):
                mv = memoryview(row_views[r_idx]).cast("B").cast("I")
                nw = len(mv)
                n_copy = min(nw, len(words))
                for wi in range(n_copy):
                    mv[wi] = int(words[wi]) & 0xFFFFFFFF
                for wi in range(n_copy, nw):
                    mv[wi] = 0
                n_filled += 1
        n_filled = max(0, min(int(n_filled), len(row_views), int(pool.max_rows_per_slot)))
        if n_filled < 1:
            return int(pool.publish_error(slot, req_gen))
        # Guarantee alignment tail words beyond `req_words` are deterministically zero on every filled row.
        req_words = (self.vocab_size + 31) // 32
        for r_idx in range(n_filled):
            rv = row_views[r_idx]
            if hasattr(rv, "dtype") and hasattr(rv, "shape") and rv.ndim == 1:
                if req_words < int(rv.shape[0]):
                    rv[req_words:] = 0
            else:
                mv = memoryview(rv).cast("B").cast("I")
                for wi in range(req_words, len(mv)):
                    mv[wi] = 0
        return int(pool.commit_slot_masked(slot, req_gen, buf_idx, n_filled))


class XGrammar2MaskProvider:
    """Optional `XGrammar 2` (`mlc-ai/xgrammar`) packed-bitmask provider for `PostThinkSchemaMaskController`.

    Implements the full `248,320`-vocab (`7,760` uint32 words = `31,040 B/row`) packed bitmask
    contract with:
      - Full padded `vocab_size` passed to `TokenizerInfo` (`mlc-ai/xgrammar#694`) so reserved
        padding slots can never leak unmasked.
      - Zero-expansion `allowed_mask_words()` and speculative `try_speculate_mask_words(draft_ids)`
        using `accept_token()` + exact `rollback(num_accepted)` (immune to off-by-1 rollback desync).
      - Injectable `xgrammar_module` / pre-built `matcher` for deterministic offline unit testing
        even on hosts where the optional `xgrammar` wheel is not installed.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        matcher: Any,
        xgrammar_module: Any = None,
    ) -> None:
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        self.vocab_size = int(vocab_size)
        self.n_words = (self.vocab_size + 31) // 32
        self._matcher = matcher
        self._xgr = xgrammar_module

    @classmethod
    def from_json_schema(
        cls,
        *,
        vocab_pieces: Sequence[str],
        vocab_size: int | None = None,
        json_schema: str | dict[str, Any] | None = None,
        stop_token_ids: Sequence[int] = (),
        vocab_type: Any = None,
        xgrammar_module: Any = None,
    ) -> "XGrammar2MaskProvider":
        xgr = xgrammar_module
        if xgr is None:
            import xgrammar as xgr  # type: ignore[import-not-found]
        full_v = int(vocab_size if vocab_size is not None else len(vocab_pieces))
        ti_kwargs: dict[str, Any] = {
            "vocab_size": full_v,
            "stop_token_ids": list(stop_token_ids) if stop_token_ids else None,
        }
        if vocab_type is not None:
            ti_kwargs["vocab_type"] = vocab_type
        tok_info = xgr.TokenizerInfo(list(vocab_pieces), **ti_kwargs)
        compiler = xgr.GrammarCompiler(tok_info)
        if json_schema is None:
            compiled = compiler.compile_builtin_json_grammar()
        else:
            schema_str = json_schema if isinstance(json_schema, str) else __import__("json").dumps(json_schema)
            compiled = compiler.compile_json_schema(schema_str)
        matcher = xgr.GrammarMatcher(compiled)
        return cls(vocab_size=full_v, matcher=matcher, xgrammar_module=xgr)

    def _fill_bitmask_words(self) -> list[int]:
        if self._xgr is not None and hasattr(self._xgr, "allocate_token_bitmask"):
            buf = self._xgr.allocate_token_bitmask(1, self.vocab_size)
            self._matcher.fill_next_token_bitmask(buf, 0)
            row = buf[0]
            if hasattr(row, "tolist"):
                raw_words = row.tolist()
            else:
                raw_words = list(row)
            return [int(w) & 0xFFFFFFFF for w in raw_words[: self.n_words]]
        # Duck-typed matcher path for C++/custom adapters returning packed words directly.
        buf = [0] * self.n_words
        self._matcher.fill_next_token_bitmask(buf, 0)
        return [int(w) & 0xFFFFFFFF for w in buf[: self.n_words]]

    def allowed_mask_words(self) -> list[int]:
        return self._fill_bitmask_words()

    def allowed_tokens(self) -> list[int]:
        words = self._fill_bitmask_words()
        out: list[int] = []
        for wi, word in enumerate(words):
            w = int(word) & 0xFFFFFFFF
            base = wi << 5
            while w:
                lsb = w & -w
                bit = lsb.bit_length() - 1
                tid = base + bit
                if tid < self.vocab_size:
                    out.append(tid)
                w ^= lsb
        return out

    def advance(self, token_id: int, piece: str | None = None) -> bool:
        return bool(self._matcher.accept_token(int(token_id)))

    def rollback(self, num_tokens: int) -> None:
        if num_tokens > 0:
            self._matcher.rollback(int(num_tokens))

    def fill_into_buffer(self, dst_i32_view: Any, *, row_index: int = 0) -> int:
        """Zero-copy fill directly into a writable int32 SHM view (zero alloc, zero `.tolist()`).

        When `dst_i32_view` is a NumPy `int32` ndarray (or memoryview) and `torch` is available
        for an `xgrammar` C++ `GrammarMatcher` expecting a CPU `torch.Tensor`, wraps the backing
        memory via `torch.from_numpy(arr_2d)` with zero copies. Falls back cleanly to passing
        `dst_i32_view` directly for duck-typed / native C++ matchers.
        """
        arr_2d = None
        if hasattr(dst_i32_view, "dtype") and hasattr(dst_i32_view, "shape"):
            # Zero-copy 2D view [1, words_per_row] over the caller's NumPy ndarray!
            arr_2d = dst_i32_view.reshape(1, -1) if dst_i32_view.ndim == 1 else dst_i32_view
            nw = int(arr_2d.shape[-1])
        else:
            mv = memoryview(dst_i32_view).cast("B").cast("i")
            nw = len(mv)
            try:
                import numpy as np  # type: ignore[import-not-found]
                arr_2d = np.frombuffer(mv, dtype=np.int32).reshape(1, nw)
            except Exception:
                arr_2d = None

        if arr_2d is not None:
            if nw < self.n_words:
                raise ValueError(
                    f"destination bitmask buffer too small: need >= {self.n_words} words, got {nw}"
                )
            # Prefer zero-copy torch tensor view when xgrammar matcher expects torch.Tensor.
            used_torch = False
            if self._xgr is not None and hasattr(self._xgr, "allocate_token_bitmask"):
                try:
                    import torch  # type: ignore[import-not-found]
                    tview = torch.from_numpy(arr_2d)
                    self._matcher.fill_next_token_bitmask(tview, int(row_index))
                    used_torch = True
                except TypeError:
                    # Mock/duck-typed xgrammar module accepting ndarray/buffer directly.
                    used_torch = False
                except ImportError:
                    used_torch = False
            if not used_torch:
                try:
                    self._matcher.fill_next_token_bitmask(arr_2d, int(row_index))
                except (TypeError, IndexError):
                    # Single-row 1D matcher adapter fallback.
                    self._matcher.fill_next_token_bitmask(arr_2d[int(row_index)], 0)
            # Zero any alignment padding words beyond `self.n_words`.
            if nw > self.n_words:
                arr_2d[int(row_index), self.n_words :] = 0
            return nw

        # Pure-stdlib memoryview fallback (no numpy installed).
        mv_i = memoryview(dst_i32_view).cast("B").cast("i")
        if len(mv_i) < self.n_words:
            raise ValueError(
                f"destination bitmask buffer too small: need >= {self.n_words} words, got {len(mv_i)}"
            )
        self._matcher.fill_next_token_bitmask(mv_i, 0)
        for wi in range(self.n_words, len(mv_i)):
            mv_i[wi] = 0
        return len(mv_i)

    def try_speculate_into_buffer(self, draft_ids: Sequence[int], row_views: Sequence[Any]) -> int:
        """Zero-copy speculative multi-row fill directly into SHM row views with exact rollback."""
        if not row_views:
            return 0
        self.fill_into_buffer(row_views[0])
        filled = 1
        accepted = 0
        try:
            for did in draft_ids:
                if filled >= len(row_views):
                    break
                if not self._matcher.accept_token(int(did)):
                    break
                accepted += 1
                self.fill_into_buffer(row_views[filled])
                filled += 1
        finally:
            if accepted > 0:
                self._matcher.rollback(accepted)
        return filled

    def try_speculate_mask_words(self, draft_ids: Sequence[int]) -> list[list[int]]:
        """Fill row-0 mask plus up to `len(draft_ids)` speculative draft rows, rolling back cleanly."""
        rows: list[list[int]] = [self._fill_bitmask_words()]
        accepted = 0
        try:
            for did in draft_ids:
                if not self._matcher.accept_token(int(did)):
                    break
                accepted += 1
                rows.append(self._fill_bitmask_words())
        finally:
            if accepted > 0:
                self._matcher.rollback(accepted)
        return rows


def create_post_think_mask_controller(
    *,
    thinking: bool,
    vocab_pieces: Sequence[str],
    vocab_size: int | None = None,
    json_schema: str | dict[str, Any] | None = None,
    eos_ids: Sequence[int] = (),
    think_end: str = THINK_END,
    think_end_id: int | None = None,
    tool_openers: Sequence[str] = _DEFAULT_OPENERS,
    tool_opener_ids: Sequence[int] = (),
    with_tools: bool = False,
    max_mkn_rows: int = 16,
    prefer_xgrammar: bool = True,
    xgrammar_module: Any = None,
) -> PostThinkSchemaMaskController:
    """Create a post-`</think>` schema mask controller using `XGrammar 2` when available, else `JsonRootMaskProvider`."""
    full_v = int(vocab_size if vocab_size is not None else len(vocab_pieces))
    provider: Any = None
    if prefer_xgrammar:
        try:
            provider = XGrammar2MaskProvider.from_json_schema(
                vocab_pieces=vocab_pieces,
                vocab_size=full_v,
                json_schema=json_schema,
                stop_token_ids=eos_ids,
                xgrammar_module=xgrammar_module,
            )
        except Exception:
            provider = None
    if provider is None:
        provider = JsonRootMaskProvider(vocab_pieces, eos_ids=eos_ids)
    return PostThinkSchemaMaskController(
        thinking=thinking,
        vocab_size=full_v,
        mask_provider=provider,
        think_end=think_end,
        think_end_id=think_end_id,
        tool_openers=tool_openers,
        tool_opener_ids=tool_opener_ids,
        with_tools=with_tools,
        max_mkn_rows=max_mkn_rows,
    )


# ----------------------------------------------------------------------------
# repeat_penalty = 1.0 Default Safety for Code / JSON / Tool Calls
# ----------------------------------------------------------------------------

def _is_structured_json_request(sampling: dict | None) -> bool:
    if not isinstance(sampling, dict):
        return False
    rf = sampling.get("response_format")
    if isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema"):
        return True
    txt = sampling.get("text")
    if isinstance(txt, dict):
        fmt = txt.get("format")
        if isinstance(fmt, dict) and fmt.get("type") in ("json_object", "json_schema"):
            return True
    return False


def _has_non_unity_repeat_penalty(layer: dict | None) -> bool:
    if not isinstance(layer, dict):
        return False
    for key in ("repetition_penalty", "repeat_penalty"):
        val = layer.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) != 1.0:
            return True
    return False


def ensure_safe_repeat_penalty(
    svc: Any,
    sampling: dict | None,
    *,
    tools: Any = None,
    raw: bool = False,
    thinking: bool = False,
) -> dict | None:
    """Ensure `repeat_penalty = 1.0` default safety for structured JSON / tool calls.

    - Preserves `sampling` object identity (`is`) whenever no override is required.
    - Normalizes `repeat_penalty` -> `repetition_penalty` if caller passed only the alias.
    - For requests with `response_format` (`json_object` / `json_schema`) or `tools`,
      if the caller did NOT explicitly set `repetition_penalty`/`repeat_penalty` while
      effective defaults (`model_card_sampling`, `sampling_defaults`, `shared`) would inject
      a non-1.0 repetition penalty, pins `repetition_penalty = 1.0` in a shallow copy so
      JSON keys, quotes, and code indentation are never penalized.
    """
    if not _repeat_penalty_guard_enabled() or raw:
        return sampling

    req_dict = sampling if isinstance(sampling, dict) else None
    req_rp = req_dict.get("repetition_penalty") if req_dict else None
    req_alias = req_dict.get("repeat_penalty") if req_dict else None

    if req_rp is None and req_alias is not None:
        return {**req_dict, "repetition_penalty": req_alias}

    if req_rp is not None:
        return sampling

    needs_code_json_safety = bool(tools) or _is_structured_json_request(req_dict)
    if not needs_code_json_safety:
        return sampling

    card_defaults: dict[str, Any] = {}
    model_arch = getattr(svc, "model_arch", None)
    if model_arch:
        try:
            from serve.server_parts.http_api import model_card_sampling
            card_defaults = dict(model_card_sampling(model_arch, bool(thinking)) or {})
        except Exception:
            card_defaults = {}
    eff_defaults = {
        **card_defaults,
        **(getattr(svc, "sampling_defaults", None) or {}),
        **(getattr(svc, "shared", None) or {}),
    }
    if _has_non_unity_repeat_penalty(eff_defaults):
        return {**(req_dict or {}), "repetition_penalty": 1.0}
    return sampling


# ----------------------------------------------------------------------------
# Service / Engine Integration (`install(server_ns)`)
# ----------------------------------------------------------------------------

@dataclass
class _RequestGuardContext:
    think_end: str
    tool_openers: tuple[str, ...]
    guard: ThinkToolBudgetGuard | None = None


_WRAPPED_ENGINE_CLASSES: weakref.WeakSet[type] = weakref.WeakSet()
_WRAPPED_ENGINE_LOCK = threading.Lock()


def _ensure_engine_generate_guarded(engine: Any, hold_key: str) -> None:
    """Idempotently wrap the defining class's `generate()` so continuation passes strip `HOLD_KEY`
    once `<tool_call>` terminates think-budget counting, without turning `Service.engine` into a
    descriptor (keeping `mock.patch.object(svc, 'engine', ...)` and object identity 100% native).
    """
    if engine is None:
        return
    cls = type(engine)
    owner = None
    for base in cls.__mro__:
        if "generate" in base.__dict__:
            owner = base
            break
    if owner is None:
        return
    with _WRAPPED_ENGINE_LOCK:
        if owner in _WRAPPED_ENGINE_CLASSES:
            return
        orig_gen = owner.__dict__["generate"]
        if not callable(orig_gen):
            return

        def _agx_guarded_generate(eng_self, ids, max_new, sampling, cancel, *args, **kwargs):
            ctx = _ACTIVE_GUARD_CTX.get()
            eff_sampling = sampling
            if (
                ctx is not None
                and ctx.guard is not None
                and ctx.guard.should_strip_engine_hold()
                and isinstance(sampling, dict)
                and hold_key in sampling
            ):
                eff_sampling = {k: v for k, v in sampling.items() if k != hold_key}
            return orig_gen(eng_self, ids, max_new, eff_sampling, cancel, *args, **kwargs)

        setattr(owner, "generate", _agx_guarded_generate)
        _WRAPPED_ENGINE_CLASSES.add(owner)


def _refresh_env_settings(cfg: dict | None = None) -> None:
    """Sync think/tool guard env settings after `cfg['env']` propagation."""
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for key in ("STRATA_THINK_TOOL_GUARD", "STRATA_THINK_TOOL_OPENERS", "STRATA_GUARD_JSON_REPEAT_PENALTY"):
            val = cfg["env"].get(key)
            if val is not None:
                os.environ.setdefault(key, str(val))


def install(server_ns: dict[str, Any]) -> None:
    """Idempotently install think/tool-call budget guard & repeat_penalty safety onto `serve.server`."""
    if server_ns.get("_agx_think_tool_guard_installed"):
        return

    Service = server_ns["Service"]
    OutputParser = server_ns["OutputParser"]
    RawCompletionParser = server_ns["RawCompletionParser"]
    HOLD_KEY = server_ns["HOLD_KEY"]

    # 1. Intercept parser instantiation ONLY while inside an active guarded `Service._run`.
    orig_op_new = OutputParser.__new__

    def _agx_op_new(cls, *args, **kwargs):
        ctx = _ACTIVE_GUARD_CTX.get()
        if ctx is None or _CREATING_INNER.get() or not _guard_enabled():
            return orig_op_new(cls)
        tok = _CREATING_INNER.set(True)
        try:
            inner = orig_op_new(cls)
            inner.__init__(*args, **kwargs)
        finally:
            _CREATING_INNER.reset(tok)
        thinking = getattr(inner, "state", "") == "reasoning" or bool(getattr(inner, "reasoning_now", False))
        guard = ThinkToolBudgetGuard(
            thinking=thinking,
            think_end=ctx.think_end,
            tool_openers=ctx.tool_openers,
            enabled=True,
            has_schemas=bool(inner.schemas) if hasattr(inner, "schemas") else True,
        )
        ctx.guard = guard
        return GuardedParserProxy(inner, guard)

    OutputParser.__new__ = staticmethod(_agx_op_new)

    orig_raw_new = RawCompletionParser.__new__

    def _agx_raw_new(cls, *args, **kwargs):
        ctx = _ACTIVE_GUARD_CTX.get()
        if ctx is None or _CREATING_INNER.get() or not _guard_enabled():
            return orig_raw_new(cls)
        tok = _CREATING_INNER.set(True)
        try:
            inner = orig_raw_new(cls)
            inner.__init__(*args, **kwargs)
        finally:
            _CREATING_INNER.reset(tok)
        thinking = getattr(inner, "state", "") == "reasoning"
        guard = ThinkToolBudgetGuard(
            thinking=thinking,
            think_end=ctx.think_end,
            tool_openers=ctx.tool_openers,
            enabled=True,
            has_schemas=bool(inner.schemas) if hasattr(inner, "schemas") else True,
        )
        ctx.guard = guard
        return GuardedParserProxy(inner, guard)

    RawCompletionParser.__new__ = staticmethod(_agx_raw_new)

    # 2. Wrap `Service._run` with generator-scoped `_ACTIVE_GUARD_CTX` & `repeat_penalty = 1.0` safety.
    orig_run = Service._run

    def _agx_think_guard_run(
        self,
        ids,
        thinking,
        tools,
        max_new,
        sampling,
        cancel,
        force=None,
        declared_only=False,
        deferred=False,
        *,
        raw=False,
    ):
        eff_sampling = ensure_safe_repeat_penalty(self, sampling, tools=tools, raw=raw, thinking=thinking)
        if not _guard_enabled():
            return orig_run(
                self,
                ids,
                thinking,
                tools,
                max_new,
                eff_sampling,
                cancel,
                force=force,
                declared_only=declared_only,
                deferred=deferred,
                raw=raw,
            )
        _ensure_engine_generate_guarded(getattr(self, "engine", None), HOLD_KEY)
        ctx = _RequestGuardContext(
            think_end=getattr(self, "think_end", THINK_END) or THINK_END,
            tool_openers=configured_tool_openers(getattr(self, "family", None)),
        )
        gen = orig_run(
            self,
            ids,
            thinking,
            tools,
            max_new,
            eff_sampling,
            cancel,
            force=force,
            declared_only=declared_only,
            deferred=deferred,
            raw=raw,
        )

        def _guarded_gen():
            tok = _ACTIVE_GUARD_CTX.set(ctx)
            try:
                yield from gen
            finally:
                try:
                    gen.close()
                finally:
                    _ACTIVE_GUARD_CTX.reset(tok)

        return _guarded_gen()

    Service._run = _agx_think_guard_run

    server_ns["ThinkToolBudgetGuard"] = ThinkToolBudgetGuard
    server_ns["GuardedParserProxy"] = GuardedParserProxy
    server_ns["PostThinkSchemaMaskController"] = PostThinkSchemaMaskController
    server_ns["JsonRootMaskProvider"] = JsonRootMaskProvider
    server_ns["XGrammar2MaskProvider"] = XGrammar2MaskProvider
    server_ns["create_post_think_mask_controller"] = create_post_think_mask_controller
    server_ns["encode_raw_mask_words_b64"] = encode_raw_mask_words_b64
    server_ns["ensure_safe_repeat_penalty"] = ensure_safe_repeat_penalty
    server_ns["extract_post_think_content"] = extract_post_think_content
    server_ns["_agx_think_tool_guard_installed"] = True
