"""Strata-AGX `frontend.py` Think/Tool Intelligence Fixes + Hot-Path Parser Sidecar.

Keeps upstream `terminal/serve/frontend.py` diff hunks strictly `<= 5` lines (`check_agx_hooks.py`)
while delivering:
  - **Fix 1:** Strip mid-line glued `</think><think>` and `</think><tool_call>` transitions
    outside code/quotes/literal-pairs (while preserving #4077 line-start stripping AND mid-sentence
    prose mentions like `Write </think> to end the thinking.`), with chunk-split invariance.
  - **Fix 2:** Recognize unquoted literal `<think>...</think>` prose references on the same
    line in `_quoted_think_end()` and stop unconditionally bypassing `_quoted_think_end()` on
    `is_special_end` (only `self._force_think_end` bypasses it).
  - **Fix 3:** `json_tool_call()` safely accepts `obj["tool"]` when `"name"` is absent and
    `obj["tool"] in schemas`.
  - **Fix 4 & 5:** `_flag(v)` for string `"false"`/`"0"` in `enable_thinking` + Qwen4
    `enable_thinking=True` override over `reasoning_effort="off"`.
  - **Fast-path scan:** `'<' not in delta` O(1) fast path in `OutputParser.feed()`.
  - **Pre-compiled regex:** Single-pass cached `tag_re` / `mark_re` for `_mark`, `_has_tag`,
    and `unmark_think_literals`.
"""
from __future__ import annotations

import re
from typing import Any

THINK_START = "<think>"
THINK_END = "</think>"
CALL_START = "<tool_call>"

_TAG_RE_CACHE: dict[
    tuple[tuple[str, str], ...],
    tuple[re.Pattern | None, re.Pattern | None, dict[str, str], bool, bool],
] = {}
_OFF_EFFORT_WORDS = frozenset(("none", "off", "minimal", "disabled", "false"))


def enable_thinking_true_kwargs(kwargs: dict[str, Any], family: str | None) -> dict[str, Any]:
    """Handle `chat_template_kwargs.enable_thinking = true` on `ling32` and `qwen4`."""
    if family == "ling32":
        return {"enable_thinking": True}
    if family == "qwen4":
        if kwargs.get("enable_thinking") is False:
            return {"enable_thinking": True}
        out = dict(kwargs)
        out["enable_thinking"] = True
        return out
    return kwargs


def allow_effort_kw(kwargs: dict[str, Any], family: str | None, value: Any) -> bool:
    """True when `reasoning_effort` / `thinking_mode` inside `chat_template_kwargs` should apply."""
    if "enable_thinking" not in kwargs:
        return True
    return (
        family == "qwen4"
        and kwargs.get("enable_thinking") is True
        and str(value).strip().lower() not in _OFF_EFFORT_WORDS
    )


def resolve_json_tool_name(obj: Any, schemas: dict[str, Any]) -> str | None:
    """Resolve declared tool name from `obj['name']`, or `obj['tool']` strictly when `'name'` is absent."""
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if isinstance(name, str) and name in schemas:
        return name
    if name is None:
        alt = obj.get("tool")
        if isinstance(alt, str) and alt in schemas:
            return alt
    return None


def prose_think_pair_quoted(parser: Any, head: str, after: str) -> tuple[bool, bool | None]:
    """Detect unquoted prose `<think>...</think>` on the current line -> `(handled, result)`."""
    last_line_raw = head.rsplit("\n", 1)[-1]
    open_pos = last_line_raw.rfind(THINK_START)
    if not (open_pos >= 0 and open_pos > last_line_raw.rfind(THINK_END) and last_line_raw[:open_pos].strip()):
        return False, None
    if not after:
        return True, (False if parser._final else None)
    if parser.schemas:
        if after.startswith(CALL_START):
            kind = parser._follower(after[len(CALL_START):].lstrip())
            if kind == "wait":
                return True, None
            if kind == "call":
                return True, False
        elif CALL_START.startswith(after):
            return True, None
    after_s = after.lstrip(" \t")
    if not parser._final and after_s in ("`", "``"):
        return True, None
    if after_s.startswith("```"):
        return True, False
    if after[0] not in "\r\n":
        return True, True
    return False, None


def _odd_unescaped_quotes(text: str) -> bool:
    n = len(text)
    for qch in ('"', "'"):
        if qch not in text:
            continue
        total = 0
        bs = 0
        for i, c in enumerate(text):
            if c == "\\":
                bs += 1
                continue
            if c == qch and bs % 2 == 0:
                if qch == "'" and i > 0 and i + 1 < n and text[i - 1].isalnum() and text[i + 1].isalnum():
                    bs = 0
                    continue
                total += 1
            bs = 0
        if total % 2 == 1:
            return True
    return False


def stray_think_scan(parser: Any) -> tuple[int, int]:
    """Return `(strip_at, hold_at)` for stray `</think>` in `content` state after reasoning closed.

    - Line-start `</think>` is always stripped (#4077).
    - Mid-line `</think>` is stripped outside code/quotes/literal-pairs ONLY when glued to
      `<think>` or (with schemas) `<tool_call>`, preserving mid-sentence prose mentions.
    - Partial suffixes after mid-line `</think>` are held (`hold_at`) until decided so 1-byte
      and full-chunk delivery match identically.
    """
    buf = parser.buf
    k = buf.find(THINK_END)
    while k >= 0:
        before = buf[:k]
        cur_line = before.rsplit("\n", 1)[1] if "\n" in before else parser.line + before
        if not cur_line.strip():
            return k, -1
        snap = parser._snap()
        parser._track(before)
        in_code = parser._in_code()
        line_now = parser.line
        parser._restore(snap)
        if not in_code and not _odd_unescaped_quotes(line_now):
            open_pos = line_now.rfind(THINK_START)
            if not (open_pos >= 0 and open_pos > line_now.rfind(THINK_END)):
                after = buf[k + len(THINK_END):]
                glued_eol = bool(line_now) and not line_now[-1].isspace() and (
                    after.startswith("\n") or after.startswith("\r\n")
                )
                if after.startswith(THINK_START) or (parser.schemas and after.startswith(CALL_START)) or glued_eol:
                    return k, -1
                if not parser._final and (
                    not after
                    or after == "\r"
                    or THINK_START.startswith(after)
                    or (parser.schemas and CALL_START.startswith(after))
                ):
                    return -1, k
        k = buf.find(THINK_END, k + 1)
    return -1, -1


def consume_glued_think(parser: Any) -> bool:
    """Strip an immediately glued `<think>` after `</think>`; returns True iff parser must wait for more bytes."""
    if not getattr(parser, "_strip_glued_think", False):
        return False
    buf = parser.buf
    if not buf:
        return True
    if buf.startswith(THINK_START):
        parser.buf = buf[len(THINK_START):]
        parser._strip_glued_think = False
        return False
    if not parser._final and THINK_START.startswith(buf):
        return True
    parser._strip_glued_think = False
    return False


def handle_stray_think(parser: Any, call_idx: int, out: list[Any], Event: Any) -> int:
    """Handle stray `</think>` in `content` state -> 0 (none), 1 (stripped -> continue), 2 (held -> return out)."""
    stray, stray_hold = stray_think_scan(parser)
    if stray >= 0 and (call_idx < 0 or stray < call_idx):
        if stray:
            out.append(Event("content", parser._track(parser.buf[:stray])))
        parser.buf = parser.buf[stray + len(THINK_END):]
        parser._reset_track()
        parser.lead = True
        parser._strip_glued_think = True
        parser.stray_think += 1
        return 1
    if stray_hold >= 0 and (call_idx < 0 or stray_hold < call_idx):
        j = stray_hold
        while j > 0 and parser.buf[j - 1] == "\n":
            j -= 1
        if j > 0:
            out.append(Event("content", parser._track(parser.buf[:j])))
            parser.buf = parser.buf[j:]
        return 2
    return 0


def _compiled_tag_tools(tags: dict[str, str], literal_tags: dict[str, str], think_marks: dict[str, str], think_mark_re: re.Pattern):
    if not tags:
        return None, None, {}, True, False
    key = tuple(tags.items())
    cached = _TAG_RE_CACHE.get(key)
    if cached is not None:
        return cached
    keys = list(tags.keys())
    rev_marks = think_marks if tags is literal_tags else {v: k for k, v in tags.items()}
    all_have_lt = all("<" in k for k in keys)
    safe_for_sub = True
    marks_vals = list(tags.values())
    for idx_i, k_i in enumerate(keys):
        if not k_i:
            safe_for_sub = False
            break
        for idx_j in range(idx_i + 1, len(keys)):
            if k_i in keys[idx_j]:
                safe_for_sub = False
                break
        if not safe_for_sub:
            break
    if safe_for_sub:
        for mv in marks_vals:
            if any(mv and mv in k for k in keys):
                safe_for_sub = False
                break
    tag_re = re.compile("|".join(map(re.escape, keys)))
    mark_re = think_mark_re if tags is literal_tags else re.compile("|".join(map(re.escape, rev_marks)))
    entry = (tag_re, mark_re, rev_marks, all_have_lt, safe_for_sub)
    if len(_TAG_RE_CACHE) >= 64:
        _TAG_RE_CACHE.pop(next(iter(_TAG_RE_CACHE)))
    _TAG_RE_CACHE[key] = entry
    return entry


def install(fe_ns: dict[str, Any]) -> None:
    """Install cached literal-tag regexes & fast `OutputParser.feed()` onto `serve.frontend`."""
    if fe_ns.get("_agx_fe_parser_patch_installed"):
        return

    LITERAL_TAGS = fe_ns["LITERAL_TAGS"]
    THINK_MARKS = fe_ns["THINK_MARKS"]
    _THINK_MARK_RE = fe_ns["_THINK_MARK_RE"]
    Event = fe_ns["Event"]
    OutputParser = fe_ns["OutputParser"]

    def _agx_mark(text: str, tags: dict[str, str] = LITERAL_TAGS) -> str:
        if not text or not tags:
            return text
        tag_re, _mr, _rev, all_lt, safe_sub = _compiled_tag_tools(tags, LITERAL_TAGS, THINK_MARKS, _THINK_MARK_RE)
        if all_lt and "<" not in text:
            return text
        if safe_sub and tag_re is not None:
            return tag_re.sub(lambda m: tags[m.group(0)], text)
        for tag, mark in tags.items():
            text = text.replace(tag, mark)
        return text

    def _agx_has_tag(v: Any, tags: dict[str, str] = LITERAL_TAGS) -> bool:
        if not tags:
            return False
        tag_re, _mr, _rev, all_lt, _safe = _compiled_tag_tools(tags, LITERAL_TAGS, THINK_MARKS, _THINK_MARK_RE)

        def _walk(obj: Any) -> bool:
            if isinstance(obj, str):
                if not obj or (all_lt and "<" not in obj):
                    return False
                return tag_re.search(obj) is not None if tag_re is not None else any(tag in obj for tag in tags)
            if isinstance(obj, dict):
                return any(_walk(x) for x in obj.values())
            if isinstance(obj, list):
                return any(_walk(x) for x in obj)
            return False

        return _walk(v)

    def _agx_unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
        if not tags:
            return prompt, []
        _tr, mark_re, marks, _lt, _safe = _compiled_tag_tools(tags, LITERAL_TAGS, THINK_MARKS, _THINK_MARK_RE)
        if mark_re is None:
            return prompt, []
        out, spans, pos, n = [], [], 0, 0
        for m in mark_re.finditer(prompt):
            out.append(prompt[pos:m.start()])
            n += m.start() - pos
            tag = marks[m.group(0)]
            out.append(tag)
            spans.append((n, n + len(tag)))
            n += len(tag)
            pos = m.end()
        out.append(prompt[pos:])
        return "".join(out), spans

    fe_ns["_mark"] = _agx_mark
    fe_ns["_has_tag"] = _agx_has_tag
    fe_ns["unmark_think_literals"] = _agx_unmark_think_literals

    orig_init = OutputParser.__init__
    orig_feed = OutputParser.feed
    orig_feed_token = getattr(OutputParser, "feed_token", None)

    def _agx_op_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._strip_glued_think = False

    def _agx_op_feed(self, delta: str) -> list[Any]:
        # Hardened O(1) plain-token fast path: ONLY fires when no buffered/held/pending state exists
        # and delta contains no tag opener ('<'), newline ('\n'), or markdown backtick ('`').
        if (
            not self._held
            and not self.buf
            and not self.pending
            and delta
            and "<" not in delta
            and "\n" not in delta
            and "`" not in delta
        ):
            st = self.state
            if st == "reasoning":
                return [Event("reasoning", self._track(delta))]
            if (
                st == "content"
                and not getattr(self, "_strip_glued_think", False)
                and not self.lead
                and (not (self.recover and self.schemas) or bool(delta.strip(" \t")))
            ):
                return [Event("content", self._track(delta))]
        return orig_feed(self, delta)

    def _agx_op_feed_token(self, piece: str, *, is_special: bool = False) -> list[Any]:
        if is_special and THINK_END in piece and callable(orig_feed_token):
            return orig_feed_token(self, piece, is_special=True)
        return self.feed(piece)

    OutputParser.__init__ = _agx_op_init
    OutputParser.feed = _agx_op_feed
    OutputParser.feed_token = _agx_op_feed_token
    fe_ns["_agx_fe_parser_patch_installed"] = True
