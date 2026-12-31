"""Message-level incremental prompt prefix cache (`STRATA_MSG_PREFIX_CACHE`) & single-pass Jinja2 rendering."""
from __future__ import annotations

import array
import collections
from collections.abc import Iterable, Mapping
import hashlib
import json
import os
import threading
from typing import Any
import weakref

from serve import hy4_dialect, ling32_dialect, qwen4_dialect
from serve.agx.ipc_zerocopy import concat_i32_prefix, encode_marked_i32, to_i32_array, zero_copy_ids_enabled
from serve.agx.jinja_fast import _ORJSON, fast_prompt_prep_enabled
from serve.frontend import (
    ChatTemplate,
    THINK_END,
    TemplateRequestError,
    _has_image,
    _text_of,
    continuation_of,
    mark_think_literals,
    unmark_think_literals,
)

# Exact SHA-256 of `\n`-normalized `terminal/tests/data/qwen4/chat_template.jinja`.
# Fast pure-Python renderer ONLY runs when template.source matches this exact digest!
QWEN4_TEMPLATE_SHA256 = "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f"
_QWEN4_TOOLS_HEAD = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
)
_QWEN4_TOOLS_TAIL = (
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
    "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
)


def fast_qwen4_render_enabled() -> bool:
    """True when pure-Python Qwen4 renderer is active (opt-in via `STRATA_FAST_QWEN4_RENDER=1`,
    `STRATA_MSG_PREFIX_CACHE=1|2`, or `STRATA_FAST_PROMPT_PREP=1`; explicit `0` disables)."""
    raw = os.environ.get("STRATA_FAST_QWEN4_RENDER")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in ("1", "true", "on", "yes")
    return os.environ.get("STRATA_MSG_PREFIX_CACHE") in ("1", "2") or fast_prompt_prep_enabled()


def _qwen4_tojson(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False)


def _qwen4_render_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Iterable) and not isinstance(content, Mapping):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                itype = item.get("type")
                if itype == "text":
                    t = item.get("text", "")
                    parts.append(str(t) if t else "")
                elif itype in ("image", "image_url"):
                    parts.append("<|vision_start|><|image_pad|><|vision_end|>")
                elif itype in ("video", "video_url"):
                    parts.append("<|vision_start|><|video_pad|><|vision_end|>")
                elif itype in ("audio", "audio_url"):
                    parts.append("<|audio_start|><|audio_pad|><|audio_end|>")
                else:
                    raise TemplateRequestError(
                        f"Unexpected content part type {itype}. Supported types are text, image, image_url, video, video_url, audio and audio_url."
                    )
            else:
                raise TypeError("non-mapping content item")
        return "".join(parts)
    if content is not None:
        return _qwen4_tojson(content)
    return ""


def _qwen4_render_reasoning(reasoning: Any) -> str:
    if isinstance(reasoning, str):
        return reasoning
    if isinstance(reasoning, Iterable) and not isinstance(reasoning, Mapping):
        parts: list[str] = []
        for item in reasoning:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and item.get("type") in (None, "text"):
                t = item.get("text", "")
                parts.append(str(t) if t else "")
            else:
                parts.append(_qwen4_tojson(item))
        return "".join(parts)
    if reasoning is not None:
        return _qwen4_tojson(reasoning)
    return ""


def _qwen4_render_tools(tools: Any) -> str:
    parts = [_QWEN4_TOOLS_HEAD]
    for tool in tools:
        if not isinstance(tool, Mapping):
            raise TemplateRequestError(f"Unexpected tool spec {tool}. Expected a function schema dict.")
        if tool.get("type") == "function" and "function" in tool:
            parts.append(_qwen4_tojson(tool))
        elif "function" in tool:
            parts.append(_qwen4_tojson({"type": "function", "function": tool["function"]}))
        else:
            parts.append(_qwen4_tojson({"type": "function", "function": tool}))
        parts.append("\n")
    parts.append(_QWEN4_TOOLS_TAIL)
    return "".join(parts)


def _qwen4_render_tool_calls(tool_calls: Any) -> str:
    parts: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, Mapping):
            raise TypeError("non-mapping tool_call")
        fn = tc.get("function")
        if isinstance(fn, Mapping):
            name = fn.get("name", "")
            arguments = fn.get("arguments")
        else:
            name = tc.get("name", "")
            arguments = tc.get("arguments")
        parts.append(f"<tool_call>\n<function={name}>\n")
        if isinstance(arguments, Mapping):
            for arg_name, arg_value in arguments.items():
                kn = arg_name if isinstance(arg_name, str) else _qwen4_tojson(arg_name)
                kv = arg_value if isinstance(arg_value, str) else _qwen4_tojson(arg_value)
                parts.append(f"<parameter={kn}>\n{kv}\n</parameter>\n")
        elif arguments is not None and (not isinstance(arguments, str) or arguments.strip() != ""):
            raise TemplateRequestError("Unexpected argument types. Expected dict.")
        parts.append("</function>\n</tool_call>")
    return "".join(parts)


def render_qwen4_fast(
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    add_generation_prompt: bool = True,
    enable_thinking: Any = None,
    reasoning_effort: Any = None,
    preserve_thinking: Any = True,
) -> str:
    """O(M) pure-Python renderer bit-identical to `qwen4/chat_template.jinja` (replaces O(M^2) sandboxed Jinja2)."""
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise TemplateRequestError(f"Unexpected enable_thinking {enable_thinking}. Expected true, false or none.")
    if reasoning_effort is not None and reasoning_effort not in ("xhigh", "high", "low", "off"):
        raise TemplateRequestError(
            f"Unexpected reasoning effort {reasoning_effort}. Supported efforts are xhigh, high, low and off."
        )
    if enable_thinking is None:
        effort = reasoning_effort if reasoning_effort is not None else "high"
    elif enable_thinking:
        if reasoning_effort == "off":
            raise TemplateRequestError("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.")
        effort = reasoning_effort if reasoning_effort is not None else "high"
    else:
        if reasoning_effort is not None and reasoning_effort != "off":
            raise TemplateRequestError(
                f"Conflicting thinking settings: enable_thinking=false with reasoning_effort={reasoning_effort}."
            )
        effort = "off"

    if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
        raise TemplateRequestError(f"Unexpected preserve_thinking {preserve_thinking}. Expected true, false or none.")
    preserve = True if preserve_thinking is None else preserve_thinking

    out: list[str] = [f"<|im_start|>system\nReasoning effort is set to {effort}."]
    if tools:
        out.append("\n\n")
        out.append(_qwen4_render_tools(tools))
    out.append("<|im_end|>\n")

    ordered: list[Mapping[str, Any]] = []
    call_ids: list[str] = []
    pending: list[tuple[int | None, Mapping[str, Any]]] = []
    unresolved = False

    for msg in (*messages, None):
        if msg is None or (isinstance(msg, Mapping) and msg.get("role") != "tool"):
            if pending:
                if not unresolved:
                    pending.sort(key=lambda pair: pair[0])  # type: ignore[arg-type,return-value]
                for _pos, pm in pending:
                    ordered.append(pm)
                pending.clear()
            unresolved = False
            if msg is not None:
                if not isinstance(msg, Mapping):
                    raise TypeError("non-mapping message")
                if msg.get("role") == "assistant":
                    call_ids = []
                    for c in msg.get("tool_calls") or ():
                        if isinstance(c, Mapping) and c.get("id") is not None:
                            call_ids.append(str(c["id"]))
                ordered.append(msg)
        else:
            if not isinstance(msg, Mapping):
                raise TypeError("non-mapping message")
            content = msg.get("content")
            if isinstance(content, Iterable) and not isinstance(content, (str, Mapping)):
                for part in content:
                    if not isinstance(part, str) and (not isinstance(part, Mapping) or part.get("type") != "text"):
                        unresolved = True
            elif content is not None and not isinstance(content, str):
                unresolved = True
            cid = msg.get("tool_call_id")
            match_pos: int | None = None
            if cid is not None:
                cid_s = str(cid)
                for idx_c, call_id in enumerate(call_ids):
                    if call_id == cid_s:
                        match_pos = idx_c
                        break
            if match_pos is None:
                unresolved = True
            pending.append((match_pos, msg))

    last_user = -1
    if not preserve:
        for idx_m, m in enumerate(ordered):
            if m.get("role") == "user":
                last_user = idx_m

    for idx_m, m in enumerate(ordered):
        raw_role = m.get("role")
        role = "system" if raw_role == "developer" else raw_role
        if role in ("system", "user"):
            out.append(f"<|im_start|>{role}\n{_qwen4_render_content(m.get('content'))}<|im_end|>\n")
        elif role == "assistant":
            if not preserve and idx_m < last_user:
                reasoning = ""
            elif "reasoning_content" in m:
                reasoning = _qwen4_render_reasoning(m["reasoning_content"]).strip()
            elif "reasoning" in m:
                reasoning = _qwen4_render_reasoning(m["reasoning"]).strip()
            else:
                reasoning = ""
            content_s = _qwen4_render_content(m.get("content")).strip()
            out.append("<|im_start|>assistant\n<think>")
            if effort == "off" and not reasoning:
                out.append("</think>")
                think_completion = ""
            else:
                think_completion = reasoning + "</think>"
            out.append(think_completion + content_s)
            tcs = m.get("tool_calls")
            if tcs:
                out.append(_qwen4_render_tool_calls(tcs))
            out.append("<|im_end|>\n")
        elif role == "tool":
            out.append(f"<|im_start|>tool\n{_qwen4_render_content(m.get('content'))}\n<|im_end|>\n")
        else:
            raise TemplateRequestError(
                f"Unexpected message role {raw_role}. Supported roles are system, developer, user, assistant and tool."
            )

    if add_generation_prompt:
        out.append("<|im_start|>assistant\n<think></think>" if effort == "off" else "<|im_start|>assistant\n<think>")

    return "".join(out)


def _is_exact_qwen4_template(tpl: Any) -> bool:
    cached = getattr(tpl, "_agx_qwen4_sha_ok", None)
    if cached is not None:
        return cached
    src = getattr(tpl, "source", None)
    ok = (
        isinstance(src, str)
        and hashlib.sha256(src.replace("\r\n", "\n").encode("utf-8")).hexdigest() == QWEN4_TEMPLATE_SHA256
    )
    try:
        setattr(tpl, "_agx_qwen4_sha_ok", ok)
    except Exception:
        pass
    return ok


def shared_system_start(messages: list[dict] | None) -> int:
    """Count leading system/developer messages shared across prompts."""
    if not messages:
        return 0
    k = 0
    for m in messages:
        if isinstance(m, dict) and m.get("role") in ("system", "developer"):
            k += 1
        else:
            break
    return k


def deepseek_shared_start(messages: list[dict] | None) -> int:
    """Alias matching legacy DeepSeek/Qwen4 shared-system prefix helper."""
    return shared_system_start(messages)


_MAX_STRIP_CACHE_CONTROL_DEPTH = 64


def _strip_cache_control_rec(
    obj: Any,
    depth: int,
    active: set[int],
    memo: dict[int, Any],
) -> tuple[Any, bool]:
    if not isinstance(obj, (dict, list, tuple)):
        return obj, False
    oid = id(obj)
    if oid in memo:
        return memo[oid], False
    if depth >= _MAX_STRIP_CACHE_CONTROL_DEPTH or oid in active:
        return obj, True
    active.add(oid)
    hit_cap = False
    try:
        if isinstance(obj, dict):
            out_dict: dict[Any, Any] | None = None
            for k, v in obj.items():
                if k == "cache_control":
                    if out_dict is None:
                        out_dict = {}
                        for pk, pv in obj.items():
                            if pk == k:
                                break
                            out_dict[pk] = pv
                    continue
                if isinstance(v, (dict, list, tuple)):
                    sv, child_cap = _strip_cache_control_rec(v, depth + 1, active, memo)
                    if child_cap:
                        hit_cap = True
                else:
                    sv = v
                if out_dict is not None:
                    out_dict[k] = sv
                elif sv is not v:
                    out_dict = {}
                    for pk, pv in obj.items():
                        if pk == k:
                            break
                        out_dict[pk] = pv
                    out_dict[k] = sv
            res = out_dict if out_dict is not None else obj
        elif isinstance(obj, list):
            out_list: list[Any] | None = None
            for idx_l, elem in enumerate(obj):
                if isinstance(elem, (dict, list, tuple)):
                    se, child_cap = _strip_cache_control_rec(elem, depth + 1, active, memo)
                    if child_cap:
                        hit_cap = True
                else:
                    se = elem
                if out_list is not None:
                    out_list.append(se)
                elif se is not elem:
                    out_list = list(obj[:idx_l])
                    out_list.append(se)
            res = out_list if out_list is not None else obj
        else:
            out_tup: list[Any] | None = None
            for idx_t, elem in enumerate(obj):
                if isinstance(elem, (dict, list, tuple)):
                    se, child_cap = _strip_cache_control_rec(elem, depth + 1, active, memo)
                    if child_cap:
                        hit_cap = True
                else:
                    se = elem
                if out_tup is not None:
                    out_tup.append(se)
                elif se is not elem:
                    out_tup = list(obj[:idx_t])
                    out_tup.append(se)
            res = tuple(out_tup) if out_tup is not None else obj
    finally:
        active.discard(oid)
    if not hit_cap:
        memo[oid] = res
    return res, hit_cap


def _strip_cache_control(obj: Any, _depth: int = 0) -> Any:
    if not isinstance(obj, (dict, list, tuple)):
        return obj
    res, _ = _strip_cache_control_rec(obj, _depth, set(), {})
    return res


def _fast_dumps_bytes(obj: Any, *, fast_v2: bool) -> bytes:
    obj = _strip_cache_control(obj)
    if fast_v2 and _ORJSON is not None:
        try:
            return _ORJSON.dumps(obj, option=_ORJSON.OPT_SORT_KEYS)
        except TypeError:
            pass
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _ensure_cache_attrs(svc: Any) -> None:
    d = svc.__dict__
    if "_msg_prefix_lock" not in d:
        d["_msg_prefix_lock"] = threading.Lock()
    if "_msg_prefix_cache" not in d:
        d["_msg_prefix_cache"] = collections.OrderedDict()
    if "_dummy_prefix_cache" not in d:
        d["_dummy_prefix_cache"] = {}
    if "_gen_tail_cache" not in d:
        d["_gen_tail_cache"] = {}


def encode_prompt_msg_cache(
    self,
    messages,
    tools,
    kwargs,
    store: bool,
    *,
    as_array: bool = False,
    return_closed: bool = False,
):
    """Incremental message-level prefix cache for `Service._encode_prompt` & `Service.encode_prompt`."""
    _ensure_cache_attrs(self)
    keep_empty = os.environ.get("STRATA_KEEP_EMPTY_TURNS") == "1"
    filtered = [
        m for i, m in enumerate(messages)
        if i == len(messages) - 1 or keep_empty or not (
            isinstance(m, dict) and m.get("role") == "assistant"
            and not _text_of(m.get("content")).strip()
            and not _has_image(m.get("content")) and not m.get("tool_calls")
        )
    ]
    if not filtered:
        return None
    num_sys = shared_system_start(filtered)
    if getattr(self, "hy4", False):
        norm_kw = hy4_dialect.template_kwargs(kwargs)
        use_effort_end = False
    elif getattr(self, "ling32", False):
        norm_kw = ling32_dialect.template_kwargs(kwargs)
        use_effort_end = False
    elif getattr(self, "family", None) == "qwen4":
        norm_kw = qwen4_dialect.template_kwargs(kwargs)
        use_effort_end = False
    else:
        norm_kw = dict(kwargs or {})
        use_effort_end = bool(getattr(self, "effort_end", False))
    norm_kw.pop("add_generation_prompt", None)
    base_kw = (
        {k: v for k, v in norm_kw.items() if k not in ("reasoning_effort", "enable_thinking")}
        if use_effort_end
        else norm_kw
    )
    effort_key = None if use_effort_end else (norm_kw.get("enable_thinking"), norm_kw.get("reasoning_effort"))
    extra_kw = tuple(sorted((k, repr(v)) for k, v in base_kw.items()))
    fast_v2 = os.environ.get("STRATA_MSG_PREFIX_CACHE") == "2"

    h = hashlib.blake2b(digest_size=16)
    tpl_src_h = getattr(self.template, "source", None)
    tpl_tag = hash(tpl_src_h) if isinstance(tpl_src_h, str) else 0
    h.update(f"{id(self.template)}:{tpl_tag}:{int(use_effort_end)}:{int(keep_empty)}:{effort_key!r}:{extra_kw!r}:".encode("utf-8"))
    tools_bytes = _fast_dumps_bytes(tools or [], fast_v2=fast_v2)
    tools_fp = hashlib.blake2b(tools_bytes, digest_size=12).digest() if tools else b""
    h.update(tools_bytes)
    cum_hashes = [h.digest()]
    for m in filtered:
        h.update(b"\x00")
        h.update(_fast_dumps_bytes(m, fast_v2=fast_v2))
        cum_hashes.append(h.digest())

    min_k = max(1, num_sys)
    hit_k = -1
    hit_val = None
    if len(filtered) > min_k:
        with self._msg_prefix_lock:
            for k in range(len(filtered) - 1, min_k - 1, -1):
                if (isinstance(filtered[k - 1], dict) and filtered[k - 1].get("role") == "tool") or (
                    isinstance(filtered[k], dict) and filtered[k].get("role") == "tool"
                ):
                    continue
                val = self._msg_prefix_cache.get(cum_hashes[k])
                if val is not None:
                    self._msg_prefix_cache.move_to_end(cum_hashes[k])
                    hit_k = k
                    hit_val = val
                    break

    can_store_end = store and len(filtered) >= min_k and not (
        isinstance(filtered[-1], dict) and filtered[-1].get("role") == "tool"
    )

    _UNSET = object()
    last_msg = filtered[-1] if filtered and isinstance(filtered[-1], dict) else None
    last_role = last_msg.get("role") if last_msg is not None else None
    last_has_complex = bool(
        last_msg is not None and (
            last_msg.get("tool_calls")
            or not isinstance(last_msg.get("content", ""), str)
        )
    )
    add_gen = (kwargs or {}).get("add_generation_prompt", True) is not False

    def _resolve_gen_tail(role: str | None, probe_tools=None, probe_tools_fp: bytes = b"") -> str | None:
        if use_effort_end or not add_gen or last_has_complex or role not in ("user", "assistant", "system", "developer"):
            return None
        tpl_obj = self.template
        tpl_src = getattr(tpl_obj, "source", None)
        tpl_src_key = tpl_src if isinstance(tpl_src, str) else None
        try:
            tpl_wref = weakref.ref(tpl_obj)
        except TypeError:
            tpl_wref = None
        if tpl_wref is None and tpl_src_key is None:
            return None
        gt_cache = self._gen_tail_cache
        rp_id = id(getattr(self.render_prompt, "__func__", self.render_prompt))
        gt_key = (id(tpl_obj), tpl_src_key, rp_id, role, add_gen, effort_key, extra_kw, probe_tools_fp)
        with self._msg_prefix_lock:
            cached_entry = gt_cache.pop(gt_key, _UNSET)
            if cached_entry is not _UNSET:
                c_tail, c_wref = cached_entry
                if c_wref is None or c_wref() is tpl_obj:
                    gt_cache[gt_key] = cached_entry
                    return c_tail
        if role == "assistant":
            probe_msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
        else:
            probe_msgs = [{"role": role, "content": "x"}]
        try:
            p_hist = tpl_obj.render(probe_msgs, tools=probe_tools, add_generation_prompt=False, **base_kw)
            p_full = self.render_prompt(probe_msgs, probe_tools, kwargs)
        except Exception:
            tail_val = None
        else:
            tail_val = p_full[len(p_hist):] if (p_full.startswith(p_hist) and len(p_full) > len(p_hist)) else None
        with self._msg_prefix_lock:
            gt_cache.pop(gt_key, None)
            if len(gt_cache) >= 128:
                gt_cache.pop(next(iter(gt_cache)))
            gt_cache[gt_key] = (tail_val, tpl_wref)
        return tail_val

    if hit_val is not None:
        prefix_ids, cut_char, cut_tok, prefix_tail_str = hit_val[:4]
        prefix_hint = hit_val[4] if len(hit_val) >= 5 else None
        suffix = filtered[hit_k:]
        marked_suffix, _, suffix_changed = mark_think_literals(suffix, None, self.literals)
        dummy = {"role": "user", "content": "x"}
        if fast_v2:
            dp_key = (id(self.template), extra_kw)
            with self._msg_prefix_lock:
                dummy_prefix = self._dummy_prefix_cache.pop(dp_key, None)
                if dummy_prefix is not None:
                    self._dummy_prefix_cache[dp_key] = dummy_prefix
            if dummy_prefix is None:
                dummy_prefix = self.template.render([dummy], tools=None, add_generation_prompt=False, **base_kw)
                with self._msg_prefix_lock:
                    self._dummy_prefix_cache.pop(dp_key, None)
                    if len(self._dummy_prefix_cache) >= 128:
                        self._dummy_prefix_cache.pop(next(iter(self._dummy_prefix_cache)))
                    self._dummy_prefix_cache[dp_key] = dummy_prefix
        else:
            dummy_prefix = self.template.render([dummy], tools=None, add_generation_prompt=False, **base_kw)
        cached_tail = _resolve_gen_tail(last_role) if fast_v2 else None
        hit_single_pass = False
        if cached_tail:
            full_both = self.render_prompt([dummy] + marked_suffix, None, kwargs)
            if full_both.endswith(cached_tail):
                hist_both = full_both[:-len(cached_tail)]
                hit_single_pass = True
            else:
                hist_both = self.template.render([dummy] + marked_suffix, tools=None, add_generation_prompt=False, **base_kw)
        else:
            hist_both = self.template.render([dummy] + marked_suffix, tools=None, add_generation_prompt=False, **base_kw)
            full_both = self.render_prompt([dummy] + marked_suffix, None, kwargs)
        if hist_both.startswith(dummy_prefix) and full_both.startswith(dummy_prefix):
            closed_flag = full_both.rstrip().endswith(THINK_END)
            hist_suffix = hist_both[len(dummy_prefix):]
            full_suffix = full_both[len(dummy_prefix):]
            hist_plain: tuple[tuple[int, int], ...] = ()
            if suffix_changed:
                hist_suffix, hist_plain_list = unmark_think_literals(hist_suffix, self.literals)
                hist_plain = tuple(hist_plain_list)
                if hit_single_pass:
                    full_suffix = hist_suffix + cached_tail
                else:
                    full_suffix, _ = unmark_think_literals(full_suffix, self.literals)
            if full_suffix.startswith(hist_suffix):
                gen_tail = full_suffix[len(hist_suffix):]
                tail_in = prefix_tail_str + hist_suffix
                off_c = len(prefix_tail_str)
                tail_plain = tuple((s_i + off_c, e_i + off_c) for s_i, e_i in hist_plain)
                delta_ids, delta_marks = encode_marked_i32(self.tok, tail_in, parse_special=True, plain=tail_plain)
                if delta_marks:
                    d_c, d_n = delta_marks[-1]
                    new_hist_ids = concat_i32_prefix(prefix_ids, cut_tok, delta_ids)
                    new_cut_tok = cut_tok + d_n
                    new_tail = tail_in[d_c:]
                    new_hint = None
                    new_cut_char = cut_char + d_c
                    if prefix_hint is not None and fast_prompt_prep_enabled():
                        p_str, p_plain, p_marks = prefix_hint
                        new_h_str = p_str[:cut_char] + tail_in
                        p_len = len(p_str)
                        new_h_plain = tuple(p_plain) + tuple((s_i + p_len, e_i + p_len) for s_i, e_i in hist_plain)
                        new_h_marks = tuple(
                            m for m in p_marks if m[1] < cut_tok
                        ) + tuple((cut_char + dm_c, cut_tok + dm_n) for dm_c, dm_n in delta_marks)
                        new_hint = (new_h_str, new_h_plain, new_h_marks)
                    if can_store_end:
                        cache_entry = (
                            (new_hist_ids, new_cut_char, new_cut_tok, new_tail, new_hint)
                            if new_hint is not None
                            else (new_hist_ids, d_c, new_cut_tok, new_tail)
                        )
                        with self._msg_prefix_lock:
                            self._msg_prefix_cache[cum_hashes[len(filtered)]] = cache_entry
                            self._msg_prefix_cache.move_to_end(cum_hashes[len(filtered)])
                            while len(self._msg_prefix_cache) > 128:
                                self._msg_prefix_cache.popitem(last=False)
                    gen_plain = tuple(
                        (max(0, s_i - d_c), e_i - d_c) for s_i, e_i in tail_plain if e_i > d_c
                    )
                    gen_ids, _ = encode_marked_i32(self.tok, new_tail + gen_tail, parse_special=True, plain=gen_plain)
                    out_ids = concat_i32_prefix(new_hist_ids, new_cut_tok, gen_ids)
                    if new_hint is not None and hasattr(self, "_prep_hint_tls"):
                        self._prep_hint_tls.hint = (new_hint[0], new_hint[1], new_hint[2], len(out_ids))
                    if hasattr(self, "_last_prompt_arr_tls"):
                        self._last_prompt_arr_tls.arr = out_ids if isinstance(out_ids, array.array) else to_i32_array(out_ids)
                    res_ids = out_ids if as_array else (out_ids.tolist() if isinstance(out_ids, array.array) else out_ids)
                    return (res_ids, closed_flag) if return_closed else res_ids

    if not can_store_end:
        return None

    marked, marked_tools, changed = mark_think_literals(filtered, tools, self.literals)
    cached_tail = _resolve_gen_tail(last_role, tools, tools_fp) if fast_v2 else None
    miss_single_pass = False
    if cached_tail:
        full_str = self.render_prompt(marked, marked_tools, kwargs)
        if full_str.endswith(cached_tail):
            hist_str = full_str[:-len(cached_tail)]
            miss_single_pass = True
        else:
            hist_str = self.template.render(marked, tools=marked_tools, add_generation_prompt=False, **base_kw)
    else:
        hist_str = self.template.render(marked, tools=marked_tools, add_generation_prompt=False, **base_kw)
        full_str = self.render_prompt(marked, marked_tools, kwargs)
    closed_flag = full_str.rstrip().endswith(THINK_END)
    hist_plain = ()
    if changed:
        hist_str, hist_plain_list = unmark_think_literals(hist_str, self.literals)
        hist_plain = tuple(hist_plain_list)
        if miss_single_pass:
            full_str = hist_str + cached_tail
        else:
            full_str, _ = unmark_think_literals(full_str, self.literals)
    if not full_str.startswith(hist_str):
        return None
    hist_ids, hist_marks = encode_marked_i32(self.tok, hist_str, parse_special=True, plain=hist_plain)
    if not hist_marks:
        return None
    c_c, c_n = hist_marks[-1]
    tail_str = hist_str[c_c:]
    h_marks_tup = tuple(hist_marks)
    miss_entry = (
        (hist_ids, c_c, c_n, tail_str, (hist_str, hist_plain, h_marks_tup))
        if fast_prompt_prep_enabled()
        else (hist_ids, c_c, c_n, tail_str)
    )
    # Swarm shared-prefix boundary cache: on MISS when messages start with shared system/developer
    # message(s) followed by a unique user suffix (`len(filtered) > num_sys >= 1`), ALSO cache the
    # exact system boundary `cum_hashes[num_sys]` using zero extra tokenization (slice `hist_ids`
    # at the last special-token mark <= len(sys_hist_str)) so agents 2..N hit 100% of the time!
    sys_entry = None
    if num_sys >= 1 and len(filtered) > num_sys:
        with self._msg_prefix_lock:
            sys_already = cum_hashes[num_sys] in self._msg_prefix_cache
        if not sys_already:
            try:
                sys_msgs = filtered[:num_sys]
                marked_sys, marked_tools_sys, changed_sys = mark_think_literals(sys_msgs, tools, self.literals)
                sys_hist_str = self.template.render(
                    marked_sys, tools=marked_tools_sys, add_generation_prompt=False, **base_kw
                )
                sys_plain: tuple[tuple[int, int], ...] = ()
                if changed_sys:
                    sys_hist_str, sys_plain_list = unmark_think_literals(sys_hist_str, self.literals)
                    sys_plain = tuple(sys_plain_list)
                sys_len = len(sys_hist_str)
                if (
                    sys_len > 0
                    and hist_str.startswith(sys_hist_str)
                    and all(e_i <= sys_len or s_i >= sys_len for s_i, e_i in hist_plain)
                ):
                    s_mark = None
                    for m_c, m_n in hist_marks:
                        if m_c <= sys_len:
                            s_mark = (m_c, m_n)
                        else:
                            break
                    if s_mark is not None and s_mark[1] > 0:
                        sc_c, sc_n = s_mark
                        sys_ids_slice = hist_ids[:sc_n]
                        sys_tail_str = sys_hist_str[sc_c:]
                        if fast_prompt_prep_enabled():
                            s_marks_tup = tuple(m for m in hist_marks if m[0] <= sys_len)
                            sys_entry = (sys_ids_slice, sc_c, sc_n, sys_tail_str, (sys_hist_str, sys_plain, s_marks_tup))
                        else:
                            sys_entry = (sys_ids_slice, sc_c, sc_n, sys_tail_str)
            except Exception:
                sys_entry = None
    with self._msg_prefix_lock:
        if sys_entry is not None:
            self._msg_prefix_cache[cum_hashes[num_sys]] = sys_entry
            self._msg_prefix_cache.move_to_end(cum_hashes[num_sys])
        self._msg_prefix_cache[cum_hashes[len(filtered)]] = miss_entry
        self._msg_prefix_cache.move_to_end(cum_hashes[len(filtered)])
        while len(self._msg_prefix_cache) > 128:
            self._msg_prefix_cache.popitem(last=False)
    gen_tail = full_str[len(hist_str):]
    gen_plain = tuple(
        (max(0, s_i - c_c), e_i - c_c) for s_i, e_i in hist_plain if e_i > c_c
    )
    gen_ids, _ = encode_marked_i32(self.tok, tail_str + gen_tail, parse_special=True, plain=gen_plain)
    out_ids = concat_i32_prefix(hist_ids, c_n, gen_ids)
    if fast_prompt_prep_enabled() and hasattr(self, "_prep_hint_tls"):
        self._prep_hint_tls.hint = (hist_str, hist_plain, h_marks_tup, len(out_ids))
    if hasattr(self, "_last_prompt_arr_tls"):
        self._last_prompt_arr_tls.arr = out_ids if isinstance(out_ids, array.array) else to_i32_array(out_ids)
    res_ids = out_ids if as_array else (out_ids.tolist() if isinstance(out_ids, array.array) else out_ids)
    return (res_ids, closed_flag) if return_closed else res_ids


_SERVER_NS: dict[str, Any] = {}


def _refresh_env_settings(cfg: dict | None = None) -> None:
    """Sync message prefix cache env settings into server namespace after `cfg['env']` propagation."""
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k in ("STRATA_MSG_PREFIX_CACHE", "STRATA_KEEP_EMPTY_TURNS", "STRATA_FAST_QWEN4_RENDER"):
            if k in cfg["env"] and cfg["env"][k] is not None:
                os.environ.setdefault(k, str(cfg["env"][k]))
    ns = _SERVER_NS
    ns["MSG_PREFIX_CACHE"] = os.environ.get("STRATA_MSG_PREFIX_CACHE", "0").strip()
    ns["KEEP_EMPTY_TURNS"] = os.environ.get("STRATA_KEEP_EMPTY_TURNS", "0").strip() == "1"
    ns["FAST_QWEN4_RENDER"] = fast_qwen4_render_enabled()


def install(server_ns: dict[str, Any]) -> None:
    global _SERVER_NS
    _SERVER_NS = server_ns
    _refresh_env_settings()
    Service = server_ns["Service"]
    server_ns["shared_system_start"] = shared_system_start
    server_ns["deepseek_shared_start"] = deepseek_shared_start
    server_ns["render_qwen4_fast"] = render_qwen4_fast
    server_ns["QWEN4_TEMPLATE_SHA256"] = QWEN4_TEMPLATE_SHA256

    if not getattr(ChatTemplate.render, "_agx_qwen4_fast_wrapped", False):
        orig_tpl_render = ChatTemplate.render

        def _agx_tpl_render(
            self,
            messages: list[dict],
            tools: list[dict] | None = None,
            add_generation_prompt: bool = True,
            **kwargs,
        ) -> str:
            if (
                fast_qwen4_render_enabled()
                and getattr(self, "_is_qwen4", False)
                and _is_exact_qwen4_template(self)
                and all(k in ("enable_thinking", "reasoning_effort", "preserve_thinking") for k in kwargs)
            ):
                prep_msgs = self._as_written(messages)
                keep_empty = os.environ.get("STRATA_KEEP_EMPTY_TURNS") == "1"
                prep_msgs = [
                    m for i, m in enumerate(prep_msgs)
                    if i == len(prep_msgs) - 1 or keep_empty or not (
                        isinstance(m, dict)
                        and m.get("role") == "assistant"
                        and not _text_of(m.get("content")).strip()
                        and not m.get("content_blocks")
                        and not _has_image(m.get("content"))
                        and not m.get("tool_calls")
                    )
                ]
                try:
                    return render_qwen4_fast(
                        prep_msgs,
                        tools=tools,
                        add_generation_prompt=add_generation_prompt,
                        enable_thinking=kwargs.get("enable_thinking"),
                        reasoning_effort=kwargs.get("reasoning_effort"),
                        preserve_thinking=kwargs.get("preserve_thinking", True),
                    )
                except TemplateRequestError:
                    raise
                except Exception:
                    pass
            return orig_tpl_render(self, messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)

        _agx_tpl_render._agx_qwen4_fast_wrapped = True
        ChatTemplate.render = _agx_tpl_render

    orig_init = Service.__init__

    def _agx_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _ensure_cache_attrs(self)
        self._prep_hint_tls = threading.local()
        self._last_prompt_arr_tls = threading.local()

    Service.__init__ = _agx_init
    Service._encode_prompt_msg_cache = encode_prompt_msg_cache

    orig_encode_prompt_internal = Service._encode_prompt

    def _messages_have_image(messages) -> bool:
        for m in messages:
            if isinstance(m, dict) and _has_image(m.get("content")):
                return True
        return False

    def _can_use_msg_cache(svc, messages, kwargs) -> bool:
        return (
            os.environ.get("STRATA_MSG_PREFIX_CACHE") in ("1", "2")
            and getattr(svc, "prompts", None) is not None
            and bool(messages)
            and not continuation_of(messages)
            and not _messages_have_image(messages)
            and (kwargs or {}).get("preserve_thinking") is not False
            and not (kwargs or {}).get("add_vision_id")
            and not getattr(svc, "inkling", False)
            and not getattr(svc, "nemochonk", False)
        )

    def _agx_encode_prompt_internal(self, messages, tools, kwargs, store: bool = True, *, as_array: bool = False):
        if hasattr(self, "_prep_hint_tls"):
            self._prep_hint_tls.hint = None
        if hasattr(self, "_last_prompt_arr_tls"):
            self._last_prompt_arr_tls.arr = None
        if _can_use_msg_cache(self, messages, kwargs):
            res = self._encode_prompt_msg_cache(
                messages,
                tools,
                kwargs,
                store,
                as_array=as_array,
                return_closed=True,
            )
            if res is not None:
                return res
        ids, closed = orig_encode_prompt_internal(self, messages, tools, kwargs, store)
        if as_array:
            arr = to_i32_array(ids)
            if arr is not None:
                if hasattr(self, "_last_prompt_arr_tls"):
                    self._last_prompt_arr_tls.arr = arr
                return arr, closed
        elif hasattr(self, "_last_prompt_arr_tls") and isinstance(ids, array.array) and ids.typecode == "i":
            self._last_prompt_arr_tls.arr = ids
        return ids, closed

    Service._encode_prompt = _agx_encode_prompt_internal

    def _agx_encode_prompt(self, messages, tools, kwargs, store: bool = True, *, as_array: bool = False):
        ids, _closed = self._encode_prompt(messages, tools, kwargs, store, as_array=as_array)
        if as_array:
            arr = to_i32_array(ids)
            if arr is not None:
                return arr
        elif isinstance(ids, array.array):
            return ids.tolist()
        return ids

    Service.encode_prompt = _agx_encode_prompt

    orig_prepare = Service._prepare

    def _agx_prepare_stamp_arr(self, messages, tools, kwargs, max_new, force, req, cancel, retained):
        if hasattr(self, "_last_prompt_arr_tls"):
            self._last_prompt_arr_tls.arr = None
        try:
            ids, thinking, out_max = orig_prepare(self, messages, tools, kwargs, max_new, force, req, cancel, retained)
            if cancel is not None and zero_copy_ids_enabled():
                arr = getattr(getattr(self, "_last_prompt_arr_tls", None), "arr", None)
                if arr is not None and isinstance(arr, array.array) and arr.typecode == "i" and len(arr) == len(ids):
                    try:
                        setattr(cancel, "_strata_prompt_arr", arr)
                    except Exception:
                        pass
            return ids, thinking, out_max
        finally:
            if hasattr(self, "_last_prompt_arr_tls"):
                self._last_prompt_arr_tls.arr = None

    Service._prepare = _agx_prepare_stamp_arr
