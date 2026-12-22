"""AGX R7-6 offloaded tokenizer proxy & single-pass Jinja2 message prefix cache."""
from __future__ import annotations

import array
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from serve.agx.ipc_zerocopy import _concat_i32_prefix, _encode_marked_i32, _to_i32_array, _zero_copy_ids_enabled
from serve.agx.sse_fast import _json_dumps_bytes
from serve.frontend import _text_of, literal_tags, mark_think_literals
from serve.server_parts.base import IM_END


_TOK_WORKER_INST = None
_PREFORK_TOK = None


def _tok_worker_noop() -> bool:
    return _TOK_WORKER_INST is not None


def _tok_worker_init(tpath_str: str):
    global _TOK_WORKER_INST
    try:
        os.sched_setaffinity(0, set(range(8, 16)) | set(range(24, 32)))
    except (OSError, AttributeError):
        pass
    if _PREFORK_TOK is not None:
        _TOK_WORKER_INST = _PREFORK_TOK
        return
    import strata_tokenizer as ST
    tp = Path(tpath_str)
    vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (tp / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tp / "token_type.json").read_text())
    tcfg = {}
    try:
        tcfg = json.loads((tp / "tokenizer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    _TOK_WORKER_INST = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)

def _tok_offload_workers_from_env(default: int = 8) -> int:
    raw = os.environ.get("STRATA_TOK_OFFLOAD_WORKERS") or os.environ.get("STRATA_TOKENIZER_WORKERS")
    if raw is None or not str(raw).strip():
        return max(0, min(64, int(default)))
    try:
        return max(0, min(64, int(str(raw).strip())))
    except ValueError:
        return max(0, min(64, int(default)))

def _tok_worker_encode(text, args, kwargs):
    ids = _TOK_WORKER_INST.encode(text, *args, **kwargs)
    if isinstance(ids, list):
        if not ids:
            return array.array("i")
        lo, hi = min(ids), max(ids)
        if 0 <= lo and hi <= 0x7FFFFFFF:
            return array.array("i", ids)
        if 0 <= lo and hi <= 0xFFFFFFFF:
            return array.array("I", ids)
    return ids

def _tok_worker_encode_marked(text, args, kwargs):
    ids, marks = _TOK_WORKER_INST.encode_marked(text, *args, **kwargs)
    if isinstance(ids, list):
        if not ids:
            return array.array("i"), marks
        lo, hi = min(ids), max(ids)
        if 0 <= lo and hi <= 0x7FFFFFFF:
            return array.array("i", ids), marks
        if 0 <= lo and hi <= 0xFFFFFFFF:
            return array.array("I", ids), marks
    return ids, marks

class _OffloadTokenizerProxy:
    def __init__(self, tok, pool):
        self._tok = tok
        self._pool = pool
        self._inflight_lock = threading.Lock()
        self._inflight = 0
        try:
            self._min_chars = max(0, int(os.environ.get("STRATA_TOK_OFFLOAD_MIN_CHARS", "4096")))
        except ValueError:
            self._min_chars = 4096

    @property
    def inflight_count(self) -> int:
        with self._inflight_lock:
            return self._inflight

    def encode_array(self, text, *args, **kwargs):
        """Return an array('i') without a .tolist() roundtrip when offloaded."""
        if self._pool is not None and isinstance(text, str) and len(text) >= self._min_chars:
            with self._inflight_lock:
                self._inflight += 1
            try:
                res = self._pool.submit(_tok_worker_encode, text, args, kwargs).result()
                if isinstance(res, array.array) and res.typecode == "i":
                    return res
                return _to_i32_array(res) or res
            except Exception:
                pass
            finally:
                with self._inflight_lock:
                    self._inflight = max(0, self._inflight - 1)
        ids = self._tok.encode(text, *args, **kwargs)
        arr = _to_i32_array(ids)
        return arr if arr is not None else ids

    def encode(self, text, *args, **kwargs):
        if self._pool is not None and isinstance(text, str) and len(text) >= self._min_chars:
            with self._inflight_lock:
                self._inflight += 1
            try:
                res = self._pool.submit(_tok_worker_encode, text, args, kwargs).result()
                return res.tolist() if isinstance(res, array.array) else res
            except Exception:
                pass
            finally:
                with self._inflight_lock:
                    self._inflight = max(0, self._inflight - 1)
        return self._tok.encode(text, *args, **kwargs)

    def encode_marked_array(self, text, *args, **kwargs):
        """Return (array('i'), marks) without a .tolist() roundtrip when offloaded."""
        if self._pool is not None and isinstance(text, str) and len(text) >= self._min_chars:
            with self._inflight_lock:
                self._inflight += 1
            try:
                ids, marks = self._pool.submit(_tok_worker_encode_marked, text, args, kwargs).result()
                if isinstance(ids, array.array) and ids.typecode == "i":
                    return ids, marks
                arr = _to_i32_array(ids)
                return (arr if arr is not None else ids), marks
            except Exception:
                pass
            finally:
                with self._inflight_lock:
                    self._inflight = max(0, self._inflight - 1)
        ids, marks = self._tok.encode_marked(text, *args, **kwargs)
        arr = _to_i32_array(ids)
        return (arr if arr is not None else ids), marks

    def encode_marked(self, text, *args, **kwargs):
        if self._pool is not None and isinstance(text, str) and len(text) >= self._min_chars:
            with self._inflight_lock:
                self._inflight += 1
            try:
                ids, marks = self._pool.submit(_tok_worker_encode_marked, text, args, kwargs).result()
                return (ids.tolist() if isinstance(ids, array.array) else ids), marks
            except Exception:
                pass
            finally:
                with self._inflight_lock:
                    self._inflight = max(0, self._inflight - 1)
        return self._tok.encode_marked(text, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._tok, name)


def _encode_prompt_msg_cache(self, messages, tools, kwargs, store: bool, *, as_array: bool = False):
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
    num_sys = 0
    while num_sys < len(filtered) and isinstance(filtered[num_sys], dict) and filtered[num_sys].get("role") in ("system", "developer"):
        num_sys += 1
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
        use_effort_end = bool(self.effort_end)
    norm_kw.pop("add_generation_prompt", None)
    base_kw = {k: v for k, v in norm_kw.items() if k not in ("reasoning_effort", "enable_thinking")} if use_effort_end else norm_kw
    effort_key = None if use_effort_end else (norm_kw.get("enable_thinking"), norm_kw.get("reasoning_effort"))
    extra_kw = tuple(sorted((k, repr(v)) for k, v in base_kw.items()))
    fast_v2 = os.environ.get("STRATA_MSG_PREFIX_CACHE") == "2"

    def _strip_cache_control(obj):
        if isinstance(obj, dict):
            if "cache_control" in obj:
                return {k: _strip_cache_control(v) for k, v in obj.items() if k != "cache_control"}
            needs = False
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    sv = _strip_cache_control(v)
                    if sv is not v:
                        needs = True
                        break
            if not needs:
                return obj
            return {k: _strip_cache_control(v) for k, v in obj.items()}
        if isinstance(obj, list):
            out_list = None
            for idx_l, elem in enumerate(obj):
                se = _strip_cache_control(elem)
                if se is not elem:
                    if out_list is None:
                        out_list = list(obj)
                    out_list[idx_l] = se
            return out_list if out_list is not None else obj
        return obj

    def _fast_dumps_bytes(obj) -> bytes:
        obj = _strip_cache_control(obj)
        if fast_v2 and _orjson is not None:
            try:
                return _orjson.dumps(obj, option=_orjson.OPT_SORT_KEYS)
            except TypeError:
                pass
        return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    h = hashlib.blake2b(digest_size=16)
    _tpl_src_h = getattr(self.template, "source", None)
    _tpl_tag = hash(_tpl_src_h) if isinstance(_tpl_src_h, str) else 0
    h.update(f"{id(self.template)}:{_tpl_tag}:{int(use_effort_end)}:{int(keep_empty)}:{effort_key!r}:{extra_kw!r}:".encode("utf-8"))
    tools_bytes = _fast_dumps_bytes(tools or [])
    tools_fp = hashlib.blake2b(tools_bytes, digest_size=12).digest() if tools else b""
    h.update(tools_bytes)
    cum_hashes = [h.digest()]
    for m in filtered:
        h.update(b"\x00")
        h.update(_fast_dumps_bytes(m))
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
        gt_cache = getattr(self, "_gen_tail_cache", None)
        if gt_cache is None:
            gt_cache = {}
            self._gen_tail_cache = gt_cache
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
                delta_ids, delta_marks = _encode_marked_i32(self.tok, tail_in, parse_special=True, plain=tail_plain)
                if delta_marks:
                    d_c, d_n = delta_marks[-1]
                    new_hist_ids = _concat_i32_prefix(prefix_ids, cut_tok, delta_ids)
                    new_cut_tok = cut_tok + d_n
                    new_tail = tail_in[d_c:]
                    new_hint = None
                    new_cut_char = cut_char + d_c
                    if prefix_hint is not None and _fast_prompt_prep_enabled():
                        p_str, p_plain, p_marks = prefix_hint
                        new_h_str = p_str[:cut_char] + tail_in
                        p_len = len(p_str)
                        new_h_plain = tuple(p_plain) + tuple((s_i + p_len, e_i + p_len) for s_i, e_i in hist_plain)
                        new_h_marks = tuple(
                            m for m in p_marks if m[1] < cut_tok
                        ) + tuple((cut_char + dm_c, cut_tok + dm_n) for dm_c, dm_n in delta_marks)
                        new_hint = (new_h_str, new_h_plain, new_h_marks)
                    if can_store_end:
                        cache_entry = (new_hist_ids, new_cut_char, new_cut_tok, new_tail, new_hint) if new_hint is not None else (new_hist_ids, d_c, new_cut_tok, new_tail)
                        with self._msg_prefix_lock:
                            self._msg_prefix_cache[cum_hashes[len(filtered)]] = cache_entry
                            self._msg_prefix_cache.move_to_end(cum_hashes[len(filtered)])
                            while len(self._msg_prefix_cache) > 64:
                                self._msg_prefix_cache.popitem(last=False)
                    gen_ids, _ = _encode_marked_i32(self.tok, new_tail + gen_tail, parse_special=True)
                    out_ids = _concat_i32_prefix(new_hist_ids, new_cut_tok, gen_ids)
                    if new_hint is not None and hasattr(self, "_prep_hint_tls"):
                        self._prep_hint_tls.hint = (new_hint[0], new_hint[1], new_hint[2], len(out_ids))
                    if as_array:
                        return out_ids
                    return out_ids.tolist() if isinstance(out_ids, array.array) else out_ids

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
    hist_ids, hist_marks = _encode_marked_i32(self.tok, hist_str, parse_special=True, plain=hist_plain)
    if not hist_marks:
        return None
    c_c, c_n = hist_marks[-1]
    tail_str = hist_str[c_c:]
    h_marks_tup = tuple(hist_marks)
    miss_entry = (hist_ids, c_c, c_n, tail_str, (hist_str, hist_plain, h_marks_tup)) if _fast_prompt_prep_enabled() else (hist_ids, c_c, c_n, tail_str)
    with self._msg_prefix_lock:
        self._msg_prefix_cache[cum_hashes[len(filtered)]] = miss_entry
        self._msg_prefix_cache.move_to_end(cum_hashes[len(filtered)])
        while len(self._msg_prefix_cache) > 64:
            self._msg_prefix_cache.popitem(last=False)
    gen_tail = full_str[len(hist_str):]
    gen_ids, _ = _encode_marked_i32(self.tok, tail_str + gen_tail, parse_special=True)
    out_ids = _concat_i32_prefix(hist_ids, c_n, gen_ids)
    if _fast_prompt_prep_enabled() and hasattr(self, "_prep_hint_tls"):
        self._prep_hint_tls.hint = (hist_str, hist_plain, h_marks_tup, len(out_ids))
    if as_array:
        return out_ids
    return out_ids.tolist() if isinstance(out_ids, array.array) else out_ids

def encode_prompt(self, messages, tools, kwargs, store: bool = True, *, as_array: bool = False):
    """The request's prompt: the template rendered and tokenized.  #537: a <think> / </think> written inside a
    message's text is encoded as the text it is, not as the model's reasoning markers (the template's own are).
    A control token's text (<|im_start|>, <|im_end|>, <|endoftext|>, ...) inside a message is text as well: only
    the control tokens the template writes are control tokens.  `store=False` (a token count) reuses the kept
    prompts without adding or replacing one."""
    if hasattr(self, "_prep_hint_tls"):
        self._prep_hint_tls.hint = None
    if (os.environ.get("STRATA_MSG_PREFIX_CACHE") in ("1", "2") and self.prompts is not None
            and messages and kwargs.get("preserve_thinking") is not False
            and not kwargs.get("add_vision_id")
            and not getattr(self, "inkling", False)):
        cached_ids = self._encode_prompt_msg_cache(messages, tools, kwargs, store, as_array=as_array)
        if cached_ids is not None:
            return cached_ids
    marked, marked_tools, changed = mark_think_literals(messages, tools, self.literals)
    prompt = self.render_prompt(marked, marked_tools, kwargs)
    plain = ()
    if changed:
        prompt, plain = unmark_think_literals(prompt, self.literals)
    if self.prompts is not None:            # #567: only what follows the last special shared with a recent prompt
        ids = self.prompts.encode(prompt, plain, store)
        if _fast_prompt_prep_enabled() and hasattr(self, "_prep_hint_tls"):
            plain_sorted = tuple(sorted(plain))
            entries = getattr(self.prompts, "entries", None) or ()
            for ent in reversed(entries):
                if ent[0] == prompt and ent[1] == plain_sorted and len(ent[2]) == len(ids):
                    self._prep_hint_tls.hint = (prompt, plain_sorted, tuple(zip(ent[3], ent[4])), len(ids))
                    break
        if as_array:
            arr = _to_i32_array(ids)
            if arr is not None:
                return arr
        return ids
    if as_array and hasattr(self.tok, "encode_array"):
        return self.tok.encode_array(prompt, parse_special=True, plain=plain) if plain else \
            self.tok.encode_array(prompt, parse_special=True)
    ids = self.tok.encode(prompt, parse_special=True, plain=plain) if plain else \
        self.tok.encode(prompt, parse_special=True)
    if as_array:
        arr = _to_i32_array(ids)
        if arr is not None:
            return arr
    return ids

# Exported Service method bindings
SERVICE_METHODS = {
    "_encode_prompt_msg_cache": _encode_prompt_msg_cache,
    "encode_prompt": encode_prompt,
}
GLOBALS_EXPORT = {
    "_TOK_WORKER_INST": _TOK_WORKER_INST,
    "_PREFORK_TOK": _PREFORK_TOK,
    "_tok_worker_noop": _tok_worker_noop,
    "_tok_worker_init": _tok_worker_init,
    "_tok_offload_workers_from_env": _tok_offload_workers_from_env,
    "_tok_worker_encode": _tok_worker_encode,
    "_tok_worker_encode_marked": _tok_worker_encode_marked,
    "_OffloadTokenizerProxy": _OffloadTokenizerProxy,
}
