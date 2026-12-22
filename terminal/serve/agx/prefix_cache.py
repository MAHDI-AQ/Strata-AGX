"""AGX Tier-2 shadow cache, O(delta) slot_held_crc, Merkle prefix router & /v1/cache/warm."""
from __future__ import annotations

import array
import collections
import dataclasses
from dataclasses import dataclass
import hashlib
import os
import threading
import time
from typing import Any


@dataclass
class Tier2ShadowEntry:
    cached_len: int
    prefix64_blake2b: bytes
    anchors: tuple[int, int, int, int]
    parked_mono_s: float
    est_mib: float
    engine_epoch: int


def _ensure_slot_held_crc(self, slot: int) -> list[tuple[int, int] | None]:
    crc_list = getattr(self, "slot_held_crc", None)
    if crc_list is None:
        crc_list = [None] * max(len(getattr(self, "slot_held", ())), slot + 1)
        self.slot_held_crc = crc_list
    elif slot >= len(crc_list):
        crc_list.extend([None] * (slot + 1 - len(crc_list)))
    return crc_list

def _ensure_slot_held_meta(self, slot: int) -> list[tuple[int, int, int, int] | None]:
    meta_list = getattr(self, "slot_held_meta", None)
    if meta_list is None:
        meta_list = [None] * max(len(getattr(self, "slot_held", ())), slot + 1)
        self.slot_held_meta = meta_list
    elif slot >= len(meta_list):
        meta_list.extend([None] * (slot + 1 - len(meta_list)))
    return meta_list

@staticmethod
def _scan_last_turn_idx(tokens: list[int], turn_id: int, start_floor: int = 0, fallback: int = 0, end_ceil: int | None = None) -> int:
    hi = len(tokens) - 1 if end_ceil is None else min(len(tokens) - 1, int(end_ceil))
    if hi < start_floor:
        return fallback
    for idx in range(hi, start_floor - 1, -1):
        if tokens[idx] == turn_id:
            return idx
    return fallback

def _ensure_slot_prompt(self, slot: int) -> list[list[int]]:
    sp = getattr(self, "slot_prompt", None)
    n = max(int(getattr(self, "batch", 0) or 0), int(slot) + 1, 1)
    if sp is None:
        sp = [[] for _ in range(n)]
        self.slot_prompt = sp
    elif len(sp) <= slot:
        sp.extend([] for _ in range(slot + 1 - len(sp)))
    return sp

def _ensure_slot_held_arr(self, slot: int) -> list[tuple[object, array.array] | None]:
    arr_list = getattr(self, "slot_held_arr", None)
    if arr_list is None:
        arr_list = [None] * max(len(getattr(self, "slot_held", ())), slot + 1)
        self.slot_held_arr = arr_list
    elif slot >= len(arr_list):
        arr_list.extend([None] * (slot + 1 - len(arr_list)))
    return arr_list

def _get_slot_held_mv(self, slot: int, held_snap: list[int]) -> memoryview | None:
    if not held_snap:
        return None
    arr_list = self._ensure_slot_held_arr(slot)
    cached = arr_list[slot]
    if isinstance(cached, tuple) and len(cached) == 2:
        cached_ref, cached_arr = cached
        if cached_ref is held_snap and len(cached_arr) == len(held_snap):
            return memoryview(cached_arr)
    arr = _to_i32_array(held_snap)
    arr_list[slot] = (held_snap, arr) if arr is not None else None
    return memoryview(arr) if arr is not None else None

def _set_slot_held(self, slot: int, tokens: list[int],
                   prev_len: int = 0, prev_crc: int | None = None) -> None:
    self.slot_held[slot] = tokens
    if _fast_binary_prefix_on() or getattr(self, "slot_held_arr", None) is not None:
        arr_list = self._ensure_slot_held_arr(slot)
        arr = _to_i32_array(tokens) if tokens else None
        arr_list[slot] = (tokens, arr) if arr is not None else None
    try:
        crc_list = self._ensure_slot_held_crc(slot)
        fast_meta_on = _slot_held_fast_meta_on()
        meta_list = self._ensure_slot_held_meta(slot) if (fast_meta_on or getattr(self, "slot_held_meta", None) is not None) else None
        if not tokens or array.array("i").itemsize != 4:
            crc_list[slot] = None
            if meta_list is not None:
                meta_list[slot] = None
            return
        prev_meta = meta_list[slot] if (fast_meta_on and meta_list is not None) else None
        if prev_crc is not None and 0 < prev_len <= len(tokens):
            delta = tokens[prev_len:]
            crc = (zlib.crc32(array.array("i", delta).tobytes(), prev_crc) & 0xFFFFFFFF) if delta else prev_crc
            crc_list[slot] = (len(tokens), crc)
            if fast_meta_on and meta_list is not None:
                tlen = len(tokens)
                turn_id = getattr(self, "TURN_ID", -1)
                if prev_meta is not None and prev_meta[0] == prev_len:
                    p64 = prev_meta[1] if prev_len >= 64 else _tokens_prefix64_hash64(tokens)
                    last_t = self._scan_last_turn_idx(tokens, turn_id, start_floor=prev_len, fallback=prev_meta[3]) if turn_id >= 0 else 0
                else:
                    p64 = _tokens_prefix64_hash64(tokens)
                    last_t = self._scan_last_turn_idx(tokens, turn_id) if turn_id >= 0 else 0
                meta_list[slot] = (tlen, p64, crc, last_t)
            elif meta_list is not None:
                meta_list[slot] = None
            return
        crc = zlib.crc32(array.array("i", tokens).tobytes()) & 0xFFFFFFFF
        crc_list[slot] = (len(tokens), crc)
        if fast_meta_on and meta_list is not None:
            turn_id = getattr(self, "TURN_ID", -1)
            meta_list[slot] = (
                len(tokens),
                _tokens_prefix64_hash64(tokens),
                crc,
                self._scan_last_turn_idx(tokens, turn_id) if turn_id >= 0 else 0,
            )
        elif meta_list is not None:
            meta_list[slot] = None
    finally:
        if _sched_fair_max_cold_on():
            self._bump_sched_cache_epoch(wake=True)

def _get_slot_held_meta(self, slot: int, held_snap: list[int]) -> tuple[int, int, int, int]:
    meta_list = self._ensure_slot_held_meta(slot)
    cached = meta_list[slot]
    hlen = len(held_snap)
    if (
        cached is not None
        and cached[0] == hlen
        and (hlen == 0 or _tokens_prefix64_hash64(held_snap) == cached[1])
    ):
        return cached
    crc = self._get_slot_held_crc(slot, held_snap)
    turn_id = getattr(self, "TURN_ID", -1)
    meta = (
        hlen,
        _tokens_prefix64_hash64(held_snap),
        crc,
        self._scan_last_turn_idx(held_snap, turn_id) if turn_id >= 0 else 0,
    )
    meta_list[slot] = meta
    return meta

def _get_slot_held_crc(self, slot: int, held_snap: list[int]) -> int:
    crc_list = self._ensure_slot_held_crc(slot)
    cached = crc_list[slot]
    if cached is not None and cached[0] == len(held_snap):
        return cached[1]
    h = zlib.crc32(array.array("i", held_snap).tobytes()) & 0xFFFFFFFF
    crc_list[slot] = (len(held_snap), h)
    return h


def _tier2_shadow_state(self):
    shadow = self.__dict__.get("_tier2_ram_shadow")
    if shadow is None:
        shadow = OrderedDict()
        self.__dict__["_tier2_ram_shadow"] = shadow
    lock = self.__dict__.get("_tier2_shadow_lock")
    if lock is None:
        lock = threading.RLock()
        self.__dict__["_tier2_shadow_lock"] = lock
    return shadow, lock

def _tier2_shadow_key(self, session_id_or_key: str | None) -> str:
    if not session_id_or_key:
        return ""
    fn = globals().get("_normalize_nvme_key")
    norm = fn(session_id_or_key) if callable(fn) else ""
    return norm or str(session_id_or_key).strip()

def _tier2_shadow_limits(self) -> tuple[int, float]:
    info = getattr(self, "info", None) or {}
    try:
        slots = max(1, int(info.get("conversation_cache_slots") or 24))
    except (TypeError, ValueError):
        slots = 24
    try:
        mib = max(64.0, float(info.get("conversation_cache_mib") or 40960.0))
    except (TypeError, ValueError):
        mib = 40960.0
    return slots, mib

def _tier2_shadow_park(
    self,
    session_id_or_key: str | None,
    tokens: list[int],
    *,
    est_mib: float | None = None,
) -> None:
    if not _tier2_delta_admit_on() or not tokens:
        return
    key = self._tier2_shadow_key(session_id_or_key)
    if not key:
        return
    shadow, lock = self._tier2_shadow_state()
    max_slots, max_mib = self._tier2_shadow_limits()
    entry_mib = float(est_mib) if est_mib is not None else max(1.0, len(tokens) * 0.08)
    k = len(tokens)
    anchors = (
        (int(tokens[k - 1]), int(tokens[k - 2]), int(tokens[k >> 1]), int(tokens[(k * 3) >> 2]))
        if k >= 64
        else (0, 0, 0, 0)
    )
    entry = Tier2ShadowEntry(
        cached_len=k,
        prefix64_blake2b=_tier2_prefix64_blake2b(tokens),
        anchors=anchors,
        parked_mono_s=time.monotonic(),
        est_mib=entry_mib,
        engine_epoch=int(getattr(self, "gen", 0) or 0),
    )
    with lock:
        if key in shadow:
            shadow.pop(key, None)
        shadow[key] = entry
        shadow.move_to_end(key)
        total_mib = sum(e.est_mib for e in shadow.values())
        evicted = 0
        while shadow and (len(shadow) > max_slots or total_mib > max_mib):
            _, popped = shadow.popitem(last=False)
            total_mib -= popped.est_mib
            evicted += 1
        if evicted:
            self.__dict__["_tier2_explicit_evictions"] = self.__dict__.get("_tier2_explicit_evictions", 0) + evicted
    if _sched_fair_max_cold_on():
        self._bump_sched_cache_epoch(wake=True)

def _tier2_on_slot_overwrite(
    self,
    slot: int,
    held_snap: list[int],
    new_session_id_or_key: str | None,
    *,
    defer_park: bool = False,
) -> tuple[str, list[int]] | None:
    """Update slot owner and park (or return deferred) displaced prefix into Tier-2 shadow (strictly when flag=1)."""
    if not _tier2_delta_admit_on():
        return None
    skey_now = self._tier2_shadow_key(new_session_id_or_key)
    slot_skeys = self.__dict__.setdefault("_slot_last_session_key", {})
    prev_skey = slot_skeys.get(slot)
    to_park: tuple[str, list[int]] | None = None
    if held_snap and prev_skey and prev_skey != skey_now:
        if defer_park:
            to_park = (prev_skey, held_snap)
        else:
            self._tier2_shadow_park(prev_skey, held_snap)
    if skey_now:
        slot_skeys[slot] = skey_now
    else:
        slot_skeys.pop(slot, None)
    return to_park

def _tier2_shadow_delete(self, session_id_or_key: str | None) -> bool:
    if not _tier2_delta_admit_on():
        return False
    key = self._tier2_shadow_key(session_id_or_key)
    if not key:
        return False
    shadow, lock = self._tier2_shadow_state()
    with lock:
        removed = shadow.pop(key, None) is not None
    if removed and _sched_fair_max_cold_on():
        self._bump_sched_cache_epoch(wake=True)
    return removed

def _tier2_shadow_reconcile_evictions(self, evictions_total: int) -> int:
    if not _tier2_delta_admit_on():
        return 0
    shadow, lock = self._tier2_shadow_state()
    with lock:
        last_seen = int(self.__dict__.get("_tier2_last_evictions_total", 0))
        reset_cleared = False
        popped = 0
        if evictions_total < last_seen:
            # Engine restarted: reset counter and clear stale entries.
            self.__dict__["_tier2_last_evictions_total"] = evictions_total
            self.__dict__["_tier2_explicit_evictions"] = 0
            shadow.clear()
            reset_cleared = True
        else:
            delta = evictions_total - last_seen
            self.__dict__["_tier2_last_evictions_total"] = evictions_total
            explicit = int(self.__dict__.get("_tier2_explicit_evictions", 0))
            accounted = min(delta, explicit)
            self.__dict__["_tier2_explicit_evictions"] = max(0, explicit - accounted)
            unaccounted = delta - accounted
            while unaccounted > 0 and shadow:
                shadow.popitem(last=False)
                unaccounted -= 1
                popped += 1
    if (popped > 0 or reset_cleared) and _sched_fair_max_cold_on():
        self._bump_sched_cache_epoch(wake=True)
    return popped

def _tier2_shadow_lookup_lcp(self, session_id_or_key: str | None, prompt: list[int]) -> int:
    if not _tier2_delta_admit_on() or not prompt:
        return 0
    key = self._tier2_shadow_key(session_id_or_key)
    if not key:
        return 0
    shadow, lock = self._tier2_shadow_state()
    cur_epoch = int(getattr(self, "gen", 0) or 0)
    ttl_s = _tier2_delta_ttl_s()
    now_mono = time.monotonic()
    with lock:
        entry = shadow.get(key)
        if entry is None:
            return 0
        if entry.engine_epoch != cur_epoch or (now_mono - entry.parked_mono_s) > ttl_s:
            shadow.pop(key, None)
            return 0
    plen = len(prompt)
    if entry.cached_len < 64 and plen < 64:
        return 0
    if entry.cached_len >= 64:
        if plen < 64 or _tier2_prefix64_blake2b(prompt[:64]) != entry.prefix64_blake2b:
            return 0
    k = entry.cached_len
    if k < 64 or k >= plen:
        return 0
    a0, a1, a2, a3 = entry.anchors
    if (
        int(prompt[k - 1]) == a0
        and int(prompt[k - 2]) == a1
        and int(prompt[k >> 1]) == a2
        and int(prompt[(k * 3) >> 2]) == a3
    ):
        return k
    return 0

def _estimate_uncached_len(self, prompt: list[int], session_id: str | None = None) -> int:
    """Estimate uncached delta length against held slot prefixes so cached long-context turns
    do not lose short-first admission or yield to uncached requests."""
    if os.environ.get("STRATA_DELTA_ADMIT", "1") == "0":
        return len(prompt)
    plen = len(prompt)
    if plen <= 1:
        return plen
    fast_meta_on = _slot_held_fast_meta_on()
    prompt_p64 = _tokens_prefix64_hash64(prompt) if fast_meta_on else 0

    def _fast_prefix_eq(h: list[int], k: int, h_p64: int) -> bool:
        if k <= 0 or k >= plen:
            return False
        if k < 64:
            return _prefix_eq_zero_copy(prompt, h, k)
        if prompt_p64 != h_p64:
            return False
        return (
            prompt[k - 1] == h[k - 1]
            and prompt[k - 2] == h[k - 2]
            and prompt[k >> 1] == h[k >> 1]
            and prompt[(k * 3) >> 2] == h[(k * 3) >> 2]
        )

    def held_prefix(b: int) -> int:
        h = self.slot_held[b]
        if not h:
            return 0
        if fast_meta_on:
            len_h, h_p64, _crc, last_turn_idx = self._get_slot_held_meta(b, h)
            if _fast_prefix_eq(h, len_h, h_p64):
                return len_h
            if _fast_prefix_eq(h, last_turn_idx, h_p64):
                return last_turn_idx
            if _badmit_think_rewind_on() and getattr(self, "TURN_ID", -1) >= 0:
                mv_h = self._get_slot_held_mv(b, h) if _fast_binary_prefix_on() else None
                lcp = _lcp_len_zero_copy(prompt, h, mv_b=mv_h) if _fast_binary_prefix_on() else self._slot_agree(b, prompt, {})
                branch_min = max(1, int(getattr(self, "BRANCH_BOUNDARY_MIN", 256) or 0))
                if branch_min <= lcp < plen:
                    ek = self._scan_last_turn_idx(h, self.TURN_ID, start_floor=branch_min, fallback=0, end_ceil=min(lcp, len(h) - 1))
                    if branch_min <= ek <= lcp and ek < plen:
                        return ek
            return 0
        if len(h) < plen and _prefix_eq_zero_copy(prompt, h, len(h)):
            return len(h)
        k = len(h) - 1 - h[::-1].index(self.TURN_ID) if self.TURN_ID in h else 0
        if 0 < k < plen and _prefix_eq_zero_copy(prompt, h, k):
            return k
        if _badmit_think_rewind_on() and getattr(self, "TURN_ID", -1) >= 0:
            mv_h = self._get_slot_held_mv(b, h) if _fast_binary_prefix_on() else None
            lcp = _lcp_len_zero_copy(prompt, h, mv_b=mv_h) if _fast_binary_prefix_on() else self._slot_agree(b, prompt, {})
            branch_min = max(1, int(getattr(self, "BRANCH_BOUNDARY_MIN", 256) or 0))
            if branch_min <= lcp < plen:
                ek = self._scan_last_turn_idx(h, self.TURN_ID, start_floor=branch_min, fallback=0, end_ceil=min(lcp, len(h) - 1))
                if branch_min <= ek <= lcp and ek < plen:
                    return ek
        return 0

    with self.slot_cv:
        candidates = list(range(self.batch))
        if session_id:
            s_lower = session_id.lower()
            literal_slots = {f"slot-{i}": i for i in range(8)}
            p_slot = literal_slots.get(s_lower)
            if p_slot is None:
                for idx in range(8):
                    n = idx + 1
                    if s_lower in (str(n), f"p{n}", f"proj-{n}", f"project-{n}", f"project{n}"):
                        p_slot = self.slot_order[idx] if (getattr(self, "mtp_piped", False) and idx < len(self.slot_order)) else idx
                        break
            if p_slot is not None and p_slot < self.batch:
                candidates = [p_slot]
            elif hasattr(self, "session_leases"):
                leased_b = self.session_leases.get_slot(session_id)
                if leased_b is not None and 0 <= leased_b < self.batch:
                    candidates = [leased_b]
        best_k = 0
        for b in candidates:
            k = held_prefix(b)
            if k > best_k:
                best_k = k
    if _tier2_delta_admit_on() and session_id:
        tier2_k = self._tier2_shadow_lookup_lcp(session_id, prompt)
        if tier2_k > best_k:
            best_k = tier2_k
    return max(1, plen - best_k)


def warmup_session(self, session_id: str, req: dict | None = None) -> dict:
    """Speculative session warmup / prefetch (Phase 4).
    Touches active VRAM session lease or initiates background hydration from NVMe.
    """
    req = req or {}
    ttl = float(req.get("ttl", 180.0))
    now = time.time()

    # 1. Check if session has active VRAM lease
    if hasattr(self, "session_leases") and self.session_leases:
        lease = self.session_leases.touch(session_id, ttl=ttl)
        if lease:
            return {
                "status": "ok",
                "session_id": session_id,
                "state": "vram_resident",
                "slot": lease["slot"],
                "held_tokens": lease.get("held_count", 0),
                "expires_in": max(0.0, lease["expires_at"] - now),
                "warmed": True
            }

    # 2. Check if session exists on Direct NVMe cache
    try:
        from serve import nvme_session_streamer
        meta = nvme_session_streamer.get_session_metadata(session_id)
        if meta is not None:
            nvme_session_streamer.prefetch_async(session_id)
            return {
                "status": "ok",
                "session_id": session_id,
                "state": "nvme_cached",
                "slot": None,
                "held_tokens": meta.get("tokens", 0) if meta else 0,
                "file_size": meta.get("actual_file_size", 0) if meta else 0,
                "warmed": True
            }
    except Exception as e:
        logger.warning(f"Error checking NVMe session streamer for warmup: {e}")

    # 3. Session not found in VRAM or NVMe
    return {
        "status": "ok",
        "session_id": session_id,
        "state": "not_cached",
        "slot": None,
        "held_tokens": 0,
        "warmed": False
    }


def shared_system_start(messages) -> int:
    """How many leading messages are the system prompt (its tools are rendered with them).  An
    agent and its sub-agents that work behind the same system prompt and tools share exactly this start, so the
    engine keeps a checkpoint of its state there (pin=N): the next agent behind the same start goes back to it
    instead of reading it again.  0: none (STRATA_AUTO_PIN=0, no system message, or nothing after it)."""
    if os.environ.get("STRATA_AUTO_PIN", os.environ.get("STRATA_DS4_AUTO_PIN", "1")) == "0":
        return 0
    n = 0
    for m in messages:
        if isinstance(m, dict) and m.get("role") in ("system", "developer"):
            n += 1
        else:
            break
    return n if 0 < n < len(messages) else 0

@staticmethod
def deepseek_shared_start(messages) -> int:
    return Service.shared_system_start(messages)



def resolve_prefix(self, spec, messages, tools, kwargs, ids, has_images=False) -> dict:
    """R1: `"strata_prefix"` marks the start of the prompt as a shared read-only prefix: a long document that many
    short questions follow.  Three ways to say where it ends: `{"messages": K}` (the first K messages), `{"message":
    I, "chars": N}` (the first N characters of message I's text: a document and its question in one message) or
    `{"tokens": N}`.  The engine reads the prompt in two parts there, keeps the checkpoint at the boundary pinned
    (never evicted) and does not park the branch it leaves, so N questions cost one prefix.  Returns
    {"tokens": N} (what the engine's `pin=N` takes: always a prefix of the prompt's ids, the tokenizer's merge across
    the boundary included), or {} when the prefix cannot be marked (said in the log: the request is never refused for
    it).  A malformed field is a 400."""
    keys = ("messages", "message", "chars", "tokens")
    if (not isinstance(spec, dict) or not spec or any(k not in keys for k in spec) or
            set(spec) not in ({"messages"}, {"tokens"}, {"message", "chars"})):
        raise ValueError('strata_prefix: {"messages": K} (the first K messages), {"message": I, "chars": N} (the first '
                         'N characters of message I) or {"tokens": N}')
    for k, v in spec.items():
        if not isinstance(v, int) or isinstance(v, bool) or v < (0 if k == "message" else 1):
            raise ValueError(f"strata_prefix.{k}: a whole number ({'0' if k == 'message' else '1'} or more)")
    if has_images:
        print("[strata] strata_prefix ignored: the request has images", flush=True)
        return {}
    what = ",".join(f"{k}={v}" for k, v in spec.items())

    def lcp(a, b):
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    def head_ids(msgs):
        """The ids the rendered `msgs` start with (a message's trailing marker cut at PREFIX_END when it is there)."""
        marked, marked_tools, changed = mark_think_literals(msgs, tools, self.literals)
        effort = kwargs.get("reasoning_effort")
        off = not thinking_enabled(kwargs)                # render_prompt's rule for #458's effort_end
        kw = ({k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
              if self.effort_end and (self.inkling or off or effort not in (None, "", "xhigh", "high")) else dict(kwargs))   # #7241: Inkling's history is always at the constant level
        kw["add_generation_prompt"] = False
        if self.inkling:
            marked = inkling_dialect.prepare_messages(marked)
            kw = inkling_dialect.template_kwargs(kw)
        elif self.family == "qwen4":                      # (the template itself raises on medium / max and on a conflicting pair: render_prompt's rule)
            kw = qwen4_dialect.template_kwargs(kw)
        text = self.template.render(marked, tools=marked_tools, **kw)
        cut = text.find(self.PREFIX_END)
        if cut >= 0:
            text = text[:cut]
        if changed:
            text, plain = unmark_think_literals(text, self.literals)
            if self.prompts is not None:
                return self.prompts.encode(text, plain=plain, store=False)
            return self.tok.encode(text, parse_special=True, plain=plain)
        if self.prompts is not None:
            return self.prompts.encode(text, store=False)
        return self.tok.encode(text, parse_special=True)

    def safe_head_ids(msgs):
        """head_ids, but a prefix the chat template will not render alone is no reason to refuse the request (#8183, #8370, #8420): Qwen's templates raise "No user query found in messages." for a
        head that holds only the system message, and the app marks exactly that head on the first turn of an agent chat.  The request goes on without a pinned prefix, said in the log."""
        try:
            return head_ids(msgs)
        except ValueError as e:                           # TemplateRequestError is one; so is any refusal of the template's raise_exception
            print(f"[strata] strata_prefix {what} ignored: the chat template does not render that part of the conversation alone ({e})", flush=True)
            return None

    if "tokens" in spec:
        n = spec["tokens"]
    elif "messages" in spec:
        k = spec["messages"]
        if k >= len(messages):
            print(f"[strata] strata_prefix.messages={k} ignored: the request has {len(messages)} message(s) and the "
                  "prefix must leave at least the last one", flush=True)
            return {}
        head = safe_head_ids(messages[:k])
        if head is None:
            return {}
        n = lcp(head, ids)
    else:
        i, chars = spec["message"], spec["chars"]
        text = messages[i].get("content") if 0 <= i < len(messages) else None
        if not isinstance(text, str) or chars > len(text):
            print(f"[strata] strata_prefix ignored: message {i} has no text of {chars} characters", flush=True)
            return {}
        cut = messages[:i] + [{**messages[i], "content": text[:chars] + self.PREFIX_END}]
        head = safe_head_ids(cut)
        if head is None:
            return {}
        n = lcp(head, ids)
    if n < 1 or n >= len(ids) - 1:
        print(f"[strata] strata_prefix {what} ignored: it leaves no usable prefix of the {len(ids)}-token prompt "
              f"(common start {n})", flush=True)
        return {}
    return {"tokens": n}


def build_cache_headers(cache_info: dict | None, *, reused: int = 0, prompt_tokens: int = 0) -> dict[str, str]:
    """Build X-Strata-Cache-* HTTP response headers from AGX cache telemetry."""
    if not isinstance(cache_info, dict):
        status = "hit" if (reused > 0 and (reused >= prompt_tokens * 0.5 or (prompt_tokens > 64 and prompt_tokens - reused <= 64))) else ("warm" if reused > 0 else "cold")
        return {
            "X-Strata-Cache-Status": status,
            "X-Strata-Cache-Cached-Tokens": str(max(0, int(reused or 0))),
            "X-Strata-Cache-Tier": "vram" if reused > 0 else "none",
        }
    sc = cache_info.get("strata_cache") if isinstance(cache_info.get("strata_cache"), dict) else cache_info
    headers = {
        "X-Strata-Cache-Status": str(sc.get("status") or "cold"),
        "X-Strata-Cache-Cached-Tokens": str(max(0, int(sc.get("cached_tokens", reused) or 0))),
        "X-Strata-Cache-Tier": str(sc.get("tier") or "none"),
    }
    if "cache_write_tokens" in sc:
        headers["X-Strata-Cache-Write-Tokens"] = str(max(0, int(sc["cache_write_tokens"] or 0)))
    if "ttl_seconds" in sc:
        headers["X-Strata-Cache-TTL"] = str(max(0, int(sc["ttl_seconds"] or 0)))
    if "key" in sc and sc["key"]:
        headers["X-Strata-Cache-Key"] = str(sc["key"])
    return headers


ENGINE_METHODS = {
    "_ensure_slot_held_crc": _ensure_slot_held_crc,
    "_ensure_slot_held_meta": _ensure_slot_held_meta,
    "_scan_last_turn_idx": _scan_last_turn_idx,
    "_ensure_slot_prompt": _ensure_slot_prompt,
    "_ensure_slot_held_arr": _ensure_slot_held_arr,
    "_get_slot_held_mv": _get_slot_held_mv,
    "_set_slot_held": _set_slot_held,
    "_get_slot_held_meta": _get_slot_held_meta,
    "_get_slot_held_crc": _get_slot_held_crc,
    "_tier2_shadow_state": _tier2_shadow_state,
    "_tier2_shadow_key": _tier2_shadow_key,
    "_tier2_shadow_limits": _tier2_shadow_limits,
    "_tier2_shadow_park": _tier2_shadow_park,
    "_tier2_on_slot_overwrite": _tier2_on_slot_overwrite,
    "_tier2_shadow_delete": _tier2_shadow_delete,
    "_tier2_shadow_reconcile_evictions": _tier2_shadow_reconcile_evictions,
    "_tier2_shadow_lookup_lcp": _tier2_shadow_lookup_lcp,
    "_estimate_uncached_len": _estimate_uncached_len,
}
SERVICE_METHODS = {
    "warmup_session": warmup_session,
    "shared_system_start": staticmethod(shared_system_start),
    "deepseek_shared_start": staticmethod(deepseek_shared_start),
    "resolve_prefix": resolve_prefix,
}
def extract_session_id(headers, req: dict | None = None, messages: list[dict] | None = None) -> str:
    """Extract session identifier from HTTP headers, request body, or prompt prefix fallback hash."""
    sid = ""
    if headers is not None:
        sid = (headers.get("X-Strata-Session-Id") or
               headers.get("X-Project-ID") or
               headers.get("X-Project-Id") or
               headers.get("X-Project") or
               headers.get("X-Workspace-Root") or
               headers.get("X-Workspace") or
               headers.get("X-Session-ID") or
               headers.get("X-Session-Id") or
               headers.get("X-Opencode-Session-Id") or
               headers.get("X-Session-Affinity") or
               headers.get("session-id") or "").strip()
    if not sid and isinstance(req, dict):
        meta = req.get("metadata")
        meta_sid = ""
        if isinstance(meta, dict):
            meta_sid = str(meta.get("session_id") or meta.get("user_id") or "").strip()
        sid = str(
            req.get("project_id") or req.get("project") or req.get("session_id")
            or req.get("prompt_cache_key") or meta_sid or req.get("user") or ""
        ).strip()
    if not sid and messages and (os.environ.get("STRATA_CONVERSATION_CACHE_DIR") or os.environ.get("STRATA_SESSION_HASH") == "1"):
        try:
            sys_lead = ""
            usr_lead = ""
            for m in messages:
                role = m.get("role")
                if role == "system" and not sys_lead:
                    content = m.get("content")
                    if isinstance(content, str):
                        sys_lead = content[:256]
                    elif isinstance(content, list):
                        sys_lead = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))[:256]
                elif role == "user" and not usr_lead:
                    content = m.get("content")
                    if isinstance(content, str):
                        usr_lead = content[:256]
                    elif isinstance(content, list):
                        usr_lead = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))[:256]
                if sys_lead and usr_lead:
                    break
            if sys_lead or usr_lead:
                key = f"{sys_lead}\x00{usr_lead}"
                sid = "hash-" + hashlib.sha256(key.encode("utf-8", errors="ignore")).hexdigest()[:16]
        except Exception:
            pass
    return sid


def _cache_telemetry_on() -> bool:
    """Opt-in 2026 OpenAI/Anthropic prompt cache write/tier/TTL telemetry & headers (default 0)."""
    return os.environ.get("STRATA_CACHE_TELEMETRY", "0").strip().lower() in ("1", "true", "yes", "on")


def _responses_store_on() -> bool:
    """Opt-in /v1/responses object persistence and lifecycle routes (default 0)."""
    return os.environ.get("STRATA_RESPONSES_STORE", "0").strip().lower() in ("1", "true", "yes", "on")


_CACHE_TTL_MIN_S = 60.0
_CACHE_TTL_MAX_S = 604800.0  # 7 days

_CACHE_TTL_MAP: dict[str, float] = {
    "5m": 300.0,
    "10m": 600.0,
    "30m": 1800.0,
    "1h": 3600.0,
    "12h": 43200.0,
    "24h": 86400.0,
    "in_memory": 600.0,
}


def _clamp_cache_ttl(val: float) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(f) or f <= 0.0:
        return None
    return max(_CACHE_TTL_MIN_S, min(f, _CACHE_TTL_MAX_S))


def _format_utc_iso(epoch_sec: int, fallback_epoch: int) -> tuple[int, str]:
    try:
        return epoch_sec, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch_sec))
    except (ValueError, OverflowError, OSError):
        return fallback_epoch, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(fallback_epoch))


def _parse_cache_ttl(raw) -> tuple[str | None, float | None]:
    if raw is None or isinstance(raw, bool):
        return None, None
    if isinstance(raw, int):
        if raw <= 0:
            return None, None
        if raw >= int(_CACHE_TTL_MAX_S):
            return f"{int(_CACHE_TTL_MAX_S)}s", _CACHE_TTL_MAX_S
        clamped = _clamp_cache_ttl(float(raw))
        if clamped is None:
            return None, None
        return f"{int(clamped)}s", clamped
    if isinstance(raw, float):
        clamped = _clamp_cache_ttl(raw)
        if clamped is None:
            return None, None
        return f"{int(clamped)}s", clamped
    if not isinstance(raw, str):
        return None, None
    s = raw.strip().lower()
    if not s:
        return None, None
    if s in _CACHE_TTL_MAP:
        clamped = _clamp_cache_ttl(_CACHE_TTL_MAP[s])
        return (s, clamped) if clamped is not None else (None, None)
    if len(s) >= 2 and s[-1] in ("s", "m", "h"):
        num_part = s[:-1]
        if num_part.isascii() and num_part.isdigit():
            if len(num_part) > 12:
                if set(num_part) == {"0"}:
                    return None, None
                return f"{int(_CACHE_TTL_MAX_S)}s", _CACHE_TTL_MAX_S
            try:
                n = int(num_part)
                if n <= 0:
                    return None, None
                mult = 1.0 if s[-1] == "s" else (60.0 if s[-1] == "m" else 3600.0)
                val = float(n) * mult
            except (ValueError, OverflowError, OSError):
                return None, None
            clamped = _clamp_cache_ttl(val)
            if clamped is None:
                return None, None
            lbl = s if clamped == val else f"{int(clamped)}s"
            return lbl, clamped
    return None, None


def _iter_anthropic_cache_control_dicts(req: dict):
    """Yield every dict cache_control marker across top-level, system, messages (incl. tool_result.content[]), and tools."""
    top_cc = req.get("cache_control")
    if isinstance(top_cc, dict):
        yield top_cc
    sys_val = req.get("system")
    if isinstance(sys_val, list):
        for blk in sys_val:
            if isinstance(blk, dict) and isinstance(blk.get("cache_control"), dict):
                yield blk["cache_control"]
    msgs_val = req.get("messages")
    if isinstance(msgs_val, list):
        for msg in msgs_val:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    if isinstance(blk.get("cache_control"), dict):
                        yield blk["cache_control"]
                    if blk.get("type") == "tool_result":
                        nested = blk.get("content")
                        if isinstance(nested, list):
                            for nb in nested:
                                if isinstance(nb, dict) and isinstance(nb.get("cache_control"), dict):
                                    yield nb["cache_control"]
    tools_val = req.get("tools")
    if isinstance(tools_val, list):
        for tool in tools_val:
            if isinstance(tool, dict) and isinstance(tool.get("cache_control"), dict):
                yield tool["cache_control"]


def _has_anthropic_cache_control(req: dict) -> bool:
    """Return True if an Anthropic request supplies any explicit cache_control block (incl. top-level or nested tool_result)."""
    if not isinstance(req, dict):
        return False
    for _ in _iter_anthropic_cache_control_dicts(req):
        return True
    return False


def _extract_anthropic_cache_control_ttl(req: dict) -> tuple[str | None, float | None]:
    """Scan Anthropic top-level/system/messages (incl. nested tool_result)/tools for cache_control.ttl ('5m' | '1h'), picking the longest."""
    best_label: str | None = None
    best_sec: float | None = None
    if not isinstance(req, dict):
        return None, None
    for cc in _iter_anthropic_cache_control_dicts(req):
        if cc.get("ttl") is not None:
            lbl, sec = _parse_cache_ttl(cc.get("ttl"))
            if sec is not None and (best_sec is None or sec > best_sec):
                best_label, best_sec = lbl, sec
    return best_label, best_sec


def _parse_cache_control_options(req: dict | None, api: str = "openai") -> dict:
    """Parse 2026 prompt_cache_retention, prompt_cache_options, and Anthropic cache_control.ttl safely."""
    out = {
        "retention": None,
        "ttl_label": None,
        "ttl_seconds": None,
        "mode": None,
        "prewarm": False,
        "anthropic_ttl_label": None,
        "has_explicit_cc": False,
    }
    if not isinstance(req, dict):
        return out
    ret = req.get("prompt_cache_retention")
    if isinstance(ret, str) and ret.strip():
        ret_l = ret.strip().lower()
        out["retention"] = ret_l
        lbl, sec = _parse_cache_ttl(ret_l)
        if sec is not None:
            out["ttl_label"] = "12h" if ret_l == "24h" else ("30m" if ret_l == "in_memory" else lbl)
            out["ttl_seconds"] = sec
    opts = req.get("prompt_cache_options")
    if isinstance(opts, dict):
        if isinstance(opts.get("mode"), str) and opts["mode"].strip():
            out["mode"] = opts["mode"].strip().lower()
        if opts.get("prewarm") is True:
            out["prewarm"] = True
        if opts.get("ttl") is not None:
            lbl, sec = _parse_cache_ttl(opts.get("ttl"))
            if sec is not None:
                out["ttl_label"] = lbl
                out["ttl_seconds"] = sec
    if api == "anthropic":
        out["has_explicit_cc"] = _has_anthropic_cache_control(req)
        albl, asec = _extract_anthropic_cache_control_ttl(req)
        if asec is not None:
            out["anthropic_ttl_label"] = albl
            if out["ttl_seconds"] is None or asec > out["ttl_seconds"]:
                out["ttl_label"] = albl
                out["ttl_seconds"] = asec
    return out


_SERVICE_TIER_TO_PRIO: dict[str, str] = {
    "priority": "high",
    "flex": "background",
    "default": "interactive",
    "auto": "interactive",
}


def _resolve_request_priority(headers, req: dict | None) -> tuple[str, str | None]:
    """Map X-Priority header (wins when explicit) or OpenAI service_tier into internal _prio (service_tier gated behind STRATA_CACHE_TELEMETRY)."""
    explicit = ""
    if headers is not None:
        explicit = (headers.get("X-Priority") or "").strip().lower()
    if not _cache_telemetry_on():
        return (explicit or "interactive"), None
    st_raw = req.get("service_tier") if isinstance(req, dict) else None
    st = st_raw.strip().lower() if isinstance(st_raw, str) and st_raw.strip() else None
    if explicit:
        return explicit, st
    if st in _SERVICE_TIER_TO_PRIO:
        return _SERVICE_TIER_TO_PRIO[st], st
    return "interactive", st


def _snapshot_pre_cache_state(svc, sid: str, cancel: threading.Event | None, session_key: str = "") -> None:
    """Capture pre-request session lease tier/expiry on cancel AFTER hash-v2 resolution and BEFORE generation or lease renewal."""
    if cancel is None or not _cache_telemetry_on():
        return
    skey = session_key or str(getattr(cancel, "_strata_nvme_key", "") or "")
    if (not sid and not skey) or not hasattr(svc, "session_leases"):
        return
    try:
        lease = svc.session_leases.get_lease(sid) if sid else None
        tier, _ = svc.session_leases.get_session_tier(sid, session_key=skey)
        if lease is not None:
            setattr(cancel, "_strata_pre_lease", dict(lease))
        if tier and tier != "not_cached":
            setattr(cancel, "_strata_pre_cache_tier", tier)
    except Exception:
        pass


def _timings_for_headers(timings: dict | None, cancel: threading.Event | None) -> dict | None:
    """Attach ttft_ms from cancel for Server-Timing headers without mutating response body timings."""
    out = dict(timings) if isinstance(timings, dict) else {}
    if cancel is not None and "ttft_ms" not in out:
        ttft = getattr(cancel, "_strata_ttft_ms", None)
        if ttft is not None:
            out["ttft_ms"] = ttft
    return out or None


def _build_cache_telemetry(
    svc,
    req: dict | None,
    cancel: threading.Event | None,
    prompt_tokens: int,
    reused: int,
    *,
    timings: dict | None = None,
    lease: dict | None = None,
    api: str = "openai",
    pre_stream: bool = False,
) -> dict:
    """Compute 2026 cache write, tier, status, and TTL telemetry from existing runtime state."""
    opts = _parse_cache_control_options(req, api=api)
    now = time.time()
    pt = max(0, int(prompt_tokens or 0))
    cached = max(0, min(int(reused or 0), pt))
    mode = opts.get("mode")
    sid = ""
    if cancel is not None:
        sid = str(getattr(cancel, "_strata_session_id", "") or "")
    if not sid and isinstance(req, dict):
        sid = str(req.get("_session_id") or "")

    pre_lease = getattr(cancel, "_strata_pre_lease", None) if cancel is not None else None
    pre_tier = str(getattr(cancel, "_strata_pre_cache_tier", "") or "") if cancel is not None else ""
    if lease is None and sid and hasattr(svc, "session_leases"):
        try:
            lease = svc.session_leases.get_lease(sid)
        except Exception:
            lease = None

    # Resolve cache tier from real runtime signals
    base_cloned = int(getattr(cancel, "_strata_base_cloned_tokens", 0) or 0) if cancel is not None else 0
    merkle_toks = int(getattr(cancel, "_strata_merkle_cached_tokens", 0) or 0) if cancel is not None else 0
    nvme_toks = int(getattr(cancel, "_strata_nvme_hydrated_tokens", 0) or 0) if cancel is not None else 0
    ram_hit = bool(getattr(cancel, "_strata_tier2_ram_hit", False)) if cancel is not None else False
    has_base_key = bool(getattr(cancel, "_strata_base_key", "")) if cancel is not None else False
    is_turn1 = bool(getattr(cancel, "_strata_is_turn1", False)) if cancel is not None else False

    # Never report contradictory status="bypass" when tokens were actually reused from cache
    actual_bypass = (mode == "bypass" and cached <= 0 and nvme_toks <= 0 and merkle_toks <= 0 and base_cloned <= 0)

    if actual_bypass:
        tier = "none"
        status = "bypass"
    elif pre_stream:
        if base_cloned > 0 or merkle_toks > 0:
            tier = "baseclone"
            status = "hit"
        elif ram_hit:
            tier = "ram"
            status = "warm"
        elif nvme_toks > 0 or pre_tier == "nvme":
            tier = "nvme"
            status = "warm"
        elif pre_tier == "ram":
            tier = "ram"
            status = "warm"
        elif pre_tier == "vram" or (isinstance(pre_lease, dict) and pre_lease.get("tier") == "vram"):
            tier = "vram"
            status = "hit"
        else:
            tier = "none"
            status = "cold"
    else:
        if cached <= 0 and nvme_toks <= 0 and merkle_toks <= 0 and base_cloned <= 0:
            tier = "none"
            status = "cold"
        else:
            if base_cloned > 0 or merkle_toks > 0 or (has_base_key and is_turn1 and cached > 0):
                tier = "baseclone"
            elif ram_hit:
                tier = "ram"
            elif nvme_toks > 0 or pre_tier == "nvme":
                tier = "nvme"
            elif pre_tier == "ram":
                tier = "ram"
            else:
                tier = "vram"
            if cached <= 0:
                status = "warm"
            elif cached >= pt * 0.5 or (pt > 64 and (pt - cached) <= 64):
                status = "hit"
            else:
                status = "warm"

    cache_write_tokens = 0 if actual_bypass else max(0, pt - cached)

    leases_reg = getattr(svc, "session_leases", None)
    default_vram = int(_clamp_cache_ttl(getattr(leases_reg, "default_ttl", 600) or 600) or 600)
    ram_ttl = int(getattr(leases_reg, "ram_ttl", 1800) or 1800)
    nvme_persist = _nvme_env_flag("STRATA_NVME_PERSIST", "0")
    nvme_ttl = 604800 if nvme_persist else (86400 if opts["retention"] == "24h" else 0)
    clamped_req_ttl = _clamp_cache_ttl(opts["ttl_seconds"]) if opts["ttl_seconds"] is not None else None
    hot_ttl = int(clamped_req_ttl) if clamped_req_ttl is not None else default_vram

    fallback_exp = int(round(now + hot_ttl))
    active_lease = lease or (pre_lease if pre_stream else None)
    exp_f = None
    if isinstance(active_lease, dict) and active_lease.get("expires_at") is not None:
        try:
            cand_exp = float(active_lease["expires_at"])
            if math.isfinite(cand_exp) and 0.0 <= cand_exp <= now + _CACHE_TTL_MAX_S + 86400.0:
                exp_f = cand_exp
        except (TypeError, ValueError, OverflowError):
            exp_f = None
    if exp_f is not None:
        ttl_sec = max(0, int(round(exp_f - now)))
        expires_at = int(round(exp_f))
    else:
        ttl_sec = hot_ttl
        expires_at = fallback_exp
    expires_at, expires_at_iso = _format_utc_iso(expires_at, fallback_exp)

    long_ttl = (
        nvme_persist
        or opts["retention"] == "24h"
        or opts["ttl_label"] in ("12h", "24h")
        or (clamped_req_ttl is not None and clamped_req_ttl >= 43200.0)
    )
    cw_details = (
        {"ttl_30m_tokens": 0, "ttl_12h_tokens": cache_write_tokens}
        if long_ttl
        else {"ttl_30m_tokens": cache_write_tokens, "ttl_12h_tokens": 0}
    )

    anth_long = (
        opts.get("anthropic_ttl_label") == "1h"
        or opts["ttl_label"] in ("1h", "12h", "24h")
        or (clamped_req_ttl is not None and clamped_req_ttl >= 3600.0)
    )
    anth_write = max(0, cache_write_tokens - 1) if cache_write_tokens > 0 else 0
    anth_cache_creation = (
        {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": anth_write}
        if anth_long
        else {"ephemeral_5m_input_tokens": anth_write, "ephemeral_1h_input_tokens": 0}
    )

    strata_cache = {
        "status": status,
        "tier": tier,
        "cached_tokens": cached,
        "cache_write_tokens": cache_write_tokens,
        "hot_ttl_seconds": hot_ttl,
        "ram_ttl_seconds": ram_ttl,
        "nvme_ttl_seconds": nvme_ttl,
        "ttl_seconds": ttl_sec,
        "expires_at": expires_at,
        "expires_at_iso": expires_at_iso,
    }
    if sid:
        strata_cache["session_id"] = sid
    if cancel is not None and getattr(cancel, "_strata_ephemeral", False):
        strata_cache["cache_role"] = "ephemeral"

    return {
        "cache_write_tokens": cache_write_tokens,
        "cache_write_tokens_details": cw_details,
        "anthropic_cache_creation": anth_cache_creation,
        "strata_cache": strata_cache,
    }


def _refresh_strata_cache_from_lease(strata_cache: dict | None, lease: dict | None) -> None:
    """Update strata_cache TTL/expires_at after maybe_acquire_session_lease renews or creates a lease."""
    if not isinstance(strata_cache, dict) or not isinstance(lease, dict):
        return
    exp = lease.get("expires_at")
    if not exp:
        return
    now = time.time()
    try:
        exp_f = float(exp)
        if not math.isfinite(exp_f) or exp_f < 0.0:
            return
        exp_i = int(round(exp_f))
        iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(exp_i))
    except (TypeError, ValueError, OverflowError, OSError):
        return
    strata_cache["expires_at"] = exp_i
    strata_cache["expires_at_iso"] = iso
    strata_cache["ttl_seconds"] = max(0, int(round(exp_f - now)))


def _build_cache_headers(strata_cache: dict, timings: dict | None = None) -> dict[str, str]:
    """Build 2026 X-Strata-Cache-*, X-Cache, and W3C Server-Timing response headers."""
    status = str(strata_cache.get("status") or "cold")
    tier = str(strata_cache.get("tier") or "none")
    ttl_s = int(strata_cache.get("ttl_seconds") or 0)
    exp_at = int(strata_cache.get("expires_at") or 0)
    x_cache = "HIT" if status in ("hit", "warm") else "MISS"

    st_parts: list[str] = []
    if isinstance(timings, dict):
        if timings.get("prompt_ms") is not None:
            try:
                st_parts.append(f"prefill;dur={float(timings['prompt_ms']):.1f}")
            except (TypeError, ValueError):
                pass
        if timings.get("ttft_ms") is not None:
            try:
                st_parts.append(f"ttft;dur={float(timings['ttft_ms']):.1f}")
            except (TypeError, ValueError):
                pass
        if timings.get("predicted_ms") is not None:
            try:
                st_parts.append(f"decode;dur={float(timings['predicted_ms']):.1f}")
            except (TypeError, ValueError):
                pass
    st_parts.append(f'cache;desc="{status}:{tier}"')

    cached_toks = int(strata_cache.get("cached_tokens") or 0)
    hdrs = {
        "X-Strata-Cache-Status": status,
        "X-Strata-Cache-Tier": tier,
        "X-Strata-Cache-Cached-Tokens": str(cached_toks),
        "X-Strata-Cache-TTL-Seconds": str(ttl_s),
        "X-Strata-Cache-Expires-At": str(exp_at),
        "X-Cache": x_cache,
        "Server-Timing": ", ".join(st_parts),
    }
    if strata_cache.get("cache_role") == "ephemeral":
        hdrs["X-Strata-Cache-Role"] = "ephemeral"
    return hdrs


def _truncate_oldest_non_system(messages: list[dict]) -> list[dict] | None:
    """Drop the oldest non-system/developer turn (keeping tool call+result pairs clean) while preserving >=1 non-system message."""
    if not isinstance(messages, list):
        return None
    first_non_sys = None
    non_sys_count = 0
    for idx, m in enumerate(messages):
        if isinstance(m, dict) and m.get("role") not in ("system", "developer"):
            if first_non_sys is None:
                first_non_sys = idx
            non_sys_count += 1
    if first_non_sys is None or non_sys_count <= 1:
        return None
    drop_end = first_non_sys + 1
    # Advance across ALL contiguous role=="tool" messages so we never leave an orphaned tool/function_call_output.
    while drop_end < len(messages) and isinstance(messages[drop_end], dict) and messages[drop_end].get("role") == "tool":
        drop_end += 1
    if drop_end >= len(messages):
        return None
    remaining = messages[:first_non_sys] + messages[drop_end:]
    if not any(isinstance(m, dict) and m.get("role") not in ("system", "developer") for m in remaining):
        return None
    return remaining


def maybe_acquire_session_lease(
    svc,
    session_id: str,
    cancel: threading.Event,
    finish_reason: str | None,
    has_tools: bool,
    req: dict | None = None,
    api: str = "openai",
):
    """Registers or renews a VRAM slot lease when a turn completes with tool calls or when session_id is supplied."""
    if getattr(cancel, "_strata_session_release", False):
        return None
    telemetry_on = _cache_telemetry_on()
    if getattr(cancel, "_strata_ephemeral", False):
        return None
    opts = _parse_cache_control_options(req, api=api) if (telemetry_on and req is not None) else {}
    if telemetry_on and opts.get("mode") == "bypass":
        return None
    slot = getattr(cancel, "_strata_slot", None)
    if slot is None:
        if telemetry_on and not batch_slots_on(getattr(svc, "engine", None)):
            slot = 0
        else:
            return None
    if not (finish_reason == "tool_calls" or has_tools or session_id):
        return None
    if not session_id:
        session_id = getattr(cancel, "_strata_session_id", None)
    if not session_id:
        return None

    engine = getattr(svc, "engine", None)
    held_tokens = 0
    token_ids = []
    if engine is not None and hasattr(engine, "slot_held") and slot < len(engine.slot_held):
        token_ids = list(engine.slot_held[slot])
        held_tokens = len(token_ids)
    if held_tokens == 0:
        held_tokens = getattr(cancel, "_strata_held_count", 0)

    # Standardize VRAM lease TTL to 10 minutes (600s) unless request explicitly supplies cache retention/TTL (opt-in)
    ttl = 600.0
    if telemetry_on:
        req_ttl = _clamp_cache_ttl(opts.get("ttl_seconds")) if opts.get("ttl_seconds") is not None else None
        if req_ttl is not None:
            ttl = req_ttl
    lease = svc.session_leases.acquire(session_id=session_id, slot=slot, ttl=ttl, held_count=held_tokens, token_ids=token_ids, session_key=getattr(cancel, "_strata_nvme_key", ""))
    if _sched_fair_max_cold_on():
        eng_l = getattr(svc, "engine", None)
        if eng_l is not None and hasattr(eng_l, "_bump_sched_cache_epoch"):
            eng_l._bump_sched_cache_epoch(wake=True)
    return lease


class _RequestOwned:
    """#4451: a per-request control field of a --batch engine.  With batch slots several requests run on their own
    threads, and the control lines serve one at a time; a field every request writes (`_ctl_mode`, `_ctl_result`,
    `_yielded`, `_last_done`, `_ctl_erred`) must not be seen by another request that gets the lines next.  So each
    thread has its own copy; one request at a time, it is the one attribute as before."""

    def __init__(self, default=None):
        self.default = default

    def __set_name__(self, owner, name):
        self.name = name

    def _store(self, obj):
        d = obj.__dict__
        if d.get("batch"):
            return d.setdefault("_own_tl", threading.local()).__dict__
        return d.setdefault("_own_plain", {})

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        return self._store(obj).get(self.name, self.default)

    def __set__(self, obj, value):
        self._store(obj)[self.name] = value


def _release_prep_guard(cancel, *, under_slot_cv: bool = False) -> bool:
    if cancel is None:
        return False
    guard = getattr(cancel, "_strata_prep_guard", None)
    if isinstance(guard, AdmissionPrepGuard):
        return guard.release(under_slot_cv=under_slot_cv)
    return False


@dataclass
class Tier2ShadowEntry:
    cached_len: int
    prefix64_blake2b: bytes
    anchors: tuple[int, int, int, int]
    parked_mono_s: float
    est_mib: float
    engine_epoch: int


def _tier2_delta_admit_on() -> bool:
    return os.environ.get("STRATA_DELTA_ADMIT_TIER2", "0") == "1"


def _tier2_delta_ttl_s() -> float:
    try:
        return max(1.0, float(os.environ.get("STRATA_DELTA_ADMIT_TIER2_TTL_S", "1800.0")))
    except ValueError:
        return 1800.0


def _tier2_prefix64_blake2b(tokens) -> bytes:
    n = min(64, len(tokens))
    if n <= 0:
        return b""
    return hashlib.blake2b(array.array("i", tokens[:n]).tobytes(), digest_size=16).digest()


def _tier2_chunk_hash64(block) -> int:
    if isinstance(block, memoryview):
        return zlib.crc32(block) & 0xFFFFFFFF
    return zlib.crc32(array.array("i", block)) & 0xFFFFFFFF


def _tier2_chunk_crc_tuple(tokens, stride: int = 256) -> tuple[int, ...]:
    n = len(tokens)
    if n < stride:
        return ()
    mv = memoryview(array.array("i", tokens)).cast("B")
    step = stride * 4
    limit = (n - stride + 1) * 4
    return tuple(zlib.crc32(mv[off : off + step]) & 0xFFFFFFFF for off in range(0, limit, step))


GLOBALS_EXPORT = {
    "extract_session_id": extract_session_id,
    "_cache_telemetry_on": _cache_telemetry_on,
    "_responses_store_on": _responses_store_on,
    "_CACHE_TTL_MIN_S": _CACHE_TTL_MIN_S,
    "_CACHE_TTL_MAX_S": _CACHE_TTL_MAX_S,
    "_CACHE_TTL_MAP": _CACHE_TTL_MAP,
    "_clamp_cache_ttl": _clamp_cache_ttl,
    "_format_utc_iso": _format_utc_iso,
    "_parse_cache_ttl": _parse_cache_ttl,
    "_iter_anthropic_cache_control_dicts": _iter_anthropic_cache_control_dicts,
    "_has_anthropic_cache_control": _has_anthropic_cache_control,
    "_extract_anthropic_cache_control_ttl": _extract_anthropic_cache_control_ttl,
    "_parse_cache_control_options": _parse_cache_control_options,
    "_SERVICE_TIER_TO_PRIO": _SERVICE_TIER_TO_PRIO,
    "_resolve_request_priority": _resolve_request_priority,
    "_snapshot_pre_cache_state": _snapshot_pre_cache_state,
    "_timings_for_headers": _timings_for_headers,
    "_build_cache_telemetry": _build_cache_telemetry,
    "_refresh_strata_cache_from_lease": _refresh_strata_cache_from_lease,
    "_build_cache_headers": _build_cache_headers,
    "_truncate_oldest_non_system": _truncate_oldest_non_system,
    "maybe_acquire_session_lease": maybe_acquire_session_lease,
    "_RequestOwned": _RequestOwned,
    "_release_prep_guard": _release_prep_guard,
    "Tier2ShadowEntry": Tier2ShadowEntry,
    "_tier2_delta_admit_on": _tier2_delta_admit_on,
    "_tier2_delta_ttl_s": _tier2_delta_ttl_s,
    "_tier2_prefix64_blake2b": _tier2_prefix64_blake2b,
    "_tier2_chunk_hash64": _tier2_chunk_hash64,
    "_tier2_chunk_crc_tuple": _tier2_chunk_crc_tuple,
    "Tier2ShadowEntry": Tier2ShadowEntry,
    "build_cache_headers": build_cache_headers,
}
