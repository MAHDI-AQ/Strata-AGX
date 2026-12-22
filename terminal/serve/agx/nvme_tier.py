"""AGX NVMe spill persistence, singleflight hydrate, reaper & session router bridge."""
from __future__ import annotations

import os
import queue
import re
import threading
import time
from typing import Any

from serve.nvme_reaper import (
    DailyTbwBudget,
    NvmeReaper,
    env_flag as _nvme_env_flag,
    env_int as _nvme_env_int,
    idle_shadow_sync_enabled as _idle_shadow_sync_enabled,
    normalize_compat_key as _normalize_compat_key,
    normalize_nvme_key as _normalize_nvme_key,
    session_path as _nvme_session_path,
    shadow_idle_threshold_sec as _shadow_idle_threshold_sec,
    shadow_min_delta_tokens as _shadow_min_delta_tokens,
    tokens_hash64 as _tokens_hash64,
    tokens_prefix64_hash64 as _tokens_prefix64_hash64,
)
from serve.session_router import (
    BasePrefixSingleflight,
    ResponseLineageStore,
    SessionResolution,
    canonicalize_tools as _canonicalize_tools,
    extract_base_prefix as _extract_base_prefix,
    parse_cache_role as _parse_cache_role,
    record_turn_lineage as _record_turn_lineage,
    request_hash_scope as _request_hash_scope,
    resolve_and_acquire_session as _resolve_and_acquire_session,
)

NVME_METRICS = re.compile(r"strata nvme: metrics write_base=(\d+) write_leaf=(\d+) read=(\d+) cancelled=(\d+)")


def _nvme_ipc(self, cmd: str, timeout: float = 30.0) -> str:
    """Send one NVME_* command outside ctl and read its dedicated reply line."""
    nvme_q = getattr(self, "nvme_lines", None)
    if nvme_q is None or not self.alive():
        return "MISS"
    lock = self.__dict__.setdefault("_nvme_cmd_lock", threading.Lock())
    with lock:
        while not nvme_q.empty():
            try:
                nvme_q.get_nowait()
            except queue.Empty:
                break
        self._send(cmd)
        try:
            line = nvme_q.get(timeout=timeout)
        except queue.Empty:
            return "FAILED timeout"
        if line is None:
            return "FAILED engine_died"
        return line.strip()

def _engine_nvme_flag(self, name: str, default: str = "0") -> bool:
    raw = os.environ.get(name)
    if raw is None:
        raw = (getattr(self, "env", None) or {}).get(name)
    if raw is None:
        return default.strip() == "1"
    return str(raw).strip() == "1"

def _dispatch_nvme_hydrate_done(self, sline: str) -> None:
    """Handle async push `NVME_HYDRATE_DONE <req_id> <status> <toks>` from C++ hydrate_loop()."""
    parts = sline.split()
    if len(parts) < 3:
        return
    req_id = parts[1]
    st = parts[2]
    try:
        toks = int(parts[3]) if len(parts) >= 4 else 0
    except ValueError:
        toks = 0
    lock = self.__dict__.get("_nvme_hydrate_lock")
    waiters = self.__dict__.get("_nvme_hydrate_waiters")
    if lock is not None and waiters is not None:
        with lock:
            entry = waiters.get(req_id)
            if entry is not None:
                entry[1][:] = [(st, toks)]
                entry[0].set()

def _fail_all_nvme_hydrate_waiters(self) -> None:
    lock = self.__dict__.get("_nvme_hydrate_lock")
    waiters = self.__dict__.get("_nvme_hydrate_waiters")
    if lock is not None and waiters is not None:
        with lock:
            for ev, slot_res in waiters.values():
                if not slot_res:
                    slot_res[:] = [("FAILED", 0)]
                ev.set()

def nvme_cache_status(self, force: bool = False, min_interval: float = 2.0) -> dict | None:
    """Query C++ NVME_CACHE_STATUS and sync RAM evictions into SessionLeaseRegistry."""
    if not self._engine_nvme_flag("STRATA_NVME_PERSIST", "0"):
        return None
    if getattr(self, "nvme_lines", None) is None or not self.alive():
        return None
    status_lock = self.__dict__.setdefault("_nvme_status_lock", threading.Lock())
    with status_lock:
        now = time.monotonic()
        last = float(self.__dict__.get("_nvme_status_last", 0.0) or 0.0)
        if not force and (now - last) < min_interval:
            return None
        self._nvme_status_last = now
    reply = self._nvme_ipc("NVME_CACHE_STATUS", timeout=5.0)
    if not reply.startswith("NVME_CACHE_STATUS "):
        return None
    out: dict[str, object] = {}
    evicted: list[str] = []
    for kv in reply.split()[1:]:
        k, eq, v = kv.partition("=")
        if not eq:
            continue
        if k == "evicted_keys":
            if v and v != "none":
                evicted = [x.strip() for x in v.split(",") if x.strip()]
            out[k] = evicted
        elif v.isdigit():
            out[k] = int(v)
        else:
            out[k] = v
    leases = getattr(self, "session_leases", None)
    ck_raw = out.get("compat_key")
    ck = _normalize_compat_key(str(ck_raw)) if ck_raw else ""
    if ck:
        if leases is not None and hasattr(leases, "set_compat_key"):
            leases.set_compat_key(ck)
        reaper = getattr(self, "nvme_reaper", None)
        if reaper is not None and hasattr(reaper, "set_active_compat_key"):
            reaper.set_active_compat_key(ck)
        lstore = getattr(self, "lineage_store", None)
        if lstore is not None and hasattr(lstore, "set_compat_key"):
            lstore.set_compat_key(ck)
    if leases is not None and evicted and hasattr(leases, "sync_cpp_evictions"):
        leases.sync_cpp_evictions(evicted)
    if evicted and _sched_fair_max_cold_on():
        self._bump_sched_cache_epoch(wake=True)
    return out

def _register_nvme_hydrate_waiter(self, req_id: str) -> tuple[threading.Event, list]:
    ev = threading.Event()
    slot_res: list = []
    lock = self.__dict__.setdefault("_nvme_hydrate_lock", threading.Lock())
    waiters = self.__dict__.setdefault("_nvme_hydrate_waiters", {})
    with lock:
        waiters[req_id] = (ev, slot_res)
    return ev, slot_res

def _pop_nvme_hydrate_waiter(self, req_id: str) -> None:
    lock = self.__dict__.get("_nvme_hydrate_lock")
    waiters = self.__dict__.get("_nvme_hydrate_waiters")
    if lock is not None and waiters is not None:
        with lock:
            waiters.pop(req_id, None)

def _await_nvme_hydrate(
    self,
    req_id: str,
    *,
    ev: threading.Event,
    slot_res: list,
    cancel: threading.Event | None = None,
    timeout_s: float = 30.0,
) -> tuple[str, int]:
    push_on = self._engine_nvme_flag("STRATA_NVME_HYDRATE_PUSH", "0")
    deadline = time.monotonic() + max(0.5, timeout_s)
    try:
        if push_on:
            while True:
                if ev.is_set() and slot_res:
                    st, toks = slot_res[0]
                    return ("READY", int(toks)) if st == "READY" else ("FAILED", 0)
                if cancel is not None and cancel.is_set():
                    return "FAILED", 0
                if not self.alive():
                    return "FAILED", 0
                rem = deadline - time.monotonic()
                if rem <= 0:
                    logger.debug("nvme_pre_admit_hydrate push timeout req_id=%s", req_id)
                    return "FAILED", 0
                ev.wait(timeout=min(0.05, rem))
        else:
            while time.monotonic() < deadline:
                if ev.is_set() and slot_res:
                    st, toks = slot_res[0]
                    return ("READY", int(toks)) if st == "READY" else ("FAILED", 0)
                if cancel is not None and cancel.is_set():
                    return "FAILED", 0
                if not self.alive():
                    return "FAILED", 0
                poll = self._nvme_ipc(f"NVME_HYDRATE_POLL {req_id}", timeout=5.0)
                if poll.startswith("READY "):
                    try:
                        toks = int(poll.split()[1])
                    except (IndexError, ValueError):
                        toks = 0
                    return "READY", toks
                if poll == "PENDING":
                    time.sleep(0.001)
                    continue
                logger.debug("nvme_pre_admit_hydrate poll failed req_id=%s reply=%s", req_id, poll)
                return "FAILED", 0
            logger.debug("nvme_pre_admit_hydrate poll timeout req_id=%s", req_id)
            return "FAILED", 0
    finally:
        self._pop_nvme_hydrate_waiter(req_id)

def nvme_pre_admit_hydrate(
    self,
    session_key: str,
    *,
    base_key: str = "",
    base_len: int = 0,
    expect_seq: int = -1,
    expect_sha: str = "",
    prompt_len: int = -1,
    expect_prefix_hash: int = 0,
    expect_hash64: int = 0,
    cancel: threading.Event | None = None,
    is_base_clone: bool = False,
    timeout_s: float = 30.0,
) -> tuple[str, int]:
    """2-phase non-blocking NVME_HYDRATE_START/NVME_CLONE_BASE + push Event (or NVME_HYDRATE_POLL fallback)."""
    sf_on = _nvme_singleflight_on()
    sf_key = ""
    sf_entry = None
    if sf_on:
        if is_base_clone and base_key:
            sf_key = f"base:{base_key}:{int(base_len)}"
        elif session_key:
            sf_key = f"sess:{session_key}:{int(expect_seq)}"
    if sf_key:
        sf_lock = self.__dict__.setdefault("_nvme_sf_lock", threading.Lock())
        sf_map = self.__dict__.setdefault("_nvme_sf_inflight", {})
        while True:
            with sf_lock:
                existing = sf_map.get(sf_key)
                if existing is None:
                    sf_entry = {
                        "ev": threading.Event(),
                        "res": None,
                        "waiters": collections.deque(),
                        "done": False,
                    }
                    sf_map[sf_key] = sf_entry
                    break
                wev = threading.Event()
                wstate: list[str] = []
                w_item = (wev, cancel, wstate)
                existing["waiters"].append(w_item)
            deadline_sf = time.monotonic() + max(0.5, timeout_s)
            while not wev.is_set() and not existing["ev"].is_set():
                leave_sf = False
                if cancel is not None and cancel.is_set():
                    leave_sf = True
                else:
                    rem_sf = deadline_sf - time.monotonic()
                    if rem_sf <= 0:
                        leave_sf = True
                if leave_sf:
                    was_promoted_sf = False
                    res_race = None
                    with sf_lock:
                        try:
                            existing["waiters"].remove(w_item)
                            return "FAILED", 0
                        except ValueError:
                            if wstate and wstate[0] == "promoted":
                                was_promoted_sf = True
                            else:
                                res_race = existing.get("res")
                    if was_promoted_sf:
                        self._finish_nvme_sf(sf_key, existing, None)
                        return "FAILED", 0
                    if (cancel is not None and cancel.is_set()) or (wstate and wstate[0] == "cancelled"):
                        return "FAILED", 0
                    if res_race is not None:
                        st_r, toks_r = res_race
                        if is_base_clone and base_key and st_r in ("HIT_RAM", "READY") and toks_r > 0:
                            return "HIT_RAM", int(toks_r)
                        return str(st_r), int(toks_r)
                    return "FAILED", 0
                wev.wait(timeout=min(0.05, rem_sf))
            with sf_lock:
                try:
                    existing["waiters"].remove(w_item)
                except ValueError:
                    pass
                was_promoted_woke = bool(wstate and wstate[0] == "promoted")
                was_cancelled_woke = bool(wstate and wstate[0] == "cancelled")
            if was_promoted_woke:
                if cancel is not None and cancel.is_set():
                    self._finish_nvme_sf(sf_key, existing, None)
                    return "FAILED", 0
                sf_entry = existing
                break
            if was_cancelled_woke or (cancel is not None and cancel.is_set()):
                return "FAILED", 0
            res_sf = existing.get("res")
            if res_sf is not None:
                st_sf, toks_sf = res_sf
                if is_base_clone and base_key and st_sf in ("HIT_RAM", "READY") and toks_sf > 0:
                    # Leader warmed base_key into RAM; follower returns deduplicated result
                    # without hammering _nvme_cmd_lock with redundant NVME_CLONE_BASE disk trips.
                    return ("HIT_RAM", int(toks_sf))
                return str(st_sf), int(toks_sf)
            return "FAILED", 0
    try:
        res_pair = self._nvme_pre_admit_hydrate_once(
            session_key,
            base_key=base_key,
            base_len=base_len,
            expect_seq=expect_seq,
            expect_sha=expect_sha,
            prompt_len=prompt_len,
            expect_prefix_hash=expect_prefix_hash,
            expect_hash64=expect_hash64,
            cancel=cancel,
            is_base_clone=is_base_clone,
            timeout_s=timeout_s,
        )
    except BaseException:
        if sf_entry is not None:
            self._finish_nvme_sf(sf_key, sf_entry, None)
        raise
    if sf_entry is not None:
        # On leader cancel/failure, promote 1 non-cancelled sibling; on success/miss, broadcast.
        ok_pub = (res_pair[0] in ("HIT_RAM", "READY", "MISS"))
        self._finish_nvme_sf(sf_key, sf_entry, res_pair if ok_pub else None)
    return res_pair

def _finish_nvme_sf(self, sf_key: str, sf_entry: dict, res_pair: tuple[str, int] | None) -> None:
    sf_lock = self.__dict__.setdefault("_nvme_sf_lock", threading.Lock())
    sf_map = self.__dict__.setdefault("_nvme_sf_inflight", {})
    with sf_lock:
        if res_pair is None:
            while sf_entry["waiters"]:
                wev, wcancel, wstate = sf_entry["waiters"].popleft()
                if wcancel is not None and wcancel.is_set():
                    wstate[:] = ["cancelled"]
                    wev.set()
                    continue
                wstate[:] = ["promoted"]
                wev.set()
                return
        sf_entry["res"] = res_pair if res_pair is not None else ("FAILED", 0)
        sf_entry["done"] = True
        if sf_map.get(sf_key) is sf_entry:
            sf_map.pop(sf_key, None)
        waiters = list(sf_entry["waiters"])
        sf_entry["waiters"].clear()
    sf_entry["ev"].set()
    for wev, _wc, wstate in waiters:
        wstate[:] = ["done"]
        wev.set()

def _nvme_pre_admit_hydrate_once(
    self,
    session_key: str,
    *,
    base_key: str = "",
    base_len: int = 0,
    expect_seq: int = -1,
    expect_sha: str = "",
    prompt_len: int = -1,
    expect_prefix_hash: int = 0,
    expect_hash64: int = 0,
    cancel: threading.Event | None = None,
    is_base_clone: bool = False,
    timeout_s: float = 30.0,
) -> tuple[str, int]:
    req_id = uuid.uuid4().hex[:12]
    if is_base_clone and base_key:
        cmd = f"NVME_CLONE_BASE {req_id} {session_key} {base_key}"
        if base_len > 0:
            cmd += f" expect_len={int(base_len)}"
    else:
        cmd = f"NVME_HYDRATE_START {req_id} {session_key}"
        if base_key:
            cmd += f" base={base_key}"
        if expect_seq >= 0:
            cmd += f" expect_seq={int(expect_seq)}"
        if expect_sha:
            cmd += f" expect_sha={expect_sha}"
    if prompt_len >= 0:
        cmd += f" prompt_len={int(prompt_len)}"
    if expect_prefix_hash:
        cmd += f" expect_prefix_hash={int(expect_prefix_hash)}"
    if expect_hash64:
        cmd += f" expect_hash64={int(expect_hash64)}"

    ev, slot_res = self._register_nvme_hydrate_waiter(req_id)
    resp = self._nvme_ipc(cmd, timeout=min(10.0, timeout_s))
    if resp.startswith("HIT_RAM "):
        self._pop_nvme_hydrate_waiter(req_id)
        try:
            toks = int(resp.split()[1])
        except (IndexError, ValueError):
            toks = 0
        return "HIT_RAM", toks
    if resp == "MISS" or not resp.startswith("QUEUED "):
        self._pop_nvme_hydrate_waiter(req_id)
        if resp != "MISS":
            logger.debug("nvme_pre_admit_hydrate start failed cmd=%s resp=%s", cmd, resp)
        return ("MISS", 0) if resp == "MISS" else ("FAILED", 0)

    return self._await_nvme_hydrate(req_id, ev=ev, slot_res=slot_res, cancel=cancel, timeout_s=timeout_s)

def nvme_maybe_speculative_hydrate(
    self,
    cancel: threading.Event | None,
    session_id: str,
    session_key: str,
    reaper: object | None = None,
) -> None:
    """Opt-in STRATA_NVME_PREHYDRATE_OVERLAP=1: start NVME_HYDRATE_START before svc.prepare()."""
    if cancel is None or not session_key:
        return
    if not self._engine_nvme_flag("STRATA_NVME_PREHYDRATE_OVERLAP", "0"):
        return
    if not self._engine_nvme_flag("STRATA_NVME_PERSIST", "0"):
        return
    if getattr(self, "nvme_lines", None) is None or not self.alive():
        return
    leases = getattr(self, "session_leases", None)
    if session_id and leases is not None and leases.get_slot(session_id) is not None:
        return
    eff_reaper = reaper if reaper is not None else getattr(self, "nvme_reaper", None)
    if eff_reaper is None or not hasattr(eff_reaper, "probe_key_header"):
        return
    hdr = eff_reaper.probe_key_header(session_key, is_base=False)
    if hdr is None:
        return
    min_hydrate_tokens = max(0, _nvme_env_int("STRATA_NVME_HYDRATE_MIN_PROMPT_TOKENS", 512))
    if hdr.seq_len < min_hydrate_tokens:
        return

    req_id = uuid.uuid4().hex[:12]
    ev, slot_res = self._register_nvme_hydrate_waiter(req_id)
    if leases is not None and hasattr(leases, "mark_hydrating"):
        leases.mark_hydrating(session_key, True)
    resp = self._nvme_ipc(f"NVME_HYDRATE_START {req_id} {session_key}", timeout=10.0)
    if resp.startswith("HIT_RAM "):
        self._pop_nvme_hydrate_waiter(req_id)
        if leases is not None and hasattr(leases, "mark_hydrating"):
            leases.mark_hydrating(session_key, False)
        try:
            toks = int(resp.split()[1])
        except (IndexError, ValueError):
            toks = 0
        setattr(
            cancel,
            "_strata_spec_hydrate",
            {"status": "HIT_RAM", "toks": toks, "hdr": hdr, "session_key": session_key},
        )
        return
    if resp.startswith("QUEUED "):
        setattr(
            cancel,
            "_strata_spec_hydrate",
            {
                "status": "QUEUED",
                "req_id": req_id,
                "ev": ev,
                "slot_res": slot_res,
                "hdr": hdr,
                "session_key": session_key,
            },
        )
        return
    self._pop_nvme_hydrate_waiter(req_id)
    if leases is not None and hasattr(leases, "mark_hydrating"):
        leases.mark_hydrating(session_key, False)

def nvme_cleanup_speculative_hydrate(self, cancel: threading.Event | None) -> None:
    if cancel is None:
        return
    spec = getattr(cancel, "_strata_spec_hydrate", None)
    if not isinstance(spec, dict):
        return
    setattr(cancel, "_strata_spec_hydrate", None)
    req_id = spec.get("req_id")
    if req_id:
        self._pop_nvme_hydrate_waiter(req_id)
    skey = spec.get("session_key")
    leases = getattr(self, "session_leases", None)
    if skey and leases is not None and hasattr(leases, "mark_hydrating"):
        leases.mark_hydrating(skey, False)

def _pre_admit_nvme(self, prompt: list[int], cancel: threading.Event | None) -> None:
    """Pre-hydrate session/base from NVMe into C++ RAM outside ctl/BADMIT lock."""
    if cancel is None or not self._engine_nvme_flag("STRATA_NVME_PERSIST", "0"):
        return
    if getattr(cancel, "_strata_cache_bypass", False):
        setattr(cancel, "_strata_nvme_hydrated_tokens", 0)
        return
    is_ephemeral = bool(getattr(cancel, "_strata_ephemeral", False))
    if getattr(self, "nvme_lines", None) is None:
        return

    spec = getattr(cancel, "_strata_spec_hydrate", None)
    if isinstance(spec, dict):
        setattr(cancel, "_strata_spec_hydrate", None)
    else:
        spec = None

    session_id = "" if is_ephemeral else (getattr(cancel, "_strata_session_id", "") or "")
    session_key = "" if is_ephemeral else (getattr(cancel, "_strata_nvme_key", "") or (_normalize_nvme_key(session_id) if session_id else ""))
    base_key = getattr(cancel, "_strata_base_key", "") or ""
    base_len = int(getattr(cancel, "_strata_base_len", 0) or 0)
    base_hash64 = int(getattr(cancel, "_strata_base_hash64", 0) or 0)
    reaper = getattr(self, "nvme_reaper", None)
    leases = getattr(self, "session_leases", None)

    if spec is not None:
        spec_key = spec.get("session_key") or session_key
        spec_hdr = spec.get("hdr")
        try:
            plen = len(prompt)
            min_hydrate_tokens = max(0, _nvme_env_int("STRATA_NVME_HYDRATE_MIN_PROMPT_TOKENS", 512))
            p64 = _tokens_prefix64_hash64(prompt) if plen > 0 else 0
            valid = bool(
                plen >= min_hydrate_tokens
                and spec_key == session_key
                and spec_hdr is not None
                and (spec_hdr.prefix64_hash64 == 0 or p64 == spec_hdr.prefix64_hash64)
            )
            if not valid:
                if spec.get("req_id"):
                    self._pop_nvme_hydrate_waiter(spec["req_id"])
                setattr(cancel, "_strata_nvme_hydrated_tokens", 0)
                if spec_hdr is not None and spec_hdr.prefix64_hash64 != 0 and p64 != spec_hdr.prefix64_hash64:
                    # Speculative key had a mismatched prefix64: do not reuse it; fall through only if BaseClone applies.
                    if not base_key:
                        return
            else:
                if spec.get("status") == "QUEUED":
                    st, toks = self._await_nvme_hydrate(
                        spec["req_id"],
                        ev=spec["ev"],
                        slot_res=spec["slot_res"],
                        cancel=cancel,
                        timeout_s=30.0,
                    )
                else:
                    st, toks = str(spec.get("status") or "MISS"), int(spec.get("toks") or 0)
                if st in ("HIT_RAM", "READY") and toks > 0:
                    setattr(cancel, "_strata_nvme_hydrated_tokens", toks)
                    if st == "HIT_RAM":
                        setattr(cancel, "_strata_tier2_ram_hit", True)
                    if reaper is not None and session_key:
                        reaper.touch_key(session_key, is_base=False)
                    return
        finally:
            if spec_key and leases is not None and hasattr(leases, "mark_hydrating"):
                leases.mark_hydrating(spec_key, False)

    if not session_key and not base_key:
        return
    if not session_key and base_key:
        session_key = _normalize_nvme_key(f"anon-{uuid.uuid4().hex}")
        setattr(cancel, "_strata_nvme_key", session_key)

    plen = len(prompt)
    min_hydrate_tokens = max(0, _nvme_env_int("STRATA_NVME_HYDRATE_MIN_PROMPT_TOKENS", 512))
    if plen < min_hydrate_tokens:
        setattr(cancel, "_strata_nvme_hydrated_tokens", 0)
        return

    # If THIS exact session_key already owns a live VRAM slot prefix match, skip NVMe I/O (< 0.1 ms).
    # Never match or reuse another session's VRAM slot.
    lease_info = None
    if session_id and leases is not None and getattr(self, "slot_held", None):
        leased_b = leases.get_slot(session_id)
        lease_info = leases.get_lease(session_id) if hasattr(leases, "get_lease") else None
        lease_key_ok = bool(
            lease_info
            and (not lease_info.get("session_key") or lease_info.get("session_key") == session_key)
        )
        if leased_b is not None and lease_key_ok and 0 <= leased_b < len(self.slot_held):
            held = self.slot_held[leased_b]
            if held and _slot_held_fast_meta_on():
                len_h, h_p64, _crc, turn_k = self._get_slot_held_meta(leased_b, held)
                p64_cur = _tokens_prefix64_hash64(prompt)
                vram_match = bool(
                    len_h <= plen
                    and (len_h < 64 or p64_cur == h_p64)
                    and prompt[len_h - 1] == held[len_h - 1]
                    and _prefix_eq_zero_copy(prompt, held, len_h)
                )
                if (
                    not vram_match
                    and 0 < turn_k < plen
                    and (turn_k < 64 or p64_cur == h_p64)
                    and prompt[turn_k - 1] == held[turn_k - 1]
                    and _prefix_eq_zero_copy(prompt, held, turn_k)
                ):
                    vram_match = True
            else:
                vram_match = bool(held and len(held) <= plen and _prefix_eq_zero_copy(prompt, held, len(held)))
                if not vram_match and held and self.TURN_ID in held:
                    turn_k = len(held) - 1 - held[::-1].index(self.TURN_ID)
                    if 0 < turn_k < plen and _prefix_eq_zero_copy(prompt, held, turn_k):
                        vram_match = True
            if vram_match:
                if reaper is not None and session_key:
                    reaper.touch_key(session_key, is_base=False)
                return

    hdr_sess = None
    if session_key and reaper is not None and hasattr(reaper, "probe_key_header"):
        hdr_sess = reaper.probe_key_header(session_key, is_base=False)

    is_turn1 = True if is_ephemeral else bool(getattr(cancel, "_strata_is_turn1", False))
    is_base_clone = bool(is_turn1 and base_key and (hdr_sess is None or hdr_sess.seq_len <= base_len))
    if is_ephemeral and not is_base_clone:
        setattr(cancel, "_strata_nvme_hydrated_tokens", 0)
        return
    p64 = _tokens_prefix64_hash64(prompt)
    expect_hash64 = 0
    skip_hydrate = False
    if is_base_clone and base_len > 0 and (base_len < min_hydrate_tokens or base_len > plen):
        skip_hydrate = True

    hdr = None
    hdr_is_base = False
    if not skip_hydrate and reaper is not None and hasattr(reaper, "probe_key_header"):
        if is_base_clone:
            hdr = reaper.probe_key_header(base_key, is_base=True)
            hdr_is_base = True
        else:
            hdr = hdr_sess
            if hdr is None and base_key:
                hdr = reaper.probe_key_header(base_key, is_base=True)
                hdr_is_base = hdr is not None

    if not skip_hydrate and hdr is not None:
        if is_base_clone:
            if hdr.seq_len < min_hydrate_tokens or hdr.seq_len > plen:
                skip_hydrate = True
            elif hdr.prefix64_hash64 != 0 and p64 != hdr.prefix64_hash64:
                skip_hydrate = True
            else:
                cand_h64 = base_hash64 if (base_hash64 and hdr.seq_len == base_len) else _tokens_hash64(prompt[:hdr.seq_len])
                if hdr.token_hash64 != 0 and cand_h64 != hdr.token_hash64:
                    skip_hydrate = True
                else:
                    expect_hash64 = hdr.token_hash64
        elif hdr_is_base:
            # Session file absent on disk; fallback base header probed (session may still hit C++ RAM).
            if hdr.prefix64_hash64 != 0 and p64 != hdr.prefix64_hash64:
                skip_hydrate = True
            elif not session_key and (hdr.seq_len < min_hydrate_tokens or hdr.seq_len > plen):
                skip_hydrate = True
        else:
            # H2 session hydrate: gate strictly on min_hydrate_tokens + <0.05ms prefix64_hash64
            # so <think>-stripped Turn-2 prompts (where hdr.seq_len > plen) hydrate & rewind to turn_at!
            if hdr.seq_len < min_hydrate_tokens:
                skip_hydrate = True
            elif hdr.prefix64_hash64 != 0 and p64 != hdr.prefix64_hash64:
                skip_hydrate = True
    elif not skip_hydrate:
        if is_base_clone and 0 < base_len <= plen:
            expect_hash64 = base_hash64 if base_hash64 else _tokens_hash64(prompt[:base_len])
        else:
            known_seq = int(getattr(cancel, "_strata_expected_seq", 0) or 0)
            if known_seq <= 0 and lease_info:
                known_seq = int(lease_info.get("held_count", 0) or 0)
            if 0 < known_seq < min_hydrate_tokens:
                skip_hydrate = True

    if leases is not None and hasattr(leases, "mark_hydrating") and session_key:
        leases.mark_hydrating(session_key, True)
    try:
        if skip_hydrate:
            status, toks = "MISS", 0
        else:
            status, toks = self.nvme_pre_admit_hydrate(
                session_key,
                base_key=base_key,
                base_len=base_len,
                prompt_len=plen,
                expect_prefix_hash=p64,
                expect_hash64=expect_hash64,
                cancel=cancel,
                is_base_clone=is_base_clone,
            )
        if status == "HIT_RAM" and session_key and _tier2_delta_admit_on():
            self._tier2_shadow_delete(session_key)
        elif status != "HIT_RAM" and session_key and _tier2_delta_admit_on():
            self._tier2_shadow_delete(session_key)
        if status in ("HIT_RAM", "READY") and toks > 0:
            setattr(cancel, "_strata_nvme_hydrated_tokens", toks)
            if status == "HIT_RAM":
                setattr(cancel, "_strata_tier2_ram_hit", True)
            if is_base_clone or (base_key and base_len > 0 and toks == base_len):
                setattr(cancel, "_strata_base_cloned_tokens", toks)
            if self._engine_nvme_flag("STRATA_MERKLE_CACHE", "0"):
                setattr(cancel, "_strata_merkle_cached_tokens", toks)
            if reaper is not None:
                if base_key and toks == base_len:
                    reaper.touch_key(base_key, is_base=True)
                elif not is_ephemeral and session_key:
                    reaper.touch_key(session_key, is_base=False)
            return

        setattr(cancel, "_strata_nvme_hydrated_tokens", 0)
        if is_ephemeral:
            return
        merkle_on = self._engine_nvme_flag("STRATA_MERKLE_CACHE", "0")
        if base_key and base_len > 0 and len(prompt) > base_len and (
            self._engine_nvme_flag("STRATA_BASE_PREFIX_CLONE", "0") or merkle_on
        ):
            sf = getattr(self, "base_singleflight", None)
            if sf is None:
                sf = self.__dict__.setdefault("_base_singleflight", BasePrefixSingleflight())
            if _singleflight_hierarchy_on() and hasattr(sf, "acquire_or_join_hierarchy"):
                m_hashes = getattr(cancel, "_strata_merkle_hashes", ()) or ()
                h_keys = [base_key]
                h_chunks = [max(1, base_len // 2048)]
                if m_hashes:
                    l1_key = str(m_hashes[-1])
                    if l1_key and l1_key != base_key:
                        h_keys.append(l1_key)
                        h_chunks.append(len(m_hashes))
                if session_key and session_key not in h_keys:
                    h_keys.append(session_key)
                    h_chunks.append(max(1, plen // 2048))
                role, handle, _matched_k, owned_keys = sf.acquire_or_join_hierarchy(h_keys, target_chunks=h_chunks)
                if role == "leader":
                    setattr(cancel, "_strata_base_save_key", base_key)
                    setattr(cancel, "_strata_base_save_len", base_len)
                    setattr(cancel, "_strata_base_singleflight_owned", True)
                    setattr(cancel, "_strata_sf_owned_keys", owned_keys)
                elif role == "follower" and handle is not None:
                    wst, wtoks = handle.wait_or_promote(timeout_s=15.0, cancel=cancel)
                    if wst == "promoted":
                        setattr(cancel, "_strata_base_save_key", base_key)
                        setattr(cancel, "_strata_base_save_len", base_len)
                        setattr(cancel, "_strata_base_singleflight_owned", True)
                        setattr(cancel, "_strata_sf_owned_keys", (_matched_k,))
                    elif wst == "completed" and wtoks > 0:
                        st2, toks2 = self.nvme_pre_admit_hydrate(
                            session_key,
                            base_key=base_key,
                            base_len=base_len,
                            prompt_len=plen,
                            expect_prefix_hash=p64,
                            expect_hash64=expect_hash64,
                            cancel=cancel,
                            is_base_clone=True,
                        )
                        if st2 in ("HIT_RAM", "READY") and toks2 > 0:
                            setattr(cancel, "_strata_nvme_hydrated_tokens", toks2)
                            setattr(cancel, "_strata_merkle_cached_tokens", toks2)
                            setattr(cancel, "_strata_base_cloned_tokens", toks2)
                            if st2 == "HIT_RAM":
                                setattr(cancel, "_strata_tier2_ram_hit", True)
                            if reaper is not None:
                                reaper.touch_key(base_key, is_base=True)
                            return
                        setattr(cancel, "_strata_merkle_cached_tokens", int(wtoks))
                        setattr(cancel, "_strata_base_cloned_tokens", int(wtoks))
            elif merkle_on:
                role, handle = sf.acquire_or_join(base_key, target_chunk=max(1, base_len // 2048))
                if role == "leader":
                    setattr(cancel, "_strata_base_save_key", base_key)
                    setattr(cancel, "_strata_base_save_len", base_len)
                    setattr(cancel, "_strata_base_singleflight_owned", True)
                elif role == "follower" and handle is not None:
                    # Singleflight follower: wait boundedly for leader to populate base_cache_, then
                    # re-probe HIT_RAM so all followers enter one BADMIT cohort together!
                    if handle.wait(timeout_s=15.0, cancel=cancel) and handle.cached_tokens > 0:
                        st2, toks2 = self.nvme_pre_admit_hydrate(
                            session_key,
                            base_key=base_key,
                            base_len=base_len,
                            prompt_len=plen,
                            expect_prefix_hash=p64,
                            expect_hash64=expect_hash64,
                            cancel=cancel,
                            is_base_clone=True,
                        )
                        if st2 in ("HIT_RAM", "READY") and toks2 > 0:
                            setattr(cancel, "_strata_nvme_hydrated_tokens", toks2)
                            setattr(cancel, "_strata_merkle_cached_tokens", toks2)
                            setattr(cancel, "_strata_base_cloned_tokens", toks2)
                            if st2 == "HIT_RAM":
                                setattr(cancel, "_strata_tier2_ram_hit", True)
                            if reaper is not None:
                                reaper.touch_key(base_key, is_base=True)
                            return
                        setattr(cancel, "_strata_merkle_cached_tokens", int(handle.cached_tokens))
                        setattr(cancel, "_strata_base_cloned_tokens", int(handle.cached_tokens))
            else:
                if sf.try_acquire(base_key):
                    setattr(cancel, "_strata_base_save_key", base_key)
                    setattr(cancel, "_strata_base_save_len", base_len)
                    setattr(cancel, "_strata_base_singleflight_owned", True)
    finally:
        if leases is not None and hasattr(leases, "mark_hydrating") and session_key:
            leases.mark_hydrating(session_key, False)

@staticmethod
def _nvme_ipc_opts(
    cancel: threading.Event | None,
    *,
    is_badmit: bool = False,
    include_base_save: bool = True,
    include_base_clone: bool = True,
) -> str:
    if cancel is None or not _nvme_env_flag("STRATA_NVME_PERSIST", "0"):
        return ""
    parts = []
    is_ephemeral = bool(getattr(cancel, "_strata_ephemeral", False))
    nkey = "" if is_ephemeral else (getattr(cancel, "_strata_nvme_key", "") or "")
    if nkey:
        parts.append(f"nvme_key={nkey}")
    if is_badmit:
        parts.append("allow_nvme=0")
    if include_base_clone and _nvme_env_flag("STRATA_BASE_CLONE_DIRECT", "0"):
        bkey_direct = _normalize_nvme_key(getattr(cancel, "_strata_base_key", "") or "")
        blen_direct = int(getattr(cancel, "_strata_base_len", 0) or 0)
        hyd_direct = int(getattr(cancel, "_strata_nvme_hydrated_tokens", 0) or 0)
        if bkey_direct and blen_direct > 0 and hyd_direct == blen_direct:
            parts.append(f"base_key={bkey_direct}")
    if include_base_save and not is_ephemeral:
        bkey = getattr(cancel, "_strata_base_save_key", "") or ""
        blen = int(getattr(cancel, "_strata_base_save_len", 0) or 0)
        if bkey and blen > 0:
            parts.append(f"base_save_key={bkey} base_save_len={blen}")
    if not is_ephemeral and _nvme_env_flag("STRATA_TAIL_CHUNK_ANCHOR", "0") and _nvme_env_flag("STRATA_TAIL_CHUNK_ANCHOR_WIRE", "0"):
        t_anc = int(getattr(cancel, "_strata_tail_anchor_len", 0) or 0)
        if t_anc > 0:
            parts.append(f"tail_anchor={t_anc}")
    return (" " + " ".join(parts)) if parts else ""

@staticmethod
def _release_base_singleflight(eng_or_self, cancel: threading.Event | None, *, ok: bool = True) -> None:
    if cancel is None or not getattr(cancel, "_strata_base_singleflight_owned", False):
        return
    bkey = getattr(cancel, "_strata_base_save_key", "") or ""
    blen = int(getattr(cancel, "_strata_base_save_len", 0) or 0)
    sf = getattr(eng_or_self, "base_singleflight", None) or eng_or_self.__dict__.get("_base_singleflight")
    owned_keys = getattr(cancel, "_strata_sf_owned_keys", None)
    if sf is not None and owned_keys and hasattr(sf, "finish_hierarchy"):
        sf.finish_hierarchy(owned_keys, ok=ok, default_tokens=(blen if ok else 0), promote_on_abort=True)
        setattr(cancel, "_strata_sf_owned_keys", None)
    elif sf is not None and bkey:
        if hasattr(sf, "finish_leader"):
            sf.finish_leader(bkey, cached_tokens=blen if ok else 0, ok=ok)
        else:
            sf.release(bkey)
    setattr(cancel, "_strata_base_singleflight_owned", False)
    if ok and _sched_fair_max_cold_on() and hasattr(eng_or_self, "_bump_sched_cache_epoch"):
        eng_or_self._bump_sched_cache_epoch(wake=True)


ENGINE_METHODS = {
    "_nvme_ipc": _nvme_ipc,
    "_engine_nvme_flag": _engine_nvme_flag,
    "_dispatch_nvme_hydrate_done": _dispatch_nvme_hydrate_done,
    "_fail_all_nvme_hydrate_waiters": _fail_all_nvme_hydrate_waiters,
    "nvme_cache_status": nvme_cache_status,
    "_register_nvme_hydrate_waiter": _register_nvme_hydrate_waiter,
    "_pop_nvme_hydrate_waiter": _pop_nvme_hydrate_waiter,
    "_await_nvme_hydrate": _await_nvme_hydrate,
    "nvme_pre_admit_hydrate": nvme_pre_admit_hydrate,
    "_finish_nvme_sf": _finish_nvme_sf,
    "_nvme_pre_admit_hydrate_once": _nvme_pre_admit_hydrate_once,
    "nvme_maybe_speculative_hydrate": nvme_maybe_speculative_hydrate,
    "nvme_cleanup_speculative_hydrate": nvme_cleanup_speculative_hydrate,
    "_pre_admit_nvme": _pre_admit_nvme,
    "_nvme_ipc_opts": _nvme_ipc_opts,
    "_release_base_singleflight": _release_base_singleflight,
}
GLOBALS_EXPORT = {
    "NVME_METRICS": NVME_METRICS,
    "DailyTbwBudget": DailyTbwBudget,
    "NvmeReaper": NvmeReaper,
    "_nvme_env_flag": _nvme_env_flag,
    "_nvme_env_int": _nvme_env_int,
    "_idle_shadow_sync_enabled": _idle_shadow_sync_enabled,
    "_normalize_compat_key": _normalize_compat_key,
    "_normalize_nvme_key": _normalize_nvme_key,
    "_nvme_session_path": _nvme_session_path,
    "_shadow_idle_threshold_sec": _shadow_idle_threshold_sec,
    "_shadow_min_delta_tokens": _shadow_min_delta_tokens,
    "_tokens_hash64": _tokens_hash64,
    "_tokens_prefix64_hash64": _tokens_prefix64_hash64,
    "BasePrefixSingleflight": BasePrefixSingleflight,
    "ResponseLineageStore": ResponseLineageStore,
    "SessionResolution": SessionResolution,
    "_canonicalize_tools": _canonicalize_tools,
    "_extract_base_prefix": _extract_base_prefix,
    "_parse_cache_role": _parse_cache_role,
    "_record_turn_lineage": _record_turn_lineage,
    "_request_hash_scope": _request_hash_scope,
    "_resolve_and_acquire_session": _resolve_and_acquire_session,
}
