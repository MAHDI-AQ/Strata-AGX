"""AGX StrataEngine extensions: binary/delta IPC, slot release, NVMe flush, and Vision.encode_bytes_to."""
from __future__ import annotations

import array
import os
import queue
import struct
import threading
import time
from typing import Any


def _pump(self):
    proc, lines = self.proc, self.lines             # this process's: a restart replaces both (#344)
    nvme_lines = getattr(self, "nvme_lines", None)
    slot_q = self.slot_q
    slot_busy = self.slot_busy                      # this process's (a restart makes new ones)
    log = getattr(self, "log", None)                # retain this process's log across a restart
    line = None
    for line in proc.stdout:
        # stderr already reaches the log; native ERR diagnostics use the protocol pipe.
        if line.startswith("ERR ") and log not in (None, subprocess.DEVNULL):
            try:
                log.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} native {line.rstrip()}\n")
                log.flush()
            except (OSError, ValueError):          # a closed/full log must not prevent EOF publication
                pass
        # checked before batch routing: a fatal line is never a slot's own
        if line.startswith(FATAL_PREFIXES):
            # release_gpu_waits invalidates the verifier, even if the native
            # process stays alive and prints DONE afterwards.
            if self.proc is proc:
                self.silent_note = "Unrecoverable native verification failure: " + line[4:].strip()
                self.ended = True
            try:
                proc.terminate()
            except OSError:
                pass
            break                           # publish EOF, never the trailing DONE
        if line.startswith("INFO expert_slots="):
            if self.proc is proc:
                self._update_info(line)
            continue
        if line.startswith("BSTAT"):
            sample = parse_batch_window_sample(line)
            if sample is not None and self.proc is proc:
                self.terminal_batch_sample = {**sample, "observed_monotonic": time.monotonic()}
            continue                        # control telemetry never enters a request's token stream
        if line.startswith("PSTAT"):
            sample = parse_stage_in_flight_sample(line)
            if sample is not None and self.proc is proc:
                self.terminal_stage_sample = {**sample, "observed_monotonic": time.monotonic()}
            continue
        if line.startswith(("BT ", "BDONE ")) and slot_q:   # --batch: a batch slot's own lines
            try:
                b = int(line.split()[1])
                if 0 <= b < len(slot_q) and not slot_busy[b]:
                    # #4451: a frame for a slot that no request has claimed belongs to a request that is over (its
                    # slot was given back too early, or never claimed): the next request on the slot must not read it
                    self.stale_frames = getattr(self, "stale_frames", 0) + 1
                    btrace("stale frame dropped", line.strip()[:60])
                    continue
                slot_q[b].put(line)
                continue
            except (IndexError, ValueError):
                pass
        sline = line.rstrip("\r\n")
        if sline.startswith("NVME_HYDRATE_DONE "):
            self._dispatch_nvme_hydrate_done(sline)
            continue
        if nvme_lines is not None and (
            sline.startswith(("NVME_CACHE_STATUS ", "NVME_FLUSH_ALL ", "HIT_RAM ", "QUEUED ", "READY ", "FAILED "))
            or sline in ("MISS", "PENDING")
        ):
            nvme_lines.put(line)
            continue
        lines.put(line)
    if self.proc is proc:                           # a killed engine's pump must not mark its successor dead
        self.ended = True                           # its output closed: it is gone, even before the OS says so
        rc = proc.poll() if hasattr(proc, "poll") else getattr(proc, "returncode", None)
        if rc is not None:
            self._last_exit_code = rc
        if line and line.startswith("ERR"):         # #997 #890: why it exited, though no request may read it
            self.last_err = line[4:].strip()        # (a failed batch window: every request reads its slot)
    lines.put(None)
    if nvme_lines is not None:
        nvme_lines.put(None)
    self._fail_all_nvme_hydrate_waiters()
    for q in slot_q:
        q.put(None)


def _send_bin(self, head: str, ids):
    btrace("send_bin>", head[:60])
    try:
        if isinstance(ids, memoryview) and ids.format == "i" and ids.c_contiguous and ids.ndim == 1:
            mv = ids
            n_ids = len(mv)
        elif isinstance(ids, array.array) and ids.typecode == "i":
            mv = memoryview(ids)
            n_ids = len(ids)
        else:
            arr = array.array("i", ids)
            mv = memoryview(arr)
            n_ids = len(arr)
        hdr = f"{head} bin={n_ids}\n".encode("utf-8")
        with self.wlock:
            self.proc.stdin.flush()
            self.proc.stdin.buffer.write(hdr)
            self.proc.stdin.buffer.write(mv)
            self.proc.stdin.buffer.flush()
            if self.log:
                try:
                    self.log.write(f"[strata engine cmd] {head} bin={n_ids}\n")
                    self.log.flush()
                except Exception:
                    pass
    except (OSError, AttributeError):
        raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None


def _release_slot_when_done(self, slot: int, stream: list[int] | None = None, born: int | None = None):
    """A slot whose consumer left (a stop token, a stop string, a disconnect): BSTOP it and free it once the engine
    says BDONE (in the background).  `stream`: the prompt and every token of it so far - with the tokens still to
    come before BDONE, all but the last are what the slot holds then (the next turn of its conversation)."""
    if slot >= len(self.slot_q):                    # the engine restarted with fewer slots: this one is gone
        return
    if born is not None and self.gen != born:       # #4451: the engine this slot belonged to is gone; BSTOP now would stop
        return                                      # (and the wait below would read) a request of the NEW engine
    born = self.gen if born is None else born
    try:
        self._send(f"BSTOP {slot}")
    except EngineDied:
        pass
    q, busy, held = self.slot_q[slot], self.slot_busy, self.slot_held   # this process's: restart() replaces them
    held_crc = getattr(self, "slot_held_crc", None)
    held_meta = getattr(self, "slot_held_meta", None)
    releasing, claims = self.slot_releasing, self.slot_claims
    if self.gen != born:     # #5657: a restart came in since the check above (its number moves before its objects
        return               # do): these sets may be the NEW engine's, whose request holds this slot number now
    with self.slot_cv:
        # Transfer the claim before the waiter can free the slot. A queued BDONE may let the next request
        # claim it immediately; the previous request must not discard that new claim afterwards.
        releasing.add(slot)
        claims.discard(slot)

    def wait():
        end = time.monotonic() + self.QUARANTINE_S      # no-progress limit: every line of the slot starts it again
        tail = list(stream or [])
        confirmed = False
        while time.monotonic() < end:
            try:
                line = q.get(timeout=5.0)
            except queue.Empty:
                if self.gen != born or not self.alive():
                    break
                continue
            if line is None:
                tail = []
                break
            end = time.monotonic() + self.QUARANTINE_S
            if line.startswith("BT "):
                try:
                    tail.append(int(line.split()[2]))
                except (IndexError, ValueError):
                    tail = []
            if line.startswith("BDONE "):
                confirmed = True
                if line.split()[3:4] == ["nonfinite"]:   # #879: the engine dropped the slot's state
                    tail = []
                break
        if not confirmed:
            tail = []
            # #4451: no BDONE in the quarantine from an engine that still runs: the slot is NOT handed on with its
            # lines still to come - the engine is ended instead (a dead engine's slots are free by being gone)
            self._end_out_of_step(born, "the engine did not end a stopped batch slot (BSTOP) in time")
        held[slot] = tail[:-1] if stream and tail else []
        if held_crc is not None and slot < len(held_crc):
            held_crc[slot] = None
        if held_meta is not None and slot < len(held_meta):
            held_meta[slot] = None
        with self.slot_cv:
            busy[slot] = False
            releasing.discard(slot)
            if self.gen == born and _sched_fair_max_cold_on():
                self._bump_sched_cache_epoch_locked(wake=False)
            self._schedule_and_wake_next_locked()
            self.slot_cv.notify_all()
    threading.Thread(target=wait, daemon=True).start()


def _park_slot(self, slot: int) -> None:
    """#1994: the engine refused a BGEN for `slot`.  Keep it busy here for SLOT_PARK_S (no request owns it), then
    give it back: the engine's view has caught up, or the next refusal parks it again."""
    with self.slot_cv:
        self.slot_claims.discard(slot)
        self.slot_busy[slot] = True
    busy = self.slot_busy

    def free():
        with self.slot_cv:
            if slot not in self.slot_claims and slot not in self.slot_releasing:
                busy[slot] = False
            self._schedule_and_wake_next_locked()
    t = threading.Timer(self.SLOT_PARK_S, free)
    t.daemon = True
    t.start()

ORPHAN_SLOT_S = 3.0   # #1603: a busy flag nobody owns this long is a leak and is given back

def _reap_orphan_slots(self) -> list[int]:
    """#1603: free the slots whose busy flag has no owner (no request holds or reserves them and no BDONE wait is
    running for them).  The caller holds slot_cv.  A flag that leaked kept every later request waiting for a slot
    that nothing would free - with nothing running, nothing queued and nothing for the frozen-engine check to see.
    A slot is only given back after it has looked ownerless for ORPHAN_SLOT_S, so a flag set a moment before its
    owner registers is never taken."""
    now = time.monotonic()
    freed = []
    for b, busy in enumerate(self.slot_busy):
        if busy and b not in self.slot_claims and b not in self.slot_releasing:
            first = self._orphan_seen.setdefault(b, now)
            if now - first >= self.ORPHAN_SLOT_S:
                self.slot_busy[b] = False
                self._orphan_seen.pop(b, None)
                freed.append(b)
        else:
            self._orphan_seen.pop(b, None)
    if freed:
        print(f"[strata] parallel: slot(s) {', '.join(map(str, freed))} were marked busy with no request using them "
              "(issue #1603); freed, the waiting request goes on", flush=True)
        self._schedule_and_wake_next_locked()
        self.slot_cv.notify_all()
    return freed


def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None):
    """--batch.  Alone (no slot busy, nobody waiting): the solo path (GEN, with drafts: the fastest stream)
    - and when another request arrives meanwhile, this one is STOPped and continues in a batch slot (BGEN with
    its prompt + what it generated: the engine reuses that prefix).  Otherwise: BGEN into a free slot, then the
    slot's own BT lines until BDONE.  Several requests run at once; the control lines (prompt reading, admission)
    are taken one request at a time - and a long prompt read gives way at a chunk boundary to a waiting request
    with a much shorter prompt (#656: `BYIELD <slot>`; the part read waits in a slot and the read goes on after).
    A consumer that stops early leaves the engine in step: the solo request is STOPped and read to its DONE, an
    admission to its BADM, a slot is BSTOPped and freed at its BDONE."""
    if not self.alive():
        _release_prep_guard(cancel)
        raise EngineDied("the engine is unavailable; this request was not sent")
    try:
        self._pre_admit_nvme(list(ids), cancel)
    except BaseException:
        _release_prep_guard(cancel)
        raise
    session_id = None if getattr(cancel, "_strata_ephemeral", False) else getattr(cancel, "_strata_session_id", None)
    self.progress, self.progress_ms, self.reused = None, 0, 0
    born = self.gen                                 # the engine process this request is sent to
    hold = (sampling or {}).get(HOLD_KEY)           # the thinking budget's hold (P2b): the reasoning tokens left when this pass starts, and </think>'s id
    keys0 = self.sampling_keys({k: v for k, v in (sampling or {}).items() if k != HOLD_KEY},
                               hy4=getattr(self, "hy4_engine", False),
                               inkling=getattr(self, "inkling_engine", False),
                               ling32=getattr(self, "ling32_engine", False),
                               split=getattr(self, "split_engine", False),
                               nemochonk=getattr(self, "nemochonk_engine", False))   # (the hold's key goes on per leg: leg_keys below)
    # logprobs: only an admission's token can have an LP line here (the slot's "BT" lines carry none), so the
    # server refuses these requests unless max_tokens is 1.  The lines go to the request itself, through its
    # cancel Event: several requests read control lines at once, and the engine's lp_lines is one attribute.
    want_lp = top_logprobs(sampling or {}) is not None
    if want_lp:
        cancel._strata_lp_lines = LPLines(cancel)
    out: list[int] = []
    pending: list[int] = []
    pending_lines: list = []
    began, first_at = time.time(), None     # the request's own clocks: a slot's live view shows them in every leg
    def arrived(t):
        nonlocal first_at
        if first_at is None:
            first_at = time.time()
        pending.append(t)
    prompt, left = list(ids), int(max_new)
    # Qwen4 pictures (strata-q4-lite): the engine reads them only as the single request (GEN, image= keys) while no slot runs, and refuses a
    # BGEN with them.  Such a request waits for the running ones, and is not moved to a slot when another one arrives: that one waits.
    pictures = bool(getattr(self, "q4s_engine", False) is True and (sampling or {}).get("strata_hy4_images"))

    def leg_keys() -> str:
        """The budget's hold counts what this pass still has: a leg that starts after `out` tokens of it holds the rest (at least one);
        once </think> is in `out` the hold is over and no key goes."""
        if isinstance(hold, tuple) and len(hold) == 2 and hold[0] > 0 and hold[1] >= 0 and hold[1] not in out:
            return keys0 + f" hold={max(1, hold[0] - len(out))}:{hold[1]}"
        return keys0
    orig_len = len(prompt)  # a leg that continues (prompt + what it generated) names where the reply began: pen_from, the penalty window's start
    reused0 = None      # the first read's reused tokens: a continued leg's count includes this request's own output
    carry = {}          # #1869: the figures of the legs that ended in a hand-back to the solo path (the final DONE adds to them)
    yielded_legs = []    # prompt reads that gave way before producing output
    if session_id:
        setattr(cancel, "_strata_session_id", session_id)
    eff_plen = self._estimate_uncached_len(prompt, session_id=session_id)
    hyd_init = int(getattr(cancel, "_strata_nvme_hydrated_tokens", 0) or 0)
    if 0 < hyd_init < len(prompt):
        eff_plen = min(eff_plen, max(1, len(prompt) - hyd_init))
    admit_opts = ""
    if BATCH_ADMIT and not embeddings and not want_lp and not pictures:
        admit_opts = (f"{leg_keys()}{self.pen_from_key(orig_len, len(prompt))}"
                      f"{' slot_read=1' if self.slot_read else ''}")
    try:
        arrival = time.monotonic()
        ok = yield from self._take_control(
            cancel, eff_plen, new=True,
            prompt=prompt if ((COALESCE_PREFILL > 1 or BATCH_ADMIT) and not embeddings and not want_lp and not pictures) else None,
            max_new=left, admit_opts=admit_opts, arrival=arrival)
    finally:
        _release_prep_guard(cancel)
    if not ok:
        self._release_preslot(cancel)
        return
    admit_ticket = getattr(cancel, "_strata_admit_ticket", None)
    cancel._strata_admit_ticket = None          # consumed by this leg; a later leg starts clean
    in_cohort = bool(admit_ticket is not None and admit_ticket.outcome == "cohort")
    skip_take = in_cohort
    holding = not in_cohort                         # leader released ctl once; followers never held it
    born = self.gen                                 # (the engine that took the control lines)
    lines_q, sq = getattr(self, "lines", None), getattr(self, "slot_q", None)           # #4451: ... and its queues; a restart makes new ones, and a request
    #                                                 of the old process must never read (or answer on) the new ones
    btrace("ctl acquired")
    slot, gen0, reserved = None, None, None
    adm_from, delta_prev_len, delta_prev_crc, same = 0, 0, None, False
    if in_cohort:                                   # slot already claimed by the cohort leader
        slot = admit_ticket.slot
    pre = getattr(cancel, "_strata_preslot", None)
    if pre is not None:                             # STRATA_COALESCE_PREFILL: a request before this one read the prompt into this slot
        slot, cancel._strata_preslot = pre, None
    phase = "none"            # solo -> (admit -> slot) ; "done" once the engine has finished with this request
    stop_sent = False
    admission_pending, admission_before = False, None   # the admission's DONE is partial until BADM 0 or BDONE
    yields, solo_again, refused = 0, 0, 0
    init_eff_plen = None
    yielded_unsealed = False
    solo_leg = None     # Inkling: (the solo leg's prompt, where its tokens begin in `out`, the engine process): slot 0 holds it when this ends
    admit_wait, admit_since, admit_said = False, 0.0, False   # #1603: waiting for a slot, since when, said
    try:
        while True:   # a request in a slot that is left alone goes back to the solo path
            eff_plen = self._estimate_uncached_len(prompt, session_id=session_id)
            hyd_loop = int(getattr(cancel, "_strata_nvme_hydrated_tokens", 0) or 0)
            if 0 < hyd_loop < len(prompt):
                eff_plen = min(eff_plen, max(1, len(prompt) - hyd_loop))
            if init_eff_plen is None:
                init_eff_plen = eff_plen
            if not holding and not skip_take:
                ok = yield from self._take_control(cancel, eff_plen)
                if not ok:
                    return
                holding, born = True, self.gen                  # (the engine it now has the control lines of)
                lines_q, sq = getattr(self, "lines", None), getattr(self, "slot_q", None)           # (it holds no slot of the engine before: nothing to lose)
            skip_take = False
            with self.slot_cv:
                alone = not any(self.slot_busy) and self.waiting == 0
                slots_idle = not any(self.slot_busy)
            if pictures and not slots_idle:
                # it waits until no slot is in use, without the control lines (a read that gave way needs them to go on)
                self.ctl.release()
                holding = False
                beat = time.monotonic()
                while not slots_idle:
                    deadline = getattr(cancel, "_strata_queue_deadline", None)
                    if deadline is not None and time.monotonic() >= deadline:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    if cancel.is_set():
                        return
                    with self.slot_cv:
                        slots_idle = not any(self.slot_busy)
                        if not slots_idle:
                            self.slot_cv.wait(timeout=0.5 if deadline is None else min(0.5, max(0, deadline - time.monotonic())))
                            slots_idle = not any(self.slot_busy)
                    if time.monotonic() - beat >= 10.0:     # a heartbeat every 10 s, as _take_control's
                        beat = time.monotonic()
                        yield None
                continue                            # with the control lines again: is it still the only one?
            solo_allowed = (os.environ.get("STRATA_PARALLEL_SOLO") != "0" and
                            (getattr(self, "env", None) or {}).get("STRATA_PARALLEL_SOLO") != "0")
            session_has_lease = bool(session_id and hasattr(self, "session_leases") and self.session_leases.get_slot(session_id) is not None)
            if getattr(self, "inkling_engine", False) and self.batch > 1:
                solo = alone and left > 1 and solo_allowed and not session_id and not session_has_lease and not embeddings and self._inkling_route(prompt) == 0
            else:
                pic_solo = getattr(self, "q4s", False) and bool((sampling or {}).get("strata_hy4_images"))
                solo = pictures or (alone and (left > 1 or pic_solo) and solo_allowed and not session_id and not session_has_lease and (pic_solo or not (not embeddings and self._turn_in_slot(prompt))))
            if solo:
                if getattr(self, "inkling_engine", False) and self.batch:
                    if (self.batch == 1 and not self._side_note_said and len(self.slot_held[0]) >= self.SIDE_REQUEST_MIN
                            and len(prompt) < self.SIDE_REQUEST_MIN and self._slot_prefix(0, prompt, {}) < self.INKLING_ROUTE_MIN):
                        self._side_note_said = True
                        print(f"[strata] a side request ({len(prompt)} tokens) replaced the cached chat ({len(self.slot_held[0])} tokens); "
                              "--parallel 2 keeps it", flush=True)
                    self._set_slot_held(0, [])
                    self.slot_used[0] = time.time()
                    sp0 = self._ensure_slot_prompt(0)
                    if not (" ckpt=0" in keys0 and self.inkling_keep_chats() and _prefix_eq_zero_copy(prompt, sp0[0], len(sp0[0]))):
                        sp0[0] = list(prompt)
                    solo_leg = (list(prompt), len(out), self.gen)
                pf = self.pen_from_key(orig_len, len(prompt))
                nvme_opts = self._nvme_ipc_opts(cancel, is_badmit=False, include_base_save=True)
                head = f"GENI {left}{leg_keys()}{pf}{nvme_opts} {embeddings}" if embeddings else f"GEN {left}{leg_keys()}{pf}"
                self._last_done = None                  # (#879: this request's DONE decides below)
                deadline = getattr(cancel, "_strata_queue_deadline", None)
                if deadline is not None and time.monotonic() >= deadline:
                    raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                _bin_ids = _select_bin_ids(prompt, cancel)
                if not embeddings and (os.environ.get("STRATA_BINARY_IPC", "0") == "1" or _bin_token_ipc_enabled()) and array.array("i").itemsize == 4:
                    self._send_bin(head.replace("GEN ", "GENB ", 1) + nvme_opts, _bin_ids)
                elif embeddings and _bin_token_ipc_enabled() and sys.byteorder == "little" and array.array("i").itemsize == 4:
                    self._send_bin(head, _bin_ids)
                elif embeddings:
                    self._send(f"{head} {','.join(str(int(t)) for t in prompt)}")
                else:
                    self._send(f"{head}{nvme_opts} {','.join(str(int(t)) for t in prompt)}")
                if deadline is not None:
                    cancel._strata_queue_deadline = None
                started = getattr(cancel, "_strata_queue_started", None)
                if started is not None:
                    started()
                phase = "solo"
                self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                self._ctl_erred = False
                def others():
                    with self.slot_cv:
                        return self.waiting > 0

                def give_way():   # at a PP line, and between two far apart (the engine takes it at its next boundary)
                    nonlocal reserved
                    if (reserved is None and not out and not embeddings and
                            yields < self._yield_cap_for(init_eff_plen or eff_plen) and
                            self._shorter_waiting(max(1, eff_plen - (self.progress[0] if self.progress else 0)))):
                        with self.slot_cv:          # the slot the part read will wait in
                            reserved = self.pick_slot(prompt, session_id=session_id)
                            if reserved is not None:
                                self.slot_busy[reserved] = True
                                self.slot_claims.add(reserved)
                        if reserved is not None:
                            self._send_for(born, f"BYIELD {reserved}")
                for x in self._control(cancel, arrived, stop_when=None if pictures else others,
                                       on_quiet=None if pictures else give_way,
                                       want_lp=want_lp, **({"lines_q": lines_q} if lines_q is not None else {})):
                    while pending:
                        self._release_base_singleflight(self, cancel)
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if x is None:                       # a heartbeat (False: a token, flushed above)
                        if not pictures:
                            give_way()
                        yield None
                phase = "none"                          # its DONE is read
                self._release_base_singleflight(self, cancel)
                while pending:
                    t = pending.pop(0)
                    out.append(t)
                    yield t
                if self._done_finish() == "nonfinite":    # #879 (never promoted to a slot)
                    raise EngineNonFinite("the engine's logits became non-finite (#879)")
                if self._yielded is not None and reserved is not None and self._yielded[0] == reserved:
                    yielded_legs.append(self.last)
                    slot, reserved = reserved, None     # gave way: the read goes on in that slot (below)
                elif reserved is not None:              # it did not give way: the slot is free again
                    with self.slot_cv:
                        self.slot_busy[reserved] = False
                        self.slot_claims.discard(reserved)
                        self._schedule_and_wake_next_locked()
                        self.slot_cv.notify_all()
                    reserved = None
                if slot is None:
                    finish = (self.last or {}).get("finish") if isinstance(self.last, dict) else None
                    left = int(max_new) - len(out)
                    if cancel.is_set() or left <= 0 or finish in ("stop", "length", "hold") or (out and out[-1] in self.batch_eos_ids):
                        return                          # ("hold": the budget's cut: the caller wraps up or asks for more)
                    if reused0 is None:
                        reused0 = (self.last or {}).get("reused")
                    carry_leg(carry, self.last)         # #1869: the solo leg's figures; the slot's admission (a copy of
                                                        # the held prefix: prompt_read 1) and BDONE replace them
                    prompt = list(ids) + out            # promoted: it continues in a batch slot from here
            while True:
                if slot is None:
                    # a free slot (they free themselves at BDONE, which needs no control lines): the one that holds
                    # the start of this prompt (its conversation's last turn), else the one used longest ago.
                    # With none free the control lines are given back while waiting: a slot can be held by a read
                    # that gave way (BYIELD) and needs them to go on, so waiting with them is a deadlock - long,
                    # long, short at 0.25 s steps under parallel: 2 (ENGINE_REVIEW finding 1, reproduced in 0.1.41).
                    pick_t0 = time.monotonic()      # (Inkling: how long a pass may wait for its own conversation's slot, see pick_slot)
                    while True:
                        deadline = getattr(cancel, "_strata_queue_deadline", None)
                        if deadline is not None and time.monotonic() >= deadline:
                            with self.slot_cv:
                                sw = self.__dict__.get("_slot_waiters")
                                if sw is not None and sw.pop(cancel, None) is not None:
                                    self.slot_cv.notify_all()
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        strict_lease = os.environ.get("STRATA_STRICT_SESSION_LEASE") == "1"
                        is_ephem_slot = bool(getattr(cancel, "_strata_ephemeral", False))
                        allow_steal = (False if is_ephem_slot else ((not strict_lease) or (admit_wait and (time.monotonic() - admit_since >= 0.05))))
                        patience = pick_t0 + self.OWN_SLOT_WAIT_S
                        with self.slot_cv:
                            slot = self.pick_slot(prompt, session_id=session_id, allow_lease_steal=allow_steal, **({'patience_until': patience} if (patience is not None and getattr(self.pick_slot, '__func__', None) is StrataEngine.pick_slot) else {}))
                            if slot is not None:
                                sw = self.__dict__.get("_slot_waiters")
                                if sw is not None and sw.pop(cancel, None) is not None:
                                    self.slot_cv.notify_all()
                                arrival = None
                                self.slot_busy[slot] = True
                                self.slot_claims.add(slot)
                                setattr(cancel, "_strata_slot", slot)
                                if session_id:
                                    setattr(cancel, "_strata_session_id", session_id)
                                if admit_wait:
                                    admit_wait = False
                                    self.admitting = max(0, self.admitting - 1)
                                    if PAR_COUNTERS:                # STRATA_PAR_COUNTERS=1: time spent waiting for a free slot
                                        self.par_counters["queued"] += 1
                                        self.par_counters["queue_wait_s"] += time.monotonic() - admit_since
                                break
                            if not admit_wait:          # #1603: counted while it waits for a slot (it holds no
                                admit_wait, admit_since = True, time.monotonic()   # control lines then)
                                self.admitting += 1
                        if holding:
                            if arrival is not None:
                                with self.slot_cv:
                                    self.__dict__.setdefault("_slot_waiters", {})[cancel] = [len(prompt), arrival, True, None, cancel, False]
                            self._release_control()
                            holding = False
                        with self.slot_cv:
                            if self.pick_slot(prompt, session_id=session_id, allow_lease_steal=allow_steal, **({'patience_until': patience} if (patience is not None and getattr(self.pick_slot, '__func__', None) is StrataEngine.pick_slot) else {})) is None:
                                if (ENGINE_STALL_S or 0) > 0 and time.monotonic() - admit_since >= ENGINE_STALL_S:
                                    # the stall check of #1317 only watches a request on the control lines; one
                                    # waiting here is covered by looking for a slot nobody owns, and by saying so
                                    if not admit_said:
                                        admit_said = True
                                        busy = [b for b, v in enumerate(self.slot_busy) if v]
                                        print(f"[strata] parallel: a request has waited {time.monotonic() - admit_since:.0f} s "
                                              f"for a free slot (busy: {busy}, in use: {sorted(self.slot_claims)}, "
                                              f"ending: {sorted(self.slot_releasing)}) (issue #1603)", flush=True)
                                self._reap_orphan_slots()
                            if self.pick_slot(prompt, session_id=session_id, allow_lease_steal=allow_steal, **({'patience_until': patience} if (patience is not None and getattr(self.pick_slot, '__func__', None) is StrataEngine.pick_slot) else {})) is None:
                                wait_remaining = deadline - time.monotonic() if deadline is not None else 1.0
                                wait_cap = 0.02 if (strict_lease and not allow_steal) else 1.0
                                self.slot_cv.wait(timeout=min(wait_cap, max(0, wait_remaining)))
                        if cancel.is_set():
                            with self.slot_cv:
                                sw = self.__dict__.get("_slot_waiters")
                                if sw is not None and sw.pop(cancel, None) is not None:
                                    self.slot_cv.notify_all()
                            return
                        if not holding:
                            eff_plen = self._estimate_uncached_len(prompt, session_id=session_id)
                            ok = yield from self._take_control(cancel, eff_plen, new=(arrival is not None), arrival=arrival)
                            if not ok:
                                with self.slot_cv:
                                    sw = self.__dict__.get("_slot_waiters")
                                    if sw is not None and sw.pop(cancel, None) is not None:
                                        self.slot_cv.notify_all()
                                return
                            holding, born = True, self.gen
                            lines_q, sq = getattr(self, "lines", None), getattr(self, "slot_q", None)   # (a slot is claimed below, on this engine)
                if self._yielded is not None:           # it gave way: the others waiting then go first
                    self._set_slot_held(slot, list(prompt[:self._yielded[1]]))
                    yielded_unsealed = True
                    self._yielded = None
                    yields += 1
                    self._release_control()
                    holding = False
                    with self.slot_cv:
                        epoch = self.ctl_epoch
                    eff_plen = self._estimate_uncached_len(prompt, session_id=session_id)
                    ok = yield from self._take_control(cancel, eff_plen, after_epoch=epoch)
                    if not ok:
                        return
                    if self.gen != born:                    # #4451: the slot it holds was the old engine's
                        holding = True
                        raise EngineDied("the engine restarted while this request waited for it; it was not completed")
                    holding, born = True, self.gen                  # (the engine it now has the control lines of)
                if not in_cohort:
                    while not sq[slot].empty():
                        sq[slot].get_nowait()
                    pf = self.pen_from_key(orig_len, len(prompt))
                    sr = " slot_read=1" if self.slot_read else ""    # (the engine may answer without a token: adm_from)
                    head = (f"BGENI {slot} {left}{leg_keys()}{pf} {embeddings}" if embeddings
                            else f"BGEN {slot} {left}{leg_keys()}{pf}{sr}")
                    live = {"slot": slot, "request_id": getattr(cancel, "_strata_request_id", None),
                            "state": "reading", "prompt_tokens": len(prompt), "prompt_read": 0, "generated": 0,
                            "started": began, "first_token": None,
                            "max_tokens": int(max_new) if max_new else None}
                    deadline = getattr(cancel, "_strata_queue_deadline", None)
                    if deadline is not None and time.monotonic() >= deadline:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    self.slot_live[slot] = live
                    setattr(cancel, "_strata_held_count", len(prompt))
                    self._last_done = None                  # (#879: this admission's DONE decides below)
                    if COALESCE_PREFILL > 1 and not embeddings:
                        self._coalesce(cancel, prompt, eff_plen)
                    held_snap = list(self.slot_held[slot]) if self.slot_held[slot] else []
                    can_delta = (
                        not embeddings
                        and os.environ.get("STRATA_BINARY_IPC", "0") == "1"
                        and os.environ.get("STRATA_IPC_DELTA", "0") == "1"
                        and array.array("i").itemsize == 4
                        and len(held_snap) > 0
                        and len(prompt) > len(held_snap)
                        and _prefix_eq_zero_copy(prompt, held_snap, len(held_snap))
                    )
                    delta_prev_len = 0
                    delta_prev_crc = None
                    if can_delta:
                        h = self._get_slot_held_crc(slot, held_snap)
                        delta_prev_len = len(held_snap)
                        delta_prev_crc = h
                        nvme_opts = self._nvme_ipc_opts(cancel, is_badmit=False, include_base_save=False, include_base_clone=False)
                        dhead = head.replace("BGEN ", "BGEND ", 1) + nvme_opts + f" pfx={len(held_snap)} pfx_hash={h:08x}"
                        _dsrc = _select_bin_ids(prompt, cancel)
                        _delta_ids = memoryview(_dsrc)[len(held_snap):] if (isinstance(_dsrc, array.array) and _dsrc.typecode == "i") else prompt[len(held_snap):]
                        self._send_bin(dhead, _delta_ids)
                    elif not embeddings and (os.environ.get("STRATA_BINARY_IPC", "0") == "1" or _bin_token_ipc_enabled()) and array.array("i").itemsize == 4:
                        nvme_opts = self._nvme_ipc_opts(cancel, is_badmit=False, include_base_save=True)
                        self._send_bin(head.replace("BGEN ", "BGENB ", 1) + nvme_opts, _select_bin_ids(prompt, cancel))
                    elif embeddings and _bin_token_ipc_enabled() and sys.byteorder == "little" and array.array("i").itemsize == 4:
                        nvme_opts = self._nvme_ipc_opts(cancel, is_badmit=False, include_base_save=True)
                        head_i = f"BGENI {slot} {left}{leg_keys()}{pf}{nvme_opts} {embeddings}"
                        self._send_bin(head_i, _select_bin_ids(prompt, cancel))
                    elif embeddings:
                        nvme_opts = self._nvme_ipc_opts(cancel, is_badmit=False, include_base_save=True)
                        head_i = f"BGENI {slot} {left}{leg_keys()}{pf}{nvme_opts} {embeddings}"
                        self._send(f"{head_i} {','.join(str(int(t)) for t in prompt)}")
                    else:
                        nvme_opts = self._nvme_ipc_opts(cancel, is_badmit=False, include_base_save=True)
                        self._send(f"{head}{nvme_opts} {','.join(str(int(t)) for t in prompt)}")
                    if deadline is not None:
                        cancel._strata_queue_deadline = None
                    started = getattr(cancel, "_strata_queue_started", None)
                    if started is not None:
                        started()
                    if not getattr(cancel, "_strata_ephemeral", False):
                        self._tier2_on_slot_overwrite(
                            slot,
                            held_snap,
                            getattr(cancel, "_strata_nvme_key", None) or session_id,
                        )
                    self._set_slot_held(slot, [])           # the admission overwrites what the slot held
                    if getattr(self, "inkling_engine", False):
                        sp_s = self._ensure_slot_prompt(slot)
                        if not (" ckpt=0" in keys0 and self.inkling_keep_chats() and _prefix_eq_zero_copy(prompt, sp_s[slot], len(sp_s[slot]))):
                            sp_s[slot] = list(prompt)
                    adm_from = len(out)                     # (the admission's own token comes after these)
                    admission_pending, admission_before = True, self.last
                    phase = "admit"
                    self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                    self._ctl_erred = False
                    asked = False

                    def ask():        # as give_way above, for the slot this admission reads into
                        nonlocal asked
                        if (not asked and not embeddings and
                                yields < self._yield_cap_for(init_eff_plen or eff_plen) and
                                self._shorter_waiting(max(1, eff_plen - (self.progress[0] if self.progress else 0)))):
                            self._send_for(born, f"BYIELD {slot}")
                            asked = True

                    def note_progress():
                        # the terminal layer's live prompt counter (the batch admission path)
                        if self.progress and live["state"] == "reading":
                            live["prompt_read"] = self.progress[0]
                    try:
                        for x in self._control(cancel, pending.append, on_quiet=lambda: (ask(), note_progress()),
                                               want_lp=want_lp, **({"lines_q": lines_q} if lines_q is not None else {})):
                            while pending:
                                t = pending.pop(0)
                                out.append(t)
                                yield t
                            if x is None:
                                ask()
                                note_progress()
                                yield None
                    except ValueError as e:
                        if can_delta and "BGEND_MISMATCH" in str(e):
                            self._ctl_erred = False
                            self._send_bin(head.replace("BGEN ", "BGENB ", 1), prompt)
                            try:
                                for x in self._control(cancel, pending.append, on_quiet=lambda: (ask(), note_progress()),
                                                       want_lp=want_lp, **({"lines_q": lines_q} if lines_q is not None else {})):
                                    while pending:
                                        t = pending.pop(0)
                                        out.append(t)
                                        yield t
                                    if x is None:
                                        ask()
                                        note_progress()
                                        yield None
                                e = None
                            except ValueError as e2:
                                e = e2
                        if e is not None:
                            if not (self._ctl_erred and str(e).startswith("BGEN:") and left >= 1 and not cancel.is_set()):
                                raise
                            refused += 1
                            print(f"[strata] parallel: the engine refused slot {slot} ({e}); trying another slot "
                                  f"({refused}/{self.BGEN_REFUSALS_MAX}) (issue #1994)", flush=True)
                            if refused > self.BGEN_REFUSALS_MAX:
                                raise GpuBusy("the engine's batch slots are not free right now; try again in a moment",
                                          retry_after=5) from e
                            self.slot_live[slot] = None
                            self._set_slot_held(slot, [])
                            self._notify_slot_live_changed()
                            phase = "none"
                            self._ctl_erred = False
                            self._park_slot(slot)
                            slot = None
                            continue
                    cont = bool(self._ctl_result and self._ctl_result[1])
                    admission_pending = cont
                    phase = "slot" if cont else "none"
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if not cont and self._done_finish() == "nonfinite":   # #879
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    if not cont:
                        self._raise_if_closed_under(self._done_finish(), cancel)   # #6055
                    if not cont and self._yielded is not None and self._yielded[0] == slot:
                        yielded_unsealed = True
                        if not cancel.is_set():
                            yielded_legs.append(self.last)
                            continue                            # gave way: again once the shorter request is in
                        self._yielded = None
                        self._release_base_singleflight(self, cancel)
                        break
                    yielded_unsealed = False
                    self._release_base_singleflight(self, cancel)
                    break
                else:
                    # The leader wrote this member's BGBD and drained its BADM.  Enter directly at
                    # phase="slot"; this thread never touches ctl or the shared control lines.
                    delta_prev_len = admit_ticket.delta_prev_len
                    delta_prev_crc = admit_ticket.delta_prev_crc
                    adm_from = len(out)
                    admission_pending = True
                    phase = "slot"
                    self._ctl_mode, self._ctl_result, self._yielded = "batch", (0, True), None
                    self._ctl_erred = False
                    cont = True
                    live = {"slot": slot, "request_id": getattr(cancel, "_strata_request_id", None),
                            "state": "reading", "prompt_tokens": len(prompt), "prompt_read": 0,
                            "generated": 0, "started": time.time(), "first_token": None,
                            "max_tokens": int(max_new) if max_new else None}
                    self.slot_live[slot] = live
                    admission_before = self.last
                    if getattr(admit_ticket, "admit_done", None) is not None:
                        self.last = dict(admit_ticket.admit_done)
                    deadline = getattr(cancel, "_strata_queue_deadline", None)
                    if deadline is not None:
                        cancel._strata_queue_deadline = None
                    started = getattr(cancel, "_strata_queue_started", None)
                    if started is not None:
                        started()
                    break
            if holding:
                self._release_control()
                holding = False
            if not cont:
                return
            # slot_read: a turn read in the slot itself has no admission token - the slot's first BT is the reply's first
            adm_tok = len(out) > adm_from
            live.update(state="decoding" if adm_tok else "reading", first_token=(first_at or time.time()) if adm_tok else None,
                        generated=len(out))
            if adm_tok:
                self._notify_slot_live_changed()
            gen0 = len(out) - 1 if adm_tok else len(out)   # the admission's own token: the slot feeds it first
            going_solo = False
            pending_lines.clear()
            while True:
                if pending_lines:
                    line = pending_lines.pop(0)
                else:
                    try:
                        line = sq[slot].get(timeout=10.0)
                    except queue.Empty:
                        if self.gen != born:                # #4451: the engine it was admitted on is gone (and so is its slot)
                            phase = "none"
                            raise EngineDied("the engine restarted while this request was running; it was not completed")
                        if cancel.is_set() and not stop_sent:
                            self._send_for(born, f"BSTOP {slot}")
                            stop_sent = True
                        yield None
                        continue
                if line is None:
                    phase = "none"
                    raise self._engine_died()
                if line.startswith("BT "):
                    t = int(line.split()[2])
                    out.append(t)
                    live["generated"] = len(out)
                    if live["first_token"] is None:
                        live.update(state="decoding", first_token=first_at or time.time())
                        self._notify_slot_live_changed()
                    if cancel.is_set():
                        if not stop_sent:
                            self._send_for(born, f"BSTOP {slot}")
                            stop_sent = True
                        continue
                    burst_tokens = [t]
                    for _ in range(32):
                        try:
                            nxt = sq[slot].get_nowait()
                        except queue.Empty:
                            break
                        if nxt is not None and nxt.startswith("BT "):
                            nt = int(nxt.split()[2])
                            out.append(nt)
                            live["generated"] = len(out)
                            burst_tokens.append(nt)
                        else:
                            pending_lines.append(nxt)
                            break
                    for idx, bt in enumerate(burst_tokens):
                        if cancel.is_set():
                            cancel._strata_burst_pending = False
                            if not stop_sent:
                                self._send_for(born, f"BSTOP {slot}")
                                stop_sent = True
                            break
                        cancel._strata_burst_pending = (idx + 1 < len(burst_tokens))
                        yield bt
                    cancel._strata_burst_pending = False
                    if cancel.is_set():
                        continue
                    if not going_solo and not stop_sent and self._may_go_solo(int(max_new) - len(out), solo_again,
                                                                              embeddings, session_id=session_id,
                                                                              session_has_lease=session_has_lease):
                        self._send_for(born, f"BSTOP {slot}")   # alone now: on with the drafts (below)
                        going_solo = True
                elif line.startswith("BDONE "):
                    phase = "none"
                    f = line.split()
                    self._apply_bdone(f)
                    admission_pending = False
                    # what the slot's sessions hold now: the prompt and every token fed (all but the last one)
                    new_held = list(prompt) + out[gen0:-1] if len(out) > gen0 else []
                    self._set_slot_held(slot, new_held, prev_len=delta_prev_len, prev_crc=delta_prev_crc)
                    if f[3:4] == ["nonfinite"]:              # #879: the engine dropped the slot's state
                        self._set_slot_held(slot, [])
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    self._raise_if_closed_under(f[3] if len(f) > 3 else None, cancel)   # #6055
                    if (going_solo and f[3:4] == ["cancel"] and not cancel.is_set() and len(out) < int(max_new)
                            and not (out and out[-1] in self.batch_eos_ids)):
                        # the solo path continues it: the engine copies the slot's sessions back (all but the
                        # last token are in them) and decodes with MTP drafts again
                        carry_leg(carry, self.last)         # #1869: the solo path's DONE replaces these figures
                        self.slot_live[slot] = None
                        self.slot_used[slot] = time.time()
                        with self.slot_cv:
                            self.slot_busy[slot] = False
                            self.slot_claims.discard(slot)
                            self._schedule_and_wake_next_locked()
                            if getattr(self, "_admit_tickets", None):
                                self.slot_cv.notify_all()
                        slot, gen0 = None, None
                        if reused0 is None:
                            reused0 = (self.last or {}).get("reused")
                        prompt, left = list(ids) + out, int(max_new) - len(out)
                        solo_again += 1
                        btrace("back to the solo path")
                        break
                    return
    finally:
        self._release_base_singleflight(self, cancel, ok=False)
        cancel._strata_admit_ticket = None      # no cohort ticket may outlive its leg
        # a consumer that left early (or an error): keep the engine and this server in step
        btrace("finally phase", phase, "slot", slot, "holding", holding)
        undrained = None                            # the line this request's exchange still owes, from an engine that runs
        try:
            if phase in ("solo", "admit") and (self.gen != born or not self.alive()):
                phase = "none"                      # #1012: its engine is gone: nothing to stop or drain
            if phase in ("solo", "admit") and self._ctl_erred:
                phase = "none"                      # #1059: it ended on the engine's ERR: no DONE to wait 300 s for
            if phase == "solo":
                self._send_for(born, "STOP")
                if self._drain_control("DONE", born=born, lines_q=lines_q) is None and self.gen == born and self.alive():
                    undrained = "DONE"
            elif phase == "admit":
                if len(out) == adm_from:            # still reading the prompt (no admission token yet): abort the read
                    self._send_for(born, "STOP")
                line = self._drain_control("BADM", born=born, lines_q=lines_q)
                if line and line.startswith("BADM "):
                    admission_pending = line.split()[2:3] == ["1"]
                if line and line.startswith("BADM ") and line.split()[2:3] == ["1"]:
                    phase = "slot"
                elif line is None and self.gen == born and self.alive():
                    undrained = "BADM"
        except EngineDied:
            pass
        handed = False
        if undrained is not None:
            # #4451: the engine has not said it is done with this request; whatever it prints later must not be read
            # by the next one.  The control lines (and the admission's slot) stay quarantined until it does.
            self._quarantine_control(undrained, born, lines_q, slot if undrained == "BADM" else None, holding)
            holding, handed = False, True
        cancel._strata_burst_pending = False
        bdone_in = False
        bdone_nonfinite = False
        pending_bd = next((x for x in pending_lines if isinstance(x, str) and x.startswith("BDONE ")), None)
        pending_dead = any(x is None for x in pending_lines)
        same = (self.gen == born)
        if phase == "slot" and slot is not None and pending_bd is not None and same:
            f = pending_bd.split()
            self._apply_bdone(f)
            admission_pending = False
            bdone_in = True
            bdone_nonfinite = (f[3:4] == ["nonfinite"])
        elif phase == "slot" and slot is not None and pending_dead:
            phase = "none"
        elif phase == "slot" and slot is not None and out and out[-1] in self.batch_eos_ids and self.gen == born:
            bd = self._bdone_after_eos(slot, q=sq[slot])    # (#1869) the slot's figures, not the admission's
            if bd is not None:
                self._apply_bdone(bd.split())
                admission_pending = False
                bdone_in = True
        ended_on_yield = bool(yielded_legs and self.last is yielded_legs[-1])
        if admission_pending and isinstance(self.last, dict) and (self.last is not admission_before or carry):
            # A background drain owns the rest. The admission's one token and time are not this request's totals.
            self.last = {**self.last, "generated": None, "decode_ms": None}
        if reused0 is not None and isinstance(self.last, dict):
            self.last = {**self.last, "reused": reused0}
        if carry and isinstance(self.last, dict):
            self.last = add_carry(carry, self.last)
        earlier_reads = yielded_legs[:-1] if ended_on_yield else yielded_legs
        if earlier_reads and isinstance(self.last, dict):
            self.last = prefill_leg_stats(earlier_reads, self.last, len(ids))
        if holding:
            self._release_control()
        if admit_wait:
            with self.slot_cv:
                self.admitting = max(0, self.admitting - 1)
        # #4451 / #5657: capture this generation's slot tables before checking self.gen == born, after the drains and
        # waits above (a restart advances self.gen before replacing these objects for the new engine's requests)
        busy, claims, held, used, live_slots = (
            self.slot_busy, self.slot_claims, self.slot_held, self.slot_used, self.slot_live,
        )
        same = self.gen == born
        if solo_leg is not None and same and solo_leg[2] == self.gen and slot != 0 and len(held):
            # Inkling: slot 0 holds the solo leg's session: its prompt and every token fed (all but the last).  The next turn of
            # this conversation (or its own continuation in a slot) finds it there; a short request that continues nothing is
            # sent elsewhere (_inkling_route).  Written here, not after the leg: a client that stops at the stop token closes
            # this generator at its last yield.
            solo_tokens = (solo_leg[0] + out[solo_leg[1]:-1]) if len(out) > solo_leg[1] else []
            if self.slot_held is held:
                self._set_slot_held(0, solo_tokens)
            else:
                held[0] = solo_tokens
                if _sched_fair_max_cold_on():
                    self._bump_sched_cache_epoch(wake=True)
            used[0] = time.time()
        if reserved is not None and same and reserved < len(busy):
            with self.slot_cv:
                busy[reserved] = False
                claims.discard(reserved)
                self._schedule_and_wake_next_locked()
                self.slot_cv.notify_all()
        if slot is not None and same and not handed and slot < len(busy):
            live_slots[slot] = None
            used[slot] = time.time()
            if phase == "slot" and bdone_in:
                stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                self._set_slot_held(slot, [] if bdone_nonfinite else (stream[:-1] if stream else []),
                                    prev_len=delta_prev_len, prev_crc=delta_prev_crc)
                with self.slot_cv:
                    busy[slot] = False
                    claims.discard(slot)
                    self._schedule_and_wake_next_locked()
                    self.slot_cv.notify_all()
            elif phase == "slot" and self.alive():
                self._set_slot_held(slot, [])
                stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                self._release_slot_when_done(slot, stream, born)    # freed at its BDONE
            else:
                if yielded_unsealed and self._adaptive_byield_enabled():
                    # Opt-in adaptive BYIELD mid-yield abort hygiene: drop unsealed partial prefix state (no sealed checkpoint).
                    self._set_slot_held(slot, [])
                    sp_s = self._ensure_slot_prompt(slot)
                    sp_s[slot] = []
                    if self._yielded is not None and self._yielded[0] == slot:
                        self._yielded = None
                with self.slot_cv:
                    busy[slot] = False
                    claims.discard(slot)
                    self._schedule_and_wake_next_locked()
                    self.slot_cv.notify_all()


def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
    """Yields token ids, and None as a heartbeat every 10 s while the engine is quiet (reading a long prompt):
    the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a client that
    has gone.  A consumer that stops early (or `cancel`) makes the engine STOP, so it does not run to max_new."""
    if not self.alive():
        raise EngineDied("the engine is unavailable; this request was not sent")
    bias_api.validate_request(sampling or {}, self, None)
    refuse_for_split(self, sampling or {})
    if getattr(self, "batch", 0):
        yield from self.generate_batched(ids, max_new, sampling, cancel, embeddings)
        return
    self.progress, self.progress_ms, self.reused = None, 0, 0
    self.prefill_tok_s_mean = None
    self.stat = {}                   # Ling-3.2-Air: this request's STAT line (before its DONE)
    lines_q, stop_line = self.lines, "STOP\n"
    proc0 = self.proc                # the engine this request runs on (#5573: its STOP goes to it, never to a successor)
    # logprobs: the engine writes "LP <logprob> [id:logprob ...]" right after each "T <id>" (the same
    # flush), read here before the token is yielded, so whoever takes the token finds its line in
    # lp_lines.  Not asked for = the deque stays empty and nothing on this path changes.
    want_lp = top_logprobs(sampling or {}) is not None
    self.lp_lines = LPLines(cancel)
    carry = NO_LINE                  # a line read for a token's LP line, held until it is used
    # an image request takes the same sampling keys as text (#75: it used to decode greedily whatever was asked)
    self._pre_admit_nvme(list(ids), cancel)
    nvme_opts = self._nvme_ipc_opts(cancel, is_badmit=False, include_base_save=True)
    if self.sampling_keys is StrataEngine.sampling_keys:
        _skeys = self.sampling_keys(sampling or {}, hy4=getattr(self, 'hy4_engine', False), inkling=getattr(self, 'inkling_engine', False), ling32=getattr(self, 'ling32_engine', False), split=getattr(self, 'split_engine', False), nemochonk=getattr(self, 'nemochonk_engine', False))
    else:
        _skeys = self.sampling_keys(sampling or {})
    head = f"GENI {int(max_new)}{_skeys}{nvme_opts} {embeddings}" if embeddings else f"GEN {int(max_new)}{_skeys}{nvme_opts}"
    if prefill_only:                                 # split serving (serve/split.py): read the prompt, make no token
        if embeddings or int(max_new) != 0:
            raise ValueError("prefill_only is a text prompt and max_new 0")
        head = "GEN 0 prefill=1"
    line = f"{head} {','.join(str(int(t)) for t in ids)}\n"   # (a bad id stays the request's own ValueError)
    try:
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
    except (OSError, ValueError, AttributeError, EngineDied):   # the pipe is gone: the engine died (not the client)
        if getattr(self, "closing", False):         # #6055: or close() closed it (a write then raises ValueError)
            raise EngineClosing("this instance is draining; retry against the next instance") from None
        raise self._engine_died(proc0) from None
    done = False
    # #481: how long the engine may stay silent from here.  Until the first line: the request's first prompt
    # chunk at the slowest prompt reading on top of silence_s; a PP line resets it to its own chunk's time.
    silence = float(self.silence_s or 0)
    allow = silence + min(len(ids), PP_CHUNK_MAX) / PP_FLOOR_TOK_S if silence > 0 else 0.0
    picture_s, self.picture_allow_s = float(getattr(self, "picture_allow_s", 0.0) or 0.0), 0.0    # #7043: the CPU picture reader's time, this request only
    if allow > 0 and picture_s > allow:
        allow = picture_s                          # (a larger engine_silence_s of the person's stays: it is already above)
    heard, read_to = time.monotonic(), 0
    beat = heard
    stall_s = ENGINE_STALL_S or 0.0
    stall_state: dict = {}
    try:
        while True:
            wait = 10.0
            if allow > 0:
                wait = min(wait, allow - (time.monotonic() - heard))
                if wait <= 0:
                    done = True                       # no STOP and no drain: nothing is listening
                    raise self._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s during "
                                       "the request")
            try:
                if carry is not NO_LINE:              # the line read after a token for its LP line
                    line, carry = carry, NO_LINE
                else:
                    line = lines_q.get(timeout=min(wait, 0.5))
            except queue.Empty:
                if cancel.is_set():
                    return
                if stall_s > 0:
                    try:
                        self._stall_check(heard, stall_state, stall_s)
                    except EngineSilent:
                        done = True                   # as above: nothing is listening
                        raise
                if allow > 0 and time.monotonic() - heard >= allow:
                    continue                          # enforce the expired deadline before another heartbeat
                if time.monotonic() - beat >= 10.0:
                    beat = time.monotonic()
                    yield None                        # polling cancellation does not add HTTP heartbeats
                continue
            if line is None:
                done = True
                raise self._engine_died(proc0)
            heard = time.monotonic()                  # any line is output: T, PP, RESUME, INFO ...
            beat = heard
            if stall_state:
                stall_state.clear()
            if line.startswith("T "):
                self._release_base_singleflight(self, cancel)
                allow = silence
                if cancel.is_set():
                    return
                t = int(line[2:])
                if want_lp:
                    # the engine writes the token and its `LP` line in one flush, so the line is
                    # here now; an engine without logprobs leaves the next line a normal one
                    try:
                        carry = lines_q.get(timeout=0.5)
                    except queue.Empty:
                        carry = NO_LINE
                    if isinstance(carry, str) and carry.startswith("LP "):
                        self.lp_lines.append((t, carry))
                        carry = NO_LINE
                yield t
            elif line.startswith("PP "):
                f = line.split()
                if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                    self.progress = (int(f[1]), int(f[2]))             # prompt progress, one per chunk: also a heartbeat (the
                    self.progress_ms = float(f[3]) if len(f) >= 4 else 0.0
                    self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                    if cancel is not None and _cache_telemetry_on() and self.progress_ms > 0:
                        setattr(cancel, "_strata_live_prompt_ms", self.progress_ms)
                    rate, chunk = self.prefill_tok_s_mean or 0.0, int(f[1]) - read_to
                    read_to = int(f[1])
                    if silence > 0 and rate > 0 and chunk > 0:   # #481: the next chunk, as long as this one
                        allow = max(silence, PP_SLACK * chunk / rate)
                if cancel.is_set():                   # lines reset the 10 s wait, so without this a long prompt
                    return                            # would send no keep-alives at all)
                yield None
            elif line.startswith("RESUME "):          # the reused tokens: the first chunk starts after them
                try:
                    read_to = self.reused = int(line.split()[1])
                    if cancel is not None and _cache_telemetry_on():
                        setattr(cancel, "_strata_live_reused", self.reused)
                except (IndexError, ValueError):
                    pass
            elif line.startswith("STAT "):             # Ling-3.2-Air: the lookahead hit rate, bytes per token, tok/s of the request (ling32_kind.parse_stat)
                self.stat = ling32_kind.parse_stat(line)
            elif line.startswith("DONE"):
                self._release_base_singleflight(self, cancel)
                self._parse_done(line)
                done = True
                if self.last.get("finish") == "nonfinite":   # #879
                    raise EngineNonFinite("the engine's logits became non-finite (#879)")
                self._raise_if_closed_under(self.last.get("finish"), cancel)
                return
            elif line.startswith("ERR"):
                done = True
                self._raise_if_fatal_gpu(line)
                self._swallow_trailing_done(lines_q)  # an engine that ended the request on ERR may still print its DONE
                raise ValueError(line[4:].strip())
    finally:
        self._release_base_singleflight(self, cancel, ok=done)
        if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
            # the engine can be ended or restarted on another thread meanwhile: Engine.close() closes stdin (a
            # write then raises ValueError) before it clears `proc` (None then) - the STOP has nobody to reach, and
            # the request's own outcome must not be replaced by that error
            proc = self.proc
            if proc is not proc0:        # #5573: a restart replaced the engine; a STOP would end its successor's request
                proc = None
            if self.can_stop and proc is not None:
                try:
                    proc.stdin.write(stop_line)
                    proc.stdin.flush()
                except (OSError, ValueError):
                    pass
            # #481: never an untimed wait here - it holds the request FIFO, and an engine that lost step never
            # answers.  An engine that honours STOP gets the current allowance in all (a STOP during a prompt
            # chunk is seen after it); an older one runs on to max_new, so each line only has to come in time.
            heard = time.monotonic()
            while True:
                left = allow - (time.monotonic() - heard) if allow > 0 else None
                try:
                    if carry is not NO_LINE:          # read already, after the last token
                        line, carry = carry, NO_LINE
                    elif left is not None and left <= 0:
                        raise queue.Empty
                    else:
                        line = lines_q.get(timeout=left)
                except queue.Empty:
                    raise self._silent("the engine did not finish the request after it was stopped (STOP) "
                                       f"within {allow:.0f} s") from None
                if line is None or line.startswith("ERR"):
                    break
                if line.startswith("STAT "):
                    self.stat = ling32_kind.parse_stat(line)
                if line.startswith("DONE"):
                    self._parse_done(line)
                    break
                if not self.can_stop:
                    heard = time.monotonic()


def close(self, deadline: float | None = None):
    """End the engine process: STOP + QUIT first (the engine frees its memory itself - unpinning tens of GB can take
    a while; ENGINE_QUIT_WAIT_S), then terminate (ENGINE_TERM_WAIT_S), then kill (ENGINE_KILL_WAIT_S).  Raises
    EngineStuck when it still runs after all three."""
    if self.proc is None:
        return
    eff_deadline = deadline if deadline is not None else (time.monotonic() + 105.0)
    wlock = getattr(self, "wlock", None)

    def _stdin_send(payload: str | None, *, close_stdin: bool = False) -> None:
        stdin_obj = getattr(self.proc, "stdin", None)
        if stdin_obj is None:
            return
        if wlock is not None:
            with wlock:
                if payload is not None:
                    stdin_obj.write(payload)
                    stdin_obj.flush()
                if close_stdin:
                    stdin_obj.close()
        else:
            if payload is not None:
                stdin_obj.write(payload)
                stdin_obj.flush()
            if close_stdin:
                stdin_obj.close()

    try:
        if self.proc.poll() is None:
            try:
                # STOP first: a request still running ends at its next step instead of being waited for (the
                # engine reads stdin on its own thread; QUIT behind a long answer would sit in its queue).
                # #6055: marked first, so that request fails (EngineClosing) instead of ending as a reply
                self.closing = True
                pump = getattr(self, "pump", None)
                quit_env = os.environ.get("STRATA_ENGINE_QUIT_WAIT_S", "").strip()
                if quit_env.isdigit():
                    quit_wait = max(1, int(quit_env))
                elif _nvme_env_flag("STRATA_NVME_PERSIST", "0") and ENGINE_QUIT_WAIT_S == 20:
                    quit_wait = 30
                else:
                    quit_wait = ENGINE_QUIT_WAIT_S
                term_reserve = float(ENGINE_TERM_WAIT_S)
                quit_reserve = min(float(quit_wait), 30.0)
                can_flush_nvme = (
                    _nvme_env_flag("STRATA_NVME_PERSIST", "0")
                    and getattr(self, "nvme_lines", None) is not None
                    and not getattr(self, "ended", False)
                    and ((pump is not None and pump.is_alive()) or "_send" in getattr(self, "__dict__", {}))
                )
                if can_flush_nvme:
                    try:
                        _stdin_send("STOP\n")
                    except (OSError, AttributeError, ValueError):
                        pass
                    try:
                        # Phase 2: Pure host-RAM sequential NVMe flush bounded inside TimeoutStopSec=120
                        # (reserving >= quit_wait + ENGINE_TERM_WAIT_S inside the shared 105s shutdown budget).
                        rem_for_flush = max(1.0, (eff_deadline - time.monotonic()) - quit_reserve - term_reserve)
                        cfg_flush = max(1.0, float(_nvme_env_int("STRATA_NVME_SHUTDOWN_FLUSH_TIMEOUT_S", 90)))
                        flush_timeout = min(100.0, cfg_flush, rem_for_flush)
                        self._nvme_ipc("NVME_FLUSH_ALL", timeout=flush_timeout)
                    except Exception:
                        pass
                    _stdin_send("QUIT\n", close_stdin=True)
                else:
                    _stdin_send("STOP\nQUIT\n", close_stdin=True)
                # Phase 3: PID wait only (never poll NVML/nvidia-smi while multi-GPU CUDA exits).
                rem_for_quit = max(1.0, (eff_deadline - time.monotonic()) - term_reserve)
                eff_quit_wait = min(float(quit_wait), rem_for_quit)
                self.proc.wait(timeout=eff_quit_wait)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self.proc.terminate()
                rem_for_term = max(1.0, eff_deadline - time.monotonic())
                self.proc.wait(timeout=min(float(ENGINE_TERM_WAIT_S), rem_for_term))
    except subprocess.TimeoutExpired:
        self.proc.kill()
        try:
            self.proc.wait(timeout=ENGINE_KILL_WAIT_S)
        except subprocess.TimeoutExpired:
            raise EngineStuck("Strata is still releasing GPU/RAM; retry unloading after it exits") from None
    except OSError:
        pass
    finally:
        if self.proc.poll() is not None:
            self._last_exit_code = getattr(self.proc, "returncode", None)
            if self.pump is not None and self.pump.ident is not None:   # a restart can stop before starting it
                self.pump.join(timeout=2)
            try:
                self.proc.stdin.close()             # buffered data may flush again after the engine has exited
            except OSError:
                pass
            self.proc.stdout.close()
            if self.log not in (None, subprocess.DEVNULL):
                self.log.close()
            self.proc = None
            self.ended = True
            self.progress, self.last = None, {}
            self.progress_ms, self.reused = 0, 0


def encode_bytes_to(self, data: bytes, img_name: str, out_name: str) -> int:
    """Encode already-normalized image bytes under this worker's lock into `self.dir / out_name`."""
    with self.lock:
        if self._ensure_dir() and self.alive():
            self.restart()
        if self.proc is None or self.proc.stdin is None:
            raise ValueError("the picture reader is not running")
        img, out = self.dir / img_name, self.dir / out_name
        img.write_bytes(data)
        try:
            self.proc.stdin.write(f"ENC {img.name} {out.name}\n")      # relative to the encoder's cwd (#480)
            self.proc.stdin.flush()
            try:
                line = self._readline(VISION_ENCODE_S, "the image could not be read").strip()
                if line.startswith("ERR cannot read the image"):
                    converted = self.normalize(data, force=True)
                    if converted != data:
                        img.write_bytes(converted)
                        self.proc.stdin.write(f"ENC {img.name} {out.name}\n")
                        self.proc.stdin.flush()
                        line = self._readline(VISION_ENCODE_S, "the image could not be read").strip()
            except RuntimeError as e:                 # silent for VISION_ENCODE_S: the encoder was ended (#1317)
                self.stopped = True                   # alive() is False, so the next request starts it again
                raise ValueError(str(e)) from None
        finally:                                                   # #352: also when the encoder's pipe is gone
            img.unlink(missing_ok=True)
        if not line.startswith("OK"):
            raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                 "the vision encoder stopped"))
        tokens = int(line.split()[1])
        self.warn_if_over_limit(tokens)
        return tokens


def _slot_agree(self, b: int, prompt: list[int], agreed: dict) -> int:
    """How many leading tokens slot b's held stream and the prompt share."""
    if b not in agreed:
        h = self.slot_held[b]
        if _fast_binary_prefix_on() or (isinstance(prompt, array.array) and prompt.typecode == "i"):
            mv_h = self._get_slot_held_mv(b, h)
            agreed[b] = _lcp_len_zero_copy(h, prompt, mv_a=mv_h)
        else:
            lo, hi = 0, min(len(h), len(prompt))
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if h[:mid] == prompt[:mid]:
                    lo = mid
                else:
                    hi = mid - 1
            agreed[b] = lo
    return agreed[b]


def _slot_prefix(self, b: int, prompt: list[int], agreed: dict) -> int:
    """What of `prompt` slot b's cache serves (the caller holds slot_cv)."""
    h = self.slot_held[b]
    if not h:
        return 0
    if len(h) < len(prompt) and _prefix_eq_zero_copy(prompt, h, len(h)):
        return len(h)
    if getattr(self, "inkling_engine", False):
        ck = self.slot_prompt[b]
        n = inkling_dialect.ckpt_position(ck, getattr(self, "tail_role_token", -1))
        if n >= 1 and len(prompt) > n and _prefix_eq_zero_copy(prompt, ck, n):
            return n
        return 0
    if self.TURN_ID not in h:
        return 0
    lo = self._slot_agree(b, prompt, agreed)
    last = len(h) - 1 - h[::-1].index(self.TURN_ID)
    if 0 < last < len(prompt) and last <= lo:
        return last
    i = min(lo, len(prompt) - 1, last - 1)
    if i < self.BRANCH_BOUNDARY_MIN:
        return 0
    window = h[self.BRANCH_BOUNDARY_MIN:i + 1]
    if self.TURN_ID not in window:
        return 0
    i -= window[::-1].index(self.TURN_ID)
    if not any(self._slot_agree(c, prompt, agreed) < i for c in range(self.batch) if c != b and self.slot_held[c]):
        return 0
    return i


@property
def slot_read(self) -> bool:
    return bool((getattr(self, "info", None) or {}).get("slot_read")) and os.environ.get("STRATA_SLOT_READ") != "0"


ENGINE_METHODS = {
    "_pump": _pump,
    "_send_bin": _send_bin,
    "_release_slot_when_done": _release_slot_when_done,
    "_park_slot": _park_slot,
    "_reap_orphan_slots": _reap_orphan_slots,
    "_slot_agree": _slot_agree,
    "_slot_prefix": _slot_prefix,
    "slot_read": slot_read,
    "generate_batched": generate_batched,
    "generate": generate,
    "close": close,
}
VISION_METHODS = {
    "encode_bytes_to": encode_bytes_to,
}
