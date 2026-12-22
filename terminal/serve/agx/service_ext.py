"""AGX Service extensions: lease/cache telemetry, fast prompt prep, NVMe hooks, metrics & status."""
from __future__ import annotations

def reserve_inference(self) -> bool | None:
    """Reserve one bounded HTTP inference call before response headers are written."""
    with self.status_lock:
        if self.draining:
            return None
        limit = self.admission_limit()
        if limit is not None and self.admission_reserved >= limit:
            self.admission_rejected += 1
            return False
        self.admission_reserved += 1
        return True


def release_inference(self) -> None:
    with self.admission_changed:
        self.admission_reserved -= 1
        self.admission_changed.notify_all()


def note_client_disconnect(self, cancel: threading.Event, why: str = "the client closed its connection") -> None:
    """Cancel once; count only work that was still queued or active when the client left."""
    with self.status_lock:
        if not cancel.is_set():
            request_id = getattr(cancel, "_strata_request_id", None)
            active = request_id in self.terminal_requests
            if getattr(cancel, "_strata_cancel_why", None) is None:
                cancel._strata_cancel_why = why
            cancel.set()
            if active:
                self.client_disconnect_cancels += 1


def ensure_loaded(self):
    """Start the engine if it is not running (unloaded, or it died - issue #27), after the before_load hook and
    the free-VRAM check.  The caller holds self.fifo."""
    if self.loaded() and not self._vision_down():
        return
    hook_failed = None
    if self.before_load:
        cmd = self.before_load
        print(f"[strata] before loading: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}", flush=True)
        why, reason = None, ""
        try:
            # #5987: its output is read (and passed on to this server's own output, as before) so that a refusal can
            # carry the command's own reason
            r = subprocess.run(cmd, shell=isinstance(cmd, str), timeout=self.before_load_timeout_s,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            hook_echo(r.stdout)
            hook_echo(r.stderr, sys.stderr)
            if r.returncode != 0:
                why = f"it exited with code {r.returncode}"
                reason = hook_reason(r.stdout, stderr=r.stderr)
        except subprocess.TimeoutExpired as e:
            hook_echo(e.output)
            hook_echo(e.stderr, sys.stderr)
            why = f"it did not finish in {self.before_load_timeout_s:g} s (before_load_timeout_s)"
        except (OSError, subprocess.SubprocessError) as e:
            why = f"it could not run ({e})"
        if why is not None:
            # #1997: a failing hook (e.g. the other server's /unload that is still busy) may mean the GPU was not
            # given back.  A peer that is simply not running also makes `curl` fail (exit 7), so the exit code alone
            # does not refuse: the card's free VRAM decides (min_free_vram_mib, checked just below); "strict" always
            # refuses, "ignore" always loads.
            if self.before_load_strict and not self.before_load_ignore_failure:
                print(f"[strata] the before_load command failed ({why}); the model stays unloaded and this "
                      "request is answered 503 - try again (before_load_strict)", flush=True)
                # #5987: a command that refused with a line of its own (a scheduler's "no room ... for 76G of RAM")
                # is answered with that line, made safe for the API; without one, the generic sentence
                raise GpuBusy(reason or f"the before_load command failed ({why}): the GPU was not given back, so the "
                                        "model was not loaded; try again in a moment", retry_after=15)
            hook_failed = why
            if self.before_load_ignore_failure or not self.min_free_vram_mib:
                print(f"[strata] the before_load command failed ({why}); loading anyway"
                      + ("" if self.before_load_ignore_failure else
                         " (set min_free_vram_mib to have the free VRAM checked, or before_load_strict to refuse)"),
                      flush=True)
            else:
                print(f"[strata] the before_load command failed ({why}); checking the free VRAM", flush=True)
    if self.min_free_vram_mib and not (hook_failed and self.before_load_ignore_failure):
        free = self.free_vram_mib()
        if free is not None and free < self.min_free_vram_mib and self._release_orphan_encoder():
            free = self.free_vram_mib()                      # the encoder's share is back: the card is judged without our own process (#4352)
        deadline = time.time() + self.vram_free_wait_s   # memory another process just gave back can take a moment
        while free is not None and free < self.min_free_vram_mib and time.time() < deadline:
            time.sleep(0.5)
            free = self.free_vram_mib()
        if free is not None and free < self.min_free_vram_mib:
            if hook_failed and not self.before_load_ignore_failure:
                print(f"[strata] the before_load command failed ({hook_failed}) and only {free} MiB of VRAM is "
                      f"free (the model needs {self.min_free_vram_mib}): not loading; 503", flush=True)
            raise GpuBusy(f"the GPU is in use by another program: {free} MiB of VRAM free, the model needs "
                          f"{self.min_free_vram_mib} (min_free_vram_mib) - it stays unloaded until that is free"
                          + (f"; the before_load command failed ({hook_failed})" if hook_failed else ""),
                          retry_after=15)
        if hook_failed and not self.before_load_ignore_failure:
            print(f"[strata] the before_load command failed ({hook_failed}), but {free} MiB of VRAM is free: "
                  "loading", flush=True)
    vision_started = False
    if self._vision_down():                         # first, as at a start: a GPU encoder takes its VRAM before
        print("[strata] starting the vision encoder ...", flush=True)   # the engine sizes its cache
        try:
            self.vision.restart()
        except Exception as e:
            raise EngineDied(f"the vision encoder failed to start: {e}") from e
        vision_started = True
    if self.loaded():
        return
    was_unloaded = bool(getattr(self.engine, "unloaded", False))
    if was_unloaded:
        print("[strata] loading the model again (it was unloaded) ...", flush=True)
    else:
        code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
        self._note_fatal_gpu_exit(code)
        self._note_crash_loop(code)
        print(f"[strata] the engine had stopped (exit code {code}); starting it again "
              "(a minute or two) ...", flush=True)
    try:
        self.engine.restart()
    except Exception as e:
        if vision_started:
            self.vision.unload()
        # the program could not be started at all (missing, not executable, or blocked by Windows - #735): the
        # request path answers EngineDied with a 503, but takes a bare OSError for a client that went away (#2496)
        if isinstance(e, OSError):
            if was_unloaded and hasattr(self.engine, "unloaded"):
                self.engine.unloaded = True
            raise EngineDied(f"the engine could not be started: {e}") from e
        raise
    print("[strata] the engine is running again", flush=True)
    if self.restore_after_load:                      # an image job unloaded it: its conversation comes back
        images_api.restore_session(self)
    if self.vram_reserve is not None and hasattr(self.engine, "vram"):   # #533: the reserve asked for last
        try:
            self.engine.vram(self.vram_reserve)
        except (ValueError, EngineDied) as e:
            print(f"[strata] the VRAM reserve ({self.vram_reserve} MiB) was not applied: {e}", flush=True)


def vram(self, reserve_mib: int | None, device: int | None = None) -> dict:
    """#533, POST /v1/vram: keep `reserve_mib` of VRAM free for other programs (None: the reserve the engine
    started with), applied between requests - a request that is running finishes first (up to wait_s).  Only an
    engine started with --vram-elastic (the config's "vram_elastic": true) can do it; it never resizes on its own.
    An unloaded engine applies it when it loads.  -> {"status": ..., and the engine's figures}."""
    if not hasattr(self.engine, "vram") or (self.loaded() and not self._engine_has_vram_command()):
        raise ValueError("this engine cannot resize its VRAM use")
    if not self.fifo.acquire(timeout=self.vram_wait_s):
        raise ModelBusy("a request is still running; try again when it has finished")
    # parallel requests do not hold the fifo: the engine's control lines (a prompt being admitted) are taken too,
    # and the engine refuses a resize while a slot decodes
    ctl = getattr(self.engine, "ctl", None) if getattr(self.engine, "batch", 0) else None
    if ctl is not None and not ctl.acquire(timeout=self.vram_wait_s):
        self.fifo.release()
        raise ModelBusy("a request is still running; try again when it has finished")
    if ctl is not None:
        self.engine._ctl_held = True                 # engine.vram() below must not wait for the lines this call holds
    try:
        if not self.loaded():
            self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
            return {"status": "not loaded", "reserve_mib": reserve_mib,
                    "note": "applied when the model loads"}
        # an elastic encoder that runs keeps its VRAM on top of the asked reserve
        out = self.engine.vram(((reserve_mib or 0) + self.vision.elastic_mib) if self.vision_held else reserve_mib, device=device)
        self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
        print(f"[strata] VRAM: {out.get('vram_free_mib')} MiB free, expert cache {out.get('expert_cache_mib')} of "
              f"{out.get('expert_cache_full_mib')} MiB ({out.get('expert_slots')} experts)", flush=True)
        return {"status": "ok", **out}
    finally:
        if ctl is not None:
            self.engine._ctl_held = False
            ctl.release()
            cv = getattr(self.engine, "slot_cv", None)
            if cv is not None:
                with cv:
                    cv.notify_all()
        self.fifo.release()


def load(self):
    """POST /load and every generation request: start the engine now if it is unloaded (raises GpuBusy)."""
    # a request is on its way: the idle thread must not unload between this and the request's own start
    self.last_request_at = time.time()
    if self.loaded() and not self._vision_down():
        return
    trace = getattr(self.request_trace, "record", None)
    waiting = time.perf_counter()
    with self.status_lock:                          # #1603: waiting for the fifo to start the engine is queued, not nothing
        self.status["queued"] += 1
    counted = True
    try:
        with self.fifo:
            with self.status_lock:
                self.status["queued"] -= 1
            counted = False
            loading = time.perf_counter()
            if trace is not None:
                with self.status_lock:
                    trace["queue_s"] += round(loading - waiting, 3)
                    trace["state"] = "loading"
            try:
                self.ensure_loaded()
            finally:
                if trace is not None:
                    with self.status_lock:
                        trace["load_s"] += round(time.perf_counter() - loading, 3)
                        trace["state"] = "queued"
    finally:
        if counted:
            with self.status_lock:
                self.status["queued"] -= 1


def unload(self, idle_for: float | None = None) -> str:
    """Stop the engine between requests: "unloaded", "not loaded", "busy" (a request is running or waiting, or
    with idle_for: one ran more recently than that) or "unsupported"."""
    if not hasattr(self.engine, "unload"):
        return "unsupported"
    if not self.fifo.acquire(blocking=False):
        return "busy"
    try:
        if not self.engine.alive():
            self._release_orphan_encoder()                  # POST /unload gives the card back even when the engine already died (#4352)
            self._clear_prompt_caches()
            return "not loaded"
        with self.status_lock:
            if self.status.get("busy") or self.status.get("queued"):
                return "busy"
        if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
            return "busy"
        self.engine.unload()
        if self.vision is not None and hasattr(self.vision, "unload"):
            self.vision.unload()
        self.vision_held = False
        self._clear_prompt_caches()
        print(f"[strata] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''}; "
              "the next request loads it again", flush=True)
        return "unloaded"
    finally:
        self.fifo.release()


def metrics(self, all_requests=False) -> dict:
    """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
    the hardware (with a minute of history per series)."""
    with self.status_lock:
        s = dict(self.status)
        if self.live_reqs:                          # parallel requests: the newest one's status
            s = {**s, **dict(list(self.live_reqs.values())[-1][0]), "queued": s.get("queued", 0)}
        hist = list(self.history)
        totals = dict(self.totals)
    now = time.time()
    progress = getattr(self.engine, "progress", None)
    if s.get("busy") and s.get("first_token") is None:
        state = "reading"
    elif s.get("busy"):
        state = "generating"
    elif not self.loaded():
        state = "unloaded"
    else:
        state = "idle"
    live = {"state": state, "queued": s.get("queued", 0), "phase": s.get("phase") if s.get("busy") else None,
            "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
            "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
            "max_tokens": s.get("max_tokens") if s.get("busy") else None,
            "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
            "tok_s": round(self._tok_s(), 1) if state == "generating" else None,
            "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
            "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,
            # #4636: prompt tokens the prefix cache already held for the running request (RESUME): the Context gauge's Cached share
            "reused": int(getattr(self.engine, "reused", 0) or 0) if s.get("busy") else None,
            "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
    if state == "reading" and progress:
        live["prompt_read"], live["prompt_total"] = progress
    par = int(getattr(self.engine, "batch", 0) or 0)
    if par:                                         # #465: the requests running together, slot by slot
        with self.status_lock:
            running = len(self.live_reqs)
        slots = self.engine.slots_view() if hasattr(self.engine, "slots_view") else []
        # the requests in flight that are not in a slot: the one alone on the solo path, or waiting their turn
        in_slots = sum(1 for x in slots if x["state"] != "idle")
        if PAR_COUNTERS:
            live["par_counters"] = dict(self.par_counters)
        live.update(parallel=par, running=running, slots=slots, outside_slots=max(0, running - in_slots),
                    waiting=int(getattr(self.engine, "waiting", 0) or 0),
                    admitting=int(getattr(self.engine, "admitting", 0) or 0))
        if running and state == "idle":
            live["state"] = "generating"
    if hasattr(self.engine, "replica_view"):        # opt-in replicas: each one's state and requests routed to it
        live["replicas"] = self.engine.replica_view()
    if hasattr(self.engine, "split_view"):          # opt-in split serving: the hand-overs so far (serve/split.py)
        live["split_serve"] = self.engine.split_view()
    engine = {"model": self.model, "max_context": self.reported_ctx(), "images": self.has_vision(),
              # #4636: the engine process generation; a history record from an earlier one is from before a restart, so its
              # KV cache is gone and the Context gauge must not show it as cached
              "gen": getattr(self.engine, "gen", None),
              **dict(getattr(self.engine, "info", {}) or {})}
    if getattr(self.engine, "ling32_engine", False) is True:     # Ling-3.2-Air: the memory tier, experts per tier, the lookahead hit rate, tok/s (serve/ling32_kind.py)
        engine["ling32"] = ling32_kind.stats_view(getattr(self.engine, "info", None), getattr(self.engine, "last", None), getattr(self.engine, "stat", None), self.totals, args=(getattr(self.engine, "spawn", None) or (None, []))[1])
    if getattr(self.engine, "nemochonk_engine", False) is True:
        engine["nemochonk"] = nemochonk_kind.stats_view(getattr(self.engine, "info", None), getattr(self.engine, "last", None), getattr(self.engine, "stat", None), self.totals)
    if getattr(self.vision, "cpu_note", None):         # the card had no room for the picture reader: the Terminal says so in its summary
        engine["vision_note"] = self.vision.cpu_note
    tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
    parked = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))
    session_tiers = {"vram": 0, "ram": 0, "nvme": 0}
    leases_obj = getattr(self, "session_leases", None)
    if leases_obj is not None and hasattr(leases_obj, "leases"):
        lock_obj = getattr(leases_obj, "lock", None)
        if lock_obj is not None:
            with lock_obj:
                for _info in leases_obj.leases.values():
                    _t = _info.get("tier")
                    if _t in session_tiers:
                        session_tiers[_t] += 1
    reaper_obj = getattr(self, "nvme_reaper", None)
    nvme_reaper_stats = dict(getattr(reaper_obj, "last_stats", {}) or {}) if reaper_obj is not None else {}
    return {"engine": engine, "live": live, "requests": hist[::-1][:None if all_requests else 12],
            "conversation_cache": (lambda _cc: (
                self.engine._tier2_shadow_reconcile_evictions(int(_cc.get("evictions", 0) or 0))
                if (_tier2_delta_admit_on() and getattr(self, "engine", None) is not None and hasattr(self.engine, "_tier2_shadow_reconcile_evictions"))
                else 0,
                _cc,
            )[1])(conversation_cache_view(engine, hist, totals, parked)),
            "nvme_reaper": nvme_reaper_stats,
            "nvme_spill": {
                "write_bytes_base": int(parked.get("nvme_spill_write_bytes_base", 0) or 0),
                "write_bytes_leaf": int(parked.get("nvme_spill_write_bytes_leaf", 0) or 0),
                "read_bytes": int(parked.get("nvme_spill_read_bytes", 0) or 0),
                "cancelled": int(parked.get("nvme_spill_cancelled", 0) or 0),
                "cache_disk_bytes": int((nvme_reaper_stats or {}).get("total_bytes", 0) or 0),
            },
            "session_tiers": session_tiers,
            "requests_kept": len(hist), "totals": totals, "hardware": tel["now"],
            "hardware_static":
            tel["static"], "history": tel["history"], "time": now}


def prometheus(self) -> str:
    """GET /metrics/prometheus: the totals and what is running in Prometheus' text format, under llama-server's
    metric names (llamacpp:*) so its dashboards work unchanged; the drafts and requests as strata:*."""
    with self.status_lock:
        s, t = dict(self.status), dict(self.totals)
        running = len(self.live_reqs) or int(bool(s.get("busy")))
        prompt_n = t["prompt_tokens"] - t["reused"]               # what was read, as llama.cpp counts it
        prompt_s, decode_s = t["prompt_ms"] / 1000, t["decode_ms"] / 1000
        # llama.cpp reads these two gauges from a bucket it resets on every scrape (server_metrics::bucket,
        # "the gauges are averaged over the window between two scrapes"), so an idle server reports 0 rather
        # than its lifetime average. Keep the same window here, or the names lie to llama.cpp dashboards.
        was_prompt_n, was_prompt_s, was_predicted_n, was_decode_s = self.scrape_bucket
        self.scrape_bucket = (prompt_n, prompt_s, t["output_tokens"], decode_s)
    d_prompt_n, d_prompt_s = prompt_n - was_prompt_n, prompt_s - was_prompt_s
    d_predicted_n, d_decode_s = t["output_tokens"] - was_predicted_n, decode_s - was_decode_s
    rows = [
        ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", prompt_n),
        ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the conversation cache already held",
         t["reused"]),
        ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", prompt_s),
        ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t["output_tokens"]),
        ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", decode_s),
        ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s, since the last scrape",
         d_prompt_n / d_prompt_s if d_prompt_s > 0 else 0),
        ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s, since the last scrape",
         d_predicted_n / d_decode_s if d_decode_s > 0 else 0),
        ("llamacpp:requests_processing", "gauge", "Requests running", running),
        ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", s.get("queued") or 0),
        ("strata:requests_total", "counter", "Requests finished", t["requests"]),
        ("strata:drafts_offered_total", "counter", "Speculative draft tokens offered", t["drafts_offered"]),
        ("strata:drafts_accepted_total", "counter", "Speculative draft tokens accepted", t["drafts_accepted"]),
        ("strata:tool_calls_unread_total", "counter", "<tool_call> blocks returned as text (an undeclared name or a form the template does not use)",
         t.get("tool_calls_unread", 0)),
        ("strata:tool_markup_retries_total", "counter", "Replies that ended in tool-call markup that is no call and were written again once (STRATA_TOOL_MARKUP_RETRY)",
         t.get("tool_markup_retries", 0)),
        ("strata:tool_args_repaired_total", "counter", "Tool call arguments (a JSON array or object) that were damaged and read as written",
         t.get("tool_args_repaired", 0)),
        ("strata:model_loaded", "gauge", "1 while the model is loaded", int(self.loaded())),
    ]
    # #6081: the conversation cache from the engine's log: parks, restores, evictions and the refused parks by reason
    cc = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))
    rows += [
        ("strata:conversation_cache_parked", "gauge", "Conversations parked now", cc["parked"]),
        ("strata:conversation_cache_parks_total", "counter", "Conversations parked", cc["parks"]),
        ("strata:conversation_cache_restores_total", "counter", "Parked conversations restored", cc["restores"]),
        ("strata:conversation_cache_evictions_total", "counter", "Parked conversations evicted", cc["evictions"]),
    ]
    nvme_disk_bytes = int((getattr(getattr(self, "nvme_reaper", None), "last_stats", None) or {}).get("total_bytes", 0) or 0)
    nvme_extra = (
        "# HELP strata_nvme_spill_write_bytes_total Total bytes written to NVMe spill store by tier\n"
        "# TYPE strata_nvme_spill_write_bytes_total counter\n"
        f'strata_nvme_spill_write_bytes_total{{tier="base"}} {int(cc.get("nvme_spill_write_bytes_base", 0) or 0)}\n'
        f'strata_nvme_spill_write_bytes_total{{tier="leaf"}} {int(cc.get("nvme_spill_write_bytes_leaf", 0) or 0)}\n'
        "# HELP strata_nvme_spill_read_bytes_total Total bytes read from NVMe spill store\n"
        "# TYPE strata_nvme_spill_read_bytes_total counter\n"
        f'strata_nvme_spill_read_bytes_total {int(cc.get("nvme_spill_read_bytes", 0) or 0)}\n'
        "# HELP strata_nvme_spill_cancelled_total Total NVMe spills cancelled on session resume\n"
        "# TYPE strata_nvme_spill_cancelled_total counter\n"
        f'strata_nvme_spill_cancelled_total {int(cc.get("nvme_spill_cancelled", 0) or 0)}\n'
        "# HELP strata_cache_disk_bytes Current total bytes on disk in NVMe conversation cache\n"
        "# TYPE strata_cache_disk_bytes gauge\n"
        f'strata_cache_disk_bytes {nvme_disk_bytes}\n'
    )
    refused = "strata:conversation_cache_refused_total"
    return ("".join(f"# HELP {name} {help_}\n# TYPE {name} {kind}\n{name} {value}\n" for name, kind, help_, value in rows) +
            f"# HELP {refused} Conversations the cache did not park, by reason\n# TYPE {refused} counter\n" +
            "".join(f'{refused}{{reason="{r}"}} {n}\n' for r, n in sorted(cc["refused"].items())) +
            nvme_extra)


def v1_status(self) -> dict:
    """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
    that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
    the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
    with self.status_lock:
        s, totals = dict(self.status), dict(self.totals)
        last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
        running = len(self.live_reqs) if self.live_reqs else int(bool(s.get("busy")))
    tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
    hw, static = tel.get("now") or {}, tel.get("static") or {}

    def scaled(v, unit, digits=0):
        return round(v / unit, digits) if isinstance(v, (int, float)) else None

    busy, ctx = bool(s.get("busy")), self.reported_ctx()
    images = self.has_vision()
    return {
        "service": "strata", "model": self.model,
        "loaded": self.loaded(), "auto_load": hasattr(self.engine, "restart"),
        "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate",
                              "constrained_decoding": False, "stream_buffered": True},
        "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
        "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
        "cache_max_tokens": ctx,
        "context": {"native": ctx, "max_positions": ctx},
        # one request at a time (more wait their turn), or "parallel": N batch slots (#465)
        "concurrency": {"serving": max(1, int(getattr(self.engine, "batch", 0) or 0)),
                        "requested": getattr(self, "requested_slots", max(1, int(getattr(self.engine, "batch", 0) or 0)))},
        "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
        "vision": {"enabled": images, "available": images, "error": None},
        "image_generation": self.images.status() if self.images is not None else {"enabled": False},
        "activity": {"requests": totals["requests"] + running,
                     "in_flight": running + int(s.get("queued") or 0),
                     "last_request_at": int(last_at) if last_at else None},
        "last_timings": last_t,
        **({"ling32": ling32_kind.stats_view(getattr(self.engine, "info", None), getattr(self.engine, "last", None), getattr(self.engine, "stat", None), self.totals, args=(getattr(self.engine, "spawn", None) or (None, []))[1])}
           if getattr(self.engine, "ling32_engine", False) is True else {}),
        **({"nemochonk": nemochonk_kind.stats_view(getattr(self.engine, "info", None), getattr(self.engine, "last", None), getattr(self.engine, "stat", None), self.totals)}
           if getattr(self.engine, "nemochonk_engine", False) is True else {}),
        "vram": dict((getattr(self.engine, "info", {}) or {}).get("vram") or {},
                     elastic=bool((getattr(self.engine, "info", {}) or {}).get("vram_elastic"))),
        "machine": {
            "at": int(time.time()),
            "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                    "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                    "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
            "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                    "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}


def render_prompt(self, messages, tools, kwargs) -> str:
    """The template rendered.  #458: with `effort_end`, a request with a non-default effort (low, medium or no
    thinking) is rendered as a default one up to the answer - the same prompt start, so the conversation cache
    keeps it - and its effort follows in a short system turn right before the answer (thinking off: the template's
    empty thinking block).  The engine (--tail-role-token) checkpoints in front of that turn."""
    if self.hy4:                                   # Hy4's template reads reasoning_effort no_think | high | max (serve/hy4_dialect.py)
        return self.template.render(messages, tools=tools, **hy4_dialect.template_kwargs(kwargs))
    if getattr(self, "ling32", False):            # Ling's template thinks when `enable_thinking` is missing: it is always passed (serve/ling32_dialect.py)
        return self.template.render(messages, tools=tools, **ling32_dialect.template_kwargs(kwargs))
    if getattr(self, "nemochonk", False):
        return self.template.render(messages, tools=tools, **kwargs)
    if getattr(self, "family", None) == "qwen4":   # Qwen4-35B-A3B: its own levels (serve/qwen4_dialect.py); the history is at the request's level, no effort-end rewrite
        return self.template.render(messages, tools=tools, **qwen4_dialect.template_kwargs(kwargs))
    if self.inkling:                               # Inkling-2-Mini: the request's thinking level reaches the template; level 0 skips the thinking turn at the prompt boundary (#6612, #6620, #6627)
        tk = inkling_dialect.template_kwargs(kwargs)
        on = bool(tk["enable_thinking"])
        tail = ""
        if getattr(self, "effort_end", False) and not (messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant"):
            # #7241 (opt-in, "effort_position": "end"): the history at the constant level, the request's own level as the last system turn (a
            # prefilled reply keeps the level at the top: a turn after it would cut the reply off)
            head, tail = inkling_dialect.effort_tail(kwargs)
            if tail:                    # enable_thinking too: the frontend renders the history differently when it is false
                tk = {**tk, "reasoning_effort": head, "enable_thinking": inkling_dialect.effort_of({"reasoning_effort": head})[1] > 0.0}
        rendered = self.template.render(inkling_dialect.prepare_messages(messages, has_tools=bool(tools), thinking=on), tools=tools, **tk)
        return inkling_dialect.finish_prompt(rendered + tail, has_tools=bool(tools), thinking=on)
    effort = kwargs.get("reasoning_effort")
    off = not thinking_enabled(kwargs)
    if not self.effort_end or (not off and effort in (None, "", "xhigh", "high")):
        return self.template.render(messages, tools=tools, **kwargs)
    base = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
    history = self.template.render(messages, tools=tools, add_generation_prompt=False, **base)
    full = self.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
    mine = self.template.render(messages, tools=tools, add_generation_prompt=False, **kwargs)
    if not full.startswith(mine):                  # a template this cannot take apart: rendered as asked
        return full
    tail = "" if off else EFFORT_TURN.format(EFFORT_TEXT.get(effort, EFFORT_TEXT["medium"]))
    return history + tail + full[len(mine):]


def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None, *, as_array: bool = False):
    """-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means "unlimited":
    the rest of the context.  `force` (forced_call): without thinking the reply starts with it, so it ends the
    prompt; with thinking, Service.run writes it once the thinking is over."""
    # `cancel` (#1999): set when the client hangs up; the downloads, the wait for the turn and the encodes stop
    # between pictures and raise ClientGone
    # Cached tool images are references in browser history, never arbitrary file paths or huge base64 strings.
    for message in messages:
        for part in message.get("content", []) if isinstance(message.get("content"), list) else []:
            source = part.get("source", "") if isinstance(part, dict) else ""
            if isinstance(part, dict) and part.get("type") == "image" and isinstance(source, str) and source.startswith("strata-tool-media:"):
                name = source[len("strata-tool-media:"):]
                if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|webp)", name):
                    raise ValueError("invalid tool image reference")
                # Clients resend old tool results. A removed cache or disabled feature must not poison
                # every later turn; keep the other text and replace only the unavailable picture.
                media_dir = self.mcp.media_dir if self.mcp is not None else None
                image = Path(media_dir) / name if media_dir is not None else None
                if image is None or not image.is_file():
                    why = "tool image cache is disabled" if image is None else "cached tool image is no longer available"
                    part.clear()
                    part.update(type="text", text=f"[image omitted: {why}]")
                else:
                    part["source"] = str(image)
    if (
        tools
        and _nvme_env_flag("STRATA_CANONICAL_TOOLS", "0")
        and getattr(cancel, "_strata_canonical_tools_id", None) != id(tools)
    ):
        tools = _canonicalize_tools(tools)
    if getattr(self, "ling32", False):   # the thinking switch is always explicit (the template's own default is ON): the request's, else the config's `thinking`
        kwargs = {**kwargs, "enable_thinking": ling32_dialect.wants_thinking(kwargs)}
    fetched = self._note_unreadable_tool_images(messages, cancel)
    ids = encoded_ids = self.encode_prompt(messages, tools, kwargs, as_array=as_array)
    if force and (not thinking_enabled(kwargs) or self.inkling):   # Inkling: the call opens the reply (no thinking pass to wait for)
        ids = _append_tokens(ids, self.tok.encode(force, parse_special=True))
    self.embeddings.path = None
    self.embeddings.keys = None
    images = images_of(messages)
    had_images = bool(images)
    self.embeddings.hy4 = self._drop_hy4_images(getattr(self.embeddings, "hy4", None))
    self.embeddings.inkling = self._drop_hy4_images(getattr(self.embeddings, "inkling", None))      # an earlier pass of this request left its files: gone first
    gguf_images = False
    q4s_pictures = bool(images) and getattr(self, "q4s", False)      # Qwen4 on strata-q4-lite: the engine reads the pictures (INFO images=1), like Ling-3.2-Air; `image=<path>` keys
    if images and (self.hy4 or self.inkling or getattr(self, "ling32", False) or q4s_pictures):    # Hy4-Flash / Inkling-2-Mini / Ling-3.2-Air / Qwen4 (strata-q4-lite): in-process engine reads pictures directly (INFO images=1)
        kind_mod = inkling_kind if self.inkling else ling32_kind if (getattr(self, "ling32", False) or q4s_pictures) else hy4_kind
        if (getattr(self.engine, "info", None) or {}).get("images") != 1:
            raise ValueError(qwen4_kind.NO_IMAGES_REPLY if q4s_pictures else kind_mod.NO_IMAGES_REPLY)
        if self.offline and any(src.startswith(("http://", "https://")) for src in images):
            raise ValueError("offline mode cannot download an image URL; send a data: image instead")
        sizes: list[int] = []

        # the reader the engine really chose (its INFO line, `vision_reader=gpu|cpu`; the Qwen rule covers Inkling) decides the cap and the silence allowance:
        # a CUDA card with the GPU reader is not capped, a small card that reads on the CPU is; an engine that does not say keeps the start-up setting
        ink_cpu = self.inkling_cpu_pictures
        ink_cap = self.inkling_image_max_px
        if self.inkling and (getattr(self.engine, "info", None) or {}).get("vision_reader") in ("gpu", "cpu"):
            ink_info = self.engine.info
            ink_cpu = inkling_kind.cpu_picture_reader(self.inkling_cfg, ink_info)
            try:
                ink_cap = inkling_kind.image_cap_pixels(self.inkling_cfg, info=ink_info)
            except ValueError:
                pass

        def picture(data, _cap=ink_cap if self.inkling else 0):     # #7043: the CPU picture reader gets a bounded picture
            data = Vision.normalize(data)
            if _cap:
                data, note = inkling_kind.cap_picture(data, _cap)
                if note:
                    print(f"[strata] {note}", flush=True)
            if self.inkling:
                sizes.append(inkling_kind.picture_pixels(data))
            return data
        written = kind_mod.write_images(
            images, lambda s: fetched[s] if s in fetched else Vision.load(s), picture, cancel)
        if self.inkling:
            self.embeddings.inkling = written
            # #7043: where the reader is the CPU, the engine says nothing while it reads a picture: this request may stay silent for as long as the
            # pictures take (measured), at least engine_silence_s (StrataEngine.generate)
            allow = inkling_kind.picture_allowance_s(sizes, ink_cap) if ink_cpu else 0.0
            self.embeddings.inkling_allow = allow
            if allow > float(getattr(self.engine, "silence_s", 0) or 0):
                print(f"[strata] {len(sizes)} picture(s), {sum(sizes) / 1e6:.2f} MP in all: the engine's CPU picture reader may take a while, "
                      f"this request may stay silent for up to {allow:.0f} s", flush=True)
        else:
            self.embeddings.hy4 = written
        images = []
    if images:
        if self.offline and any(src.startswith(("http://", "https://")) for src in images):
            raise ValueError("offline mode cannot download an image URL; send a data: image instead")
        if self.vision is None:
            raise ValueError("this server was started without the vision encoder (run setup again and choose "
                             "'vision'), so it cannot read images")
        # An image URL is downloaded first, outside the FIFO: under it, a slow server held every other request
        # for as long as urlopen waited.
        def fetch(src):
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            return fetched[src] if src in fetched else Vision.download(src) \
                if src.startswith(("http://", "https://")) else src
        images = [fetch(src) for src in images]
        if isinstance(self.vision, Hy4FlashPictures):
            ids_list = ids.tolist() if isinstance(ids, array.array) else ids
            ids, self.embeddings.path = self.vision.build(ids_list, [Vision.load(src) if isinstance(src, str) else src for src in images])
            if as_array:
                arr = _to_i32_array(ids)
                if arr is not None:
                    ids = arr
            images = []
            gguf_images = True
    if images:
        pad = self.tok.encode(IMAGE_PAD, parse_special=True)[0]
        start = self.tok.encode(VISION_START, parse_special=True)[0]
        # Encode only while the engine is idle: the engine and the image encoder (a separate process) must not
        # run on the GPU at the same time - an encode during a running request left that request stuck at
        # "reading the prompt" with CPU and GPU busy, for good (reproduced).  So encoding takes its turn in the
        # same FIFO as the requests.
    vision_parallel = (
        bool(images)
        and os.environ.get("STRATA_VISION_PARALLEL_ENCODE") == "1"
        and getattr(self.vision, "parallel_capable", False)
        and not getattr(self.vision, "elastic", False)
        and int(getattr(self.engine, "batch", 0) or getattr(self.engine, "parallel", 0) or 0) > 1
    )
    with (self._turn(cancel) if (images and not vision_parallel) else contextlib.nullcontext()), \
            (self.vision.batch() if images and hasattr(self.vision, "batch") else contextlib.nullcontext()):
        if images:
            if not (hasattr(self.vision, "all_cached") and self.vision.all_cached(images)):
                self._vision_up()
            try:
                encoded = (self.vision.encode_all(images, cancel) if hasattr(self.vision, "encode_all")
                           else [self.vision.encode(src) for src in images])
            finally:
                self.last_image_at = time.time()
            # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
            # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
            # #150) is kept as plain text, or it took an image's place and the counts no longer matched.
            literal = self.tok.encode(IMAGE_PAD, parse_special=False)
            out, k = [], 0
            for j, t in enumerate(ids):
                if t == pad and j > 0 and ids[j - 1] == start:
                    # more pairs than images: text parts that cut both markers apart (the literal marks keep whole ones text)
                    if k == len(encoded):
                        raise ValueError("the prompt and its images do not match")
                    out += [pad] * encoded[k][1]
                    k += 1
                elif t == pad:
                    out += literal
                else:
                    out.append(t)
            if k != len(encoded):
                raise ValueError("the prompt and its images do not match")
            ids = (_to_i32_array(out) or out) if as_array else out
        ctx = self.engine.max_context
        if ctx <= 0:
            if getattr(self.engine, "starting", False):   # #344: (re)starting, not a prompt that is too long
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            # a failed restart leaves max_context 0: check against the last known context, so the request reaches
            # run() - which starts the engine again - instead of failing with "exceeds the context (0)" forever
            ctx = getattr(self.engine, "known_ctx", 0)
            if ctx <= 0:
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        room = ctx - CTX_SLACK - len(ids)
        if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
            if room < 1:
                # A prompt refused for the context is not kept (#567): the client cannot resend it unchanged.  The
                # other refusals (engine starting, images) keep it: the same prompt comes back and its encode is reused.
                self.forget_prompt(encoded_ids)
                raise ContextOverflow("request exceeds the context window: "
                                      f"prompt ({len(ids)} tokens) leaves no room to answer in the context "
                                      f"({ctx}); requests are never truncated", prompt=len(ids), context=ctx)
            max_new = room
        elif max_new > room:
            floor = fit_floor(ctx)
            req_floor = req.get("strata_min_completion_tokens") if isinstance(req, dict) else None
            if isinstance(req_floor, int) and not isinstance(req_floor, bool) and req_floor > 0:
                floor = max(floor, min(req_floor, max(floor, ctx // 4)))
            if self.fit_max_tokens and room < floor:
                # #5924: a clamp to a few hundred tokens left a thinking model no room to answer (or to write a tool
                # call); agents resent the turn and wrote the same truncated sentence again and again.  The context is
                # all but full: a 400 that says so makes the client compact (Claude Code reads "prompt is too long").
                self.forget_prompt(encoded_ids)
                raise ContextOverflow("request exceeds the context window: "
                                      f"the prompt ({len(ids)} tokens) leaves {max(0, room)} of the {ctx}-token "
                                      f"context, fewer than the {floor} an answer needs; Strata never truncates "
                                      f"requests. Shorten the conversation, or send max_tokens {max(0, room)} or less",
                                      prompt=len(ids), context=ctx, max_new=max_new, min_room=floor)
            if not self.fit_max_tokens:
                self.forget_prompt(encoded_ids)
                raise ContextOverflow("request exceeds the context window: "
                                      f"prompt ({len(ids)} tokens) + max tokens ({max_new}) exceeds the context "
                                      f"({ctx}); requests are never truncated. Send a smaller "
                                      f"max_tokens (at most {max(0, room)} here), or add \"fit_max_tokens\": true to the "
                                      "model's strata-<model>.json to shorten it to the room left (#545)",
                                      prompt=len(ids), context=ctx, max_new=max_new)
            print(f"[strata] max_tokens {max_new} shortened to {max(1, room)}: the prompt ({len(ids)} tokens) leaves that much "
                  f"of the context ({ctx}); \"fit_max_tokens\": false answers 400 instead", flush=True)
            max_new = max(1, room)          # a shorter completion beats a 400 (the default)
        if images:
            # The request's images in one file for GENI (~10 MB a picture), written once nothing above refuses the
            # request: one refused after it (the engine starting, no room) left it in the vision directory for good,
            # one more for every retry of a 503.  run() deletes it; drop_embeddings() if run() never starts.
            combined = combined_embeddings_path(self.vision.dir, sum(Path(p).stat().st_size for p, _ in encoded))
            self.embeddings.path = combined             # first, so a half-written one is found as well
            # #2228: each picture's key is its normalized bytes' hash (the encoder's file name), so the engine's
            # conversation cache matches a picture by what it is, not by its embedding floats: a picture encoded again
            # (an encoder restart, the cache's eviction) with other bits still matches its checkpoints
            self.embeddings.keys = [Path(p).stem[:16] for p, _ in encoded]
            write_temporary(combined, [p for p, _ in encoded])
    auto_prefix = False
    inkling_shared_ok = str((getattr(self.engine, "info", None) or {}).get("shared_prefix")) == "1"
    if (req is not None and "strata_prefix" not in req and self.inkling and not had_images and
            os.environ.get("STRATA_INKLING_SHARED_PREFIX") == "1" and inkling_shared_ok):
        # Pin only leading instructions; never include conversation-specific user text.
        count = 0
        for message in messages:
            if message.get("role") not in ("system", "developer"):
                break
            count += 1
        if 0 < count < len(messages):
            req["strata_prefix"] = {"messages": count}
            auto_prefix = True
    sid = (req.get("_session_id") or req.get("user") or req.get("session_id") or "") if isinstance(req, dict) else ""
    if req is not None and req.get("strata_prefix") is None and not self.inkling and not (had_images or gguf_images):
        lead = self.shared_system_start(messages)
        if lead and len(messages) <= lead + 1 and not (sid and hasattr(self, "session_leases") and self.session_leases.get_slot(sid) is not None):
            req["strata_prefix"] = {"messages": lead}
    if req is not None and req.get("strata_prefix") is not None:
        req["strata_prefix"] = self.resolve_prefix(req["strata_prefix"], messages, tools, kwargs, ids, had_images or gguf_images)
        if self.inkling and not inkling_shared_ok:
            if req["strata_prefix"]:
                print("[strata] strata_prefix ignored: this Inkling engine does not advertise shared_prefix=1", flush=True)
            req["strata_prefix"] = {}
        elif auto_prefix:
            # Preserve uncontended cold-prefill batch shapes: an arbitrary split changes CUDA arithmetic.
            try:
                chunk = int((getattr(self.engine, "info", None) or {}).get("chunk", 0))
            except (TypeError, ValueError):
                chunk = 0
            n = req["strata_prefix"].get("tokens", 0)
            n = (n // chunk) * chunk if chunk > 0 else 0
            req["strata_prefix"] = {"tokens": n} if n > 0 else {}
    if req is not None and req.get("strata_checkpoint") is None:
        prio = getattr(req, "_strata_prio", "") or (req.get("_prio") if isinstance(req, dict) else "")
        has_explicit_session = bool(sid and not str(sid).startswith("hash-"))
        is_aux = (
            (isinstance(max_new, int) and max_new == 1) or
            (batch_slots_on(self.engine) and not has_explicit_session and len(ids) < 2048 and not req.get("strata_prefix") and isinstance(max_new, int) and 0 < max_new <= 256 and len(messages) <= 2) or
            (isinstance(prio, str) and prio.lower() in ("background", "low")) or
            (isinstance(req, dict) and req.get("is_auxiliary") is True)
        )
        if is_aux:
            req["strata_checkpoint"] = False
    if self.inkling:                       # the thinking level decides (a forced call skips the thinking)
        word, level = inkling_dialect.effort_of(kwargs)
        if isinstance(req, dict):
            req["strata_effort"] = word      # (the default budget of this level: reasoning_budget)
        return ids, level > 0.0 and not force, max_new
    return ids, thinking_enabled(kwargs), max_new


def _note(self, n, evs, st=None, rate=None):
    if st is not None and st is not self.status:
        now = time.time()
        st["generated"] = n
        if st.get("first_token") is None:
            st["first_token"] = now
        (self.rate if rate is None else rate).append((now, n))
        for ev in evs:
            if ev.kind == "reasoning":
                st["phase"] = "thinking"
            elif ev.kind == "content":
                st["phase"] = "answering"
            elif ev.kind == "tool_start":
                st["phase"], st["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
            elif ev.kind == "tool_call":
                st["phase"] = "tool call complete"
        return
    with self.status_lock:
        s = self.status
        s["generated"] = n
        if s.get("first_token") is None:
            s["first_token"] = time.time()
        (self.rate if rate is None else rate).append((time.time(), n))   # the live rate's window (RATE_WINDOW_S)
        for ev in evs:
            if ev.kind == "reasoning":
                s["phase"] = "thinking"
            elif ev.kind == "content":
                s["phase"] = "answering"
            elif ev.kind == "tool_start":
                s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
            elif ev.kind == "tool_call":
                s["phase"] = "tool call complete"
            s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]


def _progress(self, last_print, every=1.0, st=None):
    """A progress line in the server window every `every` seconds while a request runs."""
    now = time.time()
    if now - last_print < every:
        return last_print
    with self.status_lock:
        s = dict(self.status if st is None else st)
    el = now - s.get("started", now)
    if s.get("first_token") is None:
        pr = getattr(self.engine, "progress", None)   # (position reached, prompt tokens): a reused prefix counts
        done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{s.get('prompt_tokens', 0):,}"   # as read (#29)
        print(f"[strata] reading the prompt: {done} tokens, {el:.0f} s so far", flush=True)
    else:
        rate = s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])
        # #984: while a thinking budget applies, the thinking line shows it, not the request's max_tokens
        limit = (f"budget {s['thinking_budget']} (max {s.get('max_tokens')})"
                 if s["phase"] == "thinking" and s.get("thinking_budget") else f"max {s.get('max_tokens')}")
        print(f"[strata] {s['phase']}: {s['generated']} of {limit} tokens, {rate:.1f} tok/s, "
              f"{el:.0f} s", flush=True)
    return now


def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None,
        declared_only=False, deferred=False) -> Iterator[tuple[str, object]]:
    """The request's events (see _run); with "prevent_sleep" in the config, the PC stays awake while it runs or waits."""
    ka = self.keep_awake
    if ka is not None:
        ka.acquire()
    gate = self.key_limits
    counted = False
    try:
        if gate is not None:
            # #5004 (the config's "api_keys"): hold this request within the limits of the key it arrived with
            # before the engine queue.  The wait is the queue's own kind of wait: queue_timeout bounds it (the
            # same 429 when it expires) and a client that hangs up ends it (ClientGone, like a prepared request
            # whose client left).  The cancel Event carries the key's identity, stamped when it was watched.
            gate.acquire(getattr(cancel, "_strata_key", None), cancel=cancel,
                         deadline=None if self.queue_timeout_s is None else time.monotonic() + self.queue_timeout_s)
            counted = True
        yield from self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred)
    finally:
        if counted:
            gate.release(getattr(cancel, "_strata_key", None))
        if ka is not None:
            ka.release()


def _run(self, ids, thinking, tools, max_new, sampling, cancel, force=None,
         declared_only=False, deferred=False) -> Iterator[tuple[str, object]]:
    """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..}).
    `force` (forced_call): the opening of the call the reply must make - see prepare()."""
    req_explicit_loop_passes = isinstance(sampling, dict) and sampling.get("loop_passes") is not None
    # the model card's sampling for this thinking state, then the config's block, then the Chat settings shared with
    # apps; the request's own fields win over all of them
    # #3354: when MTP drafting is active (has_mtp) and the request does not explicitly ask for sampling, a family whose engine drafts only
    # greedy requests (Qwen3.6, http_api.GREEDY_FOR_DRAFTS) stays greedy, so the MTP drafts are not silently disabled by the model card.
    # Every other family keeps the card (#7070: Flash-Next / Gyro drafts sampled requests fine).
    mtp_greedy = mtp_greedy_default(self.model_arch, self.has_mtp, sampling, self.shared, self.sampling_defaults)
    if mtp_greedy and not getattr(self, "_mtp_greedy_said", False):
        self._mtp_greedy_said = True
        print("[strata] a request that names no sampling runs greedy on this model so its MTP drafts can run; send temperature / top_p / top_k "
              "with the request, or a \"sampling\" block in the run config, for the model card's sampling", flush=True)
    card = {} if mtp_greedy else model_card_sampling(
        self.model_arch, thinking,
        greedy=asks_greedy(sampling, self.shared, self.sampling_defaults),
    )
    defaults = {**card, **self.sampling_defaults, **self.shared}
    if defaults:                   # the request's own fields win (explicit 0 stays greedy)
        req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
        sampling = {**defaults, **req_values}
    if self.loop_direct_t1 and not thinking and not req_explicit_loop_passes:
        loaded_passes = int(((getattr(self.engine, "info", None) or {}).get("loop_passes")) or 0)
        if loaded_passes >= 2:
            sampling = {**(sampling or {}), "loop_passes": 1}
    if getattr(self.engine, "q4s_engine", False) is True and isinstance(sampling, dict) and int(((getattr(self.engine, "info", None) or {}).get("loop_passes")) or 0) < 2:
        sampling = {k: v for k, v in sampling.items() if k not in ("loop_passes", "loop_cd_omega", "loop_cd_thinking")}     # an engine without a loaded Loop (or older than 2eea8b18f1) answers ERR to these keys
    # #123: read after the merge, so a budget shared through POST /settings is seen like the other keys
    # #6734: Inkling-2-Mini writes hidden thinking whatever the request asks for (even with its effort at "none"), so its budget
    # (the request's or the answer room's) applies to every request: the parser reports the hidden block (`reasoning_now`)
    think_budget = thinking or self.inkling
    budget = self.reasoning_budget(sampling, announce=True) if think_budget else None
    room_cap = INKLING_ROOM_MIN_CAP if self.inkling else ANSWER_ROOM_MIN_CAP     # Inkling: whatever max_tokens, the answer keeps its share
    if think_budget and not budget and self.answer_room and max_new and max_new >= room_cap:
        # 0.1.45: max_tokens counts the thinking too.  A client that caps the reply at 8192 (the desktop agent's
        # harness sends max_completion_tokens: 8192 on every request) and a task the model thinks long about got
        # the cut-off in the middle of the thinking and NO answer.  So thinking is closed early enough to leave
        # the answer its quarter of the cap (the budget's wrap-up: a short closing sentence, </think>, the answer).
        # A request with a budget of its own, or max_tokens below ANSWER_ROOM_MIN_CAP, is left as it was.
        budget = max_new - min(max(ANSWER_RESERVE_MIN, int(max_new * self.answer_room_reserve_frac)), max_new // 2)
        if max_new <= 32768 and thinking:
            print(f"[strata] thinking limited to {budget} of max_tokens {max_new} so the answer has room "
                  "(\"answer_room\": false in the config turns this off)", flush=True)
    if budget and max_new and max_new > 0:
        # #984: a budget at or near max_tokens never fires before the reply is cut off while still thinking, so
        # it has no answer.  Close the thinking early enough to leave room for one.
        reserve = min(max(ANSWER_RESERVE_MIN, int(max_new * self.answer_room_reserve_frac)), max_new // 2)
        if budget > max_new - reserve:
            if not self.inkling:                  # (Inkling: the default budget meets a small max_tokens all the time; the room is the rule)
                print(f"[strata] thinking capped at {max_new - reserve} of max_tokens {max_new} to leave room for "
                      f"the answer (budget {budget})", flush=True)
            budget = max(1, max_new - reserve)
    parser = self.parser_cls(thinking=thinking, tools=with_history_tools(tools, sampling), stream_tools=True,
                             recover=self.tool_call_recovery, declared_only=declared_only,
                             deferred=deferred or self.undeclared_tool_calls == "call")   # #4622: opt-in, as for a deferred tool
    inkling_special_ids = None
    if self.inkling and hasattr(parser, "feed_token"):
        types = getattr(self.tok, "token_types", None)
        toks = getattr(self.tok, "tokens", None)
        if types and toks:
            inkling_special_ids = {
                i for i, ty in enumerate(types)
                if ty == 3 and i < len(toks) and toks[i] in inkling_dialect.ALL_CHANNEL_TAGS
            }
    detok, n, finish = Detokenizer(self.tok), 0, "length"
    run_tok, run_len, repeated = None, 0, False     # #606: the current run of one repeated token
    thinking_n = 0                                  # tokens written while thinking (Responses' reasoning_tokens)
    stop_list = stop_strings(sampling)
    stops = StopMatcher(stop_list) if stop_list else None

    # the names the parser takes as declared: the request's tools and those its history called (#4663)
    declared = [t.get("name") for t in with_history_tools(tools, sampling) or []
                if isinstance(t, dict) and isinstance(t.get("name"), str)]
    # (a): armed for a request with tools, across OutputParser, JsonOutputParser, Hy4OutputParser and InklingOutputParser
    hold = ToolMarkupHold(bool(self.tool_markup_retry and declared and self.family is None
                               and issubclass(self.parser_cls, OutputParser)))
    parser_done, markup_retried = False, None

    def cut(evs):
        """The events with the answer's text cut at a stop string (OpenAI stop, Anthropic stop_sequences), then
        through the tool-markup hold (a)."""
        return hold.push(_cut(evs))

    def _cut(evs):
        if stops is None:
            return evs
        out = []
        for ev in evs:
            if stops.hit is not None:
                break                               # nothing after the stop string is sent
            if ev.kind == "content":
                text = stops.push(ev.text or "")
                if text:
                    out.append(Event("content", text))
                continue
            held = stops.flush()                    # a stop string does not run across a tool call or thinking
            if held:
                out.append(Event("content", held))
            out.append(ev)
        return out
    forced_text = force                             # (a): the retry opens a forced call again (tool_choice)
    opening = []                                    # without thinking the prompt ends with the forced opening:
    if force and not thinking:                      # the parser reads it as if the model had written it
        opening, force = parser.feed(force), None
    tail = ""                                       # the last characters written (the newlines before a call)
    answered, close_retried = False, False          # #1053: content or a call came out; the thinking was closed
    nf_retried = False                              # #879: the request was sent again after non-finite logits
    timings, before = None, None                    # this request's timings; the engine's `last` before it
    recovery_count, reasoning_text, repeat_coverage = 0, "", 0.0
    looped, next_loop_check = False, LOOP_CHECK_EVERY       # #728: reasoning that repeats whole passages
    raw_ids = []                                    # every generated id (STRATA_DEBUG: dump raw model text)
    admission_rejected = False                      # #3040: the engine's batch slots refused it before it read anything
    emb, self.embeddings.path = getattr(self.embeddings, "path", None), None   # this run's to delete now
    img_keys, self.embeddings.keys = getattr(self.embeddings, "keys", None), None
    if emb and img_keys:
        sampling = {**(sampling or {}), "strata_img_keys": img_keys}   # #2228: sent beside the embeddings file
    hy4_images = getattr(self.embeddings, "hy4", None)                 # Hy4-Flash: the picture files of this request (kept until drop_embeddings)
    if hy4_images:
        sampling = {**(sampling or {}), "strata_hy4_images": list(hy4_images)}
    inkling_images = getattr(self.embeddings, "inkling", None)         # Inkling-2-Mini: the picture files of this request
    if inkling_images:
        sampling = {**(sampling or {}), "strata_inkling_images": list(inkling_images)}
    # Only a DONE line replaces engine.last, so a request that died, errored or was disconnected must not have
    # the PREVIOUS request's decode figures recorded as its own: each pass keeps its own DONE (a segment) if
    # one arrived.  A reasoning-budget continuation is another native generation, not another API request,
    # so the generated reasoning must not become this request's cached input (#615).
    segments = []
    image_prompt_tokens = 0                         # Inkling pictures: the prompt the engine read, with the pictures' tokens
    timed_out = False
    trace = getattr(self.request_trace, "record", None)
    waiting = time.perf_counter()
    first_engine_token_s = None  # this request, from entering the engine queue; includes queue/prefill
    # #465: with "parallel" (the engine's batch slots) requests run at once: each keeps its own status and rate
    # window (self.status says busy while any runs); one at a time they are self.status / self.rate, as before
    par = bool(getattr(self.engine, "batch", 0))
    st = {} if par else self.status
    rate = collections.deque(maxlen=32) if par else self.rate
    request_id = uuid.uuid4().hex[:12]
    setattr(cancel, "_strata_request_id", request_id)
    deadline = time.monotonic() + self.queue_timeout_s if self.queue_timeout_s is not None else None
    if deadline is not None:
        setattr(cancel, "_strata_queue_deadline", deadline)
    def queue_started():
        with self.status_lock:
            row = self.terminal_requests.get(request_id)
            if row is not None and row["state"] != "reading":
                row["state"] = "reading"
                self._terminal_event_locked(request_id, "reading")
    setattr(cancel, "_strata_queue_started", queue_started)
    def replica_selected(index: int) -> None:
        with self.status_lock:
            row = self.terminal_requests.get(request_id)
            if row is not None:
                row["replica"] = index
    setattr(cancel, "_strata_replica_selected", replica_selected)
    with self.status_lock:
        self.status["queued"] += 1
        self.terminal_requests[request_id] = {"id": request_id, "state": "queued",
                                                "queued_at": time.time(), "admitted_at": None,
                                                "prompt_tokens": len(ids)}
        self._terminal_event_locked(request_id, "queued")
    queued_counted = True
    try:
        # --batch: the engine runs several requests at once (StrataEngine.generate_batched orders them)
        turn = contextlib.ExitStack()
        if not par:
            # #1619: a request waiting for the single turn sends a keep-alive every QUEUE_BEAT_S, so a client with
            # a stream idle timeout does not abort a healthy queued request (and its retry read the prompt again);
            # a client that left while queued gives its place up instead of taking the turn only to cancel there
            got = False
            while not got:
                if cancel.is_set():
                    raise QueueCancelled("the client disconnected while waiting for the engine")
                left = deadline - time.monotonic() if deadline is not None else QUEUE_BEAT_S
                if left <= 0:
                    raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                got = self.fifo.acquire(timeout=min(QUEUE_BEAT_S, left))
                if got:
                    if cancel.is_set():
                        self.fifo.release()
                        raise QueueCancelled("the client disconnected while waiting for the engine")
                    if deadline is not None and time.monotonic() >= deadline:
                        self.fifo.release()
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    turn.callback(self.fifo.release)
                else:
                    yield "ping", None
        with turn:
            try:
                with self.status_lock:
                    if trace is not None:
                        trace["queue_s"] += round(time.perf_counter() - waiting, 3)
                        trace["state"] = "generating"
                    if not par:
                        self.status["queued"] -= 1
                        queued_counted = False
                        self.terminal_requests[request_id].update(state="admitted", admitted_at=time.time())
                        self._terminal_event_locked(request_id, "admitted")
                # issue #27: it died in an earlier request (or was unloaded) - start it again instead of failing
                # (parallel requests do not hold the fifo: one of them starts it, the others wait for that).
                # #1603: a parallel request stays counted as queued until it is registered as running below -
                # waiting here for the fifo (an image encode, a /v1/vram resize) left it neither - and one on a
                # loaded engine has nothing to start, so it does not wait for the fifo at all
                if not par:
                    self.ensure_loaded()
                elif not (self.loaded() and not self._vision_down()):
                    with self._inference_fifo(deadline, cancel):
                        self.ensure_loaded()
                with self.status_lock:
                    if par:
                        self.status["queued"] -= 1
                        queued_counted = False
                        self.terminal_requests[request_id].update(state="waiting", admitted_at=time.time())
                        self._terminal_event_locked(request_id, "admitted")
                    st.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids),
                              generated=0, started=time.time(), first_token=None, tool=None, tail="",
                              max_tokens=max_new, reasoning_recoveries=0, thinking_budget=budget)
                    if par:
                        self.live_reqs[id(st)] = (st, rate)
                        self.status.update(st)
                    self.last_request_at = time.time()
                    rate.clear()                    # the previous request's samples must not leak into this one
                before = getattr(self.engine, "last", None)
                last_print = time.time()
                prompt, thought, wraps = ids, 0, 0  # thought: the reasoning tokens so far (the budget's count); wraps: the wrap-ups done
                # the engine stops at the budget itself (HOLD_KEY), when it can and </think> is one token: a --batch engine
                # only when its slots say they hold too (READY holdb)
                hold_end = None
                if (budget and getattr(self.engine, "can_hold", False) is True
                        and (not getattr(self.engine, "batch", 0) or getattr(self.engine, "can_hold_batch", False) is True)
                        and getattr(self.engine, "split_engine", False) is not True
                        and getattr(self.engine, "hy4_engine", False) is not True):   # (the split & Hy4 parsers refuse hold=)
                    te = self.tok.encode(THINK_END, parse_special=True)
                    hold_end = te[0] if len(te) == 1 else None
                for ev in opening:
                    yield "event", ev
                pass_n = 0      # (the passes of this request sent so far)
                ban_ids = self._think_ban_ids() if hasattr(self, "_think_ban_ids") else ()
                think_eos_retries = 0
                ban_next_one = False
                while True:
                    segment_before = getattr(self.engine, "last", None)
                    segments_before = len(segments)     # (#879: a pass sent again leaves no segment)
                    was_banned_step = ban_next_one
                    ban_next_one = False
                    held = hold_end is not None and budget is not None and not was_banned_step
                    if held:   # the reasoning tokens left before the budget (at least one: a cut not yet clean)
                        pass_sampling = {k: v for k, v in (sampling or {}).items() if k != HOLD_KEY}   # (a copy: the hold is this pass's own)
                        pass_sampling[HOLD_KEY] = (max(1, int(budget) - thought), int(hold_end))
                    elif sampling and HOLD_KEY in sampling:   # (never a client's: strip it from a copy)
                        pass_sampling = {k: v for k, v in sampling.items() if k != HOLD_KEY}
                    else:
                        pass_sampling = sampling   # no hold: the engine gets the caller's own sampler object, as before P2
                    if was_banned_step:
                        merged_bias = bias_api.normalize((pass_sampling or {}).get("logit_bias"))
                        for tid in ban_ids:
                            merged_bias[tid] = -100.0
                        pass_sampling = {**(pass_sampling or {}), "logit_bias": merged_bias}
                    if (pass_n or os.environ.get("STRATA_INKLING_PROMPT_CKPT") == "0") and self.inkling and str((getattr(self.engine, "info", None) or {}).get("ckpt_key")) == "1":
                        pass_sampling = {**(pass_sampling or {}), KEEP_CKPT_KEY: True}
                    pass_n += 1
                    if emb and self.inkling:
                        self.engine.picture_allow_s = float(getattr(self.embeddings, "inkling_allow", 0.0) or 0.0)   # #7043 (read once by generate)
                    pass_max = 1 if was_banned_step else (max_new - n)
                    gen = self.engine.generate(prompt, pass_max, pass_sampling, cancel, embeddings=emb) if emb \
                        else self.engine.generate(prompt, pass_max, pass_sampling, cancel)
                    recover_prompt = None
                    seg, wrap, leaving = [], False, False   # this pass's tokens; the budget is reached; closed
                    nonfinite = False               # #879: the engine ended this pass on non-finite logits
                    opens = False                   # the thinking is over: write the forced call's opening
                    try:
                        # A value the frontend holds back (a tool call's array or object argument is sent
                        # whole, once complete) can keep the stream silent for minutes while tokens are
                        # generated; a client's idle timeout then ends the request.  Send the same keep-alive
                        # the engine's heartbeat sends when nothing has gone out for KEEPALIVE_S.
                        last_out = time.perf_counter()
                        for t in gen:
                            if t is None:               # heartbeat while the engine is quiet
                                last_print = self._progress(last_print, st=st)
                                last_out = time.perf_counter()
                                yield "ping", None
                                continue
                            n += 1
                            if first_engine_token_s is None:
                                elapsed_s = time.perf_counter() - waiting
                                first_engine_token_s = round(elapsed_s, 3)
                                if _cache_telemetry_on() and cancel is not None and not getattr(cancel, "_strata_prefill_done", False):
                                    ttft_ms = round(elapsed_s * 1000.0, 1)
                                    seg_last = getattr(self.engine, "last", None)
                                    if isinstance(seg_last, dict) and seg_last is not segment_before:
                                        r_now = int(seg_last.get("reused") or 0)
                                        if seg_last.get("prompt_read") is not None and seg_last.get("finish") != "cancel":
                                            r_now = max(r_now, max(0, len(ids) - int(seg_last["prompt_read"])))
                                        pms_now = seg_last.get("prompt_ms")
                                    else:
                                        live_r = getattr(cancel, "_strata_live_reused", None)
                                        r_now = int(live_r if live_r is not None else (getattr(self.engine, "reused", 0) or 0))
                                        hyd_r = max(
                                            int(getattr(cancel, "_strata_nvme_hydrated_tokens", 0) or 0),
                                            int(getattr(cancel, "_strata_merkle_cached_tokens", 0) or 0),
                                            int(getattr(cancel, "_strata_base_cloned_tokens", 0) or 0),
                                        )
                                        r_now = max(r_now, min(hyd_r, len(ids)))
                                        live_pms = getattr(cancel, "_strata_live_prompt_ms", None)
                                        eng_pms = getattr(self.engine, "progress_ms", None)
                                        pms_now = live_pms if (live_pms is not None and float(live_pms) > 0) else (
                                            float(eng_pms) if (eng_pms is not None and float(eng_pms) > 0) else ttft_ms
                                        )
                                    st_timings = {"ttft_ms": ttft_ms}
                                    if pms_now is not None:
                                        try:
                                            st_timings["prompt_ms"] = round(float(pms_now), 1)
                                        except (TypeError, ValueError):
                                            pass
                                    setattr(cancel, "_strata_ttft_ms", ttft_ms)
                                    setattr(cancel, "_strata_stream_reused", max(0, min(r_now, len(ids))))
                                    setattr(cancel, "_strata_stream_timings", st_timings)
                                    setattr(cancel, "_strata_prefill_done", True)
                                with self.status_lock:
                                    row = self.terminal_requests.get(request_id)
                                    if row is not None:
                                        row["first_engine_token_s"] = first_engine_token_s
                                        self._terminal_event_locked(request_id, "first_token")
                            if trace is not None and trace["first_token_s"] is None:
                                with self.status_lock:
                                    trace["first_token_s"] = round(time.perf_counter() - trace["_clock"], 3)
                            if t in self.stop_ids:
                                if force and parser.state == "reasoning" and parser.buf == THINK_END:
                                    opens = True    # #537: the held </think> was the end: the call opens there
                                    break
                                finish = "stop"
                                raw_ids.append(t)
                                break
                            raw_ids.append(t)
                            seg.append(t)
                            thinking_n += (parser.state in ("reasoning", "rcall") or getattr(parser, "reasoning_now", False))
                            run_len = run_len + 1 if t == run_tok else 1
                            run_tok = t
                            if self.repeat_stop_tokens and run_len >= self.repeat_stop_tokens:
                                repeated = True     # #606: a degenerate output, not an answer: end it here
                                break
                            piece = detok.push(t)
                            tail = (tail + piece)[-2:]
                            if inkling_special_ids is not None:
                                evs = cut(parser.feed_token(piece, is_special=(t in inkling_special_ids)))
                            else:
                                evs = cut(parser.feed(piece))
                            self._note(n, evs, st, rate)
                            last_print = self._progress(last_print, st=st)
                            for ev in evs:
                                if self.reasoning_loop_recovery and ev.kind == "reasoning":
                                    reasoning_text += ev.text or ""
                                if ev.kind in ("content", "tool_start", "tool_call"):
                                    answered = True
                                yield "event", ev
                            if evs:
                                last_out = time.perf_counter()
                            elif time.perf_counter() - last_out >= KEEPALIVE_S:
                                last_out = time.perf_counter()
                                yield "ping", None
                            if stops is not None and stops.hit is not None:
                                finish = "stop"         # gen.close() below STOPs the engine, as for a stop token
                                break
                            if (self.reasoning_loop_recovery and not recovery_count and parser.state == "reasoning"
                                    and n >= next_loop_check and not parser.buf and not parser.pending
                                    and not detok.pending()):
                                next_loop_check = n + LOOP_CHECK_EVERY
                                repeat_coverage = reasoning_repeat_coverage(reasoning_text)
                                if repeat_coverage >= LOOP_COVERAGE:
                                    if self.reasoning_loop_recovery == "stop":
                                        looped = True        # #728: end the reply here, as for a repeated token
                                        break
                                    if not emb:              # "recover": not for a request with pictures
                                        recover_prompt = focused_recovery_prompt(self.tok, ids, raw_ids)
                                        if recover_prompt is not None:
                                            break
                            if budget and (parser.state == "reasoning" or getattr(parser, "reasoning_now", False)):
                                thought += 1
                                # at a clean point: no tag held back, no character split across tokens
                                if thought >= budget and parser.clean and not detok.pending():
                                    wrap = True
                                    break
                            if force:
                                if any(ev.kind in ("tool_start", "tool_call") for ev in evs):
                                    force = None    # the model is writing a call of its own
                                elif parser.state == "content" and parser.clean and not detok.pending():
                                    opens = True
                                    break
                    except EngineNonFinite:
                        nonfinite = True
                    except EngineDied as e:
                        finish = "error"
                        self._say_died(e)
                        raise
                    except QueueWaitExpired:
                        finish = "error"
                        timed_out = True
                        raise
                    except ValueError as e:             # the engine's ERR line (it may have ended after it)
                        finish = "error"
                        print(f"[strata] the engine reported an error: {e}", flush=True)
                        raise
                    except GeneratorExit:               # the client went away: an engine that never acknowledges
                        leaving = True                  # the STOP below is ended, but no error replaces this
                        raise
                    finally:
                        try:
                            gen.close()             # STOP+drain to THIS request's DONE while still holding the
                            #                         fifo, so a stop-token break can't leave the shared engine
                            #                         queue mid-drain for the next request to read as its own DONE
                        except EngineSilent as e:   # #481: the STOP was never acknowledged: the engine is ended
                            finish = "error"
                            self._say_died(e)
                            if not leaving and not cancel.is_set():
                                raise
                        segment_done = getattr(self.engine, "last", None)
                        if segment_done is not None and segment_done is not segment_before:
                            segments.append(dict(segment_done))
                    if nonfinite and not cancel.is_set():
                        # #879: the engine emitted none of the poisoned window's tokens and reads its next prompt
                        # from token 0.  Nothing sent yet: the same request once more, unseen by the client
                        if n == 0 and not nf_retried:
                            nf_retried = True
                            # the retry reads from token 0: its DONE, not this one's, says what was reused
                            del segments[segments_before:]
                            print("[strata] the engine's logits became non-finite before the first token (#879); it "
                                  "dropped its cached state: sending the request again once", flush=True)
                            continue
                        if n == 0:
                            finish = "error"
                            print("[strata] the engine's logits became non-finite again on the retry (#879): the "
                                  "request ends with an error", flush=True)
                            raise EngineNonFinite("the model's output became non-finite (NaN) twice in a row "
                                                  "(#879); the engine has dropped its cached state - send the "
                                                  "request again")
                        print(f"[strata] the engine's logits became non-finite after {n} tokens (#879): the reply "
                              "ends here as \"length\"; the engine dropped its cached state, so the next request "
                              "reads its prompt from the start", flush=True)
                        finish = "length"
                        break
                    if recover_prompt is not None and not cancel.is_set() and n < max_new:
                        recovery_count += 1
                        # Only the two settings that keep the same words coming are raised (temperature to at
                        # least 1.0, presence penalty to at least 1.5): a client's top_p and top_k are never
                        # touched, and its own request dict is copied, not changed.
                        want = (max(1.0, float((sampling or {}).get("temperature") or 0)),
                                max(1.5, float((sampling or {}).get("presence_penalty") or 0)))
                        if want != tuple(float((sampling or {}).get(k) or 0)
                                         for k in ("temperature", "presence_penalty")):
                            sampling = {**(sampling or {}), "temperature": want[0], "presence_penalty": want[1]}
                        prompt = recover_prompt
                        with self.status_lock:
                            st["reasoning_recoveries"] = recovery_count
                        if trace is not None:
                            trace["reasoning_recoveries"] = recovery_count
                            trace["reasoning_repeat_coverage"] = round(repeat_coverage, 3)
                        print(f"[strata] repeated reasoning detected at {n} tokens "
                              f"(coverage={repeat_coverage:.3f}); resuming the same output with the low-effort "
                              "instruction (reasoning_loop_recovery)", flush=True)
                        continue
                    if (self.inkling and finish == "stop" and not close_retried and not answered and not wrap and not opens
                            and not repeated and not looped and (stops is None or stops.hit is None) and not cancel.is_set()
                            and max_new - n > 8):
                        # #6612 / #6620: the reply ended (its stop token) with no text and no call: the model wrote its hidden thinking and
                        # stopped, or stopped at once.  Never hand the client an empty reply: close the thinking if it is open, open the
                        # model's text turn, and let it answer, once.
                        close_retried = True
                        in_think = getattr(parser, "reasoning_now", False) and parser._dialect.state == "think"
                        extra = self.tok.encode(("<|end_message|>" if in_think else "") + "<|message_model|><|content_text|>", parse_special=True)
                        if max_new - n - len(extra) >= 1:
                            print("[strata] the reply ended with no answer" + (" inside its thinking" if in_think else "")
                                  + ": opening the answer and continuing once", flush=True)
                            for t in extra:
                                n += 1
                                raw_ids.append(t)
                                thinking_n += (parser.state in ("reasoning", "rcall") or getattr(parser, "reasoning_now", False))
                                evs = cut(parser.feed(detok.push(t)))
                                self._note(n, evs, st, rate)
                                for ev in evs:
                                    yield "event", ev
                            prompt = _append_tokens(prompt, seg, extra)
                            finish = "length"
                            continue
                    if (was_banned_step and seg and finish != "stop" and not (wrap or opens) and not cancel.is_set()
                            and not repeated and not looped and (stops is None or stops.hit is None) and n < max_new):
                        if parser.state not in ("reasoning", "rcall"):
                            budget = st["thinking_budget"] = None
                        prompt = _append_tokens(prompt, seg)
                        finish = "length"
                        continue
                    if (ban_ids and thinking and finish == "stop" and not was_banned_step
                            and think_eos_retries < 16 and not answered and not wrap and not opens
                            and not repeated and not looped and parser.state == "reasoning"
                            and not getattr(parser, "pending", None)
                            and parser.buf != THINK_END
                            and (stops is None or stops.hit is None) and not cancel.is_set() and n < max_new):
                        think_eos_retries += 1
                        if raw_ids and raw_ids[-1] in self.stop_ids:
                            raw_ids.pop()
                        print(f"[strata] end token inside thinking ({think_eos_retries}/16): stepping one token "
                              "with stop tokens banned (think_eos_ban)", flush=True)
                        ban_next_one = True
                        prompt = _append_tokens(prompt, seg)
                        finish = "length"
                        continue
                    if (self.reasoning_close_retry and thinking and finish == "stop" and not close_retried
                            and not answered and not wrap and not opens and parser.state == "reasoning"
                            and parser.buf != THINK_END         # #537: not after a held </think>, the end
                            and (stops is None or stops.hit is None) and not cancel.is_set()):
                        # #1053: the model wrote its reasoning and stopped before </think>: the client would get
                        # an empty answer.  Close the thinking once and let it answer.
                        close_retried = True
                        extra = self.tok.encode(REASONING_CLOSE.replace(THINK_END, self.think_end), parse_special=True)
                        if max_new - n - len(extra) >= 1:
                            print("[strata] the reply ended inside its thinking with no answer: closing the "
                                  "thinking once and continuing (reasoning_close_retry)", flush=True)
                            for t in extra:
                                n += 1
                                raw_ids.append(t)
                                thinking_n += parser.state in ("reasoning", "rcall")
                                evs = cut(parser.feed(detok.push(t)))
                                self._note(n, evs, st, rate)
                                for ev in evs:
                                    yield "event", ev
                            prompt = _append_tokens(prompt, seg, extra)
                            finish = "length"
                            continue
                    if (held and not (wrap or opens) and not cancel.is_set() and finish != "stop" and not repeated
                            and not looped and n < max_new and segments and segments[-1].get("finish") == "hold"
                            and len(segments) > segments_before):
                        # the engine stopped at the hold but the cut is not clean yet (a character split across
                        # tokens, a tag held back) or the reasoning count is short: on from the live session
                        prompt = _append_tokens(prompt, seg)
                        continue
                    if (hold.armed and not hold.calls and finish == "stop" and not (wrap or opens)
                            and not cancel.is_set() and not repeated and not looped
                            and parser.state != "reasoning" and not getattr(parser, "reasoning_now", False)
                            and (stops is None or (stops.hit is None and not stops.held))):
                        # (a): the model stopped (a request with tools).  Read the rest of its output here, as the
                        # end would: a call that is whole there goes out as one; when the reply ends in tool-call
                        # markup that is no call (held back, not sent), it is written again once
                        for ev in cut(parser.finish("stop")):
                            yield "event", ev
                        parser_done = True
                        dead = dead_markup_tail(hold.text) if hold.held and not hold.calls else None
                        if dead is not None:
                            names = [x for x in markup_names(hold.text) if x not in declared]
                            kind = "rejected" if names else dead[1]
                            near = closest_declared(names[0], declared) if names else None
                            retry_form = ("inkling" if self.parser_cls is InklingOutputParser
                                          else "hy4" if self.parser_cls is Hy4OutputParser
                                          else "json" if issubclass(self.parser_cls, JsonOutputParser)
                                          else "xml")
                            note = tool_retry_note(kind, names[:3], declared, near, form=retry_form)
                            if self.inkling:
                                extra = self.tok.encode(
                                    inkling_dialect.END_MSG + "<|message_user|><|content_text|>" + note
                                    + inkling_dialect.END_MSG + inkling_dialect.MSG_MODEL + (forced_text or ""),
                                    parse_special=True,
                                )
                            else:
                                extra = self.tok.encode(IM_END + "\n<|im_start|>user\n" + note + IM_END
                                                        + "\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                                                        + (forced_text or ""), parse_special=True)
                            if max_new - n - len(extra) >= TOOL_RETRY_MIN_ROOM:
                                dropped = hold.drop()
                                hold.armed = False          # one retry: its own reply goes out as it is written
                                markup_retried = {"reason": kind, "chars": len(dropped), "names": names[:3]}
                                with self.status_lock:
                                    t = self.totals
                                    t["tool_markup_retries"] = t.get("tool_markup_retries", 0) + 1
                                    t["tool_calls_unread"] = t.get("tool_calls_unread", 0) + parser.unread
                                print(f"[strata] the reply ended in tool-call markup that is no call ({kind}"
                                      + (f": {', '.join(names[:3])}" if names else "") + (f", closest declared "
                                      f"{near}" if near else "") + f"; {len(dropped)} characters held back): writing "
                                      "the reply's end again once (STRATA_TOOL_MARKUP_RETRY=0 turns this off)",
                                      flush=True)
                                max_new -= len(extra)       # the note is prompt: the reply keeps inside the context
                                prompt = _append_tokens(prompt, seg, extra)
                                parser = self.parser_cls(thinking=False, tools=with_history_tools(tools, sampling),
                                                         stream_tools=True, recover=self.tool_call_recovery,
                                                         declared_only=declared_only,
                                                         deferred=deferred or self.undeclared_tool_calls == "call")
                                detok, tail, parser_done, force, budget = Detokenizer(self.tok), "", False, None, None
                                if forced_text:     # a forced call (tool_choice): its opening again, read as
                                    for ev in cut(parser.feed(forced_text)):     # if the model had written it
                                        yield "event", ev
                                finish = "length"
                                continue
                        break
                    if not (wrap or opens) or cancel.is_set():
                        break
                    # #123: the thinking reached reasoning_budget_tokens.  Close it the way the model would (a
                    # short wrap-up and </think>) and let it answer: the next pass's prompt is this one plus what
                    # was generated plus the wrap-up, so the engine continues from the prefix it already holds.
                    # A forced call (tool_choice) is opened the same way: after the wrap-up, or where the
                    # thinking ended, after the blank line the template puts before a call.
                    if wrap:
                        wraps += 1
                        reached, opener = thought, ""
                        if self.inkling and INKLING_REWRAP_BUDGET > 0 and budget:
                            # #7084: the model may open a second thinking turn after the wrap-up; with the budget cleared nothing capped it (32,000 hidden
                            # tokens, an empty reply).  Keep it armed for such a turn, shorter; the second wrap-up also opens the text turn so the model answers.
                            budget = min(budget, INKLING_REWRAP_BUDGET)
                            st["thinking_budget"] = budget
                            thought = 0
                            if wraps >= 2 and not force:
                                opener = INKLING_ANSWER_OPENER
                        else:
                            budget = st["thinking_budget"] = None
                        text = (getattr(parser, "wrap_up", None) or REASONING_WRAP_UP.replace(THINK_END, self.think_end)) + opener + (force or "")
                    else:
                        text = "\n" * (2 - (len(tail) - len(tail.rstrip("\n")))) + force
                    force = None
                    extra = self.tok.encode(text, parse_special=True)
                    short = getattr(parser, "wrap_up_short", None)
                    if wrap and short and max_new - n - len(extra) < max(8, (max_new - n) // 2):
                        extra = self.tok.encode(short + (force or ""), parse_special=True)   # (Inkling: a bare <|end_message|> when room is short)
                    if max_new - n - len(extra) < 1:
                        break                       # no room left to answer: "length", as without a budget
                    if wrap:
                        print(f"[strata] thinking budget reached ({reached} tokens): wrapping up the thinking"
                              + (" (a thinking turn the model opened again: the answer is opened too)" if opener else ""),
                              flush=True)
                    for t in extra:
                        n += 1
                        raw_ids.append(t)
                        thinking_n += (parser.state in ("reasoning", "rcall") or getattr(parser, "reasoning_now", False))
                        evs = cut(parser.feed(detok.push(t)))
                        self._note(n, evs, st, rate)
                        for ev in evs:
                            yield "event", ev
                    if stops is not None and stops.hit is not None:
                        finish = "stop"
                        break
                    prompt = _append_tokens(prompt, seg, extra)
                if cancel.is_set():
                    finish = "cancel"
                elif looped:
                    print(f"[strata] the thinking repeated the same passages (coverage={repeat_coverage:.3f}) at "
                          f"{n} tokens: ended as \"length\" (reasoning_loop_recovery: \"stop\" in "
                          "strata-<model>.json; remove it to turn this off)", flush=True)
                elif repeated:
                    print(f"[strata] the reply repeated one token ({self.tok.decode([run_tok])!r}) "
                          f"{run_len} times in a row: ended as \"length\" (repeat_stop_tokens in "
                          "strata-<model>.json; 0 turns this off). If a new request with a short prompt does the "
                          "same, restart the server and report it (#606)", flush=True)
            except GpuBusy:
                # #3040 (PR #5044's approach): a batch engine can use up its BGEN retries before it has admitted this
                # request.  The monitor keeps an error row, but it is not a completed generation: no prompt tokens
                # and no part in the totals or latencies.  A continuation after native work keeps the old accounting.
                if not segments and n == 0:
                    admission_rejected = True
                    finish = "error"
                raise
            except GeneratorExit:                   # the client disconnected mid-stream
                finish = "disconnect"
                raise
            finally:
                # #266: settle this request's status, history and totals while still holding the fifo: once
                # it is released the next request sets its own status, which this must not record or clear
                with self.status_lock:
                    if st.get("busy") and not timed_out:
                        last = request_stats(segments)          # only this request's own DONEs count
                        started = st.get("started", time.time())
                        cvec = (getattr(self.engine, "info", {}) or {}).get("cvec", 0)
                        loaded = str(cvec) not in ("0", "", "None")
                        hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                        # #588: the share the GPU read over PCIe (--pcie-frac) or another GPU computed - not in
                        # the hit rate's lookups, which is the VRAM share of the rest (None: an older engine)
                        routed = (last.get("lookups") or 0) + (last.get("offloaded") or 0)
                        pcie_share = round(last["offloaded"] / routed, 3) \
                            if last.get("offloaded") is not None and routed else None
                        seen = 0 if admission_rejected else prompt_tokens_seen(len(ids), last)   # #471: < len(ids) when cancelled mid-read; #3040
                        if (inkling_images or (hy4_images and (getattr(self, "ling32", False) or getattr(self, "q4s", False)))) and not admission_rejected and finish != "cancel":
                            # Inkling's and Ling-3.2-Air's pictures are ONE placeholder id each in `ids`; the engine expands them to the picture's tokens and its DONE line
                            # counts those (the prompt it really read): that is the prompt_tokens a client is told
                            image_prompt_tokens = int(last.get("prompt_tokens") or 0)
                        record = ({
                            "id": request_id,
                            "projection": (sampling or {}).get("experimental_speed_projection") is not False
                            if loaded else None,
                            "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                            "gen": getattr(self.engine, "gen", None),       # #4636: the engine process this record is from
                            "prompt_tokens": seen, "reused": last.get("reused"), "output_tokens": n,
                            "first_engine_token_s": first_engine_token_s,
                            # the request's whole prompt, and the tokens read of it (None: an older engine)
                            "prompt_total": len(ids), "prompt_read": last.get("prompt_read"),
                            "reasoning_recoveries": recovery_count,
                            "reasoning_repeat_coverage": round(repeat_coverage, 3),
                            "engine_generated": last.get("generated"),
                            "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                            "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                            if n and (last.get("generated") or 0) >= 2 and last.get("decode_ms") else None,
                            "hit_rate": hit_rate, "pcie_share": pcie_share, "ram_blobs": last.get("ram_blobs"),
                            "file_blobs": last.get("file_blobs"), "file_mb": last.get("file_mb"),
                            # #457: the speculative drafts from the DONE line (None: the engine did not say)
                            "drafts_offered": last.get("drafts_offered"),
                            "drafts_accepted": last.get("drafts_accepted")})
                        if getattr(self.engine, "ling32_engine", False) is True:       # Ling-3.2-Air: the memory tier's numbers of this request (serve/ling32_kind.py stats_view)
                            record["ling32"] = ling32_kind.stats_view(getattr(self.engine, "info", None), last, getattr(self.engine, "stat", None))["last_request"]
                        if getattr(self.engine, "nemochonk_engine", False) is True:
                            record["nemochonk"] = nemochonk_kind.stats_view(getattr(self.engine, "info", None), last, getattr(self.engine, "stat", None))["last_request"]
                        self.history.append(record)
                        if not admission_rejected:                  # #3040: a refused admission did no work
                            t = self.totals
                            t["requests"] += 1
                            t["prompt_tokens"] += seen
                            t["reused"] += last.get("reused") or 0
                            t["output_tokens"] += n
                            t["prompt_ms"] += last.get("prompt_ms") or 0.0
                            t["decode_ms"] += last.get("decode_ms") or 0.0
                            t["drafts_offered"] += last.get("drafts_offered") or 0
                            t["drafts_accepted"] += last.get("drafts_accepted") or 0
                            ft0 = st.get("first_token")             # this request's own (#465: one per request)
                            self.latencies.observe(ft0 - started if ft0 else None, n,
                                                   (last.get("decode_ms") or 0.0) / 1000, time.time() - started)
                            fresh = getattr(self.engine, "last", None)
                            if fresh is not None and fresh is not before:      # the engine's clock for THIS request
                                timings = request_timings(seen, n, last)
                                self.last_timings = dict(timings, at=int(time.time())) if timings else None
                        self.last_request_at = time.time()
                        now = time.time()
                        el = now - st.get("started", now)
                        ft = st.get("first_token")
                        rate = answer_speed(last, n, now - ft if ft else None)
                        hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                        if hit_msg and pcie_share:
                            hit_msg += f" (+{pcie_share*100:.1f}% of the routed experts over PCIe)"
                        rate_txt = f"{rate:.1f} tok/s" if rate is not None else "no speed"
                        why = getattr(cancel, "_strata_cancel_why", None) if cancel.is_set() else None
                        why_msg = f": {why}" if why else ""
                        print(f"[strata] done: {n} tokens in {el:.0f} s ({rate_txt}) "
                              f"({finish}, cancel={cancel.is_set()}{why_msg}){hit_msg} "
                              f"[request {request_id}, {time.strftime('%Y-%m-%d %H:%M:%S')}]", flush=True)
                        if finish == "length" and parser.state in ("reasoning", "rcall"):   # #530
                            print("[strata] the reply reached max tokens while still thinking, so it has no "
                                  "answer: a thinking budget (reasoning_budget_tokens, in the request or in "
                                  "strata-<model>.json for every request) leaves room to answer", flush=True)
                        if os.environ.get("STRATA_DEBUG") and raw_ids:
                            print(f"[strata] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                            print(f"[strata] raw ids: {list(raw_ids)}", flush=True)
                    st["busy"] = False
                    st.pop("tail", None)                     # #212: the answer's end is not kept once it is done
                    st.pop("tool", None)
                    if par:
                        self.live_reqs.pop(id(st), None)
                        if self.live_reqs:              # the newest request still running
                            self.status.update(list(self.live_reqs.values())[-1][0])
                        else:
                            self.status.update(busy=False)
                            self.status.pop("tail", None)
                            self.status.pop("tool", None)
    except QueueCancelled:
        finish = "cancel"
        if _cache_telemetry_on() and cancel is not None:
            setattr(cancel, "_strata_prefill_done", True)
        yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                       "reasoning_tokens": 0, "reasoning_recoveries": 0}
        return
    except QueueWaitExpired:
        finish = "timeout"
        with self.status_lock:
            self.queue_timeouts += 1
        raise
    except Exception:
        finish = "error"
        raise
    finally:
        with self.status_lock:
            if queued_counted:
                self.status["queued"] -= 1
            self.terminal_requests.pop(request_id, None)
            event = {"stop": "finished", "length": "finished", "cancel": "cancelled",
                     "disconnect": "disconnected", "timeout": "timeout", "error": "error"}.get(finish, "error")
            self._terminal_event_locked(request_id, event, finish)
        if emb:
            Path(emb).unlink(missing_ok=True)
    if not parser_done:
        for ev in cut(parser.finish(finish)):
            answered = answered or ev.kind in ("content", "tool_start", "tool_call") and bool((ev.text or "").strip() or ev.kind != "content")
            yield "event", ev
    for ev in hold.release():                   # no retry (or its reply): the held text goes out as it is
        answered = answered or ev.kind in ("content", "tool_start", "tool_call") and bool((ev.text or "").strip() or ev.kind != "content")
        yield "event", ev
    hold.armed = False
    if (self.inkling and not answered and finish in ("stop", "length") and max_new and max_new > INKLING_ROOM_MIN_CAP
            and not cancel.is_set()):
        # Never a silent empty reply: nothing visible could be produced (the thinking took the whole token limit, or the model stopped with
        # nothing to say even after the retry above).  Say so in the answer; finish_reason stays as it is.
        note = (NO_ANSWER_LENGTH if finish == "length" else NO_ANSWER_STOP)
        print(f"[strata] no answer could be produced ({finish}, {n} tokens, {thinking_n} of them thinking): the reply says so", flush=True)
        yield "event", Event("content", note)
    if parser.rescued or parser.refused:
        self.totals["tool_calls_from_reasoning"] = self.totals.get("tool_calls_from_reasoning", 0) + parser.rescued
        print(f"[strata] tool calls inside the thinking: {parser.rescued} read as calls, {parser.refused} kept as "
              f"reasoning (quoted, or the turn did not end on a stop)", flush=True)
    if getattr(parser, "stray_think", 0):
        # #4077: the model wrote a closing think tag while thinking; the reasoning after it was sent as the answer
        self.totals["stray_think_closers"] = self.totals.get("stray_think_closers", 0) + parser.stray_think
        print(f"[strata] {parser.stray_think} extra closing think tag(s) in the answer were dropped (the model wrote one "
              "while thinking, so the rest of its reasoning went out as the answer; a call after it still counts)", flush=True)
    if getattr(parser, "notes", None):
        self.totals["tool_args_repaired"] = self.totals.get("tool_args_repaired", 0) + len(parser.notes)
        print(f"[strata] {len(parser.notes)} tool call argument(s) repaired: {'; '.join(sorted(set(parser.notes)))}", flush=True)
    rejected = []
    if parser.unread:
        named = getattr(parser, "unread_names", None)
        print(f"[strata] {parser.unread} <tool_call> block(s) in the answer did not read as a call of a declared "
              "tool and went back as text (a name the request did not declare, or a form the template does "
              "not use)" + (f"; the names the model wrote: {', '.join(named)}" if named else "")
              + "; the response carries them as strata_rejected_tool_calls, /metrics counts them", flush=True)
        with self.status_lock:
            self.totals["tool_calls_unread"] = self.totals.get("tool_calls_unread", 0) + parser.unread
        # #3796: the same names for the client (a machine-readable marker next to the text, which stays as the model wrote it)
        # #5904 / #5933 / #4622: plus the declared tool the name comes closest to, as a hint for the client or the
        # model's next turn.  Only a hint: the call is not run under that name (a guessed tool is a safety risk;
        # "undeclared_tool_calls": "call" stays the only way to run an undeclared call)
        rejected = []
        for nm in named or []:
            entry = {"name": nm, "reason": "undeclared"}
            near = closest_declared(nm, declared)
            if near:
                entry["closest_declared"] = near
            rejected.append(entry)
    if stops is not None and stops.hit is None and stops.held:
        # the held tail was not a stop string after all
        for ev in hold.push([Event("content", stops.flush())]):
            yield "event", ev
    if image_prompt_tokens > len(ids):
        prompt_total = image_prompt_tokens
    else:
        prompt_total = None
    done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
            "timings": timings, "reasoning_tokens": thinking_n,
            "reasoning_recoveries": recovery_count}
    if stops is not None and stops.hit is not None:
        done["stop_sequence"] = stops.hit
        if finish == "length":
            # #4035: the stop string was found and cut from the answer, so the answer ended at it: "stop", not the token cap that fell on the
            # same token (the Anthropic route already says stop_sequence)
            done["finish"] = "stop"
    if prompt_total:
        done["prompt_tokens"] = prompt_total          # (a request with pictures: with their tokens; the other APIs read this)
    if rejected:
        done["rejected_tool_calls"] = rejected
    if markup_retried is not None:
        done["tool_markup_retry"] = markup_retried
    if declared:
        # strata_unread_tool_markup (GUI-C-1116 reads it): the reply the client got ends in tool-call markup that is
        # no call and is not one of strata_rejected_tool_calls' (a declared name's block that does not read, a cut one)
        text = hold.reply_text()
        tail_markup = dead_markup_tail(text)
        if tail_markup is not None:
            said = {e["name"] for e in rejected}
            if not said.intersection(markup_names(text[tail_markup[0]:])):
                done["unread_tool_markup"] = {"reason": tail_markup[1], "chars": len(text) - tail_markup[0]}
        if "unread_tool_markup" not in done and hold.started - hold.finished and finish != "cancel" and not cancel.is_set():
            # a call the model had started (tool_start and argument pieces were sent) and the output ended inside - max tokens, or a
            # stop in the middle of it: no tool_call follows and no markup is in the answer's text to find above.  The client still
            # hears that the call was cut (chars 0: it is not in the text); the server's own retry (finish "stop", no call started)
            # never ran for it, and a cut by max tokens would only meet the same cap again.
            done["unread_tool_markup"] = {"reason": "cut_off", "chars": 0}
    if cancel is not None:
        setattr(cancel, "_strata_generated_ids", list(raw_ids))
    if _cache_telemetry_on():
        ttft_ms_done = round((first_engine_token_s if first_engine_token_s is not None else (time.perf_counter() - waiting)) * 1000.0, 1)
        if cancel is not None:
            setattr(cancel, "_strata_ttft_ms", ttft_ms_done)
            if timings:
                setattr(cancel, "_strata_last_timings", timings)
            if not getattr(cancel, "_strata_prefill_done", False):
                st_t = dict(timings) if isinstance(timings, dict) else {}
                st_t.setdefault("ttft_ms", ttft_ms_done)
                setattr(cancel, "_strata_stream_reused", int(done.get("reused") or 0))
                setattr(cancel, "_strata_stream_timings", st_t)
                setattr(cancel, "_strata_prefill_done", True)
        pt_eff = prompt_total if prompt_total else len(ids)
        done["cache_info"] = _build_cache_telemetry(
            self,
            sampling if isinstance(sampling, dict) else None,
            cancel,
            pt_eff,
            done["reused"],
            timings=timings,
            api=str(getattr(cancel, "_strata_api_kind", "openai") or "openai") if cancel is not None else "openai",
        )
    yield "done", done


SERVICE_METHODS = {
    "reserve_inference": reserve_inference,
    "release_inference": release_inference,
    "note_client_disconnect": note_client_disconnect,
    "ensure_loaded": ensure_loaded,
    "vram": vram,
    "load": load,
    "unload": unload,
    "metrics": metrics,
    "prometheus": prometheus,
    "v1_status": v1_status,
    "render_prompt": render_prompt,
    "prepare": prepare,
    "_note": _note,
    "_progress": _progress,
    "run": run,
    "_run": _run,
}
