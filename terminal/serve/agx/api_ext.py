"""AGX HTTP/SSE API extensions: /v1/responses/*, /v1/cache/warm, cache telemetry, NVML & keepalive."""
from __future__ import annotations

from serve.server_parts.base import SERVICE_TIER_REPORTED
from serve.server_parts.anthropic_api import THINKING_SIGNATURE

DS41_SLOT_KEEP_DEFAULT = "1"      # the engine keeps a displaced conversation in RAM and in the slot folder (see below)
DS41_SLOT_GB_DEFAULT = "2"        # the folder's cap in GB (a 6.5K-token conversation is about 17 MB)


def deepseek_slot_env(env: dict, cfg: dict) -> None:
    """DeepSeek-V4.1 only.  The engine sets a conversation aside when another request takes the model and takes it back
    at its checkpoints (agents and sub-agents that take turns do not read their prompts again).  STRATA_DS4_SLOT_KEEP
    switches it (the default above; a config's env or the shell wins); the folder is `ds4-slots` next to the run log, in
    Strata's data folder (STRATA_DS4_SLOT_DIR names another), and the engine caps it (STRATA_DS4_SLOT_GB, 2 here, 16 in the engine) and
    removes what is older than a week or not this model's.  On by default; STRATA_DS4_SLOT_KEEP=0 turns it off."""
    env.setdefault("STRATA_DS4_SLOT_KEEP", DS41_SLOT_KEEP_DEFAULT)
    env.setdefault("STRATA_DS4_SLOT_GB", DS41_SLOT_GB_DEFAULT)
    log = cfg.get("log")
    if "STRATA_DS4_SLOT_DIR" not in env and log:
        env["STRATA_DS4_SLOT_DIR"] = str(Path(log).parent / "ds4-slots")



def child_env(cfg: dict, *, offline: bool = False) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    env = arena_env(quiet_crash_env(dict(os.environ)))   # no debugger on a user's machine (ggml's abort path forks gdb); glibc arenas capped (strata_control/childenv.py)
    if gpu_all_off(cfg):                             # every card Off: the engine sees none (a CPU engine runs; the others say so at start)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
        if cfg.get("backend") == "sycl":
            env["ZE_AFFINITY_MASK"] = ""
            env["ONEAPI_DEVICE_SELECTOR"] = ""
    elif cfg.get("backend") == "sycl":               # Intel Arc (Level Zero / SYCL): expose only selected cards in Helper..Main order
        sycl_cards = ordered_gpus(cfg)
        if sycl_cards:
            env["ZE_AFFINITY_MASK"] = ",".join(str(i) for i in sycl_cards)
            env.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu")
    elif hip_visible(cfg) and cfg.get("backend") == "hip":   # AMD: numbered as HIP numbers them (hip_visible)
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in hip_visible(cfg))
    elif gpu_list(cfg):                              # issue #51: the GPU(s) to run on, numbered as nvidia-smi does; CUDA's
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # own default order (fastest first) can number the cards otherwise
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in ordered_gpus(cfg))
    for k, v in (cfg.get("env") or {}).items():      # engine settings the config carries (AMD: the GEMM tuning table)
        env[str(k)] = str(v)
    if (cfg.get("arch") or "") == "deepseek41":      # (only this engine reads these; Qwen's environment is untouched)
        deepseek_slot_env(env, cfg)
    qwen4_kind.with_exact_default_env(cfg, env)      # a .strata build on a matched Strix Halo / a gfx1100: the engine's EXACT switches (a name of the person's in the environment or the config wins, =0 too)
    if qwen4_kind.is_qwen4(cfg):                     # #8413: a Windows start of the GGUF build keeps RAM free for the system (STRATA_RAM_KEEP_GIB; a value of the person's stays)
        qwen4_kind.with_ram_keep_env(cfg, user_args.merge(list(cfg.get("args") or []), user_args.capture(cfg)), env)
        qwen4_kind.with_batch_slot_env(cfg, user_args.merge(list(cfg.get("args") or []), user_args.capture(cfg)), env)      # a main-route tier with several requests at once: the slots' K/V grows on demand (the engine reserves the whole context per slot otherwise)
        qwen4_kind.with_dense_arena_env(cfg, user_args.merge(list(cfg.get("args") or []), user_args.capture(cfg)), env)     # a main-route tier on NVIDIA: the dense projections in one VRAM slab (more expert slots)
        qwen4_kind.with_rtx30_exact_env(cfg, user_args.merge(list(cfg.get("args") or []), user_args.capture(cfg)), env)      # one discrete RTX 30 (sm_86) card of 20 GiB or more: the engine's bit-exact kernels (STRATA_RTX30_Q4_EXACT=1; a name of the person's, =0 too, wins)
    # #6497: honor an explicit CPU thread cap (`--pool-workers N` or `threads`) in OpenMP/BLAS runtimes too unless
    # the user already set OMP_NUM_THREADS explicitly.
    pw = _configured_pool_workers(cfg)
    if pw is not None and "OMP_NUM_THREADS" not in env:
        env["OMP_NUM_THREADS"] = str(pw)
    # 0.2.17 (owner 11-19): the route tail skip is Off unless the person turned it on (STRATA_ROUTE_TAIL_SKIP=7 in the config or in their own environment).
    # The engine's own rule for an unset value is rank 7, so an unset one is set to 0 here, for a config made before 0.2.17 too.
    qwen4_kind.with_verify_async_env(cfg, env)       # #7967: a Windows Radeon RX 9000 launches the verify window from a helper thread (a value of the person's stays)
    speed_switches.engine_env_defaults(env)
    pre26_metal_defaults(env, cfg)
    # Strict offline reaches children through the environment, because a tool subprocess or a model
    # loader is code this server does not own. Applied last so a profile's own `env` cannot remove
    # the policy by naming the same variable.
    if offline:
        try:
            from strata_control import offline as offline_policy
            env.update(offline_policy.OFFLINE_ENV)
        except ImportError:
            # The policy module is part of the application; without it, refuse rather than silently
            # running a child with network access under a flag that promised otherwise.
            env["STRATA_OFFLINE"] = "1"
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    if cfg.get("backend") == "hip":
        hip_env_guard(env, cfg)
        note = sh_stream_warning(env, cfg)
        if note:
            print(note, flush=True)
        auto = hip_auto_devices(cfg, env)
        if auto:
            env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in auto)
    return env


def vision_env(cfg: dict, env: dict, archs: dict[int, str] | None = None) -> dict:
    """The image encoder's environment: the engine's, unless the config's vision section names its own "cuda_device"
    (numbered like nvidia-smi) - then the encoder runs on that card alone, so a spare GPU can hold it while the engine
    keeps all of its own cards' VRAM (#408, Efs-O).  The section's own "env" goes on top, for the encoder alone: the config's
    top-level "env" reaches the encoder too, so a setting meant only for it (#4668: {"GPU_MAX_HW_QUEUES": "1"}, when the encoder
    shares a gfx1030 card with the engine and their compute queues together exceed the 8 the kernel gives that card) would
    otherwise cap the engine as well.  Without either, nothing changes."""
    vision = cfg.get("vision") or {}
    dev = vision.get("cuda_device")
    if dev is None and cfg.get("backend") == "hip":
        dev = vision_card_off_igpu(env, archs)
    own = vision.get("env") or {}
    if dev is None and not own:
        return env
    env = dict(env)
    vis_key = "HIP_VISIBLE_DEVICES" if cfg.get("backend") == "hip" else "CUDA_VISIBLE_DEVICES"
    if dev is not None:
        if isinstance(dev, str) and dev.strip().lower() in ("auto", "max_free"):
            resolved = _resolve_vision_gpu_dev(dev, visible_raw=env.get("CUDA_VISIBLE_DEVICES"))
            dev = resolved
        if dev is not None:
            if cfg.get("backend") != "hip":
                env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env[vis_key] = str(dev)
    for k, v in own.items():
        ks, vs = str(k), str(v)
        if ks in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES") and vs.strip().lower() in ("auto", "max_free"):
            resolved = _resolve_vision_gpu_dev(vs, visible_raw=env.get("CUDA_VISIBLE_DEVICES"))
            if resolved is not None:
                if ks == "CUDA_VISIBLE_DEVICES":
                    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                env[ks] = str(resolved)
            else:
                env.pop(ks, None)
        else:
            env[ks] = vs
    return env


def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round. After the last tool round, one final
    reply uses the results already obtained, with no tools offered or executed.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's)."""
    max_rounds = int(hub.settings["max_rounds"])
    total, rounds, done = 0, 0, None
    finalizing = False
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, cancel, declared_only=True):
            if kind == "done":
                done = x
                continue
            if kind == "event":
                ev: Event = x
                if ev.call is not None and ev.call.name in mcp_names:
                    if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                        yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                    elif ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue                             # its argument pieces are not streamed to the client
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        run_them = calls and not own_calls and not finalizing and done["finish"] == "stop" and not cancel.is_set()
        if not run_them:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        results = []
        for c in calls:
            s, tool = hub.routes().get(c.name, (None, c.name))
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None,
                          "tool": tool, "arguments": c.arguments, "round": rounds}
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alives, which is how a client that went away (the web app's Stop) is noticed during a slow tool.
            box = {}

            def work(c=c, box=box):
                try:
                    box["r"] = hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        yield "ping", None
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                break
            r = box["r"]
            print(f"[strata] tool {c.name}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r.get("model_content", r["text"]) if svc.has_vision() else r["text"])
            yield "mcp", {"event": "result", "id": c.id,
                          **({"images": r["images"], "vision": svc.has_vision()} if r.get("images") else {}),
                          **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")}}
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        messages.append({"role": "assistant", "content": "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning).strip()} if reasoning else {}),
                         "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls]})
        messages += [{"role": "tool", "content": r} for r in results]
        if rounds >= max_rounds:
            finalizing = True
            tools = None
            system_end = next((index for index, message in enumerate(messages)
                               if message.get("role") not in ("system", "developer")), len(messages))
            messages.insert(system_end, {"role": "system", "content":
                f"The tool-use limit of {max_rounds} rounds has been reached. No tools are available for this final "
                "reply. Answer the user's original request in their language using the results already obtained. "
                "Explain any gaps in the available evidence. Do not request or emit further tool calls."})
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
        try:
            with svc.admit_preparing(cancel):
                ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, cancel=cancel, as_array=_zero_copy_ids_enabled())
        except ClientGone:                                      # #1999: the client left while a picture was prepared
            done = {**done, "finish": "cancel"}
            break
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None, force=None):
    """`run`: the events to send instead of Service.run's (run_with_mcp); its ("mcp", {...}) items become chunks with
    an empty delta and a `strata_mcp` field, which only the web app reads.  `force`: see Service.run."""
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    model = svc.model_for(req)
    # llama.cpp's flag, and its default: a client that wants prompt progress asks for it, and nothing changes for one
    # that does not.  Strata already sends a keep-alive comment on every PP line, so this only fills that line in.
    want_progress = bool(req.get("return_progress"))

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    # #2391: the role-only chunk goes out right before the first data chunk, not before the prompt is read: a client
    # that times the first data chunk (llama-benchy's TTFR / est_ppt) would otherwise see a prefill of ~0 ms.  vLLM
    # and llama.cpp send it with the engine's first output too.  The keep-alive comments are not data and go first.
    opened = False

    def first():
        nonlocal opened
        if opened:
            return ()
        opened = True
        return (chunk({"role": "assistant", "content": ""}),)

    lp = LogprobEntries(svc, allowed_ids(req), cancel) if top_logprobs(req) is not None else None

    _lp_openai_compat = os.environ.get("STRATA_LOGPROBS_OPENAI_COMPAT", "0") == "1"

    def with_lp(c, key):
        got = lp.spell(svc.engine, c["choices"][0]["delta"][key]) if lp is not None else None
        if got:
            if _lp_openai_compat and key == "reasoning_content":
                c["choices"][0]["logprobs"] = {"content": got, "reasoning_content": got}
            else:
                c["choices"][0]["logprobs"] = {key: got}
        return c
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    finished = set()                               # ... and the ones whose final tool_call came (#211)
    allow_parallel = (not _cache_telemetry_on()) or (req.get("parallel_tool_calls", True) is not False)
    allowed_call_id = None
    answered_done = False                          # the run's own end (its "done" event) arrived
    born = getattr(svc.engine, "gen", None)        # the engine process this request is on (read again with every event: a start inside the run is its own)
    for kind, x in run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel, force=force, declared_only=True):
        born = getattr(svc.engine, "gen", born)
        if kind == "ping":
            # a PP line: the prompt is being read and there is nothing to say yet.  It used to be only the SSE comment;
            # now it carries the progress when the client asked, and stays the comment when there is nothing to report.
            pp = prompt_progress(svc) if want_progress else None
            if pp is not None:
                yield from first()
            yield None if pp is None else {**chunk({}), "prompt_progress": pp}
        elif kind == "mcp":
            yield from first()
            c = chunk({})
            c["strata_mcp"] = x
            yield c
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                yield from first()
                yield with_lp(chunk({"reasoning_content": ev.text}), "reasoning_content")
            elif ev.kind == "content" and ev.text:
                yield from first()
                yield with_lp(chunk({"content": ev.text}), "content")
            elif ev.kind == "tool_start":
                if not allow_parallel:
                    if allowed_call_id is not None and ev.call.id != allowed_call_id:
                        continue
                    allowed_call_id = ev.call.id
                streamed[ev.call.id] = calls
                calls += 1
                yield from first()
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name, "arguments": ""}}]})
            elif ev.kind == "tool_args":
                if not allow_parallel and ev.call.id != allowed_call_id:
                    continue
                if ev.call.id not in streamed:
                    continue
                yield from first()
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
            elif ev.kind == "tool_call":
                if not allow_parallel:
                    if allowed_call_id is not None and ev.call.id != allowed_call_id:
                        continue
                    allowed_call_id = ev.call.id
                yield from first()
                yield chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name,
                                                          "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]})
                calls += 1
        else:
            answered_done = True
            # a streamed call without its final tool_call is one the output ended inside: not "tool_calls" (#211)
            yield from first()                     # an empty answer still opens with the role
            whole = calls and streamed.keys() <= finished
            finish = "tool_calls" if whole and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
            last = chunk({}, finish)
            pt = x.get("prompt_tokens", len(ids))     # after MCP rounds: the last round's prompt
            last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                             "total_tokens": pt + x["completion_tokens"],
                             # the part of the prompt the conversation cache already held (OpenAI's field)
                             "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0},
                             "completion_tokens_details": {"reasoning_tokens": x.get("reasoning_tokens") or 0},
                             "service_tier": SERVICE_TIER_REPORTED}
            timings = x.get("timings") or {}
            if _cache_telemetry_on():
                if "draft_n_accepted" in timings:
                    last["usage"]["completion_tokens_details"]["accepted_prediction_tokens"] = timings["draft_n_accepted"]
                if "draft_n" in timings and "draft_n_accepted" in timings:
                    last["usage"]["completion_tokens_details"]["rejected_prediction_tokens"] = max(0, timings["draft_n"] - timings["draft_n_accepted"])
                cinfo = x.get("cache_info")
                if not isinstance(cinfo, dict):
                    cinfo = _build_cache_telemetry(svc, req, cancel, pt, x.get("reused") or 0, timings=timings, api="openai")
                last["usage"]["prompt_tokens_details"]["cache_write_tokens"] = cinfo["cache_write_tokens"]
                last["usage"]["prompt_tokens_details"]["cache_write_tokens_details"] = dict(cinfo["cache_write_tokens_details"])
                last["strata_cache"] = dict(cinfo["strata_cache"])
            if _cache_telemetry_on() and isinstance(req.get("service_tier"), str) and req["service_tier"].strip():
                last["service_tier"] = req["service_tier"].strip()
            if req.get("strata_predict"):
                got = getattr(svc.engine, "last", None) or {}
                if got.get("pred_drafted") and "pred_accepted" in got:
                    last["usage"]["completion_tokens_details"].update(
                        accepted_prediction_tokens=got["pred_accepted"],
                        rejected_prediction_tokens=max(0, got["pred_drafted"] - got["pred_accepted"]))
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            if x.get("rejected_tool_calls"):
                last["strata_rejected_tool_calls"] = x["rejected_tool_calls"]     # #3796: only when a call was refused as undeclared
            if x.get("unread_tool_markup"):
                last["strata_unread_tool_markup"] = x["unread_tool_markup"]
            yield last
    if not answered_done and not cancel.is_set():
        # Every admitted request ends with a "done" event that carries its finish reason. A run that simply stopped (a 200 with one chunk and no
        # finish_reason, in 0.2 s, while the engine never logged the request: #3961) used to read to the client as an empty answer that worked, and
        # /health stayed ok. It is an error now, counted in the log, so a client's retry can tell it from an answer.
        print("[strata] a request ended without an answer and without a finish reason; it is answered as an error", flush=True)
        # the engine is ended so "the next request restarts it" is true - but only that engine process, and only while nobody is on it (the turn is taken
        # without waiting): this runs after the run released its turn, and a request admitted since must not be killed by it
        ended = svc.end_engine_if_unchanged(born)
        lost = EngineDied("the engine ended the request without an answer")
        lost.restarts = bool(ended)                 # "the next request restarts it" only where the engine really was ended (not with batch slots, replicas, another request on it)
        raise lost


def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, deferred=False):
    mid = "msg_" + uuid.uuid4().hex[:24]
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": svc.model_for(req), "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0, "service_tier": SERVICE_TIER_REPORTED}}}
    index, open_kind, used_tool = -1, None, False

    def close():
        if open_kind == "thinking":
            yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                          "delta": {"type": "signature_delta", "signature": THINKING_SIGNATURE}}
        yield "content_block_stop", {"type": "content_block_stop", "index": index}

    tc_req = req.get("tool_choice")
    allow_parallel = (
        (not _cache_telemetry_on())
        or (
            req.get("parallel_tool_calls", True) is not False
            and not (isinstance(tc_req, dict) and tc_req.get("disable_parallel_tool_use") is True)
        )
    )
    allowed_call_id = None
    streamed, finished = set(), set()              # calls sent piece by piece; those whose final tool_call came (#211)
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, declared_only=True,
                           deferred=deferred):
        if kind == "ping":
            yield None
            continue
        if kind == "event":
            ev: Event = x
            if ev.kind == "tool_args":
                if not allow_parallel and ev.call.id != allowed_call_id:
                    continue
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                continue
            if ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
                continue
            if ev.kind in ("tool_start", "tool_call") and not allow_parallel:
                if allowed_call_id is not None and ev.call.id != allowed_call_id:
                    continue
                allowed_call_id = ev.call.id
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if ev.kind == "tool_start":
                streamed.add(ev.call.id)
                used_tool = True
            if open_kind != want or want == "tool_use":
                if open_kind is not None:
                    yield from close()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": THINKING_SIGNATURE},
                         "text": {"type": "text", "text": ""},
                         "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "thinking_delta", "thinking": ev.text}}
            elif want == "text":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": ev.text}}
            elif ev.kind == "tool_start":
                pass                                # its input follows as tool_args pieces
            else:
                used_tool = True
                yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}}
        else:
            if open_kind is not None:
                yield from close()
            stop = "stop_sequence" if x.get("stop_sequence") is not None else \
                "tool_use" if used_tool and streamed <= finished and x["finish"] == "stop" else \
                {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
            # the final counts (message_start could only say the whole prompt): what was read now stays for the next
            # request, a cache write; input_tokens keeps the last token, as 0 makes Claude Code count the prompt twice (#1013)
            whole = max(len(ids), int(x.get("prompt_tokens") or 0))     # (pictures: their tokens count)
            reused = max(0, min(x.get("reused") or 0, whole - 1))
            read_now = whole - reused
            delta_event = {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": x.get("stop_sequence")},
                           "usage": {"input_tokens": 1, "cache_creation_input_tokens": read_now - 1,
                                     "cache_read_input_tokens": reused, "output_tokens": x["completion_tokens"], "service_tier": SERVICE_TIER_REPORTED}}
            if _cache_telemetry_on():
                cinfo = x.get("cache_info")
                if not isinstance(cinfo, dict):
                    cinfo = _build_cache_telemetry(svc, req, cancel, whole, reused, timings=x.get("timings"), api="anthropic")
                opts_a = _parse_cache_control_options(req, api="anthropic")
                anth_long = (
                    opts_a.get("anthropic_ttl_label") == "1h"
                    or opts_a.get("ttl_label") in ("1h", "12h", "24h")
                    or (opts_a.get("ttl_seconds") is not None and opts_a["ttl_seconds"] >= 3600.0)
                )
                cc_write = max(0, read_now - 1)
                delta_event["usage"]["cache_creation"] = (
                    {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": cc_write}
                    if anth_long
                    else {"ephemeral_5m_input_tokens": cc_write, "ephemeral_1h_input_tokens": 0}
                )
                delta_event["usage"]["output_tokens_details"] = {"thinking_tokens": int(x.get("reasoning_tokens") or 0)}
                delta_event["strata_cache"] = dict(cinfo["strata_cache"])
            if x.get("rejected_tool_calls"):
                delta_event["strata_rejected_tool_calls"] = x["rejected_tool_calls"]     # #3796
            if x.get("unread_tool_markup"):
                delta_event["strata_unread_tool_markup"] = x["unread_tool_markup"]
            yield "message_delta", delta_event
            yield "message_stop", {"type": "message_stop"}


def body_limit() -> int:
    """The most a request body may hold, in bytes (read into memory): 256 MiB, which is a million-token conversation
    with room to spare; STRATA_MAX_BODY_MIB changes it (0 or an unreadable value: the default).  A larger one is
    answered 413 before it is read (a Content-Length of 10 TB used to be read until the client gave up)."""
    try:
        mib = int(os.environ.get("STRATA_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return mib << 20 if mib > 0 else CHUNKED_BODY_MAX


def make_handler(svc: Service):
    _http_keepalive = os.environ.get("STRATA_HTTP_KEEPALIVE", "0") == "1"
    _tcp_nodelay = os.environ.get("STRATA_HTTP_TCP_NODELAY", "1").strip() != "0"

    class Handler(BaseHTTPRequestHandler):
        timeout = PEER_STALL_S
        protocol_version = "HTTP/1.1" if _http_keepalive else "HTTP/1.0"   # opt-in keep-alive for JSON; SSE still closes
        disable_nagle_algorithm = _tcp_nodelay

        record = None                                       # #332: this request's monitor record, if kept
        watch_done = None                                   # #430 #431: stops this request's disconnect watcher
        cancel_event = None                                 # active generation owned by this handler
        body_read = False                                   # whether a handler took this request's body
        DRAIN_SECONDS = 5                                   # the longest an unread body is read and dropped

        def setup(self):
            # StreamRequestHandler.setup() initializes self.connection = self.request and calls
            # setsockopt without catching OSError when disable_nagle_algorithm is True. Keep the
            # class attribute intact for introspection, run super().setup() first, then apply
            # TCP_NODELAY safely so mock/non-TCP sockets never raise OSError.
            self.disable_nagle_algorithm = False
            try:
                super().setup()
            finally:
                del self.disable_nagle_algorithm
            if self.disable_nagle_algorithm:
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass

        def log_message(self, fmt, *args):
            pass

        def handle_one_request(self):
            self.answer_started = False
            with _request_hash_scope():
                super().handle_one_request()
            self._drain_body()

        def send_response(self, code, message=None):
            self.answer_started = True                 # a malformed-request answer can only replace one not yet begun
            super().send_response(code, message)

        def _chunked(self) -> bool:
            """#893: a body sent as Transfer-Encoding: chunked (a relay or proxy that does not buffer it).  By RFC 9112
            it wins over a Content-Length."""
            te = self.headers.get("Transfer-Encoding", "") or ""
            return te.split(",")[-1].strip().lower() == "chunked"

        def _read_chunked(self, limit: int, keep: bool = True, deadline: float | None = None) -> bytes:
            """Decode a chunked body: at most `limit` bytes (BadBody 413 beyond it - the size is checked before a chunk
            is read, so a huge announced chunk is never allocated), BadBody 400 for a malformed one.  keep=False reads
            and drops it (the drain); `deadline` (monotonic) ends the read early."""
            parts, total = [], 0
            while True:
                if deadline is not None:
                    wait = deadline - time.monotonic()
                    if wait <= 0:
                        return b"".join(parts)
                    self.connection.settimeout(wait)
                line = self.rfile.readline(1025)
                if not line.endswith(b"\n"):
                    raise BadBody(400, "malformed chunked request body")
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise BadBody(400, "malformed chunk size in the request body") from None
                if size < 0:
                    raise BadBody(400, "malformed chunk size in the request body")
                if size == 0:
                    for _ in range(64):                       # the trailers, including the final blank line
                        trailer = self.rfile.readline(8193)
                        if trailer == b"\r\n":
                            return b"".join(parts)
                        if not trailer.endswith(b"\r\n"):
                            raise BadBody(400, "malformed or incomplete chunked request trailers")
                    raise BadBody(400, "too many chunked request trailers")
                total += size
                if total > limit:
                    self.close_connection = True
                    raise BadBody(413, f"the request body is larger than {limit >> 20} MiB")
                left = size
                while left > 0:
                    piece = self.rfile.read(min(left, 1 << 20))
                    if not piece:
                        raise BadBody(400, "the chunked request body ended early")
                    left -= len(piece)
                    if keep:
                        parts.append(piece)
                if self.rfile.read(2) != b"\r\n":
                    raise BadBody(400, "malformed chunked request body")

        def _body(self) -> bytes:
            self.body_read = True
            limit = body_limit()
            if self._chunked():
                return self._read_chunked(limit)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True               # the body is not read: the connection ends with the answer
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(STRATA_MAX_BODY_MIB raises the limit)")
            return self.rfile.read(length)

        def _drain_body(self):
            """An answer sent before the body was read (a 401, a 403, /load, a method with no handler) must not close
            the connection on unread bytes: the close then sends a reset, and a client that sends its body after the
            headers (http.client, urllib, requests) gets a connection error instead of the answer.  So the body is
            read and dropped here, once, after an answer, in pieces so that its size is never held in memory.  What
            has not arrived DRAIN_SECONDS later is left unread: the limit is time, so that a conversation of many
            megabytes, at any speed the client has, still gets its answer."""
            headers = getattr(self, "headers", None)
            if self.body_read or headers is None:
                return
            if self._chunked():
                try:
                    self._read_chunked(body_limit(), keep=False, deadline=time.monotonic() + self.DRAIN_SECONDS)
                except (BadBody, OSError):
                    self.close_connection = True
                return
            try:
                left = int(headers.get("Content-Length", 0))
            except ValueError:
                return
            if left <= 0:
                return
            deadline = time.monotonic() + self.DRAIN_SECONDS
            try:
                while left > 0 and (wait := deadline - time.monotonic()) > 0:
                    self.connection.settimeout(wait)         # a client that never sends what it announced
                    piece = self.rfile.read1(min(left, 1 << 20))   # one socket read: read() would wait for it all
                    if not piece:
                        break
                    left -= len(piece)
            except OSError:
                pass

        def parse_request(self):
            """Without an API key, every request (any method) first passes the Host check: DNS rebinding protection
            (host_allowed).  With a key a rebinding page cannot authenticate, so the check is skipped: tunnels and
            proxies that pass their own name on keep working."""
            if not super().parse_request():
                return False
            host = self.headers.get("Host")
            if svc.api_key or host_allowed(host, svc.host_names, "*" in svc.allowed_hosts):
                return True
            print(f"[strata] refused a request for Host {host!r} from {self.client_address[0]}: not a name this server "
                  f"answers to (add it to \"allowed_hosts\" in the config or STRATA_ALLOWED_HOSTS, or set an API key)",
                  flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"Host {host!r} is not allowed (DNS rebinding protection). Reaching Strata under this "
                             f"name on purpose? Add it to \"allowed_hosts\" in the config (strata-<model>.json) or to "
                             f"the STRATA_ALLOWED_HOSTS environment variable, or set an API key (\"api_key\"), which "
                             f"turns this check off"}})
            return False

        def _foreign_page(self, body: bool = True) -> bool:
            """Without an API key, a /v1 POST from a browser page of another site (any site can POST text/plain
            there without a CORS preflight) would burn GPU time: an Origin header must name an allowed page, and
            then the body must be JSON.  No Origin (curl, the SDKs, other servers): any content type, as before.
            The /v1 foreign-Origin rule (owner 11-16, the same contract as the app host's /v1): an Origin header
            that is present but empty is another site too, and GET /v1 goes through the same check (body=False:
            no content type to check)."""
            origin = self.headers.get("Origin")
            if svc.api_key or origin is None:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), svc.host_names,
                                  [*svc.trusted_origins, *svc.cors_origins]):
                print(f"[strata] refused an API request from the web page {origin!r} (no API key; add its host to "
                      f"\"allowed_hosts\" or its origin to \"cors_origins\" in the config)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; set \"api_key\", "
                                 f"or add the page's host to \"allowed_hosts\" (or its origin to \"cors_origins\") "
                                 f"in the config"}})
                return True
            if body and not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def end_headers(self):
            # HTTP/1.0 without keep-alive: the server closes the connection after every response.  Say so, or a
            # client that pools connections (.NET's SocketsHttpHandler) can put its next request on this socket
            # before the close reaches it, and that request fails with "response ended prematurely" without the
            # server ever reading it (a .NET agent app, 2026-10-03: 25 of ~1000 requests, 1-24 ms after the previous answer).
            if not _http_keepalive:
                self.send_header("Connection", "close")
            super().end_headers()

        def _watch_client(self, cancel: threading.Event) -> None:
            """#430 #431: cancel the request as soon as its client hangs up.  A non-streamed request writes nothing
            until it ends, and a streamed one only a keep-alive per prompt chunk (and the first write after a hang-up
            usually still succeeds), so a dropped request kept the engine busy until its answer or the whole prompt
            was done.  Every 0.5 s: the socket readable with nothing to read (EOF) means the client closed it.  A
            request is HTTP/1.0 and fully read here, so no later bytes are expected - data is not a hang-up."""
            done = self.watch_done = threading.Event()
            self.cancel_event = cancel
            # #5004 (the config's "api_keys"): carry the key this request arrived on to Service.run(), where the
            # per-key limits count it.  Every inference path watches its cancel Event right after creating it.
            cancel._strata_key = getattr(self, "key_id", None)
            with svc.status_lock:
                svc.active_cancels.add(cancel)
            sock = self.connection

            def watch():
                while not done.wait(0.5) and not cancel.is_set():
                    try:
                        readable, _, _ = select.select([sock], [], [], 0)
                        gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError):            # the socket was closed here: the request has ended
                        return
                    if gone and not done.is_set():
                        self._note(outcome="disconnected")
                        svc.note_client_disconnect(cancel, "the client closed its connection (seen by the 0.5 s watcher)")
                        return

            threading.Thread(target=watch, daemon=True, name="strata-client-watch").start()

        def _note(self, **values):
            """#332: what the monitor shows about this request (nothing when the monitor is off)."""
            if self.record is not None:
                with svc.status_lock:
                    self.record.update(values)

        def _cors(self):
            """#321: CORS headers for an API path (/v1/*) and an origin the config lists in cors_origins - nothing
            otherwise, so a browser keeps every other page away from the API, /settings, /unload and the MCP tools."""
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in svc.cors_origins:
                allow = "*"
            elif origin and origin in svc.cors_origins:
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS" if (_responses_store_on() or _cache_telemetry_on()) else "GET, POST, OPTIONS")
            # the headers the preflight asks for (SDKs add their own; "*" does not cover Authorization)
            asked = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers",
                             asked or "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta")
            if _cache_telemetry_on():
                self.send_header(
                    "Access-Control-Expose-Headers",
                    "X-Strata-Cache-Status, X-Strata-Cache-Tier, X-Strata-Cache-Cached-Tokens, "
                    "X-Strata-Cache-TTL-Seconds, X-Strata-Cache-Expires-At, X-Strata-Cache-Role, X-Cache, Server-Timing",
                )
            self.send_header("Access-Control-Max-Age", "600")

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key; the headers only for cors_origins
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _json(self, code, obj, headers=None, retry_after=None):
            path = self.path.split("?")[0].rstrip("/")
            if code >= 400 and isinstance(obj.get("error"), dict) and \
                    V1_V1_ALIASES.get(path, path) in ("/v1/messages", "/v1/messages/count_tokens"):
                # Anthropic's error shape: @ai-sdk/anthropic drops the message of a body without the top-level type
                request_id = "req_" + (self.record["id"] if self.record is not None else uuid.uuid4().hex[:12])
                error = {**obj["error"], "type": anthropic_error_type(code, obj["error"].get("type"))}
                obj = {"type": "error", **obj, "error": error, "request_id": request_id}
                headers = {**(headers or {}), "request-id": request_id}
            body = json.dumps(obj, ensure_ascii=False).encode()
            if self.record is not None:
                if len(body) > 1_048_576:
                    raw = body[:1_048_576].decode("utf-8", errors="replace")
                    resp_text, resp_truncated = raw[:262144], True
                else:
                    resp_text, resp_truncated = svc._bounded_pretty_json(obj)
                with svc.status_lock:
                    self.record["http_status"] = code
                    self.record.update(response=resp_text, response_truncated=resp_truncated)
                    for key in ("error", "usage", "timings"):
                        if key in obj:
                            self.record[key] = obj[key]
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            if retry_after is not None:
                self.send_header("Retry-After", str(retry_after))
            self._cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            self.key_id = None                             # #5004: which configured key this request came with (None = keyless)
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            hit = matched_key(given, svc.api_key)
            if hit is not None:
                self.key_id = hit                          # #5004: the per-key limits count this request against it
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def _authorized_telemetry(self) -> bool:
            if not svc.api_key and not svc.telemetry_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if (svc.api_key and key_matches(given, svc.api_key)) or \
                    (svc.telemetry_key and key_matches(given, svc.telemetry_key)):
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong telemetry key"}})
            return False

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path.startswith("/v1/") and self._foreign_page(body=False):
                return
            if path.startswith("/tool-media/"):
                if not self._authorized():
                    return
                name = path[len("/tool-media/"):]
                hub = svc.mcp
                if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|webp)", name) or not hub or not hub.media_dir:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                file = Path(hub.media_dir) / name
                if not file.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}[file.suffix])
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "private, max-age=86400")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/fonts/"):
                # the web app's font (Outfit, OFL: serve/web/fonts); the page falls back to the system font
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            sub = web_subtree_file(path)
            if path.startswith(("/web/locales/", "/web/vendor/")):
                # the page's translations (serve/web/locales/<lang>.json) and the vendored KaTeX (serve/web/vendor):
                # only whitelisted names and types, never a path out of those folders
                if sub is None:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = sub[0].read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", sub[1])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/web/"):
                # the web app's own files (serve/web): styles, script, icon sprite - same origin, no CDN
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/metrics/prometheus":
                if self._authorized():
                    body = svc.prometheus().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            if path == "/metrics":
                from serve import prometheus
                if prometheus.wants_prometheus(self.headers.get("Accept", ""), urlsplit(self.path).query):
                    if self._authorized():   # a scraper: the text format, vLLM's names (serve/prometheus.py)
                        body = prometheus.render(svc.metrics(), svc.latencies.snapshot()).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", prometheus.CONTENT_TYPE)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    return
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all", issue #35)
                    self._json(200, svc.metrics(all_requests="requests=all" in self.path))
                return
            if path == "/v1/telemetry":
                if self._authorized_telemetry():
                    from strata_cli.client import normalize_legacy
                    snapshot = normalize_legacy(svc.metrics(), svc.v1_status())
                    snapshot["source"] = "server-v1"
                    snapshot["work"]["slots_requested"] = getattr(svc, "requested_slots", None)
                    # Keep /metrics' established slot shape intact; enrich only this versioned contract.
                    replica_engines = (getattr(svc.engine, "engines", None)
                                       if hasattr(svc.engine, "replica_view") else None)
                    if replica_engines:
                        groups, live_slots, replica_by_slot = [], [], []
                        group_base = 0
                        all_batched = True
                        for replica, child in enumerate(replica_engines):
                            count = int(getattr(child, "batch", 0) or 0)
                            all_batched = all_batched and count > 0
                            count = max(1, count)
                            child_groups = getattr(child, "slot_group", [])
                            child_live = getattr(child, "slot_live", [])
                            for local in range(count):
                                group = child_groups[local] if local < len(child_groups) else None
                                groups.append(group_base + group if type(group) is int and group >= 0 else None)
                                live_slots.append(child_live[local] if local < len(child_live) else None)
                                replica_by_slot.append(replica)
                            group_base += int(getattr(child, "slot_groups", 0) or 0)
                        snapshot["work"]["groups"] = group_base if all_batched and group_base > 0 else None
                    else:
                        groups = getattr(svc.engine, "slot_group", [])
                        live_slots = getattr(svc.engine, "slot_live", [])
                        replica_by_slot = []
                    for slot in snapshot["work"]["slots"]:
                        i = slot.get("slot")
                        if type(i) is int and 0 <= i < len(groups):
                            slot["group"] = groups[i]
                        if type(i) is int and 0 <= i < len(replica_by_slot):
                            slot["replica"] = replica_by_slot[i]
                        if type(i) is int and 0 <= i < len(live_slots) and live_slots[i]:
                            slot["request_id"] = live_slots[i].get("request_id")
                    slot_by_id = {slot.get("request_id"): slot for slot in snapshot["work"]["slots"]
                                  if slot.get("request_id")}
                    with svc.status_lock:
                        active = list(svc.terminal_requests.values())
                        snapshot["activity"] = {"last_seq": svc.terminal_event_seq,
                                                "events": list(svc.terminal_events)[-32:]}
                        draining = svc.draining
                        admission_reserved = svc.admission_reserved
                        admission_rejected = svc.admission_rejected
                        queue_timeouts = svc.queue_timeouts
                        client_disconnect_cancels = svc.client_disconnect_cancels
                        in_flight_tokens = (sum(max(0, int(st.get("generated") or 0))
                                                for st, _ in svc.live_reqs.values())
                                            if svc.live_reqs else
                                            max(0, int(svc.status.get("generated") or 0))
                                            if svc.status.get("busy") else 0)
                        output_counter = int(svc.totals.get("output_tokens") or 0) + in_flight_tokens
                    snapshot["instance"]["id"] = svc.instance_id
                    snapshot["instance"]["state"] = "draining" if draining else "ready"
                    if getattr(svc, "launch_attestation", None) is not None:
                        snapshot["instance"]["launch_attestation"] = svc.launch_attestation
                    snapshot["rates"]["output_tokens_server_counter"] = output_counter
                    snapshot["work"]["requests_omitted"] = max(0, len(active) - 50)
                    snapshot["work"].update(max_queue=svc.max_queue, queue_timeout_s=svc.queue_timeout_s,
                                            queue_timeouts=queue_timeouts,
                                            client_disconnect_cancels=client_disconnect_cancels,
                                            admission_limit=svc.admission_limit(),
                                            admission_reserved=admission_reserved,
                                            admission_rejected=admission_rejected,
                                            oldest_queue_s=max((max(0, time.time() - row["queued_at"])
                                                                for row in active if row["state"] in ("queued", "waiting")),
                                                               default=0))
                    snapshot["work"]["requests"] = [
                        {**row, "state": slot_by_id[row["id"]]["state"] if row["id"] in slot_by_id else row["state"],
                         "slot": slot_by_id[row["id"]]["slot"] if row["id"] in slot_by_id else None,
                         "group": slot_by_id[row["id"]]["group"] if row["id"] in slot_by_id else None,
                         "replica": slot_by_id[row["id"]]["replica"] if row["id"] in slot_by_id else row.get("replica"),
                         "generated": slot_by_id[row["id"]].get("generated") if row["id"] in slot_by_id else None,
                         "prompt_read": slot_by_id[row["id"]].get("prompt_read") if row["id"] in slot_by_id else None}
                        for row in active[:50]]
                    snapshot["quality"]["request_correlation"] = "reported"
                    batch_sample = (getattr(svc.engine, "terminal_batch_sample", None)
                                    if svc.loaded() and not replica_engines else None)
                    if replica_engines:
                        replica_batches = []
                        for replica, child in enumerate(replica_engines[:16]):
                            row = {"replica": replica}
                            sample = (getattr(child, "terminal_batch_sample", None)
                                      if child.alive() else None)
                            if sample:
                                row.update(batch_sample_windows=sample["windows"],
                                           batch_sample_rows=sample["processed_rows"],
                                           batch_sample_active_rows=sample["active_rows"],
                                           batch_sample_span_s=sample["elapsed_ms"] / 1000.0,
                                           batch_sample_age_s=max(0.0, time.monotonic() -
                                                                  sample["observed_monotonic"]))
                            replica_batches.append(row)
                        snapshot["work"]["replica_batches"] = replica_batches
                    if batch_sample:
                        windows = batch_sample["windows"]
                        snapshot["work"].update(effective_rows_window=batch_sample["processed_rows"] / windows,
                                                batch_active_rows_window=batch_sample["active_rows"] / windows,
                                                batch_sample_windows=windows,
                                                batch_sample_rows=batch_sample["processed_rows"],
                                                batch_sample_active_rows=batch_sample["active_rows"],
                                                batch_sample_span_s=batch_sample["elapsed_ms"] / 1000.0,
                                                batch_sample_age_s=max(0.0, time.monotonic() -
                                                                       batch_sample["observed_monotonic"]))
                        snapshot["quality"]["batch_window_rows"] = "measured"
                        snapshot["quality"]["batch_window_source"] = "engine_bstat"
                    stage_sample = (getattr(svc.engine, "terminal_stage_sample", None)
                                    if svc.loaded() and not replica_engines else None)
                    if replica_engines:
                        replica_stage_samples = []
                        for replica, child in enumerate(replica_engines[:16]):
                            row = {"replica": replica}
                            sample = (getattr(child, "terminal_stage_sample", None)
                                      if child.alive() else None)
                            if sample:
                                row.update(stage_sample_elapsed_us=sample["elapsed_us"],
                                           stage_in_flight_us=sample["in_flight_us"],
                                           stage_sample_age_s=max(0.0, time.monotonic() -
                                                                  sample["observed_monotonic"]))
                            replica_stage_samples.append(row)
                        snapshot["work"]["replica_stage_samples"] = replica_stage_samples
                    if stage_sample:
                        snapshot["work"].update(stage_sample_elapsed_us=stage_sample["elapsed_us"],
                                                stage_in_flight_us=stage_sample["in_flight_us"],
                                                stage_sample_age_s=max(0.0, time.monotonic() -
                                                                       stage_sample["observed_monotonic"]))
                        snapshot["quality"]["stage_in_flight_source"] = "engine_pstat_host_span"
                    indices = list(getattr(svc, "gpu_indices", []) or [])
                    visibility = list(getattr(svc, "terminal_visibility_order", []) or [])
                    reported = (list(getattr(svc.engine, "terminal_stages", []) or [])
                                if svc.loaded() and not replica_engines else [])
                    stages = [{**stage, "device_index":
                               visibility[stage["engine_ordinal"]]
                               if stage["engine_ordinal"] < len(visibility) else None}
                              for stage in reported]
                    snapshot["topology"]["selected_devices"] = indices if replica_engines else visibility or indices
                    replica_devices = getattr(svc, "replica_gpu_groups", []) if replica_engines else []
                    snapshot["topology"]["replica_devices"] = [
                        {"replica": i, "devices": list(devices)}
                        for i, devices in enumerate(replica_devices[:16])]
                    replica_stages = []
                    for replica, child in enumerate((replica_engines or [])[:16]):
                        child_reported = (list(getattr(child, "terminal_stages", []) or [])
                                          if child.alive() else [])
                        spawn = getattr(child, "spawn", None)
                        child_env = spawn[4] if isinstance(spawn, tuple) and len(spawn) > 4 else None
                        child_visibility = visible_device_order(child_env, getattr(svc, "backend", None))
                        configured_cards = (set(replica_devices[replica])
                                            if replica < len(replica_devices) else set())
                        child_stages = []
                        for stage in child_reported:
                            ordinal = stage["engine_ordinal"]
                            card = (child_visibility[ordinal]
                                    if type(ordinal) is int and 0 <= ordinal < len(child_visibility) else None)
                            child_stages.append({**stage, "device_index": card if card in configured_cards else None})
                        replica_stages.append({"replica": replica, "stages": child_stages})
                    snapshot["topology"]["replica_stages"] = replica_stages
                    snapshot["topology"]["mode"] = ("layer split (engine reported)" if stages else
                                                     getattr(svc, "terminal_topology_mode", None))
                    snapshot["topology"]["configured_split"] = getattr(svc, "terminal_configured_split", None)
                    snapshot["topology"]["stages"] = stages
                    snapshot["topology"]["resolved"] = bool(stages) and all(
                        stage["device_index"] is not None for stage in stages)
                    snapshot["topology"]["source"] = "engine_start_log" if stages else None
                    snapshot["quality"]["placement"] = ("reported" if snapshot["topology"]["resolved"] else
                                                         "partial" if stages else "unavailable")
                    present = {d.get("index") for d in snapshot["devices"]}
                    for index in indices:
                        if index not in present:
                            snapshot["devices"].append({"index": index, "name": None, "mem_used": None,
                                                        "mem_total": None, "util": None, "temp": None, "power": None})
                    self._json(200, snapshot)
                return
            if path == "/api/requests" and svc.api_monitor:
                if self._authorized():
                    request_id = parse_qs(urlsplit(self.path).query).get("id", [None])[0]
                    records = svc.request_records(request_id)
                    self._json(404 if records is None else 200,
                               {"error": {"message": "request no longer retained"}} if records is None else
                               records if request_id else {"requests": records, "retention": 100, "persistent": False,
                                                          "loaded": svc.loaded(), "auto_load": hasattr(svc.engine, "restart")})
                return
            if path == "/api/expert-heat":                   # #5723: the web page's Experts view (serve/expert_heat.py)
                if self._authorized():
                    try:
                        cfg = runconfig.load(svc.config_path) if svc.config_path else None
                    except (OSError, ValueError):
                        cfg = None
                    self._json(*expert_heat.view(cfg))
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/config":                            # #564: the Settings view's keys of the run config
                if self._authorized():
                    self._config_get()
                return
            if path == "/mcp":
                # the MCP servers, their state and tools (the web app's switch and Monitor card)
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "" or (path == "/api-monitor" and svc.api_monitor):
                body = (ROOT / "serve" / "web" / ("monitor.html" if path else "index.html")).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                if not path:
                    # the chat's svg/html preview is a sandboxed frame; this keeps it from navigating away to a web page
                    # (a link or <meta refresh> inside a model's html), which no sandbox flag does (serve/web/preview.js)
                    self.send_header("Content-Security-Policy", PAGE_CSP)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/health", "/api/health"):
                self._json(200, {"status": "ok", "max_context": svc.reported_ctx(), "model": svc.model,
                                 "family": svc.family,
                                 "images": svc.has_vision(), "api_key": bool(svc.api_key),
                                 "image_generation": svc.images is not None,
                                 "loaded": svc.loaded(), "service": "strata"})
            elif path in ("/api/tags", "/api/ps", "/api/version"):
                if path == "/api/tags":
                    self._json(200, {
                        "models": [{
                            "name": svc.model,
                            "model": svc.model,
                            "modified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "size": 17800000000,
                            "digest": f"sha256:strata-{svc.model}",
                            "details": {
                                "parent_model": "",
                                "format": "gguf",
                                "family": "qwen2",
                                "families": ["qwen2"],
                                "parameter_size": "27B",
                                "quantization_level": "IQ3_XXS"
                            }
                        }]
                    })
                elif path == "/api/ps":
                    self._json(200, {
                        "models": [{
                            "name": svc.model,
                            "model": svc.model,
                            "size": 17800000000,
                            "digest": f"sha256:strata-{svc.model}",
                            "details": {
                                "format": "gguf",
                                "family": "qwen2",
                                "parameter_size": "27B",
                                "quantization_level": "IQ3_XXS"
                            },
                            "expires_at": "0001-01-01T00:00:00Z",
                            "size_vram": 48000000000
                        }]
                    })
                elif path == "/api/version":
                    self._json(200, {"version": getattr(svc, "version", "0.2.13")})
            elif path == "/v1/hardware":
                if not self._authorized():
                    return
                gpus = []
                try:
                    import ctypes
                    nvml = ctypes.CDLL("libnvidia-ml.so.1")
                    nvml.nvmlInit()
                    count = ctypes.c_uint()
                    nvml.nvmlDeviceGetCount(ctypes.byref(count))
                    class nvmlMemory_t(ctypes.Structure):
                        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]
                    for i in range(count.value):
                        h = ctypes.c_void_p()
                        nvml.nvmlDeviceGetHandleByIndex(i, ctypes.byref(h))
                        name = ctypes.create_string_buffer(64)
                        nvml.nvmlDeviceGetName(h, name, 64)
                        mem = nvmlMemory_t()
                        nvml.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem))
                        temp = ctypes.c_uint()
                        nvml.nvmlDeviceGetTemperature(h, 0, ctypes.byref(temp))
                        power = ctypes.c_uint()
                        nvml.nvmlDeviceGetPowerUsage(h, ctypes.byref(power))
                        gpus.append({
                            "index": i,
                            "name": name.value.decode("utf-8", errors="replace"),
                            "vram_total_mib": mem.total // (1024 * 1024),
                            "vram_used_mib": mem.used // (1024 * 1024),
                            "vram_free_mib": mem.free // (1024 * 1024),
                            "temperature_c": temp.value,
                            "power_draw_w": round(power.value / 1000.0, 1)
                        })
                except Exception as e:
                    gpus = [{"error": str(e)}]
                self._json(200, {
                    "object": "hardware_status",
                    "service": "strata-native",
                    "gpus": gpus,
                    "direct_storage": True,
                    "cluster": {
                        "control_plane": os.environ.get("STRATA_CONTROL_PLANE_HOST", "127.0.0.1"),
                        "workers": json.loads(os.environ["STRATA_CLUSTER_WORKERS_JSON"]) if os.environ.get("STRATA_CLUSTER_WORKERS_JSON") else [
                            {"name": socket.gethostname(), "ip": os.environ.get("STRATA_CONTROL_PLANE_HOST", "127.0.0.1"), "role": "primary", "status": "ready"}
                        ]
                    }
                })
            elif path.startswith("/v1/images/files/"):
                # response_format url: the name (32 random hex digits) is the access, as an OpenAI image URL is
                f = svc.images.file(path[len("/v1/images/files/"):]) if svc.images is not None else None
                if f is None:
                    self._json(404, {"error": {"message": "not found (the server keeps the newest images only)"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "private, max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/status":
                if not self._authorized():                  # #212: it shows the end of the last answer
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if s.get("first_token"):
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                if svc.key_limits is not None:      # #5004: what each api_keys entry holds right now (names, never keys)
                    s["api_keys"] = svc.key_limits.snapshot()
                self._json(200, s)
            elif path in ("/v1/models", "/models") or path.startswith(("/v1/models/", "/models/")):
                if self._authorized():
                    loaded = svc.loaded()
                    ctx = svc.reported_ctx()
                    created = int(getattr(svc, "started_at", 0) or time.time())
                    cap = svc.output_cap()
                    model = {"id": svc.model, "object": "model", "created": created, "owned_by": "strata",
                             "status": {"value": "loaded"},
                             "max_model_len": ctx, "context_length": ctx, "max_context_length": ctx,
                             "limit": {"context": ctx, "output": cap},
                             "meta": {"n_ctx": ctx, "llamaswap": {"max_output_tokens": cap}},
                             "architecture": {"input_modalities": ["text", "image"] if svc.has_vision() else ["text"],
                                              "output_modalities": ["text"]},
                             "supported_parameters": [
                                 "tools", "tool_choice", "response_format", "guided_json", "guided_choice", "guided_regex", "reasoning_effort",
                                 "max_tokens", "max_completion_tokens", "temperature", "top_p",
                                 "top_k", "min_p", "presence_penalty", "frequency_penalty",
                                 "stop", "seed", "stream"
                             ],
                             "pricing": {"prompt": "0.0", "completion": "0.0", "request": "0.0", "image": "0.0"},
                             "backend": {
                                 "engine": "strata-native",
                                 "version": getattr(svc, "version", "0.2.29"),
                                 "direct_storage": True,
                                 "mtp_speculative": True
                             }}
                    if _cache_telemetry_on():
                        model["supported_parameters"] = [
                            *model["supported_parameters"],
                            "parallel_tool_calls", "service_tier",
                            "prompt_cache_key", "prompt_cache_retention", "prompt_cache_options", "truncation",
                        ]
                        model["cache_telemetry"] = True
                        nvme_on = _nvme_env_flag("STRATA_NVME_PERSIST", "0")
                        leases_reg = getattr(svc, "session_leases", None)
                        model["prompt_caching"] = {
                            "enabled": True,
                            "tiers": ["vram", "ram", "nvme"] if nvme_on else ["vram", "ram"],
                            "hot_ttl_seconds": int(getattr(leases_reg, "default_ttl", 600) or 600),
                            "ram_ttl_seconds": int(getattr(leases_reg, "ram_ttl", 1800) or 1800),
                            "nvme_ttl_seconds": 604800 if nvme_on else 0,
                        }
                    if not loaded and (svc.idle_unload_s or getattr(svc.engine, "unloaded", False)):
                        model["status"] = {"value": "unloaded"}   # like llama-server's router: listed, loads on use
                        loaded = True
                    if svc.aliases:                       # #297: the aliases, and each one listed under its own id
                        model["aliases"] = list(svc.aliases)
                    data = [model, *({**model, "id": x, "alias_of": svc.model} for x in svc.aliases)]
                    data = data if loaded else []
                    if svc.images is not None:            # the image model: POST /v1/images/generations
                        data.append({"id": svc.images.model, "object": "model", "created": created, "owned_by": "strata",
                                     "status": {"value": "loaded"},
                                     "architecture": {"input_modalities": ["text"], "output_modalities": ["image"]}})
                    if path in ("/v1/models", "/models"):
                        self._json(200, {"object": "list", "data": data})
                    else:                                 # #5460: GET /v1/models/{model_id} (OpenAI model retrieve)
                        head = "/v1/models/" if path.startswith("/v1/models/") else "/models/"
                        asked = unquote(path[len(head):])
                        item = next((m for m in data if m["id"] == asked), None)
                        if item is None:
                            self._json(404, {"error": {"message": f"The model '{asked}' does not exist",
                                                       "type": "invalid_request_error", "param": "model",
                                                       "code": "model_not_found"}})
                        else:
                            self._json(200, item)
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path in ("/v1/sessions", "/v1/session/list"):
                if self._authorized():
                    try:
                        from serve import nvme_session_streamer
                        sessions = nvme_session_streamer.list_sessions()
                    except Exception:
                        sessions = []
                    self._json(200, {"object": "list", "data": sessions})
            elif path in ("/v1/session/status", "/v1/sessions/status"):
                if self._authorized():
                    query = parse_qs(urlsplit(self.path).query)
                    sid = (query.get("session_id", [None])[0] or query.get("user", [None])[0] or "").strip()
                    if sid and hasattr(svc, "session_leases"):
                        lease = svc.session_leases.get_lease(sid)
                        tier, sdata = svc.session_leases.get_session_tier(sid)
                        now = time.time()
                        rem_ttl = max(0.0, lease["expires_at"] - now) if lease else 0.0
                        self._json(200, {
                            "found": lease is not None or tier != "not_cached",
                            "session_id": sid,
                            "tier": tier,
                            "remaining_ttl_sec": rem_ttl,
                            "lease": lease,
                            "data": sdata
                        })
                    else:
                        self._json(404, {"error": {"message": "session_id missing or session not found"}})
            elif path in ("/slots", "/v1/slots"):
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))
                        # llama.cpp's name for what the slot's context holds: the running request's prompt size,
                        # kept after it ends (the conversation cache carries it on).  A front-end's context meter
                        # divides it by n_ctx; without the key it reads 0 % against Strata forever (#562).
                        in_use = int(svc.status.get("prompt_tokens") or 0)
                    if getattr(svc.engine, "batch", 0) and hasattr(svc.engine, "slots_view"):
                        # --batch: one entry per slot (the same view /metrics has), not one for the whole engine
                        n_ctx = svc.reported_ctx()
                        if path == "/slots":
                            slots = [{"id": s["slot"], "n_ctx": n_ctx, "is_processing": s["state"] != "idle",
                                      "n_prompt_tokens": int(s.get("prompt_tokens") or s.get("held_tokens") or 0)}
                                     for s in svc.engine.slots_view()]
                        else:
                            slots = [{"id": s["slot"], "slot": s["slot"], "n_ctx": n_ctx, "is_processing": s["state"] != "idle",
                                      "state": s["state"], "held_tokens": s.get("held_tokens", 0),
                                      "session_id": s.get("session_id"), "leased": s.get("leased", False),
                                      "n_prompt_tokens": int(s.get("prompt_tokens") or s.get("held_tokens") or 0)}
                                     for s in svc.engine.slots_view()]
                    else:
                        slots = [{"id": 0, "n_ctx": svc.reported_ctx(), "is_processing": busy,
                                  "n_prompt_tokens": in_use}]
                    self._json(200, slots if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            elif V1_V1_ALIASES.get(path, path).startswith("/v1/responses/"):
                if self._authorized():
                    self._responses_get(V1_V1_ALIASES.get(path, path))
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_DELETE(self):
            if not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")
            path = V1_V1_ALIASES.get(path, path)
            if path.startswith("/v1/") and self._foreign_page(body=False):
                return
            if path.startswith("/v1/responses/"):
                resp_id = path[len("/v1/responses/"):]
                if not resp_id or "/" in resp_id:
                    self._json(404, responses_error_body("response not found", "invalid_request_error", code="not_found"))
                    return
                with svc._active_responses_lock:
                    if resp_id in svc._active_responses:
                        self._json(409, responses_error_body("cannot delete an in-progress response",
                                                             "invalid_request_error", code="conflict"))
                        return
                lstore = getattr(svc, "lineage_store", None)
                deleted = bool(lstore.delete_response(resp_id)) if (_responses_store_on() and lstore is not None) else False
                if deleted:
                    self._json(200, {"id": resp_id, "object": "response.deleted", "deleted": True})
                else:
                    self._json(404, responses_error_body("response not found", "invalid_request_error", code="not_found"))
                return
            self._json(404, {"error": {"message": "not found"}})

        def _snapshot_active_response(self, asm) -> dict:
            for _ in range(3):
                try:
                    return asm.snapshot()
                except RuntimeError:
                    time.sleep(0.001)
            return dict(asm.response)

        def _responses_get(self, path: str) -> None:
            rest = path[len("/v1/responses/"):]
            if not rest:
                self._json(404, responses_error_body("response not found", "invalid_request_error", code="not_found"))
                return
            if rest.endswith("/input_items"):
                resp_id = rest[:-len("/input_items")]
                if not resp_id or "/" in resp_id:
                    self._json(404, responses_error_body("response not found", "invalid_request_error", code="not_found"))
                    return
                with svc._active_responses_lock:
                    active = svc._active_responses.get(resp_id)
                if active is not None:
                    _, _, act_msgs = active
                    from serve.session_router import _messages_to_input_items
                    items = _messages_to_input_items(act_msgs)
                    self._json(200, {
                        "object": "list",
                        "data": items,
                        "first_id": items[0]["id"] if items else None,
                        "last_id": items[-1]["id"] if items else None,
                        "has_more": False,
                    })
                    return
                lstore = getattr(svc, "lineage_store", None)
                items = lstore.get_response_input_items(resp_id) if (_responses_store_on() and lstore is not None) else None
                if items is None:
                    self._json(404, responses_error_body("response not found", "invalid_request_error", code="not_found"))
                    return
                self._json(200, {
                    "object": "list",
                    "data": items,
                    "first_id": items[0]["id"] if items else None,
                    "last_id": items[-1]["id"] if items else None,
                    "has_more": False,
                })
                return
            if "/" in rest:
                self._json(404, responses_error_body("response not found", "invalid_request_error", code="not_found"))
                return
            with svc._active_responses_lock:
                active = svc._active_responses.get(rest)
            if active is not None:
                _, asm, _ = active
                self._json(200, self._snapshot_active_response(asm))
                return
            lstore = getattr(svc, "lineage_store", None)
            obj = lstore.get_response_object(rest) if (_responses_store_on() and lstore is not None) else None
            if obj is None:
                self._json(404, responses_error_body("response not found", "invalid_request_error", code="not_found"))
                return
            self._json(200, obj)

        def do_POST(self):
            try:
                self._post()
            except BadBody as e:                              # #893: a malformed or oversized chunked body
                self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})

        def _post(self):
            if not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")   # issue #55: Claude Code posts /v1/messages?beta=true
            path = V1_V1_ALIASES.get(path, path)         # an Anthropic client given ".../v1" as its base posts /v1/v1/messages
            if (path.startswith("/v1/") or path == "/completion") and self._foreign_page():
                return
            if path == "/settings":
                self._settings()
                return
            if path == "/config":
                self._config_post()
                return
            if path in ("/v1/session/spill", "/v1/sessions/spill"):
                try:
                    req = _json_loads_body(self._body() or b"{}")
                    sid = (req.get("session_id") or req.get("user") or "").strip()
                    if sid and hasattr(svc, "session_leases"):
                        res = svc.session_leases.demote_to_nvme(sid)
                        if res and _sched_fair_max_cold_on():
                            eng_sp = getattr(svc, "engine", None)
                            if eng_sp is not None and hasattr(eng_sp, "_bump_sched_cache_epoch"):
                                eng_sp._bump_sched_cache_epoch(wake=True)
                        status_str = "spilled_to_nvme" if res else "failed"
                        self._json(200, {"status": status_str, "session_id": sid, "tier": "nvme", "lease": res})
                        print(f"[strata 3-tier] /v1/session/spill session={sid} status={status_str}", flush=True)
                    else:
                        self._json(400, {"error": "missing session_id or lease registry not available"})
                except Exception as e:
                    self._json(500, {"error": str(e)})
                return
            if path in ("/unload", "/load") and not self._control_body():
                return
            # JSON from Strata's own page only, as /settings: else a plain form POST from any site unloads the model
            if path in ("/unload", "/load") and not self._own_page("the model can be loaded or unloaded"):
                return
            # the same for the slot files: else any site could overwrite a saved conversation or replace the live one
            if path.startswith("/slots/") and not self._own_page("conversations can be saved or restored"):
                return
            if path == "/unload":                            # give the GPU back now (between requests)
                try:
                    wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                         svc.UNLOAD_WAIT_S)
                    r = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/load":                              # load now, e.g. ahead of a request
                try:
                    svc.load()
                    self._json(200, {"status": "loaded"})
                except (GpuBusy, EngineStarting) as e:
                    ra = getattr(e, "retry_after", None)
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                               headers={"Retry-After": int(ra)} if ra else None)
                except EngineDied as e:                      # #2497: a program that cannot start (or died at READY)
                    self._json(503, {"error": {"type": "server_error", "message": died_note(e)}})
                except EngineStuck as e:                     # is a 503 with the reason, as on the request routes,
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})   # not a dropped connection
                return
            reserved = False
            post_prep_guard = None
            self._post_prep_guard = None

            def _release_early_prep_guard():
                nonlocal post_prep_guard
                g = post_prep_guard
                post_prep_guard = None
                self._post_prep_guard = None
                if g is not None:
                    g.release()

            try:
                if path in ("/completion", "/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    reserved = svc.reserve_inference()
                    if reserved is None:
                        error = {"type": "server_error", "code": "server_draining",
                                 "message": "this instance is draining; retry against the next instance"}
                        body = responses_error_body(error["message"], "server_error", code=error["code"]) \
                            if path == "/v1/responses" else {"error": error}
                        self._json(503, body, retry_after=1)
                        return
                    if not reserved:
                        error = {"type": "rate_limit_error", "code": "admission_full",
                                 "message": "the inference admission limit is full; retry later"}
                        body = responses_error_body(error["message"], "server_error", code=error["code"]) \
                            if path == "/v1/responses" else {"error": error}
                        self._json(429, body, retry_after=1)
                        return
                    if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                        begin_early = getattr(svc, "begin_admission_prep_early", None)
                        post_prep_guard = begin_early() if begin_early is not None else None
                        self._post_prep_guard = post_prep_guard
                req = _json_loads_body(self._body() or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                if path.startswith("/v1/responses/"):
                    if path.endswith("/cancel"):
                        resp_id = path[len("/v1/responses/"):-len("/cancel")]
                        if resp_id and "/" not in resp_id:
                            with svc._active_responses_lock:
                                active = svc._active_responses.get(resp_id)
                            if active is not None:
                                ev, asm, _ = active
                                ev.set()
                                snap = self._snapshot_active_response(asm)
                                snap["status"] = "cancelled"
                                self._json(200, snap)
                                return
                            lstore = getattr(svc, "lineage_store", None)
                            stored = lstore.get_response_object(resp_id) if (_responses_store_on() and lstore is not None) else None
                            if stored is not None:
                                self._json(400, responses_error_body("cannot cancel a completed response",
                                                                     "invalid_request_error", code="invalid_request_error"))
                                return
                    self._json(404, responses_error_body("this server keeps no responses (stateless); send the "
                                                         "whole conversation to POST /v1/responses", code="not_found"))
                    return
                if path in ("/v1/load", "/v1/unload"):
                    if not self._own_page("the model can be loaded or unloaded"):
                        return
                    if req.get("model") not in (None, svc.model):
                        self._json(404, {"error": {"message": "model not found"}})
                        return
                    if path == "/v1/unload":
                        wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                             svc.UNLOAD_WAIT_S)
                        result = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                        if result == "busy":
                            raise ModelBusy("a request is running or queued")
                    else:
                        if not svc.fifo.acquire(blocking=False):
                            raise ModelBusy("a request is running or queued")
                        try:
                            with svc.status_lock:
                                if svc.status.get("busy") or svc.status.get("queued"):
                                    raise ModelBusy("a request is running or queued")
                            svc.ensure_loaded()
                            svc.last_request_at = time.time()
                        finally:
                            svc.fifo.release()
                        result = "loaded"
                    self._json(200, {"status": result, **svc.v1_status()})
                    return
                if path == "/v1/vram":                       # #533: give VRAM back to other programs, or take it
                    if not self._own_page("the VRAM reserve can be changed"):
                        return
                    r = req.get("reserve_mib")
                    d = req.get("device")                     # per-GPU (#533): free only this CUDA card; null/absent: every card.
                    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 0):
                        raise ValueError("reserve_mib: a whole number of MiB (0 or more), or null for the start's")
                    if d is not None and (isinstance(d, bool) or not isinstance(d, int) or d < 0):
                        raise ValueError("device: a CUDA device index (0 or more), or null for every card")
                    if d is not None and r is None:
                        raise ValueError("device needs an explicit reserve_mib to free")
                    try:
                        self._json(200, svc.vram(r, d))
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path == "/v1/cache/warm":
                    self._cache_warm(req)
                    return
                if path in ("/v1/session/warmup", "/v1/session/prefetch"):
                    session_id = (req.get("session_id") or 
                                  req.get("lease_id") or 
                                  self.headers.get("X-Session-ID") or 
                                  self.headers.get("session_id") or "").strip()
                    if not session_id:
                        self._json(400, {"error": {"type": "invalid_request_error", "message": "session_id is required"}})
                        return
                    res = svc.warmup_session(session_id, req)
                    self._json(200, res)
                    return
                if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    check_model = getattr(svc, "check_model", None)
                    if callable(check_model):
                        model_err = check_model(req)
                        if model_err is not None:
                            _release_early_prep_guard()
                            self._json(404, responses_error_body(model_err["message"], "invalid_request_error",
                                                                 code="model_not_found")
                                       if path == "/v1/responses" else {"error": model_err})
                            return
                if path in ("/completion", "/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    self.record = svc.begin_request(path, req)
                if path == "/v1/responses":
                    self._responses(req)
                elif path.startswith("/slots/"):
                    query = parse_qs(self.path.partition("?")[2])
                    try:
                        code, body = svc.slot_action(path[len("/slots/"):], (query.get("action") or [""])[0],
                                                     req.get("filename"))
                    except EngineDied as e:                  # EngineSilent included: the engine was ended
                        code, body = 500, {"error": {"code": 500, "message": str(e) + "; the next request starts "
                                                     "the engine again", "type": "server_error"}}
                    self._json(code, body)
                elif path == "/completion":
                    self._hy4_flash_completion(req)
                elif path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                elif path == "/v1/messages/count_tokens":
                    self._count_tokens(req)
                elif path in ("/tokenize", "/v1/tokenize"):
                    self._tokenize(req)
                elif path in ("/detokenize", "/v1/detokenize"):
                    self._detokenize(req)
                elif path == "/v1/images/generations":
                    self._images(req)
                else:
                    _release_early_prep_guard()
                    self._json(404, {"error": {"message": "not found"}})
            except EngineNonFinite as e:                    # #879, twice: not the request's fault
                _release_early_prep_guard()
                print(f"[strata] 503: {e}", flush=True)
                self._json(503, responses_error_body(str(e), "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": str(e)}})
            except ValueError as e:
                _release_early_prep_guard()
                print(f"[strata] 400 invalid request: {e}", flush=True)
                if path == "/v1/responses":
                    self._json(400, responses_error_body(str(e)))
                else:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ModelBusy as e:
                _release_early_prep_guard()
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except QueueWaitExpired as e:
                _release_early_prep_guard()
                error = {"type": "rate_limit_error", "code": "queue_wait_timeout", "message": str(e)}
                self._note(error=error)
                body = responses_error_body(str(e), "server_error", code="queue_wait_timeout") \
                    if path == "/v1/responses" else {"error": error}
                self._json(429, body, retry_after=1)
            except StructuredOutputError as e:
                _release_early_prep_guard()
                self._json(502, {"error": {"type": "structured_output_failed", "code": "structured_output_failed",
                                          "message": str(e)}})
            except (GpuBusy, EngineStarting) as e:
                _release_early_prep_guard()
                ra = getattr(e, "retry_after", None)       # #1997 / #1994: a refusal that is worth retrying
                self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                           headers={"Retry-After": int(ra)} if ra else None)
            except (TypeError, KeyError, AttributeError, IndexError, UnicodeError) as e:
                # a body that is JSON but the wrong shape ("messages": 5, a content part that is a number): a 400 that
                # says so, with the traceback in the log, instead of a dropped connection - unless the answer began
                _release_early_prep_guard()
                if getattr(self, "answer_started", False):
                    raise
                import traceback
                print(f"[strata] 400 malformed request ({type(e).__name__}: {e}):\n" + traceback.format_exc(),
                      flush=True)
                body = {"error": {"type": "invalid_request_error",
                                  "message": f"the request is malformed ({type(e).__name__}: {e})"}}
                self._json(400, responses_error_body(body["error"]["message"]) if path == "/v1/responses" else body)
            except EngineDied as e:                          # before the answer started (not streamed)
                _release_early_prep_guard()
                self._json(503, {"error": {"type": "server_error", "message": died_note(e)}})
            except EngineStuck as e:                         # an unload or restart that could not end the engine
                _release_early_prep_guard()
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})

            except ClientGone:                               # #1999: the client left while the request was prepared
                _release_early_prep_guard()
                self._note(outcome="disconnected")
            except (ConnectionError, TimeoutError):
                _release_early_prep_guard()
                self._note(outcome="disconnected")
                raise                                        # as before #332: the server's own handling
            except BadBody:
                _release_early_prep_guard()
                raise
            except Exception as e:
                _release_early_prep_guard()
                if getattr(self, "answer_started", False):
                    raise
                import traceback
                print(f"[strata] 500 internal error ({type(e).__name__}: {e}):\n" + traceback.format_exc(), flush=True)
                self._note(error=f"{type(e).__name__}: {e}")
                message = f"internal server error ({type(e).__name__}: {e})"
                self._json(500, responses_error_body(message, "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": message}})
            finally:
                _release_early_prep_guard()
                if reserved:
                    svc.release_inference()
                svc.drop_embeddings()                        # the images' file of a request that never got to run()
                if self.watch_done is not None:
                    self.watch_done.set()
                if self.cancel_event is not None:
                    with svc.status_lock:
                        svc.active_cancels.discard(self.cancel_event)
                record = self.record
                if record is not None:
                    with svc.status_lock:
                        record["wallclock_s"] = round(time.perf_counter() - record["_clock"], 3)
                        record["finished_at"] = time.time()
                        record["state"] = "error" if record.get("error") else record.get("outcome", "completed")
                    svc.request_trace.record = None

        def _images(self, req):
            """POST /v1/images/generations (serve/images.py): one sd-cli job in the GPU's turn."""
            gen = svc.images
            if gen is None:
                self._json(404, {"error": {"type": "invalid_request_error", "code": "images_not_set_up",
                                           "message": "image generation is not set up on this server (run setup "
                                                      "with --images qwen-image)"}})
                return
            job = images_api.parse_request(req, gen.cfg)        # ImageRequestError (a ValueError): 400
            svc.last_request_at = time.time()
            cancel = threading.Event()
            self._watch_client(cancel)
            print(f"[strata] image: {job['width']}x{job['height']}, n={job['n']}, {job['steps']} steps, "
                  f"seed {job['seed']}", flush=True)
            try:
                with images_api.gpu_turn(svc, gen, job, cancel) as policy:
                    images, figures = gen.run(job, cancel)
            except images_api.ImageJobFailed as e:
                self._json(500, {"error": {"type": "server_error", "code": "image_generation_failed",
                                           "message": str(e)}})
                return
            figures["gpu_policy"] = policy
            print(f"[strata] image done in {figures['seconds']:.1f} s ({policy})", flush=True)
            host = self.headers.get("Host") or f"{self.server.server_address[0]}:{self.server.server_address[1]}"
            scheme = "https" if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else "http"
            self._json(200, gen.response(images, job, figures, f"{scheme}://{host}"))

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model not in svc.model_names():
                self._json(404, {"error": {"message": "model not found"}})
                return
            if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            card_defaults = {} if mtp_greedy_default(svc.model_arch, svc.has_mtp, svc.shared, svc.sampling_defaults) else \
                model_card_sampling(svc.model_arch, True, greedy=asks_greedy(svc.shared, svc.sampling_defaults))
            defaults = {**card_defaults,
                        **svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.reported_ctx(), "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "batch", 0) or 0)),   # #1004: the batch slots
                     "model_alias": svc.model, "chat_template": svc.template.source,
                     "chat_template_caps": svc.template.caps,
                     "modalities": {"vision": svc.has_vision()}, "models_autoload": hasattr(svc.engine, "restart"),
                     "is_sleeping": not svc.loaded()}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "Strata " + str(version)
            self._json(200, props)

        def _control_body(self) -> bool:
            """Consume the unused control body before replying/closing (Windows otherwise sends a TCP reset)."""
            if self._chunked():
                self.body_read = True
                try:
                    self.connection.settimeout(2.0)
                    self._read_chunked(65536, keep=False)
                except BadBody as e:
                    self._json(e.status, {"error": {"message": f"control request: {e}"}})
                    return False
                except OSError:
                    self._json(400, {"error": {"message": "incomplete control request body"}})
                    return False
                return True
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"error": {"message": "invalid Content-Length"}})
                return False
            if not 0 <= length <= 65536:
                self._json(413, {"error": {"message": "control request body is limited to 64 KiB"}})
                return False
            timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(2.0)
                complete = len(self.rfile.read(length)) == length
            except OSError:
                complete = False
            finally:
                self.connection.settimeout(timeout)
                self.body_read = True                    # nothing left for the drain to wait for (#594)
            if not complete:
                self._json(400, {"error": {"message": "incomplete control request body"}})
            return complete

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server never grants) and no foreign Origin: a web page elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            if self._foreign_origin():
                self._json(403, {"error": {"message": f"{what} only from Strata's own page (or an origin in the "
                                                      f"config's trusted_origins)"}})
                return False
            return True

        def _config_get(self):
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                cfg = runconfig.load(svc.config_path)
            except (OSError, ValueError) as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be read: {e}"}})
                return
            self._json(200, runconfig.view(cfg, svc.config_path))

        def _config_post(self):
            """#564: change a few documented keys of the run config - JSON from Strata's own page only, as
            /settings (the key is checked before); every other key of the file stays as it is."""
            body = self._body()
            if not self._own_page("the run config can be changed"):
                return
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                req = json.loads(body or b"{}")
                with svc.config_lock:
                    cfg = runconfig.load(svc.config_path)
                    new, changed = runconfig.apply(cfg, req.get("set") if isinstance(req, dict) else None)
                    if changed:
                        bak = runconfig.save(svc.config_path, new)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            except OSError as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be written: {e}"}})
                return
            if changed:
                print(f"[strata] the Settings view changed {', '.join(changed)} in {Path(svc.config_path).name} "
                      f"(the earlier file: {bak.name}); used from the next start", flush=True)
            self._json(200, {**runconfig.view(new, svc.config_path), "changed": changed})
        def _foreign_origin(self) -> bool:
            """A web page of another origin sent this.  The Origin must be this server's own address (host and port),
            or an origin the config trusts (trusted_origins: the web app behind a reverse proxy or tunnel); no Origin
            is a client that is no browser.  Headers a proxy adds (X-Forwarded-*, CF-Ray, CF-Connecting-IP) prove
            nothing about the page that sent the request, so they open nothing."""
            origin = (self.headers.get("Origin") or "").rstrip("/")
            return bool(origin) and origin.split("://", 1)[-1] != self.headers.get("Host", "") and \
                origin not in svc.trusted_origins

        def _no_local_images(self, messages):
            """A web page of another origin must not have a file on this computer read as an image.  Without an
            api_key, _foreign_page refuses such a page unless cors_origins lets it in - and a page cors_origins lets
            in (["*"]: every page) could name any file and, CORS allowing, read what the model says about it.  data:
            and http(s) images are the page's own to send; files come from Strata's own page, a trusted origin or a
            client that is no browser.  ValueError (a 400)."""
            if self._foreign_origin() and any(not src.startswith(("data:", "http://", "https://"))
                                              for src in images_of(messages)):
                raise ValueError("a web page of another origin cannot have a file on this computer read as an "
                                 "image: send it as a data: URL (or add the page's origin to the config's "
                                 "trusted_origins)")

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            body = self._body()
            if not self._own_page("settings can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict) or "defaults" not in req:
                    self._json(400, {"error": {"type": "invalid_request_error",
                                              "message": 'the body must be {"defaults": {...}} to set them, '
                                                         'or {"defaults": null} to clear them'}})
                    return
                shared = svc.set_shared(req["defaults"])
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("[strata] other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[strata] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self, headers=None):
            self._note(http_status=200)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")   # nginx and similar proxies pass each event at once
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            if _http_keepalive:
                self.send_header("Connection", "close")
                self.close_connection = True
            self._cors()
            self.end_headers()
            # (#4271) a stuck write ends as OSError: disconnected.  The connection's own PEER_STALL_S deadline stays the
            # bound when it is the shorter one: one stall rule for every socket operation.
            limits = [x for x in (STREAM_WRITE_TIMEOUT_S, self.timeout) if x]     # self.timeout: PEER_STALL_S when the class was made
            if limits:
                try:
                    self.connection.settimeout(min(limits))
                except OSError:
                    pass

        def _capture(self, items, api):
            """Retain bounded input/output for the monitor without changing the API response (the items as they
            are when the monitor is off)."""
            if self.record is None:
                return items
            return self._captured(items, api)

        def _captured(self, items, api):
            try:
                for item in items:
                    if item is not None:
                        if api == "openai":
                            delta = item["choices"][0]["delta"]
                            content, reasoning = delta.get("content", ""), delta.get("reasoning_content", "")
                            usage, timings = item.get("usage"), item.get("timings")
                        elif api == "responses":
                            kind = item["type"]
                            content = item["delta"] if kind == "response.output_text.delta" else ""
                            reasoning = item["delta"] if kind == "response.reasoning_text.delta" else ""
                            usage, timings = (item.get("response") or {}).get("usage"), None
                        else:
                            _, event = item
                            delta = event.get("delta", {})
                            content, reasoning = delta.get("text", ""), delta.get("thinking", "")
                            usage, timings = event.get("usage"), None
                        with svc.status_lock:
                            for name, value in (("output", content), ("reasoning", reasoning)):
                                if value:
                                    cur = self.record[name]
                                    if len(cur) >= 262144:
                                        self.record[name + "_truncated"] = True
                                    elif len(cur) + len(value) > 262144:
                                        self.record[name] = cur + value[:262144 - len(cur)]
                                        self.record[name + "_truncated"] = True
                                    else:
                                        self.record[name] += value
                            if usage:
                                self.record["usage"] = usage
                            if timings:
                                self.record["timings"] = timings
                    yield item
            finally:
                items.close()

        def _hy4_flash_completion(self, req):
            """Greedy, non-streaming raw hy4-flash completion with native timing counters."""
            if svc.model_arch != "hy4-flash":
                self._json(404, {"error": {"message": "raw completion requires hy4-flash"}})
                return
            text, count = req.get("prompt"), req.get("n_predict")
            supported = {"prompt", "n_predict", "temperature", "seed", "ignore_eos", "cache_prompt", "stream"}
            if set(req) - supported or req.get("stream", False) is not False or req.get("temperature", 0) != 0:
                raise ValueError("hy4-flash /completion supports non-streaming greedy text generation")
            if not isinstance(text, str) or type(count) is not int or count < 1:
                raise ValueError("send a text prompt and a positive integer n_predict")
            reuse, ignore, seed = req.get("cache_prompt", True), req.get("ignore_eos", False), req.get("seed", 42)
            if type(reuse) is not bool or type(ignore) is not bool or type(seed) is not int or seed < 0:
                raise ValueError("invalid cache_prompt, ignore_eos or seed")
            ids = svc.tok.encode(text, parse_special=True)
            cancel = threading.Event()
            self._watch_client(cancel)
            with svc._turn(cancel):
                svc.ensure_loaded()
                engine = svc.engine
                if not getattr(engine, "info", {}).get("hy4_flash_raw_completion"):
                    raise ValueError("installed hy4-flash engine lacks raw completion support")
                if not ids or len(ids) + count > engine.max_context:
                    raise ValueError("empty prompt or request exceeds engine context")
                sampling = {"temperature": 0, "seed": seed, "_hy4_flash_raw": (reuse, ignore)}
                svc.last_request_at = time.time()
                tokens = [t for t in engine.generate(ids, count, sampling, cancel) if t is not None]
                last = dict(engine.last)
                svc.last_request_at = time.time()
            if last.get("generated") != len(tokens) or last.get("prompt_tokens") != len(ids):
                raise ValueError("hy4-flash completion token counters disagree")
            if last["finish"] not in ("length", "stop"):
                raise ValueError("hy4-flash engine ended with " + last["finish"])
            timings = request_timings(len(ids), len(tokens), last)
            steps = max(0, len(tokens) - 1)
            elapsed = last["decode_ms"]
            timings["predicted_per_second"] = steps * 1000 / elapsed if elapsed > 0 else 0
            timings["predicted_per_token_ms"] = elapsed / steps if steps else 0
            if last["prompt_ms"] > 0:
                timings["prompt_per_second"] = timings["prompt_n"] * 1000 / last["prompt_ms"]
            self._json(200, {"content": svc.tok.decode(tokens), "model": engine.model_path,
                             "tokens_predicted": len(tokens), "tokens_evaluated": len(ids),
                             "truncated": False, "stop_type": "limit" if last["finish"] == "length" else "eos",
                             "timings": timings})

        def _openai(self, req):
            req = svc.with_shared(req, "openai")
            bias_api.normalize(req.get("logit_bias"), len(getattr(svc.tok, "tokens", ())) or None)
            messages, tools, kw = openai_to_messages(req)
            require_messages(messages)                # an empty conversation is a 400, as OpenAI answers it, not a reply to nothing
            self._no_local_images(messages)
            if tool_choice_of(req.get("tool_choice"))[0] == "none":   # as the Responses route: no tools are offered
                tools = None
            force = svc.force_text(forced_call(req.get("tool_choice"), tools))      # a bad value is a 400 before anything is sent
            # Tier 4: Map guided sampling extensions (vLLM / Outlines compatibility)
            rf = req.get("response_format")
            if not rf:
                if req.get("guided_json"):
                    import json as _json
                    g_json = req["guided_json"]
                    schema = _json.loads(g_json) if isinstance(g_json, str) else g_json
                    rf = {"type": "json_schema", "json_schema": {"name": "guided_json_schema", "schema": schema, "strict": True}}
                elif req.get("guided_choice"):
                    import json as _json
                    g_choice = req["guided_choice"]
                    choices = _json.loads(g_choice) if isinstance(g_choice, str) else g_choice
                    rf = {"type": "json_schema", "json_schema": {"name": "guided_choice_schema", "schema": {"type": "object", "properties": {"choice": {"type": "string", "enum": choices}}, "required": ["choice"]}, "strict": True}}
                elif req.get("guided_regex"):
                    rf = {"type": "json_schema", "json_schema": {"name": "guided_regex_schema", "schema": {"type": "object", "properties": {"pattern": {"type": "string", "pattern": req["guided_regex"]}}, "required": ["pattern"]}, "strict": True}}
            # Tier 7: Priority header logging (with OpenAI service_tier fallback) & session tracking
            prio, _ = _resolve_request_priority(self.headers, req)
            sid = extract_session_id(self.headers, req, messages)
            self._note(priority=prio)
            req["_prio"] = prio
            req["_session_id"] = sid
            if self.headers.get("X-Session-Release") == "true" or req.get("session_action") == "release":
                if hasattr(svc, "session_leases") and sid:
                    svc.session_leases.release(sid)
                    if _sched_fair_max_cold_on():
                        eng_rel = getattr(svc, "engine", None)
                        if eng_rel is not None and hasattr(eng_rel, "_bump_sched_cache_epoch"):
                            eng_rel._bump_sched_cache_epoch(wake=True)
            ck = req.get("prompt_cache_key")
            if ck is not None and (not isinstance(ck, str) or len(ck) > 1024):
                raise ValueError("prompt_cache_key must be a string of at most 1024 characters")
            native_format = bool(getattr(svc, "nemochonk", False) and getattr(svc.template, "native_json_schema", False))
            messages, validator = prepare_format(rf, messages, with_tools=bool(tools), inject_prompt=not native_format)
            if validator is not None and native_format:
                kw = {**kw, "json_schema": format_schema(rf)}
            if validator is not None and req.get("strata_mcp"):
                raise ValueError("structured response_format with MCP is not supported")
            svc.load()
            limit_new = token_limit(req.get("max_completion_tokens"), "max_completion_tokens")
            limit_old = token_limit(req.get("max_tokens"), "max_tokens")      # (both checked, whichever is used)
            max_req = max_new = limit_new or limit_old or 0                   # 0/-1: the rest
            # No cap of our own on the reply's length when logprobs are asked for: the reply is already bounded by
            # max_tokens (by the rest of the context when it is not sent), which is the only bound OpenAI and vLLM
            # put on it either.  A reply that is not streamed does hold every entry (its token, bytes and up to 20
            # alternatives) until it ends, so a long one holds a lot: streaming hands each entry out with its chunk.
            refuse_for_split(svc.engine, req)                 # (before the batch-slot rule below: its message would say to run without --parallel)
            if top_logprobs(req) is not None and batch_slots_on(svc.engine) and max_req != 1:
                # --parallel/--batch: a slot's "BT <slot> <id>" lines carry no LP line, and the batched loop never
                # calls emit_lp_line (src/program/generate.cpp); an admission -- a max_tokens 1 request -- is read
                # as GEN 1, which does write them.  Past that one token a reply would hold entries for a prefix
                # only, which a client cannot tell from the model's own answer, so the longer one is refused.
                raise ValueError('logprobs is available with "parallel" (batch slots) only for max_tokens 1; '
                                 'run the server without "--parallel" for longer replies')
            n_vocab = len(getattr(svc.tok, "tokens", ())) or None
            if top_logprobs(req) is not None and n_vocab:
                # emit_lp_line indexes the logits row with each named id as given, so an id past the vocabulary
                # would read out of bounds: refused here, before anything is sent
                bad = [i for i in allowed_ids(req) if i >= n_vocab]
                if bad:
                    raise ValueError(f"allowed_token_ids: {bad[0]} is outside the vocabulary "
                                     f"(0..{n_vocab - 1})")
            bias_api.validate_request(req, svc.engine, len(getattr(svc.tok, "tokens", ())) or None)
            use_mcp = req.get("strata_mcp") is True and svc.mcp is not None      # the web app's opt-in (serve/mcp.py)
            own = {t.get("name") for t in tools or [] if isinstance(t, dict)}   # #592: a second line of defence
            if use_mcp:
                if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                use_mcp = bool(extra)
                tools = (tools or []) + extra or None
            if force and use_mcp:
                raise ValueError("a forced tool_choice with MCP tools is not supported")
            svc.reasoning_budget(req)
            if getattr(svc, "nemochonk", False):
                predict = nemochonk_kind.predict_ids(svc.tok, req)
                if predict:
                    req = {**req, "strata_predict": predict}                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            use_router = (_nvme_env_flag("STRATA_UNIFIED_SESSION_LEASE", "0") or _nvme_env_flag("STRATA_SESSION_HASH_V2", "0")
                          or _nvme_env_flag("STRATA_NVME_PERSIST", "0") or _nvme_env_flag("STRATA_BASE_PREFIX_CLONE", "0"))
            eff_tools = _canonicalize_tools(tools) if (tools and _nvme_env_flag("STRATA_CANONICAL_TOOLS", "0")) else tools
            svc.validate_loop_request(req)
            cancel = threading.Event()
            early_guard = getattr(self, "_post_prep_guard", None)
            self._post_prep_guard = None
            prep_guard = svc.begin_admission_prep(cancel, existing_guard=early_guard)
            try:
                if use_router:
                    sres = _resolve_and_acquire_session(
                        svc, self.headers, req, "openai",
                        messages=messages, tools=eff_tools, kwargs=kw,
                        lineage_store=getattr(svc, "lineage_store", None),
                        allow_hash_v2=_hash_v2_prehydrate_on(),
                    )
                    sid = sres.session_id
                else:
                    sres = None
                    sid = extract_session_id(self.headers, req, messages)
                prio, _ = _resolve_request_priority(self.headers, req)
                req["_prio"] = prio
                req["_session_id"] = sid
                if eff_tools is not None:
                    setattr(cancel, "_strata_canonical_tools_id", id(eff_tools))
                cache_role = _parse_cache_role(self.headers, req)
                setattr(cancel, "_strata_cache_role", cache_role)
                if cache_role == "ephemeral":
                    setattr(cancel, "_strata_ephemeral", True)
                    req["_session_id"] = ""
                    if sres is not None:
                        sres.cache_role = "ephemeral"
                setattr(cancel, "_strata_session_id", "" if cache_role == "ephemeral" else sid)
                setattr(cancel, "_strata_api_kind", "openai")
                if _cache_telemetry_on():
                    openai_cache_opts = _parse_cache_control_options(req, api="openai")
                    if openai_cache_opts.get("prewarm"):
                        max_new = 1
                        req.setdefault("strata_checkpoint", True)
                    if openai_cache_opts.get("mode") == "bypass":
                        setattr(cancel, "_strata_cache_bypass", True)
                if sres is not None:
                    if cache_role == "ephemeral":
                        sres.cache_role = "ephemeral"
                    setattr(cancel, "_strata_nvme_key", "" if cache_role == "ephemeral" else sres.session_key)
                    setattr(cancel, "_strata_expected_seq", sres.expected_seq)
                    setattr(cancel, "_strata_expected_crc32", sres.expected_crc32)
                    setattr(cancel, "_strata_expected_turn_k", int(getattr(sres, "expected_turn_k", 0) or 0))
                    setattr(cancel, "_strata_expected_turn_crc32", int(getattr(sres, "expected_turn_crc32", 0) or 0))
                    setattr(cancel, "_strata_is_turn1", bool(sres.is_turn1))
                if self.headers.get("X-Session-Release") == "true" or req.get("session_action") == "release":
                    if hasattr(svc, "session_leases") and sid:
                        svc.session_leases.release(sid)
                        if _sched_fair_max_cold_on():
                            eng_rel = getattr(svc, "engine", None)
                            if eng_rel is not None and hasattr(eng_rel, "_bump_sched_cache_epoch"):
                                eng_rel._bump_sched_cache_epoch(wake=True)
                    setattr(cancel, "_strata_session_release", True)
                self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
                eng_spec = getattr(svc, "engine", None)
                if (
                    sres is not None
                    and sres.session_key
                    and not getattr(cancel, "_strata_session_release", False)
                    and not getattr(cancel, "_strata_cache_bypass", False)
                    and not getattr(cancel, "_strata_ephemeral", False)
                    and hasattr(eng_spec, "nvme_maybe_speculative_hydrate")
                ):
                    eng_spec.nvme_maybe_speculative_hydrate(cancel, sid, sres.session_key, getattr(svc, "nvme_reaper", None))
                try:
                    with svc.admit_preparing(cancel):
                        ids, thinking, max_new = svc.prepare(messages, eff_tools, kw, max_new, force=force, req=req, cancel=cancel, as_array=_zero_copy_ids_enabled())
                except BaseException:
                    if hasattr(eng_spec, "nvme_cleanup_speculative_hydrate"):
                        eng_spec.nvme_cleanup_speculative_hydrate(cancel)
                    raise
                if use_router and sres is not None and not sres.session_id:
                    sres = _resolve_and_acquire_session(
                        svc, self.headers, req, "openai",
                        messages=messages, tools=eff_tools, kwargs=kw,
                        lineage_store=getattr(svc, "lineage_store", None),
                        allow_hash_v2=True,
                        prompt_tokens=ids,
                    )
                    sid = sres.session_id
                    req["_session_id"] = "" if cache_role == "ephemeral" else sid
                    setattr(cancel, "_strata_session_id", "" if cache_role == "ephemeral" else sid)
                    if cache_role == "ephemeral":
                        sres.cache_role = "ephemeral"
                    setattr(cancel, "_strata_nvme_key", "" if cache_role == "ephemeral" else sres.session_key)
                    setattr(cancel, "_strata_expected_seq", sres.expected_seq)
                    setattr(cancel, "_strata_expected_crc32", sres.expected_crc32)
                    setattr(cancel, "_strata_expected_turn_k", int(getattr(sres, "expected_turn_k", 0) or 0))
                    setattr(cancel, "_strata_expected_turn_crc32", int(getattr(sres, "expected_turn_crc32", 0) or 0))
                    setattr(cancel, "_strata_is_turn1", bool(sres.is_turn1))
                _snapshot_pre_cache_state(svc, sid, cancel, session_key=("" if cache_role == "ephemeral" else (sres.session_key if sres is not None else "")))
                _ids_mv = None
                if _bin_token_ipc_enabled() and ids:
                    _ids_arr = _pack_ids_i32(ids)
                    if _ids_arr is not None:
                        setattr(cancel, "_strata_prompt_arr", _ids_arr)
                        _ids_mv = memoryview(_ids_arr).cast("B")
                _prep_hint = svc.pop_prepared_hint(len(ids)) if (_fast_prompt_prep_enabled() and hasattr(svc, "pop_prepared_hint")) else None
                if _nvme_env_flag("STRATA_BASE_PREFIX_CLONE", "0") or _nvme_env_flag("STRATA_MERKLE_CACHE", "0"):
                    binfo = _extract_base_prefix(svc, req, messages, eff_tools, kw, ids, "openai", prepared_hint=_prep_hint, full_ids_mv=_ids_mv, cache_role=cache_role)
                    if binfo is not None:
                        setattr(cancel, "_strata_base_key", binfo.base_key)
                        setattr(cancel, "_strata_base_len", binfo.root_len)
                        setattr(cancel, "_strata_base_hash64", binfo.root_hash64)
                        setattr(cancel, "_strata_base_crc32", binfo.root_crc32)
                        if binfo.merkle_hashes:
                            setattr(cancel, "_strata_merkle_hashes", binfo.merkle_hashes)
                        if binfo.semantic_roots:
                            setattr(cancel, "_strata_merkle_roots", binfo.semantic_roots)
                        if getattr(binfo, "tail_anchor_len", 0) > 0:
                            setattr(cancel, "_strata_tail_anchor_len", int(binfo.tail_anchor_len))
                _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
                run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                                   {t["name"] for t in extra}) if use_mcp else None
                chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run, force=force)
                if validator is not None:
                    chunks = structured_chunks(chunks, validator)
                chunks = self._capture(chunks, "openai")
                if not req.get("stream"):
                    try:
                        res = openai_collect(chunks)
                    finally:
                        prep_guard.release()
                    fr = res["choices"][0].get("finish_reason")
                    has_tools = bool(res["choices"][0]["message"].get("tool_calls"))
                    lease = None
                    try:
                        lease = maybe_acquire_session_lease(svc, sid, cancel, fr, has_tools, req=req, api="openai")
                    except Exception:
                        logger.warning("_openai non-stream maybe_acquire_session_lease failed", exc_info=True)
                    if sres is not None and sres.session_key:
                        try:
                            _record_turn_lineage(
                                svc, self.headers, sres,
                                messages=messages, tools=eff_tools, kwargs=kw,
                                prompt_tokens=ids,
                                generated_tokens=getattr(cancel, "_strata_generated_ids", ()),
                                assistant_message=res["choices"][0]["message"],
                                lineage_store=getattr(svc, "lineage_store", None),
                                reaper=getattr(svc, "nvme_reaper", None),
                                cache_role=getattr(cancel, "_strata_cache_role", "session"),
                            )
                        except Exception:
                            logger.warning("_openai non-stream _record_turn_lineage failed", exc_info=True)
                    resp_headers = None
                    if _cache_telemetry_on():
                        if isinstance(res.get("strata_cache"), dict):
                            _refresh_strata_cache_from_lease(res["strata_cache"], lease)
                            resp_headers = _build_cache_headers(res["strata_cache"], _timings_for_headers(res.get("timings"), cancel))
                    return self._json(200, res, headers=resp_headers)
                last_fr = None
                has_tools = False
                stream_content: list[str] = []
                stream_reasoning: list[str] = []
                stream_calls: dict[int, dict] = {}
                telemetry_on = _cache_telemetry_on()
                sse_started = False
                pending_chunks: list[dict] = []
                stream_wait_start = time.monotonic()
                if not telemetry_on:
                    self._sse()
                    sse_started = True
                # OpenAI's streaming contract: with "stream_options": {"include_usage": true} the usage rides in its own
                # last chunk, "choices": []. Clients and gateways read it there (LiteLLM ignores a usage that sits on the
                # finish_reason chunk and recounts the tokens itself, too low). Without the option the chunk is unchanged.
                # A value that is not an object is ignored (the spec allows an object or null): an exception here, after the
                # headers are out, would end the stream with an empty 200.
                stream_options = req.get("stream_options")
                split_usage = isinstance(stream_options, dict) and bool(stream_options.get("include_usage"))

                def _emit_openai_chunk(ch: dict) -> None:
                    nonlocal last_fr, has_tools
                    choices = ch.get("choices") or []
                    if choices:
                        fr = choices[0].get("finish_reason")
                        if fr:
                            last_fr = fr
                        delta = choices[0].get("delta") or {}
                        if delta.get("content"):
                            stream_content.append(delta["content"])
                        if delta.get("reasoning_content"):
                            stream_reasoning.append(delta["reasoning_content"])
                        if delta.get("tool_calls"):
                            has_tools = True
                            for tc in delta["tool_calls"]:
                                idx = tc.get("index", 0)
                                slot_tc = stream_calls.setdefault(
                                    idx,
                                    {"id": tc.get("id", ""), "type": "function", "function": {"_name_parts": [], "_arg_parts": []}},
                                )
                                if tc.get("id"):
                                    slot_tc["id"] = tc["id"]
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    slot_tc["function"]["_name_parts"].append(fn["name"])
                                if fn.get("arguments"):
                                    slot_tc["function"]["_arg_parts"].append(fn["arguments"])
                    if split_usage and ch.get("usage") is not None:
                        head = {k: v for k, v in ch.items() if k not in ("usage", "strata_cache")}
                        tail = {"id": ch["id"], "object": ch["object"], "created": ch["created"], "model": ch["model"],
                                "choices": [], "usage": ch["usage"]}
                        if "strata_cache" in ch:
                            tail["strata_cache"] = ch["strata_cache"]
                        for part in (head, tail):
                            self.wfile.write(b"data: " + _json_dumps_bytes(part) + b"\n\n")
                    else:
                        self.wfile.write(b"data: " + _json_dumps_bytes(ch) + b"\n\n")

                def _ensure_openai_sse(chunk_hint: dict | None = None) -> None:
                    nonlocal sse_started
                    if sse_started:
                        return
                    sse_started = True
                    hdrs = None
                    if telemetry_on:
                        if isinstance(chunk_hint, dict) and isinstance(chunk_hint.get("strata_cache"), dict):
                            hdrs = _build_cache_headers(chunk_hint["strata_cache"], _timings_for_headers(chunk_hint.get("timings"), cancel))
                        elif getattr(cancel, "_strata_prefill_done", False):
                            st_reused = int(getattr(cancel, "_strata_stream_reused", 0) or 0)
                            st_timings = getattr(cancel, "_strata_stream_timings", None)
                            post_ci = _build_cache_telemetry(svc, req, cancel, len(ids), st_reused, timings=st_timings, api="openai", pre_stream=False)
                            hdrs = _build_cache_headers(post_ci["strata_cache"], _timings_for_headers(st_timings, cancel))
                        else:
                            pre_ci = _build_cache_telemetry(svc, req, cancel, len(ids), 0, api="openai", pre_stream=True)
                            hdrs = _build_cache_headers(pre_ci["strata_cache"])
                    self._sse(headers=hdrs)
                    if pending_chunks:
                        for pc in pending_chunks:
                            _emit_openai_chunk(pc)
                        pending_chunks.clear()

                ka_s = _sse_keepalive_s()
                ka_pump = None
                if ka_s > 0.0:
                    def _openai_ka_disc():
                        self._note(outcome="disconnected")
                        svc.note_client_disconnect(cancel, "the client closed its connection (seen by the 0.5 s watcher)")
                    ka_pump = _SseKeepalivePump(
                        ka_s, _ensure_openai_sse, self.wfile, cancel, _openai_ka_disc, connection=self.connection
                    ).start()
                try:
                    try:
                        for c in chunks:
                            if ka_pump is not None:
                                ka_pump.lock.acquire()
                            try:
                                if c is None:
                                    if not sse_started:
                                        wait_thresh = min(15.0, ka_s) if ka_s > 0.0 else 15.0
                                        if time.monotonic() - stream_wait_start < wait_thresh:
                                            continue
                                        _ensure_openai_sse()
                                    self.wfile.write(b": keepalive\n\n" if ka_s > 0.0 else b": keep-alive\n\n")
                                else:
                                    if not sse_started:
                                        if not getattr(cancel, "_strata_prefill_done", False) and "strata_cache" not in c and "prompt_progress" not in c:
                                            pending_chunks.append(c)
                                            continue
                                        _ensure_openai_sse(c)
                                    _emit_openai_chunk(c)
                                if c is None or not getattr(cancel, "_strata_burst_pending", False):
                                    self.wfile.flush()
                                    if ka_pump is not None:
                                        ka_pump.mark_tx()
                            finally:
                                if ka_pump is not None:
                                    ka_pump.lock.release()
                    finally:
                        if ka_pump is not None:
                            ka_pump.stop()
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_openai_sse()
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel, "the client closed its connection (seen by the 0.5 s watcher)")
                except OSError as _we:
                    self._note(outcome="disconnected")
                    svc.note_client_disconnect(cancel, f"writing to the client failed ({type(_we).__name__})")           # client went away: stop the engine
                    chunks.close()
                except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_openai_sse()
                            self._chat_failed(died_note(e))
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except QueueWaitExpired as e:
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_openai_sse()
                            self._chat_failed(str(e), "rate_limit_error", "queue_wait_timeout")
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except StructuredOutputError as e:
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_openai_sse()
                            self._chat_failed(str(e), "structured_output_failed", "structured_output_failed")
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except ValueError as e:                          # the engine's ERR after the stream started: the
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_openai_sse()
                            self._chat_failed(str(e))   # headers are sent, so no 400 now
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except (GpuBusy, EngineStarting, EngineStuck, ModelBusy) as e:
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_openai_sse()
                            self._chat_failed(str(e))   # _post's handler would write HTTP into the stream's body
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except ClientGone:
                    raise
                except Exception:                                # no silent end: the client would take it for a whole answer
                    msg = self._stream_crashed()
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_openai_sse()
                            self._chat_failed(msg)
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                finally:
                    prep_guard.release()
                    try:
                        maybe_acquire_session_lease(svc, sid, cancel, last_fr, has_tools, req=req, api="openai")
                    except Exception:
                        logger.warning("_openai stream maybe_acquire_session_lease failed", exc_info=True)
                    if sres is not None and sres.session_key and last_fr is not None:
                        asst_msg = {"role": "assistant", "content": "".join(stream_content)}
                        if stream_reasoning:
                            asst_msg["reasoning_content"] = "".join(stream_reasoning)
                        if stream_calls:
                            asst_msg["tool_calls"] = [
                                {
                                    "id": tc["id"],
                                    "type": tc["type"],
                                    "function": {
                                        "name": "".join(tc["function"]["_name_parts"]),
                                        "arguments": "".join(tc["function"]["_arg_parts"]),
                                    },
                                }
                                for _k, tc in sorted(stream_calls.items())
                            ]
                        try:
                            _record_turn_lineage(
                                svc, self.headers, sres,
                                messages=messages, tools=eff_tools, kwargs=kw,
                                prompt_tokens=ids,
                                generated_tokens=getattr(cancel, "_strata_generated_ids", ()),
                                assistant_message=asst_msg,
                                lineage_store=getattr(svc, "lineage_store", None),
                                reaper=getattr(svc, "nvme_reaper", None),
                                cache_role=getattr(cancel, "_strata_cache_role", "session"),
                            )
                        except Exception:
                            logger.warning("_openai stream _record_turn_lineage failed", exc_info=True)
            finally:
                prep_guard.release()

        def _stream_crashed(self):
            """An unexpected error in a started stream: the traceback for the log, a plain sentence for the client."""
            import traceback
            print("[strata] error in a started stream:\n" + traceback.format_exc(), flush=True)
            return "the server failed while answering; the server's log has the details"

        def _chat_failed(self, message, kind="server_error", code=None):
            """A chat stream that cannot finish: the error object, then [DONE] (#5633).  No chunk with a made-up
            finish_reason: "error" is outside OpenAI's list and strict clients reject the chunk; the OpenAI SDKs raise
            on the error object itself, and the web app reads it."""
            error = {"type": kind, **({"code": code} if code else {}), "message": message}
            self._note(error=error)
            try:
                self.wfile.write(b"data: " + json.dumps({"error": error}).encode() + b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")

        def _responses_ready(self, req, events):
            """Send a finished Responses result that did not run on the engine."""
            if not req.get("stream"):
                return self._json(200, responses_api.collect(events))
            self._sse()
            try:
                for e in events:
                    self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                     _json_dumps_bytes(e) + b"\n\n")
                    self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")

        def _cache_warm(self, req: dict) -> None:
            """POST /v1/cache/warm: unified session/NVMe touch OR cold prefix prefill warming."""
            has_prompt = any(req.get(k) not in (None, "", []) for k in ("messages", "system", "input"))
            sid = (
                req.get("session_id")
                or req.get("prompt_cache_key")
                or req.get("lease_id")
                or self.headers.get("X-Session-ID")
                or self.headers.get("session_id")
                or ""
            )
            sid = str(sid).strip()

            # Mode 1: Touch-only (existing VRAM lease or NVMe async prefetch; no GPU slot needed).
            if not has_prompt:
                if not sid:
                    self._json(400, {"error": {"type": "invalid_request_error",
                                               "message": "provide messages, input, system, or session_id/prompt_cache_key"}})
                    return
                touch_req = dict(req)
                if req.get("ttl") is not None:
                    _, parsed_ttl = _parse_cache_ttl(req.get("ttl"))
                    if parsed_ttl is not None:
                        touch_req["ttl"] = parsed_ttl
                res = svc.warmup_session(sid, touch_req)
                w_status = "hit" if res.get("state") == "vram_resident" else ("warm" if res.get("warmed") else "cold")
                w_tier = "vram" if res.get("state") == "vram_resident" else ("nvme" if res.get("state") == "nvme_cached" else "none")
                w_ttl = int(round(float(res.get("expires_in") or 0)))
                w_held = int(res.get("held_tokens") or 0)
                w_exp = int(time.time()) + w_ttl if w_ttl > 0 else 0
                hdrs = _build_cache_headers({
                    "status": w_status,
                    "tier": w_tier,
                    "cached_tokens": w_held if res.get("warmed") else 0,
                    "ttl_seconds": w_ttl,
                    "expires_at": w_exp,
                })
                body = {
                    "object": "cache.warm",
                    "status": "warmed" if res.get("warmed") else "not_cached",
                    "cache_status": w_status,
                    "tier": w_tier,
                    "session_id": sid,
                    "cached_tokens": w_held if res.get("warmed") else 0,
                    "ttl_seconds": w_ttl,
                    "expires_at": w_exp,
                    **{k: v for k, v in res.items() if k not in ("status", "session_id")},
                }
                self._json(200, body, headers=hdrs)
                return

            # Mode 2: Prefix/system-prompt prefill warm (counts under reserve_inference).
            check_model = getattr(svc, "check_model", None)
            if callable(check_model):
                model_err = check_model(req)
                if model_err is not None:
                    self._json(404, {"error": model_err})
                    return
            reserved_warm = svc.reserve_inference()
            if reserved_warm is None:
                self._json(503, {"error": {"type": "server_error", "code": "server_draining",
                                           "message": "this instance is draining; retry against the next instance"}},
                           retry_after=1)
                return
            if not reserved_warm:
                self._json(429, {"error": {"type": "rate_limit_error", "code": "admission_full",
                                           "message": "the inference admission limit is full; retry later"}},
                           retry_after=1)
                return

            cancel = threading.Event()
            warm_guard = None
            try:
                api = str(req.get("api") or "").strip().lower()
                if not api:
                    if req.get("input") is not None and req.get("messages") is None:
                        api = "responses"
                    elif req.get("system") is not None or _has_anthropic_cache_control(req):
                        api = "anthropic"
                    else:
                        api = "openai"
                if api not in ("openai", "anthropic", "responses"):
                    raise ValueError(f"unsupported api for /v1/cache/warm: {api!r}")

                warm_req = dict(req)
                if req.get("ttl") is not None:
                    lbl, sec = _parse_cache_ttl(req.get("ttl"))
                    if sec is not None:
                        pco = dict(warm_req.get("prompt_cache_options") or {}) if isinstance(warm_req.get("prompt_cache_options"), dict) else {}
                        pco.setdefault("ttl", lbl or int(sec))
                        warm_req["prompt_cache_options"] = pco
                if sid:
                    warm_req.setdefault("prompt_cache_key", sid)
                    warm_req["_session_id"] = sid
                warm_req["strata_checkpoint"] = True
                warm_req["_prio"] = "background"

                if api == "anthropic":
                    messages, tools, kw = anthropic_to_messages(warm_req, svc.anthropic_think_unasked)
                elif api == "responses":
                    responses_api.check_request(warm_req)
                    messages = responses_api.input_messages(warm_req)
                    tools, _, _ = responses_api.request_tools(warm_req)
                    kw = responses_api.template_kwargs(warm_req, {"reasoning_effort": svc.effort_default()})
                else:
                    raw_msgs = warm_req.get("messages")
                    messages = list(raw_msgs) if isinstance(raw_msgs, list) else []
                    sys_val = warm_req.get("system")
                    if sys_val not in (None, "") and not (messages and isinstance(messages[0], dict) and messages[0].get("role") in ("system", "developer")):
                        sys_txt = sys_val if isinstance(sys_val, str) else "\n".join(
                            str(b.get("text", "")) for b in sys_val if isinstance(b, dict) and b.get("type") == "text"
                        ) if isinstance(sys_val, list) else str(sys_val)
                        if sys_txt:
                            messages.insert(0, {"role": "system", "content": sys_txt})
                    if not messages:
                        raise ValueError("messages is required for openai cache warm")
                    tools = warm_req.get("tools") if isinstance(warm_req.get("tools"), list) else None
                    kw = {}
                    eff_def = svc.effort_default()
                    if eff_def is not None:
                        kw["reasoning_effort"] = eff_def
                    if "enable_thinking" in warm_req:
                        kw["enable_thinking"] = bool(warm_req["enable_thinking"])

                self._no_local_images(messages)
                svc.load()
                svc.validate_loop_request(warm_req)
                eff_tools = _canonicalize_tools(tools) if (tools and _nvme_env_flag("STRATA_CANONICAL_TOOLS", "0")) else tools
                setattr(cancel, "_strata_api_kind", api)
                if sid:
                    setattr(cancel, "_strata_session_id", sid)
                use_router = (_nvme_env_flag("STRATA_UNIFIED_SESSION_LEASE", "0") or _nvme_env_flag("STRATA_SESSION_HASH_V2", "0")
                              or _nvme_env_flag("STRATA_NVME_PERSIST", "0") or _nvme_env_flag("STRATA_BASE_PREFIX_CLONE", "0"))
                sres = None
                if use_router:
                    sres = _resolve_and_acquire_session(
                        svc, self.headers, warm_req, api,
                        messages=messages, tools=eff_tools, kwargs=kw,
                        lineage_store=getattr(svc, "lineage_store", None),
                        allow_hash_v2=False,
                    )
                    if sres.session_id:
                        sid = sres.session_id
                        setattr(cancel, "_strata_session_id", sres.session_id)
                        setattr(cancel, "_strata_nvme_key", sres.session_key)
                        setattr(cancel, "_strata_expected_seq", sres.expected_seq)
                        setattr(cancel, "_strata_expected_crc32", sres.expected_crc32)
                        setattr(cancel, "_strata_is_turn1", bool(sres.is_turn1))

                self._watch_client(cancel)
                warm_guard = svc.begin_admission_prep(cancel)
                with svc.admit_preparing(cancel):
                    ids, thinking, max_new = svc.prepare(messages, eff_tools, kw, 1, force=None, req=warm_req, cancel=cancel, as_array=_zero_copy_ids_enabled())
                if sid:
                    _snapshot_pre_cache_state(svc, sid, cancel, session_key=(sres.session_key if sres is not None else ""))

                base_key = ""
                _prep_hint = svc.pop_prepared_hint(len(ids)) if (_fast_prompt_prep_enabled() and hasattr(svc, "pop_prepared_hint")) else None
                if _nvme_env_flag("STRATA_BASE_PREFIX_CLONE", "0") or _nvme_env_flag("STRATA_MERKLE_CACHE", "0"):
                    binfo = _extract_base_prefix(svc, warm_req, messages, eff_tools, kw, ids, api, prepared_hint=_prep_hint)
                    if binfo is not None:
                        base_key = binfo.base_key
                        setattr(cancel, "_strata_base_key", binfo.base_key)
                        setattr(cancel, "_strata_base_len", binfo.root_len)
                        setattr(cancel, "_strata_base_hash64", binfo.root_hash64)
                        setattr(cancel, "_strata_base_crc32", binfo.root_crc32)
                        if binfo.merkle_hashes:
                            setattr(cancel, "_strata_merkle_hashes", binfo.merkle_hashes)
                        if binfo.semantic_roots:
                            setattr(cancel, "_strata_merkle_roots", binfo.semantic_roots)

                done = None
                t0 = time.perf_counter()
                try:
                    for kind, x in svc.run(ids, thinking, eff_tools, max_new, warm_req, cancel, None):
                        if kind == "done":
                            done = x
                finally:
                    warm_guard.release()
                    warm_guard = None
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                reused = int((done or {}).get("reused") or getattr(cancel, "_strata_stream_reused", 0) or 0)
                timings = (done or {}).get("timings") or getattr(cancel, "_strata_last_timings", None) or {}
                prompt_ms = round(float(timings.get("prompt_ms") if isinstance(timings, dict) and timings.get("prompt_ms") is not None else wall_ms), 2)
                lease = None
                if sid:
                    try:
                        lease = maybe_acquire_session_lease(svc, sid, cancel, "stop", bool(eff_tools), req=warm_req, api=api)
                    except Exception:
                        logger.warning("_cache_warm maybe_acquire_session_lease failed", exc_info=True)
                ci = _build_cache_telemetry(svc, warm_req, cancel, len(ids), reused, timings=timings, api=api, pre_stream=False)
                sc = ci["strata_cache"]
                _refresh_strata_cache_from_lease(sc, lease)
                hdrs = _build_cache_headers(sc, _timings_for_headers(timings, cancel))
                body = {
                    "object": "cache.warm",
                    "status": "warmed",
                    "cache_status": sc["status"],
                    "tier": sc["tier"],
                    "prompt_tokens": len(ids),
                    "cached_tokens": reused,
                    "cache_write_tokens": ci["cache_write_tokens"],
                    "session_id": sid,
                    "base_key": base_key,
                    "ttl_seconds": sc["ttl_seconds"],
                    "expires_at": sc["expires_at"],
                    "prefill_ms": prompt_ms,
                }
                self._json(200, body, headers=hdrs)
            except (ResponsesError, ContextOverflow) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ModelBusy as e:
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except QueueWaitExpired as e:
                self._json(429, {"error": {"type": "rate_limit_error", "code": "queue_wait_timeout", "message": str(e)}}, retry_after=1)
            except (GpuBusy, EngineStarting, EngineStuck, EngineDied, EngineNonFinite) as e:
                ra = getattr(e, "retry_after", None)
                self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                           headers={"Retry-After": int(ra)} if ra else None)
            finally:
                if warm_guard is not None:
                    warm_guard.release()
                svc.release_inference()

        def _responses(self, req):
            """#451: POST /v1/responses - OpenAI's Responses API, stateless (serve/responses.py), on the chat path.
            Errors use the Responses format; once the stream has started they arrive as a response.failed event."""
            try:
                title = (responses_api.thread_title_events(req, svc.model_for(req))
                         if svc.codex_thread_titles else None)
            except ResponsesError as e:
                return self._json(e.status, e.body())
            if title is not None:
                return self._responses_ready(req, title)
            cancel = threading.Event()
            try:
                self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
                try:
                    ids, thinking, tools, max_new, asm, validator, req, force = self._responses_prepare(req, cancel)
                except ClientGone:
                    self._note(outcome="disconnected")
                    return
                except ResponsesError as e:
                    return self._json(e.status, e.body())
                except ModelBusy as e:
                    return self._json(409, responses_error_body(str(e), "server_error", code="model_busy"))
                except (GpuBusy, EngineStarting, EngineStuck, EngineDied) as e:
                    ra = getattr(e, "retry_after", None)         # #1997: as chat and messages (only GpuBusy carries one)
                    return self._json(503, responses_error_body(str(e), "server_error", code="server_error"),
                                      headers={"Retry-After": int(ra)} if ra else None)
                resp_id = str(asm.response.get("id") or "")
                resp_msgs = list(getattr(cancel, "_strata_resp_messages", None) or [])
                if resp_id:
                    with svc._active_responses_lock:
                        svc._active_responses[resp_id] = (cancel, asm, resp_msgs)

                def check(text, finish):
                    return validated_json(text, validator, finish)

                def events():
                    yield from asm.start()
                    done = None
                    quiet = time.monotonic()
                    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force):
                        if kind == "ping":
                            quiet = time.monotonic()
                            yield None
                        elif kind == "event":
                            out = asm.feed(x)
                            if out:
                                quiet = time.monotonic()
                                yield from out
                            elif time.monotonic() - quiet >= KEEPALIVE_S:
                                quiet = time.monotonic()
                                yield None
                        elif kind == "done":
                            done = x
                    if done is not None and done["finish"] != "cancel" and not cancel.is_set():
                        yield from asm.finish(done, check)
                    elif cancel.is_set() or (done or {}).get("finish") == "cancel":
                        # no final event exists: collect() must not read the last delta as the answer, a stream must not
                        # end without response.failed.  Cancelled by cancel_owned_requests, or by a client that left
                        if svc.draining:
                            raise ServerStopping("this instance is draining; retry against the next instance")
                        raise ClientGone()
                items = self._capture(events(), "responses")
                def _finish_resp_lease(resp_obj: dict | None):
                    rctx = getattr(cancel, "_strata_resp_ctx", None)
                    has_t = bool(asm.called)
                    fr = "tool_calls" if has_t else "stop"
                    lease = None
                    if rctx is None:
                        fallback_sid = str(getattr(cancel, "_strata_session_id", "") or req.get("_session_id") or "")
                        if fallback_sid and _cache_telemetry_on():
                            try:
                                lease = maybe_acquire_session_lease(svc, fallback_sid, cancel, fr, has_t, req=req, api="responses")
                            except Exception:
                                logger.warning("_responses maybe_acquire_session_lease failed", exc_info=True)
                        if _responses_store_on() and isinstance(resp_obj, dict) and resp_obj.get("store") is True and resp_obj.get("status") in ("completed", "incomplete"):
                            lstore = getattr(svc, "lineage_store", None)
                            if lstore is not None:
                                try:
                                    lstore.put_response(
                                        str(resp_obj.get("id") or ""),
                                        f"resp:{resp_obj.get('id')}",
                                        fallback_sid or f"resp-{str(resp_obj.get('id') or '')[:16]}",
                                        len(ids) + len(getattr(cancel, "_strata_generated_ids", ()) or ()),
                                        messages=resp_msgs,
                                        endpoint="responses",
                                        store_messages=True,
                                        response_obj=resp_obj,
                                    )
                                except Exception:
                                    logger.warning("_responses store put_response failed", exc_info=True)
                        return lease
                    r_sres, r_msgs, r_tools, r_kw = rctx
                    eff_sid = r_sres.session_id or (str(getattr(cancel, "_strata_session_id", "") or "") if _cache_telemetry_on() else "")
                    if eff_sid:
                        try:
                            lease = maybe_acquire_session_lease(svc, eff_sid, cancel, fr, has_t, req=req, api="responses")
                        except Exception:
                            logger.warning("_responses maybe_acquire_session_lease failed", exc_info=True)
                    if r_sres.session_key and isinstance(resp_obj, dict) and resp_obj.get("status") in ("completed", "incomplete"):
                        asst_txt = []
                        asst_rsn = []
                        asst_calls = []
                        for item in resp_obj.get("output") or []:
                            if item.get("type") == "message":
                                for part in item.get("content") or []:
                                    if part.get("type") == "output_text" and part.get("text"):
                                        asst_txt.append(part["text"])
                            elif item.get("type") == "reasoning":
                                for part in item.get("content") or []:
                                    if part.get("text"):
                                        asst_rsn.append(part["text"])
                            elif item.get("type") == "function_call":
                                try:
                                    args_obj = json.loads(item.get("arguments") or "{}")
                                except Exception:
                                    args_obj = {}
                                asst_calls.append({"function": {"name": item.get("name"), "arguments": args_obj}})
                        asst_msg = {"role": "assistant", "content": "".join(asst_txt)}
                        if asst_rsn:
                            asst_msg["reasoning_content"] = "".join(asst_rsn)
                        if asst_calls:
                            asst_msg["tool_calls"] = asst_calls
                        try:
                            _record_turn_lineage(
                                svc, self.headers, r_sres,
                                messages=r_msgs, tools=r_tools, kwargs=r_kw,
                                prompt_tokens=ids,
                                generated_tokens=getattr(cancel, "_strata_generated_ids", ()),
                                assistant_message=asst_msg,
                                response_id=str(resp_obj.get("id") or ""),
                                lineage_store=getattr(svc, "lineage_store", None),
                                reaper=getattr(svc, "nvme_reaper", None),
                                cache_role=getattr(cancel, "_strata_cache_role", "session"),
                                response_obj=(resp_obj if (_responses_store_on() and resp_obj.get("store") is True) else None),
                            )
                        except Exception:
                            logger.warning("_responses _record_turn_lineage failed", exc_info=True)
                    return lease

                if not req.get("stream"):
                    try:
                        try:
                            result = responses_api.collect(items)
                        finally:
                            _release_prep_guard(cancel)
                    except StructuredOutputError as e:
                        return self._json(502, responses_error_body(str(e), "server_error",
                                                                    code="structured_output_failed"))
                    except QueueWaitExpired as e:
                        return self._json(429, responses_error_body(str(e), "server_error",
                                                                    code="queue_wait_timeout"), retry_after=1)
                    except ServerStopping as e:                  # as a request refused while draining
                        return self._json(503, responses_error_body(str(e), "server_error", code="server_draining"),
                                          retry_after=1)
                    except EngineDied as e:
                        return self._json(503, responses_error_body(died_note(e), "server_error",
                                                                    code="server_error"))
                    except EngineNonFinite as e:                 # #879, twice: not the request's fault
                        return self._json(503, responses_error_body(str(e), "server_error", code="server_error"))
                    except ValueError as e:                      # the engine's ERR line
                        return self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                    lease = _finish_resp_lease(result)
                    if resp_id:
                        with svc._active_responses_lock:
                            svc._active_responses.pop(resp_id, None)
                    resp_headers = None
                    if _cache_telemetry_on() and isinstance(result.get("strata_cache"), dict):
                        _refresh_strata_cache_from_lease(result["strata_cache"], lease)
                        resp_headers = _build_cache_headers(result["strata_cache"], _timings_for_headers(result.get("timings"), cancel))
                    return self._json(200, result, headers=resp_headers)
                telemetry_on = _cache_telemetry_on()
                sse_started = False
                pending_events: list[dict] = []
                last = time.monotonic()
                if not telemetry_on:
                    self._sse()
                    sse_started = True

                def send(e):
                    self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                     _json_dumps_bytes(e) + b"\n\n")

                def _ensure_resp_sse(ev_hint: dict | None = None) -> None:
                    nonlocal sse_started
                    if sse_started:
                        return
                    sse_started = True
                    hdrs = None
                    if telemetry_on:
                        resp_hint = ev_hint.get("response") if isinstance(ev_hint, dict) else None
                        if isinstance(resp_hint, dict) and isinstance(resp_hint.get("strata_cache"), dict):
                            hdrs = _build_cache_headers(resp_hint["strata_cache"], _timings_for_headers(resp_hint.get("timings"), cancel))
                        elif getattr(cancel, "_strata_prefill_done", False):
                            st_reused = int(getattr(cancel, "_strata_stream_reused", 0) or 0)
                            st_timings = getattr(cancel, "_strata_stream_timings", None)
                            post_ci = _build_cache_telemetry(svc, req, cancel, len(ids), st_reused, timings=st_timings, api="responses", pre_stream=False)
                            hdrs = _build_cache_headers(post_ci["strata_cache"], _timings_for_headers(st_timings, cancel))
                        else:
                            pre_ci = _build_cache_telemetry(svc, req, cancel, len(ids), 0, api="responses", pre_stream=True)
                            hdrs = _build_cache_headers(pre_ci["strata_cache"])
                    self._sse(headers=hdrs)
                    if pending_events:
                        for pe in pending_events:
                            send(pe)
                        pending_events.clear()

                final_resp_obj = None
                ka_s = _sse_keepalive_s()
                ka_pump = None
                if ka_s > 0.0:
                    def _resp_ka_disc():
                        self._note(outcome="disconnected")
                        svc.note_client_disconnect(cancel, "the client closed its connection (seen by the 0.5 s watcher)")
                    ka_pump = _SseKeepalivePump(
                        ka_s, _ensure_resp_sse, self.wfile, cancel, _resp_ka_disc, connection=self.connection
                    ).start()
                try:
                    try:
                        for e in items:
                            if ka_pump is not None:
                                ka_pump.lock.acquire()
                            try:
                                if e is None:
                                    # Codex's idle timeout (5 minutes by default) counts events, not SSE comments: while a long
                                    # prompt is read, a response.in_progress every 15 s tells it the server is still working
                                    if not sse_started:
                                        wait_thresh = min(15.0, ka_s) if ka_s > 0.0 else 15.0
                                        if time.monotonic() - last < wait_thresh:
                                            continue
                                        _ensure_resp_sse()
                                    if time.monotonic() - last >= 15:
                                        send(asm.in_progress())
                                        last = time.monotonic()
                                    else:
                                        self.wfile.write(b": keepalive\n\n" if ka_s > 0.0 else b": keep-alive\n\n")
                                else:
                                    if not sse_started:
                                        if not getattr(cancel, "_strata_prefill_done", False) and e.get("type") not in ("response.completed", "response.incomplete", "response.failed"):
                                            pending_events.append(e)
                                            continue
                                        _ensure_resp_sse(e)
                                    if e.get("type") in ("response.completed", "response.incomplete"):
                                        final_resp_obj = e.get("response")
                                    send(e)
                                    last = time.monotonic()
                                if e is None or not getattr(cancel, "_strata_burst_pending", False):
                                    self.wfile.flush()
                                    if ka_pump is not None:
                                        ka_pump.mark_tx()
                            finally:
                                if ka_pump is not None:
                                    ka_pump.lock.release()
                    finally:
                        if ka_pump is not None:
                            ka_pump.stop()
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_resp_sse()
                            self.wfile.flush()
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel, "the client closed its connection (seen by the 0.5 s watcher)")
                except OSError as _we:
                    self._note(outcome="disconnected")
                    svc.note_client_disconnect(cancel, f"writing to the client failed ({type(_we).__name__})")           # client went away: stop the engine
                    items.close()
                except EngineDied as e:                          # mid-stream: response.failed, then the stream ends
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_resp_sse()
                            self._responses_failed(asm, died_note(e), "server_error", send)
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except ServerStopping as e:                      # server_error: ResponseErrorCode is a closed list
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_resp_sse()
                            self._responses_failed(asm, str(e), "server_error", send)
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except QueueWaitExpired as e:
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_resp_sse()
                            self._responses_failed(asm, str(e), "queue_wait_timeout", send)
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except StructuredOutputError as e:
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_resp_sse()
                            self._responses_failed(asm, str(e), "structured_output_failed", send)
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except ValueError as e:                          # the engine's ERR after the stream started
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_resp_sse()
                            self._responses_failed(asm, str(e), "server_error", send)
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except (GpuBusy, EngineStarting, EngineStuck, ModelBusy) as e:   # _post would write HTTP into the stream's body
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_resp_sse()
                            self._responses_failed(asm, str(e), "server_error", send)
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except ClientGone:
                    raise
                except Exception:                                # no silent end: the client would take it for a whole answer
                    msg = self._stream_crashed()
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_resp_sse()
                            self._responses_failed(asm, msg, "server_error", send)
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                finally:
                    _release_prep_guard(cancel)
                    if final_resp_obj is not None:
                        _finish_resp_lease(final_resp_obj)
                    if resp_id:
                        with svc._active_responses_lock:
                            svc._active_responses.pop(resp_id, None)
            finally:
                _release_prep_guard(cancel)
                _rid_cleanup = locals().get("resp_id", "")
                if _rid_cleanup:
                    with svc._active_responses_lock:
                        svc._active_responses.pop(_rid_cleanup, None)

        def _responses_failed(self, asm, message, code, send):
            e = asm.failed(message, code)
            self._note(error=e["response"]["error"])
            try:
                send(e)
                self.wfile.flush()
            except OSError:
                pass

        def _responses_prepare(self, req, cancel=None):
            responses_api.check_request(req)
            messages = responses_api.input_messages(req)
            tools, names, skipped = responses_api.request_tools(req)
            resp_sid = ""
            if _cache_telemetry_on():
                prio, _ = _resolve_request_priority(self.headers, req)
                self._note(priority=prio)
                req = {**req, "_prio": prio}
                resp_sid = extract_session_id(self.headers, req, messages)
                if resp_sid:
                    req["_session_id"] = resp_sid
                    if cancel is not None:
                        setattr(cancel, "_strata_session_id", resp_sid)
                resp_cache_role = _parse_cache_role(self.headers, req)
                if cancel is not None:
                    setattr(cancel, "_strata_api_kind", "responses")
                    setattr(cancel, "_strata_cache_role", resp_cache_role)
                    if resp_cache_role == "ephemeral":
                        setattr(cancel, "_strata_ephemeral", True)
                        req["_session_id"] = ""
                        setattr(cancel, "_strata_session_id", "")
                    if _parse_cache_control_options(req, api="responses").get("mode") == "bypass":
                        setattr(cancel, "_strata_cache_bypass", True)
            use_router = (_nvme_env_flag("STRATA_UNIFIED_SESSION_LEASE", "0") or _nvme_env_flag("STRATA_SESSION_HASH_V2", "0")
                          or _nvme_env_flag("STRATA_NVME_PERSIST", "0") or _nvme_env_flag("STRATA_BASE_PREFIX_CLONE", "0")
                          or _responses_store_on())
            if tools and _nvme_env_flag("STRATA_CANONICAL_TOOLS", "0"):
                tools = _canonicalize_tools(tools)
                if cancel is not None and tools is not None:
                    setattr(cancel, "_strata_canonical_tools_id", id(tools))
            sres = None
            if use_router:
                sres = _resolve_and_acquire_session(
                    svc, self.headers, req, "responses",
                    messages=messages, tools=tools, kwargs=None,
                    lineage_store=getattr(svc, "lineage_store", None),
                    allow_hash_v2=False,
                )
                if sres.previous_messages:
                    prev_sys = [m for m in sres.previous_messages if m.get("role") == "system"]
                    prev_tail = [m for m in sres.previous_messages if m.get("role") != "system"]
                    cur_sys = [m for m in messages if m.get("role") == "system"]
                    cur_tail = [m for m in messages if m.get("role") != "system"]
                    if not (len(cur_tail) > len(prev_tail) and cur_tail[:len(prev_tail)] == prev_tail):
                        messages = (cur_sys or prev_sys) + prev_tail + cur_tail
                if cancel is not None and sres.session_id:
                    _rcr = getattr(cancel, "_strata_cache_role", "session")
                    if _rcr == "ephemeral":
                        sres.cache_role = "ephemeral"
                        req["_session_id"] = ""
                    setattr(cancel, "_strata_session_id", "" if _rcr == "ephemeral" else sres.session_id)
                    setattr(cancel, "_strata_nvme_key", "" if _rcr == "ephemeral" else sres.session_key)
                    setattr(cancel, "_strata_expected_seq", sres.expected_seq)
                    setattr(cancel, "_strata_expected_crc32", sres.expected_crc32)
                    setattr(cancel, "_strata_expected_turn_k", int(getattr(sres, "expected_turn_k", 0) or 0))
                    setattr(cancel, "_strata_expected_turn_crc32", int(getattr(sres, "expected_turn_crc32", 0) or 0))
                    setattr(cancel, "_strata_is_turn1", bool(sres.is_turn1))
            force = svc.force_text(forced_call(req.get("tool_choice"), tools))   # "required" / {"type": "function", "name": N}
            kw = responses_api.template_kwargs(req, {"reasoning_effort": svc.effort_default()})
            try:
                self._no_local_images(messages)              # as on the chat route: no file read for a foreign page
            except ValueError as e:
                raise ResponsesError(str(e), "input") from None
            try:
                native_format = bool(getattr(svc, "nemochonk", False) and getattr(svc.template, "native_json_schema", False))
                tf = responses_api.text_format(req)
                messages, validator = prepare_format(tf, messages, with_tools=bool(tools), inject_prompt=not native_format)
                if validator is not None and native_format:
                    kw = {**kw, "json_schema": format_schema(tf)}
            except ValueError as e:
                raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
            noted = svc.__dict__.setdefault("hosted_tools_noted", set())   # said once per tool, not per request
            if set(skipped) - noted:
                print(f"[strata] /v1/responses: left out the hosted tools {', '.join(sorted(set(skipped) - noted))} "
                      f"(this server cannot run them)", flush=True)
                noted.update(skipped)
            if req.get("max_output_tokens") is None and "max_tokens" in svc.shared:   # the shared Chat settings
                req = {**req, "max_output_tokens": svc.shared["max_tokens"]}
            try:
                svc.reasoning_budget(req)                    # a bad value is a 400 before anything is sent
            except ValueError as e:
                raise ResponsesError(str(e), "reasoning_budget_tokens") from None
            try:
                stop_strings(req)
            except ValueError as e:
                raise ResponsesError(str(e), "stop") from None
            try:
                check_request_sampling(req)                   # the request is also the sampling dict (see below)
            except ValueError as e:                           # its message starts with the field's name: the param
                raise ResponsesError(str(e), str(e).partition(":")[0]) from None
            svc.load()
            try:
                svc.validate_loop_request(req)
            except ValueError as e:
                raise ResponsesError(str(e), str(e).partition(":")[0]) from None
            # #924 (opt-in): a Codex compaction request is rendered with its conversation's tools, so its prompt
            # starts as the cached one did; the parser and the response keep the request's own tools
            shown = responses_api.prompt_tools(req, tools) if svc.codex_compaction_cache else tools
            early_guard = getattr(self, "_post_prep_guard", None)
            self._post_prep_guard = None
            resp_guard = svc.begin_admission_prep(cancel, existing_guard=early_guard)
            try:
                if use_router and sres is not None and not sres.session_id and _hash_v2_prehydrate_on():
                    sres = _resolve_and_acquire_session(
                        svc, self.headers, req, "responses",
                        messages=messages, tools=shown, kwargs=kw,
                        lineage_store=getattr(svc, "lineage_store", None),
                        allow_hash_v2=True,
                    )
                    if cancel is not None and sres.session_id:
                        setattr(cancel, "_strata_session_id", sres.session_id)
                        setattr(cancel, "_strata_nvme_key", sres.session_key)
                        setattr(cancel, "_strata_expected_seq", sres.expected_seq)
                        setattr(cancel, "_strata_expected_crc32", sres.expected_crc32)
                        setattr(cancel, "_strata_is_turn1", bool(sres.is_turn1))
                eng_spec = getattr(svc, "engine", None)
                if (
                    cancel is not None
                    and sres is not None
                    and sres.session_key
                    and not getattr(cancel, "_strata_cache_bypass", False)
                    and hasattr(eng_spec, "nvme_maybe_speculative_hydrate")
                ):
                    eng_spec.nvme_maybe_speculative_hydrate(
                        cancel, sres.session_id, sres.session_key, getattr(svc, "nvme_reaper", None)
                    )
                req_max_out = int(req.get("max_output_tokens") or 0)
                if _cache_telemetry_on() and _parse_cache_control_options(req, api="responses").get("prewarm"):
                    req_max_out = 1
                    req.setdefault("strata_checkpoint", True)
                auto_truncate = _cache_telemetry_on() and req.get("truncation") == "auto"
                with svc.admit_preparing(cancel):
                    try:
                        def _prepare_once(_msgs, _shown):
                            return svc.prepare(_msgs, _shown, kw, req_max_out, force=force, req=req, cancel=cancel, as_array=_zero_copy_ids_enabled())
                        try:
                            ids, thinking, max_new = _prepare_once(messages, shown)
                        except ValueError as first_err:
                            if shown is not tools:
                                shown = tools                            # too long with the kept tools: the request as sent
                                try:
                                    ids, thinking, max_new = _prepare_once(messages, shown)
                                except ValueError as second_err:
                                    first_err = second_err
                                else:
                                    first_err = None
                            if first_err is not None:
                                if auto_truncate and (isinstance(first_err, ContextOverflow) or "context" in str(first_err).lower()):
                                    cur_msgs = list(messages)
                                    fitted = None
                                    while True:
                                        nxt = _truncate_oldest_non_system(cur_msgs)
                                        if nxt is None:
                                            break
                                        cur_msgs = nxt
                                        try:
                                            fitted = _prepare_once(cur_msgs, shown)
                                            break
                                        except ValueError as te:
                                            if isinstance(te, ContextOverflow) or "context" in str(te).lower():
                                                first_err = te
                                                continue
                                            raise
                                    if fitted is None:
                                        raise first_err
                                    messages = cur_msgs
                                    ids, thinking, max_new = fitted
                                else:
                                    raise first_err
                    except BaseException as e:
                        if hasattr(eng_spec, "nvme_cleanup_speculative_hydrate"):
                            eng_spec.nvme_cleanup_speculative_hydrate(cancel)
                        if isinstance(e, ResponsesError):
                            raise
                        if isinstance(e, ValueError):                # too long for the context, an image without vision
                            raise ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None) \
                                from None
                        raise
                if svc.codex_compaction_cache:
                    responses_api.prompt_made(req, shown)
                _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))
                # #4621 / #1917: what the client's own tool_search returned in THIS request's input is declared in the
                # conversation where the search answered; after the prompt is made (so its start, and the conversation
                # cache, stay as they were) the parser and the response accept exactly those names as declared - never a
                # guessed one.  tool_choice "none" (tools None) hides the found tools too.
                found, found_names = responses_api.client_found_tools(req)
                if tools is not None and found:
                    tools = tools + [t for t in found if t["name"] not in names]
                    names = {**found_names, **names}
                include = req.get("include") if isinstance(req.get("include"), list) else []
                if use_router and sres is not None and not sres.session_id:
                    sres = _resolve_and_acquire_session(
                        svc, self.headers, req, "responses",
                        messages=messages, tools=shown, kwargs=kw,
                        lineage_store=getattr(svc, "lineage_store", None),
                        allow_hash_v2=True,
                        prompt_tokens=ids,
                    )
                    if cancel is not None and sres.session_id:
                        setattr(cancel, "_strata_session_id", sres.session_id)
                        setattr(cancel, "_strata_nvme_key", sres.session_key)
                        setattr(cancel, "_strata_expected_seq", sres.expected_seq)
                        setattr(cancel, "_strata_expected_crc32", sres.expected_crc32)
                        setattr(cancel, "_strata_is_turn1", bool(sres.is_turn1))
                if cancel is not None:
                    eff_resp_sid = (sres.session_id if (sres is not None and sres.session_id) else "") or resp_sid
                    _snapshot_pre_cache_state(svc, eff_resp_sid, cancel, session_key=(sres.session_key if sres is not None else ""))
                _ids_mv = None
                if _bin_token_ipc_enabled() and ids and cancel is not None:
                    _ids_arr = _pack_ids_i32(ids)
                    if _ids_arr is not None:
                        setattr(cancel, "_strata_prompt_arr", _ids_arr)
                        _ids_mv = memoryview(_ids_arr).cast("B")
                _prep_hint = svc.pop_prepared_hint(len(ids)) if (_fast_prompt_prep_enabled() and hasattr(svc, "pop_prepared_hint")) else None
                if (_nvme_env_flag("STRATA_BASE_PREFIX_CLONE", "0") or _nvme_env_flag("STRATA_MERKLE_CACHE", "0")) and cancel is not None:
                    binfo = _extract_base_prefix(svc, req, messages, shown, kw, ids, "responses", prepared_hint=_prep_hint, full_ids_mv=_ids_mv, cache_role=getattr(cancel, "_strata_cache_role", "session"))
                    if binfo is not None:
                        setattr(cancel, "_strata_base_key", binfo.base_key)
                        setattr(cancel, "_strata_base_len", binfo.root_len)
                        setattr(cancel, "_strata_base_hash64", binfo.root_hash64)
                        setattr(cancel, "_strata_base_crc32", binfo.root_crc32)
                        if binfo.merkle_hashes:
                            setattr(cancel, "_strata_merkle_hashes", binfo.merkle_hashes)
                        if binfo.semantic_roots:
                            setattr(cancel, "_strata_merkle_roots", binfo.semantic_roots)
                        if getattr(binfo, "tail_anchor_len", 0) > 0:
                            setattr(cancel, "_strata_tail_anchor_len", int(binfo.tail_anchor_len))
                asm = responses_api.Assembler(req, svc.model_for(req), len(ids), names,
                                              "reasoning.encrypted_content" in include, validator is not None)
                if cancel is not None:
                    setattr(cancel, "_strata_resp_messages", list(messages))
                if cancel is not None and sres is not None:
                    setattr(cancel, "_strata_resp_ctx", (sres, messages, shown, kw))
            except BaseException:
                resp_guard.release()
                raise
            # the request is also the sampling dict, as on the chat path (temperature, top_p, top_k, seed, ...)
            return ids, thinking, tools, max_new, asm, validator, req, force

        def _tokenize(self, req):
            """POST /tokenize: the prompt this server would read, rendered and tokenized - the model does not run.
            vLLM's /tokenize shape: a 'prompt' (plain text) or a chat 'messages' conversation, and the token ids,
            their count and the context length.  A chat request is read as /v1/chat/completions would read it
            (openai_to_messages: the same template, the same tools and thinking level), so the count a client
            plans from here is the count its request would take, `response_format`'s schema directive included.  The
            web app's `strata_mcp` is refused: the MCP tools it adds are not counted here, so the figure would be low.
            The request's `model` is accepted like the other routes accept it: this server has one model, and every
            name reaches it (the client's own deployment id)."""
            if "content" in req:                        # alternate API name for the plain text
                if "prompt" in req or "messages" in req:
                    raise ValueError("send a 'prompt' (or 'content') or a chat 'messages' conversation - "
                                     "one of them")
                req = {**req, "prompt": req["content"]}
            if bool("prompt" in req) == bool("messages" in req):
                raise ValueError("send a 'prompt' (a plain text) or a chat 'messages' conversation - not both, not neither")
            if req.get("continue_final_message"):
                raise ValueError("continue_final_message is not supported")
            if "prompt" in req:
                prompt = req["prompt"]
                if not isinstance(prompt, str):
                    raise ValueError("prompt: a text")
                # parse_special (default true): false reads control-token spellings in the text as plain
                # text, so a client that renders its own prompt can tokenize message text that cannot open a turn
                parse_special = req.get("parse_special", True)
                if not isinstance(parse_special, bool):
                    raise ValueError("parse_special: true or false")
                ids = svc.tok.encode(prompt, parse_special=parse_special)
            else:
                # Match the OpenAI route's effective request settings. In particular, shared/config reasoning
                # defaults change the rendered prompt, and a forced tool call with thinking disabled is written
                # into the prompt before generation. Counting either request without these transformations gives
                # clients a prompt length different from the one the engine reads.
                req = svc.with_shared(req, "openai")
                messages, tools, kw = openai_to_messages(req)
                require_messages(messages)
                if req.get("strata_mcp") is True and svc.mcp is not None:
                    raise ValueError("strata_mcp is not counted: the MCP tools a chat request adds are not part of this "
                                     "count; send the request without it")
                if tool_choice_of(req.get("tool_choice"))[0] == "none":
                    tools = None
                force = svc.force_text(forced_call(req.get("tool_choice"), tools))
                messages, validator = prepare_format(req.get("response_format"), messages, with_tools=bool(tools))   # its schema is written into the prompt
                if validator is not None and req.get("strata_mcp"):
                    raise ValueError("structured response_format with MCP is not supported")   # as the chat route says it
                kw["add_generation_prompt"] = bool(req.get("add_generation_prompt", True))
                ids = svc.encode_prompt(messages, tools, kw, store=False)
                if force and kw.get("enable_thinking", True) is False:
                    ids = ids + svc.tok.encode(force, parse_special=True)
                images = images_of(messages)
                if images:
                    ids, _ = svc.expand_image_tokens(images, ids, count_only=True)
            self._json(200, {"count": len(ids), "tokens": ids,
                             "max_model_len": svc.reported_ctx(), "token_strs": None})

        def _detokenize(self, req):
            """POST /detokenize: token ids back to their text - the model does not run.  Standard tokenizer API shape:
            'tokens' in; the text out as 'content' and 'prompt' (vLLM)."""
            ids = req.get("tokens")
            if not isinstance(ids, list) or not all(type(t) is int and t >= 0 for t in ids):
                raise ValueError("tokens: a list of token ids")
            n_vocab = len(getattr(svc.tok, "tokens", ())) or None
            bad = [t for t in ids if n_vocab and t >= n_vocab]
            if bad:
                raise ValueError(f"tokens: {bad[0]} is outside the vocabulary (0..{n_vocab - 1})")
            try:
                text = svc.tok.decode(ids)
            except (IndexError, ValueError) as e:
                raise ValueError(f"tokens: an id this tokenizer does not have ({e})") from None
            self._json(200, {"content": text, "prompt": text})


        def _count_tokens(self, req):
            """Anthropic's token count, which Claude Code asks for its context figures: the prompt this server would
            read for the same request, rendered and tokenized - the model does not run."""
            req = svc.with_shared(req, "anthropic")
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
            stop_strings(req)                                 # the same 400 as the request itself would get
            check_request_sampling(req)                       # ... likewise a sampling field of the wrong type
            self._json(200, {"input_tokens": len(svc.encode_prompt(messages, tools, kw, store=False))})

        def _anthropic(self, req):
            svc.load()
            req = svc.with_shared(req, "anthropic")
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
            self._no_local_images(messages)
            callable_tools, deferred = anthropic_tools(req)     # #4663: the deferred tools are callable, unlisted
            if tool_choice_of(req.get("tool_choice"))[0] == "none":   # Anthropic's {"type": "none"}: no tools offered
                tools = callable_tools = None
            force = svc.force_text(forced_call(req.get("tool_choice"), tools, callable_tools))   # "any" / {"type": "tool", "name": N}
            max_new = token_limit(req.get("max_tokens"), "max_tokens") or 0   # 0/-1: the rest of the context
            svc.reasoning_budget(req)
            if getattr(svc, "nemochonk", False):
                predict = nemochonk_kind.predict_ids(svc.tok, req)
                if predict:
                    req = {**req, "strata_predict": predict}                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            use_router = (_nvme_env_flag("STRATA_UNIFIED_SESSION_LEASE", "0") or _nvme_env_flag("STRATA_SESSION_HASH_V2", "0")
                          or _nvme_env_flag("STRATA_NVME_PERSIST", "0") or _nvme_env_flag("STRATA_BASE_PREFIX_CLONE", "0"))
            eff_tools = _canonicalize_tools(tools) if (tools and _nvme_env_flag("STRATA_CANONICAL_TOOLS", "0")) else tools
            svc.validate_loop_request(req)
            cancel = threading.Event()
            early_guard = getattr(self, "_post_prep_guard", None)
            self._post_prep_guard = None
            anth_guard = svc.begin_admission_prep(cancel, existing_guard=early_guard)
            sres = None
            try:
                if use_router:
                    sres = _resolve_and_acquire_session(
                        svc, self.headers, req, "anthropic",
                        messages=messages, tools=eff_tools, kwargs=kw,
                        lineage_store=getattr(svc, "lineage_store", None),
                        allow_hash_v2=_hash_v2_prehydrate_on(),
                    )
                if eff_tools is not None:
                    setattr(cancel, "_strata_canonical_tools_id", id(eff_tools))
                anth_sid = ""
                if _cache_telemetry_on():
                    setattr(cancel, "_strata_api_kind", "anthropic")
                    anth_sid = (sres.session_id if (sres is not None and sres.session_id) else "") or extract_session_id(self.headers, req, messages)
                    if anth_sid:
                        req["_session_id"] = anth_sid
                        setattr(cancel, "_strata_session_id", anth_sid)
                    if _parse_cache_control_options(req, api="anthropic").get("mode") == "bypass":
                        setattr(cancel, "_strata_cache_bypass", True)
                anth_cache_role = _parse_cache_role(self.headers, req)
                setattr(cancel, "_strata_cache_role", anth_cache_role)
                if anth_cache_role == "ephemeral":
                    setattr(cancel, "_strata_ephemeral", True)
                    req["_session_id"] = ""
                    setattr(cancel, "_strata_session_id", "")
                    if sres is not None:
                        sres.cache_role = "ephemeral"
                if sres is not None and sres.session_id:
                    setattr(cancel, "_strata_session_id", "" if anth_cache_role == "ephemeral" else sres.session_id)
                    setattr(cancel, "_strata_nvme_key", "" if anth_cache_role == "ephemeral" else sres.session_key)
                    setattr(cancel, "_strata_expected_seq", sres.expected_seq)
                    setattr(cancel, "_strata_expected_crc32", sres.expected_crc32)
                    setattr(cancel, "_strata_expected_turn_k", int(getattr(sres, "expected_turn_k", 0) or 0))
                    setattr(cancel, "_strata_expected_turn_crc32", int(getattr(sres, "expected_turn_crc32", 0) or 0))
                    setattr(cancel, "_strata_is_turn1", bool(sres.is_turn1))
                self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
                eng_spec = getattr(svc, "engine", None)
                if (
                    sres is not None
                    and sres.session_key
                    and not getattr(cancel, "_strata_cache_bypass", False)
                    and not getattr(cancel, "_strata_ephemeral", False)
                    and hasattr(eng_spec, "nvme_maybe_speculative_hydrate")
                ):
                    eng_spec.nvme_maybe_speculative_hydrate(
                        cancel, sres.session_id, sres.session_key, getattr(svc, "nvme_reaper", None)
                    )
                try:
                    with svc.admit_preparing(cancel):
                        ids, thinking, max_new = svc.prepare(messages, eff_tools, kw, max_new, force=force, req=req, cancel=cancel, as_array=_zero_copy_ids_enabled())
                except ContextOverflow as e:
                    if hasattr(eng_spec, "nvme_cleanup_speculative_hydrate"):
                        eng_spec.nvme_cleanup_speculative_hydrate(cancel)
                    raise ValueError(e.anthropic_text()) from None       # #4838: Anthropic's own wording first, Strata's sentence after it
                except BaseException:
                    if hasattr(eng_spec, "nvme_cleanup_speculative_hydrate"):
                        eng_spec.nvme_cleanup_speculative_hydrate(cancel)
                    raise
                if use_router and sres is not None and not sres.session_id:
                    sres = _resolve_and_acquire_session(
                        svc, self.headers, req, "anthropic",
                        messages=messages, tools=eff_tools, kwargs=kw,
                        lineage_store=getattr(svc, "lineage_store", None),
                        allow_hash_v2=True,
                        prompt_tokens=ids,
                    )
                    if sres.session_id:
                        setattr(cancel, "_strata_session_id", sres.session_id)
                        setattr(cancel, "_strata_nvme_key", sres.session_key)
                        setattr(cancel, "_strata_expected_seq", sres.expected_seq)
                        setattr(cancel, "_strata_expected_crc32", sres.expected_crc32)
                        setattr(cancel, "_strata_is_turn1", bool(sres.is_turn1))
                eff_anth_snap_sid = (sres.session_id if (sres is not None and sres.session_id) else "") or anth_sid
                _snapshot_pre_cache_state(svc, eff_anth_snap_sid, cancel, session_key=(sres.session_key if sres is not None else ""))
                _ids_mv = None
                if _bin_token_ipc_enabled() and ids:
                    _ids_arr = _pack_ids_i32(ids)
                    if _ids_arr is not None:
                        setattr(cancel, "_strata_prompt_arr", _ids_arr)
                        _ids_mv = memoryview(_ids_arr).cast("B")
                _prep_hint = svc.pop_prepared_hint(len(ids)) if (_fast_prompt_prep_enabled() and hasattr(svc, "pop_prepared_hint")) else None
                if _nvme_env_flag("STRATA_BASE_PREFIX_CLONE", "0") or _nvme_env_flag("STRATA_MERKLE_CACHE", "0"):
                    binfo = _extract_base_prefix(svc, req, messages, eff_tools, kw, ids, "anthropic", prepared_hint=_prep_hint, full_ids_mv=_ids_mv, cache_role=anth_cache_role)
                    if binfo is not None:
                        setattr(cancel, "_strata_base_key", binfo.base_key)
                        setattr(cancel, "_strata_base_len", binfo.root_len)
                        setattr(cancel, "_strata_base_hash64", binfo.root_hash64)
                        setattr(cancel, "_strata_base_crc32", binfo.root_crc32)
                        if binfo.merkle_hashes:
                            setattr(cancel, "_strata_merkle_hashes", binfo.merkle_hashes)
                        if binfo.semantic_roots:
                            setattr(cancel, "_strata_merkle_roots", binfo.semantic_roots)
                        if getattr(binfo, "tail_anchor_len", 0) > 0:
                            setattr(cancel, "_strata_tail_anchor_len", int(binfo.tail_anchor_len))
                _debug_req("anthropic", req, messages, eff_tools, max_new, thinking, len(ids))
                events = anthropic_events(svc, req, ids, thinking, callable_tools, max_new, cancel, force=force,
                                          deferred=deferred)
                events = self._capture(events, "anthropic")
                if not req.get("stream"):
                    try:
                        res = anthropic_collect(events)
                    finally:
                        anth_guard.release()
                    lease = None
                    sr = res.get("stop_reason")
                    has_t = (sr == "tool_use")
                    fr = "tool_calls" if has_t else "stop"
                    eff_anth_sid = (sres.session_id if (sres is not None and sres.session_id) else "") or anth_sid
                    if eff_anth_sid and ((sres is not None and sres.session_id) or _cache_telemetry_on()):
                        try:
                            lease = maybe_acquire_session_lease(svc, eff_anth_sid, cancel, fr, has_t, req=req, api="anthropic")
                        except Exception:
                            logger.warning("_anthropic non-stream maybe_acquire_session_lease failed", exc_info=True)
                    if sres is not None and sres.session_id:
                        asst_txt = []
                        asst_rsn = []
                        asst_calls = []
                        for blk in res.get("content") or []:
                            if blk.get("type") == "text" and blk.get("text"):
                                asst_txt.append(blk["text"])
                            elif blk.get("type") == "thinking" and blk.get("thinking"):
                                asst_rsn.append(blk["thinking"])
                            elif blk.get("type") == "tool_use":
                                asst_calls.append({"function": {"name": blk.get("name"), "arguments": blk.get("input") or {}}})
                        asst_msg = {"role": "assistant", "content": "".join(asst_txt)}
                        if asst_rsn:
                            asst_msg["reasoning_content"] = "".join(asst_rsn)
                        if asst_calls:
                            asst_msg["tool_calls"] = asst_calls
                        try:
                            _record_turn_lineage(
                                svc, self.headers, sres,
                                messages=messages, tools=eff_tools, kwargs=kw,
                                prompt_tokens=ids,
                                generated_tokens=getattr(cancel, "_strata_generated_ids", ()),
                                assistant_message=asst_msg,
                                lineage_store=getattr(svc, "lineage_store", None),
                                reaper=getattr(svc, "nvme_reaper", None),
                                cache_role=getattr(cancel, "_strata_cache_role", "session"),
                            )
                        except Exception:
                            logger.warning("_anthropic non-stream _record_turn_lineage failed", exc_info=True)
                    resp_headers = None
                    if _cache_telemetry_on() and isinstance(res.get("strata_cache"), dict):
                        _refresh_strata_cache_from_lease(res["strata_cache"], lease)
                        resp_headers = _build_cache_headers(res["strata_cache"], _timings_for_headers(getattr(cancel, "_strata_last_timings", None), cancel))
                    return self._json(200, res, headers=resp_headers)
                telemetry_on = _cache_telemetry_on()
                sse_started = False
                pending_items: list[tuple[str, dict]] = []
                stream_wait_start = time.monotonic()
                if not telemetry_on:
                    self._sse()
                    sse_started = True
                anth_stop = None
                anth_txt: list[str] = []
                anth_rsn: list[str] = []
                anth_blocks: dict[int, dict] = {}

                def _emit_anth_item(name: str, e: dict) -> None:
                    nonlocal anth_stop
                    if name == "content_block_start":
                        anth_blocks[e.get("index", 0)] = dict(e.get("content_block") or {}, _arg_parts=[])
                    elif name == "content_block_delta":
                        delta = e.get("delta") or {}
                        dtype = delta.get("type")
                        if dtype == "text_delta" and delta.get("text"):
                            anth_txt.append(delta["text"])
                        elif dtype == "thinking_delta" and delta.get("thinking"):
                            anth_rsn.append(delta["thinking"])
                        elif dtype == "input_json_delta" and delta.get("partial_json"):
                            blk = anth_blocks.get(e.get("index", 0))
                            if blk is not None:
                                blk["_arg_parts"].append(delta["partial_json"])
                    elif name == "message_delta":
                        anth_stop = (e.get("delta") or {}).get("stop_reason")
                    self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                     _json_dumps_bytes(e) + b"\n\n")

                def _ensure_anth_sse(ev_hint: dict | None = None) -> None:
                    nonlocal sse_started
                    if sse_started:
                        return
                    sse_started = True
                    hdrs = None
                    if telemetry_on:
                        if isinstance(ev_hint, dict) and isinstance(ev_hint.get("strata_cache"), dict):
                            hdrs = _build_cache_headers(ev_hint["strata_cache"], _timings_for_headers(getattr(cancel, "_strata_last_timings", None), cancel))
                        elif getattr(cancel, "_strata_prefill_done", False):
                            st_reused = int(getattr(cancel, "_strata_stream_reused", 0) or 0)
                            st_timings = getattr(cancel, "_strata_stream_timings", None)
                            post_ci = _build_cache_telemetry(svc, req, cancel, len(ids), st_reused, timings=st_timings, api="anthropic", pre_stream=False)
                            hdrs = _build_cache_headers(post_ci["strata_cache"], _timings_for_headers(st_timings, cancel))
                        else:
                            pre_ci = _build_cache_telemetry(svc, req, cancel, len(ids), 0, api="anthropic", pre_stream=True)
                            hdrs = _build_cache_headers(pre_ci["strata_cache"])
                    self._sse(headers=hdrs)
                    if pending_items:
                        for pname, pe in pending_items:
                            _emit_anth_item(pname, pe)
                        pending_items.clear()

                ka_s = _sse_keepalive_s()
                ka_pump = None
                if ka_s > 0.0:
                    def _anth_ka_disc():
                        self._note(outcome="disconnected")
                        svc.note_client_disconnect(cancel, "the client closed its connection (seen by the 0.5 s watcher)")
                    ka_pump = _SseKeepalivePump(
                        ka_s, _ensure_anth_sse, self.wfile, cancel, _anth_ka_disc, connection=self.connection
                    ).start()
                try:
                    try:
                        for item in events:
                            if ka_pump is not None:
                                ka_pump.lock.acquire()
                            try:
                                if item is None:
                                    if not sse_started:
                                        wait_thresh = min(15.0, ka_s) if ka_s > 0.0 else 15.0
                                        if time.monotonic() - stream_wait_start < wait_thresh:
                                            continue
                                        _ensure_anth_sse()
                                    self.wfile.write(b": keepalive\n\n" if ka_s > 0.0 else b": keep-alive\n\n")
                                else:
                                    name, e = item
                                    if not sse_started:
                                        if not getattr(cancel, "_strata_prefill_done", False) and name not in ("message_delta", "message_stop"):
                                            pending_items.append((name, e))
                                            continue
                                        _ensure_anth_sse(e)
                                    _emit_anth_item(name, e)
                                if item is None or not getattr(cancel, "_strata_burst_pending", False):
                                    self.wfile.flush()
                                    if ka_pump is not None:
                                        ka_pump.mark_tx()
                            finally:
                                if ka_pump is not None:
                                    ka_pump.lock.release()
                    finally:
                        if ka_pump is not None:
                            ka_pump.stop()
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_anth_sse()
                            self.wfile.flush()
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel, "the client closed its connection (seen by the 0.5 s watcher)")
                except OSError as _we:
                    self._note(outcome="disconnected")
                    svc.note_client_disconnect(cancel, f"writing to the client failed ({type(_we).__name__})")
                    events.close()
                except EngineDied as e:                          # mid-stream: Anthropic's error event
                    err = {"type": "error", "error": {"type": "api_error", "message": died_note(e)}}
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_anth_sse()
                            self._note(error=err["error"])
                            self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except QueueWaitExpired as e:
                    err = {"type": "error", "error": {"type": "rate_limit_error", "code": "queue_wait_timeout",
                                                       "message": str(e)}}
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_anth_sse()
                            self._note(error=err["error"])
                            self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except ValueError as e:                          # the engine's ERR after the stream started
                    err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_anth_sse()
                            self._note(error=err["error"])
                            self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except (GpuBusy, EngineStarting, EngineStuck, ModelBusy) as e:   # _post would write HTTP into the stream's body
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_anth_sse()
                            self._anthropic_failed(str(e), "overloaded_error" if isinstance(e, GpuBusy) else "api_error")
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                except ClientGone:
                    raise
                except Exception:                                # no silent end: the client would take it for a whole answer
                    msg = self._stream_crashed()
                    with _sse_post_loop_guard(ka_pump) as can_write:
                        if can_write:
                            _ensure_anth_sse()
                            self._anthropic_failed(msg, "api_error")
                        else:
                            self._note(outcome="disconnected")
                            svc.note_client_disconnect(cancel)
                finally:
                    anth_guard.release()
                    eff_anth_sid = (sres.session_id if (sres is not None and sres.session_id) else "") or anth_sid
                    if eff_anth_sid and anth_stop is not None and ((sres is not None and sres.session_id) or _cache_telemetry_on()):
                        has_t = (anth_stop == "tool_use")
                        fr = "tool_calls" if has_t else "stop"
                        try:
                            maybe_acquire_session_lease(svc, eff_anth_sid, cancel, fr, has_t, req=req, api="anthropic")
                        except Exception:
                            logger.warning("_anthropic stream maybe_acquire_session_lease failed", exc_info=True)
                    if sres is not None and sres.session_id and anth_stop is not None:
                        asst_calls = []
                        for idx in sorted(anth_blocks):
                            blk = anth_blocks[idx]
                            if blk.get("type") == "tool_use":
                                raw_args = "".join(blk.get("_arg_parts") or [])
                                try:
                                    args_obj = json.loads(raw_args) if raw_args else {}
                                except Exception:
                                    args_obj = {}
                                asst_calls.append({"function": {"name": blk.get("name"), "arguments": args_obj}})
                        asst_msg = {"role": "assistant", "content": "".join(anth_txt)}
                        if anth_rsn:
                            asst_msg["reasoning_content"] = "".join(anth_rsn)
                        if asst_calls:
                            asst_msg["tool_calls"] = asst_calls
                        try:
                            _record_turn_lineage(
                                svc, self.headers, sres,
                                messages=messages, tools=eff_tools, kwargs=kw,
                                prompt_tokens=ids,
                                generated_tokens=getattr(cancel, "_strata_generated_ids", ()),
                                assistant_message=asst_msg,
                                lineage_store=getattr(svc, "lineage_store", None),
                                reaper=getattr(svc, "nvme_reaper", None),
                                cache_role=getattr(cancel, "_strata_cache_role", "session"),
                            )
                        except Exception:
                            logger.warning("_anthropic stream _record_turn_lineage failed", exc_info=True)
            finally:
                anth_guard.release()

        def _anthropic_failed(self, message, kind):
            err = {"type": "error", "error": {"type": kind, "message": message}}
            self._note(error=err["error"])
            try:
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except OSError:
                self._note(outcome="disconnected")

    return Handler


GLOBALS_EXPORT = {
    "deepseek_slot_env": deepseek_slot_env,
    "child_env": child_env,
    "vision_env": vision_env,
    "run_with_mcp": run_with_mcp,
    "openai_chunks": openai_chunks,
    "anthropic_events": anthropic_events,
    "body_limit": body_limit,
    "make_handler": make_handler,
}
