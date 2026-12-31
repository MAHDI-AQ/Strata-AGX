# -*- coding: utf-8 -*-
"""Wave Fork-Warming endpoint (`POST /v1/cache/warm` & `GET /v1/cache/warm/status`) sidecar.

Installs cleanly via `serve.agx.install_agx_extensions(globals())` by wrapping
`make_handler` with zero upstream diff hunks in `terminal/serve/server.py`.

Single-flight deduplication guarantees that when N concurrent workers send
`POST /v1/cache/warm` for the same shared `[system + tools + repo]` prefix,
exactly ONE leader executes the engine prefill while all N-1 concurrent callers
coalesce onto the leader's result and return `200 OK` with `deduped=true`.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
import threading
import time
from typing import Any, Callable, Mapping

logger = logging.getLogger("strata.agx.cache_warm")

DEFAULT_WARM_TTL_S = 600.0
DEFAULT_WARM_MAX_ENTRIES = 256
DEFAULT_WARM_WAIT_TIMEOUT_S = 60.0


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        v = float(raw)
        return v if math.isfinite(v) else default
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _cache_warm_enabled() -> bool:
    return os.environ.get("STRATA_CACHE_WARM_ENABLED", "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class WarmPrefixRecord:
    """Completed warm-prefix cache entry."""

    prefix_key: str
    prompt_tokens: int
    warmed_at: float
    elapsed_ms: float
    engine_epoch: int


class _WarmWaiter:
    """Unique per-caller waiter ticket so cancelled or timed-out waiters are never promoted."""

    __slots__ = ("tid", "cancel", "aborted", "promoted_flight", "current_flight")

    def __init__(
        self,
        tid: int,
        cancel: threading.Event | None,
        current_flight: "_WarmFlightState",
    ) -> None:
        self.tid = tid
        self.cancel = cancel
        self.aborted = False
        self.promoted_flight: _WarmFlightState | None = None
        self.current_flight = current_flight


class _WarmFlightState:
    """In-flight single-flight state with leader-abort promotion support."""

    __slots__ = ("event", "result", "error", "waiters", "promoted_waiter", "next_flight")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: dict[str, Any] | None = None
        self.error: Exception | None = None
        self.waiters: collections.deque[_WarmWaiter] = collections.deque()
        self.promoted_waiter: _WarmWaiter | None = None
        self.next_flight: _WarmFlightState | None = None


class WaveWarmCoordinator:
    """Per-service single-flight `/v1/cache/warm` coordinator and warm-prefix TTL registry."""

    def __init__(
        self,
        *,
        ttl_s: float | None = None,
        max_entries: int | None = None,
        wait_timeout_s: float | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._ttl_s = float(ttl_s if ttl_s is not None else _env_float("STRATA_CACHE_WARM_TTL_S", DEFAULT_WARM_TTL_S))
        self._max_entries = max(
            8, int(max_entries if max_entries is not None else _env_int("STRATA_CACHE_WARM_MAX_ENTRIES", DEFAULT_WARM_MAX_ENTRIES))
        )
        self._wait_timeout_s = max(
            1.0,
            float(
                wait_timeout_s
                if wait_timeout_s is not None
                else _env_float("STRATA_CACHE_WARM_WAIT_TIMEOUT_S", DEFAULT_WARM_WAIT_TIMEOUT_S)
            ),
        )
        self._warmed: collections.OrderedDict[str, WarmPrefixRecord] = collections.OrderedDict()
        self._inflight: dict[str, _WarmFlightState] = {}
        self.leader_runs: int = 0
        self.follower_coalesced: int = 0
        self.cache_hits: int = 0
        self.aborted_promotions: int = 0

    def _evict_locked(self, now: float, engine_epoch: int) -> None:
        if self._ttl_s > 0:
            cutoff = now - self._ttl_s
            stale = [
                k
                for k, rec in self._warmed.items()
                if rec.warmed_at < cutoff or rec.engine_epoch != engine_epoch
            ]
            for k in stale:
                self._warmed.pop(k, None)
        while len(self._warmed) > self._max_entries:
            self._warmed.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._warmed.clear()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": _cache_warm_enabled(),
                "warmed_prefixes": len(self._warmed),
                "inflight_prefixes": len(self._inflight),
                "leader_runs": self.leader_runs,
                "follower_coalesced": self.follower_coalesced,
                "cache_hits": self.cache_hits,
                "aborted_promotions": self.aborted_promotions,
                "ttl_s": self._ttl_s,
            }

    def _remove_waiter_locked(self, flight: _WarmFlightState, waiter: _WarmWaiter) -> None:
        cur: _WarmFlightState | None = flight
        seen: set[int] = set()
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            try:
                cur.waiters.remove(waiter)
            except ValueError:
                pass
            cur = cur.next_flight

    def _fail_or_handoff_flight_locked(
        self,
        prefix_key: str,
        flight: _WarmFlightState,
        exc: BaseException,
    ) -> None:
        if flight.event.is_set():
            return
        promoted: _WarmWaiter | None = None
        live_waiters: collections.deque[_WarmWaiter] = collections.deque()
        while flight.waiters:
            cand = flight.waiters.popleft()
            if cand.aborted or (cand.cancel is not None and cand.cancel.is_set()):
                cand.aborted = True
                continue
            if promoted is None:
                promoted = cand
            else:
                live_waiters.append(cand)
        if promoted is not None:
            nxt = _WarmFlightState()
            for lw in live_waiters:
                lw.current_flight = nxt
                nxt.waiters.append(lw)
            promoted.promoted_flight = nxt
            self._inflight[prefix_key] = nxt
            flight.promoted_waiter = promoted
            flight.error = None
            flight.next_flight = nxt
            flight.event.set()
        else:
            if self._inflight.get(prefix_key) is flight:
                self._inflight.pop(prefix_key, None)
            flight.error = (
                exc
                if isinstance(exc, Exception)
                else RuntimeError(f"warm leader aborted: {type(exc).__name__}")
            )
            flight.event.set()

    def warm_prefix(
        self,
        prefix_key: str,
        execute_fn: Callable[[], dict[str, Any]],
        *,
        engine_epoch: int = 0,
        ttl_s: float | None = None,
        force: bool = False,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Run or coalesce a single-flight prefix warm execution."""
        eff_ttl = self._ttl_s if ttl_s is None else max(0.0, float(ttl_s))
        t0 = self._clock()
        tid = threading.get_ident()

        pending_flight: _WarmFlightState | None = None
        pending_is_leader = False
        waiter_ticket: _WarmWaiter | None = None
        while True:
            is_leader = pending_is_leader
            flight: _WarmFlightState
            if pending_flight is not None:
                flight = pending_flight
                pending_flight = None
                pending_is_leader = False
            else:
                with self._lock:
                    now = self._clock()
                    self._evict_locked(now, engine_epoch)
                    if not force and eff_ttl > 0:
                        rec = self._warmed.get(prefix_key)
                        if rec is not None and rec.engine_epoch == engine_epoch and (now - rec.warmed_at) < eff_ttl:
                            self._warmed.move_to_end(prefix_key)
                            self.cache_hits += 1
                            return {
                                "object": "cache.warm",
                                "status": "already_warm",
                                "prefix_key": prefix_key,
                                "prompt_tokens": rec.prompt_tokens,
                                "deduped": True,
                                "cache_hit": True,
                                "role": "cache_hit",
                                "elapsed_ms": round(max(0.0, (self._clock() - t0) * 1000.0), 2),
                            }
                    existing = self._inflight.get(prefix_key)
                    if existing is not None:
                        flight = existing
                        waiter_ticket = _WarmWaiter(tid, cancel, flight)
                        flight.waiters.append(waiter_ticket)
                    else:
                        flight = _WarmFlightState()
                        self._inflight[prefix_key] = flight
                        is_leader = True

            if not is_leader:
                assert waiter_ticket is not None
                # Wait for leader completion (or promotion/coalesce handoff if leader aborts).
                deadline = self._clock() + self._wait_timeout_s
                try:
                    while not flight.event.is_set():
                        if cancel is not None and cancel.is_set():
                            raise RuntimeError("warm request cancelled while waiting for leader")
                        rem = deadline - self._clock()
                        if rem <= 0.0:
                            raise TimeoutError("timed out waiting for in-flight /v1/cache/warm leader")
                        flight.event.wait(timeout=min(0.05, rem))
                except BaseException as wait_exc:
                    with self._lock:
                        waiter_ticket.aborted = True
                        self._remove_waiter_locked(flight, waiter_ticket)
                        promoted_target = waiter_ticket.promoted_flight
                        if promoted_target is not None:
                            waiter_ticket.promoted_flight = None
                            self._fail_or_handoff_flight_locked(
                                prefix_key,
                                promoted_target,
                                wait_exc if isinstance(wait_exc, Exception) else RuntimeError("promoted warm leader cancelled before starting"),
                            )
                    raise

                with self._lock:
                    promoted_target = waiter_ticket.promoted_flight
                    if promoted_target is not None:
                        if cancel is not None and cancel.is_set():
                            waiter_ticket.aborted = True
                            waiter_ticket.promoted_flight = None
                            self._fail_or_handoff_flight_locked(
                                prefix_key,
                                promoted_target,
                                RuntimeError("promoted warm leader cancelled before starting"),
                            )
                            raise RuntimeError("warm request cancelled while waiting for leader")
                        waiter_ticket.promoted_flight = None
                        self.aborted_promotions += 1
                        pending_flight = promoted_target
                        pending_is_leader = True
                        continue
                    nxt = flight.next_flight
                    err = flight.error
                    res = flight.result
                    if nxt is not None and err is None and not waiter_ticket.aborted:
                        # Sibling waiter F2..FN follows promoted flight chain directly.
                        if not nxt.event.is_set() and waiter_ticket not in nxt.waiters:
                            waiter_ticket.current_flight = nxt
                            nxt.waiters.append(waiter_ticket)
                        else:
                            waiter_ticket.current_flight = nxt
                        pending_flight = nxt
                        pending_is_leader = False
                        continue
                    if err is not None:
                        raise err
                    self.follower_coalesced += 1
                base = dict(res or {})
                base["deduped"] = True
                base["cache_hit"] = False
                base["role"] = "follower"
                base["elapsed_ms"] = round(max(0.0, (self._clock() - t0) * 1000.0), 2)
                return base

            # Leader execution path.
            try:
                exec_out = execute_fn()
                elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
                ptoks = int(exec_out.get("prompt_tokens", 0) or 0) if isinstance(exec_out, Mapping) else 0
                rec = WarmPrefixRecord(
                    prefix_key=prefix_key,
                    prompt_tokens=ptoks,
                    warmed_at=self._clock(),
                    elapsed_ms=elapsed_ms,
                    engine_epoch=engine_epoch,
                )
                result = {
                    "object": "cache.warm",
                    "status": "warmed",
                    "prefix_key": prefix_key,
                    "prompt_tokens": ptoks,
                    "deduped": False,
                    "cache_hit": False,
                    "role": "leader",
                    "elapsed_ms": round(elapsed_ms, 2),
                }
                if isinstance(exec_out, Mapping):
                    for extra_k in ("model", "finish_reason", "reused_tokens"):
                        if extra_k in exec_out and extra_k not in result:
                            result[extra_k] = exec_out[extra_k]
                with self._lock:
                    self._warmed[prefix_key] = rec
                    self._warmed.move_to_end(prefix_key)
                    self._evict_locked(rec.warmed_at, engine_epoch)
                    self.leader_runs += 1
                    if self._inflight.get(prefix_key) is flight:
                        self._inflight.pop(prefix_key, None)
                    flight.result = result
                    flight.event.set()
                return result
            except BaseException as exc:
                with self._lock:
                    self._fail_or_handoff_flight_locked(prefix_key, flight, exc)
                raise


def _compute_warm_prefix_key(svc: Any, req: Mapping[str, Any], headers: Any = None) -> str:
    model_name = str(getattr(svc, "model", "") or req.get("model") or "")
    explicit = req.get("prefix_sha256")
    if isinstance(explicit, str) and explicit.strip():
        base = f"exp:{explicit.strip()}"
    else:
        pck = req.get("prompt_cache_key")
        if isinstance(pck, str) and pck.strip():
            base = f"pck:{pck.strip()}"
        else:
            from serve.agx.chbl_router import canonical_prefix_sha256, extract_sticky_routing_key
            pfx = canonical_prefix_sha256(req)
            if pfx:
                base = f"pfx:{pfx}"
            else:
                base = extract_sticky_routing_key(headers, req).sticky_key
    return hashlib.sha256(f"strata-warm-v1\x00{model_name}\x00{base}".encode("utf-8", errors="ignore")).hexdigest()


def _normalize_warm_messages(req: Mapping[str, Any], openai_to_messages_fn: Callable | None = None) -> tuple[list[dict], list[dict] | None, dict]:
    if isinstance(req.get("messages"), list) and req["messages"]:
        if openai_to_messages_fn is not None:
            return openai_to_messages_fn(dict(req))
        return list(req["messages"]), req.get("tools"), {}
    msgs: list[dict[str, Any]] = []
    if req.get("system"):
        msgs.append({"role": "system", "content": req["system"]})
    if req.get("instructions"):
        msgs.append({"role": "developer", "content": req["instructions"]})
    if req.get("prompt"):
        msgs.append({"role": "user", "content": str(req["prompt"])})
    elif req.get("input"):
        inp = req["input"]
        if isinstance(inp, str):
            msgs.append({"role": "user", "content": inp})
        elif isinstance(inp, list):
            for item in inp:
                if isinstance(item, dict) and "role" in item:
                    msgs.append(item)
                else:
                    msgs.append({"role": "user", "content": str(item)})
    if not msgs:
        raise ValueError("/v1/cache/warm requires at least one of 'messages', 'system', 'instructions', 'prompt', or 'input'")
    tools = req.get("tools") if isinstance(req.get("tools"), list) else None
    return msgs, tools, {}


def get_warm_coordinator(svc: Any) -> WaveWarmCoordinator:
    coord = getattr(svc, "cache_warm_coordinator", None)
    if coord is None:
        coord = WaveWarmCoordinator()
        try:
            svc.cache_warm_coordinator = coord
        except Exception:
            pass
    return coord


def execute_service_warm(
    svc: Any,
    req: Mapping[str, Any],
    *,
    headers: Any = None,
    cancel: threading.Event | None = None,
    openai_to_messages_fn: Callable | None = None,
) -> dict[str, Any]:
    """Execute a single-flight `/v1/cache/warm` request against a Strata `Service`."""
    if not isinstance(req, Mapping):
        raise ValueError("send a JSON object")
    ttl_raw = req.get("ttl_s")
    ttl_s: float | None = None
    if isinstance(ttl_raw, (int, float)) and not isinstance(ttl_raw, bool):
        cand_ttl = float(ttl_raw)
        if not math.isfinite(cand_ttl) or cand_ttl < 0.0:
            raise ValueError("ttl_s must be a finite non-negative number")
        ttl_s = cand_ttl
    force = bool(req.get("force", False))

    messages, tools, kw = _normalize_warm_messages(req, openai_to_messages_fn=openai_to_messages_fn)
    prefix_key = _compute_warm_prefix_key(svc, req, headers=headers)
    coord = get_warm_coordinator(svc)
    engine = getattr(svc, "engine", None)
    eng_gen = getattr(engine, "gen", None) if engine is not None else None
    eng_epoch = getattr(engine, "load_epoch", None) if engine is not None else None
    if eng_gen is not None:
        engine_epoch = int(eng_gen)
    elif eng_epoch is not None:
        engine_epoch = int(eng_epoch)
    else:
        engine_epoch = int(getattr(svc, "started_at", 0) or 0)

    def _run_prefill_once() -> dict[str, Any]:
        # Allow a dedicated hook on Service (or unit-test double) if provided.
        custom_warm = getattr(svc, "warm_prefix", None)
        if callable(custom_warm):
            out = custom_warm(messages=messages, tools=tools, kwargs=kw, req=dict(req), cancel=cancel)
            return dict(out) if isinstance(out, Mapping) else {"prompt_tokens": int(out or 0)}

        if hasattr(svc, "load") and callable(svc.load):
            svc.load()

        ev = cancel if cancel is not None else threading.Event()
        warm_req = {**dict(req), "max_tokens": 1, "temperature": 0.0, "stream": False}
        ids, thinking, _max_new = svc.prepare(messages, tools, kw, 1, force=None, req=warm_req, cancel=ev)
        prompt_tokens = len(ids) if ids is not None else 0
        finish_reason = "warmed"
        reused = 0
        if hasattr(svc, "_run") and callable(svc._run):
            for kind, payload in svc._run(ids, thinking, tools, 1, {"temperature": 0.0}, ev):
                if kind == "done" and isinstance(payload, Mapping):
                    finish_reason = str(payload.get("finish") or "warmed")
                    reused = int(payload.get("reused", 0) or 0)
        return {
            "model": str(getattr(svc, "model", "") or req.get("model") or ""),
            "prompt_tokens": prompt_tokens,
            "finish_reason": finish_reason,
            "reused_tokens": reused,
        }

    return coord.warm_prefix(
        prefix_key,
        _run_prefill_once,
        engine_epoch=engine_epoch,
        ttl_s=ttl_s,
        force=force,
        cancel=cancel,
    )


_SERVER_NS: dict[str, Any] = {}


def _refresh_env_settings(cfg: dict[str, Any] | None = None) -> None:
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k in (
            "STRATA_CACHE_WARM_ENABLED",
            "STRATA_CACHE_WARM_TTL_S",
            "STRATA_CACHE_WARM_MAX_ENTRIES",
            "STRATA_CACHE_WARM_WAIT_TIMEOUT_S",
        ):
            if k in cfg["env"] and cfg["env"][k] is not None:
                os.environ.setdefault(k, str(cfg["env"][k]))
    _SERVER_NS["CACHE_WARM_ENABLED"] = _cache_warm_enabled()


def install(server_ns: dict[str, Any]) -> None:
    """Wrap `make_handler` and `Service.__init__` to serve `/v1/cache/warm` with zero hunks in `server.py`."""
    global _SERVER_NS
    _SERVER_NS = server_ns
    _refresh_env_settings()

    Service = server_ns["Service"]
    orig_service_init = Service.__init__

    def _agx_warm_service_init(self, *args, **kwargs):
        orig_service_init(self, *args, **kwargs)
        self.cache_warm_coordinator = WaveWarmCoordinator()

    Service.__init__ = _agx_warm_service_init

    orig_make_handler = server_ns["make_handler"]
    openai_to_messages_fn = server_ns.get("openai_to_messages")
    v1_aliases = server_ns.get("V1_V1_ALIASES") or {}

    def _agx_make_handler(svc):
        BaseHandler = orig_make_handler(svc)

        class AgxWarmHandler(BaseHandler):
            def do_GET(self):
                path = self.path.split("?")[0].rstrip("/")
                path = v1_aliases.get(path, path)
                if path == "/v1/cache/warm/status":
                    if not _cache_warm_enabled():
                        return super().do_GET()
                    if self._authorized():
                        self._json(200, get_warm_coordinator(svc).status())
                    return
                return super().do_GET()

            def _post(self):
                path = self.path.split("?")[0].rstrip("/")
                path = v1_aliases.get(path, path)
                if path == "/v1/cache/warm":
                    if not self._authorized():
                        return
                    if self._foreign_page():
                        return
                    if not _cache_warm_enabled():
                        self._json(
                            404,
                            {"error": {"type": "not_found_error", "message": "/v1/cache/warm is disabled"}},
                        )
                        return
                    reserved = False
                    try:
                        raw_body = self._body()
                        req = json.loads(raw_body or b"{}")
                        if not isinstance(req, dict):
                            raise ValueError("send a JSON object")
                        check_model = getattr(svc, "check_model", None)
                        if callable(check_model) and req.get("model") is not None:
                            model_err = check_model(req)
                            if model_err is not None:
                                self._json(404, {"error": model_err})
                                return
                        acq_inf = getattr(svc, "acquire_inference", None)
                        if callable(acq_inf):
                            res_state = acq_inf()
                            if res_state is None:
                                self._json(503, {"error": {"type": "server_error", "message": "server is draining"}})
                                return
                            if res_state is False:
                                self._json(429, {"error": {"type": "rate_limit_error", "message": "server is busy"}})
                                return
                            reserved = True
                        cancel = threading.Event()
                        watch = getattr(self, "_watch_client", None)
                        if callable(watch) and hasattr(svc, "status_lock") and hasattr(svc, "active_cancels"):
                            watch(cancel)
                        result = execute_service_warm(
                            svc,
                            req,
                            headers=self.headers,
                            cancel=cancel,
                            openai_to_messages_fn=openai_to_messages_fn,
                        )
                        self._json(200, result)
                    except ValueError as exc:
                        self._json(400, {"error": {"type": "invalid_request_error", "message": str(exc)}})
                    except TimeoutError as exc:
                        self._json(504, {"error": {"type": "server_error", "message": str(exc)}})
                    except Exception as exc:
                        self._json(
                            503,
                            {"error": {"type": "server_error", "message": f"{type(exc).__name__}: {exc}"}},
                        )
                    finally:
                        if reserved:
                            rel_inf = getattr(svc, "release_inference", None)
                            if callable(rel_inf):
                                rel_inf()
                        drop_emb = getattr(svc, "drop_embeddings", None)
                        if callable(drop_emb):
                            drop_emb()
                        wd = getattr(self, "watch_done", None)
                        if wd is not None:
                            wd.set()
                        ce = getattr(self, "cancel_event", None)
                        if ce is not None and hasattr(svc, "status_lock") and hasattr(svc, "active_cancels"):
                            with svc.status_lock:
                                svc.active_cancels.discard(ce)
                    return
                return super()._post()

        AgxWarmHandler.__name__ = BaseHandler.__name__
        return AgxWarmHandler

    server_ns["make_handler"] = _agx_make_handler
    server_ns["WaveWarmCoordinator"] = WaveWarmCoordinator
    server_ns["execute_service_warm"] = execute_service_warm


__all__ = [
    "DEFAULT_WARM_MAX_ENTRIES",
    "DEFAULT_WARM_TTL_S",
    "DEFAULT_WARM_WAIT_TIMEOUT_S",
    "WarmPrefixRecord",
    "WaveWarmCoordinator",
    "execute_service_warm",
    "get_warm_coordinator",
    "install",
]
