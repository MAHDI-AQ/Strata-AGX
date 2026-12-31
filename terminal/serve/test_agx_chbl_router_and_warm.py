# -*- coding: utf-8 -*-
"""Comprehensive unit, concurrency, HTTP, and ASGI simulation suite for heterogeneous routing:

- Heterogeneous CHBL 24:12 KV-Sticky Prefix Router (`serve.agx.chbl_router` / `serve.session_router`)
- Sticky key precedence (`X-Strata-Session-Id` / `x-session-id` > `prompt_cache_key` > canonical `[system+tools]` SHA-256)
- >= 96% multi-turn stickiness under 36-agent concurrent load with short warm-slot wait queue
- Asymmetric >64K cold-prefill routing to the fast-prefill primary tier
- `/v1/cache/warm` single-flight wave fork-warming (node HTTP endpoint + fleet fan-out)
- Zero-502 `36 <-> 24` CAS Re-pin failover, immediate waiter wakeup, hysteresis recovery & re-expansion
- Drop-in ASGI 3.0 middleware & multi-target mixed-route adapter (`serve.agx.gpustack_chbl_asgi`)
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
import unittest
import urllib.request

try:
    import pytest
except ImportError:  # the minimal serving runtime check runs unittest with the runtime requirements only
    raise unittest.SkipTest("needs pytest (fixtures and parametrize)")

from serve import server
from serve import session_router
from serve.agx import cache_warm
from serve.agx.chbl_router import (
    CHBLRouter,
    NodeHealthState,
    RetryableUpstreamError,
    RouterBackend,
    build_heterogeneous_router,
    canonical_prefix_sha256,
    estimate_prompt_tokens,
    extract_sticky_routing_key,
)
from serve.agx.gpustack_chbl_asgi import CHBLASGIMiddleware, GPUStackRouteAdapter


def _make_24_12_router(
    *,
    bounded_load_factor: float = 1.25,
    warm_wait_s: float = 0.25,
    cold_prefill_token_threshold: int = 65536,
    open_cooldown_s: float = 0.05,
    recovery_successes: int = 2,
    clock=None,
) -> CHBLRouter:
    return CHBLRouter(
        [
            RouterBackend(
                node_id="ada-24",
                url="http://127.0.0.1:8096",
                slots=24,
                prefill_speed_factor=4.0,
            ),
            RouterBackend(
                node_id="ampere-12",
                url="http://127.0.0.1:8098",
                slots=12,
                prefill_speed_factor=1.0,
            ),
        ],
        bounded_load_factor=bounded_load_factor,
        warm_wait_s=warm_wait_s,
        cold_prefill_token_threshold=cold_prefill_token_threshold,
        open_cooldown_s=open_cooldown_s,
        recovery_successes=recovery_successes,
        clock=clock,
    )


def _sample_tools(reversed_order: bool = False) -> list[dict]:
    t1 = {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a repository file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}},
        },
    }
    t2 = {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Execute test target",
            "parameters": {"properties": {"target": {"type": "string"}}, "type": "object"},
        },
    }
    return [t2, t1] if reversed_order else [t1, t2]


# ---------------------------------------------------------------------------
# 1. Sticky Key Precedence & Canonical Prefix Hashing
# ---------------------------------------------------------------------------


def test_sticky_key_precedence_and_canonical_prefix_hash():
    body_turn1 = {
        "model": "swift-model",
        "prompt_cache_key": "pck-agent-7",
        "messages": [
            {"role": "system", "content": "You are a systems engineer.", "cache_control": {"type": "ephemeral"}},
            {"role": "user", "content": "Inspect module A"},
        ],
        "tools": _sample_tools(reversed_order=False),
    }

    # Precedence 1: Explicit session header overrides prompt_cache_key and prefix hash.
    r_hdr = extract_sticky_routing_key({"X-Strata-Session-Id": "sess-alpha"}, body_turn1)
    assert r_hdr.source == "header"
    assert r_hdr.sticky_key == "hdr:sess-alpha"
    assert len(r_hdr.prefix_sha256) == 64

    # Lowercase x-session-id also wins over prompt_cache_key.
    r_hdr2 = extract_sticky_routing_key({"x-session-id": "sess-beta"}, body_turn1)
    assert r_hdr2.source == "header"
    assert r_hdr2.sticky_key == "hdr:sess-beta"

    # Precedence 2: prompt_cache_key beats prefix hash when no explicit session header.
    r_pck = extract_sticky_routing_key({}, body_turn1)
    assert r_pck.source == "prompt_cache_key"
    assert r_pck.sticky_key == "pck:pck-agent-7"
    assert r_pck.prefix_sha256 == r_hdr.prefix_sha256

    # Precedence 3: Canonical [system + tools] prefix SHA-256 when neither header nor prompt_cache_key.
    body_no_pck_t1 = {
        "model": "swift-model",
        "messages": [
            {"role": "system", "content": "You are a systems engineer.", "cache_control": {"type": "ephemeral"}},
            {"role": "user", "content": "Turn 1"},
        ],
        "tools": _sample_tools(reversed_order=False),
    }
    body_no_pck_t4 = {
        "model": "swift-model",
        "messages": [
            {"role": "system", "content": "You are a systems engineer."},
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "content": "Answer 1"},
            {"role": "user", "content": "Turn 4 with completely different user payload"},
        ],
        "tools": _sample_tools(reversed_order=True),
    }
    r_pfx1 = extract_sticky_routing_key({}, body_no_pck_t1)
    r_pfx4 = extract_sticky_routing_key({}, body_no_pck_t4)
    assert r_pfx1.source == "prefix_sha256"
    assert r_pfx4.source == "prefix_sha256"
    assert r_pfx1.sticky_key == r_pfx4.sticky_key
    assert r_pfx1.prefix_sha256 == canonical_prefix_sha256(body_no_pck_t4)

    # Re-exports from serve.session_router match serve.agx.chbl_router identically.
    assert session_router.CHBLRouter is CHBLRouter
    assert session_router.extract_sticky_routing_key is extract_sticky_routing_key


# ---------------------------------------------------------------------------
# 2. CHBL 24:12 Distribution, Bounded Load c=1.25 & >=96% Multi-Turn Stickiness
# ---------------------------------------------------------------------------


def test_chbl_24_12_bounded_load_overflow_balances_36_concurrent_cold_agents():
    router = _make_24_12_router(bounded_load_factor=1.25, warm_wait_s=0.1)
    leases = []
    try:
        for i in range(36):
            lease = router.acquire(
                headers={"x-session-id": f"cold-wave-agent-{i:02d}"},
                body={"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": f"task {i}"}]},
            )
            leases.append(lease)

        ada_cnt = sum(1 for l in leases if l.backend.node_id == "ada-24")
        amp_cnt = sum(1 for l in leases if l.backend.node_id == "ampere-12")
        assert ada_cnt == 24
        assert amp_cnt == 12
        assert router.get_backend("ada-24").inflight == 24
        assert router.get_backend("ampere-12").inflight == 12
    finally:
        for l in leases:
            l.release()
    assert router.get_backend("ada-24").inflight == 0
    assert router.get_backend("ampere-12").inflight == 0


def test_chbl_24_12_multi_turn_stickiness_ge_96pct_under_36_agent_load():
    """Simulate 36 concurrent agents running 8 multi-turn conversations each (288 turns, 252 follow-ups)."""
    router = _make_24_12_router(bounded_load_factor=1.25, warm_wait_s=0.5)
    num_agents = 36
    turns_per_agent = 8
    barrier = threading.Barrier(num_agents)

    def _run_agent(agent_idx: int) -> list[str]:
        sid = f"swarm-agent-{agent_idx:02d}"
        nodes: list[str] = []
        barrier.wait(timeout=5.0)
        for turn in range(turns_per_agent):
            body = {
                "messages": [
                    {"role": "system", "content": "shared repo context"},
                    {"role": "user", "content": f"agent {agent_idx} turn {turn}"},
                ]
            }
            with router.acquire(headers={"X-Strata-Session-Id": sid}, body=body) as lease:
                nodes.append(lease.backend.node_id)
                # Short simulated decode slice (slightly different durations to create realistic turn overlap).
                time.sleep(0.004 + (agent_idx % 5) * 0.001)
            # Brief client-side tool/think gap between turns.
            time.sleep(0.002)
        return nodes

    with ThreadPoolExecutor(max_workers=num_agents) as pool:
        futs = [pool.submit(_run_agent, i) for i in range(num_agents)]
        histories = [f.result(timeout=15.0) for f in futs]

    total_followups = 0
    sticky_followups = 0
    first_turn_counts = {"ada-24": 0, "ampere-12": 0}
    for hist in histories:
        assert len(hist) == turns_per_agent
        first_turn_counts[hist[0]] += 1
        for prev_n, cur_n in zip(hist, hist[1:]):
            total_followups += 1
            if cur_n == prev_n:
                sticky_followups += 1

    stickiness = sticky_followups / float(total_followups)
    assert stickiness >= 0.96, f"multi-turn stickiness {stickiness:.4f} < 0.96"
    # Both heterogeneous nodes carry meaningful traffic close to 24:12.
    assert 18 <= first_turn_counts["ada-24"] <= 28
    assert 8 <= first_turn_counts["ampere-12"] <= 18
    assert first_turn_counts["ada-24"] + first_turn_counts["ampere-12"] == 36


def test_warm_slot_wait_queue_prevents_cold_cross_node_jump_and_spills_on_timeout():
    router = _make_24_12_router(warm_wait_s=0.30)

    # Pin target session explicitly on ampere-12 (12 slots).
    swapped, _ = router.cas_repin_session("hdr:warm-sess", expected_node_id=None, new_node_id="ampere-12")
    assert swapped

    # Saturate all 12 slots on ampere-12.
    blockers = []
    for i in range(12):
        router.cas_repin_session(f"hdr:blk-{i}", expected_node_id=None, new_node_id="ampere-12")
        blockers.append(router.acquire(headers={"x-session-id": f"blk-{i}"}, body={"messages": []}))
    assert router.get_backend("ampere-12").inflight == 12

    # Release one blocker after 40ms -> warm-sess waits briefly and stays on ampere-12 (NO cold jump!).
    def _release_one():
        time.sleep(0.04)
        blockers.pop().release()

    t = threading.Thread(target=_release_one, daemon=True)
    t.start()
    with router.acquire(headers={"x-session-id": "warm-sess"}, body={"messages": []}) as lease:
        assert lease.backend.node_id == "ampere-12"
        assert lease.decision.reason == "pinned_warm_waited"
        assert lease.decision.waited_s >= 0.02
    t.join(timeout=2.0)

    # Re-saturate all 12 slots on ampere-12 and use a tiny warm_wait_s=0.03 -> spills cleanly to ada-24.
    router.cas_repin_session("hdr:blk-11", expected_node_id=None, new_node_id="ampere-12")
    blockers.append(router.acquire(headers={"x-session-id": "blk-11"}, body={"messages": []}))
    try:
        with router.acquire(headers={"x-session-id": "warm-sess"}, body={"messages": []}, warm_wait_s=0.03) as lease:
            assert lease.backend.node_id == "ada-24"
            assert lease.decision.reason == "pinned_spillover"
    finally:
        for b in blockers:
            b.release()


# ---------------------------------------------------------------------------
# 3. Asymmetric Cold-Prefill Tiering (> 64K Tokens -> Fast-Prefill Ada Node)
# ---------------------------------------------------------------------------


def test_asymmetric_gt_64k_cold_prefill_routes_to_ada_while_warm_sessions_stay_sticky():
    router = _make_24_12_router(cold_prefill_token_threshold=65536)

    # Large cold prompt (> 64K tokens estimated via real text byte length: 260,000 bytes / 3.6 ~= 72,223 tokens).
    large_text = "x" * 260_000
    assert estimate_prompt_tokens({"messages": [{"role": "user", "content": large_text}]}) > 65536

    # Route 20 distinct cold >64K sessions -> 100% must land on ada-24 (4x faster prefill)!
    for i in range(20):
        with router.acquire(
            headers={"x-session-id": f"huge-cold-{i}"},
            body={"messages": [{"role": "user", "content": large_text}]},
        ) as lease:
            assert lease.backend.node_id == "ada-24"
            assert lease.decision.reason == "cold_prefill_fast_tier"
            assert lease.decision.estimated_tokens > 65536

    # Meanwhile, a session ALREADY pinned warm on ampere-12 whose conversation grows >64K MUST stay on ampere-12
    # (incremental delta prefill is cheap; jumping to ada-24 would trigger a catastrophic cold >64K re-prefill).
    router.cas_repin_session("hdr:already-warm-amp", expected_node_id=None, new_node_id="ampere-12")
    with router.acquire(
        headers={"x-session-id": "already-warm-amp"},
        body={"messages": [{"role": "user", "content": large_text}]},
    ) as lease:
        assert lease.backend.node_id == "ampere-12"
        assert lease.decision.reason == "pinned_warm"


# ---------------------------------------------------------------------------
# 4. /v1/cache/warm Wave Fork-Warming Single-Flight Dedup (HTTP + Fleet)
# ---------------------------------------------------------------------------


class _FakeWarmService:
    """Minimal Service double exercising real server.make_handler + /v1/cache/warm."""

    def __init__(self, delay_s: float = 0.12, fail_first: bool = False) -> None:
        self.model = "swift-test-model"
        self.api_key = ""
        self.api_keys = {}
        self.host_names = []
        self.allowed_hosts = ["*"]
        self.any_host = True
        self.cors_origins = []
        self.trusted_origins = []
        self.status_lock = threading.Lock()
        self.active_cancels = set()
        self.started_at = 1
        self.engine = type("_Eng", (), {"load_epoch": 1})()
        self.cache_warm_coordinator = cache_warm.WaveWarmCoordinator(ttl_s=600.0)
        self._lock = threading.Lock()
        self.prefill_calls = 0
        self.delay_s = delay_s
        self.fail_first = fail_first

    def check_model(self, req):
        if req.get("model") not in (None, self.model):
            return {"message": "model not found", "type": "invalid_request_error"}
        return None

    def warm_prefix(self, *, messages, tools, kwargs, req, cancel):
        with self._lock:
            self.prefill_calls += 1
            call_no = self.prefill_calls
        time.sleep(self.delay_s)
        if self.fail_first and call_no == 1:
            raise RuntimeError("transient warm prefill error")
        return {"model": self.model, "prompt_tokens": 16384, "finish_reason": "warmed"}


def test_http_cache_warm_singleflight_36_concurrent_workers(monkeypatch):
    monkeypatch.setenv("STRATA_CACHE_WARM_ENABLED", "1")
    svc = _FakeWarmService(delay_s=0.12)
    httpd = server.Server(("127.0.0.1", 0), server.make_handler(svc))
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    payload = json.dumps(
        {
            "model": "swift-test-model",
            "messages": [{"role": "system", "content": "shared wave system prompt + repo index"}],
            "tools": _sample_tools(),
        }
    ).encode("utf-8")

    try:
        barrier = threading.Barrier(36)

        def _post_warm(_idx: int) -> tuple[int, dict]:
            barrier.wait(timeout=5.0)
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/cache/warm",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                return int(resp.status), json.loads(resp.read().decode("utf-8"))

        with ThreadPoolExecutor(max_workers=36) as pool:
            results = [f.result(timeout=15.0) for f in [pool.submit(_post_warm, i) for i in range(36)]]

        assert all(code == 200 for code, _ in results)
        # Exactly 1 leader executed engine prefill; all 35 other workers deduped (coalesced or TTL hit)!
        assert svc.prefill_calls == 1
        leaders = [body for _, body in results if body.get("role") == "leader"]
        deduped = [body for _, body in results if body.get("deduped") is True]
        assert len(leaders) == 1
        assert len(deduped) == 35
        assert leaders[0]["deduped"] is False
        assert all(b["prompt_tokens"] == 16384 for b in deduped)

        # Follow-up warm hits TTL cache immediately with 0 extra engine prefills.
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/cache/warm",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5.0) as resp2:
            body2 = json.loads(resp2.read().decode("utf-8"))
        assert resp2.status == 200
        assert body2["status"] == "already_warm"
        assert body2["cache_hit"] is True
        assert svc.prefill_calls == 1

        # Verify GET /v1/cache/warm/status telemetry endpoint.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/cache/warm/status", timeout=5.0) as sresp:
            st = json.loads(sresp.read().decode("utf-8"))
        assert st["leader_runs"] == 1
        assert st["follower_coalesced"] + st["cache_hits"] == 36
        assert st["cache_hits"] >= 1
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=3.0)


def test_cache_warm_leader_abort_promotes_sibling_without_deadlock():
    coord = cache_warm.WaveWarmCoordinator(ttl_s=60.0)
    calls = {"n": 0}
    lock = threading.Lock()
    barrier = threading.Barrier(4)

    def _exec():
        with lock:
            calls["n"] += 1
            cur = calls["n"]
        time.sleep(0.03)
        if cur == 1:
            raise RuntimeError("leader aborted mid-prefill")
        return {"prompt_tokens": 8192}

    def _worker():
        barrier.wait(timeout=5.0)
        try:
            return ("ok", coord.warm_prefix("pfx-abort-test", _exec))
        except RuntimeError as exc:
            return ("err", str(exc))

    with ThreadPoolExecutor(max_workers=4) as pool:
        outs = [f.result(timeout=10.0) for f in [pool.submit(_worker) for _ in range(4)]]

    ok_outs = [o for kind, o in outs if kind == "ok"]
    assert len(ok_outs) >= 1
    assert calls["n"] == 2
    assert coord.aborted_promotions == 1


def test_fleet_warm_singleflight_fans_out_exactly_one_warm_per_healthy_node():
    router = _make_24_12_router()
    per_node_calls = {"ada-24": 0, "ampere-12": 0}
    call_lock = threading.Lock()

    def _mock_warm(backend: RouterBackend, payload: dict) -> dict:
        with call_lock:
            per_node_calls[backend.node_id] += 1
        time.sleep(0.03 if backend.node_id == "ada-24" else 0.05)
        return {"ok": True, "status_code": 200, "prompt_tokens": 24576}

    payload = {
        "model": "swift-model",
        "messages": [{"role": "system", "content": "shared repo system prefix"}],
        "tools": _sample_tools(),
    }
    barrier = threading.Barrier(36)

    def _caller():
        barrier.wait(timeout=5.0)
        return router.warm_fleet(payload, warm_fn=_mock_warm)

    with ThreadPoolExecutor(max_workers=36) as pool:
        receipts = [f.result(timeout=10.0) for f in [pool.submit(_caller) for _ in range(36)]]

    # Across 36 concurrent wave callers: EXACTLY 1 warm call to ada-24 and 1 to ampere-12!
    assert per_node_calls == {"ada-24": 1, "ampere-12": 1}
    assert all(r.warmed_nodes == ("ada-24", "ampere-12") and r.failed_nodes == () for r in receipts)

    # If secondary node is degraded during a new prefix warm, primary still warms cleanly!
    router.drain_node("ampere-12")
    payload2 = {"messages": [{"role": "system", "content": "new wave prefix while ampere paused"}]}
    rec2 = router.warm_fleet(payload2, warm_fn=_mock_warm)
    assert rec2.warmed_nodes == ("ada-24",)
    assert per_node_calls == {"ada-24": 2, "ampere-12": 1}


# ---------------------------------------------------------------------------
# 5. Instant Graceful 36 <-> 24 Failover (CAS Re-pin) & Anti-Flapping Recovery
# ---------------------------------------------------------------------------


def test_zero_502_36_to_24_cas_repin_failover_waiter_wakeup_and_recovery():
    now_box = [100.0]
    router = _make_24_12_router(
        warm_wait_s=5.0,  # Long wait proves node drop wakes parked waiters immediately!
        open_cooldown_s=5.0,
        recovery_successes=2,
        clock=lambda: now_box[0],
    )

    # Phase 1: Establish 36 active sessions (24 pinned on ada-24, 12 pinned on ampere-12).
    init_leases = []
    ampere_sessions = []
    ada_sessions = []
    for i in range(36):
        sid = f"live-sess-{i:02d}"
        lease = router.acquire(headers={"x-session-id": sid}, body={"messages": [{"role": "user", "content": "hi"}]})
        init_leases.append(lease)
        if lease.backend.node_id == "ampere-12":
            ampere_sessions.append(sid)
        else:
            ada_sessions.append(sid)
    assert len(ada_sessions) == 24
    assert len(ampere_sessions) == 12
    for l in init_leases:
        l.release()

    # Verify parked warm-slot waiter wakes up IMMEDIATELY when ampere-12 goes offline (no 5.0s hang!).
    sat_leases = [
        router.acquire(headers={"x-session-id": sid}, body={"messages": []}) for sid in ampere_sessions
    ]
    assert router.get_backend("ampere-12").inflight == 12
    router.cas_repin_session("hdr:parked-waiter", expected_node_id=None, new_node_id="ampere-12")
    waiter_result: dict[str, object] = {}

    def _parked():
        t0 = time.monotonic()
        with router.acquire(headers={"x-session-id": "parked-waiter"}, body={"messages": []}) as l:
            waiter_result["node"] = l.backend.node_id
            waiter_result["reason"] = l.decision.reason
            waiter_result["elapsed"] = time.monotonic() - t0

    wt = threading.Thread(target=_parked, daemon=True)
    wt.start()
    time.sleep(0.03)
    assert router.get_backend("ampere-12").waiting_warm == 1
    router.mark_node_unhealthy("ampere-12", reason="workstation_paused")
    wt.join(timeout=2.0)
    for l in sat_leases:
        l.release()
    assert waiter_result["node"] == "ada-24"
    assert waiter_result["reason"] == "cas_repin_failover"
    assert float(waiter_result["elapsed"]) < 0.5  # Woke immediately instead of hanging 5.0s!

    # Restore ampere-12 cleanly for the mid-flight 502/ConnectionRefused failover test.
    router.restore_node("ampere-12")
    assert router.total_healthy_slots == 36
    # Re-pin the 12 ampere sessions back onto ampere-12 before simulating sudden mid-flight drop.
    for sid in ampere_sessions:
        pin = router.get_pin(f"hdr:{sid}")
        router.cas_repin_session(
            f"hdr:{sid}",
            expected_node_id=pin.node_id if pin else None,
            new_node_id="ampere-12",
            expected_pin_version=pin.pin_version if pin else None,
        )

    # Phase 2: Sudden mid-flight outage of ampere-12 -> ZERO 502s across all 36 sessions!
    ampere_alive = False

    def _dispatch(backend: RouterBackend, decision):
        if backend.node_id == "ampere-12" and not ampere_alive:
            raise RetryableUpstreamError("502 Bad Gateway from paused secondary", status_code=502, node_id="ampere-12")
        return {"status": 200, "node": backend.node_id, "reason": decision.reason}

    responses = []
    for sid in ada_sessions + ampere_sessions:
        res, dec = router.execute_with_failover({"x-session-id": sid}, {"messages": []}, _dispatch)
        responses.append((sid, res, dec))

    assert len(responses) == 36
    assert all(res["status"] == 200 and res["node"] == "ada-24" for _, res, _ in responses)
    assert router.get_backend("ampere-12").health == NodeHealthState.OPEN
    assert router.total_healthy_slots == 24

    # Follow-up turns for displaced sessions go straight to ada-24 with zero retry!
    for sid in ampere_sessions:
        res, dec = router.execute_with_failover({"x-session-id": sid}, {"messages": []}, _dispatch)
        assert res["status"] == 200
        assert dec.backend.node_id == "ada-24"
        assert dec.reason == "pinned_warm"

    # Phase 3: Anti-flapping recovery hysteresis (24 -> 36 re-expansion).
    # Probe before cooldown expires stays OPEN.
    assert router.probe_node("ampere-12", probe_fn=lambda _b: True) is True
    assert router.get_backend("ampere-12").health == NodeHealthState.OPEN

    # Advance past cooldown: 1st healthy probe enters HALF_OPEN (not yet routable -> no premature flap!).
    now_box[0] += 6.0
    assert router.probe_node("ampere-12", probe_fn=lambda _b: True) is True
    assert router.get_backend("ampere-12").health == NodeHealthState.HALF_OPEN
    assert router.total_healthy_slots == 24

    # A failure in HALF_OPEN immediately re-opens breaker (anti-flap!).
    assert router.probe_node("ampere-12", probe_fn=lambda _b: False) is False
    assert router.get_backend("ampere-12").health == NodeHealthState.OPEN

    # Advance cooldown again + 2 consecutive healthy probes -> cleanly transitions back to HEALTHY (36 slots)!
    now_box[0] += 6.0
    assert router.probe_node("ampere-12", probe_fn=lambda _b: True) is True
    assert router.get_backend("ampere-12").health == NodeHealthState.HALF_OPEN
    assert router.probe_node("ampere-12", probe_fn=lambda _b: True) is True
    assert router.get_backend("ampere-12").health == NodeHealthState.HEALTHY
    assert router.total_healthy_slots == 36

    # Existing active sessions on ada-24 remain pinned (no gratuitous cache thrash).
    for sid in ampere_sessions[:4]:
        with router.acquire(headers={"x-session-id": sid}, body={"messages": []}) as l:
            assert l.backend.node_id == "ada-24"

    # New cold sessions seamlessly expand back onto ampere-12!
    ampere_alive = True
    expanded_nodes = set()
    new_leases = []
    try:
        for i in range(36):
            l = router.acquire(headers={"x-session-id": f"post-recovery-{i:02d}"}, body={"messages": []})
            new_leases.append(l)
            expanded_nodes.add(l.backend.node_id)
    finally:
        for l in new_leases:
            l.release()
    assert expanded_nodes == {"ada-24", "ampere-12"}


def test_cas_repin_concurrent_race_has_single_winner_and_monotonic_version():
    router = _make_24_12_router()
    ok, init_pin = router.cas_repin_session("hdr:race-key", expected_node_id=None, new_node_id="ampere-12")
    assert ok and init_pin.pin_version == 1

    barrier = threading.Barrier(16)

    def _racer(_i: int) -> tuple[bool, int]:
        barrier.wait(timeout=5.0)
        swapped, pin = router.cas_repin_session(
            "hdr:race-key",
            expected_node_id="ampere-12",
            new_node_id="ada-24",
            expected_pin_version=1,
        )
        return swapped, pin.pin_version

    with ThreadPoolExecutor(max_workers=16) as pool:
        outcomes = [f.result(timeout=5.0) for f in [pool.submit(_racer, i) for i in range(16)]]

    winners = [o for o in outcomes if o[0]]
    assert len(winners) == 1
    assert all(ver == 2 for _, ver in outcomes)
    assert router.get_pin("hdr:race-key").node_id == "ada-24"
    assert router.get_pin("hdr:race-key").pin_version == 2


# ---------------------------------------------------------------------------
# 6. Drop-In ASGI 3.0 Middleware & Mixed-Target GPUStackRouteAdapter Tests
# ---------------------------------------------------------------------------


def _run_asgi_request(app, method: str, path: str, headers: dict[str, str], body: dict | None = None):
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "path": path,
        "headers": raw_headers,
        "state": {},
    }
    sent_flag = {"done": False}
    captured = {"status": None, "headers": {}, "body": bytearray()}

    async def receive():
        if not sent_flag["done"]:
            sent_flag["done"] = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg):
        if msg["type"] == "http.response.start":
            captured["status"] = msg["status"]
            captured["headers"] = {k.decode("latin-1"): v.decode("latin-1") for k, v in msg.get("headers", ())}
        elif msg["type"] == "http.response.body":
            captured["body"].extend(msg.get("body") or b"")

    asyncio.run(app(scope, receive, send))
    return captured["status"], captured["headers"], json.loads(captured["body"].decode("utf-8"))


def test_asgi_middleware_sticky_routing_warm_and_zero_502_failover():
    router = _make_24_12_router()
    # Pin a session onto ampere-12, then make ampere-12 emit 502 so ASGI middleware transparently fails over!
    router.cas_repin_session("hdr:asgi-failover", expected_node_id=None, new_node_id="ampere-12")
    warm_calls = []

    async def _downstream_app(scope, receive, send):
        dec = scope["state"]["chbl_decision"]
        _ = await receive()
        if dec.backend.node_id == "ampere-12":
            await send({"type": "http.response.start", "status": 502, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": b'{"error":"bad gateway"}', "more_body": False})
            return
        payload = json.dumps({"ok": True, "served_by": dec.backend.node_id}).encode("utf-8")
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": payload, "more_body": False})

    def _warm_fn(backend, payload):
        warm_calls.append(backend.node_id)
        return {"ok": True, "status_code": 200, "prompt_tokens": 4096}

    mw = CHBLASGIMiddleware(_downstream_app, router, warm_fn=_warm_fn, api_key="test-ctrl-key")
    auth_hdrs = {"Authorization": "Bearer test-ctrl-key"}

    # 0. Control endpoints are default-deny without valid API key!
    st_unauth_s, _h, _b = _run_asgi_request(mw, "GET", "/v1/router/status", {})
    assert st_unauth_s == 401
    st_unauth_w, _h, _b = _run_asgi_request(
        mw, "POST", "/v1/cache/warm", {}, {"messages": [{"role": "system", "content": "unauth"}]}
    )
    assert st_unauth_w == 401
    assert warm_calls == []

    # 1. /v1/cache/warm fans out 1 warm per healthy node when authorized.
    status_w, _hdrs_w, body_w = _run_asgi_request(
        mw,
        "POST",
        "/v1/cache/warm",
        auth_hdrs,
        {"messages": [{"role": "system", "content": "asgi shared prefix"}]},
    )
    assert status_w == 200
    assert sorted(warm_calls) == ["ada-24", "ampere-12"]
    assert body_w["warmed_nodes"] == ["ada-24", "ampere-12"]

    # 2. /v1/chat/completions pinned to ampere-12 hits 502 -> middleware CAS re-pins to ada-24 -> client gets 200!
    status_c, hdrs_c, body_c = _run_asgi_request(
        mw,
        "POST",
        "/v1/chat/completions",
        {"x-session-id": "asgi-failover"},
        {"model": "swift-model", "messages": [{"role": "user", "content": "hello"}]},
    )
    assert status_c == 200
    assert body_c["served_by"] == "ada-24"
    assert hdrs_c["x-strata-routed-node"] == "ada-24"
    assert hdrs_c["x-strata-failover-from"] == "ampere-12"

    # 3. GET /v1/router/status exposes topology & breaker telemetry when authorized.
    status_s, _hdrs_s, body_s = _run_asgi_request(mw, "GET", "/v1/router/status", auth_hdrs)
    assert status_s == 200
    assert body_s["healthy_slots"] == 24
    assert body_s["nodes"]["ampere-12"]["health"] == "open"


def test_gpustack_route_adapter_unifies_local_model_and_external_provider_targets():
    adapter = GPUStackRouteAdapter(bounded_load_factor=1.25, warm_wait_s=0.1)
    mixed_targets = [
        {
            "id": 312,
            "node_id": "primary-ada",
            "model_id": 563,
            "provider_id": None,
            "weight": 67,
            "state": "ACTIVE",
            "url": "http://127.0.0.1:8096",
        },
        {
            "id": 313,
            "node_id": "secondary-ampere",
            "model_id": None,
            "provider_id": 4,
            "overridden_model_name": "Swift-Qwen4-35B-A3B-Q4_K_S",
            "weight": 33,
            "state": "ACTIVE",
            "url": "http://127.0.0.1:8098",
        },
    ]

    router = adapter.get_or_sync_router("swift-unified", mixed_targets, default_total_slots=36)
    backends = {b.node_id: b for b in router.backends()}
    assert backends["primary-ada"].slots == 24
    assert backends["primary-ada"].target_kind == "local_model"
    assert backends["primary-ada"].prefill_speed_factor == 4.0
    assert backends["secondary-ampere"].slots == 12
    assert backends["secondary-ampere"].target_kind == "external_provider"
    assert backends["secondary-ampere"].target_meta["overridden_model_name"] == "Swift-Qwen4-35B-A3B-Q4_K_S"

    # Both targets are actively utilized in exact 24:12 ratio under 36 concurrent agents!
    leases = []
    try:
        for i in range(36):
            leases.append(
                adapter.select_target_decision(
                    "swift-unified",
                    mixed_targets,
                    headers={"x-session-id": f"mixed-agent-{i:02d}"},
                    body={"messages": [{"role": "user", "content": f"q {i}"}]},
                )
            )
        kinds = [l.backend.target_kind for l in leases]
        assert kinds.count("local_model") == 24
        assert kinds.count("external_provider") == 12
    finally:
        for l in leases:
            l.release()

    # Verify convenience builder defaults cleanly.
    helper_router = build_heterogeneous_router()
    assert helper_router.total_healthy_slots == 36


def test_cache_warm_default_disabled_returns_404(monkeypatch):
    monkeypatch.delenv("STRATA_CACHE_WARM_ENABLED", raising=False)
    svc = _FakeWarmService(delay_s=0.01)
    httpd = server.Server(("127.0.0.1", 0), server.make_handler(svc))
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/cache/warm",
            data=json.dumps({"model": "swift-test-model", "prompt": "hi"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req, timeout=5.0)
        assert ei.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as ei2:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/cache/warm/status", timeout=5.0)
        assert ei2.value.code == 404
        assert svc.prefill_calls == 0
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=3.0)


def test_replay_receive_delegates_sse_disconnect_listener_to_real_receive():
    from serve.agx.gpustack_chbl_asgi import _replay_receive

    real_calls = {"n": 0}
    disconnect_gate = asyncio.Event()

    async def real_receive():
        real_calls["n"] += 1
        await disconnect_gate.wait()
        return {"type": "http.disconnect"}

    async def scenario():
        recv = _replay_receive(b'{"prompt":"hi"}', real_receive)
        first = await recv()
        assert first == {"type": "http.request", "body": b'{"prompt":"hi"}', "more_body": False}
        assert real_calls["n"] == 0
        # Call #2 MUST wait on real_receive instead of fabricating http.disconnect!
        listener = asyncio.create_task(recv())
        await asyncio.sleep(0.02)
        assert not listener.done()
        assert real_calls["n"] == 1
        disconnect_gate.set()
        second = await listener
        assert second == {"type": "http.disconnect"}

    asyncio.run(scenario())


def test_chbl_acquire_after_warm_wait_handles_eviction_and_cas_repin():
    router = CHBLRouter(
        [
            RouterBackend(node_id="n1", url="http://127.0.0.1:8096", slots=1, prefill_speed_factor=4.0),
            RouterBackend(node_id="n2", url="http://127.0.0.1:8098", slots=1, prefill_speed_factor=1.0),
        ],
        warm_wait_s=0.3,
    )
    hdrs = {"x-session-id": "evict-sess"}
    body = {"messages": [{"role": "user", "content": "hi"}]}

    # Pin evict-sess onto n1 (1 slot now full).
    lease1 = router.acquire(hdrs, body)
    skey = lease1.decision.sticky_key
    errs: list[BaseException] = []
    leases_out = []

    def waiter():
        try:
            leases_out.append(router.acquire(hdrs, body))
        except BaseException as exc:
            errs.append(exc)

    # Case A: Pin evicted from self._pins while waiting -> re-upsert cleanly, zero KeyError or leak!
    wt = threading.Thread(target=waiter)
    wt.start()
    time.sleep(0.03)
    with router._lock:
        router._pins.pop(skey, None)
    lease1.release()
    wt.join(timeout=2.0)
    assert errs == []
    assert len(leases_out) == 1
    leases_out[0].release()
    assert router.backends()[0].inflight == 0 and router.backends()[1].inflight == 0

    # Case B: Pin CAS-repinned to other_node while waiting -> waiter follows updated pin!
    leases_out.clear()
    lease_hold = router.acquire(hdrs, body)
    held_node = lease_hold.backend.node_id
    target_node = "n2" if held_node == "n1" else "n1"
    wt2 = threading.Thread(target=waiter)
    wt2.start()
    time.sleep(0.03)
    swapped, _ = router.cas_repin_session(skey, expected_node_id=held_node, new_node_id=target_node)
    assert swapped is True
    lease_hold.release()
    wt2.join(timeout=2.0)
    assert errs == []
    assert len(leases_out) == 1
    assert leases_out[0].backend.node_id == target_node
    leases_out[0].release()


def test_wave_warm_abort_removes_cancelled_waiter_and_coalesces_siblings():
    coord = cache_warm.WaveWarmCoordinator(ttl_s=60.0)
    calls = {"n": 0}
    lock = threading.Lock()
    leader_entered = threading.Event()
    abort_leader = threading.Event()
    f1_cancel = threading.Event()
    results = {}
    errors = {}

    def exec_fn():
        with lock:
            calls["n"] += 1
            n = calls["n"]
        if n == 1:
            leader_entered.set()
            abort_leader.wait(timeout=2.0)
            raise RuntimeError("leader aborted")
        time.sleep(0.05)
        return {"prompt_tokens": 4096}

    def run_caller(name, cancel_ev=None):
        try:
            results[name] = coord.warm_prefix("pfx-n4", exec_fn, engine_epoch=1, cancel=cancel_ev)
        except BaseException as exc:
            errors[name] = exc

    t_l = threading.Thread(target=run_caller, args=("L",))
    t_l.start()
    assert leader_entered.wait(timeout=2.0)

    t_f1 = threading.Thread(target=run_caller, args=("F1", f1_cancel))
    t_f2 = threading.Thread(target=run_caller, args=("F2",))
    t_f3 = threading.Thread(target=run_caller, args=("F3",))
    t_f1.start()
    t_f2.start()
    t_f3.start()
    time.sleep(0.05)

    # Cancel F1 before leader aborts so F1 MUST be removed from waiters and NOT promoted.
    f1_cancel.set()
    t_f1.join(timeout=2.0)
    assert "F1" in errors

    abort_leader.set()
    for t in (t_l, t_f2, t_f3):
        t.join(timeout=3.0)

    assert isinstance(errors.get("L"), RuntimeError)
    assert "F2" in results and "F3" in results
    assert {results["F2"]["role"], results["F3"]["role"]} == {"leader", "follower"}
    assert calls["n"] == 2
    assert not coord._inflight

    # BaseException in leader cleans up _inflight cleanly.
    class _FatalTestExc(BaseException):
        pass

    def boom():
        raise _FatalTestExc("boom")

    with pytest.raises(_FatalTestExc):
        coord.warm_prefix("pfx-base-exc", boom, engine_epoch=1)
    assert not coord._inflight


def test_asgi_middleware_does_not_retry_after_response_started():
    router = CHBLRouter(
        [
            RouterBackend(node_id="n1", url="http://127.0.0.1:8096", slots=4),
            RouterBackend(node_id="n2", url="http://127.0.0.1:8098", slots=4),
        ]
    )
    attempts = {"n": 0}
    sent = []

    async def failing_mid_stream(backend, decision, scope, raw_body, send):
        attempts["n"] += 1
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        await send({"type": "http.response.body", "body": b"data: tok0\n\n", "more_body": True})
        raise ConnectionError("client pipe dropped mid-stream")

    async def fake_receive():
        return {"type": "http.request", "body": b'{"messages":[{"role":"user","content":"hi"}]}', "more_body": False}

    async def fake_send(msg):
        sent.append(msg)

    mw = CHBLASGIMiddleware(None, router, forward_fn=failing_mid_stream)
    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}

    with pytest.raises(ConnectionError):
        asyncio.run(mw(scope, fake_receive, fake_send))

    assert attempts["n"] == 1
    assert sum(1 for m in sent if m.get("type") == "http.response.start") == 1
    assert all(m.get("status", 200) == 200 for m in sent if m.get("type") == "http.response.start")


def test_cas_repin_failure_does_not_insert_and_route_adapter_is_threadsafe():
    router = _make_24_12_router()
    ok, _ = router.cas_repin_session("session:missing", expected_node_id="ada-24", new_node_id="ampere-12")
    assert ok is False
    assert "session:missing" not in router._pins

    adapter = GPUStackRouteAdapter()
    targets = [
        {"id": 1, "node_id": "n1", "model_id": 1, "weight": 2, "state": "ACTIVE", "url": "http://127.0.0.1:8096"},
        {"id": 2, "node_id": "n2", "provider_id": 2, "weight": 1, "state": "ACTIVE", "url": "http://127.0.0.1:8098"},
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        routers = list(pool.map(lambda _: adapter.get_or_sync_router("r", targets), range(16)))
    assert len({id(r) for r in routers}) == 1


def test_gpustack_route_adapter_deduplicates_aliases_and_recovers_open_target():
    """Regression test for alias split-brain (24/36 vs 36/36) and keyword-only probe_fn recovery."""
    now_box = [100.0]
    adapter = GPUStackRouteAdapter(bounded_load_factor=1.25, warm_wait_s=0.1)
    targets = [
        {
            "id": 312,
            "node_id": "target-312",
            "model_id": 563,
            "provider_id": None,
            "weight": 67,
            "state": "ACTIVE",
            "url": "http://127.0.0.1:8096",
        },
        {
            "id": 313,
            "node_id": "target-313",
            "model_id": None,
            "provider_id": 4,
            "weight": 33,
            "state": "ACTIVE",
            "url": "http://127.0.0.1:8098",
        },
    ]

    # Both namespace-qualified and short alias resolve to ONE canonical CHBLRouter (zero split-brain!).
    r_full = adapter.get_or_sync_router(
        "org-lab/swift-model",
        targets,
        default_total_slots=36,
        canonical_name="org-lab/swift-model",
        route_id=24,
    )
    r_short = adapter.get_or_sync_router(
        "swift-model",
        targets,
        default_total_slots=36,
        canonical_name="org-lab/swift-model",
        route_id=24,
    )
    assert r_full is r_short
    assert adapter.resolve_route_key("swift-model") == "org-lab/swift-model"

    # Simulate transient failure tripping target-313 OPEN (24/36 healthy slots).
    r_full._clock = lambda: now_box[0]
    r_full.record_failure("target-313", reason="transient 503")
    r_full.record_failure("target-313", reason="transient 503")
    assert r_full.total_healthy_slots == 24
    assert r_short.total_healthy_slots == 24

    # Advance past open_cooldown_s and recover via `probe_router_target` (keyword-only `(backend) -> bool`).
    now_box[0] += 10.0
    adapter.probe_router_target(r_short, "target-313", True)
    adapter.probe_router_target(r_short, "target-313", True)
    assert r_full.total_healthy_slots == 36
    assert r_short.total_healthy_slots == 36

    snap = adapter.all_status_snapshots()
    assert list(snap["routes"].keys()) == ["org-lab/swift-model"]
    assert snap["aliases"]["swift-model"] == "org-lab/swift-model"
    assert snap["routes"]["org-lab/swift-model"]["healthy_slots"] == 36

    # Public read accessors (no private `_lock` / `_routers` access required).
    assert adapter.get_router("swift-model") is r_full
    assert adapter.get_router("org-lab/swift-model") is r_full
    assert list(adapter.list_routers().keys()) == ["org-lab/swift-model"]
    assert adapter.list_aliases()["swift-model"] == "org-lab/swift-model"
    assert [b.node_id for b in r_full.list_backends()] == ["target-312", "target-313"]
    assert set(r_full.backend_targets().keys()) == {"target-312", "target-313"}


def test_acquire_async_fast_path_zero_to_thread_and_native_event_wait(monkeypatch):
    """Prove acquire_async avoids asyncio.to_thread on fast paths and wakes natively on release/drop."""
    router = _make_24_12_router(warm_wait_s=5.0)

    async def _ban_to_thread(*_args, **_kwargs):
        raise AssertionError("acquire_async / warm_fleet_async must not bounce through asyncio.to_thread")

    monkeypatch.setattr(asyncio, "to_thread", _ban_to_thread)

    async def _exercise():
        # 1. Cold placement + fast-tier + pinned warm hit: ZERO asyncio.to_thread calls!
        l0 = await router.acquire_async(
            headers={"x-session-id": "async-fast-1"},
            body={"messages": [{"role": "user", "content": "hi"}]},
            estimated_tokens=131072,
        )
        assert l0.backend.node_id == "ada-24"
        assert l0.decision.reason == "cold_prefill_fast_tier"
        l0.release()

        l1 = await router.acquire_async(
            headers={"x-session-id": "async-fast-1"},
            body={"messages": [{"role": "user", "content": "turn 2"}]},
        )
        assert l1.backend.node_id == "ada-24"
        assert l1.decision.reason == "pinned_warm"
        l1.release()

        # 2. Saturate ampere-12 (12 slots) and verify native asyncio.Event warm-wait wakes immediately on release.
        router.cas_repin_session("hdr:async-waiter", expected_node_id=None, new_node_id="ampere-12")
        held = []
        for i in range(12):
            sid = f"amp-fill-{i:02d}"
            router.cas_repin_session(f"hdr:{sid}", expected_node_id=None, new_node_id="ampere-12")
            held.append(await router.acquire_async(headers={"x-session-id": sid}, body={"messages": []}))
        assert router.get_backend("ampere-12").inflight == 12

        async def _release_soon():
            await asyncio.sleep(0.03)
            held.pop().release()

        t0 = time.monotonic()
        waiter_task = asyncio.create_task(
            router.acquire_async(headers={"x-session-id": "async-waiter"}, body={"messages": []})
        )
        rel_task = asyncio.create_task(_release_soon())
        w_lease = await waiter_task
        await rel_task
        elapsed = time.monotonic() - t0
        assert w_lease.backend.node_id == "ampere-12"
        assert w_lease.decision.reason == "pinned_warm_waited"
        assert elapsed < 0.5
        w_lease.release()

        # 3. Verify native async warm-wait wakes IMMEDIATELY on node health drop (no 5.0s hang!).
        held.append(await router.acquire_async(headers={"x-session-id": "amp-fill-11"}, body={"messages": []}))
        assert router.get_backend("ampere-12").inflight == 12

        async def _drop_soon():
            await asyncio.sleep(0.03)
            router.mark_node_unhealthy("ampere-12", reason="async_health_drop")

        t1 = time.monotonic()
        drop_waiter = asyncio.create_task(
            router.acquire_async(headers={"x-session-id": "async-waiter"}, body={"messages": []})
        )
        drop_task = asyncio.create_task(_drop_soon())
        f_lease = await drop_waiter
        await drop_task
        assert f_lease.backend.node_id == "ada-24"
        assert f_lease.decision.reason == "cas_repin_failover"
        assert (time.monotonic() - t1) < 0.5
        f_lease.release()
        for h in held:
            h.release()
        router.restore_node("ampere-12")

        # 4. Native warm_fleet_async with warm_fn_async (single-flight + parallel, ZERO to_thread!).
        calls = {"ada-24": 0, "ampere-12": 0}

        async def _warm_async(backend: RouterBackend, _payload):
            calls[backend.node_id] += 1
            await asyncio.sleep(0.02)
            return {"ok": True, "status_code": 200, "prompt_tokens": 8192}

        payload = {"messages": [{"role": "system", "content": "native-async-warm-prefix"}]}
        recs = await asyncio.gather(
            *(router.warm_fleet_async(payload, warm_fn_async=_warm_async) for _ in range(12))
        )
        assert calls == {"ada-24": 1, "ampere-12": 1}
        assert all(r.warmed_nodes == ("ada-24", "ampere-12") and r.failed_nodes == () for r in recs)

    asyncio.run(_exercise())


# ---------------------------------------------------------------------------
# 7. Zero-Wait Shared-Prefix Spill, ROI Warm-Wait Gating & Proportional Cold Fill
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pinned_node_id", ["ada-24", "ampere-12"])
def test_shared_prefix_zero_wait_36_concurrent_sync_and_async(pinned_node_id, monkeypatch):
    """36-concurrent shared-prefix (prefix_sha256) burst fills exact 24:12 with waited_s == 0.0."""
    body = {
        "model": "swift-model",
        "messages": [
            {"role": "system", "content": "shared burst system prompt for concurrent agents"},
            {"role": "user", "content": "solve task"},
        ],
        "tools": _sample_tools(),
    }
    sk = extract_sticky_routing_key({}, body)
    assert sk.source == "prefix_sha256"

    # --- Sync path (36 concurrent threads) ---
    router_sync = CHBLRouter(
        [
            RouterBackend(node_id="ada-24", url="http://127.0.0.1:8096", slots=24, prefill_speed_factor=4.0),
            RouterBackend(node_id="ampere-12", url="http://127.0.0.1:8098", slots=12, prefill_speed_factor=1.0),
        ],
        warm_wait_s=5.0,
        shared_prefix_zero_wait=True,
    )
    swapped, _ = router_sync.cas_repin_session(sk.sticky_key, expected_node_id=None, new_node_id=pinned_node_id)
    assert swapped

    barrier = threading.Barrier(36)
    hold_ev = threading.Event()
    acquired_cnt = {"n": 0}
    cnt_lock = threading.Lock()
    all_acquired = threading.Event()

    def _sync_worker(_idx: int):
        barrier.wait(timeout=5.0)
        lease = router_sync.acquire(headers={}, body=body)
        with cnt_lock:
            acquired_cnt["n"] += 1
            if acquired_cnt["n"] == 36:
                all_acquired.set()
        hold_ev.wait(timeout=5.0)
        dec = lease.decision
        lease.release()
        return dec

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=36) as pool:
        futs = [pool.submit(_sync_worker, i) for i in range(36)]
        assert all_acquired.wait(timeout=2.0), "36-concurrent shared-prefix sync burst stalled!"
        elapsed_sync = time.monotonic() - t0
        hold_ev.set()
        decs_sync = [f.result(timeout=5.0) for f in futs]

    assert elapsed_sync < 0.5
    assert all(d.waited_s == 0.0 for d in decs_sync)
    assert sum(1 for d in decs_sync if d.backend.node_id == "ada-24") == 24
    assert sum(1 for d in decs_sync if d.backend.node_id == "ampere-12") == 12
    assert router_sync.get_backend("ada-24").inflight == 0
    assert router_sync.get_backend("ampere-12").inflight == 0
    snap_sync = router_sync.stats_snapshot()
    assert snap_sync["shared_prefix_zero_wait"] is True
    assert snap_sync["counters"].get("shared_prefix_zero_wait_bypasses", 0) == (12 if pinned_node_id == "ada-24" else 24)

    # --- Async path (36 concurrent tasks, zero asyncio.to_thread, zero event-loop sleep) ---
    async def _ban_to_thread(*_a, **_kw):
        raise AssertionError("acquire_async zero-wait spillover must stay inline without asyncio.to_thread")

    monkeypatch.setattr(asyncio, "to_thread", _ban_to_thread)

    router_async = CHBLRouter(
        [
            RouterBackend(node_id="ada-24", url="http://127.0.0.1:8096", slots=24, prefill_speed_factor=4.0),
            RouterBackend(node_id="ampere-12", url="http://127.0.0.1:8098", slots=12, prefill_speed_factor=1.0),
        ],
        warm_wait_s=5.0,
        shared_prefix_zero_wait=True,
    )
    swapped_a, _ = router_async.cas_repin_session(sk.sticky_key, expected_node_id=None, new_node_id=pinned_node_id)
    assert swapped_a

    async def _run_async():
        t1 = time.monotonic()
        leases = await asyncio.gather(*(router_async.acquire_async(headers={}, body=body) for _ in range(36)))
        elapsed = time.monotonic() - t1
        try:
            assert elapsed < 0.5
            assert all(l.decision.waited_s == 0.0 for l in leases)
            assert sum(1 for l in leases if l.backend.node_id == "ada-24") == 24
            assert sum(1 for l in leases if l.backend.node_id == "ampere-12") == 12
        finally:
            for l in leases:
                l.release()

    asyncio.run(_run_async())
    assert router_async.get_backend("ada-24").inflight == 0
    assert router_async.get_backend("ampere-12").inflight == 0


def test_warm_wait_min_tokens_roi_gating_and_all_full_preservation():
    """Short explicit-header prompts spill immediately when peer is free; long prompts and full clusters still wait."""
    router = CHBLRouter(
        [
            RouterBackend(node_id="ada-24", url="http://127.0.0.1:8096", slots=24, prefill_speed_factor=4.0),
            RouterBackend(node_id="ampere-12", url="http://127.0.0.1:8098", slots=12, prefill_speed_factor=1.0),
        ],
        warm_wait_s=0.30,
        warm_wait_min_tokens=8192,
    )

    router.cas_repin_session("hdr:short-sess", expected_node_id=None, new_node_id="ampere-12")
    router.cas_repin_session("hdr:long-sess", expected_node_id=None, new_node_id="ampere-12")

    # Saturate ampere-12 (12/12) while ada-24 stays empty (0/24).
    amp_blockers = []
    for i in range(12):
        router.cas_repin_session(f"hdr:amp-blk-{i}", expected_node_id=None, new_node_id="ampere-12")
        amp_blockers.append(router.acquire(headers={"x-session-id": f"amp-blk-{i}"}, body={"messages": []}))
    assert router.get_backend("ampere-12").inflight == 12
    assert router.get_backend("ada-24").inflight == 0

    try:
        # 1. Short explicit-header (512 tok < 8192) spills IMMEDIATELY to free ada-24 (sync + async).
        t0 = time.monotonic()
        with router.acquire(
            headers={"x-session-id": "short-sess"},
            body={"messages": [{"role": "user", "content": "short"}]},
            estimated_tokens=512,
        ) as lease_s:
            assert lease_s.backend.node_id == "ada-24"
            assert lease_s.decision.reason == "pinned_spillover"
            assert lease_s.decision.waited_s == 0.0
        assert (time.monotonic() - t0) < 0.1

        async def _check_async_short():
            l = await router.acquire_async(
                headers={"x-session-id": "short-sess"},
                body={"messages": [{"role": "user", "content": "short"}]},
                estimated_tokens=512,
            )
            try:
                assert l.backend.node_id == "ada-24"
                assert l.decision.reason == "pinned_spillover"
                assert l.decision.waited_s == 0.0
            finally:
                l.release()

        asyncio.run(_check_async_short())

        # 2. Long explicit-header (16384 tok >= 8192) STILL waits for warm slot on ampere-12!
        def _release_one_amp():
            time.sleep(0.04)
            amp_blockers.pop().release()

        rel_t = threading.Thread(target=_release_one_amp, daemon=True)
        rel_t.start()
        with router.acquire(
            headers={"x-session-id": "long-sess"},
            body={"messages": [{"role": "user", "content": "long"}]},
            estimated_tokens=16384,
        ) as lease_l:
            assert lease_l.backend.node_id == "ampere-12"
            assert lease_l.decision.reason == "pinned_warm_waited"
            assert lease_l.decision.waited_s >= 0.02
        rel_t.join(timeout=2.0)

        # Re-saturate ampere-12 AND saturate all 24 slots on ada-24 (36/36 full!).
        amp_blockers.append(router.acquire(headers={"x-session-id": "amp-blk-11"}, body={"messages": []}))
        ada_blockers = []
        for i in range(24):
            router.cas_repin_session(f"hdr:ada-blk-{i}", expected_node_id=None, new_node_id="ada-24")
            ada_blockers.append(router.acquire(headers={"x-session-id": f"ada-blk-{i}"}, body={"messages": []}))
        assert router.get_backend("ampere-12").inflight == 12
        assert router.get_backend("ada-24").inflight == 24

        try:
            # 3. When BOTH nodes are saturated (0 free peer slots), even short (512 tok) respects warm_wait_s!
            def _release_amp_all_full():
                time.sleep(0.04)
                amp_blockers.pop().release()

            rel_t2 = threading.Thread(target=_release_amp_all_full, daemon=True)
            rel_t2.start()
            with router.acquire(
                headers={"x-session-id": "short-sess"},
                body={"messages": [{"role": "user", "content": "short-all-full"}]},
                estimated_tokens=512,
            ) as lease_full:
                assert lease_full.backend.node_id == "ampere-12"
                assert lease_full.decision.reason == "pinned_warm_waited"
                assert lease_full.decision.waited_s >= 0.02
            rel_t2.join(timeout=2.0)
        finally:
            for b in ada_blockers:
                b.release()
    finally:
        for b in amp_blockers:
            b.release()


def test_cold_proportional_fill_exact_24_12_and_fast_tier_preservation():
    """cold_proportional_fill balances 36 short bursts exact 24:12 while preserving fast-tier >64K routing."""
    router = CHBLRouter(
        [
            RouterBackend(node_id="ada-24", url="http://127.0.0.1:8096", slots=24, prefill_speed_factor=4.0),
            RouterBackend(node_id="ampere-12", url="http://127.0.0.1:8098", slots=12, prefill_speed_factor=1.0),
        ],
        cold_prefill_token_threshold=65536,
        cold_proportional_fill=True,
        cold_proportional_max_tokens=8192,
    )

    # 1. 36 unique-header short bursts (< 8192 tok) fill exact 24:12 via proportional ratio!
    leases = []
    try:
        for i in range(36):
            l = router.acquire(
                headers={"x-session-id": f"prop-burst-{i:02d}"},
                body={"messages": [{"role": "user", "content": f"task {i}"}]},
                estimated_tokens=512,
            )
            assert l.decision.reason == "chbl_cold_proportional"
            assert l.decision.waited_s == 0.0
            leases.append(l)
        assert sum(1 for l in leases if l.backend.node_id == "ada-24") == 24
        assert sum(1 for l in leases if l.backend.node_id == "ampere-12") == 12
    finally:
        for l in leases:
            l.release()

    # 2. Large cold prefill (> 65536 tok) STILL routes strictly to fast-prefill tier (ada-24)!
    large_leases = []
    try:
        for i in range(12):
            l = router.acquire(
                headers={"x-session-id": f"prop-large-{i:02d}"},
                body={"messages": [{"role": "user", "content": "large"}]},
                estimated_tokens=131072,
            )
            assert l.backend.node_id == "ada-24"
            assert l.decision.reason == "cold_prefill_fast_tier"
            large_leases.append(l)
    finally:
        for l in large_leases:
            l.release()

    # 3. Medium cold prompt (>= cold_proportional_max_tokens and <= 65536) uses standard CHBL ring placement.
    with router.acquire(
        headers={"x-session-id": "prop-medium-01"},
        body={"messages": [{"role": "user", "content": "medium"}]},
        estimated_tokens=16384,
    ) as med_lease:
        assert med_lease.decision.reason in ("chbl_primary", "chbl_bounded_overflow")


def test_chbl_zero_wait_and_proportional_env_var_activation(monkeypatch):
    """STRATA_CHBL_* env vars default OFF and propagate cleanly via GPUStackRouteAdapter & build_heterogeneous_router."""
    for k in (
        "STRATA_CHBL_SHARED_PREFIX_ZERO_WAIT",
        "STRATA_CHBL_WARM_WAIT_MIN_TOKENS",
        "STRATA_CHBL_COLD_PROPORTIONAL_FILL",
        "STRATA_CHBL_COLD_PROPORTIONAL_MAX_TOKENS",
    ):
        monkeypatch.delenv(k, raising=False)

    # Defaults are strictly OFF / 0 / backward-compatible.
    r_def = build_heterogeneous_router()
    s_def = r_def.stats_snapshot()
    assert s_def["shared_prefix_zero_wait"] is False
    assert s_def["warm_wait_min_tokens"] == 0
    assert s_def["cold_proportional_fill"] is False
    assert s_def["cold_proportional_max_tokens"] == 8192

    # Enabling env vars activates across BOTH build_heterogeneous_router and GPUStackRouteAdapter!
    monkeypatch.setenv("STRATA_CHBL_SHARED_PREFIX_ZERO_WAIT", "1")
    monkeypatch.setenv("STRATA_CHBL_WARM_WAIT_MIN_TOKENS", "8192")
    monkeypatch.setenv("STRATA_CHBL_COLD_PROPORTIONAL_FILL", "1")
    monkeypatch.setenv("STRATA_CHBL_COLD_PROPORTIONAL_MAX_TOKENS", "4096")

    r_env = build_heterogeneous_router()
    s_env = r_env.stats_snapshot()
    assert s_env["shared_prefix_zero_wait"] is True
    assert s_env["warm_wait_min_tokens"] == 8192
    assert s_env["cold_proportional_fill"] is True
    assert s_env["cold_proportional_max_tokens"] == 4096

    adapter = GPUStackRouteAdapter(bounded_load_factor=1.25, warm_wait_s=3.0)
    targets = [
        {"id": 312, "node_id": "target-312", "model_id": 563, "provider_id": None, "weight": 67, "state": "ACTIVE", "url": "http://127.0.0.1:8096"},
        {"id": 313, "node_id": "target-313", "model_id": None, "provider_id": 4, "weight": 33, "state": "ACTIVE", "url": "http://127.0.0.1:8098"},
    ]
    r_adp = adapter.get_or_sync_router("unified-env", targets, default_total_slots=36)
    s_adp = r_adp.stats_snapshot()
    assert s_adp["shared_prefix_zero_wait"] is True
    assert s_adp["warm_wait_min_tokens"] == 8192
    assert s_adp["cold_proportional_fill"] is True
    assert s_adp["cold_proportional_max_tokens"] == 4096

    # Explicit adapter kwargs override env vars cleanly.
    adapter_explicit = GPUStackRouteAdapter(
        bounded_load_factor=1.25,
        warm_wait_s=2.0,
        shared_prefix_zero_wait=False,
        warm_wait_min_tokens=0,
        cold_proportional_fill=False,
    )
    r_exp = adapter_explicit.get_or_sync_router("unified-exp", targets, default_total_slots=36)
    s_exp = r_exp.stats_snapshot()
    assert s_exp["shared_prefix_zero_wait"] is False
    assert s_exp["warm_wait_min_tokens"] == 0
    assert s_exp["cold_proportional_fill"] is False


def test_live_health_bloom_cache_digest_routes_to_warm_tier_and_invalidates_evictions():
    """Verify 256 B Bloom /health digest updates lock-free CacheSnapshot, steers returning 64K session to warm L2/L3 node, and honors evicted_keys."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from serve.agx.chbl_router import CacheSnapshot
    from serve.agx import nvme_tier

    b_l2 = nvme_tier.bloom256_to_hex(nvme_tier.bloom256_build(["returning-64k-sess"]))
    b_l3 = nvme_tier.bloom256_to_hex(nvme_tier.bloom256_build(["nvme-64k-sess"]))
    b_zero = nvme_tier.bloom256_to_hex(bytes(256))
    b_comb = nvme_tier.bloom256_to_hex(
        nvme_tier.bloom256_or(
            nvme_tier.bloom256_from_hex(b_l2),
            nvme_tier.bloom256_from_hex(b_l3),
        )
    )

    # 1. Verify router.probe_node() parses live /health JSON and ingests lock-free CacheSnapshot!
    health_payload = {
        "status": "ok",
        "loaded": True,
        "cache_digest": b_comb,
        "cache_tier_digests": {"l1": b_zero, "l2": b_l2, "l3": b_l3},
        "evicted_keys": ["evicted-sess-x"],
        "cache_epoch": 17,
        "compat_key": "ckpt-bloom-test",
    }

    class _HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            raw = json.dumps(health_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_args):
            return

    httpd = HTTPServer(("127.0.0.1", 0), _HealthHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        router = CHBLRouter(
            [
                RouterBackend(node_id="ada-24", url="http://127.0.0.1:8096", slots=24, prefill_speed_factor=4.0),
                RouterBackend(node_id="ampere-12", url=f"http://127.0.0.1:{port}", slots=12, prefill_speed_factor=1.0),
            ],
            cold_prefill_token_threshold=8192,
        )
        ok = router.probe_node("ampere-12", timeout_s=2.0)
        assert ok is True
        snap = router.get_backend("ampere-12").cache_snapshot
        assert isinstance(snap, CacheSnapshot)
        assert snap.epoch == 17 and snap.compat_key == "ckpt-bloom-test"
        assert router.backend_cache_tier("ampere-12", "hdr:returning-64k-sess") == "L2"
        assert router.backend_cache_tier("ampere-12", "hdr:nvme-64k-sess") == "L3"
        assert router.backend_cache_tier("ampere-12", "hdr:cold-unseen") == "COLD"

        # 2. Unpinned returning 64K session whose L2/L3 Bloom hits ampere-12 routes to ampere-12 instead of COLD ada-24!
        with router.acquire(headers={"x-session-id": "returning-64k-sess"}, estimated_tokens=65536) as l_l2:
            assert l_l2.backend.node_id == "ampere-12"
            assert l_l2.decision.reason == "cache_digest_l2"

        with router.acquire(headers={"x-session-id": "nvme-64k-sess"}, estimated_tokens=65536) as l_l3:
            assert l_l3.backend.node_id == "ampere-12"
            assert l_l3.decision.reason == "cache_digest_l3"

        # Cold 64K session still steers to fast-prefill ada-24!
        with router.acquire(headers={"x-session-id": "cold-64k-sess"}, estimated_tokens=65536) as l_cold:
            assert l_cold.backend.node_id == "ada-24"
            assert l_cold.decision.reason == "cold_prefill_fast_tier"

        # 3. Eviction notice invalidates returning-64k-sess on ampere-12 -> drops back to COLD ada-24!
        router.update_backend_cache_snapshot(
            "ampere-12",
            {
                "cache_digest": b_comb,
                "cache_tier_digests": {"l1": b_zero, "l2": b_l2, "l3": b_zero},
                "evicted_keys": ["returning-64k-sess"],
                "cache_epoch": 18,
            },
        )
        assert router.backend_cache_tier("ampere-12", "hdr:returning-64k-sess") == "COLD"
        # After eviction dropped stale pin too, 64K returning-64k-sess routes cold to ada-24!
        with router.acquire(headers={"x-session-id": "returning-64k-sess"}, estimated_tokens=65536) as l_ev:
            assert l_ev.backend.node_id == "ada-24"
            assert l_ev.decision.reason == "cold_prefill_fast_tier"
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 10. Configurable Roofline-ECT, External JSON Profiles, Priority & EWMA
# ---------------------------------------------------------------------------


def test_roofline_ect_neutral_priors_and_2_anchor_saturation():
    from serve.agx.chbl_router import load_chbl_profile, match_backend_profile

    # Neutral hardware-agnostic priors scale smoothly with (slots, prefill_speed_factor).
    b_fast = RouterBackend(node_id="fast-16", url="http://127.0.0.1:9001", slots=16, prefill_speed_factor=2.5)
    b_slow = RouterBackend(node_id="slow-8", url="http://127.0.0.1:9002", slots=8, prefill_speed_factor=1.0)
    assert abs(b_fast.perf.pf_tok_s - 25000.0) < 1e-6
    assert abs(b_slow.perf.pf_tok_s - 10000.0) < 1e-6
    assert b_fast.perf.dec_slot_rate(1) > b_fast.perf.dec_slot_rate(8) > b_fast.perf.dec_slot_rate(16)

    # Explicitly profiled 2-anchor Roofline curve matches exact c=1 and k=slots endpoints.
    router = CHBLRouter(
        [
            RouterBackend(
                node_id="primary-24",
                url="http://127.0.0.1:8096",
                slots=24,
                prefill_speed_factor=4.0,
                pf_tok_s=50000.0,
                dec_tok_s_agg=2500.0,
                dec_tok_s_c1=250.0,
                vit_ms_per_img=170.0,
                supports_vision=True,
            ),
            RouterBackend(
                node_id="secondary-12",
                url="http://127.0.0.1:8098",
                slots=12,
                prefill_speed_factor=1.0,
                pf_tok_s=8000.0,
                dec_tok_s_agg=770.0,
                dec_tok_s_c1=125.0,
                vit_ms_per_img=550.0,
                vram_resident_tokens=196608,
                supports_vision=False,
            ),
        ],
        ect_enabled=True,
        vision_fast_tier=True,
        vision_reserve_slots=2,
    )
    assert abs(router.get_backend("primary-24").perf.dec_slot_rate(1) - 250.0) < 1e-6
    assert abs(router.get_backend("primary-24").perf.dec_slot_rate(24) - (2500.0 / 24.0)) < 1e-6
    assert abs(router.get_backend("secondary-12").perf.dec_slot_rate(1) - 125.0) < 1e-6

    # First 16 concurrent sessions stay on primary-24 (no premature spillover at session #3/#4),
    # and all 36 physical slots fill cleanly (vision reserve yields at slots 35-36).
    leases = []
    for i in range(36):
        leases.append(
            router.acquire(
                headers={"X-Strata-Session-Id": f"roofline-sess-{i:02d}"},
                estimated_tokens=12000,
                output_tokens=1024,
            )
        )
    nodes = [l.backend.node_id for l in leases]
    assert all(n == "primary-24" for n in nodes[:16]), nodes[:16]
    assert nodes.count("primary-24") == 24
    assert nodes.count("secondary-12") == 12
    assert nodes[34] == "primary-24" and nodes[35] == "primary-24"
    for l in leases:
        l.release()

    # VRAM-resident cliff penalty on secondary-12 above 196608 tokens.
    c_under = router.ect_cost_ms("secondary-12", cold_tokens=180000, out_tokens=1024)
    c_over = router.ect_cost_ms("secondary-12", cold_tokens=240000, out_tokens=1024)
    assert (c_over - c_under) > (1000.0 * 60000.0 / 8000.0) + 2500.0
    assert load_chbl_profile("") == ({}, 0)
    assert match_backend_profile({}, node_id="x") == ({}, "none")


def test_roofline_profile_loader_ewma_guards_and_background_priority(tmp_path):
    from serve.agx.chbl_router import load_chbl_profile, match_backend_profile

    pfile = tmp_path / "router-profile.json"
    prof_data = {
        "schema_version": 1,
        "router": {"ect_enabled": True, "vision_fast_tier": True, "vision_reserve_slots": 2, "pin_ttl_s": 3600.0},
        "backends": [
            {
                "node_id": "primary",
                "match_url": "http://127.0.0.1:8096",
                "match_kind": "local_model",
                "slots": 24,
                "prefill_speed_factor": 4.0,
                "pf_tok_s": 50000.0,
                "dec_tok_s_agg": 2500.0,
                "dec_tok_s_c1": 250.0,
                "supports_vision": True,
            },
            {
                "match_url": "http://127.0.0.1:8098",
                "match_kind": "external_provider",
                "slots": 12,
                "prefill_speed_factor": 1.0,
                "pf_tok_s": 8000.0,
                "dec_tok_s_agg": 770.0,
                "dec_tok_s_c1": 125.0,
                "vram_resident_tokens": 196608,
                "supports_vision": False,
            },
        ],
    }
    pfile.write_text(json.dumps(prof_data), encoding="utf-8")
    loaded, gen1 = load_chbl_profile(str(pfile))
    assert gen1 >= 1
    m_url, by_url = match_backend_profile(loaded, node_id="rotated-id", url="http://127.0.0.1:8098/", target_kind="local_model")
    assert by_url == "match_url" and m_url["vram_resident_tokens"] == 196608

    # build_heterogeneous_router loads profile cleanly.
    router = build_heterogeneous_router(profile_path=str(pfile))
    snap = router.stats_snapshot()
    assert snap["ect_enabled"] is True
    assert snap["pin_ttl_s"] == 3600.0
    assert snap["nodes"]["primary"]["profile_matched_by"] == "node_id"
    assert snap["nodes"]["secondary"]["profile_matched_by"] == "match_url"
    assert snap["nodes"]["secondary"]["vram_resident_tokens"] == 196608

    # Malformed JSON preserves Last-Known-Good profile without raising.
    pfile.write_text("{invalid-json", encoding="utf-8")
    lkg, gen2 = load_chbl_profile(str(pfile))
    assert gen2 == gen1 and lkg["router"]["ect_enabled"] is True

    # Background priority routes unpinned short text jobs to secondary, keeping vision on primary.
    with router.acquire(headers={"X-Strata-Session-Id": "bg-1", "X-Strata-Priority": "background"}, estimated_tokens=2048) as l_bg:
        assert l_bg.backend.node_id == "secondary"
        assert l_bg.decision.reason == "background_secondary_tier"

    with router.acquire(headers={"X-Strata-Session-Id": "bg-vis-1", "X-Strata-Priority": "background"}, estimated_tokens=2048, has_vision=True) as l_vis:
        assert l_vis.backend.node_id == "primary"
        assert l_vis.decision.reason == "vision_fast_tier"

    # Cold-only pf_tok_s EWMA blocks cached-turn & stream=false poisoning; solo c=1 calibrates dec_tok_s_c1.
    prim = router.get_backend("primary")
    p0, a0, c0 = prim.perf.pf_tok_s, prim.perf.dec_tok_s_agg, prim.perf.dec_tok_s_c1
    with router.acquire(headers={"X-Strata-Session-Id": "cached-turn"}, estimated_tokens=100000) as l_c:
        router.observe_lease_perf(
            l_c, t_start=1.0, t_first=1.06, t_end=2.06,
            prompt_tokens=100000, cached_tokens=99000, completion_tokens=100, active_slots=6,
        )
    assert prim.perf.pf_tok_s == p0 and prim.perf.dec_tok_s_agg == a0

    with router.acquire(headers={"X-Strata-Session-Id": "solo-turn"}, estimated_tokens=1024) as l_s:
        router.observe_lease_perf(
            l_s, t_start=10.0, t_first=10.05, t_end=12.05,
            prompt_tokens=1024, cached_tokens=0, completion_tokens=560, active_slots=1,
        )
    assert abs(prim.perf.dec_tok_s_c1 - (0.8 * c0 + 0.2 * 280.0)) < 1e-3
    assert prim.perf.dec_tok_s_agg == a0


def test_tool_schema_image_url_no_false_vision_and_conv_sticky_active_pin_admission():
    from serve.agx.chbl_router import detect_vision_payload, estimate_prompt_tokens
    from serve.agx.gpustack_chbl_asgi import extract_routing_fields_zero_parse

    tools = [
        {
            "type": "function",
            "function": {
                "name": "vision_analyze",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image_url": {"type": "string"},
                        "prompt": {"type": "string"},
                    },
                    "required": ["image_url"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "image_gen",
                "parameters": {
                    "type": "object",
                    "properties": {"input_image": {"type": "string"}},
                },
            },
        },
    ]

    text_body = {
        "model": "qwen4",
        "tools": tools,
        "messages": [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": "Refactor module A."},
        ],
    }
    raw_text = json.dumps(text_body).encode("utf-8")

    # 1. Tool schemas containing `image_url` / `input_image` MUST NOT false-positive as vision
    # on either full-dict inspection or zero-parse raw byte scanning, nor inflate image token counts.
    assert detect_vision_payload(text_body) is False
    zp_text = extract_routing_fields_zero_parse(raw_text)
    assert zp_text is not None and zp_text["has_vision"] is False and zp_text["image_count"] == 0
    assert estimate_prompt_tokens(text_body) < 250

    # Real images (structured block or embedded data:image/ URI) MUST still trigger vision on both paths.
    real_vis = {
        "model": "qwen4",
        "tools": tools,
        "messages": [
            {"role": "system", "content": "You are a coding assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare with data:image/png;base64,AAAA"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                ],
            },
        ],
    }
    assert detect_vision_payload(real_vis) is True
    zp_vis = extract_routing_fields_zero_parse(json.dumps(real_vis).encode("utf-8"))
    assert zp_vis is not None and zp_vis["has_vision"] is True and zp_vis["image_count"] == 2

    # 2. Opt-in `first_user_turn_sticky` + `active_pin_window_s` splits 36 staggered sibling subagents
    # sharing identical `[system + tools]` (with zero session headers) cleanly across 24 primary + 12 secondary.
    now = [1000.0]
    router = CHBLRouter(
        [
            RouterBackend(
                node_id="primary-24",
                url="http://127.0.0.1:8096",
                slots=24,
                prefill_speed_factor=4.0,
                pf_tok_s=50000.0,
                dec_tok_s_agg=2500.0,
                dec_tok_s_c1=250.0,
                supports_vision=True,
            ),
            RouterBackend(
                node_id="secondary-12",
                url="http://127.0.0.1:8098",
                slots=12,
                prefill_speed_factor=1.0,
                pf_tok_s=8000.0,
                dec_tok_s_agg=770.0,
                dec_tok_s_c1=125.0,
                supports_vision=False,
            ),
        ],
        ect_enabled=True,
        vision_fast_tier=True,
        vision_reserve_slots=2,
        first_user_turn_sticky=True,
        active_pin_window_s=90.0,
        pin_ttl_s=3600.0,
        clock=lambda: now[0],
    )

    shared_sys = "You are a coding subagent. " * 20

    def _agent_t1(idx: int) -> dict:
        return {
            "model": "qwen4",
            "tools": tools,
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": f"Subagent task #{idx:02d}: implement component {idx}."},
            ],
        }

    active = {}
    pinned_node = {}
    skeys = set()
    pfxs = set()
    for i in range(1, 16):
        l = router.acquire({}, _agent_t1(i), estimated_tokens=4000)
        assert l.backend.node_id == "primary-24"
        assert l.decision.sticky_source == "conv_prefix_sha256"
        skeys.add(l.decision.sticky_key)
        pfxs.add(l.decision.prefix_sha256)
        pinned_node[i] = l.backend.node_id
        active[i] = l

    # 6 agents finish Turn 1 and pause on local tools (primary inflight drops 15 -> 9, recent_active_pins = 15).
    for i in range(1, 7):
        active.pop(i).release()

    now[0] += 5.0
    for i in range(16, 35):
        l = router.acquire({}, _agent_t1(i), estimated_tokens=8000)
        skeys.add(l.decision.sticky_key)
        pfxs.add(l.decision.prefix_sha256)
        pinned_node[i] = l.backend.node_id
        active[i] = l

    assert len(skeys) == 34 and len(pfxs) == 1
    assert sum(1 for n in pinned_node.values() if n == "primary-24") == 22
    assert sum(1 for n in pinned_node.values() if n == "secondary-12") == 12

    # Agents #35..#36 yield the 2-slot vision reserve for full 36/36 fleet capacity.
    for i in range(35, 37):
        l = router.acquire({}, _agent_t1(i), estimated_tokens=4000)
        assert l.backend.node_id == "primary-24"
        pinned_node[i] = l.backend.node_id
        active[i] = l

    for l in list(active.values()):
        l.release()
    active.clear()

    # Turn 2 of all 36 agents stays 100% pinned_warm on the exact Turn-1 node.
    now[0] += 10.0
    for i in range(1, 37):
        t2 = _agent_t1(i)
        t2["messages"].extend([
            {"role": "assistant", "content": f"Implemented component {i}."},
            {"role": "user", "content": "Add unit tests."},
        ])
        with router.acquire({}, t2, estimated_tokens=6000) as l2:
            assert l2.backend.node_id == pinned_node[i]
            assert l2.decision.reason == "pinned_warm"

    # Real vision request still excludes `supports_vision=False` secondary and lands on primary-24.
    with router.acquire({}, real_vis, estimated_tokens=2000) as lv:
        assert lv.backend.node_id == "primary-24"
        assert lv.decision.reason == "vision_fast_tier"

    # After `active_pin_window_s` expires (> 90s idle), next cold agent returns to primary-first.
    now[0] += 95.0
    with router.acquire({}, _agent_t1(99), estimated_tokens=4000) as l99:
        assert l99.backend.node_id == "primary-24"




