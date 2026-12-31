"""Unit tests for mixed-decode-safe swarm budget cap, sub-cohort guards & PP4 total-busy ranker."""

from __future__ import annotations

import collections
import io
import os
import queue
import sys
import threading
import time
import unittest
from pathlib import Path

try:
    import pytest
except ImportError:  # the minimal serving runtime check runs unittest with the runtime requirements only
    raise unittest.SkipTest("needs pytest (fixtures)")

_TERM_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _TERM_DIR.parent
if str(_TERM_DIR) not in sys.path:
    sys.path.insert(0, str(_TERM_DIR))

import serve.agx as agx_pkg  # noqa: E402
from serve.agx import badmit  # noqa: E402
import serve.server as server_mod  # noqa: E402


_ENV_KEYS = (
    "STRATA_BADMIT_MIXED_SWARM_CAP",
    "STRATA_PP4_GROUP_TOTAL_BUSY",
    "STRATA_QWEN4_PP4_GROUP_BALANCE",
    "STRATA_PP4_GROUP_BALANCE",
    "STRATA_BADMIT_SWARM_DECODE_CLAMP",
    "STRATA_BADMIT_SWARM_MIXED_BUDGET",
    "STRATA_BATCH_ADMIT",
    "STRATA_BATCH_ADMIT_WINDOW_MS",
    "STRATA_BATCH_ADMIT_MAX",
    "STRATA_BATCH_ADMIT_MAX_DELTA",
    "STRATA_CONTIG_SNAPSHOT_CLONE",
    "STRATA_CONTIG_SNAPSHOT_MIN_PREFIX",
    "STRATA_QWEN4_BADMIT_CONC_PREFILL",
    "STRATA_BADMIT_CONC_PREFILL",
    "STRATA_QWEN4_BADMIT_COLD_CAP",
    "STRATA_BADMIT_COLD_CAP",
    "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA",
    "STRATA_BADMIT_COLD_MAX_DELTA",
    "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET",
    "STRATA_BADMIT_COLD_COHORT_BUDGET",
    "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET",
    "STRATA_BADMIT_MIXED_COLD_BUDGET",
    "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS",
    "STRATA_BADMIT_COLD_COALESCE_INIT_MS",
    "STRATA_QWEN4_BADMIT_COLD_COALESCE_GAP_MS",
    "STRATA_BADMIT_COLD_COALESCE_GAP_MS",
    "STRATA_QWEN4_BADMIT_COLD_COALESCE_MAX_MS",
    "STRATA_BADMIT_COLD_COALESCE_MAX_MS",
    "STRATA_ADMIT_COHORT_AUTO_WIDTH",
    "STRATA_BADMIT_SUBCOHORT_STREAM",
    "STRATA_BADMIT_ZERO_WAIT_BYPASS",
    "STRATA_PF_PACKED_CONVEYOR",
)


@pytest.fixture(autouse=True)
def _restore_env():
    saved = {k: os.environ.get(k) for k in _ENV_KEYS}
    try:
        for k in _ENV_KEYS:
            os.environ.pop(k, None)
        agx_pkg.refresh_all_env_settings({})
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        agx_pkg.refresh_all_env_settings({})


def _make_fake_engine(batch: int = 24, slot_groups: int = 4, use_real_pick_slot: bool = False):
    eng = object.__new__(server_mod.StrataEngine)
    eng.batch = batch
    eng.gen = 1
    eng.info = {}
    eng.slot_busy = [False] * batch
    eng.slot_claims = set()
    eng.slot_releasing = set()
    eng.slot_held = [[] for _ in range(batch)]
    eng.slot_used = [0.0] * batch
    eng.slot_live = [None] * batch
    eng.slot_order = list(range(batch))
    eng.slot_group = [i % slot_groups for i in range(batch)]
    eng.slot_groups = slot_groups
    eng.slot_gs = 1
    eng.slot_q = [queue.Queue() for _ in range(batch)]
    eng.slot_cv = threading.Condition()
    eng.waiting = 0
    eng.admitting = 0
    eng.wait_lens = []
    eng.arrivals = collections.deque(maxlen=64)
    eng.ctl_epoch = 0
    eng.ctl = threading.Lock()
    eng.wlock = threading.Lock()
    eng.lines = queue.Queue()
    eng._admit_tickets = []
    eng._pre_admit = 0
    eng._ctl_owner = None
    eng._ctl_fifo_q = collections.deque()
    eng._slot_grammar_lock = threading.Lock()
    eng._slot_grammar_ctrls = {}
    eng._ctl_erred = False
    eng._ctl_mode = "batch"
    eng._ctl_result = None
    eng._yielded = None
    eng._last_done = None
    eng.last = {}
    eng.log = None
    eng.closing = False
    eng.starting = False
    eng.ended = False
    eng.OWN_SLOT_WAIT_S = 0.0
    eng.env = {}
    eng._tok_proxy = None
    eng.SLOT_PREFIX_MIN = 256
    eng.SIDE_REQUEST_MIN = 8192
    eng.SLOT0_PREFIX_MAX = 0
    eng.drafter_in_slot_zero = lambda: False

    stdin_buf = io.BytesIO()

    class _FakeStdin:
        def __init__(self, raw):
            self.buffer = raw

        def write(self, s: str):
            self.buffer.write(s.encode("utf-8"))
            return len(s)

        def flush(self):
            pass

    class _FakeProc:
        def __init__(self):
            self.stdin = _FakeStdin(stdin_buf)

        def poll(self):
            return None

    eng.proc = _FakeProc()
    eng._stdin_buf = stdin_buf
    eng.alive = lambda: not eng.ended
    eng._engine_nvme_flag = lambda _k, _d="0": False
    eng._release_base_singleflight = lambda *_a, **_kw: None
    eng._tier2_on_slot_overwrite = lambda *_a, **_kw: None
    eng._release_preslot = lambda *_a, **_kw: None
    eng._reap_orphan_slots = lambda: []
    eng._raise_if_fatal_gpu = lambda _line: None
    eng._raise_if_closed_under = lambda *_a, **_kw: None

    if not use_real_pick_slot:
        def _simple_pick_slot(_prompt, **_kw):
            for b in range(eng.batch):
                if not eng.slot_busy[b]:
                    return b
            return None

        eng.pick_slot = _simple_pick_slot
    return eng


def _configure_swarm_env(
    *,
    mixed_cap: str = "1",
    mixed_budget: int = 16384,
    cold_max_delta: int = 32768,
    window_ms: int = 0,
    auto_width: str = "0",
    swarm_clamp: str = "0",
):
    os.environ["STRATA_BATCH_ADMIT"] = "1"
    os.environ["STRATA_BATCH_ADMIT_WINDOW_MS"] = str(window_ms)
    os.environ["STRATA_BATCH_ADMIT_MAX"] = "16"
    os.environ["STRATA_BATCH_ADMIT_MAX_DELTA"] = "2048"
    os.environ["STRATA_CONTIG_SNAPSHOT_CLONE"] = "1"
    os.environ["STRATA_CONTIG_SNAPSHOT_MIN_PREFIX"] = "256"
    os.environ["STRATA_BADMIT_CONC_PREFILL"] = "1"
    os.environ["STRATA_BADMIT_COLD_CAP"] = "16"
    os.environ["STRATA_BADMIT_COLD_MAX_DELTA"] = str(cold_max_delta)
    os.environ["STRATA_BADMIT_COLD_COHORT_BUDGET"] = "65536"
    os.environ["STRATA_BADMIT_MIXED_COLD_BUDGET"] = str(mixed_budget)
    os.environ["STRATA_BADMIT_MIXED_SWARM_CAP"] = mixed_cap
    os.environ["STRATA_ADMIT_COHORT_AUTO_WIDTH"] = auto_width
    os.environ["STRATA_BADMIT_SWARM_DECODE_CLAMP"] = swarm_clamp
    agx_pkg.refresh_all_env_settings({})


def _make_swarm_tickets(n: int, prefix_len: int, suffix_len: int, *, base_ts: float | None = None):
    now = time.monotonic() if base_ts is None else base_ts
    shared = list(range(1, prefix_len + 1))
    tickets = []
    for idx in range(n):
        c = threading.Event()
        prompt = shared + [500000 + idx * (suffix_len + 64) + j for j in range(suffix_len)]
        entry = [len(prompt), now + idx * 0.0005, True, prompt, c, None]
        t = badmit.AdmitTicket(entry, c, prompt, len(prompt), "", f"swarm-{idx}", 64, 1)
        tickets.append(t)
    return tickets


def test_opt_in_cached_env_flags_default_off():
    agx_pkg.refresh_all_env_settings({})
    assert badmit._badmit_mixed_swarm_cap_on() is False
    assert badmit._pp4_group_total_busy_on() is False
    assert badmit._SERVER_NS["BADMIT_MIXED_SWARM_CAP"] is False
    assert badmit._SERVER_NS["PP4_GROUP_TOTAL_BUSY"] is False

    os.environ["STRATA_BADMIT_MIXED_SWARM_CAP"] = "1"
    os.environ["STRATA_PP4_GROUP_TOTAL_BUSY"] = "1"
    agx_pkg.refresh_all_env_settings({})
    assert badmit._badmit_mixed_swarm_cap_on() is True
    assert badmit._pp4_group_total_busy_on() is True
    assert badmit._SERVER_NS["BADMIT_MIXED_SWARM_CAP"] is True
    assert badmit._SERVER_NS["PP4_GROUP_TOTAL_BUSY"] is True


def test_mixed_swarm_cap_site1_wait_loop_stops_holding_at_mixed_budget():
    """Site 1: wait loop `eff_cold_budget_w` MUST NOT overwrite to 131K under active decode."""
    _configure_swarm_env(mixed_cap="1", mixed_budget=16384, window_ms=10)
    os.environ["STRATA_BADMIT_COLD_COALESCE_INIT_MS"] = "45"
    os.environ["STRATA_BADMIT_COLD_COALESCE_GAP_MS"] = "20"
    os.environ["STRATA_BADMIT_COLD_COALESCE_MAX_MS"] = "45"
    agx_pkg.refresh_all_env_settings({})

    eng = _make_fake_engine(batch=24)
    for s in range(6):
        eng.slot_busy[s] = True
        eng.slot_live[s] = {"state": "decoding", "prompt_tokens": 2048}
    # Force active_cold_burst condition if cold_full were False.
    eng.waiting = 4

    sent_records: list[list] = []

    def _fake_send(records):
        sent_records.append(list(records))
        for rec in records:
            slot = rec[0]
            eng.lines.put("DONE 0 1024 5.0 0.0 length 0 0 0 0 0 0 0 0.0 1024 0 chunk=4096 experts_streamed=0\n")
            eng.lines.put(f"BADM {slot} 1\n")

    eng._send_batch_admit = _fake_send
    # 3 tickets: leader=10000 + 2 peers x 4000 = 18000 >= mixed_cold_budget(16384),
    # so `cold_full` must be True immediately on iteration 0 instead of holding for `eff_max_ms`.
    tickets = _make_swarm_tickets(3, prefix_len=6000, suffix_len=4000)
    eng._admit_tickets.extend(tickets)

    t0 = time.monotonic()
    for _ in eng._admit_cohort(tickets[0], 1, eng.lines, {"handed": False}):
        pass
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    assert elapsed_ms < 25.0, f"Wait loop held past mixed_cold_budget ({elapsed_ms:.1f}ms)"
    assert len(sent_records) == 1
    assert len(sent_records[0]) == 2  # leader (10000) + 1 peer (4000) = 14000 <= 16384


def test_mixed_swarm_cap_site2_and_serial_fallback_for_over_32k_and_idle_131k_preserved():
    """Site 2 (`ticket_max_delta`) + serial fallback (`len(chosen) < 2`):
    - Under active decode: 4x40K swarm MUST NOT overwrite `ticket_max_delta` to 131K and MUST NOT
      launch a stop-the-world BADMIT cohort; leader routes cleanly to serial BGEN (no >32K starvation)
      while peers remain safely deferred instead of sneaking in with suffix-only deltas.
    - When idle (`active_decode_claim == 0`): full 131K coalescing admits all 4x40K together.
    """
    # 1) Active decode + cap ON -> NO BADMIT cohort; leader -> serial BGEN, peers deferred!
    _configure_swarm_env(mixed_cap="1", mixed_budget=16384, cold_max_delta=32768)
    eng = _make_fake_engine(batch=24)
    for s in range(8):
        eng.slot_busy[s] = True
        eng.slot_live[s] = {"state": "decoding", "prompt_tokens": 4096}
    sent_active: list[list] = []
    eng._send_batch_admit = lambda recs: sent_active.append(list(recs))

    tickets_active = _make_swarm_tickets(4, prefix_len=36000, suffix_len=4000)
    eng._admit_tickets.extend(tickets_active)
    for _ in eng._admit_cohort(tickets_active[0], 1, eng.lines, {"handed": False}):
        pass

    assert sent_active == [], "Oversized 4x40K swarm MUST NOT launch stop-the-world BADMIT under active decode"
    assert tickets_active[0].outcome == "serial", "Oversized >32K leader MUST route to concurrent BGEN without starving"
    assert tickets_active[0] not in eng._admit_tickets
    for peer in tickets_active[1:]:
        assert peer in eng._admit_tickets, "Peers must remain deferred rather than sneaking in without leader"
        assert peer.outcome is None
    assert len(eng.slot_claims) == 0

    # 2) Idle (`active_decode_claim == 0`) + cap ON -> full 131K coalescing preserved!
    eng_idle = _make_fake_engine(batch=24)
    sent_idle: list[list] = []

    def _fake_send_idle(recs):
        sent_idle.append(list(recs))
        for rec in recs:
            eng_idle.lines.put("DONE 0 40000 10.0 0.0 length 0 0 0 0 0 0 0 0.0 40000 0 chunk=4096 experts_streamed=0\n")
            eng_idle.lines.put(f"BADM {rec[0]} 1\n")

    eng_idle._send_batch_admit = _fake_send_idle
    tickets_idle = _make_swarm_tickets(4, prefix_len=36000, suffix_len=4000)
    eng_idle._admit_tickets.extend(tickets_idle)
    for _ in eng_idle._admit_cohort(tickets_idle[0], 1, eng_idle.lines, {"handed": False}):
        pass

    assert len(sent_idle) == 1
    assert len(sent_idle[0]) == 4, "Idle 4x40K swarm MUST preserve full 131K coalescing"


def test_mixed_swarm_cap_site3_claim_cap_peer_bypass_auto_width_and_serial_fallback():
    """Site 3: claim budget + `is_swarm_peer_t` bypass + `auto_width` + stacked `SWARM_DECODE_CLAMP=1`."""
    # Case A: 6-agent swarm (leader=10000, 5 peers x 4000) under active decode -> strictly <= 16384 (2 tickets)
    # even when BOTH STRATA_ADMIT_COHORT_AUTO_WIDTH=1 and STRATA_BADMIT_SWARM_DECODE_CLAMP=1 are on!
    _configure_swarm_env(
        mixed_cap="1",
        mixed_budget=16384,
        cold_max_delta=32768,
        auto_width="1",
        swarm_clamp="1",
    )
    eng = _make_fake_engine(batch=24)
    for s in range(6):
        eng.slot_busy[s] = True
        eng.slot_live[s] = {"state": "decoding", "prompt_tokens": 2048}

    sent_a: list[list] = []

    def _fake_send_a(recs):
        sent_a.append(list(recs))
        for rec in recs:
            eng.lines.put("DONE 0 1000 5.0 0.0 length 0 0 0 0 0 0 0 0.0 1000 0 chunk=4096 experts_streamed=0\n")
            eng.lines.put(f"BADM {rec[0]} 1\n")

    eng._send_batch_admit = _fake_send_a
    tickets_a = _make_swarm_tickets(6, prefix_len=6000, suffix_len=4000)
    eng._admit_tickets.extend(tickets_a)
    for _ in eng._admit_cohort(tickets_a[0], 1, eng.lines, {"handed": False}):
        pass

    assert len(sent_a) == 1
    assert len(sent_a[0]) == 2  # 10000 + 4000 = 14000 <= 16384; 3rd peer would be 18000 > 16384
    assert sum(1 for t in tickets_a if t.outcome == "cohort") == 2
    assert sum(1 for t in tickets_a if t in eng._admit_tickets and t.outcome is None) == 4

    # Case B: Leader=14000 + peers=4000 (14000+4000=18000 > 16384) -> len(chosen)==1 < 2 -> clean serial fallback!
    eng_b = _make_fake_engine(batch=24)
    for s in range(6):
        eng_b.slot_busy[s] = True
        eng_b.slot_live[s] = {"state": "decoding", "prompt_tokens": 2048}
    sent_b: list[list] = []
    eng_b._send_batch_admit = lambda recs: sent_b.append(list(recs))
    tickets_b = _make_swarm_tickets(4, prefix_len=10000, suffix_len=4000)
    eng_b._admit_tickets.extend(tickets_b)
    for _ in eng_b._admit_cohort(tickets_b[0], 1, eng_b.lines, {"handed": False}):
        pass

    assert sent_b == []
    assert tickets_b[0].outcome == "serial"
    assert tickets_b[0].slot is None
    assert len(eng_b.slot_claims) == 0
    assert all(p in eng_b._admit_tickets and p.outcome is None for p in tickets_b[1:])

    # Case C: Default OFF (mixed_cap=0, swarm_clamp=0) -> legacy behavior admits all 6 together.
    _configure_swarm_env(mixed_cap="0", mixed_budget=16384, cold_max_delta=32768)
    eng_c = _make_fake_engine(batch=24)
    for s in range(6):
        eng_c.slot_busy[s] = True
        eng_c.slot_live[s] = {"state": "decoding", "prompt_tokens": 2048}
    sent_c: list[list] = []

    def _fake_send_c(recs):
        sent_c.append(list(recs))
        for rec in recs:
            eng_c.lines.put("DONE 0 1000 5.0 0.0 length 0 0 0 0 0 0 0 0.0 1000 0 chunk=4096 experts_streamed=0\n")
            eng_c.lines.put(f"BADM {rec[0]} 1\n")

    eng_c._send_batch_admit = _fake_send_c
    tickets_c = _make_swarm_tickets(6, prefix_len=6000, suffix_len=4000)
    eng_c._admit_tickets.extend(tickets_c)
    for _ in eng_c._admit_cohort(tickets_c[0], 1, eng_c.lines, {"handed": False}):
        pass
    assert len(sent_c) == 1 and len(sent_c[0]) == 6


def test_drain_admit_outcomes_dispatches_interleaved_bt_when_mixed_swarm_cap_on():
    """Inter-leader `pump_interleave_fn()` emits `BT` lines during BADMIT even if SUBCOHORT_STREAM=0."""
    os.environ["STRATA_BADMIT_MIXED_SWARM_CAP"] = "1"
    os.environ["STRATA_BADMIT_SUBCOHORT_STREAM"] = "0"
    agx_pkg.refresh_all_env_settings({})

    eng = _make_fake_engine(batch=8)
    eng.slot_busy[0] = True
    eng.slot_busy[1] = True
    c1 = threading.Event()
    t1 = badmit.AdmitTicket(None, c1, [1, 2, 3], 3, "", "s1", 16, 1)
    t1.slot = 1

    eng.lines.put("BT 0 42 0\n")
    eng.lines.put("DONE 0 3 1.0 0.0 length 0 0 0 0 0 0 0 0.0 3 0 chunk=4096 experts_streamed=0\n")
    eng.lines.put("BADM 1 1\n")

    for _ in eng._drain_admit_outcomes([t1], 1, eng.lines, {"handed": False}):
        pass

    assert t1.outcome == "cohort"
    assert eng.slot_q[0].get_nowait() == "BT 0 42 0\n"


def test_pp4_group_total_busy_stops_clumping_for_short_and_long_and_ranks_heavy_in():
    """Item 3 (`STRATA_PP4_GROUP_TOTAL_BUSY=1`):
    Ranks PP4 groups by `(decoding_in + prefilling_in, heavy_in, ctx_tok)` on BOTH
    `eff_l_rem <= 2048` and `eff_l_rem > 2048` branches.
    """
    # 1) Short prompt (`eff_l_rem <= 2048`): legacy clumps into group 0 even with 3 prefilling slots;
    #    STRATA_PP4_GROUP_TOTAL_BUSY=1 spreads evenly across groups [0..3]!
    os.environ["STRATA_QWEN4_PP4_GROUP_BALANCE"] = "1"
    os.environ["STRATA_PP4_GROUP_TOTAL_BUSY"] = "0"
    agx_pkg.refresh_all_env_settings({})

    eng_off = _make_fake_engine(batch=24, slot_groups=4, use_real_pick_slot=True)
    # Group 0: 3 newly claimed/prefilling slots (0 decoding, ctx=0); Group 1: 1 decoding slot.
    for b in (0, 4, 8):
        eng_off.slot_busy[b] = True
        eng_off.slot_live[b] = None
    eng_off.slot_busy[1] = True
    eng_off.slot_live[1] = {"state": "decoding", "prompt_tokens": 4096, "generated": 16}

    # Short prompt on legacy: group 0 (0 dec, 0 ctx, 3 pf) ties on (0,0,0) vs groups 2 & 3,
    # Wait: if groups 2 & 3 also have 1 decoder each, legacy DUMPS into group 0 (making 4 in group 0!).
    for b in (2, 3):
        eng_off.slot_busy[b] = True
        eng_off.slot_live[b] = {"state": "decoding", "prompt_tokens": 4096, "generated": 16}
    picked_legacy_short = eng_off.pick_slot([10] * 512, l_rem=512)
    assert eng_off.slot_group[picked_legacy_short] == 0  # legacy clumped into group 0 (4th slot)!

    # Now enable STRATA_PP4_GROUP_TOTAL_BUSY=1: MUST pick group 1/2/3 (`total_busy=1`), NOT group 0 (`total_busy=3`)!
    os.environ["STRATA_PP4_GROUP_TOTAL_BUSY"] = "1"
    agx_pkg.refresh_all_env_settings({})
    picked_new_short = eng_off.pick_slot([10] * 512, l_rem=512)
    assert eng_off.slot_group[picked_new_short] in (1, 2, 3)

    # 2) Burst of 7 short admissions starting from [0, 1, 0, 0] -> exact [2, 2, 2, 2] balance!
    eng_burst = _make_fake_engine(batch=24, slot_groups=4, use_real_pick_slot=True)
    eng_burst.slot_busy[1] = True
    eng_burst.slot_live[1] = {"state": "decoding", "prompt_tokens": 2048, "generated": 8}
    for _ in range(7):
        s = eng_burst.pick_slot([20] * 512, l_rem=512)
        eng_burst.slot_busy[s] = True
        eng_burst.slot_live[s] = None  # newly claimed (prefilling)
    per_group = [sum(1 for b in range(24) if eng_burst.slot_busy[b] and eng_burst.slot_group[b] == g) for g in range(4)]
    assert per_group == [2, 2, 2, 2], f"Expected balanced [2,2,2,2], got {per_group}"

    # 3) Long prompt (`eff_l_rem > 2048`): group 0 has 3 prefilling (0 dec), group 1 has 1 decoding (0 pf),
    #    groups 2 & 3 have 2 decoding -> total_busy picks group 1 (total=1), NOT group 0 (total=3)!
    eng_long = _make_fake_engine(batch=24, slot_groups=4, use_real_pick_slot=True)
    for b in (0, 4, 8):
        eng_long.slot_busy[b] = True
        eng_long.slot_live[b] = {"state": "reading", "prompt_tokens": 8192}
    eng_long.slot_busy[1] = True
    eng_long.slot_live[1] = {"state": "decoding", "prompt_tokens": 4096, "generated": 32}
    for b in (2, 6, 3, 7):
        eng_long.slot_busy[b] = True
        eng_long.slot_live[b] = {"state": "decoding", "prompt_tokens": 4096, "generated": 32}

    picked_long = eng_long.pick_slot([30] * 8192, l_rem=8192)
    assert eng_long.slot_group[picked_long] == 1

    # 4) `heavy_in` (>= 32K) tie-breaker beats higher `ctx_tok` of non-heavy slots; `ctx_tok` breaks remaining ties!
    eng_heavy = _make_fake_engine(batch=24, slot_groups=4, use_real_pick_slot=True)
    # All 4 groups have total_busy == 2:
    # g0: 1 heavy (32768) + 1 tiny (512) -> heavy=1, ctx=33280
    eng_heavy.slot_busy[0] = True
    eng_heavy.slot_live[0] = {"state": "decoding", "prompt_tokens": 32768, "generated": 0}
    eng_heavy.slot_busy[4] = True
    eng_heavy.slot_live[4] = {"state": "decoding", "prompt_tokens": 512, "generated": 0}
    # g1: 2 medium (20000 each) -> heavy=0, ctx=40000
    eng_heavy.slot_busy[1] = True
    eng_heavy.slot_live[1] = {"state": "decoding", "prompt_tokens": 20000, "generated": 0}
    eng_heavy.slot_busy[5] = True
    eng_heavy.slot_live[5] = {"state": "decoding", "prompt_tokens": 20000, "generated": 0}
    # g2: 2 medium (10000 each) -> heavy=0, ctx=20000 (wins on heavy=0 AND lower ctx_tok!)
    eng_heavy.slot_busy[2] = True
    eng_heavy.slot_live[2] = {"state": "decoding", "prompt_tokens": 10000, "generated": 0}
    eng_heavy.slot_busy[6] = True
    eng_heavy.slot_live[6] = {"state": "decoding", "prompt_tokens": 10000, "generated": 0}
    # g3: 1 heavy (65536) + 1 tiny (512) -> heavy=1, ctx=66048
    eng_heavy.slot_busy[3] = True
    eng_heavy.slot_live[3] = {"state": "decoding", "prompt_tokens": 65536, "generated": 0}
    eng_heavy.slot_busy[7] = True
    eng_heavy.slot_live[7] = {"state": "decoding", "prompt_tokens": 512, "generated": 0}

    assert eng_heavy.slot_group[eng_heavy.pick_slot([40] * 512, l_rem=512)] == 2
    # Bump g2 to total_busy=3; now g1 (heavy=0, ctx=40000) MUST beat g0 (heavy=1, ctx=33280)!
    eng_heavy.slot_busy[10] = True
    eng_heavy.slot_live[10] = {"state": "reading", "prompt_tokens": 512}
    assert eng_heavy.slot_group[eng_heavy.pick_slot([40] * 512, l_rem=512)] == 1


def test_badmit_driver_inter_leader_pump_and_subcohort_guards_source_contract():
    """Verify `badmit_driver.hpp` guards inter-leader `pump_interleave_fn()` strictly with
    `!conc_green_active && !any_shared_kv_flag` AFTER `prev_omc0` restore, `drain_conveyor_agx()`,
    `refill_fn()`, and stream/MTP sync.
    """
    hdr = (_REPO_ROOT / "engine" / "include" / "strata" / "agx" / "badmit_driver.hpp").read_text(encoding="utf-8")

    assert "badmit_mixed_swarm_cap_agx()" in hdr
    assert "badmit_should_interleave_leader_pump_agx(" in hdr

    idx_prev_omc = hdr.index("last_pf.on_multi_chunk = std::move(prev_omc0);")
    idx_drain = hdr.index("sp.drain_conveyor_agx(", 0, idx_prev_omc)
    idx_refill = hdr.index("const bool rf_ok = refill_fn(rf_pfx);", idx_prev_omc)
    idx_guard = hdr.index(
        "if (!conc_green_active && !any_shared_kv_flag &&\n"
        "                        badmit_should_interleave_leader_pump_agx(",
        idx_refill,
    )
    idx_pump = hdr.index("pump_interleave_fn()", idx_guard)
    idx_subcohorts = hdr.index("const auto subcohorts = badmit_plan_subcohort_waves_agx(", idx_pump)

    assert idx_drain < idx_prev_omc < idx_refill < idx_guard < idx_pump < idx_subcohorts
    # Ensure stream + MTP syncs occur between refill_fn and the inter-leader pump call.
    between_refill_and_pump = hdr[idx_refill:idx_guard]
    assert "cudaStreamSynchronize(static_cast<cudaStream_t>(st_stream))" in between_refill_and_pump
    assert "cudaStreamSynchronize(m0->stream())" in between_refill_and_pump
