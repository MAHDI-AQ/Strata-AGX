"""Unit tests for BYIELD cost-gating (BADMIT/SLOT_READ-only + MAX_POS) and BADMIT cohort group balance."""

from __future__ import annotations

import collections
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

_TERM_DIR = Path(__file__).resolve().parent.parent.parent
if str(_TERM_DIR) not in sys.path:
    sys.path.insert(0, str(_TERM_DIR))

import serve.agx as agx_pkg  # noqa: E402
from serve.agx import badmit  # noqa: E402
import serve.server as server_mod  # noqa: E402


_ENV_KEYS = (
    "STRATA_BGEN_BYIELD_AGX",
    "STRATA_BGEN_BYIELD_COST_GATE",
    "STRATA_BGEN_BYIELD_MAX_POS",
    "STRATA_BGEN_BYIELD_MAX_READ",
    "STRATA_BGEN_BYIELD_MIN_READ",
    "STRATA_BGEN_BYIELD_MAX_YIELDS",
    "STRATA_ADMIT_MAX_WAIT_S",
    "STRATA_BADMIT_COHORT_GROUP_BALANCE",
    "STRATA_QWEN4_PP4_GROUP_BALANCE",
    "STRATA_PP4_GROUP_BALANCE",
    "STRATA_PP4_GROUP_TOTAL_BUSY",
    "STRATA_BATCH_ADMIT",
    "STRATA_BATCH_ADMIT_WINDOW_MS",
    "STRATA_BATCH_ADMIT_MAX",
    "STRATA_BATCH_ADMIT_MAX_DELTA",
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
    "STRATA_PARALLEL_SOLO",
    "STRATA_SLOT_READ",
)


@pytest.fixture(autouse=True)
def _restore_env():
    saved = {k: os.environ.get(k) for k in _ENV_KEYS}
    try:
        for k in _ENV_KEYS:
            os.environ.pop(k, None)
        os.environ["STRATA_PARALLEL_SOLO"] = "0"
        agx_pkg.refresh_all_env_settings({})
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        agx_pkg.refresh_all_env_settings({})


class _FakeRawStdin:
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def write(self, data) -> int:
        b = bytes(data)
        self._lines.append(b.decode("utf-8", errors="replace").strip())
        return len(b)

    def flush(self) -> None:
        pass


class _FakeTextStdin:
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines
        self.buffer = _FakeRawStdin(lines)

    def write(self, s: str) -> int:
        self._lines.append(s.strip())
        return len(s)

    def flush(self) -> None:
        pass


class _FakeLeaseRegistry:
    def __init__(self, leases: dict[str, int]) -> None:
        self._leases = dict(leases)

    def cleanup_expired(self) -> bool:
        return False

    def get_slot(self, session_id: str) -> int | None:
        return self._leases.get(session_id)

    def get_session_tier(self, session_id: str):
        return ("none", None)

    def get_leased_slots(self) -> dict[int, str]:
        return {slot: sid for sid, slot in self._leases.items()}

    def get_leased_slots_last_accessed(self) -> dict[int, float]:
        return {slot: 0.0 for slot in self._leases.values()}

    def demote_to_ram(self, _sid: str) -> None:
        pass


def _make_engine(batch: int = 24, slot_groups: int = 4, slot_read: bool = True):
    eng = object.__new__(server_mod.StrataEngine)
    eng.batch = batch
    eng.gen = 1
    eng.info = {"slot_read": 1} if slot_read else {}
    eng.slot_busy = [False] * batch
    eng.slot_claims = set()
    eng.slot_releasing = set()
    eng.slot_held = [[] for _ in range(batch)]
    eng.slot_prompt = [[] for _ in range(batch)]
    eng._slot_waiters = {}
    eng.slot_used = [0.0] * batch
    eng.slot_live = [None] * batch
    eng.slot_order = list(range(batch))
    eng.slot_group = [i % slot_groups for i in range(batch)]
    eng.slot_groups = slot_groups
    eng.slot_gs = 0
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
    eng.progress = None
    eng.progress_ms = 0
    eng.reused = 0
    eng.prefill_tok_s_mean = None
    eng.OWN_SLOT_WAIT_S = 0.0
    eng.YIELDS_MAX = 2
    eng.DRAIN_TIMEOUT_S = 5.0
    eng.QUARANTINE_S = 5.0
    eng.env = {}
    eng._tok_proxy = None
    eng.muse_engine = False
    eng.hy4_engine = False
    eng.inkling_engine = False
    eng.ling32_engine = False
    eng.nemochonk_engine = False
    eng.split_engine = False
    eng.q4s = False
    eng.TURN_ID = -1
    eng.SLOT_PREFIX_MIN = 256
    eng.SLOT0_PREFIX_MAX = 256
    eng.SIDE_REQUEST_MIN = 512

    sent: list[str] = []

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = _FakeTextStdin(sent)

        def poll(self):
            return None

    eng.proc = _FakeProc()
    eng._sent_lines = sent
    eng.alive = lambda: not eng.ended
    eng._engine_nvme_flag = lambda _k, _d="0": False
    eng._nvme_ipc_opts = lambda *_a, **_kw: ""
    eng._pre_admit_nvme = lambda *_a, **_kw: None
    eng._release_base_singleflight = lambda *_a, **_kw: None
    eng._tier2_on_slot_overwrite = lambda *_a, **_kw: None
    eng._release_preslot = lambda *_a, **_kw: None
    eng._reap_orphan_slots = lambda: []
    eng._raise_if_fatal_gpu = lambda _line: None
    eng._engine_died = lambda: server_mod.EngineDied("fake engine died")
    eng._turn_in_slot = lambda _prompt: False
    eng._apply_bdone = lambda _f: None
    eng._bdone_after_eos = lambda *_a, **_kw: None
    eng._release_slot_when_done = lambda *_a, **_kw: None
    eng.drafter_in_slot_zero = lambda: False
    eng._estimate_uncached_len = lambda prompt, session_id=None: len(prompt)
    return eng


# ---------------------------------------------------------------------------
# BYIELD cost-gate & MAX_POS tests
# ---------------------------------------------------------------------------

def test_byield_cost_gate_defaults_off_and_filters_bgen_pingpong():
    assert badmit._bgen_byield_cost_gate_on() is False
    assert badmit._bgen_byield_max_pos() == 0

    eng = _make_engine(batch=8, slot_groups=4, slot_read=True)
    now = time.monotonic()

    # Legacy OFF: a 32K waiter passes when rem=96K (causes BGEN<->BGEN ping-pong).
    ev_long = threading.Event()
    eng.wait_lens = [[32768, now, True, None, ev_long, None]]
    assert eng._shorter_waiting_delta_agx(96000, 32768) is True

    # Enable COST_GATE: default MAX_POS becomes 98304.
    os.environ["STRATA_BGEN_BYIELD_COST_GATE"] = "1"
    assert badmit._bgen_byield_max_pos() == 98304

    # 1. Long >16384 waiter on PP4 is rejected (no BGEN->BGEN ping-pong).
    assert eng._shorter_waiting_delta_agx(96000, 32768) is False

    # 2. Resumed/parked BGEN waiter (new=False, after_epoch set) is rejected even if short.
    ev_resumed = threading.Event()
    eng.wait_lens = [[4096, now, False, None, ev_resumed, 7]]
    assert eng._shorter_waiting_delta_agx(96000, 32768) is False

    # 3. BADMIT-ticket waiter <=16384 on PP4 is allowed when net-gain holds.
    ev_badmit = threading.Event()
    ev_badmit._strata_admit_ticket = badmit.AdmitTicket([], ev_badmit, [1] * 16384, 16384, "", None, 16, 1)
    eng.wait_lens = [[16384, now, True, None, ev_badmit, None]]
    assert eng._shorter_waiting_delta_agx(96000, 32768) is True

    # 4. On PP2 (slot_groups=2, 3090), cap is 8192: 16384 rejected, 8192 allowed.
    eng_pp2 = _make_engine(batch=12, slot_groups=2, slot_read=True)
    eng_pp2.wait_lens = [[16384, now, True, None, ev_badmit, None]]
    assert eng_pp2._shorter_waiting_delta_agx(96000, 32768) is False
    ev_pp2_ok = threading.Event()
    ev_pp2_ok._strata_admit_ticket = badmit.AdmitTicket([], ev_pp2_ok, [1] * 8192, 8192, "", None, 16, 1)
    eng_pp2.wait_lens = [[8192, now, True, None, ev_pp2_ok, None]]
    assert eng_pp2._shorter_waiting_delta_agx(96000, 32768) is True

    # 5. Non-BADMIT + non-SLOT_READ waiter (serial BGEN only) is rejected.
    eng_nosr = _make_engine(batch=8, slot_groups=4, slot_read=False)
    ev_serial = threading.Event()
    eng_nosr.wait_lens = [[2048, now, True, None, ev_serial, None]]
    assert eng_nosr._shorter_waiting_delta_agx(96000, 32768) is False
    # Serial-fallback ticket (outcome == "serial") without slot_read is also rejected.
    t_serial = badmit.AdmitTicket([], ev_serial, [1] * 2048, 2048, "", None, 16, 1)
    t_serial.outcome = "serial"
    ev_serial._strata_admit_ticket = t_serial
    assert eng_nosr._shorter_waiting_delta_agx(96000, 32768) is False


def test_byield_cost_gate_net_gain_and_starvation_fallback():
    os.environ["STRATA_BGEN_BYIELD_COST_GATE"] = "1"
    os.environ["STRATA_ADMIT_MAX_WAIT_S"] = "30"
    agx_pkg.refresh_all_env_settings({})

    eng = _make_engine(batch=8, slot_groups=4, slot_read=True)
    now = time.monotonic()

    # Near end of prompt: pos=84000 -> yield_cost_toks = 2048 + 84000//16 = 7298.
    # rem=12000: waiter=4096 requires 2*4096 + 7298 = 15490 > 12000 -> REJECTED!
    ev_mid = threading.Event()
    eng.wait_lens = [[4096, now, True, None, ev_mid, None]]
    assert eng._shorter_waiting_delta_agx(12000, 84000) is False

    # Tiny interactive waiter=512 requires 2*512 + 7298 = 8322 <= 12000 -> ALLOWED!
    ev_tiny = threading.Event()
    eng.wait_lens = [[512, now, True, None, ev_tiny, None]]
    assert eng._shorter_waiting_delta_agx(12000, 84000) is True

    # Starvation fallback intact: waiter aged >= 30s bypasses cap/cost-gate when length*2 <= rem.
    ev_starve = threading.Event()
    eng.wait_lens = [[24576, now - 35.0, True, None, ev_starve, None]]
    assert eng._shorter_waiting_delta_agx(60000, 64000) is True


def test_byield_max_pos_blocks_deep_position_yield_in_generate_batched():
    os.environ["STRATA_BGEN_BYIELD_AGX"] = "1"
    os.environ["STRATA_BGEN_BYIELD_COST_GATE"] = "1"
    os.environ["STRATA_BGEN_BYIELD_MAX_POS"] = "98304"
    agx_pkg.refresh_all_env_settings({})

    eng = _make_engine(batch=4, slot_groups=4, slot_read=True)
    prompt = list(range(1, 140001))
    cancel = threading.Event()
    eng.wait_lens.append([512, time.monotonic(), True, None, threading.Event(), None])
    eng.waiting = 1

    orig_take = eng._take_control

    def _wrapped_take(c, plen, after_epoch=None, new=False, **kw):
        if after_epoch is not None and c is cancel:
            with eng.slot_cv:
                eng.ctl_epoch += 1
                eng.slot_cv.notify_all()
        return (yield from orig_take(c, plen, after_epoch=after_epoch, new=new, **kw))

    eng._take_control = _wrapped_take
    gen = eng.generate_batched(prompt, 1, {}, cancel)

    # First PP at 65536 <= 98304 with rem=74464: MUST yield.
    eng.lines.put("PP 65536 140000 100.0 150000.0")
    assert next(gen) is None
    assert [l for l in eng._sent_lines if l.startswith("BYIELD ")] == ["BYIELD 0"]

    eng.lines.put("YIELDED 0 65536")
    eng.lines.put("DONE 65536 0 120.0 150000.0 cancel")
    eng.lines.put("BADM 0 0")

    # Resumes at 65536; next eligible PP lands at 100000 > 98304 -> MUST NOT yield!
    eng.lines.put("RESUME 65536")
    eng.lines.put("PP 100000 140000 200.0 150000.0")
    assert next(gen) is None
    assert [l for l in eng._sent_lines if l.startswith("BYIELD ")] == ["BYIELD 0"]

    eng.lines.put("T 99")
    eng.lines.put("DONE 74464 1 300.0 5.0 stop")
    eng.lines.put("BADM 0 0")
    assert [x for x in gen if x is not None] == [99]


# ---------------------------------------------------------------------------
# Cohort group balance tests
# ---------------------------------------------------------------------------

def _group_counts(eng, extra_slots: set[int] | None = None) -> list[int]:
    counts = [0] * eng.slot_groups
    for b in range(eng.batch):
        if eng.slot_busy[b] or (extra_slots and b in extra_slots):
            counts[eng.slot_group[b]] += 1
    return counts


def test_cohort_group_balance_fixes_pp4_2226_clumping_and_pp2_balance():
    # Setup PP4 (2, 2, 2, 0) live decoding distribution across 24 slots (6/group).
    def _setup_pp4():
        eng = _make_engine(batch=24, slot_groups=4, slot_read=True)
        for g in (0, 1, 2):
            for k in range(2):
                b = g + 4 * k
                eng.slot_busy[b] = True
                eng.slot_live[b] = {"state": "decoding", "prompt_tokens": 4096, "generated": 64}
        return eng

    # Legacy OFF with PP4_GROUP_BALANCE=1: all 6 short cohort arrivals clump into group 3 -> (2, 2, 2, 6)!
    os.environ["STRATA_QWEN4_PP4_GROUP_BALANCE"] = "1"
    os.environ["STRATA_BADMIT_COHORT_GROUP_BALANCE"] = "0"
    agx_pkg.refresh_all_env_settings({})
    eng_off = _setup_pp4()
    for i in range(6):
        s = eng_off.pick_slot([100 + i] * 512, l_rem=512)
        assert s is not None
        eng_off.slot_busy[s] = True
    assert _group_counts(eng_off) == [2, 2, 2, 6]

    # Enabled: passing cohort_claimed_slots balances (2, 2, 2, 0) + 6 -> (3, 3, 3, 3)!
    os.environ["STRATA_BADMIT_COHORT_GROUP_BALANCE"] = "1"
    agx_pkg.refresh_all_env_settings({})
    eng_on = _setup_pp4()
    claimed: set[int] = set()
    for i in range(6):
        s = eng_on.pick_slot([100 + i] * 512, l_rem=512, cohort_claimed_slots=claimed)
        assert s is not None
        claimed.add(s)
        eng_on.slot_busy[s] = True
    assert _group_counts(eng_on) == [3, 3, 3, 3]

    # Solo SLOT_READ (cohort_claimed_slots=None) preserves idle-group isolation onto group 3!
    eng_solo = _setup_pp4()
    s_solo = eng_solo.pick_slot([777] * 512, l_rem=512)
    assert s_solo is not None and eng_solo.slot_group[s_solo] == 3

    # PP2 (2x3090, slot_groups=2) works even when PP4_GROUP_BALANCE=0: (1, 0) + 3 -> (2, 2)!
    os.environ["STRATA_QWEN4_PP4_GROUP_BALANCE"] = "0"
    os.environ["STRATA_BADMIT_COHORT_GROUP_BALANCE"] = "1"
    agx_pkg.refresh_all_env_settings({})
    eng_pp2 = _make_engine(batch=12, slot_groups=2, slot_read=True)
    eng_pp2.slot_busy[0] = True
    eng_pp2.slot_live[0] = {"state": "decoding", "prompt_tokens": 4096, "generated": 32}
    claimed_pp2: set[int] = set()
    for i in range(3):
        s = eng_pp2.pick_slot([200 + i] * 512, l_rem=512, cohort_claimed_slots=claimed_pp2)
        assert s is not None
        claimed_pp2.add(s)
        eng_pp2.slot_busy[s] = True
    assert _group_counts(eng_pp2) == [2, 2]


def test_cohort_group_balance_keeps_session_lease_and_held_prefix_strictly_ahead():
    os.environ["STRATA_QWEN4_PP4_GROUP_BALANCE"] = "1"
    os.environ["STRATA_BADMIT_COHORT_GROUP_BALANCE"] = "1"
    agx_pkg.refresh_all_env_settings({})

    eng = _make_engine(batch=16, slot_groups=4, slot_read=True)
    # Make group 0 heavy (2 decoding slots: 0, 4) while groups 1,2,3 are completely empty.
    for b in (0, 4):
        eng.slot_busy[b] = True
        eng.slot_live[b] = {"state": "decoding", "prompt_tokens": 8192, "generated": 64}

    # Slot 8 (in heavy group 0) is leased to "sess-sticky".
    eng.session_leases = _FakeLeaseRegistry({"sess-sticky": 8})
    claimed: set[int] = {0, 4}
    picked_lease = eng.pick_slot([5] * 512, session_id="sess-sticky", l_rem=512, cohort_claimed_slots=claimed)
    assert picked_lease == 8

    # Slot 12 (also in heavy group 0) holds a 512-token prefix (>= SLOT_PREFIX_MIN=256).
    prefix = list(range(1000, 1512))
    eng.slot_held[12] = list(prefix)
    picked_pfx = eng.pick_slot(prefix + [9999] * 64, l_rem=64, cohort_claimed_slots=claimed)
    assert picked_pfx == 12


def test_cohort_claim_end_to_end_balances_and_rolls_back_on_failure():
    os.environ["STRATA_BATCH_ADMIT"] = "1"
    os.environ["STRATA_BATCH_ADMIT_WINDOW_MS"] = "0"
    os.environ["STRATA_BATCH_ADMIT_MAX"] = "8"
    os.environ["STRATA_BATCH_ADMIT_MAX_DELTA"] = "4096"
    os.environ["STRATA_QWEN4_PP4_GROUP_BALANCE"] = "1"
    os.environ["STRATA_BADMIT_COHORT_GROUP_BALANCE"] = "1"
    agx_pkg.refresh_all_env_settings({})

    # 1. End-to-end _try_cohort_claim with (2, 2, 2, 0) + 1 oversized rejected ticket + 6 short tickets:
    #    The rejected ticket MUST NOT pollute projected decoding_in[g], and the 6 admitted tickets
    #    MUST balance cleanly to (3, 3, 3, 3).
    eng = _make_engine(batch=24, slot_groups=4, slot_read=True)
    for g in (0, 1, 2):
        for k in range(2):
            b = g + 4 * k
            eng.slot_busy[b] = True
            eng.slot_live[b] = {"state": "decoding", "prompt_tokens": 2048, "generated": 32}

    now = time.monotonic()
    # Ticket 0 passes outer `eff` check via optimistic estimate (256), calls `pick_slot` inside
    # `_try_claim_ticket` (which picks group 3), and THEN gets rejected inside `_try_claim_ticket`
    # because actual `delta_t == 50000 > ticket_max_delta`! Its rejected pick MUST NOT pollute
    # projected `decoding_in[3]`, so the 6 valid tickets balance cleanly to (3, 3, 3, 3).
    ev_big = threading.Event()
    big_prompt = [9] * 50000
    t_big = badmit.AdmitTicket([256, now - 0.1, True, big_prompt, ev_big, None], ev_big, big_prompt, 256, "", None, 16, 1)
    eng._estimate_uncached_len = lambda prompt, session_id=None: 256 if len(prompt) == 50000 else len(prompt)
    eng._admit_tickets.append(t_big)

    short_tickets = []
    for i in range(6):
        ev = threading.Event()
        p = [100 + i] * 256
        t = badmit.AdmitTicket([256, now + 0.001 * i, True, p, ev, None], ev, p, 256, "", None, 16, 1)
        eng._admit_tickets.append(t)
        short_tickets.append(t)

    sent_records: list[list] = []

    def _fake_send(records):
        sent_records.append(list(records))
        for rec in records:
            slot = rec[0]
            eng.lines.put("DONE 0 256 2.0 0.0 length 0 0 0 0 0 0 0 0.0 256 0 chunk=256 experts_streamed=0\n")
            eng.lines.put(f"BADM {slot} 1\n")

    eng._send_batch_admit = _fake_send
    eng._raise_if_closed_under = lambda *_a, **_kw: None
    for _ in eng._admit_cohort(short_tickets[0], 1, eng.lines, {"handed": False}):
        pass
    assert len(sent_records) == 1
    assert len(sent_records[0]) == 6
    assert _group_counts(eng) == [3, 3, 3, 3]

    # 2. Cohort with only 1 eligible ticket rolls back slot_busy and slot_claims completely.
    eng2 = _make_engine(batch=8, slot_groups=4, slot_read=True)
    eng2._raise_if_closed_under = lambda *_a, **_kw: None
    sent2: list[list] = []
    eng2._send_batch_admit = lambda recs: sent2.append(list(recs))
    ev1 = threading.Event()
    p1 = [42] * 256
    t1 = badmit.AdmitTicket([256, now, True, p1, ev1, None], ev1, p1, 256, "", None, 16, 1)
    ev2 = threading.Event()
    p2 = [99] * 50000
    t2 = badmit.AdmitTicket([50000, now, True, p2, ev2, None], ev2, p2, 50000, "", None, 16, 1)
    eng2._admit_tickets = [t1, t2]
    for _ in eng2._admit_cohort(t1, 1, eng2.lines, {"handed": False}):
        pass
    assert sent2 == []
    assert not any(eng2.slot_busy)
    assert len(eng2.slot_claims) == 0
    assert t1.slot is None
    assert t1.outcome == "serial"
