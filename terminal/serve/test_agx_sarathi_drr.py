"""Unit tests for DRR/Sarathi: Continuation Immunity, Swarm Decode Clamp, DRR/HRRN Aging & Packed Conveyor Telemetry."""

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
    raise unittest.SkipTest("needs pytest (fixtures and approx)")

_TERM_DIR = Path(__file__).resolve().parent.parent
if str(_TERM_DIR) not in sys.path:
    sys.path.insert(0, str(_TERM_DIR))

import serve.agx as agx_pkg  # noqa: E402
from serve.agx import badmit  # noqa: E402
import serve.server as server_mod  # noqa: E402


_SARATHI_DRR_ENV_KEYS = (
    "STRATA_ADMIT_CONT_IMMUNITY",
    "STRATA_BADMIT_SWARM_DECODE_CLAMP",
    "STRATA_BADMIT_SWARM_MIXED_BUDGET",
    "STRATA_ADMIT_DRR_AGING",
    "STRATA_ADMIT_DRR_QUANTUM_TOKS",
    "STRATA_ADMIT_SHORT_FIRST",
    "STRATA_ADMIT_MAX_WAIT_S",
    "STRATA_ADMIT_FIFO",
    "STRATA_BATCH_ADMIT",
    "STRATA_BATCH_ADMIT_WINDOW_MS",
    "STRATA_BATCH_ADMIT_MAX",
    "STRATA_BATCH_ADMIT_MAX_DELTA",
    "STRATA_CONTIG_SNAPSHOT_CLONE",
    "STRATA_CONTIG_SNAPSHOT_MIN_PREFIX",
    "STRATA_QWEN4_BADMIT_CONC_PREFILL",
    "STRATA_BADMIT_CONC_PREFILL",
    "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET",
    "STRATA_BADMIT_MIXED_COLD_BUDGET",
    "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET",
    "STRATA_BADMIT_COLD_COHORT_BUDGET",
    "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA",
    "STRATA_BADMIT_COLD_MAX_DELTA",
    "STRATA_BADMIT_COLD_CAP",
    "STRATA_BADMIT_ZERO_WAIT_BYPASS",
    "STRATA_PF_PACKED_CONVEYOR",
    "STRATA_SARATHI_PF_QUANTUM",
    "STRATA_SCHED_FAIR_MAX_COLD",
    "STRATA_QWEN4_SCHED_HRRN_LREM",
    "STRATA_ADMIT_COHORT_AUTO_WIDTH",
    "STRATA_BADMIT_SUBCOHORT_STREAM",
)


@pytest.fixture(autouse=True)
def _restore_env():
    saved = {k: os.environ.get(k) for k in _SARATHI_DRR_ENV_KEYS}
    try:
        for k in _SARATHI_DRR_ENV_KEYS:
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


def _make_fake_engine(batch: int = 24):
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
    eng.slot_group = [i % 4 for i in range(batch)]
    eng.slot_groups = 4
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

    def _simple_pick_slot(_prompt, **_kw):
        for b in range(eng.batch):
            if not eng.slot_busy[b]:
                return b
        return None

    eng.pick_slot = _simple_pick_slot
    return eng


def test_continuation_immunity_off_by_default_and_on_prioritizes_pass2():
    eng = _make_fake_engine()
    os.environ["STRATA_ADMIT_SHORT_FIRST"] = "2048"
    os.environ["STRATA_ADMIT_MAX_WAIT_S"] = "30.0"
    agx_pkg.refresh_all_env_settings({})

    now = time.monotonic()
    c_long = threading.Event()
    c_long._strata_req_start_monotonic = now - 12.0
    c_long._strata_is_continuation = True
    c_long._strata_continuation_ts = now - 12.0

    c_short = threading.Event()
    c_short._strata_req_start_monotonic = now - 0.1
    c_short._strata_is_continuation = False

    e_long = [16384, now - 12.0, True, [1] * 16384, c_long, None]
    e_short = [512, now - 0.1, True, [2] * 512, c_short, None]
    eng.wait_lens = [e_long, e_short]

    # Default OFF (0): ADMIT_SHORT_FIRST picks short request ahead of 16K continuation (<30s cliff).
    assert badmit._admit_cont_immunity_on() is False
    assert eng._admit_next() is e_short
    assert eng._entry_priority_rank(e_long) == 1

    # Opt-in ON (1): Pass-2 continuation gets priority class 0 and beats short stream immediately.
    os.environ["STRATA_ADMIT_CONT_IMMUNITY"] = "1"
    agx_pkg.refresh_all_env_settings({})
    assert badmit._admit_cont_immunity_on() is True
    assert eng._entry_priority_rank(e_long) == 0
    assert eng._admit_next() is e_long
    assert eng._admit_next_fifo([e_short, e_long]) is e_long

    # Arrival timestamp preservation helper never loses original Pass-1 req_start_monotonic.
    preserved = badmit._continuation_arrival(c_long, now)
    assert abs(preserved - (now - 12.0)) < 1e-6


def test_swarm_decode_clamp_preserves_idle_and_clamps_under_active_decode():
    shared_prefix = list(range(1, 5001))  # 5000-token shared swarm prefix

    def _run_cohort(
        active_decoders: int,
        clamp_flag: str,
        mixed_budget: int = 8192,
        prefix_tokens: list[int] | None = None,
        tail_len: int = 3500,
    ) -> int:
        os.environ["STRATA_BATCH_ADMIT"] = "1"
        os.environ["STRATA_BATCH_ADMIT_WINDOW_MS"] = "0"
        os.environ["STRATA_BATCH_ADMIT_MAX"] = "16"
        os.environ["STRATA_BATCH_ADMIT_MAX_DELTA"] = "2048"
        os.environ["STRATA_CONTIG_SNAPSHOT_CLONE"] = "1"
        os.environ["STRATA_CONTIG_SNAPSHOT_MIN_PREFIX"] = "256"
        os.environ["STRATA_BADMIT_CONC_PREFILL"] = "1"
        os.environ["STRATA_BADMIT_COLD_MAX_DELTA"] = "16384"
        os.environ["STRATA_BADMIT_COLD_COHORT_BUDGET"] = "65536"
        os.environ["STRATA_BADMIT_MIXED_COLD_BUDGET"] = str(mixed_budget)
        os.environ["STRATA_BADMIT_SWARM_DECODE_CLAMP"] = clamp_flag
        agx_pkg.refresh_all_env_settings({})

        eng = _make_fake_engine(batch=24)
        for s in range(active_decoders):
            eng.slot_busy[s] = True
            eng.slot_live[s] = {"state": "decoding", "prompt_tokens": 2048}

        sent_counts: list[int] = []

        def _fake_send(records):
            sent_counts.append(len(records))
            for rec in records:
                slot = rec[0]
                eng.lines.put("DONE 0 1024 10.0 0.0 length 0 0 0 0 0 0 0 0.0 1024 0 chunk=4096 experts_streamed=0\n")
                eng.lines.put(f"BADM {slot} 1\n")

        eng._send_batch_admit = _fake_send

        pfx = shared_prefix if prefix_tokens is None else prefix_tokens
        now = time.monotonic()
        tickets = []
        for idx in range(4):
            c = threading.Event()
            prompt = pfx + [100000 + idx * (tail_len + 100) + j for j in range(tail_len)]
            entry = [len(prompt), now + idx * 0.001, True, prompt, c, None]
            t = badmit.AdmitTicket(entry, c, prompt, len(prompt), "", f"sess-{idx}", 64, 1)
            eng._admit_tickets.append(t)
            tickets.append(t)

        for _ in eng._admit_cohort(tickets[0], 1, eng.lines, {"handed": False}):
            pass
        if not sent_counts:
            return 1
        return sent_counts[0]

    # Idle (active_decode_claim == 0): full 4-agent swarm cluster admits together even with clamp ON (BASECLONE_4WAY safe).
    assert _run_cohort(active_decoders=0, clamp_flag="1", mixed_budget=8192) == 4
    # Active decoders + clamp OFF (default 0): legacy override blows budget to 19000+4096 and admits all 4.
    assert _run_cohort(active_decoders=6, clamp_flag="0", mixed_budget=8192) == 4
    # DRR/Sarathi routing Fix 3: Active decoders + clamp ON (1) with tight 8192 mixed budget MUST preserve
    # ContigSnapshotClone multicast (leader 8500 + 1 peer 3500 = 2, NEVER dropping to len==1 serial BGEN!)
    # while clamping the remaining 2 peers for the next wave.
    assert _run_cohort(active_decoders=6, clamp_flag="1", mixed_budget=8192) == 2
    # Active decoders + clamp ON (1) with 16384 mixed budget: leader (8500) + 2 peers (7000) = 15500 -> 3!
    assert _run_cohort(active_decoders=6, clamp_flag="1", mixed_budget=16384) == 3
    # Huge 32K shared prefix + 1024 unique tail under active decode: still preserves multicast pair (len==2), NEVER serial BGEN!
    big_pfx = list(range(1, 32769))
    assert _run_cohort(active_decoders=6, clamp_flag="1", mixed_budget=8192, prefix_tokens=big_pfx, tail_len=1024) == 2
    # Multi-GPU serving compat: STRATA_ADMIT_COHORT_AUTO_WIDTH=1 MUST NOT defeat swarm decode clamp!
    os.environ["STRATA_ADMIT_COHORT_AUTO_WIDTH"] = "1"
    assert _run_cohort(active_decoders=6, clamp_flag="1", mixed_budget=8192) == 2


def test_aged_interactive_priority_beats_swarm_cluster_without_splitting_multicast():
    os.environ["STRATA_BATCH_ADMIT"] = "1"
    os.environ["STRATA_BATCH_ADMIT_WINDOW_MS"] = "0"
    os.environ["STRATA_BATCH_ADMIT_MAX"] = "16"
    os.environ["STRATA_BATCH_ADMIT_MAX_DELTA"] = "2048"
    os.environ["STRATA_CONTIG_SNAPSHOT_CLONE"] = "1"
    os.environ["STRATA_CONTIG_SNAPSHOT_MIN_PREFIX"] = "256"
    os.environ["STRATA_BADMIT_CONC_PREFILL"] = "1"
    os.environ["STRATA_BADMIT_COLD_MAX_DELTA"] = "16384"
    os.environ["STRATA_BADMIT_COLD_COHORT_BUDGET"] = "65536"
    os.environ["STRATA_BADMIT_MIXED_COLD_BUDGET"] = "8192"
    os.environ["STRATA_BADMIT_SWARM_DECODE_CLAMP"] = "1"
    os.environ["STRATA_ADMIT_MAX_WAIT_S"] = "3.0"
    agx_pkg.refresh_all_env_settings({})

    eng = _make_fake_engine(batch=24)
    for s in range(4):
        eng.slot_busy[s] = True
        eng.slot_live[s] = {"state": "decoding", "prompt_tokens": 2048}

    sent_records: list[list] = []

    def _fake_send(records):
        sent_records.append(list(records))
        for rec in records:
            slot = rec[0]
            eng.lines.put("DONE 0 1024 10.0 0.0 length 0 0 0 0 0 0 0 0.0 1024 0 chunk=4096 experts_streamed=0\n")
            eng.lines.put(f"BADM {slot} 1\n")

    eng._send_batch_admit = _fake_send

    now = time.monotonic()
    shared_prefix = list(range(1, 5001))
    swarm_tickets = []
    for idx in range(4):
        c = threading.Event()
        prompt = shared_prefix + [200000 + idx * 4000 + j for j in range(3500)]
        entry = [len(prompt), now - 0.1 + idx * 0.001, True, prompt, c, None]
        t = badmit.AdmitTicket(entry, c, prompt, len(prompt), "", f"swarm-{idx}", 64, 1)
        eng._admit_tickets.append(t)
        swarm_tickets.append(t)

    # Aged interactive ticket (waited 4.0s >= 3.0s) arrives alongside fresh 4-agent swarm.
    c_aged = threading.Event()
    p_aged = [900000 + j for j in range(512)]
    e_aged = [len(p_aged), now - 4.0, True, p_aged, c_aged, None]
    t_aged = badmit.AdmitTicket(e_aged, c_aged, p_aged, len(p_aged), "", "interactive-aged", 64, 1)
    eng._admit_tickets.append(t_aged)

    for _ in eng._admit_cohort(swarm_tickets[0], 1, eng.lines, {"handed": False}):
        pass

    # Aged interactive ticket MUST win immediate admission (not starved behind swarm),
    # and all 4 swarm tickets MUST remain intact together in `_admit_tickets` for multicast!
    assert t_aged.outcome == "serial"
    assert all(st in eng._admit_tickets for st in swarm_tickets)
    assert all(st.outcome is None for st in swarm_tickets)


def test_sarathi_drr_short_first_4608_default_and_override():
    # Default OFF when DRR/Sarathi flags are off and STRATA_ADMIT_SHORT_FIRST is unset.
    agx_pkg.refresh_all_env_settings({})
    assert badmit._SERVER_NS["ADMIT_SHORT_FIRST"] == 0
    assert badmit._admit_short_first_eff() == 0

    # When DRR/Sarathi is enabled and STRATA_ADMIT_SHORT_FIRST is unset -> defaults to 4608
    # so 4K interactive prompts (4096 tokens) stay in the SHORT bucket ahead of 16K LONG prompts!
    os.environ["STRATA_ADMIT_DRR_AGING"] = "1"
    agx_pkg.refresh_all_env_settings({})
    assert badmit._SERVER_NS["ADMIT_SHORT_FIRST"] == 4608
    assert badmit._admit_short_first_eff() == 4608

    eng = _make_fake_engine()
    now = time.monotonic()
    e_long = [16384, now - 0.5, True, [1] * 16384, threading.Event(), None]
    e_4k = [4096, now - 0.1, True, [2] * 4096, threading.Event(), None]
    eng.wait_lens = [e_long, e_4k]
    assert eng._admit_next() is e_4k
    assert eng._entry_is_heavy(e_4k) is False
    assert eng._entry_is_heavy(e_long) is True

    # Explicit override (e.g., 2048 or 0) is always respected.
    os.environ["STRATA_ADMIT_SHORT_FIRST"] = "2048"
    agx_pkg.refresh_all_env_settings({})
    assert badmit._SERVER_NS["ADMIT_SHORT_FIRST"] == 2048
    assert badmit._admit_short_first_eff() == 2048

    os.environ["STRATA_ADMIT_SHORT_FIRST"] = "0"
    agx_pkg.refresh_all_env_settings({})
    assert badmit._SERVER_NS["ADMIT_SHORT_FIRST"] == 0
    assert badmit._admit_short_first_eff() == 0


def test_drr_hrrn_aging_and_tunable_max_wait():
    eng = _make_fake_engine()
    os.environ["STRATA_ADMIT_SHORT_FIRST"] = "2048"
    os.environ["STRATA_ADMIT_MAX_WAIT_S"] = "3.0"
    os.environ["STRATA_ADMIT_DRR_AGING"] = "1"
    os.environ["STRATA_ADMIT_DRR_QUANTUM_TOKS"] = "4096"
    agx_pkg.refresh_all_env_settings({})

    now = time.monotonic()
    c_long = threading.Event()
    c_short = threading.Event()
    e_long = [8192, now - 0.5, True, [1] * 8192, c_long, None]
    e_short = [512, now - 0.1, True, [2] * 512, c_short, None]
    eng.wait_lens = [e_long, e_short]

    # Initially deficit == 0, long only waited 0.5s < 3.0s -> short goes first.
    assert eng._admit_next() is e_short

    # Admit two short requests while long waits -> DRR deficit grows 0 -> 4096 -> 8192 (>= 8192)!
    eng._record_admit_drr_deficit_locked(e_short, eng.wait_lens)
    assert eng._agx_drr_long_deficit == 4096
    eng._record_admit_drr_deficit_locked(e_short, eng.wait_lens)
    assert eng._agx_drr_long_deficit == 8192
    assert eng._admit_next() is e_long

    # Admitting the long request spends its deficit cleanly.
    eng._record_admit_drr_deficit_locked(e_long, eng.wait_lens)
    assert eng._agx_drr_long_deficit == 0

    # Hard ceiling rescue via dynamically tuned STRATA_ADMIT_MAX_WAIT_S=2.5 (without even needing deficit!).
    os.environ["STRATA_ADMIT_MAX_WAIT_S"] = "2.5"
    e_aged_long = [16384, now - 2.6, True, [3] * 16384, threading.Event(), None]
    eng.wait_lens = [e_aged_long, e_short]
    assert badmit._admit_max_wait_s_eff() == pytest.approx(2.5)
    assert eng._admit_next() is e_aged_long


def test_packed_conveyor_telemetry_done_parse_and_stats():
    eng = _make_fake_engine()
    assert eng.get_packed_conveyor_stats() is None

    done_line = (
        "DONE 0 4096 120.5 0.0 length 0 0 0 0 0 0 0 0.0 4096 0 chunk=4096 experts_streamed=0 "
        "packed_conv_hits=7 packed_conv_attempts=10 packed_conv_dm16=2 packed_conv_alias=1 "
        "packed_conv_taps=0 packed_conv_other=0 sarathi_yields=4"
    )
    eng._parse_done(done_line)
    stats = eng.get_packed_conveyor_stats()
    assert stats is not None
    assert stats["hits"] == 7
    assert stats["attempts"] == 10
    assert stats["hit_rate"] == pytest.approx(0.7)
    assert stats["decline_dm16"] == 2
    assert stats["decline_alias"] == 1
    assert stats["decline_taps"] == 0
    assert stats["sarathi_yields"] == 4


def test_v158_v159_guardrail_focused_recovery_prompt_untouched():
    src = Path(server_mod.__file__).read_text(encoding="utf-8")
    assert "recover_prompt = focused_recovery_prompt(self.tok, ids, raw_ids)" in src
    assert "len(ids) >= 16384" not in src


def test_r2_cpp_invariants_phase1_leader_lends_experts_and_no_yield_in_park_or_ckpt():
    repo_root = Path(__file__).resolve().parents[2]
    badmit_drv = (repo_root / "engine" / "include" / "strata" / "agx" / "badmit_driver.hpp").read_text(
        encoding="utf-8"
    )
    gen_cpp = (repo_root / "engine" / "src" / "program" / "generate.cpp").read_text(encoding="utf-8")

    # Fix 1 & 4: ScopedSarathiYieldHookAgx armed strictly around Phase-1 leader prefill (after
    # park_slot_fn and checkpoint_restore_fn) AND routing pfx_seg through prefill_run_conveyor_pp4_agx.
    park_pos = badmit_drv.index("park_slot_fn(b);")
    ckpt1_pos = badmit_drv.index("!checkpoint_restore_fn(ck_part, *bslot_ss[k][static_cast<size_t>(b0)])")
    leader_guard_pos = badmit_drv.index("ScopedSarathiYieldHookAgx leader_sarathi_guard(")
    leader_conv_pos = badmit_drv.index(
        "prefill_run_conveyor_pp4_agx(\n                                sp, static_cast<int>(bslot_ss.size()), pfx_seg"
    )
    ckpt2_pos = badmit_drv.index("!checkpoint_restore_fn(ck_part, *bslot_ss[k][static_cast<size_t>(b)])")
    sc_guard_pos = badmit_drv.index("ScopedSarathiYieldHookAgx sarathi_guard(")
    assert park_pos < ckpt1_pos < leader_guard_pos < leader_conv_pos < ckpt2_pos < sc_guard_pos

    # Fix 2: generate.cpp fixes lends_experts with any_pf_part_active & gates agx_bgen_py_override on sub_piece > 0.
    assert "py_rs.lends_experts = !o.no_prefill_borrow && any_pf_part_active;" in gen_cpp
    assert "ov_rs.lends_experts = !o.no_prefill_borrow && any_pf_part_active;" in gen_cpp
    assert "agx_bgen_py_override = (pyr::sub_piece(ov_rs) > 0);" in gen_cpp


def test_r6_drr_heavy_warm_turn_ctx_ms_and_cohort_deficit_and_ticket_can_lead():
    eng = _make_fake_engine(batch=24)
    os.environ["STRATA_ADMIT_DRR_AGING"] = "1"
    os.environ["STRATA_ADMIT_CONT_IMMUNITY"] = "1"
    os.environ["STRATA_ADMIT_DRR_QUANTUM_TOKS"] = "4096"
    os.environ["STRATA_ADMIT_MAX_WAIT_S"] = "5.0"
    os.environ["STRATA_BATCH_ADMIT"] = "1"
    os.environ["STRATA_BATCH_ADMIT_WINDOW_MS"] = "0"
    os.environ["STRATA_BATCH_ADMIT_MAX"] = "8"
    os.environ["STRATA_BATCH_ADMIT_MAX_DELTA"] = "2048"
    agx_pkg.refresh_all_env_settings({})

    now = time.monotonic()
    # Warm 131K heavy turn with small delta (l_rem=1092 <= 4608) MUST still classify as is_long=True
    # and include ctx_ms = len(prompt)/500.0 so short 300-tok interactive turns win bucket 1!
    p_heavy = [1] * 131072
    p_short = [2] * 300
    k_heavy = eng._drr_hrrn_priority_key(
        1092, now - 0.5, now, True, 5.0, 0, 4608, prompt_len=len(p_heavy), force_long=True
    )
    k_short = eng._drr_hrrn_priority_key(
        300, now - 0.1, now, True, 5.0, 0, 4608, prompt_len=len(p_short), force_long=False
    )
    assert k_short[1] == 1 and k_heavy[1] == 2
    assert k_short < k_heavy

    # Also verify ctx_ms slows HRRN growth for huge contexts even inside the same bucket.
    k_ctx_big = eng._drr_hrrn_priority_key(
        256, now - 0.5, now, False, 5.0, 0, 4608, prompt_len=131072, force_long=False
    )
    k_ctx_small = eng._drr_hrrn_priority_key(
        256, now - 0.5, now, False, 5.0, 0, 4608, prompt_len=256, force_long=False
    )
    assert k_ctx_small[2] < k_ctx_big[2]  # higher prio -> more negative -prio

    # `_ticket_can_lead`: honors `_admit_cont_immunity_on()` & `_admit_drr_aging_on()` when a higher-priority
    # serial waiter (no `_strata_admit_ticket`) is waiting.
    c_cont = threading.Event()
    c_cont._strata_is_continuation = True
    c_cont._strata_continuation_ts = now - 2.0
    e_cont = [16384, now - 2.0, True, [3] * 16384, c_cont, None]

    c_tk = threading.Event()
    e_tk = [512, now - 0.1, True, [4] * 512, c_tk, None]
    tk = badmit.AdmitTicket(e_tk, c_tk, [4] * 512, 512, "", "sess-tk", 64, 1)
    c_tk._strata_admit_ticket = tk
    eng.wait_lens = [e_cont, e_tk]
    assert eng._ticket_can_lead(tk) is False

    # DRR deficit updates inside `_admit_cohort` when short tickets admit while a heavy waiter sits in `wait_lens`.
    eng._agx_drr_long_deficit = 0
    e_heavy_wait = [1092, now - 0.4, True, p_heavy, threading.Event(), None]
    c_s1 = threading.Event()
    c_s2 = threading.Event()
    e_s1 = [300, now - 0.2, True, [5] * 300, c_s1, None]
    e_s2 = [300, now - 0.1, True, [6] * 300, c_s2, None]
    t1 = badmit.AdmitTicket(e_s1, c_s1, [5] * 300, 300, "", "sess-s1", 64, 1)
    t2 = badmit.AdmitTicket(e_s2, c_s2, [6] * 300, 300, "", "sess-s2", 64, 1)
    eng.wait_lens = [e_heavy_wait, e_s1, e_s2]
    eng._admit_tickets = [t1, t2]

    def _fake_send(records):
        for rec in records:
            slot = rec[0]
            eng.lines.put("DONE 0 300 5.0 0.0 length 0 0 0 0 0 0 0 0.0 300 0 chunk=4096 experts_streamed=0\n")
            eng.lines.put(f"BADM {slot} 1\n")

    eng._send_batch_admit = _fake_send
    for _ in eng._admit_cohort(t1, 1, eng.lines, {"handed": False}):
        pass
    assert eng._agx_drr_long_deficit == 8192  # 2 short tickets x 4096 quantum credited for heavy waiter!


def test_r6_cpp_invariants_drain_pipe_dm16_alias_and_multi_seg_sarathi():
    repo_root = Path(__file__).resolve().parents[2]
    badmit_drv = (repo_root / "engine" / "include" / "strata" / "agx" / "badmit_driver.hpp").read_text(
        encoding="utf-8"
    )
    gen_cpp = (repo_root / "engine" / "src" / "program" / "generate.cpp").read_text(encoding="utf-8")
    pf_cpp = (repo_root / "engine" / "src" / "prefill" / "prefill.cpp").read_text(encoding="utf-8")

    # Item 1 (from 4a02f8540): capture-by-value present on both on_multi_chunk lambdas.
    assert "last_pf.on_multi_chunk = [&, m0, mtp_limit](" in badmit_drv
    assert "last_pf.on_multi_chunk = [&, hcn_floats](" in badmit_drv

    # Item 2: drain_pipe=false in main loop agx_fair_due, drain_pipe=true ONLY in pump_interleave_fn.
    assert "auto agx_sarathi_decode_round = [&](bool drain_pipe) -> bool {" in gen_cpp
    assert "if (drain_pipe && !pipe_drain()) return false;" in gen_cpp
    assert "if (!agx_sarathi_decode_round(/*drain_pipe=*/false)) return 1;" in gen_cpp
    assert "if (!agx_sarathi_decode_round(/*drain_pipe=*/true))" in gen_cpp

    # Item 4a: DM16 + ALIAS unlocked in packed_conveyor_can_run_agx, DM16 wired in both suffix & packed stage batch.
    assert 'decline("STRATA_PF_ALIAS active")' not in pf_cpp
    assert 'decline("r16/dm16/cvec active")' not in pf_cpp
    assert pf_cpp.count("fp8_mxf_tc::want_dm_f16(want_dm16);") >= 2
    assert pf_cpp.count("fused::want_dm_f16(want_dm16);") >= 2
    assert "STRATA_PF_ALIAS=1 safe: split GDN into Phase 1" in pf_cpp
    assert "STRATA_PF_ALIAS=1 safe: Phase 1 consumes all Phase-1 union buffers" in pf_cpp

    # Item 4b: multi-segment Sarathi unlock (`((!vision_cohort && sc_segs.size() >= 1u) || vision_sarathi_conveyor_ok) && sc_toks > sarathi_q_raw`).
    assert (
        "((!vision_cohort && sc_segs.size() >= 1u) || vision_sarathi_conveyor_ok) &&\n"
        "                    sc_toks > sarathi_q_raw"
    ) in badmit_drv
    assert "/*check_packed=*/sc_segs.size() >= 2u" in badmit_drv


def test_drr_over_65k_starvation_lift_oldest_aged_fifo_and_residual_clamp():
    """DRR Item 1: >65K (107K..192K) DRR promotion, strict oldest-arrival aged sort,
    and residual deficit clamp (<=65536) bounding short-prompt tail under long admission.
    """
    eng = _make_fake_engine(batch=24)
    os.environ["STRATA_ADMIT_SHORT_FIRST"] = "4608"
    os.environ["STRATA_ADMIT_MAX_WAIT_S"] = "30.0"
    os.environ["STRATA_ADMIT_DRR_AGING"] = "1"
    os.environ["STRATA_ADMIT_DRR_QUANTUM_TOKS"] = "16384"
    agx_pkg.refresh_all_env_settings({})

    now = time.monotonic()
    e_192k = [192000, now - 5.0, True, [1] * 192000, threading.Event(), None]
    e_107k = [107000, now - 2.0, True, [2] * 107000, threading.Event(), None]
    e_short = [512, now - 0.1, True, [3] * 512, threading.Event(), None]
    eng.wait_lens = [e_192k, e_107k, e_short]

    # 1) NO min(l_rem, 32768) shortcut: at 32768 deficit, neither 107K nor 192K promotes yet!
    eng._record_admit_drr_deficit_locked(e_short, eng.wait_lens)
    eng._record_admit_drr_deficit_locked(e_short, eng.wait_lens)
    assert eng._agx_drr_long_deficit == 32768
    assert eng._admit_next() is e_short

    # 2) Deficit rises PAST legacy 65536 cap up to max_waiter_lrem (192000, capped at 262144)!
    for _ in range(5):  # +81920 -> 114688 >= 107000
        eng._record_admit_drr_deficit_locked(e_short, eng.wait_lens)
    assert eng._agx_drr_long_deficit == 114688
    assert eng._admit_next() is e_107k  # 107K promoted into bucket 0!

    # Continue crediting with only 192K + short waiting -> reaches exact cap 192000 and promotes 192K!
    eng.wait_lens = [e_192k, e_short]
    for _ in range(6):
        eng._record_admit_drr_deficit_locked(e_short, eng.wait_lens)
    assert eng._agx_drr_long_deficit == 192000
    assert eng._admit_next() is e_192k

    # 262144 upper cap enforced even if waiter exceeds 262144 tokens.
    e_300k = [300000, now - 1.0, True, [4] * 300000, threading.Event(), None]
    eng.wait_lens = [e_300k, e_short]
    for _ in range(10):
        eng._record_admit_drr_deficit_locked(e_short, eng.wait_lens)
    assert eng._agx_drr_long_deficit == 262144

    # 3) Residual deficit clamp after ANY is_long admission -> min(max(0, cur - l_rem), 65536)
    #    prevents back-to-back long burst from starving short prompts!
    eng._agx_drr_long_deficit = 192000
    e_16k = [16384, now - 1.0, True, [5] * 16384, threading.Event(), None]
    eng._record_admit_drr_deficit_locked(e_16k, [e_192k, e_short])
    assert eng._agx_drr_long_deficit == 65536  # clamped from 175616 -> 65536!
    # Now a 107K waiter is NOT immediately promoted (65536 < 107000) so short prompts keep flowing!
    eng.wait_lens = [e_107k, e_short]
    assert eng._admit_next() is e_short

    # Admitting a short prompt when no long waiter remains resets deficit cleanly to 0.
    eng.wait_lens = [e_short]
    eng._record_admit_drr_deficit_locked(e_short, eng.wait_lens)
    assert eng._agx_drr_long_deficit == 0

    # 4) Explicit aged FIFO tuple: is_aged==0 -> (0, 0, 0.0, 0, arr_ts) sorts strictly oldest-arrival first!
    k_aged_old_192k = eng._drr_hrrn_priority_key(192000, now - 45.0, now, False, 30.0, 0, 4608, prompt_len=192000)
    k_aged_mid_107k = eng._drr_hrrn_priority_key(107000, now - 35.0, now, True, 30.0, 0, 4608, prompt_len=107000)
    k_aged_new_512 = eng._drr_hrrn_priority_key(512, now - 31.0, now, True, 30.0, 0, 4608, prompt_len=512)
    assert k_aged_old_192k == (0, 0, 0.0, 0, now - 45.0)
    assert k_aged_mid_107k == (0, 0, 0.0, 0, now - 35.0)
    assert k_aged_new_512 == (0, 0, 0.0, 0, now - 31.0)
    assert k_aged_old_192k < k_aged_mid_107k < k_aged_new_512

    # Unaged DRR-promoted long waiters: (1, 0, arr_ts, l_rem, arr_ts) sorts oldest-arrival first!
    k_prom_old = eng._drr_hrrn_priority_key(192000, now - 10.0, now, False, 30.0, 192000, 4608, prompt_len=192000)
    k_prom_new = eng._drr_hrrn_priority_key(107000, now - 4.0, now, True, 30.0, 192000, 4608, prompt_len=107000)
    assert k_prom_old == (1, 0, now - 10.0, 192000, now - 10.0)
    assert k_prom_new == (1, 0, now - 4.0, 107000, now - 4.0)
    assert k_aged_new_512 < k_prom_old < k_prom_new


def test_mixed_decode_over_16k_first_ticket_safe_serial_fallback_no_livelock():
    """DRR Item 2: Under active_decode>0, non-swarm non-vision tickets with delta_t > mixed_cold_budget
    (16384) exit immediately via outcome='serial' (NEVER deferred -> zero livelock), while idle cohorts
    and swarm multicast pairs stay intact.
    """
    os.environ["STRATA_BATCH_ADMIT"] = "1"
    os.environ["STRATA_BATCH_ADMIT_WINDOW_MS"] = "12"
    os.environ["STRATA_BATCH_ADMIT_MAX"] = "16"
    os.environ["STRATA_BATCH_ADMIT_MAX_DELTA"] = "2048"
    os.environ["STRATA_BADMIT_CONC_PREFILL"] = "1"
    os.environ["STRATA_BADMIT_COLD_CAP"] = "16"
    os.environ["STRATA_BADMIT_COLD_MAX_DELTA"] = "32768"
    os.environ["STRATA_BADMIT_COLD_COHORT_BUDGET"] = "65536"
    os.environ["STRATA_BADMIT_MIXED_COLD_BUDGET"] = "16384"
    os.environ["STRATA_BADMIT_ZERO_WAIT_BYPASS"] = "1"
    agx_pkg.refresh_all_env_settings({})

    # 1) Single 24K non-swarm ticket under active decode -> removed from _admit_tickets, outcome='serial' (NOT deferred!).
    eng = _make_fake_engine(batch=24)
    for s in range(4):
        eng.slot_busy[s] = True
        eng.slot_live[s] = {"state": "decoding", "prompt_tokens": 2048}
    sent: list[list] = []
    eng._send_batch_admit = lambda recs: sent.append(list(recs))

    now = time.monotonic()
    c1 = threading.Event()
    p1 = [700000 + i for i in range(24000)]
    e1 = [len(p1), now - 0.1, True, p1, c1, None]
    t1 = badmit.AdmitTicket(e1, c1, p1, len(p1), "", "cold-24k-1", 64, 1)
    c1._strata_admit_ticket = t1
    eng._admit_tickets.append(t1)

    t0 = time.monotonic()
    for _ in eng._admit_cohort(t1, 1, eng.lines, {"handed": False}):
        pass
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert elapsed_ms < 25.0, f"eligible_cand failed to bypass wait window ({elapsed_ms:.1f}ms)"
    assert sent == []
    assert t1.outcome == "serial"
    assert t1 not in eng._admit_tickets
    assert c1._strata_admit_ticket is None
    assert t1.slot is None
    assert len(eng.slot_claims) == 0

    # 2) Pair of 24K non-swarm tickets under active decode -> BOTH exit cleanly to serial (zero livelock!).
    eng_pair = _make_fake_engine(batch=24)
    for s in range(4):
        eng_pair.slot_busy[s] = True
        eng_pair.slot_live[s] = {"state": "decoding", "prompt_tokens": 2048}
    sent_pair: list[list] = []
    eng_pair._send_batch_admit = lambda recs: sent_pair.append(list(recs))
    pair_tks = []
    for idx in range(2):
        cp = threading.Event()
        pp = [750000 + idx * 30000 + i for i in range(24000)]
        tp = badmit.AdmitTicket([len(pp), now - 0.1 + idx * 0.001, True, pp, cp, None], cp, pp, len(pp), "", f"p24-{idx}", 64, 1)
        cp._strata_admit_ticket = tp
        pair_tks.append(tp)
    eng_pair._admit_tickets.extend(pair_tks)
    for _ in eng_pair._admit_cohort(pair_tks[0], 1, eng_pair.lines, {"handed": False}):
        pass
    assert sent_pair == []
    assert all(tp.outcome == "serial" for tp in pair_tks)
    assert eng_pair._admit_tickets == []

    # 3) Mixed [24K non-swarm, 512 short, 512 short] under active decode -> short pair runs BADMIT,
    #    24K non-swarm exits cleanly to serial BGEN (NEVER deferred!).
    eng2 = _make_fake_engine(batch=24)
    for s in range(4):
        eng2.slot_busy[s] = True
        eng2.slot_live[s] = {"state": "decoding", "prompt_tokens": 2048}
    sent2: list[list] = []

    def _fake_send2(recs):
        sent2.append(list(recs))
        for rec in recs:
            eng2.lines.put("DONE 0 512 5.0 0.0 length 0 0 0 0 0 0 0 0.0 512 0 chunk=4096 experts_streamed=0\n")
            eng2.lines.put(f"BADM {rec[0]} 1\n")

    eng2._send_batch_admit = _fake_send2
    c_big = threading.Event()
    p_big = [800000 + i for i in range(24000)]
    t_big = badmit.AdmitTicket([len(p_big), now - 0.2, True, p_big, c_big, None], c_big, p_big, len(p_big), "", "big", 64, 1)
    c_big._strata_admit_ticket = t_big
    short_tks = []
    for idx in range(2):
        cs = threading.Event()
        ps = [900000 + idx * 1000 + i for i in range(512)]
        ts = badmit.AdmitTicket([len(ps), now - 0.05 + idx * 0.001, True, ps, cs, None], cs, ps, len(ps), "", f"sh-{idx}", 64, 1)
        cs._strata_admit_ticket = ts
        short_tks.append(ts)
    eng2._admit_tickets.extend([t_big, *short_tks])

    os.environ["STRATA_BATCH_ADMIT_WINDOW_MS"] = "0"
    agx_pkg.refresh_all_env_settings({})
    for _ in eng2._admit_cohort(t_big, 1, eng2.lines, {"handed": False}):
        pass
    assert len(sent2) == 1 and len(sent2[0]) == 2
    assert t_big.outcome == "serial"
    assert t_big not in eng2._admit_tickets
    assert c_big._strata_admit_ticket is None
    assert all(ts.outcome == "cohort" for ts in short_tks)

    # 3) Idle (active_decode == 0): pair of 24K non-swarm tickets STILL coalesces in BADMIT!
    eng_idle = _make_fake_engine(batch=24)
    sent_idle: list[list] = []

    def _fake_send_idle(recs):
        sent_idle.append(list(recs))
        for rec in recs:
            eng_idle.lines.put("DONE 0 24000 10.0 0.0 length 0 0 0 0 0 0 0 0.0 24000 0 chunk=4096 experts_streamed=0\n")
            eng_idle.lines.put(f"BADM {rec[0]} 1\n")

    eng_idle._send_batch_admit = _fake_send_idle
    idle_tks = []
    for idx in range(2):
        ci = threading.Event()
        pi = [1000000 + idx * 30000 + i for i in range(24000)]
        ti = badmit.AdmitTicket([len(pi), now + idx * 0.001, True, pi, ci, None], ci, pi, len(pi), "", f"idle-{idx}", 64, 1)
        idle_tks.append(ti)
    eng_idle._admit_tickets.extend(idle_tks)
    for _ in eng_idle._admit_cohort(idle_tks[0], 1, eng_idle.lines, {"handed": False}):
        pass
    assert len(sent_idle) == 1 and len(sent_idle[0]) == 2


def test_pp4_adaptive_quantum_header_contract():
    """DRR Item 3 + follow-up: verify prefill_conveyor_pp4_agx.hpp keeps sarathi_pf_quantum_raw_agx
    untouched, gates Q=8192 adaptive escalation behind opt-in STRATA_SARATHI_PP4_ADAPTIVE_Q (default 0),
    and guards sarathi_hook_ready && !has_vision_seg at both sites.
    """
    repo_root = Path(__file__).resolve().parents[2]
    hdr = (repo_root / "engine" / "include" / "strata" / "agx" / "prefill_conveyor_pp4_agx.hpp").read_text(
        encoding="utf-8"
    )
    assert "inline int64_t sarathi_pf_quantum_raw_agx(int stage_count) noexcept {" in hdr
    assert "return (stage_count >= 4) ? int64_t{8192} : int64_t{4096};" in hdr
    assert 'std::getenv("STRATA_SARATHI_PP4_ADAPTIVE_Q")' in hdr
    assert "inline bool sarathi_pp4_adaptive_q_enabled_agx() noexcept {" in hdr
    assert "inline constexpr int64_t sarathi_pp4_adaptive_quantum_agx(" in hdr
    assert "const int64_t pp4_cap = sarathi_snap_quantum_agx(int64_t{8192}, grid_chunk);" in hdr
    assert "if (adaptive_q && !has_vision && stage_count >= 4 && total_seg_tokens > 16384)" in hdr
    assert hdr.count("sarathi_pp4_adaptive_quantum_agx(") >= 3  # definition + base_quantum + seg_quantum
    assert "const bool pp4_adaptive_q = sarathi_pp4_adaptive_q_enabled_agx();" in hdr
    assert "((sarathi_hook_ready && !has_vision_seg)" in hdr
