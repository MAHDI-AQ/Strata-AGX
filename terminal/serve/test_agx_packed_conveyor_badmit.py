"""Unit tests for widened packed-conveyor / 64-SM GreenCtx BADMIT limits."""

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
    raise unittest.SkipTest("needs pytest (fixtures and parametrize)")

_TERM_DIR = Path(__file__).resolve().parent.parent
if str(_TERM_DIR) not in sys.path:
    sys.path.insert(0, str(_TERM_DIR))

import serve.agx as agx_pkg  # noqa: E402
from serve.agx import badmit  # noqa: E402
import serve.server as server_mod  # noqa: E402


_PACKED_CONVEYOR_ENV_KEYS = (
    "STRATA_PF_PACKED_CONVEYOR",
    "STRATA_PP_MICRO_GREEN",
    "STRATA_BATCH_ADMIT",
    "STRATA_BATCH_ADMIT_WINDOW_MS",
    "STRATA_BATCH_ADMIT_MAX",
    "STRATA_BATCH_ADMIT_MAX_DELTA",
    "STRATA_ADMIT_SHORT_FIRST",
    "STRATA_ADMIT_COHORT_AUTO_WIDTH",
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
)


@pytest.fixture(autouse=True)
def _restore_env():
    saved_env = {k: os.environ.get(k) for k in _PACKED_CONVEYOR_ENV_KEYS}
    try:
        for k in _PACKED_CONVEYOR_ENV_KEYS:
            os.environ.pop(k, None)
        agx_pkg.refresh_all_env_settings({})
        yield
    finally:
        for k, v in saved_env.items():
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
            self.stdout = []
            self.returncode = None

        def poll(self):
            return self.returncode

    eng.proc = _FakeProc()
    eng.alive = lambda: not eng.ended
    eng.exit_code = lambda: 0
    eng._pre_admit_nvme = lambda _ids, _cancel: None
    eng._nvme_ipc_opts = lambda _cancel, **_kw: ""
    eng._engine_nvme_flag = lambda _k, _d="0": False
    eng._release_base_singleflight = lambda *_a, **_kw: None
    eng._tier2_on_slot_overwrite = lambda *_a, **_kw: None
    eng._release_preslot = lambda *_a, **_kw: None
    eng._reap_orphan_slots = lambda: []
    eng._raise_if_fatal_gpu = lambda _line: None
    eng._raise_if_closed_under = lambda *_a, **_kw: None
    eng._release_slot_when_done = lambda *_a, **_kw: None
    eng._apply_bdone = lambda _f: None
    eng._done_finish = lambda: "stop"
    eng._parse_done = lambda line: setattr(eng, "last", {"raw": line.strip()})
    eng.pen_from_key = lambda _o, _n: ""
    eng.sampling_keys = lambda *_a, **_kw: ""

    def _simple_pick_slot(_prompt, **_kw):
        for b in range(eng.batch):
            if not eng.slot_busy[b]:
                return b
        return None

    eng.pick_slot = _simple_pick_slot
    return eng


def test_legacy_defaults_unchanged_when_off():
    agx_pkg.refresh_all_env_settings({})
    assert badmit._pf_packed_conveyor_on() is False
    assert badmit._pp_micro_green_on() is False
    assert badmit._badmit_wide_pack_defaults_on() is False
    assert badmit._SERVER_NS["BATCH_ADMIT_MAX"] == 8
    assert badmit._qwen4_badmit_conc_prefill_on() is False
    assert badmit._qwen4_badmit_cold_cap() == 2
    assert badmit._qwen4_badmit_cold_max_delta() == 8704
    assert badmit._qwen4_badmit_cold_cohort_budget() == 34816
    assert badmit._qwen4_badmit_mixed_cold_budget() == 8192


@pytest.mark.parametrize(
    "flag_name,flag_val",
    [
        ("STRATA_PF_PACKED_CONVEYOR", "1"),
        ("STRATA_PP_MICRO_GREEN", "1"),
        ("STRATA_PP_MICRO_GREEN", "512"),
    ],
)
def test_widened_defaults_when_packed_or_micro_green_on(flag_name: str, flag_val: str):
    os.environ[flag_name] = flag_val
    agx_pkg.refresh_all_env_settings({})
    assert badmit._badmit_wide_pack_defaults_on() is True
    assert badmit._SERVER_NS["BATCH_ADMIT_MAX"] == 24
    assert badmit._qwen4_badmit_conc_prefill_on() is True
    assert badmit._qwen4_badmit_cold_cap() == 24
    assert badmit._qwen4_badmit_cold_max_delta() == 32768
    assert badmit._qwen4_badmit_cold_cohort_budget() == 65536
    assert badmit._qwen4_badmit_mixed_cold_budget() == 16384


def test_explicit_env_overrides_win_over_widened_defaults():
    os.environ["STRATA_PF_PACKED_CONVEYOR"] = "1"
    os.environ["STRATA_BATCH_ADMIT_MAX"] = "12"
    os.environ["STRATA_BADMIT_COLD_CAP"] = "6"
    os.environ["STRATA_BADMIT_COLD_MAX_DELTA"] = "16384"
    os.environ["STRATA_BADMIT_MIXED_COLD_BUDGET"] = "12288"
    os.environ["STRATA_BADMIT_CONC_PREFILL"] = "0"
    agx_pkg.refresh_all_env_settings({})
    assert badmit._SERVER_NS["BATCH_ADMIT_MAX"] == 12
    assert badmit._qwen4_badmit_conc_prefill_on() is False
    assert badmit._qwen4_badmit_cold_cap() == 6
    assert badmit._qwen4_badmit_cold_max_delta() == 16384
    assert badmit._qwen4_badmit_mixed_cold_budget() == 12288


@pytest.mark.parametrize("batch_slots,expected_width", [(24, 24), (12, 12)])
def test_admit_cohort_live_widens_to_24_and_12_under_packed_conveyor(batch_slots: int, expected_width: int):
    os.environ["STRATA_PF_PACKED_CONVEYOR"] = "1"
    os.environ["STRATA_BATCH_ADMIT"] = "1"
    os.environ["STRATA_BATCH_ADMIT_WINDOW_MS"] = "2"
    agx_pkg.refresh_all_env_settings({})

    eng = _make_fake_engine(batch=batch_slots)
    sent_widths: list[int] = []

    def _capture_send(records):
        sent_widths.append(len(records))
        for rec in records:
            slot = rec[0]
            eng.lines.put("DONE prompt=1024\n")
            eng.lines.put(f"BADM {slot} 1\n")

    eng._send_batch_admit = _capture_send

    now = time.monotonic()
    tickets = []
    for idx in range(batch_slots):
        prompt = [1000 + idx * 10000 + i for i in range(1024)]
        c = threading.Event()
        entry = [len(prompt), now + idx * 1e-6, True, prompt, c, None]
        t = badmit.AdmitTicket(entry, c, prompt, len(prompt), "", f"agent-{idx}", 16, 1)
        eng._admit_tickets.append(t)
        tickets.append(t)

    for _ in eng._admit_cohort(tickets[0], 1, eng.lines, {"handed": False}):
        pass

    assert sent_widths == [expected_width]
    assert all(t.outcome == "cohort" for t in tickets)
