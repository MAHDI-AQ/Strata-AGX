"""Unit tests for STRATA_BADMIT_PIGGYBACK_WARM zero-drain warm-delta routing in serve.agx.badmit."""
from __future__ import annotations

import threading

from serve.agx import badmit


def _make_server_ns(engine_cls):
    return {
        "StrataEngine": engine_cls,
        "HOLD_KEY": "hold",
        "LPLines": object,
        "top_logprobs": lambda *a, **k: [],
        "EngineDied": RuntimeError,
        "EngineClosing": RuntimeError,
        "EngineNonFinite": RuntimeError,
        "QueueWaitExpired": RuntimeError,
        "GpuBusy": RuntimeError,
        "carry_leg": lambda *a, **k: None,
        "add_carry": lambda *a, **k: None,
        "prefill_leg_stats": lambda *a, **k: {},
        "_timeout_env": lambda _n, d: d,
    }


def test_piggyback_warm_default_off(monkeypatch):
    monkeypatch.delenv("STRATA_BADMIT_PIGGYBACK_WARM", raising=False)
    monkeypatch.delenv("STRATA_BADMIT_PIGGYBACK_MAX_DELTA", raising=False)
    monkeypatch.setattr(badmit, "_SERVER_NS", {})
    assert badmit._badmit_piggyback_warm_on() is False
    assert badmit._badmit_piggyback_max_delta() == 1024


def test_piggyback_warm_env_parsing_and_clamping(monkeypatch):
    monkeypatch.setenv("STRATA_BADMIT_PIGGYBACK_WARM", "1")
    monkeypatch.setenv("STRATA_BADMIT_PIGGYBACK_MAX_DELTA", "512")
    assert badmit._badmit_piggyback_warm_on() is True
    assert badmit._badmit_piggyback_max_delta() == 512

    monkeypatch.setenv("STRATA_BADMIT_PIGGYBACK_MAX_DELTA", "99999")
    assert badmit._badmit_piggyback_max_delta() == 2048

    monkeypatch.setenv("STRATA_BADMIT_PIGGYBACK_MAX_DELTA", "8")
    assert badmit._badmit_piggyback_max_delta() == 64

    monkeypatch.setenv("STRATA_BADMIT_PIGGYBACK_MAX_DELTA", "not_a_number")
    assert badmit._badmit_piggyback_max_delta() == 1024


def test_piggyback_warm_take_control_bypasses_cohort_for_warm_delta(monkeypatch):
    """When STRATA_BADMIT_PIGGYBACK_WARM=1 and active decode slots exist, a warm delta <=1K
    must bypass BADMIT cohort ticket creation and acquire ctl immediately without coalescing."""
    monkeypatch.setenv("STRATA_BADMIT_PIGGYBACK_WARM", "1")
    monkeypatch.setenv("STRATA_BADMIT_PIGGYBACK_MAX_DELTA", "1024")
    monkeypatch.setenv("STRATA_BATCH_ADMIT", "1")
    monkeypatch.setenv("STRATA_BATCH_ADMIT_WINDOW_MS", "25")

    class DummyEngine:
        TURN_ID = -1

        def __init__(self):
            self.gen = 1
            self.batch = 4
            self.ctl = threading.Lock()
            self.slot_cv = threading.Condition()
            self.waiting = 0
            self.wait_lens = []
            self.arrivals = [1000.0, 1000.001, 1000.002]
            self.ctl_epoch = 0
            self.lines = object()
            self.slot_read = True
            self.slot_busy = [True, True, False, False]
            self.slot_claims = set()
            self.slot_held = [[], [], list(range(3840)), []]
            self.slot_live = [
                {"state": "decoding"},
                {"state": "decoding"},
                {"state": "idle"},
                {"state": "idle"},
            ]
            self._admit_tickets = []
            self._pre_admit = 0

        def alive(self):
            return True

        def generate_batched(self, *a, **k):
            return iter(())

    monkeypatch.setattr(badmit, "_SERVER_NS", {})
    badmit.install(_make_server_ns(DummyEngine))
    eng = DummyEngine()
    cancel = threading.Event()
    prompt = list(range(4096))  # 3840 cached prefix + 256 warm delta

    gen = eng._take_control(
        cancel,
        plen=256,
        new=True,
        prompt=prompt,
        max_new=128,
        admit_opts=" temperature=0.7 slot_read=1",
    )
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        assert stop.value is True

    # Must acquire ctl directly and NOT enqueue a blocking BADMIT cohort ticket!
    assert eng.ctl.locked() is True
    assert eng._admit_tickets == []
    assert getattr(cancel, "_strata_admit_ticket", None) is None
    eng.ctl.release()


def test_piggyback_warm_fails_closed_on_cold_or_lora_override(monkeypatch):
    """Cold turns (eff_d == len(prompt)) or non-default lora_scale= MUST NOT trigger warm bypass."""
    monkeypatch.setenv("STRATA_BADMIT_PIGGYBACK_WARM", "1")
    monkeypatch.setenv("STRATA_BATCH_ADMIT", "1")

    class DummyEngine:
        TURN_ID = -1

        def __init__(self, held_prefix):
            self.gen = 1
            self.batch = 2
            self.ctl = threading.Lock()
            self.slot_cv = threading.Condition()
            self.waiting = 0
            self.wait_lens = []
            self.arrivals = []
            self.ctl_epoch = 0
            self.lines = object()
            self.slot_read = True
            self.slot_busy = [True, False]
            self.slot_claims = set()
            self.slot_held = [[], list(held_prefix)]
            self.slot_live = [{"state": "decoding"}, {"state": "idle"}]
            self._admit_tickets = []
            self._pre_admit = 0

        def alive(self):
            return True

        def generate_batched(self, *a, **k):
            return iter(())

    class _TrackedTickets(list):
        def __init__(self):
            super().__init__()
            self.appends = 0
        def append(self, item):
            self.appends += 1
            super().append(item)

    monkeypatch.setattr(badmit, "_SERVER_NS", {})
    badmit.install(_make_server_ns(DummyEngine))

    # Hold ctl so non-bypassed cold/lora requests enqueue a BADMIT cohort ticket instead of fast-acquiring.
    eng_cold = DummyEngine(held_prefix=[])
    eng_cold._admit_tickets = _TrackedTickets()
    eng_cold.ctl.acquire()
    cancel = threading.Event()
    gen = eng_cold._take_control(
        cancel, plen=512, new=True, prompt=list(range(512)), max_new=64, admit_opts=" slot_read=1"
    )
    cancel.set()  # Abort wait immediately after enqueue
    try:
        while True:
            next(gen)
    except StopIteration:
        pass
    # Cold turn (eff_d == len(prompt)) created a cohort ticket (did NOT warm-bypass).
    assert eng_cold._admit_tickets.appends == 1
    eng_cold.ctl.release()

    # Non-default lora_scale= must fail closed even when warm delta <= 1K.
    eng_lora = DummyEngine(held_prefix=range(3840))
    eng_lora._admit_tickets = _TrackedTickets()
    eng_lora.ctl.acquire()
    cancel2 = threading.Event()
    gen2 = eng_lora._take_control(
        cancel2, plen=256, new=True, prompt=list(range(4096)), max_new=64,
        admit_opts=" lora_scale=0.0 slot_read=1"
    )
    cancel2.set()
    try:
        while True:
            next(gen2)
    except StopIteration:
        pass
    assert eng_lora._admit_tickets.appends == 1
    eng_lora.ctl.release()
