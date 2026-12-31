"""Unit tests for BYIELD: AGX BGEN BYIELD chunk-boundary preemption & fair_o1 no-starvation."""

from __future__ import annotations

import array
import collections
import io
import os
import queue
import re
import sys
import threading
import time
import unittest
from pathlib import Path

try:
    import pytest
except ImportError:  # the minimal serving runtime check runs unittest with the runtime requirements only
    raise unittest.SkipTest("needs pytest (fixtures and raises)")

_TERM_DIR = Path(__file__).resolve().parent.parent.parent
if str(_TERM_DIR) not in sys.path:
    sys.path.insert(0, str(_TERM_DIR))

import serve.agx as agx_pkg  # noqa: E402
from serve.agx import badmit  # noqa: E402
from serve.agx.ipc_zerocopy import prefix_crc32_zero_copy  # noqa: E402
import serve.server as server_mod  # noqa: E402


_BYIELD_ENV_KEYS = (
    "STRATA_BGEN_BYIELD_AGX",
    "STRATA_BGEN_BYIELD_MIN_READ",
    "STRATA_BGEN_BYIELD_MAX_YIELDS",
    "STRATA_BGEN_BYIELD_MAX_READ",
    "STRATA_BINARY_IPC",
    "STRATA_IPC_DELTA",
    "STRATA_SLOT_HELD_FAST_META",
    "STRATA_FAST_BINARY_PREFIX",
    "STRATA_SCHED_FAIR_MAX_COLD",
    "STRATA_ADMIT_SHORT_FIRST",
    "STRATA_ADMIT_DRR_AGING",
    "STRATA_ADMIT_FIFO",
    "STRATA_BATCH_ADMIT",
    "STRATA_BATCH_ADMIT_WAKE",
    "STRATA_PARALLEL_SOLO",
    "STRATA_DELTA_ADMIT",
    "STRATA_QWEN4_SCHED_HRRN_LREM",
    "STRATA_HRRN_AFFINITY",
)


@pytest.fixture(autouse=True)
def _restore_env():
    saved = {k: os.environ.get(k) for k in _BYIELD_ENV_KEYS}
    try:
        for k in _BYIELD_ENV_KEYS:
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


class _LockedBytesBuffer:
    """Thread-safe raw stdin byte capture supporting both text .write() and .buffer.write()."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._lock = threading.Lock()
        self.text_lines: list[str] = []
        self.bin_headers: list[str] = []

    def write_raw(self, data: bytes | bytearray | memoryview) -> int:
        b = bytes(data)
        with self._lock:
            self._buf.extend(b)
        return len(b)

    def snapshot(self) -> bytes:
        with self._lock:
            return bytes(self._buf)


class _FakeRawStream:
    def __init__(self, cap: _LockedBytesBuffer) -> None:
        self._cap = cap

    def write(self, data) -> int:
        b = bytes(data)
        if b.endswith(b"\n") and b" bin=" in b:
            self._cap.bin_headers.append(b.decode("utf-8", errors="replace").strip())
        return self._cap.write_raw(b)

    def flush(self) -> None:
        pass


class _FakeTextStdin:
    def __init__(self, cap: _LockedBytesBuffer) -> None:
        self._cap = cap
        self.buffer = _FakeRawStream(cap)

    def write(self, s: str) -> int:
        self._cap.text_lines.append(s.strip())
        return self._cap.write_raw(s.encode("utf-8"))

    def flush(self) -> None:
        pass


def _make_fake_engine(batch: int = 4):
    eng = object.__new__(server_mod.StrataEngine)
    eng.batch = batch
    eng.gen = 1
    eng.info = {}
    eng.slot_busy = [False] * batch
    eng.slot_claims = set()
    eng.slot_releasing = set()
    eng.slot_held = [[] for _ in range(batch)]
    eng.slot_prompt = [[] for _ in range(batch)]
    eng._slot_waiters = {}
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

    cap = _LockedBytesBuffer()

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = _FakeTextStdin(cap)

        def poll(self):
            return None

    eng.proc = _FakeProc()
    eng._stdin_cap = cap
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
    return eng


def _parse_stdin_bin_queue_mirror(raw: bytes) -> list[tuple[str, bool, list[int]]]:
    """Exact Python mirror of C++ generate.cpp `getline_fd` + `StdinBinQueue::read_if_binary`.

    Any framing desync (truncated payload, misaligned header, stray bytes) raises AssertionError.
    """
    frames: list[tuple[str, bool, list[int]]] = []
    pos = 0
    total = len(raw)
    bin_re = re.compile(r"(?:^|\s)bin=(\d+)$")
    while pos < total:
        nl = raw.find(b"\n", pos)
        assert nl != -1, f"unterminated line at byte offset {pos}/{total}"
        line_bytes = raw[pos:nl]
        pos = nl + 1
        if line_bytes.endswith(b"\r"):
            line_bytes = line_bytes[:-1]
        line = line_bytes.decode("utf-8")
        m = bin_re.search(line)
        is_bin_cmd = line.startswith(("BGENB ", "BGEND ", "GENB ", "BGENIB ", "BGBD ", "BGBDI "))
        if is_bin_cmd and m is not None:
            n = int(m.group(1))
            nbytes = n * 4
            assert pos + nbytes <= total, (
                f"truncated binary payload for {line!r}: need {nbytes} bytes at {pos}, total={total}"
            )
            arr = array.array("i")
            arr.frombytes(raw[pos : pos + nbytes])
            pos += nbytes
            frames.append((line, True, list(arr)))
        else:
            assert not is_bin_cmd, f"binary command missing bin=<N>: {line!r}"
            frames.append((line, False, []))
    assert pos == total
    return frames


# ---------------------------------------------------------------------------
# Test 1: Flag-off default + non-byield engine + embeddings gating
# ---------------------------------------------------------------------------
def test_1_flag_off_and_non_byield_gating():
    assert badmit._bgen_byield_agx_on() is False
    # Exercise AGX path (use_agx=True via STRATA_BINARY_IPC=1) with STRATA_BGEN_BYIELD_AGX=0 (default).
    os.environ["STRATA_BINARY_IPC"] = "1"

    eng = _make_fake_engine(batch=2)
    short_cancel = threading.Event()
    eng.wait_lens.append([512, time.monotonic(), True, None, short_cancel, None])
    eng.waiting = 1

    prompt = list(range(1, 32769))
    cancel = threading.Event()
    eng.lines.put("PP 16384 32768 120.0 136533.0")
    eng.lines.put("PP 24576 32768 180.0 136533.0")
    eng.lines.put("T 42")
    eng.lines.put("DONE 32768 1 240.0 10.0 stop")
    eng.lines.put("BADM 0 0")

    toks = [x for x in eng.generate_batched(prompt, 1, {}, cancel) if x is not None]
    assert toks == [42]
    assert not any(line.startswith("BYIELD ") for line in eng._stdin_cap.text_lines)

    # Even with flag ON, glimmer/muse (_supports_byield() == False) and embeddings must never BYIELD.
    os.environ["STRATA_BGEN_BYIELD_AGX"] = "1"
    assert badmit._bgen_byield_agx_on() is True

    eng_glimmer = _make_fake_engine(batch=2)
    eng_glimmer.info = {"arch": "muse-glimmer"}
    eng_glimmer.wait_lens.append([512, time.monotonic(), True, None, short_cancel, None])
    eng_glimmer.waiting = 1
    eng_glimmer.lines.put("PP 16384 32768 120.0 136533.0")
    eng_glimmer.lines.put("T 99")
    eng_glimmer.lines.put("DONE 32768 1 240.0 10.0 stop")
    eng_glimmer.lines.put("BADM 0 0")
    toks_g = [x for x in eng_glimmer.generate_batched(prompt, 1, {}, threading.Event()) if x is not None]
    assert toks_g == [99]
    assert not any(line.startswith("BYIELD ") for line in eng_glimmer._stdin_cap.text_lines)

    eng_emb = _make_fake_engine(batch=2)
    eng_emb.wait_lens.append([512, time.monotonic(), True, None, short_cancel, None])
    eng_emb.waiting = 1
    eng_emb.lines.put("PP 16384 32768 120.0 136533.0")
    eng_emb.lines.put("T 100")
    eng_emb.lines.put("DONE 32768 1 240.0 10.0 stop")
    eng_emb.lines.put("BADM 0 0")
    toks_e = [
        x for x in eng_emb.generate_batched(prompt, 1, {}, threading.Event(), embeddings="emb.bin") if x is not None
    ]
    assert toks_e == [100]
    assert not any(line.startswith("BYIELD ") for line in eng_emb._stdin_cap.text_lines)


# ---------------------------------------------------------------------------
# Test 2: 16384 progress floor + immediate PP (x is None) cadence + slot gate
# ---------------------------------------------------------------------------
def test_2_16384_floor_pp_cadence_and_shorter_waiting_gate():
    os.environ["STRATA_BGEN_BYIELD_AGX"] = "1"
    eng = _make_fake_engine(batch=2)

    # _shorter_waiting_delta_agx requires free, parked, or preslot slot.
    w_cancel = threading.Event()
    eng.slot_busy = [True, True]
    eng.wait_lens = [[512, time.monotonic(), True, None, w_cancel, None]]
    assert eng._shorter_waiting_delta_agx(40000) is False

    # Parked waiter (including after_epoch == 0!) can use its own slot even when all slots busy.
    eng.wait_lens = [[512, time.monotonic(), False, None, w_cancel, 0]]
    assert eng._shorter_waiting_delta_agx(40000) is True
    assert eng._shorter_waiting_delta_agx(1023) is False  # 512 * 2 = 1024 > 1023

    # Free slot allows unparked shorter waiter.
    eng.slot_busy = [True, False]
    eng.wait_lens = [[1024, time.monotonic(), True, None, w_cancel, None]]
    assert eng._shorter_waiting_delta_agx(2048) is True
    assert eng._shorter_waiting_delta_agx(2047) is False

    # Adaptive YIELDS_MAX: 2 for <=65K, 4 for >65K.
    assert badmit._bgen_byield_max_yields(32768, 2) == 2
    assert badmit._bgen_byield_max_yields(65536, 2) == 2
    assert badmit._bgen_byield_max_yields(184320, 2) == 4

    # Drive PP progression step-by-step and prove BYIELD fires immediately at PP 16384 (not <16384, not 500ms timeout).
    eng.slot_busy = [False, False]
    prompt = list(range(1, 65537))
    cancel = threading.Event()
    gen = eng.generate_batched(prompt, 1, {}, cancel)

    t0 = time.monotonic()
    eng.lines.put("PP 4096 65536 40.0 102400.0")
    assert next(gen) is None
    assert not any(l.startswith("BYIELD ") for l in eng._stdin_cap.text_lines)

    eng.lines.put("PP 16383 65536 150.0 109220.0")
    assert next(gen) is None
    assert not any(l.startswith("BYIELD ") for l in eng._stdin_cap.text_lines)

    eng.lines.put("PP 16384 65536 151.0 109220.0")
    assert next(gen) is None
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    byields = [l for l in eng._stdin_cap.text_lines if l.startswith("BYIELD ")]
    assert byields == ["BYIELD 0"]
    assert elapsed_ms < 250.0, f"expected immediate PP cadence (<250ms), got {elapsed_ms:.1f}ms"

    # Subsequent PP lines during the same leg must not send duplicate BYIELD (asked=True).
    eng.lines.put("PP 24576 65536 220.0 111709.0")
    assert next(gen) is None
    assert [l for l in eng._stdin_cap.text_lines if l.startswith("BYIELD ")] == ["BYIELD 0"]

    # Finish without yielding to cleanly close generator.
    eng.lines.put("T 7")
    eng.lines.put("DONE 65536 1 500.0 5.0 stop")
    eng.lines.put("BADM 0 0")
    rest = [x for x in gen if x is not None]
    assert rest == [7]


# ---------------------------------------------------------------------------
# Test 3: BINARY_IPC + IPC_DELTA yield-and-resume forces BGENB, coherent slot_held, skips tier2 overwrite
# ---------------------------------------------------------------------------
def test_3_binary_ipc_delta_resume_forces_bgenb_and_coherent_slot_held():
    os.environ["STRATA_BGEN_BYIELD_AGX"] = "1"
    os.environ["STRATA_BINARY_IPC"] = "1"
    os.environ["STRATA_IPC_DELTA"] = "1"
    os.environ["STRATA_SLOT_HELD_FAST_META"] = "1"
    os.environ["STRATA_FAST_BINARY_PREFIX"] = "1"

    eng = _make_fake_engine(batch=2)
    eng._nvme_ipc_opts = lambda *_a, **_kw: " nvme_key=k161"
    overwrite_calls: list[tuple[int, int]] = []
    eng._tier2_on_slot_overwrite = lambda slot, held_snap, _key: overwrite_calls.append((slot, len(held_snap)))

    prompt_l = [100 + (i % 997) for i in range(32768)]
    cancel_l = threading.Event()
    cancel_s = threading.Event()

    # Waiter S is queued while L reads; free slot 1 exists.
    eng.wait_lens.append([512, time.monotonic(), True, None, cancel_s, None])
    eng.waiting = 1

    parked_ev = threading.Event()
    resume_gate = threading.Event()
    orig_take = eng._take_control

    def _wrapped_take(cancel, plen, after_epoch=None, new=False, **kw):
        if after_epoch is not None and cancel is cancel_l:
            # Verify all yield-park invariants while L is parked waiting to resume.
            assert eng.slot_busy[0] is True
            assert 0 in eng.slot_claims
            assert getattr(cancel_l, "_strata_admit_ticket", None) is None
            assert eng.slot_held[0] == prompt_l[:16384]
            expected_crc = prefix_crc32_zero_copy(prompt_l, 16384)
            assert eng.slot_held_crc[0][:2] == (16384, expected_crc)
            assert eng.slot_held_crc[0][2] is eng.slot_held[0]
            assert eng.slot_held_meta[0][0] == 16384
            assert eng.slot_held_meta[0][2] == expected_crc
            assert eng.slot_held_arr[0] is not None and len(eng.slot_held_arr[0][1]) == 16384
            parked_ev.set()
            assert resume_gate.wait(timeout=5.0)
        return (yield from orig_take(cancel, plen, after_epoch=after_epoch, new=new, **kw))

    eng._take_control = _wrapped_take

    out_l: list[int] = []
    err_l: list[BaseException] = []

    def _run_l():
        try:
            for x in eng.generate_batched(prompt_l, 4, {}, cancel_l):
                if x is not None:
                    out_l.append(x)
        except BaseException as exc:
            err_l.append(exc)

    th = threading.Thread(target=_run_l, daemon=True)
    th.start()

    # Wait until leg 1 BGENB is sent.
    deadline = time.monotonic() + 5.0
    while len(eng._stdin_cap.bin_headers) < 1 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(eng._stdin_cap.bin_headers) == 1
    assert eng._stdin_cap.bin_headers[0].startswith("BGENB 0 ")
    assert "nvme_key=k161" in eng._stdin_cap.bin_headers[0]
    assert len(overwrite_calls) == 1

    # Feed PP >= 16384 -> triggers BYIELD 0 -> engine responds YIELDED + DONE + BADM 0 0.
    eng.lines.put("PP 16384 32768 110.0 148945.0")
    deadline = time.monotonic() + 5.0
    while "BYIELD 0" not in eng._stdin_cap.text_lines and time.monotonic() < deadline:
        time.sleep(0.005)
    assert "BYIELD 0" in eng._stdin_cap.text_lines

    eng.lines.put("YIELDED 0 16384")
    eng.lines.put("DONE 16384 0 110.0 0.0 cancel")
    eng.lines.put("BADM 0 0")

    assert parked_ev.wait(timeout=5.0), "L did not park after YIELDED"

    # Simulate short request S taking and releasing ctl (advancing ctl_epoch) and clearing wait_lens.
    with eng.slot_cv:
        eng.wait_lens.clear()
        eng.waiting = 0
        eng.ctl_epoch += 1
        eng.slot_cv.notify_all()
    resume_gate.set()

    # Wait for resumed leg 2 command on stdin.
    deadline = time.monotonic() + 5.0
    while len(eng._stdin_cap.bin_headers) < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(eng._stdin_cap.bin_headers) == 2
    leg2_hdr = eng._stdin_cap.bin_headers[1]
    assert leg2_hdr.startswith("BGENB 0 "), f"resumed leg MUST send BGENB on same slot 0, got: {leg2_hdr!r}"
    assert "BGEND " not in leg2_hdr, f"resumed leg MUST NEVER send BGEND: {leg2_hdr!r}"
    assert "nvme_key=k161" in leg2_hdr
    assert f"bin={len(prompt_l)}" in leg2_hdr
    # _tier2_on_slot_overwrite MUST be skipped on yield resume!
    assert len(overwrite_calls) == 1

    # Complete leg 2.
    eng.lines.put("RESUME 16384")
    eng.lines.put("PP 32768 32768 210.0 156038.0")
    eng.lines.put("T 77")
    eng.lines.put("DONE 16384 1 100.0 8.0 stop")
    eng.lines.put("BADM 0 1")
    eng.slot_q[0].put("BT 0 78")
    eng.slot_q[0].put("BDONE 0 2 16.0 stop")

    th.join(timeout=5.0)
    assert not th.is_alive()
    assert not err_l, f"unexpected error: {err_l}"
    assert out_l == [77, 78]


# ---------------------------------------------------------------------------
# Test 4: No slot steal while yielded (pick_slot skips busy/claimed yielded slot)
# ---------------------------------------------------------------------------
def test_4_no_slot_steal_while_yielded():
    os.environ["STRATA_BGEN_BYIELD_AGX"] = "1"
    eng = _make_fake_engine(batch=2)

    prompt_l = [200 + (i % 509) for i in range(24576)]
    cancel_l = threading.Event()
    cancel_s = threading.Event()

    eng.wait_lens.append([256, time.monotonic(), True, None, cancel_s, None])
    eng.waiting = 1

    parked_ev = threading.Event()
    resume_gate = threading.Event()
    orig_take = eng._take_control

    def _wrapped_take(cancel, plen, after_epoch=None, new=False, **kw):
        if after_epoch is not None and cancel is cancel_l:
            parked_ev.set()
            assert resume_gate.wait(timeout=5.0)
        return (yield from orig_take(cancel, plen, after_epoch=after_epoch, new=new, **kw))

    eng._take_control = _wrapped_take

    err_l: list[BaseException] = []
    th = threading.Thread(
        target=lambda: _drain_gen(eng.generate_batched(prompt_l, 1, {}, cancel_l), err_l),
        daemon=True,
    )
    th.start()

    deadline = time.monotonic() + 5.0
    while not eng._stdin_cap.text_lines and time.monotonic() < deadline:
        time.sleep(0.005)
    eng.lines.put("PP 16384 24576 90.0 182044.0")
    deadline = time.monotonic() + 5.0
    while "BYIELD 0" not in eng._stdin_cap.text_lines and time.monotonic() < deadline:
        time.sleep(0.005)
    eng.lines.put("YIELDED 0 16384")
    eng.lines.put("DONE 16384 0 90.0 0.0 cancel")
    eng.lines.put("BADM 0 0")
    assert parked_ev.wait(timeout=5.0)

    # Even with exact prefix match on slot 0 and allow_lease_steal=True, pick_slot must NEVER steal slot 0!
    with eng.slot_cv:
        assert eng.slot_busy[0] is True
        assert 0 in eng.slot_claims
        picked_for_l_copy = eng.pick_slot(prompt_l, allow_lease_steal=True)
        assert picked_for_l_copy == 1
        eng.slot_busy[1] = True
        assert eng.pick_slot(prompt_l, allow_lease_steal=True) is None
        eng.slot_busy[1] = False
        eng.wait_lens.clear()
        eng.waiting = 0
        eng.ctl_epoch += 1
        eng.slot_cv.notify_all()

    resume_gate.set()
    deadline = time.monotonic() + 5.0
    while sum(1 for l in eng._stdin_cap.text_lines if l.startswith("BGEN 0 ")) < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    bgen_lines = [l for l in eng._stdin_cap.text_lines if l.startswith("BGEN ")]
    assert len(bgen_lines) == 2
    assert all(l.startswith("BGEN 0 ") for l in bgen_lines)

    eng.lines.put("T 11")
    eng.lines.put("DONE 8192 1 50.0 5.0 stop")
    eng.lines.put("BADM 0 0")
    th.join(timeout=5.0)
    assert not th.is_alive()
    assert not err_l


# ---------------------------------------------------------------------------
# Test 5: fair_o1 (STRATA_SCHED_FAIR_MAX_COLD=1) no-starvation for resumed new=False w/ after_epoch
# ---------------------------------------------------------------------------
def test_5_fair_o1_no_starvation_for_resumed_yield():
    os.environ["STRATA_SCHED_FAIR_MAX_COLD"] = "1"
    os.environ["STRATA_ADMIT_SHORT_FIRST"] = "4608"
    os.environ["STRATA_ADMIT_DRR_AGING"] = "1"
    os.environ["STRATA_BGEN_BYIELD_AGX"] = "1"

    eng = _make_fake_engine(batch=4)
    eng.ctl.acquire()  # Held initially by S1 (or L before release)
    eng.ctl_epoch = 10

    # Continuous new=True short requests waiting in wait_lens (S1 + S2 + S3).
    c_s1, c_s2, c_s3 = threading.Event(), threading.Event(), threading.Event()
    c_l = threading.Event()
    now = time.monotonic()
    with eng.slot_cv:
        e_s1 = [512, now - 0.03, True, None, c_s1, None]
        e_s2 = [512, now - 0.02, True, None, c_s2, None]
        e_s3 = [512, now - 0.01, True, None, c_s3, None]
        eng.wait_lens.extend([e_s1, e_s2, e_s3])
        eng.waiting = 3
        for e in (e_s1, e_s2, e_s3):
            eng._sched_entry_meta(e)

    # Resumed L enters _take_control(new=False, after_epoch=10).
    l_acquired = threading.Event()
    l_err: list[BaseException] = []

    def _run_l_take():
        try:
            gen = eng._take_control(c_l, 49152, after_epoch=10, new=False)
            ok = False
            try:
                while True:
                    next(gen)
            except StopIteration as st:
                ok = bool(st.value)
            assert ok is True
            l_acquired.set()
        except BaseException as exc:
            l_err.append(exc)
        finally:
            if eng.ctl.locked() and l_acquired.is_set():
                eng._release_control()

    th_l = threading.Thread(target=_run_l_take, daemon=True)
    th_l.start()

    # Wait until L is enqueued in wait_lens.
    deadline = time.monotonic() + 2.0
    while eng.waiting < 4 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert eng.waiting == 4

    # While ctl_epoch == 10 (S1 has NOT yet gone), L MUST NOT acquire even if ctl is momentarily checked.
    assert not l_acquired.is_set()

    # Now S1 takes control (advancing ctl_epoch to 11, leaving S1 removed while S2 and S3 remain waiting!)
    # and then releases control. Under the old fair_o1 bug, L starved forever behind S2 and S3!
    with eng.slot_cv:
        eng.wait_lens.remove(e_s1)
        eng.waiting -= 1
        eng.ctl_epoch = 11
    t_rel = time.monotonic()
    eng._release_control()

    assert l_acquired.wait(timeout=1.0), "fair_o1 starved resumed new=False entry behind new=True waiters!"
    wake_ms = (time.monotonic() - t_rel) * 1000.0
    assert wake_ms < 500.0, f"resumed entry woke too slowly ({wake_ms:.1f}ms)"
    th_l.join(timeout=2.0)
    assert not th_l.is_alive()
    assert not l_err


# ---------------------------------------------------------------------------
# Test 6: Cancel-after-yield clears slot_held/meta/crc + EngineDied on restart across yield
# ---------------------------------------------------------------------------
def test_6_cancel_after_yield_cleanup_and_engine_died():
    os.environ["STRATA_BGEN_BYIELD_AGX"] = "1"
    os.environ["STRATA_SLOT_HELD_FAST_META"] = "1"
    os.environ["STRATA_FAST_BINARY_PREFIX"] = "1"

    # --- 6a: Cancel while parked after yield clears slot_held + CRC/meta/arr and frees slot ---
    eng = _make_fake_engine(batch=2)
    prompt_l = [300 + (i % 251) for i in range(24576)]
    cancel_l = threading.Event()
    cancel_s = threading.Event()
    eng.wait_lens.append([256, time.monotonic(), True, None, cancel_s, None])
    eng.waiting = 1

    parked_ev = threading.Event()
    orig_take = eng._take_control

    def _wrapped_take_cancel(cancel, plen, after_epoch=None, new=False, **kw):
        if after_epoch is not None and cancel is cancel_l:
            assert len(eng.slot_held[0]) == 16384
            assert eng.slot_held_crc[0] is not None
            assert eng.slot_held_meta[0] is not None
            assert eng.slot_held_arr[0] is not None
            parked_ev.set()
            cancel_l.set()
        return (yield from orig_take(cancel, plen, after_epoch=after_epoch, new=new, **kw))

    eng._take_control = _wrapped_take_cancel

    err_a: list[BaseException] = []
    th_a = threading.Thread(
        target=lambda: _drain_gen(eng.generate_batched(prompt_l, 4, {}, cancel_l), err_a),
        daemon=True,
    )
    th_a.start()

    deadline = time.monotonic() + 5.0
    while not eng._stdin_cap.text_lines and time.monotonic() < deadline:
        time.sleep(0.005)
    eng.lines.put("PP 16384 24576 80.0 204800.0")
    deadline = time.monotonic() + 5.0
    while "BYIELD 0" not in eng._stdin_cap.text_lines and time.monotonic() < deadline:
        time.sleep(0.005)
    eng.lines.put("YIELDED 0 16384")
    eng.lines.put("DONE 16384 0 80.0 0.0 cancel")
    eng.lines.put("BADM 0 0")

    assert parked_ev.wait(timeout=5.0)
    th_a.join(timeout=5.0)
    assert not th_a.is_alive()
    assert not err_a
    assert eng.slot_held[0] == []
    assert eng.slot_held_crc[0] is None
    assert eng.slot_held_meta[0] is None
    assert eng.slot_held_arr[0] is None
    assert eng.slot_busy[0] is False
    assert 0 not in eng.slot_claims
    assert eng.slot_live[0] is None
    assert not eng.ctl.locked()

    # --- 6b: Engine restart (self.gen != born) across yield raises EngineDied and releases ctl ---
    eng2 = _make_fake_engine(batch=2)
    cancel_l2 = threading.Event()
    eng2.wait_lens.append([256, time.monotonic(), True, None, threading.Event(), None])
    eng2.waiting = 1

    orig_take2 = eng2._take_control

    def _wrapped_take_restart(cancel, plen, after_epoch=None, new=False, **kw):
        if after_epoch is not None and cancel is cancel_l2:
            with eng2.slot_cv:
                eng2.gen = 2  # Simulated restart while parked!
                eng2.wait_lens.clear()
                eng2.waiting = 0
                eng2.ctl_epoch += 1
                eng2.slot_cv.notify_all()
        return (yield from orig_take2(cancel, plen, after_epoch=after_epoch, new=new, **kw))

    eng2._take_control = _wrapped_take_restart

    err_b: list[BaseException] = []
    th_b = threading.Thread(
        target=lambda: _drain_gen(eng2.generate_batched(prompt_l, 4, {}, cancel_l2), err_b),
        daemon=True,
    )
    th_b.start()

    deadline = time.monotonic() + 5.0
    while not eng2._stdin_cap.text_lines and time.monotonic() < deadline:
        time.sleep(0.005)
    eng2.lines.put("PP 16384 24576 80.0 204800.0")
    deadline = time.monotonic() + 5.0
    while "BYIELD 0" not in eng2._stdin_cap.text_lines and time.monotonic() < deadline:
        time.sleep(0.005)
    eng2.lines.put("YIELDED 0 16384")
    eng2.lines.put("DONE 16384 0 80.0 0.0 cancel")
    eng2.lines.put("BADM 0 0")

    th_b.join(timeout=5.0)
    assert not th_b.is_alive()
    assert len(err_b) == 1 and isinstance(err_b[0], server_mod.EngineDied)
    assert not eng2.ctl.locked(), "ctl lock leaked after EngineDied on yield resume"


# ---------------------------------------------------------------------------
# Test 7: StdinBinQueue non-desync across interleaved BGENB + BYIELD + short BGENB + resumed BGENB
# ---------------------------------------------------------------------------
def test_7_stdin_bin_queue_non_desync_interleaved():
    os.environ["STRATA_BGEN_BYIELD_AGX"] = "1"
    os.environ["STRATA_BINARY_IPC"] = "1"
    os.environ["STRATA_IPC_DELTA"] = "1"

    eng = _make_fake_engine(batch=2)
    prompt_l = [1000 + (i % 1021) for i in range(20480)]
    prompt_s = [5000 + i for i in range(512)]
    cancel_l = threading.Event()
    cancel_s = threading.Event()

    l_leg1_sent = threading.Event()
    s_done = threading.Event()
    err_l: list[BaseException] = []
    err_s: list[BaseException] = []
    out_l: list[int] = []
    out_s: list[int] = []

    def _run_l():
        try:
            for x in eng.generate_batched(prompt_l, 2, {}, cancel_l):
                if x is not None:
                    out_l.append(x)
        except BaseException as exc:
            err_l.append(exc)

    def _run_s():
        try:
            for x in eng.generate_batched(prompt_s, 2, {}, cancel_s):
                if x is not None:
                    out_s.append(x)
        except BaseException as exc:
            err_s.append(exc)
        finally:
            s_done.set()

    th_l = threading.Thread(target=_run_l, daemon=True)
    th_l.start()

    # Wait for L leg 1 BGENB 0.
    deadline = time.monotonic() + 5.0
    while len(eng._stdin_cap.bin_headers) < 1 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert eng._stdin_cap.bin_headers[0].startswith("BGENB 0 ")
    l_leg1_sent.set()

    # Start S so it enters wait_lens while L is reading.
    th_s = threading.Thread(target=_run_s, daemon=True)
    th_s.start()
    deadline = time.monotonic() + 5.0
    while eng.waiting < 1 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert eng.waiting >= 1

    # Feed PP 16384 -> L emits BYIELD 0 -> engine replies YIELDED + DONE + BADM 0 0.
    eng.lines.put("PP 16384 20480 95.0 172463.0")
    deadline = time.monotonic() + 5.0
    while "BYIELD 0" not in eng._stdin_cap.text_lines and time.monotonic() < deadline:
        time.sleep(0.005)
    eng.lines.put("YIELDED 0 16384")
    eng.lines.put("DONE 16384 0 95.0 0.0 cancel")
    eng.lines.put("BADM 0 0")

    # S acquires ctl and sends BGENB 1.
    deadline = time.monotonic() + 5.0
    while len(eng._stdin_cap.bin_headers) < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert eng._stdin_cap.bin_headers[1].startswith("BGENB 1 ")

    # Complete S admission + decode.
    eng.lines.put("T 501")
    eng.lines.put("DONE 512 1 12.0 4.0 stop")
    eng.lines.put("BADM 1 1")
    eng.slot_q[1].put("BT 1 502")
    eng.slot_q[1].put("BDONE 1 2 8.0 stop")

    # L resumes on slot 0 and sends BGENB 0 (NEVER BGEND).
    deadline = time.monotonic() + 5.0
    while len(eng._stdin_cap.bin_headers) < 3 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert eng._stdin_cap.bin_headers[2].startswith("BGENB 0 ")

    # Complete L leg 2 + decode.
    eng.lines.put("RESUME 16384")
    eng.lines.put("T 901")
    eng.lines.put("DONE 4096 1 30.0 5.0 stop")
    eng.lines.put("BADM 0 1")
    eng.slot_q[0].put("BT 0 902")
    eng.slot_q[0].put("BDONE 0 2 10.0 stop")

    th_s.join(timeout=5.0)
    th_l.join(timeout=5.0)
    assert not th_s.is_alive() and not th_l.is_alive()
    assert not err_s and not err_l
    assert out_s == [501, 502]
    assert out_l == [901, 902]

    # Parse raw stdin byte stream with exact StdinBinQueue mirror: 0 framing errors, exact lockstep!
    frames = _parse_stdin_bin_queue_mirror(eng._stdin_cap.snapshot())
    assert len(frames) == 4, f"expected 4 wire frames (BGENB0, BYIELD0, BGENB1, BGENB0), got {[f[0] for f in frames]}"
    assert frames[0][0].startswith("BGENB 0 ") and frames[0][1] is True and frames[0][2] == prompt_l
    assert frames[1] == ("BYIELD 0", False, [])
    assert frames[2][0].startswith("BGENB 1 ") and frames[2][1] is True and frames[2][2] == prompt_s
    assert frames[3][0].startswith("BGENB 0 ") and frames[3][1] is True and frames[3][2] == prompt_l


# ---------------------------------------------------------------------------
# Test 8: Per-leg cooldown prevents 4K-chunk back-to-back BYIELD thrash on resume
# ---------------------------------------------------------------------------
def test_8_per_leg_cooldown_prevents_4k_chunk_thrash_and_env_override():
    os.environ["STRATA_BGEN_BYIELD_AGX"] = "1"
    assert badmit._bgen_byield_min_read() == 16384

    eng = _make_fake_engine(batch=2)
    prompt_l = [10 + (i % 991) for i in range(134678)]
    cancel_l = threading.Event()
    cancel_s = threading.Event()

    # Persistent shorter waiter with a free slot available across both legs.
    eng.wait_lens.append([512, time.monotonic(), True, None, cancel_s, None])
    eng.waiting = 1

    take_plens: list[int] = []
    orig_take = eng._take_control

    def _wrapped_take(cancel, plen, after_epoch=None, new=False, **kw):
        if after_epoch is not None and cancel is cancel_l:
            take_plens.append(plen)
            with eng.slot_cv:
                eng.ctl_epoch += 1
                eng.slot_cv.notify_all()
        return (yield from orig_take(cancel, plen, after_epoch=after_epoch, new=new, **kw))

    eng._take_control = _wrapped_take

    gen = eng.generate_batched(prompt_l, 1, {}, cancel_l)

    # Leg 1: reaches 16384 -> triggers first BYIELD, then engine parks at 22528.
    eng.lines.put("PP 16384 134678 100.0 163840.0")
    assert next(gen) is None
    assert [l for l in eng._stdin_cap.text_lines if l.startswith("BYIELD ")] == ["BYIELD 0"]

    eng.lines.put("YIELDED 0 22528")
    eng.lines.put("DONE 22528 0 147.7 152525.0 cancel")
    eng.lines.put("BADM 0 0")

    # Leg 2 resumes at 22528: +4096 (26624), +8192 (30720), +12288 (34816) MUST NOT re-trigger BYIELD!
    eng.lines.put("RESUME 22528")
    eng.lines.put("PP 26624 134678 40.0 102400.0")
    assert next(gen) is None
    assert take_plens == [134678 - 22528]
    assert [l for l in eng._stdin_cap.text_lines if l.startswith("BYIELD ")] == ["BYIELD 0"]

    eng.lines.put("PP 30720 134678 80.0 102400.0")
    assert next(gen) is None
    assert [l for l in eng._stdin_cap.text_lines if l.startswith("BYIELD ")] == ["BYIELD 0"]

    eng.lines.put("PP 34816 134678 120.0 102400.0")
    assert next(gen) is None
    assert [l for l in eng._stdin_cap.text_lines if l.startswith("BYIELD ")] == ["BYIELD 0"]

    # Eligible again ONLY once per-leg delta reaches +16384 -> 38912!
    eng.lines.put("PP 38912 134678 160.0 102400.0")
    assert next(gen) is None
    assert [l for l in eng._stdin_cap.text_lines if l.startswith("BYIELD ")] == ["BYIELD 0", "BYIELD 0"]

    # Finish leg 2 cleanly.
    eng.lines.put("T 42")
    eng.lines.put("DONE 112150 1 600.0 5.0 stop")
    eng.lines.put("BADM 0 0")
    toks = [x for x in gen if x is not None]
    assert toks == [42]

    # Verify STRATA_BGEN_BYIELD_MIN_READ env override (e.g. 32768) and warm RESUME anchor.
    os.environ["STRATA_BGEN_BYIELD_MIN_READ"] = "32768"
    assert badmit._bgen_byield_min_read() == 32768

    eng2 = _make_fake_engine(batch=2)
    eng2.wait_lens.append([512, time.monotonic(), True, None, threading.Event(), None])
    eng2.waiting = 1
    gen2 = eng2.generate_batched(prompt_l, 1, {}, threading.Event())

    # Warm prefix reuse of 20000: +16384 (36384) < 32768 must NOT yield; +32768 (52768) DOES yield.
    eng2.lines.put("RESUME 20000")
    eng2.lines.put("PP 36384 134678 90.0 182044.0")
    assert next(gen2) is None
    assert [l for l in eng2._stdin_cap.text_lines if l.startswith("BYIELD ")] == []

    eng2.lines.put("PP 52768 134678 180.0 182044.0")
    assert next(gen2) is None
    assert [l for l in eng2._stdin_cap.text_lines if l.startswith("BYIELD ")] == ["BYIELD 0"]

    eng2.lines.put("T 88")
    eng2.lines.put("DONE 114678 1 500.0 5.0 stop")
    eng2.lines.put("BADM 0 0")
    assert [x for x in gen2 if x is not None] == [88]

    # Invalid / non-positive override falls back safely to default 16384.
    os.environ["STRATA_BGEN_BYIELD_MIN_READ"] = "0"
    assert badmit._bgen_byield_min_read() == 16384
    os.environ["STRATA_BGEN_BYIELD_MIN_READ"] = "bogus"
    assert badmit._bgen_byield_min_read() == 16384


def test_9_max_yields_and_max_read_env_caps():
    """Opt-in STRATA_BGEN_BYIELD_MAX_YIELDS and STRATA_BGEN_BYIELD_MAX_READ cap heavy-prompt yields."""
    os.environ["STRATA_BGEN_BYIELD_AGX"] = "1"
    # Default behavior unchanged when unset or 0.
    assert badmit._bgen_byield_max_yields(134678, 2) == 4
    assert badmit._bgen_byield_max_read() == 0

    os.environ["STRATA_BGEN_BYIELD_MAX_YIELDS"] = "2"
    assert badmit._bgen_byield_max_yields(134678, 2) == 2
    os.environ["STRATA_BGEN_BYIELD_MAX_YIELDS"] = "0"
    assert badmit._bgen_byield_max_yields(134678, 2) == 4
    os.environ["STRATA_BGEN_BYIELD_MAX_YIELDS"] = "bogus"
    assert badmit._bgen_byield_max_yields(134678, 2) == 4

    os.environ["STRATA_BGEN_BYIELD_MAX_READ"] = "49152"
    assert badmit._bgen_byield_max_read() == 49152

    eng = _make_fake_engine(batch=2)
    prompt_l = list(range(100, 100 + 134678))
    cancel_l = threading.Event()
    eng.wait_lens.append([512, time.monotonic(), True, None, threading.Event(), None])
    eng.waiting = 1
    orig_take = eng._take_control

    def _wrapped_take(cancel, plen, after_epoch=None, new=False, **kw):
        if after_epoch is not None and cancel is cancel_l:
            with eng.slot_cv:
                eng.ctl_epoch += 1
                eng.slot_cv.notify_all()
        return (yield from orig_take(cancel, plen, after_epoch=after_epoch, new=new, **kw))

    eng._take_control = _wrapped_take
    gen = eng.generate_batched(prompt_l, 1, {}, cancel_l)

    # 32768 <= 49152: allowed to BYIELD.
    eng.lines.put("PP 32768 134678 120.0 163840.0")
    assert next(gen) is None
    assert [l for l in eng._stdin_cap.text_lines if l.startswith("BYIELD ")] == ["BYIELD 0"]

    eng.lines.put("YIELDED 0 36864")
    eng.lines.put("DONE 36864 0 150.0 150000.0 cancel")
    eng.lines.put("BADM 0 0")

    # Resumes at 36864; next eligible delta (+16384) lands at 53248 > 49152 -> MUST NOT yield!
    eng.lines.put("RESUME 36864")
    eng.lines.put("PP 53248 134678 200.0 163840.0")
    assert next(gen) is None
    assert [l for l in eng._stdin_cap.text_lines if l.startswith("BYIELD ")] == ["BYIELD 0"]

    eng.lines.put("T 77")
    eng.lines.put("DONE 97814 1 600.0 5.0 stop")
    eng.lines.put("BADM 0 0")
    assert [x for x in gen if x is not None] == [77]

    os.environ["STRATA_BGEN_BYIELD_MAX_READ"] = "0"
    assert badmit._bgen_byield_max_read() == 0
    os.environ["STRATA_BGEN_BYIELD_MAX_READ"] = "bogus"
    assert badmit._bgen_byield_max_read() == 0


def _drain_gen(gen, err_out: list[BaseException]) -> list[int]:
    out: list[int] = []
    try:
        for x in gen:
            if x is not None:
                out.append(x)
    except BaseException as exc:
        err_out.append(exc)
    return out
