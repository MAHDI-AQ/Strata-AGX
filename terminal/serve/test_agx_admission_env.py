"""Hostile unit & concurrency tests for admission, env propagation, vision workers, and BurstEdit:
  - Full cfg["env"] STRATA_* propagation + frozen import-time global refresh (server, server_parts.*, frontend)
  - Zero COALESCE_* silent default drift
  - Dead/asymmetric alias harmonization (TBW GB vs GiB, idle_shadow_sync, engine teardown waits)
  - SseKeepalivePump clean wiring in AgxFastSseHandler (emits keepalives, thread-safe lock, 0 thread leaks)
  - badmit.py concurrency races (_ctl_* guarded by holding, _stats_lock on progress/last) & per-request _agx_has_vision
  - Opt-in STRATA_VISION_STREAM_WORKERS=1 (eliminates ENCB convoy, concurrent work-stealing, full-res untouched)
  - Opt-in STRATA_ADMIT_VISION_FAIR_QUOTA=N (prevents ADMIT_SHORT_FIRST starvation, ViT strictly off self.ctl)
"""
from __future__ import annotations

import collections
import contextlib
import io
import os
import queue
import sys
import threading
import time
import types
import unittest
from pathlib import Path

try:
    import pytest
except ImportError:  # the minimal serving runtime check runs unittest with the runtime requirements only
    raise unittest.SkipTest("needs pytest (fixtures and raises)")

SERVE_DIR = Path(__file__).resolve().parent
if str(SERVE_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR.parent))

from serve import agx as agx_pkg  # noqa: E402
from serve import frontend as srv_frontend  # noqa: E402
from serve.agx import badmit as agx_badmit  # noqa: E402
from serve.agx import lora_api as agx_lora  # noqa: E402
from serve.agx import nvme_tier as agx_nvme  # noqa: E402
from serve.agx import prediction_shadow as agx_pred  # noqa: E402
from serve.agx import sse_fast as agx_sse  # noqa: E402
from serve.agx import vision_batch_delta as agx_vbd  # noqa: E402
from serve import nvme_reaper  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Track U: Full cfg["env"] propagation, frozen global refresh, 0 COALESCE drift
# ---------------------------------------------------------------------------

def test_cfg_env_propagation_refreshes_frozen_globals_without_coalesce_drift(monkeypatch):
    keys = [
        "STRATA_STREAM_WRITE_TIMEOUT_S",
        "STRATA_ENGINE_STALL_S",
        "STRATA_VISION_READY_S",
        "STRATA_VISION_ENCODE_S",
        "STRATA_ENGINE_READY_S",
        "STRATA_PEER_STALL_S",
        "STRATA_START_RETRIES",
        "STRATA_ENGINE_QUIT_WAIT_S",
        "STRATA_ENGINE_TERM_WAIT_S",
        "STRATA_ENGINE_KILL_WAIT_S",
        "STRATA_PAR_COUNTERS",
        "STRATA_BATCH_TRACE",
        "STRATA_TOOL_ARGS_AS_WRITTEN",
        "STRATA_HTTP_BACKLOG",
        "STRATA_COALESCE_PREFILL",
        "STRATA_COALESCE_TOKENS",
        "STRATA_COALESCE_WAIT_MS",
        "STRATA_COALESCE_MIN_REQS",
        "STRATA_COALESCE_BURST_MS",
        "CUDA_VISIBLE_DEVICES",
    ]
    for k in keys:
        monkeypatch.delenv(k, raising=False)

    class DummyServer:
        request_queue_size = 5

    class DummyWrittenCalls:
        enabled = True

    monkeypatch.setattr(srv_frontend.WRITTEN_CALLS, "enabled", srv_frontend.WRITTEN_CALLS.enabled)

    fake_server_ns = {
        "STREAM_WRITE_TIMEOUT_S": 30.0,
        "ENGINE_STALL_S": 60.0,
        "VISION_READY_S": 30.0,
        "VISION_ENCODE_S": 60.0,
        "ENGINE_READY_S": 120.0,
        "PEER_STALL_S": 60.0,
        "START_RETRIES": 2,
        "ENGINE_QUIT_WAIT_S": 5.0,
        "ENGINE_TERM_WAIT_S": 5.0,
        "ENGINE_KILL_WAIT_S": 2.0,
        "PAR_COUNTERS": False,
        "_BTRACE": False,
        "WRITTEN_CALLS": DummyWrittenCalls(),
        "Server": DummyServer,
        # Existing upstream server defaults that MUST NOT be drifted when STRATA_COALESCE_* unset!
        "COALESCE_PREFILL": True,
        "COALESCE_TOKENS": 8192,
        "COALESCE_WAIT_MS": 42,
        "COALESCE_MIN_REQS": 3,
        "COALESCE_BURST_MS": 99,
    }
    monkeypatch.setattr(agx_pkg, "_SERVER_NS", fake_server_ns)
    monkeypatch.setattr(agx_badmit, "_SERVER_NS", fake_server_ns)

    cfg = {
        "env": {
            "STRATA_STREAM_WRITE_TIMEOUT_S": "145.5",
            "STRATA_ENGINE_STALL_S": "320",
            "STRATA_VISION_READY_S": "75",
            "STRATA_VISION_ENCODE_S": "180",
            "STRATA_ENGINE_READY_S": "420",
            "STRATA_PEER_STALL_S": "210",
            "STRATA_START_RETRIES": "5",
            "STRATA_ENGINE_QUIT_WAIT_S": "11",
            "STRATA_ENGINE_TERM_WAIT_S": "9",
            "STRATA_ENGINE_KILL_WAIT_S": "4",
            "STRATA_PAR_COUNTERS": "1",
            "STRATA_BATCH_TRACE": "1",
            "STRATA_TOOL_ARGS_AS_WRITTEN": "0",
            "STRATA_HTTP_BACKLOG": "256",
            # Non-STRATA key MUST NOT leak into os.environ (test_agx_serve_env_badmit_and_lora_race invariant!)
            "CUDA_VISIBLE_DEVICES": "2,1,3,0",
        }
    }

    applied = agx_pkg.propagate_cfg_env(cfg)
    assert "STRATA_ENGINE_STALL_S" in applied
    assert "STRATA_TOOL_ARGS_AS_WRITTEN" in applied
    assert "CUDA_VISIBLE_DEVICES" not in os.environ

    agx_pkg.refresh_all_env_settings(cfg)

    assert fake_server_ns["STREAM_WRITE_TIMEOUT_S"] == pytest.approx(145.5)
    assert fake_server_ns["ENGINE_STALL_S"] == pytest.approx(320.0)
    assert fake_server_ns["VISION_READY_S"] == pytest.approx(75.0)
    assert fake_server_ns["VISION_ENCODE_S"] == pytest.approx(180.0)
    assert fake_server_ns["ENGINE_READY_S"] == pytest.approx(420.0)
    assert fake_server_ns["PEER_STALL_S"] == pytest.approx(210.0)
    assert fake_server_ns["START_RETRIES"] == 5
    assert fake_server_ns["ENGINE_QUIT_WAIT_S"] == pytest.approx(11.0)
    assert fake_server_ns["ENGINE_TERM_WAIT_S"] == pytest.approx(9.0)
    assert fake_server_ns["ENGINE_KILL_WAIT_S"] == pytest.approx(4.0)
    assert fake_server_ns["PAR_COUNTERS"] is True
    assert fake_server_ns["_BTRACE"] is True
    assert fake_server_ns["WRITTEN_CALLS"].enabled is False
    assert srv_frontend.WRITTEN_CALLS.enabled is False
    assert DummyServer.request_queue_size == 256

    # Flip STRATA_TOOL_ARGS_AS_WRITTEN=1 -> BOTH server_ns AND serve.frontend.WRITTEN_CALLS become True!
    monkeypatch.setenv("STRATA_TOOL_ARGS_AS_WRITTEN", "1")
    agx_pkg.refresh_all_env_settings({"env": {"STRATA_TOOL_ARGS_AS_WRITTEN": "1"}})
    assert fake_server_ns["WRITTEN_CALLS"].enabled is True
    assert srv_frontend.WRITTEN_CALLS.enabled is True

    # ZERO COALESCE_* silent default drift when STRATA_COALESCE_* are NOT in cfg["env"]!
    assert fake_server_ns["COALESCE_PREFILL"] is True
    assert fake_server_ns["COALESCE_TOKENS"] == 8192
    assert fake_server_ns["COALESCE_WAIT_MS"] == 42
    assert fake_server_ns["COALESCE_MIN_REQS"] == 3
    assert fake_server_ns["COALESCE_BURST_MS"] == 99

    # Explicit STRATA_COALESCE_* DOES update them when explicitly configured.
    monkeypatch.setenv("STRATA_COALESCE_TOKENS", "16384")
    monkeypatch.setenv("STRATA_COALESCE_WAIT_MS", "12")
    agx_pkg.refresh_all_env_settings({"env": {"STRATA_COALESCE_TOKENS": "16384", "STRATA_COALESCE_WAIT_MS": "12"}})
    assert fake_server_ns["COALESCE_TOKENS"] == 16384
    assert fake_server_ns["COALESCE_WAIT_MS"] == 12


# ---------------------------------------------------------------------------
# 2. Track U: TBW GB (10^9) vs GiB (1024^3) & idle_shadow_sync harmonization
# ---------------------------------------------------------------------------

def test_tbw_gb_vs_gib_and_idle_shadow_sync_harmonization(monkeypatch, tmp_path):
    for k in (
        "STRATA_NVME_TBW_SOFT_GB",
        "STRATA_TBW_SOFT_GB_DAY",
        "STRATA_NVME_TBW_HARD_GB",
        "STRATA_NVME_DAILY_BUDGET_GIB",
        "STRATA_NVME_IDLE_SHADOW_SYNC",
        "STRATA_IDLE_SHADOW_SYNC",
    ):
        monkeypatch.delenv(k, raising=False)

    # Decimal GB (10^9) canonical vs legacy soft alias.
    monkeypatch.setenv("STRATA_TBW_SOFT_GB_DAY", "125")
    assert agx_nvme._tbw_soft_gb() == pytest.approx(125.0)
    monkeypatch.setenv("STRATA_NVME_TBW_SOFT_GB", "220")
    assert agx_nvme._tbw_soft_gb() == pytest.approx(220.0)

    # Hard budget: STRATA_NVME_TBW_HARD_GB is decimal GB (10^9), STRATA_NVME_DAILY_BUDGET_GIB is binary GiB (1024^3).
    monkeypatch.setenv("STRATA_NVME_TBW_HARD_GB", "200")
    assert agx_nvme._tbw_hard_bytes() == 200 * 1_000_000_000
    monkeypatch.delenv("STRATA_NVME_TBW_HARD_GB")
    monkeypatch.setenv("STRATA_NVME_DAILY_BUDGET_GIB", "100")
    assert agx_nvme._tbw_hard_bytes() == 100 * (1024 ** 3)

    # DailyTbwBudget in nvme_reaper.py matches exact same decimal GB vs binary GiB contract,
    # with canonical STRATA_NVME_TBW_HARD_GB taking precedence over legacy STRATA_NVME_DAILY_BUDGET_GIB.
    b_gib = nvme_reaper.DailyTbwBudget(str(tmp_path / "b1"))
    assert b_gib.daily_budget_bytes == 100 * (1024 ** 3)
    monkeypatch.setenv("STRATA_NVME_TBW_HARD_GB", "200")
    b_both = nvme_reaper.DailyTbwBudget(str(tmp_path / "b_both"))
    assert b_both.daily_budget_bytes == 200 * 1_000_000_000
    monkeypatch.delenv("STRATA_NVME_DAILY_BUDGET_GIB")
    monkeypatch.setenv("STRATA_NVME_TBW_HARD_GB", "150")
    b_gb = nvme_reaper.DailyTbwBudget(str(tmp_path / "b2"))
    assert b_gb.daily_budget_bytes == 150 * 1_000_000_000
    monkeypatch.delenv("STRATA_NVME_TBW_HARD_GB")
    monkeypatch.setenv("STRATA_NVME_TBW_SOFT_GB", "150")
    b_soft_only = nvme_reaper.DailyTbwBudget(str(tmp_path / "b_soft"))
    assert b_soft_only.daily_budget_bytes == 200 * 1_000_000_000

    # Idle shadow sync canonical + legacy alias.
    monkeypatch.setenv("STRATA_IDLE_SHADOW_SYNC", "1")
    assert agx_nvme._idle_shadow_sync_enabled() is True
    monkeypatch.setenv("STRATA_NVME_IDLE_SHADOW_SYNC", "0")
    assert agx_nvme._idle_shadow_sync_enabled() is False


# ---------------------------------------------------------------------------
# 3. Track U: SseKeepalivePump clean wiring & 0 leaked threads
# ---------------------------------------------------------------------------

def test_sse_keepalive_pump_wired_thread_safe_and_zero_leaks(monkeypatch):
    monkeypatch.setenv("STRATA_SSE_KEEPALIVE_S", "0.02")
    agx_sse._refresh_env_settings()

    class FakeWFile:
        def __init__(self):
            self.chunks = []
            self.lock_check = threading.Lock()
            self.concurrent_overlap = False

        def write(self, data: bytes):
            if not self.lock_check.acquire(blocking=False):
                self.concurrent_overlap = True
                self.lock_check.acquire()
            try:
                time.sleep(0.002)
                self.chunks.append(bytes(data))
            finally:
                self.lock_check.release()
            return len(data)

        def flush(self):
            pass

    wfile = FakeWFile()
    cancel = threading.Event()
    sse_started = {"n": 0}
    disconnected = {"n": 0}

    def ensure_sse():
        sse_started["n"] += 1

    def on_disconnect():
        disconnected["n"] += 1

    pump = agx_sse.SseKeepalivePump(
        0.02, ensure_sse, wfile, cancel, on_disconnect, connection=None
    )
    writer = agx_sse._KeepaliveLockedWriter(wfile, pump)
    base_threads = threading.active_count()
    pump.start()
    try:
        # Pause longer than interval_s so pump emits at least one keepalive, then interleave writes.
        time.sleep(0.06)
        for i in range(4):
            writer.write(f"data: {i}\n\n".encode("utf-8"))
            writer.flush()
            time.sleep(0.03)
    finally:
        pump.stop()

    assert not wfile.concurrent_overlap, "keepalive write overlapped payload write!"
    assert any(b": keepalive" in c or c == b":\n\n" for c in wfile.chunks), f"no keepalive emitted: {wfile.chunks}"
    assert sse_started["n"] >= 1
    assert disconnected["n"] == 0
    time.sleep(0.05)
    assert threading.active_count() <= base_threads

    monkeypatch.setenv("STRATA_SSE_KEEPALIVE_S", "0")
    agx_sse._refresh_env_settings()


def _make_bound_badmit_engine_cls(monkeypatch, extra_ns: dict | None = None):
    """Install REAL `serve.agx.badmit` methods onto a fresh DummyEngine class (no mocked logic!)."""
    class DummyErr(Exception):
        pass

    class DummyEngine:
        OWN_SLOT_WAIT_S = 0.0
        TURN_ID = 151645

        def __init__(self, batch: int = 16):
            self.batch = batch
            self.gen = 1
            self.slot_read = True
            self.slot_cv = threading.Condition()
            self.ctl = threading.Lock()
            self.wlock = threading.Lock()
            self.slot_busy = [False] * batch
            self.slot_claims = set()
            self.slot_live = [None] * batch
            self.slot_held = [[] for _ in range(batch)]
            self.slot_used = [0] * batch
            self.slot_tick = 0
            self.batch_eos_ids = set()
            self.slot_q = [queue.Queue() for _ in range(batch)]
            self.lines = queue.Queue()
            self.wait_lens = []
            self.arrivals = collections.deque()
            self.waiting = 0
            self.ctl_epoch = 0
            self.admitting = 0
            self.last = {}
            self.progress = {"state": "idle"}
            self._ctl_mode = None
            self._ctl_result = None
            self._yielded = None
            self._ctl_erred = False

        def alive(self):
            return True

        def _release_preslot(self, _cancel):
            pass

        def _reap_orphan_slots(self):
            pass

        def _release_slot_when_done(self, slot, _cancel, _born):
            with self.slot_cv:
                self.slot_busy[slot] = False
                self.slot_claims.discard(slot)
                self.slot_live[slot] = None

        def _set_slot_held(self, slot, toks, **_kw):
            self.slot_held[slot] = list(toks)

        def _apply_bdone(self, f):
            with self._stats_lock():
                self.last = {"bdone": f}

        def _raise_if_closed_under(self, *_a, **_kw):
            pass

        def pen_from_key(self, *_a, **_kw):
            return ""

        def _parse_done(self, line):
            return {"raw": line, "prompt_tokens": 8, "generated": 1}

        def _engine_nvme_flag(self, *_a, **_kw):
            return False

        def _pre_admit_nvme(self, *_a, **_kw):
            pass

        def sampling_keys(self, *_a, **_kw):
            return ""

        def _done_finish(self):
            return "stop"

        def _release_base_singleflight(self, *_a, **_kw):
            pass

        def _finish_slot_done(self, *_a, **_kw):
            pass

        def generate_batched(self, *_a, **_kw):
            return iter(())

    fake_ns = {
        "StrataEngine": DummyEngine,
        "HOLD_KEY": "hold",
        "LPLines": lambda *_a, **_kw: types.SimpleNamespace(feed=lambda *_x: False, take=lambda: None),
        "top_logprobs": lambda *_a, **_kw: [],
        "EngineDied": DummyErr,
        "EngineClosing": DummyErr,
        "EngineNonFinite": DummyErr,
        "QueueWaitExpired": DummyErr,
        "GpuBusy": DummyErr,
        "carry_leg": lambda *_a, **_kw: None,
        "add_carry": lambda *_a, **_kw: None,
        "prefill_leg_stats": lambda *_a, **_kw: None,
        "btrace": lambda *_a, **_kw: None,
        "_timeout_env": lambda _n, d: d,
        "ADMIT_SHORT_FIRST": 0,
        "ADMIT_MAX_WAIT_S": 30.0,
        "ADMIT_FIFO": False,
        "ADMIT_INTERLEAVE_AGED": False,
        "BATCH_ADMIT": False,
        "COALESCE_PREFILL": 0,
        "ENGINE_STALL_S": 30.0,
    }
    if extra_ns:
        fake_ns.update(extra_ns)
    orig_ns = agx_badmit._SERVER_NS
    monkeypatch.setattr(agx_badmit, "_SERVER_NS", fake_ns)
    agx_badmit.install(fake_ns)
    if extra_ns:
        fake_ns.update(extra_ns)
    # Restore _SERVER_NS automatically when monkeypatch tears down.
    monkeypatch.setattr(agx_badmit, "_SERVER_NS", fake_ns)
    assert orig_ns is not None
    return DummyEngine, fake_ns


# ---------------------------------------------------------------------------
# 4. Track U: REAL badmit.py concurrency (_ctl_* holding guard + _stats_lock) & _agx_has_vision
# ---------------------------------------------------------------------------

def test_badmit_concurrency_guards_and_per_request_vision_isolation(monkeypatch):
    # Behavioral stress test against REAL `badmit.py` `StrataEngine.generate_batched`:
    # 12 concurrent `in_cohort` followers (`holding=False`) run `generate_batched` while a
    # concurrent `BGENI` thread holds `self.ctl` and owns `_ctl_mode/_ctl_result/_yielded/_ctl_erred`
    # + mutates `self.progress`/`self.last` under `_stats_lock()`.
    DummyEngine, _ = _make_bound_badmit_engine_cls(monkeypatch, extra_ns={"BATCH_ADMIT": True})
    eng = DummyEngine(batch=16)

    # Override ONLY `_take_control` on this instance to hand each follower a pre-admitted cohort ticket
    # (so `generate_batched` takes the REAL `in_cohort = True`, `holding = False` branch!).
    def fake_take_control(cancel, *_a, **_kw):
        cancel._strata_admit_ticket = cancel._test_ticket
        if False:
            yield None
        return True

    eng._take_control = fake_take_control

    errors = []
    stop_holder = threading.Event()
    holder_ready = threading.Event()

    def bgeni_ctl_holder():
        with eng.ctl:
            eng._ctl_mode = "bgeni_live"
            eng._ctl_result = ("BGENI_SENTINEL", True)
            eng._yielded = "BGENI_YIELD"
            eng._ctl_erred = False
            holder_ready.set()
            i = 0
            while not stop_holder.is_set():
                i += 1
                if (
                    eng._ctl_mode != "bgeni_live"
                    or eng._ctl_result != ("BGENI_SENTINEL", True)
                    or eng._yielded != "BGENI_YIELD"
                    or eng._ctl_erred is not False
                ):
                    errors.append(
                        f"_ctl_* clobbered by in_cohort follower! mode={eng._ctl_mode!r} "
                        f"res={eng._ctl_result!r} yld={eng._yielded!r} err={eng._ctl_erred!r}"
                    )
                    break
                with eng._stats_lock():
                    eng.last = {"holder_iter": i}
                    eng.progress = {"state": "bgeni", "iter": i}
                time.sleep(0.0005)

    holder_thr = threading.Thread(target=bgeni_ctl_holder, daemon=True)
    holder_thr.start()
    assert holder_ready.wait(timeout=2.0)

    def cohort_follower(slot_idx: int):
        try:
            for rnd in range(4):
                cancel = threading.Event()
                tk = agx_badmit.AdmitTicket(None, cancel, [1, 2, 3], 3, "", None, 4, eng.gen)
                tk.slot = slot_idx
                tk.outcome = "cohort"
                tk.admit_done = {"slot": slot_idx, "round": rnd}
                cancel._test_ticket = tk
                with eng.slot_cv:
                    eng.slot_busy[slot_idx] = True
                    eng.slot_claims.add(slot_idx)
                eng.slot_q[slot_idx].put(f"BT {slot_idx} {100 + slot_idx}")
                eng.slot_q[slot_idx].put(f"BDONE {slot_idx} ok")
                toks = list(eng.generate_batched([1, 2, 3], 4, {}, cancel))
                if toks != [100 + slot_idx]:
                    errors.append(f"slot {slot_idx} unexpected tokens: {toks!r}")
        except BaseException as exc:
            errors.append(f"follower {slot_idx}: {exc!r}")

    followers = [threading.Thread(target=cohort_follower, args=(s,)) for s in range(12)]
    for t in followers:
        t.start()
    for t in followers:
        t.join(timeout=10.0)
    stop_holder.set()
    holder_thr.join(timeout=5.0)
    assert not errors, f"badmit in_cohort concurrency errors: {errors}"

    # Stress-test 32 concurrent vision + text threads through lora_api's ContextVar/cancel isolation.
    iso_errors = []

    def worker(idx: int):
        is_vis = (idx % 2 == 0)
        cancel = types.SimpleNamespace(_agx_has_vision=is_vis)
        tok = agx_lora._AGX_HAS_VISION_CV.set(is_vis)
        try:
            for _ in range(50):
                time.sleep(0.0005)
                if bool(getattr(cancel, "_agx_has_vision", False)) != is_vis:
                    iso_errors.append(f"cancel bleed at {idx}")
                if bool(agx_lora._AGX_HAS_VISION_CV.get()) != is_vis:
                    iso_errors.append(f"contextvar bleed at {idx}")
        except BaseException as exc:
            iso_errors.append(f"worker {idx}: {exc!r}")
        finally:
            agx_lora._AGX_HAS_VISION_CV.reset(tok)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(32)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not iso_errors, f"vision isolation errors: {iso_errors}"


# ---------------------------------------------------------------------------
# 5. Track R: STRATA_VISION_STREAM_WORKERS=1 bypasses ENCB convoy w/ full-res intact
# ---------------------------------------------------------------------------

def test_vision_stream_workers_bypasses_encb_and_fans_out_full_res(monkeypatch, tmp_path):
    # Default MUST be 0 (off / upstream-identical).
    monkeypatch.delenv("STRATA_VISION_STREAM_WORKERS", raising=False)
    agx_vbd._refresh_env_settings()
    assert agx_vbd.vision_stream_workers_enabled() is False

    # Enable opt-in STRATA_VISION_STREAM_WORKERS=1.
    monkeypatch.setenv("STRATA_VISION_STREAM_WORKERS", "1")
    agx_vbd._refresh_env_settings()
    assert agx_vbd.vision_stream_workers_enabled() is True

    # Fake 2-worker vision pool where each full-res encode takes 40 ms.
    encb_calls = []
    stream_calls = []
    call_lock = threading.Lock()

    class FakeWorker:
        def __init__(self, wid: int, cdir: Path):
            self.wid = wid
            self.cache_dir = cdir
            self._lock = threading.Lock()

        def encode_batch_to(self, items, plan=None):
            encb_calls.append((self.wid, len(items)))
            raise AssertionError("ENCB must be bypassed when STRATA_VISION_STREAM_WORKERS=1!")

        def encode_bytes_to(self, data: bytes, img_name: str, out_name: str):
            with self._lock:
                time.sleep(0.04)
                out_p = self.cache_dir / out_name
                out_p.write_bytes(b"SVE1" + len(data).to_bytes(4, "little") + data[:16])
                with call_lock:
                    stream_calls.append((self.wid, len(data)))
                return 920

    class FakeSlot:
        def __init__(self, idx: int, worker: FakeWorker):
            self.index = idx
            self.worker = worker
            self.busy = False

    class FakeVisionPool:
        def __init__(self, cdir: Path):
            self.dir = cdir
            self._slots = [FakeSlot(0, FakeWorker(0, cdir)), FakeSlot(1, FakeWorker(1, cdir))]
            self._slot_cv = threading.Condition()
            self.cache = {}
            self.cache_lock = threading.Lock()
            self._cache_hits = 0
            self._cache_misses = 0
            self.cache_batches = 0
            self._tid = 0

        @contextlib.contextmanager
        def batch(self):
            yield

        def _ensure_dir(self):
            self.dir.mkdir(parents=True, exist_ok=True)

        def _normalize_source(self, src):
            return bytes(src)

        def _next_temp_id(self):
            with self.cache_lock:
                self._tid += 1
                return self._tid

        def _trim_cache_locked(self, held):
            pass

        def _is_image_format_error(self, exc):
            return False

        def _acquire_worker(self, tried):
            with self._slot_cv:
                while True:
                    for s in self._slots:
                        if not s.busy and s.index not in tried:
                            s.busy = True
                            return s
                    if all(s.index in tried for s in self._slots):
                        return None
                    self._slot_cv.wait(timeout=0.01)

        def _release_worker(self, slot, healthy=True):
            with self._slot_cv:
                slot.busy = False
                self._slot_cv.notify_all()

    pool = FakeVisionPool(tmp_path)
    batcher = agx_vbd.DynamicVisionMicroBatcher(
        pool,
        dynamic_batch=True,
        patch_delta_cache=False,
        stream_workers=True,
        window_ms=50.0,
        max_images=8,
    )

    # 4 distinct full-res byte payloads (zero downscale check: exact lengths preserved!).
    payloads = [bytes([(i + 1) & 0xFF]) * (256 * 1024 + i * 17) for i in range(4)]
    t0 = time.monotonic()
    results = batcher.encode_all(payloads)
    wall = time.monotonic() - t0
    batcher.close()

    assert not encb_calls, "ENCB was called despite STRATA_VISION_STREAM_WORKERS=1"
    assert len(stream_calls) == 4
    # Both workers participated concurrently via dynamic work-stealing!
    assert {w for w, _ in stream_calls} == {0, 1}
    # Full-res payload lengths preserved verbatim (zero downscale!).
    assert sorted(sz for _, sz in stream_calls) == sorted(len(p) for p in payloads)
    assert all(tok == 920 for _, tok in results)
    # 4 * 40ms serialized = 160ms; 2-worker parallel streaming completes in ~80-110ms (<145ms)!
    assert wall < 0.145, f"expected parallel 2-worker speedup (<145ms), got {wall*1000:.1f}ms"
    assert batcher.stats()["stream_dispatches"] == 4

    monkeypatch.setenv("STRATA_VISION_STREAM_WORKERS", "0")
    agx_vbd._refresh_env_settings()


# ---------------------------------------------------------------------------
# 6. Track R: REAL StrataEngine._admit_next & _admit_next_fifo STRATA_ADMIT_VISION_FAIR_QUOTA
# ---------------------------------------------------------------------------

def test_admit_vision_fair_quota_prevents_short_first_starvation(monkeypatch):
    for k in (
        "STRATA_ADMIT_VISION_FAIR_QUOTA",
        "STRATA_ADMIT_SHORT_FIRST",
        "STRATA_QWEN4_SCHED_HRRN_LREM",
        "STRATA_SCHED_HRRN_LREM",
        "STRATA_HRRN_AFFINITY",
        "STRATA_SCHED_FAIR_MAX_COLD",
        "STRATA_ADMIT_INTERLEAVE_AGED",
    ):
        monkeypatch.delenv(k, raising=False)

    # Default MUST be 0 (off / upstream-identical).
    assert agx_badmit._admit_vision_fair_quota() == 0

    DummyEngine, fake_ns = _make_bound_badmit_engine_cls(
        monkeypatch,
        extra_ns={"ADMIT_SHORT_FIRST": 2048, "ADMIT_MAX_WAIT_S": 30.0},
    )

    def make_entry(tag: str, n_tok: int, arr_ts: float, is_vision: bool):
        cancel = threading.Event()
        cancel._agx_admit_is_vision = is_vision
        cancel.tag = tag
        # Exact badmit.py entry shape: [plen, arr_ts, new, prompt, cancel, after_epoch]
        return [n_tok, arr_ts, True, None, cancel, None]

    # (a) Default quota=0: BOTH real `_admit_next()` AND real `_admit_next_fifo()` keep short-first!
    t0 = time.monotonic()
    eng_def = DummyEngine()
    eng_def.wait_lens = [
        make_entry("vis0", 3600, t0 + 0.001, True),
        make_entry("txt1", 200, t0 + 0.002, False),
        make_entry("txt2", 200, t0 + 0.003, False),
        make_entry("txt3", 200, t0 + 0.004, False),
    ]
    order_def_next = []
    while eng_def.wait_lens:
        chosen = eng_def._admit_next()
        order_def_next.append(chosen[4].tag)
        eng_def.wait_lens.remove(chosen)
    assert order_def_next == ["txt1", "txt2", "txt3", "vis0"]

    eng_def_fifo = DummyEngine()
    fifo_def = collections.deque([
        make_entry("vis0", 3600, t0 + 0.001, True),
        make_entry("txt1", 200, t0 + 0.002, False),
        make_entry("txt2", 200, t0 + 0.003, False),
        make_entry("txt3", 200, t0 + 0.004, False),
    ])
    order_def_fifo = []
    while fifo_def:
        chosen = eng_def_fifo._admit_next_fifo(fifo_def)
        order_def_fifo.append(chosen[4].tag)
        fifo_def.remove(chosen)
    assert order_def_fifo == ["txt1", "txt2", "txt3", "vis0"]

    # (b) Enable STRATA_ADMIT_VISION_FAIR_QUOTA=2: test REAL `_admit_next()`!
    monkeypatch.setenv("STRATA_ADMIT_SHORT_FIRST", "2048")
    monkeypatch.setenv("STRATA_ADMIT_VISION_FAIR_QUOTA", "2")
    fake_ns["ADMIT_SHORT_FIRST"] = 2048
    assert agx_badmit._admit_vision_fair_quota() == 2

    eng_next = DummyEngine()
    eng_next.wait_lens = [
        make_entry("vis0", 3600, t0 + 0.001, True),
        make_entry("txt1", 200, t0 + 0.002, False),
        make_entry("txt2", 200, t0 + 0.003, False),
        make_entry("txt3", 200, t0 + 0.004, False),
    ]
    assert agx_badmit._entry_is_vision(eng_next.wait_lens[0]) is True
    assert agx_badmit._entry_is_vision(eng_next.wait_lens[1]) is False

    picked_next = []
    while eng_next.wait_lens:
        chosen = eng_next._admit_next()
        eng_next._record_admit_vision_fairness_locked(chosen)
        eng_next.wait_lens.remove(chosen)
        picked_next.append(chosen[4].tag)
    assert picked_next == ["txt1", "txt2", "vis0", "txt3"], f"real _admit_next order: {picked_next}"
    assert getattr(eng_next, "_agx_short_since_vision", 0) == 0

    # (c) Enable STRATA_ADMIT_VISION_FAIR_QUOTA=2: test REAL `_admit_next_fifo(fifo_q)`!
    eng_fifo = DummyEngine()
    fifo_q = collections.deque([
        make_entry("vis0", 3600, t0 + 0.001, True),
        make_entry("txt1", 200, t0 + 0.002, False),
        make_entry("txt2", 200, t0 + 0.003, False),
        make_entry("txt3", 200, t0 + 0.004, False),
    ])
    picked_fifo = []
    while fifo_q:
        chosen = eng_fifo._admit_next_fifo(fifo_q)
        eng_fifo._record_admit_vision_fairness_locked(chosen, fifo_q)
        fifo_q.remove(chosen)
        picked_fifo.append(chosen[4].tag)
    assert picked_fifo == ["txt1", "txt2", "vis0", "txt3"], f"real _admit_next_fifo order: {picked_fifo}"
    assert getattr(eng_fifo, "_agx_short_since_vision", 0) == 0


# ---------------------------------------------------------------------------
# 7. BurstEdit: OpenAI `prediction` shadow SuffixDrafter seeding & wire framing
# ---------------------------------------------------------------------------

def test_burst_edit_prediction_parsing_cap_and_wire_framing(monkeypatch):
    monkeypatch.delenv("STRATA_BURST_EDIT", raising=False)
    agx_pred._refresh_env_settings()
    assert agx_pred.burst_edit_enabled() is False

    class FakeTok:
        def encode(self, text: str, parse_special: bool = False) -> list[int]:
            assert parse_special is False
            return [100 + ord(c) for c in text]

    tok = FakeTok()
    # Default=0 -> format_pred_ids_wire returns empty string even with strata_predict present!
    assert agx_pred.format_pred_ids_wire({"strata_predict": [1, 2, 3]}) == ""

    # Enable STRATA_BURST_EDIT=1 -> parses both string content and text-part list!
    monkeypatch.setenv("STRATA_BURST_EDIT", "1")
    agx_pred._refresh_env_settings()
    assert agx_pred.burst_edit_enabled() is True

    ids_str = agx_pred.encode_prediction_ids(tok, {"prediction": {"type": "content", "content": "AB"}})
    assert ids_str == [165, 166]
    assert agx_pred.format_pred_ids_wire({"strata_predict": ids_str}) == " pred_ids=165,166"

    ids_parts = agx_pred.encode_prediction_ids(
        tok,
        {
            "prediction": {
                "type": "content",
                "content": [
                    {"type": "text", "text": "A"},
                    {"type": "text", "text": "B"},
                ],
            }
        },
    )
    assert ids_parts == [165, 166]

    # Hard cap at 16,384 tokens!
    class BigTok:
        def encode(self, text: str, parse_special: bool = False) -> list[int]:
            return [42] * (agx_pred.MAX_PREDICTION_TOKENS + 500)

    capped = agx_pred.encode_prediction_ids(BigTok(), {"prediction": {"type": "content", "content": "big"}})
    assert len(capped) == agx_pred.MAX_PREDICTION_TOKENS

    # Malformed `prediction` raises ValueError (HTTP 400 path — never crashes!).
    with pytest.raises(ValueError):
        agx_pred.extract_prediction_text({"prediction": "not-a-dict"})
    with pytest.raises(ValueError):
        agx_pred.extract_prediction_text({"prediction": {"type": "unknown", "content": "hi"}})
    with pytest.raises(ValueError):
        agx_pred.extract_prediction_text({"prediction": {"type": "content", "content": 12345}})

    # Service.validate_loop_request + Service.run wrappers validate BEFORE SSE HTTP 200 and
    # inject `strata_predict` into `req` with ZERO server.py edits!
    seen_req = {}
    validated = []

    class DummyService:
        def __init__(self):
            self.tok = tok

        def validate_loop_request(self, req):
            validated.append(req)

        def run(self, ids, thinking, tools, max_new, req, cancel, *args, **kwargs):
            seen_req["req"] = dict(req or {})
            yield ("done", {"finish": "stop"})

    monkeypatch.setattr(agx_pred, "_SERVER_NS", agx_pred._SERVER_NS)
    agx_pred.install({"Service": DummyService})
    svc = DummyService()
    # Streaming malformed `prediction` MUST raise ValueError in validate_loop_request (HTTP 400 BEFORE _sse() 200)!
    with pytest.raises(ValueError):
        svc.validate_loop_request({"stream": True, "prediction": {"type": "bogus", "content": "x"}})
    assert validated == []
    svc.validate_loop_request({"stream": True, "prediction": {"type": "content", "content": "CD"}})
    assert len(validated) == 1

    out = list(svc.run([1, 2, 3], False, None, 64, {"prediction": {"type": "content", "content": "CD"}, "temperature": 0.0}, threading.Event()))
    assert out == [("done", {"finish": "stop"})]
    assert seen_req["req"]["strata_predict"] == [167, 168]
    assert seen_req["req"]["temperature"] == 0.0

    # Verify default=0 does NOT reject or inject strata_predict in validate_loop_request / Service.run!
    seen_req.clear()
    monkeypatch.setenv("STRATA_BURST_EDIT", "0")
    agx_pred._refresh_env_settings()
    svc.validate_loop_request({"stream": True, "prediction": {"type": "bogus", "content": "x"}})
    assert len(validated) == 2
    list(svc.run([1, 2, 3], False, None, 64, {"prediction": {"type": "content", "content": "CD"}}, threading.Event()))
    assert "strata_predict" not in seen_req["req"]

    monkeypatch.delenv("STRATA_BURST_EDIT", raising=False)
    agx_pred._refresh_env_settings()


# ---------------------------------------------------------------------------
# 8. Idle-Bypass Guard: _tok_proxy.inflight_count > 0 blocks solo bypass even when recent < 2
# ---------------------------------------------------------------------------

def test_badmit_idle_bypass_blocked_when_tok_proxy_inflight(monkeypatch):
    monkeypatch.setenv("STRATA_BATCH_ADMIT", "1")
    monkeypatch.setenv("STRATA_BADMIT_ZERO_WAIT_BYPASS", "0")
    monkeypatch.setenv("STRATA_BADMIT_IDLE_COALESCE_MS", "0")
    agx_badmit._refresh_env_settings()

    DummyEngine, _ = _make_bound_badmit_engine_cls(monkeypatch, extra_ns={"BATCH_ADMIT": True})
    eng = DummyEngine(batch=24)
    eng._tok_proxy = types.SimpleNamespace(inflight_count=3)
    cohort_tickets = []

    def spy_admit_cohort(ticket, born, lines_q, ownership):
        cohort_tickets.append(ticket)
        ticket.state = "done"
        ticket.outcome = "cancel"
        if False:
            yield None

    eng._admit_cohort = spy_admit_cohort

    # Case A: recent == 0 < 2, but 3 peers are tokenizing in _tok_proxy -> MUST enter _admit_cohort (NOT solo idle_bypass)!
    cancel_a = threading.Event()
    gen_a = eng._take_control(cancel_a, 4, new=True, prompt=[1, 2, 3, 4], admit_opts="", max_new=16)
    try:
        while True:
            next(gen_a)
    except StopIteration:
        pass
    assert len(cohort_tickets) == 1, "Request #1 MUST enter _admit_cohort when _tok_proxy.inflight_count > 0!"
    if eng.ctl.locked():
        eng.ctl.release()

    # Case B: _tok_proxy.inflight_count == 0 and recent == 0 -> true solo MUST take idle_bypass (NO _admit_cohort)!
    cohort_tickets.clear()
    eng._admit_tickets.clear()
    eng.arrivals.clear()
    eng._tok_proxy.inflight_count = 0
    cancel_b = threading.Event()
    gen_b = eng._take_control(cancel_b, 4, new=True, prompt=[1, 2, 3, 4], admit_opts="", max_new=16)
    ret_b = None
    try:
        while True:
            next(gen_b)
    except StopIteration as e:
        ret_b = e.value
    assert ret_b is True
    assert len(cohort_tickets) == 0, "True solo (inflight_count == 0) MUST bypass _admit_cohort!"
    assert eng.ctl.locked(), "True solo (inflight_count == 0) MUST take idle_bypass and acquire self.ctl!"
    assert len(eng._admit_tickets) == 0
    eng.ctl.release()

    # Case C: _tok_proxy.inflight_count rises mid-wait inside _wait_idle_coalesce_locked -> MUST enter _admit_cohort!
    monkeypatch.setenv("STRATA_BADMIT_IDLE_COALESCE_MS", "20")
    agx_badmit._refresh_env_settings()
    cohort_tickets.clear()
    eng._admit_tickets.clear()
    eng.arrivals.clear()
    eng._tok_proxy.inflight_count = 0
    cancel_c = threading.Event()

    def bump_inflight():
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.5:
            if int(getattr(eng, "_idle_coalesce_waiters", 0) or 0) > 0:
                eng._tok_proxy.inflight_count = 4
                with eng.slot_cv:
                    eng.slot_cv.notify_all()
                return
            time.sleep(0)

    t_bump = threading.Thread(target=bump_inflight, daemon=True)
    t_bump.start()
    gen_c = eng._take_control(cancel_c, 4, new=True, prompt=[1, 2, 3, 4], admit_opts="", max_new=16)
    try:
        while True:
            next(gen_c)
    except StopIteration:
        pass
    t_bump.join(timeout=1.0)
    assert len(cohort_tickets) == 1, "_wait_idle_coalesce_locked MUST abort idle_bypass and enter _admit_cohort when _tok_proxy.inflight_count > 0!"
    if eng.ctl.locked():
        eng.ctl.release()

    monkeypatch.delenv("STRATA_BATCH_ADMIT", raising=False)
    monkeypatch.delenv("STRATA_BADMIT_ZERO_WAIT_BYPASS", raising=False)
    monkeypatch.delenv("STRATA_BADMIT_IDLE_COALESCE_MS", raising=False)
    agx_badmit._refresh_env_settings()


# ---------------------------------------------------------------------------
# 9. Production wiring of engine._tok_proxy (FastMarkedTokenizerProxy + jinja_fast)
# ---------------------------------------------------------------------------

def test_tok_proxy_wired_in_service_init_and_blocks_idle_bypass_live(monkeypatch):
    import socket as _socket
    from serve.agx import jinja_fast as agx_jinja
    from serve.agx import tok_fast_marked as agx_tfm

    # --- Part A: Tracking proxy wired via jinja_fast.install() under STRATA_BATCH_ADMIT=1 ---
    monkeypatch.delenv("STRATA_FAST_MARKED_TOK", raising=False)
    monkeypatch.setenv("STRATA_BATCH_ADMIT", "1")
    monkeypatch.setenv("STRATA_BADMIT_ZERO_WAIT_BYPASS", "0")
    monkeypatch.setenv("STRATA_BADMIT_IDLE_COALESCE_MS", "0")
    agx_badmit._refresh_env_settings()
    agx_jinja._refresh_env_settings()
    agx_tfm._refresh_env_settings()

    started = threading.Event()
    release = threading.Event()

    class BlockingTok:
        def encode(self, text: str, *args, **kwargs):
            started.set()
            release.wait(timeout=2.0)
            if text == "BOOM":
                raise RuntimeError("tok failure")
            return [1, 2, 3]

        def encode_marked(self, text: str, *args, **kwargs):
            return self.encode(text), []

    class DummyService:
        def __init__(self, engine, tokenizer):
            self.engine = engine
            self.tok = tokenizer

    ns: dict = {"Service": DummyService}
    monkeypatch.setattr(agx_jinja, "_SERVER_NS", agx_jinja._SERVER_NS)
    monkeypatch.setattr(agx_tfm, "_SERVER_NS", agx_tfm._SERVER_NS)
    agx_jinja.install(ns)
    agx_tfm.install(ns)

    DummyEngine, _ = _make_bound_badmit_engine_cls(monkeypatch, extra_ns={"BATCH_ADMIT": True})
    eng = DummyEngine(batch=24)
    cohort_tickets = []

    def spy_admit_cohort(ticket, born, lines_q, ownership):
        cohort_tickets.append(ticket)
        ticket.state = "done"
        ticket.outcome = "cancel"
        if False:
            yield None

    eng._admit_cohort = spy_admit_cohort
    svc = DummyService(eng, BlockingTok())
    assert getattr(eng, "_tok_proxy", None) is svc.tok
    assert eng._tok_proxy.inflight_count == 0

    tok_out: list = []

    def _run_tok():
        tok_out.append(svc.tok.encode("hello"))

    t = threading.Thread(target=_run_tok, daemon=True)
    t.start()
    assert started.wait(timeout=1.0)
    assert eng._tok_proxy.inflight_count == 1

    # While peer is tokenizing, Request #1 MUST NOT solo idle_bypass -> MUST enter _admit_cohort!
    gen = eng._take_control(threading.Event(), 4, new=True, prompt=[1, 2, 3, 4], admit_opts="", max_new=16)
    try:
        while True:
            next(gen)
    except StopIteration:
        pass
    assert len(cohort_tickets) == 1
    if eng.ctl.locked():
        eng.ctl.release()

    release.set()
    t.join(timeout=1.0)
    assert tok_out == [[1, 2, 3]]
    assert eng._tok_proxy.inflight_count == 0

    # Exception safety: inflight_count MUST return to 0 on encode error.
    with pytest.raises(RuntimeError):
        svc.tok.encode("BOOM")
    assert eng._tok_proxy.inflight_count == 0

    # --- Part B: FastMarkedTokenizerProxy tracks inflight_count and wires engine._tok_proxy ---
    started2 = threading.Event()
    release2 = threading.Event()

    class UnsupportedBlockingTok:
        def encode_marked(self, text: str, parse_special: bool = False, plain=()):
            started2.set()
            release2.wait(timeout=2.0)
            if text == "BOOM":
                raise ValueError("fast marked failure")
            return [7, 8], []

    fm_proxy = agx_tfm.FastMarkedTokenizerProxy(UnsupportedBlockingTok(), workers=0)
    assert fm_proxy.inflight_count == 0
    fm_res: list = []

    def _run_fm():
        fm_res.append(fm_proxy.encode("abc"))

    t2 = threading.Thread(target=_run_fm, daemon=True)
    t2.start()
    assert started2.wait(timeout=1.0)
    assert fm_proxy.inflight_count == 1
    release2.set()
    t2.join(timeout=1.0)
    assert fm_res == [[7, 8]]
    assert fm_proxy.inflight_count == 0
    with pytest.raises(ValueError):
        fm_proxy.encode("BOOM")
    assert fm_proxy.inflight_count == 0

    # When Service receives FastMarkedTokenizerProxy (e.g. STRATA_FAST_MARKED_TOK=1), engine._tok_proxy is bound.
    eng2 = DummyEngine(batch=24)
    svc2 = DummyService(eng2, fm_proxy)
    assert eng2._tok_proxy is fm_proxy
    assert svc2.tok is fm_proxy

    # --- Part C: Default=0 leaves raw tokenizer unwrapped ---
    monkeypatch.delenv("STRATA_BATCH_ADMIT", raising=False)
    monkeypatch.delenv("STRATA_BADMIT_IDLE_COALESCE_MS", raising=False)
    monkeypatch.delenv("STRATA_FAST_PROMPT_PREP", raising=False)
    monkeypatch.delenv("STRATA_TOK_OFFLOAD_WORKERS", raising=False)
    monkeypatch.delenv("STRATA_TOKENIZER_WORKERS", raising=False)
    raw_tok = BlockingTok()
    eng3 = DummyEngine(batch=24)
    svc3 = DummyService(eng3, raw_tok)
    assert svc3.tok is raw_tok
    assert not hasattr(eng3, "_tok_proxy")
    assert _socket.TCP_NODELAY >= 0
    agx_badmit._refresh_env_settings()


# ---------------------------------------------------------------------------
# 10. Split-brain fix: vision_lazy cfg['env'] beats inherited os.environ
# ---------------------------------------------------------------------------

def test_vision_lazy_cfg_env_precedence_beats_shell_env(monkeypatch):
    from serve.agx import vision_lazy as agx_vl

    monkeypatch.setenv("STRATA_VISION_SHM_IPC", "1")
    monkeypatch.setenv("STRATA_VISION_CUDA_IPC", "1")
    monkeypatch.setenv("STRATA_VISION_LAZY", "1")
    monkeypatch.setenv("STRATA_VISION_GPU_DEV", "3")
    monkeypatch.setenv("STRATA_VISION_MAX_TOKENS", "4096")

    cfg = {
        "vision": {"gpu": True, "elastic": False},
        "env": {
            "STRATA_VISION_SHM_IPC": "0",
            "STRATA_VISION_CUDA_IPC": "0",
            "STRATA_VISION_LAZY": "0",
            "STRATA_VISION_GPU_DEV": "0",
            "STRATA_VISION_MAX_TOKENS": "2048",
        },
    }
    out = agx_vl.apply_vision_lazy_env(cfg)
    assert out["vision"]["elastic"] is False
    assert out["vision"]["cuda_device"] == 0
    assert out["vision"]["max_tokens"] == 2048
    vis_env = out["vision"].get("env") or {}
    assert vis_env.get("STRATA_VISION_SHM_IPC") != "1"
    assert vis_env.get("STRATA_VISION_CUDA_IPC") != "1"


# ---------------------------------------------------------------------------
# 11. Opt-in STRATA_VISION_SHM_SKIP_PY_CRC=1 & STRATA_HTTP_TCP_NODELAY=1
# ---------------------------------------------------------------------------

def test_vision_shm_skip_py_crc_and_http_tcp_nodelay_opt_in(monkeypatch):
    import socket as _socket
    from serve.agx import sse_fast as agx_sse

    # Default=0 checks
    monkeypatch.delenv("STRATA_VISION_SHM_SKIP_PY_CRC", raising=False)
    monkeypatch.delenv("STRATA_HTTP_TCP_NODELAY", raising=False)
    agx_vbd._refresh_env_settings()
    agx_sse._refresh_env_settings()
    assert agx_vbd.vision_shm_skip_py_crc_enabled() is False
    assert agx_sse.http_tcp_nodelay_enabled() is False

    # Verify dispatcher passes verify_payload_crc=True by default, False when STRATA_VISION_SHM_SKIP_PY_CRC=1
    seen_verify_flags: list[bool] = []

    class FakeRing:
        ring_spec = "shm:test"

        def allocate_slot(self, *, run_gc_on_full: bool = True):
            return types.SimpleNamespace(slot_idx=0, generation=1, uri="shm://test/0")

        def verify_slot_ready(self, slot_idx: int, generation: int, *, verify_payload_crc: bool = True):
            seen_verify_flags.append(bool(verify_payload_crc))
            return {"payload_bytes": 128}

        def pin_cache(self, slot_idx: int, generation: int):
            pass

        def release_aborted_write(self, slot_idx: int, generation: int):
            pass

    class FakeWorker:
        def encode_bytes_to(self, data: bytes, img_name: str, target: str) -> int:
            assert target == "shm://test/0"
            return 16

    import pathlib as _pathlib
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        owner = types.SimpleNamespace(
            dir=_pathlib.Path(td),
            _shm_ring=FakeRing(),
            _base_env={"STRATA_VISION_SHM_IPC": "1"},
            _next_temp_id=lambda: 1,
        )
        disp = agx_vbd.DynamicVisionMicroBatcher(
            owner, dynamic_batch=False, patch_delta_cache=False, stream_workers=False
        )
        entry = agx_vbd._PendingEntry(
            key="k1", data=b"png", w=32, h=32, est_tokens=16, sig=None, enqueued_at=0.0
        )

        # Default=0 -> verify_payload_crc=True
        res0 = disp._run_on_worker(FakeWorker(), 0, [entry], plan=None)
        assert res0[0][2] is None
        assert seen_verify_flags == [True]

        # Opt-in=1 -> verify_payload_crc=False
        owner._base_env["STRATA_VISION_SHM_SKIP_PY_CRC"] = "1"
        res1 = disp._run_on_worker(FakeWorker(), 0, [entry], plan=None)
        assert res1[0][2] is None
        assert seen_verify_flags == [True, False]

    # Verify STRATA_HTTP_TCP_NODELAY=1 applies TCP_NODELAY in AgxFastSseHandler.setup()
    sock_calls: list[tuple] = []

    class FakeConn:
        def setsockopt(self, level, optname, value):
            sock_calls.append((level, optname, value))

    class FakeBaseHandler:
        def setup(self):
            self.connection = FakeConn()

    ns: dict = {"make_handler": lambda svc: FakeBaseHandler}
    monkeypatch.setattr(agx_sse, "_SERVER_NS", agx_sse._SERVER_NS)
    agx_sse.install(ns)
    HandlerCls = ns["make_handler"](None)

    h0 = HandlerCls()
    h0.setup()
    assert (_socket.IPPROTO_TCP, _socket.TCP_NODELAY, 1) not in sock_calls, "default=0 must not set TCP_NODELAY"
    assert (_socket.SOL_SOCKET, _socket.SO_KEEPALIVE, 1) in sock_calls

    sock_calls.clear()
    monkeypatch.setenv("STRATA_HTTP_TCP_NODELAY", "1")
    agx_sse._refresh_env_settings()
    assert agx_sse.http_tcp_nodelay_enabled() is True
    h1 = HandlerCls()
    h1.setup()
    assert (_socket.IPPROTO_TCP, _socket.TCP_NODELAY, 1) in sock_calls
    assert (_socket.SOL_SOCKET, _socket.SO_KEEPALIVE, 1) in sock_calls

    monkeypatch.delenv("STRATA_HTTP_TCP_NODELAY", raising=False)
    monkeypatch.delenv("STRATA_VISION_SHM_SKIP_PY_CRC", raising=False)
    agx_sse._refresh_env_settings()
    agx_vbd._refresh_env_settings()

