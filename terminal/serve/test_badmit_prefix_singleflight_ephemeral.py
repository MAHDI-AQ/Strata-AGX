"""Unit tests for serve-side batch admission, zero-copy prefix matching, hierarchical singleflight,
ephemeral cache role, turn-checkpoint lineage, tail-chunk anchors, and cross-platform harness fixes."""
from __future__ import annotations

import array
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import server as srv  # noqa: E402
from serve import session_router as sr  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.nvme_reaper import normalize_nvme_key  # noqa: E402

CHAT_TEMPLATE_PATH = Path(__file__).resolve().parent / "chat_template.jinja"
from serve.server import (  # noqa: E402
    AdmitTicket,
    ByteTokenizer,
    Service,
    SessionLeaseRegistry,
    StrataEngine,
    _OffloadTokenizerProxy,
    _lcp_len_zero_copy,
    _prefix_crc32_zero_copy,
    _prefix_eq_zero_copy,
    _tok_offload_workers_from_env,
    maybe_acquire_session_lease,
    serve,
)
from serve.session_router import (  # noqa: E402
    BasePrefixSingleflight,
    ResponseLineageStore,
    SessionResolution,
    extract_base_prefix,
    parse_cache_role,
    record_turn_lineage,
    resolve_and_acquire_session,
)


def _bare_engine(batch: int = 4) -> StrataEngine:
    eng = object.__new__(StrataEngine)
    eng.batch = batch
    eng.gen = 1
    eng.starting = False
    eng.alive = lambda: True
    eng.ctl = threading.Lock()
    eng.slot_cv = threading.Condition()
    eng.slot_busy = [False] * batch
    eng.slot_held = [[] for _ in range(batch)]
    eng.slot_held_crc = [None] * batch
    eng.slot_held_meta = [None] * batch
    eng.slot_held_arr = [None] * batch
    eng.slot_prompt = [[] for _ in range(batch)]
    eng.slot_used = [0] * batch
    eng.slot_claims = set()
    eng.slot_live = [None] * batch
    eng.slot_q = [queue.Queue() for _ in range(batch)]
    eng.slot_groups = 1
    eng.slot_order = list(range(batch))
    eng.arrivals = []
    eng.waiting = 0
    eng.wait_lens = []
    eng.ctl_epoch = 0
    eng._ctl_seq = 0
    eng._pre_admit = 0
    eng._admit_tickets = []
    eng.lines = queue.Queue()
    eng.nvme_lines = queue.Queue()
    eng._nvme_cmd_lock = threading.Lock()
    eng.env = {}
    eng.log = None
    eng.session_leases = SessionLeaseRegistry(default_ttl=600.0)
    eng.TURN_ID = StrataEngine.TURN_ID
    eng.BRANCH_BOUNDARY_MIN = getattr(StrataEngine, "BRANCH_BOUNDARY_MIN", 256)
    return eng


class TestZeroCopyBinaryPrefix(unittest.TestCase):
    def test_lcp_exactness_across_boundaries(self) -> None:
        base = list(range(100, 1100))
        for cut in (0, 1, 2, 17, 500, 999, 1000):
            other = list(base)
            if cut < len(other):
                other[cut] = 999999
            arr_a = array.array("i", base)
            arr_b = array.array("i", other)
            self.assertEqual(_lcp_len_zero_copy(base, other), cut)
            self.assertEqual(
                _lcp_len_zero_copy(base, other, mv_a=memoryview(arr_a), mv_b=memoryview(arr_b)),
                cut,
            )
            self.assertTrue(_prefix_eq_zero_copy(base, other, cut))
            if cut < len(base):
                self.assertFalse(_prefix_eq_zero_copy(base, other, cut + 1))

    def test_prefix_crc32_matches_cpp_crc(self) -> None:
        toks = [11, 22, 33, 44, 55, 66]
        for k in (1, 3, 6):
            expected = zlib.crc32(array.array("i", toks[:k]).tobytes()) & 0xFFFFFFFF
            self.assertEqual(_prefix_crc32_zero_copy(toks, k), expected)

    def test_hrrn_and_slot_agree_zero_copy_parity_and_speed(self) -> None:
        eng = _bare_engine(batch=2)
        n = 100_000
        held = list(range(1, n + 1))
        prompt = held[:80_000] + [999_999] + list(range(80_002, n + 500))
        prompt_arr = array.array("i", prompt)
        cancel = threading.Event()
        cancel._strata_prompt_arr = prompt_arr
        cancel._strata_session_id = "sess-fast"
        eng.session_leases.acquire("sess-fast", slot=0, ttl=600.0, held_count=len(held), token_ids=held)
        with mock.patch.dict(os.environ, {"STRATA_FAST_BINARY_PREFIX": "1"}):
            eng._set_slot_held(0, held)
            self.assertIsNotNone(eng.slot_held_arr[0])
            t0 = time.perf_counter()
            l_rem, hit = eng._hrrn_lrem_and_hit(len(prompt), prompt, cancel, session_id="sess-fast")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertTrue(hit)
            self.assertEqual(l_rem, len(prompt) - 80_000)
            self.assertLess(dt_ms, 50.0)
            agreed: dict[int, int] = {}
            self.assertEqual(eng._slot_agree(0, prompt, agreed), 80_000)


class TestThinkAwareBadmit(unittest.TestCase):
    def _run_cohort_case(self, think_rewind_env: str, *, earlier_turn: bool = False):
        eng = _bare_engine(batch=4)
        turn_id = eng.TURN_ID
        # Turn 1 held: 2500-token prefix + TURN_ID + <think> block (500 toks) + answer
        # If earlier_turn: add a second TURN_ID after the first one where divergence happens at the first.
        prefix_body = list(range(10, 8510 if earlier_turn else 2510))
        if earlier_turn:
            held_0 = prefix_body + [turn_id, 5001, 5002, 5003, turn_id, 6001, 6002]
            held_1 = [x + 10000 for x in prefix_body] + [turn_id, 5011, 5012, 5013, turn_id, 6011, 6012]
            turn_k_expected = len(prefix_body)
            prompt_0 = prefix_body + [turn_id, 9001, 9002] + list(range(7000, 7100))
            prompt_1 = [x + 10000 for x in prefix_body] + [turn_id, 9011, 9012] + list(range(7100, 7200))
        else:
            held_0 = prefix_body + [turn_id] + list(range(5000, 5500))
            held_1 = [x + 10000 for x in prefix_body] + [turn_id] + list(range(6000, 6500))
            turn_k_expected = len(prefix_body)
            prompt_0 = prefix_body + [turn_id] + list(range(8000, 8120))
            prompt_1 = [x + 10000 for x in prefix_body] + [turn_id] + list(range(9000, 9120))

        eng._set_slot_held(0, held_0)
        eng._set_slot_held(1, held_1)
        eng.session_leases.acquire("s0", slot=0, ttl=600.0, held_count=len(held_0), token_ids=held_0)
        eng.session_leases.acquire("s1", slot=1, ttl=600.0, held_count=len(held_1), token_ids=held_1)

        sent_records = []
        def _fake_send_batch_admit(records):
            sent_records.extend(records)

        def _fake_drain(chosen, born, lines_q, ownership=None):
            for t in chosen:
                eng._set_admit_outcome(t, "cohort")
            if False:
                yield None

        eng._send_batch_admit = _fake_send_batch_admit
        eng._drain_admit_outcomes = _fake_drain

        c0, c1 = threading.Event(), threading.Event()
        e0 = [len(prompt_0), time.monotonic(), True, prompt_0, c0, None]
        e1 = [len(prompt_1), time.monotonic(), True, prompt_1, c1, None]
        t0 = AdmitTicket(e0, c0, prompt_0, len(prompt_0), "", "s0", 64, 1)
        t1 = AdmitTicket(e1, c1, prompt_1, len(prompt_1), "", "s1", 64, 1)
        eng._admit_tickets = [t0, t1]

        env_patch = {
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "0",
            "STRATA_BATCH_ADMIT_MAX_DELTA": "2048",
            "STRATA_SLOT_HELD_FAST_META": "1",
            "STRATA_FAST_BINARY_PREFIX": "1",
            "STRATA_BADMIT_THINK_REWIND": think_rewind_env,
        }
        with mock.patch.dict(os.environ, env_patch):
            srv._refresh_env_settings()
            gen = eng._admit_cohort(t0, 1, eng.lines)
            try:
                while True:
                    next(gen)
            except StopIteration as stop:
                admitted = stop.value
        srv._refresh_env_settings()
        return admitted, sent_records, (t0, t1), turn_k_expected

    def test_think_stripped_turn2_joins_badmit_when_enabled(self) -> None:
        admitted, records, (t0, t1), tk = self._run_cohort_case("1")
        self.assertTrue(admitted)
        self.assertEqual(len(records), 2)
        self.assertEqual(t0.pfx, tk)
        self.assertEqual(t1.pfx, tk)
        self.assertEqual(t0.held_crc, _prefix_crc32_zero_copy(t0.prompt, tk))
        self.assertEqual(t1.held_crc, _prefix_crc32_zero_copy(t1.prompt, tk))
        for _slot, head, ids in records:
            self.assertIn(f"pfx={tk}", head)
            self.assertEqual(len(ids), len(t0.prompt) - tk)

    def test_think_stripped_turn2_default_off_falls_back(self) -> None:
        admitted, records, (t0, t1), _tk = self._run_cohort_case("0")
        self.assertFalse(admitted)
        self.assertEqual(records, [])
        self.assertEqual(t0.outcome, "serial")
        self.assertEqual(t1.outcome, "serial")

    def test_think_stripped_earlier_turn_rewinds_to_matching_boundary(self) -> None:
        admitted, records, (t0, t1), tk = self._run_cohort_case("1", earlier_turn=True)
        self.assertTrue(admitted)
        self.assertEqual(len(records), 2)
        self.assertEqual(t0.pfx, tk)
        self.assertEqual(t1.pfx, tk)

    def test_hydrated_turn_k_joins_badmit_when_enabled(self) -> None:
        eng = _bare_engine(batch=4)
        prompt_0 = list(range(1, 3001))
        prompt_1 = list(range(10001, 13001))
        turn_k = 2800
        c0, c1 = threading.Event(), threading.Event()
        for c, p in ((c0, prompt_0), (c1, prompt_1)):
            c._strata_nvme_hydrated_tokens = 2900
            c._strata_expected_turn_k = turn_k
            c._strata_expected_turn_crc32 = _prefix_crc32_zero_copy(p, turn_k)
        sent_records = []
        eng._send_batch_admit = lambda recs: sent_records.extend(recs)
        def _fake_drain(chosen, born, lines_q, ownership=None):
            for t in chosen:
                eng._set_admit_outcome(t, "cohort")
            if False:
                yield None
        eng._drain_admit_outcomes = _fake_drain
        e0 = [len(prompt_0), time.monotonic(), True, prompt_0, c0, None]
        e1 = [len(prompt_1), time.monotonic(), True, prompt_1, c1, None]
        t0 = AdmitTicket(e0, c0, prompt_0, len(prompt_0), "", "hs0", 64, 1)
        t1 = AdmitTicket(e1, c1, prompt_1, len(prompt_1), "", "hs1", 64, 1)
        eng._admit_tickets = [t0, t1]
        env_patch = {
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "0",
            "STRATA_BATCH_ADMIT_MAX_DELTA": "2048",
            "STRATA_NVME_PERSIST": "1",
            "STRATA_BADMIT_THINK_REWIND": "1",
            "STRATA_FAST_BINARY_PREFIX": "1",
        }
        with mock.patch.dict(os.environ, env_patch):
            srv._refresh_env_settings()
            gen = eng._admit_cohort(t0, 1, eng.lines)
            try:
                while True:
                    next(gen)
            except StopIteration as stop:
                admitted = stop.value
        srv._refresh_env_settings()
        self.assertTrue(admitted)
        self.assertEqual(len(sent_records), 2)
        self.assertEqual(t0.pfx, turn_k)
        self.assertEqual(t1.pfx, turn_k)


class TestZeroWaitCohortBypass(unittest.TestCase):
    def test_over_delta_leader_bypasses_cohort_with_zero_wait(self) -> None:
        eng = _bare_engine(batch=4)
        # Seed recent arrivals so legacy fast path does NOT trigger
        now = time.monotonic()
        eng.arrivals = [now, now, now]
        big_prompt = list(range(1, 20_000))
        cancel = threading.Event()
        called_cohort = []
        eng._admit_cohort = lambda *a, **kw: called_cohort.append(1)

        env_patch = {
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "250",
            "STRATA_BATCH_ADMIT_MAX_DELTA": "2048",
            "STRATA_BADMIT_ZERO_WAIT_BYPASS": "1",
        }
        with mock.patch.dict(os.environ, env_patch):
            srv._refresh_env_settings()
            t0 = time.monotonic()
            gen = eng._take_control(cancel, len(big_prompt), new=True, prompt=big_prompt)
            try:
                while True:
                    next(gen)
            except StopIteration as stop:
                got = stop.value
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            if got:
                eng._release_control()
        srv._refresh_env_settings()
        self.assertTrue(got)
        self.assertEqual(called_cohort, [])
        self.assertLess(elapsed_ms, 80.0)

    def test_idle_single_request_bypasses_even_with_recent_arrivals(self) -> None:
        eng = _bare_engine(batch=4)
        now = time.monotonic()
        eng.arrivals = [now, now]
        eng._tok_proxy = SimpleNamespace(inflight_count=0)
        prompt = list(range(1, 512))
        cancel = threading.Event()
        called_cohort = []
        eng._admit_cohort = lambda *a, **kw: called_cohort.append(1)

        env_patch = {
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "250",
            "STRATA_BADMIT_ZERO_WAIT_BYPASS": "1",
        }
        with mock.patch.dict(os.environ, env_patch):
            srv._refresh_env_settings()
            t0 = time.monotonic()
            gen = eng._take_control(cancel, len(prompt), new=True, prompt=prompt)
            try:
                while True:
                    next(gen)
            except StopIteration as stop:
                got = stop.value
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            if got:
                eng._release_control()
        srv._refresh_env_settings()
        self.assertTrue(got)
        self.assertEqual(called_cohort, [])
        self.assertLess(elapsed_ms, 80.0)


class TestTokOffloadWorkers(unittest.TestCase):
    def test_env_parsing_and_clamping(self) -> None:
        with mock.patch.dict(os.environ, {"STRATA_TOK_OFFLOAD_WORKERS": "8"}, clear=False):
            self.assertEqual(_tok_offload_workers_from_env(default=2), 8)
        with mock.patch.dict(os.environ, {"STRATA_TOK_OFFLOAD_WORKERS": "128"}, clear=False):
            self.assertEqual(_tok_offload_workers_from_env(default=2), 64)
        with mock.patch.dict(os.environ, {"STRATA_TOK_OFFLOAD_WORKERS": "0"}, clear=False):
            self.assertEqual(_tok_offload_workers_from_env(default=8), 0)

    def test_proxy_tracks_inflight_and_returns_i32_array(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        class _FakeFuture:
            def result(self):
                entered.set()
                release.wait(timeout=2.0)
                return array.array("i", [10, 20, 30, 40])

        class _FakePool:
            def submit(self, fn, *args, **kwargs):
                return _FakeFuture()

        proxy = _OffloadTokenizerProxy(ByteTokenizer(), _FakePool())
        proxy._min_chars = 4
        out = []

        def _worker():
            out.append(proxy.encode_array("hello world"))

        th = threading.Thread(target=_worker)
        th.start()
        self.assertTrue(entered.wait(timeout=2.0))
        self.assertEqual(proxy.inflight_count, 1)
        release.set()
        th.join(timeout=2.0)
        self.assertEqual(proxy.inflight_count, 0)
        self.assertEqual(len(out), 1)
        self.assertIsInstance(out[0], array.array)
        self.assertEqual(out[0].typecode, "i")
        self.assertEqual(list(out[0]), [10, 20, 30, 40])

        eng = _bare_engine(batch=2)
        Service(eng, proxy, ChatTemplate(CHAT_TEMPLATE_PATH))
        self.assertIs(eng._tok_proxy, proxy)


class TestHierarchicalSingleflightAndNvmeDedup(unittest.TestCase):
    def test_l0_l1_l2_singleflight_and_single_sibling_promotion(self) -> None:
        sf = BasePrefixSingleflight()
        role1, h1, mk1, owned1 = sf.acquire_or_join_hierarchy(["l0_root", "l1_repo", "l2_branch_a"], target_chunks=[2, 8, 16])
        self.assertEqual(role1, "leader")
        k_l0, k_l1, k_l2a = normalize_nvme_key("l0_root"), normalize_nvme_key("l1_repo"), normalize_nvme_key("l2_branch_a")
        self.assertEqual(owned1, (k_l0, k_l1, k_l2a))
        self.assertEqual(mk1, k_l2a)

        # Forked agent sharing L0 + L1 must join L1 (deepest shared inflight level!)
        role2, h2, mk2, owned2 = sf.acquire_or_join_hierarchy(["l0_root", "l1_repo", "l2_branch_b"], target_chunks=[2, 8, 16])
        self.assertEqual(role2, "follower")
        self.assertEqual(mk2, k_l1)
        self.assertEqual(owned2, ())

        # Second follower on same L1
        role3, h3, mk3, _ = sf.acquire_or_join_hierarchy(["l0_root", "l1_repo", "l2_branch_c"], target_chunks=[2, 8, 16])
        self.assertEqual(role3, "follower")
        self.assertIs(h3, h2)

        # Agent sharing only L0 joins L0
        role4, h4, mk4, _ = sf.acquire_or_join_hierarchy(["l0_root", "l1_other", "l2_other"], target_chunks=[2, 8, 16])
        self.assertEqual(role4, "follower")
        self.assertEqual(mk4, k_l0)

        results: dict[str, tuple[str, int]] = {}
        def _waiter(name: str, h):
            results[name] = h.wait_or_promote(timeout_s=3.0)

        th2 = threading.Thread(target=_waiter, args=("f2", h2))
        th3 = threading.Thread(target=_waiter, args=("f3", h3))
        th2.start()
        th3.start()
        time.sleep(0.05)

        # Leader disconnects/aborts via RAII guard -> EXACTLY ONE of (f2, f3) is promoted!
        try:
            with sf.hierarchy_guard(owned1):
                raise RuntimeError("leader disconnected")
        except RuntimeError:
            pass

        time.sleep(0.05)
        promoted = [k for k, v in results.items() if v[0] == "promoted"]
        self.assertEqual(len(promoted), 1)
        # Other waiter is still waiting (zero stampede!), until promoted sibling completes L1
        still_waiting = "f3" if promoted[0] == "f2" else "f2"
        self.assertNotIn(still_waiting, results)
        sf.finish_leader("l1_repo", cached_tokens=16384, ok=True)
        th2.join(timeout=2.0)
        th3.join(timeout=2.0)
        self.assertEqual(results[still_waiting], ("completed", 16384))

    def test_nvme_pre_admit_hydrate_singleflight_coalesces_burst(self) -> None:
        eng = _bare_engine(batch=4)
        ipc_calls = 0
        ipc_lock = threading.Lock()
        gate = threading.Event()

        def _fake_ipc(cmd: str, timeout: float = 30.0) -> str:
            nonlocal ipc_calls
            with ipc_lock:
                ipc_calls += 1
            gate.wait(timeout=2.0)
            return "HIT_RAM 4096"

        eng._nvme_ipc = _fake_ipc
        results: list[tuple[str, int]] = []
        res_lock = threading.Lock()

        def _caller(idx: int):
            r = eng.nvme_pre_admit_hydrate(
                f"sess_{idx}",
                base_key="base_shared_01",
                base_len=4096,
                is_base_clone=True,
                timeout_s=5.0,
            )
            with res_lock:
                results.append(r)

        with mock.patch.dict(os.environ, {"STRATA_NVME_SINGLEFLIGHT": "1"}):
            srv._refresh_env_settings()
            threads = [threading.Thread(target=_caller, args=(i,)) for i in range(8)]
            for th in threads:
                th.start()
            time.sleep(0.05)
            gate.set()
            for th in threads:
                th.join(timeout=3.0)
        srv._refresh_env_settings()
        self.assertEqual(ipc_calls, 1)
        self.assertEqual(len(results), 8)
        self.assertTrue(all(st == "HIT_RAM" and toks == 4096 for st, toks in results))


class TestEphemeralCacheRole(unittest.TestCase):
    def test_parse_cache_role_and_ipc_opts(self) -> None:
        self.assertEqual(parse_cache_role({"X-Strata-Cache-Role": "ephemeral"}), "ephemeral")
        self.assertEqual(parse_cache_role({"x-strata-cache-role": "EPHEMERAL"}), "ephemeral")
        self.assertEqual(parse_cache_role({}), "session")
        self.assertEqual(parse_cache_role({}, {"cache_role": "ephemeral"}), "ephemeral")

        cancel = threading.Event()
        cancel._strata_ephemeral = True
        cancel._strata_nvme_key = "sess_should_not_persist"
        cancel._strata_base_save_key = "base_should_not_save"
        cancel._strata_base_save_len = 4096
        cancel._strata_base_key = "shared_readonly_base"
        cancel._strata_base_len = 4096
        cancel._strata_nvme_hydrated_tokens = 4096
        with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1", "STRATA_BASE_CLONE_DIRECT": "1"}):
            opts = StrataEngine._nvme_ipc_opts(cancel, include_base_save=True, include_base_clone=True)
        self.assertNotIn("nvme_key=", opts)
        self.assertNotIn("base_save_key=", opts)
        self.assertIn(f"base_key={normalize_nvme_key('shared_readonly_base')}", opts)

    def test_ephemeral_skips_lease_lineage_and_base_save_but_allows_readonly_base_clone(self) -> None:
        eng = _bare_engine(batch=2)
        svc = Service(eng, ByteTokenizer(), ChatTemplate(CHAT_TEMPLATE_PATH))
        cancel = threading.Event()
        cancel._strata_ephemeral = True
        cancel._strata_slot = 0
        cancel._strata_session_id = "ephem-sid"
        cancel._strata_nvme_key = "ephem-key"
        cancel._strata_base_key = "shared_base"
        cancel._strata_base_len = 2048
        # Lease acquisition must be skipped
        lease = maybe_acquire_session_lease(svc, "ephem-sid", cancel, "stop", False)
        self.assertIsNone(lease)
        self.assertIsNone(svc.session_leases.get_lease("ephem-sid"))

        # record_turn_lineage must be a zero-op
        with tempfile.TemporaryDirectory() as td:
            store = ResponseLineageStore(Path(td) / "lineage.sqlite")
            try:
                reaper = mock.Mock()
                sres = SessionResolution(session_id="ephem-sid", session_key="ephem-key", source="explicit", cache_role="ephemeral")
                record_turn_lineage(
                    svc, {}, sres,
                    messages=[{"role": "user", "content": "hi"}],
                    tools=None, kwargs=None,
                    prompt_tokens=[1, 2, 3], generated_tokens=[4, 5],
                    response_id="resp_ephem_1",
                    lineage_store=store, reaper=reaper,
                )
                store.flush()
                self.assertIsNone(store.get_response("resp_ephem_1"))
                reaper.touch_key.assert_not_called()
            finally:
                store.close()

        # _pre_admit_nvme: on MISS for base, ephemeral NEVER claims base_save_key
        eng._nvme_ipc = lambda cmd, timeout=30.0: "MISS"
        with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1", "STRATA_BASE_PREFIX_CLONE": "1"}):
            eng._pre_admit_nvme(list(range(1, 3000)), cancel)
        self.assertFalse(getattr(cancel, "_strata_base_singleflight_owned", False))
        self.assertEqual(getattr(cancel, "_strata_base_save_key", ""), "")

        # Response header includes X-Strata-Cache-Role: ephemeral
        hdrs = srv._build_cache_headers({"status": "cold", "tier": "none", "cache_role": "ephemeral"})
        self.assertEqual(hdrs.get("X-Strata-Cache-Role"), "ephemeral")

    def test_ephemeral_http_endpoint_bypasses_lease_and_echoes_header(self) -> None:
        class _MiniEngine:
            def __init__(self):
                self.info = {"context": 8192}
                self.max_context = 8192
                self.progress = None
                self.progress_ms = 0
                self.reused = 0
                self.last = {"prompt_tokens": 10, "cached_tokens": 0, "prompt_ms": 1.0, "predicted_ms": 1.0}
                self.slot_held = [[]]
                self.batch = 1
                self.seen_ephemeral = []
            def alive(self):
                return True
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                self.seen_ephemeral.append(bool(getattr(cancel, "_strata_ephemeral", False)))
                setattr(cancel, "_strata_slot", 0)
                for b in b"OK":
                    yield b

        eng = _MiniEngine()
        svc = Service(eng, ByteTokenizer(), ChatTemplate(CHAT_TEMPLATE_PATH), model_name="qwen4-test")
        with mock.patch.dict(os.environ, {"STRATA_CACHE_TELEMETRY": "1", "STRATA_UNIFIED_SESSION_LEASE": "1"}):
            httpd = serve(svc, "127.0.0.1", 0)
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()
            try:
                port = httpd.server_address[1]
                body = json.dumps({
                    "model": "qwen4-test",
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 16,
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "X-Session-ID": "ephem-http-01",
                        "X-Strata-Cache-Role": "ephemeral",
                    },
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("X-Strata-Cache-Role"), "ephemeral")
                    _ = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(eng.seen_ephemeral, [True])
                self.assertIsNone(svc.session_leases.get_lease("ephem-http-01"))
            finally:
                httpd.shutdown()
                httpd.server_close()


class TestTailAnchorAndTurnLineageHooks(unittest.TestCase):
    def test_turn_k_lineage_resolves_evicted_think_stripped_turn2(self) -> None:
        tok = ByteTokenizer()
        tpl = ChatTemplate(CHAT_TEMPLATE_PATH)
        eng = _bare_engine(batch=2)
        svc = Service(eng, tok, tpl, model_name="qwen4-test")
        msgs_t1 = [{"role": "user", "content": "Solve step by step: 2+2?"}]
        rendered_t1 = tpl.render(msgs_t1, add_generation_prompt=True)
        prompt_t1 = tok.encode(rendered_t1)
        gen_t1 = tok.encode("<think>long chain of thought</think>4")

        with tempfile.TemporaryDirectory() as td:
            store = ResponseLineageStore(Path(td) / "lineage.sqlite")
            try:
                with mock.patch.dict(os.environ, {"STRATA_SESSION_HASH_V2": "1", "STRATA_TURN_K_LINEAGE": "1"}):
                    sres1 = SessionResolution(session_id="v2-sess1", session_key="skey_evicted_10k", source="hash_v2_miss", is_turn1=True)
                    record_turn_lineage(
                        svc, {}, sres1,
                        messages=msgs_t1, tools=None, kwargs={},
                        prompt_tokens=prompt_t1, generated_tokens=gen_t1,
                        assistant_message={"role": "assistant", "content": "4"},
                        lineage_store=store,
                    )
                    store.flush()
                    # Turn 2 where assistant content was modified/reformatted after eviction:
                    # full assistant variant misses, but pre-<think> turn_k alias resolves!
                    msgs_t2 = [
                        {"role": "user", "content": "Solve step by step: 2+2?"},
                        {"role": "assistant", "content": "Answer: 4 (edited)"},
                        {"role": "user", "content": "Now multiply by 3"},
                    ]
                    sres2 = resolve_and_acquire_session(
                        svc, {}, {}, "openai",
                        messages=msgs_t2, tools=None, kwargs={},
                        lineage_store=store, allow_hash_v2=True,
                    )
                    self.assertEqual(sres2.session_key, "skey_evicted_10k")
                    self.assertEqual(sres2.source, "hash_v2_turn_k_alias")
                    self.assertGreater(sres2.expected_turn_k, 0)
                    self.assertNotEqual(sres2.expected_turn_crc32, 0)
            finally:
                store.close()

    def test_tail_chunk_anchor_opt_in_and_ephemeral_skip(self) -> None:
        sr.clear_router_caches()
        tok = ByteTokenizer()
        tpl = ChatTemplate(CHAT_TEMPLATE_PATH)
        eng = _bare_engine(batch=2)
        svc = Service(eng, tok, tpl, model_name="qwen4-test")
        sys_txt = "S" * 300
        user_txt = "U" * 5000
        msgs = [{"role": "system", "content": sys_txt}, {"role": "user", "content": user_txt}]
        full_ids = svc.encode_prompt(msgs, None, {})
        self.assertGreater(len(full_ids), 4096)
        expected_tail = (len(full_ids) // 2048) * 2048

        # Default OFF: tail_anchor_len == 0
        with mock.patch.dict(os.environ, {"STRATA_BASE_PREFIX_CLONE": "1", "STRATA_BASE_MIN_TOKENS": "100", "STRATA_TAIL_CHUNK_ANCHOR": "0"}):
            info_off = extract_base_prefix(svc, {}, msgs, None, {}, full_ids, "openai")
            self.assertIsNotNone(info_off)
            self.assertEqual(info_off.tail_anchor_len, 0)

        # Enabled for normal session: tail_anchor_len == 2048-floor
        with mock.patch.dict(os.environ, {"STRATA_BASE_PREFIX_CLONE": "1", "STRATA_BASE_MIN_TOKENS": "100", "STRATA_TAIL_CHUNK_ANCHOR": "1"}):
            info_on = extract_base_prefix(svc, {}, msgs, None, {}, full_ids, "openai", cache_role="session")
            self.assertIsNotNone(info_on)
            self.assertEqual(info_on.tail_anchor_len, expected_tail)
            # Ephemeral skips tail anchor
            info_eph = extract_base_prefix(svc, {}, msgs, None, {}, full_ids, "openai", cache_role="ephemeral")
            self.assertIsNotNone(info_eph)
            self.assertEqual(info_eph.tail_anchor_len, 0)

        # Wire emission requires explicit STRATA_TAIL_CHUNK_ANCHOR_WIRE=1 (safe when C++ is off)
        cancel = threading.Event()
        cancel._strata_nvme_key = "k1"
        cancel._strata_tail_anchor_len = expected_tail
        with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1", "STRATA_TAIL_CHUNK_ANCHOR": "1", "STRATA_TAIL_CHUNK_ANCHOR_WIRE": "0"}):
            self.assertNotIn("tail_anchor=", StrataEngine._nvme_ipc_opts(cancel))
        with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1", "STRATA_TAIL_CHUNK_ANCHOR": "1", "STRATA_TAIL_CHUNK_ANCHOR_WIRE": "1"}):
            self.assertIn(f"tail_anchor={expected_tail}", StrataEngine._nvme_ipc_opts(cancel))


class TestHarnessAndCiFixes(unittest.TestCase):
    def test_agx_needle_gate_uses_max_tokens_4096(self) -> None:
        from benchmarks.serving_eval import agx_needle_gate as ng

        captured = {}
        def _fake_send(*args, **kwargs):
            captured["max_tokens"] = kwargs.get("max_tokens")
            return {"content": "ALPHA-000", "prompt_tokens": 100, "completion_tokens": 10, "ttft_ms": 1.0, "wall_ms": 2.0}

        with mock.patch.object(ng, "_send_base_clone_request", side_effect=_fake_send):
            ng.run_needle_gate(
                base_url="https://127.0.0.1:18443/v1",
                model="qwen4-test",
                lengths=["1K"],
                depths=[50],
            )
        self.assertEqual(captured.get("max_tokens"), 4096)

    def test_nvme_reaper_test_imports_cleanly_without_fcntl(self) -> None:
        # Simulate Windows CI where `fcntl` does not exist.
        script = (
            "import sys; sys.modules['fcntl'] = None; "
            "sys.path.insert(0, 'terminal'); "
            "import serve.test_nvme_persist_reaper_router as m; "
            "assert m.fcntl is None"
        )
        repo_root = str(Path(__file__).resolve().parents[2])
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)




class TestRedTeamConcurrencyAndIsolationRegressions(unittest.TestCase):
    def test_inflight_handle_promoted_waiter_cancel_handoff_no_deadlock(self) -> None:
        """P0 regression: if a promoted waiter hits cancel/timeout concurrently with leader abort,
        leadership MUST hand off to the next live waiter (or clear the key cleanly when none remain)."""
        sf = BasePrefixSingleflight()
        role1, _h1, _mk1, owned1 = sf.acquire_or_join_hierarchy(["l0_race"])
        self.assertEqual(role1, "leader")
        role2, h2, mk2, _ = sf.acquire_or_join_hierarchy(["l0_race"])
        role3, h3, _mk3, _ = sf.acquire_or_join_hierarchy(["l0_race"])
        self.assertEqual((role2, role3), ("follower", "follower"))
        self.assertIs(h2, h3)

        c2 = threading.Event()
        res: dict[str, tuple[str, int]] = {}

        def _w2():
            res["w2"] = h2.wait_or_promote(timeout_s=2.0, cancel=c2)

        def _w3():
            res["w3"] = h3.wait_or_promote(timeout_s=2.0)

        t2 = threading.Thread(target=_w2)
        t3 = threading.Thread(target=_w3)
        t2.start()
        time.sleep(0.03)
        t3.start()
        time.sleep(0.03)

        c2.set()
        sf.finish_leader(mk2, ok=False, promote_on_abort=True)
        t2.join(timeout=2.0)
        t3.join(timeout=2.0)
        self.assertEqual(res.get("w2"), ("cancelled", 0))
        self.assertEqual(res.get("w3"), ("promoted", 0))

        # Also exercise exact post-pop race: waiter promoted while cancel fires concurrently
        c4 = threading.Event()
        res4: dict[str, tuple[str, int]] = {}
        t4 = threading.Thread(target=lambda: res4.__setitem__("w4", h3.wait_or_promote(timeout_s=2.0, cancel=c4)))
        t4.start()
        time.sleep(0.03)
        # Promote w4 via handle lock then immediately mark c4 before w4 returns
        with h3._lock:
            wev4, _wc4, wstate4 = h3._waiters.popleft()
            wstate4[:] = ["promoted"]
            c4.set()
            wev4.set()
        t4.join(timeout=2.0)
        self.assertEqual(res4.get("w4"), ("cancelled", 0))
        # Key must have been cleanly released by _handoff_abandoned_promotion (zero leak!)
        role4, _h4, _mk4, owned4 = sf.acquire_or_join_hierarchy(["l0_race"])
        self.assertEqual(role4, "leader")
        sf.finish_hierarchy(owned4, ok=True, default_tokens=1024)

    def test_nvme_sf_promoted_waiter_cancel_handoff_no_deadlock(self) -> None:
        """P0 regression: in nvme_pre_admit_hydrate singleflight, if the promoted waiter cancels
        right as the leader fails, leadership must pass cleanly to the next live waiter."""
        eng = _bare_engine(batch=4)
        calls = 0
        calls_lock = threading.Lock()
        first_entered = threading.Event()
        release_first = threading.Event()

        def _fake_ipc(cmd: str, timeout: float = 30.0) -> str:
            nonlocal calls
            with calls_lock:
                calls += 1
                n = calls
            if n == 1:
                first_entered.set()
                release_first.wait(timeout=2.0)
                return "FAILED leader_cancel"
            return "HIT_RAM 2048"

        eng._nvme_ipc = _fake_ipc
        c1, c2, c3 = threading.Event(), threading.Event(), threading.Event()
        out: dict[str, tuple[str, int]] = {}

        def _run(tag: str, cancel_ev: threading.Event):
            out[tag] = eng.nvme_pre_admit_hydrate(
                f"s_{tag}",
                base_key="base_race_01",
                base_len=2048,
                is_base_clone=True,
                cancel=cancel_ev,
                timeout_s=3.0,
            )

        with mock.patch.dict(os.environ, {"STRATA_NVME_SINGLEFLIGHT": "1"}):
            srv._refresh_env_settings()
            t1 = threading.Thread(target=_run, args=("t1", c1))
            t1.start()
            self.assertTrue(first_entered.wait(timeout=2.0))
            t2 = threading.Thread(target=_run, args=("t2", c2))
            t2.start()
            time.sleep(0.03)
            t3 = threading.Thread(target=_run, args=("t3", c3))
            t3.start()
            time.sleep(0.03)
            c2.set()
            release_first.set()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            t3.join(timeout=3.0)
        srv._refresh_env_settings()
        self.assertEqual(out.get("t2"), ("FAILED", 0))
        self.assertEqual(out.get("t3"), ("HIT_RAM", 2048))
        self.assertEqual(eng.__dict__.get("_nvme_sf_inflight", {}), {})

    def test_zero_wait_bypass_does_not_steal_ctl_when_waiters_queued(self) -> None:
        """P0 regression: over-delta newcomer with waiting > 0 must NOT bypass wait_lens/ctl fairness."""
        eng = _bare_engine(batch=4)
        short_cancel = threading.Event()
        short_prompt = list(range(1, 256))
        short_entry = [len(short_prompt), time.monotonic() - 1.0, True, short_prompt, short_cancel, None]
        eng.waiting = 1
        eng.wait_lens = [short_entry]
        eng.arrivals = [time.monotonic()]
        big_prompt = list(range(1, 20_000))
        big_cancel = threading.Event()

        env_patch = {
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "250",
            "STRATA_BATCH_ADMIT_MAX_DELTA": "2048",
            "STRATA_ADMIT_SHORT_FIRST": "2048",
            "STRATA_BADMIT_ZERO_WAIT_BYPASS": "1",
        }
        with mock.patch.dict(os.environ, env_patch):
            srv._refresh_env_settings()
            got_big = []
            def _run_big():
                gen = eng._take_control(big_cancel, len(big_prompt), new=True, prompt=big_prompt)
                try:
                    while True:
                        next(gen)
                except StopIteration as stop:
                    got_big.append(stop.value)
                    if stop.value:
                        eng._release_control()

            th = threading.Thread(target=_run_big)
            th.start()
            time.sleep(0.06)
            self.assertEqual(got_big, [])
            with eng.slot_cv:
                eng.wait_lens.remove(short_entry)
                eng.waiting = max(0, eng.waiting - 1)
                eng.slot_cv.notify_all()
            th.join(timeout=2.0)
        srv._refresh_env_settings()
        self.assertEqual(got_big, [True])

    def test_slot_held_mv_invalidates_on_same_length_same_endpoints_replacement(self) -> None:
        """P1 regression: replacing slot_held[slot] with a new list having identical length and endpoints
        must invalidate the cached memoryview via object identity check."""
        eng = _bare_engine(batch=2)
        h1 = [248045, 10, 20, 30, 40, 248046]
        h2 = [248045, 99, 88, 77, 66, 248046]
        with mock.patch.dict(os.environ, {"STRATA_FAST_BINARY_PREFIX": "1"}):
            eng._set_slot_held(0, h1)
            mv1 = eng._get_slot_held_mv(0, h1)
            self.assertEqual(list(mv1), h1)
            eng.slot_held[0] = h2
            mv2 = eng._get_slot_held_mv(0, h2)
            self.assertEqual(list(mv2), h2)
            self.assertEqual(eng._slot_agree(0, h2, {}), len(h2))
            self.assertEqual(eng._slot_agree(0, h1, {}), 1)

    def test_ephemeral_with_active_and_tier3_session_id_never_claims_or_promotes(self) -> None:
        """P1 regression: an ephemeral request carrying an active VRAM or Tier-3 NVMe session_id
        must never claim/overwrite the leased slot, never promote_from_nvme, and never call _tier2_on_slot_overwrite."""
        eng = _bare_engine(batch=2)
        eng.session_leases.acquire("hot-agent-1", slot=0, ttl=600.0, held_count=100, token_ids=[1] * 100)
        eng.session_leases.acquire("hot-agent-nvme", slot=1, ttl=600.0, held_count=100, token_ids=[2] * 100)
        eng.session_leases.leases["hot-agent-nvme"]["tier"] = "nvme"
        eng.session_leases.leases["hot-agent-nvme"]["slot"] = None

        promote_spy = mock.Mock(return_value=True)
        eng.session_leases.promote_from_nvme = promote_spy

        slot_picked = eng.pick_slot([9, 9, 9], session_id=None, allow_lease_steal=False, allow_nvme_promote=False)
        self.assertEqual(slot_picked, 1)
        promote_spy.assert_not_called()

        seen = {}
        class _SpyEngine:
            def __init__(self):
                self.info = {"context": 8192}
                self.max_context = 8192
                self.last = {"prompt_tokens": 10, "cached_tokens": 0}
                self.slot_held = [[], []]
                self.batch = 2
                self.progress = None
                self.progress_ms = 0
                self.reused = 0
            def alive(self):
                return True
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                seen["sid"] = getattr(cancel, "_strata_session_id", None)
                seen["nkey"] = getattr(cancel, "_strata_nvme_key", None)
                seen["ephemeral"] = getattr(cancel, "_strata_ephemeral", False)
                for b in b"OK":
                    yield b

        spy_eng = _SpyEngine()
        svc = Service(spy_eng, ByteTokenizer(), ChatTemplate(CHAT_TEMPLATE_PATH), model_name="qwen4-test")
        svc.session_leases.acquire("hot-agent-1", slot=0, ttl=600.0, held_count=100, token_ids=[1] * 100)
        with mock.patch.dict(os.environ, {"STRATA_UNIFIED_SESSION_LEASE": "1", "STRATA_CACHE_TELEMETRY": "1"}):
            httpd = serve(svc, "127.0.0.1", 0)
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()
            try:
                port = httpd.server_address[1]
                body = json.dumps({"model": "qwen4-test", "messages": [{"role": "user", "content": "eval"}]}).encode()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "X-Session-ID": "hot-agent-1",
                        "X-Strata-Cache-Role": "ephemeral",
                    },
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("X-Strata-Cache-Role"), "ephemeral")
                    _ = resp.read()
            finally:
                httpd.shutdown()
                httpd.server_close()
        self.assertEqual(seen.get("sid"), "")
        self.assertEqual(seen.get("nkey"), "")
        self.assertTrue(seen.get("ephemeral"))
        self.assertEqual(svc.session_leases.get_slot("hot-agent-1"), 0)

    def test_think_rewind_ignores_shared_header_below_branch_boundary_min(self) -> None:
        """P2 regression: earlier_tk below BRANCH_BOUNDARY_MIN (e.g. shared <|im_start|>system header)
        must NOT trigger false pfx rewind in _estimate_uncached_len."""
        eng = _bare_engine(batch=2)
        eng.BRANCH_BOUNDARY_MIN = 256
        tid = eng.TURN_ID
        held = list(range(1, 11)) + [tid] + list(range(12, 1000)) + [tid] + list(range(2000, 2100))
        prompt = list(range(1, 11)) + [tid] + list(range(12, 50)) + list(range(9000, 12000))
        with mock.patch.dict(os.environ, {"STRATA_BADMIT_THINK_REWIND": "1", "STRATA_FAST_BINARY_PREFIX": "1"}):
            eng._set_slot_held(0, held)
            self.assertEqual(eng._estimate_uncached_len(prompt), len(prompt))

    def test_zero_copy_lcp_and_prefix_eq_cold_344k_o1_short_circuit(self) -> None:
        """Regression: cold 344K prompt compared across 64 short held slots must short-circuit
        in O(1) without converting 344K Python ints to array('i') on every slot."""
        cold_prompt = [999] + list(range(1, 344129))
        held_slots = [[i + 1] + list(range(1, 584)) for i in range(64)]
        t0 = time.perf_counter()
        for h in held_slots:
            self.assertEqual(srv._lcp_len_zero_copy(cold_prompt, h), 0)
            self.assertFalse(srv._prefix_eq_zero_copy(cold_prompt, h, len(h)))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(dt_ms, 50.0, f"64x 344K cold LCP/prefix_eq took {dt_ms:.1f} ms (expected O(1) < 50 ms)")

        # Matching first token but short held slot (584 tok): must slice [:584], not convert all 344K!
        match_held = [999] + list(range(1, 500)) + [777777] * 84
        t1 = time.perf_counter()
        for _ in range(16):
            self.assertEqual(srv._lcp_len_zero_copy(cold_prompt, match_held), 500)
        dt2_ms = (time.perf_counter() - t1) * 1000.0
        self.assertLess(dt2_ms, 50.0, f"16x 344K-vs-584 matching LCP took {dt2_ms:.1f} ms (expected < 50 ms)")

        # _prefix_crc32_zero_copy on short prefix of 344K list must slice [:512]
        expected_crc = zlib.crc32(array.array("i", cold_prompt[:512]).tobytes()) & 0xFFFFFFFF
        self.assertEqual(srv._prefix_crc32_zero_copy(cold_prompt, 512), expected_crc)


if __name__ == "__main__":
    unittest.main()
