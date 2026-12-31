"""Regression tests for Wave 1 Python serving fixes:
  1. `cfg["env"]` `STRATA_*` propagation into all Python sidecars without shell export.
  2. `STRATA_BADMIT_*` / `STRATA_QWEN4_BADMIT_*` alias harmonization & 24-request `AdmitTicket` coalescing.
  3. Per-request `_agx_has_vision` isolation (zero race on shared `self.embeddings`).
  4. Regression guard for `exclusive_solo` non-terminal finish handling in `badmit.py`.
"""
from __future__ import annotations

import array
import collections
import os
import queue
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import sys

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import server as srv  # noqa: E402
from serve.agx import (  # noqa: E402
    badmit,
    ipc_zerocopy,
    jinja_fast,
    prefix_cache,
    propagate_cfg_env,
    refresh_all_env_settings,
    sse_fast,
)
from serve.frontend import ChatTemplate  # noqa: E402


class _FakeRawStdin:
    def __init__(self, on_flush):
        self._buf = bytearray()
        self._on_flush = on_flush

    def write(self, data):
        self._buf.extend(data)

    def flush(self):
        payload = bytes(self._buf)
        self._buf.clear()
        self._on_flush(payload)


def _parse_badmit_payload(raw: bytes) -> tuple[str, list[tuple[str, int]]]:
    pos = raw.index(b"\n")
    hdr = raw[:pos].decode("utf-8")
    pos += 1
    parts = hdr.split()
    assert parts[0] == "BADMIT", hdr
    count = int(parts[1])
    records: list[tuple[str, int]] = []
    for _ in range(count):
        nl = raw.index(b"\n", pos)
        rhead = raw[pos:nl].decode("utf-8")
        pos = nl + 1
        bin_tok = next(tok for tok in rhead.split() if tok.startswith("bin="))
        n_ids = int(bin_tok.split("=", 1)[1])
        pos += n_ids * 4
        records.append((rhead, n_ids))
    assert pos == len(raw), f"trailing bytes: {len(raw) - pos}"
    return hdr, records


class TestCfgEnvPropagationAndAliases(unittest.TestCase):
    def tearDown(self):
        refresh_all_env_settings()

    def test_apply_vision_lazy_env_propagates_strata_env_to_all_sidecars(self):
        cfg = {
            "vision": {"elastic": False, "max_tokens": 2048},
            "env": {
                "CUDA_VISIBLE_DEVICES": "2,1,3,0",
                "STRATA_BATCH_ADMIT": "1",
                "STRATA_BATCH_ADMIT_MAX": "24",
                "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "20",
                "STRATA_BADMIT_IDLE_COALESCE_MS": "15",
                "STRATA_BADMIT_CONC_PREFILL": "1",
                "STRATA_BADMIT_COLD_CAP": "24",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "52224",
                "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET": "16384",
                "STRATA_BINARY_IPC": "1",
                "STRATA_BIN_TOKEN_IPC": "1",
                "STRATA_FAST_BINARY_PREFIX": "1",
                "STRATA_TOK_OFFLOAD_WORKERS": "8",
                "STRATA_SSE_KEEPALIVE_S": "15",
                "STRATA_MSG_PREFIX_CACHE": "2",
                "STRATA_NVME_PERSIST": "1",
            },
        }
        with mock.patch.dict(os.environ, {}, clear=True):
            out = srv.apply_vision_lazy_env(cfg)
            self.assertIs(out, cfg)
            self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)
            self.assertTrue(srv.BATCH_ADMIT)
            self.assertEqual(srv.BATCH_ADMIT_MAX, 24)
            self.assertEqual(srv.BATCH_ADMIT_PREP_WINDOW_MS, 20)
            self.assertAlmostEqual(srv.BADMIT_IDLE_COALESCE_MS, 15.0)
            self.assertTrue(srv.QWEN4_BADMIT_CONC_PREFILL)
            self.assertTrue(badmit._qwen4_badmit_conc_prefill_on())
            self.assertEqual(badmit._qwen4_badmit_cold_cap(), 24)
            self.assertEqual(badmit._qwen4_badmit_cold_cohort_budget(), 52224)
            self.assertEqual(badmit._qwen4_badmit_mixed_cold_budget(), 16384)
            self.assertTrue(ipc_zerocopy.bin_token_ipc_enabled())
            self.assertTrue(ipc_zerocopy.zero_copy_ids_enabled())
            self.assertTrue(srv.BINARY_IPC)
            self.assertTrue(srv.BIN_TOKEN_IPC)
            self.assertTrue(srv.FAST_BINARY_PREFIX)
            self.assertEqual(jinja_fast.tok_offload_workers_from_env(2), 8)
            self.assertEqual(srv.TOK_OFFLOAD_WORKERS, 8)
            self.assertAlmostEqual(sse_fast.sse_keepalive_s(), 15.0)
            self.assertAlmostEqual(srv.SSE_KEEPALIVE_S, 15.0)
            self.assertEqual(srv.MSG_PREFIX_CACHE, "2")
            self.assertTrue(srv.NVME_PERSIST)
            # Also ensure prefix_cache module sees the propagated value directly.
            self.assertEqual(prefix_cache._SERVER_NS.get("MSG_PREFIX_CACHE"), "2")

    def test_shell_env_override_wins_over_cfg_env(self):
        cfg = {
            "env": {
                "STRATA_BATCH_ADMIT_MAX": "24",
                "STRATA_TOK_OFFLOAD_WORKERS": "8",
                "STRATA_SSE_KEEPALIVE_S": "15",
            }
        }
        with mock.patch.dict(os.environ, {"STRATA_BATCH_ADMIT_MAX": "12", "STRATA_TOK_OFFLOAD_WORKERS": "2"}, clear=True):
            applied = propagate_cfg_env(cfg)
            self.assertEqual(applied, {"STRATA_SSE_KEEPALIVE_S": "15"})
            self.assertEqual(os.environ["STRATA_BATCH_ADMIT_MAX"], "12")
            self.assertEqual(os.environ["STRATA_TOK_OFFLOAD_WORKERS"], "2")
            self.assertEqual(os.environ["STRATA_SSE_KEEPALIVE_S"], "15")

    def test_canonical_badmit_env_takes_precedence_over_legacy_alias(self):
        with mock.patch.dict(
            os.environ,
            {
                "STRATA_BADMIT_CONC_PREFILL": "0",
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_BADMIT_COLD_CAP": "6",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "24",
                "STRATA_BADMIT_COLD_COHORT_BUDGET": "16384",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "52224",
                "STRATA_BADMIT_MIXED_COLD_BUDGET": "4096",
                "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET": "16384",
            },
            clear=True,
        ):
            refresh_all_env_settings()
            self.assertFalse(badmit._qwen4_badmit_conc_prefill_on())
            self.assertEqual(badmit._qwen4_badmit_cold_cap(), 6)
            self.assertEqual(badmit._qwen4_badmit_cold_cohort_budget(), 16384)
            self.assertEqual(badmit._qwen4_badmit_mixed_cold_budget(), 4096)
        with mock.patch.dict(
            os.environ,
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "24",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "52224",
                "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET": "16384",
            },
            clear=True,
        ):
            refresh_all_env_settings()
            self.assertTrue(badmit._qwen4_badmit_conc_prefill_on())
            self.assertEqual(badmit._qwen4_badmit_cold_cap(), 24)
            self.assertEqual(badmit._qwen4_badmit_cold_cohort_budget(), 52224)
            self.assertEqual(badmit._qwen4_badmit_mixed_cold_budget(), 16384)


class TestAdmitTicket24SlotCoalescing(unittest.TestCase):
    def tearDown(self):
        refresh_all_env_settings()

    def test_24_concurrent_requests_coalesce_into_single_badmit_cohort(self):
        env_patch = {
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_MAX": "24",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "25",
            "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "20",
            "STRATA_BADMIT_IDLE_COALESCE_MS": "15",
            "STRATA_BADMIT_CONC_PREFILL": "1",
            "STRATA_BADMIT_COLD_CAP": "24",
            "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "52224",
            "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET": "16384",
            "STRATA_ADMIT_SHORT_FIRST": "2048",
            "STRATA_BINARY_IPC": "1",
            "STRATA_BIN_TOKEN_IPC": "1",
            "STRATA_FAST_BINARY_PREFIX": "1",
        }
        with mock.patch.dict(os.environ, env_patch, clear=True):
            refresh_all_env_settings()

            n_slots = 24
            eng = srv.StrataEngine.__new__(srv.StrataEngine)
            eng._agx_lora_default_scale = 0.5
            eng.batch = n_slots
            eng.slot_groups = 4
            eng.slot_cv = threading.Condition()
            eng.slot_busy = [False] * n_slots
            eng.slot_claims = set()
            eng.slot_order = list(range(n_slots))
            eng.slot_held = [[] for _ in range(n_slots)]
            eng.slot_held_crc = [0] * n_slots
            eng.slot_last_len = [0] * n_slots
            eng.slot_live = [None] * n_slots
            eng.slot_used = [0.0] * n_slots
            eng.slot_q = [queue.Queue() for _ in range(n_slots)]
            eng.waiting = 0
            eng.wait_lens = []
            eng.arrivals = collections.deque(maxlen=64)
            eng.admitting = 0
            eng._pre_admit = 0
            eng._admit_tickets = []
            eng.ctl_epoch = 0
            eng.ctl = threading.Lock()
            eng._ctl_owner = None
            eng._ctl_fifo_q = collections.deque()
            eng._ctl_held = False
            eng._ctl_erred = False
            eng.starting = False
            eng.ended = False
            eng.closing = False
            eng.gen = 1
            eng.lines = queue.Queue()
            eng.nvme_lines = queue.Queue()
            eng.info = {}
            eng.last = None
            eng.env = {}
            eng.wlock = threading.Lock()
            eng.log = None
            eng.SLOT_PREFIX_MIN = 2
            eng.SLOT0_PREFIX_MAX = 2
            eng.SIDE_REQUEST_MIN = 4096
            eng.OWN_SLOT_WAIT_S = 1.0
            eng.alive = lambda: True
            eng.exit_code = lambda: 0
            eng.drafter_in_slot_zero = lambda: False
            eng.pen_from_key = lambda orig_len, cur_len: ""
            eng._turn_in_slot = lambda prompt: False
            eng._release_preslot = lambda cancel: None
            eng._release_base_singleflight = lambda *_a, **_kw: None
            eng._done_finish = lambda: "stop"
            eng._reap_orphan_slots = lambda: None
            eng._send_for = lambda born, cmd: None
            eng._drain_control = lambda *_a, **_kw: "DONE stop"
            eng._quarantine_control = lambda *_a, **_kw: None
            eng._apply_bdone = lambda f: setattr(eng, "last", {"finish": f[3] if len(f) > 3 else "stop"})
            eng._raise_if_closed_under = lambda *_a, **_kw: None
            eng._raise_if_fatal_gpu = lambda line: None
            eng._release_slot_when_done = lambda slot, stream, born: None

            badmit_calls: list[tuple[str, list[tuple[str, int]]]] = []
            calls_lock = threading.Lock()

            def _on_flush(payload: bytes):
                hdr, records = _parse_badmit_payload(payload)
                with calls_lock:
                    badmit_calls.append((hdr, records))
                for rhead, _n in records:
                    slot = int(rhead.split()[1])
                    eng.lines.put("DONE 1 1024 12.5 0.0 stop 0 0 0")
                    eng.lines.put(f"BADM {slot} 1")
                    eng.slot_q[slot].put(f"BT {slot} 77")
                    eng.slot_q[slot].put(f"BDONE {slot} 1 stop")

            eng.proc = SimpleNamespace(stdin=SimpleNamespace(buffer=_FakeRawStdin(_on_flush)))

            barrier = threading.Barrier(n_slots)
            results: list[list[int]] = [[] for _ in range(n_slots)]
            errors: list[BaseException] = []

            def worker(idx: int):
                try:
                    prompt = [100 + idx] * 1024
                    cancel = threading.Event()
                    barrier.wait(timeout=5.0)
                    gen = eng.generate_batched(prompt, 4, {"temperature": 0, "lora_scale": 0.5}, cancel)
                    for tok in gen:
                        if tok is not None:
                            results[idx].append(tok)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            t0 = time.monotonic()
            threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n_slots)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=5.0)
                self.assertFalse(th.is_alive())
            elapsed_ms = (time.monotonic() - t0) * 1000.0

            self.assertEqual(errors, [])
            self.assertTrue(all(r == [77] for r in results))
            total_admitted = sum(len(recs) for _hdr, recs in badmit_calls)
            self.assertEqual(total_admitted, n_slots)
            self.assertLessEqual(len(badmit_calls), 2, f"expected coalesced admission, got {len(badmit_calls)} calls")
            self.assertLess(elapsed_ms, 500.0)
            first_hdr, first_recs = badmit_calls[0]
            self.assertTrue(first_hdr.startswith("BADMIT "))
            self.assertTrue(all(h.startswith("BGBD ") and n == 1024 and "lora_scale=" not in h for h, n in first_recs))
            self.assertFalse(any(eng.slot_busy))
            self.assertIsNone(eng._ctl_owner)

    def test_exclusive_solo_returns_instead_of_falling_into_batch_slot(self):
        eng = srv.StrataEngine.__new__(srv.StrataEngine)
        eng._agx_lora_default_scale = 0.5
        eng.batch = 2
        eng.slot_cv = threading.Condition()
        eng.slot_busy = [False, False]
        eng.slot_claims = set()
        eng.slot_held = [[], []]
        eng.slot_live = [None, None]
        eng.slot_used = [0.0, 0.0]
        eng.slot_q = [queue.Queue(), queue.Queue()]
        eng.waiting = 0
        eng.wait_lens = []
        eng.arrivals = collections.deque(maxlen=64)
        eng.admitting = 0
        eng.ctl_epoch = 0
        eng.ctl = threading.Lock()
        eng._ctl_owner = None
        eng._ctl_fifo_q = collections.deque()
        eng._ctl_held = False
        eng._ctl_erred = False
        eng._image_draining = 0
        eng.starting = False
        eng.ended = False
        eng.closing = False
        eng.gen = 1
        eng.lines = queue.Queue()
        eng.nvme_lines = queue.Queue()
        eng.info = {}
        eng.last = None
        eng.env = {}
        eng.alive = lambda: True
        eng.pen_from_key = lambda orig_len, cur_len: ""
        eng._turn_in_slot = lambda prompt: False
        eng._release_preslot = lambda cancel: None
        eng._release_base_singleflight = lambda *_a, **_kw: None
        eng._done_finish = lambda: "other"
        eng._send_for = lambda born, cmd: None
        eng._drain_control = lambda *_a, **_kw: "DONE other"
        eng._quarantine_control = lambda *_a, **_kw: None
        sent: list[str] = []
        eng._send = lambda cmd: sent.append(cmd)

        def _control(cancel, arrived, want_lp=False, lines_q=None):
            # Non-terminal finish with left > 0 MUST NOT fall through to BGEN/BGENI!
            eng.last = {"finish": None, "reused": 0, "generated": 1}
            arrived(9)
            yield 9

        eng._control = _control
        cancel = threading.Event()
        out = [x for x in eng.generate_batched([1, 2], 8, {"temperature": 0, "lora_scale": 0.0}, cancel, embeddings="img.emb") if x is not None]
        self.assertEqual(out, [9])
        self.assertEqual(len(sent), 1)
        self.assertTrue(sent[0].startswith("GENI "), sent)
        self.assertEqual(eng._image_draining, 0)
        self.assertIsNone(eng._ctl_owner)


class TestVisionTextLoraRace(unittest.TestCase):
    def _make_service(self):
        tok = srv.ByteTokenizer()
        recorded: list[tuple[threading.Event, float | None]] = []
        rec_lock = threading.Lock()

        class _CaptureEngine(srv.MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                with rec_lock:
                    recorded.append((cancel, sampling.get("lora_scale")))
                yield from super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)

        eng = _CaptureEngine(tok, "ok", max_context=4096)
        eng.spawn = ("strata", ["--lora", "/models/agent.safetensors:0.5"], None, None, {})
        svc = srv.Service(eng, tok, ChatTemplate(TERMINAL_DIR / "serve" / "chat_template.jinja"))
        svc.embeddings = SimpleNamespace(path=None, hy4=None, inkling=None)
        return svc, recorded

    def test_deterministic_interleave_never_races_embeddings_flag(self):
        svc, recorded = self._make_service()
        vis_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            }
        ]
        txt_msgs = [{"role": "user", "content": "hello text only"}]

        bar = threading.Barrier(2)
        errors: list[BaseException] = []
        vis_cancel = threading.Event()
        txt_cancel = threading.Event()

        def run_req(msgs, cancel):
            try:
                ids, thinking, eff_max = svc._prepare(msgs, None, {}, 8, None, {}, cancel, None)
                bar.wait(timeout=5.0)
                list(svc._run(ids, thinking, None, eff_max, {"temperature": 0}, cancel))
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t_vis = threading.Thread(target=run_req, args=(vis_msgs, vis_cancel), daemon=True)
        t_txt = threading.Thread(target=run_req, args=(txt_msgs, txt_cancel), daemon=True)
        t_vis.start()
        t_txt.start()
        t_vis.join(timeout=5.0)
        t_txt.join(timeout=5.0)

        self.assertEqual(errors, [])
        self.assertFalse(hasattr(svc.embeddings, "_agx_has_vision"))
        by_cancel = {c: ls for c, ls in recorded}
        self.assertEqual(by_cancel[vis_cancel], 0.0)
        self.assertEqual(by_cancel[txt_cancel], 0.5)

    def test_16_thread_vision_text_stress_zero_clobber(self):
        svc, recorded = self._make_service()
        vis_msgs = [{"role": "user", "content": "<|vision_start|><|image_pad|>read hud"}]
        txt_msgs = [{"role": "user", "content": "plain text prompt"}]
        errors: list[BaseException] = []
        expected: dict[threading.Event, float] = {}
        exp_lock = threading.Lock()

        def worker(idx: int):
            is_vis = (idx % 2) == 0
            msgs = vis_msgs if is_vis else txt_msgs
            want = 0.0 if is_vis else 0.5
            try:
                for _ in range(20):
                    cancel = threading.Event()
                    with exp_lock:
                        expected[cancel] = want
                    ids, thinking, eff_max = svc._prepare(msgs, None, {}, 4, None, {}, cancel, None)
                    time.sleep(0.001)
                    list(svc._run(ids, thinking, None, eff_max, {"temperature": 0}, cancel))
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(16)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=10.0)
            self.assertFalse(th.is_alive())

        self.assertEqual(errors, [])
        self.assertFalse(hasattr(svc.embeddings, "_agx_has_vision"))
        self.assertEqual(len(recorded), 320)
        for cancel, got in recorded:
            self.assertEqual(got, expected[cancel])

    def test_cancel_none_contextvar_isolation_and_reset(self):
        from serve.agx import lora_api as _lora_api

        captured: list[float | None] = []
        fake_ns = {
            "StrataEngine": type("FakeEng", (), {"sampling_keys": staticmethod(lambda s, **_kw: "")}),
            "Service": type(
                "FakeSvc",
                (),
                {
                    "__init__": lambda self: setattr(self, "embeddings", SimpleNamespace(path=None, hy4=None, inkling=None)) or setattr(self, "tok", None) or setattr(self, "engine", SimpleNamespace(spawn=None)),
                    "_prepare": lambda self, messages, *_a: ([1, 2], False, 4),
                    "_run": lambda self, _ids, _th, _tools, _mn, sampling, _cancel, **_kw: (captured.append((sampling or {}).get("lora_scale")), iter(()))[1],
                },
            ),
        }
        _lora_api.install(fake_ns)
        svc = fake_ns["Service"]()
        svc.lora_default_scale = 0.5
        vis_msgs = [{"role": "user", "content": "<|vision_start|><|image_pad|>img"}]
        txt_msgs = [{"role": "user", "content": "text"}]

        # Immutable/None cancel exercises the ContextVar fallback cleanly.
        ids_v, th_v, m_v = svc._prepare(vis_msgs, None, {}, 4, None, {}, None, None)
        list(svc._run(ids_v, th_v, None, m_v, {"temperature": 0}, None))
        ids_t, th_t, m_t = svc._prepare(txt_msgs, None, {}, 4, None, {}, None, None)
        list(svc._run(ids_t, th_t, None, m_t, {"temperature": 0}, None))
        # Direct _run with no preceding _prepare must NOT see stale True from vision call.
        list(svc._run([1, 2, 3], False, None, 4, {"temperature": 0}, None))

        self.assertFalse(hasattr(svc.embeddings, "_agx_has_vision"))
        self.assertEqual(captured, [0.0, 0.5, 0.5])


class TestBinaryIpcFraming(unittest.TestCase):
    def test_send_bin_emits_uniform_bin_n_header_and_i32_le_payload(self):
        captured: list[bytes] = []
        eng = srv.StrataEngine.__new__(srv.StrataEngine)
        eng.wlock = threading.Lock()
        eng.closing = False
        eng.proc = SimpleNamespace(stdin=SimpleNamespace(buffer=_FakeRawStdin(captured.append)))

        for cmd in ("GENB 8", "BGENB 3 8", "BGEND 3 8 pfx=4 pfx_hash=deadbeef"):
            ids = array.array("i", [10, 20, 30])
            eng._send_bin(cmd, ids)

        self.assertEqual(len(captured), 3)
        expected = [
            b"GENB 8 bin=3\n" + array.array("i", [10, 20, 30]).tobytes(),
            b"BGENB 3 8 bin=3\n" + array.array("i", [10, 20, 30]).tobytes(),
            b"BGEND 3 8 pfx=4 pfx_hash=deadbeef bin=3\n" + array.array("i", [10, 20, 30]).tobytes(),
        ]
        self.assertEqual(captured, expected)


if __name__ == "__main__":
    unittest.main()
