"""Unit tests for AGX LoRA Vision Bypass, Vision max_tokens=2048 & Anti-Xid teardown,
NVMe reaper 7d/1d split, CONV_DROP/SLOT_DROP IPC client calls, and unbound-method compat.
"""
from __future__ import annotations

import collections
import os
import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import nvme_reaper, server as srv  # noqa: E402
from serve.agx import lora_api, nvme_tier, vision_lazy  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

SERVER_PY = SERVE_DIR / "server.py"


class _FakeTok(srv.ByteTokenizer):
    """ByteTokenizer augmented with special vision token IDs for token-level bypass tests."""

    _VIS_IDS = {
        "<|vision_start|>": 256001,
        "<|image_pad|>": 256002,
        "<|video_pad|>": 256003,
    }

    def encode(self, text, parse_special=False, plain=()):
        if parse_special and text in self._VIS_IDS:
            return [self._VIS_IDS[text]]
        return super().encode(text, parse_special=parse_special, plain=plain)


def _make_service(spawn_args: list[str] | None = None, spawn_env: dict[str, str] | None = None):
    tok = _FakeTok()
    eng = srv.MockEngine(tok, "ok", max_context=4096)
    if spawn_args is not None or spawn_env is not None:
        eng.spawn = ("strata", list(spawn_args or []), None, None, dict(spawn_env or {}))
    tpl = ChatTemplate(SERVE_DIR / "chat_template.jinja")
    return srv.Service(eng, tok, tpl), eng


class TestVisionLoraBypass(unittest.TestCase):
    def test_parse_default_lora_scale_handles_windows_paths_and_env(self):
        self.assertIsNone(lora_api.parse_default_lora_scale(args=["--ctx-size", "4096"], env={}))
        self.assertEqual(
            lora_api.parse_default_lora_scale(args=["--lora", r"C:\models\adapter.safetensors:0.5"], env={}),
            0.5,
        )
        self.assertEqual(
            lora_api.parse_default_lora_scale(args=["--lora", "/srv/models/adapter.safetensors"], env={}),
            0.5,
        )
        self.assertEqual(
            lora_api.parse_default_lora_scale(args=["--lora", "a.safetensors:0.5"], env={"STRATA_LORA_SCALE": "0.25"}),
            0.25,
        )

    def test_text_only_uses_default_05_and_single_image_url_bypasses_to_00(self):
        svc, eng = _make_service(spawn_args=["--lora", "adapter.safetensors:0.5"])
        seen_sampling: list[dict] = []
        orig_gen = eng.generate

        def spy_gen(ids, max_new, sampling, cancel, embeddings=None):
            seen_sampling.append(dict(sampling or {}))
            return orig_gen(ids, max_new, sampling, cancel, embeddings=embeddings)

        eng.generate = spy_gen

        # 1. Text-only turn -> default 0.5 restored, caller req untouched.
        req_text = {"temperature": 0}
        ids_t, thinking_t, max_t = svc.prepare(
            [{"role": "user", "content": "hello world"}],
            None,
            {},
            16,
            req=req_text,
        )
        self.assertEqual(req_text, {"temperature": 0})
        list(svc._run(ids_t, thinking_t, None, max_t, req_text, threading.Event()))
        self.assertEqual(seen_sampling[-1]["lora_scale"], 0.5)

        # 2. Single image_url request -> lora_scale=0.0 automatically, caller req untouched.
        vis_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                ],
            }
        ]
        req_vis = {"temperature": 0}
        ids_v, thinking_v, max_v = svc.prepare(vis_msgs, None, {}, 16, req=req_vis)
        self.assertEqual(req_vis, {"temperature": 0})
        list(svc._run(ids_v, thinking_v, None, max_v, req_vis, threading.Event()))
        self.assertEqual(seen_sampling[-1]["lora_scale"], 0.0)

        # 3. Follow-up text-only conversation restores default 0.5 cleanly.
        req_text2 = {"temperature": 0}
        ids_t2, thinking_t2, max_t2 = svc.prepare(
            [{"role": "user", "content": "pure text follow up"}],
            None,
            {},
            16,
            req=req_text2,
        )
        list(svc._run(ids_t2, thinking_t2, None, max_t2, req_text2, threading.Event()))
        self.assertEqual(seen_sampling[-1]["lora_scale"], 0.5)

    def test_multiturn_history_with_prior_image_or_vision_tokens_zeros_scale(self):
        svc, eng = _make_service(spawn_args=["--lora", "adapter.safetensors:0.5"])
        seen_sampling: list[dict] = []
        orig_gen = eng.generate

        def spy_gen(ids, max_new, sampling, cancel, embeddings=None):
            seen_sampling.append(dict(sampling or {}))
            return orig_gen(ids, max_new, sampling, cancel, embeddings=embeddings)

        eng.generate = spy_gen

        history_with_img = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is in this image?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                ],
            },
            {"role": "assistant", "content": "A circuit board."},
            {"role": "user", "content": "zoom into the left corner text-only question"},
        ]
        req_hist = {"temperature": 0}
        ids_h, thinking_h, max_h = svc.prepare(history_with_img, None, {}, 16, req=req_hist)
        list(svc._run(ids_h, thinking_h, None, max_h, req_hist, threading.Event()))
        self.assertEqual(seen_sampling[-1]["lora_scale"], 0.0)

        # Even without prepare(), vision special token IDs in prompt trigger lora_scale=0.0.
        ids_tok = [10, 256001, 256002, 11]
        list(svc._run(ids_tok, False, None, 16, {"temperature": 0}, threading.Event()))
        self.assertEqual(seen_sampling[-1]["lora_scale"], 0.0)

    def test_explicit_caller_lora_scale_override_respected_and_validated(self):
        svc, eng = _make_service(spawn_args=["--lora", "adapter.safetensors:0.5"])
        seen_sampling: list[dict] = []
        orig_gen = eng.generate

        def spy_gen(ids, max_new, sampling, cancel, embeddings=None):
            seen_sampling.append(dict(sampling or {}))
            return orig_gen(ids, max_new, sampling, cancel, embeddings=embeddings)

        eng.generate = spy_gen

        vis_msgs = [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}],
            }
        ]
        req_ovr = {"temperature": 0, "lora_scale": 0.25}
        ids_o, thinking_o, max_o = svc.prepare(vis_msgs, None, {}, 16, req=req_ovr)
        list(svc._run(ids_o, thinking_o, None, max_o, req_ovr, threading.Event()))
        self.assertEqual(seen_sampling[-1]["lora_scale"], 0.25)

        for bad in (-0.1, float("nan"), float("inf"), "0.5", True):
            with self.assertRaises(ValueError):
                lora_api.validate_lora_scale(bad)

        # StrataEngine.sampling_keys emits lora_scale= cleanly when set.
        keys = srv.StrataEngine.sampling_keys({"temperature": 0, "lora_scale": 0.0})
        self.assertIn("lora_scale=0.0", keys)

    def test_concurrent_text_and_vision_drains_slots_and_runs_exclusive_solo(self):
        # 1. Helper predicate truth table.
        eng_plain = SimpleNamespace(_agx_lora_default_scale=None, spawn=None)
        self.assertFalse(lora_api.needs_exclusive_lora_solo(eng_plain, {"lora_scale": 0.0}))

        eng_lora = SimpleNamespace(_agx_lora_default_scale=0.5, spawn=None)
        self.assertFalse(lora_api.needs_exclusive_lora_solo(eng_lora, {"lora_scale": 0.5}))
        self.assertTrue(lora_api.needs_exclusive_lora_solo(eng_lora, {"lora_scale": 0.0}))
        self.assertTrue(lora_api.needs_exclusive_lora_solo(eng_lora, {"lora_scale": 0.25}))
        self.assertTrue(lora_api.needs_exclusive_lora_solo(eng_lora, {}, embeddings="emb.bin"))
        self.assertFalse(lora_api.needs_exclusive_lora_solo(eng_lora, {}))

        # 2. Live StrataEngine.generate_batched drain -> exclusive solo GENI -> release fence.
        def _make_batched_eng():
            eng = srv.StrataEngine.__new__(srv.StrataEngine)
            eng._agx_lora_default_scale = 0.5
            eng.batch = 2
            eng.slot_cv = threading.Condition()
            eng.slot_busy = [True, False]
            eng.slot_claims = {0}
            eng.slot_order = [0, 1]
            eng.slot_held = [[1, 2], []]
            eng.slot_held_crc = [0, 0]
            eng.slot_last_len = [2, 0]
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
            eng._done_finish = lambda: "stop"
            eng._reap_orphan_slots = lambda: None
            eng._send_for = lambda born, cmd: None
            eng._drain_control = lambda *_a, **_kw: "DONE stop"
            eng._quarantine_control = lambda *_a, **_kw: None
            eng.sent = []
            eng.saw_drain_active = False

            def _send(cmd: str):
                self.assertFalse(any(eng.slot_busy), f"sent {cmd!r} while slot still busy!")
                self.assertFalse(cmd.startswith(("BGEN ", "BGENI ")), f"vision used batched cmd: {cmd!r}")
                self.assertEqual(eng._image_draining, 1)
                eng.sent.append(cmd)

            def _control(cancel, arrived, want_lp=False, lines_q=None):
                eng.last = {"finish": "stop", "reused": 0, "generated": 1}
                arrived(42)
                yield 42

            eng._send = _send
            eng._control = _control
            return eng

        eng = _make_batched_eng()
        cancel = threading.Event()
        errors: list[BaseException] = []
        toks_out: list[int] = []
        entered_drain = threading.Event()

        def _run_vision():
            try:
                gen = eng.generate_batched([10, 11], 8, {"temperature": 0, "lora_scale": 0.0}, cancel, embeddings="img.emb")
                for item in gen:
                    if item is None:
                        entered_drain.set()
                    else:
                        toks_out.append(item)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t = threading.Thread(target=_run_vision, daemon=True)
        t.start()
        self.assertTrue(entered_drain.wait(timeout=2.0), "vision request never entered drain wait while text slot busy")
        self.assertEqual(eng.sent, [], "vision sent engine command before active text slot finished")
        with eng.slot_cv:
            self.assertEqual(eng._image_draining, 1)
            eng.slot_busy[0] = False
            eng.slot_claims.discard(0)
            eng.slot_cv.notify_all()
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(toks_out, [42])
        self.assertEqual(len(eng.sent), 1)
        self.assertTrue(eng.sent[0].startswith("GENI "), eng.sent[0])
        self.assertIn("lora_scale=0.0", eng.sent[0])
        self.assertEqual(eng._image_draining, 0)
        self.assertIsNone(eng._ctl_owner)

        # 3. Cancel during drain always releases _image_draining and ctl cleanly.
        eng2 = _make_batched_eng()
        cancel2 = threading.Event()
        entered2 = threading.Event()
        errs2: list[BaseException] = []

        def _run_cancel():
            try:
                for item in eng2.generate_batched([10, 11], 8, {"temperature": 0, "lora_scale": 0.0}, cancel2):
                    if item is None:
                        entered2.set()
                        cancel2.set()
            except BaseException as exc:  # noqa: BLE001
                errs2.append(exc)

        t2 = threading.Thread(target=_run_cancel, daemon=True)
        t2.start()
        self.assertTrue(entered2.wait(timeout=2.0))
        t2.join(timeout=3.0)
        self.assertFalse(t2.is_alive())
        self.assertEqual(errs2, [])
        self.assertEqual(eng2.sent, [])
        self.assertEqual(eng2._image_draining, 0)
        self.assertIsNone(eng2._ctl_owner)


class TestVisionMaxTokensAndAntiXid(unittest.TestCase):
    def test_vision_max_tokens_2048_and_max_pixels_alias(self):
        cfg = {
            "vision": {
                "exe": "strata-vision",
                "mmproj": "mmproj.gguf",
                "model": "strata-vision",
                "max_tokens": 2048,
            },
            "args": [],
        }
        with mock.patch.dict(os.environ, {}, clear=True):
            out = vision_lazy.apply_vision_lazy_env(cfg)
        self.assertEqual(out["vision"]["max_tokens"], 2048)
        argv = srv.Vision.reader_args(out["vision"])
        self.assertIn("--max-tokens", argv)
        idx = argv.index("--max-tokens")
        self.assertEqual(argv[idx + 1], "2048")

        # --vision-max-pixels alias maps cleanly to max_tokens=2048 (2048 * 784 = 1605632).
        cfg_px = {
            "vision": {"exe": "strata-vision", "mmproj": "mmproj.gguf", "model": "strata-vision"},
            "args": ["--vision-max-pixels", "1605632"],
        }
        with mock.patch.dict(os.environ, {}, clear=True):
            out_px = vision_lazy.apply_vision_lazy_env(cfg_px)
        self.assertEqual(out_px["vision"]["max_tokens"], 2048)

    def test_anti_xid_shutdown_order_in_server_source(self):
        src = SERVER_PY.read_text(encoding="utf-8")
        marker = "# AGX-HOOK:anti_xid_shutdown"
        pos = src.find(marker)
        self.assertNotEqual(pos, -1)
        snippet = src[pos : pos + 200]
        self.assertLess(
            snippet.index("vision.shutdown"),
            snippet.index('getattr(engine, "close"'),
            "vision.shutdown must precede engine.close to prevent 4-GPU exit NVML/Xid races",
        )


class TestNvmeReaperSplit(unittest.TestCase):
    def test_7d_bases_1d_sessions_split_and_pinned_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            now = 2_000_000_000.0
            day = 86_400.0

            k_b_keep = "a" * 64
            k_b_reap = "b" * 64
            k_b_pin = "c" * 64
            k_s_keep = "11" + ("1" * 62)
            k_s_reap = "22" + ("2" * 62)
            k_s_pin = "33" + ("3" * 62)

            # Bases: 3d kept, 8d reaped, 8d pinned kept.
            b_keep = root / "bases" / f"b_{k_b_keep}.strsess"
            b_reap = root / "bases" / f"b_{k_b_reap}.strsess"
            b_pin = root / "bases" / f"b_{k_b_pin}.strsess"
            # Sessions: 12h kept, 2d reaped, 2d pinned kept.
            s_keep = root / "sessions" / k_s_keep[:2] / f"{k_s_keep}.strsess"
            s_reap = root / "sessions" / k_s_reap[:2] / f"{k_s_reap}.strsess"
            s_pin = root / "sessions" / k_s_pin[:2] / f"{k_s_pin}.strsess"

            for p in (b_keep, b_reap, b_pin, s_keep, s_reap, s_pin):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"slotdata")

            os.utime(b_keep, (now - 3 * day, now - 3 * day))
            os.utime(b_reap, (now - 8 * day, now - 8 * day))
            os.utime(b_pin, (now - 8 * day, now - 8 * day))
            os.utime(s_keep, (now - 0.5 * day, now - 0.5 * day))
            os.utime(s_reap, (now - 2 * day, now - 2 * day))
            os.utime(s_pin, (now - 2 * day, now - 2 * day))

            with mock.patch.dict(os.environ, {}, clear=True):
                reaper = nvme_reaper.NvmeReaper(str(root), high_bytes=0, min_free_bytes=0)
            self.assertEqual(reaper.base_ttl_sec, 604800.0)
            self.assertEqual(reaper.session_ttl_sec, 86400.0)
            stats = reaper.run_reap_pass(
                active_keys={k_b_pin, k_s_pin},
                now=now,
                statvfs_fn=lambda _: SimpleNamespace(f_bavail=10**9, f_frsize=4096),
            )
            self.assertEqual(stats["reaped_ttl"], 2)
            self.assertTrue(b_keep.exists())
            self.assertFalse(b_reap.exists())
            self.assertTrue(b_pin.exists())
            self.assertTrue(s_keep.exists())
            self.assertFalse(s_reap.exists())
            self.assertTrue(s_pin.exists())


class TestConvAndSlotDropIpc(unittest.TestCase):
    def _make_ipc_engine(self):
        eng = srv.StrataEngine.__new__(srv.StrataEngine)
        eng.lock = threading.Lock()
        eng.wlock = threading.Lock()
        eng.lines = queue.Queue()
        eng.nvme_lines = queue.Queue()
        eng.slot_q = []
        eng.slot_busy = [False, False, False]
        eng.slot_held = [[1], [2], [3]]
        eng.slot_held_crc = [0, 0, 0]
        eng.slot_last_len = [1, 1, 1]
        eng.slot_live = [None, None, None]
        eng.slot_cv = threading.Condition()
        eng.nvme_ipc_lock = threading.Lock()
        eng.ended = False
        eng.closing = False
        eng.gen = 1
        eng.last_err = ""
        eng.diag = collections.deque(maxlen=32)
        eng.log = None
        eng.started = threading.Event()
        eng.err = None
        eng.tail = collections.deque(maxlen=32)
        eng._nvme_hydrate_lock = threading.Lock()
        eng._nvme_hydrate_waiters = {}
        eng.alive = lambda: not eng.ended

        sent: list[str] = []
        stdout_q: queue.Queue[str | None] = queue.Queue()

        class _Stdin:
            def write(self, data):
                text = data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else str(data)
                line = text.strip()
                sent.append(line)
                if line.startswith("CONV_DROP "):
                    key = line.split(" ", 1)[1]
                    stdout_q.put(f"OK CONV_DROP {key} dropped\n")
                elif line.startswith("SLOT_DROP "):
                    slot = line.split(" ", 1)[1]
                    stdout_q.put("ERR SLOT_DROP busy\n" if slot == "99" else f"OK SLOT_DROP {slot}\n")

            def flush(self):
                pass

        def _stdout_iter():
            while True:
                item = stdout_q.get()
                if item is None:
                    return
                yield item

        eng.proc = SimpleNamespace(
            stdin=_Stdin(),
            stdout=_stdout_iter(),
            poll=lambda: None,
            returncode=None,
        )
        pump_t = threading.Thread(target=eng._pump, daemon=True)
        pump_t.start()
        return eng, sent, stdout_q, pump_t

    def test_conv_drop_and_slot_drop_roundtrip_and_pump_routing(self):
        eng, sent, stdout_q, pump_t = self._make_ipc_engine()
        try:
            res = nvme_tier.conv_drop(eng, "conv-abc-123")
            self.assertTrue(res["ok"])
            self.assertEqual(res["key"], "conv-abc-123")
            self.assertEqual(res["status"], "dropped")
            self.assertEqual(sent[-1], "CONV_DROP conv-abc-123")
            self.assertTrue(eng.lines.empty())

            res2 = nvme_tier.slot_drop(eng, 2)
            self.assertTrue(res2["ok"])
            self.assertEqual(res2["slot"], 2)
            self.assertEqual(res2["raw"], "OK SLOT_DROP 2")
            self.assertEqual(eng.slot_held[2], [])
            self.assertEqual(sent[-1], "SLOT_DROP 2")

            res3 = nvme_tier.slot_drop(eng, 99)
            self.assertFalse(res3["ok"])
            self.assertIn("ERR SLOT_DROP busy", res3["raw"])

            with self.assertRaises(ValueError):
                nvme_tier.conv_drop(eng, "bad key\n")
            with self.assertRaises(ValueError):
                nvme_tier.slot_drop(eng, -1)
        finally:
            stdout_q.put(None)
            pump_t.join(timeout=2.0)


class TestUnboundMethodCompatibility(unittest.TestCase):
    def test_unbound_method_calls_on_server_classes(self):
        svc, eng = _make_service()
        # StrataEngine.sampling_keys
        self.assertIn("temperature=0.7", srv.StrataEngine.sampling_keys({"temperature": 0.7}))
        # StrataEngine.pick_slot
        eng_slot = srv.StrataEngine.__new__(srv.StrataEngine)
        eng_slot.slot_busy = [False, True]
        eng_slot.slot_order = [0, 1]
        eng_slot.batch = 2
        eng_slot.slot_claims = set()
        eng_slot.slot_held = [[1, 2, 3], []]
        eng_slot.slot_used = [1.0, 2.0]
        eng_slot.slot_held_crc = [0, 0]
        eng_slot.slot_last_len = [3, 0]
        eng_slot.slot_live = [None, None]
        eng_slot.waiting = 0
        self.assertEqual(srv.StrataEngine.pick_slot(eng_slot, [1, 2, 3]), 0)
        # Service.prepare & Service.encode_prompt
        ids, _, _ = srv.Service.prepare(svc, [{"role": "user", "content": "hi"}], None, {}, 8)
        self.assertTrue(ids)
        enc = srv.Service.encode_prompt(svc, [{"role": "user", "content": "hi"}], None, {})
        self.assertTrue(enc)


if __name__ == "__main__":
    unittest.main()
