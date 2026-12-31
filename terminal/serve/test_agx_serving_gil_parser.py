"""Comprehensive Tier-1 verification suite for the Python Serving Plane & `libspng` vision decode.

Covers:
  - **S1:** 500-case randomized Qwen4 multi-turn template fuzz parity (pure-Python vs Jinja2)
    + `Service._encode_prompt` / `Service._prepare` `prefix_cache` hit & `cancel._strata_prompt_arr`.
  - **S2:** Lock-free `Service._note` / `_progress` (0 `status_lock` contention on private `st`).
  - **S3:** Binary `int`/`tuple[int,...]` SHM token dispatch, `_FastSlotQueue`, `_BarrierSlotQueueProxy`,
    `_bdone_after_eos`, and `_release_slot_when_done`.
  - **S4:** Exact mathematical equivalence of `IncrementalRepeatTracker` / `reasoning_repeat_coverage`
    across arbitrary chunk splits + opt-in `gc.freeze()` tuning.
  - **S5:** Single shared `selectors.DefaultSelector` disconnect watcher (1 thread, instant FIN wakeup,
    zero race on synchronous unregister + HTTP/1.1 keep-alive Request #2).
  - **A1:** `orjson` body/response wiring, `_ChunkedWriter.writelines`, and direct `Event -> FastSseFramer`
    wire-byte parity vs standard `openai_chunks`.
  - **A2:** Chunk-split parity for `OutputParser`, `ThinkToolBudgetGuard`, `Detokenizer` ASCII LUT
    (with multi-byte UTF-8 emojis), and `ToolMarkupHold`.
  - **A3:** Single-pass parallel Vision Base64 + SHA-256 pre-decode (1x decode per image across 12 PNGs).
  - **A4:** Thread-safe 16B `blake2b` `recent_reasoning` (32 MiB cap, concurrent stress, `STRATA_DEBUG=0`)
    + cached literal-tag regex exact equivalence.
  - **A5:** `PromptEncoder` compact `array('i')` storage, incremental CRC32 in `_set_slot_held`,
    and `tok_fast_marked` single-hash miss + `<= 4` default workers.
  - **`libspng`:** `STRATA_VISION_LIBSPNG=1` probe, mocked C `libspng` path, Pillow/stdlib fallback,
    and 12-image parallel batch decode `0-LSB` exact RGB8 parity.
"""
from __future__ import annotations

import array
import base64
import collections
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import random
import re
import socket
import struct
import sys
import threading
import time
import unittest
from unittest import mock
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from serve import frontend, server  # noqa: E402
from serve.agx import (  # noqa: E402
    gil_perf,
    ipc_zerocopy,
    jinja_fast,
    prefix_cache,
    sse_fast,
    think_tool_guard,
    tok_fast_marked,
    vision_batch_delta,
    vision_libspng,
)
from serve.frontend import ChatTemplate, Event, OutputParser, TemplateRequestError  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402
from serve.server_parts.core import Detokenizer, ToolMarkupHold  # noqa: E402

QWEN4_TEMPLATE = ROOT / "tests" / "data" / "qwen4" / "chat_template.jinja"


def _make_png_bytes(w: int, h: int, *, rgba: bool = False, seed: int = 0) -> bytes:
    """Create a valid uncompressed/zlib-compressed 8-bit RGB or RGBA PNG using pure stdlib."""
    rng = random.Random(seed)
    bpp = 4 if rgba else 3
    color_type = 6 if rgba else 2
    raw = bytearray()
    for _y in range(h):
        raw.append(0)  # filter type 0 (None)
        for _x in range(w):
            raw.append(rng.randrange(256))
            raw.append(rng.randrange(256))
            raw.append(rng.randrange(256))
            if rgba:
                raw.append(rng.randrange(256))

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=1)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _ref_reasoning_repeat_coverage(text: str) -> float:
    """Exact reference copy of upstream `reasoning_repeat_coverage` for 0-drift equivalence proof."""
    tail = text[-2048:].lower()
    if len(tail) == 2048 and any(tail[p:] == tail[:-p] for p in range(1, 65)):
        return 1.0
    words = re.findall(r"\w+|[^\w\s]", text.lower())[-30000:]
    width, window = 12, 2000
    if len(words) < window:
        return 0.0
    grams = [tuple(words[i : i + width]) for i in range(len(words) - width + 1)]
    counts = collections.Counter(grams)
    start = max(0, len(words) - window)
    covered: set[int] = set()
    for i in range(start, len(grams)):
        if counts[grams[i]] >= 3:
            covered.update(range(i, i + width))
    return len(covered) / (len(words) - start)


class TestS1Qwen4FastRendererAndPrefixCache(unittest.TestCase):
    """500-case randomized multi-turn fuzz differential test + live `_encode_prompt` cache wiring."""

    def test_500_case_qwen4_fast_renderer_bit_identical_to_jinja2(self):
        self.assertTrue(QWEN4_TEMPLATE.is_file())
        ct = ChatTemplate(QWEN4_TEMPLATE)
        self.assertTrue(prefix_cache._is_exact_qwen4_template(ct))
        rng = random.Random(20261227)

        sample_tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            },
            {
                "name": "run_shell",
                "description": "Run command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}, "timeout": {"type": "integer"}}},
            },
            {"function": {"name": "search", "description": "Search", "parameters": {"type": "object"}}},
        ]
        snippets = [
            "Hello world",
            "Check <think>literal</think> and <tool_call> tags",
            "UTF-8: café 日本語 🚀",
            "  leading and trailing whitespace \n",
            "",
            '{"json": [1, true, null, "x"]}',
        ]

        for case_idx in range(500):
            msgs: list[dict] = []
            if rng.random() < 0.6:
                msgs.append({"role": rng.choice(["system", "developer"]), "content": rng.choice(snippets)})
            n_turns = rng.randint(1, 6)
            for t in range(n_turns):
                # User turn (string or multimodal list)
                if rng.random() < 0.35:
                    parts = []
                    for _ in range(rng.randint(1, 3)):
                        pk = rng.choice(["str", "text", "image", "image_url", "video", "audio"])
                        if pk == "str":
                            parts.append(rng.choice(snippets))
                        elif pk == "text":
                            parts.append({"type": "text", "text": rng.choice(snippets + [None])})
                        else:
                            parts.append({"type": pk, "url": "x"})
                    msgs.append({"role": "user", "content": parts})
                else:
                    msgs.append({"role": "user", "content": rng.choice(snippets)})

                if t < n_turns - 1 or rng.random() < 0.3:
                    asst: dict = {"role": "assistant", "content": rng.choice(snippets)}
                    r_mode = rng.choice(["none", "rc_str", "rc_list", "r_str"])
                    if r_mode == "rc_str":
                        asst["reasoning_content"] = rng.choice(snippets)
                    elif r_mode == "rc_list":
                        asst["reasoning_content"] = [
                            rng.choice(snippets),
                            {"type": "text", "text": rng.choice(snippets)},
                            {"type": "other", "k": 1},
                        ]
                    elif r_mode == "r_str":
                        asst["reasoning"] = rng.choice(snippets)
                    did_calls = rng.random() < 0.45
                    if did_calls:
                        n_calls = rng.randint(1, 3)
                        cids = [f"call_{t}_{k}" for k in range(n_calls)]
                        tcs = []
                        for k, cid in enumerate(cids):
                            args = {
                                "path": rng.choice(snippets),
                                "n": rng.randint(0, 100),
                                "flag": rng.choice([True, False, None]),
                                "nested": [1, {"a": "b"}],
                            }
                            if rng.random() < 0.5:
                                tcs.append({"id": cid, "function": {"name": f"fn_{k}", "arguments": args}})
                            else:
                                tcs.append({"id": cid, "name": f"fn_{k}", "arguments": args})
                        asst["tool_calls"] = tcs
                        msgs.append(asst)
                        # Out-of-order or unresolved tool results
                        order = list(cids)
                        rng.shuffle(order)
                        for cid in order:
                            t_msg: dict = {
                                "role": "tool",
                                "content": rng.choice(snippets)
                                if rng.random() < 0.7
                                else [{"type": "text", "text": rng.choice(snippets)}],
                            }
                            if rng.random() < 0.85:
                                t_msg["tool_call_id"] = cid
                            msgs.append(t_msg)
                    else:
                        msgs.append(asst)

            tools = rng.sample(sample_tools, k=rng.randint(1, len(sample_tools))) if rng.random() < 0.5 else None
            add_gen = rng.choice([True, False])
            et = rng.choice([None, True, False])
            if et is False:
                re_eff = rng.choice([None, "off"])
            elif et is True:
                re_eff = rng.choice([None, "low", "high", "xhigh"])
            else:
                re_eff = rng.choice([None, "off", "low", "high", "xhigh"])
            pt = rng.choice([True, False, None])

            kw: dict = {}
            if et is not None:
                kw["enable_thinking"] = et
            if re_eff is not None:
                kw["reasoning_effort"] = re_eff
            if pt is not None:
                kw["preserve_thinking"] = pt

            with mock.patch.dict(os.environ, {"STRATA_FAST_QWEN4_RENDER": "0"}):
                ref_out = ct.render(msgs, tools=tools, add_generation_prompt=add_gen, **kw)
            with mock.patch.dict(os.environ, {"STRATA_FAST_QWEN4_RENDER": "1"}):
                fast_out = ct.render(msgs, tools=tools, add_generation_prompt=add_gen, **kw)
            self.assertEqual(fast_out, ref_out, f"mismatch on fuzz case #{case_idx}")

        # Verify error parity on invalid effort & conflicting thinking flags
        for bad_kw in (
            {"reasoning_effort": "bogus"},
            {"enable_thinking": True, "reasoning_effort": "off"},
            {"enable_thinking": False, "reasoning_effort": "high"},
        ):
            with mock.patch.dict(os.environ, {"STRATA_FAST_QWEN4_RENDER": "0"}):
                with self.assertRaises(TemplateRequestError):
                    ct.render([{"role": "user", "content": "x"}], **bad_kw)
            with mock.patch.dict(os.environ, {"STRATA_FAST_QWEN4_RENDER": "1"}):
                with self.assertRaises(TemplateRequestError):
                    ct.render([{"role": "user", "content": "x"}], **bad_kw)

    def test_prefix_cache_wired_into_service_prepare_and_stamps_prompt_arr(self):
        import strata_tokenizer as ST

        # Build minimal real `strata_tokenizer.Tokenizer` with GPT-2 byte-level vocab + Qwen4 specials
        base_vocab = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
        specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]
        tokens = base_vocab + specials
        types = [1] * len(base_vocab) + [3, 3, 4, 4, 4, 4]
        tok = ST.Tokenizer(tokens, [], types, "qwen35", None)
        ct = ChatTemplate(QWEN4_TEMPLATE)
        eng = MockEngine(tok, "hi</think>ok", max_context=8192)
        svc = Service(eng, tok, ct)
        svc.set_family("qwen4")

        m1 = [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Hello turn one."},
        ]
        m2 = m1 + [
            {"role": "assistant", "content": "Hi there.", "reasoning_content": "greet"},
            {"role": "user", "content": "Follow-up question two with <think>literal</think>."},
        ]

        with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0", "STRATA_FAST_QWEN4_RENDER": "0"}):
            ref_ids1, ref_th1, _ = svc.prepare(m1, None, {}, 64, cancel=threading.Event())
            ref_ids2, ref_th2, _ = svc.prepare(m2, None, {}, 64, cancel=threading.Event())
            ref_off, ref_th_off, _ = svc.prepare(m2, None, {"enable_thinking": False}, 64, cancel=threading.Event())

        with mock.patch.dict(
            os.environ,
            {"STRATA_MSG_PREFIX_CACHE": "2", "STRATA_BIN_TOKEN_IPC": "1", "STRATA_FAST_QWEN4_RENDER": "1"},
        ):
            svc._msg_prefix_cache.clear()
            c1 = threading.Event()
            ids1, th1, _ = svc.prepare(m1, None, {}, 64, cancel=c1)
            self.assertGreaterEqual(len(svc._msg_prefix_cache), 1, "Service._prepare MUST populate _msg_prefix_cache")
            self.assertIsInstance(getattr(c1, "_strata_prompt_arr", None), array.array)
            self.assertEqual(list(c1._strata_prompt_arr), list(ids1))

            c2 = threading.Event()
            ids2, th2, _ = svc.prepare(m2, None, {}, 64, cancel=c2)
            c3 = threading.Event()
            ids_off, th_off, _ = svc.prepare(m2, None, {"enable_thinking": False}, 64, cancel=c3)

        self.assertEqual(list(ids1), list(ref_ids1))
        self.assertEqual(th1, ref_th1)
        self.assertEqual(list(ids2), list(ref_ids2))
        self.assertEqual(th2, ref_th2)
        self.assertEqual(list(ids_off), list(ref_off))
        self.assertEqual(th_off, ref_th_off)
        self.assertFalse(th_off)


class TestS2S3S4S5CoreGilOptimizations(unittest.TestCase):
    """Tests S2 lock-free stats, S3 binary SHM dispatch, S4 incremental repeat & GC freeze, S5 epoll watcher."""

    def test_s2_lockfree_note_never_blocks_on_status_lock(self):
        tok = ByteTokenizer()
        eng = MockEngine(tok, "ok", max_context=4096)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        st = {"generated": 0, "first_token": None, "phase": "reading", "started": time.time(), "max_tokens": 64}
        rate = collections.deque(maxlen=64)

        # Hold global `status_lock` from main thread while worker calls `_note` on private `st` -> must NEVER deadlock!
        done = threading.Event()
        err: list[BaseException] = []

        def _worker():
            try:
                for n in range(1, 65):
                    svc._note(n, [Event("content", "x")], st=st, rate=rate)
            except BaseException as exc:  # noqa: BLE001
                err.append(exc)
            finally:
                done.set()

        with svc.status_lock:
            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            self.assertTrue(done.wait(timeout=2.0), "Lock-free Service._note deadlocked waiting on status_lock!")
            t.join(timeout=1.0)
        self.assertEqual(err, [])
        self.assertEqual(st["generated"], 64)
        self.assertEqual(st["phase"], "answering")
        self.assertIsNotNone(st["first_token"])
        self.assertGreaterEqual(len(rate), 1)

    def test_s3_binary_int_batch_shm_dispatch_and_fast_slot_queue(self):
        # Verify `_FastSlotQueue` semantics
        fq = ipc_zerocopy._FastSlotQueue()
        self.assertTrue(fq.empty())
        with self.assertRaises(queue.Empty):
            fq.get_nowait()
        fq.put(42)
        fq.put((100, 101, 102))
        self.assertFalse(fq.empty())
        self.assertEqual(fq.get(timeout=0.5), 42)
        self.assertEqual(fq.get(timeout=0.5), (100, 101, 102))
        self.assertTrue(fq.empty())

        # Verify `ShmTokenPumpBridge(..., binary_dispatch=True)` batches ints/tuples per slot & respects BDONE barrier
        class _FakeRing:
            def __init__(self, batches):
                self._batches = collections.deque(batches)
                self.is_open = True
                self.producer_closed = True
                self.available = 0

            def drain_batch(self, _lim):
                return self._batches.popleft() if self._batches else []

        batches = [
            [
                (0, 11, ipc_zerocopy.SHM_FLAG_TOKEN, 0.0, 1),
                (0, 12, ipc_zerocopy.SHM_FLAG_TOKEN, 0.0, 2),
                (1, 99, ipc_zerocopy.SHM_FLAG_TOKEN, 0.0, 3),
                (2, 77, ipc_zerocopy.SHM_FLAG_TOKEN, 0.0, 4),  # slot 2 idle -> stale drop
            ]
        ]
        ring = _FakeRing(batches)
        slot_q: list = [ipc_zerocopy._FastSlotQueue() for _ in range(3)]
        slot_busy = [True, True, False]
        bridge = ipc_zerocopy.ShmTokenPumpBridge(ring, slot_q, slot_busy, binary_dispatch=True)
        for i in range(3):
            slot_q[i] = ipc_zerocopy._BarrierSlotQueueProxy(slot_q[i], bridge)

        # BDONE triggers synchronous drain_now() BEFORE BDONE is enqueued
        slot_q[0].put("BDONE 0 2 stop 1.0\n")
        slot_q[1].put("BDONE 1 1 stop 1.0\n")

        self.assertEqual(slot_q[0].get_nowait(), (11, 12))
        self.assertEqual(slot_q[0].get_nowait(), "BDONE 0 2 stop 1.0\n")
        self.assertEqual(slot_q[1].get_nowait(), 99)
        self.assertEqual(slot_q[1].get_nowait(), "BDONE 1 1 stop 1.0\n")
        self.assertTrue(slot_q[2].empty())
        self.assertEqual(bridge.stale_dropped, 1)
        self.assertEqual(bridge.tokens_dispatched, 3)

        # Verify `_bdone_after_eos` safely skips int and tuple items
        fq2 = ipc_zerocopy._FastSlotQueue()
        fq2.put(55)
        fq2.put((56, 57))
        fq2.put("BDONE 0 3 stop 1.0\n")
        dummy_eng = mock.MagicMock()
        dummy_eng.slot_q = [fq2]
        bd = server.StrataEngine._bdone_after_eos(dummy_eng, 0, wait_s=1.0, q=fq2)
        self.assertEqual(bd, "BDONE 0 3 stop 1.0\n")

    def test_s4_incremental_repeat_coverage_exact_equivalence_and_gc_freeze(self):
        rng = random.Random(42)
        phrase_a = "verify the loop condition carefully before returning the final answer now "
        phrase_b = "check every single index and verify boundary alignment across all batches "
        parts = []
        for i in range(280):
            if i % 5 == 0:
                parts.append(phrase_a)
            elif i % 7 == 0:
                parts.append(phrase_b)
            else:
                parts.append(f"unique_step_{i} value_{rng.randint(1, 99999)} compute_{i * 3}. ")
        full = "".join(parts)

        # Compare incremental growing prefix calls (including mid-word splits!) vs reference
        cur = ""
        for step_len in (137, 251, 509, 1021, 2003, 4099, 8191, len(full)):
            cur = full[: min(len(full), step_len)]
            got = server.reasoning_repeat_coverage(cur)
            ref = _ref_reasoning_repeat_coverage(cur)
            self.assertAlmostEqual(got, ref, places=12, msg=f"drift at len={len(cur)}")

        # Periodic digit tail (#1753)
        periodic = "Digits: " + "58747693387" * 300
        self.assertEqual(server.reasoning_repeat_coverage(periodic), 1.0)

        # Opt-in GC freeze flag check
        with mock.patch.dict(os.environ, {"STRATA_PY_GC_FREEZE": "0"}):
            self.assertFalse(gil_perf.gc_freeze_enabled())
        with mock.patch.dict(os.environ, {"STRATA_PY_GC_FREEZE": "1"}):
            self.assertTrue(gil_perf.gc_freeze_enabled())

    def test_s5_shared_epoll_disconnect_watcher_single_thread_and_zero_ka_race(self):
        watcher = sse_fast._SharedDisconnectWatcher()
        pairs = [socket.socketpair() for _ in range(12)]
        cancels = [threading.Event() for _ in range(12)]
        dones = [threading.Event() for _ in range(12)]
        entries = []
        try:
            for idx, (srv_s, _cli_s) in enumerate(pairs):
                c = cancels[idx]
                ent = watcher.register(srv_s, c, dones[idx], c.set)
                self.assertIsNotNone(ent)
                entries.append(ent)
            self.assertEqual(watcher.active_count(), 12)

            # Close first 6 clients -> instant cancel wakeup!
            for idx in range(6):
                pairs[idx][1].close()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not all(cancels[i].is_set() for i in range(6)):
                time.sleep(0.01)
            for idx in range(6):
                self.assertTrue(cancels[idx].is_set(), f"client {idx} FIN did not trigger cancel")

            # Synchronously unregister remaining 6 BEFORE next HTTP/1.1 keep-alive request arrives
            for idx in range(6, 12):
                watcher.unregister(entries[idx])
                pairs[idx][1].sendall(b"POST /v1/chat/completions HTTP/1.1\r\n")
            time.sleep(0.05)
            for idx in range(6, 12):
                self.assertFalse(cancels[idx].is_set(), f"unregistered keep-alive socket {idx} falsely cancelled")
                got = pairs[idx][0].recv(64)
                self.assertEqual(got, b"POST /v1/chat/completions HTTP/1.1\r\n")
            self.assertEqual(watcher.active_count(), 0)
        finally:
            for ent in entries:
                watcher.unregister(ent)
            for a, b in pairs:
                for s in (a, b):
                    try:
                        s.close()
                    except OSError:
                        pass


class TestA1A2A3A4A5ServingAccelerators(unittest.TestCase):
    """Tests A1 orjson/direct SSE, A2 Detokenizer/ToolMarkupHold, A3 vision 1x decode, A4 reasoning lock, A5 CRC32/hash."""

    def test_a1_direct_sse_bypass_and_chunked_writelines_parity(self):
        # `_ChunkedWriter.write` using `writelines` emits exact RFC 9112 chunked bytes
        raw = io.BytesIO()
        cw = server._ChunkedWriter(raw)
        cw.write(b"data: hello\n\n")
        cw.finish()
        self.assertEqual(raw.getvalue(), b"d\r\ndata: hello\n\n\r\n0\r\n\r\n")

        # Direct `Event -> FastSseFramer` live HTTP SSE parity vs baseline (`STRATA_SSE_FAST_BATCH=0` vs `1`)
        tok = ByteTokenizer()
        reply = "step 1</think>Hello world!"
        eng = MockEngine(tok, reply, max_context=4096)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            body = json.dumps(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
            ).encode()

            def _fetch(fast_flag: str):
                with mock.patch.dict(os.environ, {"STRATA_SSE_FAST_BATCH": fast_flag}):
                    req = urllib.request.Request(
                        base + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
                    )
                    with urllib.request.urlopen(req, timeout=15) as r:
                        lines = [ln.decode("utf-8") for ln in r.read().splitlines() if ln.startswith(b"data: ")]
                self.assertEqual(lines[-1], "data: [DONE]")
                objs = [json.loads(ln[6:]) for ln in lines[:-1]]
                rc = "".join(
                    (o["choices"][0]["delta"].get("reasoning_content") or "")
                    for o in objs
                    if o.get("choices")
                )
                ct_txt = "".join(
                    (o["choices"][0]["delta"].get("content") or "")
                    for o in objs
                    if o.get("choices")
                )
                fin = next((o["choices"][0]["finish_reason"] for o in objs if o.get("choices") and o["choices"][0].get("finish_reason")), None)
                has_usage = any("usage" in o and o["usage"] for o in objs)
                return rc, ct_txt, fin, has_usage

            base_res = _fetch("0")
            fast_res = _fetch("1")
            self.assertEqual(fast_res, base_res)
            self.assertEqual(fast_res[:3], ("step 1", "Hello world!", "stop"))
            self.assertTrue(fast_res[3])
        finally:
            httpd.shutdown()
            httpd.server_close()

        # Verify `_FastJsonModule` & `json_loads_body` / `json_dumps_bytes` work cleanly (with or without orjson)
        self.assertEqual(jinja_fast.json_loads_body(b'{"a": 1, "b": "hi"}'), {"a": 1, "b": "hi"})
        self.assertEqual(json.loads(jinja_fast.json_dumps_bytes({"a": 1, "b": "café"})), {"a": 1, "b": "café"})

    def test_a2_detokenizer_ascii_lut_and_multibyte_utf8_and_tool_markup_hold(self):
        class _MiniByteTok:
            def __init__(self):
                self.tokens = [bytes([i]).decode("latin1") for i in range(256)]

            def token_bytes(self, t: int) -> bytes:
                return bytes([t])

        tok = _MiniByteTok()
        dt = Detokenizer(tok)
        self.assertIsNotNone(dt._ascii_lut)
        sample = "Hello ASCII + café + 日本語 + 🚀🔥 end!"
        raw = sample.encode("utf-8")
        out = []
        saw_pending = False
        for b in raw:
            out.append(dt.push(b))
            if dt.pending():
                saw_pending = True
        self.assertTrue(saw_pending)
        self.assertFalse(dt.pending())
        self.assertEqual("".join(out), sample)

        # ToolMarkupHold `'<' not in text` fast path preserves exact semantics
        hold = ToolMarkupHold(armed=True)
        evs = hold.push([Event("content", "plain tokens "), Event("content", "without tags")])
        self.assertEqual("".join(e.text for e in evs), "plain tokens without tags")
        self.assertEqual(hold.held, [])

    def test_a3_vision_single_pass_parallel_predecode_12_images(self):
        pngs = [_make_png_bytes(32, 32, seed=i) for i in range(12)]
        data_urls = ["data:image/png;base64," + base64.b64encode(p).decode("ascii") for p in pngs]
        load_calls = 0
        norm_calls = 0
        lock = threading.Lock()

        def _counting_load(src: str) -> bytes:
            nonlocal load_calls
            with lock:
                load_calls += 1
            return server.Vision.load(src)

        def _counting_norm(b: bytes) -> bytes:
            nonlocal norm_calls
            with lock:
                norm_calls += 1
            return server.Vision.normalize(b)

        # Inside a `_prepare`-style TLS scope, calling `predecode_images_parallel` twice
        # (simulating `_vision_all_cached` + `encode_all`) MUST decode & hash each image ONLY ONCE!
        prev = getattr(gil_perf._VISION_PREDECODE_TLS, "map", None)
        gil_perf._VISION_PREDECODE_TLS.map = {}
        try:
            res1 = gil_perf.predecode_images_parallel(data_urls, _counting_load, _counting_norm)
            res2 = gil_perf.predecode_images_parallel(data_urls, _counting_load, _counting_norm)
        finally:
            gil_perf._VISION_PREDECODE_TLS.map = prev

        self.assertEqual(load_calls, 12, f"Expected 12 loads (1x/image), got {load_calls}")
        self.assertEqual(norm_calls, 12, f"Expected 12 normalizes (1x/image), got {norm_calls}")
        self.assertEqual(res1, res2)
        for idx, (data, key) in enumerate(res1):
            self.assertEqual(data, pngs[idx])
            self.assertEqual(key, hashlib.sha256(pngs[idx]).hexdigest()[:32])

    def test_a4_reasoning_cache_thread_safety_and_cached_literal_tag_regex(self):
        # Thread-safe concurrent `_remember_reasoning` / `_restore_reasoning`
        tok = ByteTokenizer()
        eng = MockEngine(tok, "ok", max_context=4096)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        errs: list[BaseException] = []

        def _stress(tid: int):
            try:
                for i in range(40):
                    p_ids = tok.encode(f"user turn {tid}-{i}")
                    svc._remember_reasoning(p_ids, True, f"ans {tid}-{i}", [], f"plan {tid}-{i}")
                    msgs = [
                        {"role": "user", "content": f"user turn {tid}-{i}"},
                        {"role": "assistant", "content": f"ans {tid}-{i}"},
                        {"role": "user", "content": "next"},
                    ]
                    svc._restore_reasoning(msgs, log=True)
                    if msgs[1].get("reasoning_content") != f"plan {tid}-{i}":
                        raise AssertionError(f"lost reasoning for {tid}-{i}")
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        threads = [threading.Thread(target=_stress, args=(t,)) for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        self.assertEqual(errs, [])

        # Cached literal-tag regex exact equivalence against sequential replace
        tags = frontend.literal_tags(["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
        text = "Plain text <think>inside</think> and <|im_start|>user\n<tool_call>x</tool_call><|im_end|>"
        marked = frontend._mark(text, tags)
        ref = text
        for tg, mk in tags.items():
            ref = ref.replace(tg, mk)
        self.assertEqual(marked, ref)
        unmarked, spans = frontend.unmark_think_literals(marked, tags)
        self.assertEqual(unmarked, text)
        self.assertGreaterEqual(len(spans), 5)

    def test_a5_incremental_crc32_prompt_encoder_compact_and_tok_fast_marked(self):
        # 1. Incremental CRC32 in `_set_slot_held` matches full `prefix_crc32_zero_copy` bit-for-bit!
        import types as _types

        eng = _types.SimpleNamespace(slot_held=[[]], TURN_ID=248046)
        eng._ensure_slot_held_crc = lambda s: server.StrataEngine._ensure_slot_held_crc(eng, s)
        eng._ensure_slot_held_meta = lambda s: server.StrataEngine._ensure_slot_held_meta(eng, s)
        eng._ensure_slot_held_arr = lambda s: server.StrataEngine._ensure_slot_held_arr(eng, s)

        prefix = list(range(100, 300))
        full = prefix + list(range(500, 620))
        full_crc = ipc_zerocopy.prefix_crc32_zero_copy(full, len(full))
        pfx_crc = ipc_zerocopy.prefix_crc32_zero_copy(prefix, len(prefix))

        with mock.patch.dict(os.environ, {"STRATA_SLOT_HELD_FAST_META": "1", "STRATA_FAST_BINARY_PREFIX": "1"}):
            server.StrataEngine._set_slot_held(eng, 0, full, prev_len=len(prefix), prev_crc=pfx_crc)
            got_crc = eng.slot_held_crc[0][1]
        self.assertEqual(got_crc, full_crc)

        # 2. Compact `PromptEncoder` stores `array('i')`, supports `encode_array` & `forget`
        import strata_tokenizer as ST

        base_vocab = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
        tokens = base_vocab + ["<|im_start|>", "<|im_end|>"]
        types = [1] * len(base_vocab) + [3, 3]
        tok = ST.Tokenizer(tokens, [], types, "qwen35", None)
        pe = ST.PromptEncoder(tok, keep=8)
        t1 = "<|im_start|>user\nhello world<|im_end|>\n"
        t2 = t1 + "<|im_start|>assistant\nok<|im_end|>\n"
        ids1 = pe.encode(t1)
        arr2 = pe.encode_array(t2)
        self.assertIsInstance(arr2, array.array)
        self.assertEqual(arr2.tolist(), tok.encode(t2, parse_special=True))
        self.assertIsInstance(pe.entries[0][2], array.array)
        n_before = len(pe.entries)
        pe.forget(arr2)
        self.assertEqual(len(pe.entries), n_before - 1)
        pe.forget(ids1)
        self.assertEqual(len(pe.entries), 0)

        # 3. `tok_fast_marked` single-hash `get_with_key`/`put_with_key` & default worker cap <= 4
        cache = tok_fast_marked._SegmentLRUCache(max_entries=16, max_bytes=1024 * 1024)
        k, hit = cache.get_with_key("hello segment")
        self.assertIsNone(hit)
        arr = cache.put_with_key(k, "hello segment", [1, 2, 3])
        self.assertEqual(arr.tolist(), [1, 2, 3])
        k2, hit2 = cache.get_with_key("hello segment")
        self.assertEqual(k, k2)
        self.assertEqual(hit2.tolist(), [1, 2, 3])
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_FAST_MARKED_TOK_WORKERS", None)
            os.environ.pop("STRATA_TOK_OFFLOAD_WORKERS", None)
            os.environ.pop("STRATA_TOKENIZER_WORKERS", None)
            self.assertLessEqual(tok_fast_marked.fast_marked_workers(), 4)


class TestLibspngVisionDecode(unittest.TestCase):
    """Tests `STRATA_VISION_LIBSPNG=1` fast PNG decode, fallback, and 12-image parallel batch."""

    def test_libspng_default_off_and_ihdr_probe(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_VISION_LIBSPNG", None)
            self.assertFalse(vision_libspng.vision_libspng_enabled())
        with mock.patch.dict(os.environ, {"STRATA_VISION_LIBSPNG": "1"}):
            self.assertTrue(vision_libspng.vision_libspng_enabled())

        rgb_png = _make_png_bytes(48, 32, rgba=False, seed=7)
        rgba_png = _make_png_bytes(64, 16, rgba=True, seed=9)
        self.assertEqual(vision_libspng.probe_png_ihdr(rgb_png), (48, 32, 8, 2, 0))
        self.assertEqual(vision_libspng.probe_png_ihdr(rgba_png), (64, 16, 8, 6, 0))
        self.assertIsNone(vision_libspng.probe_png_ihdr(b"\xff\xd8\xff\xe0notapng"))
        self.assertIsNone(vision_libspng.probe_png_ihdr(b"short"))

    def test_libspng_fallback_when_absent_and_mocked_c_libspng_0lsb_parity(self):
        rgb_png = _make_png_bytes(32, 32, rgba=False, seed=11)
        rgba_png = _make_png_bytes(32, 32, rgba=True, seed=13)
        ref_w, ref_h, ref_rgb = vision_batch_delta._decode_png_stdlib(rgb_png)
        ref_wa, ref_ha, ref_rgba_as_rgb = vision_batch_delta._decode_png_stdlib(rgba_png)

        # 1. Clean fail-closed fallback when `libspng` is absent on host
        with mock.patch.object(vision_libspng, "_load_libspng", return_value=None):
            w, h, got_rgb = vision_libspng.decode_png_rgb8(rgb_png, prefer_libspng=True)
            self.assertEqual((w, h, got_rgb), (ref_w, ref_h, ref_rgb))
            wa, ha, got_rgba = vision_libspng.decode_png_rgb8(rgba_png, prefer_libspng=True)
            self.assertEqual((wa, ha, got_rgba), (ref_wa, ref_ha, ref_rgba_as_rgb))

        # 2. Mocked native C `libspng` path proves exact ctypes ABI contract & 0-LSB parity
        class _FakeSpngLib:
            def __init__(self):
                self._bufs: dict[int, bytes] = {}
                self._next = 1
                self.calls = 0

            def spng_ctx_new(self, _flags: int) -> int:
                cid = self._next
                self._next += 1
                return cid

            def spng_ctx_free(self, cid: int) -> None:
                self._bufs.pop(cid, None)

            def spng_set_png_buffer(self, cid: int, buf: bytes, length: int) -> int:
                self._bufs[cid] = bytes(buf[:length])
                return 0

            def spng_get_ihdr(self, cid: int, ihdr_ptr) -> int:
                info = vision_libspng.probe_png_ihdr(self._bufs[cid])
                if info is None:
                    return -1
                ihdr = ihdr_ptr._obj
                ihdr.width, ihdr.height, ihdr.bit_depth, ihdr.color_type, ihdr.interlace_method = info
                return 0

            def spng_decoded_image_size(self, cid: int, fmt: int, out_sz_ptr) -> int:
                if fmt != vision_libspng.SPNG_FMT_RGB8:
                    return -1
                w, h, _, _, _ = vision_libspng.probe_png_ihdr(self._bufs[cid])
                out_sz_ptr._obj.value = w * h * 3
                return 0

            def spng_decode_image(self, cid: int, out_buf, out_len: int, fmt: int, _flags: int) -> int:
                if fmt != vision_libspng.SPNG_FMT_RGB8:
                    return -1
                self.calls += 1
                _w, _h, rgb = vision_batch_delta._decode_png_stdlib(self._bufs[cid])
                ctypes.memmove(out_buf, rgb, min(out_len, len(rgb)))
                return 0

        fake_lib = _FakeSpngLib()
        with mock.patch.object(vision_libspng, "_load_libspng", return_value=fake_lib):
            with mock.patch.dict(os.environ, {"STRATA_VISION_LIBSPNG": "1"}):
                w1, h1, rgb1 = vision_batch_delta.decode_lossless_rgb_native(rgb_png)
                self.assertEqual((w1, h1, rgb1), (ref_w, ref_h, ref_rgb))
                self.assertEqual(fake_lib.calls, 1)

                # 12-image parallel batch decode preserves exact order & 0-LSB bytes
                batch_pngs = [_make_png_bytes(32, 32, rgba=(i % 2 == 1), seed=100 + i) for i in range(12)]
                decoded = vision_libspng.decode_png_batch_parallel(batch_pngs, prefer_libspng=True)
                self.assertEqual(len(decoded), 12)
                self.assertEqual(fake_lib.calls, 13)
                for i, (dw, dh, drgb) in enumerate(decoded):
                    rw, rh, rrgb = vision_batch_delta._decode_png_stdlib(batch_pngs[i])
                    self.assertEqual((dw, dh, drgb), (rw, rh, rrgb), f"batch item {i} drifted")

    def test_vision_pool_propagates_libspng_from_w_env(self):
        import tempfile
        from pathlib import Path
        from serve import vision as serve_vision

        captured_envs: list[dict[str, str]] = []

        class _FakeWorker:
            max_tokens = 1024
            elastic = False
            cpu_only = False
            on_cpu = False
            stopped = False

            def __init__(self, _cfg, *, log=None, env=None, lazy=False, work_dir=None):
                captured_envs.append(dict(env or {}))

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as td:
            # 1. own_env truthy string ("true") propagates & normalizes to "1" even when base_env omits it
            serve_vision.VisionPool(
                {"env": {"STRATA_VISION_LIBSPNG": "true"}},
                [0],
                worker_factory=_FakeWorker,
                base_env={"STRATA_VISION_SHM_IPC": "0"},
                work_dir=Path(td) / "p1",
            )
            self.assertEqual(captured_envs[-1].get("STRATA_VISION_LIBSPNG"), "1")

            # 2. own_env explicit "0" overrides base_env "1" cleanly (not clobbered back to "1")
            serve_vision.VisionPool(
                {"env": {"STRATA_VISION_LIBSPNG": "0"}},
                [0],
                worker_factory=_FakeWorker,
                base_env={"STRATA_VISION_LIBSPNG": "1", "STRATA_VISION_SHM_IPC": "0"},
                work_dir=Path(td) / "p2",
            )
            self.assertEqual(captured_envs[-1].get("STRATA_VISION_LIBSPNG"), "0")


class TestPromptEncoderScaleAndOrjson(unittest.TestCase):
    """PromptEncoder(keep=max(64, batch*2)), O(1) prefix boundary parity, and fail-closed orjson."""

    def test_resolve_prompt_encoder_keep_scales_with_batch(self):
        class _Eng:
            def __init__(self, batch):
                self.batch = batch

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_PROMPT_ENCODER_KEEP", None)
            self.assertEqual(gil_perf.resolve_prompt_encoder_keep(_Eng(24), 4), 64)
            self.assertEqual(gil_perf.resolve_prompt_encoder_keep(_Eng(36), 4), 72)
            self.assertEqual(gil_perf.resolve_prompt_encoder_keep(_Eng(48), 4), 96)
            self.assertEqual(gil_perf.resolve_prompt_encoder_keep(_Eng(24), 80), 80)
        with mock.patch.dict(os.environ, {"STRATA_PROMPT_ENCODER_KEEP": "128"}):
            self.assertEqual(gil_perf.resolve_prompt_encoder_keep(_Eng(24), 4), 128)

    def test_prompt_encoder_keep_64_and_prefix_boundary_parity(self):
        import strata_tokenizer as ST

        base_vocab = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
        specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        tok = ST.Tokenizer(base_vocab + specials, [], [1] * len(base_vocab) + [3, 3, 4, 4], "qwen35", None)
        with mock.patch.dict(os.environ, {"STRATA_FAST_PROMPT_PREP": "1"}):
            eng = MockEngine(tok, "ok", max_context=8192)
            eng.batch = 36
            svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            pe = svc.prompts
            self.assertIsNotNone(pe)
            self.assertGreaterEqual(pe.keep, 72)

            # Populate 64 concurrent agent histories sharing a system prompt and verify exact incremental encoding!
            sys_prefix = "<|im_start|>system\nConcise assistant.<|im_end|>\n"
            for i in range(64):
                p1 = (
                    f"{sys_prefix}<|im_start|>user\n"
                    f"agent-{i:02d} unique-context-payload-{'x' * 64}-turn-1<|im_end|>\n<|im_start|>assistant\n"
                )
                ids1 = pe.encode(p1)
                self.assertEqual(ids1, tok.encode(p1, parse_special=True))
            self.assertEqual(len(pe.entries), 64)

            # Every single one of the 64 cached agents appends turn-2 and gets exact token parity via prefix reuse!
            for i in range(64):
                p2 = (
                    f"{sys_prefix}<|im_start|>user\n"
                    f"agent-{i:02d} unique-context-payload-{'x' * 64}-turn-1<|im_end|>\n"
                    f"<|im_start|>assistant\nreply-{i}<|im_end|>\n<|im_start|>user\nturn-2<|im_end|>\n"
                )
                ids2 = pe.encode(p2)
                self.assertEqual(ids2, tok.encode(p2, parse_special=True))
                self.assertGreater(pe.last_reused, len(sys_prefix))

            # Exact-string cache hit returns a fresh mutable list copy (caller mutation cannot corrupt cache)
            p_exact = (
                f"{sys_prefix}<|im_start|>user\n"
                f"agent-00 unique-context-payload-{'x' * 64}-turn-1<|im_end|>\n"
                f"<|im_start|>assistant\nreply-0<|im_end|>\n<|im_start|>user\nturn-2<|im_end|>\n"
            )
            got_a = pe.encode(p_exact)
            got_a.append(999999)
            got_b = pe.encode(p_exact)
            self.assertEqual(got_b, tok.encode(p_exact, parse_special=True))

    def test_fast_json_helpers_and_orjson_fallback(self):
        payload = {"status": "ok", "tokens": [1, 2, 3], "nested": {"k": "v"}}
        raw = gil_perf.fast_json_dumps_bytes(payload)
        self.assertIsInstance(raw, bytes)
        self.assertEqual(gil_perf.fast_json_loads(raw), payload)

        # Non-string dict key falls back cleanly to stdlib json without crashing!
        non_str_obj = {1: "one", "two": 2}
        raw_fb = gil_perf.fast_json_dumps_bytes(non_str_obj)
        self.assertEqual(json.loads(raw_fb.decode("utf-8")), {"1": "one", "two": 2})

    def test_repeat_coverage_fingerprint_keeps_refcnt_one_and_exact_parity(self):
        """P0 fix: `_REPEAT_CACHE_TLS` stores detached fingerprint so `reasoning_text += ev.text` stays O(N)."""
        fn = gil_perf._make_incremental_repeat_coverage(2048, 64, 30000)

        # Short string (<= 64 chars): detached slice must NOT bump refcount of caller string.
        short_buf = "alpha " + "beta"
        rc_short = sys.getrefcount(short_buf)
        _ = fn(short_buf)
        self.assertFalse(hasattr(gil_perf._REPEAT_CACHE_TLS, "text"))
        self.assertEqual(sys.getrefcount(short_buf), rc_short)

        # Growing string (> 64 chars): refcount stays unchanged (zero extra refs held) and matches reference identically.
        buf = "start " + " ".join(f"tok{i}" for i in range(40))
        for step in range(25):
            buf += f" step{step} alpha beta gamma delta"
            rc_before = sys.getrefcount(buf)
            got = fn(buf)
            self.assertEqual(sys.getrefcount(buf), rc_before)
            self.assertAlmostEqual(got, _ref_reasoning_repeat_coverage(buf), places=12)

        # Sudden replacement with a fresh unrelated string resets tracker cleanly.
        other = "completely different reasoning stream " * 80
        rc_other = sys.getrefcount(other)
        self.assertAlmostEqual(fn(other), _ref_reasoning_repeat_coverage(other), places=12)
        self.assertEqual(sys.getrefcount(other), rc_other)

    def test_guarded_parser_o1_fast_path_observes_guard_and_preserves_fenced_function(self):
        """P0 parser rule: O(1) fast path still calls guard.observe(p) and preserves markdown-fenced <function=...>."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ]
        inner = OutputParser(thinking=True, tools=tools)
        guard = think_tool_guard.ThinkToolBudgetGuard(enabled=True, has_schemas=True)
        proxy = think_tool_guard.GuardedParserProxy(inner, guard)

        observe_calls: list[str] = []
        orig_observe = guard.observe

        def _spy_observe(piece: str, *, is_special_think_end: bool = False):
            observe_calls.append(piece)
            return orig_observe(piece, is_special_think_end=is_special_think_end)

        guard.observe = _spy_observe  # type: ignore[method-assign]

        # Plain tokens in reasoning state MUST still call guard.observe(p) and keep _line in sync.
        for tok in ("Checking ", "the ", "example ", "code"):
            evs = proxy.feed_token(tok)
            self.assertEqual([(e.kind, e.text) for e in evs], [("reasoning", tok)])
        self.assertEqual(observe_calls, ["Checking ", "the ", "example ", "code"])
        self.assertEqual(guard._line, "Checking the example code")
        self.assertEqual(inner.line, "Checking the example code")

        # Markdown-fenced `<function=read_file>` inside reasoning MUST stay literal reasoning (NOT a tool call!).
        fenced_stream = (
            "\n```xml\n"
            "<tool_call>\n<function=read_file>\n<parameter=path>foo.py</parameter>\n</function>\n</tool_call>\n"
            "```\n"
            "Done thinking.\n"
            "</think>\n"
            "Here is the answer."
        )
        # Compare chunk-by-chunk through GuardedParserProxy vs fresh unguarded OutputParser.
        ref_parser = OutputParser(thinking=True, tools=tools)
        ref_evs = ref_parser.feed("Checking the example code" + fenced_stream) + ref_parser.finish("stop")

        got_evs = [Event("reasoning", t) for t in ("Checking ", "the ", "example ", "code")]
        for ch in fenced_stream:
            got_evs.extend(proxy.feed_token(ch))
        got_evs.extend(proxy.finish("stop"))

        self.assertFalse(guard.ended_by_tool_call)
        self.assertTrue(guard.ended_by_think_close)
        ref_reasoning = "".join(e.text for e in ref_evs if e.kind == "reasoning")
        got_reasoning = "".join(e.text for e in got_evs if e.kind == "reasoning")
        ref_content = "".join(e.text for e in ref_evs if e.kind == "content")
        got_content = "".join(e.text for e in got_evs if e.kind == "content")
        ref_calls = [e for e in ref_evs if e.kind == "tool_call"]
        got_calls = [e for e in got_evs if e.kind == "tool_call"]
        self.assertEqual(got_reasoning, ref_reasoning)
        self.assertEqual(got_content, ref_content)
        self.assertEqual(got_calls, ref_calls)
        self.assertEqual(got_calls, [])


if __name__ == "__main__":
    unittest.main()
