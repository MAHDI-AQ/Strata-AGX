# -*- coding: utf-8 -*-
"""Comprehensive offline verification for fleet admission, ASGI zero-parse,
CHBL vision fast-tier, HTTP/1.1 keep-alive, BGENIB/BGBDI binary vision IPC, and live MQS/MQB SHM.

100% local CPU / loopback tests (zero GPU, zero SSH, zero server.py hunks).
"""
from __future__ import annotations

import array
import asyncio
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
import queue
import socket
import struct
import sys
import threading
import time
import unittest
from typing import Any

try:
    import pytest
except ImportError:  # the minimal serving runtime check runs unittest with the runtime requirements only
    raise unittest.SkipTest("needs pytest (fixtures and raises)")

_SERVE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SERVE_ROOT not in sys.path:
    sys.path.insert(0, _SERVE_ROOT)

import serve.agx as agx_pkg
from serve.agx import badmit as badmit_mod
from serve.agx import chbl_router as chbl_mod
from serve.agx import gpustack_chbl_asgi as asgi_mod
from serve.agx import ipc_zerocopy as ipc_mod
from serve.agx import shm_grammar_mask as shm_gm
from serve.agx import sse_fast as sse_mod
from serve.agx import think_tool_guard as ttg_mod
import serve.server as server_mod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_engine(
    *,
    batch: int = 24,
    info: dict[str, Any] | None = None,
    slot_read: bool = False,
):
    """Create a lightweight StrataEngine instance wired with AGX methods without spawning a subprocess."""
    eng = object.__new__(server_mod.StrataEngine)
    eng.batch = batch
    eng.gen = 1
    eng.info = dict(info or {})
    if slot_read:
        eng.info.setdefault("slot_read", 1)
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
    eng.arrivals = __import__("collections").deque(maxlen=64)
    eng.ctl_epoch = 0
    eng.ctl = threading.Lock()
    eng.wlock = threading.Lock()
    eng.lines = queue.Queue()
    eng._admit_tickets = []
    eng._pre_admit = 0
    eng._ctl_owner = None
    eng._ctl_fifo_q = __import__("collections").deque()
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
            self.text_lines: list[str] = []

        def write(self, s: str):
            self.text_lines.append(s)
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
    eng._stdin_buf = stdin_buf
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


# ---------------------------------------------------------------------------
# 1. All 16 New Env Flags: Defaults & `refresh_all_env_settings(cfg)`
# ---------------------------------------------------------------------------

def test_all_16_flags_defaults_and_cfg_env_refresh(monkeypatch, capsys):
    agx_pkg._EMITTED_FLAG_BANNERS.clear()
    all_16 = {
        "STRATA_BADMIT_SUBCOHORT_STREAM": "1",
        "STRATA_BADMIT_SUBCOHORT_SIZE": "12",
        "STRATA_ADMIT_COHORT_AUTO_WIDTH": "1",
        "STRATA_SLOT_READ_COLD_NODRAIN": "1",
        "STRATA_BADMIT_MTP_RING_ASYNC": "1",
        "STRATA_CONTIG_SNAPSHOT_MTP": "1",
        "STRATA_BGENI_BINARY_IPC": "1",
        "STRATA_BADMIT_VISION_PACK": "1",
        "STRATA_BADMIT_VISION_PACK_MAX": "6",
        "STRATA_ASGI_ZERO_PARSE_ROUTE": "1",
        "STRATA_ASGI_ZERO_PARSE_MIN_BYTES": "32768",
        "STRATA_ASGI_MAX_BODY_MIB": "96",
        "STRATA_CHBL_VISION_FAST_TIER": "1",
        "STRATA_HTTP_KEEPALIVE_11": "1",
        "STRATA_HTTP_KEEPALIVE_TIMEOUT_S": "30",
        "STRATA_HTTP_KEEPALIVE_MAX_REQS": "128",
    }
    for k in all_16:
        monkeypatch.delenv(k, raising=False)

    # Verify strict default=0 / documented numeric defaults.
    agx_pkg.refresh_all_env_settings({})
    assert badmit_mod._badmit_subcohort_stream_on() is False
    assert badmit_mod._SERVER_NS["BADMIT_SUBCOHORT_SIZE"] == 8
    assert badmit_mod._admit_cohort_auto_width_on() is False
    assert badmit_mod._bgeni_binary_ipc_on() is False
    assert badmit_mod._badmit_vision_pack_on() is False
    assert badmit_mod._badmit_vision_pack_max() == 4
    assert asgi_mod.asgi_zero_parse_route_enabled() is False
    assert asgi_mod.asgi_zero_parse_min_bytes() == 65536
    assert asgi_mod.asgi_max_body_bytes() == 16 * 1024 * 1024
    assert sse_mod.http_keepalive_11_enabled() is False
    assert sse_mod.http_keepalive_timeout_s() == 15.0
    assert sse_mod.http_keepalive_max_reqs() == 256

    # Shell override must not be clobbered by cfg['env'].
    monkeypatch.setenv("STRATA_BADMIT_SUBCOHORT_SIZE", "10")
    applied = agx_pkg.refresh_all_env_settings({"env": all_16})
    for k in all_16:
        if k == "STRATA_BADMIT_SUBCOHORT_SIZE":
            assert os.environ[k] == "10"
            assert k not in applied
        else:
            assert os.environ[k] == all_16[k]

    assert badmit_mod._badmit_subcohort_stream_on() is True
    assert badmit_mod._SERVER_NS["BADMIT_SUBCOHORT_SIZE"] == 10
    assert badmit_mod._admit_cohort_auto_width_on() is True
    assert badmit_mod._bgeni_binary_ipc_on() is True
    assert badmit_mod._badmit_vision_pack_on() is True
    assert badmit_mod._badmit_vision_pack_max() == 6
    assert asgi_mod.asgi_zero_parse_route_enabled() is True
    assert asgi_mod.asgi_zero_parse_min_bytes() == 32768
    assert asgi_mod.asgi_max_body_bytes() == 96 * 1024 * 1024
    assert sse_mod.http_keepalive_11_enabled() is True
    assert sse_mod.http_keepalive_timeout_s() == 30.0
    assert sse_mod.http_keepalive_max_reqs() == 128

    # Verify 1-shot `[strata-agx] <flag>=1 active` banners emit exactly once per flag (no repeat on 2nd refresh).
    err1 = capsys.readouterr().err
    for flag in (
        "STRATA_ADMIT_COHORT_AUTO_WIDTH",
        "STRATA_ASGI_ZERO_PARSE_ROUTE",
        "STRATA_CHBL_VISION_FAST_TIER",
        "STRATA_HTTP_KEEPALIVE_11",
    ):
        assert f"[strata-agx] {flag}=1 active" in err1
    agx_pkg.refresh_all_env_settings({"env": all_16})
    err2 = capsys.readouterr().err
    for flag in (
        "STRATA_ADMIT_COHORT_AUTO_WIDTH",
        "STRATA_ASGI_ZERO_PARSE_ROUTE",
        "STRATA_CHBL_VISION_FAST_TIER",
        "STRATA_HTTP_KEEPALIVE_11",
    ):
        assert f"[strata-agx] {flag}=1 active" not in err2

    # Clean up env vars propagated via refresh_all_env_settings.
    for k in all_16:
        monkeypatch.delenv(k, raising=False)
    agx_pkg.refresh_all_env_settings({})


# ---------------------------------------------------------------------------
# 2. STRATA_ADMIT_COHORT_AUTO_WIDTH=1 + C1 zero_wait_bypass preservation
# ---------------------------------------------------------------------------

def test_admit_cohort_auto_width_lifts_512_burst_and_preserves_c1_zero_wait(monkeypatch):
    monkeypatch.setenv("STRATA_BATCH_ADMIT", "1")
    monkeypatch.setenv("STRATA_BATCH_ADMIT_WINDOW_MS", "2")
    monkeypatch.setenv("STRATA_BATCH_ADMIT_MAX", "8")
    monkeypatch.setenv("STRATA_BATCH_ADMIT_MAX_DELTA", "2048")
    monkeypatch.setenv("STRATA_ADMIT_SHORT_FIRST", "2048")
    monkeypatch.setenv("STRATA_QWEN4_BADMIT_CONC_PREFILL", "1")
    monkeypatch.setenv("STRATA_QWEN4_BADMIT_COLD_CAP", "2")
    monkeypatch.setenv("STRATA_BADMIT_ZERO_WAIT_BYPASS", "1")

    def _run_burst(auto_width: bool) -> int:
        monkeypatch.setenv("STRATA_ADMIT_COHORT_AUTO_WIDTH", "1" if auto_width else "0")
        agx_pkg.refresh_all_env_settings({})
        eng = _make_fake_engine(batch=24)
        sent_counts: list[int] = []

        def _capture_send(records):
            sent_counts.append(len(records))
            for slot, _head, _ids in records:
                eng.lines.put(f"DONE prompt=512\n")
                eng.lines.put(f"BADM {slot} 1\n")

        eng._send_batch_admit = _capture_send
        prompt_512 = [100 + (i % 50) for i in range(512)]
        tickets = []
        now = time.monotonic()
        for idx in range(24):
            c = threading.Event()
            entry = [512, now + idx * 1e-6, True, prompt_512, c, None]
            t = badmit_mod.AdmitTicket(entry, c, prompt_512, 512, "", f"s{idx}", 16, 1)
            eng._admit_tickets.append(t)
            tickets.append(t)
        gen = eng._admit_cohort(tickets[0], 1, eng.lines, {"handed": False})
        for _ in gen:
            pass
        return sent_counts[0] if sent_counts else 0

    width_off = _run_burst(False)
    width_on = _run_burst(True)
    # Default off: capped at 4 (2048 / 512) under ADMIT_SHORT_FIRST=2048 + <1024 blind spot.
    assert width_off <= 8
    # Auto-width ON: lifts batch_max/cold_cap + fixes <1024 blind spot -> packs all 24x512 in 1 cohort!
    assert width_on == 24

    # C1 zero_wait_bypass preservation: solo request must NOT sleep for BATCH_ADMIT_WINDOW_MS.
    monkeypatch.setenv("STRATA_ADMIT_COHORT_AUTO_WIDTH", "1")
    monkeypatch.setenv("STRATA_BATCH_ADMIT_WINDOW_MS", "250")
    agx_pkg.refresh_all_env_settings({})
    eng = _make_fake_engine(batch=24)
    c_solo = threading.Event()
    t0 = time.monotonic()
    gen = eng._take_control(c_solo, 512, new=True, prompt=[1] * 512, max_new=16)
    try:
        while True:
            next(gen)
    except StopIteration as st:
        assert st.value is True
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert elapsed_ms < 80.0
    eng.ctl.release()


# ---------------------------------------------------------------------------
# 3. STRATA_BADMIT_SUBCOHORT_STREAM=1 interleaved TOK/BT/BDONE/LOGP & early wake
# ---------------------------------------------------------------------------

def test_badmit_subcohort_stream_interleaved_lines_and_early_wake(monkeypatch):
    monkeypatch.setenv("STRATA_BADMIT_SUBCOHORT_STREAM", "1")
    monkeypatch.setenv("STRATA_BADMIT_SUBCOHORT_SIZE", "2")
    agx_pkg.refresh_all_env_settings({})

    eng = _make_fake_engine(batch=8)
    chosen = []
    for s in range(4):
        c = threading.Event()
        c._strata_lp_lines = []
        t = badmit_mod.AdmitTicket([64, 0.0, True, [1] * 64, c, None], c, [1] * 64, 64, "", f"u{s}", 8, 1)
        t.slot = s
        eng.slot_busy[s] = True
        chosen.append(t)

    # Sub-cohort 1 emits DONE+BADM for slots 0..1, then interleaved BT/TOK/LOGP/BDONE while sub-cohort 2 prefills!
    sub1_woke_before_sub2 = threading.Event()
    sub2_release = threading.Event()

    def _feed_engine():
        # Sub-cohort 1
        eng.lines.put("DONE sub=1 slot=0\n")
        eng.lines.put("BADM 0 1\n")
        eng.lines.put("DONE sub=1 slot=1\n")
        eng.lines.put("BADM 1 1\n")
        # Wait until follower slot 1 wakes up BEFORE sub-cohort 2 even arrives!
        assert chosen[1].ready_ev.wait(timeout=2.0)
        sub1_woke_before_sub2.set()
        # Interleaved tokens/BDONE/LOGP from sub-cohort 1 RIGHT BETWEEN sub-cohort 2's DONE and BADM!
        eng.lines.put("DONE sub=2 slot=2\n")
        eng.lines.put("BT 0 42\n")
        eng.lines.put("TOK 1 99\n")
        eng.lines.put("LOGP 0 -0.125\n")
        eng.lines.put("BDONE 1 1 stop\n")
        # Sub-cohort 2 BADM must still receive its intact `pending_done` ("DONE sub=2 slot=2")!
        eng.lines.put("BADM 2 1\n")
        eng.lines.put("DONE sub=2 slot=3\n")
        eng.lines.put("BADM 3 1\n")
        sub2_release.set()

    feeder = threading.Thread(target=_feed_engine, daemon=True)
    feeder.start()

    for _ in eng._drain_admit_outcomes(chosen, 1, eng.lines, {"handed": False}):
        pass
    feeder.join(timeout=2.0)

    assert sub1_woke_before_sub2.is_set()
    assert sub2_release.is_set()
    assert all(t.outcome == "cohort" for t in chosen)
    # Sub-cohort 2 slot 2 preserved its DONE despite 4 interleaved BT/TOK/LOGP/BDONE lines!
    assert chosen[2].admit_done == {"raw": "DONE sub=2 slot=2"}
    assert chosen[3].admit_done == {"raw": "DONE sub=2 slot=3"}
    # Interleaved BT/TOK/BDONE/LOGP reached their slots cleanly.
    assert eng.slot_q[0].get_nowait() == "BT 0 42\n"
    assert eng.slot_q[1].get_nowait() == "BT 1 99\n"
    assert eng.slot_q[1].get_nowait() == "BDONE 1 1 stop\n"
    assert chosen[0].cancel._strata_lp_lines == [(0, "LOGP 0 -0.125\n")]


# ---------------------------------------------------------------------------
# 4. STRATA_BGENI_BINARY_IPC=1 (BGENIB) & fail-closed to ASCII BGENI
# ---------------------------------------------------------------------------

def test_bgeni_binary_ipc_and_fail_closed(monkeypatch):
    def _run_vision_req(flag_on: bool, info_advertised: bool) -> bytes:
        monkeypatch.setenv("STRATA_BGENI_BINARY_IPC", "1" if flag_on else "0")
        monkeypatch.setenv("STRATA_BATCH_ADMIT", "0")
        monkeypatch.setenv("STRATA_PARALLEL_SOLO", "0")
        agx_pkg.refresh_all_env_settings({})
        eng = _make_fake_engine(batch=4, info={"bgeni_bin": 1} if info_advertised else {})
        # Feed immediate BADM 0 0 -> finishes cleanly after admission line is sent.
        eng.lines.put("DONE finish=stop\n")
        eng.lines.put("BADM 0 0\n")
        c = threading.Event()
        prompt = [10, 20, 30, 40]
        out = list(eng.generate_batched(prompt, 8, {"temperature": 0}, c, embeddings="shm://vis_0"))
        assert out == []
        return eng._stdin_buf.getvalue()

    # Enabled + INFO advertises bgeni_bin=1 -> binary BGENIB + int32 LE payload!
    raw_bin = _run_vision_req(True, True)
    hdr_end = raw_bin.index(b"\n")
    hdr_str = raw_bin[:hdr_end].decode("utf-8")
    payload = raw_bin[hdr_end + 1 :]
    assert hdr_str.startswith("BGENIB 0 8")
    assert "shm://vis_0 bin=4" in hdr_str
    assert list(struct.unpack("<4i", payload)) == [10, 20, 30, 40]

    # Enabled BUT INFO lacks bgeni_bin=1 -> fails closed to legacy ASCII BGENI!
    raw_fallback = _run_vision_req(True, False).decode("utf-8")
    assert raw_fallback.startswith("BGENI 0 8")
    assert "shm://vis_0 10,20,30,40\n" in raw_fallback

    # Default off -> legacy ASCII BGENI!
    raw_off = _run_vision_req(False, True).decode("utf-8")
    assert raw_off.startswith("BGENI 0 8")
    assert "shm://vis_0 10,20,30,40\n" in raw_off


# ---------------------------------------------------------------------------
# 5. STRATA_BADMIT_VISION_PACK=1 (BGBDI dedicated vision-only BADMIT cohort)
# ---------------------------------------------------------------------------

def test_badmit_vision_pack_dedicated_bgbdi_cohort_and_modality_isolation(monkeypatch):
    monkeypatch.setenv("STRATA_BATCH_ADMIT", "1")
    monkeypatch.setenv("STRATA_BATCH_ADMIT_WINDOW_MS", "2")
    monkeypatch.setenv("STRATA_BADMIT_VISION_PACK", "1")
    monkeypatch.setenv("STRATA_BADMIT_VISION_PACK_MAX", "4")
    agx_pkg.refresh_all_env_settings({})

    eng = _make_fake_engine(batch=12, info={"badmit_vision_pack": 1})
    captured_records: list[list[tuple[int, str, Any]]] = []
    orig_send = eng._send_batch_admit

    def _spy_send(records):
        captured_records.append(list(records))
        orig_send(records)
        for slot, _head, _ids in records:
            eng.lines.put("DONE ok=1\n")
            eng.lines.put(f"BADM {slot} 1\n")

    eng._send_batch_admit = _spy_send

    # Queue 5 vision tickets + 2 text tickets together!
    now = time.monotonic()
    vis_prompt = [700 + (i % 10) for i in range(3600)]
    txt_prompt = [50 + (i % 10) for i in range(128)]
    vis_tickets = []
    for i in range(5):
        c = threading.Event()
        entry = [3600, now + i * 1e-6, True, vis_prompt, c, None]
        t = badmit_mod.AdmitTicket(entry, c, vis_prompt, 3600, "", f"v{i}", 32, 1, embeddings=f"shm://v_{i}")
        eng._admit_tickets.append(t)
        vis_tickets.append(t)
    txt_tickets = []
    for i in range(2):
        c = threading.Event()
        entry = [128, now + (10 + i) * 1e-6, True, txt_prompt, c, None]
        t = badmit_mod.AdmitTicket(entry, c, txt_prompt, 128, "", f"t{i}", 32, 1, embeddings=None)
        eng._admit_tickets.append(t)
        txt_tickets.append(t)

    # Lead with vision ticket 0 -> MUST pack exactly 4 vision tickets (BGBDI) and leave text tickets untouched!
    for _ in eng._admit_cohort(vis_tickets[0], 1, eng.lines, {"handed": False}):
        pass

    assert len(captured_records) == 1
    recs = captured_records[0]
    assert len(recs) == 4  # capped by STRATA_BADMIT_VISION_PACK_MAX=4
    for idx, (slot, head, ids) in enumerate(recs):
        assert head.startswith(f"BGBDI {slot} 32")
        assert f"emb=shm://v_{idx} pfx=0 pfx_hash=00000000" in head
        assert len(ids) == 3600

    # Verify exact binary wire bytes written to stdin!
    raw = eng._stdin_buf.getvalue()
    assert raw.startswith(b"BADMIT 4 0 1 2 3\n")
    assert b"BGBDI 0 32 emb=shm://v_0 pfx=0 pfx_hash=00000000 bin=3600\n" in raw

    # Text tickets AND deferred 5th vision ticket MUST still be waiting (NOT expelled to serial)!
    assert txt_tickets[0].outcome is None
    assert txt_tickets[1].outcome is None
    assert txt_tickets[0] in eng._admit_tickets
    assert vis_tickets[4] in eng._admit_tickets
    assert vis_tickets[4].outcome is None


# ---------------------------------------------------------------------------
# 6. STRATA_ASGI_ZERO_PARSE_ROUTE=1 + ALL 11 Adversarial JSON Edge Cases + MAX_BODY_MIB
# ---------------------------------------------------------------------------

def test_asgi_zero_parse_11_adversarial_edge_cases_and_prefix_parity(monkeypatch):
    # 1. Escaped quotes & backslashes in model
    b1 = rb'{"model":"qwen\"4\\test","stream":true,"messages":[{"role":"user","content":"hi"}]}'
    r1 = asgi_mod.extract_routing_fields_zero_parse(b1)
    assert r1 is not None and r1["model"] == 'qwen"4\\test' and r1["stream"] is True and r1["has_vision"] is False

    # 2. Trailing escaped backslash (`"slash\\"`)
    b2 = rb'{"model":"slash\\","prompt_cache_key":"k\\1","messages":[{"role":"user","content":"ok"}]}'
    r2 = asgi_mod.extract_routing_fields_zero_parse(b2)
    assert r2 is not None and r2["model"] == "slash\\" and r2["routing_body"]["prompt_cache_key"] == "k\\1"

    # 3. Nested spoof (`messages[].content.model` / `stream` must NOT override top-level)
    b3 = rb'{"messages":[{"role":"user","content":{"model":"SPOOF","stream":false}}],"model":"REAL","stream":true}'
    r3 = asgi_mod.extract_routing_fields_zero_parse(b3)
    assert r3 is not None and r3["model"] == "REAL" and r3["stream"] is True

    # 4. Fake literal `"image_url": {}` inside user text -> has_vision MUST be False!
    b4 = rb'{"model":"qwen4","messages":[{"role":"user","content":"do not parse \"image_url\": {} as vision"}]}'
    r4 = asgi_mod.extract_routing_fields_zero_parse(b4)
    assert r4 is not None and r4["has_vision"] is False and r4["image_count"] == 0

    # 5. Real nested `"image_url": {...}` with huge base64 -> has_vision=True, base64 skipped in est_tok!
    b64_blob = b"A" * 200_000
    b5 = (
        b'{"model":"qwen4","messages":[{"role":"system","content":"sys rules"},'
        b'{"role":"user","content":[{"type":"text","text":"describe this"},'
        b'{"type":"image_url","image_url":{"url":"data:image/png;base64,' + b64_blob + b'"}}]}]}'
    )
    b5_copy = bytes(b5)
    r5 = asgi_mod.extract_routing_fields_zero_parse(b5)
    assert r5 is not None
    assert r5["has_vision"] is True
    assert r5["image_count"] == 1
    assert r5["estimated_tokens"] < 2000  # 200 KB base64 NOT counted as 55K text tokens!
    assert b5 == b5_copy  # untouched raw_body
    # Prefix SHA-256 parity vs full json.loads!
    full_parsed = json.loads(b5.decode("utf-8"))
    assert chbl_mod.canonical_prefix_sha256(r5["routing_body"]) == chbl_mod.canonical_prefix_sha256(full_parsed)

    # 6. UTF-8 BOM `\xef\xbb\xbf`
    b6 = b'\xef\xbb\xbf{"model":"bom-model","stream":false,"messages":[]}'
    r6 = asgi_mod.extract_routing_fields_zero_parse(b6)
    assert r6 is not None and r6["model"] == "bom-model" and r6["stream"] is False

    # 7. Fake `]` + `"model":"SPOOF"` inside 20 KB string before real tail `"model"`
    pad = b"x" * 20_000
    b7 = (
        b'{"messages":[{"role":"user","content":"' + pad + b'] , \\"model\\": \\"SPOOF\\" ' + pad
        + b'"}],"model":"TAIL-REAL"}'
    )
    r7 = asgi_mod.extract_routing_fields_zero_parse(b7)
    assert r7 is not None and r7["model"] == "TAIL-REAL"

    # 8. Unclosed object -> fail-closed None
    assert asgi_mod.extract_routing_fields_zero_parse(rb'{"model":"x"') is None

    # 9. Unclosed string -> fail-closed None
    assert asgi_mod.extract_routing_fields_zero_parse(rb'{"model":"x}') is None

    # 10. Non-object top-level (`[1,2,3]`) -> fail-closed None
    assert asgi_mod.extract_routing_fields_zero_parse(rb'[1,2,3]') is None

    # 11. Trailing junk -> fail-closed None
    assert asgi_mod.extract_routing_fields_zero_parse(rb'{"model":"x"} trailing') is None

    # 12. Structural hop DoS cap -> fail-closed None
    deep = b'{"a":' + b"[" * 50 + b"]" * 50 + b"}"
    assert asgi_mod.extract_routing_fields_zero_parse(deep, max_struct_hops=20) is None

    # 13. MAX_BODY_MIB default behavior (16 MiB legacy vs 64 MiB zero-parse vs explicit MIB)
    monkeypatch.delenv("STRATA_ASGI_MAX_BODY_MIB", raising=False)
    monkeypatch.setenv("STRATA_ASGI_ZERO_PARSE_ROUTE", "0")
    assert asgi_mod.asgi_max_body_bytes() == 16 * 1024 * 1024
    monkeypatch.setenv("STRATA_ASGI_ZERO_PARSE_ROUTE", "1")
    assert asgi_mod.asgi_max_body_bytes() == 64 * 1024 * 1024
    monkeypatch.setenv("STRATA_ASGI_MAX_BODY_MIB", "48")
    assert asgi_mod.asgi_max_body_bytes() == 48 * 1024 * 1024


def test_asgi_zero_parse_no_system_sticky_entropy_and_anthropic_reverse_key():
    # (a) Stateless no-system >64 KiB requests with small messages[0] MUST match json.loads() sticky key!
    big_turn2 = "Z" * 80_000
    msg_a = json.dumps({
        "model": "qwen4",
        "messages": [
            {"role": "user", "content": "Explain CUDA warp divergence in detail"},
            {"role": "assistant", "content": big_turn2},
        ],
    }).encode("utf-8")
    msg_b = json.dumps({
        "model": "qwen4",
        "messages": [
            {"role": "user", "content": "Explain PCIe BAR1 atomics in detail"},
            {"role": "assistant", "content": big_turn2},
        ],
    }).encode("utf-8")
    ra = asgi_mod.extract_routing_fields_zero_parse(msg_a)
    rb = asgi_mod.extract_routing_fields_zero_parse(msg_b)
    assert ra is not None and rb is not None
    sk_a_zp = chbl_mod.extract_sticky_routing_key({}, ra["routing_body"]).sticky_key
    sk_a_full = chbl_mod.extract_sticky_routing_key({}, json.loads(msg_a.decode("utf-8"))).sticky_key
    sk_b_zp = chbl_mod.extract_sticky_routing_key({}, rb["routing_body"]).sticky_key
    sk_b_full = chbl_mod.extract_sticky_routing_key({}, json.loads(msg_b.decode("utf-8"))).sticky_key
    assert sk_a_zp == sk_a_full
    assert sk_b_zp == sk_b_full
    assert sk_a_zp != sk_b_zp

    # (b) Oversized (>256 KiB) stateless messages[0] & prompt/input MUST produce distinct deterministic sticky keys!
    huge_img1 = "A" * 300_000
    huge_img2 = "B" * 300_000
    vis_a = json.dumps({
        "model": "qwen4",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + huge_img1}}]}],
    }).encode("utf-8")
    vis_b = json.dumps({
        "model": "qwen4",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + huge_img2}}]}],
    }).encode("utf-8")
    rva = asgi_mod.extract_routing_fields_zero_parse(vis_a)
    rvb = asgi_mod.extract_routing_fields_zero_parse(vis_b)
    assert rva is not None and rvb is not None
    sk_va = chbl_mod.extract_sticky_routing_key({}, rva["routing_body"]).sticky_key
    sk_vb = chbl_mod.extract_sticky_routing_key({}, rvb["routing_body"]).sticky_key
    assert sk_va != sk_vb
    assert sk_va == chbl_mod.extract_sticky_routing_key({}, asgi_mod.extract_routing_fields_zero_parse(vis_a)["routing_body"]).sticky_key

    # Stateless /v1/completions `prompt` and /v1/responses `input` (>256 KiB and <=256 KiB) preserve entropy!
    p1 = json.dumps({"model": "qwen4", "prompt": "alpha " + ("x" * 300_000)}).encode("utf-8")
    p2 = json.dumps({"model": "qwen4", "prompt": "beta " + ("y" * 300_000)}).encode("utf-8")
    rp1 = asgi_mod.extract_routing_fields_zero_parse(p1)
    rp2 = asgi_mod.extract_routing_fields_zero_parse(p2)
    assert rp1 is not None and rp2 is not None
    assert chbl_mod.extract_sticky_routing_key({}, rp1["routing_body"]).sticky_key != chbl_mod.extract_sticky_routing_key({}, rp2["routing_body"]).sticky_key

    inp1 = json.dumps({"model": "qwen4", "input": "short unique responses input 1"}).encode("utf-8")
    rinp1 = asgi_mod.extract_routing_fields_zero_parse(inp1)
    assert rinp1 is not None
    assert chbl_mod.extract_sticky_routing_key({}, rinp1["routing_body"]).sticky_key == chbl_mod.extract_sticky_routing_key({}, json.loads(inp1.decode("utf-8"))).sticky_key

    # (c) Reverse-key Anthropic image blocks MUST count exactly 1 per image (not 2x double-counted)!
    rev_single = (
        b'{"model":"qwen4","messages":[{"role":"user","content":['
        b'{"source":{"type":"base64","media_type":"image/png","data":"' + b"Q" * 10000 + b'"},"type":"image"}'
        b']}]}'
    )
    rr1 = asgi_mod.extract_routing_fields_zero_parse(rev_single)
    assert rr1 is not None and rr1["has_vision"] is True and rr1["image_count"] == 1

    rev_two = (
        b'{"model":"qwen4","messages":[{"role":"user","content":['
        b'{"source":{"type":"base64","media_type":"image/png","data":"' + b"Q" * 4000 + b'"},"type":"image"},'
        b'{"source":{"type":"base64","media_type":"image/jpeg","data":"' + b"R" * 4000 + b'"},"type":"image"}'
        b']}]}'
    )
    rr2 = asgi_mod.extract_routing_fields_zero_parse(rev_two)
    assert rr2 is not None and rr2["has_vision"] is True and rr2["image_count"] == 2

    fwd_single = (
        b'{"model":"qwen4","messages":[{"role":"user","content":['
        b'{"type":"image","source":{"type":"base64","media_type":"image/png","data":"' + b"S" * 4000 + b'"}}'
        b']}]}'
    )
    rf1 = asgi_mod.extract_routing_fields_zero_parse(fwd_single)
    assert rf1 is not None and rf1["has_vision"] is True and rf1["image_count"] == 1


def test_asgi_middleware_zero_parse_routes_vision_to_fast_tier_without_json_loads(monkeypatch):
    monkeypatch.setenv("STRATA_ASGI_ZERO_PARSE_ROUTE", "1")
    monkeypatch.setenv("STRATA_ASGI_ZERO_PARSE_MIN_BYTES", "1024")
    monkeypatch.setenv("STRATA_CHBL_VISION_FAST_TIER", "1")
    monkeypatch.delenv("STRATA_ASGI_MAX_BODY_MIB", raising=False)

    router = chbl_mod.build_heterogeneous_router(
        primary_slots=24,
        primary_prefill_factor=4.0,
        secondary_slots=12,
        secondary_prefill_factor=1.0,
    )
    b64 = b"B" * 100_000
    raw_body = (
        b'{"model":"qwen4","messages":[{"role":"user","content":[{"type":"image_url",'
        b'"image_url":{"url":"data:image/png;base64,' + b64 + b'"}}]}]}'
    )
    seen_forward: dict[str, Any] = {}

    async def _forward(backend, decision, scope, body_bytes, send):
        seen_forward["node"] = backend.node_id
        seen_forward["reason"] = decision.reason
        seen_forward["same_bytes"] = (body_bytes == raw_body)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b'{"ok":true}', "more_body": False})

    mw = asgi_mod.CHBLASGIMiddleware(None, router, forward_fn=_forward)
    assert mw.max_body_bytes == 64 * 1024 * 1024

    # Monkeypatch json.loads to explode if middleware calls it on the 100 KB full body!
    orig_loads = json.loads

    def _guarded_loads(s, *a, **kw):
        if isinstance(s, str) and len(s) > 50_000:
            raise AssertionError("ASGI zero-parse should NOT invoke json.loads on full vision body!")
        return orig_loads(s, *a, **kw)

    monkeypatch.setattr(asgi_mod.json, "loads", _guarded_loads)

    sent_msgs: list[dict[str, Any]] = []
    sent_body = False

    async def _recv():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def _send(msg):
        sent_msgs.append(msg)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [(b"x-strata-session-id", b"vis-session-force-check")],
    }
    asyncio.run(mw(scope, _recv, _send))
    assert seen_forward["node"] == "primary"
    assert seen_forward["reason"] == "vision_fast_tier"
    assert seen_forward["same_bytes"] is True
    assert router.stats_snapshot()["counters"]["vision_fast_tier_routes"] == 1


# ---------------------------------------------------------------------------
# 7. STRATA_CHBL_VISION_FAST_TIER=1 (sync + async + saturated/unhealthy spillover)
# ---------------------------------------------------------------------------

def test_chbl_vision_fast_tier_and_fail_closed_spillover(monkeypatch):
    monkeypatch.setenv("STRATA_CHBL_VISION_FAST_TIER", "1")
    router = chbl_mod.CHBLRouter(
        [
            chbl_mod.RouterBackend(node_id="primary", url="http://127.0.0.1:8096", slots=2, prefill_speed_factor=4.0),
            chbl_mod.RouterBackend(node_id="secondary", url="http://127.0.0.1:8098", slots=2, prefill_speed_factor=1.0),
        ]
    )
    assert router.vision_fast_tier is True
    assert router.stats_snapshot()["vision_fast_tier"] is True

    vis_body = {
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}]}
        ]
    }
    # Cold vision routes to fast tier (primary) with reason="vision_fast_tier" (sync + async).
    l1 = router.acquire(headers={"X-Strata-Session-Id": "v1"}, body=vis_body)
    assert l1.backend.node_id == "primary"
    assert l1.decision.reason == "vision_fast_tier"

    l2 = asyncio.run(router.acquire_async(headers={"X-Strata-Session-Id": "v2"}, body=vis_body))
    assert l2.backend.node_id == "primary"
    assert l2.decision.reason == "vision_fast_tier"
    assert router.stats_snapshot()["counters"]["vision_fast_tier_routes"] == 2

    # Fast tier now saturated (2/2): 3rd vision request MUST spill over cleanly to secondary!
    l3 = router.acquire(headers={"X-Strata-Session-Id": "v3"}, body=vis_body)
    assert l3.backend.node_id == "secondary"
    assert l3.decision.reason != "vision_fast_tier"
    l1.release()
    l2.release()
    l3.release()

    # Fast tier unhealthy -> fails closed to secondary without falsely labeling "vision_fast_tier"!
    router.mark_node_unhealthy("primary", reason="test_down")
    l4 = router.acquire(headers={"X-Strata-Session-Id": "v4"}, body=vis_body)
    assert l4.backend.node_id == "secondary"
    assert l4.decision.reason != "vision_fast_tier"
    l4.release()


# ---------------------------------------------------------------------------
# 8. STRATA_HTTP_KEEPALIVE_11=1 + RFC 9112 framing + _watch_client stop/join
# ---------------------------------------------------------------------------

def _read_http_response(sock: socket.socket) -> tuple[str, dict[str, str], bytes]:
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf += chunk
    head, rest = buf.split(b"\r\n\r\n", 1)
    lines = head.decode("latin-1").split("\r\n")
    status_line = lines[0]
    hdrs: dict[str, str] = {}
    for ln in lines[1:]:
        k, _, v = ln.partition(":")
        hdrs[k.strip().lower()] = v.strip()
    if hdrs.get("transfer-encoding", "").lower() == "chunked":
        body_parts = []
        data = rest
        while True:
            while b"\r\n" not in data:
                data += sock.recv(4096)
            sz_line, data = data.split(b"\r\n", 1)
            sz = int(sz_line.split(b";", 1)[0].strip(), 16)
            if sz == 0:
                while b"\r\n" not in data:
                    data += sock.recv(4096)
                break
            while len(data) < sz + 2:
                data += sock.recv(4096)
            body_parts.append(data[:sz])
            data = data[sz + 2 :]
        return status_line, hdrs, b"".join(body_parts)
    cl = int(hdrs.get("content-length", "0"))
    data = rest
    while len(data) < cl:
        chunk = sock.recv(4096)
        if not chunk:
            break
        data += chunk
    return status_line, hdrs, data[:cl]


def test_http11_keepalive_reuse_sse_watch_join_and_smuggling_guard(monkeypatch):
    # Unit-test RFC 9112 validator directly.
    assert sse_mod.validate_http11_request_framing({"Content-Length": "10"})[0] is True
    assert sse_mod.validate_http11_request_framing({"Transfer-Encoding": "chunked"})[0] is True
    assert sse_mod.validate_http11_request_framing({"Transfer-Encoding": "chunked", "Content-Length": "5"})[0] is False
    assert sse_mod.validate_http11_request_framing({"Content-Length": "5, 6"})[0] is False
    assert sse_mod.validate_http11_request_framing({"Transfer-Encoding": "gzip"})[0] is False
    assert sse_mod.validate_http11_request_framing({"Transfer-Encoding": "chunked, chunked"})[0] is False

    # Spin a minimal real loopback HTTP server using `sse_fast.install`'s wrapped `make_handler`!
    class _FakeSvc:
        status_lock = threading.Lock()
        active_cancels: set[threading.Event] = set()
        api_key = None
        host_names = {"127.0.0.1", "localhost"}
        allowed_hosts = {"*"}
        trusted_origins: list[str] = []
        cors_origins: list[str] = []

        def note_client_disconnect(self, cancel, _msg):
            cancel.set()

    watch_threads_seen: list[threading.Thread] = []
    req2_saw_req1_watch_dead: list[bool] = []

    def _base_make_handler(svc):
        class _MiniHandler(BaseHTTPRequestHandler):
            timeout = 5.0
            protocol_version = "HTTP/1.0"
            watch_done = None
            cancel_event = None
            body_read = False
            record = None
            DRAIN_SECONDS = 2

            def log_message(self, fmt, *args):
                pass

            def handle_one_request(self):
                self._sse_writer = None
                self._raw_wfile = None
                try:
                    super().handle_one_request()
                finally:
                    if self._sse_writer is not None:
                        try:
                            self._sse_writer.finish()
                        except OSError:
                            pass
                        self.wfile = self._raw_wfile
                        self._sse_writer = None
                        self._raw_wfile = None
                        self.protocol_version = "HTTP/1.0"
                self._drain_body()

            def _drain_body(self):
                pass

            def _chunked(self) -> bool:
                return "chunked" in (self.headers.get("Transfer-Encoding", "") or "").lower()

            def end_headers(self):
                self.send_header("Connection", "close")
                super().end_headers()

            def _json(self, code, obj):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _sse(self):
                self.protocol_version = "HTTP/1.1"
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                self._raw_wfile = self.wfile
                self._sse_writer = server_mod._ChunkedWriter(self._raw_wfile)
                self.wfile = self._sse_writer

            def do_POST(self):
                if watch_threads_seen:
                    req2_saw_req1_watch_dead.append(not watch_threads_seen[-1].is_alive())
                cl = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(cl) if cl > 0 else b""
                self.body_read = True
                cancel = threading.Event()
                self._watch_client(cancel)
                wt = getattr(self, "_agx_watch_thread", None)
                if wt is not None:
                    watch_threads_seen.append(wt)
                if self.path == "/sse":
                    self._sse()
                    self.wfile.write(b"data: hello\n\n")
                    self.wfile.flush()
                else:
                    self._json(200, {"path": self.path, "reqs": getattr(self, "_agx_ka_reqs", 0)})

        return _MiniHandler

    fake_ns: dict[str, Any] = {"make_handler": _base_make_handler}
    orig_sse_server_ns = sse_mod._SERVER_NS
    monkeypatch.setattr(sse_mod, "_SERVER_NS", orig_sse_server_ns)
    sse_mod.install(fake_ns)
    monkeypatch.setattr(sse_mod, "_SERVER_NS", orig_sse_server_ns)
    handler_cls = fake_ns["make_handler"](_FakeSvc())

    monkeypatch.setenv("STRATA_HTTP_KEEPALIVE_11", "1")
    monkeypatch.setenv("STRATA_HTTP_KEEPALIVE_TIMEOUT_S", "5")
    monkeypatch.setenv("STRATA_HTTP_KEEPALIVE_MAX_REQS", "3")
    monkeypatch.setenv("STRATA_SSE_KEEPALIVE_S", "0")

    srv = HTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    srv_thread.start()
    try:
        # 1. Persistent HTTP/1.1 connection: 3 requests on ONE TCP socket (JSON -> SSE -> JSON -> close at max=3)!
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
            s.sendall(b"POST /r1 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}")
            st1, h1, b1 = _read_http_response(s)
            assert "HTTP/1.1 200" in st1
            assert h1.get("connection", "").lower() == "keep-alive"
            assert json.loads(b1)["reqs"] == 1

            s.sendall(b"POST /sse HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}")
            st2, h2, b2 = _read_http_response(s)
            assert "HTTP/1.1 200" in st2
            assert h2.get("connection", "").lower() == "keep-alive"
            assert h2.get("transfer-encoding", "").lower() == "chunked"
            assert b2 == b"data: hello\n\n"

            s.sendall(b"POST /r3 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}")
            st3, h3, b3 = _read_http_response(s)
            assert "HTTP/1.1 200" in st3
            # Hit MAX_REQS=3 -> MUST emit Connection: close AND close TCP socket after joining watcher!
            assert h3.get("connection", "").lower() == "close"
            assert json.loads(b3)["reqs"] == 3
            assert s.recv(1) == b""

        # Mandatory `_watch_client` thread stop+join proof BEFORE Request #2, #3, and socket close!
        assert len(watch_threads_seen) == 3
        assert req2_saw_req1_watch_dead == [True, True]
        assert all(not t.is_alive() for t in watch_threads_seen)

        # 2. RFC 9112 smuggling (Transfer-Encoding + Content-Length) WITH NO BODY -> 400 + Connection: close in < 0.5s!
        # Proves `_drain_body()` bails out immediately on rejected/closing sockets instead of stalling 5s!
        t_smuggle = time.monotonic()
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
            s.sendall(
                b"POST /smuggle HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 8192\r\n\r\n"
            )
            st_bad, h_bad, _ = _read_http_response(s)
            assert "400" in st_bad
            assert h_bad.get("connection", "").lower() == "close"
            assert s.recv(1) == b""
        assert (time.monotonic() - t_smuggle) < 0.5
    finally:
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 9. Live MQS/MQB SHM Reader Wiring + Reusable _t1_scratch + Tail Zero + Ping-Pong
# ---------------------------------------------------------------------------

def test_shm_grammar_t1_scratch_reuse_tail_zero_and_live_mqs_mqb_wiring():
    # Vocab=100 -> raw_words=4, aligned words_per_row=16 -> 12 alignment tail words to verify zeroed!
    vocab_pieces = ["{", "}", '"a"', ":", "1", " ", "bad", "</think>"] + [f"t{i}" for i in range(92)]
    vocab_size = len(vocab_pieces)
    assert vocab_size == 100

    pool = shm_gm.ShmGrammarMaskPool.create_in_memory(max_slots=6, max_rows=6, vocab_size=vocab_size)
    try:
        # Poison entire slab with 0xDEADBEEF to prove tail-word zeroing on every row 0..num_rows-1!
        mv_u32 = memoryview(pool._buf)[pool.slab_offset : pool.total_bytes].cast("I")
        for i in range(len(mv_u32)):
            mv_u32[i] = 0xDEADBEEF

        # Create multi-row speculative controller (slot 0) + Tier-1 mock matcher controllers (slots 1, 2).
        c0 = ttg_mod.PostThinkSchemaMaskController(
            thinking=False,
            vocab_size=vocab_size,
            mask_provider=ttg_mod.JsonRootMaskProvider(vocab_pieces),
            max_mkn_rows=16,
        )

        class _FakeBatchMatcher:
            def __init__(self):
                self.calls = 0

            def batch_fill_next_token_bitmask(self, matchers, buf):
                self.calls += 1
                for row_i in range(len(matchers)):
                    buf[row_i, 0] = 0x3  # tokens 0,1 allowed
                    buf[row_i, 1:4] = 0
                    # Intentionally dirty a tail word inside scratch to verify Tier-1 tail zeroing!
                    buf[row_i, 5] = 0x12345678

        class _FakeProvider:
            def __init__(self):
                self._matcher = object()
                self.n_words = 4

        c1 = ttg_mod.PostThinkSchemaMaskController(thinking=False, vocab_size=vocab_size, mask_provider=_FakeProvider())
        c2 = ttg_mod.PostThinkSchemaMaskController(thinking=False, vocab_size=vocab_size, mask_provider=_FakeProvider())

        bm = _FakeBatchMatcher()
        disp = shm_gm.ParallelGrammarMaskDispatcher(pool, max_threads=2, batch_matcher=bm)

        # Reusable `_t1_scratch`: 5 consecutive Tier-1 batches allocate scratch ONCE!
        for step in range(1, 6):
            pool.write_engine_query(1, req_gen=10, draft_ids=())
            pool.write_engine_query(2, req_gen=20, draft_ids=())
            mkb = disp.answer_mqb(step, [(1, 10, c1), (2, 20, c2)], supports_mkn=True)
            assert mkb == f"MKB {step} 2 1:{step} 2:{step}\n"
            v1 = pool.acquire_slot_for_engine(1, 10, step)
            v2 = pool.acquire_slot_for_engine(2, 20, step)
            assert v1["rows_words"][0][0] == 3
            assert all(w == 0 for w in v1["rows_words"][0][4:])  # tail words 4..15 zero!
            assert all(w == 0 for w in v2["rows_words"][0][4:])
            pool.ack_consumed(1, step)
            pool.ack_consumed(2, step)
        assert disp.t1_scratch_allocs == 1
        assert bm.calls == 5

        # Ping-pong overwrite guard: two unacked publishes ok (delta<=1), third raises RuntimeError!
        assert pool.can_write_slot(3) is True
        s1 = pool.publish_free(3, 1)
        assert pool.can_write_slot(3) is True
        assert pool.can_write_slot(3, strict_ack=True) is False
        _s2 = pool.publish_free(3, 1)
        assert pool.can_write_slot(3) is False
        with pytest.raises(RuntimeError, match="ping-pong overflow"):
            pool.begin_slot_write(3, 1)
        pool.ack_consumed(3, s1 + 1)
        assert pool.can_write_slot(3, strict_ack=True) is True

        # Live StrataEngine `_handle_shm_grammar_line` + `_pump` wiring:
        #   - Slot 0: active multi-row speculative controller (15 drafts -> clamped cleanly to <= max_rows-1=5!)
        #   - Slot 4: missing controller -> publish_free(4, 40)
        #   - Slot 5: stale req_gen (registered 50, engine asks 51) -> publish_free(5, 51)
        eng = _make_fake_engine(batch=6)
        eng._shm_grammar_mask_pool = pool
        eng._shm_grammar_mask_dispatcher = disp
        eng.register_slot_grammar_ctrl(0, 100, c0)
        eng.register_slot_grammar_ctrl(5, 50, c1)  # stale gen vs 51!

        # Multi-row speculative MQS on slot 0 (15 drafts -> clamped to 5 drafts -> 6 rows max, all tail words zero!).
        pool.write_engine_query(0, req_gen=100, draft_ids=[0, 2, 3, 4, 1, 5, 5, 5, 5, 5, 5, 5])
        assert eng._handle_shm_grammar_line("MQS 0 100 16\n") is True
        reply_mqs = eng._stdin_buf.getvalue().decode("utf-8")
        assert reply_mqs == "MKS 0 100 1\n"
        v0 = pool.acquire_slot_for_engine(0, 100, 1)
        assert v0["phase"] == shm_gm.PHASE_MASKED
        assert 2 <= v0["num_rows"] <= pool.max_rows_per_slot
        for row in v0["rows_words"]:
            assert all(w == 0 for w in row[4:])  # ZERO poison left in alignment tail words!
        pool.ack_consumed(0, 1)

        # Live MQB across active slot 0, missing slot 4, and stale-gen slot 5!
        eng._stdin_buf.seek(0)
        eng._stdin_buf.truncate(0)
        pool.write_engine_query(0, req_gen=100, draft_ids=[0, 2])
        assert eng._handle_shm_grammar_line("MQB 7 3 0:100 4:40 5:51\n") is True
        reply_mqb = eng._stdin_buf.getvalue().decode("utf-8")
        assert reply_mqb == "MKB 7 3 0:2 4:1 5:1\n"
        assert pool.acquire_slot_for_engine(0, 100, 2)["phase"] == shm_gm.PHASE_MASKED
        assert pool.acquire_slot_for_engine(4, 40, 1)["phase"] == shm_gm.PHASE_FREE
        assert pool.acquire_slot_for_engine(5, 51, 1)["phase"] == shm_gm.PHASE_FREE
        pool.ack_consumed(0, 2)
        pool.ack_consumed(4, 1)
        pool.ack_consumed(5, 1)

        # Verify clear_slot_grammar_ctrl on free/BDONE.
        eng.clear_slot_grammar_ctrl(0, expected_gen=999)  # wrong gen -> preserved!
        assert eng.get_slot_grammar_ctrl(0) is not None
        eng.clear_slot_grammar_ctrl(0, expected_gen=100)  # right gen -> cleared!
        assert eng.get_slot_grammar_ctrl(0) is None

        # Verify `_pump` / `_GrammarMaskStdoutProxy` survives ping-pong overflow & out-of-range slot IndexError!
        pool.publish_free(3, 10)
        pool.publish_free(3, 10)  # slot 3 is now at pub_seq == cons_seq + 2 -> next publish_free raises RuntimeError!
        assert pool.can_write_slot(3) is False
        eng.slot_busy[0] = True
        eng.proc.stdout = [
            "MQS 3 10 1\n",          # ping-pong overflow -> MUST NOT kill pump!
            "MQB 9 2 3:10 99:1\n",   # overflow + out-of-range slot 99 -> MUST NOT kill pump!
            "BT 0 777\n",            # subsequent token line MUST still be delivered to slot_q[0]!
        ]
        eng._pump()
        assert eng.slot_q[0].get_nowait() == "BT 0 777\n"

        disp.close()
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# 10. FAN24 active-decode staggered cold-burst coalescing (preserves solo 0ms TTFT)
# ---------------------------------------------------------------------------

def test_active_decode_staggered_cold_burst_coalesces_without_solo_tax(monkeypatch):
    monkeypatch.setenv("STRATA_BATCH_ADMIT", "1")
    monkeypatch.setenv("STRATA_BATCH_ADMIT_WINDOW_MS", "12")
    monkeypatch.setenv("STRATA_BATCH_ADMIT_MAX", "24")
    monkeypatch.setenv("STRATA_BATCH_ADMIT_MAX_DELTA", "2048")
    monkeypatch.setenv("STRATA_QWEN4_BADMIT_CONC_PREFILL", "1")
    monkeypatch.setenv("STRATA_QWEN4_BADMIT_COLD_CAP", "24")
    monkeypatch.setenv("STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS", "10")
    monkeypatch.setenv("STRATA_QWEN4_BADMIT_COLD_COALESCE_GAP_MS", "4")
    monkeypatch.setenv("STRATA_QWEN4_BADMIT_COLD_COALESCE_MAX_MS", "14")
    monkeypatch.setenv("STRATA_ADMIT_COHORT_AUTO_WIDTH", "1")
    monkeypatch.setenv("STRATA_BADMIT_ZERO_WAIT_BYPASS", "1")
    agx_pkg.refresh_all_env_settings({})

    # Case A: Active decode (slot 0 busy & decoding) + staggered burst (recent >= 2) -> coalesces arriving peer!
    eng = _make_fake_engine(batch=24)
    eng.slot_busy[0] = True
    eng.slot_live = [{"state": "decoding"}] + [{} for _ in range(23)]
    now = time.monotonic()
    eng.arrivals.append(now - 0.002)
    eng.arrivals.append(now - 0.001)
    sent_counts: list[int] = []

    def _capture_send(records):
        sent_counts.append(len(records))
        for slot, _head, _ids in records:
            eng.lines.put("DONE prompt=512\n")
            eng.lines.put(f"BADM {slot} 1\n")

    eng._send_batch_admit = _capture_send
    prompt_512 = [200 + (i % 50) for i in range(512)]
    c1 = threading.Event()
    t1 = badmit_mod.AdmitTicket([512, now, True, prompt_512, c1, None], c1, prompt_512, 512, "", "s1", 16, 1)
    eng._admit_tickets.append(t1)

    def _inject_peer():
        time.sleep(0.003)
        with eng.slot_cv:
            c2 = threading.Event()
            t2 = badmit_mod.AdmitTicket([512, time.monotonic(), True, prompt_512, c2, None], c2, prompt_512, 512, "", "s2", 16, 1)
            eng._admit_tickets.append(t2)
            eng.slot_cv.notify_all()

    th = threading.Thread(target=_inject_peer, daemon=True)
    th.start()
    for _ in eng._admit_cohort(t1, 1, eng.lines, {"handed": False}):
        pass
    th.join(timeout=1.0)
    assert sent_counts == [2], f"Expected staggered active-decode burst to coalesce to 2, got {sent_counts}"

    # Case B: Active decode (slot 0 busy & decoding) + lone solo arrival (recent < 2) -> 0ms zero-wait immediate!
    eng2 = _make_fake_engine(batch=24)
    eng2.slot_busy[0] = True
    eng2.slot_live = [{"state": "decoding"}] + [{} for _ in range(23)]
    monkeypatch.setenv("STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS", "45")
    monkeypatch.setenv("STRATA_QWEN4_BADMIT_COLD_COALESCE_MAX_MS", "50")
    monkeypatch.setenv("STRATA_BATCH_ADMIT_WINDOW_MS", "50")
    agx_pkg.refresh_all_env_settings({})
    sent2: list[int] = []
    eng2._send_batch_admit = lambda recs: (
        sent2.append(len(recs)),
        [eng2.lines.put("DONE prompt=512\n") or eng2.lines.put(f"BADM {s} 1\n") for s, _, _ in recs],
    )
    c_solo = threading.Event()
    t_solo = badmit_mod.AdmitTicket([512, time.monotonic(), True, prompt_512, c_solo, None], c_solo, prompt_512, 512, "", "solo", 16, 1)
    eng2._admit_tickets.append(t_solo)
    t0 = time.monotonic()
    for _ in eng2._admit_cohort(t_solo, 1, eng2.lines, {"handed": False}):
        pass
    solo_ms = (time.monotonic() - t0) * 1000.0
    assert sent2 == [] and t_solo.outcome == "serial", f"Expected solo active-decode to fall back immediately to serial, got sent2={sent2} outcome={t_solo.outcome}"
    assert solo_ms < 25.0, f"Solo active-decode request waited {solo_ms:.1f}ms instead of 0ms"


# ---------------------------------------------------------------------------
# 11. Portable TCP keepalive on AgxFastSseHandler.setup()
# ---------------------------------------------------------------------------

def test_agx_fast_sse_handler_sets_tcp_keepalive_on_loopback_and_skips_mock_errors(monkeypatch):
    monkeypatch.delenv("STRATA_HTTP_TCP_NODELAY", raising=False)
    sse_mod._refresh_env_settings()

    class FakeBaseHandler:
        def setup(self):
            pass

    ns: dict[str, Any] = {"make_handler": lambda svc: FakeBaseHandler}
    monkeypatch.setattr(sse_mod, "_SERVER_NS", sse_mod._SERVER_NS)
    sse_mod.install(ns)
    HandlerCls = ns["make_handler"](None)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    conn = None
    try:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        cli.connect(srv.getsockname())
        conn, _ = srv.accept()

        h = HandlerCls()
        h.connection = conn
        h.setup()

        assert conn.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
        for opt_name, expected in (
            ("TCP_KEEPIDLE", 15),
            ("TCP_KEEPINTVL", 5),
            ("TCP_KEEPCNT", 3),
        ):
            opt = getattr(socket, opt_name, None)
            if opt is not None:
                assert conn.getsockopt(socket.IPPROTO_TCP, opt) == expected
    finally:
        if conn is not None:
            conn.close()
        cli.close()
        srv.close()

    # Non-TCP/mock socket raising OSError on SO_KEEPALIVE must not fail setup().
    class FailingSock:
        def setsockopt(self, level, optname, value):
            raise OSError("not a TCP socket")

    h_fail = HandlerCls()
    h_fail.connection = FailingSock()
    h_fail.setup()

    # Mock socket that accepts SO_KEEPALIVE but rejects TCP_KEEP* must still succeed.
    class PartialSock:
        def __init__(self):
            self.seen = []

        def setsockopt(self, level, optname, value):
            if level == socket.IPPROTO_TCP:
                raise OSError("option unsupported")
            self.seen.append((level, optname, value))

    h_partial = HandlerCls()
    ps = PartialSock()
    h_partial.connection = ps
    h_partial.setup()
    assert ps.seen == [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
