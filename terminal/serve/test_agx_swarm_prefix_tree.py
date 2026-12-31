# -*- coding: utf-8 -*-
"""Deterministic offline tests for Hierarchical Prefix-Tree Swarm Multicast & `prefix_cache.py` / `badmit.py` hooks.

Verifies:
  1. `prefix_cache.py` dual-mode (`enable_thinking=True` & `False`) bit-exact `(ids, closed)` parity
     with `Service._encode_prompt` across a 24-agent shared-system swarm, proving Agents 2..24 HIT
     the cached shared system boundary `cum_hashes[num_sys]`!
  2. Mandatory fallbacks on `continuation_of(messages)`, `_has_image(content)` (even
     without `add_vision_id`), and `nemochonk=True`.
  3. `badmit.py` `_plan_swarm_prefix_clusters` & `_admit_cohort`:
     - With `STRATA_CONTIG_SNAPSHOT_CLONE=1`, a 24-agent 32K shared-prefix swarm burst coalesces
       into ONE `BADMIT 24` cohort (with leader + 23 peers paying suffix-only budget) and isolates
       stray probes without breaking the cluster!
     - With `STRATA_CONTIG_SNAPSHOT_CLONE=0` (default), behavior is 100% unchanged!
"""
from __future__ import annotations

import array
import os
from pathlib import Path
import queue
import sys
import threading
import unittest
from unittest import mock

try:
    import pytest
except ImportError:  # the minimal serving runtime check runs unittest with the runtime requirements only
    raise unittest.SkipTest("needs pytest (fixtures)")

_TERM_ROOT = Path(__file__).resolve().parents[1]
if str(_TERM_ROOT) not in sys.path:
    sys.path.insert(0, str(_TERM_ROOT))
if str(_TERM_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(_TERM_ROOT / "tools"))

import strata_tokenizer as ST

from serve.agx import badmit as badmit_mod
from serve.agx import prefix_cache as pfx_mod
from serve.frontend import CONTINUE_KEY, ChatTemplate
from serve.server import Service
from serve.test_agx_fleet_admission import _make_fake_engine
from serve.test_server import MockEngine

QWEN4_TEMPLATE = _TERM_ROOT / "tests/data/qwen4/chat_template.jinja"


def _make_qwen4_service() -> Service:
    base_vocab = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
    specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
    ]
    tokens = base_vocab + specials
    types = [1] * len(base_vocab) + [3, 3, 4, 4, 4, 4, 3, 3, 3]
    tok = ST.Tokenizer(tokens, [], types, "qwen35", None)
    ct = ChatTemplate(QWEN4_TEMPLATE)
    eng = MockEngine(tok, "ok</think>done", max_context=65536)
    svc = Service(eng, tok, ct)
    svc.set_family("qwen4")
    return svc


# ---------------------------------------------------------------------------
# 1. Dual-Mode Bit-Exact `_encode_prompt` Parity & 24-Agent Swarm System Hit
# ---------------------------------------------------------------------------

def test_prefix_cache_dual_mode_bit_exact_and_24_agent_swarm_system_hits():
    svc = _make_qwen4_service()
    shared_sys = "You are a senior distributed systems engineer. " + ("Context block alpha-beta-gamma. " * 120)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]
    agent_prompts = [
        [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": f"Agent #{i}: audit shard {i} with <think>literal</think> tag."},
        ]
        for i in range(24)
    ]

    for mode_kw in ({"enable_thinking": True}, {"enable_thinking": False}):
        refs = []
        with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0", "STRATA_FAST_QWEN4_RENDER": "0"}):
            for msgs in agent_prompts:
                refs.append(svc._encode_prompt(msgs, tools, dict(mode_kw)))

        svc._msg_prefix_cache.clear()
        encode_calls = []
        orig_enc = pfx_mod.encode_marked_i32

        def _counting_enc(tok, text, **kw):
            encode_calls.append(len(text))
            return orig_enc(tok, text, **kw)

        with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "2", "STRATA_FAST_QWEN4_RENDER": "1"}):
            with mock.patch.object(pfx_mod, "encode_marked_i32", side_effect=_counting_enc):
                got = [svc._encode_prompt(msgs, tools, dict(mode_kw)) for msgs in agent_prompts]

        assert len(got) == 24
        for idx, ((g_ids, g_closed), (r_ids, r_closed)) in enumerate(zip(got, refs)):
            assert list(g_ids) == list(r_ids), f"token mismatch at agent {idx} for {mode_kw}"
            assert g_closed is r_closed, f"closed flag mismatch at agent {idx} for {mode_kw}"
            if mode_kw["enable_thinking"] is False:
                assert g_closed is True
            else:
                assert g_closed is False

        # Agent 0 tokenizes the full shared system prompt (> 3,500 chars) ONCE;
        # Agents 1..23 MUST HIT the cached `cum_hashes[num_sys]` boundary and NEVER re-tokenize it!
        full_sys_encodes = [n for n in encode_calls if n >= len(shared_sys)]
        assert len(full_sys_encodes) == 1, f"expected 1 full-system encode for 24 swarm agents, got {len(full_sys_encodes)}"


# ---------------------------------------------------------------------------
# 2. Mandatory Fallbacks: continuation_of, _has_image, nemochonk
# ---------------------------------------------------------------------------

def test_prefix_cache_fallbacks_on_continuation_image_and_nemochonk():
    svc = _make_qwen4_service()

    # (a) Image content WITHOUT add_vision_id MUST bypass msg prefix cache!
    img_msgs = [
        {"role": "system", "content": "Vision assistant."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this frame."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        },
    ]
    # (b) Assistant continuation (`continuation_of(messages)` True) MUST bypass msg prefix cache!
    cont_msgs = [
        {"role": "user", "content": "Write code."},
        {"role": "assistant", "content": "def foo():\n    ", CONTINUE_KEY: True},
    ]
    # (c) Plain text under `nemochonk=True` MUST bypass msg prefix cache!
    plain_msgs = [
        {"role": "system", "content": "Nemo assistant."},
        {"role": "user", "content": "Hello."},
    ]

    with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "2", "STRATA_FAST_QWEN4_RENDER": "1"}):
        calls = []
        orig_fn = pfx_mod.encode_prompt_msg_cache

        def _spy_msg_cache(self_svc, *args, **kwargs):
            calls.append(len(args[0]) if args else 0)
            return orig_fn(self_svc, *args, **kwargs)

        with mock.patch.object(Service, "_encode_prompt_msg_cache", new=_spy_msg_cache):
            svc._msg_prefix_cache.clear()
            ref_img = svc._encode_prompt(img_msgs, None, {})
            assert len(calls) == 0, "_has_image messages MUST fall back to original _encode_prompt"
            assert isinstance(ref_img[0], list) and isinstance(ref_img[1], bool)

            svc._encode_prompt(cont_msgs, None, {})
            assert len(calls) == 0, "continuation_of(messages) MUST fall back to original _encode_prompt"

            svc.nemochonk = True
            try:
                svc._encode_prompt(plain_msgs, None, {})
                assert len(calls) == 0, "nemochonk=True MUST fall back to original _encode_prompt"
            finally:
                svc.nemochonk = False

            # Sanity: normal Qwen4 text prompt DOES hit msg prefix cache.
            svc._encode_prompt(plain_msgs, None, {})
            assert len(calls) == 1


# ---------------------------------------------------------------------------
# 3. `badmit.py` Swarm Prefix-Clustering & 24x32K Cohort Admission
# ---------------------------------------------------------------------------

def test_badmit_swarm_prefix_cluster_admits_24x32k_and_default0_unchanged(monkeypatch):
    # Build 24 shared-prefix 32K prompts (32,000 shared + 128 unique suffix = 32,128 tokens)
    # plus 1 unrelated stray probe.
    shared_32k = list(range(100, 32100))
    swarm_tickets = []
    for i in range(24):
        prompt = shared_32k + [90000 + i * 256 + j for j in range(128)]
        cancel = threading.Event()
        t = badmit_mod.AdmitTicket(
            entry=(0, float(i) * 1e-4, i, len(prompt), cancel),
            cancel=cancel,
            prompt=prompt,
            plen=len(prompt),
            opts="",
            session_id=f"swarm-{i}",
            max_new=64,
            born=1.0,
        )
        swarm_tickets.append(t)

    stray_cancel = threading.Event()
    stray_prompt = [77777] * 1024
    stray_t = badmit_mod.AdmitTicket(
        entry=(0, 0.005, 99, len(stray_prompt), stray_cancel),
        cancel=stray_cancel,
        prompt=stray_prompt,
        plen=len(stray_prompt),
        opts="",
        session_id="stray-probe",
        max_new=64,
        born=1.0,
    )

    plan = badmit_mod._plan_swarm_prefix_clusters(swarm_tickets + [stray_t], min_pfx=256)
    assert len(plan["leader_ids"]) == 1
    assert id(swarm_tickets[0]) in plan["leader_ids"]
    assert len(plan["cluster_id"]) == 24
    assert id(stray_t) not in plan["cluster_id"], "stray probe MUST be isolated from swarm cluster"
    assert plan["eff_delta"][id(swarm_tickets[0])] == 32128
    for peer in swarm_tickets[1:]:
        assert plan["shared_lcp"][id(peer)] == 32000
        assert plan["eff_delta"][id(peer)] == 128
    assert plan["cluster_total_eff"] == 32128 + 23 * 128

    # End-to-end `_admit_cohort` test with default=0 (disabled) vs =1 (enabled)!
    def _run_cohort_case(contig_flag: str):
        monkeypatch.setenv("STRATA_BATCH_ADMIT", "1")
        monkeypatch.setenv("STRATA_BATCH_ADMIT_WINDOW_MS", "2")
        monkeypatch.setenv("STRATA_BATCH_ADMIT_MAX", "8")
        monkeypatch.setenv("STRATA_BATCH_ADMIT_MAX_DELTA", "2048")
        monkeypatch.setenv("STRATA_QWEN4_BADMIT_CONC_PREFILL", "1")
        monkeypatch.setenv("STRATA_QWEN4_BADMIT_COLD_CAP", "2")
        monkeypatch.setenv("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA", "8704")
        monkeypatch.setenv("STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET", "34816")
        monkeypatch.setenv("STRATA_BADMIT_ZERO_WAIT_BYPASS", "1")
        monkeypatch.setenv("STRATA_CONTIG_SNAPSHOT_CLONE", contig_flag)
        badmit_mod._refresh_env_settings()

        eng = _make_fake_engine(batch=24)
        tickets = []
        for i in range(24):
            pr = array.array("i", shared_32k + [95000 + i * 256 + j for j in range(128)])
            c = threading.Event()
            t = badmit_mod.AdmitTicket(
                entry=(0, float(i) * 1e-4, i, len(pr), c),
                cancel=c,
                prompt=pr,
                plen=len(pr),
                opts="",
                session_id=f"ag-{i}",
                max_new=64,
                born=1.0,
            )
            tickets.append(t)
        eng._admit_tickets = list(tickets)

        lines_q: queue.Queue = queue.Queue()
        for b in range(24):
            lines_q.put(f"DONE 0 32128 10.0 0.0 length 0 0 32000 0 0 0 0 0.0 128 0\n")
            lines_q.put(f"BADM {b} 1\n")

        gen = eng._admit_cohort(tickets[0], 1.0, lines_q)
        ok = None
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            ok = stop.value
        return ok, eng._stdin_buf.getvalue()

    # Disabled (`default=0`): 32K > 8,704 cold_max_delta -> MUST NOT admit cohort (unchanged legacy behavior)!
    ok_off, raw_off = _run_cohort_case("0")
    assert ok_off is False
    assert raw_off == b""

    # Enabled (`STRATA_CONTIG_SNAPSHOT_CLONE=1`): ALL 24 agents coalesce into ONE `BADMIT 24` cohort!
    ok_on, raw_on = _run_cohort_case("1")
    assert ok_on is True
    first_line = raw_on.split(b"\n", 1)[0].decode("utf-8")
    assert first_line.startswith("BADMIT 24 "), f"expected BADMIT 24 header, got: {first_line!r}"
