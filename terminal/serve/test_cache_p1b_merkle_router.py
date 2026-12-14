"""Phase 1B tests: Merkle H_k ladder, inflight_base singleflight, #8563/#8562/#9729/#8617,
HRRN-Affinity admission, nvme_reaper 200/180 GiB watermarks & 30m tmp sweep, and F4 4-role tool-JSON/think."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import ChatTemplate, openai_to_messages, tool_arguments  # noqa: E402
from serve.nvme_reaper import NvmeReaper  # noqa: E402
from serve.server import StrataEngine  # noqa: E402
from serve.session_router import (  # noqa: E402
    BasePrefixSingleflight,
    MERKLE_CHUNK_TOKENS,
    canonicalize_think_replay,
    canonicalize_tool_arguments,
    canonicalize_tools,
    clear_router_caches,
    compute_merkle_h0,
    compute_merkle_ladder,
    extract_base_prefix,
)


class _DummyTok:
    def encode(self, text: str, parse_special: bool = True, plain=()):
        return [10 + (b % 200) for b in text.encode("utf-8")]


class _DummyTpl:
    source = "Reasoning effort is set to {{ reasoning_effort }}. <tools>{{ tools }}</tools>"

    def render(self, messages, tools=None, **kwargs):
        parts = ["<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"]
        if tools:
            parts.append("<tools>" + json.dumps(tools, ensure_ascii=False) + "</tools>\n")
        for m in messages:
            parts.append(f"<|im_start|>{m.get('role')}\n{m.get('content', '')}<|im_end|>\n")
        return "".join(parts)


class _DummySvc:
    def __init__(self):
        self.tok = _DummyTok()
        self.template = _DummyTpl()
        self.model = "qwen4-test-model-sha256"
        self.literals = ()


class TestPhase1BMerkleAndRouter(unittest.TestCase):
    def setUp(self) -> None:
        clear_router_caches()

    def test_merkle_h0_and_2048_ladder_exact_vectors(self) -> None:
        h0 = compute_merkle_h0("qwen4-test-model-sha256")
        expected_h0 = hashlib.sha256(b"qwen4-test-model-sha256kv_q4_0qsa_idx_fp16layer_split_abi_v1").digest()
        self.assertEqual(h0, expected_h0)

        toks = [100 + (i % 50000) for i in range(4109)]
        ladder = compute_merkle_ladder(h0, toks, MERKLE_CHUNK_TOKENS)
        self.assertEqual(len(ladder), 2)

        # Mutate token 2048 (first token of chunk 2) -> H_1 unchanged, H_2 changes.
        toks2 = list(toks)
        toks2[2048] ^= 1
        ladder2 = compute_merkle_ladder(h0, toks2, MERKLE_CHUNK_TOKENS)
        self.assertEqual(ladder2[0], ladder[0])
        self.assertNotEqual(ladder2[1], ladder[1])

    def test_lossless_8563_tool_args_and_8562_think_replay_opt_in(self) -> None:
        raw_a = {"z": 1, "a": {"d": 4, "b": 2}, "arr": [3, 1, 2]}
        raw_b = {"a": {"b": 2, "d": 4}, "arr": [3, 1, 2], "z": 1}

        # Default=0: untouched key order
        with mock.patch.dict(os.environ, {"STRATA_CANONICAL_TOOLS": "0"}, clear=False):
            self.assertEqual(list(tool_arguments(raw_a).keys()), ["z", "a", "arr"])
            self.assertEqual(canonicalize_tool_arguments(raw_a), raw_a)

        # Opt-in=1: deterministic key order, lossless values & list order preserved
        with mock.patch.dict(os.environ, {"STRATA_CANONICAL_TOOLS": "1"}, clear=False):
            ca = tool_arguments(raw_a)
            cb = tool_arguments(raw_b)
            self.assertEqual(json.dumps(ca), json.dumps(cb))
            self.assertEqual(ca["arr"], [3, 1, 2])

            tools_1 = [{"type": "function", "function": {"name": "beta", "parameters": {"z": 1, "a": 2}}},
                       {"type": "function", "function": {"name": "alpha", "parameters": {"y": 1, "x": 2}}}]
            tools_2 = [{"type": "function", "function": {"name": "alpha", "parameters": {"x": 2, "y": 1}}},
                       {"type": "function", "function": {"name": "beta", "parameters": {"a": 2, "z": 1}}}]
            self.assertEqual(json.dumps(canonicalize_tools(tools_1)), json.dumps(canonicalize_tools(tools_2)))

            # #8562 lossless </think> replay canonicalization (preserves reasoning + content)
            req = {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "<think>step 1\nstep 2</think>\nFinal answer."},
                    {"role": "user", "content": "next"},
                ]
            }
            msgs, _, _ = openai_to_messages(req)
            self.assertEqual(msgs[1]["reasoning_content"], "step 1\nstep 2")
            self.assertEqual(msgs[1]["content"], "Final answer.")

            rep = canonicalize_think_replay(req["messages"])
            self.assertEqual(rep[1]["reasoning_content"], "step 1\nstep 2")
            self.assertEqual(rep[1]["content"], "Final answer.")

    def test_f4_four_roles_no_prompt_rewrite_valid_tool_json_and_think(self) -> None:
        """F4 falsifier: 4 heterogeneous roles preserve client prompt structure (no extra_tools->Seg C rewrite),
        emit non-empty <think>...</think> replay, 100% valid tool-JSON, and share canonical <tools> prefix."""
        roles = ("coordinator", "briefer", "impl-cuda", "verifier")
        shared_tools = [
            {"type": "function", "function": {"name": "read_file", "parameters": {"path": {"type": "string"}, "limit": {"type": "integer"}}}},
            {"type": "function", "function": {"name": "run_cmd", "parameters": {"cmd": {"type": "string"}}}},
        ]
        svc = _DummySvc()
        with mock.patch.dict(os.environ, {"STRATA_CANONICAL_TOOLS": "1", "STRATA_MERKLE_CACHE": "1"}, clear=False):
            roots = []
            for role in roles:
                req = {
                    "tools": list(reversed(shared_tools)) if role in ("briefer", "verifier") else list(shared_tools),
                    "messages": [
                        {"role": "system", "content": "Shared lab contract " + ("S" * 500)},
                        {"role": "user", "content": f"Role={role}: execute task " + ("X" * 2400)},
                        {
                            "role": "assistant",
                            "content": f"<think>reasoning for {role}</think>\nCalling tool.",
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"limit": 100, "path": "/tmp/a"})}}
                            ],
                        },
                    ],
                }
                msgs, tools_out, kw = openai_to_messages(req)
                ctools = canonicalize_tools(tools_out)
                # Verify 100% valid tool-JSON and non-empty reasoning preserved
                asst = msgs[2]
                self.assertTrue(len(asst.get("reasoning_content", "")) > 0)
                args_obj = asst["tool_calls"][0]["function"]["arguments"]
                self.assertEqual(list(args_obj.keys()), ["limit", "path"])
                self.assertEqual(json.loads(json.dumps(args_obj)), {"limit": 100, "path": "/tmp/a"})
                rendered = svc.template.render(msgs, tools=ctools, **kw)
                full_ids = svc.tok.encode(rendered)
                binfo = extract_base_prefix(svc, req, msgs, ctools, kw, full_ids, "openai")
                self.assertIsNotNone(binfo)
                # Verify <2K semantic root is 4-tok aligned and shared across all 4 roles
                self.assertTrue(len(binfo.semantic_roots) >= 1)
                self.assertEqual(binfo.semantic_roots[0] % 4, 0)
                self.assertTrue(len(binfo.merkle_hashes) >= 1)
                roots.append((binfo.base_key, binfo.semantic_roots[0], binfo.root_len))
            # All 4 roles produce identical canonical base_key and 4-tok aligned semantic root
            self.assertEqual(len({r[0] for r in roots}), 1)
            self.assertEqual(len({r[1] for r in roots}), 1)

    def test_inflight_base_singleflight_and_follower_capture_bit(self) -> None:
        sf = BasePrefixSingleflight()
        hkey = hashlib.sha256(b"merkle-h2").hexdigest()
        role1, h1 = sf.acquire_or_join(hkey, target_chunk=2, current_chunk=1)
        self.assertEqual(role1, "leader")
        self.assertFalse(h1.capture_requested)

        # Follower arrives mid-prefill targeting chunk 2 (> current_chunk=1) -> flips capture bit!
        role2, h2 = sf.acquire_or_join(hkey, target_chunk=2)
        self.assertEqual(role2, "follower")
        self.assertIs(h1, h2)
        self.assertTrue(h1.capture_requested)
        self.assertEqual(h1.target_chunk, 2)
        self.assertFalse(h1.consume_capture_bit(1))
        self.assertTrue(h1.consume_capture_bit(2))
        self.assertFalse(h1.capture_requested)

        # Follower awaits promise cleanly and unblocks when leader completes
        done_flag = []
        t = threading.Thread(target=lambda: done_flag.append(h2.wait(timeout_s=2.0)))
        t.start()
        time.sleep(0.02)
        sf.finish_leader(hkey, cached_tokens=4096, ok=True)
        t.join(timeout=2.0)
        self.assertEqual(done_flag, [True])
        self.assertEqual(h2.cached_tokens, 4096)

        # Cancel-safe wait
        hkey2 = hashlib.sha256(b"merkle-cancel").hexdigest()
        _, hc = sf.acquire_or_join(hkey2, target_chunk=1)
        ev = threading.Event()
        ev.set()
        self.assertFalse(hc.wait(timeout_s=5.0, cancel=ev))
        sf.release(hkey2)

    def test_8617_alternating_chat_slot_affinity_and_t_hold(self) -> None:
        eng = object.__new__(StrataEngine)
        eng.batch = 8
        eng.slot_groups = 2
        eng.slot_gs = 4
        eng.slot_group = [0, 0, 0, 0, 1, 1, 1, 1]
        eng.slot_order = list(range(8))
        eng.slot_busy = [False] * 8
        eng.slot_held = [[] for _ in range(8)]
        eng.slot_used = [0.0] * 8
        eng.mtp_piped = False
        eng.SLOT_PREFIX_MIN = 32
        eng.SIDE_REQUEST_MIN = 256
        eng.SLOT0_PREFIX_MAX = 128
        eng.slot_cv = threading.Condition()

        chat_a = list(range(100, 300))
        chat_b = list(range(500, 700))
        now = time.time()
        eng.slot_held[0] = list(chat_a)
        eng.slot_used[0] = now - 1.0   # fresh inside T_hold
        eng.slot_held[4] = list(chat_b)
        eng.slot_used[4] = now - 1.0   # fresh inside T_hold

        with mock.patch.dict(os.environ, {"STRATA_SLOT_AFFINITY_V2": "1", "STRATA_SLOT_STICKY_HOLD_S": "5.0"}, clear=False):
            # Alternating chats A -> B -> A must return to their own warm slots even with slot_gs=4!
            self.assertEqual(eng.pick_slot(chat_a + [999]), 0)
            self.assertEqual(eng.pick_slot(chat_b + [888]), 4)
            # Unrelated request must NOT steal sticky warm slots 0 or 4 when empty slots exist
            other_slot = eng.pick_slot(list(range(9000, 9100)))
            self.assertNotIn(other_slot, (0, 4))

    def test_hrrn_affinity_admission_and_cold_cap(self) -> None:
        eng = object.__new__(StrataEngine)
        eng.slot_live = [
            {"state": "reading", "prompt_tokens": 16384, "prompt_read": 0},
            {"state": "reading", "prompt_tokens": 16384, "prompt_read": 0},
        ]
        now = time.monotonic()
        rq_cold = threading.Event()
        rq_warm = threading.Event()
        setattr(rq_warm, "_strata_merkle_cached_tokens", 63000)
        # 64K prompt with 63K cached -> L_rem = 1000 (<2048); 16K cold -> L_rem = 16384 (>=2048)
        e_cold = (16384, now - 1.0, True, None, rq_cold)
        e_warm = (64000, now - 0.1, True, None, rq_warm)
        eng.wait_lens = [e_cold, e_warm]

        with mock.patch.dict(os.environ, {"STRATA_HRRN_AFFINITY": "1", "STRATA_MAX_CONCURRENT_COLD_PREFILLS": "2"}, clear=False):
            picked = eng._admit_next()
            self.assertIs(picked, e_warm)

    def test_nvme_reaper_200_180_defaults_and_30m_tmp_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {}, clear=False):
                for k in ("STRATA_NVME_HIGH_BYTES", "STRATA_NVME_HIGH_GIB", "STRATA_NVME_LOW_BYTES",
                          "STRATA_NVME_LOW_GIB", "STRATA_NVME_DELTA_V2", "STRATA_SEGPOOL_V2", "STRATA_MERKLE_CACHE"):
                    os.environ.pop(k, None)
                reaper_def = NvmeReaper(root_dir=tmp)
                self.assertEqual(reaper_def.high_bytes, 700 * (1 << 30))
                self.assertEqual(reaper_def.low_bytes, 600 * (1 << 30))
                os.environ["STRATA_MERKLE_CACHE"] = "1"
                reaper = NvmeReaper(root_dir=tmp)
                self.assertEqual(reaper.high_bytes, 200 * (1 << 30))
                self.assertEqual(reaper.low_bytes, 180 * (1 << 30))
            reaper.ensure_dirs()
            now = 1_700_000_000.0
            fresh_tmp = os.path.join(tmp, "tmp", "anon_fresh.tmp")
            stale_tmp = os.path.join(tmp, "tmp", "anon_stale.tmp")
            for p, age in ((fresh_tmp, 600.0), (stale_tmp, 1900.0)):
                with open(p, "wb") as f:
                    f.write(b"x")
                os.utime(p, (now - age, now - age))
            swept = reaper.sweep_tmp_orphans(now=now)
            self.assertEqual(swept, 1)
            self.assertTrue(os.path.exists(fresh_tmp))
            self.assertFalse(os.path.exists(stale_tmp))


if __name__ == "__main__":
    unittest.main()
