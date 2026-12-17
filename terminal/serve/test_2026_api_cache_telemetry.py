"""serve/test_2026_api_cache_telemetry.py - P0 + P1 Modern 2026 OpenAI & Anthropic API + Prompt Cache Telemetry tests.

    python3 -m unittest serve.test_2026_api_cache_telemetry -v
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate, anthropic_to_messages  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    CTX_SLACK,
    IM_END,
    MockEngine,
    Service,
    _extract_anthropic_cache_control_ttl,
    _parse_cache_ttl,
    _snapshot_pre_cache_state,
    _truncate_oldest_non_system,
    maybe_acquire_session_lease,
    serve,
)

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096


class CacheAwareMockEngine(MockEngine):
    """MockEngine that tracks previously seen prompt prefixes, simulates cache_n + timings, and records sampling."""

    def __init__(self, tok, reply, max_context=CTX, timings_extra=None):
        super().__init__(tok, reply, max_context=max_context)
        self.reply = reply
        self.last = None
        self.last_prompt_ids: list[int] = []
        self.last_sampling: dict = {}
        self.last_max_new: int = 0
        self.timings_extra = dict(timings_extra or {})
        self.next_reused_override: int | None = None
        self.next_cancel_attrs: dict = {}
        self.last_prompt_len: int = 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_sampling = dict(sampling or {})
        self.last_max_new = max_new
        self.last_prompt_len = len(ids)
        for k, v in self.next_cancel_attrs.items():
            setattr(cancel, k, v)
        self.next_cancel_attrs = {}

        if self.next_reused_override is not None:
            reused = self.next_reused_override
            self.next_reused_override = None
        else:
            lcp = 0
            for a, b in zip(self.last_prompt_ids, ids):
                if a == b:
                    lcp += 1
                else:
                    break
            reused = lcp
        self.last_prompt_ids = list(ids)

        out_ids = self.tok.encode(self.reply, parse_special=True) + self.tok.encode(IM_END, parse_special=True)
        if max_new > 0:
            out_ids = out_ids[:max_new]
        self.last = {
            "reused": reused,
            "prompt_read": max(0, len(ids) - reused),
            "prompt_ms": 14.5,
            "decode_ms": 32.0,
            "generated": len(out_ids),
            "finish": "stop",
            **self.timings_extra,
        }
        for tid in out_ids:
            if cancel is not None and cancel.is_set():
                return
            yield tid


class Api2026CacheTelemetryTest(unittest.TestCase):
    def setUp(self):
        self._env_backup = {
            k: os.environ.get(k)
            for k in (
                "STRATA_CACHE_TELEMETRY",
                "STRATA_NVME_PERSIST",
                "STRATA_NVME_PERSIST_DIR",
                "STRATA_UNIFIED_SESSION_LEASE",
                "STRATA_SESSION_HASH_V2",
            )
        }
        for k in self._env_backup:
            os.environ.pop(k, None)

        self.tok = ByteTokenizer()
        self.engine = CacheAwareMockEngine(
            self.tok,
            "<think>step 1</think>Hello world!",
            max_context=CTX,
            timings_extra={"drafts_offered": 10, "drafts_accepted": 7},
        )
        self.svc = Service(
            self.engine,
            self.tok,
            ChatTemplate(ROOT / "serve/chat_template.jinja"),
            model_name="qwen4-test-model",
        )
        self.svc.cors_origins = ["*"]
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _post_raw(self, path: str, raw_body: bytes, headers: dict | None = None):
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(
            self.base + path,
            data=raw_body,
            headers=hdrs,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except urllib.error.HTTPError as e:
            body_bytes = e.read()
            hdrs_out = dict(e.headers.items())
            code = e.code
            e.close()
            return code, hdrs_out, body_bytes

    def _post(self, path: str, body: dict, headers: dict | None = None):
        return self._post_raw(path, json.dumps(body).encode("utf-8"), headers=headers)

    def _get(self, path: str, headers: dict | None = None):
        req = urllib.request.Request(self.base + path, headers=headers or {}, method="GET")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, dict(resp.headers.items()), json.loads(resp.read())

    @staticmethod
    def _parse_sse(raw: bytes) -> list[tuple[str | None, dict | str]]:
        events: list[tuple[str | None, dict | str]] = []
        cur_event = None
        for line in raw.decode("utf-8", errors="replace").splitlines():
            if line.startswith("event:"):
                cur_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                payload = line.split(":", 1)[1].strip()
                if payload == "[DONE]":
                    events.append((cur_event, "[DONE]"))
                else:
                    events.append((cur_event, json.loads(payload)))
                cur_event = None
        return events

    # ------------------------------------------------------------------ Default-off exact preservation
    def test_default_off_preserves_exact_schema_and_headers(self):
        # Chat completions non-stream
        st, hdrs, raw = self._post(
            "/v1/chat/completions",
            {"model": "qwen4-test-model", "messages": [{"role": "user", "content": "Hi"}]},
            headers={"Origin": "https://app.example"},
        )
        self.assertEqual(st, 200)
        body = json.loads(raw)
        self.assertNotIn("strata_cache", body)
        self.assertNotIn("cache_write_tokens", body["usage"]["prompt_tokens_details"])
        self.assertNotIn("cache_write_tokens_details", body["usage"]["prompt_tokens_details"])
        low_hdrs = {k.lower(): v for k, v in hdrs.items()}
        for h in ("x-strata-cache-status", "x-strata-cache-tier", "x-strata-cache-ttl-seconds",
                  "x-strata-cache-expires-at", "x-cache", "server-timing", "access-control-expose-headers"):
            self.assertNotIn(h, low_hdrs)

        # Chat completions stream
        st, hdrs, raw = self._post(
            "/v1/chat/completions",
            {"model": "qwen4-test-model", "messages": [{"role": "user", "content": "Hi"}],
             "stream": True, "stream_options": {"include_usage": True}},
        )
        self.assertEqual(st, 200)
        low_hdrs = {k.lower(): v for k, v in hdrs.items()}
        self.assertNotIn("x-strata-cache-status", low_hdrs)
        sse = self._parse_sse(raw)
        usage_chunks = [p for _, p in sse if isinstance(p, dict) and p.get("usage")]
        self.assertEqual(len(usage_chunks), 1)
        self.assertNotIn("strata_cache", usage_chunks[0])
        self.assertNotIn("cache_write_tokens", usage_chunks[0]["usage"]["prompt_tokens_details"])

        # Responses non-stream
        st, hdrs, raw = self._post(
            "/v1/responses",
            {"model": "qwen4-test-model", "input": "Hello"},
        )
        self.assertEqual(st, 200)
        rbody = json.loads(raw)
        self.assertNotIn("strata_cache", rbody)
        self.assertNotIn("cache_write_tokens", rbody["usage"]["input_tokens_details"])
        self.assertNotIn("x-strata-cache-status", {k.lower() for k in hdrs})

        # Anthropic non-stream
        st, hdrs, raw = self._post(
            "/v1/messages",
            {"model": "qwen4-test-model", "max_tokens": 64, "messages": [{"role": "user", "content": "Hello"}]},
        )
        self.assertEqual(st, 200)
        abody = json.loads(raw)
        self.assertNotIn("strata_cache", abody)
        self.assertNotIn("cache_creation", abody["usage"])
        self.assertNotIn("output_tokens_details", abody["usage"])
        self.assertNotIn("x-strata-cache-status", {k.lower() for k in hdrs})

        # /v1/models default-off
        st, _, mbody = self._get("/v1/models")
        self.assertEqual(st, 200)
        self.assertNotIn("cache_telemetry", mbody["data"][0])

    # ------------------------------------------------------------------ P0: Chat Completions cold -> warm hit
    def test_chat_completions_cold_turn1_and_warm_turn2_and_headers(self):
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"
        now_before = int(time.time())

        # Turn 1: cold miss -> cache_write_tokens > 0, ttl_30m_tokens > 0, status="cold", tier="none"
        st1, hdrs1, raw1 = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-chat-1",
                "messages": [
                    {"role": "system", "content": "You are a helpful coding assistant."},
                    {"role": "user", "content": "Explain Python generators briefly."},
                ],
            },
            headers={"Origin": "https://app.example"},
        )
        self.assertEqual(st1, 200)
        b1 = json.loads(raw1)
        ptd1 = b1["usage"]["prompt_tokens_details"]
        self.assertEqual(ptd1["cached_tokens"], 0)
        self.assertGreater(ptd1["cache_write_tokens"], 0)
        self.assertEqual(ptd1["cache_write_tokens"], b1["usage"]["prompt_tokens"])
        self.assertEqual(ptd1["cache_write_tokens_details"]["ttl_30m_tokens"], ptd1["cache_write_tokens"])
        self.assertEqual(ptd1["cache_write_tokens_details"]["ttl_12h_tokens"], 0)

        sc1 = b1["strata_cache"]
        self.assertEqual(sc1["status"], "cold")
        self.assertEqual(sc1["tier"], "none")
        self.assertEqual(sc1["cached_tokens"], 0)
        self.assertEqual(sc1["cache_write_tokens"], ptd1["cache_write_tokens"])
        self.assertEqual(sc1["hot_ttl_seconds"], 600)
        self.assertEqual(sc1["ram_ttl_seconds"], 1800)
        self.assertGreaterEqual(sc1["expires_at"], now_before + 590)
        self.assertTrue(sc1["expires_at_iso"].endswith("Z"))

        h1 = {k.lower(): v for k, v in hdrs1.items()}
        self.assertEqual(h1["x-strata-cache-status"], "cold")
        self.assertEqual(h1["x-strata-cache-tier"], "none")
        self.assertEqual(h1["x-cache"], "MISS")
        self.assertGreater(int(h1["x-strata-cache-ttl-seconds"]), 500)
        self.assertEqual(int(h1["x-strata-cache-expires-at"]), sc1["expires_at"])
        self.assertIn("prefill;dur=14.5", h1["server-timing"])
        self.assertIn("decode;dur=32.0", h1["server-timing"])
        self.assertIn("X-Strata-Cache-Status", h1["access-control-expose-headers"])
        self.assertIn("Server-Timing", h1["access-control-expose-headers"])

        # Turn 2: warm hit -> cached_tokens > 0, status="hit", tier="vram", X-Cache="HIT"
        st2, hdrs2, raw2 = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-chat-1",
                "messages": [
                    {"role": "system", "content": "You are a helpful coding assistant."},
                    {"role": "user", "content": "Explain Python generators briefly."},
                    {"role": "assistant", "content": "Hello world!"},
                    {"role": "user", "content": "Give one example."},
                ],
            },
        )
        self.assertEqual(st2, 200)
        b2 = json.loads(raw2)
        ptd2 = b2["usage"]["prompt_tokens_details"]
        self.assertGreater(ptd2["cached_tokens"], 0)
        self.assertEqual(ptd2["cache_write_tokens"], b2["usage"]["prompt_tokens"] - ptd2["cached_tokens"])
        sc2 = b2["strata_cache"]
        self.assertEqual(sc2["status"], "hit")
        self.assertEqual(sc2["tier"], "vram")
        self.assertGreater(sc2["expires_at"], now_before)
        h2 = {k.lower(): v for k, v in hdrs2.items()}
        self.assertEqual(h2["x-strata-cache-status"], "hit")
        self.assertEqual(h2["x-strata-cache-tier"], "vram")
        self.assertEqual(h2["x-cache"], "HIT")

        # Streaming with include_usage=True carries headers + final usage chunk strata_cache
        st3, hdrs3, raw3 = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-chat-1",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [
                    {"role": "system", "content": "You are a helpful coding assistant."},
                    {"role": "user", "content": "Explain Python generators briefly."},
                    {"role": "assistant", "content": "Hello world!"},
                    {"role": "user", "content": "Give one example."},
                ],
            },
        )
        self.assertEqual(st3, 200)
        h3 = {k.lower(): v for k, v in hdrs3.items()}
        self.assertEqual(h3["x-strata-cache-status"], "hit")
        self.assertEqual(h3["x-strata-cache-tier"], "vram")
        self.assertEqual(h3["x-cache"], "HIT")
        sse = self._parse_sse(raw3)
        tail = [p for _, p in sse if isinstance(p, dict) and p.get("choices") == [] and p.get("usage")]
        self.assertEqual(len(tail), 1)
        self.assertGreater(tail[0]["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertIn("cache_write_tokens", tail[0]["usage"]["prompt_tokens_details"])
        self.assertIn("cache_write_tokens_details", tail[0]["usage"]["prompt_tokens_details"])
        self.assertEqual(tail[0]["strata_cache"]["tier"], "vram")

    def test_tier_resolution_ram_nvme_baseclone_and_warm_status(self):
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"
        # Simulate RAM tier hit via demoted lease
        self.svc.session_leases.acquire("sess-ram", slot=0, ttl=600.0)
        self.svc.session_leases.demote_to_ram("sess-ram")
        self.engine.next_reused_override = 10
        st, hdrs, raw = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-ram",
                "messages": [{"role": "user", "content": "A " * 80}],
            },
        )
        self.assertEqual(st, 200)
        b = json.loads(raw)
        self.assertEqual(b["strata_cache"]["tier"], "ram")
        self.assertEqual(b["strata_cache"]["status"], "warm")
        self.assertEqual({k.lower(): v for k, v in hdrs.items()}["x-strata-cache-tier"], "ram")

        # Simulate NVMe hydration hit
        self.engine.next_cancel_attrs = {"_strata_nvme_hydrated_tokens": 50}
        self.engine.next_reused_override = 50
        st, _, raw = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-nvme",
                "messages": [{"role": "user", "content": "Hello NVMe hydration!"}],
            },
        )
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["strata_cache"]["tier"], "nvme")

        # Simulate BaseClone hit
        self.engine.next_cancel_attrs = {"_strata_merkle_cached_tokens": 40}
        self.engine.next_reused_override = 40
        st, _, raw = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-base",
                "messages": [{"role": "user", "content": "Hello BaseClone!"}],
            },
        )
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["strata_cache"]["tier"], "baseclone")

    # ------------------------------------------------------------------ P0: /v1/responses non-stream & SSE
    def test_responses_non_stream_and_sse_telemetry(self):
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"
        # Non-stream Turn 1 (cold)
        st, hdrs, raw = self._post(
            "/v1/responses",
            {"model": "qwen4-test-model", "prompt_cache_key": "sess-resp-1", "input": "Count to three."},
        )
        self.assertEqual(st, 200)
        b = json.loads(raw)
        itd = b["usage"]["input_tokens_details"]
        self.assertEqual(itd["cached_tokens"], 0)
        self.assertGreater(itd["cache_write_tokens"], 0)
        self.assertEqual(itd["cache_write_tokens_details"]["ttl_30m_tokens"], itd["cache_write_tokens"])
        self.assertEqual(b["usage"]["output_tokens_details"]["accepted_prediction_tokens"], 7)
        self.assertEqual(b["usage"]["output_tokens_details"]["rejected_prediction_tokens"], 3)
        self.assertEqual(b["strata_cache"]["status"], "cold")
        h = {k.lower(): v for k, v in hdrs.items()}
        self.assertEqual(h["x-strata-cache-status"], "cold")
        self.assertEqual(h["x-cache"], "MISS")

        # SSE Turn 2 (warm hit)
        st2, hdrs2, raw2 = self._post(
            "/v1/responses",
            {"model": "qwen4-test-model", "prompt_cache_key": "sess-resp-1", "input": "Count to three.", "stream": True},
        )
        self.assertEqual(st2, 200)
        h2 = {k.lower(): v for k, v in hdrs2.items()}
        self.assertEqual(h2["x-strata-cache-status"], "hit")
        self.assertEqual(h2["x-strata-cache-tier"], "vram")
        sse = self._parse_sse(raw2)
        completed = [p for name, p in sse if name == "response.completed" and isinstance(p, dict)]
        self.assertEqual(len(completed), 1)
        resp_obj = completed[0]["response"]
        self.assertGreater(resp_obj["usage"]["input_tokens_details"]["cached_tokens"], 0)
        self.assertIn("cache_write_tokens", resp_obj["usage"]["input_tokens_details"])
        self.assertIn("cache_write_tokens_details", resp_obj["usage"]["input_tokens_details"])
        self.assertEqual(resp_obj["strata_cache"]["status"], "hit")
        self.assertEqual(resp_obj["strata_cache"]["tier"], "vram")

    # ------------------------------------------------------------------ P0 + P1: Anthropic /v1/messages & adaptive thinking
    def test_anthropic_messages_cache_creation_thinking_tokens_and_adaptive_thinking(self):
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"
        # Default 5m ephemeral cache_creation + output_tokens_details.thinking_tokens
        st, hdrs, raw = self._post(
            "/v1/messages",
            {
                "model": "qwen4-test-model",
                "max_tokens": 64,
                "metadata": {"session_id": "sess-anth-5m"},
                "thinking": {"type": "adaptive"},
                "messages": [{"role": "user", "content": "Hello Anthropic!"}],
            },
        )
        self.assertEqual(st, 200)
        b = json.loads(raw)
        cc = b["usage"]["cache_creation"]
        self.assertEqual(cc["ephemeral_5m_input_tokens"], b["usage"]["cache_creation_input_tokens"])
        self.assertEqual(cc["ephemeral_1h_input_tokens"], 0)
        self.assertGreater(b["usage"]["output_tokens_details"]["thinking_tokens"], 0)
        self.assertIn("strata_cache", b)
        h = {k.lower(): v for k, v in hdrs.items()}
        self.assertIn("x-strata-cache-status", h)
        self.assertIn("prefill;dur=14.5", h["server-timing"])

        # Explicit cache_control.ttl="1h" -> ephemeral_1h_input_tokens > 0 and lease TTL ~ 3600s
        now = time.time()
        st2, _, raw2 = self._post(
            "/v1/messages",
            {
                "model": "qwen4-test-model",
                "max_tokens": 64,
                "metadata": {"session_id": "sess-anth-1h"},
                "system": [{"type": "text", "text": "System prompt", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
                "messages": [{"role": "user", "content": "Use 1h cache"}],
            },
        )
        self.assertEqual(st2, 200)
        b2 = json.loads(raw2)
        self.assertGreater(b2["usage"]["cache_creation"]["ephemeral_1h_input_tokens"], 0)
        self.assertEqual(b2["usage"]["cache_creation"]["ephemeral_5m_input_tokens"], 0)
        lease = self.svc.session_leases.get_lease("sess-anth-1h")
        self.assertIsNotNone(lease)
        self.assertGreater(lease["expires_at"] - now, 3500.0)

        # Anthropic SSE streaming carries cache_creation, output_tokens_details.thinking_tokens, strata_cache & headers
        st3, hdrs3, raw3 = self._post(
            "/v1/messages",
            {
                "model": "qwen4-test-model",
                "max_tokens": 64,
                "stream": True,
                "metadata": {"session_id": "sess-anth-1h"},
                "system": [{"type": "text", "text": "System prompt", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
                "messages": [{"role": "user", "content": "Use 1h cache"}],
            },
        )
        self.assertEqual(st3, 200)
        h3 = {k.lower(): v for k, v in hdrs3.items()}
        self.assertEqual(h3["x-strata-cache-status"], "hit")
        self.assertEqual(h3["x-strata-cache-tier"], "vram")
        sse3 = self._parse_sse(raw3)
        deltas = [p for name, p in sse3 if name == "message_delta" and isinstance(p, dict)]
        self.assertEqual(len(deltas), 1)
        self.assertIn("cache_creation", deltas[0]["usage"])
        self.assertGreater(deltas[0]["usage"]["output_tokens_details"]["thinking_tokens"], 0)
        self.assertEqual(deltas[0]["strata_cache"]["tier"], "vram")

        # Unit check: thinking={"type": "adaptive"} does NOT get disabled when think_unasked=False
        _, _, kw_adaptive = anthropic_to_messages(
            {"thinking": {"type": "adaptive"}, "messages": [{"role": "user", "content": "hi"}]},
            think_unasked=False,
        )
        self.assertNotEqual(kw_adaptive.get("enable_thinking"), False)
        _, _, kw_none = anthropic_to_messages(
            {"messages": [{"role": "user", "content": "hi"}]},
            think_unasked=False,
        )
        self.assertEqual(kw_none.get("enable_thinking"), False)

    # ------------------------------------------------------------------ P0: Cache control request fields
    def test_prompt_cache_retention_and_options_drive_lease_and_prewarm(self):
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"
        now = time.time()

        # prompt_cache_retention: "24h" -> ttl_12h_tokens + ~86400s lease
        st, _, raw = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-ret-24h",
                "prompt_cache_retention": "24h",
                "messages": [{"role": "user", "content": "Long retention prompt"}],
            },
        )
        self.assertEqual(st, 200)
        b = json.loads(raw)
        cwd = b["usage"]["prompt_tokens_details"]["cache_write_tokens_details"]
        self.assertEqual(cwd["ttl_30m_tokens"], 0)
        self.assertGreater(cwd["ttl_12h_tokens"], 0)
        lease = self.svc.session_leases.get_lease("sess-ret-24h")
        self.assertIsNotNone(lease)
        self.assertGreater(lease["expires_at"] - now, 86000.0)

        # prompt_cache_options: ttl="12h" + prewarm=True -> max_new=1 + strata_checkpoint=True + ~43200s lease
        st, _, raw = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-opt-prewarm",
                "prompt_cache_options": {"ttl": "12h", "prewarm": True},
                "messages": [{"role": "user", "content": "Prewarm me"}],
            },
        )
        self.assertEqual(st, 200)
        self.assertEqual(self.engine.last_max_new, 1)
        self.assertTrue(self.engine.last_sampling.get("strata_checkpoint"))
        lease2 = self.svc.session_leases.get_lease("sess-opt-prewarm")
        self.assertIsNotNone(lease2)
        self.assertGreater(lease2["expires_at"] - now, 43000.0)

        # prompt_cache_options: mode="bypass" with 0 reused -> status="bypass", cache_write_tokens=0, no lease acquired
        self.engine.next_reused_override = 0
        st, hdrs_b, raw = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-opt-bypass",
                "prompt_cache_options": {"mode": "bypass"},
                "messages": [{"role": "user", "content": "Bypass cache"}],
            },
        )
        self.assertEqual(st, 200)
        bb = json.loads(raw)
        self.assertEqual(bb["strata_cache"]["status"], "bypass")
        self.assertEqual(bb["strata_cache"]["tier"], "none")
        self.assertEqual(bb["strata_cache"]["cached_tokens"], 0)
        self.assertEqual(bb["usage"]["prompt_tokens_details"]["cache_write_tokens"], 0)
        self.assertEqual({k.lower(): v for k, v in hdrs_b.items()}["x-cache"], "MISS")
        self.assertIsNone(self.svc.session_leases.get_lease("sess-opt-bypass"))

    # ------------------------------------------------------------------ P1: service_tier -> _prio
    def test_service_tier_maps_to_prio_and_x_priority_wins(self):
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"
        for tier, expected_prio in (("priority", "high"), ("flex", "background"), ("default", "interactive")):
            st, _, raw = self._post(
                "/v1/chat/completions",
                {"model": "qwen4-test-model", "service_tier": tier, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(st, 200)
            self.assertEqual(self.engine.last_sampling.get("_prio"), expected_prio)
            self.assertEqual(json.loads(raw).get("service_tier"), tier)

        # Explicit X-Priority overrides service_tier
        st, _, _ = self._post(
            "/v1/chat/completions",
            {"model": "qwen4-test-model", "service_tier": "flex", "messages": [{"role": "user", "content": "hi"}]},
            headers={"X-Priority": "high"},
        )
        self.assertEqual(st, 200)
        self.assertEqual(self.engine.last_sampling.get("_prio"), "high")

    # ------------------------------------------------------------------ P1: parallel_tool_calls: false
    def test_parallel_tool_calls_false_limits_to_one_call(self):
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"
        two_calls = (
            "</think>\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>Tokyo</parameter>\n</function>\n</tool_call>"
        )
        self.engine.reply = two_calls
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }]

        # Default (parallel_tool_calls omitted / True): emits both tool calls
        st, _, raw = self._post(
            "/v1/chat/completions",
            {"model": "qwen4-test-model", "tools": tools, "messages": [{"role": "user", "content": "Paris and Tokyo"}]},
        )
        self.assertEqual(st, 200)
        b_default = json.loads(raw)
        self.assertEqual(len(b_default["choices"][0]["message"]["tool_calls"]), 2)

        # parallel_tool_calls: False -> emits at most 1 tool call (non-stream)
        st, _, raw = self._post(
            "/v1/chat/completions",
            {"model": "qwen4-test-model", "tools": tools, "parallel_tool_calls": False,
             "messages": [{"role": "user", "content": "Paris and Tokyo"}]},
        )
        self.assertEqual(st, 200)
        b_single = json.loads(raw)
        self.assertEqual(b_single["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(len(b_single["choices"][0]["message"]["tool_calls"]), 1)
        self.assertEqual(json.loads(b_single["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])["city"], "Paris")

        # parallel_tool_calls: False streaming on /v1/chat/completions -> at most 1 tool call index
        st, _, raw = self._post(
            "/v1/chat/completions",
            {"model": "qwen4-test-model", "tools": tools, "parallel_tool_calls": False, "stream": True,
             "messages": [{"role": "user", "content": "Paris and Tokyo"}]},
        )
        self.assertEqual(st, 200)
        sse_tc = self._parse_sse(raw)
        tc_indices = {
            tc["index"]
            for _, p in sse_tc
            if isinstance(p, dict)
            for ch in (p.get("choices") or [])
            for tc in ((ch.get("delta") or {}).get("tool_calls") or [])
        }
        self.assertEqual(tc_indices, {0})

        # parallel_tool_calls: False on /v1/responses -> at most 1 function_call item
        resp_tools = [{
            "type": "function",
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }]
        st, _, raw = self._post(
            "/v1/responses",
            {"model": "qwen4-test-model", "tools": resp_tools, "parallel_tool_calls": False, "input": "Paris and Tokyo"},
        )
        self.assertEqual(st, 200)
        r_single = json.loads(raw)
        fcs = [item for item in r_single["output"] if item.get("type") == "function_call"]
        self.assertEqual(len(fcs), 1)
        self.assertEqual(json.loads(fcs[0]["arguments"])["city"], "Paris")

    # ------------------------------------------------------------------ P1: truncation: "auto" on /v1/responses
    def test_responses_truncation_auto_drops_oldest_non_system_messages(self):
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"
        self.engine.max_context = CTX_SLACK + 360
        long_hist = [
            {"role": "user", "content": "old turn 1 " + ("x" * 120)},
            {"role": "assistant", "content": "old reply 1 " + ("y" * 120)},
            {"role": "user", "content": "old turn 2 " + ("z" * 120)},
            {"role": "assistant", "content": "old reply 2 " + ("w" * 120)},
            {"role": "user", "content": "newest question?"},
        ]

        # Default (truncation="disabled") -> HTTP 400 context_length_exceeded
        st_dis, _, raw_dis = self._post(
            "/v1/responses",
            {"model": "qwen4-test-model", "instructions": "Be brief.", "input": long_hist, "max_output_tokens": 64},
        )
        self.assertEqual(st_dis, 400)
        self.assertEqual(json.loads(raw_dis)["error"]["code"], "context_length_exceeded")

        # truncation="auto" -> drops oldest non-system history cleanly and returns HTTP 200
        st_auto, _, raw_auto = self._post(
            "/v1/responses",
            {"model": "qwen4-test-model", "instructions": "Be brief.", "input": long_hist,
             "max_output_tokens": 64, "truncation": "auto"},
        )
        self.assertEqual(st_auto, 200)
        b_auto = json.loads(raw_auto)
        self.assertEqual(b_auto["status"], "completed")
        self.assertEqual(b_auto["truncation"], "auto")
        self.assertLess(self.engine.last_prompt_len, CTX_SLACK + 360)

        # Invalid truncation value -> HTTP 400
        st_bad, _, _ = self._post(
            "/v1/responses",
            {"model": "qwen4-test-model", "input": "hi", "truncation": "bogus"},
        )
        self.assertEqual(st_bad, 400)

    # ------------------------------------------------------------------ P1: /v1/models enrichment
    def test_models_endpoint_capabilities_and_cache_telemetry_flag(self):
        st, _, m_off = self._get("/v1/models")
        self.assertEqual(st, 200)
        m0 = m_off["data"][0]
        self.assertEqual(m0["context_length"], CTX)
        self.assertEqual(m0["max_model_len"], CTX)
        for p in ("parallel_tool_calls", "service_tier", "prompt_cache_key", "prompt_cache_retention", "prompt_cache_options", "truncation"):
            self.assertNotIn(p, m0["supported_parameters"])
        self.assertNotIn("cache_telemetry", m0)
        self.assertNotIn("prompt_caching", m0)

        os.environ["STRATA_CACHE_TELEMETRY"] = "1"
        st, _, m_on = self._get("/v1/models")
        self.assertEqual(st, 200)
        m1 = m_on["data"][0]
        for p in ("parallel_tool_calls", "service_tier", "prompt_cache_key", "prompt_cache_retention", "prompt_cache_options", "truncation"):
            self.assertIn(p, m1["supported_parameters"])
        self.assertIs(m1["cache_telemetry"], True)
        self.assertIs(m1["prompt_caching"]["enabled"], True)
        self.assertEqual(m1["prompt_caching"]["hot_ttl_seconds"], 600)


    # ------------------------------------------------------------------ P0-2: Malformed client inputs -> ZERO HTTP 500s
    def test_malformed_client_cache_inputs_zero_http_500(self):
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"

        # Direct _parse_cache_ttl edge cases
        self.assertEqual(_parse_cache_ttl("\u00b2s"), (None, None))
        self.assertEqual(_parse_cache_ttl(float("inf")), (None, None))
        self.assertEqual(_parse_cache_ttl(float("-inf")), (None, None))
        self.assertEqual(_parse_cache_ttl(float("nan")), (None, None))
        self.assertEqual(_parse_cache_ttl("0s"), (None, None))
        self.assertEqual(_parse_cache_ttl("0" * 400 + "s"), (None, None))
        self.assertEqual(_parse_cache_ttl(0), (None, None))
        self.assertEqual(_parse_cache_ttl(-50), (None, None))
        self.assertEqual(_parse_cache_ttl(10), ("60s", 60.0))
        self.assertEqual(_parse_cache_ttl(10**18), ("604800s", 604800.0))
        self.assertEqual(_parse_cache_ttl(10**400), ("604800s", 604800.0))
        self.assertEqual(_parse_cache_ttl("9" * 400 + "s"), ("604800s", 604800.0))
        self.assertEqual(_parse_cache_ttl(999999999), ("604800s", 604800.0))

        # Direct _extract_anthropic_cache_control_ttl non-list guards
        self.assertEqual(_extract_anthropic_cache_control_ttl({"tools": 123, "messages": "bad", "system": 99}), (None, None))

        # Live HTTP requests with malformed TTLs must NEVER 500 and must clamp to [60, 604800]
        raw_payloads = [
            json.dumps({
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-mal-u00b2",
                "prompt_cache_options": {"ttl": "\u00b2s"},
                "messages": [{"role": "user", "content": "hi"}],
            }).encode("utf-8"),
            b'{"model":"qwen4-test-model","prompt_cache_key":"sess-mal-inf","prompt_cache_options":{"ttl":Infinity},"messages":[{"role":"user","content":"hi"}]}',
            json.dumps({
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-mal-10e18",
                "prompt_cache_options": {"ttl": 10**18},
                "messages": [{"role": "user", "content": "hi"}],
            }).encode("utf-8"),
            json.dumps({
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-mal-9x400",
                "prompt_cache_options": {"ttl": ("9" * 400) + "s"},
                "messages": [{"role": "user", "content": "hi"}],
            }).encode("utf-8"),
            json.dumps({
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-mal-0s",
                "prompt_cache_options": {"ttl": "0s"},
                "messages": [{"role": "user", "content": "hi"}],
            }).encode("utf-8"),
        ]
        expected_hot = [600, 600, 604800, 604800, 600]
        sids = ["sess-mal-u00b2", "sess-mal-inf", "sess-mal-10e18", "sess-mal-9x400", "sess-mal-0s"]
        for idx, (payload, exp_hot, sid_k) in enumerate(zip(raw_payloads, expected_hot, sids)):
            now_t = time.time()
            st, hdrs, raw = self._post_raw("/v1/chat/completions", payload)
            self.assertEqual(st, 200, f"payload {idx} returned {st}: {raw!r}")
            body = json.loads(raw)
            sc = body["strata_cache"]
            self.assertEqual(sc["hot_ttl_seconds"], exp_hot)
            self.assertGreaterEqual(sc["hot_ttl_seconds"], 60)
            self.assertLessEqual(sc["hot_ttl_seconds"], 604800)
            self.assertEqual(len(sc["expires_at_iso"]), 20)
            self.assertTrue(sc["expires_at_iso"].endswith("Z"))
            lease = self.svc.session_leases.get_lease(sid_k)
            self.assertIsNotNone(lease)
            self.assertAlmostEqual(lease["expires_at"] - now_t, float(exp_hot), delta=15.0)

        # Anthropic non-list tools=123 must NOT raise 500 TypeError
        st_anth, _, raw_anth = self._post(
            "/v1/messages",
            {
                "model": "qwen4-test-model",
                "max_tokens": 32,
                "tools": 123,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        self.assertNotEqual(st_anth, 500, f"Anthropic tools=123 crashed with 500: {raw_anth!r}")

    # ------------------------------------------------------------------ P1-2: truncation: "auto" tool-call pairing
    def test_responses_truncation_auto_tool_call_pairing_never_orphans_tool(self):
        # Case 1: [system, user, assistant(tool_calls), tool]
        msgs1 = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "res1"},
        ]
        p1 = _truncate_oldest_non_system(msgs1)
        self.assertEqual([m["role"] for m in p1], ["system", "assistant", "tool"])
        # Pass 2 MUST return None (never [system, tool]!)
        p2 = _truncate_oldest_non_system(p1)
        self.assertIsNone(p2)

        # Case 2: [system, assistant(tool_calls), tool1, tool2] -> MUST return None (never [system, tool2]!)
        msgs2 = [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}, {"id": "c2"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "res1"},
            {"role": "tool", "tool_call_id": "c2", "content": "res2"},
        ]
        self.assertIsNone(_truncate_oldest_non_system(msgs2))

        # Case 3: [system, assistant(tool_calls), tool1, tool2, user2] -> drops assistant + both tools cleanly -> [system, user2]
        msgs3 = msgs2 + [{"role": "user", "content": "next question"}]
        p3 = _truncate_oldest_non_system(msgs3)
        self.assertEqual([m["role"] for m in p3], ["system", "user"])

        # HTTP /v1/responses E2E: oversized [system, user, function_call, function_call_output] returns clean 400 (no orphan sent)
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"
        self.engine.max_context = CTX_SLACK + 140
        st, _, raw = self._post(
            "/v1/responses",
            {
                "model": "qwen4-test-model",
                "instructions": "Be brief.",
                "truncation": "auto",
                "max_output_tokens": 32,
                "input": [
                    {"role": "user", "content": "call tool"},
                    {"type": "function_call", "call_id": "fc_1", "name": "lookup", "arguments": '{"q":"' + ("a" * 200) + '"}'},
                    {"type": "function_call_output", "call_id": "fc_1", "output": "ok " + ("b" * 200)},
                ],
            },
        )
        self.assertEqual(st, 400)
        self.assertEqual(json.loads(raw)["error"]["code"], "context_length_exceeded")

    # ------------------------------------------------------------------ P1-1: Strict Default-Off Invariance
    def test_strict_default_off_invariance_all_controls(self):
        os.environ["STRATA_CACHE_TELEMETRY"] = "0"

        # 1. maybe_acquire_session_lease ignores mode="bypass" & custom ttl="24h" when off
        now_t = time.time()
        cancel = threading.Event()
        setattr(cancel, "_strata_slot", 0)
        lease = maybe_acquire_session_lease(
            self.svc,
            "sess-off-lease",
            cancel,
            "stop",
            False,
            req={"prompt_cache_options": {"mode": "bypass", "ttl": "24h"}},
            api="openai",
        )
        self.assertIsNotNone(lease)
        self.assertAlmostEqual(lease["expires_at"] - now_t, 600.0, delta=15.0)

        # 2. service_tier does NOT mutate _prio or echo service_tier on chat/responses when off
        st_c, _, raw_c = self._post(
            "/v1/chat/completions",
            {"model": "qwen4-test-model", "service_tier": "priority", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st_c, 200)
        self.assertEqual(self.engine.last_sampling.get("_prio"), "interactive")
        self.assertNotIn("service_tier", json.loads(raw_c))

        # 3. /v1/responses ignores bogus truncation & does not auto-truncate or set service_tier or fallback _session_id when off
        st_r, _, raw_r = self._post(
            "/v1/responses",
            {
                "model": "qwen4-test-model",
                "service_tier": "priority",
                "truncation": "bogus",
                "prompt_cache_key": "sess-off-resp",
                "input": "hello",
            },
        )
        self.assertEqual(st_r, 200)
        br = json.loads(raw_r)
        self.assertNotIn("service_tier", br)
        self.assertEqual(br["truncation"], "disabled")
        self.assertNotIn("_session_id", self.engine.last_sampling)
        self.assertIsNone(self.svc.session_leases.get_lease("sess-off-resp"))

        # 4. /v1/messages does NOT assign fallback _session_id or enforce parallel_tool_calls when off
        two_calls = (
            "</think>\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>Tokyo</parameter>\n</function>\n</tool_call>"
        )
        self.engine.reply = two_calls
        anth_tools = [{
            "name": "get_weather",
            "description": "weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }]
        st_a, _, raw_a = self._post(
            "/v1/messages",
            {
                "model": "qwen4-test-model",
                "max_tokens": 512,
                "prompt_cache_key": "sess-off-anth",
                "tools": anth_tools,
                "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
                "messages": [{"role": "user", "content": "Paris and Tokyo"}],
            },
        )
        self.assertEqual(st_a, 200)
        ba = json.loads(raw_a)
        tool_uses = [b for b in ba["content"] if b.get("type") == "tool_use"]
        self.assertEqual(len(tool_uses), 2)
        self.assertNotIn("_session_id", self.engine.last_sampling)
        self.assertIsNone(self.svc.session_leases.get_lease("sess-off-anth"))

    # ------------------------------------------------------------------ P0-1: Streaming Post-Prefill Headers + Hash-v2
    def test_streaming_post_prefill_headers_all_endpoints_and_hash_v2(self):
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"

        # 1. Chat streaming BaseClone hit: headers emitted AFTER prefill/hydration with real tier & Server-Timing
        self.engine.next_cancel_attrs = {"_strata_base_cloned_tokens": 250}
        self.engine.next_reused_override = 250
        st, hdrs, raw = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "Streaming BaseClone test prompt " * 3}],
            },
        )
        self.assertEqual(st, 200)
        h = {k.lower(): v for k, v in hdrs.items()}
        self.assertEqual(h["x-strata-cache-tier"], "baseclone")
        self.assertEqual(h["x-strata-cache-status"], "hit")
        self.assertEqual(h["x-cache"], "HIT")
        self.assertIn("prefill;dur=14.5", h["server-timing"])
        self.assertIn("ttft;dur=", h["server-timing"])
        sse = self._parse_sse(raw)
        tail = [p for _, p in sse if isinstance(p, dict) and p.get("strata_cache")]
        self.assertEqual(tail[-1]["strata_cache"]["tier"], "baseclone")
        self.assertEqual(tail[-1]["strata_cache"]["status"], h["x-strata-cache-status"])

        # 2. Chat streaming NVMe hit
        self.engine.next_cancel_attrs = {"_strata_nvme_hydrated_tokens": 45}
        self.engine.next_reused_override = 45
        st, hdrs, _ = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "stream": True,
                "messages": [{"role": "user", "content": "Streaming NVMe test prompt " * 3}],
            },
        )
        self.assertEqual(st, 200)
        h = {k.lower(): v for k, v in hdrs.items()}
        self.assertEqual(h["x-strata-cache-tier"], "nvme")
        self.assertEqual(h["x-cache"], "HIT")
        self.assertIn("prefill;dur=14.5", h["server-timing"])
        self.assertIn("ttft;dur=", h["server-timing"])

        # 3. Chat streaming Tier-2 RAM hit (HIT_RAM sets both _strata_tier2_ram_hit & _strata_nvme_hydrated_tokens)
        self.engine.next_cancel_attrs = {"_strata_tier2_ram_hit": True, "_strata_nvme_hydrated_tokens": 45}
        self.engine.next_reused_override = 45
        st, hdrs, _ = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "stream": True,
                "messages": [{"role": "user", "content": "Streaming RAM hit prompt " * 3}],
            },
        )
        self.assertEqual(st, 200)
        h = {k.lower(): v for k, v in hdrs.items()}
        self.assertEqual(h["x-strata-cache-tier"], "ram")
        self.assertEqual(h["x-cache"], "HIT")

        # 4. Diverged leased session (has VRAM lease, but reused=0) MUST emit cold/none/MISS (never false HIT!)
        self.svc.session_leases.acquire("sess-diverged", slot=0, ttl=600.0)
        self.engine.next_reused_override = 0
        st, hdrs, raw = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-diverged",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "Completely diverged prompt"}],
            },
        )
        self.assertEqual(st, 200)
        h = {k.lower(): v for k, v in hdrs.items()}
        self.assertEqual(h["x-strata-cache-status"], "cold")
        self.assertEqual(h["x-strata-cache-tier"], "none")
        self.assertEqual(h["x-cache"], "MISS")

        # 5. /v1/responses streaming anonymous VRAM hit: headers deferred past response.created/in_progress + event order intact
        self.engine.next_reused_override = 40
        st, hdrs, raw = self._post(
            "/v1/responses",
            {"model": "qwen4-test-model", "stream": True, "input": "Responses streaming VRAM hit prompt " * 2},
        )
        self.assertEqual(st, 200)
        h = {k.lower(): v for k, v in hdrs.items()}
        self.assertEqual(h["x-strata-cache-tier"], "vram")
        self.assertEqual(h["x-cache"], "HIT")
        self.assertIn("prefill;dur=14.5", h["server-timing"])
        self.assertIn("ttft;dur=", h["server-timing"])
        resp_events = self._parse_sse(raw)
        ev_names = [nm for nm, _ in resp_events]
        self.assertEqual(ev_names[0], "response.created")
        self.assertEqual(ev_names[1], "response.in_progress")
        self.assertEqual(ev_names[-1], "response.completed")

        # 6. /v1/messages streaming NVMe hit: headers deferred past message_start + event order intact
        self.engine.next_cancel_attrs = {"_strata_nvme_hydrated_tokens": 35}
        self.engine.next_reused_override = 35
        st, hdrs, raw = self._post(
            "/v1/messages",
            {
                "model": "qwen4-test-model",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "Anthropic streaming NVMe hit prompt " * 2}],
            },
        )
        self.assertEqual(st, 200)
        h = {k.lower(): v for k, v in hdrs.items()}
        self.assertEqual(h["x-strata-cache-tier"], "nvme")
        self.assertEqual(h["x-cache"], "HIT")
        self.assertIn("prefill;dur=14.5", h["server-timing"])
        self.assertIn("ttft;dur=", h["server-timing"])
        anth_events = self._parse_sse(raw)
        self.assertEqual(anth_events[0][0], "message_start")
        self.assertEqual(anth_events[-1][0], "message_stop")

        # 7. Hash-v2 session_key resolution in get_session_tier / _snapshot_pre_cache_state
        with tempfile.TemporaryDirectory() as td:
            os.environ["STRATA_NVME_PERSIST"] = "1"
            os.environ["STRATA_NVME_PERSIST_DIR"] = td
            from serve.nvme_reaper import session_path
            skey = "ab" * 32
            fpath = Path(session_path(td, skey))
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_bytes(b"chk")
            tier, meta = self.svc.session_leases.get_session_tier("hashv2-sid-1", session_key=skey)
            self.assertEqual(tier, "nvme")
            self.assertEqual(meta["file_path"], str(fpath))
            c = threading.Event()
            _snapshot_pre_cache_state(self.svc, "hashv2-sid-1", c, session_key=skey)
            self.assertEqual(getattr(c, "_strata_pre_cache_tier", None), "nvme")

    # ------------------------------------------------------------------ P1-3: mode="bypass" consistency
    def test_mode_bypass_never_contradicts_cached_tokens(self):
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"
        # When engine actually reuses VRAM prefix (cached_tokens > 0), status MUST NOT say "bypass"!
        self.engine.next_reused_override = 30
        st, hdrs, raw = self._post(
            "/v1/chat/completions",
            {
                "model": "qwen4-test-model",
                "prompt_cache_key": "sess-bypass-reused",
                "prompt_cache_options": {"mode": "bypass"},
                "messages": [{"role": "user", "content": "Prompt with existing VRAM prefix reuse"}],
            },
        )
        self.assertEqual(st, 200)
        b = json.loads(raw)
        sc = b["strata_cache"]
        self.assertGreater(sc["cached_tokens"], 0)
        self.assertNotEqual(sc["status"], "bypass")
        self.assertIn(sc["status"], ("hit", "warm"))
        self.assertEqual(sc["tier"], "vram")
        self.assertEqual(b["usage"]["prompt_tokens_details"]["cache_write_tokens"], b["usage"]["prompt_tokens"] - sc["cached_tokens"])
        self.assertEqual({k.lower(): v for k, v in hdrs.items()}["x-cache"], "HIT")
        # Lease is still NOT acquired on bypass
        self.assertIsNone(self.svc.session_leases.get_lease("sess-bypass-reused"))

    # ------------------------------------------------------------------ P2: /v1/responses additional_tools + parallel_tool_calls=false
    def test_responses_parallel_tool_calls_false_with_additional_tools(self):
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"
        two_calls = (
            "</think>\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>Tokyo</parameter>\n</function>\n</tool_call>"
        )
        self.engine.reply = two_calls
        add_tool = {
            "type": "function",
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }
        st, _, raw = self._post(
            "/v1/responses",
            {
                "model": "qwen4-test-model",
                "parallel_tool_calls": False,
                "input": [
                    {"type": "additional_tools", "tools": [add_tool]},
                    {"role": "user", "content": "Paris and Tokyo"},
                ],
            },
        )
        self.assertEqual(st, 200)
        body = json.loads(raw)
        fcs = [item for item in body["output"] if item.get("type") == "function_call"]
        self.assertEqual(len(fcs), 1)
        self.assertEqual(json.loads(fcs[0]["arguments"])["city"], "Paris")


if __name__ == "__main__":
    unittest.main()
