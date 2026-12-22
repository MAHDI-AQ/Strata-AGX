# -*- coding: utf-8 -*-
"""Comprehensive tests for Wave 10B Commit 4:
1. /v1/responses & /v1/responses/{id} lifecycle (GET, DELETE, cancel, input_items, opt-in store, bounded LRU, migration)
2. POST /v1/cache/warm (touch-only + OpenAI/Anthropic/Responses prefill warm, admission, auth, headers)
3. X-Strata-Cache-* headers (incl. X-Strata-Cache-Cached-Tokens) across chat/responses/messages
4. Anthropic cache_control fixes (top-level, nested tool_result, index-shift fix, >4 cap, STRATA_MSG_PREFIX_CACHE=2)
"""
from __future__ import annotations

import http.client
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

_SERVE_DIR = Path(__file__).resolve().parent
_TERM_DIR = _SERVE_DIR.parent
if str(_TERM_DIR) not in sys.path:
    sys.path.insert(0, str(_TERM_DIR))

from serve import responses as responses_api  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    Service,
    _extract_anthropic_cache_control_ttl,
    _has_anthropic_cache_control,
    _parse_cache_control_options,
    serve,
)
from serve.session_router import (  # noqa: E402
    ResponseLineageStore,
    _anthropic_cache_control_cut,
)
from serve.test_responses import ANSWER, TEMPLATE  # noqa: E402
from serve.test_server import ByteTokenizer, MockEngine  # noqa: E402


class _BlockingEngine(MockEngine):
    """MockEngine that pauses generation until release_ev is set, for testing in-progress GET/cancel/DELETE."""

    def __init__(self, tok, script, **kw):
        super().__init__(tok, script, **kw)
        self.started_ev = threading.Event()
        self.release_ev = threading.Event()

    def generate(self, *args, **kwargs):
        self.started_ev.set()
        cancel = kwargs.get("cancel")
        if cancel is None and len(args) >= 6:
            cancel = args[5]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if self.release_ev.is_set() or (cancel is not None and cancel.is_set()):
                break
            time.sleep(0.01)
        return super().generate(*args, **kwargs)


class TestResponsesLifecycleAndCacheWarm(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_env = dict(os.environ)
        os.environ["STRATA_NVME_V2_DIR"] = self._tmpdir.name
        os.environ["STRATA_RESPONSES_STORE"] = "1"
        os.environ["STRATA_CACHE_TELEMETRY"] = "1"
        os.environ["STRATA_UNIFIED_SESSION_LEASE"] = "0"
        os.environ["STRATA_MSG_PREFIX_CACHE"] = "2"

        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, ANSWER, max_context=16384)
        self.svc = Service(self.engine, self.tok, TEMPLATE)
        self.svc.cors_origins = ["https://app.example"]
        self.svc.lineage_store = ResponseLineageStore(root_dir=self._tmpdir.name)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.lineage_store.close()
        os.environ.clear()
        os.environ.update(self._orig_env)
        self._tmpdir.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None, headers: dict | None = None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            payload = json.dumps(body).encode("utf-8") if body is not None else None
            hdrs = dict(headers or {})
            if payload is not None:
                hdrs.setdefault("Content-Type", "application/json")
            c.request(method, path, body=payload, headers=hdrs)
            r = c.getresponse()
            raw = r.read().decode("utf-8")
            return r.status, {k.lower(): v for k, v in r.getheaders()}, raw
        finally:
            c.close()

    # ------------------------------------------------------------------ 1. /v1/responses/* lifecycle
    def test_store_get_input_items_cancel_completed_and_delete(self):
        st, hdrs, raw = self._req(
            "POST",
            "/v1/responses",
            {"model": "m", "input": "hello world", "store": True},
            headers={"Origin": "https://app.example"},
        )
        self.assertEqual(st, 200, raw)
        body = json.loads(raw)
        rid = body["id"]
        self.assertTrue(body["store"])
        self.assertEqual(body["status"], "completed")
        self.assertTrue(any(o["type"] == "reasoning" for o in body["output"]))

        # Cache headers present
        self.assertIn("x-strata-cache-status", hdrs)
        self.assertIn("x-strata-cache-cached-tokens", hdrs)
        self.assertIn("x-strata-cache-ttl-seconds", hdrs)
        self.assertIn("DELETE", hdrs.get("access-control-allow-methods", ""))
        self.assertIn("X-Strata-Cache-Cached-Tokens", hdrs.get("access-control-expose-headers", ""))

        # GET /v1/responses/{id}
        st, _, raw = self._req("GET", f"/v1/responses/{rid}")
        self.assertEqual(st, 200, raw)
        fetched = json.loads(raw)
        self.assertEqual(fetched["id"], rid)
        self.assertEqual(fetched["output"], body["output"])

        # GET /v1/responses/{id}/input_items
        st, _, raw = self._req("GET", f"/v1/responses/{rid}/input_items")
        self.assertEqual(st, 200, raw)
        items_body = json.loads(raw)
        self.assertEqual(items_body["object"], "list")
        self.assertFalse(items_body["has_more"])
        self.assertGreaterEqual(len(items_body["data"]), 1)
        self.assertEqual(items_body["data"][0]["role"], "user")

        # POST /v1/responses/{id}/cancel on completed response -> 400
        st, _, raw = self._req("POST", f"/v1/responses/{rid}/cancel", {})
        self.assertEqual(st, 400, raw)
        self.assertEqual(json.loads(raw)["error"]["code"], "invalid_request_error")

        # DELETE /v1/responses/{id}
        st, _, raw = self._req("DELETE", f"/v1/responses/{rid}")
        self.assertEqual(st, 200, raw)
        self.assertEqual(json.loads(raw), {"id": rid, "object": "response.deleted", "deleted": True})

        # Subsequent GET / input_items / DELETE -> 404
        for method, p in (
            ("GET", f"/v1/responses/{rid}"),
            ("GET", f"/v1/responses/{rid}/input_items"),
            ("DELETE", f"/v1/responses/{rid}"),
        ):
            st, _, raw = self._req(method, p)
            self.assertEqual(st, 404, f"{method} {p}: {raw}")
            self.assertEqual(json.loads(raw)["error"]["code"], "not_found")

    def test_store_false_not_persisted(self):
        st, _, raw = self._req("POST", "/v1/responses", {"model": "m", "input": "ephemeral", "store": False})
        self.assertEqual(st, 200)
        body = json.loads(raw)
        self.assertFalse(body["store"])
        st, _, _ = self._req("GET", f"/v1/responses/{body['id']}")
        self.assertEqual(st, 404)

    def test_stream_store_persisted_and_previous_response_id_allowed(self):
        st, hdrs, raw = self._req(
            "POST",
            "/v1/responses",
            {"model": "m", "input": "first turn", "store": True, "stream": True},
        )
        self.assertEqual(st, 200)
        self.assertIn("x-strata-cache-status", hdrs)
        self.assertIn("x-strata-cache-cached-tokens", hdrs)
        completed = None
        for block in raw.split("\n\n"):
            lines = block.strip().splitlines()
            if len(lines) >= 2 and lines[0] == "event: response.completed":
                completed = json.loads(lines[1][len("data: "):])["response"]
        self.assertIsNotNone(completed)
        rid = completed["id"]
        self.assertTrue(completed["store"])

        st, _, raw_get = self._req("GET", f"/v1/responses/{rid}")
        self.assertEqual(st, 200, raw_get)
        self.assertEqual(json.loads(raw_get)["id"], rid)

        # Follow-up using previous_response_id works with STRATA_RESPONSES_STORE=1
        st2, _, raw2 = self._req(
            "POST",
            "/v1/responses",
            {"model": "m", "input": "second turn", "previous_response_id": rid, "store": True},
        )
        self.assertEqual(st2, 200, raw2)
        body2 = json.loads(raw2)
        self.assertEqual(body2["previous_response_id"], rid)

    def test_active_response_get_conflict_delete_and_cancel(self):
        tok = ByteTokenizer()
        blk_eng = _BlockingEngine(tok, ANSWER, max_context=16384)
        svc = Service(blk_eng, tok, TEMPLATE)
        svc.lineage_store = ResponseLineageStore(root_dir=self._tmpdir.name)
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        try:
            res_holder: dict = {}

            def _run_post():
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
                try:
                    c.request(
                        "POST",
                        "/v1/responses",
                        body=json.dumps({"model": "m", "input": "slow", "store": True}).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    r = c.getresponse()
                    res_holder["status"] = r.status
                    res_holder["body"] = r.read().decode()
                except Exception as e:
                    res_holder["err"] = repr(e)
                finally:
                    c.close()

            t = threading.Thread(target=_run_post, daemon=True)
            t.start()
            # Wait until request registers in _active_responses
            rid = None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                with svc._active_responses_lock:
                    if svc._active_responses:
                        rid = next(iter(svc._active_responses))
                        break
                time.sleep(0.01)
            self.assertIsNotNone(rid, "active response was not registered")

            # GET active -> 200 in_progress
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("GET", f"/v1/responses/{rid}")
            r = c.getresponse()
            snap = json.loads(r.read())
            c.close()
            self.assertEqual(r.status, 200)
            self.assertEqual(snap["status"], "in_progress")

            # DELETE active -> 409 conflict
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("DELETE", f"/v1/responses/{rid}")
            r = c.getresponse()
            err = json.loads(r.read())
            c.close()
            self.assertEqual(r.status, 409)
            self.assertEqual(err["error"]["code"], "conflict")

            # POST /cancel active -> 200 cancelled
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("POST", f"/v1/responses/{rid}/cancel", body=b"{}", headers={"Content-Type": "application/json"})
            r = c.getresponse()
            cancelled = json.loads(r.read())
            c.close()
            self.assertEqual(r.status, 200)
            self.assertEqual(cancelled["status"], "cancelled")

            blk_eng.release_ev.set()
            t.join(timeout=5.0)
            with svc._active_responses_lock:
                self.assertNotIn(rid, svc._active_responses)
        finally:
            blk_eng.release_ev.set()
            httpd.shutdown()
            httpd.server_close()
            svc.lineage_store.close()

    def test_auth_required_on_lifecycle_and_cache_warm(self):
        self.svc.api_key = "secret-key-1"
        for method, path, body in (
            ("GET", "/v1/responses/resp_abc", None),
            ("GET", "/v1/responses/resp_abc/input_items", None),
            ("DELETE", "/v1/responses/resp_abc", None),
            ("POST", "/v1/responses/resp_abc/cancel", {}),
            ("POST", "/v1/cache/warm", {"session_id": "s1"}),
        ):
            st, _, _ = self._req(method, path, body)
            self.assertEqual(st, 401, f"{method} {path}")

    def test_default_off_invariance(self):
        with mock.patch.dict(
            os.environ,
            {"STRATA_RESPONSES_STORE": "0", "STRATA_CACHE_TELEMETRY": "0"},
            clear=False,
        ):
            st, hdrs, raw = self._req(
                "POST",
                "/v1/responses",
                {"model": "m", "input": "hi", "store": True},
                headers={"Origin": "https://app.example"},
            )
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertFalse(body["store"])
            self.assertNotIn("x-strata-cache-status", hdrs)
            self.assertNotIn("x-strata-cache-cached-tokens", hdrs)
            self.assertNotIn("DELETE", hdrs.get("access-control-allow-methods", ""))
            st_g, _, _ = self._req("GET", f"/v1/responses/{body['id']}")
            self.assertEqual(st_g, 404)
            st_d, _, _ = self._req("DELETE", f"/v1/responses/{body['id']}")
            self.assertEqual(st_d, 404)

    def test_bounded_lru_cap_oversize_skip_and_sqlite_migration(self):
        # 1) Legacy DB missing response_json migrates cleanly
        legacy_db = os.path.join(self._tmpdir.name, "legacy.sqlite")
        conn = sqlite3.connect(legacy_db)
        conn.execute(
            """
            CREATE TABLE response_lineage (
                response_id TEXT PRIMARY KEY,
                session_key TEXT NOT NULL,
                session_id TEXT NOT NULL,
                seq_len INTEGER NOT NULL,
                prompt_crc32 INTEGER NOT NULL DEFAULT 0,
                messages_json TEXT,
                updated_at REAL NOT NULL
            )
            """
        )
        conn.commit()
        conn.close()

        store = ResponseLineageStore(root_dir=self._tmpdir.name, db_path=legacy_db, max_mem_response_bytes=8192)
        try:
            store.max_db_responses = 16
            # Store 24 responses -> bounded LRU + delete race check
            for i in range(24):
                store.put_response(
                    f"resp_{i}",
                    f"sk_{i}",
                    f"s_{i}",
                    10 + i,
                    messages=[{"role": "user", "content": f"msg {i}" * 10}],
                    endpoint="responses",
                    store_messages=True,
                    response_obj={"id": f"resp_{i}", "object": "response", "status": "completed", "payload": "x" * 200},
                )
            self.assertLessEqual(store.mem_response_bytes, 8192)
            store.flush(timeout=5.0)
            self.assertEqual(store.get_response_object("resp_23")["id"], "resp_23")

            # Oversize (>2 MiB) response_json skipped cleanly without throwing
            big_obj = {"id": "resp_big", "blob": "a" * (2 * 1024 * 1024 + 1024)}
            store.put_response("resp_big", "sk_big", "s_big", 5, endpoint="responses", response_obj=big_obj)
            store.flush(timeout=5.0)
            self.assertIsNone(store.get_response_object("resp_big"))

            # Delete immediately after enqueue never resurrects
            store.put_response("resp_race", "sk_r", "s_r", 5, endpoint="responses", response_obj={"id": "resp_race"})
            self.assertTrue(store.delete_response("resp_race"))
            store.flush(timeout=5.0)
            self.assertIsNone(store.get_response_object("resp_race"))
        finally:
            store.close()

    # ------------------------------------------------------------------ 2. POST /v1/cache/warm
    def test_cache_warm_validation_touch_only_and_prefill_modes(self):
        # Empty request -> 400
        st, _, _ = self._req("POST", "/v1/cache/warm", {})
        self.assertEqual(st, 400)

        # Invalid api -> 400
        st, _, _ = self._req("POST", "/v1/cache/warm", {"api": "invalid", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(st, 400)

        # Touch-only mode: cold session
        st, hdrs, raw = self._req("POST", "/v1/cache/warm", {"session_id": "cold-sess-1"})
        self.assertEqual(st, 200, raw)
        b = json.loads(raw)
        self.assertEqual(b["object"], "cache.warm")
        self.assertEqual(b["status"], "not_cached")
        self.assertEqual(hdrs["x-strata-cache-status"], "cold")

        # Touch-only mode succeeds even when inference admission is full!
        orig_reserve = self.svc.reserve_inference
        self.svc.reserve_inference = lambda: False
        try:
            st, _, raw = self._req("POST", "/v1/cache/warm", {"session_id": "cold-sess-2"})
            self.assertEqual(st, 200, raw)
            # Prefill warm mode respects admission -> 429
            st_full, _, raw_full = self._req(
                "POST",
                "/v1/cache/warm",
                {"model": "m", "messages": [{"role": "user", "content": "warm me"}]},
            )
            self.assertEqual(st_full, 429, raw_full)
        finally:
            self.svc.reserve_inference = orig_reserve

        # Prefill warm: OpenAI, Anthropic, Responses
        for body in (
            {"model": "m", "api": "openai", "prompt_cache_key": "wk-oai", "ttl": "1h", "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]},
            {"model": "m", "api": "anthropic", "session_id": "wk-anth", "system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": "hi"}]},
            {"model": "m", "api": "responses", "session_id": "wk-resp", "input": "warm responses prompt"},
        ):
            st, hdrs, raw = self._req("POST", "/v1/cache/warm", body)
            self.assertEqual(st, 200, f"{body.get('api')}: {raw}")
            res = json.loads(raw)
            self.assertEqual(res["object"], "cache.warm")
            self.assertEqual(res["status"], "warmed")
            self.assertGreater(res["prompt_tokens"], 0)
            self.assertIn("x-strata-cache-status", hdrs)
            self.assertIn("x-strata-cache-cached-tokens", hdrs)
            self.assertIn("x-strata-cache-ttl-seconds", hdrs)

    # ------------------------------------------------------------------ 3. Cache headers across chat/messages
    def test_cache_headers_on_chat_and_messages(self):
        st, hdrs, _ = self._req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(st, 200)
        self.assertIn("x-strata-cache-status", hdrs)
        self.assertIn("x-strata-cache-cached-tokens", hdrs)
        self.assertIn("x-strata-cache-ttl-seconds", hdrs)

        st, hdrs, _ = self._req("POST", "/v1/messages", {"model": "m", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(st, 200)
        self.assertIn("x-strata-cache-status", hdrs)
        self.assertIn("x-strata-cache-cached-tokens", hdrs)
        self.assertIn("x-strata-cache-ttl-seconds", hdrs)

    # ------------------------------------------------------------------ 4. Anthropic cache_control fixes & MSG_PREFIX_CACHE=2
    def test_anthropic_cache_control_ttl_and_detection(self):
        # Top-level cache_control
        req_top = {"cache_control": {"type": "ephemeral", "ttl": "1h"}, "messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(_extract_anthropic_cache_control_ttl(req_top), ("1h", 3600.0))
        self.assertTrue(_has_anthropic_cache_control(req_top))
        opts = _parse_cache_control_options(req_top, api="anthropic")
        self.assertTrue(opts["has_explicit_cc"])
        self.assertEqual(opts["ttl_seconds"], 3600.0)

        # Nested tool_result.content[].cache_control
        req_nested = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [
                                {"type": "text", "text": "result", "cache_control": {"type": "ephemeral", "ttl": "5m"}}
                            ],
                        }
                    ],
                }
            ]
        }
        self.assertEqual(_extract_anthropic_cache_control_ttl(req_nested), ("5m", 300.0))
        self.assertTrue(_has_anthropic_cache_control(req_nested))

    def test_anthropic_cache_control_cut_tool_result_alignment_and_fallbacks(self):
        # Raw msg 1 has TWO tool_result blocks (expands to 2 role="tool" messages!).
        req = {
            "system": [{"type": "text", "text": "sys"}],
            "messages": [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "f", "input": {}}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "a", "content": "r1"},
                        {"type": "tool_result", "tool_use_id": "b", "content": "r2"},
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "stable doc", "cache_control": {"type": "ephemeral"}}],
                },
                {"role": "user", "content": "final query"},
            ],
        }
        # Expanded messages: [sys, asst, tool1, tool2, user_stable, user_final] -> len 6
        expanded = [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "", "tool_calls": []},
            {"role": "tool", "content": "r1"},
            {"role": "tool", "content": "r2"},
            {"role": "user", "content": "stable doc"},
            {"role": "user", "content": "final query"},
        ]
        cut = _anthropic_cache_control_cut(req, expanded)
        # Must include user_stable (index 4) -> 5 messages, NOT 4 (old index-shift bug!).
        self.assertIsNotNone(cut)
        self.assertEqual(len(cut), 5)
        self.assertEqual(cut[-1]["content"], "stable doc")

        # System-only / top-level cache_control cuts at lead_sys
        req_sys_only = {
            "system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": "hi"}],
        }
        self.assertEqual(_anthropic_cache_control_cut(req_sys_only, [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]), [{"role": "system", "content": "sys"}])

        req_top_only = {
            "cache_control": {"type": "ephemeral"},
            "system": "sys",
            "messages": [{"role": "user", "content": "hi"}],
        }
        self.assertEqual(_anthropic_cache_control_cut(req_top_only, [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]), [{"role": "system", "content": "sys"}])

        # Final-message breakpoint falls back to previous breakpoint
        req_final = {
            "system": [{"type": "text", "text": "sys"}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "bp1", "cache_control": {"type": "ephemeral"}}]},
                {"role": "user", "content": [{"type": "text", "text": "last", "cache_control": {"type": "ephemeral"}}]},
            ],
        }
        exp_final = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "bp1"},
            {"role": "user", "content": "last"},
        ]
        self.assertEqual(_anthropic_cache_control_cut(req_final, exp_final), exp_final[:2])

        # >4 breakpoints ignored gracefully (caps at 4th valid breakpoint)
        req_5bp = {
            "system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "m1", "cache_control": {"type": "ephemeral"}}]},
                {"role": "user", "content": [{"type": "text", "text": "m2", "cache_control": {"type": "ephemeral"}}]},
                {"role": "user", "content": [{"type": "text", "text": "m3", "cache_control": {"type": "ephemeral"}}]},
                {"role": "user", "content": [{"type": "text", "text": "m4", "cache_control": {"type": "ephemeral"}}]},
                {"role": "user", "content": "tail"},
            ],
        }
        exp_5 = [{"role": "system", "content": "sys"}] + [{"role": "user", "content": f"m{i}"} for i in range(1, 5)] + [{"role": "user", "content": "tail"}]
        # sys = bp1, m1 = bp2, m2 = bp3, m3 = bp4 -> m4 (bp5) ignored -> cut at index 4 (sys, m1, m2, m3)
        self.assertEqual(_anthropic_cache_control_cut(req_5bp, exp_5), exp_5[:4])

    def test_msg_prefix_cache_v2_ignores_cache_control_churn(self):
        msgs_a = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "hello", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]},
            {"role": "user", "content": "turn2"},
        ]
        msgs_b = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "hello", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]},
            {"role": "user", "content": "turn2"},
        ]
        ids_a = self.svc.encode_prompt(msgs_a, None, {})
        self.assertGreater(len(self.svc._msg_prefix_cache), 0)
        # Second call with mutated cache_control must produce identical tokens and reuse the cached prefix entry
        before_keys = set(self.svc._msg_prefix_cache.keys())
        ids_b = self.svc.encode_prompt(msgs_b, None, {})
        after_keys = set(self.svc._msg_prefix_cache.keys())
        self.assertEqual(ids_a, ids_b)
        self.assertEqual(before_keys, after_keys)

    def test_msg_prefix_cache_p1_2_tool_order_lock_orjson_and_p2_1_hint(self):
        # P1-2(a): Out-of-order parallel tool results after cached assistant(tool_calls)
        # must NEVER diverge from STRATA_MSG_PREFIX_CACHE=0 (Qwen4 tool-call reordering).
        qwen4_tpl_path = _TERM_DIR / "tests" / "data" / "qwen4" / "chat_template.jinja"
        if qwen4_tpl_path.is_file():
            q_svc = Service(self.engine, self.tok, ChatTemplate(qwen4_tpl_path))
            q_svc.family = "qwen4"
            msgs_turn1 = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "call two tools"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_A", "type": "function", "function": {"name": "fn_a", "arguments": {"x": 1}}},
                        {"id": "call_B", "type": "function", "function": {"name": "fn_b", "arguments": {"y": 2}}},
                    ],
                },
            ]
            msgs_turn2_ooo = msgs_turn1 + [
                {"role": "tool", "tool_call_id": "call_B", "content": "result_B"},
                {"role": "tool", "tool_call_id": "call_A", "content": "result_A"},
                {"role": "user", "content": "summarize"},
            ]
            with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0"}):
                ref_ids = q_svc.encode_prompt(msgs_turn2_ooo, None, {"reasoning_effort": "xhigh"})
            with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "2"}):
                # Warm cache up to assistant(tool_calls)
                _ = q_svc.encode_prompt(msgs_turn1, None, {"reasoning_effort": "xhigh"})
                cached_ids = q_svc.encode_prompt(msgs_turn2_ooo, None, {"reasoning_effort": "xhigh"})
            self.assertEqual(cached_ids, ref_ids)

        # P1-2(b): Concurrent _dummy_prefix_cache reads/writes with distinct extra_kw must not raise.
        errors: list[BaseException] = []

        def _worker(tid: int):
            try:
                for step in range(20):
                    msgs = [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": f"base-{tid}"},
                    ]
                    kw = {"reasoning_effort": "medium" if (tid + step) % 2 else "low"}
                    self.svc.encode_prompt(msgs, None, kw)
                    self.svc.encode_prompt(msgs + [{"role": "user", "content": f"follow-{step}"}], None, kw)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=15.0)
        self.assertEqual(errors, [])

        # P1-2(c): Non-string dict key in tools triggers orjson TypeError -> graceful json.dumps fallback.
        bad_key_tools = [{"type": "function", "function": {"name": "t", "parameters": {1: "int_key"}}}]
        ids_int = self.svc.encode_prompt(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            bad_key_tools,
            {},
        )
        self.assertGreater(len(ids_int), 0)

        # P2-1: STRATA_FAST_PROMPT_PREP=1 populates _prep_hint_tls.hint on BOTH cache hit AND hit-on-hit!
        with mock.patch.dict(os.environ, {"STRATA_FAST_PROMPT_PREP": "1", "STRATA_MSG_PREFIX_CACHE": "2"}):
            p_svc = Service(self.engine, self.tok, TEMPLATE)
            m1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "turn 1"}]
            m2 = m1 + [{"role": "assistant", "content": "ok 1"}, {"role": "user", "content": "turn 2"}]
            m3 = m2 + [{"role": "assistant", "content": "ok 2"}, {"role": "user", "content": "turn 3"}]
            out1 = p_svc.encode_prompt(m1, None, {})
            h1 = p_svc.pop_prepared_hint(len(out1))
            self.assertIsNotNone(h1)
            out2 = p_svc.encode_prompt(m2, None, {})
            h2 = p_svc.pop_prepared_hint(len(out2))
            self.assertIsNotNone(h2)
            self.assertEqual(h2[3], len(out2))
            out3 = p_svc.encode_prompt(m3, None, {})
            h3 = p_svc.pop_prepared_hint(len(out3))
            self.assertIsNotNone(h3)
            self.assertEqual(h3[3], len(out3))
            with mock.patch.dict(os.environ, {"STRATA_MSG_PREFIX_CACHE": "0"}):
                ref3 = p_svc.encode_prompt(m3, None, {})
            self.assertEqual(out3, ref3)


if __name__ == "__main__":
    unittest.main()
