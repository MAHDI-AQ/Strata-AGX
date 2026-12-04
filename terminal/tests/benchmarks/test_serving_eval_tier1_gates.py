"""Unit and mock-SSE integration tests for Wave 2 Tier 1 HTTP/SSE serving gates:
- terminal/benchmarks/serving_eval/agx_gateway_contract_gate.py
- terminal/benchmarks/serving_eval/agx_scheduler_fairness_gate.py
- terminal/benchmarks/serving_eval/agx_suite_a_plusplus.py
"""
from __future__ import annotations

import http.server
import json
import re
import socketserver
import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.serving_eval import (
    agx_gateway_contract_gate as contract_gate,
    agx_scheduler_fairness_gate as fairness_gate,
    agx_stateful_goodput_sweep as goodput_sweep,
    agx_suite_a_plusplus as suite_app,
)

ANCHOR_RE = re.compile(r"\b(?:ANCHOR_FAIR_[A-Za-z0-9_-]+|NEUTRAL_TAG_[0-9]+_[0-9]+)\b")


class _MockGatewayState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.metered_usage_rows = 0
        self.pending_slots = 0
        self.seen_auth_styles: set[str] = set()
        self.warm_sessions_seen: dict[str, int] = {}
        self.emit_banned_token = False
        self.disable_server_latex_repair = False

    def record_usage(self) -> None:
        with self.lock:
            self.metered_usage_rows += 1


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


def _make_handler(state: _MockGatewayState):
    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _send_sse(self, events: list[str]) -> None:
            raw = "".join(events).encode("utf-8")
            # Emit genuine HTTP/1.1 Transfer-Encoding: chunked frames split mid-JSON (17-byte slices)
            # so any raw resp.fp.readline() caller immediately crashes while resp.readline() de-chunks cleanly!
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            step = 17
            for off in range(0, len(raw), step):
                piece = raw[off : off + step]
                self.wfile.write(f"{len(piece):x}\r\n".encode("ascii") + piece + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "invalid json"})
                return

            if self.headers.get("x-api-key"):
                with state.lock:
                    state.seen_auth_styles.add("x-api-key")
            if self.headers.get("Authorization", "").startswith("Bearer "):
                with state.lock:
                    state.seen_auth_styles.add("bearer")

            path = self.path.rstrip("/")

            # Enforce anthropic-version header on ALL /v1/messages* routes (including Bearer count_tokens)
            if path in ("/v1/messages", "/v1/messages/count_tokens"):
                if self.headers.get("anthropic-version") != "2023-06-01":
                    self._send_json(400, {"error": "missing anthropic-version header"})
                    return

            # 1. /v1/messages/count_tokens (unmetered, 0 leaked pending slots)
            if path == "/v1/messages/count_tokens":
                msgs = body.get("messages")
                if not isinstance(msgs, list) or not msgs:
                    self._send_json(400, {"error": "messages required"})
                    return
                self._send_json(200, {"input_tokens": 28})
                return

            # Enforce #256 & #279 wire purity: /v1/messages rejects OpenAI response_format, and non-chat routes reject stream_options
            if path == "/v1/messages" and "response_format" in body:
                self._send_json(400, {"error": "response_format forbidden on /v1/messages; use output_config.format"})
                return
            if path in ("/v1/messages", "/v1/responses") and "stream_options" in body:
                self._send_json(400, {"error": "stream_options forbidden on non-chat route"})
                return

            # 2. /v1/chat/completions
            if path == "/v1/chat/completions":
                msgs = body.get("messages")
                if not isinstance(msgs, list) or not msgs:
                    self._send_json(400, {"error": "messages must be non-empty list"})
                    return
                last_txt = str(msgs[-1].get("content", ""))
                all_txt = " ".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
                sid = self.headers.get("X-Session-ID", "")
                if sid:
                    with state.lock:
                        state.warm_sessions_seen[sid] = state.warm_sessions_seen.get(sid, 0) + 1

                is_stream = bool(body.get("stream", False))
                max_toks = int(body.get("max_tokens", 32))
                nothink = bool((body.get("chat_template_kwargs") or {}).get("enable_thinking") is False)
                state.record_usage()

                # Truncated unclosed <think>
                if "[SIMULATE_TRUNCATED_THINK]" in last_txt:
                    if is_stream:
                        self._send_sse(
                            [
                                ": ping\n\n",
                                'data: {"choices":[{"delta":{"reasoning_content":"step 1 Let us derive"},"finish_reason":null}]}\n\n',
                                'data: {"choices":[{"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":16,"completion_tokens":8}}\n\n',
                                "data: [DONE]\n\n",
                            ]
                        )
                    else:
                        self._send_json(
                            200,
                            {
                                "choices": [
                                    {
                                        "message": {"role": "assistant", "content": "<think>step 1 unfinished"},
                                        "finish_reason": "length",
                                    }
                                ],
                                "usage": {"prompt_tokens": 16, "completion_tokens": 8},
                            },
                        )
                    return

                # Tool calls
                if body.get("tools"):
                    if is_stream:
                        self._send_sse(
                            [
                                ": ping\n\n",
                                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"get_weather","arguments":"{\\"city\\":\\"Riyadh\\","}}]}}]}\n\n',
                                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"unit\\":\\"celsius\\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":20,"completion_tokens":12}}\n\n',
                                "data: [DONE]\n\n",
                            ]
                        )
                    else:
                        self._send_json(
                            200,
                            {
                                "choices": [
                                    {
                                        "message": {
                                            "role": "assistant",
                                            "content": "",
                                            "tool_calls": [
                                                {
                                                    "function": {
                                                        "name": "get_weather",
                                                        "arguments": '{"city":"Riyadh","unit":"celsius"}',
                                                    }
                                                }
                                            ],
                                        },
                                        "finish_reason": "tool_calls",
                                    }
                                ],
                                "usage": {"prompt_tokens": 20, "completion_tokens": 12},
                            },
                        )
                    return

                # Structured JSON with server-side opt-in repair_latex_escapes (\beta + \frac{1}{2})
                if body.get("response_format"):
                    rf = body["response_format"]
                    raw_latex_json = '{"expression": "\\alpha + \\beta + \\frac{1}{2}", "value": 0.5}'
                    out_json = (
                        contract_gate.repair_latex_escapes(raw_latex_json)
                        if (rf.get("repair_latex_escapes") is True and not state.disable_server_latex_repair)
                        else raw_latex_json
                    )
                    self._send_json(
                        200,
                        {
                            "choices": [
                                {
                                    "message": {"role": "assistant", "content": f"<think>ok</think>{out_json}"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 24, "completion_tokens": 18},
                        },
                    )
                    return

                # Fairness SSE stream (echo session's own ANCHOR_FAIR_<sid> only!)
                found_anchors = ANCHOR_RE.findall(all_txt)
                if found_anchors and is_stream:
                    time.sleep(0.015)
                    own_anchor = found_anchors[0]
                    n_emit = max(4, min(16, max_toks))
                    sse_lines = [": ping\n\n"]
                    sse_lines.append(
                        f'data: {{"choices":[{{"delta":{{"content":"ACK {own_anchor}"}},"finish_reason":null}}]}}\n\n'
                    )
                    for i in range(n_emit - 1):
                        sse_lines.append(
                            f'data: {{"choices":[{{"delta":{{"content":" tok{i}"}},"finish_reason":null}}]}}\n\n'
                        )
                    sse_lines.append(
                        f'data: {{"choices":[{{"delta":{{}},"finish_reason":"length"}}],"usage":{{"prompt_tokens":64,"completion_tokens":{n_emit}}}}}\n\n'
                    )
                    sse_lines.append("data: [DONE]\n\n")
                    self._send_sse(sse_lines)
                    return

                # Enforce #286 V-1: live --batch 8 allows logprobs ONLY for max_tokens == 1!
                if body.get("logprobs"):
                    if max_toks != 1:
                        self._send_json(
                            400,
                            {"error": 'logprobs is available with "parallel" (batch slots) only for max_tokens 1'},
                        )
                        return
                    reply_txt = "2"
                    if state.emit_banned_token and body.get("logit_bias"):
                        reply_txt = "FORBIDDEN_TOKEN_XYZ"
                    lp_items = [
                        {
                            "token": reply_txt,
                            "token_id": 151643 if reply_txt == "FORBIDDEN_TOKEN_XYZ" else 1000,
                            "logprob": -0.05,
                            "top_logprobs": [
                                {"token": "2", "token_id": 1000, "logprob": -0.05},
                                {"token": "3", "token_id": 2000, "logprob": -3.50},
                                {"token": "FORBIDDEN_TOKEN_XYZ", "token_id": 151643, "logprob": -100.0},
                            ],
                        }
                    ]
                    self._send_json(
                        200,
                        {
                            "choices": [
                                {
                                    "message": {"role": "assistant", "content": reply_txt},
                                    "finish_reason": "length",
                                    "logprobs": {"content": lp_items},
                                }
                            ],
                            "usage": {"prompt_tokens": 32, "completion_tokens": 1},
                        },
                    )
                    return

                # Default chat (streaming or JSON, respecting nothink + multilingual canary + P0-2 multi-token)
                if is_stream:
                    self._send_sse(
                        [
                            ": ping\n\n",
                            'data: {"choices":[{"delta":{"content":"READY"},"finish_reason":null}]}\n\n',
                            'data: {"choices":[{"delta":{"content":" OK."},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":4}}\n\n',
                            "data: [DONE]\n\n",
                        ]
                    )
                else:
                    if re.search(r"[\u0600-\u06FF]", last_txt):
                        content_txt = "التحقق الحتمي غير الفاقد للرموز يعمل بدقة كاملة دون أي تداخل بين الجلسات."
                    elif re.search(r"[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]", last_txt):
                        content_txt = "推测解码的无损贪婪验证已通过，多语言回退路径零乱码。"
                    else:
                        content_txt = "42 is the exact deterministic result across steps 2, 3, 5."
                    if state.emit_banned_token and body.get("logit_bias"):
                        content_txt += " FORBIDDEN_TOKEN_XYZ"
                    msg_obj: dict[str, Any] = {"role": "assistant", "content": content_txt}
                    if not nothink:
                        msg_obj["reasoning_content"] = "brief check"
                    self._send_json(
                        200,
                        {
                            "choices": [{"message": msg_obj, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 12, "completion_tokens": 6},
                        },
                    )
                return

            # 3. /v1/messages
            if path == "/v1/messages":
                msgs = body.get("messages")
                max_toks = int(body.get("max_tokens", 0))
                if not isinstance(msgs, list) or not msgs or max_toks <= 0:
                    self._send_json(400, {"error": "invalid /v1/messages payload"})
                    return
                last_txt = str(msgs[-1].get("content", ""))
                is_stream = bool(body.get("stream", False))
                thinking_disabled = (body.get("thinking") or {}).get("type") == "disabled"
                state.record_usage()

                if "[SIMULATE_TRUNCATED_THINK]" in last_txt:
                    self._send_sse(
                        [
                            ": ping\n\n",
                            'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":18}}}\n\n',
                            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"unfinished proof"}}\n\n',
                            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":8}}\n\n',
                            'event: message_stop\ndata: {"type":"message_stop"}\n\n',
                        ]
                    )
                    return

                # Enforce #286 V-2: native Strata /v1/messages only reads output_config.effort, NOT output_config.format
                if "format" in (body.get("output_config") or {}):
                    self._send_json(400, {"error": "output_config.format unsupported on native Strata /v1/messages; use forced tool schema"})
                    return

                if body.get("tools"):
                    req_tname = str((body.get("tool_choice") or {}).get("name") or body["tools"][0].get("name", ""))
                    if req_tname == "math_result":
                        self._send_json(
                            200,
                            {
                                "content": [
                                    {
                                        "type": "tool_use",
                                        "id": "tu_math_1",
                                        "name": "math_result",
                                        "input": {"expression": r"\alpha + \beta + \frac{1}{2}", "value": 0.5},
                                    }
                                ],
                                "stop_reason": "tool_use",
                                "usage": {"input_tokens": 20, "output_tokens": 16},
                            },
                        )
                        return
                    self._send_sse(
                        [
                            ": ping\n\n",
                            'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":22}}}\n\n',
                            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tu_1","name":"get_weather"}}\n\n',
                            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"city\\":\\"Riyadh\\",\\"unit\\":\\"celsius\\"}"}}\n\n',
                            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":14}}\n\n',
                            'event: message_stop\ndata: {"type":"message_stop"}\n\n',
                        ]
                    )
                    return

                if is_stream:
                    self._send_sse(
                        [
                            ": ping\n\n",
                            'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":14}}}\n\n',
                            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"2+2=4"}}\n\n',
                            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"The sum is 4."}}\n\n',
                            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":10}}\n\n',
                            'event: message_stop\ndata: {"type":"message_stop"}\n\n',
                        ]
                    )
                else:
                    blocks: list[dict[str, Any]] = []
                    if not thinking_disabled:
                        blocks.append({"type": "thinking", "thinking": "quick check"})
                    blocks.append({"type": "text", "text": "42"})
                    self._send_json(
                        200,
                        {
                            "content": blocks,
                            "stop_reason": "end_turn",
                            "usage": {"input_tokens": 14, "output_tokens": 8},
                        },
                    )
                return

            # 4. /v1/responses
            if path == "/v1/responses":
                inp = body.get("input")
                if not inp:
                    self._send_json(400, {"error": "input required"})
                    return
                inp_txt = str(inp)
                is_stream = bool(body.get("stream", False))
                state.record_usage()

                if "[SIMULATE_TRUNCATED_THINK]" in inp_txt:
                    self._send_sse(
                        [
                            ": ping\n\n",
                            'event: response.reasoning_summary_text.delta\ndata: {"type":"response.reasoning_summary_text.delta","delta":"partial thought"}\n\n',
                            'event: response.incomplete\ndata: {"type":"response.incomplete","response":{"status":"incomplete","usage":{"input_tokens":15,"output_tokens":8},"output":[]}}\n\n',
                        ]
                    )
                    return

                if body.get("tools"):
                    self._send_sse(
                        [
                            ": ping\n\n",
                            'event: response.output_item.added\ndata: {"type":"response.output_item.added","item":{"id":"fc_1","type":"function_call","name":"get_weather","arguments":""}}\n\n',
                            'event: response.function_call_arguments.delta\ndata: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\\"city\\":\\"Riyadh\\",\\"unit\\":\\"celsius\\"}"}\n\n',
                            'event: response.completed\ndata: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":19,"output_tokens":12},"output":[{"id":"fc_1","type":"function_call","name":"get_weather","arguments":"{\\"city\\":\\"Riyadh\\",\\"unit\\":\\"celsius\\"}"}]}}\n\n',
                        ]
                    )
                    return

                if body.get("text"):
                    fmt = (body["text"] or {}).get("format") or {}
                    raw_latex_json = '{"expression": "\\alpha + \\beta + \\frac{1}{2}", "value": 0.5}'
                    out_json = (
                        contract_gate.repair_latex_escapes(raw_latex_json)
                        if (fmt.get("repair_latex_escapes") is True and not state.disable_server_latex_repair)
                        else raw_latex_json
                    )
                    self._send_json(
                        200,
                        {
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "content": [{"type": "output_text", "text": out_json}],
                                }
                            ],
                            "usage": {"input_tokens": 21, "output_tokens": 15},
                        },
                    )
                    return

                if is_stream:
                    self._send_sse(
                        [
                            ": ping\n\n",
                            'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"STATUS_OK"}\n\n',
                            'event: response.completed\ndata: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":10,"output_tokens":4},"output":[]}}\n\n',
                        ]
                    )
                else:
                    self._send_json(
                        200,
                        {
                            "status": "completed",
                            "output": [{"type": "message", "content": [{"type": "output_text", "text": "STATUS_OK"}]}],
                            "usage": {"input_tokens": 10, "output_tokens": 4},
                        },
                    )
                return

            self._send_json(404, {"error": f"unhandled path {path}"})

    return _Handler


class TestServingEvalTier1Gates(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.state = _MockGatewayState()
        cls.server = _ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(cls.state))
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}/v1"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_1_gateway_contract_gate_full_pass_and_adversarial_guards(self) -> None:
        receipt = contract_gate.run_gateway_contract_suite(
            self.base_url,
            "default",
            api_key="test-token-safe",
            usage_row_counter=lambda: self.state.metered_usage_rows,
            pending_slots_probe=lambda: self.state.pending_slots,
        )
        self.assertEqual(receipt["schema_version"], "agx-eval-receipt/v1")
        self.assertEqual(receipt["verdict"], "PASS", msg=json.dumps(receipt["metrics"], indent=2))
        self.assertEqual(self.state.seen_auth_styles, {"bearer", "x-api-key"})
        self.assertEqual(receipt["metrics"]["dropped_usage_rows"], 0)
        self.assertEqual(receipt["metrics"]["banned_token_emissions"], 0)

        # Adversarial 1: SSE : ping comments must NEVER reset stall timer
        fake_clock = [0.0]

        def _advancing_pings():
            for _ in range(5):
                fake_clock[0] += 5.0
                yield b": ping\n"
                yield b"\n"

        with self.assertRaises(TimeoutError):
            contract_gate.parse_multiformat_sse_lines(
                "messages",
                _advancing_pings(),
                t0=0.0,
                stall_timeout_s=12.0,
                clock_fn=lambda: fake_clock[0],
            )

        # Adversarial 2: repair_latex_escapes repairs \beta, \frac, \nabla, \theta while keeping \n, \t, \", \\
        raw_js = '{"eq": "\\beta + \\frac{1}{2} + \\nabla \\theta", "tab": "col1\\ttable\\nline2", "already": "\\\\beta"}'
        repaired = contract_gate.repair_latex_escapes(raw_js)
        decoded = json.loads(repaired)
        self.assertEqual(decoded["eq"], r"\beta + \frac{1}{2} + \nabla \theta")
        self.assertEqual(decoded["tab"], "col1\ttable\nline2")
        self.assertEqual(decoded["already"], r"\beta")

        # Adversarial 3: Leaked banned token fails P0-2 check; dropped usage row fails accounting check
        self.state.emit_banned_token = True
        try:
            bad_lb = contract_gate.run_gateway_contract_suite(self.base_url, "default", api_key="k")
            self.assertEqual(bad_lb["verdict"], "FAIL")
            self.assertFalse(bad_lb["metrics"]["checks"]["p02_logit_bias_presence_logprobs_active"])
        finally:
            self.state.emit_banned_token = False

        bad_usage = contract_gate.run_gateway_contract_suite(
            self.base_url,
            "default",
            api_key="k",
            usage_row_counter=lambda: 0,  # Simulates dropped ModelUsageDetails rows
        )
        self.assertEqual(bad_usage["verdict"], "FAIL")
        self.assertFalse(bad_usage["metrics"]["checks"]["zero_dropped_usage_rows"])

        # Adversarial 4: Unprobed usage_row_counter / pending_slots_probe NEVER fabricate exact match
        unprobed = contract_gate.run_gateway_contract_suite(self.base_url, "default", api_key="k")
        self.assertEqual(unprobed["verdict"], "PASS")
        self.assertFalse(unprobed["metrics"]["usage_row_probe_attached"])
        self.assertIsNone(unprobed["metrics"]["observed_usage_rows_delta"])
        self.assertIsNone(unprobed["metrics"]["dropped_usage_rows"])
        self.assertFalse(unprobed["metrics"]["pending_slots_probe_attached"])
        self.assertIsNone(unprobed["metrics"]["leaked_pending_slots"])

        # Adversarial 5: Broken server LaTeX JSON is NOT masked by client-side repair (#279 T1-B)
        self.state.disable_server_latex_repair = True
        try:
            broken_srv = contract_gate.run_gateway_contract_suite(self.base_url, "default", api_key="k")
            self.assertEqual(broken_srv["verdict"], "FAIL")
            self.assertFalse(broken_srv["metrics"]["checks"]["structured_json_and_latex_repair_valid"])
        finally:
            self.state.disable_server_latex_repair = False

        # Raw engine port :8096 permanently banned
        with self.assertRaises(ValueError):
            contract_gate.run_gateway_contract_suite("http://127.0.0.1:8096/v1", "default")

    def test_2_scheduler_fairness_gate_jains_pooled_itl_and_session_isolation(self) -> None:
        # Exact Jain's Fairness Index unit checks
        self.assertAlmostEqual(fairness_gate.compute_jains_fairness_index([50.0] * 8), 1.0, places=6)
        self.assertAlmostEqual(
            fairness_gate.compute_jains_fairness_index([100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            0.125,
            places=6,
        )
        self.assertEqual(fairness_gate.compute_jains_fairness_index([-1.0, 5.0]), 0.0)
        self.assertEqual(fairness_gate.compute_jains_fairness_index([]), 0.0)

        receipt = fairness_gate.run_scheduler_fairness_gate(
            self.base_url,
            "default",
            api_key="test-key",
            prompt_scale=0.001,
            rounds_per_slot=2,
            short_max_tokens=12,
            heavy_max_tokens=12,
            min_mpd_tok_s=10.0,
        )
        self.assertEqual(receipt["schema_version"], "agx-eval-receipt/v1")
        self.assertEqual(receipt["verdict"], "PASS", msg=json.dumps(receipt["metrics"], indent=2))
        self.assertGreaterEqual(receipt["metrics"]["jains_fairness_homogeneous_8slot"], 0.90)
        self.assertGreaterEqual(receipt["metrics"]["jains_fairness_mixed_short"], 0.85)
        self.assertGreater(receipt["metrics"]["sd_homogeneous_tok_s"], 10.0)
        self.assertGreater(receipt["metrics"]["mpd_tok_s"], 10.0)
        self.assertEqual(receipt["metrics"]["cross_session_leaks"], 0)
        self.assertEqual(receipt["metrics"]["starved_requests"], 0)
        self.assertEqual(receipt["metrics"]["canary_anchor_recall_rate"], 1.0)
        # Heavy sessions must have received cold seed + warm delta + canary recall (>= 4 turns)
        self.assertGreaterEqual(self.state.warm_sessions_seen.get("fair-heavy-0", 0), 4)

        # Carry-over #279/#280: prove agx_stateful_goodput_sweep._send_live_sse_request also de-chunks 17-byte mid-JSON SSE
        gp_req = goodput_sweep.ScheduledRequest(
            req_id="chunked-gp-1",
            arrival_offset_s=0.0,
            session_id="gp-chunked-0",
            neutral_tag="NEUTRAL_TAG_0_1",
            context_tokens=128,
            delta_tokens=32,
            is_warm=False,
            max_tokens=8,
            ignore_eos=False,
        )
        gp_out = goodput_sweep._send_live_sse_request(self.base_url, "default", "test-key", gp_req)
        self.assertEqual(gp_out.status_code, 200)
        self.assertTrue(gp_out.recalled_tag)
        self.assertFalse(gp_out.cross_agent_leak)

        # Adversarial: cross-session anchor leak, empty hard_invariants={}, & ttft_ms==0.0 check
        clean_zero_ttft = fairness_gate.FairnessTurnOutcome(
            req_id="ok-0",
            session_id="fair-short-0",
            anchor_tag="ANCHOR_FAIR_fair-short-0",
            role_group="short_mixed",
            status_code=200,
            ttft_ms=0.0,  # Must NOT fall back to total_ms=20000.0ms!
            total_ms=20000.0,
            completion_tokens=100,
            itl_samples_ms=(2.0, 2.5, 3.0),
            ignore_eos=True,
            recalled_own_anchor=True,
            cross_session_leak=False,
        )
        scored_zero_ttft = fairness_gate.score_scheduler_fairness(
            homo_outcomes=[clean_zero_ttft],
            homo_window_s=0.1,
            short_solo_outcomes=[clean_zero_ttft],
            short_mixed_outcomes=[clean_zero_ttft],
            heavy_mixed_outcomes=[clean_zero_ttft],
            mixed_window_s=0.1,
            canary_recall_outcomes=[clean_zero_ttft],
            submitted_total=5,
            min_mpd_tok_s=1.0,
        )
        self.assertTrue(scored_zero_ttft["checks"]["max_interactive_wait_le_15s"])
        self.assertEqual(scored_zero_ttft["metrics"]["max_interactive_wait_s"], 0.0)

        # Explicit empty hard_invariants={} MUST fail closed (#276 Fix 2)
        scored_empty_inv = fairness_gate.score_scheduler_fairness(
            homo_outcomes=[clean_zero_ttft],
            homo_window_s=0.1,
            short_solo_outcomes=[clean_zero_ttft],
            short_mixed_outcomes=[clean_zero_ttft],
            heavy_mixed_outcomes=[clean_zero_ttft],
            mixed_window_s=0.1,
            canary_recall_outcomes=[clean_zero_ttft],
            submitted_total=5,
            min_mpd_tok_s=1.0,
            hard_invariants={},
        )
        self.assertEqual(scored_empty_inv["verdict"], "FAIL")
        self.assertFalse(scored_empty_inv["checks"]["hard_safety_invariants_zero"])

        leaked_outcome = fairness_gate.FairnessTurnOutcome(
            req_id="leak-1",
            session_id="fair-short-0",
            anchor_tag="ANCHOR_FAIR_fair-short-0",
            role_group="short_mixed",
            status_code=200,
            ttft_ms=15.0,
            total_ms=40.0,
            completion_tokens=12,
            itl_samples_ms=(2.0, 2.5, 3.0),
            ignore_eos=True,
            recalled_own_anchor=True,
            cross_session_leak=True,
        )
        scored_leak = fairness_gate.score_scheduler_fairness(
            homo_outcomes=[leaked_outcome],
            homo_window_s=0.1,
            short_solo_outcomes=[leaked_outcome],
            short_mixed_outcomes=[leaked_outcome],
            heavy_mixed_outcomes=[leaked_outcome],
            canary_recall_outcomes=[leaked_outcome],
            submitted_total=5,
            min_mpd_tok_s=1.0,
        )
        self.assertEqual(scored_leak["verdict"], "FAIL")
        self.assertFalse(scored_leak["checks"]["zero_cross_session_leaks"])
        self.assertFalse(scored_leak["checks"]["hard_safety_invariants_zero"])

    def test_3_suite_a_plusplus_live_mock_and_1000_token_bucket_law(self) -> None:
        fixture_alpha = {
            "en_cand": [0.74, 0.76, 0.75, 0.73],
            "en_ref": [0.74, 0.75, 0.75, 0.74],
            "ar_cand": [0.68, 0.70, 0.69, 0.68],
            "ar_ref": [0.69, 0.70, 0.68, 0.69],
            "cjk_cand": [0.18, 0.16, 0.15, 0.19],
        }
        # Anti-vibe checks (#277 T1-2): missing alpha_telemetry or prod self-comparison raises ValueError
        with self.assertRaises(ValueError):
            suite_app.run_suite_a_plusplus_live(self.base_url, "default", allow_small_n_mock=True, alpha_telemetry=None)
        with self.assertRaises(ValueError):
            suite_app.run_suite_a_plusplus_live(
                self.base_url, "default", allow_small_n_mock=False, alpha_telemetry=fixture_alpha
            )
        with self.assertRaises(ValueError):
            suite_app.run_suite_a_plusplus_live(
                self.base_url,
                "default",
                ref_base_url=self.base_url,
                allow_small_n_mock=False,
                alpha_telemetry=fixture_alpha,
            )

        # 1. Live mock E2E run (opt-in allow_small_n_mock=True + explicit fixture_alpha)
        receipt = suite_app.run_suite_a_plusplus_live(
            self.base_url,
            "default",
            api_key="test-key",
            allow_small_n_mock=True,
            prompt_scale=0.001,
            tokens_per_task=6,
            alpha_telemetry=fixture_alpha,
        )
        self.assertEqual(receipt["schema_version"], "agx-eval-receipt/v1")
        self.assertEqual(receipt["verdict"], "PASS", msg=json.dumps(receipt["metrics"], indent=2))
        self.assertEqual(receipt["regime"]["tasks_count"], 24)
        self.assertEqual(receipt["metrics"]["nonfinite_count"], 0)
        self.assertEqual(receipt["metrics"]["garble_hits"], 0)
        self.assertIsNone(receipt["metrics"]["env_off_kl_mean"])
        self.assertGreaterEqual(receipt["metrics"]["batch_1_vs_8_top1"], 0.995)

        # 2. Production sample-size law (#254) + env_off_pairs None vs [] vs valid (#276 Fix 3)
        tok_ok = {
            "token": "x",
            "logprob": -0.05,
            "top_logprobs": [{"token": "x", "logprob": -0.05}, {"token": "y", "logprob": -3.5}],
        }
        small_buckets = {f"{d}__{lb}": [(tok_ok, tok_ok)] * 50 for d in suite_app.DOMAINS for lb in suite_app.LENGTH_BUCKETS}
        prod_under = suite_app.evaluate_phase_b_bucket_logprobs(small_buckets, allow_small_n_mock=False)
        self.assertFalse(prod_under["checks"]["bucket_sample_size_ge_floor"])
        self.assertEqual(len(prod_under["undersized_buckets"]), 20)

        # Full N = 1,000 per bucket across all 20 (domain, length) buckets -> PASS with BH-FDR 0 rejections
        full_buckets = {
            f"{d}__{lb}": [(tok_ok, tok_ok)] * 1000 for d in suite_app.DOMAINS for lb in suite_app.LENGTH_BUCKETS
        }
        prod_full = suite_app.evaluate_phase_b_bucket_logprobs(full_buckets, allow_small_n_mock=False)
        self.assertTrue(all(prod_full["checks"].values()), msg=json.dumps(prod_full["checks"], indent=2))
        self.assertFalse(prod_full["env_off_kl_checked"])
        self.assertIsNone(prod_full["env_off_kl_mean"])
        self.assertNotIn("env_off_kl_le_1e_5", prod_full["checks"])
        self.assertEqual(prod_full["fdr_rejected_buckets"], [])

        # Explicit empty env_off_pairs=[] MUST fail closed (#276 Fix 3)
        prod_empty_eo = suite_app.evaluate_phase_b_bucket_logprobs(
            full_buckets, env_off_pairs=[], allow_small_n_mock=False
        )
        self.assertTrue(prod_empty_eo["env_off_kl_checked"])
        self.assertFalse(prod_empty_eo["checks"]["env_off_kl_le_1e_5"])

        # Explicit non-empty env_off_pairs=[(tok_ok, tok_ok)] -> PASS
        prod_valid_eo = suite_app.evaluate_phase_b_bucket_logprobs(
            full_buckets, env_off_pairs=[(tok_ok, tok_ok)] * 64, allow_small_n_mock=False
        )
        self.assertTrue(prod_valid_eo["env_off_kl_checked"])
        self.assertTrue(prod_valid_eo["checks"]["env_off_kl_le_1e_5"])
        self.assertEqual(prod_valid_eo["env_off_kl_mean"], 0.0)

        # 3. MTP multilingual canary adversarial checks (\ufffd garble & alpha > 0.02 drop fail closed)
        bad_mtp = suite_app.evaluate_mtp_multilingual_canary(
            en_pairs=[("ok en", "ok en")],
            ar_pairs=[("نص سليم", "نص سليم")],
            cjk_pairs=[("正常中文", "乱码\ufffd")],
            en_alpha_cand=[0.60, 0.61, 0.59, 0.60],
            en_alpha_ref=[0.75, 0.76, 0.74, 0.75],
            ar_alpha_cand=[0.70, 0.70, 0.70, 0.70],
            ar_alpha_ref=[0.70, 0.70, 0.70, 0.70],
            cjk_alpha_cand=[0.15, 0.16, 0.14, 0.15],
        )
        self.assertFalse(bad_mtp["checks"]["cjk_fallback_greedy_lossless_100pct"])
        self.assertFalse(bad_mtp["checks"]["zero_unicode_garble_or_replacement_char"])
        self.assertFalse(bad_mtp["checks"]["en_alpha_non_inferior_m002"])
        # Exact tie on AR (0.70 vs 0.70, N=4) must PASS the dual non-inferiority gate!
        self.assertTrue(bad_mtp["checks"]["ar_alpha_non_inferior_m002"])


if __name__ == "__main__":
    unittest.main()
