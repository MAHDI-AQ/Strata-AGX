"""Offline unit tests for tools/agx_team_proxy.py using a mock OpenAI HTTP server."""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import agx_team_proxy as proxy  # noqa: E402


class MockUpstreamState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.auth_headers: list[str] = []
        self.fail_on_calls: set[int] = set()
        self.fail_r2_on_contains: list[str] = []
        self.fail_all_r2 = False
        self.call_count = 0
        self.models = [{"id": "demo-model", "object": "model", "owned_by": "local"}]
        self.r1_answers: list[str] = [
            "<think>draft zero reasoning</think>Step by step.\nFINAL_ANSWER: 42",
            "<think>draft one reasoning</think>Alternative check.\nFINAL_ANSWER: 42",
            "<think>draft two reasoning</think>Trap missed.\nFINAL_ANSWER: 99",
        ]
        self.r2_answers: dict[str, str] = {}
        self.default_r2_answer = "DECISION: KEPT\nVerified solution.\nFINAL_ANSWER: 42"
        self.passthrough_answer = "direct-passthrough-ok"
        self.active_r1 = 0
        self.max_concurrent_r1 = 0

    def reset(self) -> None:
        with self.lock:
            self.requests.clear()
            self.auth_headers.clear()
            self.fail_on_calls.clear()
            self.fail_r2_on_contains.clear()
            self.fail_all_r2 = False
            self.call_count = 0
            self.r2_answers.clear()
            self.active_r1 = 0
            self.max_concurrent_r1 = 0


def _start_mock_upstream(state: MockUpstreamState) -> tuple[ThreadingHTTPServer, str]:
    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            with state.lock:
                state.auth_headers.append(self.headers.get("Authorization", ""))
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(200, {"object": "list", "data": state.models})
                return
            self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": "not found"}})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_text = ""
            for msg in reversed(body.get("messages", [])):
                if msg.get("role") == "user":
                    user_text = str(msg.get("content", ""))
                    break

            is_r2 = "[Round 2: Anonymous Peer Critique & Revised Solution]" in user_text
            is_r1 = "[Cognitive Lens:" in user_text and not is_r2

            with state.lock:
                state.call_count += 1
                call_num = state.call_count
                state.requests.append(body)
                state.auth_headers.append(self.headers.get("Authorization", ""))
                should_fail = call_num in state.fail_on_calls
                if is_r2 and state.fail_all_r2:
                    should_fail = True
                if is_r2 and any(tok in user_text for tok in state.fail_r2_on_contains):
                    should_fail = True
                if is_r1:
                    state.active_r1 += 1
                    state.max_concurrent_r1 = max(state.max_concurrent_r1, state.active_r1)

            try:
                if is_r1:
                    time.sleep(0.05)
                if should_fail:
                    self._send_json(500, {"error": {"message": f"synthetic failure on call {call_num}"}})
                    return
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    chunk = {
                        "id": "mock-stream-1",
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": body.get("model"),
                        "choices": [{"index": 0, "delta": {"content": state.passthrough_answer}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                if is_r1:
                    if "First-Principles Formalizer" in user_text:
                        content = state.r1_answers[0]
                    elif "Edge-Case Skeptic" in user_text:
                        content = state.r1_answers[1]
                    else:
                        content = state.r1_answers[2]
                elif is_r2:
                    content = state.default_r2_answer
                    for marker, custom in state.r2_answers.items():
                        if marker in user_text:
                            content = custom
                            break
                else:
                    content = state.passthrough_answer

                self._send_json(
                    200,
                    {
                        "id": f"mock-{call_num}",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": body.get("model"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 40,
                            "total_tokens": 140,
                        },
                    },
                )
            finally:
                if is_r1:
                    with state.lock:
                        state.active_r1 -= 1

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    server.daemon_threads = True
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1"


def _start_proxy(upstream_url: str, *, default_team: bool = False, api_key_env: str = "AGX_TEST_API_KEY"):
    cfg = proxy.ProxyConfig(
        upstream_url=upstream_url,
        bind_host="127.0.0.1",
        bind_port=0,
        default_team=default_team,
        api_key_env=api_key_env,
        upstream_timeout_s=10.0,
        quiet=True,
    )
    server = proxy.create_server(cfg)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def _http_json(url: str, *, method: str = "GET", body: dict[str, Any] | None = None, headers: dict[str, str] | None = None):
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _http_text(url: str, *, body: dict[str, Any], headers: dict[str, str] | None = None):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")


@pytest.fixture()
def env_pair():
    state = MockUpstreamState()
    up_srv, up_url = _start_mock_upstream(state)
    px_srv, px_url = _start_proxy(up_url)
    try:
        yield state, up_url, px_url
    finally:
        px_srv.shutdown()
        px_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()


def test_health_and_models_alias(env_pair):
    state, up_url, px_url = env_pair
    status, health = _http_json(f"{px_url}/health")
    assert status == 200
    assert health["status"] == "ok"
    assert health["peers"] == 3
    assert health["rounds"] == 2
    assert health["upstream_url"] == up_url

    status, models = _http_json(f"{px_url}/v1/models")
    assert status == 200
    ids = [m["id"] for m in models["data"]]
    assert ids == ["demo-model", "demo-model-team3"]
    assert models["data"][1]["agx_team_alias_of"] == "demo-model"
    assert models["data"][1]["agx_team_peers"] == 3
    assert len(state.auth_headers) == 1


def test_team3_fanout_anonymization_and_consensus(env_pair):
    state, _up_url, px_url = env_pair
    status, resp = _http_json(
        f"{px_url}/v1/chat/completions",
        method="POST",
        body={
            "model": "demo-model-team3",
            "messages": [{"role": "user", "content": "What is 6 * 7?"}],
        },
    )
    assert status == 200
    assert resp["model"] == "demo-model-team3"
    assert len(state.requests) == 6
    assert state.max_concurrent_r1 >= 2

    # Ensure model suffix was stripped before calling upstream.
    assert all(req["model"] == "demo-model" for req in state.requests)

    # Verify Round 2 anonymization stripped `<think>` blocks and lens labels.
    r2_prompts = [
        req["messages"][-1]["content"]
        for req in state.requests
        if "[Round 2: Anonymous Peer Critique & Revised Solution]" in req["messages"][-1]["content"]
    ]
    assert len(r2_prompts) == 3
    for prompt in r2_prompts:
        assert "[Candidate X]" in prompt
        assert "[Candidate Y]" in prompt
        assert "<think>" not in prompt
        assert "First-Principles Formalizer" not in prompt
        assert "Edge-Case Skeptic" not in prompt
        assert "Executable-Verification Engineer" not in prompt

    meta = resp["agx_team"]
    assert meta["enabled"] is True
    assert meta["peers"] == 3
    assert meta["rounds"] == 2
    assert meta["rounds_completed"] == 2
    assert meta["peers_completed_r1"] == 3
    assert meta["peers_completed_r2"] == 3
    assert meta["total_prompt_tokens"] == 600
    assert meta["total_completion_tokens"] == 240
    assert meta["total_tokens"] == 840
    assert meta["wall_ms"] >= 0
    assert meta["agreement"] == "3-0"
    assert meta["degraded"] is False
    assert meta["warnings"] == []
    assert resp["usage"]["total_tokens"] == 840
    assert not resp["choices"][0]["message"]["content"].startswith("DECISION:")
    assert "FINAL_ANSWER: 42" in resp["choices"][0]["message"]["content"]


def test_header_trigger_and_sse_streaming(env_pair):
    state, _up_url, px_url = env_pair
    status, ctype, raw_sse = _http_text(
        f"{px_url}/v1/chat/completions",
        body={
            "model": "demo-model",
            "stream": True,
            "messages": [{"role": "user", "content": "Solve 6 * 7."}],
        },
        headers={"X-AGX-Team": "3"},
    )
    assert status == 200
    assert "text/event-stream" in ctype
    assert raw_sse.rstrip().endswith("data: [DONE]")
    assert len(state.requests) == 6

    chunks = []
    for line in raw_sse.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            chunks.append(json.loads(line[len("data: "):]))

    assembled = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in chunks
        if c.get("choices")
    )
    assert "FINAL_ANSWER: 42" in assembled
    last_chunk = chunks[-1]
    assert last_chunk["choices"][0]["finish_reason"] == "stop"
    assert last_chunk["agx_team"]["agreement"] == "3-0"
    assert last_chunk["agx_team"]["peers"] == 3


def test_passthrough_non_team_and_streaming(env_pair):
    state, _up_url, px_url = env_pair
    status, resp = _http_json(
        f"{px_url}/v1/chat/completions",
        method="POST",
        body={
            "model": "demo-model",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    assert status == 200
    assert len(state.requests) == 1
    assert resp["choices"][0]["message"]["content"] == state.passthrough_answer
    assert "agx_team" not in resp

    status, ctype, raw_sse = _http_text(
        f"{px_url}/v1/chat/completions",
        body={
            "model": "demo-model",
            "stream": True,
            "messages": [{"role": "user", "content": "Hello stream"}],
        },
    )
    assert status == 200
    assert "text/event-stream" in ctype
    assert state.passthrough_answer in raw_sse
    assert len(state.requests) == 2


def test_default_team_flag_and_override():
    state = MockUpstreamState()
    up_srv, up_url = _start_mock_upstream(state)
    px_srv, px_url = _start_proxy(up_url, default_team=True)
    try:
        status, resp = _http_json(
            f"{px_url}/v1/chat/completions",
            method="POST",
            body={"model": "demo-model", "messages": [{"role": "user", "content": "Compute"}]},
        )
        assert status == 200
        assert resp["agx_team"]["enabled"] is True
        assert len(state.requests) == 6

        state.reset()
        status, resp = _http_json(
            f"{px_url}/v1/chat/completions",
            method="POST",
            body={"model": "demo-model", "messages": [{"role": "user", "content": "Direct"}]},
            headers={"X-AGX-Team": "1"},
        )
        assert status == 200
        assert "agx_team" not in resp
        assert len(state.requests) == 1
    finally:
        px_srv.shutdown()
        px_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()


def test_partial_peer_failure_degrades_gracefully(env_pair):
    state, _up_url, px_url = env_pair
    # Fail 1 peer in Round 1 -> degrades to 2-peer mode.
    state.fail_on_calls = {1}
    status, resp = _http_json(
        f"{px_url}/v1/chat/completions",
        method="POST",
        body={"model": "demo-model-team3", "messages": [{"role": "user", "content": "Test 2-peer"}]},
    )
    assert status == 200
    meta = resp["agx_team"]
    assert meta["degraded"] is True
    assert meta["peers_completed_r1"] == 2
    assert meta["peers_completed_r2"] == 2
    assert meta["rounds_completed"] == 2
    assert meta["agreement"] == "2-0"
    assert len(meta["warnings"]) == 1

    # Fail 2 peers in Round 1 -> degrades to 1-peer fallback, skipping Round 2.
    state.reset()
    state.fail_on_calls = {1, 2}
    status, resp = _http_json(
        f"{px_url}/v1/chat/completions",
        method="POST",
        body={"model": "demo-model-team3", "messages": [{"role": "user", "content": "Test 1-peer"}]},
    )
    assert status == 200
    meta = resp["agx_team"]
    assert meta["degraded"] is True
    assert meta["peers_completed_r1"] == 1
    assert meta["peers_completed_r2"] == 0
    assert meta["rounds_completed"] == 1
    assert meta["agreement"] == "1-0"
    assert meta["selection_method"] == "single_peer_fallback"

    # Fail all Round 2 calls -> falls back cleanly to Round 1 drafts.
    state.reset()
    state.fail_all_r2 = True
    status, resp = _http_json(
        f"{px_url}/v1/chat/completions",
        method="POST",
        body={"model": "demo-model-team3", "messages": [{"role": "user", "content": "Test R2 fail"}]},
    )
    assert status == 200
    meta = resp["agx_team"]
    assert meta["degraded"] is True
    assert meta["peers_completed_r1"] == 3
    assert meta["peers_completed_r2"] == 0
    assert meta["rounds_completed"] == 1
    assert meta["agreement"] == "2-1"
    assert "FINAL_ANSWER: 42" in resp["choices"][0]["message"]["content"]

    # Fail all 3 Round 1 calls -> returns clean 502 error.
    state.reset()
    state.fail_on_calls = {1, 2, 3}
    req = urllib.request.Request(
        f"{px_url}/v1/chat/completions",
        data=json.dumps(
            {"model": "demo-model-team3", "messages": [{"role": "user", "content": "All fail"}]}
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req, timeout=15)
    assert exc_info.value.code == 502


def test_auth_forwarding_without_secret_leak(monkeypatch, env_pair):
    state, _up_url, px_url = env_pair
    fake_secret = "sk-synthetic-secret-token-987654"
    monkeypatch.setenv("AGX_TEST_API_KEY", fake_secret)

    # Env key used when caller omits Authorization header.
    status, resp = _http_json(f"{px_url}/v1/models")
    assert status == 200
    assert state.auth_headers[-1] == f"Bearer {fake_secret}"
    assert fake_secret not in json.dumps(resp)

    # Health endpoint never leaks key.
    status, health = _http_json(f"{px_url}/health")
    assert status == 200
    assert fake_secret not in json.dumps(health)

    # Incoming Authorization header takes precedence over env key.
    caller_tok = "sk-caller-override-111222"
    status, resp = _http_json(
        f"{px_url}/v1/chat/completions",
        method="POST",
        body={"model": "demo-model", "messages": [{"role": "user", "content": "Auth test"}]},
        headers={"Authorization": f"Bearer {caller_tok}"},
    )
    assert status == 200
    assert state.auth_headers[-1] == f"Bearer {caller_tok}"
    assert caller_tok not in json.dumps(resp)
    assert fake_secret not in json.dumps(resp)

    # Secret redaction helper scrubs both token and URL userinfo.
    scrubbed = proxy.redact_secret(f"error hitting https://user:pass@example.com with {fake_secret}", fake_secret)
    assert fake_secret not in scrubbed
    assert "user:pass" not in scrubbed
    assert "***" in scrubbed


def test_no_private_ips_or_real_secrets_in_shipped_files():
    repo_root = TOOLS_DIR.parent
    targets = [
        repo_root / "tools" / "agx_team_proxy.py",
        repo_root / "tools" / "test_agx_team_proxy.py",
        repo_root / "docs" / "TEAM-PROXY.md",
    ]
    private_lan_re = re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\b")
    win_user_re = re.compile(r"[A-Za-z]:\\Users\\[^\\\s]+")
    linux_home_re = re.compile(r"/" + r"home/[^/\s]+")
    for path in targets:
        assert path.exists(), f"Missing expected file: {path}"
        text = path.read_text(encoding="utf-8")
        assert not private_lan_re.search(text), f"Private LAN IP found in {path.name}"
        assert not win_user_re.search(text), f"Local Windows user path found in {path.name}"
        assert not linux_home_re.search(text), f"Local Linux home path found in {path.name}"
