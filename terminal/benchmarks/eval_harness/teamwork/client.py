"""Async OpenAI-compatible chat client for equal-peer teamwork benchmarks.

Enforces gateway-only routing, model-policy checks, TLS CA verification,
bounded per-request timeouts, and per-peer session isolation headers so
non-reversible recurrent/linear-attention tail states never bleed across
parallel peers sharing a root prompt cache prefix.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

_TERMINAL_ROOT = Path(__file__).resolve().parents[3]
if str(_TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_ROOT))

try:
    from benchmarks.eval_harness.dataset_loader import assert_no_banned_model_identifier
except ImportError:  # pragma: no cover - standalone fallback
    _FALLBACK_BANNED_MODEL_RE = re.compile(r"(claude|anthropic|sonnet|opus|haiku)", re.IGNORECASE)

    def assert_no_banned_model_identifier(model_name: str) -> str:
        cleaned = (model_name or "").strip()
        if not cleaned:
            raise ValueError("Model identifier must be non-empty")
        if _FALLBACK_BANNED_MODEL_RE.search(cleaned):
            raise ValueError(f"Model {cleaned!r} is disallowed by model policy")
        return cleaned


try:
    from benchmarks.serving_eval.agx_stateful_goodput_sweep import validate_gateway_base_url
except ImportError:  # pragma: no cover - standalone fallback
    _BANNED_RAW_ENGINE_PORTS = frozenset({8096})

    def validate_gateway_base_url(base_url: str, *, allow_isolated_test_port: bool = False) -> str:
        parsed = urllib.parse.urlsplit((base_url or "").strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid gateway base_url: {base_url!r}")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if port in _BANNED_RAW_ENGINE_PORTS:
            raise ValueError(
                f"Port {port} is a raw engine port and is blocked; route through the serving gateway"
            )
        if port == 18096 and not allow_isolated_test_port:
            raise ValueError("Isolated port :18096 requires explicit allow_isolated_test_port=True")
        return base_url.rstrip("/")


try:
    import aiohttp

    AIOHTTP_AVAILABLE = True
except ImportError:  # pragma: no cover - stdlib fallback
    aiohttp = None  # type: ignore[assignment]
    AIOHTTP_AVAILABLE = False

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _int_or_zero(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _estimate_thinking_tokens(content: str, reasoning_content: str) -> int:
    """Fallback reasoning-token estimator when a server omits completion_tokens_details."""
    if reasoning_content:
        words = len(reasoning_content.split())
        return max(1, int(round(words * 1.3))) if words else 0
    blocks = _THINK_BLOCK_RE.findall(content or "")
    if not blocks:
        return 0
    combined = " ".join(blocks).strip()
    words = len(combined.split())
    return max(1, int(round(words * 1.3))) if words else 0


@dataclass(frozen=True)
class TokenUsage:
    """Normalized token telemetry for one completion call or summed across calls."""

    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def uncached_prompt_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_tokens)

    @property
    def cache_hit_ratio(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return min(1.0, self.cached_tokens / self.prompt_tokens)

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
        }

    @classmethod
    def from_usage_payload(
        cls,
        usage: Mapping[str, Any] | None,
        *,
        content: str = "",
        reasoning_content: str = "",
    ) -> TokenUsage:
        if not isinstance(usage, Mapping):
            return cls(reasoning_tokens=_estimate_thinking_tokens(content, reasoning_content))

        prompt_tokens = _int_or_zero(usage.get("prompt_tokens"))
        completion_tokens = _int_or_zero(usage.get("completion_tokens"))

        prompt_details = usage.get("prompt_tokens_details")
        cached_tokens = 0
        if isinstance(prompt_details, Mapping):
            cached_tokens = _int_or_zero(prompt_details.get("cached_tokens"))
        if cached_tokens == 0:
            cached_tokens = _int_or_zero(
                usage.get("prompt_cache_hit_tokens") or usage.get("cached_tokens")
            )
        cached_tokens = min(cached_tokens, prompt_tokens) if prompt_tokens > 0 else cached_tokens

        completion_details = usage.get("completion_tokens_details")
        reasoning_tokens = 0
        if isinstance(completion_details, Mapping):
            reasoning_tokens = _int_or_zero(completion_details.get("reasoning_tokens"))
        if reasoning_tokens == 0:
            reasoning_tokens = _int_or_zero(usage.get("reasoning_tokens"))
        if reasoning_tokens == 0:
            reasoning_tokens = _estimate_thinking_tokens(content, reasoning_content)
        if completion_tokens > 0:
            reasoning_tokens = min(reasoning_tokens, completion_tokens)

        return cls(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
        )


@dataclass(frozen=True)
class ChatResponse:
    """Normalized response from an OpenAI-compatible `/v1/chat/completions` call."""

    content: str
    reasoning_content: str = ""
    finish_reason: str = "stop"
    usage: TokenUsage = field(default_factory=TokenUsage)
    wall_ms: float = 0.0
    model: str = ""
    session_id: str = ""


def _build_chat_url(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def _build_ssl_context(ca_cert_path: str | Path | None) -> ssl.SSLContext | None:
    resolved = ca_cert_path or os.environ.get("AGX_GATEWAY_CA_CERT")
    if not resolved:
        return None
    cert_file = Path(resolved)
    if not cert_file.is_file():
        raise FileNotFoundError(f"Configured CA certificate does not exist: {cert_file}")
    return ssl.create_default_context(cafile=str(cert_file))


def _parse_chat_payload(
    payload: Mapping[str, Any],
    *,
    wall_ms: float,
    session_id: str,
    fallback_model: str,
) -> ChatResponse:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("OpenAI response missing non-empty 'choices' array")
    first = choices[0] if isinstance(choices[0], Mapping) else {}
    message = first.get("message") if isinstance(first.get("message"), Mapping) else {}
    raw_content = message.get("content")
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, Mapping) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        content = "\n".join(parts)
    else:
        content = "" if raw_content is None else str(raw_content)

    reasoning_raw = message.get("reasoning_content") or message.get("reasoning") or ""
    reasoning_content = str(reasoning_raw) if reasoning_raw is not None else ""
    finish_reason = str(first.get("finish_reason") or "stop")
    usage = TokenUsage.from_usage_payload(
        payload.get("usage"),
        content=content,
        reasoning_content=reasoning_content,
    )
    return ChatResponse(
        content=content,
        reasoning_content=reasoning_content,
        finish_reason=finish_reason,
        usage=usage,
        wall_ms=wall_ms,
        model=str(payload.get("model") or fallback_model),
        session_id=session_id,
    )


class NonRetryableHTTPError(RuntimeError):
    """Raised on deterministic non-retryable HTTP 4xx responses (excluding 429)."""

    def __init__(self, status: int, body: str = "") -> None:
        self.status = int(status)
        self.body = body
        super().__init__(f"Chat completion HTTP {self.status}: {body}")


class AsyncOpenAIChatClient:
    """Async OpenAI-compatible client built for high-concurrency parallel peer pools."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        ca_cert_path: str | Path | None = None,
        timeout_s: float = 180.0,
        max_retries: int = 2,
        retry_backoff_s: float = 0.5,
        allow_isolated_test_port: bool = False,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.base_url = validate_gateway_base_url(
            base_url,
            allow_isolated_test_port=allow_isolated_test_port,
        )
        self.chat_url = _build_chat_url(self.base_url)
        self.model = assert_no_banned_model_identifier(model)
        self._api_key = (api_key or "").strip()
        self._ssl_context = _build_ssl_context(ca_cert_path)
        if timeout_s <= 0.0 or timeout_s > 600.0:
            raise ValueError(f"timeout_s must be in (0, 600], got {timeout_s}")
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_s = max(0.05, float(retry_backoff_s))
        self._extra_headers = dict(extra_headers or {})
        self._aiohttp_session: Any | None = None

    async def __aenter__(self) -> AsyncOpenAIChatClient:
        await self._ensure_session()
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.close()

    async def _ensure_session(self) -> Any | None:
        if not AIOHTTP_AVAILABLE:
            return None
        if self._aiohttp_session is None or self._aiohttp_session.closed:
            connector = aiohttp.TCPConnector(limit=64, ssl=self._ssl_context or False if self.chat_url.startswith("http://") else self._ssl_context)
            timeout = aiohttp.ClientTimeout(total=self.timeout_s)
            self._aiohttp_session = aiohttp.ClientSession(connector=connector, timeout=timeout)
        return self._aiohttp_session

    async def close(self) -> None:
        if self._aiohttp_session is not None and not self._aiohttp_session.closed:
            await self._aiohttp_session.close()
        self._aiohttp_session = None

    def _build_headers(self, session_id: str) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        headers.update(self._extra_headers)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if session_id:
            headers["X-Session-ID"] = session_id
        return headers

    def _urllib_post(self, body_bytes: bytes, headers: Mapping[str, str]) -> tuple[int, str]:
        req = urllib.request.Request(
            self.chat_url,
            data=body_bytes,
            headers=dict(headers),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s, context=self._ssl_context) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            return int(exc.code), err_body

    async def chat_completion(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        seed: int | None = None,
        session_id: str = "",
        extra_body: Mapping[str, Any] | None = None,
    ) -> ChatResponse:
        """Issue one `/v1/chat/completions` request with bounded retries and timing."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(m) for m in messages],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if session_id:
            payload["user"] = session_id
        if extra_body:
            payload.update(dict(extra_body))

        headers = self._build_headers(session_id)
        last_exc: Exception | None = None
        retryable_excs: tuple[type[BaseException], ...] = (
            (TimeoutError, asyncio.TimeoutError, OSError, aiohttp.ClientError)
            if AIOHTTP_AVAILABLE and aiohttp is not None
            else (TimeoutError, asyncio.TimeoutError, OSError)
        )

        def _jittered_delay(attempt_idx: int) -> float:
            return self.retry_backoff_s * (2**attempt_idx) * random.uniform(0.75, 1.25)

        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                if AIOHTTP_AVAILABLE:
                    session = await self._ensure_session()
                    async with session.post(self.chat_url, json=payload, headers=headers) as resp:
                        status = resp.status
                        text = await resp.text()
                else:
                    body_bytes = json.dumps(payload).encode("utf-8")
                    status, text = await asyncio.to_thread(self._urllib_post, body_bytes, headers)

                wall_ms = (time.perf_counter() - t0) * 1000.0
                if status in (429, 500, 502, 503, 504):
                    if attempt < self.max_retries:
                        await asyncio.sleep(_jittered_delay(attempt))
                        continue
                    raise RuntimeError(f"Chat completion HTTP {status}: {text[:400]}")
                if status < 200 or status >= 300:
                    raise NonRetryableHTTPError(status, text[:400])
                data = json.loads(text)
                if not isinstance(data, Mapping):
                    raise ValueError("Chat completion response JSON must be an object")
                return _parse_chat_payload(
                    data,
                    wall_ms=wall_ms,
                    session_id=session_id,
                    fallback_model=self.model,
                )
            except NonRetryableHTTPError:
                raise
            except retryable_excs as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(_jittered_delay(attempt))
                    continue
                raise

        assert last_exc is not None  # pragma: no cover
        raise last_exc
