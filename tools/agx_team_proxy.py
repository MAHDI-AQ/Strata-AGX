#!/usr/bin/env python3
"""Zero-dependency OpenAI-compatible 3-Peer Equal-Teamwork proxy for Strata-AGX.

Exposes:
  - GET  /health
  - GET  /v1/models              (upstream models + `<id>-team3` aliases)
  - POST /v1/chat/completions    (3-peer teamwork when model ends with `-team3`,
                                  header `X-AGX-Team: 3`, or `--default-team`)

Protocol (stdlib-only port of the 3-equal-peer protocol in
`terminal/benchmarks/eval_harness/teamwork/`):
  - Round 1: 3 independent equal-peer drafts fanned out in parallel via
    `ThreadPoolExecutor(max_workers=3)` with a shared prefix for KV cache reuse
    and orthogonal cognitive lenses. Zero cross-talk, zero leader/worker hierarchy.
  - Round 2: Each surviving peer critiques the other peers' anonymized,
    deterministically shuffled drafts (`[Candidate X]`, `[Candidate Y]`,
    `<think>...</think>` stripped) and writes a revised final answer.
  - Consensus: Deterministic zero-judge selection (`3-0`, `2-1`, `1-1-1`, or
    degraded counts) returning the winning peer's full Round 2 response plus
    honest `agx_team` usage and agreement telemetry.

API keys are read from the incoming `Authorization` header or the environment
variable named by `--api-key-env` (default: `AGX_API_KEY`) and are never logged
or persisted.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping, Sequence

TEAM_SUFFIX = "-team3"
TEAM_HEADER = "X-AGX-Team"
DEFAULT_API_KEY_ENV = "AGX_API_KEY"
DEFAULT_BIND_HOST = "127.0.0.1"
DEFAULT_BIND_PORT = 18090
DEFAULT_UPSTREAM_TIMEOUT_S = 180.0
DEFAULT_SSE_CHUNK_CHARS = 64

SHARED_SYSTEM_PROMPT = (
    "You are an independent peer engineer solving a technical problem with "
    "rigorous verification. Think carefully from first principles, avoid "
    "unverified assumptions, and present clean, self-contained reasoning "
    "and final outputs."
)


@dataclass(frozen=True)
class PeerLens:
    """Orthogonal cognitive lens assigned to one of the 3 equal peers."""

    index: int
    name: str
    title: str
    temperature: float
    seed_offset: int
    round1_suffix: str


DEFAULT_PEER_LENSES: tuple[PeerLens, PeerLens, PeerLens] = (
    PeerLens(
        index=0,
        name="first_principles_formalizer",
        title="First-Principles Formalizer",
        temperature=0.2,
        seed_offset=0,
        round1_suffix=(
            "\n\n[Cognitive Lens: First-Principles Formalizer]\n"
            "Derive the minimal, direct solution from first principles. Keep invariants explicit. "
            "If there is a single final value, end with `FINAL_ANSWER: <answer>`."
        ),
    ),
    PeerLens(
        index=1,
        name="edge_case_skeptic",
        title="Edge-Case Skeptic & Alternative Method",
        temperature=0.6,
        seed_offset=1,
        round1_suffix=(
            "\n\n[Cognitive Lens: Edge-Case Skeptic & Alternative Method]\n"
            "Start by checking boundary conditions, degenerate inputs, and hidden traps, then solve "
            "using an alternative derivation or independent check. "
            "If there is a single final value, end with `FINAL_ANSWER: <answer>`."
        ),
    ),
    PeerLens(
        index=2,
        name="executable_verification_engineer",
        title="Executable-Verification Engineer",
        temperature=0.6,
        seed_offset=2,
        round1_suffix=(
            "\n\n[Cognitive Lens: Executable-Verification Engineer]\n"
            "Decompose the problem bottom-up and verify intermediate steps with concrete examples "
            "or assertions. If there is a single final value, end with `FINAL_ANSWER: <answer>`."
        ),
    ),
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FINAL_ANSWER_RE = re.compile(
    r"(?im)^\s*(?:(?:#{1,6}|[>\-*+])\s+)*"
    r"(?:\*{1,3}|_{1,2}|`)?FINAL_ANSWER(?:\*{1,3}|_{1,2}|`)?\s*:(?:\*{1,3}|_{1,2}|`)?\s*(.+?)\s*$"
)
_DECISION_RE = re.compile(r"(?im)^\s*(?:\*\*)?DECISION(?:\*\*)?\s*:\s*(KEPT|FLIPPED)\b")
_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_URL_USERINFO_RE = re.compile(r"(https?://)([^/@\s]+)@")


@dataclass(frozen=True)
class ProxyConfig:
    """Immutable runtime configuration for the teamwork proxy server."""

    upstream_url: str
    bind_host: str = DEFAULT_BIND_HOST
    bind_port: int = DEFAULT_BIND_PORT
    default_team: bool = False
    ca_cert: str | None = None
    api_key_env: str = DEFAULT_API_KEY_ENV
    upstream_timeout_s: float = DEFAULT_UPSTREAM_TIMEOUT_S
    max_workers: int = 3
    team_suffix: str = TEAM_SUFFIX
    sse_chunk_chars: int = DEFAULT_SSE_CHUNK_CHARS
    quiet: bool = False

    def normalized_upstream_base(self) -> str:
        return self.upstream_url.rstrip("/")

    def redacted_upstream_url(self) -> str:
        return _URL_USERINFO_RE.sub(r"\1***@", self.normalized_upstream_base())

    def env_api_key(self) -> str:
        if not self.api_key_env:
            return ""
        return os.environ.get(self.api_key_env, "").strip()


@dataclass
class PeerCallResult:
    """Normalized outcome of a single non-streaming upstream chat call."""

    peer_index: int
    ok: bool
    content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = "stop"
    error: str = ""


@dataclass
class TeamRunResult:
    """Aggregated outcome of a 3-peer teamwork execution."""

    response_payload: dict[str, Any]
    team_meta: dict[str, Any]
    content: str
    upstream_model: str
    warnings: list[str] = field(default_factory=list)


def redact_secret(text: str, secret: str) -> str:
    """Remove secret values and URL userinfo from error/log strings."""
    out = _URL_USERINFO_RE.sub(r"\1***@", text or "")
    if secret:
        out = out.replace(secret, "***")
    return out


def strip_thinking(text: str) -> str:
    """Remove `<think>...</think>` blocks before anonymizing or extracting answers."""
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def _strip_markdown_emphasis(value: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        return ""
    while True:
        prev = cleaned
        for delim in ("***", "**", "__", "```", "`", "*", "_"):
            dlen = len(delim)
            if len(cleaned) >= 2 * dlen and cleaned.startswith(delim) and cleaned.endswith(delim):
                inner = cleaned[dlen:-dlen].strip()
                if inner and delim not in inner:
                    cleaned = inner
                    break
        if cleaned != prev:
            continue
        for delim in ("***", "**", "__", "```", "`"):
            dlen = len(delim)
            if cleaned.endswith(delim) and len(cleaned) > dlen:
                cleaned = cleaned[:-dlen].strip()
                break
            if cleaned.startswith(delim) and len(cleaned) > dlen:
                cleaned = cleaned[dlen:].strip()
                break
        if cleaned == prev:
            break
    return cleaned


def _extract_last_boxed(text: str) -> str:
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx < 0:
        return ""
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth == 0:
        return text[start : pos - 1].strip()
    return ""


def normalize_answer(answer: str) -> str:
    """Canonicalize an extracted answer for deterministic peer voting."""
    cleaned = _strip_markdown_emphasis(strip_thinking(answer).strip())
    if cleaned.startswith("$") and cleaned.endswith("$") and len(cleaned) >= 2:
        cleaned = cleaned[1:-1].strip()
    cleaned = _strip_markdown_emphasis(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.rstrip(".")
    cleaned = _strip_markdown_emphasis(cleaned)
    if re.fullmatch(r"[+-]?\d+\.0+", cleaned):
        cleaned = cleaned.split(".", 1)[0]
    return cleaned


def canonicalize_code(code: str) -> str:
    """Return a deterministic AST/source digest immune to comments and whitespace."""
    cleaned = strip_thinking(code).strip()
    if not cleaned:
        return ""
    try:
        tree = ast.parse(cleaned)
        canonical_repr = ast.dump(tree, annotate_fields=True, include_attributes=False)
        digest = hashlib.sha256(canonical_repr.encode("utf-8")).hexdigest()
        return f"ast_sha256:{digest}"
    except SyntaxError:
        collapsed = "\n".join(
            re.sub(r"\s+", " ", ln).strip()
            for ln in cleaned.splitlines()
            if ln.strip()
        )
        digest = hashlib.sha256(collapsed.encode("utf-8")).hexdigest()
        return f"raw_sha256:{digest}"


def extract_answer_key(text: str) -> str:
    """Extract a deterministic vote key (`FINAL_ANSWER:`, `\\boxed{}`, code AST, or tail)."""
    visible = strip_thinking(text)
    if not visible:
        return ""
    matches = _FINAL_ANSWER_RE.findall(visible)
    if matches:
        return f"ans:{normalize_answer(matches[-1])}"
    boxed = _extract_last_boxed(visible)
    if boxed:
        return f"ans:{normalize_answer(boxed)}"
    code_blocks = [m.group(1).strip() for m in _PYTHON_FENCE_RE.finditer(visible) if m.group(1).strip()]
    if code_blocks:
        return canonicalize_code(max(code_blocks, key=len))
    collapsed = re.sub(r"\s+", " ", visible).strip().lower()
    return f"txt:{collapsed[:200]}"


def extract_revision_decision(text: str) -> str:
    """Extract `KEPT`, `FLIPPED`, or `UNSPECIFIED` from a Round 2 revision response."""
    match = _DECISION_RE.search(strip_thinking(text))
    return match.group(1).upper() if match else "UNSPECIFIED"


def _copy_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    cloned: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, Mapping):
            cloned.append(dict(msg))
    return cloned


def _append_suffix_to_last_user(messages: list[dict[str, Any]], suffix: str) -> list[dict[str, Any]]:
    """Append a prompt suffix to the last user message while keeping prefix bytes intact."""
    out = [dict(m) for m in messages]
    if not any(m.get("role") == "system" for m in out):
        out.insert(0, {"role": "system", "content": SHARED_SYSTEM_PROMPT})
    for idx in range(len(out) - 1, -1, -1):
        if out[idx].get("role") == "user":
            content = out[idx].get("content", "")
            if isinstance(content, str):
                out[idx]["content"] = f"{content}{suffix}"
                return out
            if isinstance(content, list):
                parts = list(content)
                parts.append({"type": "text", "text": suffix})
                out[idx]["content"] = parts
                return out
    out.append({"role": "user", "content": suffix.lstrip()})
    return out


def build_round1_messages(base_messages: Sequence[Mapping[str, Any]], lens: PeerLens) -> list[dict[str, Any]]:
    """Build Round 1 blind independent draft messages with a shared KV prefix."""
    return _append_suffix_to_last_user(_copy_messages(base_messages), lens.round1_suffix)


def anonymize_other_peers(
    case_id: str,
    reviewer_peer_index: int,
    round1_drafts: Mapping[int, str],
    *,
    seed: int = 42,
) -> list[tuple[str, int, str]]:
    """Return shuffled `[(label, source_peer_idx, visible_draft), ...]` excluding self.

    Strips `<think>` blocks and removes peer indices/lens names to prevent position
    or authority bias.
    """
    other_indices = [idx for idx in sorted(round1_drafts.keys()) if idx != reviewer_peer_index]
    seed_material = f"{seed}:{case_id}:r2:{reviewer_peer_index}".encode("utf-8")
    rng_seed = int(hashlib.sha256(seed_material).hexdigest()[:16], 16)
    rng = random.Random(rng_seed)
    rng.shuffle(other_indices)
    labels = ("Candidate X", "Candidate Y", "Candidate Z")
    result: list[tuple[str, int, str]] = []
    for pos, peer_idx in enumerate(other_indices):
        label = labels[pos] if pos < len(labels) else f"Candidate {pos + 1}"
        result.append((label, peer_idx, strip_thinking(round1_drafts[peer_idx])))
    return result


def build_round2_messages(
    base_messages: Sequence[Mapping[str, Any]],
    own_round1_draft: str,
    anonymized_candidates: Sequence[tuple[str, int, str]],
) -> list[dict[str, Any]]:
    """Build Round 2 anonymous peer-critique and final-revision messages."""
    sections = [f"[{label}]\n{draft}" for label, _peer_idx, draft in anonymized_candidates]
    joined_candidates = "\n\n---\n\n".join(sections)
    count_word = "two" if len(anonymized_candidates) == 2 else str(len(anonymized_candidates))
    suffix = (
        "\n\n[Round 2: Anonymous Peer Critique & Revised Solution]\n"
        f"You are reviewing your own earlier draft alongside {count_word} anonymized peer solutions. "
        "Critique every solution rigorously for errors, missing edge cases, or faulty assumptions. "
        "Do NOT flip merely because another candidate disagrees; only revise if you find a concrete "
        "defect or demonstrably better solution.\n\n"
        f"[Your Previous Draft]\n{strip_thinking(own_round1_draft)}\n\n"
        f"{joined_candidates}\n\n"
        "Respond with:\n"
        "DECISION: KEPT or FLIPPED\n"
        "Then provide your complete, standalone final answer (preserving any required code block, "
        "and ending with `FINAL_ANSWER: <answer>` if there is a single final value)."
    )
    return _append_suffix_to_last_user(_copy_messages(base_messages), suffix)


def classify_agreement(keys: Sequence[str]) -> tuple[str, dict[str, int]]:
    """Return `(pattern, vote_counts)` such as `'3-0'`, `'2-1'`, `'1-1-1'`, `'2-0'`, `'1-1'`, `'1-0'`."""
    if not keys:
        return "0-0", {}
    counts = Counter(keys)
    ordered = sorted(counts.values(), reverse=True)
    if len(keys) == 3 and ordered == [3]:
        pattern = "3-0"
    elif len(keys) == 3 and ordered == [2, 1]:
        pattern = "2-1"
    elif len(keys) == 3:
        pattern = "1-1-1"
    elif len(keys) == 2 and ordered == [2]:
        pattern = "2-0"
    elif len(keys) == 2:
        pattern = "1-1"
    elif len(keys) == 1:
        pattern = "1-0"
    else:
        pattern = "-".join(str(c) for c in ordered)
    return pattern, dict(counts)


def select_consensus(
    round1_results: Mapping[int, PeerCallResult],
    final_results: Mapping[int, PeerCallResult],
    *,
    used_round2: bool,
) -> tuple[PeerCallResult, str, str, dict[str, int]]:
    """Deterministic zero-judge peer consensus selection.

    Returns `(winning_result, agreement_pattern, selection_method, vote_counts)`.
    """
    ordered_indices = sorted(final_results.keys())
    if not ordered_indices:
        raise ValueError("Cannot select consensus from zero peer results.")
    keys_by_idx = {idx: extract_answer_key(final_results[idx].content) for idx in ordered_indices}
    pattern, vote_counts = classify_agreement([keys_by_idx[idx] for idx in ordered_indices])

    if len(ordered_indices) == 1:
        only_idx = ordered_indices[0]
        return final_results[only_idx], pattern, "single_peer_fallback", vote_counts

    top_count = max(vote_counts.values())
    if top_count >= 2:
        winning_key = max(
            vote_counts.keys(),
            key=lambda k: (
                vote_counts[k],
                -min(idx for idx in ordered_indices if keys_by_idx[idx] == k),
            ),
        )
        # Among peers voting for the winning key, pick lowest peer index (lowest temperature).
        winner_idx = min(idx for idx in ordered_indices if keys_by_idx[idx] == winning_key)
        method = "unanimous" if top_count == len(ordered_indices) else "majority_vote"
        return final_results[winner_idx], pattern, method, vote_counts

    # All surviving peers disagree: prefer cross-round self-consistency if Round 2 ran.
    if used_round2:
        r1_keys = {idx: extract_answer_key(res.content) for idx, res in round1_results.items()}
        r1_counts = Counter(r1_keys.values())
        scored = sorted(
            ordered_indices,
            key=lambda idx: (
                1 if extract_revision_decision(final_results[idx].content) == "KEPT" else 0,
                1 if r1_keys.get(idx) == keys_by_idx[idx] else 0,
                r1_counts.get(keys_by_idx[idx], 0),
                -idx,
            ),
            reverse=True,
        )
        winner_idx = scored[0]
        return final_results[winner_idx], pattern, "self_consistency_tiebreak", vote_counts

    winner_idx = ordered_indices[0]
    return final_results[winner_idx], pattern, "lowest_temp_tiebreak", vote_counts


def clean_consensus_content(text: str) -> str:
    """Strip internal `<think>` blocks and leading `DECISION:` marker line if present."""
    visible = strip_thinking(text)
    if not visible:
        return ""
    lines = visible.splitlines()
    if lines and _DECISION_RE.match(lines[0]):
        lines = lines[1:]
        while lines and not lines[0].strip():
            lines = lines[1:]
    return "\n".join(lines).strip()


def _make_ssl_context(ca_cert: str | None) -> ssl.SSLContext | None:
    if not ca_cert:
        return None
    return ssl.create_default_context(cafile=ca_cert)


def _resolve_auth_header(incoming_auth: str | None, config: ProxyConfig) -> tuple[str | None, str]:
    """Return `(header_value_or_none, secret_for_redaction)`."""
    if incoming_auth and incoming_auth.strip():
        val = incoming_auth.strip()
        secret = val.split(" ", 1)[1].strip() if " " in val else val
        return val, secret
    env_key = config.env_api_key()
    if env_key:
        return f"Bearer {env_key}", env_key
    return None, ""


def upstream_json_request(
    config: ProxyConfig,
    method: str,
    path: str,
    *,
    payload: Mapping[str, Any] | None = None,
    auth_header: str | None = None,
    secret_to_redact: str = "",
) -> tuple[int, dict[str, Any]]:
    """Send a JSON HTTP request to the upstream OpenAI-compatible server."""
    url = f"{config.normalized_upstream_base()}{path}"
    headers: dict[str, str] = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if auth_header:
        headers["Authorization"] = auth_header

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    ctx = _make_ssl_context(config.ca_cert)
    try:
        with urllib.request.urlopen(req, timeout=config.upstream_timeout_s, context=ctx) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        safe_body = redact_secret(body, secret_to_redact)
        try:
            parsed = json.loads(safe_body)
            if isinstance(parsed, dict):
                return exc.code, parsed
        except json.JSONDecodeError:
            pass
        return exc.code, {"error": {"message": safe_body or f"Upstream HTTP {exc.code}", "type": "upstream_error"}}
    except Exception as exc:
        safe_msg = redact_secret(str(exc), secret_to_redact)
        return 502, {"error": {"message": f"Upstream request failed: {safe_msg}", "type": "upstream_error"}}


def _extract_choice_content(resp_json: Mapping[str, Any]) -> tuple[str, str]:
    choices = resp_json.get("choices") or []
    if not choices or not isinstance(choices[0], Mapping):
        return "", "stop"
    first = choices[0]
    msg = first.get("message") or {}
    content = ""
    if isinstance(msg, Mapping):
        raw_content = msg.get("content")
        if isinstance(raw_content, str):
            content = raw_content
        elif isinstance(raw_content, list):
            parts = []
            for item in raw_content:
                if isinstance(item, Mapping) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            content = "".join(parts)
    finish = str(first.get("finish_reason") or "stop")
    return content, finish


def _extract_usage(resp_json: Mapping[str, Any]) -> tuple[int, int, int]:
    usage = resp_json.get("usage")
    if not isinstance(usage, Mapping):
        return 0, 0, 0
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    comp_tok = int(usage.get("completion_tokens") or 0)
    total_tok = int(usage.get("total_tokens") or (prompt_tok + comp_tok))
    return prompt_tok, comp_tok, total_tok


def _build_peer_payload(
    request_body: Mapping[str, Any],
    upstream_model: str,
    messages: list[dict[str, Any]],
    lens: PeerLens,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        k: v
        for k, v in request_body.items()
        if k not in ("stream", "stream_options", "n")
    }
    payload["model"] = upstream_model
    payload["messages"] = messages
    payload["stream"] = False
    payload["n"] = 1
    payload["temperature"] = lens.temperature
    if "seed" in request_body and isinstance(request_body["seed"], int):
        payload["seed"] = request_body["seed"] + lens.seed_offset
    return payload


def _call_peer(
    config: ProxyConfig,
    request_body: Mapping[str, Any],
    upstream_model: str,
    messages: list[dict[str, Any]],
    lens: PeerLens,
    auth_header: str | None,
    secret_to_redact: str,
) -> PeerCallResult:
    payload = _build_peer_payload(request_body, upstream_model, messages, lens)
    status, data = upstream_json_request(
        config,
        "POST",
        "/chat/completions",
        payload=payload,
        auth_header=auth_header,
        secret_to_redact=secret_to_redact,
    )
    if status < 200 or status >= 300:
        err_obj = data.get("error") if isinstance(data, Mapping) else None
        if isinstance(err_obj, Mapping):
            msg = str(err_obj.get("message") or f"HTTP {status}")
        else:
            msg = f"HTTP {status}"
        return PeerCallResult(
            peer_index=lens.index,
            ok=False,
            error=redact_secret(msg, secret_to_redact),
        )
    content, finish_reason = _extract_choice_content(data)
    prompt_tok, comp_tok, total_tok = _extract_usage(data)
    return PeerCallResult(
        peer_index=lens.index,
        ok=True,
        content=content,
        prompt_tokens=prompt_tok,
        completion_tokens=comp_tok,
        total_tokens=total_tok,
        finish_reason=finish_reason,
    )


def _request_case_id(base_messages: Sequence[Mapping[str, Any]]) -> str:
    encoded = json.dumps(base_messages, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def run_teamwork_chat(
    config: ProxyConfig,
    request_body: Mapping[str, Any],
    upstream_model: str,
    *,
    auth_header: str | None = None,
    secret_to_redact: str = "",
    lenses: Sequence[PeerLens] = DEFAULT_PEER_LENSES,
) -> TeamRunResult:
    """Execute 3-peer Round 1 drafts + Round 2 anonymous peer critique and return consensus."""
    start_ns = time.monotonic_ns()
    base_messages = request_body.get("messages")
    if not isinstance(base_messages, list) or not base_messages:
        raise ValueError("Request body must include a non-empty 'messages' list.")

    case_id = _request_case_id(base_messages)
    base_seed = request_body.get("seed") if isinstance(request_body.get("seed"), int) else 42
    warnings: list[str] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    total_calls = 0

    # Round 1: parallel blind independent drafts.
    r1_results: dict[int, PeerCallResult] = {}
    r1_failed: dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=min(config.max_workers, len(lenses))) as pool:
        future_to_lens = {
            pool.submit(
                _call_peer,
                config,
                request_body,
                upstream_model,
                build_round1_messages(base_messages, lens),
                lens,
                auth_header,
                secret_to_redact,
            ): lens
            for lens in lenses
        }
        for fut in as_completed(future_to_lens):
            lens = future_to_lens[fut]
            total_calls += 1
            try:
                res = fut.result()
            except Exception as exc:
                res = PeerCallResult(
                    peer_index=lens.index,
                    ok=False,
                    error=redact_secret(str(exc), secret_to_redact),
                )
            if res.ok:
                r1_results[lens.index] = res
                total_prompt_tokens += res.prompt_tokens
                total_completion_tokens += res.completion_tokens
                total_tokens += res.total_tokens
            else:
                r1_failed[lens.index] = res.error or "unknown error"

    if not r1_results:
        summary = "; ".join(f"peer {idx}: {err}" for idx, err in sorted(r1_failed.items()))
        raise RuntimeError(f"All {len(lenses)} peers failed in Round 1 ({summary})")

    if r1_failed:
        for idx, err in sorted(r1_failed.items()):
            warnings.append(f"Round 1 peer {idx} failed ({err}); degraded to {len(r1_results)}-peer mode.")

    # Round 2: anonymous peer critique & revision (requires >= 2 surviving peers).
    r2_results: dict[int, PeerCallResult] = {}
    r2_failed: dict[int, str] = {}
    used_round2 = False
    if len(r1_results) >= 2:
        round1_drafts = {idx: res.content for idx, res in r1_results.items()}
        surviving_lenses = [lens for lens in lenses if lens.index in r1_results]
        with ThreadPoolExecutor(max_workers=min(config.max_workers, len(surviving_lenses))) as pool:
            future_to_lens = {}
            for lens in surviving_lenses:
                anon = anonymize_other_peers(case_id, lens.index, round1_drafts, seed=base_seed)
                msgs = build_round2_messages(base_messages, r1_results[lens.index].content, anon)
                future_to_lens[
                    pool.submit(
                        _call_peer,
                        config,
                        request_body,
                        upstream_model,
                        msgs,
                        lens,
                        auth_header,
                        secret_to_redact,
                    )
                ] = lens
            for fut in as_completed(future_to_lens):
                lens = future_to_lens[fut]
                total_calls += 1
                try:
                    res = fut.result()
                except Exception as exc:
                    res = PeerCallResult(
                        peer_index=lens.index,
                        ok=False,
                        error=redact_secret(str(exc), secret_to_redact),
                    )
                if res.ok:
                    r2_results[lens.index] = res
                    total_prompt_tokens += res.prompt_tokens
                    total_completion_tokens += res.completion_tokens
                    total_tokens += res.total_tokens
                else:
                    r2_failed[lens.index] = res.error or "unknown error"
        if r2_results:
            used_round2 = True
            if r2_failed:
                for idx, err in sorted(r2_failed.items()):
                    warnings.append(
                        f"Round 2 peer {idx} failed ({err}); used {len(r2_results)} surviving revision(s)."
                    )
        else:
            summary = "; ".join(f"peer {idx}: {err}" for idx, err in sorted(r2_failed.items()))
            warnings.append(f"All Round 2 critiques failed ({summary}); fell back to Round 1 drafts.")
    else:
        warnings.append("Only 1 peer succeeded in Round 1; skipped Round 2 critique.")

    final_pool = r2_results if used_round2 else r1_results
    winner, agreement, selection_method, vote_counts = select_consensus(
        r1_results,
        final_pool,
        used_round2=used_round2,
    )
    final_content = clean_consensus_content(winner.content)
    if not final_content:
        final_content = winner.content

    wall_ms = round((time.monotonic_ns() - start_ns) / 1_000_000.0, 2)
    degraded = bool(warnings)
    rounds_completed = 2 if used_round2 else 1
    if total_tokens == 0 and (total_prompt_tokens or total_completion_tokens):
        total_tokens = total_prompt_tokens + total_completion_tokens

    team_meta: dict[str, Any] = {
        "enabled": True,
        "peers": len(lenses),
        "rounds": 2,
        "peers_completed_r1": len(r1_results),
        "peers_completed_r2": len(r2_results),
        "rounds_completed": rounds_completed,
        "upstream_model": upstream_model,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens,
        "wall_ms": wall_ms,
        "agreement": agreement,
        "selection_method": selection_method,
        "selected_peer": winner.peer_index,
        "vote_counts": vote_counts,
        "degraded": degraded,
        "warnings": warnings,
        "calls": total_calls,
    }

    completion_id = f"chatcmpl-agxteam-{case_id}-{int(time.time())}"
    created_ts = int(time.time())
    requested_model = str(request_body.get("model") or f"{upstream_model}{config.team_suffix}")
    response_payload: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion",
        "created": created_ts,
        "model": requested_model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": final_content,
                },
                "finish_reason": winner.finish_reason or "stop",
            }
        ],
        "usage": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
        },
        "agx_team": team_meta,
    }
    return TeamRunResult(
        response_payload=response_payload,
        team_meta=team_meta,
        content=final_content,
        upstream_model=upstream_model,
        warnings=warnings,
    )


def should_use_team_mode(
    model_name: str,
    team_header_value: str | None,
    config: ProxyConfig,
) -> tuple[bool, str]:
    """Return `(use_team, upstream_model_name)` for a chat completion request."""
    suffix = config.team_suffix
    header = (team_header_value or "").strip().lower()
    if model_name.endswith(suffix) and len(model_name) > len(suffix):
        return True, model_name[: -len(suffix)]
    if header == "3":
        return True, model_name
    if header in ("0", "1", "off", "false", "no"):
        return False, model_name
    if config.default_team:
        return True, model_name
    return False, model_name


def augment_models_payload(payload: Mapping[str, Any], team_suffix: str = TEAM_SUFFIX) -> dict[str, Any]:
    """Return `/v1/models` response containing all upstream models plus `<id>-team3` aliases."""
    out = dict(payload)
    raw_models = payload.get("data")
    if not isinstance(raw_models, list):
        return out
    augmented: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in raw_models:
        if not isinstance(item, Mapping):
            continue
        base = dict(item)
        model_id = str(base.get("id") or "")
        if not model_id or model_id in seen_ids:
            continue
        augmented.append(base)
        seen_ids.add(model_id)
        if not model_id.endswith(team_suffix):
            alias_id = f"{model_id}{team_suffix}"
            if alias_id not in seen_ids:
                alias = dict(base)
                alias["id"] = alias_id
                alias["agx_team_alias_of"] = model_id
                alias["agx_team_peers"] = 3
                augmented.append(alias)
                seen_ids.add(alias_id)
    out["object"] = str(payload.get("object") or "list")
    out["data"] = augmented
    return out


def _iter_sse_events(result: TeamRunResult, requested_model: str, chunk_chars: int) -> list[bytes]:
    """Encode a completed consensus response as OpenAI-compatible SSE chunks."""
    base_id = result.response_payload["id"]
    created = result.response_payload["created"]
    finish_reason = result.response_payload["choices"][0].get("finish_reason") or "stop"
    events: list[bytes] = []

    def _encode(obj: Mapping[str, Any]) -> bytes:
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")

    events.append(
        _encode(
            {
                "id": base_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": requested_model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            }
        )
    )
    text = result.content
    step = max(1, chunk_chars)
    for pos in range(0, len(text), step):
        piece = text[pos : pos + step]
        events.append(
            _encode(
                {
                    "id": base_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": requested_model,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
            )
        )
    events.append(
        _encode(
            {
                "id": base_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": requested_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": result.response_payload["usage"],
                "agx_team": result.team_meta,
            }
        )
    )
    events.append(b"data: [DONE]\n\n")
    return events


def make_handler(config: ProxyConfig) -> type[BaseHTTPRequestHandler]:
    """Build a request handler class bound to `config`."""
    log_lock = threading.Lock()

    class AGXTeamProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if config.quiet:
                return
            msg = format % args
            secret = config.env_api_key()
            safe_msg = redact_secret(msg, secret)
            with log_lock:
                sys.stderr.write(f"[agx-team-proxy] {safe_msg}\n")

        def _send_json(self, status: int, body: Mapping[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length_raw = self.headers.get("Content-Length", "0").strip()
            length = int(length_raw) if length_raw.isdigit() else 0
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object.")
            return data

        def _passthrough_stream(
            self,
            payload: Mapping[str, Any],
            auth_header: str | None,
            secret_to_redact: str,
        ) -> None:
            url = f"{config.normalized_upstream_base()}/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            }
            if auth_header:
                headers["Authorization"] = auth_header
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            ctx = _make_ssl_context(config.ca_cert)
            try:
                with urllib.request.urlopen(req, timeout=config.upstream_timeout_s, context=ctx) as resp:
                    self.send_response(resp.status)
                    content_type = resp.headers.get("Content-Type", "text/event-stream")
                    self.send_header("Content-Type", content_type)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except urllib.error.HTTPError as exc:
                body = redact_secret(exc.read().decode("utf-8", errors="replace"), secret_to_redact)
                self._send_json(exc.code, {"error": {"message": body or f"HTTP {exc.code}", "type": "upstream_error"}})
            except Exception as exc:
                safe = redact_secret(str(exc), secret_to_redact)
                self._send_json(502, {"error": {"message": f"Upstream stream failed: {safe}", "type": "upstream_error"}})

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "upstream_url": config.redacted_upstream_url(),
                        "default_team": config.default_team,
                        "team_suffix": config.team_suffix,
                        "peers": 3,
                        "rounds": 2,
                    },
                )
                return
            if path == "/v1/models":
                auth_header, secret = _resolve_auth_header(self.headers.get("Authorization"), config)
                status, data = upstream_json_request(
                    config,
                    "GET",
                    "/models",
                    auth_header=auth_header,
                    secret_to_redact=secret,
                )
                if 200 <= status < 300:
                    self._send_json(status, augment_models_payload(data, team_suffix=config.team_suffix))
                else:
                    self._send_json(status, data)
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})

        def do_POST(self) -> None:
            path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})
                return
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}})
                return

            auth_header, secret = _resolve_auth_header(self.headers.get("Authorization"), config)
            requested_model = str(body.get("model") or "")
            use_team, upstream_model = should_use_team_mode(
                requested_model,
                self.headers.get(TEAM_HEADER),
                config,
            )

            if not use_team:
                if body.get("stream"):
                    self._passthrough_stream(body, auth_header, secret)
                    return
                status, data = upstream_json_request(
                    config,
                    "POST",
                    "/chat/completions",
                    payload=body,
                    auth_header=auth_header,
                    secret_to_redact=secret,
                )
                self._send_json(status, data)
                return

            if not upstream_model:
                self._send_json(
                    400,
                    {"error": {"message": "Missing required 'model' field.", "type": "invalid_request_error"}},
                )
                return

            try:
                result = run_teamwork_chat(
                    config,
                    body,
                    upstream_model,
                    auth_header=auth_header,
                    secret_to_redact=secret,
                )
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return
            except RuntimeError as exc:
                self._send_json(
                    502,
                    {"error": {"message": redact_secret(str(exc), secret), "type": "upstream_error"}},
                )
                return

            if body.get("stream"):
                events = _iter_sse_events(result, requested_model, config.sse_chunk_chars)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                for evt in events:
                    self.wfile.write(evt)
                    self.wfile.flush()
                return

            self._send_json(200, result.response_payload)

    return AGXTeamProxyHandler


def create_server(config: ProxyConfig) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` without entering `serve_forever()`."""
    handler_cls = make_handler(config)
    server = ThreadingHTTPServer((config.bind_host, config.bind_port), handler_cls)
    server.daemon_threads = True
    server.allow_reuse_address = True
    return server


def parse_args(argv: Sequence[str] | None = None) -> ProxyConfig:
    parser = argparse.ArgumentParser(
        description="Zero-dependency OpenAI-compatible 3-Peer Equal-Teamwork proxy for Strata-AGX."
    )
    parser.add_argument(
        "--upstream-url",
        required=True,
        help="Upstream OpenAI-compatible base URL including /v1 (e.g. http://127.0.0.1:8096/v1).",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_BIND_HOST,
        help=f"Bind address (default: {DEFAULT_BIND_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_BIND_PORT,
        help=f"Bind port (default: {DEFAULT_BIND_PORT}).",
    )
    parser.add_argument(
        "--default-team",
        action="store_true",
        help="Run 3-peer teamwork even when model does not end with -team3 (override per request with X-AGX-Team: 1).",
    )
    parser.add_argument(
        "--ca-cert",
        default=None,
        help="Optional CA certificate PEM file for HTTPS upstream verification.",
    )
    parser.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        help=f"Environment variable holding optional upstream Bearer token (default: {DEFAULT_API_KEY_ENV}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_UPSTREAM_TIMEOUT_S,
        help=f"Per-call upstream timeout in seconds (default: {DEFAULT_UPSTREAM_TIMEOUT_S}).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-request access logs.",
    )
    args = parser.parse_args(argv)
    return ProxyConfig(
        upstream_url=args.upstream_url,
        bind_host=args.host,
        bind_port=args.port,
        default_team=args.default_team,
        ca_cert=args.ca_cert,
        api_key_env=args.api_key_env,
        upstream_timeout_s=args.timeout,
        quiet=args.quiet,
    )


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    server = create_server(config)
    host, port = server.server_address[:2]
    print(
        f"agx-team-proxy listening on http://{host}:{port}/v1 -> "
        f"{config.redacted_upstream_url()} (default_team={config.default_team})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
