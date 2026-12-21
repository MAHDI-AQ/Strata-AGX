#!/usr/bin/env python3
"""Unified Per-Case Token Telemetry Schema & Extractors for Strata-AGX Evaluations.

Captures the canonical 9-field telemetry contract for every evaluated case across
OpenAI-compatible `/v1/chat/completions` responses, Inspect AI `.eval` ZIP archives,
Harbor trial `result.json` (+ sibling `agent/trajectory.json`) directories, and
Quant Survival Gate (`QSG`) per-case reports:

- `prompt_tokens` (`input_tokens + input_tokens_cache_write + input_tokens_cache_read`)
- `cached_tokens`
- `completion_tokens`
- `reasoning_tokens`
- `visible_tokens`
- `finish_reason`
- `truncated`
- `wall_ms`
- `episodes`

Pure Python 3.10+ stdlib (zero external runtime dependencies).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any, Mapping, Sequence
import zipfile

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens", "token_limit", "timeout"})
REQUIRED_TELEMETRY_FIELDS: tuple[str, ...] = (
    "prompt_tokens",
    "cached_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "visible_tokens",
    "finish_reason",
    "truncated",
    "wall_ms",
    "episodes",
)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) and f >= 0.0 else default
    except (TypeError, ValueError):
        return default


def estimate_text_tokens(text: str) -> int:
    """Lightweight whitespace/symbol-aware fallback token estimate (used only when API omits usage)."""
    if not text:
        return 0
    pieces = re.findall(r"[A-Za-z]+|[0-9]|[^\sA-Za-z0-9]", text)
    total = 0
    for p in pieces:
        n = len(p)
        total += 1 if n <= 7 else (n + 6) // 7
    return max(1, total)


def split_think_and_visible(text: str) -> tuple[str, str]:
    """Separate closed/unclosed `<think>...</think>` reasoning spans from visible body text."""
    raw = text or ""
    if not raw:
        return "", ""
    closed_parts = _THINK_BLOCK_RE.findall(raw)
    rem = _THINK_BLOCK_RE.sub("", raw)
    open_idx = rem.find("<think>")
    if open_idx != -1:
        unclosed = rem[open_idx + len("<think>") :]
        closed_parts.append(unclosed)
        visible = rem[:open_idx].strip()
    else:
        visible = rem.strip()
    return "\n".join(p.strip() for p in closed_parts if p.strip()), visible


@dataclass(frozen=True)
class CaseTokenTelemetry:
    """Canonical per-case token & execution telemetry record."""

    task_id: str
    suite: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    visible_tokens: int
    finish_reason: str
    truncated: bool
    wall_ms: float
    episodes: int
    passed: bool | None = None
    reasoning_source: str = "reported"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_telemetry_record(record: Mapping[str, Any]) -> list[str]:
    """Validate that a telemetry mapping contains all required fields with sane types/bounds."""
    errors: list[str] = []
    for field_name in REQUIRED_TELEMETRY_FIELDS:
        if field_name not in record:
            errors.append(f"missing_field:{field_name}")
    if errors:
        return errors

    for int_field in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "visible_tokens", "episodes"):
        val = record[int_field]
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            errors.append(f"invalid_nonneg_int:{int_field}={val!r}")
    if not isinstance(record["finish_reason"], str) or not record["finish_reason"].strip():
        errors.append("invalid_finish_reason")
    if not isinstance(record["truncated"], bool):
        errors.append("invalid_truncated_bool")
    wm = record["wall_ms"]
    if isinstance(wm, bool) or not isinstance(wm, (int, float)) or not math.isfinite(float(wm)) or float(wm) < 0.0:
        errors.append(f"invalid_wall_ms:{wm!r}")
    if not errors:
        if record["cached_tokens"] > record["prompt_tokens"] and record["prompt_tokens"] > 0:
            errors.append("cached_tokens_gt_prompt_tokens")
        if record["reasoning_tokens"] + record["visible_tokens"] != record["completion_tokens"]:
            errors.append("completion_split_mismatch")
    return errors


def _reconcile_completion_split(
    completion_tokens: int,
    reasoning_tokens: int,
    *,
    reasoning_source: str,
    fallback_reasoning_text: str = "",
    fallback_visible_text: str = "",
) -> tuple[int, int, int, str]:
    """Ensure `reasoning_tokens + visible_tokens == completion_tokens` consistently."""
    comp = max(0, int(completion_tokens))
    reas = max(0, int(reasoning_tokens))
    src = reasoning_source

    if reas == 0 and fallback_reasoning_text:
        reas = estimate_text_tokens(fallback_reasoning_text)
        src = "estimated_from_text"

    if comp == 0:
        vis = estimate_text_tokens(fallback_visible_text) if fallback_visible_text else 0
        comp = reas + vis
        if src == "reported" and (reas > 0 or vis > 0):
            src = "estimated_from_text"
    if reas > comp:
        comp = reas
    vis = max(0, comp - reas)
    return comp, reas, vis, src


def is_truncated_finish_reason(finish_reason: str, *, exception_info: Any = None) -> bool:
    norm = (finish_reason or "").strip().lower()
    if norm in _TRUNCATED_FINISH_REASONS:
        return True
    if exception_info:
        exc_txt = str(exception_info).lower()
        if "timeout" in exc_txt or "max_tokens" in exc_txt or "context" in exc_txt:
            return True
    return False


def extract_from_openai_response(
    response: Mapping[str, Any],
    *,
    task_id: str = "",
    suite: str = "",
    wall_ms: float = 0.0,
    episodes: int = 1,
    passed: bool | None = None,
) -> CaseTokenTelemetry:
    """Extract canonical per-case telemetry from an OpenAI `/v1/chat/completions` JSON payload."""
    usage = response.get("usage") if isinstance(response.get("usage"), Mapping) else {}
    choices = response.get("choices") if isinstance(response.get("choices"), Sequence) else ()
    first_choice = choices[0] if choices and isinstance(choices[0], Mapping) else {}
    msg = first_choice.get("message") if isinstance(first_choice.get("message"), Mapping) else {}

    finish_reason = str(first_choice.get("finish_reason") or response.get("finish_reason") or "unknown").strip() or "unknown"

    ptd = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), Mapping) else {}
    cached_tokens = _safe_int(
        ptd.get("cached_tokens") if ptd.get("cached_tokens") is not None else usage.get("cached_tokens")
    )
    raw_prompt = _safe_int(usage.get("prompt_tokens"))
    cache_write = _safe_int(usage.get("input_tokens_cache_write"))
    cache_read = _safe_int(usage.get("input_tokens_cache_read"))
    if raw_prompt > 0:
        prompt_tokens = raw_prompt
    elif cache_write > 0 or cache_read > 0:
        prompt_tokens = _safe_int(usage.get("input_tokens")) + cache_write + cache_read
        if cached_tokens == 0:
            cached_tokens = cache_read
    else:
        prompt_tokens = _safe_int(usage.get("input_tokens"))
    if prompt_tokens > 0 and cached_tokens > prompt_tokens:
        cached_tokens = prompt_tokens

    ctd = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), Mapping) else {}
    reported_comp = _safe_int(
        usage.get("completion_tokens") if usage.get("completion_tokens") is not None else usage.get("output_tokens")
    )
    reported_reas = ctd.get("reasoning_tokens")
    if reported_reas is None:
        reported_reas = usage.get("reasoning_tokens")

    content_text = str(msg.get("content") or "")
    reasoning_text = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    inline_think, visible_text = split_think_and_visible(content_text)
    combined_reas_text = "\n".join(x for x in (reasoning_text, inline_think) if x)

    if reported_reas is not None:
        reas_val = _safe_int(reported_reas)
        reas_src = "reported"
    else:
        reas_val = 0
        reas_src = "none" if not combined_reas_text else "estimated_from_text"

    comp_tokens, reas_tokens, vis_tokens, reas_src = _reconcile_completion_split(
        reported_comp,
        reas_val,
        reasoning_source=reas_src,
        fallback_reasoning_text=combined_reas_text,
        fallback_visible_text=visible_text,
    )

    return CaseTokenTelemetry(
        task_id=str(task_id or response.get("id") or ""),
        suite=str(suite),
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=comp_tokens,
        reasoning_tokens=reas_tokens,
        visible_tokens=vis_tokens,
        finish_reason=finish_reason,
        truncated=is_truncated_finish_reason(finish_reason),
        wall_ms=round(_safe_float(wall_ms), 3),
        episodes=max(1, _safe_int(episodes, 1)),
        passed=passed,
        reasoning_source=reas_src,
    )


def _extract_inspect_sample_usage(sample: Mapping[str, Any]) -> tuple[int, int, int, int, str]:
    """Sum token counts across all models in an Inspect sample.

    Enforces `total_input_tokens = input_tokens + input_tokens_cache_write + input_tokens_cache_read`
    so cached/uncached prompt splits across different inference backends are never undercounted.
    """
    model_usage = sample.get("model_usage")
    prompt_total = 0
    cached_total = 0
    output_total = 0
    reasoning_total = 0
    has_reported_reasoning = False

    if isinstance(model_usage, Mapping):
        for entry in model_usage.values():
            if not isinstance(entry, Mapping):
                continue
            in_tok = _safe_int(entry.get("input_tokens"))
            cw_tok = _safe_int(entry.get("input_tokens_cache_write"))
            cr_tok = _safe_int(entry.get("input_tokens_cache_read"))
            prompt_total += in_tok + cw_tok + cr_tok
            cached_total += cr_tok
            output_total += _safe_int(entry.get("output_tokens"))
            if entry.get("reasoning_tokens") is not None:
                reasoning_total += _safe_int(entry.get("reasoning_tokens"))
                has_reported_reasoning = True

    output_obj = sample.get("output") if isinstance(sample.get("output"), Mapping) else {}
    if prompt_total == 0 and output_total == 0 and isinstance(output_obj.get("usage"), Mapping):
        u = output_obj["usage"]
        in_tok = _safe_int(u.get("input_tokens"))
        cw_tok = _safe_int(u.get("input_tokens_cache_write"))
        cr_tok = _safe_int(u.get("input_tokens_cache_read"))
        prompt_total = in_tok + cw_tok + cr_tok
        cached_total = cr_tok
        output_total = _safe_int(u.get("output_tokens"))
        if u.get("reasoning_tokens") is not None:
            reasoning_total = _safe_int(u.get("reasoning_tokens"))
            has_reported_reasoning = True

    src = "reported" if has_reported_reasoning else "none"
    return prompt_total, cached_total, output_total, reasoning_total, src


def _extract_inspect_score_passed(sample: Mapping[str, Any]) -> bool | None:
    scores = sample.get("scores")
    if not isinstance(scores, Mapping) or not scores:
        return None
    for sc in scores.values():
        if not isinstance(sc, Mapping):
            continue
        val = sc.get("value")
        if val in ("C", "CORRECT", True, 1, 1.0):
            return True
        if val in ("I", "INCORRECT", False, 0, 0.0):
            return False
        if isinstance(val, (int, float)):
            return float(val) >= 1.0
    return None


def extract_from_inspect_sample(sample: Mapping[str, Any], *, suite: str = "") -> CaseTokenTelemetry:
    """Extract canonical per-case telemetry from a decoded Inspect AI sample JSON object."""
    task_id = str(sample.get("id") or sample.get("uuid") or "")
    prompt_tok, cached_tok, out_tok, reas_tok, reas_src = _extract_inspect_sample_usage(sample)

    output_obj = sample.get("output") if isinstance(sample.get("output"), Mapping) else {}
    finish_reason = str(output_obj.get("stop_reason") or sample.get("stop_reason") or "unknown").strip() or "unknown"

    reas_chunks: list[str] = []
    vis_chunks: list[str] = []
    choices = output_obj.get("choices") if isinstance(output_obj.get("choices"), Sequence) else ()
    if choices and isinstance(choices[0], Mapping):
        msg = choices[0].get("message") if isinstance(choices[0].get("message"), Mapping) else {}
        content = msg.get("content")
        if isinstance(content, str):
            inline_think, vis = split_think_and_visible(content)
            if inline_think:
                reas_chunks.append(inline_think)
            if vis:
                vis_chunks.append(vis)
        elif isinstance(content, list):
            for blk in content:
                if not isinstance(blk, Mapping):
                    continue
                btype = str(blk.get("type") or "").lower()
                if btype == "reasoning":
                    txt = str(blk.get("reasoning") or blk.get("text") or "")
                    if txt:
                        reas_chunks.append(txt)
                elif btype == "text":
                    txt = str(blk.get("text") or "")
                    if txt:
                        vis_chunks.append(txt)

    comp_tok, final_reas, final_vis, final_src = _reconcile_completion_split(
        out_tok,
        reas_tok,
        reasoning_source=reas_src,
        fallback_reasoning_text="\n".join(reas_chunks),
        fallback_visible_text="\n".join(vis_chunks),
    )

    working_s = sample.get("working_time")
    if working_s is None:
        working_s = sample.get("total_time")
    if working_s is None:
        working_s = output_obj.get("time")
    wall_ms = round(_safe_float(working_s) * 1000.0, 3)

    messages = sample.get("messages") if isinstance(sample.get("messages"), Sequence) else ()
    assistant_turns = sum(
        1 for m in messages if isinstance(m, Mapping) and str(m.get("role") or "").lower() == "assistant"
    )
    episodes = max(1, assistant_turns)

    return CaseTokenTelemetry(
        task_id=task_id,
        suite=str(suite),
        prompt_tokens=prompt_tok,
        cached_tokens=min(cached_tok, prompt_tok) if prompt_tok > 0 else cached_tok,
        completion_tokens=comp_tok,
        reasoning_tokens=final_reas,
        visible_tokens=final_vis,
        finish_reason=finish_reason,
        truncated=is_truncated_finish_reason(finish_reason, exception_info=sample.get("error")),
        wall_ms=wall_ms,
        episodes=episodes,
        passed=_extract_inspect_score_passed(sample),
        reasoning_source=final_src,
    )


def extract_from_inspect_eval_zip(eval_zip_path: Path, *, suite: str = "") -> list[CaseTokenTelemetry]:
    """Read all per-sample telemetry records from an Inspect AI `.eval` ZIP archive."""
    records: list[CaseTokenTelemetry] = []
    with zipfile.ZipFile(eval_zip_path, "r") as zf:
        eff_suite = suite
        if not eff_suite and "header.json" in zf.namelist():
            try:
                hdr = json.loads(zf.read("header.json").decode("utf-8"))
                eval_meta = hdr.get("eval") if isinstance(hdr.get("eval"), Mapping) else {}
                eff_suite = str(eval_meta.get("task") or eval_zip_path.stem)
            except Exception:
                eff_suite = eval_zip_path.stem
        sample_names = sorted(n for n in zf.namelist() if n.startswith("samples/") and n.endswith(".json"))
        for name in sample_names:
            try:
                data = json.loads(zf.read(name).decode("utf-8"))
            except Exception:
                continue
            if isinstance(data, Mapping):
                records.append(extract_from_inspect_sample(data, suite=eff_suite))
    return records


def _parse_iso_duration_ms(started_at: Any, finished_at: Any) -> float | None:
    if not started_at or not finished_at:
        return None
    try:
        t0 = datetime.fromisoformat(str(started_at).replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(str(finished_at).replace("Z", "+00:00"))
        return max(0.0, (t1 - t0).total_seconds() * 1000.0)
    except ValueError:
        return None


def _extract_harbor_trajectory_reasoning(trajectory_data: Mapping[str, Any] | None) -> tuple[int, str, int, int, int, str]:
    """Aggregate step-level tokens & reasoning text from a Harbor `agent/trajectory.json` dict."""
    if not isinstance(trajectory_data, Mapping):
        return 0, "none", 0, 0, 0, ""
    steps = trajectory_data.get("steps")
    if not isinstance(steps, Sequence):
        return 0, "none", 0, 0, 0, ""

    step_in = 0
    step_cache = 0
    step_out = 0
    step_reas = 0
    has_reported_reas = False
    reas_texts: list[str] = []
    episodes = 0

    for step in steps:
        if not isinstance(step, Mapping):
            continue
        if str(step.get("source") or "").lower() in ("agent", "assistant"):
            episodes += 1
        metrics = step.get("metrics") if isinstance(step.get("metrics"), Mapping) else {}
        usage = step.get("usage") if isinstance(step.get("usage"), Mapping) else metrics
        if isinstance(usage, Mapping):
            ptd = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), Mapping) else {}
            cr_t = _safe_int(
                usage.get("input_tokens_cache_read")
                if usage.get("input_tokens_cache_read") is not None
                else (ptd.get("cached_tokens") if ptd.get("cached_tokens") is not None else usage.get("cached_tokens"))
            )
            cw_t = _safe_int(usage.get("input_tokens_cache_write"))
            raw_prompt = usage.get("prompt_tokens")
            if raw_prompt is not None:
                # OpenAI prompt_tokens already includes cached_tokens; never double-count.
                in_total = _safe_int(raw_prompt)
                if in_total > 0 and cr_t > in_total:
                    cr_t = in_total
            else:
                in_t = _safe_int(usage.get("input_tokens"))
                in_total = in_t + cw_t + cr_t
            step_in += in_total
            step_cache += cr_t
            step_out += _safe_int(usage.get("completion_tokens") if usage.get("completion_tokens") is not None else usage.get("output_tokens"))
            if usage.get("reasoning_tokens") is not None:
                step_reas += _safe_int(usage.get("reasoning_tokens"))
                has_reported_reas = True
        r_txt = step.get("reasoning_content")
        if isinstance(r_txt, str) and r_txt.strip():
            reas_texts.append(r_txt)
        msg_txt = step.get("message")
        if isinstance(msg_txt, str) and "<think>" in msg_txt:
            inline_t, _ = split_think_and_visible(msg_txt)
            if inline_t:
                reas_texts.append(inline_t)

    combined_reas_txt = "\n".join(reas_texts)
    if has_reported_reas:
        return step_reas, "reported", step_in, step_cache, step_out, combined_reas_txt
    if combined_reas_txt:
        return 0, "estimated_from_text", step_in, step_cache, step_out, combined_reas_txt
    return 0, "none", step_in, step_cache, step_out, ""


def extract_from_harbor_trial(
    result_data: Mapping[str, Any],
    *,
    trajectory_data: Mapping[str, Any] | None = None,
    suite: str = "",
) -> CaseTokenTelemetry:
    """Extract canonical per-case telemetry from a Harbor trial `result.json` (+ optional `trajectory.json`)."""
    raw_tid = result_data.get("task_name")
    if not raw_tid:
        tid_obj = result_data.get("task_id")
        raw_tid = (tid_obj.get("path") or tid_obj.get("name")) if isinstance(tid_obj, Mapping) else tid_obj
    task_id = str(raw_tid or result_data.get("trial_name") or "")

    reward = result_data.get("reward")
    vr = result_data.get("verifier_result")
    if reward is None and isinstance(vr, Mapping):
        rewards_map = vr.get("rewards")
        if isinstance(rewards_map, Mapping):
            reward = rewards_map.get("reward")
        if reward is None:
            reward = vr.get("reward")
    passed = bool(result_data.get("resolved") is True or (isinstance(reward, (int, float)) and float(reward) >= 1.0))

    wall_val = result_data.get("duration_sec") or result_data.get("wall_time_s")
    if wall_val is not None:
        wall_ms = _safe_float(wall_val) * 1000.0
    else:
        ae = result_data.get("agent_execution") if isinstance(result_data.get("agent_execution"), Mapping) else {}
        iso_ms = _parse_iso_duration_ms(ae.get("started_at") or result_data.get("started_at"), ae.get("finished_at") or result_data.get("finished_at"))
        wall_ms = iso_ms if iso_ms is not None else 0.0

    ar = result_data.get("agent_result") if isinstance(result_data.get("agent_result"), Mapping) else {}
    meta = ar.get("metadata") if isinstance(ar.get("metadata"), Mapping) else {}
    top_meta = result_data.get("metadata") if isinstance(result_data.get("metadata"), Mapping) else {}

    t_reas, t_src, t_in, t_cache, t_out, t_reas_txt = _extract_harbor_trajectory_reasoning(trajectory_data)

    prompt_tok = _safe_int(ar.get("n_input_tokens") if ar.get("n_input_tokens") is not None else result_data.get("prompt_tokens"))
    if prompt_tok == 0:
        prompt_tok = t_in
    cached_tok = _safe_int(ar.get("n_cache_tokens") if ar.get("n_cache_tokens") is not None else result_data.get("cached_tokens"))
    if cached_tok == 0:
        cached_tok = t_cache
    comp_tok = _safe_int(ar.get("n_output_tokens") if ar.get("n_output_tokens") is not None else result_data.get("completion_tokens"))
    if comp_tok == 0:
        comp_tok = t_out

    episodes = _safe_int(meta.get("n_episodes") if meta.get("n_episodes") is not None else top_meta.get("n_episodes"), 0)
    if episodes <= 0 and isinstance(trajectory_data, Mapping) and isinstance(trajectory_data.get("steps"), Sequence):
        episodes = max(1, sum(1 for s in trajectory_data["steps"] if isinstance(s, Mapping) and str(s.get("source") or "").lower() in ("agent", "assistant")))
    episodes = max(1, episodes)

    exc_info = result_data.get("exception_info")
    raw_fr = str(result_data.get("finish_reason") or ar.get("finish_reason") or ("timeout" if exc_info and "timeout" in str(exc_info).lower() else "stop")).strip() or "unknown"

    final_comp, final_reas, final_vis, final_src = _reconcile_completion_split(
        comp_tok,
        _safe_int(ar.get("n_reasoning_tokens"), t_reas),
        reasoning_source="reported" if ar.get("n_reasoning_tokens") is not None else t_src,
        fallback_reasoning_text=t_reas_txt,
    )

    return CaseTokenTelemetry(
        task_id=task_id,
        suite=str(suite),
        prompt_tokens=prompt_tok,
        cached_tokens=min(cached_tok, prompt_tok) if prompt_tok > 0 else cached_tok,
        completion_tokens=final_comp,
        reasoning_tokens=final_reas,
        visible_tokens=final_vis,
        finish_reason=raw_fr,
        truncated=is_truncated_finish_reason(raw_fr, exception_info=exc_info),
        wall_ms=round(wall_ms, 3),
        episodes=episodes,
        passed=passed,
        reasoning_source=final_src,
    )


def enrich_qsg_case_telemetry(
    case_record: Mapping[str, Any],
    *,
    usage: Mapping[str, Any] | None = None,
    content: str = "",
    reasoning_content: str = "",
    finish_reason: str | None = None,
    wall_ms: float | None = None,
    episodes: int = 1,
) -> dict[str, Any]:
    """Attach canonical per-case `usage` / `reasoning_tokens` / `cached_tokens` fields to a QSG case dict."""
    out = dict(case_record)
    raw_resp: dict[str, Any] = {
        "id": str(out.get("task_id") or out.get("id") or ""),
        "usage": dict(usage) if isinstance(usage, Mapping) else {},
        "choices": [
            {
                "finish_reason": finish_reason or out.get("finish_reason") or "unknown",
                "message": {
                    "content": content or str(out.get("content") or ""),
                    "reasoning_content": reasoning_content or str(out.get("reasoning_content") or ""),
                },
            }
        ],
    }
    if not raw_resp["usage"]:
        out_tok = _safe_int(out.get("output_tokens") if out.get("output_tokens") is not None else out.get("completion_tokens"))
        in_tok = _safe_int(out.get("prompt_tokens"))
        cache_tok = _safe_int(out.get("cached_tokens"))
        reas_tok = out.get("reasoning_tokens")
        u_fallback: dict[str, Any] = {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "prompt_tokens_details": {"cached_tokens": cache_tok},
        }
        if reas_tok is not None:
            u_fallback["completion_tokens_details"] = {"reasoning_tokens": _safe_int(reas_tok)}
        raw_resp["usage"] = u_fallback

    eff_wall_ms = (
        float(wall_ms)
        if wall_ms is not None
        else _safe_float(out.get("wall_ms") if out.get("wall_ms") is not None else out.get("total_ms"))
    )
    tel = extract_from_openai_response(
        raw_resp,
        task_id=str(out.get("task_id") or out.get("id") or ""),
        suite=f"qsg_{out.get('suite') or 'unknown'}",
        wall_ms=eff_wall_ms,
        episodes=episodes,
        passed=bool(out["passed"]) if isinstance(out.get("passed"), bool) else None,
    )
    out.update(
        {
            "prompt_tokens": tel.prompt_tokens,
            "cached_tokens": tel.cached_tokens,
            "completion_tokens": tel.completion_tokens,
            "reasoning_tokens": tel.reasoning_tokens,
            "visible_tokens": tel.visible_tokens,
            "finish_reason": tel.finish_reason,
            "truncated": tel.truncated,
            "wall_ms": tel.wall_ms,
            "episodes": tel.episodes,
            "usage": {
                "prompt_tokens": tel.prompt_tokens,
                "completion_tokens": tel.completion_tokens,
                "prompt_tokens_details": {"cached_tokens": tel.cached_tokens},
                "completion_tokens_details": {"reasoning_tokens": tel.reasoning_tokens},
            },
        }
    )
    return out


def extract_from_qsg_report(qsg_report: Mapping[str, Any]) -> list[CaseTokenTelemetry]:
    """Extract per-case `CaseTokenTelemetry` from a QSG JSON report across `diff`, `tools`, and `needle`."""
    records: list[CaseTokenTelemetry] = []
    results_map = qsg_report.get("results") if isinstance(qsg_report.get("results"), Mapping) else {}
    for suite_name in ("diff", "tools", "needle"):
        cases = results_map.get(suite_name)
        if not isinstance(cases, Sequence):
            continue
        for case in cases:
            if not isinstance(case, Mapping):
                continue
            enriched = enrich_qsg_case_telemetry(
                case,
                usage=case.get("usage") if isinstance(case.get("usage"), Mapping) else None,
                content=str(case.get("content") or ""),
                reasoning_content=str(case.get("reasoning_content") or ""),
                finish_reason=str(case.get("finish_reason") or "unknown"),
                wall_ms=_safe_float(case.get("wall_ms") if case.get("wall_ms") is not None else case.get("total_ms")),
                episodes=_safe_int(case.get("episodes"), 1),
            )
            records.append(
                CaseTokenTelemetry(
                    task_id=str(enriched.get("task_id") or enriched.get("id") or ""),
                    suite=f"qsg_{suite_name}",
                    prompt_tokens=int(enriched["prompt_tokens"]),
                    cached_tokens=int(enriched["cached_tokens"]),
                    completion_tokens=int(enriched["completion_tokens"]),
                    reasoning_tokens=int(enriched["reasoning_tokens"]),
                    visible_tokens=int(enriched["visible_tokens"]),
                    finish_reason=str(enriched["finish_reason"]),
                    truncated=bool(enriched["truncated"]),
                    wall_ms=float(enriched["wall_ms"]),
                    episodes=int(enriched["episodes"]),
                    passed=bool(case["passed"]) if isinstance(case.get("passed"), bool) else None,
                    reasoning_source="reported" if case.get("reasoning_tokens") is not None or (isinstance(case.get("usage"), Mapping) and isinstance(case["usage"].get("completion_tokens_details"), Mapping)) else "estimated_from_text",
                )
            )
    return records


def summarize_suite_telemetry(records: Sequence[CaseTokenTelemetry]) -> dict[str, Any]:
    """Compute aggregate token, reasoning-share, cache-hit, and truncation stats for a suite."""
    if not records:
        return {
            "n_cases": 0,
            "prompt_tokens_total": 0,
            "cached_tokens_total": 0,
            "cache_hit_rate": 0.0,
            "completion_tokens_total": 0,
            "reasoning_tokens_total": 0,
            "visible_tokens_total": 0,
            "reasoning_share": 0.0,
            "truncated_count": 0,
            "truncated_rate": 0.0,
            "wall_ms_total": 0.0,
            "episodes_total": 0,
            "solved_count": 0,
            "solved_median_completion_tokens": 0.0,
            "failed_median_completion_tokens": 0.0,
        }
    p_tot = sum(r.prompt_tokens for r in records)
    c_tot = sum(r.cached_tokens for r in records)
    out_tot = sum(r.completion_tokens for r in records)
    reas_tot = sum(r.reasoning_tokens for r in records)
    vis_tot = sum(r.visible_tokens for r in records)
    trunc_cnt = sum(1 for r in records if r.truncated)
    solved = [r.completion_tokens for r in records if r.passed is True]
    failed = [r.completion_tokens for r in records if r.passed is False]
    return {
        "n_cases": len(records),
        "prompt_tokens_total": p_tot,
        "cached_tokens_total": c_tot,
        "cache_hit_rate": round(c_tot / p_tot, 6) if p_tot > 0 else 0.0,
        "completion_tokens_total": out_tot,
        "reasoning_tokens_total": reas_tot,
        "visible_tokens_total": vis_tot,
        "reasoning_share": round(reas_tot / out_tot, 6) if out_tot > 0 else 0.0,
        "truncated_count": trunc_cnt,
        "truncated_rate": round(trunc_cnt / len(records), 6),
        "wall_ms_total": round(sum(r.wall_ms for r in records), 3),
        "episodes_total": sum(r.episodes for r in records),
        "solved_count": len(solved),
        "solved_median_completion_tokens": float(statistics.median(solved)) if solved else 0.0,
        "failed_median_completion_tokens": float(statistics.median(failed)) if failed else 0.0,
    }
