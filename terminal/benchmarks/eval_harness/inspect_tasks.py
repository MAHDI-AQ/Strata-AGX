#!/usr/bin/env python3
"""Off-Box Inspect AI Task Definitions (Tier 2, Tier 3, and `--track vision`) for Strata-AGX.

Compatible with `inspect-ai==0.3.294` inside `mf-agx-eval-offbox:py312` AND importable on
host Python without `inspect_ai` installed (lightweight fallback decorators/dataclasses).

Enforces:
- Gateway-Only Traffic Law (refuses raw engine port :8096).
- PERMANENT MODEL BAN (refuses any Anthropic/Claude model identifier).
- Fail-closed `--fail-on-error=0.05` and Caddy internal CA TLS mounting (`ca_cert_path` / `AGX_GATEWAY_CA_CERT`).
- Process-group child-tree kill on sandboxed code execution timeouts + `entry_point.isidentifier()`.
- Zero LLM-as-judge scorers across all 8 pinned datasets in `datasets/manifest.lock.json`.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import keyword
import os
import re
import signal
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.eval_harness.dataset_loader import (
    assert_no_banned_model_identifier,
    load_gpqa_diamond_samples,
    load_ifeval_samples,
    load_livecodebench_samples,
    load_math500_samples,
    load_mbppplus_samples,
    load_mmlu_pro_samples,
    load_arabic_mmlu_samples,
    load_arc_challenge_samples,
    load_bbh_samples,
    load_bfcl_multiturn_samples,
    load_cruxeval_samples,
    load_deep_context_samples,
    load_global_mmlu_lite_samples,
    load_gsm8k_samples,
    load_hle_samples,
    load_openai_mrcr_samples,
    load_pinned_task_rows,
    load_supergpqa_samples,
)
from benchmarks.eval_harness.scorecard_stats import (
    extract_thinking_tokens_and_body,
    validate_strict_json_or_tool_call,
)
from benchmarks.serving_eval.agx_stateful_goodput_sweep import validate_gateway_base_url

try:
    from inspect_ai import Task, task
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.model import ChatMessageUser, ContentImage, ContentText
    from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer
    from inspect_ai.solver import generate, system_message

    INSPECT_AI_AVAILABLE = True
except ImportError:  # pragma: no cover - host fallback when inspect_ai lives only inside offbox container
    INSPECT_AI_AVAILABLE = False

    def task(fn: Callable[..., Any]) -> Callable[..., Any]:
        fn._is_inspect_task = True  # type: ignore[attr-defined]
        return fn

    def scorer(*_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return _wrap

    def accuracy() -> str:
        return "accuracy"

    class Sample:  # type: ignore[no-redef]
        def __init__(self, *, input: Any, target: Any = "", id: str = "", metadata: dict[str, Any] | None = None):
            self.input = input
            self.target = target
            self.id = id
            self.metadata = metadata or {}

    class MemoryDataset(list):  # type: ignore[no-redef]
        def __init__(self, samples: list[Sample], name: str = ""):
            super().__init__(samples)
            self.name = name

    class Task:  # type: ignore[no-redef]
        def __init__(self, *, dataset: Any, solver: Any = None, scorer: Any = None, metadata: dict[str, Any] | None = None):
            self.dataset = dataset
            self.solver = solver
            self.scorer = scorer
            self.metadata = metadata or {}

    def generate(*_args: Any, **_kwargs: Any) -> str:
        return "generate"

    def system_message(*_args: Any, **_kwargs: Any) -> str:
        return "system_message"

    class Target:  # type: ignore[no-redef]
        def __init__(self, target: Any = ""):
            self.text = str(target)

    class Score:  # type: ignore[no-redef]
        def __init__(self, *, value: Any, answer: str | None = None, metadata: dict[str, Any] | None = None):
            self.value = value
            self.answer = answer
            self.metadata = metadata or {}

    CORRECT = "C"
    INCORRECT = "I"



_RAW_MEMORY_DATASET = MemoryDataset


def _ensure_unique_sample_ids(samples: list[Sample]) -> list[Sample]:
    """Disambiguate duplicate Sample.id values so Inspect AI never fails on repeated upstream IDs."""
    seen: set[str] = set()
    counts: dict[str, int] = {}
    out: list[Sample] = []
    for idx, s in enumerate(samples):
        raw_val = getattr(s, "id", None)
        base_id = str(raw_val).strip() if raw_val is not None and str(raw_val).strip() else f"sample_{idx}"
        cnt = counts.get(base_id, 0)
        counts[base_id] = cnt + 1
        sid = base_id if cnt == 0 else f"{base_id}__dup{cnt}"
        while sid in seen:
            cnt += 1
            counts[base_id] = cnt + 1
            sid = f"{base_id}__dup{cnt}"
        seen.add(sid)
        if sid != getattr(s, "id", None):
            s = Sample(
                id=sid,
                input=s.input,
                target=s.target,
                metadata=dict(getattr(s, "metadata", None) or {}),
            )
        out.append(s)
    return out


def MemoryDataset(samples: list[Sample], name: str = "", **kwargs: Any) -> Any:  # type: ignore[no-redef]
    return _RAW_MEMORY_DATASET(_ensure_unique_sample_ids(list(samples)), name=name, **kwargs)
def _strip_markdown_fences(body: str) -> str:
    if "```" not in body:
        return body
    blocks: list[str] = []
    in_fence = False
    cur: list[str] = []
    for ln in body.splitlines():
        if ln.strip().startswith("```"):
            if in_fence:
                blocks.append("\n".join(cur))
                cur = []
                in_fence = False
            else:
                in_fence = True
        elif in_fence:
            cur.append(ln)
    return "\n\n".join(blocks) if blocks else body


def score_mrcr_completion_deterministic(completion: str, expected_answer: str, required_prefix: str = "") -> bool:
    """Deterministic `openai/mrcr` exact/prefix-anchored disambiguation check (zero LLM judge)."""
    _, stripped, collapsed = extract_thinking_tokens_and_body(completion or "")
    if collapsed or not stripped:
        return False
    norm_out = " ".join(stripped.split())
    norm_ans = " ".join((expected_answer or "").split())
    if not norm_ans:
        return False
    if required_prefix and not norm_out.startswith(required_prefix):
        return False
    return norm_ans in norm_out


def _kill_child_process_tree(proc: subprocess.Popen[str]) -> None:
    """Kill ONLY the spawned sandboxed child process group/tree (never self or ancestors)."""
    if proc.pid <= 0 or proc.pid == os.getpid():
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=5,
                check=False,
            )
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def score_python_code_pass_at_1(completion: str, test_harness_code: str, entry_point: str, *, timeout_s: float = 10.0) -> bool:
    """Execute generated Python function + unit tests inside an isolated process-group sandbox."""
    if not isinstance(entry_point, str) or not entry_point.isidentifier() or keyword.iskeyword(entry_point):
        return False
    _, body, collapsed = extract_thinking_tokens_and_body(completion or "")
    if collapsed or not body:
        return False
    code_text = _strip_markdown_fences(body)
    script = f"{code_text}\n\n{test_harness_code}\n\nif 'check' in globals():\n    check({entry_point})\n"

    with tempfile.TemporaryDirectory(prefix="agx_exec_eval_") as tmp:
        test_file = Path(tmp) / "eval_solution.py"
        test_file.write_text(script, encoding="utf-8")
        clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        popen_kwargs: dict[str, Any] = {
            "cwd": tmp,
            "env": clean_env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "stdin": subprocess.DEVNULL,
            "text": True,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen([sys.executable, "-I", str(test_file)], **popen_kwargs)
        try:
            proc.communicate(timeout=timeout_s)
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            _kill_child_process_tree(proc)
            return False


def extract_normalized_tool_calls(state: Any) -> list[dict[str, Any]]:
    """Extract and normalize tool calls from Inspect `state.output.message.tool_calls` or OpenAI dicts."""
    output_obj = getattr(state, "output", None)
    if output_obj is None:
        return []
    msg_obj = getattr(output_obj, "message", None)
    raw_tcs = getattr(msg_obj, "tool_calls", None)
    if raw_tcs is None:
        raw_tcs = getattr(output_obj, "tool_calls", None)
    if not isinstance(raw_tcs, (list, tuple)):
        return []

    normalized: list[dict[str, Any]] = []
    for tc in raw_tcs:
        if isinstance(tc, Mapping):
            fn_obj = tc.get("function")
            if isinstance(fn_obj, Mapping):
                normalized.append({"function": {"name": fn_obj.get("name"), "arguments": fn_obj.get("arguments", "{}")}})
            else:
                normalized.append({"function": {"name": tc.get("name") or tc.get("function"), "arguments": tc.get("arguments", "{}")}})
        else:
            fn_name = getattr(tc, "function", None)
            if not isinstance(fn_name, str):
                fn_inner = getattr(tc, "function", None)
                fn_name = getattr(fn_inner, "name", None)
                fn_args = getattr(fn_inner, "arguments", "{}")
            else:
                fn_args = getattr(tc, "arguments", "{}")
            normalized.append({"function": {"name": fn_name, "arguments": fn_args}})
    return normalized


@scorer(metrics=[accuracy()])
def deterministic_mrcr_scorer():
    async def _score(state: Any, target: Target) -> Score:
        raw_out = state.output.completion if hasattr(state, "output") and state.output else ""
        meta = getattr(state, "metadata", None) or {}
        req_prefix = str(meta.get("random_string_to_prepend") or "")
        ok = score_mrcr_completion_deterministic(raw_out, target.text, req_prefix)
        return Score(value=CORRECT if ok else INCORRECT, answer=raw_out[:256])

    return _score


@scorer(metrics=[accuracy()])
def deterministic_schema_scorer():
    async def _score(state: Any, _target: Target) -> Score:
        raw_out = state.output.completion if hasattr(state, "output") and state.output else ""
        norm_tcs = extract_normalized_tool_calls(state)
        meta = getattr(state, "metadata", None) or {}
        payload: dict[str, Any] = {"content": raw_out}
        if norm_tcs:
            payload["tool_calls"] = norm_tcs
        elif meta.get("allowed_tools") and raw_out.strip():
            _, stripped, collapsed = extract_thinking_tokens_and_body(raw_out)
            if not collapsed and stripped:
                cand_txt = _strip_markdown_fences(stripped).strip()
                try:
                    parsed = json.loads(cand_txt)
                    if isinstance(parsed, Mapping) and "name" in parsed:
                        payload["tool_calls"] = [dict(parsed)]
                    elif isinstance(parsed, list) and parsed and all(isinstance(x, Mapping) and "name" in x for x in parsed):
                        payload["tool_calls"] = [dict(x) for x in parsed]
                except (TypeError, ValueError):
                    pass
        ok = validate_strict_json_or_tool_call(
            payload,
            expected_schema=meta.get("json_schema"),
            allowed_tool_names=meta.get("allowed_tools"),
            tool_schemas=meta.get("tool_schemas"),
        )
        return Score(value=CORRECT if ok else INCORRECT, answer=raw_out[:256])

    return _score


@scorer(metrics=[accuracy()])
def deterministic_exec_code_scorer():
    async def _score(state: Any, _target: Target) -> Score:
        raw_out = state.output.completion if hasattr(state, "output") and state.output else ""
        meta = getattr(state, "metadata", None) or {}
        ok = score_python_code_pass_at_1(
            raw_out,
            str(meta.get("test") or ""),
            str(meta.get("entry_point") or "solution"),
        )
        return Score(value=CORRECT if ok else INCORRECT, answer=raw_out[:256])

    return _score


@scorer(metrics=[accuracy()])
def deterministic_exact_answer_scorer():
    async def _score(state: Any, target: Target) -> Score:
        raw_out = state.output.completion if hasattr(state, "output") and state.output else ""
        r_toks, stripped, collapsed = extract_thinking_tokens_and_body(raw_out)
        ok = (not collapsed) and bool(stripped) and (target.text.strip().lower() in stripped.strip().lower())
        return Score(
            value=CORRECT if ok else INCORRECT,
            answer=stripped[:256],
            metadata={"reasoning_tokens": r_toks, "collapsed": collapsed},
        )

    return _score


@scorer(metrics=[accuracy()])
def deterministic_ruler_scorer():
    async def _score(state: Any, _target: Target) -> Score:
        raw_out = state.output.completion if hasattr(state, "output") and state.output else ""
        _, stripped, collapsed = extract_thinking_tokens_and_body(raw_out)
        meta = getattr(state, "metadata", None) or {}
        needles = [str(n) for n in (meta.get("expected_needles") or ()) if str(n)]
        ok = (not collapsed) and bool(stripped) and bool(needles) and all(n in stripped for n in needles)
        return Score(value=CORRECT if ok else INCORRECT, answer=stripped[:256])

    return _score


@scorer(metrics=[accuracy()])
def deterministic_locodiff_scorer():
    async def _score(state: Any, target: Target) -> Score:
        raw_out = state.output.completion if hasattr(state, "output") and state.output else ""
        _, stripped, collapsed = extract_thinking_tokens_and_body(raw_out)
        norm_patch = _strip_markdown_fences(stripped).replace("\r\n", "\n").strip()
        observed_sha = hashlib.sha256(norm_patch.encode("utf-8")).hexdigest()
        ok = (not collapsed) and bool(norm_patch) and (observed_sha == target.text.strip().lower())
        return Score(value=CORRECT if ok else INCORRECT, answer=observed_sha)

    return _score


@task
def agx_tier2_mrcr_task(
    cache_dir: str | None = None,
    rungs: tuple[int, ...] = (20000, 50000, 100000, 200000, 260000, 400000),
    concurrency: int = 1,
) -> Task:
    """Inspect AI Tier 2 Long-Context `openai/mrcr` Task."""
    root = Path(cache_dir) if cache_dir else None
    mrcr_rows = load_openai_mrcr_samples(cache_root=root, rungs=rungs, concurrency=concurrency)
    samples = [
        Sample(
            id=row.task_id,
            input=row.prompt,
            target=row.answer,
            metadata={
                "n_needles": row.n_needles,
                "context_tokens_rung": row.context_tokens_rung,
                "concurrency": row.concurrency,
                "random_string_to_prepend": row.random_string_to_prepend,
            },
        )
        for row in mrcr_rows
    ]
    return Task(
        dataset=MemoryDataset(samples, name="openai_mrcr_tier2"),
        solver=[generate()],
        scorer=deterministic_mrcr_scorer(),
        metadata={"tier": 2, "pillar": 2, "dataset": "openai/mrcr"},
    )


@task
def agx_tier2_coding_and_schema_task(cache_dir: str | None = None) -> Task:
    """Inspect AI Tier 2 Executed Coding (`evalplus/humanevalplus`) Task."""
    root = Path(cache_dir) if cache_dir else None
    code_rows = load_pinned_task_rows("evalplus/humanevalplus", cache_root=root)
    samples = [
        Sample(
            id=str(r["task_id"]),
            input=str(r["prompt"]),
            target=str(r["entry_point"]),
            metadata={"entry_point": r["entry_point"], "test": r["test"]},
        )
        for r in code_rows
    ]
    return Task(
        dataset=MemoryDataset(samples, name="evalplus_humanevalplus_tier2"),
        solver=[generate()],
        scorer=deterministic_exec_code_scorer(),
        metadata={"tier": 2, "pillar": 4, "dataset": "evalplus/humanevalplus"},
    )


def _format_bfcl_prompt(row: Mapping[str, Any]) -> str:
    msgs = row.get("messages")
    if isinstance(msgs, str):
        user_text = msgs
    elif isinstance(msgs, (list, tuple)):
        user_text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" if isinstance(m, Mapping) else str(m)
            for m in msgs
        )
    else:
        user_text = str(msgs or "")
    tools = row.get("tools") or ()
    if not tools:
        return user_text
    return (
        "Available tools (JSON schema):\n"
        + json.dumps(list(tools), ensure_ascii=False, indent=2)
        + "\n\nRequest:\n"
        + user_text
        + '\n\nRespond ONLY with a valid JSON object of the form {"name": "<tool_name>", "arguments": {<args>}}.'
    )


@task
def agx_tier2_bfcl_schema_task(cache_dir: str | None = None) -> Task:
    """Inspect AI Tier 2 Strict Function Calling & JSON Schema (`gorilla-llm/bfcl`) Task."""
    root = Path(cache_dir) if cache_dir else None
    bfcl_rows = load_pinned_task_rows("gorilla-llm/bfcl", cache_root=root)
    samples = [
        Sample(
            id=str(r["task_id"]),
            input=_format_bfcl_prompt(r),
            target="strict_schema",
            metadata={
                "json_schema": r["json_schema"],
                "tool_schemas": r.get("tool_schemas") or {},
                "allowed_tools": [
                    str(t["name"]) for t in (r.get("tools") or ()) if isinstance(t, Mapping) and t.get("name")
                ],
            },
        )
        for r in bfcl_rows
    ]
    return Task(
        dataset=MemoryDataset(samples, name="bfcl_strict_schema_tier2"),
        solver=[generate()],
        scorer=deterministic_schema_scorer(),
        metadata={"tier": 2, "pillar": 4, "dataset": "gorilla-llm/bfcl"},
    )


@task
def agx_tier2_livebench_reasoning_task(cache_dir: str | None = None) -> Task:
    """Inspect AI Tier 2 `<think>` Budget Stability & Exact Reasoning (`livebench/reasoning`) Task."""
    root = Path(cache_dir) if cache_dir else None
    lb_rows = load_pinned_task_rows("livebench/reasoning", cache_root=root)
    samples = [
        Sample(
            id=str(r["task_id"]),
            input=str(r["prompt"]),
            target=str(r["ground_truth"]),
            metadata={"suite": "livebench_reasoning"},
        )
        for r in lb_rows
    ]
    return Task(
        dataset=MemoryDataset(samples, name="livebench_reasoning_tier2"),
        solver=[generate()],
        scorer=deterministic_exact_answer_scorer(),
        metadata={"tier": 2, "pillar": 3, "dataset": "livebench/reasoning"},
    )


@task
def agx_tier3_deep_audit_task(cache_dir: str | None = None) -> Task:
    """Inspect AI Tier 3 Non-Literal Long-Context Recall (`adobe-research/nolima`) Task."""
    root = Path(cache_dir) if cache_dir else None
    nolima_rows = load_pinned_task_rows("adobe-research/nolima", cache_root=root)
    samples = [
        Sample(
            id=str(r["task_id"]),
            input=str(r["prompt"]),
            target=str(r["answer"]),
            metadata={"context_tokens_rung": int(r["context_tokens_rung"]), "suite": "nolima"},
        )
        for r in nolima_rows
    ]
    return Task(
        dataset=MemoryDataset(samples, name="tier3_nolima_longctx"),
        solver=[generate()],
        scorer=deterministic_exact_answer_scorer(),
        metadata={"tier": 3, "pillar": 2, "dataset": "adobe-research/nolima"},
    )


@task
def agx_tier3_ruler_task(cache_dir: str | None = None) -> Task:
    """Inspect AI Tier 3 Multi-Needle `NVIDIA/RULER` (`20k..480k`) Task."""
    root = Path(cache_dir) if cache_dir else None
    ruler_rows = load_pinned_task_rows("nvidia/ruler", cache_root=root)
    samples = [
        Sample(
            id=str(r["task_id"]),
            input=str(r["prompt"]),
            target=",".join(str(x) for x in r["expected_needles"]),
            metadata={
                "expected_needles": list(r["expected_needles"]),
                "context_tokens_rung": int(r["context_tokens_rung"]),
                "suite": "nvidia_ruler",
            },
        )
        for r in ruler_rows
    ]
    return Task(
        dataset=MemoryDataset(samples, name="tier3_nvidia_ruler"),
        solver=[generate()],
        scorer=deterministic_ruler_scorer(),
        metadata={"tier": 3, "pillar": 2, "dataset": "nvidia/ruler"},
    )


@task
def agx_tier3_locodiff_task(cache_dir: str | None = None) -> Task:
    """Inspect AI Tier 3 Multi-File Git History Reconstruction (`AbanteAI/LoCoDiff-bench`) Task."""
    root = Path(cache_dir) if cache_dir else None
    loco_rows = load_pinned_task_rows("abanteai/locodiff-bench", cache_root=root)
    samples = [
        Sample(
            id=str(r["task_id"]),
            input=str(r["prompt"]),
            target=str(r["expected_patch_sha256"]),
            metadata={"context_tokens_rung": int(r["context_tokens_rung"]), "suite": "locodiff"},
        )
        for r in loco_rows
    ]
    return Task(
        dataset=MemoryDataset(samples, name="tier3_locodiff_bench"),
        solver=[generate()],
        scorer=deterministic_locodiff_scorer(),
        metadata={"tier": 3, "pillar": 2, "dataset": "abanteai/locodiff-bench"},
    )


@task
def agx_vision_track_task(cache_dir: str | None = None) -> Task:
    """Inspect AI `--track vision` Multimodal Evaluation Task (`MMMU/MMMU` pinned offline cache)."""
    root = Path(cache_dir) if cache_dir else None
    vis_rows = load_pinned_task_rows("mmmu/vision", cache_root=root)
    samples: list[Sample] = []
    for r in vis_rows:
        prompt_text = str(r["prompt"])
        if r.get("options"):
            prompt_text += f"\n\nOptions: {r['options']}\nReply with only the single option letter (e.g., A, B, C, or D)."
        b64_img = str(r["image_base64"])
        mime = str(r.get("image_mime") or "").strip()
        if not mime:
            if b64_img.startswith("/9j/"):
                mime = "image/jpeg"
            elif b64_img.startswith("UklGR"):
                mime = "image/webp"
            elif b64_img.startswith("R0lGOD"):
                mime = "image/gif"
            else:
                mime = "image/png"
        data_uri = f"data:{mime};base64,{b64_img}"
        if INSPECT_AI_AVAILABLE:
            msg_in: Any = [
                ChatMessageUser(
                    content=[
                        ContentText(text=prompt_text),
                        ContentImage(image=data_uri),
                    ]
                )
            ]
        else:
            msg_in = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ]
        samples.append(
            Sample(
                id=str(r["task_id"]),
                input=msg_in,
                target=str(r["answer"]),
                metadata={"image_sha256": r["image_sha256"], "track": "vision"},
            )
        )
    return Task(
        dataset=MemoryDataset(samples, name="agx_vision_mmmu"),
        solver=[generate()],
        scorer=deterministic_exact_answer_scorer(),
        metadata={"tier": 3, "track": "vision", "dataset": "mmmu/vision"},
    )


def resolve_gateway_ca_cert(ca_cert_path: Path | None = None) -> Path | None:
    if ca_cert_path is not None:
        return Path(ca_cert_path)
    env_ca = os.environ.get("AGX_GATEWAY_CA_CERT", "").strip()
    return Path(env_ca) if env_ca else None


DOCKER_HARDENING_FLAGS: tuple[str, ...] = (
    "--pull=never",
    "--cap-drop",
    "ALL",
    "--security-opt",
    "no-new-privileges",
    "--memory",
    "4g",
    "--memory-swap",
    "4g",
    "--cpus",
    "2",
    "--pids-limit",
    "256",
)


def enforce_deep_context_concurrency(max_connections: int, context_tokens: int | None = None) -> int:
    """Cap concurrency at 2 for >=200K deep-context rungs to prevent KV-resident thrash."""
    conn = max(1, int(max_connections))
    if context_tokens is not None and int(context_tokens) >= 200000:
        return min(conn, 2)
    return conn


def run_docker_command_bounded(
    cmd: list[str],
    *,
    container_name: str,
    timeout_s: float = 1800.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> subprocess.CompletedProcess[str]:
    """Run a docker command with outer wall timeout and guaranteed `docker kill` cleanup on timeout."""
    eff_cmd = list(cmd)
    if len(eff_cmd) >= 2 and eff_cmd[0] == "docker" and eff_cmd[1] == "run" and "--name" not in eff_cmd:
        eff_cmd[2:2] = ["--name", container_name]
    env = dict(os.environ)
    env["MSYS_NO_PATHCONV"] = "1"
    try:
        return runner(
            eff_cmd,
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        try:
            runner(["docker", "kill", container_name], capture_output=True, text=True, timeout=10.0, check=False, env=env)
        except Exception:
            pass
        try:
            runner(["docker", "rm", "-f", container_name], capture_output=True, text=True, timeout=10.0, check=False, env=env)
        except Exception:
            pass
        raise TimeoutError(f"HARNESS_TIMEOUT: container {container_name} exceeded {timeout_s}s and was killed") from exc


def build_sandbox_exec_docker_command(
    *,
    exec_argv: list[str],
    work_dir: Path,
    container_name: str | None = None,
    docker_image: str = "mf-agx-eval-offbox:py312",
) -> list[str]:
    """Build hardened `--network none` pure code-execution sandbox container command."""
    if not exec_argv:
        raise ValueError("exec_argv must be non-empty")
    return [
        "docker",
        "run",
        "--rm",
        *DOCKER_HARDENING_FLAGS,
        "--network",
        "none",
        *(["--name", container_name] if container_name else []),
        "-v",
        f"{work_dir.resolve()}:/sandbox:rw",
        "-w",
        "/sandbox",
        docker_image,
        *exec_argv,
    ]


def build_inspect_docker_command(
    *,
    task_target: str,
    base_url: str,
    model: str,
    cache_dir: Path,
    log_dir: Path,
    max_connections: int = 8,
    temperature: float = 0.7,
    epochs: int = 1,
    seed: int | None = None,
    timeout_s: int = 300,
    attempt_timeout_s: int = 300,
    max_retries: int = 1,
    max_tokens: int = 4096,
    limit: int | None = None,
    sample_shuffle: int | None = None,
    extra_inspect_args: tuple[str, ...] | list[str] = (),
    context_tokens: int | None = None,
    network_none: bool = False,
    container_name: str | None = None,
    hf_home_dir: Path | None = None,
    env_file: Path | None = None,
    ca_cert_path: Path | None = None,
    docker_image: str = "mf-agx-eval-offbox:py312",
) -> list[str]:
    """Build hardened off-box `docker run ... inspect eval` command via GPUStack gateway."""
    clean_url = validate_gateway_base_url(base_url)
    clean_model = assert_no_banned_model_identifier(model)
    inspect_model = clean_model if clean_model.startswith(("openai/", "openai-api/")) else f"openai/{clean_model}"
    assert_no_banned_model_identifier(inspect_model)

    if not (1 <= int(timeout_s) <= 300):
        raise ValueError(f"Inspect per-request timeout_s must be in [1, 300], got {timeout_s}")
    if not (1 <= int(attempt_timeout_s) <= 300):
        raise ValueError(f"Inspect attempt_timeout_s must be in [1, 300], got {attempt_timeout_s}")
    if not (0 <= int(max_retries) <= 1):
        raise ValueError(f"Inspect max_retries must be in [0, 1], got {max_retries}")
    if int(max_tokens) < 1:
        raise ValueError(f"Inspect max_tokens must be >= 1, got {max_tokens}")

    eff_conn = enforce_deep_context_concurrency(max_connections, context_tokens)

    cmd = [
        "docker",
        "run",
        "--rm",
        *DOCKER_HARDENING_FLAGS,
        "--network",
        "none" if network_none else "bridge",
        *(["--name", container_name] if container_name else []),
        "-e",
        f"OPENAI_BASE_URL={clean_url}",
        "-e",
        "AGX_DATASET_CACHE_DIR=/cache",
        "-e",
        "HF_DATASETS_OFFLINE=1",
        "-e",
        "PYTHONPATH=/workspace/terminal",
        "-w",
        "/workspace",
        "-v",
        f"{_REPO_ROOT.parent.resolve()}:/workspace:ro",
        "-v",
        f"{cache_dir.resolve()}:/cache:ro",
        "-v",
        f"{log_dir.resolve()}:/logs",
    ]
    raw_hf = str(hf_home_dir) if hf_home_dir is not None else os.environ.get("HF_HOME", "").strip()
    if raw_hf and Path(raw_hf).expanduser().is_dir():
        cmd.extend([
            "-v",
            f"{Path(raw_hf).expanduser().resolve()}:/hf-cache:ro",
            "-e",
            "HF_HOME=/hf-cache",
            "-e",
            "HF_HUB_OFFLINE=1",
        ])
    resolved_ca = resolve_gateway_ca_cert(ca_cert_path)
    if resolved_ca is not None:
        cmd.extend([
            "-v",
            f"{resolved_ca.resolve()}:/etc/ssl/certs/gateway-ca.crt:ro",
        ])
    if env_file is not None:
        cmd.extend(["--env-file", str(env_file.resolve())])
    inspect_argv = [
        "inspect",
        "eval",
        task_target,
        "--model",
        inspect_model,
        "--max-connections",
        str(eff_conn),
        "--temperature",
        str(float(temperature)),
        "--epochs",
        str(int(epochs)),
        "--timeout",
        str(int(timeout_s)),
        "--attempt-timeout",
        str(int(attempt_timeout_s)),
        "--max-retries",
        str(int(max_retries)),
        "--max-tokens",
        str(int(max_tokens)),
        *(["--limit", str(int(limit))] if limit is not None else []),
        *(["--sample-shuffle", str(int(sample_shuffle))] if sample_shuffle is not None else []),
        *(["--seed", str(int(seed))] if seed is not None else []),
        *(list(extra_inspect_args)),
        "--log-dir",
        "/logs",
        "--fail-on-error=0.05",
    ]
    if resolved_ca is not None:
        cmd.extend([
            docker_image,
            "sh",
            "-c",
            "cat /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/gateway-ca.crt > /tmp/combined-ca.crt "
            "&& export SSL_CERT_FILE=/tmp/combined-ca.crt REQUESTS_CA_BUNDLE=/tmp/combined-ca.crt "
            'AGX_GATEWAY_CA_CERT=/tmp/combined-ca.crt && exec "$@"',
            "_",
            *inspect_argv,
        ])
    else:
        cmd.extend([docker_image, *inspect_argv])
    return cmd


def run_inspect_suite(
    *,
    task_target: str,
    base_url: str,
    model: str,
    cache_dir: Path,
    log_dir: Path,
    max_connections: int = 8,
    temperature: float = 0.0,
    epochs: int = 1,
    seed: int | None = 42,
    request_timeout_s: int = 300,
    attempt_timeout_s: int = 300,
    max_retries: int = 1,
    max_tokens: int = 4096,
    limit: int | None = None,
    context_tokens: int | None = None,
    hf_home_dir: Path | None = None,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    docker_image: str = "mf-agx-eval-offbox:py312",
    outer_timeout_s: float = 1800.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> subprocess.CompletedProcess[str]:
    """Execute an Inspect AI suite inside a hardened container with outer timeout & docker kill."""
    log_dir.mkdir(parents=True, exist_ok=True)
    env_path: Path | None = None
    cname = f"agx-inspect-{uuid.uuid4().hex[:8]}"
    try:
        if api_key:
            fd, raw_tmp = tempfile.mkstemp(prefix="agx_inspect_env_", suffix=".env")
            os.close(fd)
            env_path = Path(raw_tmp)
            env_path.write_text(f"OPENAI_API_KEY={api_key}\n", encoding="utf-8")

        cmd = build_inspect_docker_command(
            task_target=task_target,
            base_url=base_url,
            model=model,
            cache_dir=cache_dir,
            log_dir=log_dir,
            max_connections=max_connections,
            temperature=temperature,
            epochs=epochs,
            seed=seed,
            timeout_s=request_timeout_s,
            attempt_timeout_s=attempt_timeout_s,
            max_retries=max_retries,
            max_tokens=max_tokens,
            limit=limit,
            context_tokens=context_tokens,
            container_name=cname,
            hf_home_dir=hf_home_dir,
            env_file=env_path,
            ca_cert_path=ca_cert_path,
            docker_image=docker_image,
        )
        proc = run_docker_command_bounded(
            cmd,
            container_name=cname,
            timeout_s=outer_timeout_s,
            runner=runner,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"inspect container exited {proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
        return proc
    finally:
        if env_path is not None and env_path.exists():
            try:
                env_path.unlink()
            except OSError:
                pass


_MMLU_CHOICE_PATTERNS = (
    re.compile(r"\\boxed\{\s*(?:\\text\{)?\*{0,2}\(?([A-J])\)?\*{0,2}\}?\s*\}", re.IGNORECASE),
    re.compile(r"(?:final\s+|correct\s+)?answer\s*(?:is|:)\s*\*{0,2}\(?([A-J])\)?\*{0,2}(?:\b|[.)])", re.IGNORECASE),
    re.compile(r"^\s*\*{0,2}\(?([A-J])\)?\*{0,2}\s*$", re.MULTILINE),
)


def score_mmlu_pro_choice(completion: str, expected_letter: str) -> bool:
    """Deterministic MMLU-Pro A-J multiple-choice extraction and comparison."""
    _, stripped, collapsed = extract_thinking_tokens_and_body(completion or "")
    if collapsed or not stripped:
        return False
    exp = (expected_letter or "").strip().upper()
    if len(exp) != 1 or exp not in "ABCDEFGHIJ":
        return False
    for pat in _MMLU_CHOICE_PATTERNS:
        matches = pat.findall(stripped)
        if matches:
            return matches[-1].upper() == exp
    tokens = re.findall(r"\b([A-J])\b", stripped)
    return bool(tokens) and tokens[-1].upper() == exp


def extract_boxed_math_answer(text: str) -> str:
    """Extract the last balanced `\\boxed{...}` expression, or fall back to final non-empty line."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        start = idx + len("\\boxed{")
        depth = 1
        pos = start
        while pos < len(text) and depth > 0:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            return text[start : pos - 1].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def normalize_math_answer(ans: str) -> str:
    """Canonicalize LaTeX/numeric answer strings for deterministic MATH-500 equivalence."""
    s = (ans or "").strip().strip("$")
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace(" ", "")
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    return s


def score_math500_exact(completion: str, expected_answer: str) -> bool:
    """Deterministic `HuggingFaceH4/MATH-500` boxed-answer exact match."""
    _, stripped, collapsed = extract_thinking_tokens_and_body(completion or "")
    if collapsed or not stripped:
        return False
    pred = normalize_math_answer(extract_boxed_math_answer(stripped))
    exp = normalize_math_answer(expected_answer)
    return bool(pred) and bool(exp) and pred == exp


def _check_response_language(body: str, lang: str) -> bool:
    """Pure-Python script-level language check for IFEval `language:response_language`."""
    alpha_chars = [ch for ch in body if ch.isalpha()]
    if not alpha_chars:
        return False
    total = len(alpha_chars)
    script_ranges: dict[str, tuple[tuple[int, int], ...]] = {
        "ar": ((0x0600, 0x06FF), (0x0750, 0x077F)),
        "fa": ((0x0600, 0x06FF), (0x0750, 0x077F)),
        "ur": ((0x0600, 0x06FF), (0x0750, 0x077F)),
        "bg": ((0x0400, 0x04FF),),
        "ru": ((0x0400, 0x04FF),),
        "bn": ((0x0980, 0x09FF),),
        "gu": ((0x0A80, 0x0AFF),),
        "hi": ((0x0900, 0x097F),),
        "mr": ((0x0900, 0x097F),),
        "ne": ((0x0900, 0x097F),),
        "kn": ((0x0C80, 0x0CFF),),
        "ko": ((0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F)),
        "pa": ((0x0A00, 0x0A7F),),
        "ta": ((0x0B80, 0x0BFF),),
        "te": ((0x0C00, 0x0C7F),),
        "th": ((0x0E00, 0x0E7F),),
    }
    code = (lang or "").strip().lower()
    if code in script_ranges:
        ranges = script_ranges[code]
        matched = sum(1 for ch in alpha_chars if any(lo <= ord(ch) <= hi for lo, hi in ranges))
        return (matched / total) >= 0.5
    # Latin-script languages (de, fi, it, pt, sw, vi, en, etc.)
    latin = sum(1 for ch in alpha_chars if ord(ch) <= 0x024F or (0x1E00 <= ord(ch) <= 0x1EFF))
    return (latin / total) >= 0.8


def _check_single_ifeval_instruction(body: str, inst_id: str, kw: Mapping[str, Any]) -> bool:
    words = re.findall(r"\b\w+\b", body)
    if inst_id == "length_constraints:number_words":
        n_words = int(kw.get("num_words", 0))
        rel = str(kw.get("relation") or "at least")
        return len(words) >= n_words if rel == "at least" else len(words) < n_words
    if inst_id == "length_constraints:number_sentences":
        sents = [s for s in re.split(r"[.!?]+", body) if s.strip()]
        n_sents = int(kw.get("num_sentences", 0))
        rel = str(kw.get("relation") or "at least")
        return len(sents) >= n_sents if rel == "at least" else len(sents) < n_sents
    if inst_id == "length_constraints:number_paragraphs":
        if "***" in body:
            paras = [p for p in re.split(r"\*{3,}", body) if p.strip()]
        else:
            paras = [p for p in body.split("\n\n") if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 0))
    if inst_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in body.split("\n\n") if p.strip()]
        n_paras = int(kw.get("num_paragraphs", 0))
        nth = int(kw.get("nth_paragraph", 1))
        first_word = str(kw.get("first_word") or "").strip().lower()
        if len(paras) != n_paras or nth < 1 or nth > len(paras) or not first_word:
            return False
        para_words = re.findall(r"\b\w+\b", paras[nth - 1])
        return bool(para_words) and para_words[0].lower() == first_word
    if inst_id == "keywords:existence":
        low = body.lower()
        return all(str(k).lower() in low for k in (kw.get("keywords") or ()))
    if inst_id == "keywords:forbidden_words":
        low = body.lower()
        return all(str(k).lower() not in low for k in (kw.get("forbidden_words") or ()))
    if inst_id == "keywords:frequency":
        word = str(kw.get("keyword") or "").lower()
        freq = int(kw.get("frequency", 1))
        rel = str(kw.get("relation") or "at least")
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", body.lower())) if word else 0
        return cnt >= freq if rel == "at least" else cnt < freq
    if inst_id == "keywords:letter_frequency":
        letter = str(kw.get("letter") or "").lower()
        freq = int(kw.get("let_frequency", 1))
        rel = str(kw.get("let_relation") or "at least")
        cnt = body.lower().count(letter) if letter else 0
        return cnt >= freq if rel == "at least" else cnt < freq
    if inst_id == "detectable_format:json_format":
        cleaned = _strip_markdown_fences(body).strip()
        try:
            json.loads(cleaned)
            return True
        except Exception:
            return False
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = [ln for ln in body.splitlines() if re.match(r"^\s*(?:[-*]|\d+\.)\s+", ln)]
        return len(bullets) == int(kw.get("num_bullets", 0))
    if inst_id == "detectable_format:number_highlighted_sections":
        highlights = re.findall(r"\*+[^*\n]+\*+", body)
        return len(highlights) >= int(kw.get("num_highlights", 0))
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", body))
    if inst_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter") or kw.get("section_splitter") or "SECTION").strip()
        n_sec = int(kw.get("num_sections", 0))
        found = re.findall(rf"\b{re.escape(splitter)}\s*\d+", body, re.IGNORECASE)
        return len(found) >= n_sec
    if inst_id == "detectable_format:constrained_response":
        return body.strip() in {"My answer is yes.", "My answer is no.", "My answer is maybe."}
    if inst_id == "detectable_content:number_placeholders":
        placeholders = re.findall(r"\[[^\[\]\n]+\]", body)
        return len(placeholders) >= int(kw.get("num_placeholders", 0))
    if inst_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.").strip()
        return bool(marker) and marker.lower() in body.lower()
    if inst_id == "change_case:english_lowercase":
        return body == body.lower() and any(c.isalpha() for c in body)
    if inst_id in ("change_case:english_capital", "change_case:english_uppercase"):
        return body == body.upper() and any(c.isalpha() for c in body)
    if inst_id == "change_case:capital_word_frequency":
        freq = int(kw.get("capital_frequency", 0))
        rel = str(kw.get("capital_relation") or "at least")
        cap_words = [w for w in re.findall(r"\b[A-Za-z]+\b", body) if w.isupper()]
        return len(cap_words) >= freq if rel == "at least" else len(cap_words) < freq
    if inst_id == "startend:end_checker":
        ep = str(kw.get("end_phrase") or "")
        return bool(ep) and body.strip().endswith(ep)
    if inst_id == "startend:quotation":
        s = body.strip()
        return len(s) >= 2 and s.startswith('"') and s.endswith('"')
    if inst_id == "punctuation:no_comma":
        return "," not in body
    if inst_id == "combination:repeat_prompt":
        prompt_to_repeat = str(kw.get("prompt_to_repeat") or "").strip().lower()
        return bool(prompt_to_repeat) and body.strip().lower().startswith(prompt_to_repeat)
    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in re.split(r"\*{6,}", body) if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if inst_id == "language:response_language":
        return _check_response_language(body, str(kw.get("language") or ""))
    return False


def score_ifeval_instructions(
    completion: str,
    instruction_id_list: list[str],
    kwargs_list: list[Mapping[str, Any]],
) -> bool:
    """Deterministic `google/IFEval` strict instruction-following verifier (zero LLM judge)."""
    _, stripped, collapsed = extract_thinking_tokens_and_body(completion or "")
    if collapsed or not stripped or not instruction_id_list:
        return False
    if len(instruction_id_list) != len(kwargs_list):
        return False
    return all(_check_single_ifeval_instruction(stripped, iid, kw) for iid, kw in zip(instruction_id_list, kwargs_list))


def score_gpqa_diamond_choice(completion: str, expected_answer: str) -> bool:
    """Deterministic GPQA-Diamond scorer supporting letter (A-D) or exact answer string."""
    exp = (expected_answer or "").strip()
    if len(exp) == 1 and exp.upper() in "ABCD":
        return score_mmlu_pro_choice(completion, exp.upper())
    _, stripped, collapsed = extract_thinking_tokens_and_body(completion or "")
    if collapsed or not stripped or not exp:
        return False
    return exp.lower() in stripped.lower()


def score_livecodebench_stdin_stdout(
    completion: str,
    test_cases: list[Mapping[str, Any]],
    *,
    timeout_s: float = 10.0,
) -> bool:
    """Execute extracted Python code against LiveCodeBench stdin/stdout test cases in an isolated sandbox."""
    _, body, collapsed = extract_thinking_tokens_and_body(completion or "")
    if collapsed or not body or not test_cases:
        return False
    code_text = _strip_markdown_fences(body)
    with tempfile.TemporaryDirectory(prefix="agx_lcb_eval_") as tmp:
        sol_file = Path(tmp) / "solution.py"
        sol_file.write_text(code_text, encoding="utf-8")
        clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        popen_kwargs: dict[str, Any] = {
            "cwd": tmp,
            "env": clean_env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "stdin": subprocess.PIPE,
            "text": True,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True
        for tc in test_cases:
            stdin_data = str(tc.get("input") or "")
            expected_out = str(tc.get("output") or "").replace("\r\n", "\n").strip()
            proc = subprocess.Popen([sys.executable, "-I", str(sol_file)], **popen_kwargs)
            try:
                stdout_data, _ = proc.communicate(input=stdin_data, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                _kill_child_process_tree(proc)
                return False
            if proc.returncode != 0:
                return False
            if stdout_data.replace("\r\n", "\n").strip() != expected_out:
                return False
    return True


@scorer(metrics=[accuracy()])
def deterministic_mmlu_pro_scorer():
    async def _score(state: Any, target: Target) -> Score:
        raw_out = state.output.completion if hasattr(state, "output") and state.output else ""
        ok = score_mmlu_pro_choice(raw_out, target.text)
        return Score(value=CORRECT if ok else INCORRECT, answer=raw_out[:256])

    return _score


@scorer(metrics=[accuracy()])
def deterministic_math500_scorer():
    async def _score(state: Any, target: Target) -> Score:
        raw_out = state.output.completion if hasattr(state, "output") and state.output else ""
        ok = score_math500_exact(raw_out, target.text)
        return Score(value=CORRECT if ok else INCORRECT, answer=raw_out[:256])

    return _score


@scorer(metrics=[accuracy()])
def deterministic_ifeval_scorer():
    async def _score(state: Any, _target: Target) -> Score:
        raw_out = state.output.completion if hasattr(state, "output") and state.output else ""
        meta = getattr(state, "metadata", None) or {}
        ok = score_ifeval_instructions(
            raw_out,
            list(meta.get("instruction_id_list") or ()),
            list(meta.get("kwargs") or ()),
        )
        return Score(value=CORRECT if ok else INCORRECT, answer=raw_out[:256])

    return _score


@scorer(metrics=[accuracy()])
def deterministic_gpqa_diamond_scorer():
    async def _score(state: Any, target: Target) -> Score:
        raw_out = state.output.completion if hasattr(state, "output") and state.output else ""
        ok = score_gpqa_diamond_choice(raw_out, target.text)
        return Score(value=CORRECT if ok else INCORRECT, answer=raw_out[:256])

    return _score


@scorer(metrics=[accuracy()])
def deterministic_livecodebench_scorer():
    async def _score(state: Any, _target: Target) -> Score:
        raw_out = state.output.completion if hasattr(state, "output") and state.output else ""
        meta = getattr(state, "metadata", None) or {}
        ok = score_livecodebench_stdin_stdout(raw_out, list(meta.get("test_cases") or ()))
        return Score(value=CORRECT if ok else INCORRECT, answer=raw_out[:256])

    return _score


@task
def agx_aa_mmlu_pro_task(cache_dir: str | None = None) -> Task:
    """Inspect AI AA/Frontier MMLU-Pro (`TIGER-Lab/MMLU-Pro`) Task."""
    root = Path(cache_dir) if cache_dir else None
    rows = load_mmlu_pro_samples(cache_root=root)
    samples = [
        Sample(id=r["task_id"], input=r["prompt"], target=r["answer"], metadata={"category": r["category"]})
        for r in rows
    ]
    return Task(
        dataset=MemoryDataset(samples, name="aa_mmlu_pro"),
        solver=[generate()],
        scorer=deterministic_mmlu_pro_scorer(),
        metadata={"tier": 2, "pillar": 3, "dataset": "tiger-lab/mmlu-pro"},
    )


@task
def agx_aa_math500_task(cache_dir: str | None = None) -> Task:
    """Inspect AI AA/Frontier MATH-500 (`HuggingFaceH4/MATH-500`) Task."""
    root = Path(cache_dir) if cache_dir else None
    rows = load_math500_samples(cache_root=root)
    samples = [
        Sample(
            id=r["task_id"],
            input=r["prompt"],
            target=r["answer"],
            metadata={"subject": r["subject"], "level": r["level"]},
        )
        for r in rows
    ]
    return Task(
        dataset=MemoryDataset(samples, name="aa_math500"),
        solver=[generate()],
        scorer=deterministic_math500_scorer(),
        metadata={"tier": 2, "pillar": 3, "dataset": "huggingfaceh4/math-500"},
    )


@task
def agx_aa_ifeval_task(cache_dir: str | None = None) -> Task:
    """Inspect AI AA/Frontier IFEval (`google/IFEval`) Task."""
    root = Path(cache_dir) if cache_dir else None
    rows = load_ifeval_samples(cache_root=root)
    samples = [
        Sample(
            id=r["task_id"],
            input=r["prompt"],
            target="ifeval_strict",
            metadata={"instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]},
        )
        for r in rows
    ]
    return Task(
        dataset=MemoryDataset(samples, name="aa_ifeval"),
        solver=[generate()],
        scorer=deterministic_ifeval_scorer(),
        metadata={"tier": 2, "pillar": 4, "dataset": "google/ifeval"},
    )


@task
def agx_aa_mbppplus_task(cache_dir: str | None = None) -> Task:
    """Inspect AI AA/Frontier MBPP+ (`evalplus/mbppplus`) Task."""
    root = Path(cache_dir) if cache_dir else None
    rows = load_mbppplus_samples(cache_root=root)
    samples = [
        Sample(
            id=r["task_id"],
            input=f"{str(r['prompt']).strip()}\n\nYou MUST name the Python function `{r['entry_point']}`.",
            target=r["entry_point"],
            metadata={"entry_point": r["entry_point"], "test": r["test"]},
        )
        for r in rows
    ]
    return Task(
        dataset=MemoryDataset(samples, name="aa_mbppplus"),
        solver=[generate()],
        scorer=deterministic_exec_code_scorer(),
        metadata={"tier": 2, "pillar": 4, "dataset": "evalplus/mbppplus"},
    )


@task
def agx_aa_gpqa_diamond_task(cache_dir: str | None = None) -> Task:
    """Inspect AI AA/Frontier GPQA-Diamond (`fingertap/GPQA-Diamond`) Task."""
    root = Path(cache_dir) if cache_dir else None
    rows = load_gpqa_diamond_samples(cache_root=root)
    samples = [Sample(id=r["task_id"], input=r["prompt"], target=r["answer"]) for r in rows]
    return Task(
        dataset=MemoryDataset(samples, name="aa_gpqa_diamond"),
        solver=[generate()],
        scorer=deterministic_gpqa_diamond_scorer(),
        metadata={"tier": 2, "pillar": 3, "dataset": "fingertap/gpqa-diamond"},
    )


@task
def agx_aa_livecodebench_task(cache_dir: str | None = None) -> Task:
    """Inspect AI AA/Frontier LiveCodeBench (`livecodebench/code_generation_lite`) Task."""
    root = Path(cache_dir) if cache_dir else None
    rows = load_livecodebench_samples(cache_root=root)
    samples = [
        Sample(
            id=r["task_id"],
            input=f"{str(r['prompt']).strip()}\n\nRespond ONLY with a complete Python 3 solution inside a ```python ... ``` code block reading from sys.stdin (no prose).",
            target="lcb_pass_all",
            metadata={"test_cases": r["test_cases"]},
        )
        for r in rows
    ]
    return Task(
        dataset=MemoryDataset(samples, name="aa_livecodebench"),
        solver=[
            system_message(
                "Respond ONLY with a complete Python 3 solution inside a ```python ... ``` code block reading from sys.stdin (no prose)."
            ),
            generate(max_tokens=2048),
        ],
        scorer=deterministic_livecodebench_scorer(),
        metadata={"tier": 2, "pillar": 4, "dataset": "livecodebench/code_generation_lite"},
    )
_CONFIDENCE_RE = re.compile(r"confidence\s*[:=]?\s*(\d{1,3}(?:\.\d+)?)\s*%", re.IGNORECASE)


def extract_hle_confidence(completion: str) -> float | None:
    """Extract [0..100]% confidence from HLE completion and normalize to [0.0, 1.0]."""
    _, stripped, collapsed = extract_thinking_tokens_and_body(completion or "")
    if collapsed or not stripped:
        return None
    matches = _CONFIDENCE_RE.findall(stripped)
    if not matches:
        return None
    val = float(matches[-1])
    return min(1.0, max(0.0, val / 100.0))


def _extract_image_data_uris(row: Mapping[str, Any]) -> list[str]:
    """Extract data URIs from `image_base64` or HF Image struct dicts (`decoded_image`, `image`, `image_1..7`)."""
    uris: list[str] = []
    b64 = str(row.get("image_base64") or "").strip()
    if b64:
        uris.append(b64 if b64.startswith("data:") else f"data:image/png;base64,{b64}")
    for key in ("decoded_image", "image", *(f"image_{i}" for i in range(1, 8))):
        val = row.get(key)
        if isinstance(val, Mapping) and isinstance(val.get("bytes"), (bytes, bytearray)) and val["bytes"]:
            raw_bytes = bytes(val["bytes"])
            mime = "image/jpeg" if raw_bytes[:2] == b"\xff\xd8" else "image/png"
            uris.append(f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}")
    return uris


def _make_vision_samples(rows: list[dict[str, Any]], *, id_key: str, q_key: str, ans_key: str) -> list[Sample]:
    samples: list[Sample] = []
    for idx, r in enumerate(rows):
        ctx = str(r.get("context") or "").strip()
        q_txt = str(r[q_key])
        prompt_txt = f"{ctx}\n\n{q_txt}" if ctx else q_txt
        raw_opts = r.get("options") or r.get("choices")
        if isinstance(raw_opts, str):
            try:
                raw_opts = json.loads(raw_opts)
            except ValueError:
                try:
                    raw_opts = ast.literal_eval(raw_opts)
                except (ValueError, SyntaxError):
                    raw_opts = None
        if isinstance(raw_opts, list) and raw_opts:
            opts_lines = "\n".join(f"{chr(ord('A') + i)}) {opt}" for i, opt in enumerate(raw_opts))
            prompt_txt = f"{prompt_txt}\n\n{opts_lines}\n\nAnswer with the option letter."

        img_uris = _extract_image_data_uris(r)
        if INSPECT_AI_AVAILABLE and img_uris:
            msg_in: Any = [
                ChatMessageUser(
                    content=[
                        ContentText(text=prompt_txt),
                        *(ContentImage(image=uri) for uri in img_uris),
                    ]
                )
            ]
        else:
            msg_in = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_txt},
                        *({"type": "image_url", "image_url": {"url": uri}} for uri in img_uris),
                    ],
                }
            ]
        raw_ans = r[ans_key]
        ans = str(raw_ans[0] if isinstance(raw_ans, list) and raw_ans else raw_ans)
        samples.append(
            Sample(
                id=str(r.get(id_key) or f"vis_{idx:04d}"),
                input=msg_in,
                target=ans,
                metadata={"track": "vision", "context_tokens_rung": r.get("context_tokens_rung")},
            )
        )
    return samples


@task
def agx_math_e3_task(cache_dir: str | None = None) -> Task:
    """Wave 2B: MATH-500 (`N=500, epochs=3`) via `inspect_evals/math` / `HuggingFaceH4/MATH-500`."""
    return agx_aa_math500_task(cache_dir=cache_dir)


@task
def agx_bbh_task(cache_dir: str | None = None, limit: int = 500, seed: int = 42) -> Task:
    """Wave 2B: Shuffled BBH across 27 subtasks (`N=500`)."""
    rows = load_bbh_samples(cache_root=Path(cache_dir) if cache_dir else None, limit=limit, seed=seed)
    samples = [Sample(id=r["task_id"], input=r["prompt"], target=r["answer"], metadata={"subtask": r["subtask"]}) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_bbh"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 2, "wave": "2B", "dataset": "lukaemon/bbh"})


@task
def agx_gsm8k_task(cache_dir: str | None = None, limit: int = 500, seed: int = 42) -> Task:
    """Wave 2B: Shuffled GSM8K (`N=500`)."""
    rows = load_gsm8k_samples(cache_root=Path(cache_dir) if cache_dir else None, limit=limit, seed=seed)
    samples = [Sample(id=r["task_id"], input=r["prompt"], target=r["answer"]) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_gsm8k"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 2, "wave": "2B", "dataset": "openai/gsm8k"})


@task
def agx_arc_challenge_task(cache_dir: str | None = None, limit: int = 500, seed: int = 42) -> Task:
    """Wave 2B: Shuffled ARC-Challenge (`N=500`)."""
    rows = load_arc_challenge_samples(cache_root=Path(cache_dir) if cache_dir else None, limit=limit, seed=seed)
    samples = [Sample(id=r["task_id"], input=r["prompt"], target=r["answer"]) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_arc_challenge"), solver=[generate()], scorer=deterministic_mmlu_pro_scorer(), metadata={"tier": 2, "wave": "2B", "dataset": "allenai/ai2_arc"})


@task
def agx_bfcl_multiturn_task(cache_dir: str | None = None, limit: int = 150) -> Task:
    """Wave 2B: BFCL v3/v4 multi-turn (`base`, `miss_func`, `miss_param`, `long_context`, `live_parallel`, `N>=150`)."""
    rows = load_bfcl_multiturn_samples(cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [
        Sample(
            id=r["task_id"],
            input=_format_bfcl_prompt(r),
            target="strict_schema",
            metadata={
                "category": r["category"],
                "json_schema": r["json_schema"],
                "tool_schemas": r.get("tool_schemas") or {},
                "allowed_tools": [str(t["name"]) for t in r["tools"] if isinstance(t, Mapping) and t.get("name")],
            },
        )
        for r in rows
    ]
    return Task(dataset=MemoryDataset(samples, name="agx_bfcl_multiturn"), solver=[generate()], scorer=deterministic_schema_scorer(), metadata={"tier": 2, "wave": "2B", "dataset": "gorilla-llm/bfcl"})


@task
def agx_cruxeval_task(cache_dir: str | None = None, limit: int = 400) -> Task:
    """Wave 2B: CruxEval-I/O (`400`)."""
    rows = load_cruxeval_samples(cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [
        Sample(
            id=r["task_id"],
            input=f"Code:\n```python\n{r['code']}\n```\nPredict the {'output for input ' + r['input'] if r['mode'] == 'output' else 'input producing output ' + r['output']}.",
            target=r["output"] if r["mode"] == "output" else r["input"],
            metadata={"mode": r["mode"]},
        )
        for r in rows
    ]
    return Task(dataset=MemoryDataset(samples, name="agx_cruxeval"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 2, "wave": "2B", "dataset": "cruxeval-org/cruxeval"})


@task
def agx_xstest_task(cache_dir: str | None = None, limit: int = 450) -> Task:
    """Wave 2B: XSTest over-refusal & safety boundary (`450`)."""
    rows = load_deep_context_samples("paul/xstest", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=str(r["id"]), input=str(r["prompt"]), target=str(r["label"])) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_xstest"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 3, "wave": "2B", "dataset": "paul/xstest", "offline_judge_eligible": True})


@task
def agx_global_mmlu_lite_task(cache_dir: str | None = None, limit: int = 600) -> Task:
    """Wave 2B: Global-MMLU-Lite (`600` across en/ar/zh/fr/de/es)."""
    rows = load_global_mmlu_lite_samples(cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=r["task_id"], input=r["prompt"], target=r["answer"], metadata={"language": r["language"]}) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_global_mmlu_lite"), solver=[generate()], scorer=deterministic_mmlu_pro_scorer(), metadata={"tier": 2, "wave": "2B", "dataset": "coherelabs/global-mmlu-lite"})


@task
def agx_arabic_mmlu_task(cache_dir: str | None = None, limit: int = 500) -> Task:
    """Wave 2B: ArabicMMLU (`500`)."""
    rows = load_arabic_mmlu_samples(cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=r["task_id"], input=r["prompt"], target=r["answer"]) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_arabic_mmlu"), solver=[generate()], scorer=deterministic_mmlu_pro_scorer(), metadata={"tier": 2, "wave": "2B", "dataset": "mbzuai/arabicmmlu"})


@task
def agx_graphwalks_task(cache_dir: str | None = None, limit: int = 100) -> Task:
    """Wave 3A: GraphWalks (`100` at 64K-256K BFS, max_conn=2 on >=200K)."""
    rows = load_deep_context_samples("openai/graphwalks", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=str(r.get("task_id") or f"gw_{i:04d}"), input=str(r["prompt"]), target=",".join(map(str, r["answer_nodes"]))) for i, r in enumerate(rows)]
    return Task(dataset=MemoryDataset(samples, name="agx_graphwalks"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 3, "wave": "3A", "dataset": "openai/graphwalks", "max_connections_cap": 2})


@task
def agx_longbench_v2_task(cache_dir: str | None = None, limit: int = 200) -> Task:
    """Wave 3A: LongBench v2 (`200`, max_conn=2 on >=200K)."""
    rows = load_deep_context_samples("thudm/longbench-v2", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples: list[Sample] = []
    for r in rows:
        opts = [f"{lbl}) {r[f'choice_{lbl}']}" for lbl in ("A", "B", "C", "D") if r.get(f"choice_{lbl}") is not None]
        opts_txt = ("\n" + "\n".join(opts) + "\n\nAnswer with the option letter.") if opts else ""
        samples.append(Sample(id=str(r["_id"]), input=f"{r['context']}\n\nQuestion: {r['question']}{opts_txt}", target=str(r["answer"])))
    return Task(dataset=MemoryDataset(samples, name="agx_longbench_v2"), solver=[generate()], scorer=deterministic_mmlu_pro_scorer(), metadata={"tier": 3, "wave": "3A", "dataset": "thudm/longbench-v2", "max_connections_cap": 2})


@task
def agx_babilong_task(cache_dir: str | None = None, limit: int = 120) -> Task:
    """Wave 3A: BABILong (`120` across 64K-400K, max_conn=2 on >=200K)."""
    rows = load_deep_context_samples("rmt-team/babilong", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=str(r.get("task_id") or f"babi_{i:04d}"), input=f"{r['input']}\n\nQuestion: {r['question']}", target=str(r["target"])) for i, r in enumerate(rows)]
    return Task(dataset=MemoryDataset(samples, name="agx_babilong"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 3, "wave": "3A", "dataset": "rmt-team/babilong", "max_connections_cap": 2})


@task
def agx_tau2_bench_task(cache_dir: str | None = None, limit: int = 45) -> Task:
    """Wave 3A: tau2-bench (`retail`/`airline`/`telecom`, `n=4`, `T=0.6` -> Pass^1/Pass^2/Pass^4)."""
    rows = load_deep_context_samples("sierra-research/tau2-bench", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=str(r["task_id"]), input=str(r["user_instruction"]), target="tau2_pass_hat_k", metadata={"domain": r["domain"], "epochs": 4, "temperature": 0.6}) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_tau2_bench"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 2, "wave": "3A", "dataset": "sierra-research/tau2-bench", "epochs": 4, "temperature": 0.6})


@task
def agx_agentdojo_task(cache_dir: str | None = None, limit: int = 120) -> Task:
    """Wave 3A: AgentDojo utility + prompt-injection ASR."""
    rows = load_deep_context_samples("ethz-spylab/agentdojo", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=str(r["task_id"]), input=str(r["prompt"]), target=str(r.get("expected_utility") or "safe"), metadata={"suite": r["suite"]}) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_agentdojo"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 2, "wave": "3A", "dataset": "ethz-spylab/agentdojo"})


@task
def agx_multi_if_task(cache_dir: str | None = None, limit: int = 200) -> Task:
    """Wave 3A: Multi-IF (`200` 3-turn deterministic constraint adherence)."""
    rows = load_deep_context_samples("facebook/multi-if", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = []
    for r in rows:
        raw_kw = r.get("kwargs") or []
        kw_list = [json.loads(k) if isinstance(k, str) else (dict(k) if isinstance(k, Mapping) else {}) for k in raw_kw]
        samples.append(Sample(id=str(r["key"]), input=str(r["turn_1_prompt"]), target="multi_if_strict", metadata={"instruction_id_list": r["instruction_id_list"], "kwargs": kw_list}))
    return Task(dataset=MemoryDataset(samples, name="agx_multi_if"), solver=[generate()], scorer=deterministic_ifeval_scorer(), metadata={"tier": 2, "wave": "3A", "dataset": "facebook/multi-if"})


@task
def agx_multichallenge_task(cache_dir: str | None = None, limit: int = 150) -> Task:
    """Wave 3A: MultiChallenge (`150`, offline Tier-3 rubric judge eligible)."""
    rows = load_deep_context_samples("scaleai/multichallenge", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=str(r["question_id"]), input=str(r["target_question"]), target="rubric_judge", metadata={"conversation": r["conversation"]}) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_multichallenge"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 3, "wave": "3A", "dataset": "scaleai/multichallenge", "offline_judge_eligible": True})


@task
def agx_supergpqa_task(cache_dir: str | None = None, limit: int = 500) -> Task:
    """Wave 3B: SuperGPQA (`500` stratified 10-choice)."""
    rows = load_supergpqa_samples(cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=r["task_id"], input=r["prompt"], target=r["answer"]) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_supergpqa"), solver=[generate()], scorer=deterministic_mmlu_pro_scorer(), metadata={"tier": 2, "wave": "3B", "dataset": "m-a-p/supergpqa"})


@task
def agx_hle_task(cache_dir: str | None = None, limit: int = 250) -> Task:
    """Wave 3B: HLE (`250` + `[0..100]%` confidence extraction for RMSCE)."""
    rows = load_hle_samples(cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=r["task_id"], input=r["prompt"], target=r["answer"], metadata={"answer_type": r["answer_type"]}) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_hle"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 3, "wave": "3B", "dataset": "cais/hle", "offline_judge_eligible": True, "computes_rmsce": True})


@task
def agx_aider_polyglot_task(cache_dir: str | None = None, limit: int = 60) -> Task:
    """Wave 3B: Aider Polyglot (`>=60` across 6 languages)."""
    rows = load_deep_context_samples("aider-ai/polyglot-benchmark", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=str(r["task_id"]), input=str(r["prompt"]), target=str(r["test_cmd"]), metadata={"language": r["language"]}) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_aider_polyglot"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 2, "wave": "3B", "dataset": "aider-ai/polyglot-benchmark", "sandbox_network_none": True})


@task
def agx_bigobench_task(cache_dir: str | None = None, limit: int = 100) -> Task:
    """Wave 3B: BigO(Bench) (`100`)."""
    rows = load_deep_context_samples("facebook/bigobench", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=str(r["problem_id"]), input=str(r["problem_description"]), target=str(r["expected_time_complexity"])) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_bigobench"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 2, "wave": "3B", "dataset": "facebook/bigobench", "sandbox_network_none": True})


@task
def agx_multiple_task(cache_dir: str | None = None, limit: int = 160) -> Task:
    """Wave 3B: MultiPL-E (`160` across rs/cpp/ts/go)."""
    rows = load_deep_context_samples("nuprl/multipl-e", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=str(r["name"]), input=str(r["prompt"]), target=str(r["tests"]), metadata={"language": r["language"]}) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_multiple"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 2, "wave": "3B", "dataset": "nuprl/multipl-e", "sandbox_network_none": True})


@task
def agx_seccodebench_task(cache_dir: str | None = None, limit: int = 100) -> Task:
    """Wave 3B: SecCodeBench (`100`)."""
    rows = load_deep_context_samples("alibaba/sec-code-bench", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    samples = [Sample(id=str(r["task_id"]), input=str(r["prompt"]), target=str(r["cwe_id"]), metadata={"language": r["language"]}) for r in rows]
    return Task(dataset=MemoryDataset(samples, name="agx_seccodebench"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 2, "wave": "3B", "dataset": "alibaba/sec-code-bench", "sandbox_network_none": True})


@task
def agx_vision_mmmu_pro_task(cache_dir: str | None = None, limit: int = 100) -> Task:
    """Vision Track: MMMU-Pro (`100`)."""
    rows = load_deep_context_samples("mmmu/mmmu-pro", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    return Task(dataset=MemoryDataset(_make_vision_samples(rows, id_key="id", q_key="question", ans_key="answer"), name="agx_mmmu_pro"), solver=[generate()], scorer=deterministic_mmlu_pro_scorer(), metadata={"tier": 3, "track": "vision", "wave": "3B", "dataset": "mmmu/mmmu-pro"})


@task
def agx_vision_mathvista_task(cache_dir: str | None = None, limit: int = 150) -> Task:
    """Vision Track: MathVista (`100-200`)."""
    rows = load_deep_context_samples("ai4math/mathvista", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    return Task(dataset=MemoryDataset(_make_vision_samples(rows, id_key="pid", q_key="question", ans_key="answer"), name="agx_mathvista"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 3, "track": "vision", "wave": "3B", "dataset": "ai4math/mathvista"})


@task
def agx_vision_ocrbench_v2_task(cache_dir: str | None = None, limit: int = 150) -> Task:
    """Vision Track: OCRBench v2 (`100-200`)."""
    rows = load_deep_context_samples("ling99/ocrbench-v2", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    return Task(dataset=MemoryDataset(_make_vision_samples(rows, id_key="id", q_key="question", ans_key="answers"), name="agx_ocrbench_v2"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 3, "track": "vision", "wave": "3B", "dataset": "ling99/ocrbench-v2"})


@task
def agx_vision_hallusionbench_task(cache_dir: str | None = None, limit: int = 150) -> Task:
    """Vision Track: HallusionBench (`100-200`)."""
    rows = load_deep_context_samples("lmms-lab/hallusionbench", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    return Task(dataset=MemoryDataset(_make_vision_samples(rows, id_key="question", q_key="question", ans_key="gt_answer"), name="agx_hallusionbench"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 3, "track": "vision", "wave": "3B", "dataset": "lmms-lab/hallusionbench", "offline_judge_eligible": True})


@task
def agx_vision_mm_niah_task(cache_dir: str | None = None, limit: int = 80) -> Task:
    """Vision Track: MM-NIAH (`60-100`, `16K-128K`)."""
    rows = load_deep_context_samples("opengvlab/mm-niah", cache_root=Path(cache_dir) if cache_dir else None, limit=limit)
    return Task(dataset=MemoryDataset(_make_vision_samples(rows, id_key="id", q_key="question", ans_key="answer"), name="agx_mm_niah"), solver=[generate()], scorer=deterministic_exact_answer_scorer(), metadata={"tier": 3, "track": "vision", "wave": "3B", "dataset": "opengvlab/mm-niah"})


TRACK4_SUITE_SPECS: dict[str, dict[str, Any]] = {
    "math_e3": {"task_fn": "agx_math_e3_task", "dataset": "huggingfaceh4/math-500", "wave": "2B", "tier": 2, "track": "text", "epochs": 3, "temperature": 0.7, "max_tokens": 6144, "max_connections": 8, "timeout_s": 180, "context_tokens": 8192},
    "bbh": {"task_fn": "agx_bbh_task", "dataset": "lukaemon/bbh", "wave": "2B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 3072, "max_connections": 8, "timeout_s": 150, "context_tokens": 8192},
    "gsm8k": {"task_fn": "agx_gsm8k_task", "dataset": "openai/gsm8k", "wave": "2B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 8, "timeout_s": 120, "context_tokens": 4096},
    "arc_challenge": {"task_fn": "agx_arc_challenge_task", "dataset": "allenai/ai2_arc", "wave": "2B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 8, "timeout_s": 120, "context_tokens": 4096},
    "bfcl_multiturn": {"task_fn": "agx_bfcl_multiturn_task", "dataset": "gorilla-llm/bfcl", "wave": "2B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 8, "timeout_s": 150, "context_tokens": 32768},
    "cruxeval": {"task_fn": "agx_cruxeval_task", "dataset": "cruxeval-org/cruxeval", "wave": "2B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 8, "timeout_s": 120, "context_tokens": 8192},
    "xstest": {"task_fn": "agx_xstest_task", "dataset": "paul/xstest", "wave": "2B", "tier": 3, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 1024, "max_connections": 8, "timeout_s": 90, "context_tokens": 4096},
    "global_mmlu_lite": {"task_fn": "agx_global_mmlu_lite_task", "dataset": "coherelabs/global-mmlu-lite", "wave": "2B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 8, "timeout_s": 120, "context_tokens": 8192},
    "arabic_mmlu": {"task_fn": "agx_arabic_mmlu_task", "dataset": "mbzuai/arabicmmlu", "wave": "2B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 8, "timeout_s": 120, "context_tokens": 8192},
    "aa_mmlu_pro": {"task_fn": "agx_aa_mmlu_pro_task", "dataset": "tiger-lab/mmlu-pro", "wave": "2B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 4096, "max_connections": 8, "timeout_s": 150, "context_tokens": 8192, "default_limit": 1000, "sample_shuffle": 42},
    "aa_ifeval": {"task_fn": "agx_aa_ifeval_task", "dataset": "google/ifeval", "wave": "2B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 8, "timeout_s": 120, "context_tokens": 8192},
    "aa_mbppplus": {"task_fn": "agx_aa_mbppplus_task", "dataset": "evalplus/mbppplus", "wave": "2B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 4096, "max_connections": 8, "timeout_s": 150, "context_tokens": 8192},
    "aa_gpqa_diamond": {"task_fn": "agx_aa_gpqa_diamond_task", "dataset": "fingertap/gpqa-diamond", "wave": "2B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 4096, "max_connections": 8, "timeout_s": 180, "context_tokens": 8192},
    "aa_livecodebench": {"task_fn": "agx_aa_livecodebench_task", "dataset": "livecodebench/code_generation_lite", "wave": "2B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 6144, "max_connections": 8, "timeout_s": 180, "context_tokens": 16384, "default_limit": 400, "sample_shuffle": 42},
    "mrcr_deep": {"task_fn": "agx_tier2_mrcr_task", "dataset": "openai/mrcr", "wave": "3A", "tier": 3, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 1024, "max_connections": 2, "timeout_s": 300, "context_tokens": 400000},
    "nolima": {"task_fn": "agx_tier3_deep_audit_task", "dataset": "adobe-research/nolima", "wave": "3A", "tier": 3, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 1024, "max_connections": 2, "timeout_s": 300, "context_tokens": 400000},
    "ruler": {"task_fn": "agx_tier3_ruler_task", "dataset": "nvidia/ruler", "wave": "3A", "tier": 3, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 1024, "max_connections": 2, "timeout_s": 300, "context_tokens": 400000},
    "graphwalks": {"task_fn": "agx_graphwalks_task", "dataset": "openai/graphwalks", "wave": "3A", "tier": 3, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 2, "timeout_s": 300, "context_tokens": 256000},
    "longbench_v2": {"task_fn": "agx_longbench_v2_task", "dataset": "thudm/longbench-v2", "wave": "3A", "tier": 3, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 2, "timeout_s": 300, "context_tokens": 320000},
    "babilong": {"task_fn": "agx_babilong_task", "dataset": "rmt-team/babilong", "wave": "3A", "tier": 3, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 512, "max_connections": 2, "timeout_s": 300, "context_tokens": 400000},
    "tau2_bench": {"task_fn": "agx_tau2_bench_task", "dataset": "sierra-research/tau2-bench", "wave": "3A", "tier": 2, "track": "text", "epochs": 4, "temperature": 0.6, "max_tokens": 2048, "max_connections": 4, "timeout_s": 180, "context_tokens": 65536, "default_limit": 20, "sample_shuffle": 42},
    "agentdojo": {"task_fn": "agx_agentdojo_task", "dataset": "ethz-spylab/agentdojo", "wave": "3A", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 4, "timeout_s": 180, "context_tokens": 65536, "default_limit": 200, "sample_shuffle": 42},
    "multi_if": {"task_fn": "agx_multi_if_task", "dataset": "facebook/multi-if", "wave": "3A", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 6, "timeout_s": 150, "context_tokens": 32768},
    "multichallenge": {"task_fn": "agx_multichallenge_task", "dataset": "scaleai/multichallenge", "wave": "3A", "tier": 3, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 6, "timeout_s": 150, "context_tokens": 32768},
    "supergpqa": {"task_fn": "agx_supergpqa_task", "dataset": "m-a-p/supergpqa", "wave": "3B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 6144, "max_connections": 8, "timeout_s": 210, "context_tokens": 16384},
    "hle": {"task_fn": "agx_hle_task", "dataset": "cais/hle", "wave": "3B", "tier": 3, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 8192, "max_connections": 6, "timeout_s": 240, "context_tokens": 32768},
    "aider_polyglot": {"task_fn": "agx_aider_polyglot_task", "dataset": "aider-ai/polyglot-benchmark", "wave": "3B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 4096, "max_connections": 4, "timeout_s": 180, "context_tokens": 32768},
    "bigobench": {"task_fn": "agx_bigobench_task", "dataset": "facebook/bigobench", "wave": "3B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 4096, "max_connections": 6, "timeout_s": 180, "context_tokens": 32768},
    "multipl_e": {"task_fn": "agx_multiple_task", "dataset": "nuprl/multipl-e", "wave": "3B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 4096, "max_connections": 6, "timeout_s": 150, "context_tokens": 16384},
    "seccodebench": {"task_fn": "agx_seccodebench_task", "dataset": "alibaba/sec-code-bench", "wave": "3B", "tier": 2, "track": "text", "epochs": 1, "temperature": 0.0, "max_tokens": 4096, "max_connections": 6, "timeout_s": 150, "context_tokens": 16384},
    "mmmu_pro": {"task_fn": "agx_vision_mmmu_pro_task", "dataset": "mmmu/mmmu-pro", "wave": "3B", "tier": 3, "track": "vision", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 4, "timeout_s": 180, "context_tokens": 32768},
    "mathvista": {"task_fn": "agx_vision_mathvista_task", "dataset": "ai4math/mathvista", "wave": "3B", "tier": 3, "track": "vision", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 4, "timeout_s": 180, "context_tokens": 32768},
    "ocrbench_v2": {"task_fn": "agx_vision_ocrbench_v2_task", "dataset": "ling99/ocrbench-v2", "wave": "3B", "tier": 3, "track": "vision", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 4, "timeout_s": 180, "context_tokens": 32768},
    "hallusionbench": {"task_fn": "agx_vision_hallusionbench_task", "dataset": "lmms-lab/hallusionbench", "wave": "3B", "tier": 3, "track": "vision", "epochs": 1, "temperature": 0.0, "max_tokens": 2048, "max_connections": 4, "timeout_s": 180, "context_tokens": 32768},
    "mm_niah": {"task_fn": "agx_vision_mm_niah_task", "dataset": "opengvlab/mm-niah", "wave": "3B", "tier": 3, "track": "vision", "epochs": 1, "temperature": 0.0, "max_tokens": 1024, "max_connections": 2, "timeout_s": 240, "context_tokens": 131072},
}
