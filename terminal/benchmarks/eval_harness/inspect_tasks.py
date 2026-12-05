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

import hashlib
import json
import keyword
import os
import re
import signal
import subprocess
import sys
import tempfile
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
    load_openai_mrcr_samples,
    load_pinned_task_rows,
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
    env_file: Path | None = None,
    ca_cert_path: Path | None = None,
    docker_image: str = "mf-agx-eval-offbox:py312",
) -> list[str]:
    """Build bounded off-box `docker run ... inspect eval` command via GPUStack gateway."""
    clean_url = validate_gateway_base_url(base_url)
    clean_model = assert_no_banned_model_identifier(model)
    inspect_model = clean_model if "/" in clean_model else f"openai/{clean_model}"
    assert_no_banned_model_identifier(inspect_model)

    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "-e",
        f"OPENAI_BASE_URL={clean_url}",
        "-e",
        "AGX_DATASET_CACHE_DIR=/cache",
        "-e",
        "HF_DATASETS_OFFLINE=1",
        "-v",
        f"{_REPO_ROOT.resolve()}:/workspace:ro",
        "-v",
        f"{cache_dir.resolve()}:/cache:ro",
        "-v",
        f"{log_dir.resolve()}:/logs",
    ]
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
        str(int(max_connections)),
        "--temperature",
        str(float(temperature)),
        "--epochs",
        str(int(epochs)),
        *(["--seed", str(int(seed))] if seed is not None else []),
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
