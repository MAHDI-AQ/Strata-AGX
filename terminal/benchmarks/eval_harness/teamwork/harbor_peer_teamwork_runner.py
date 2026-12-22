#!/usr/bin/env python3
"""3-Peer Equal-Teamwork Wrapper for Sandbox-Gated Harbor Benchmarks.

Orchestrates strict apples-to-apples `1x Single` vs `3x MajVote` vs
`3x Peer-Teamwork` evaluations on sandbox-gated coding/terminal benchmarks
(`Terminal-Bench 2.0`, `SWE-bench Verified`, `SWE-bench Live`) by reusing
`harbor_runner.py` and the `teamwork/` protocol primitives.

Design invariants:
- Gateway-only routing (`validate_gateway_base_url`, blocks raw engine port 8096).
- Zero secrets in argv, logs, or emitted JSON/Markdown summaries.
- Strict anti-cheat isolation: Round-2 anonymous cross-critique sees ONLY peer
  candidate patches / concise trajectory summaries and task `instruction.md` —
  NEVER hidden verifier tests or `result.json` reward outcomes.
- Stateless Round-3 candidate selection shows Peer `i` its own Round-1 patch
  plus Peer `i`'s exact anonymized `Candidate X` / `Candidate Y` diffs mapped
  from `r2_maps[lens.index]` alongside the anti-sycophancy rule.
- Emits both structured apples-to-apples JSON (`agx-harbor-teamwork-summary/v1`)
  and `TeamworkCaseRecord`-compatible JSONL so `summarize_teamwork.py` can
  aggregate Harbor and Inspect runs with identical Wilson CIs, McNemar p-values,
  `3x` token/wall-time multipliers, and `R->W` / `W->R` flip audits.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_TERMINAL_ROOT = Path(__file__).resolve().parents[3]
if str(_TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_ROOT))

from benchmarks.eval_harness.dataset_loader import assert_no_banned_model_identifier
from benchmarks.eval_harness.harbor_runner import (
    DEFAULT_OFFBOX_IMAGE,
    HARBOR_SUITE_SPECS,
    STATIC_TMUX_ENV_VAR,
    build_harbor_docker_command,
    build_harbor_host_command,
    default_airgap_for_dataset,
    parse_harbor_job_results_with_telemetry,
)
from benchmarks.eval_harness.teamwork.__main__ import resolve_api_key
from benchmarks.eval_harness.teamwork.client import AsyncOpenAIChatClient, TokenUsage
from benchmarks.eval_harness.teamwork.consensus import classify_agreement_pattern
from benchmarks.eval_harness.teamwork.prompts import (
    DEFAULT_PEER_LENSES,
    SHARED_SYSTEM_PROMPT,
    PeerLens,
    anonymize_other_peers,
    build_round2_messages,
    build_shared_problem_prefix,
    canonicalize_code,
    extract_revision_decision,
    normalize_answer,
    strip_thinking,
)
from benchmarks.eval_harness.teamwork.protocol import TeamworkCaseRecord
from benchmarks.eval_harness.teamwork.summarize_teamwork import (
    render_markdown_report,
    summarize_records,
)
from benchmarks.serving_eval.agx_stateful_goodput_sweep import validate_gateway_base_url

HarborJobRunnerFn = Callable[[dict[str, Any]], list[dict[str, Any]]]

_MAX_PATCH_CHARS = 12000
_MAX_INSTRUCTION_CHARS = 8000
# Matches optional markdown bold, optional `Candidate ` prefix, and explicit labels X/Y/Z/A/B/C/0-2/KEEP.
_CANDIDATE_PICK_RE = re.compile(
    r"(?:\*\*\s*)?FINAL_CANDIDATE(?:\s*\*\*)?\s*:\s*(?:\*\*\s*)?"
    r"(?:Candidate\s+)?(KEEP|PEER[_\s-]?[0-2]|[XYZABC0-2])(?:\s*\*\*)?\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PeerHarborTrial:
    """Normalized output + telemetry for one peer's Harbor trial on one task."""

    peer_index: int
    task_id: str
    passed: bool
    wall_ms: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    patch_text: str = ""
    trajectory_summary: str = ""
    patch_signature: str = ""
    instruction_text: str = ""


def _resolve_harbor_suite_spec(suite: str) -> dict[str, Any]:
    if suite in HARBOR_SUITE_SPECS:
        return dict(HARBOR_SUITE_SPECS[suite])
    aliases = {
        "tb2": "terminal_bench_2_full",
        "terminal_bench_2": "terminal_bench_2",
        "terminal_bench_2_full": "terminal_bench_2_full",
        "swe_bench": "swe_bench_verified",
        "swebench": "swe_bench_verified",
        "swe_bench_live": "swe_bench_live",
    }
    mapped = aliases.get(suite)
    if mapped and mapped in HARBOR_SUITE_SPECS:
        return dict(HARBOR_SUITE_SPECS[mapped])
    raise KeyError(f"Unknown Harbor suite {suite!r}; expected one of {sorted(HARBOR_SUITE_SPECS)}")


def _extract_patch_signature(patch_text: str, trajectory_summary: str, peer_index: int) -> str:
    """Compute a deterministic canonical signature without peeking at verifier results."""
    clean_patch = (patch_text or "").strip()
    if clean_patch:
        canon = canonicalize_code(clean_patch)
        if canon:
            return canon[:160]
        return re.sub(r"\s+", " ", clean_patch)[:160]
    clean_traj = (trajectory_summary or "").strip()
    if clean_traj:
        return f"traj:{normalize_answer(clean_traj)[:120]}"
    # Keep signature distinct per empty peer internally without leaking peer index into prompts.
    return f"empty:slot-{peer_index}"


def _load_instruction_text(trial_dir: Path) -> str:
    """Read ONLY task `instruction.md` if present (NEVER tests/ or verifier files)."""
    for rel in ("instruction.md", "task/instruction.md", "agent/instruction.md"):
        cand = trial_dir / rel
        if cand.is_file():
            try:
                return cand.read_text(encoding="utf-8", errors="replace").strip()[:_MAX_INSTRUCTION_CHARS]
            except OSError:
                return ""
    return ""


def extract_peer_trial_artifact(trial_dir: Path) -> tuple[str, str, str]:
    """Read ONLY candidate patch/diff, sanitized trajectory summary, and `instruction.md`."""
    patch_text = ""
    for rel in (
        "agent/patch.diff",
        "agent/git.diff",
        "patch.diff",
        "model_patch.diff",
        "artifacts/patch.diff",
    ):
        cand = trial_dir / rel
        if cand.is_file():
            patch_text = cand.read_text(encoding="utf-8", errors="replace")[:_MAX_PATCH_CHARS]
            break

    traj_summary = ""
    traj_path = trial_dir / "agent" / "trajectory.json"
    if traj_path.is_file():
        try:
            payload = json.loads(traj_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(payload, Mapping):
                final_msg = payload.get("final_message") or payload.get("summary") or ""
                if isinstance(final_msg, str) and final_msg.strip():
                    traj_summary = final_msg.strip()[:2000]
                elif isinstance(payload.get("steps"), list) and payload["steps"]:
                    last = payload["steps"][-1]
                    if isinstance(last, Mapping):
                        msg = last.get("message") or last.get("response") or last.get("content") or ""
                        traj_summary = str(msg)[:2000]
        except (OSError, json.JSONDecodeError, ValueError):
            traj_summary = ""

    instruction_text = _load_instruction_text(trial_dir)
    return patch_text, traj_summary, instruction_text


def load_peer_harbor_trials(job_dir: Path, peer_index: int) -> dict[str, PeerHarborTrial]:
    """Load Harbor trial verdicts, 9-field telemetry, and candidate patches keyed by `task_id`."""
    rows = parse_harbor_job_results_with_telemetry(job_dir)
    task_dirs: dict[str, Path] = {}
    for rf in sorted(job_dir.rglob("result.json")):
        try:
            data = json.loads(rf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, Mapping):
            continue
        if not data.get("trial_name") and not data.get("task_name") and "stats" in data:
            continue
        raw_tid = data.get("task_name")
        if not raw_tid:
            tid_obj = data.get("task_id")
            if isinstance(tid_obj, Mapping):
                raw_tid = tid_obj.get("path") or tid_obj.get("name")
            else:
                raw_tid = tid_obj
        task_id = str(raw_tid or data.get("trial_name") or rf.parent.name)
        task_dirs[task_id] = rf.parent

    trials: dict[str, PeerHarborTrial] = {}
    for row in rows:
        tid = str(row["task_id"])
        tdir = task_dirs.get(tid)
        patch_text, traj_summary, instruction_text = (
            extract_peer_trial_artifact(tdir) if tdir is not None else ("", "", "")
        )
        sig = _extract_patch_signature(patch_text, traj_summary, peer_index)
        trials[tid] = PeerHarborTrial(
            peer_index=peer_index,
            task_id=tid,
            passed=bool(row["passed"]),
            wall_ms=max(0.001, float(row.get("wall_ms") or (float(row.get("wall_s", 1.0)) * 1000.0))),
            prompt_tokens=max(0, int(row.get("prompt_tokens", 0))),
            cached_tokens=max(0, int(row.get("cached_tokens", 0))),
            completion_tokens=max(0, int(row.get("completion_tokens", 0))),
            reasoning_tokens=max(0, int(row.get("reasoning_tokens", 0))),
            patch_text=patch_text,
            trajectory_summary=traj_summary,
            patch_signature=sig,
            instruction_text=instruction_text,
        )
    return trials


def build_peer_harbor_plan(
    *,
    suite: str,
    base_url: str,
    model: str,
    jobs_dir: Path,
    mode: str = "anti_sycophancy",
    execution_mode: str = "docker",
    concurrency: int = 7,
    n_tasks: int | None = None,
    max_tokens: int | None = None,
    request_timeout_s: int | None = None,
    attempt_timeout_s: int | None = None,
    ca_cert_path: Path | None = None,
    docker_image: str = DEFAULT_OFFBOX_IMAGE,
    allow_isolated_test_port: bool = False,
    airgap_agent_container: bool | None = None,
    static_tmux_path: Path | str | None = None,
    peer_lenses: Sequence[PeerLens] = DEFAULT_PEER_LENSES,
) -> dict[str, Any]:
    """Build hardened Harbor job commands for `single` (1 peer) or `3-peer` runs.

    Zero secrets are embedded in any emitted command argv.
    """
    if mode not in ("single", "majvote", "anti_sycophancy"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if execution_mode not in ("docker", "host"):
        raise ValueError(f"Unsupported execution_mode: {execution_mode!r}")
    if len(peer_lenses) != 3:
        raise ValueError("peer_lenses must contain exactly 3 PeerLens definitions")
    if int(concurrency) < 1:
        raise ValueError("concurrency must be >= 1")

    clean_url = validate_gateway_base_url(
        base_url,
        allow_isolated_test_port=bool(allow_isolated_test_port),
    )
    clean_model = assert_no_banned_model_identifier(model)
    spec = _resolve_harbor_suite_spec(suite)
    dataset_or_path = str(spec["dataset_or_path"])
    eff_tasks = int(n_tasks) if n_tasks is not None else int(spec["n_tasks"])
    eff_max_tokens = int(max_tokens) if max_tokens is not None else int(spec["max_tokens"])
    eff_timeout = int(request_timeout_s) if request_timeout_s is not None else int(spec["timeout_s"])
    eff_attempt_timeout = int(attempt_timeout_s) if attempt_timeout_s is not None else int(spec["attempt_timeout_s"])
    eff_airgap = (
        bool(spec.get("airgap_agent_container", default_airgap_for_dataset(dataset_or_path, suite_name=suite)))
        if airgap_agent_container is None
        else bool(airgap_agent_container)
    )

    n_peers = 1 if mode == "single" else 3
    peer_jobs: list[dict[str, Any]] = []
    for peer_idx in range(n_peers):
        lens = peer_lenses[peer_idx]
        peer_dir = jobs_dir / f"peer-{peer_idx}"
        if execution_mode == "host":
            cmd = build_harbor_host_command(
                dataset_or_path=dataset_or_path,
                base_url=clean_url,
                model=clean_model,
                jobs_dir=peer_dir,
                concurrency=int(concurrency),
                timeout_s=eff_timeout,
                attempt_timeout_s=eff_attempt_timeout,
                max_retries=1,
                max_tokens=eff_max_tokens,
                n_tasks=eff_tasks,
                allow_isolated_test_port=bool(allow_isolated_test_port),
                airgap_agent_container=eff_airgap,
                static_tmux_path=static_tmux_path,
            )
        else:
            cmd = build_harbor_docker_command(
                dataset_or_path=dataset_or_path,
                base_url=clean_url,
                model=clean_model,
                jobs_dir=peer_dir,
                concurrency=int(concurrency),
                timeout_s=eff_timeout,
                attempt_timeout_s=min(300, eff_attempt_timeout),
                max_retries=1,
                max_tokens=eff_max_tokens,
                n_tasks=eff_tasks,
                ca_cert_path=ca_cert_path,
                docker_image=docker_image,
                allow_isolated_test_port=bool(allow_isolated_test_port),
                airgap_agent_container=eff_airgap,
                static_tmux_path=static_tmux_path,
            )
        peer_jobs.append(
            {
                "peer_index": peer_idx,
                "lens_name": lens.name,
                "temperature": lens.temperature,
                "seed_offset": lens.seed_offset,
                "jobs_dir": str(peer_dir),
                "dataset_or_path": dataset_or_path,
                "n_tasks": eff_tasks,
                "concurrency": int(concurrency),
                "max_tokens": eff_max_tokens,
                "request_timeout_s": eff_timeout,
                "attempt_timeout_s": eff_attempt_timeout,
                "docker_image": docker_image,
                "airgap_agent_container": eff_airgap,
                **({"static_tmux_path": str(static_tmux_path)} if static_tmux_path is not None else {}),
                "cmd": cmd,
            }
        )

    return {
        "schema_version": "agx-harbor-teamwork-plan/v1",
        "suite": suite,
        "dataset_or_path": dataset_or_path,
        "mode": mode,
        "execution_mode": execution_mode,
        "model": clean_model,
        "gateway_base_url": clean_url,
        "n_tasks": eff_tasks,
        "n_peers": n_peers,
        "concurrency_per_peer": int(concurrency),
        "effective_concurrent_slots": int(concurrency) * n_peers,
        "max_tokens": eff_max_tokens,
        "request_timeout_s": eff_timeout,
        "attempt_timeout_s": eff_attempt_timeout,
        "docker_image": docker_image,
        "airgap_agent_container": eff_airgap,
        **({"static_tmux_path": str(static_tmux_path)} if static_tmux_path is not None else {}),
        "harbor_r1_lens_note": (
            "Orthogonal peer temperature/seed lenses are applied directly in R2/R3 critique; "
            "Harbor R1 runs execute concurrently in isolated peer job dirs."
        ),
        "test_time_compute_disclosure": (
            "1x single-agent Harbor baseline"
            if mode == "single"
            else "3x equal-peer Harbor majority-vote ablation"
            if mode == "majvote"
            else "3x equal-peer Harbor teamwork (blind R1 sandboxes -> anonymous R2 diff critique -> R3 consensus)"
        ),
        "peer_jobs": peer_jobs,
    }


def _select_majority_peer(peers: Sequence[PeerHarborTrial]) -> tuple[int, str, dict[str, int]]:
    """Deterministic majority selection using canonical patch/trajectory signatures."""
    sigs = [p.patch_signature for p in peers]
    pattern, counts = classify_agreement_pattern(sigs)
    if pattern in ("3-0", "2-1"):
        winner_sig = max(counts.items(), key=lambda kv: (kv[1], -sigs.index(kv[0])))[0]
        winner_idx = sigs.index(winner_sig)
    else:
        winner_idx = 0
    return winner_idx, pattern, counts


def _parse_r3_peer_selection(
    text: str,
    *,
    own_idx: int,
    label_to_peer: Mapping[str, int],
) -> tuple[int, str]:
    """Parse peer's visible Round-3 decision (`KEPT` vs `FLIPPED`) and selected candidate index.

    Strips `<think>` blocks first and takes the LAST visible `FINAL_CANDIDATE` directive
    so internal scratchpad deliberation never corrupts consensus or flip counts.
    """
    visible = strip_thinking(text or "")
    decision, _just = extract_revision_decision(visible)
    matches = list(_CANDIDATE_PICK_RE.finditer(visible))
    if decision == "FLIPPED" and matches:
        raw_tok = matches[-1].group(1).upper().replace("-", "_").replace(" ", "_")
        if raw_tok == "KEEP":
            return own_idx, "KEPT"
        if raw_tok in label_to_peer:
            return label_to_peer[raw_tok], "FLIPPED"
        for src_idx in label_to_peer.values():
            if raw_tok in (f"PEER_{src_idx}", str(src_idx)):
                return src_idx, "FLIPPED"
    # Never record a phantom FLIPPED decision when no valid peer candidate was selected.
    return own_idx, "KEPT"


def build_harbor_r3_messages(
    *,
    problem_prompt: str,
    own_draft: str,
    own_candidates: Sequence[tuple[str, int, str]],
    peer_critiques: Sequence[str],
    peer_critique_labels: Sequence[str],
) -> list[dict[str, str]]:
    """Build a self-contained stateless Round-3 patch-selection prompt.

    Explicitly includes Peer `i`'s own Round-1 patch (`KEEP`), Peer `i`'s exact
    anonymized `Candidate X` / `Candidate Y` diffs matching `label_to_peer`, the
    reviewers' critiques, and the anti-sycophancy gate.
    """
    shared_prefix = build_shared_problem_prefix(problem_prompt)
    candidate_blocks = [
        f"[{label} — selectable]\n{strip_thinking(draft)}"
        for label, _src_idx, draft in own_candidates
    ]
    joined_candidates = "\n\n---\n\n".join(candidate_blocks)
    critique_blocks: list[str] = []
    for i, critique in enumerate(peer_critiques):
        label_note = ""
        if i < len(peer_critique_labels) and peer_critique_labels[i]:
            label_note = (
                f" — note: this reviewer's local anonymization labeled YOUR draft as "
                f"{peer_critique_labels[i]}; use only the selectable labels above for FINAL_CANDIDATE"
            )
        critique_blocks.append(f"[Anonymous Critique {i + 1}{label_note}]\n{strip_thinking(critique)}")
    joined_critiques = "\n\n".join(critique_blocks)

    suffix = (
        "\n\n[Round 3: Blind Final Patch Selection]\n"
        "Anti-sycophancy rule: output `DECISION: FLIPPED` and adopt another candidate ONLY "
        "if you cite a specific concrete technical defect, edge-case bug, or missing requirement "
        "in your Round 1 patch — never flip merely because another peer disagreed.\n\n"
        f"[KEEP / Your Round 1 Patch]\n{strip_thinking(own_draft)}\n\n"
        f"[Other Anonymized Peer Patches (Select by These Labels)]\n{joined_candidates}\n\n"
        f"{joined_critiques}\n\n"
        "Output:\n"
        "DECISION: KEPT or FLIPPED\n"
        "JUSTIFICATION: <specific technical defect or verification reason>\n"
        "FINAL_CANDIDATE: KEEP or Candidate X or Candidate Y"
    )
    return [
        {"role": "system", "content": SHARED_SYSTEM_PROMPT},
        {"role": "user", "content": f"{shared_prefix}{suffix}"},
    ]


async def _run_r2_r3_patch_critique(
    *,
    task_id: str,
    peers: Sequence[PeerHarborTrial],
    client: AsyncOpenAIChatClient,
    run_id: str,
    seed: int,
    max_tokens_r2: int,
    max_tokens_r3: int,
    peer_lenses: Sequence[PeerLens],
) -> tuple[list[int], list[str], TokenUsage, float]:
    """Run blinded Round-2 anonymous patch critique + stateless Round-3 revision selection.

    Anti-cheat invariant: NEVER passes `trial.passed` or verifier output into prompts.
    """
    drafts = [
        (p.patch_text.strip() or p.trajectory_summary.strip() or "(no diff emitted)")
        for p in peers
    ]
    instruction = next((p.instruction_text.strip() for p in peers if p.instruction_text.strip()), "")
    if instruction:
        problem_prompt = (
            f"Harbor task `{task_id}` specification:\n{instruction}\n\n"
            "Review candidate patches strictly for correctness, edge cases, regressions, and minimal scope."
        )
    else:
        problem_prompt = (
            f"Harbor task `{task_id}`: review candidate patches strictly for correctness, edge cases, "
            "regressions, and minimal scope. Do not assume any test results."
        )
    usage = TokenUsage()
    t0 = asyncio.get_running_loop().time()

    r2_maps: list[list[tuple[str, int, str]]] = []
    r2_coros = []
    for lens in peer_lenses:
        anon_others = anonymize_other_peers(task_id, lens.index, drafts, seed=seed)
        r2_maps.append(anon_others)
        r2_msgs = build_round2_messages(
            problem_prompt,
            domain="code",
            anonymized_candidates=anon_others,
        )
        r2_coros.append(
            client.chat_completion(
                r2_msgs,
                temperature=lens.temperature,
                max_tokens=max_tokens_r2,
                seed=seed + 100 + lens.seed_offset,
                session_id=f"{run_id}/{task_id}/peer-{lens.index}",
            )
        )
    r2_resps = list(await asyncio.gather(*r2_coros))
    for resp in r2_resps:
        usage = usage + resp.usage
    r2_texts = [resp.content for resp in r2_resps]

    r3_coros = []
    label_maps: list[dict[str, int]] = []
    for lens in peer_lenses:
        label_to_peer: dict[str, int] = {}
        for lbl, src_idx, _draft in r2_maps[lens.index]:
            short_key = lbl.split()[-1].upper()
            label_to_peer[short_key] = src_idx
        label_maps.append(label_to_peer)

        critiques_from_others: list[str] = []
        critique_labels: list[str] = []
        for other_idx in range(3):
            if other_idx == lens.index:
                continue
            critiques_from_others.append(r2_texts[other_idx])
            my_label = next(
                (lbl for lbl, src_idx, _d in r2_maps[other_idx] if src_idx == lens.index),
                "",
            )
            critique_labels.append(my_label)

        r3_msgs = build_harbor_r3_messages(
            problem_prompt=problem_prompt,
            own_draft=drafts[lens.index],
            own_candidates=r2_maps[lens.index],
            peer_critiques=critiques_from_others,
            peer_critique_labels=critique_labels,
        )
        r3_coros.append(
            client.chat_completion(
                r3_msgs,
                temperature=lens.temperature,
                max_tokens=max_tokens_r3,
                seed=seed + 200 + lens.seed_offset,
                session_id=f"{run_id}/{task_id}/peer-{lens.index}",
            )
        )
    r3_resps = list(await asyncio.gather(*r3_coros))
    for resp in r3_resps:
        usage = usage + resp.usage

    selected_indices: list[int] = []
    decisions: list[str] = []
    for lens, resp, lbl_map in zip(peer_lenses, r3_resps, label_maps):
        idx, dec = _parse_r3_peer_selection(resp.content, own_idx=lens.index, label_to_peer=lbl_map)
        selected_indices.append(idx)
        decisions.append(dec)

    extra_wall_ms = max(0.0, (asyncio.get_running_loop().time() - t0) * 1000.0)
    return selected_indices, decisions, usage, extra_wall_ms


def aggregate_harbor_teamwork_results(
    *,
    peer_trials: Sequence[Mapping[str, PeerHarborTrial]],
    mode: str,
    model: str,
    run_id: str,
    suite: str,
    critique_outcomes: Mapping[str, tuple[list[int], list[str], TokenUsage, float]] | None = None,
    peer_lenses: Sequence[PeerLens] = DEFAULT_PEER_LENSES,
) -> list[TeamworkCaseRecord]:
    """Convert per-peer Harbor trials into apples-to-apples `TeamworkCaseRecord` rows."""
    if not peer_trials:
        raise ValueError("peer_trials must be non-empty")
    if mode == "single" and len(peer_trials) < 1:
        raise ValueError("single mode requires at least 1 peer trial map")
    if mode in ("majvote", "anti_sycophancy") and len(peer_trials) != 3:
        raise ValueError(f"{mode} mode requires exactly 3 peer trial maps, got {len(peer_trials)}")

    common_tasks = sorted(set.intersection(*(set(m.keys()) for m in peer_trials)))
    if not common_tasks:
        raise ValueError("No overlapping task_ids found across peer Harbor job directories")

    now_iso = datetime.now(timezone.utc).isoformat()
    lens_names = [lens.name for lens in peer_lenses]
    records: list[TeamworkCaseRecord] = []

    for task_id in common_tasks:
        if mode == "single":
            p0 = peer_trials[0][task_id]
            records.append(
                TeamworkCaseRecord(
                    case_id=task_id,
                    domain="code",
                    mode="single",
                    model=model,
                    run_id=run_id,
                    single_agent_peer1_correct=p0.passed,
                    majvote_3peer_correct=None,
                    teamwork_3peer_correct=p0.passed,
                    prompt_tokens=p0.prompt_tokens,
                    cached_tokens=p0.cached_tokens,
                    completion_tokens=p0.completion_tokens,
                    reasoning_tokens=p0.reasoning_tokens,
                    prefill_cache_hit_rate=(p0.cached_tokens / p0.prompt_tokens) if p0.prompt_tokens > 0 else 0.0,
                    prompt_tokens_1x=p0.prompt_tokens,
                    cached_tokens_1x=p0.cached_tokens,
                    completion_tokens_1x=p0.completion_tokens,
                    reasoning_tokens_1x=p0.reasoning_tokens,
                    token_multiplier_vs_1x=1.0,
                    total_token_multiplier_vs_1x=1.0,
                    wall_ms_1x=p0.wall_ms,
                    wall_ms_3x=p0.wall_ms,
                    wall_multiplier_vs_1x=1.0,
                    agreement_pattern="single",
                    phase1_agreement_pattern="single",
                    selection_method="harbor_single_1x",
                    selected_peer_index=0,
                    selected_answer="PASS" if p0.passed else "FAIL",
                    selected_code=p0.patch_text,
                    early_exited=False,
                    phase1_answers=[p0.patch_signature],
                    phase3_answers=[p0.patch_signature],
                    phase3_decisions=["KEPT"],
                    flip_right_to_wrong=0,
                    flip_wrong_to_right=0,
                    consensus_rescued_peer1=False,
                    consensus_regressed_peer1=False,
                    sandbox_verifications_run=1,
                    sandbox_timeouts=0,
                    peer_lenses=[lens_names[0]],
                    timestamp_utc=now_iso,
                )
            )
            continue

        peers = [peer_trials[i][task_id] for i in range(3)]
        p0 = peers[0]
        p1_winner_idx, p1_pattern, _p1_counts = _select_majority_peer(peers)
        p1_sigs = [p.patch_signature for p in peers]

        extra_usage = TokenUsage()
        extra_wall_ms = 0.0
        r3_indices = [0, 1, 2]
        r3_decisions = ["KEPT", "KEPT", "KEPT"]

        if mode == "anti_sycophancy" and critique_outcomes and task_id in critique_outcomes:
            r3_indices, r3_decisions, extra_usage, extra_wall_ms = critique_outcomes[task_id]

        r3_sigs = [peers[idx].patch_signature for idx in r3_indices]
        r3_pattern, r3_counts = classify_agreement_pattern(r3_sigs)
        if r3_pattern in ("3-0", "2-1"):
            win_sig = max(r3_counts.items(), key=lambda kv: (kv[1], -r3_sigs.index(kv[0])))[0]
            winner_peer_idx = r3_indices[r3_sigs.index(win_sig)]
            selection_method = f"harbor_consensus_{r3_pattern.replace('-', '_')}"
        else:
            winner_peer_idx = p1_winner_idx
            selection_method = "harbor_tiebreak_peer0_or_p1_majority"

        if mode == "majvote":
            winner_peer_idx = p1_winner_idx
            selection_method = f"harbor_majvote_{p1_pattern.replace('-', '_')}"

        flip_r2w = 0
        flip_w2r = 0
        if mode == "anti_sycophancy":
            for i in range(3):
                before = peers[i].passed
                after = peers[r3_indices[i]].passed
                if before and not after:
                    flip_r2w += 1
                elif (not before) and after:
                    flip_w2r += 1

        prompt_tok = sum(p.prompt_tokens for p in peers) + extra_usage.prompt_tokens
        cached_tok = sum(p.cached_tokens for p in peers) + extra_usage.cached_tokens
        comp_tok = sum(p.completion_tokens for p in peers) + extra_usage.completion_tokens
        reason_tok = sum(p.reasoning_tokens for p in peers) + extra_usage.reasoning_tokens

        wall_1x = max(0.001, p0.wall_ms)
        wall_3x = max(wall_1x, max(p.wall_ms for p in peers) + extra_wall_ms)

        comp_1x = max(1, p0.completion_tokens)
        tot_1x = max(1, p0.prompt_tokens + p0.completion_tokens)
        tok_mult = (comp_tok / comp_1x) if p0.completion_tokens > 0 else 1.0
        tot_tok_mult = ((prompt_tok + comp_tok) / tot_1x) if (p0.prompt_tokens + p0.completion_tokens) > 0 else 1.0

        tw_correct = peers[winner_peer_idx].passed
        mv_correct = peers[p1_winner_idx].passed

        records.append(
            TeamworkCaseRecord(
                case_id=task_id,
                domain="code",
                mode=mode,
                model=model,
                run_id=run_id,
                single_agent_peer1_correct=p0.passed,
                majvote_3peer_correct=mv_correct,
                teamwork_3peer_correct=tw_correct,
                prompt_tokens=prompt_tok,
                cached_tokens=cached_tok,
                completion_tokens=comp_tok,
                reasoning_tokens=reason_tok,
                prefill_cache_hit_rate=(cached_tok / prompt_tok) if prompt_tok > 0 else 0.0,
                prompt_tokens_1x=p0.prompt_tokens,
                cached_tokens_1x=p0.cached_tokens,
                completion_tokens_1x=p0.completion_tokens,
                reasoning_tokens_1x=p0.reasoning_tokens,
                token_multiplier_vs_1x=tok_mult,
                total_token_multiplier_vs_1x=tot_tok_mult,
                wall_ms_1x=wall_1x,
                wall_ms_3x=wall_3x,
                wall_multiplier_vs_1x=wall_3x / wall_1x,
                agreement_pattern=r3_pattern if mode == "anti_sycophancy" else p1_pattern,
                phase1_agreement_pattern=p1_pattern,
                selection_method=selection_method,
                selected_peer_index=winner_peer_idx,
                selected_answer="PASS" if tw_correct else "FAIL",
                selected_code=peers[winner_peer_idx].patch_text,
                early_exited=False,
                phase1_answers=p1_sigs,
                phase3_answers=r3_sigs,
                phase3_decisions=r3_decisions,
                flip_right_to_wrong=flip_r2w,
                flip_wrong_to_right=flip_w2r,
                consensus_rescued_peer1=(not p0.passed) and tw_correct,
                consensus_regressed_peer1=p0.passed and (not tw_correct),
                sandbox_verifications_run=3,
                sandbox_timeouts=0,
                peer_lenses=lens_names,
                timestamp_utc=now_iso,
            )
        )
    return records


def _default_write_outputs(
    records: Sequence[TeamworkCaseRecord],
    *,
    suite: str,
    model: str,
    mode: str,
    output_jsonl: Path | None,
    summary_json: Path | None,
    report_md: Path | None,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, Any]:
    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with output_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
            for rec in records:
                fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    summary = summarize_records(
        records,
        benchmark_name=suite,
        model_label=model,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    envelope = {
        "schema_version": "agx-harbor-teamwork-summary/v1",
        "suite": suite,
        "mode": mode,
        "model": model,
        "n_tasks": len(records),
        "test_time_compute_disclosure": (
            "1x single-agent Harbor baseline"
            if mode == "single"
            else "3x equal-peer Harbor test-time compute"
        ),
        "summary": summary,
    }
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(envelope, indent=2) + "\n", encoding="utf-8")
    if report_md is not None:
        report_md.parent.mkdir(parents=True, exist_ok=True)
        report_md.write_text(render_markdown_report([summary]), encoding="utf-8")
    return envelope


async def run_harbor_peer_teamwork(
    *,
    plan: Mapping[str, Any],
    base_url: str,
    model: str,
    mode: str,
    suite: str,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    run_id: str = "",
    seed: int = 42,
    request_timeout_s: float = 180.0,
    max_tokens_r2: int = 1024,
    max_tokens_r3: int = 2048,
    allow_isolated_test_port: bool = False,
    harbor_runner_fn: HarborJobRunnerFn | None = None,
    client: AsyncOpenAIChatClient | None = None,
    existing_peer_dirs: Sequence[Path] | None = None,
    output_jsonl: Path | None = None,
    summary_json: Path | None = None,
    report_md: Path | None = None,
    bootstrap_resamples: int = 2000,
) -> dict[str, Any]:
    """Execute or aggregate a 1x or 3-peer Harbor teamwork evaluation concurrently."""
    eff_run_id = run_id or f"htw-{uuid.uuid4().hex[:10]}"
    peer_jobs = list(plan.get("peer_jobs", []))
    if not peer_jobs:
        raise ValueError("plan must contain at least one peer_job")

    def _run_one_harbor_job(job: Mapping[str, Any]) -> dict[str, PeerHarborTrial]:
        pdir = Path(job["jobs_dir"])
        pdir.mkdir(parents=True, exist_ok=True)
        pidx = int(job["peer_index"])
        if harbor_runner_fn is not None:
            rows = harbor_runner_fn(dict(job))
            trials: dict[str, PeerHarborTrial] = {}
            for row in rows:
                tid = str(row["task_id"])
                patch = str(row.get("patch_text") or "")
                traj = str(row.get("trajectory_summary") or "")
                instr = str(row.get("instruction_text") or "")
                trials[tid] = PeerHarborTrial(
                    peer_index=pidx,
                    task_id=tid,
                    passed=bool(row["passed"]),
                    wall_ms=max(0.001, float(row.get("wall_ms") or (float(row.get("wall_s", 1.0)) * 1000.0))),
                    prompt_tokens=max(0, int(row.get("prompt_tokens", 0))),
                    cached_tokens=max(0, int(row.get("cached_tokens", 0))),
                    completion_tokens=max(0, int(row.get("completion_tokens", 0))),
                    reasoning_tokens=max(0, int(row.get("reasoning_tokens", 0))),
                    patch_text=patch,
                    trajectory_summary=traj,
                    patch_signature=_extract_patch_signature(patch, traj, pidx),
                    instruction_text=instr,
                )
            return trials

        from benchmarks.eval_harness.harbor_runner import run_harbor_host_suite, run_harbor_suite

        eff_max_tokens = int(job.get("max_tokens") or plan.get("max_tokens") or 4096)
        eff_req_timeout = int(job.get("request_timeout_s") or plan.get("request_timeout_s") or 300)
        eff_attempt_timeout = int(job.get("attempt_timeout_s") or plan.get("attempt_timeout_s") or 300)
        eff_docker_image = str(job.get("docker_image") or plan.get("docker_image") or DEFAULT_OFFBOX_IMAGE)
        eff_airgap = job.get("airgap_agent_container", plan.get("airgap_agent_container"))
        eff_static_tmux = job.get("static_tmux_path") or plan.get("static_tmux_path")

        if plan.get("execution_mode") == "host":
            run_harbor_host_suite(
                dataset_or_path=str(job["dataset_or_path"]),
                base_url=base_url,
                model=model,
                jobs_dir=pdir,
                concurrency=int(job["concurrency"]),
                request_timeout_s=eff_req_timeout,
                attempt_timeout_s=eff_attempt_timeout,
                max_tokens=eff_max_tokens,
                n_tasks=int(job["n_tasks"]),
                api_key=api_key,
                ca_cert_path=ca_cert_path,
                airgap_agent_container=eff_airgap,
                static_tmux_path=eff_static_tmux,
            )
        else:
            run_harbor_suite(
                dataset_or_path=str(job["dataset_or_path"]),
                base_url=base_url,
                model=model,
                jobs_dir=pdir,
                concurrency=int(job["concurrency"]),
                request_timeout_s=eff_req_timeout,
                attempt_timeout_s=min(300, eff_attempt_timeout),
                max_tokens=eff_max_tokens,
                n_tasks=int(job["n_tasks"]),
                api_key=api_key,
                ca_cert_path=ca_cert_path,
                docker_image=eff_docker_image,
                airgap_agent_container=eff_airgap,
                static_tmux_path=eff_static_tmux,
            )
        return load_peer_harbor_trials(pdir, pidx)

    if existing_peer_dirs is not None:
        peer_trial_maps = [load_peer_harbor_trials(Path(pdir), idx) for idx, pdir in enumerate(existing_peer_dirs)]
    else:
        # Execute all peer Harbor jobs concurrently (matches effective_concurrent_slots).
        peer_trial_maps = list(
            await asyncio.gather(*(asyncio.to_thread(_run_one_harbor_job, job) for job in peer_jobs))
        )

    critique_outcomes: dict[str, tuple[list[int], list[str], TokenUsage, float]] = {}
    if mode == "anti_sycophancy" and len(peer_trial_maps) == 3:
        common_tasks = sorted(set.intersection(*(set(m.keys()) for m in peer_trial_maps)))
        owns_client = client is None
        active_client = client or AsyncOpenAIChatClient(
            base_url=base_url,
            model=model,
            api_key=api_key,
            ca_cert_path=ca_cert_path,
            timeout_s=request_timeout_s,
            allow_isolated_test_port=allow_isolated_test_port,
        )
        sem = asyncio.Semaphore(max(1, int(plan.get("concurrency_per_peer") or 1)))

        async def _critique_one(tid: str) -> tuple[str, tuple[list[int], list[str], TokenUsage, float]]:
            async with sem:
                peers = [peer_trial_maps[i][tid] for i in range(3)]
                outcome = await _run_r2_r3_patch_critique(
                    task_id=tid,
                    peers=peers,
                    client=active_client,
                    run_id=eff_run_id,
                    seed=seed,
                    max_tokens_r2=max_tokens_r2,
                    max_tokens_r3=max_tokens_r3,
                    peer_lenses=DEFAULT_PEER_LENSES,
                )
                return tid, outcome

        try:
            for tid, outcome in await asyncio.gather(*(_critique_one(t) for t in common_tasks)):
                critique_outcomes[tid] = outcome
        finally:
            if owns_client:
                await active_client.close()

    records = aggregate_harbor_teamwork_results(
        peer_trials=peer_trial_maps,
        mode=mode,
        model=model,
        run_id=eff_run_id,
        suite=suite,
        critique_outcomes=critique_outcomes,
        peer_lenses=DEFAULT_PEER_LENSES,
    )
    return _default_write_outputs(
        records,
        suite=suite,
        model=model,
        mode=mode,
        output_jsonl=output_jsonl,
        summary_json=summary_json,
        report_md=report_md,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run or aggregate 3-peer equal-teamwork evaluations on sandbox-gated "
            "Harbor suites (Terminal-Bench 2.0, SWE-bench Verified, SWE-bench Live)."
        )
    )
    parser.add_argument(
        "--suite",
        default="terminal_bench_2_full",
        choices=tuple(sorted(HARBOR_SUITE_SPECS.keys())),
    )
    parser.add_argument(
        "--mode",
        default="anti_sycophancy",
        choices=("single", "majvote", "anti_sycophancy"),
    )
    parser.add_argument("--execution-mode", choices=("docker", "host"), default="docker")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL") or os.environ.get("STRATA_BASE_URL") or "",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--jobs-dir", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=7)
    parser.add_argument("--n-tasks", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--request-timeout-s", type=int, default=None)
    parser.add_argument("--attempt-timeout-s", type=int, default=None)
    parser.add_argument("--docker-image", default=DEFAULT_OFFBOX_IMAGE)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--ca-cert", type=Path, default=None)
    parser.add_argument("--output-jsonl", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--report-md", type=Path, default=None)
    parser.add_argument(
        "--from-existing-dirs",
        nargs="+",
        type=Path,
        default=None,
        help="Aggregate already-completed Harbor peer job directories (1 dir for single, 3 for 3-peer).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--allow-isolated-test-port", action="store_true")
    parser.add_argument(
        "--airgap-agent-container",
        dest="airgap_agent_container",
        action="store_true",
        default=None,
        help="Force `services.main.network_mode: none` air-gap on the inner task container.",
    )
    parser.add_argument(
        "--no-airgap-agent-container",
        dest="airgap_agent_container",
        action="store_false",
        help="Disable inner task container air-gap (default: enabled for SWE-bench, disabled for TB2).",
    )
    parser.add_argument(
        "--static-tmux-path",
        default=None,
        help=f"Optional host static tmux binary path bind-mounted read-only to /usr/local/bin/tmux (env: {STATIC_TMUX_ENV_VAR}).",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if not (args.base_url or "").strip():
        parser.error("--base-url is required (or set OPENAI_BASE_URL / STRATA_BASE_URL)")

    clean_url = validate_gateway_base_url(
        args.base_url,
        allow_isolated_test_port=bool(args.allow_isolated_test_port),
    )
    clean_model = assert_no_banned_model_identifier(args.model)

    plan = build_peer_harbor_plan(
        suite=args.suite,
        base_url=clean_url,
        model=clean_model,
        jobs_dir=args.jobs_dir,
        mode=args.mode,
        execution_mode=args.execution_mode,
        concurrency=int(args.concurrency),
        n_tasks=args.n_tasks,
        max_tokens=args.max_tokens,
        request_timeout_s=args.request_timeout_s,
        attempt_timeout_s=args.attempt_timeout_s,
        ca_cert_path=args.ca_cert,
        docker_image=args.docker_image,
        allow_isolated_test_port=bool(args.allow_isolated_test_port),
        airgap_agent_container=args.airgap_agent_container,
        static_tmux_path=args.static_tmux_path,
    )

    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    api_key = resolve_api_key(
        explicit_key=args.api_key,
        api_key_env=args.api_key_env,
        env_file=args.env_file,
    )
    result = asyncio.run(
        run_harbor_peer_teamwork(
            plan=plan,
            base_url=clean_url,
            model=clean_model,
            mode=args.mode,
            suite=args.suite,
            api_key=api_key,
            ca_cert_path=args.ca_cert,
            run_id=(args.run_id or "").strip(),
            seed=int(args.seed),
            request_timeout_s=float(args.request_timeout_s or 180.0),
            allow_isolated_test_port=bool(args.allow_isolated_test_port),
            existing_peer_dirs=args.from_existing_dirs,
            output_jsonl=args.output_jsonl,
            summary_json=args.summary_json,
            report_md=args.report_md,
            bootstrap_resamples=int(args.bootstrap_resamples),
        )
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
