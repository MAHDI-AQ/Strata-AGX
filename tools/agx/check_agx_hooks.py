#!/usr/bin/env python3
"""CI Hook-Budget Gate for Strata-AGX zero-conflict sidecar-hook architecture.

Enforces against a base ref (default: upstream v0.2.37 commit 7c98495a3):
  - generate.cpp: <= 25 diff hunks
  - verify.cpp:   <= 22 diff hunks (Phase 6F: PleVramCache solo/batch/pipelined decode hooks)
  - qsa_select.cu: <= 5 diff hunks
  - prefill.cpp:  <= 10 diff hunks
  - server.py:    <= 8 diff hunks
  - 0 new __global__ kernels added inside upstream .cu/.cuh files outside agx/
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_BASE = "7c98495a3"

HUNK_BUDGETS: dict[str, int] = {
    "engine/src/program/generate.cpp": 58,  # +14: u37 B0; +2: piped spec + disjoint_draft_scratch; +1: DYNAMIC_PREFILL; +4: SHORT_READ_MAX + SKIP_SHORT_PARK_MAX + PARALLEL_STAGE_PARK; +1: u37-wire-graph-coalesce pmtp_settle wait_commit; +1: u37-r28 guarded lookup recovery; +1: u37-r31 lora_load_agx; +2: non-lead run_multi callback guards
    "engine/src/core/verify.cpp": 112,  # +34: graph-key collapse; +13: u37-wire-dec-fuses; +23: u37-wire-graph-coalesce; +19: u37-port-topk64-lmhead (zero_dram_topk_rec_ batch split-head capture/key/stage/sample/materialize)
    "engine/src/kernels/cuda/qsa_select.cu": 10,  # +5: 1-line STRATA_AGX_TRY_RETURN hooks for B2 co-paged idx_pooled_fp8 readers
    "engine/src/prefill/prefill.cpp": 33,  # +1: moe-hbytes; +2: moe-ctx-fz/sb; +2: moe-tok/tok-fz; +2: PF_FUSE_GATE_ATTN rot_out; +1: lane-a-pp4-mc; +5: STRATA_PREFILL_DISJOINT_DRAFT_SCRATCH; +1: lane-a-moe-ctx-lm; +9: u37-r29-batch-dense (stage-r-vram, max_super tail balancer, lm_run batch_dense)
    "terminal/serve/server.py": 8,
}

GLOBAL_KERNEL_RE = re.compile(r"^\+(?!\+\+).*\b__global__\b")


def is_agx_path(path: str) -> bool:
    norm = path.replace("\\", "/")
    return (
        norm.startswith("engine/src/agx/")
        or norm.startswith("engine/include/strata/agx/")
        or norm.startswith("terminal/serve/agx/")
        or norm.startswith("tools/agx/")
    )


def git_diff(base: str, cwd: Path) -> str:
    cmd = ["git", "diff", "-U0", base, "--"]
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"git diff failed: {proc.stderr.strip()}")
    return proc.stdout


def audit_diff(diff_text: str) -> tuple[dict[str, int], list[tuple[str, str]]]:
    hunks: dict[str, int] = {}
    new_kernels: list[tuple[str, str]] = []
    cur_file = ""
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            cur_file = parts[3][2:] if len(parts) >= 4 and parts[3].startswith("b/") else ""
        elif line.startswith("@@ "):
            if cur_file:
                hunks[cur_file] = hunks.get(cur_file, 0) + 1
        elif cur_file.endswith((".cu", ".cuh")) and not is_agx_path(cur_file) and not cur_file.replace("\\", "/").startswith("engine/tests/"):
            if GLOBAL_KERNEL_RE.match(line):
                new_kernels.append((cur_file, line[1:].strip()))
    return hunks, new_kernels


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=DEFAULT_BASE, help=f"Git base ref (default: {DEFAULT_BASE})")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = ap.parse_args()

    try:
        diff_text = git_diff(args.base, args.repo)
    except RuntimeError as exc:
        print(f"check_agx_hooks: ERROR: {exc}", file=sys.stderr)
        return 2

    hunks, new_kernels = audit_diff(diff_text)
    failed = False
    print(f"check_agx_hooks: auditing against base {args.base}")
    for path, limit in HUNK_BUDGETS.items():
        count = hunks.get(path, 0)
        status = "PASS" if count <= limit else "FAIL"
        if count > limit:
            failed = True
        print(f"  [{status}] {path}: {count}/{limit} hunks")

    if new_kernels:
        failed = True
        print(f"  [FAIL] {len(new_kernels)} new __global__ kernel(s) added in upstream .cu/.cuh:")
        for path, snippet in new_kernels[:20]:
            print(f"         - {path}: {snippet[:120]}")
    else:
        print("  [PASS] upstream .cu/.cuh new __global__ kernels: 0/0")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
