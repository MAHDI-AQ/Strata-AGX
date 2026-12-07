#!/usr/bin/env python3
"""Bounded CUDA Tier 0 + 4-tool compute-sanitizer matrix runner for Strata-AGX.

Enforces:
- CUDA_DEVICE_ORDER=PCI_BUS_ID and solo test GPU isolation (default GPU 2; never GPU 0/1)
- Zero-NVML lock discipline (AGX_ENABLE_DMON=0, refuses to run while strata-host is alive)
- Bounded per-target wall timeout (<= 90s default) and --sanitizer edge flags
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

DEFAULT_BUILD_DIR = Path(__file__).resolve().parents[2] / "build"
COMPUTE_SANITIZER = "/usr/bin/compute-sanitizer"
TOOLS: tuple[tuple[str, list[str]], ...] = (
    ("memcheck", ["--tool", "memcheck"]),
    ("racecheck", ["--tool", "racecheck", "--racecheck-report", "hazard"]),
    ("initcheck", ["--tool", "initcheck"]),
    ("synccheck", ["--tool", "synccheck"]),
)

# (binary_name, extra_args)
SANITIZER_TARGETS: tuple[tuple[str, list[str]], ...] = (
    ("test_qsa_sm89_attention_audit", ["--no-bench"]),
    ("test_zero_dram_gumbel_sampler_adversarial", ["0"]),
    ("gdn_tier0_parity_and_decay_test", ["--mode=stock", "--sanitizer"]),
    ("qsa_tier0_oracle_and_split_test", ["--mode=stock", "--sanitizer"]),
    ("mtp_stochastic_tvd_and_rollback_test", ["--mode=stock", "--sanitizer"]),
    ("sampler_batch_invariance_and_adversarial_test", ["--mode=stock", "--sanitizer"]),
    ("moe_tie_and_denorm_combine_test", ["--mode=stock"]),
    ("quant_adversarial_and_cublaslt_align_test", ["--mode=stock"]),
    ("cuda_graph_shape_switch_and_eviction_test", ["--mode=stock"]),
)

SANITIZER_ENV_DEFAULTS: dict[str, str] = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "AGX_ENABLE_DMON": "0",
    "STRATA_SANITIZER_MODE": "1",
    "STRATA_GDN_TC": "1",
    "STRATA_QSA_IDX_FP16": "1",
    "STRATA_ATTN_NOSPLIT_MIN_CHUNKS": "64",
    "STRATA_QSA_ATTN_FAST": "1",
    "STRATA_ATTN_MERGE_V2": "1",
    "STRATA_QSA_ROWS": "1",
    "STRATA_QSA_HALVE_SM89": "1",
    "STRATA_MTP_PAIR_T2_COUPLED": "1",
    "STRATA_SAMPLER_BATCH_ROWS": "1",
    "STRATA_SPEC_GUMBEL": "1",
    "STRATA_PF_FUSED": "1",
    "STRATA_PF_FUSED_NT": "256",
    "STRATA_PF_FUSED_PER_FORMAT_OCC": "1",
    "STRATA_GRAPH_KEY_COLLAPSE": "1",
}


def _check_strata_host_stopped() -> None:
    pgrep = shutil.which("pgrep")
    if not pgrep:
        return
    res = subprocess.run([pgrep, "-x", "strata-host"], capture_output=True, text=True)
    if res.returncode == 0:
        raise RuntimeError(
            "strata-host is running; stop the active strata-host serving process before running GPU sanitizer tests"
        )


def _run_cmd(cmd: list[str], env: dict[str, str], timeout_s: int, dry_run: bool) -> None:
    print("+", " ".join(cmd), flush=True)
    if dry_run:
        return
    completed = subprocess.run(cmd, env=env, timeout=timeout_s, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed (rc={completed.returncode}): {' '.join(cmd)}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run bounded Strata-AGX Tier 0 CTest + 4-tool compute-sanitizer matrix.")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR, help="CMake build directory")
    parser.add_argument("--gpu", default="2", help="Solo CUDA_VISIBLE_DEVICES index (default: 2; 0/1 disallowed)")
    parser.add_argument("--allow-unsafe-gpu", action="store_true", help="Allow GPU 0/1 (not recommended)")
    parser.add_argument("--ctest-label", default="tier0", choices=["tier0", "sanitizer", "none"], help="CTest label to run first")
    parser.add_argument("--timeout", type=int, default=90, help="Per-target timeout in seconds (default: 90)")
    parser.add_argument("--ctest-timeout", type=int, default=300, help="CTest suite timeout in seconds (default: 300)")
    parser.add_argument("--target", action="append", default=[], help="Filter to specific sanitizer target binary name(s)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.gpu in {"0", "1"} and not args.allow_unsafe_gpu:
        print(f"ERROR: solo GPU {args.gpu} is disallowed (use --gpu 2 or 3)", file=sys.stderr)
        return 2
    if not args.dry_run:
        _check_strata_host_stopped()

    env = os.environ.copy()
    env.update(SANITIZER_ENV_DEFAULTS)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    if args.ctest_label != "none":
        _run_cmd(
            ["ctest", "--test-dir", str(args.build_dir), "-L", args.ctest_label, "--output-on-failure"],
            env=env,
            timeout_s=args.ctest_timeout,
            dry_run=args.dry_run,
        )

    targets = SANITIZER_TARGETS
    if args.target:
        wanted = set(args.target)
        targets = tuple(entry for entry in SANITIZER_TARGETS if entry[0] in wanted)
        if not targets:
            print(f"ERROR: no matching sanitizer targets for {sorted(wanted)}", file=sys.stderr)
            return 2

    for bin_name, extra_args in targets:
        bin_path = args.build_dir / bin_name
        if not args.dry_run and not bin_path.is_file():
            print(f"ERROR: missing test binary {bin_path}", file=sys.stderr)
            return 2
        for tool_name, tool_flags in TOOLS:
            cmd = [
                COMPUTE_SANITIZER,
                *tool_flags,
                "--error-exitcode=1",
                "--destroy-on-device-error=context",
                str(bin_path),
                *extra_args,
            ]
            print(f"=== [{tool_name}] {bin_name} {' '.join(extra_args)} ===", flush=True)
            _run_cmd(cmd, env=env, timeout_s=args.timeout, dry_run=args.dry_run)

    print("ALL SANITIZER MATRIX CHECKS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
