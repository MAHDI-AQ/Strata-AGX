#!/usr/bin/env python3
"""6-Stage SDLC Gate, Interleaved A1/B/A2 Evaluator & `agx-eval-receipt/v1` Emitter for Strata-AGX.

Validates binary SHA256 identity, strict per-template sm_89 CUDA spill caps across all 8 CUDA
archives + test binaries (0 disallowed spills), needle recall == 100%, cross-slot leaks == 0,
Xids == 0, VRAM floor, thermal cap <= 75C, VmSwap == 0, and scenario deltas (including optional
interleaved A1/B/A2 temporal-drift checks).

All path defaults resolve relative to the repository checkout root (zero hardcoded host paths).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
DEFAULT_REPO = TOOLS_DIR.parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from eval_core.receipt_schema import build_eval_receipt, write_eval_receipt  # noqa: E402
from eval_core.stats_bootstrap import aba_verdict  # noqa: E402


_NOT_ALLOWED_RE = re.compile(r",\s*(\d+)\s+not allowed\b")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def check_sm89_spills(
    repo: Path,
    binary: Path,
    build_dir: Path | None = None,
    cuobjdump: str | None = None,
) -> tuple[bool, int, str]:
    """Run tools/check_cuda_spills.py under `--strict-per-template sm_89` and return (ok, disallowed_count, detail)."""
    tool = repo / "tools" / "check_cuda_spills.py"
    if not tool.exists():
        return False, 1, f"missing {tool}"

    cmd = [sys.executable, str(tool), "--strict-per-template", "sm_89"]
    if cuobjdump:
        cmd.extend(["--cuobjdump", cuobjdump])

    resolved_build = build_dir if build_dir is not None else binary.parent
    if (resolved_build / "libstrata_kernels.a").exists():
        cmd.extend(["--build-dir", str(resolved_build)])
    elif binary.exists():
        cmd.append(str(binary))
    else:
        return False, 1, f"missing build archives in {resolved_build} and binary {binary}"

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
    except Exception as exc:
        return False, 1, str(exc)

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    disallowed = sum(int(m.group(1)) for m in _NOT_ALLOWED_RE.finditer(proc.stdout or ""))
    if proc.returncode != 0 or disallowed > 0:
        tail = " | ".join(ln.strip() for ln in combined.splitlines() if ln.strip())[-240:]
        return False, max(1, disallowed), f"rc={proc.returncode}, disallowed={disallowed}: {tail}"

    checked_lines = sum(1 for ln in (proc.stdout or "").splitlines() if "kernels on " in ln)
    return True, 0, f"sm89_disallowed_spills=0 across {checked_lines} target(s)"


def extract_metrics(data: dict[str, Any]) -> dict[tuple[str, str], tuple[str, float | None]]:
    metrics: dict[tuple[str, str], tuple[str, float | None]] = {}
    for c in data.get("cells", []):
        cid = str(c.get("cell_id") or "")
        fam = c.get("family")
        if fam == "CP":
            metrics[(cid, "agg_prefill_tok_s")] = ("higher", c.get("agg_prefill_tok_s"))
            metrics[(cid, "ttft_p50_ms")] = ("lower", c.get("ttft_p50_ms"))
        elif fam == "SD":
            metrics[(cid, "agg_decode_tok_s")] = ("higher", c.get("agg_decode_tok_s"))
            metrics[(cid, "itl_p95_ms")] = ("lower", c.get("itl_p95_ms"))
        elif fam == "MPD":
            metrics[(cid, "decode_during_prefill_tok_s")] = ("higher", c.get("decode_during_prefill_tok_s"))
        elif fam == "LHC_WARM_DELTA":
            metrics[(cid, "ttft_ms")] = ("lower", c.get("ttft_ms"))
        elif "value" in c and cid:
            direction = "lower" if c.get("lower_is_better") else "higher"
            metrics[(cid, str(c.get("metric") or "value"))] = (direction, c.get("value"))
    return metrics


def evaluate_gate(
    cand: dict[str, Any],
    base_a1: dict[str, Any],
    *,
    repo_path: Path,
    bin_path: Path,
    build_dir: Path | None = None,
    base_a2: dict[str, Any] | None = None,
    max_regression_pct: float = 3.0,
    min_vram_free_mib: int = 600,
    max_temp_c: float = 75.0,
    cuobjdump: str | None = None,
) -> dict[str, Any]:
    checks: list[tuple[str, bool, str]] = []
    passed_all = True
    hard_failed = False
    confounded = False

    # 1. Binary identity
    cand_sha = (cand.get("strata_process") or {}).get("exe_sha256")
    disk_sha = sha256_file(bin_path) if bin_path.exists() else None
    bin_ok = bool(cand_sha and disk_sha and cand_sha == disk_sha)
    checks.append(("Binary SHA256 match", bin_ok, f"cand={str(cand_sha)[:12]} disk={str(disk_sha)[:12]}"))
    if not bin_ok:
        passed_all = False
        hard_failed = True

    # 2. Strict per-template sm_89 CUDA spill guard
    spills_ok, disallowed_spills, spills_msg = check_sm89_spills(
        repo_path, bin_path, build_dir=build_dir, cuobjdump=cuobjdump
    )
    checks.append(("SM89 CUDA spills (0 disallowed)", spills_ok, spills_msg))
    if not spills_ok:
        passed_all = False
        hard_failed = True

    # 3. Needles & Cross-slot leaks
    np_cnt = int(cand.get("needles_passed", 0))
    nt_cnt = int(cand.get("needles_total", 0))
    leaks = int(cand.get("leaks", 0))
    needles_ok = nt_cnt > 0 and np_cnt == nt_cnt
    leaks_ok = leaks == 0
    checks.append(("Needles 100%", needles_ok, f"{np_cnt}/{nt_cnt}"))
    checks.append(("Cross-slot leaks == 0", leaks_ok, f"{leaks}"))
    if not (needles_ok and leaks_ok):
        passed_all = False
        hard_failed = True

    # 4. Hardware & Host safety telemetry
    tel = cand.get("telemetry") or {}
    xids = int(tel.get("new_xids", 0))
    vram_free = int(tel.get("min_vram_free_mib", 0))
    pswpin_d = int(tel.get("max_pswpin_delta", 0))
    max_d = int(tel.get("max_d_state_count", 0))
    min_mem_avail = int(tel.get("min_mem_available_mib", 0))
    vm_swap_kb = int(tel.get("vm_swap_kb", 0))
    obs_temp_c = float(tel.get("max_temp_c", 0.0))
    exp_mb = float(cand.get("max_expert_reads_mb", 0.0))
    aborted = bool(tel.get("aborted", False))

    xid_ok = xids == 0
    exp_ok = exp_mb <= 0.01
    vram_floor = int(min_vram_free_mib)
    vram_ok = vram_free >= vram_floor
    vram_detail = f"{vram_free} MiB" + (
        f" (advisory: <{vram_floor + 50} MiB headroom)" if vram_floor <= vram_free < vram_floor + 50 else ""
    )
    swap_ok = vm_swap_kb == 0 and max_d <= 8 and min_mem_avail >= 4000 and pswpin_d <= 150000
    swap_detail = (
        f"VmSwap={vm_swap_kb} kB, D={max_d}<=8, MemAvail={min_mem_avail}>=4000 MiB, pswpin_delta={pswpin_d}<=150000"
    )
    temp_ok = obs_temp_c <= max_temp_c
    abort_ok = not aborted

    checks.append(("New Xids == 0", xid_ok, f"{xids}"))
    checks.append(("Expert reads == 0.0 MB", exp_ok, f"{exp_mb:.2f} MB"))
    checks.append((f"Min VRAM free >= {vram_floor} MiB", vram_ok, vram_detail))
    checks.append((f"Max GPU temp <= {max_temp_c:.1f}C", temp_ok, f"{obs_temp_c:.1f}C"))
    checks.append(("Swap non-thrash & VmSwap == 0", swap_ok, swap_detail))
    checks.append(("No safety abort", abort_ok, str(tel.get("abort_reason") or "clean")))

    if not all((xid_ok, exp_ok, vram_ok, temp_ok, swap_ok, abort_ok)):
        passed_all = False
        hard_failed = True

    # 5. Scenario A/B (or interleaved A1/B/A2) deltas
    cm = extract_metrics(cand)
    bm1 = extract_metrics(base_a1)
    bm2 = extract_metrics(base_a2) if base_a2 is not None else {}

    delta_rows: list[tuple[str, str, float, float, float, str]] = []
    aba_details: dict[str, Any] = {}
    for k, (direction, cval) in sorted(cm.items()):
        if k not in bm1 or cval is None or bm1[k][1] is None:
            continue
        bval1 = float(bm1[k][1])
        cval_f = float(cval)
        if bval1 == 0.0:
            continue

        if k in bm2 and bm2[k][1] is not None:
            bval2 = float(bm2[k][1])
            aba = aba_verdict(
                bval1,
                cval_f,
                bval2,
                higher_is_better=(direction == "higher"),
                noise_floor_pct=max_regression_pct,
            )
            aba_details[f"{k[0]}::{k[1]}"] = aba
            ref_base = aba["a_mean"]
            pct_delta = aba["delta_pct"]
            if aba["verdict"] == "CONFOUNDED_DRIFT":
                confounded = True
                passed_all = False
                status = "CONFOUNDED"
            elif aba["verdict"] == "REGRESSION" and (direction == "higher" or ref_base >= 20.0):
                passed_all = False
                hard_failed = True
                status = "REGRESS"
            else:
                status = "OK"
            delta_rows.append((k[0], k[1], ref_base, cval_f, pct_delta, status))
        else:
            pct_delta = ((cval_f - bval1) / abs(bval1)) * 100.0
            regressed = False
            if direction == "higher" and pct_delta < -max_regression_pct:
                regressed = True
            elif direction == "lower" and bval1 >= 20.0 and pct_delta > max_regression_pct:
                regressed = True
            if regressed:
                passed_all = False
                hard_failed = True
            status = "REGRESS" if regressed else "OK"
            delta_rows.append((k[0], k[1], bval1, cval_f, pct_delta, status))

    verdict = "PASS" if passed_all else ("FAIL" if hard_failed else ("CONFOUNDED" if confounded else "FAIL"))
    return {
        "verdict": verdict,
        "passed_all": passed_all,
        "checks": checks,
        "delta_rows": delta_rows,
        "aba_details": aba_details,
        "binary_sha256": disk_sha or (str(cand_sha) if cand_sha else "0" * 64),
        "sm89_disallowed_spills": disallowed_spills,
        "telemetry": {
            "new_xids": xids,
            "min_vram_free_mib": vram_free,
            "max_temp_c": obs_temp_c,
            "vm_swap_kb": vm_swap_kb,
        },
    }


def render_markdown_report(result: dict[str, Any]) -> str:
    lines = [
        "# AGX SDLC Gate Verdict\n",
        "| Gate Check | Status | Detail |",
        "|---|---|---|",
    ]
    for name, ok, detail in result["checks"]:
        lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} | `{detail}` |")

    lines.append("\n## Scenario Deltas (Candidate vs Baseline)\n")
    lines.append("| Cell | Metric | Baseline | Candidate | Delta % | Status |")
    lines.append("|---|---|---:|---:|---:|---|")
    for cid, mname, bval, cval, dpct, st in result["delta_rows"]:
        lines.append(f"| `{cid}` | `{mname}` | {bval} | {cval} | {dpct:+.2f}% | {st} |")

    lines.append(f"\n**FINAL VERDICT:** {result['verdict']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AGX 6-Stage SDLC Gate & Receipt Emitter")
    ap.add_argument("--candidate", required=True, help="Candidate benchmark JSON")
    ap.add_argument("--baseline", required=True, help="Baseline (or A1) benchmark JSON")
    ap.add_argument("--baseline-a2", help="Optional post-candidate A2 baseline JSON for interleaved A1/B/A2 drift gate")
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO, help="Strata-AGX repository root (default: relative)")
    ap.add_argument("--build-dir", type=Path, help="CMake build directory containing CUDA archives (default: <repo>/build)")
    ap.add_argument("--binary", type=Path, help="Engine binary path (default: <build-dir>/strata)")
    ap.add_argument("--cuobjdump", help="Optional explicit path to cuobjdump")
    ap.add_argument("--max-regression-pct", type=float, default=3.0)
    ap.add_argument("--min-vram-free-mib", type=int, default=600)
    ap.add_argument("--max-temp-c", type=float, default=75.0)
    ap.add_argument("--emit-receipt", type=Path, help="Optional output path for agx-eval-receipt/v1 JSON")
    args = ap.parse_args(argv)

    repo_path = args.repo.resolve()
    build_dir = args.build_dir.resolve() if args.build_dir else (repo_path / "build")
    bin_path = args.binary.resolve() if args.binary else (build_dir / "strata")

    cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    base_a1 = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    base_a2 = json.loads(Path(args.baseline_a2).read_text(encoding="utf-8")) if args.baseline_a2 else None

    result = evaluate_gate(
        cand,
        base_a1,
        repo_path=repo_path,
        bin_path=bin_path,
        build_dir=build_dir,
        base_a2=base_a2,
        max_regression_pct=args.max_regression_pct,
        min_vram_free_mib=args.min_vram_free_mib,
        max_temp_c=args.max_temp_c,
        cuobjdump=args.cuobjdump,
    )
    print(render_markdown_report(result))

    if args.emit_receipt:
        proc_meta = cand.get("strata_process") or {}
        git_sha = str(cand.get("git_sha") or proc_meta.get("git_sha") or "0000000")
        cfg_sha = str(cand.get("config_sha256") or proc_meta.get("config_sha256") or ("0" * 64))
        bin_sha = str(result["binary_sha256"])
        if len(bin_sha) != 64:
            bin_sha = "0" * 64
        regime = cand.get("regime") or {
            "concurrency": int(cand.get("slots", 8)),
            "prompt_len": int(cand.get("prompt_len", 0)),
            "ignore_eos": bool(cand.get("ignore_eos", True)),
            "temp": float(cand.get("temp", 0.0)),
            "seed": int(cand.get("seed", 42)),
            "flags_active": list(proc_meta.get("flags_active") or []),
        }
        metrics_out = {f"{cid}.{m}": cval for cid, m, _, cval, _, _ in result["delta_rows"]}
        receipt = build_eval_receipt(
            git_sha=git_sha,
            binary_sha256=bin_sha,
            config_sha256=cfg_sha,
            hardware_coord=cand.get("hardware_coord") or "sm_89_local",
            regime=regime,
            metrics=metrics_out,
            statistical_tests={"aba": result["aba_details"]},
            hardware_safety={
                "new_xids": result["telemetry"]["new_xids"],
                "min_vram_free_mib": result["telemetry"]["min_vram_free_mib"],
                "max_temp_c": result["telemetry"]["max_temp_c"],
                "vm_swap_kb": result["telemetry"]["vm_swap_kb"],
                "sm89_disallowed_spills": result["sm89_disallowed_spills"],
            },
            verdict=result["verdict"],
        )
        write_eval_receipt(args.emit_receipt, receipt)

    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
