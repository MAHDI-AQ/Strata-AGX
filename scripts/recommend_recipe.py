#!/usr/bin/env python3
"""Pure-stdlib hardware auto-detector and community recipe recommender for Strata-AGX.

Inspects local NVIDIA GPUs via ``nvidia-smi`` and host RAM via ``/proc/meminfo``
(Linux/WSL2) or ``GlobalMemoryStatusEx`` (Windows), or accepts explicit
``--gpu-model`` / ``--gpu-count`` / ``--ram-gb`` flags for offline or CI use.
Validates VRAM and system RAM headroom and emits a ready-to-run serve command
plus environment variables.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RECIPES_DIR = REPO_ROOT / "recipes" / "community"

_SUPPORTED_MODELS = {
    "rtx 3090": ("RTX 3090", "sm_86", 24, 2, 300),
    "rtx 4090": ("RTX 4090", "sm_89", 24, 4, None),
}

_LOW_RAM_DIRECT_PLE_OVERRIDES = {
    "STRATA_PLE_HUGEPAGE_RAM": "0",
    "STRATA_KV_HOST_LAZY": "1",
    "STRATA_CONV_NO_MLOCK": "1",
    "STRATA_CONV_MADV_DONTNEED": "1",
    "STRATA_DROP_GGUF_PAGECACHE": "1",
}


@dataclass(frozen=True)
class DetectedGpu:
    index: int
    name: str
    memory_mib: int
    compute_cap: str


def normalize_gpu_model(raw: str) -> tuple[str, str, int, int, int | None]:
    """Normalize a GPU model string to (canonical_name, arch, min_vram_gib, max_supported_count, power_cap_w)."""
    cleaned = re.sub(r"\s+", " ", raw.strip().lower())
    cleaned = re.sub(r"^nvidia\s+(geforce\s+)?", "", cleaned)
    if re.search(r"\b3090\b", cleaned):
        return _SUPPORTED_MODELS["rtx 3090"]
    if re.search(r"\b4090\b", cleaned):
        return _SUPPORTED_MODELS["rtx 4090"]
    raise ValueError(
        f"Unsupported GPU model {raw!r}. Supported community recipes cover RTX 3090 (sm_86) and RTX 4090 (sm_89)."
    )


def parse_nvidia_smi_csv(text: str) -> list[DetectedGpu]:
    """Parse ``nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader,nounits`` output."""
    gpus: list[DetectedGpu] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            raise ValueError(f"Malformed nvidia-smi CSV line: {raw_line!r}")
        idx = int(parts[0])
        name = parts[1]
        mem_mib = int(float(parts[2]))
        cc = parts[3] if len(parts) >= 4 else ""
        gpus.append(DetectedGpu(index=idx, name=name, memory_mib=mem_mib, compute_cap=cc))
    if not gpus:
        raise ValueError("nvidia-smi returned no GPUs.")
    return gpus


def detect_gpus_via_nvidia_smi() -> list[DetectedGpu]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        raise RuntimeError(
            "nvidia-smi was not found on PATH. Re-run with --gpu-model, --gpu-count, and --ram-gb for offline selection."
        )
    proc = subprocess.run(
        [exe, "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"nvidia-smi failed (exit {proc.returncode}): {err}")
    return parse_nvidia_smi_csv(proc.stdout)


def detect_system_ram_gb() -> float:
    """Detect total physical RAM in GiB using stdlib only (Linux /proc/meminfo or Windows GlobalMemoryStatusEx)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                kib = int(line.split()[1])
                return round(kib / (1024.0 * 1024.0), 1)
    if os.name == "nt":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.ullTotalPhys / (1024.0 ** 3), 1)
    raise RuntimeError("Could not detect host RAM automatically. Pass --ram-gb explicitly.")


def choose_recipe_id(
    gpu_model: str,
    gpu_count: int,
    ram_gb: float,
    goal: str,
) -> tuple[str, list[str]]:
    """Deterministically select a community recipe ID and collect selection notes/warnings."""
    if gpu_count < 1:
        raise ValueError("--gpu-count must be >= 1.")
    if ram_gb <= 0:
        raise ValueError("--ram-gb must be > 0.")

    canonical, _arch, _vram_gib, max_supported, power_cap = normalize_gpu_model(gpu_model)
    notes: list[str] = []

    effective_count = gpu_count
    if effective_count > max_supported:
        notes.append(
            f"Detected/requested {gpu_count}x {canonical}; capping to largest validated community tier ({max_supported}x {canonical})."
        )
        effective_count = max_supported

    slug = "3090" if canonical == "RTX 3090" else "4090"
    tier = f"{effective_count}x{slug}-{effective_count * 24}gb"

    if goal == "quality":
        profile = "quality"
        if ram_gb < 64 and effective_count >= 2:
            notes.append(
                f"Requested --goal quality with {ram_gb:.1f} GiB RAM: BF16 PLE locks ~38.8 GiB RAM and is tight below 64 GiB. "
                f"Consider {tier}-concurrency.json (Q8_0 PLE) or upgrade host RAM to 96 GiB+."
            )
    elif goal == "concurrency":
        profile = "concurrency"
    elif goal == "balanced":
        # Deterministic rule: balanced defaults to the IQ3_XXS + Q8_0 PLE recipe for
        # lower RAM footprint and higher throughput; notes the quality sibling on 96 GiB+ rigs.
        profile = "concurrency"
        if ram_gb >= 96:
            notes.append(
                f"Balanced mode selects {tier}-concurrency.json (IQ3_XXS + Q8_0 PLE). "
                f"With {ram_gb:.1f} GiB RAM available, {tier}-quality.json (Q3_K_XXS + BF16 PLE) is also viable."
            )
    else:
        raise ValueError(f"Unsupported --goal {goal!r}; choose quality, concurrency, or balanced.")

    if power_cap is not None and effective_count >= 2:
        notes.append(
            f"Power safety reminder: lock Ampere GPUs at <= {power_cap} W/GPU (nvidia-smi -pl {power_cap}) on 1000 W consumer PSUs."
        )

    return f"{tier}-{profile}", notes


def evaluate_headroom(
    recipe: dict[str, Any],
    gpu_count: int,
    ram_gb: float,
    vram_per_gpu_mib: int,
    display_gpu0: bool = False,
) -> dict[str, Any]:
    """Validate VRAM and system RAM headroom against the recipe's budget_math."""
    meta = recipe["recipe"]
    budget = meta["budget_math"]
    warnings: list[str] = []
    env_overrides: dict[str, str] = {}
    cli_overrides: list[str] = []

    expected_per_gpu_mib = int(meta["vram_per_gpu_gib"]) * 1024
    vram_ok = vram_per_gpu_mib >= expected_per_gpu_mib - 512
    vram_status = "PASS" if vram_ok else "FAIL_INSUFFICIENT_VRAM"
    if not vram_ok:
        warnings.append(
            f"Detected VRAM ({vram_per_gpu_mib} MiB/GPU) is below the recipe requirement ({expected_per_gpu_mib} MiB/GPU)."
        )

    if display_gpu0:
        args = recipe.get("args", [])
        existing_reserve: int | None = None
        if "--vram-reserve-mib" in args:
            res_idx = args.index("--vram-reserve-mib") + 1
            if res_idx < len(args):
                try:
                    existing_reserve = int(args[res_idx])
                except ValueError:
                    existing_reserve = None
        else:
            for item in args:
                if isinstance(item, str) and item.startswith("--vram-reserve-mib="):
                    try:
                        existing_reserve = int(item.split("=", 1)[1])
                    except ValueError:
                        existing_reserve = None
                    break
        if existing_reserve is None or existing_reserve < 2000:
            cli_overrides += ["--vram-reserve-mib", "2500"]
            warnings.append(
                "GPU 0 drives a display (--display-gpu0): override --vram-reserve-mib to 2500 MiB to prevent desktop OOM."
            )

    min_ram = float(meta["min_ram_gb"])
    rec_ram = float(meta["recommended_ram_gb"])
    est_ram = float(budget["ram_total_estimated_gib"])
    ple = str(meta["ple"]).upper()

    if ram_gb < 24:
        ram_status = "FAIL_INSUFFICIENT_RAM"
        warnings.append(f"Host RAM ({ram_gb:.1f} GiB) is below the 24 GiB floor required for reliable serving.")
    elif ram_gb < 48:
        ram_status = "WARN_DIRECT_PLE"
        env_overrides.update(_LOW_RAM_DIRECT_PLE_OVERRIDES)
        cli_overrides += [
            "--ple-io", "direct",
            "--conversation-cache-mib", "2048",
            "--conversation-cache-min-free-mib", "4096",
        ]
        if ple == "BF16":
            warnings.append(
                f"Host RAM ({ram_gb:.1f} GiB) cannot keep BF16 PLE in RAM (~38.8 GiB locked). "
                "Switch --ple-gguf to the Q8_0 n-gram table with --ple-io direct (NVMe O_DIRECT)."
            )
        else:
            warnings.append(
                f"Host RAM ({ram_gb:.1f} GiB) is in the 32 GiB tier: applied --ple-io direct (NVMe O_DIRECT) "
                "and STRATA_PLE_HUGEPAGE_RAM=0 to avoid swapping."
            )
    elif ram_gb < min_ram:
        ram_status = "WARN_TIGHT_RAM"
        warnings.append(
            f"Host RAM ({ram_gb:.1f} GiB) is below recipe min_ram_gb ({min_ram:.0f} GiB); expect tight headroom."
        )
    elif ram_gb < rec_ram:
        ram_status = "WARN_TIGHT_RAM"
        warnings.append(
            f"Host RAM ({ram_gb:.1f} GiB) meets minimum ({min_ram:.0f} GiB) but is below recommended ({rec_ram:.0f} GiB; estimated peak {est_ram:.1f} GiB)."
        )
    else:
        ram_status = "PASS"

    return {
        "vram_status": vram_status,
        "vram_per_gpu_mib": vram_per_gpu_mib,
        "vram_total_mib": gpu_count * vram_per_gpu_mib,
        "vram_expected_min_free_mib": int(budget["vram_expected_min_free_mib"]),
        "ram_status": ram_status,
        "ram_detected_gb": round(ram_gb, 1),
        "ram_min_gb": int(min_ram),
        "ram_recommended_gb": int(rec_ram),
        "ram_estimated_gib": est_ram,
        "env_overrides": env_overrides,
        "cli_overrides": cli_overrides,
        "warnings": warnings,
    }


def format_env_exports(env_map: dict[str, str]) -> list[str]:
    keys = [
        "CUDA_DEVICE_ORDER",
        "CUDA_VISIBLE_DEVICES",
        "STRATA_Q4_OPT",
        "STRATA_LORA_STATIC_MERGE_Q8",
        "STRATA_LORA_FAST_BF16",
        "STRATA_CACHE_COMPAT_NS",
        "STRATA_VISION_GPU_DEV",
        "STRATA_QWEN4_W8_SAFE",
        "STRATA_RTX30_Q4",
        "STRATA_RTX30_Q4_PF_DENSE_MODE",
        "STRATA_AMPERE_SM86_STAGE",
        "STRATA_PLE_HUGEPAGE_RAM",
        "STRATA_KV_HOST_LAZY",
        "STRATA_CONV_NO_MLOCK",
        "STRATA_CONV_MADV_DONTNEED",
        "STRATA_DROP_GGUF_PAGECACHE",
    ]
    out: list[str] = []
    seen: set[str] = set()
    for k in keys:
        if k in env_map:
            out.append(f"{k}={env_map[k]}")
            seen.add(k)
    for k in sorted(env_map):
        if k not in seen and k.startswith(("CUDA_", "STRATA_")) and k in _LOW_RAM_DIRECT_PLE_OVERRIDES:
            out.append(f"{k}={env_map[k]}")
    return out


def _ps_quote(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _format_posix_env_prefix(env_map: dict[str, str]) -> str:
    return " ".join(f"{k}={shlex.quote(str(v))}" for k, v in sorted(env_map.items()))


def _format_powershell_env_prefix(env_map: dict[str, str]) -> str:
    return "; ".join(f"$env:{k}={_ps_quote(str(v))}" for k, v in sorted(env_map.items()))


def apply_cli_overrides(args: list[str], overrides: list[str]) -> list[str]:
    """Replace matching --flag <value> or --flag=<value> entries in-place, appending missing flags."""
    result = list(args)
    i = 0
    while i < len(overrides):
        flag = overrides[i]
        eq_prefix = f"{flag}="
        if i + 1 < len(overrides) and not overrides[i + 1].startswith("--"):
            val = overrides[i + 1]
            if flag in result:
                pos = result.index(flag)
                if pos + 1 < len(result) and not result[pos + 1].startswith("--"):
                    result[pos + 1] = val
                else:
                    result.insert(pos + 1, val)
            else:
                eq_idx = next((idx for idx, item in enumerate(result) if isinstance(item, str) and item.startswith(eq_prefix)), None)
                if eq_idx is not None:
                    result[eq_idx] = flag
                    result.insert(eq_idx + 1, val)
                else:
                    result.extend([flag, val])
            i += 2
        else:
            if flag not in result and not any(isinstance(item, str) and item.startswith(eq_prefix) for item in result):
                result.append(flag)
            i += 1
    return result


def build_recommendation(
    gpu_model: str | None,
    gpu_count: int | None,
    ram_gb: float | None,
    goal: str,
    display_gpu0: bool,
    recipes_dir: Path,
) -> dict[str, Any]:
    detection_source = "cli"
    detected_gpus: list[DetectedGpu] = []
    hetero_notes: list[str] = []
    matched_gpus: list[DetectedGpu] = []

    if gpu_model is None or gpu_count is None:
        detected_gpus = detect_gpus_via_nvidia_smi()
        detection_source = "nvidia-smi"
        model_groups: dict[str, list[DetectedGpu]] = {}
        for g in detected_gpus:
            try:
                canon_g = normalize_gpu_model(g.name)[0]
            except ValueError:
                canon_g = g.name
            model_groups.setdefault(canon_g, []).append(g)
        if gpu_model is None:
            if len(model_groups) > 1:
                summary = ", ".join(f"{len(gs)}x {m}" for m, gs in model_groups.items())
                # Prefer the first supported GPU group with the largest count.
                supported_groups = [
                    (m, gs) for m, gs in model_groups.items()
                    if m in ("RTX 3090", "RTX 4090")
                ]
                if supported_groups:
                    supported_groups.sort(key=lambda item: (-len(item[1]), item[1][0].index))
                    gpu_model, matched_gpus = supported_groups[0]
                    hetero_notes.append(
                        f"Heterogeneous GPUs detected ({summary}); targeting {len(matched_gpus)}x {gpu_model} "
                        f"via CUDA_VISIBLE_DEVICES={','.join(str(g.index) for g in matched_gpus)}."
                    )
                else:
                    gpu_model = detected_gpus[0].name
                    matched_gpus = detected_gpus
            else:
                gpu_model = detected_gpus[0].name
                matched_gpus = detected_gpus
        else:
            target_canon = normalize_gpu_model(gpu_model)[0]
            matched_gpus = model_groups.get(target_canon, detected_gpus)
            if len(model_groups) > 1:
                summary = ", ".join(f"{len(gs)}x {m}" for m, gs in model_groups.items())
                hetero_notes.append(
                    f"Heterogeneous GPUs detected ({summary}); filtering to {target_canon}."
                )
        gpu_count = gpu_count if gpu_count is not None else len(matched_gpus)
        selected_slice = matched_gpus[:gpu_count] if matched_gpus else detected_gpus[:gpu_count]
        vram_per_gpu_mib = min(g.memory_mib for g in selected_slice)
    else:
        canonical, _arch, min_vram_gib, _max_c, _pcap = normalize_gpu_model(gpu_model)
        gpu_model = canonical
        vram_per_gpu_mib = min_vram_gib * 1024

    if ram_gb is None:
        ram_gb = detect_system_ram_gb()
        if detection_source == "cli":
            detection_source = "mixed"

    canonical_model, arch, _vram_gib, _max_c, power_cap = normalize_gpu_model(gpu_model)
    recipe_id, select_notes = choose_recipe_id(canonical_model, gpu_count, ram_gb, goal)
    select_notes = hetero_notes + select_notes
    recipe_path = recipes_dir / f"{recipe_id}.json"
    if not recipe_path.is_file():
        raise FileNotFoundError(f"Recommended recipe file not found: {recipe_path}")

    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    effective_gpu_count = int(recipe["recipe"]["gpu_count"])
    headroom = evaluate_headroom(
        recipe=recipe,
        gpu_count=effective_gpu_count,
        ram_gb=ram_gb,
        vram_per_gpu_mib=vram_per_gpu_mib,
        display_gpu0=display_gpu0,
    )

    if effective_gpu_count < gpu_count or (hetero_notes and matched_gpus):
        if matched_gpus:
            vis_ids = ",".join(str(g.index) for g in matched_gpus[:effective_gpu_count])
        else:
            vis_ids = ",".join(str(i) for i in range(effective_gpu_count))
        headroom["env_overrides"]["CUDA_VISIBLE_DEVICES"] = vis_ids

    merged_env = dict(recipe.get("env", {}))
    merged_env.update(headroom["env_overrides"])

    rel_recipe = recipe_path.as_posix()
    try:
        rel_recipe = recipe_path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        pass

    cli_overrides = headroom["cli_overrides"]
    cmd_env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", **headroom["env_overrides"]}
    posix_env_prefix = _format_posix_env_prefix(cmd_env)
    ps_env_prefix = _format_powershell_env_prefix(cmd_env)

    override_str = shlex.join(cli_overrides) if cli_overrides else ""
    serve_args_posix = f"python3 terminal/serve/server.py --config {shlex.quote(rel_recipe)}"
    serve_args_ps = f"python terminal/serve/server.py --config {_ps_quote(rel_recipe)}"
    if override_str:
        serve_args_posix += f" --override-args {shlex.quote(override_str)}"
        serve_args_ps += f" --override-args {_ps_quote(override_str)}"
    serve_cmd = f"{posix_env_prefix} {serve_args_posix}"
    serve_cmd_ps = f"{ps_env_prefix}; {serve_args_ps}"

    native_args = list(recipe.get("args", []))
    final_args = apply_cli_overrides(native_args, cli_overrides)
    exe_str = str(recipe["exe"])
    strata_serve_cmd = (
        f"{posix_env_prefix} {shlex.quote(exe_str)} serve "
        + " ".join(shlex.quote(str(a)) for a in final_args)
    )
    strata_serve_cmd_ps = (
        f"{ps_env_prefix}; & {_ps_quote(exe_str)} serve "
        + " ".join(_ps_quote(str(a)) for a in final_args)
    )

    return {
        "detection_source": detection_source,
        "gpu_model": canonical_model,
        "gpu_arch": arch,
        "gpu_count": effective_gpu_count,
        "detected_gpu_count": gpu_count,
        "ram_gb": round(ram_gb, 1),
        "goal": goal,
        "recipe_id": recipe_id,
        "recipe_path": rel_recipe,
        "measurement_status": recipe["recipe"]["measurement_status"],
        "measurement_basis": recipe["recipe"].get("measurement_basis"),
        "quant": recipe["recipe"]["quant"],
        "ple": recipe["recipe"]["ple"],
        "batch": recipe["recipe"]["batch"],
        "max_context": recipe["recipe"]["max_context"],
        "power_cap_w_per_gpu": power_cap,
        "recommended_build": recipe["recipe"]["recommended_build"],
        "headroom": headroom,
        "notes": select_notes,
        "key_env_vars": format_env_exports(merged_env),
        "server_command": serve_cmd,
        "server_command_powershell": serve_cmd_ps,
        "strata_serve_command": strata_serve_cmd,
        "strata_serve_command_powershell": strata_serve_cmd_ps,
    }


def render_human(rec: dict[str, Any]) -> str:
    hr = rec["headroom"]
    lines = [
        f"Strata-AGX Community Recipe Recommendation ({rec['detection_source']})",
        "=" * 64,
        f"Hardware : {rec['gpu_count']}x {rec['gpu_model']} ({rec['gpu_arch']}) | {rec['ram_gb']:.1f} GiB RAM | goal={rec['goal']}",
        f"Recipe   : {rec['recipe_path']} ({rec['quant']}, {rec['ple']} PLE, {rec['batch']}x{rec['max_context'] // 1024}K)",
        f"Status   : {rec['measurement_status'].upper()}"
        + (f" (basis: {rec['measurement_basis']})" if rec.get("measurement_basis") else " (pending multi-GPU sweep)"),
        "",
        "Headroom Check",
        "-" * 64,
        f"  VRAM   : {hr['vram_status']} ({hr['vram_per_gpu_mib']} MiB/GPU, expected min free >= {hr['vram_expected_min_free_mib']} MiB)",
        f"  RAM    : {hr['ram_status']} ({hr['ram_detected_gb']:.1f} GiB detected | min {hr['ram_min_gb']} GiB | rec {hr['ram_recommended_gb']} GiB | est {hr['ram_estimated_gib']:.1f} GiB)",
    ]
    if rec["notes"] or hr["warnings"]:
        lines += ["", "Notes & Warnings", "-" * 64]
        for msg in rec["notes"] + hr["warnings"]:
            lines.append(f"  - {msg}")

    lines += [
        "",
        "Build Command",
        "-" * 64,
        f"  {rec['recommended_build']}",
        "",
        "Key Environment Variables (Linux/WSL2 bash)",
        "-" * 64,
    ]
    for item in rec["key_env_vars"]:
        k, _, v = item.partition("=")
        lines.append(f"  export {k}={shlex.quote(v)}")

    lines += [
        "",
        "Ready-to-Run Server Command (Linux/WSL2 bash)",
        "-" * 64,
        f"  {rec['server_command']}",
        "",
        "Direct Engine Command (Linux/WSL2 bash)",
        "-" * 64,
        f"  {rec['strata_serve_command']}",
    ]
    if os.name == "nt":
        lines += [
            "",
            "PowerShell (Windows)",
            "-" * 64,
            f"  {rec['server_command_powershell']}",
            f"  {rec['strata_serve_command_powershell']}",
        ]
    else:
        lines += [
            "",
            "PowerShell Note (Windows)",
            "-" * 64,
            f"  {rec['server_command_powershell']}",
        ]
    if hr["cli_overrides"]:
        lines += [
            "",
            "RAM/Display CLI Overrides Applied",
            "-" * 64,
            f"  {' '.join(hr['cli_overrides'])}",
        ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Detect NVIDIA GPUs + host RAM and recommend a verified Strata-AGX community recipe."
    )
    p.add_argument("--gpu-model", help="Override GPU model name (e.g. 'RTX 3090', 'RTX 4090').")
    p.add_argument("--gpu-count", type=int, help="Override GPU count (1..4+).")
    p.add_argument("--ram-gb", type=float, help="Override total system RAM in GiB.")
    p.add_argument(
        "--goal",
        choices=("quality", "concurrency", "balanced"),
        default="balanced",
        help="Optimization goal: quality (Q3_K_XXS + BF16 PLE), concurrency (IQ3_XXS + Q8_0 PLE), or balanced.",
    )
    p.add_argument(
        "--display-gpu0",
        action="store_true",
        help="Flag that GPU 0 drives a desktop display (ensures >= 2500 MiB reserve).",
    )
    p.add_argument(
        "--recipes-dir",
        type=Path,
        default=DEFAULT_RECIPES_DIR,
        help="Directory containing community recipe JSON files.",
    )
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rec = build_recommendation(
            gpu_model=args.gpu_model,
            gpu_count=args.gpu_count,
            ram_gb=args.ram_gb,
            goal=args.goal,
            display_gpu0=args.display_gpu0,
            recipes_dir=args.recipes_dir,
        )
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(rec, indent=2))
    else:
        print(render_human(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
