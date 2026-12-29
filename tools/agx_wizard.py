#!/usr/bin/env python3
"""Zero-dependency hardware auto-detector, config wizard, and recipe generator for Strata-AGX.

Reads configs/agx-profiles.json ($schema: agx-profiles-v2) as the single source of truth
across 6 consumer NVIDIA GPU topologies (1x/2x RTX 3090 sm_86, 1x-4x RTX 4090 sm_89),
3 host RAM tiers (low-ram-32g, mid-ram-64g, full-ram-96g), and 2 Qwen4 packs (iq3_xxs, q3_k_xxs).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROFILES_PATH = REPO_ROOT / "configs" / "agx-profiles.json"
DEFAULT_COMMUNITY_DIR = REPO_ROOT / "recipes" / "community"

TOPOLOGY_ORDER = ("1x3090", "2x3090", "1x4090", "2x4090", "3x4090", "4x4090")
RAM_TIER_ORDER = ("low-ram-32g", "mid-ram-64g", "full-ram-96g")


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    arch: str
    vram_mib: int
    compute_cap: str
    display_active: bool = False


@dataclass(frozen=True)
class HostProbe:
    gpus: list[GpuInfo]
    ram_gib: float
    is_wsl2: bool
    cuda_version: str | None
    gcc_version: str | None
    gcc_cxx: str
    os_name: str
    detection_source: str


def load_profiles(path: Path = DEFAULT_PROFILES_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("$schema") != "agx-profiles-v2":
        raise ValueError(f"Expected $schema 'agx-profiles-v2' in {path}, got {data.get('$schema')!r}")
    return data


def _arch_from_name_or_cc(name: str, cc: str) -> str:
    cc_clean = cc.strip()
    if cc_clean.startswith("8.9"):
        return "sm_89"
    if cc_clean.startswith("8.6"):
        return "sm_86"
    lower = name.lower()
    if "4090" in lower:
        return "sm_89"
    if "3090" in lower:
        return "sm_86"
    raise ValueError(
        f"Unsupported GPU {name!r} (compute_cap={cc!r}). Supported topologies: RTX 3090 (sm_86) and RTX 4090 (sm_89)."
    )


def parse_nvidia_smi_gpus(text: str) -> list[GpuInfo]:
    """Parse CSV rows: index,name,memory.total,compute_cap[,display_active]."""
    gpus: list[GpuInfo] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            raise ValueError(f"Malformed nvidia-smi row: {raw!r}")
        idx = int(parts[0])
        name = parts[1]
        vram_mib = int(float(parts[2]))
        cc = parts[3] if len(parts) >= 4 else ""
        disp_raw = parts[4].lower() if len(parts) >= 5 else ""
        display_active = disp_raw in ("enabled", "yes", "true", "1", "active")
        arch = _arch_from_name_or_cc(name, cc)
        gpus.append(GpuInfo(index=idx, name=name, arch=arch, vram_mib=vram_mib, compute_cap=cc, display_active=display_active))
    if not gpus:
        raise ValueError("nvidia-smi returned zero GPUs.")
    return gpus


def detect_display_gpu_indices_from_apps(text: str) -> set[int]:
    """Identify GPU indices running display servers/compositors from nvidia-smi pmon/apps CSV."""
    disp_tokens = ("xorg", "wayland", "gnome-shell", "kwin", "sway", "hyprland", "weston", "dwm.exe")
    found: set[int] = set()
    for raw in text.splitlines():
        line = raw.strip().lower()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        if any(tok in parts[1] for tok in disp_tokens):
            found.add(idx)
    return found


def detect_gpus() -> list[GpuInfo]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        raise RuntimeError(
            "nvidia-smi not found on PATH. Pass --topology (e.g. 2x3090 or 4x4090) and --ram-gb for offline mode."
        )
    proc = subprocess.run(
        [exe, "--query-gpu=index,name,memory.total,compute_cap,display_active", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"nvidia-smi failed (exit {proc.returncode}): {err}")
    gpus = parse_nvidia_smi_gpus(proc.stdout)

    # Secondary check for Wayland/Xorg/compositor processes holding VRAM.
    apps_proc = subprocess.run(
        [exe, "--query-compute-apps=gpu_index,process_name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if apps_proc.returncode == 0 and apps_proc.stdout.strip():
        disp_idxs = detect_display_gpu_indices_from_apps(apps_proc.stdout)
        if disp_idxs:
            gpus = [
                GpuInfo(
                    index=g.index,
                    name=g.name,
                    arch=g.arch,
                    vram_mib=g.vram_mib,
                    compute_cap=g.compute_cap,
                    display_active=(g.display_active or g.index in disp_idxs),
                )
                for g in gpus
            ]
    return gpus


def parse_proc_meminfo(text: str) -> float:
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            kib = int(line.split()[1])
            return round(kib / (1024.0 * 1024.0), 1)
    raise ValueError("MemTotal not found in /proc/meminfo text.")


def detect_ram_gib() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        return parse_proc_meminfo(meminfo.read_text(encoding="utf-8", errors="replace"))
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

        st = _MemoryStatusEx()
        st.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return round(st.ullTotalPhys / (1024.0 ** 3), 1)
    raise RuntimeError("Could not detect host RAM automatically. Pass --ram-gb explicitly.")


def detect_wsl2(proc_version_text: str | None = None, env: dict[str, str] | None = None) -> bool:
    check_env = os.environ if env is None else env
    if check_env.get("WSL_DISTRO_NAME") or check_env.get("WSL_INTEROP"):
        return True
    if proc_version_text is None:
        pv = Path("/proc/version")
        proc_version_text = pv.read_text(encoding="utf-8", errors="replace") if pv.is_file() else ""
    lower = proc_version_text.lower()
    return "microsoft" in lower and ("wsl2" in lower or "standard-wsl" in lower)


def parse_cuda_version(text: str) -> str | None:
    m = re.search(r"release\s+(\d+\.\d+)", text, re.IGNORECASE)
    return m.group(1) if m else None


def detect_cuda() -> str | None:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return None
    try:
        proc = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_cuda_version(proc.stdout or proc.stderr or "") if proc.returncode == 0 else None


def parse_gcc_version(text: str) -> str | None:
    m = re.search(r"(\d+\.\d+\.\d+)", text)
    if m:
        return m.group(1)
    m2 = re.search(r"\b(\d+\.\d+)\b", text)
    return m2.group(1) if m2 else None


def detect_gcc() -> tuple[str | None, str]:
    for candidate in ("g++-13", "g++-14", "g++"):
        exe = shutil.which(candidate)
        if not exe:
            continue
        try:
            proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0:
            return parse_gcc_version(proc.stdout or proc.stderr or ""), candidate
    return None, "g++-13"


def select_topology(gpus: list[GpuInfo], profiles: dict[str, Any]) -> tuple[str, list[GpuInfo], list[str]]:
    notes: list[str] = []
    if not gpus:
        raise ValueError("No GPUs provided to select_topology.")
    by_arch: dict[str, list[GpuInfo]] = {}
    for g in gpus:
        by_arch.setdefault(g.arch, []).append(g)
    if len(by_arch) > 1:
        # Prefer Ada (sm_89) on ties, otherwise largest homogeneous group.
        ranked = sorted(by_arch.items(), key=lambda kv: (-len(kv[1]), 0 if kv[0] == "sm_89" else 1))
        chosen_arch, matched = ranked[0]
        summary = ", ".join(f"{len(v)}x {k}" for k, v in sorted(by_arch.items()))
        notes.append(
            f"Heterogeneous GPUs detected ({summary}); targeting {len(matched)}x {chosen_arch} "
            f"via CUDA_VISIBLE_DEVICES={','.join(str(g.index) for g in matched)}."
        )
    else:
        chosen_arch, matched = next(iter(by_arch.items()))

    max_count = 2 if chosen_arch == "sm_86" else 4
    eff_count = len(matched)
    if eff_count > max_count:
        notes.append(f"Capping {eff_count}x {chosen_arch} to largest curated topology ({max_count}x).")
        eff_count = max_count
        matched = matched[:max_count]
    slug = "3090" if chosen_arch == "sm_86" else "4090"
    topo_id = f"{eff_count}x{slug}"
    if topo_id not in profiles["topologies"]:
        raise ValueError(f"Topology {topo_id!r} missing from configs/agx-profiles.json.")
    return topo_id, matched, notes


def select_ram_tier(ram_gib: float, profiles: dict[str, Any]) -> str:
    if ram_gib < 48.0:
        return "low-ram-32g"
    if ram_gib < 92.0:
        return "mid-ram-64g"
    return "full-ram-96g"


def validate_unsafe_guards(
    env: dict[str, str],
    args: list[str],
    arch: str,
    guards: list[dict[str, Any]],
    *,
    ram_tier: str | None = None,
    gpu_count: int | None = None,
    batch: int | None = None,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Validate and optionally coerce env+args against unsafe_guards.

    Returns (coerced_env, warnings, errors).
    """
    out_env = dict(env)
    warnings: list[str] = []
    errors: list[str] = []

    eff_batch = batch
    if eff_batch is None and "--batch" in args:
        idx = args.index("--batch") + 1
        if idx < len(args):
            try:
                eff_batch = int(args[idx])
            except ValueError:
                eff_batch = None

    def _matches(cond: dict[str, Any]) -> bool:
        for key, expected in cond.items():
            if key == "cli_has":
                if expected not in args and not any(a.startswith(f"{expected}=") for a in args):
                    return False
            elif key == "arch":
                if arch != expected:
                    return False
            elif key == "ram_tier":
                if ram_tier != expected:
                    return False
            elif key == "gpu_count":
                if gpu_count != expected:
                    return False
            elif key == "batch_gt":
                if eff_batch is None or eff_batch <= int(expected):
                    return False
            elif key == "env_gt":
                for ek, thresh in dict(expected).items():
                    try:
                        val = float(out_env.get(ek, "0"))
                    except ValueError:
                        return False
                    if val <= float(thresh):
                        return False
            elif key.endswith("_NEQ"):
                real_key = key[: -len("_NEQ")]
                if real_key in out_env and str(out_env[real_key]) != str(expected):
                    continue
                return False
            else:
                if str(out_env.get(key, "")) != str(expected):
                    return False
        return True

    for rule in guards:
        if not _matches(rule.get("if", {})):
            continue
        action = rule.get("action", "warn")
        reason = rule.get("reason", "Unsafe configuration detected.")
        rule_id = rule.get("id", "guard")
        if action in ("reject", "reject_or_warn"):
            errors.append(f"[{rule_id}] {reason}")
        elif action == "coerce":
            for k, v in (rule.get("set") or {}).items():
                out_env[k] = str(v)
            warnings.append(f"[{rule_id}] coerced {rule.get('set')}: {reason}")
        else:
            warnings.append(f"[{rule_id}] {reason}")
    return out_env, warnings, errors


def build_cmake_command(topo: dict[str, Any], gcc_cxx: str = "g++-13") -> str:
    bdir = topo["build_dir"]
    cuda_arch = topo["cuda_arch"]
    parts = [
        "cmake",
        "-S", "engine",
        "-B", bdir,
        "-DCMAKE_BUILD_TYPE=Release",
        f'-DCMAKE_CUDA_ARCHITECTURES="{cuda_arch}"',
        f"-DCMAKE_CXX_COMPILER={gcc_cxx}",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_BUILD_SPLIT=ON",
        "-DSTRATA_NATIVE_EXPERTS=ON",
        "-DSTRATA_OWN_CPU_QUANT=ON",
        "-DSTRATA_Q6K_EXPERTS=ON",
        "-DSTRATA_GEOMETRY=q4_lite",
    ]
    if topo.get("cmake_ada_fp8"):
        parts.append("-DSTRATA_ENABLE_ADA_FP8=ON")
    return " ".join(parts) + f" && cmake --build {bdir} -j"


def build_docker_command(topo_id: str, ram_tier_id: str, port: int = 8080) -> str:
    compose_path = f"recipes/community/{topo_id}/docker-compose.yml"
    return (
        f"STRATA_COMMIT=$(git rev-parse HEAD) STRATA_PORT={port} "
        f"docker compose -f {compose_path} up -d --build"
    )


def compose_config(
    profiles: dict[str, Any],
    topo_id: str,
    ram_tier_id: str,
    quant_id: str = "iq3_xxs",
    display: bool | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    visible_gpu_indices: list[int] | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[dict[str, Any], list[str], list[str]]:
    if topo_id not in profiles["topologies"]:
        raise ValueError(f"Unknown topology {topo_id!r}. Choose from: {', '.join(TOPOLOGY_ORDER)}")
    if ram_tier_id not in profiles["ram_tiers"]:
        raise ValueError(f"Unknown RAM tier {ram_tier_id!r}. Choose from: {', '.join(RAM_TIER_ORDER)}")
    if quant_id not in profiles["quants"]:
        raise ValueError(f"Unknown quant {quant_id!r}. Choose from: {', '.join(profiles['quants'])}")

    topo = profiles["topologies"][topo_id]
    ram_tier = profiles["ram_tiers"][ram_tier_id]
    quant = profiles["quants"][quant_id]
    arch = topo["gpu_arch"]
    gpu_count = int(topo["gpu_count"])
    use_display = bool(topo.get("default_display", False) if display is None else display)
    mode_key = "display" if use_display else "headless"

    # Strict precedence: _base_universal -> topology -> quant_overrides -> ram_tier -> explicit extra_env
    env: dict[str, str] = {}
    env.update({k: str(v) for k, v in profiles["_base_universal"]["env"].items()})
    env.update({k: str(v) for k, v in topo["env"].items()})
    env.update({k: str(v) for k, v in quant["env_by_arch"][arch].items()})
    env.update({k: str(v) for k, v in ram_tier["env"].items()})

    # Re-enforce single-GPU, Ampere, and low-RAM safety invariants after ram_tier overlay.
    if gpu_count == 1:
        env["STRATA_QWEN4_DEC_HANDOFF_BF16"] = "0"
        env["STRATA_SPLIT_HEAD_ZERO_DRAM"] = "0"
        env["STRATA_QWEN4_PF_ASYNC_PP4"] = "0"
        env["STRATA_QWEN4_PP4_GROUP_BALANCE"] = "0"
        env["STRATA_QWEN4_SPLIT_HEAD_HOST"] = "0"
        env["STRATA_QWEN4_SPLIT_HEAD_GPU0"] = "0"
        env["STRATA_PIPED_MTP"] = "0"
        env["STRATA_PIPED_CONCURRENT"] = "0"
        env["STRATA_PIPED_LOOKUP"] = "0"
        env["STRATA_PIPED_SUFFIX"] = "0"
        env["STRATA_BATCH_ADMIT"] = "0"
        env["STRATA_SHARED_KV_TIER0_MAX_MIB"] = "512"
    if arch == "sm_86":
        env["STRATA_QWEN4_PLE_POSTOPS_FAST"] = "0"
        env["STRATA_PF_DM16"] = "0"
        env["STRATA_PF_W8_CACHE"] = "0"
        env["STRATA_QWEN4_QSA_IDX_Q32"] = "0"
        env["STRATA_VHEAD_BITPLANE"] = "0"
        env["STRATA_QWEN4_W8_SAFE"] = "0"

    eff_batch = int(topo["batch"])
    eff_batch_groups = int(topo["batch_groups"])
    eff_max_ctx = int(topo["max_context"])
    eff_kv_res = int(topo["kv_resident"])
    if ram_tier_id == "low-ram-32g":
        eff_batch = min(eff_batch, 4)
        eff_batch_groups = min(eff_batch_groups, 2)
        eff_max_ctx = min(eff_max_ctx, 262144)
        eff_kv_res = min(eff_kv_res, eff_max_ctx)
        env["STRATA_BATCH_ADMIT_MAX"] = str(min(int(env.get("STRATA_BATCH_ADMIT_MAX", eff_batch)), eff_batch))
        env["STRATA_QWEN4_BADMIT_COLD_CAP"] = str(min(int(env.get("STRATA_QWEN4_BADMIT_COLD_CAP", eff_batch)), eff_batch))
        env["STRATA_PARK_SEGPOOL_MIB"] = str(min(int(env.get("STRATA_PARK_SEGPOOL_MIB", "1024")), 1024))

    if visible_gpu_indices is not None and visible_gpu_indices != list(range(gpu_count)):
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in visible_gpu_indices)

    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})

    reserve_mib = topo["display_reserve_mib"] if use_display else topo["headless_reserve_mib"]
    later_reserve_mib = topo["display_later_reserve_mib"] if use_display else topo["headless_later_reserve_mib"]
    layer_split = topo["layer_split"][mode_key][quant_id]
    bdir = topo["build_dir"]

    # Cap conversation cache sensibly for smaller rigs on mid/full RAM tiers.
    conv_mib = int(ram_tier["conversation_cache_mib"])
    if gpu_count == 1 and conv_mib > 4096:
        conv_mib = 4096
    elif gpu_count == 2 and ram_tier_id == "mid-ram-64g":
        conv_mib = 4096

    args: list[str] = [
        "--mmap-experts",
        "--pack", quant["pack"],
        "--native", quant["native"],
        "--native-dense-gguf", quant["native"],
        "--ple-gguf", ram_tier["ple_gguf"],
        "--ple-io", ram_tier["ple_io"],
    ]
    if ram_tier.get("ple_row_cache"):
        args += ["--ple-row-cache", str(ram_tier["ple_row_cache"])]
    args += [
        "--expert-cache", "auto",
        "--expert-profile", quant["expert_profile"],
        "--resident-experts-only",
        "--kv", topo["kv"],
    ]
    if layer_split is not None:
        args += ["--layer-split", str(layer_split), "--split-device", str(topo["split_device"])]
    args += [
        "--mtp", quant["mtp"],
        "--mtp-draft-vocab", quant["mtp_draft_vocab"],
        "--mtp-q4", "all",
        "--spec", "4",
        "--mtp-max-t", "4",
        "--suffix-draft", "3",
        "--spec-min-p", "0.50",
        "--lookup-chain", "3",
        "--lookup-chain-min", "3",
    ]
    if gpu_count > 1:
        args += ["--batch-mtp", "--batch-mtp-mode", "shared", "--group-spread-mtp", "--concurrent-prefill"]
    args += [
        "--prefill", "4096",
        "--prefill-pipe", str(topo["prefill_pipe"]),
    ]
    if gpu_count > 1:
        args += [
            "--pipeline-windows", "1",
            "--short-read", "2048",
            "--pcie-frac", "0.85",
            "--share-batch-rope",
            "--no-solo-buffers",
            "--parallel-stage-checkpoints",
            "--trim-stage-weights",
            "--prefill-slim-workspace",
            "--skip-redundant-park",
        ]
    args += [
        "--vram-reserve-mib", str(reserve_mib),
        "--vram-reserve-later-mib", str(later_reserve_mib),
        "--prompt-cache", "12",
        "--prompt-cache-spread",
        "--prompt-cache-root", "2048",
        "--prompt-cache-every", "8192",
        "--conversation-cache-mib", str(conv_mib),
        "--conversation-cache-slots", str(ram_tier["conversation_cache_slots"]),
        "--conversation-cache-min-tokens", "512",
        "--conversation-cache-park-gain", "128",
        "--conversation-cache-min-free-mib", str(ram_tier["conversation_cache_min_free_mib"]),
        "--batch", str(eff_batch),
        "--batch-groups", str(eff_batch_groups),
        "--max-context", str(eff_max_ctx),
        "--kv-resident", str(eff_kv_res),
    ]

    env, warnings, errors = validate_unsafe_guards(
        env, args, arch, profiles["unsafe_guards"],
        ram_tier=ram_tier_id, gpu_count=gpu_count, batch=eff_batch,
    )

    gpu_list = list(visible_gpu_indices) if visible_gpu_indices is not None else list(range(gpu_count))

    cfg: dict[str, Any] = {
        "meta": {
            "profile_source": "configs/agx-profiles.json",
            "topology": topo_id,
            "gpu_model": topo["gpu_model"],
            "gpu_arch": arch,
            "gpu_count": gpu_count,
            "display_mode": mode_key,
            "ram_tier": ram_tier_id,
            "quant": quant_id,
            "ple": ram_tier["ple"],
            "batch": eff_batch,
            "max_context": eff_max_ctx,
            "power_cap_w_per_gpu": topo.get("power_cap_w_per_gpu"),
            "measurement_status": topo["measurement_status"],
            "recommended_build": build_cmake_command(topo),
        },
        "exe": f"./{bdir}/strata",
        "cwd": ".",
        "tokenizer": f"{quant['pack']}/tokenizer",
        "gpu": gpu_list,
        "host": host,
        "port": port,
        "model_name": quant["model_name"],
        "log": f"./logs/{topo_id}-{ram_tier['file_suffix']}.log",
        "api_monitor": True,
        "sampling": {"temperature": 0.2, "top_p": 0.8, "min_p": 0.05},
        "fit_max_tokens": True,
        "reasoning_close_retry": True,
        "reasoning_loop_recovery": True,
        "env_to_user": True,
        "arch": "qwen4exp",
        "tool_call_recovery": True,
        "answer_room": True,
        "drafting": "mtp",
        "answer_room_reserve_frac": 0.4,
        "env": dict(sorted(env.items())),
        "args": args,
    }
    return cfg, warnings, errors


def render_docker_compose(topo_id: str, topo: dict[str, Any]) -> str:
    gpu_ids = ",".join(str(i) for i in range(int(topo["gpu_count"])))
    image = topo["docker_image"]
    cuda_arch = topo["cuda_arch"]
    ctx_k = f"{int(topo['max_context']) // 1024}k"
    parallel = str(min(int(topo["batch"]), 8))
    # Pass arch-verified opt-in switches supported by tools/docker/entrypoint.sh STRATA_SET.
    strata_set_items = [
        "STRATA_Q4_OPT=1",
        f"STRATA_QWEN4_PLE_POSTOPS_FAST={topo['env'].get('STRATA_QWEN4_PLE_POSTOPS_FAST', '0')}",
        f"STRATA_PF_DM16={topo['env'].get('STRATA_PF_DM16', '0')}",
    ]
    if topo["gpu_arch"] == "sm_86":
        strata_set_items.append("STRATA_RTX30_Q4=1")
    strata_set = " ".join(strata_set_items)
    return (
        f"# Generated deterministically by tools/agx_wizard.py --render-community-recipes\n"
        f"# Topology: {topo['label']} ({topo['gpu_arch']}, {topo['vram_total_gib']} GiB VRAM)\n"
        f"# Builds from tools/docker/Dockerfile.src using the real /data + entrypoint.sh contract.\n"
        f"# Host source-checkout launch: python3 terminal/serve/server.py --engine strata --port 8080 --config recipes/community/{topo_id}/config-64g.json\n"
        f"services:\n"
        f"  strata-agx:\n"
        f"    image: {image}\n"
        f"    build:\n"
        f"      context: ../../..\n"
        f"      dockerfile: tools/docker/Dockerfile.src\n"
        f"      args:\n"
        f"        CUDA_ARCHITECTURES: \"{cuda_arch}\"\n"
        f"        STRATA_COMMIT: ${{STRATA_COMMIT:-local}}\n"
        f"    container_name: strata-agx-{topo_id}\n"
        f"    restart: unless-stopped\n"
        f"    ipc: host\n"
        f"    shm_size: \"2g\"\n"
        f"    stop_grace_period: 120s\n"
        f"    ulimits:\n"
        f"      memlock: -1\n"
        f"      stack: 67108864\n"
        f"    environment:\n"
        f"      CUDA_DEVICE_ORDER: PCI_BUS_ID\n"
        f"      GPUS: \"{gpu_ids}\"\n"
        f"      FAMILY: qwen4\n"
        f"      MODEL: ${{STRATA_MODEL:-IQ3_XXS}}\n"
        f"      MODEL_PATH: /data/models\n"
        f"      CONTEXT: ${{STRATA_CONTEXT:-{ctx_k}}}\n"
        f"      PARALLEL: ${{STRATA_PARALLEL:-{parallel}}}\n"
        f"      KV: {topo['kv']}\n"
        f"      PORT: \"8080\"\n"
        f"      PRESET: {topo_id}\n"
        f"      API_KEY: ${{STRATA_API_KEY:-}}\n"
        f"      STRATA_SET: \"{strata_set}\"\n"
        f"    ports:\n"
        f"      - \"127.0.0.1:${{STRATA_PORT:-8080}}:8080\"\n"
        f"    volumes:\n"
        f"      - strata-data:/data\n"
        f"      - ../../../models:/data/models:ro\n"
        f"    deploy:\n"
        f"      resources:\n"
        f"        reservations:\n"
        f"          devices:\n"
        f"            - driver: nvidia\n"
        f"              device_ids: [{', '.join(repr(str(i)) for i in range(int(topo['gpu_count'])))}]\n"
        f"              capabilities: [gpu]\n"
        f"volumes:\n"
        f"  strata-data:\n"
    )


def render_topology_readme(topo_id: str, topo: dict[str, Any], profiles: dict[str, Any]) -> str:
    mode_key = "display" if topo.get("default_display") else "headless"
    split_iq = topo["layer_split"][mode_key]["iq3_xxs"]
    split_str = f"`--layer-split {split_iq} --split-device {topo['split_device']}`" if split_iq else "Single GPU (no `--layer-split`)"
    power_line = (
        f"- **Power Cap:** Lock each card to **`{topo['power_cap_w_per_gpu']} W`** (`sudo nvidia-smi -pl {topo['power_cap_w_per_gpu']}`) on consumer `1000 W` PSUs.\n"
        if topo.get("power_cap_w_per_gpu")
        else ""
    )
    status_line = (
        "Verified baseline available in [`docs/agx/COMMUNITY-RECIPES.md`](../../../docs/agx/COMMUNITY-RECIPES.md)."
        if topo["measurement_status"] == "measured"
        else "Pending live multi-GPU sweep (no performance numbers published yet)."
    )
    cmake_cmd = build_cmake_command(topo)
    return (
        f"# {topo['label']} ({topo['gpu_arch']}, {topo['vram_total_gib']} GiB VRAM)\n\n"
        f"Generated deterministically from [`configs/agx-profiles.json`](../../../configs/agx-profiles.json) "
        f"by `python3 tools/agx_wizard.py --render-community-recipes`.\n\n"
        f"- **Default Split ({mode_key}):** {split_str}\n"
        f"- **Default Capacity:** `{topo['batch']} × {topo['max_context'] // 1024}K` (`--kv {topo['kv']}`)\n"
        f"- **Status:** {status_line}\n"
        f"{power_line}\n"
        f"## Files in This Folder\n\n"
        f"| File | Host RAM Tier | PLE Mode | Notes |\n"
        f"| :--- | :--- | :--- | :--- |\n"
        f"| [`config-32g.json`](config-32g.json) | `32 GiB` | `Q8_0` (`direct` NVMe) | {profiles['ram_tiers']['low-ram-32g']['tradeoff']} |\n"
        f"| [`config-64g.json`](config-64g.json) | `64 GiB` | `Q8_0` (`ram` + THP) | {profiles['ram_tiers']['mid-ram-64g']['tradeoff']} |\n"
        f"| [`config-96g.json`](config-96g.json) | `96 GiB+` | `BF16` (`ram` + THP) | {profiles['ram_tiers']['full-ram-96g']['tradeoff']} |\n"
        f"| [`docker-compose.yml`](docker-compose.yml) | All | Via `STRATA_CONFIG` | Binds `127.0.0.1:8080`, `memlock=-1`, `shm_size=2g`. |\n\n"
        f"## Build & Launch\n\n"
        f"```sh\n"
        f"# 1. Build for {topo['gpu_arch']}\n"
        f"{cmake_cmd}\n\n"
        f"# 2. Launch locally (swap config-64g.json for 32g or 96g)\n"
        f"CUDA_DEVICE_ORDER=PCI_BUS_ID python3 terminal/serve/server.py --engine strata --port 8080 --config recipes/community/{topo_id}/config-64g.json\n\n"
        f"# 3. Or build & launch via Docker Compose (uses tools/docker/Dockerfile.src + /data volume)\n"
        f"STRATA_COMMIT=$(git rev-parse HEAD) docker compose -f recipes/community/{topo_id}/docker-compose.yml up -d --build\n\n"
        f"# 4. Verify health + tool calling\n"
        f"python3 tools/agx_wizard.py --verify-server http://127.0.0.1:8080\n"
        f"```\n"
    )


def render_community_recipes(profiles: dict[str, Any], out_root: Path = DEFAULT_COMMUNITY_DIR) -> list[Path]:
    """Deterministically generate all 6 turnkey topology folders under out_root."""
    written: list[Path] = []
    for topo_id in TOPOLOGY_ORDER:
        topo = profiles["topologies"][topo_id]
        topo_dir = out_root / topo_id
        topo_dir.mkdir(parents=True, exist_ok=True)
        for ram_tier_id in RAM_TIER_ORDER:
            ram_tier = profiles["ram_tiers"][ram_tier_id]
            cfg, _warnings, errors = compose_config(
                profiles=profiles,
                topo_id=topo_id,
                ram_tier_id=ram_tier_id,
                quant_id=topo.get("default_quant", "iq3_xxs"),
            )
            if errors:
                raise RuntimeError(f"unsafe_guards rejected {topo_id}/{ram_tier_id}: {'; '.join(errors)}")
            cfg_path = topo_dir / f"config-{ram_tier['file_suffix']}.json"
            cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")
            written.append(cfg_path)
        compose_path = topo_dir / "docker-compose.yml"
        compose_path.write_text(render_docker_compose(topo_id, topo), encoding="utf-8", newline="\n")
        written.append(compose_path)
        readme_path = topo_dir / "README.md"
        readme_path.write_text(render_topology_readme(topo_id, topo, profiles), encoding="utf-8", newline="\n")
        written.append(readme_path)
    return written


def verify_server(base_url: str, timeout_s: float = 30.0) -> dict[str, Any]:
    """Run live /health, /v1/models, and tool-calling + session-header check against base_url."""
    base = base_url.rstrip("/")
    report: dict[str, Any] = {"url": base, "health": False, "models": [], "tool_calling": False, "cache_header": None, "errors": []}

    def _get(path: str) -> tuple[int, dict[str, str], str]:
        req = urllib.request.Request(f"{base}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read().decode("utf-8", errors="replace")

    def _post(path: str, payload: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, str], str]:
        req = urllib.request.Request(
            f"{base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read().decode("utf-8", errors="replace")

    try:
        code, _hdrs, body = _get("/health")
        report["health"] = code == 200
        if not report["health"]:
            report["errors"].append(f"/health returned HTTP {code}: {body[:160]}")
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        report["errors"].append(f"/health failed: {exc}")
        return report

    try:
        code, _hdrs, body = _get("/v1/models")
        if code == 200:
            parsed = json.loads(body)
            report["models"] = [m.get("id") for m in parsed.get("data", []) if isinstance(m, dict)]
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        report["errors"].append(f"/v1/models failed: {exc}")

    model_id = report["models"][0] if report["models"] else "default"
    tool_payload = {
        "model": model_id,
        "temperature": 0.0,
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "Check the weather in Berlin using the get_weather tool."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
    }
    try:
        code, hdrs, body = _post(
            "/v1/chat/completions",
            tool_payload,
            headers={"X-Strata-Session-Id": "agx-wizard-verify"},
        )
        report["cache_header"] = hdrs.get("x-strata-cache-status")
        if code == 200:
            parsed = json.loads(body)
            choices = parsed.get("choices") or []
            msg = choices[0].get("message", {}) if choices else {}
            if msg.get("tool_calls"):
                report["tool_calling"] = True
            else:
                report["errors"].append("Chat completion succeeded but returned no tool_calls.")
        else:
            report["errors"].append(f"/v1/chat/completions returned HTTP {code}: {body[:160]}")
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        report["errors"].append(f"Tool-calling check failed: {exc}")

    report["ok"] = report["health"] and report["tool_calling"] and not report["errors"]
    return report


def probe_host(
    override_topology: str | None = None,
    override_ram_gb: float | None = None,
    override_display: bool | None = None,
) -> HostProbe:
    is_wsl = detect_wsl2()
    cuda_ver = detect_cuda()
    gcc_ver, gcc_cxx = detect_gcc()
    source = "auto"
    gpus: list[GpuInfo] = []
    if override_topology:
        count_s, model_s = override_topology.split("x", 1)
        count = int(count_s)
        arch = "sm_86" if model_s == "3090" else "sm_89"
        cc = "8.6" if arch == "sm_86" else "8.9"
        name = f"NVIDIA GeForce RTX {model_s}"
        disp = bool(override_display) if override_display is not None else False
        gpus = [GpuInfo(index=i, name=name, arch=arch, vram_mib=24576, compute_cap=cc, display_active=(disp and i == 0)) for i in range(count)]
        source = "override"
    else:
        gpus = detect_gpus()
    if override_ram_gb is not None:
        ram_gib = float(override_ram_gb)
        source = "mixed" if source == "auto" else source
    else:
        ram_gib = detect_ram_gib()
    return HostProbe(
        gpus=gpus,
        ram_gib=ram_gib,
        is_wsl2=is_wsl,
        cuda_version=cuda_ver,
        gcc_version=gcc_ver,
        gcc_cxx=gcc_cxx,
        os_name=platform.system(),
        detection_source=source,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Strata-AGX hardware auto-detector, config wizard, and recipe generator.")
    ap.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES_PATH, help="Path to configs/agx-profiles.json.")
    ap.add_argument("--topology", choices=TOPOLOGY_ORDER, help="Override detected GPU topology.")
    ap.add_argument("--ram-tier", choices=RAM_TIER_ORDER, help="Override selected host RAM tier.")
    ap.add_argument("--ram-gb", type=float, help="Override detected host RAM in GiB.")
    ap.add_argument("--quant", choices=("iq3_xxs", "q3_k_xxs"), default="iq3_xxs", help="Qwen4 quantization pack.")
    disp_grp = ap.add_mutually_exclusive_group()
    disp_grp.add_argument("--display", action="store_true", help="Reserve extra VRAM on GPU 0 for a desktop display.")
    disp_grp.add_argument("--headless", action="store_true", help="Assume headless GPUs with no desktop attached.")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address for generated config (default: 127.0.0.1).")
    ap.add_argument("--port", type=int, default=8080, help="Port for generated config (default: 8080).")
    ap.add_argument("--write-config", type=Path, help="Write validated config JSON to this path.")
    ap.add_argument("--non-interactive", action="store_true", help="Run with zero interactive prompts.")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary.")
    ap.add_argument("--render-community-recipes", action="store_true", help="Generate recipes/community/<rig>/ folders deterministically.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_COMMUNITY_DIR, help="Output directory for --render-community-recipes.")
    ap.add_argument("--verify-server", metavar="URL", help="Check /health, /v1/models, and tool calling on a running server.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        profiles = load_profiles(args.profiles)
        if args.verify_server:
            res = verify_server(args.verify_server)
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(f"Server verification: {res['url']} -> {'PASS' if res.get('ok') else 'FAIL'}")
                print(f"  /health       : {'OK' if res['health'] else 'FAIL'}")
                print(f"  /v1/models    : {res['models']}")
                print(f"  tool_calling  : {'OK' if res['tool_calling'] else 'FAIL'}")
                print(f"  cache_header  : {res['cache_header']}")
                for err in res["errors"]:
                    print(f"  ERROR: {err}")
            return 0 if res.get("ok") else 1

        if args.render_community_recipes:
            paths = render_community_recipes(profiles, args.out_dir)
            if args.json:
                print(json.dumps({"rendered": [p.as_posix() for p in paths], "count": len(paths)}, indent=2))
            else:
                print(f"Rendered {len(paths)} files under {args.out_dir}")
            return 0

        display_opt: bool | None = True if args.display else (False if args.headless else None)
        probe = probe_host(
            override_topology=args.topology,
            override_ram_gb=args.ram_gb,
            override_display=display_opt,
        )
        topo_id, matched_gpus, notes = select_topology(probe.gpus, profiles)
        if args.topology:
            topo_id = args.topology
        topo = profiles["topologies"][topo_id]
        if display_opt is not None:
            use_display = display_opt
        elif args.topology:
            use_display = bool(topo.get("default_display", False))
        else:
            use_display = any(g.display_active for g in matched_gpus)
        ram_tier_id = args.ram_tier or select_ram_tier(probe.ram_gib, profiles)
        cfg, warnings, errors = compose_config(
            profiles=profiles,
            topo_id=topo_id,
            ram_tier_id=ram_tier_id,
            quant_id=args.quant,
            display=use_display,
            host=args.host,
            port=args.port,
            visible_gpu_indices=[g.index for g in matched_gpus],
        )
        if errors:
            print("unsafe_guards validation failed:\n" + "\n".join(errors), file=sys.stderr)
            return 2

        if args.write_config:
            args.write_config.parent.mkdir(parents=True, exist_ok=True)
            args.write_config.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")

        cmake_cmd = build_cmake_command(topo, gcc_cxx=probe.gcc_cxx)
        docker_cmd = build_docker_command(topo_id, ram_tier_id, port=args.port)
        serve_cfg = args.write_config.as_posix() if args.write_config else f"recipes/community/{topo_id}/config-{profiles['ram_tiers'][ram_tier_id]['file_suffix']}.json"
        serve_cmd = f"CUDA_DEVICE_ORDER=PCI_BUS_ID python3 terminal/serve/server.py --engine strata --port {args.port} --config {shlex.quote(serve_cfg)}"

        payload = {
            "probe": asdict(probe),
            "topology": topo_id,
            "ram_tier": ram_tier_id,
            "quant": args.quant,
            "display_mode": "display" if use_display else "headless",
            "cmake_command": cmake_cmd,
            "docker_command": docker_cmd,
            "serve_command": serve_cmd,
            "written_config": args.write_config.as_posix() if args.write_config else None,
            "notes": notes,
            "warnings": warnings,
            "config": cfg,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Strata-AGX Wizard ({probe.detection_source})")
            print("=" * 60)
            print(f"Topology : {topo_id} ({topo['gpu_arch']}, {topo['vram_total_gib']} GiB, {'display' if use_display else 'headless'})")
            print(f"Host RAM : {probe.ram_gib:.1f} GiB -> tier {ram_tier_id}")
            print(f"Env      : OS={probe.os_name} WSL2={probe.is_wsl2} CUDA={probe.cuda_version or 'not-found'} GCC={probe.gcc_version or 'not-found'} ({probe.gcc_cxx})")
            print(f"Quant    : {args.quant} | Batch={topo['batch']} | MaxCtx={topo['max_context'] // 1024}K")
            if args.write_config:
                print(f"Config   : wrote {args.write_config}")
            print(f"\nBuild:\n  {cmake_cmd}")
            print(f"\nServe:\n  {serve_cmd}")
            print(f"\nDocker:\n  {docker_cmd}")
            for msg in notes + warnings:
                print(f"\nNOTE: {msg}")
        return 0
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
