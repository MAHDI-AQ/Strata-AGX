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
DEFAULT_COMMUNITY_DOC = REPO_ROOT / "docs" / "agx" / "COMMUNITY-RECIPES.md"

CATALOG_BEGIN_MARKER = "<!-- BEGIN:AGX_CATALOG_GENERATED -->"
CATALOG_END_MARKER = "<!-- END:AGX_CATALOG_GENERATED -->"

TOPOLOGY_ORDER = ("1x3090", "2x3090", "1x4090", "2x4090", "3x4090", "4x4090")
RAM_TIER_ORDER = ("low-ram-32g", "mid-ram-64g", "full-ram-96g")
MIN_CURATED_VRAM_MIB = 22528  # >= 22 GiB per GPU required for curated 24 GiB turnkey recipes
SKIPPED_VRAM_MAX_MIB = 10240  # <= 10 GiB (8 GB class) explicitly skipped for 35B models
Q4KS_REFERENCE_CONFIGS = (
    "configs/qwen4-35b-a3b-q4ks-4x4090.json",
    "configs/qwen4-35b-a3b-q4ks-2x3090.json",
)


class UnsupportedHardwareError(ValueError):
    """Structured error carrying actionable guidance for unverified or lower-VRAM GPUs."""

    def __init__(self, message: str, guidance: dict[str, Any]) -> None:
        super().__init__(message)
        self.guidance = guidance


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    arch: str
    vram_mib: int
    compute_cap: str
    display_active: bool = False
    uuid: str = ""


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
    if cc_clean.startswith("12."):
        return "sm_120"
    m_cc = re.match(r"^(\d+)\.(\d+)$", cc_clean)
    if m_cc:
        return f"sm_{m_cc.group(1)}{m_cc.group(2)}"
    lower = name.lower()
    if any(tok in lower for tok in ("5090", "5080", "5070", "5060", "pro 6000", "blackwell")):
        return "sm_120"
    if any(tok in lower for tok in ("4090", "4080", "4070", "4060", "ada")):
        return "sm_89"
    if any(tok in lower for tok in ("3090", "3080", "3070", "3060")):
        return "sm_86"
    raise ValueError(
        f"Unrecognized GPU {name!r} (compute_cap={cc!r}). Supported curated topologies: RTX 3090 (sm_86, 24 GiB) and RTX 4090 (sm_89, 24 GiB)."
    )


def parse_nvidia_smi_gpus(text: str) -> list[GpuInfo]:
    """Parse CSV rows: index,name,memory.total,compute_cap[,display_active[,uuid]]."""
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
        uuid = parts[5] if len(parts) >= 6 else ""
        arch = _arch_from_name_or_cc(name, cc)
        gpus.append(GpuInfo(index=idx, name=name, arch=arch, vram_mib=vram_mib, compute_cap=cc, display_active=display_active, uuid=uuid))
    if not gpus:
        raise ValueError("nvidia-smi returned zero GPUs.")
    return gpus


def detect_display_gpu_indices_from_apps(
    text: str,
    uuid_to_index: dict[str, int] | None = None,
) -> set[int]:
    """Identify GPU indices running display servers/compositors from nvidia-smi apps CSV.

    Accepts either integer GPU index or GPU UUID (mapped via uuid_to_index) in column 0.
    """
    disp_tokens = ("xorg", "wayland", "gnome-shell", "kwin", "sway", "hyprland", "weston", "dwm.exe")
    norm_map = {k.strip().lower(): v for k, v in (uuid_to_index or {}).items()}
    found: set[int] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        key = parts[0].lower()
        idx: int | None = None
        if key in norm_map:
            idx = norm_map[key]
        else:
            try:
                idx = int(parts[0])
            except ValueError:
                continue
        proc_name = parts[1].lower()
        if any(tok in proc_name for tok in disp_tokens):
            found.add(idx)
    return found


def detect_gpus() -> list[GpuInfo]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        raise RuntimeError(
            "nvidia-smi not found on PATH. Pass --topology (e.g. 2x3090 or 4x4090) and --ram-gb for offline mode."
        )
    proc = subprocess.run(
        [exe, "--query-gpu=index,name,memory.total,compute_cap,display_active,uuid", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"nvidia-smi failed (exit {proc.returncode}): {err}")
    gpus = parse_nvidia_smi_gpus(proc.stdout)

    # Secondary check for Wayland/Xorg/compositor processes holding VRAM (valid field: gpu_uuid).
    apps_proc = subprocess.run(
        [exe, "--query-compute-apps=gpu_uuid,process_name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if apps_proc.returncode == 0 and apps_proc.stdout.strip():
        uuid_map = {g.uuid: g.index for g in gpus if g.uuid}
        disp_idxs = detect_display_gpu_indices_from_apps(apps_proc.stdout, uuid_to_index=uuid_map)
        if disp_idxs:
            gpus = [
                GpuInfo(
                    index=g.index,
                    name=g.name,
                    arch=g.arch,
                    vram_mib=g.vram_mib,
                    compute_cap=g.compute_cap,
                    display_active=(g.display_active or g.index in disp_idxs),
                    uuid=g.uuid,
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


def classify_hardware_support(
    gpus: list[GpuInfo],
    profiles: dict[str, Any],
    ram_gib: float | None = None,
) -> dict[str, Any]:
    """Classify detected GPUs cleanly without emitting OOM 24 GiB configs or crashing on Blackwell."""
    if not gpus:
        return {
            "status": "no_gpus",
            "supported_curated": False,
            "reason": "No NVIDIA GPUs detected.",
            "recommendations": [
                "Run with --topology <1x3090|2x3090|1x4090|2x4090|3x4090|4x4090> --ram-gb <GiB> for offline config generation.",
                "Run --list to inspect all curated profiles and Q4_K_S reference configs.",
            ],
        }

    eligible = [g for g in gpus if g.arch in ("sm_86", "sm_89") and g.vram_mib >= MIN_CURATED_VRAM_MIB]
    if eligible:
        return {
            "status": "supported",
            "supported_curated": True,
            "eligible_count": len(eligible),
            "skipped_gpus": [asdict(g) for g in gpus if g not in eligible],
        }

    # No curated >= 24 GiB sm_86/sm_89 GPUs matched: classify precisely for <=8 GB (including Blackwell 8G),
    # viable Blackwell (>8 GB), 12-16 GB OOM guard, and mixed-arch non-eligible hosts.
    arches = sorted({g.arch for g in gpus})
    mixed_arches = len(arches) > 1
    best = max(gpus, key=lambda g: (g.vram_mib, g.arch == "sm_120"))
    vram_gib = round(best.vram_mib / 1024.0, 1)
    ram_flag = f" --ram {int(round(ram_gib))}" if ram_gib is not None else ""

    if all(g.vram_mib <= SKIPPED_VRAM_MAX_MIB for g in gpus):
        recs = [
            "Use a smaller model family (7B-14B) or run with full CPU/host-RAM expert offload.",
            "Do NOT launch 24 GiB recipes/community/ configs on <= 8 GiB GPUs (guaranteed OOM).",
        ]
        result: dict[str, Any] = {
            "status": "unsupported_vram_tier",
            "supported_curated": False,
            "detected_arches": arches,
            "vram_per_gpu_gib": vram_gib,
            "reason": f"Detected {best.name} ({best.arch}, ~{vram_gib} GiB VRAM). Qwen4-35B-A3B exceeds an 8 GiB VRAM envelope without heavy CPU offload.",
            "recommendations": recs,
        }
        if "sm_120" in arches:
            result["evidence_tag"] = "[PRE-SILICON: sm_120 PTX-JIT]"
        return result

    bw_viable = [g for g in gpus if g.arch == "sm_120" and g.vram_mib > SKIPPED_VRAM_MAX_MIB]
    if bw_viable:
        best_bw = max(bw_viable, key=lambda g: g.vram_mib)
        bw_vram_gib = round(best_bw.vram_mib / 1024.0, 1)
        recs = [
            "Blackwell (sm_120) is [PRE-SILICON: sm_120 PTX-JIT] (unverified on live silicon); no curated 24 GiB turnkey config was auto-emitted.",
            'Fallback build (CUDA 12.8+ PTX-JIT from sm_89): cmake -S engine -B build-q4lite-sm120 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="89;120" -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=32 && cmake --build build-q4lite-sm120 -j',
            "Verify baseline parity against a clean upstream 64056e7d7 checkout first (STRATA_Q4_OPT is upstream's q4_lite switch; use clean 64056e7d7 for strict upstream KL = 0.0 parity).",
            f'Query catalog fit: python3 tools/agx_wizard.py --fit --gpu "{best_bw.name}" --count {len(bw_viable)}{ram_flag}',
        ]
        if mixed_arches:
            recs.append(
                f"Mixed architectures detected ({', '.join(arches)}): pin CUDA_VISIBLE_DEVICES to homogeneous sm_120 device(s) ({','.join(str(g.index) for g in bw_viable)}) when testing."
            )
        if best_bw.vram_mib < MIN_CURATED_VRAM_MIB:
            recs.append(
                f"Detected ~{bw_vram_gib} GiB VRAM/GPU (< 24 GiB): do NOT use 24 GiB turnkey configs; steer to smaller models/quants (IQ2_XS/IQ2_XXS or 7B-14B) or host-RAM expert offload (--expert-cache auto --kv q4_0 --batch 1 --max-context 65536)."
            )
        return {
            "status": "unsupported_blackwell_presilicon",
            "supported_curated": False,
            "detected_arches": arches,
            "vram_per_gpu_gib": bw_vram_gib,
            "evidence_tag": "[PRE-SILICON: sm_120 PTX-JIT]",
            "reason": f"Detected Blackwell {best_bw.name} ({best_bw.arch}, ~{bw_vram_gib} GiB VRAM); curated turnkey configs cover live-verified 24 GiB sm_86/sm_89 GPUs only.",
            "recommendations": recs,
        }

    if best.vram_mib < MIN_CURATED_VRAM_MIB:
        same_arch_viable = [g for g in gpus if g.arch == best.arch and g.vram_mib > SKIPPED_VRAM_MAX_MIB]
        count_hint = len(same_arch_viable) or len(gpus)
        recs = [
            "Option 1 (Smaller model/quant): Serve a 7B-14B model or an ultra-compact quant (IQ2_XS/IQ2_XXS) sized for 12-16 GB VRAM.",
            "Option 2 (Host-RAM expert offload): Launch with --expert-cache auto --kv q4_0 --batch 1 --max-context 65536 (or 32768 on 12 GB) and --ple-io direct on <= 32 GiB host RAM.",
            f'Option 3 (Catalog fit / 2x multi-GPU): python3 tools/agx_wizard.py --fit --gpu "{best.name}" --count {count_hint}{ram_flag}',
        ]
        if mixed_arches:
            recs.append(
                f"Mixed architectures detected ({', '.join(arches)}): avoid mixing different GPU architectures in a single pipeline split; isolate homogeneous GPUs via CUDA_VISIBLE_DEVICES."
            )
        return {
            "status": "vram_below_24g_oom_guard",
            "supported_curated": False,
            "detected_arches": arches,
            "vram_per_gpu_gib": vram_gib,
            "reason": (
                f"Detected {count_hint}x {best.name} ({best.arch}, ~{vram_gib} GiB VRAM/GPU"
                f"{'; mixed host arches: ' + ', '.join(arches) if mixed_arches else ''}). "
                "Refusing to emit a 24 GiB 1x3090/1x4090 config because Qwen4-35B-A3B resident weights + KV + runtime (~16.8+ GiB) will OOM on a 12-16 GB GPU."
            ),
            "recommendations": recs,
        }

    return {
        "status": "unsupported_arch",
        "supported_curated": False,
        "detected_arches": arches,
        "vram_per_gpu_gib": vram_gib,
        "reason": f"Detected {best.name} ({', '.join(arches)}, ~{vram_gib} GiB VRAM). Curated turnkey configs are hardware-verified on 24 GiB Ampere (sm_86) and Ada Lovelace (sm_89) GPUs.",
        "recommendations": [
            f"Build for your compute capability ({best.compute_cap or best.arch}) and verify baseline parity against a clean upstream 64056e7d7 checkout first (STRATA_Q4_OPT is upstream's q4_lite switch).",
            "Run --list to inspect verified topologies and Q4_K_S reference configs.",
        ],
    }


def select_topology(gpus: list[GpuInfo], profiles: dict[str, Any]) -> tuple[str, list[GpuInfo], list[str]]:
    notes: list[str] = []
    if not gpus:
        raise ValueError("No GPUs provided to select_topology.")
    eligible = [g for g in gpus if g.arch in ("sm_86", "sm_89") and g.vram_mib >= MIN_CURATED_VRAM_MIB]
    if not eligible:
        guidance = classify_hardware_support(gpus, profiles)
        raise UnsupportedHardwareError(guidance["reason"], guidance)
    if len(eligible) < len(gpus):
        skipped = [f"GPU{g.index}:{g.name}({g.arch},{round(g.vram_mib/1024.0,1)}GiB)" for g in gpus if g not in eligible]
        notes.append(f"Skipping non-24GiB or non-sm86/sm89 GPU(s): {', '.join(skipped)}.")

    by_arch: dict[str, list[GpuInfo]] = {}
    for g in eligible:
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
    if ram_gib < 88.0:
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
        "-DSTRATA_WINDOW_MAX_T=32",
    ]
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
        env["STRATA_DEC_HANDOFF_BF16"] = "0"
        env["STRATA_SPLIT_HEAD_BM64_TOPK64"] = "0"
        env["STRATA_PP4_GROUP_BALANCE"] = "0"
        env["STRATA_PIPED_MTP"] = "0"
        env["STRATA_PIPED_CONCURRENT"] = "0"
        env["STRATA_PIPED_LOOKUP"] = "0"
        env["STRATA_PIPED_SUFFIX"] = "0"
        env["STRATA_BATCH_ADMIT"] = "0"
        env["STRATA_SHARED_KV_TIER0_MAX_MIB"] = "512"
    if arch == "sm_86":
        env["STRATA_PLE_POSTOPS_FAST"] = "0"
        env["STRATA_PF_DM16"] = "0"
        env["STRATA_VHEAD_BITPLANE"] = "0"
        env["STRATA_L2_HOT_ARENA"] = "0"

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
        env["STRATA_BADMIT_COLD_CAP"] = str(min(int(env.get("STRATA_BADMIT_COLD_CAP", eff_batch)), eff_batch))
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
        args += ["--batch-mtp"]
    args += [
        "--prefill", "4096",
        "--prefill-pipe", str(topo["prefill_pipe"]),
    ]
    if gpu_count > 1:
        args += [
            "--pipeline-windows", "1",
            "--short-read", "2048",
            "--pcie-frac", "0.85",
            "--trim-stage-weights",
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
        "env_to_user": False,
        "arch": "qwen4exp",
        "tool_call_recovery": True,
        "answer_room": True,
        "drafting": "mtp",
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
        f"STRATA_PLE_POSTOPS_FAST={topo['env'].get('STRATA_PLE_POSTOPS_FAST', '0')}",
        f"STRATA_PF_DM16={topo['env'].get('STRATA_PF_DM16', '0')}",
        f"STRATA_L2_HOT_ARENA={topo['env'].get('STRATA_L2_HOT_ARENA', '0')}",
    ]
    if topo["gpu_arch"] == "sm_86":
        strata_set_items.append("STRATA_RTX30_Q4=1")
    if topo_id == "4x4090":
        strata_set_items.append("STRATA_PARK_PER_DEVICE_RING=1")
        strata_set_items.append("STRATA_PARK_RING_MIB_BY_DEV=512,512,512,512")
    strata_set = " ".join(strata_set_items)
    return (
        f"# Generated deterministically by tools/agx_wizard.py --render-community-recipes\n"
        f"# Topology: {topo['label']} ({topo['gpu_arch']}, {topo['vram_total_gib']} GiB VRAM)\n"
        f"# Builds from tools/docker/Dockerfile.src using the real /data + entrypoint.sh contract.\n"
        f"# Set STRATA_COMMIT=$(git rev-parse HEAD) before building; set STRATA_MODEL_SUBDIR to the folder under ./models holding your .gguf shards.\n"
        f"# Host source-checkout launch: python3 terminal/serve/server.py --engine strata --port 8080 --config recipes/community/{topo_id}/config-64g.json\n"
        f"services:\n"
        f"  strata-agx:\n"
        f"    image: {image}\n"
        f"    build:\n"
        f"      context: ../../..\n"
        f"      dockerfile: tools/docker/Dockerfile.src\n"
        f"      args:\n"
        f"        CUDA_ARCHITECTURES: \"{cuda_arch}\"\n"
        f"        STRATA_COMMIT: ${{STRATA_COMMIT:?Set STRATA_COMMIT=$(git rev-parse HEAD) before building}}\n"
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
        f"      MODEL_PATH: /data/models/${{STRATA_MODEL_SUBDIR:-qwen4-35b-a3b-iq3xxs}}\n"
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
        f"| [`docker-compose.yml`](docker-compose.yml) | All | Via `MODEL_PATH` / `STRATA_SET` | Binds `127.0.0.1:8080`, `memlock=-1`, `shm_size=2g`. |\n\n"
        f"> **BF16 PLE caveat:** `config-32g.json` and `config-64g.json` select `Q8_0` PLE so `Qwen4-35B-A3B` fits `32–64 GiB` hosts. "
        f"Use `config-96g.json` (`BF16` PLE, `~39–40 GiB` RAM-locked via `2 MiB` THP) on `>= 96 GiB` hosts to match the full-precision quality/parity baseline.\n\n"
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


def _norm_gpu_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def resolve_catalog_fit(
    profiles: dict[str, Any],
    gpu_query: str | None = None,
    count: int = 1,
    ram_gib: float | None = None,
) -> dict[str, Any]:
    """Recommend a community GPU quick-start fit from configs/agx-profiles.json.

    Explicitly skips 8 GB GPUs and preserves [HW-VERIFIED] vs [PRE-SILICON: ...] evidence tags.
    """
    if count < 1:
        raise ValueError(f"--count must be >= 1, got {count}")

    skipped = profiles.get("skipped_vram_tiers") or []
    catalog = profiles.get("community_gpu_catalog") or []
    if not catalog:
        raise ValueError("configs/agx-profiles.json is missing 'community_gpu_catalog'.")

    q_raw = (gpu_query or "").strip()
    q_norm = _norm_gpu_token(q_raw)
    notes: list[str] = []

    if not q_norm:
        raise ValueError("Pass --gpu <model> (e.g. 'RTX 4090', 'RTX 3090', 'RTX 4080 16G', 'RTX 5090').")

    # Ambiguous multi-VRAM SKUs (e.g. RTX 4060 Ti ships in both 8 GB and 16 GB) must not silently be skipped as 8 GB.
    ambiguous_multi_vram = {"rtx 4060 ti", "4060 ti"}
    q_model = re.sub(r"^(?:nvidia\s+)?(?:geforce\s+)?", "", q_norm).strip()
    if q_model in ambiguous_multi_vram:
        raise ValueError(
            f"Ambiguous GPU {q_raw!r}: RTX 4060 Ti exists in 8 GB (skipped) and 16 GB variants. "
            "Specify 'RTX 4060 Ti 8G' (8 GB OOM skip), or for the 16 GB Ada (sm_89) variant "
            "query the closest 16 GB Ada catalog profile 'RTX 4080 16G' (expect lower bandwidth on the 128-bit bus)."
        )

    # Explicit 8 GB skip check (matches examples, '8g'/'8gb'/'8 gb', or 8 GB-only card tokens).
    for tier in skipped:
        examples = [str(e) for e in (tier.get("examples") or [])]
        ex_norms = [_norm_gpu_token(e) for e in examples]
        ex_bases = [
            base
            for base in (re.sub(r"\s+\d+\s*g(?:b)?$", "", en).strip() for en in ex_norms)
            if base not in ambiguous_multi_vram
        ]
        if (
            re.search(r"\b8\s*g(?:b)?\b", q_norm)
            or q_norm in ex_norms
            or q_norm in ex_bases
            or any(en in q_norm for en in ex_norms if len(en) >= 6)
        ):
            return {
                "status": "unsupported_vram_tier",
                "gpu_query": q_raw,
                "vram_per_gpu_gib": int(tier.get("vram_per_gpu_gib", 8)),
                "reason": str(tier.get("reason", "8 GB VRAM cards are intentionally skipped.")),
                "examples": examples,
                "supported_vram_tiers_gib": sorted({int(c["vram_per_gpu_gib"]) for c in catalog}),
            }

    # Exact id/label/alias match first, then substring match against normalized aliases/labels.
    matched_entry: dict[str, Any] | None = None
    for entry in catalog:
        candidates = [entry["id"], entry["label"], *(entry.get("aliases") or [])]
        cand_norms = [_norm_gpu_token(c) for c in candidates]
        if q_norm in cand_norms:
            matched_entry = entry
            break
    if matched_entry is None:
        ranked: list[tuple[int, dict[str, Any]]] = []
        for entry in catalog:
            candidates = [entry["id"], entry["label"], *(entry.get("aliases") or [])]
            for c in candidates:
                cn = _norm_gpu_token(c)
                if len(cn) >= 4 and (cn in q_norm or q_norm in cn):
                    ranked.append((len(cn), entry))
                    break
        if ranked:
            ranked.sort(key=lambda pair: -pair[0])
            matched_entry = ranked[0][1]

    if matched_entry is None:
        available = ", ".join(str(e["label"]) for e in catalog)
        raise ValueError(f"Unknown GPU {q_raw!r}. Catalog covers 12-96 GB (skipping 8 GB): {available}")

    supported_counts = [int(c) for c in matched_entry["supported_counts"]]
    eff_count = count
    if eff_count not in supported_counts:
        lower = [c for c in supported_counts if c <= eff_count]
        eff_count = max(lower) if lower else min(supported_counts)
        notes.append(
            f"Requested count={count} is outside curated counts {supported_counts} for "
            f"{matched_entry['label']}; recommending closest profile count={eff_count}."
        )

    per_count = matched_entry["per_count"][str(eff_count)]
    eff_ram_gib = 64.0 if ram_gib is None else float(ram_gib)
    if ram_gib is None:
        notes.append("No --ram/--ram-gb supplied; assuming 64 GiB host RAM for PLE recommendation.")

    ram_tier_id = select_ram_tier(eff_ram_gib, profiles)
    ram_tier = profiles["ram_tiers"][ram_tier_id]
    eff_max_ctx = int(per_count["recommended_max_context"])
    eff_batch = int(per_count["recommended_batch"])
    eff_slots = int(per_count["recommended_slots"])
    if ram_tier_id == "low-ram-32g":
        eff_batch = min(eff_batch, 4)
        eff_slots = min(eff_slots, eff_batch)
        eff_max_ctx = min(eff_max_ctx, 262144)
        notes.append("Low-RAM (32 GiB) tier clamps batch <= 4, max-context <= 256K, and uses --ple-io direct.")
    if eff_ram_gib < 24.0:
        notes.append(
            f"Host RAM {eff_ram_gib:.1f} GiB is below the 32 GiB tier floor; expect swapping or OOM risk."
        )
    if int(matched_entry["vram_per_gpu_gib"]) <= 16 and eff_count == 1:
        notes.append(
            f"12-16 GB OOM Guard: Do NOT reuse 24 GiB 1x3090/1x4090 resident recipes on a {matched_entry['vram_per_gpu_gib']} GiB GPU. "
            "Use host-RAM expert offload (--expert-cache auto, --kv q4_0, --batch 1, reduced --max-context) or smaller models/quants (IQ2_XS/IQ2_XXS or 7B-14B)."
        )

    topo_ref = per_count.get("topology_ref")
    recipe_path = f"recipes/community/{topo_ref}/config-{ram_tier['file_suffix']}.json" if topo_ref else None
    cuda_arch = str(matched_entry["cuda_arch"])
    if matched_entry.get("ptx_jit_from"):
        build_cmd = (
            f'cmake -S engine -B build-q4lite-sm{cuda_arch} -DCMAKE_BUILD_TYPE=Release '
            f'-DCMAKE_CUDA_ARCHITECTURES="{matched_entry["ptx_jit_from"][3:]};{cuda_arch}" '
            f"-DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON "
            f"-DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=32 && cmake --build build-q4lite-sm{cuda_arch} -j"
        )
    else:
        bdir = "build-q4lite" if matched_entry["gpu_arch"] == "sm_89" else "build-q4lite-sm86"
        build_cmd = (
            f'cmake -S engine -B {bdir} -DCMAKE_BUILD_TYPE=Release '
            f'-DCMAKE_CUDA_ARCHITECTURES="{cuda_arch}" '
            f"-DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON "
            f"-DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=32 && cmake --build {bdir} -j"
        )

    ple_floors = matched_entry.get("ple_ram_floors_gib") or {"bf16_ram": 96, "q8_ram": 64, "q8_direct_nvme": 32}
    return {
        "status": "ok",
        "gpu_id": matched_entry["id"],
        "gpu_label": matched_entry["label"],
        "gpu_arch": matched_entry["gpu_arch"],
        "cuda_arch": cuda_arch,
        "count": eff_count,
        "vram_per_gpu_gib": int(matched_entry["vram_per_gpu_gib"]),
        "vram_total_gib": int(matched_entry["vram_per_gpu_gib"]) * eff_count,
        "evidence_tag": matched_entry["evidence_tag"],
        "evidence_status": matched_entry["evidence_status"],
        "host_ram_gib": eff_ram_gib,
        "ram_tier": ram_tier_id,
        "recommended_max_context": eff_max_ctx,
        "recommended_batch": eff_batch,
        "recommended_slots": eff_slots,
        "layer_split": per_count.get("layer_split"),
        "kv_cache": matched_entry.get("kv_cache", "q4_0"),
        "ple_mode": str(ram_tier["ple"]).upper(),
        "ple_io": ram_tier["ple_io"],
        "ple_gguf": ram_tier["ple_gguf"],
        "bf16_ple_ram_floor_gib": int(ple_floors.get("bf16_ram", 96)),
        "power_cap_w_per_gpu": matched_entry.get("power_cap_w_per_gpu"),
        "topology_ref": topo_ref,
        "recipe_path": recipe_path,
        "build_command": build_cmd,
        "build_note": matched_entry.get("build_note", ""),
        "caveats": list(matched_entry.get("caveats") or []),
        "notes": [str(per_count.get("notes", ""))] + notes if per_count.get("notes") else notes,
    }


def _fmt_ctx(tokens: int) -> str:
    return f"{tokens // 1024}K"


_SHORT_CATALOG_CAVEATS: dict[str, str] = {
    "rtx-3080-12g": "Tight 12 GiB; smaller ctx/batch",
    "rtx-4070-ti-12g": "192-bit bus (504 GB/s) BW cap",
    "rtx-4080-16g": "Tight 16 GiB vs. 24 GiB 4090",
    "rtx-3090-24g": "285 W/GPU cap (1000 W PSU)",
    "rtx-4090-24g": "BAR1-P2P + >=96 GiB BF16 PLE",
    "rtx-5070-ti-16g": "1st-boot PTX JIT; sm_120 driver",
    "rtx-5080-16g": "1st-boot PTX JIT; sm_120 driver",
    "rtx-5090-32g": "Plan PSU for 575 W/GPU TDP",
    "rtx-pro-6000-96g": "Needs >=96 GiB RAM for BF16 PLE",
}


def render_community_catalog_markdown(profiles: dict[str, Any]) -> str:
    """Render the deterministic 12-96 GB GPU catalog section from configs/agx-profiles.json."""
    skipped = profiles.get("skipped_vram_tiers") or []
    catalog = profiles.get("community_gpu_catalog") or []
    lines: list[str] = [
        CATALOG_BEGIN_MARKER,
        "### 2b. Extended Consumer & Pro GPU Quick-Start Catalog (`12–96 GB`, Skipping `8 GB`)",
        "",
        "Generated deterministically from [`configs/agx-profiles.json`](../../configs/agx-profiles.json) via `python3 tools/agx_wizard.py --render-community-recipes` (drift-checked in CI with `--check-rendered`).",
        "",
        "- **Evidence tags are strict:** only owned `1–2× RTX 3090` and `1–4× RTX 4090` configs carry `[HW-VERIFIED]`. Unowned Ampere/Ada cards are marked `[PRE-SILICON: sm_86/sm_89 ISA-Compat]` and Blackwell cards are marked `[PRE-SILICON: sm_120 PTX-JIT]` — no live hardware benchmarks are claimed for unowned GPUs.",
        "- **Unowned GPU caveat:** Unowned `[PRE-SILICON: ...]` cards carry zero live hardware benchmarks, OOM checks, or kernel occupancy measurements.",
    ]
    for tier in skipped:
        exs = ", ".join(f"`{e}`" for e in tier.get("examples") or [])
        lines.append(
            f"- **`{tier.get('vram_per_gpu_gib', 8)} GB` Cards Explicitly Skipped:** {exs}. {tier.get('reason', '')}"
        )
    lines.extend(
        [
            "",
            "| GPU Model | VRAM / Card | Arch | Evidence Tag | Recommended Counts (`--max-context`, `--batch`) | `BF16` PLE RAM Floor | Key Caveat |",
            "| :--- | ---: | :--- | :--- | :--- | ---: | :--- |",
        ]
    )
    for entry in catalog:
        per_parts: list[str] = []
        for cnt in entry["supported_counts"]:
            pc = entry["per_count"][str(cnt)]
            per_parts.append(
                f"`{cnt}×`: `{pc['recommended_slots']}×{_fmt_ctx(int(pc['recommended_max_context']))}`, `batch={pc['recommended_batch']}`"
            )
        bf16_floor = int((entry.get("ple_ram_floors_gib") or {}).get("bf16_ram", 96))
        caveat = _SHORT_CATALOG_CAVEATS.get(entry["id"]) or (entry.get("caveats") or [""])[0][:45]
        lines.append(
            f"| **`{entry['label']}`** | `{entry['vram_per_gpu_gib']} GiB` | `{entry['gpu_arch']}` | "
            f"`{entry['evidence_tag']}` | {' · '.join(per_parts)} | `{bf16_floor} GiB` | {caveat} |"
        )
    lines.extend(
        [
            "",
            "```bash",
            "# Query single-source GPU fit recommendations (skips 8 GB cards)",
            'python3 tools/agx_wizard.py --fit --gpu "RTX 5090" --count 1 --ram 96 --json',
            'python3 tools/agx_wizard.py --fit --gpu "RTX 3080 12G" --count 1 --ram 32',
            "",
            "# Regenerate community folders + this catalog table, or fail CI on drift",
            "python3 tools/agx_wizard.py --render-community-recipes",
            "python3 tools/agx_wizard.py --check-rendered",
            "```",
            CATALOG_END_MARKER,
        ]
    )
    return "\n".join(lines)


def render_community_recipes_doc(profiles: dict[str, Any], doc_path: Path = DEFAULT_COMMUNITY_DOC) -> str:
    """Inject the deterministically generated catalog block into docs/agx/COMMUNITY-RECIPES.md."""
    block = render_community_catalog_markdown(profiles)
    text = doc_path.read_text(encoding="utf-8")
    if CATALOG_BEGIN_MARKER in text and CATALOG_END_MARKER in text:
        pattern = re.compile(
            re.escape(CATALOG_BEGIN_MARKER) + r".*?" + re.escape(CATALOG_END_MARKER),
            re.DOTALL,
        )
        return pattern.sub(lambda _m: block, text, count=1)
    anchor = "\n---\n\n## 3."
    if anchor in text:
        return text.replace(anchor, f"\n\n{block}\n\n---\n\n## 3.", 1)
    return text.rstrip() + f"\n\n{block}\n"


def check_rendered_outputs(
    profiles: dict[str, Any],
    out_dir: Path = DEFAULT_COMMUNITY_DIR,
    doc_path: Path = DEFAULT_COMMUNITY_DOC,
) -> tuple[bool, list[str], int]:
    """Check that generated recipes/community/ folders and COMMUNITY-RECIPES.md have zero drift."""
    import tempfile

    drifted: list[str] = []
    checked = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        expected_paths = render_community_recipes(profiles, tmp_root)
        for exp_path in expected_paths:
            rel = exp_path.relative_to(tmp_root)
            actual_path = out_dir / rel
            checked += 1
            if not actual_path.is_file():
                drifted.append(f"MISSING: {actual_path.as_posix()}")
            elif actual_path.read_text(encoding="utf-8") != exp_path.read_text(encoding="utf-8"):
                drifted.append(f"DRIFTED: {actual_path.as_posix()}")
    if doc_path.is_file():
        checked += 1
        expected_doc = render_community_recipes_doc(profiles, doc_path)
        actual_doc = doc_path.read_text(encoding="utf-8")
        if actual_doc != expected_doc:
            drifted.append(f"DRIFTED: {doc_path.as_posix()}")
    else:
        checked += 1
        drifted.append(f"MISSING: {doc_path.as_posix()}")
    return (not drifted), drifted, checked


def verify_server(base_url: str, timeout_s: float = 30.0) -> dict[str, Any]:
    """Run live /health, /v1/models, and tool-calling check against base_url.

    Records optional proxy/routing headers (x-strata-routed-node, x-strata-route-reason,
    and optional proxy x-strata-cache-status) when present; direct server.py does not emit
    x-strata-cache-status.
    """
    base = base_url.rstrip("/")
    report: dict[str, Any] = {
        "url": base,
        "ok": False,
        "health": False,
        "models": [],
        "tool_calling": False,
        "routed_node": None,
        "route_reason": None,
        "cache_header": None,
        "errors": [],
    }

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
        report["routed_node"] = hdrs.get("x-strata-routed-node")
        report["route_reason"] = hdrs.get("x-strata-route-reason")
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


def build_list_payload(profiles: dict[str, Any]) -> dict[str, Any]:
    """Build machine- and human-readable catalog listing for --list."""
    topologies = []
    for topo_id in TOPOLOGY_ORDER:
        t = profiles["topologies"][topo_id]
        topologies.append(
            {
                "id": topo_id,
                "label": t["label"],
                "gpu_arch": t["gpu_arch"],
                "gpu_count": t["gpu_count"],
                "vram_total_gib": t["vram_total_gib"],
                "batch": t["batch"],
                "max_context": t["max_context"],
                "kv": t["kv"],
                "measurement_status": t["measurement_status"],
            }
        )
    ram_tiers = [
        {
            "id": tid,
            "label": profiles["ram_tiers"][tid]["label"],
            "ple": profiles["ram_tiers"][tid]["ple"],
            "ple_io": profiles["ram_tiers"][tid]["ple_io"],
        }
        for tid in RAM_TIER_ORDER
    ]
    named_profiles = [
        {"id": pid, "description": p.get("description", "")}
        for pid, p in profiles.get("profiles", {}).items()
    ]
    catalog = [
        {
            "id": c["id"],
            "label": c["label"],
            "gpu_arch": c["gpu_arch"],
            "vram_per_gpu_gib": c["vram_per_gpu_gib"],
            "evidence_tag": c["evidence_tag"],
            "supported_counts": c["supported_counts"],
        }
        for c in profiles.get("community_gpu_catalog") or []
    ]
    return {
        "schema": profiles.get("$schema"),
        "topologies": topologies,
        "ram_tiers": ram_tiers,
        "quants": sorted(profiles.get("quants", {}).keys()),
        "q4ks_reference_configs": list(Q4KS_REFERENCE_CONFIGS),
        "named_profiles": named_profiles,
        "community_gpu_catalog": catalog,
        "skipped_vram_tiers": profiles.get("skipped_vram_tiers") or [],
    }


def run_probe(profiles: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Non-crashing hardware probe for --probe (always returns structured report, rc=0)."""
    is_wsl = detect_wsl2()
    cuda_ver = detect_cuda()
    gcc_ver, gcc_cxx = detect_gcc()
    os_name = platform.system()

    ram_gib: float | None = None
    ram_error: str | None = None
    if args.ram_gb is not None:
        ram_gib = float(args.ram_gb)
    else:
        try:
            ram_gib = detect_ram_gib()
        except RuntimeError as exc:
            ram_error = str(exc)

    gpus: list[GpuInfo] = []
    gpu_error: str | None = None
    source = "auto"
    if args.topology:
        count_s, model_s = args.topology.split("x", 1)
        count = int(count_s)
        arch = "sm_86" if model_s == "3090" else "sm_89"
        cc = "8.6" if arch == "sm_86" else "8.9"
        name = f"NVIDIA GeForce RTX {model_s}"
        disp = bool(args.display) if (args.display or args.headless) else False
        gpus = [GpuInfo(index=i, name=name, arch=arch, vram_mib=24576, compute_cap=cc, display_active=(disp and i == 0)) for i in range(count)]
        source = "override"
    else:
        try:
            gpus = detect_gpus()
        except (RuntimeError, ValueError) as exc:
            gpu_error = str(exc)

    ram_tier_id = args.ram_tier or (select_ram_tier(ram_gib, profiles) if ram_gib is not None else None)
    classification = classify_hardware_support(gpus, profiles, ram_gib=ram_gib) if gpus else {
        "status": "no_gpus",
        "supported_curated": False,
        "reason": gpu_error or "No NVIDIA GPUs detected.",
        "recommendations": [
            "Pass --topology <1x3090|2x3090|1x4090|2x4090|3x4090|4x4090> --ram-gb <GiB> for offline config generation.",
            "Run --list to view all curated profiles and Q4_K_S reference configs.",
        ],
    }

    report: dict[str, Any] = {
        "status": classification["status"],
        "supported_curated": bool(classification.get("supported_curated")),
        "detection_source": source,
        "os_name": os_name,
        "is_wsl2": is_wsl,
        "cuda_version": cuda_ver,
        "gcc_version": gcc_ver,
        "gcc_cxx": gcc_cxx,
        "ram_gib": ram_gib,
        "ram_tier": ram_tier_id,
        "ram_error": ram_error,
        "gpus": [asdict(g) for g in gpus],
        "gpu_error": gpu_error,
        "classification": classification,
    }

    if classification.get("supported_curated"):
        topo_id, matched, notes = select_topology(gpus, profiles)
        if args.topology:
            topo_id = args.topology
        topo = profiles["topologies"][topo_id]
        eff_ram_tier = ram_tier_id or "mid-ram-64g"
        recipe_path = f"recipes/community/{topo_id}/config-{profiles['ram_tiers'][eff_ram_tier]['file_suffix']}.json"
        report.update(
            {
                "recommended_topology": topo_id,
                "matched_gpu_indices": [g.index for g in matched],
                "recommended_recipe": recipe_path,
                "cmake_command": build_cmake_command(topo, gcc_cxx=gcc_cxx),
                "serve_command": f"CUDA_DEVICE_ORDER=PCI_BUS_ID python3 terminal/serve/server.py --engine strata --port {args.port} --config {shlex.quote(recipe_path)}",
                "notes": notes,
            }
        )
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Strata-AGX hardware auto-detector, config wizard, and recipe generator.")
    ap.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES_PATH, help="Path to configs/agx-profiles.json.")
    ap.add_argument("--list", action="store_true", help="List all curated topologies, named profiles, RAM tiers, Q4_K_S reference configs, and GPU catalog.")
    ap.add_argument("--probe", action="store_true", help="Probe local GPU/RAM/CUDA/GCC environment and print hardware classification and fallback guidance (always exits 0).")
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
    ap.add_argument("--render-community-recipes", action="store_true", help="Generate recipes/community/<rig>/ folders and catalog table deterministically.")
    ap.add_argument("--check-rendered", action="store_true", help="CI drift gate verifying generated community recipes and catalog markdown match configs/agx-profiles.json.")
    ap.add_argument("--community-doc", type=Path, default=DEFAULT_COMMUNITY_DOC, help="Path to docs/agx/COMMUNITY-RECIPES.md for catalog rendering/drift check.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_COMMUNITY_DIR, help="Output directory for --render-community-recipes.")
    ap.add_argument("--fit", action="store_true", help="Recommend a 12-96 GB GPU profile from configs/agx-profiles.json (explicitly skips 8 GB).")
    ap.add_argument("--gpu", help="GPU model name or catalog id for --fit (e.g. 'RTX 5090', 'RTX 3080 12G').")
    ap.add_argument("--count", type=int, default=1, help="GPU count for --fit (default: 1).")
    ap.add_argument("--ram", type=float, help="Host RAM in GiB for --fit (alias for --ram-gb).")
    ap.add_argument("--verify-server", metavar="URL", help="Check /health, /v1/models, and tool calling on a running server.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        profiles = load_profiles(args.profiles)
        if args.list:
            listing = build_list_payload(profiles)
            if args.json:
                print(json.dumps(listing, indent=2))
            else:
                print("Strata-AGX Curated Topologies (24 GiB/GPU Verified)")
                print("=" * 64)
                for t in listing["topologies"]:
                    print(
                        f"  {t['id']:8s} | {t['label']:14s} | {t['gpu_arch']} | {t['vram_total_gib']:3d} GiB | "
                        f"{t['batch']:2d} x {t['max_context'] // 1024}K (--kv {t['kv']}) | {t['measurement_status']}"
                    )
                print("\nQ4_K_S Daily-Prod Reference Configs:")
                for ref in listing["q4ks_reference_configs"]:
                    print(f"  {ref}")
                print("\nNamed Presets:")
                for p in listing["named_profiles"]:
                    print(f"  {p['id']:30s} : {p['description']}")
                print("\nHost RAM Tiers:")
                for r in listing["ram_tiers"]:
                    print(f"  {r['id']:14s} ({r['label']:7s}) : PLE={r['ple'].upper()} --ple-io {r['ple_io']}")
                print("\nExtended GPU Catalog (12-96 GB; 8 GB skipped):")
                for c in listing["community_gpu_catalog"]:
                    print(
                        f"  {c['id']:18s} | {c['label']:18s} | {c['gpu_arch']:6s} | "
                        f"{c['vram_per_gpu_gib']:2d} GiB | {c['evidence_tag']}"
                    )
            return 0

        if args.probe:
            report = run_probe(profiles, args)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                print(f"Strata-AGX Hardware Probe ({report['detection_source']})")
                print("=" * 64)
                print(
                    f"Env      : OS={report['os_name']} WSL2={report['is_wsl2']} "
                    f"CUDA={report['cuda_version'] or 'not-found'} GCC={report['gcc_version'] or 'not-found'} ({report['gcc_cxx']})"
                )
                ram_s = f"{report['ram_gib']:.1f} GiB -> {report['ram_tier']}" if report["ram_gib"] is not None else (report["ram_error"] or "unknown")
                print(f"Host RAM : {ram_s}")
                if report["gpus"]:
                    for g in report["gpus"]:
                        print(
                            f"GPU {g['index']}    : {g['name']} ({g['arch']}, {round(g['vram_mib']/1024.0, 1)} GiB, cc={g['compute_cap'] or 'n/a'}, "
                            f"display={'yes' if g['display_active'] else 'no'})"
                        )
                else:
                    print(f"GPUs     : none detected ({report['gpu_error'] or 'nvidia-smi unavailable'})")
                print(f"Status   : {report['status']}")
                if report["supported_curated"]:
                    print(f"Topology : {report['recommended_topology']} -> {report['recommended_recipe']}")
                    print(f"Build    : {report['cmake_command']}")
                    print(f"Serve    : {report['serve_command']}")
                    for n in report.get("notes") or []:
                        print(f"NOTE     : {n}")
                else:
                    cls = report["classification"]
                    print(f"Guidance : {cls['reason']}")
                    for rec in cls.get("recommendations") or []:
                        print(f"  - {rec}")
            return 0

        if args.verify_server:
            res = verify_server(args.verify_server)
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(f"Server verification: {res['url']} -> {'PASS' if res.get('ok') else 'FAIL'}")
                print(f"  /health       : {'OK' if res['health'] else 'FAIL'}")
                print(f"  /v1/models    : {res['models']}")
                print(f"  tool_calling  : {'OK' if res['tool_calling'] else 'FAIL'}")
                if res.get("routed_node"):
                    print(f"  routed_node   : {res['routed_node']} ({res.get('route_reason') or 'routed'})")
                if res.get("cache_header"):
                    print(f"  cache_header  : {res['cache_header']}")
                for err in res["errors"]:
                    print(f"  ERROR: {err}")
            return 0 if res.get("ok") else 1

        if args.check_rendered:
            ok, drifted, checked = check_rendered_outputs(profiles, args.out_dir, args.community_doc)
            if args.json:
                print(json.dumps({"ok": ok, "checked": checked, "drifted": drifted}, indent=2))
            elif ok:
                print(f"CHECK_RENDERED: PASS ({checked} files in sync with {args.profiles.name})")
            else:
                print(f"CHECK_RENDERED: FAIL ({len(drifted)}/{checked} drifted)", file=sys.stderr)
                for item in drifted:
                    print(f"  {item}", file=sys.stderr)
            return 0 if ok else 1

        if args.fit:
            eff_ram = args.ram if args.ram is not None else args.ram_gb
            fit = resolve_catalog_fit(profiles, gpu_query=args.gpu, count=args.count, ram_gib=eff_ram)
            if args.json:
                print(json.dumps(fit, indent=2))
            elif fit["status"] == "unsupported_vram_tier":
                print(f"SKIPPED ({fit['vram_per_gpu_gib']} GB): {fit['gpu_query']}", file=sys.stderr)
                print(f"  Reason   : {fit['reason']}", file=sys.stderr)
                print(f"  Examples : {', '.join(fit['examples'])}", file=sys.stderr)
                print(f"  Supported: {fit['supported_vram_tiers_gib']} GiB/GPU", file=sys.stderr)
            else:
                print(f"Strata-AGX GPU Fit: {fit['count']}x {fit['gpu_label']} ({fit['vram_total_gib']} GiB) {fit['evidence_tag']}")
                print("=" * 68)
                print(f"Arch / KV    : {fit['gpu_arch']} | --kv {fit['kv_cache']} | split={fit['layer_split'] or 'none (single GPU)'}")
                print(f"Capacity     : {fit['recommended_slots']} x {_fmt_ctx(fit['recommended_max_context'])} (--max-context {fit['recommended_max_context']} --batch {fit['recommended_batch']})")
                print(f"Host RAM/PLE : {fit['host_ram_gib']:.1f} GiB -> {fit['ram_tier']} ({fit['ple_mode']} --ple-io {fit['ple_io']}; BF16 PLE floor: {fit['bf16_ple_ram_floor_gib']} GiB)")
                if fit["recipe_path"]:
                    print(f"Recipe       : {fit['recipe_path']}")
                print(f"Build        : {fit['build_command']}")
                for c in fit["caveats"]:
                    print(f"CAVEAT       : {c}")
                for n in fit["notes"]:
                    print(f"NOTE         : {n}")
            return 0 if fit["status"] == "ok" else 2

        if args.render_community_recipes:
            paths = render_community_recipes(profiles, args.out_dir)
            if args.out_dir.resolve() == DEFAULT_COMMUNITY_DIR.resolve() and args.community_doc.is_file():
                rendered_doc = render_community_recipes_doc(profiles, args.community_doc)
                args.community_doc.write_text(rendered_doc, encoding="utf-8", newline="\n")
                paths.append(args.community_doc)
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
            print(f"Quant    : {args.quant} | Batch={cfg['meta']['batch']} | MaxCtx={cfg['meta']['max_context'] // 1024}K")
            if args.write_config:
                print(f"Config   : wrote {args.write_config}")
            print(f"\nBuild:\n  {cmake_cmd}")
            print(f"\nServe:\n  {serve_cmd}")
            print(f"\nDocker:\n  {docker_cmd}")
            for msg in notes + warnings:
                print(f"\nNOTE: {msg}")
        return 0
    except UnsupportedHardwareError as exc:
        if args.json:
            print(json.dumps(exc.guidance, indent=2))
        else:
            print(f"Unsupported / Non-24GiB Hardware: {exc.guidance['reason']}", file=sys.stderr)
            for rec in exc.guidance.get("recommendations") or []:
                print(f"  - {rec}", file=sys.stderr)
        return 0
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
