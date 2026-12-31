#!/usr/bin/env python3
"""Fail-closed engine-log and config proof instrument for Strata-AGX serving runs.

Given a serving `config.json`, `engine.log`, optional `server.log` / `vision.log`,
and `host_profile` (`ada`, `ampere`, or `custom`), proves that:

  1. Every requested `STRATA_*` flag in `config.json["env"]` (and `vision.env`) is
     live-read in the engine or serve codebase (cross-checked against
     `terminal/data/settings-register.json`, `tools/agx/settings_agx_metadata.json`,
     C++/CUDA source readers, and Python `terminal/serve/` readers) — rejecting
     unknown, misspelled, retired, dead-alias, banned, or unwired flags.
  2. No conflicting L2 persistence policies, mutually exclusive kernel pairs,
     unpaired wide-window settings, protected-GPU wear violations, or non-zero
     `VmSwap` conditions are present.
  3. No baseline winning flags were silently dropped (when checked against a
     baseline config or host profile baseline), `captured the batch window` does
     not hit a graph-capture storm, and `PF_HANDOFF_BF16` / `DEC_HANDOFF_BF16`
     matches the selected Suite A reference provenance when supplied.
  4. `W8A8` dense weight caching is active across all expected GPUs (`4/4` on Ada,
     `2/2` on Ampere) with zero partial-miss warnings, `100%` of experts
     (`10,240/10,240` on 40L x 256E) are VRAM-resident with zero non-resident
     fallbacks, `PLE` initialized cleanly with zero `EINVAL` or CPU/disk
     fallbacks, and every requested active kernel emitted its activation banner
     without silent fallback warnings.

Exits 0 ONLY when every applicable check passes with non-empty verified evidence.
Exits 1 on any verification failure or fail-closed refusal. Standard library only.
"""
from __future__ import annotations

import argparse
import dataclasses
import difflib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Host profiles & canonical thresholds
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class HostProfileSpec:
    name: str
    expected_gpus: int
    expected_w8a8_gpus: int
    expected_experts: int
    l2_size_mib: float
    l2_max_persist_mib: float
    vram_floor_mib: int
    max_batch_captures: int
    max_graph_evictions: int
    baseline_winners: tuple[str, ...]


HOST_PROFILES: dict[str, HostProfileSpec] = {
    "ada": HostProfileSpec(
        name="ada",
        expected_gpus=4,
        expected_w8a8_gpus=4,
        expected_experts=10240,
        l2_size_mib=72.0,
        l2_max_persist_mib=49.5,
        vram_floor_mib=1200,
        max_batch_captures=1200,
        max_graph_evictions=16,
        baseline_winners=(
            "STRATA_MTP_CHAIN_WIDE",
            "STRATA_GRAPH_KEY_COLLAPSE",
            "STRATA_SPLIT_HEAD_BM64_TOPK64",
            "STRATA_GPU_SAM_TRIE",
            "STRATA_PP4_MICRO_CHUNK",
            "STRATA_PF_ASYNC_CKPT",
            "STRATA_PF_W8A8_RESERVE_MIB",
        ),
    ),
    "ampere": HostProfileSpec(
        name="ampere",
        expected_gpus=2,
        expected_w8a8_gpus=2,
        expected_experts=10240,
        l2_size_mib=6.0,
        l2_max_persist_mib=3.5,
        vram_floor_mib=900,
        max_batch_captures=200,
        max_graph_evictions=8,
        baseline_winners=(
            "STRATA_GRAPH_KEY_COLLAPSE",
            "STRATA_SPLIT_HEAD_BM64_TOPK64",
            "STRATA_GPU_SAM_TRIE",
            "STRATA_SPEC_ROW_BUDGET",
        ),
    ),
    "custom": HostProfileSpec(
        name="custom",
        expected_gpus=1,
        expected_w8a8_gpus=1,
        expected_experts=0,
        l2_size_mib=0.0,
        l2_max_persist_mib=0.0,
        vram_floor_mib=600,
        max_batch_captures=1200,
        max_graph_evictions=16,
        baseline_winners=(),
    ),
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Finding:
    severity: str  # "FAIL" | "WARN"
    code: str
    subject: str
    message: str
    remedy: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "severity": self.severity,
            "code": self.code,
            "subject": self.subject,
            "message": self.message,
        }
        if self.remedy:
            d["remedy"] = self.remedy
        return d


@dataclasses.dataclass
class VerificationReport:
    ok: bool
    host_profile: str
    counts: dict[str, Any]
    activated_levers: list[str]
    missing_levers: list[str]
    findings: list[Finding]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "host_profile": self.host_profile,
            "counts": self.counts,
            "activated_levers": self.activated_levers,
            "missing_levers": self.missing_levers,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclasses.dataclass
class ReaderIndex:
    register_active: set[str]
    register_retired: set[str]
    register_launch_env: set[str]
    metadata_dead_aliases: dict[str, str]
    cpp_readers: dict[str, list[str]]
    python_readers: dict[str, list[str]]
    vision_readers: dict[str, list[str]]
    scanned_cpp_files: int
    scanned_py_files: int

    @property
    def all_live_readers(self) -> set[str]:
        return set(self.cpp_readers) | set(self.python_readers) | set(self.vision_readers)

    @property
    def all_known_names(self) -> set[str]:
        return self.all_live_readers | self.register_active | self.register_launch_env


# ---------------------------------------------------------------------------
# Normalization & value parsing helpers
# ---------------------------------------------------------------------------

def normalize_eol(text: str) -> str:
    """Canonicalize CRLF/CR line endings to LF without altering semantics."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_text_lf(path: Path) -> str:
    raw = path.read_bytes().decode("utf-8", errors="replace")
    return normalize_eol(raw)


def env_str(env: Mapping[str, Any], *names: str) -> str | None:
    for name in names:
        if name in env and env[name] is not None:
            return str(env[name]).strip()
    return None


def is_truthy(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("", "0", "false", "off", "no", "none"):
        return False
    try:
        return float(s) != 0.0
    except ValueError:
        return True


def parse_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    s = str(val).strip()
    if not s:
        return default
    try:
        return int(s, 0)
    except ValueError:
        try:
            return int(float(s))
        except ValueError:
            return default


def parse_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    s = str(val).strip()
    if not s:
        return default
    try:
        return float(s)
    except ValueError:
        return default


def env_truthy(env: Mapping[str, Any], *names: str) -> bool:
    v = env_str(env, *names)
    return is_truthy(v)


def env_int(env: Mapping[str, Any], *names: str, default: int = 0) -> int:
    v = env_str(env, *names)
    return parse_int(v, default)


def env_float(env: Mapping[str, Any], *names: str, default: float = 0.0) -> float:
    v = env_str(env, *names)
    return parse_float(v, default)


def popcount(n: int) -> int:
    return bin(n & 0xFFFFFFFF).count("1")


def mask_indices(mask: int) -> list[int]:
    return [bit for bit in range(32) if (mask & (1 << bit)) != 0]


# ---------------------------------------------------------------------------
# Live C++ / Python reader index (cross-checks settings-register + real code)
# ---------------------------------------------------------------------------

_STRATA_NAME_RE = re.compile(r"STRATA_[A-Z0-9_]+")

# Mirrors tools/settings_register.py call patterns plus AGX env.cpp/env_prefill.hpp helpers.
_CPP_READ_RE = re.compile(
    r'(\w*(?:getenv|env\w*|\w*_env\w*|'
    r'q4_arch_flag|q4_arch_int|sub_on|sub_exact|RuntimeConfig::value)\s*\(\s*)'
    r'"(STRATA_[A-Z0-9_]+)"'
)
_CPP_SECOND_RE = re.compile(
    r'\bsub_on\s*\(\s*"STRATA_[A-Z0-9_]+"\s*,\s*"(STRATA_[A-Z0-9_]+)"'
)
_CPP_RUNTIME_CFG_RE = re.compile(
    r'\b(?:lookup|flag|number|truthy)\s*\(\s*"(STRATA_[A-Z0-9_]+)"'
)
_CPP_WRITE_FN_RE = re.compile(r"put|set_env|unset|setenv", re.I)

_PY_READ_HINTS = (
    "environ",
    "getenv",
    "_env_first",
    "_env_lookup",
    "_vis_env",
    "_nvme_env_",
    "_truthy",
    "_parse_",
    "_timeout_env",
    "_engine_nvme_flag",
    "cfg_env",
    "src_env",
    "src.get(",
    "env.get(",
    "env[",
    "setdefault(",
)

_CPP_SCAN_DIRS = (
    "engine/src",
    "engine/include",
    "engine/metal/src",
    "engine/sycl/src",
    "engine/sycl/include",
)
_VISION_SCAN_DIRS = ("terminal/tools/vision",)
_PY_SCAN_DIRS = ("terminal/serve",)
_SKIP_DIR_NAMES = {"node_modules", "__pycache__", ".git", "third_party", "tests", "test"}


def _is_test_file(rel_posix: str) -> bool:
    base = os.path.basename(rel_posix).lower()
    if base.startswith("test_") or base.endswith(("_test.py", "_test.cpp", "_test.cu", "_parity.cpp", "_parity.cu")):
        return True
    parts = set(rel_posix.lower().split("/"))
    return bool(parts & {"tests", "test"})


def _scan_cpp_dir(root: Path, rel_dirs: Sequence[str]) -> tuple[dict[str, list[str]], int]:
    readers: dict[str, list[str]] = {}
    file_count = 0
    for rel_dir in rel_dirs:
        base = root / rel_dir
        if not base.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIR_NAMES)
            for fn in sorted(filenames):
                if not fn.endswith((".cpp", ".hpp", ".cu", ".cuh", ".c", ".h", ".cc", ".mm", ".inl", ".inc")):
                    continue
                p = Path(dirpath) / fn
                rel = p.relative_to(root).as_posix()
                file_count += 1
                text = read_text_lf(p)
                if "STRATA_" not in text:
                    continue
                is_rt_cfg = rel == "engine/include/strata/program/runtime_config.hpp"
                for lineno, line in enumerate(text.split("\n"), 1):
                    if "STRATA_" not in line:
                        continue
                    stripped = line.lstrip()
                    if stripped.startswith("//"):
                        continue
                    for m in _CPP_READ_RE.finditer(line):
                        fn_call, name = m.group(1), m.group(2)
                        if _CPP_WRITE_FN_RE.search(fn_call):
                            continue
                        readers.setdefault(name, []).append(f"{rel}:{lineno}")
                    for m in _CPP_SECOND_RE.finditer(line):
                        readers.setdefault(m.group(1), []).append(f"{rel}:{lineno}")
                    if is_rt_cfg:
                        for m in _CPP_RUNTIME_CFG_RE.finditer(line):
                            readers.setdefault(m.group(1), []).append(f"{rel}:{lineno}")
    return readers, file_count


def _scan_py_dir(root: Path, rel_dirs: Sequence[str]) -> tuple[dict[str, list[str]], int]:
    readers: dict[str, list[str]] = {}
    file_count = 0
    for rel_dir in rel_dirs:
        base = root / rel_dir
        if not base.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIR_NAMES)
            for fn in sorted(filenames):
                if not fn.endswith(".py"):
                    continue
                p = Path(dirpath) / fn
                rel = p.relative_to(root).as_posix()
                if _is_test_file(rel):
                    continue
                file_count += 1
                text = read_text_lf(p)
                if "STRATA_" not in text:
                    continue
                lines = text.split("\n")
                for idx, line in enumerate(lines):
                    if "STRATA_" not in line:
                        continue
                    stripped = line.strip()
                    if stripped.startswith("#"):
                        continue
                    # Include immediate previous/next line for multi-line env tuples/calls.
                    window = line
                    if idx > 0:
                        window = lines[idx - 1] + "\n" + window
                    if idx + 1 < len(lines):
                        window = window + "\n" + lines[idx + 1]
                    if any(h in window for h in _PY_READ_HINTS) or (
                        stripped.startswith(('"STRATA_', "'STRATA_")) and stripped.endswith((",", '",', "',"))
                    ):
                        for name in _STRATA_NAME_RE.findall(line):
                            readers.setdefault(name, []).append(f"{rel}:{idx + 1}")
    return readers, file_count


def build_reader_index(
    repo_root: Path,
    *,
    settings_register_path: Path | None = None,
    metadata_path: Path | None = None,
) -> ReaderIndex:
    reg_path = settings_register_path or (repo_root / "terminal" / "data" / "settings-register.json")
    meta_path = metadata_path or (repo_root / "tools" / "agx" / "settings_agx_metadata.json")

    register_active: set[str] = set()
    register_retired: set[str] = set()
    register_launch_env: set[str] = set()
    if reg_path.is_file():
        reg_doc = json.loads(read_text_lf(reg_path))
        for entry in reg_doc.get("settings") or ():
            if not isinstance(entry, dict) or not entry.get("name"):
                continue
            name = str(entry["name"])
            if str(entry.get("status") or "").lower() == "retired":
                register_retired.add(name)
            else:
                register_active.add(name)
        for entry in reg_doc.get("launch_settings") or ():
            if isinstance(entry, dict) and entry.get("kind") == "env" and entry.get("name"):
                for nm in _STRATA_NAME_RE.findall(str(entry["name"])):
                    register_launch_env.add(nm)

    metadata_dead_aliases: dict[str, str] = {}
    if meta_path.is_file():
        meta_doc = json.loads(read_text_lf(meta_path))
        for name, info in (meta_doc.get("entries") or {}).items():
            if not isinstance(info, dict):
                continue
            note = str(info.get("note") or "")
            low = note.lower()
            if "not read directly by env.cpp" in low or "legacy metadata alias" in low or "superseded by" in low:
                metadata_dead_aliases[str(name)] = note

    cpp_readers, n_cpp = _scan_cpp_dir(repo_root, _CPP_SCAN_DIRS)
    vision_readers, n_vis = _scan_cpp_dir(repo_root, _VISION_SCAN_DIRS)
    py_readers, n_py = _scan_py_dir(repo_root, _PY_SCAN_DIRS)

    return ReaderIndex(
        register_active=register_active,
        register_retired=register_retired,
        register_launch_env=register_launch_env,
        metadata_dead_aliases=metadata_dead_aliases,
        cpp_readers=cpp_readers,
        python_readers=py_readers,
        vision_readers=vision_readers,
        scanned_cpp_files=n_cpp + n_vis,
        scanned_py_files=n_py,
    )


# ---------------------------------------------------------------------------
# Known dead aliases, banned flags, unwired standalone flags, allowed non-STRATA env
# ---------------------------------------------------------------------------

KNOWN_DEAD_ALIASES: dict[str, str] = {
    "STRATA_SPLIT_HEAD_ZERO_DRAM": "Use STRATA_SPLIT_HEAD_BM64_TOPK64=1 (and STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK=1).",
    "STRATA_ZERO_DRAM_TOP64": "Use STRATA_SPLIT_HEAD_BM64_TOPK64=1 (and STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK=1).",
    "STRATA_VISION_TOWER": "No longer read by strata-vision; remove from config.",
}

PERMANENTLY_BANNED_FLAGS: dict[str, str] = {
    "STRATA_GDN_PARK_FP8": "Permanently banned (outlier-row needle erasure); use lossless/BF16+LZ4 parking.",
    "CUDA_LAUNCH_BLOCKING": "Deadlocks verify windows until watchdog kills engine; unset CUDA_LAUNCH_BLOCKING.",
}

# Flags currently verified only in standalone unit/microbench modules (not yet wired into live dispatch).
# Note: STRATA_SM86_GREEN_CTX, STRATA_SM86_PF_HANDOFF_WC, and STRATA_MOE_W64_TRIPLE_PIPE are live-wired.
UNWIRED_STANDALONE_FLAGS: dict[str, str] = {}

_UNWIRED_TRIPLE_PIPE_RE = re.compile(r"^STRATA_[A-Z0-9_]*TRIPLE_PIPE$")
_WIRED_TRIPLE_PIPE_FLAGS: frozenset[str] = frozenset({"STRATA_MOE_W64_PIPE_OVERLAP", "STRATA_MOE_W64_TRIPLE_PIPE"})

_EXPLICIT_SINGLE_L2_FLAGS: frozenset[str] = frozenset(
    {"STRATA_L2_PERSIST_MIB", "STRATA_SM86_L2_PERSIST_MIB"}
)
_EXPLICIT_PIECED_DMA_CE_FLAGS: frozenset[str] = frozenset({"STRATA_PF_P2P_PIECED_DMA_CE"})

_ALLOWED_NON_STRATA_ENV_PREFIXES = (
    "CUDA_",
    "HIP_",
    "HSA_",
    "ROCR_",
    "GPU_",
    "OMP_",
    "OPENBLAS_",
    "MKL_",
    "MALLOC_",
    "PYTHON",
    "HF_",
    "TORCH_",
    "NCCL_",
    "LC_",
)
_ALLOWED_NON_STRATA_ENV_EXACT = {
    "PATH",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "DYLD_LIBRARY_PATH",
    "JEMALLOC_CONF",
    "GLIBC_TUNABLES",
    "TMP",
    "TEMP",
    "TMPDIR",
    "TZ",
    "HOME",
    "USERPROFILE",
    "SSL_CERT_FILE",
}


# ---------------------------------------------------------------------------
# Per-lever engine/server/vision log banner specifications
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class LeverSpec:
    name: str
    trigger_flags: tuple[str, ...]
    # Regexes proving activation on silicon (any one match suffices).
    active_patterns: tuple[re.Pattern[str], ...]
    # Regexes proving silent fallback / decline / failure (any match fails).
    fallback_patterns: tuple[re.Pattern[str], ...] = ()
    # Optional numeric threshold: when True, triggers only if value >= min_value (or > 0 when min_value == 0).
    require_positive_int: bool = False
    min_value: float = 0.0
    # Log sources to search: subset of ("engine", "server", "vision").
    sources: tuple[str, ...] = ("engine",)


def _rx(pat: str) -> re.Pattern[str]:
    return re.compile(pat, re.IGNORECASE)


LEVER_SPECS: tuple[LeverSpec, ...] = (
    # --- LM Head: BM=64 Zero-DRAM & TP2/TP3/TP4 ---
    LeverSpec(
        name="BM64_ZERO_DRAM",
        trigger_flags=("STRATA_SPLIT_HEAD_BM64_TOPK64",),
        active_patterns=(
            _rx(r"\[strata-agx\]\s*split_head_bm64:\s*active"),
            _rx(r"strata-agx:\s*split_head_bm64:\s*active"),
            _rx(r"\[strata-agx\]\s*bm64:\s*active"),
            # When TP4 is also enabled, TP4 takes precedence over single-GPU BM64.
            _rx(r"strata-agx:\s*STRATA_SPLIT_HEAD_TP4=1:\s*[2-4]-way\s+vocab-sharded\s+head"),
        ),
        fallback_patterns=(
            _rx(r"split_head_bm64.*(?:failed|declined|fallback|inactive)"),
        ),
    ),
    LeverSpec(
        name="TP_SHARDED_HEAD",
        trigger_flags=("STRATA_SPLIT_HEAD_TP4",),
        active_patterns=(
            _rx(r"strata-agx:\s*STRATA_SPLIT_HEAD_TP4=1:\s*[2-4]-way\s+vocab-sharded\s+head"),
        ),
        fallback_patterns=(
            _rx(r"strata-agx:\s*STRATA_SPLIT_HEAD_TP4=1\s+(?:declined|allocation\s+failed)"),
        ),
    ),
    # --- MoE Decode & Prefill: 4CTA, kscalar v2, Marlin ---
    LeverSpec(
        name="W64_TC_4CTA",
        trigger_flags=("STRATA_SM86_W64_EXACT_4CTA",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*moe_w64_4cta:\s*active"),
            _rx(r"STRATA_SM86_W64_EXACT_4CTA\s*=\s*[12].*active"),
        ),
        fallback_patterns=(
            _rx(r"moe_w64_4cta.*(?:failed|declined|fallback|skipped)"),
        ),
    ),
    LeverSpec(
        name="KSCALAR_V2_PREFILL",
        trigger_flags=("STRATA_PF_MOE_I8_2CTA", "STRATA_PF_MOE_HYBRID_DISPATCH"),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*moe_kscalar_v2:\s*active"),
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*moe_kscalar_v3:\s*active"),
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*kscalar.*active"),
        ),
        fallback_patterns=(
            _rx(r"moe_kscalar_v2.*(?:failed|declined|fallback|skipped)"),
        ),
    ),
    LeverSpec(
        name="KSCALAR_V3_PREFILL",
        trigger_flags=("STRATA_PF_MOE_KSCALAR_V3",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*moe_kscalar_v3:\s*active"),
        ),
        fallback_patterns=(
            _rx(r"moe_kscalar_v3.*(?:failed|declined|fallback|skipped)"),
        ),
    ),
    LeverSpec(
        name="MOE_SH9_W32",
        trigger_flags=("STRATA_MOE_SH9_W32",),
        require_positive_int=True,
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*moe_sh9_w32:\s*active"),
        ),
    ),
    LeverSpec(
        name="ROUTER_FUSED_WIDE",
        trigger_flags=("STRATA_ROUTER_FUSED_WIDE",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*router_fused_wide:\s*active"),
        ),
    ),
    LeverSpec(
        name="DENSE_Q6K_NOSPILL",
        trigger_flags=("STRATA_DENSE_Q6K_NOSPILL",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*dense_q6k_exact_nospill:\s*active"),
        ),
    ),
    LeverSpec(
        name="T32_DENSE_2CTA",
        trigger_flags=("STRATA_T32_DENSE_2CTA",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*t32_dense_2cta:\s*active"),
        ),
    ),
    LeverSpec(
        name="MARLIN_M1_SPLITK2",
        trigger_flags=("STRATA_MARLIN_M1_SPLITK2",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*marlin_m1_splitk2:\s*active"),
        ),
    ),
    LeverSpec(
        name="MOE_W64_PIPE_OVERLAP",
        trigger_flags=("STRATA_MOE_W64_PIPE_OVERLAP", "STRATA_MOE_W64_TRIPLE_PIPE"),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:moe_w64_(?:pipe_overlap|triple_pipe):\s*active|STRATA_MOE_W64_(?:PIPE_OVERLAP|TRIPLE_PIPE)=1\s+active)"),
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*moe_w64_4cta:\s*active[^\n]*\btp=1\b"),
        ),
    ),
    LeverSpec(
        name="MARLIN_REPACK",
        trigger_flags=("STRATA_MARLIN_REPACK",),
        active_patterns=(
            _rx(r"STRATA_MARLIN_REPACK=1:\s*[1-9]\d*\s+of\s+\d+\s+layers\s+planned"),
            _rx(r"STRATA_MARLIN_REPACK:\s*CUDA\d+:\s*repacked\s+[1-9]\d*\s+slots"),
        ),
        fallback_patterns=(
            _rx(r"WARNING:\s*STRATA_MARLIN_REPACK\s+is\s+off\s+for\s+this\s+start"),
            _rx(r"sealed\s+Marlin\s+(?:dispatch\s+failed|layer\s+\d+.*aborting|prefill\s+layer.*aborting)"),
        ),
    ),
    # --- QSA & GDN ---
    LeverSpec(
        name="PF_QSA_GATE_EPILOGUE",
        trigger_flags=("STRATA_PF_QSA_GATE_EPILOGUE",),
        active_patterns=(
            _rx(r"strata-agx\s+prefill:\s*QSA\s+attention-gate.*epilogue\s+fusion\s+active"),
        ),
    ),
    LeverSpec(
        name="DEC_QSA_GATE_EPILOGUE",
        trigger_flags=("STRATA_DEC_QSA_GATE_EPILOGUE",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*qsa_dec_gate_epilogue:\s*active"),
        ),
        fallback_patterns=(
            _rx(r"qsa_dec_gate_epilogue.*(?:declined|fallback|skipped|disabled)"),
        ),
    ),
    LeverSpec(
        name="QSA_ZS_PF_TILED",
        trigger_flags=("STRATA_QSA_ZS_PF_TILED",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*qsa_zs_pf_tiled:\s*active"),
        ),
        fallback_patterns=(
            _rx(r"qsa_zs_pf_tiled.*(?:declined|fallback|skipped|disabled)"),
        ),
    ),
    LeverSpec(
        name="QSA_COARSE_S4",
        trigger_flags=("STRATA_QSA_COARSE_S4",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*qsa_coarse_s4:\s*active"),
        ),
        fallback_patterns=(
            _rx(r"qsa_coarse_s4.*(?:declined|fallback|skipped|disabled)"),
        ),
    ),
    LeverSpec(
        name="COMMIT_QSA_CHUNK16",
        trigger_flags=("STRATA_COMMIT_QSA_CHUNK16",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*commit_qsa_chunk16:\s*active"),
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*fuse_commit_mega:\s*active"),
        ),
    ),
    LeverSpec(
        name="DEC_QSA_BATCH_APPEND",
        trigger_flags=("STRATA_DEC_QSA_BATCH_APPEND",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*dec_qsa_batch_append:\s*active"),
        ),
    ),
    LeverSpec(
        name="GDN_FUSE_QK",
        trigger_flags=("STRATA_GDN_FUSE_QK",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*gdn_fuse_qk:\s*active"),
        ),
        fallback_patterns=(
            _rx(r"gdn_fuse_qk.*(?:declined|fallback|skipped|disabled)"),
        ),
    ),
    LeverSpec(
        name="PF_HC_DOWN_SILU_BF16",
        trigger_flags=("STRATA_PF_HC_DOWN_SILU_BF16",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*pf_hc_down_silu_bf16:\s*active"),
        ),
    ),
    # --- Green Contexts ---
    LeverSpec(
        name="GREEN_CTX",
        trigger_flags=("STRATA_GREEN_PREFILL_SMS",),
        require_positive_int=True,
        active_patterns=(
            _rx(r"strata-agx\s+batch:\s*multi-stage\s+disjoint\s+CUDA\s+Green\s+Contexts\s+active"),
            _rx(r"strata\s+batch:\s*G2\s+disjoint\s+CUDA\s+Green\s+Contexts\s+active"),
        ),
        fallback_patterns=(
            _rx(r"STRATA_GREEN_PREFILL_SMS=\d+\s+ignored"),
            _rx(r"(?:multi-stage\s+CUDA\s+|G2\s+)Green\s+Contexts?\s+unavailable"),
            _rx(r"Green\s+Context\s+prefill\s+stream\s+create\s+failed"),
        ),
    ),
    # --- Park Ring & Vision ---
    LeverSpec(
        name="PARK_RING",
        trigger_flags=("STRATA_PARK_PER_DEVICE_RING",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*park_ring:\s*armed"),
        ),
        fallback_patterns=(
            _rx(r"park_ring:\s*(?:skipped|disabled|inactive|fallback|failed)"),
        ),
    ),
    LeverSpec(
        name="VISION_TEX_HW",
        trigger_flags=("STRATA_VISION_TEX_HW",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*vision_tex_hw:\s*active"),
        ),
        fallback_patterns=(
            _rx(r"vision_tex_hw.*(?:failed|disabled|fallback|unavailable)"),
        ),
        sources=("engine", "server", "vision"),
    ),
    LeverSpec(
        name="VIT_FP8_TC",
        trigger_flags=("STRATA_VIT_FP8_TC",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*vit_fp8_tc:\s*active"),
        ),
        fallback_patterns=(
            _rx(r"vit_fp8_tc.*(?:failed|disabled|fallback|unavailable)"),
        ),
        sources=("engine", "server", "vision"),
    ),
    LeverSpec(
        name="VIT_FA2_HD72",
        trigger_flags=("STRATA_VIT_FA2_HD72",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*vit_fa2_hd72:\s*active"),
        ),
        fallback_patterns=(
            _rx(r"vit_fa2_hd72\s+launch\s+failed"),
        ),
        sources=("engine", "server", "vision"),
    ),
    # --- MTP / SAM / Speculative ---
    LeverSpec(
        name="GROUP_DIST_MTP",
        trigger_flags=("STRATA_GROUP_DIST_MTP", "STRATA_GROUP_DISTRIBUTED_MTP", "STRATA_GROUP_DIST_MTP_POOLS"),
        active_patterns=(
            _rx(r"strata-agx\s+mtp:\s*\d+-pool.*group-distributed\s+MTP\s+active"),
        ),
        fallback_patterns=(
            _rx(r"strata-agx\s+mtp:\s*STRATA_GROUP_DIST_MTP=\d+\s+(?:fail-closed\s+)?fallback"),
            _rx(r"strata-agx\s+mtp:\s*group-distributed\s+MTP\s+fallback"),
        ),
    ),
    LeverSpec(
        name="GPU_SAM_TRIE",
        trigger_flags=("STRATA_GPU_SAM_TRIE",),
        active_patterns=(
            _rx(r"strata-agx\s+gpu-sam:\s*STRATA_GPU_SAM_TRIE=1\s+active\s+on\s+CUDA\d+"),
        ),
        fallback_patterns=(
            _rx(r"strata-agx\s+gpu-sam:\s*STRATA_GPU_SAM_TRIE=1\s+(?:init\s+failed|skipped\s+on\s+CUDA)"),
        ),
    ),
    LeverSpec(
        name="MTP_MERGED_CATCHUP_DRAFT",
        trigger_flags=("STRATA_MTP_MERGED_CATCHUP_DRAFT",),
        active_patterns=(
            _rx(r"strata-agx\s+mtp:\s*STRATA_MTP_MERGED_CATCHUP_DRAFT=1\s+active\s+on\s+CUDA\d+"),
        ),
    ),
    # --- Prefill / Handoff / Pipeline / L2 / Memory ---
    LeverSpec(
        name="PP4_MICRO_CHUNK",
        trigger_flags=("STRATA_PP4_MICRO_CHUNK",),
        active_patterns=(
            _rx(r"strata-agx\s+prefill:\s*PP4\s+micro-chunk\s+active"),
        ),
    ),
    LeverSpec(
        name="PF_ASYNC_CKPT",
        trigger_flags=("STRATA_PF_ASYNC_CKPT",),
        active_patterns=(
            _rx(r"strata-agx\s+prefill:\s*async\s+stage\s+checkpoints\s+active"),
        ),
    ),
    LeverSpec(
        name="PF_P2P_DIRECT",
        trigger_flags=("STRATA_PF_P2P_DIRECT",),
        active_patterns=(
            _rx(r"strata-agx\s+prefill:\s*BAR1-P2P\s+(?:zero-copy\s+direct\s+push|async\s+side-stream\s+direct-store.*)\s+active"),
        ),
        fallback_patterns=(
            _rx(r"strata-agx\s+prefill:\s*0-ULP\s+FP32\s+BAR1-P2P\s+skipped"),
        ),
    ),
    LeverSpec(
        name="PF_FUSE_RMS_Q8",
        trigger_flags=("STRATA_PF_FUSE_RMS_Q8",),
        active_patterns=(
            _rx(r"strata-agx\s+prefill:\s*producer-fused\s+HC-Mix\s*->\s*Q8_1\s+active"),
        ),
    ),
    LeverSpec(
        name="PF_CUDA_GRAPH",
        trigger_flags=("STRATA_PF_CUDA_GRAPH",),
        active_patterns=(
            _rx(r"strata-agx\s+prefill:\s*CUDA-Graph\s+micro-chunk\s+capture\s+active"),
        ),
        fallback_patterns=(
            _rx(r"strata-agx\s+prefill-graph:\s*(?:VRAM\s+guard\s+fail-closed\s+eager|begin_capture\s+fallback|capture\s+failed)"),
        ),
    ),
    LeverSpec(
        name="PF_W8I8_KGRP_CACHE",
        trigger_flags=("STRATA_PF_W8I8_KGRP_CACHE_MIB",),
        require_positive_int=True,
        active_patterns=(
            _rx(r"strata-agx\s+prefill:\s*persistent\s+W8I8\s+K_GRP=32\s+dense\s+weight\s+cache\s+active"),
        ),
    ),
    LeverSpec(
        name="L2_PERSIST_AD102",
        trigger_flags=("STRATA_L2_PERSIST_MIB",),
        require_positive_int=True,
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*ad102[_-]l2:\s*armed\s+on\s+dev=\d+"),
            _rx(r"strata-agx\s+l2-arbiter:\s*(?:armed|adopted\s+limit)\s+on\s+dev=\d+"),
        ),
        fallback_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*ad102[_-]l2:\s*(?:skipped|unsupported)"),
            _rx(r"strata-agx\s+l2-arbiter:\s*(?:skipped\s+on\s+dev=\d+|cudaDeviceSetLimit[^\n]*skipped)"),
        ),
    ),
    LeverSpec(
        name="L2_PERSIST_SM86",
        trigger_flags=("STRATA_SM86_L2_PERSIST_MIB",),
        require_positive_int=True,
        active_patterns=(
            _rx(r"strata-agx\s+l2:\s*persisting\s+L2\s+armed\s+on\s+dev=\d+"),
            _rx(r"strata-agx\s+l2-arbiter:\s*(?:armed|adopted\s+limit)\s+on\s+dev=\d+"),
        ),
        fallback_patterns=(
            _rx(r"strata-agx\s+l2:\s*(?:STRATA_SM86_L2_PERSIST_MIB=.*skipped|cudaDeviceSetLimit.*unsupported)"),
            _rx(r"strata-agx\s+l2-arbiter:\s*(?:skipped\s+on\s+dev=\d+|cudaDeviceSetLimit[^\n]*skipped)"),
        ),
    ),
    LeverSpec(
        name="L2_MTP_DENSE_PIN",
        trigger_flags=("STRATA_L2_MTP_DENSE_PIN",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*l2_mtp_dense_pin:\s*active[^\n]*missProp=Normal"),
        ),
        fallback_patterns=(
            _rx(r"strata-agx\s+l2-arbiter:\s*(?:skipped\s+on\s+dev=\d+|cudaDeviceSetLimit[^\n]*skipped)"),
            _rx(r"l2_mtp_dense_pin.*(?:skipped|declined|failed|missProp=Streaming)"),
        ),
    ),
    LeverSpec(
        name="PLE_EARLY_STAGE",
        trigger_flags=("STRATA_PLE_EARLY_STAGE",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*ple_early_stage:\s*active"),
        ),
    ),
    LeverSpec(
        name="DEC_P2P_DIRECT",
        trigger_flags=("STRATA_DEC_P2P_DIRECT",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*dec_p2p_direct:\s*active"),
        ),
        fallback_patterns=(
            _rx(r"dec_p2p_direct.*(?:declined|fallback|skipped|disabled)"),
        ),
    ),
    LeverSpec(
        name="DEC_HANDOFF_FP32_FUSED",
        trigger_flags=("STRATA_DEC_HANDOFF_FP32_FUSED",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*dec_handoff_fp32_fused:\s*active"),
        ),
    ),
    LeverSpec(
        name="L2_EVICT_LAST_HOT",
        trigger_flags=("STRATA_L2_EVICT_LAST_HOT",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*l2_evict_last_hot:\s*active"),
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*ad102[_-]l2:\s*armed\s+on\s+dev=\d+[^\n]*evict_last_hot=1"),
        ),
    ),
    LeverSpec(
        name="MROPE_DECOUPLED",
        trigger_flags=("STRATA_MROPE_DECOUPLED_PREFILL",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*mrope_decoupled:\s*active"),
        ),
    ),
    LeverSpec(
        name="CONTIG_SNAPSHOT_CLONE",
        trigger_flags=("STRATA_CONTIG_SNAPSHOT_CLONE",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*contig_snapshot_clone:\s*active"),
        ),
    ),
    LeverSpec(
        name="DC_DIRECT_WRITE",
        trigger_flags=("STRATA_DC_DIRECT_WRITE",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*dc_direct_write:\s*active"),
        ),
    ),
    LeverSpec(
        name="GRAPH_KEY_COLLAPSE",
        trigger_flags=("STRATA_GRAPH_KEY_COLLAPSE", "STRATA_GRAPH_COLLAPSE"),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*graph_key_collapse:\s*active"),
        ),
    ),
    LeverSpec(
        name="MTP_24_SPARSE",
        trigger_flags=("STRATA_MTP_24_SPARSE",),
        require_positive_int=True,
        active_patterns=(
            _rx(r"\[[a-z0-9_-]*mtp24\]\s*(?:registered\s+'|calib-collector\s+armed\s+')"),
        ),
        fallback_patterns=(
            _rx(r"\[[a-z0-9_-]*mtp24\]\s*WARNING:.*(?:collector\s+disabled|falling\s+back\s+to\s+magnitude\s+2:4)"),
        ),
    ),
    LeverSpec(
        name="VRAM_INTEGRITY_CANARY",
        trigger_flags=("STRATA_VRAM_INTEGRITY_CANARY",),
        active_patterns=(
            _rx(r"strata-agx\s+vram-canary:\s*GPU\d+.*armed:"),
        ),
        fallback_patterns=(
            _rx(r"CRITICAL\s+strata-agx\s+vram-canary:\s*(?:SILENT\s+BITFLIP\s+DETECTED|CONFIRMED\s+VRAM\s+CORRUPTION)"),
        ),
    ),
    LeverSpec(
        name="SHM_TOKEN_RING",
        trigger_flags=("STRATA_SHM_TOKEN_RING",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*shm_token_ring:\s*active"),
            _rx(r"\[strata-agx\]\s*server-env:.*STRATA_SHM_TOKEN_RING"),
        ),
        fallback_patterns=(
            _rx(r"strata-agx\s+shm_token_ring:\s*disabled/fallback"),
        ),
        sources=("engine", "server"),
    ),
    # --- Prefill Chunking & L39 Skip ---
    LeverSpec(
        name="PF_SKIP_UNREAD_L39",
        trigger_flags=("STRATA_PF_SKIP_UNREAD_L39",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*pf_skip_unread_l39:\s*active"),
        ),
    ),
    LeverSpec(
        name="PP4_RAMP_CHUNKS",
        trigger_flags=("STRATA_PP4_RAMP_CHUNKS",),
        require_positive_int=True,
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*pp4_ramp_chunks:\s*active"),
        ),
    ),
    LeverSpec(
        name="PREFILL_TAIL_BALANCE",
        trigger_flags=("STRATA_PREFILL_TAIL_BALANCE",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*prefill_tail_balance:\s*active"),
        ),
    ),
    # --- Wide Speculative Cascade, SAM Dual-Tree, MoE Truncation, Deferred EOS ---
    LeverSpec(
        name="GPU_SAM_ARCTIC_SHARED",
        trigger_flags=("STRATA_GPU_SAM_ARCTIC_SHARED",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*gpu_sam_arctic_shared:\s*active"),
            _rx(r"strata-agx\s+gpu-sam:[^\n]*(?:arctic|shared_corpus)"),
        ),
    ),
    LeverSpec(
        name="MTP_SAM_DIRECT_HANDOFF",
        trigger_flags=("STRATA_MTP_SAM_DIRECT_HANDOFF",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*mtp_sam_direct_handoff:\s*active"),
        ),
    ),
    LeverSpec(
        name="JETSPEC_BUDGET",
        trigger_flags=("STRATA_JETSPEC_BUDGET",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*jetspec_budget:\s*active"),
        ),
    ),
    LeverSpec(
        name="VERIFY_MOE_TRUNC_TAU",
        trigger_flags=("STRATA_VERIFY_MOE_TRUNC_TAU",),
        require_positive_int=True,
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*verify_moe_trunc:\s*active"),
        ),
    ),
    LeverSpec(
        name="MTP_REUSE_QSA_INDEX",
        trigger_flags=("STRATA_MTP_REUSE_QSA_INDEX",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*mtp_reuse_qsa_index:\s*active"),
        ),
    ),
    LeverSpec(
        name="DEFERRED_GPU_EOS",
        trigger_flags=("STRATA_DEFERRED_GPU_EOS",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:deferred_gpu_eos:\s*active|STRATA_DEFERRED_GPU_EOS=1\s+active)"),
        ),
    ),
    LeverSpec(
        name="MTP_FULL_CHAIN_GRAPH",
        trigger_flags=("STRATA_MTP_FULL_CHAIN_GRAPH",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:mtp_full_chain_graph:\s*active|STRATA_MTP_FULL_CHAIN_GRAPH=1\s+active)"),
        ),
    ),
    LeverSpec(
        name="TOKEN_TREE_ISO2",
        trigger_flags=("STRATA_TOKEN_TREE_ISO2",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:token_tree_iso2:\s*active|STRATA_TOKEN_TREE_ISO2=1\s+active)"),
        ),
    ),
    # --- Direct BAR1 W32 Handoff & PLE History Rewind ---
    LeverSpec(
        name="DEC_P2P_DIRECT_W32",
        trigger_flags=("STRATA_DEC_P2P_DIRECT_W32",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:dec_p2p_direct(?:_w32)?:\s*active|STRATA_DEC_P2P_DIRECT_W32=1\s+active)"),
        ),
        fallback_patterns=(
            _rx(r"dec_p2p_direct_w32.*(?:declined|fallback|skipped|disabled)"),
        ),
    ),
    LeverSpec(
        name="PLE_HISTORY_REWIND",
        trigger_flags=("STRATA_PLE_HISTORY_REWIND",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:ple_history_rewind:\s*active|STRATA_PLE_HISTORY_REWIND=1\s+active)"),
        ),
        fallback_patterns=(
            _rx(r"ple_history_rewind.*(?:declined|fallback|skipped|disabled)"),
        ),
    ),
    # --- Trunk Prefill/Decode Fusions & Commit Mega-Kernel ---
    LeverSpec(
        name="PF_MHC_RMSNORM_REORDER",
        trigger_flags=("STRATA_PF_MHC_RMSNORM_REORDER",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:pf_mhc_rmsnorm_reorder:\s*active|STRATA_PF_MHC_RMSNORM_REORDER=1\s+active)"),
        ),
    ),
    LeverSpec(
        name="GDN_Y_F16_NORM_I8",
        trigger_flags=("STRATA_GDN_Y_F16_NORM_I8",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:gdn_y_f16_norm_i8:\s*active|STRATA_GDN_Y_F16_NORM_I8=1\s+active)"),
        ),
    ),
    LeverSpec(
        name="PF_PRODUCER_EPILOGUE_I8",
        trigger_flags=("STRATA_PF_PRODUCER_EPILOGUE_I8",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:pf_producer_epilogue_i8:\s*active|STRATA_PF_PRODUCER_EPILOGUE_I8=1\s+active)"),
        ),
    ),
    LeverSpec(
        name="QSA_DEC_Q4_VEC128",
        trigger_flags=("STRATA_QSA_DEC_Q4_VEC128",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:qsa_dec_q4_vec128:\s*active|STRATA_QSA_DEC_Q4_VEC128=1\s+active)"),
        ),
    ),
    LeverSpec(
        name="QSA_FUSE_POST_QKV",
        trigger_flags=("STRATA_QSA_FUSE_POST_QKV",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:qsa_fuse_post_qkv:\s*active|STRATA_QSA_FUSE_POST_QKV=1\s+active)"),
        ),
    ),
    LeverSpec(
        name="QSA_WORKSTEAL_T32",
        trigger_flags=("STRATA_QSA_WORKSTEAL_T32",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:qsa_worksteal_t32:\s*active|STRATA_QSA_WORKSTEAL_T32=1\s+active)"),
        ),
    ),
    LeverSpec(
        name="GDN_GROUPS_W64_CS",
        trigger_flags=("STRATA_GDN_GROUPS_W64_CS",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:gdn_groups_w64_cs:\s*active|STRATA_GDN_GROUPS_W64_CS=1\s+active)"),
        ),
    ),
    LeverSpec(
        name="HC_SOA128_WIDE",
        trigger_flags=("STRATA_HC_SOA128_WIDE",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:hc_soa128_wide:\s*active|STRATA_HC_SOA128_WIDE=1\s+active)"),
        ),
    ),
    LeverSpec(
        name="FUSE_COMMIT_MEGA",
        trigger_flags=("STRATA_FUSE_COMMIT_MEGA",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:fuse_commit_mega:\s*active|STRATA_FUSE_COMMIT_MEGA=1\s+active)"),
        ),
    ),
    # --- Fleet Admission, SHM Grammar, Vision Packing & Server Controls ---
    LeverSpec(
        name="SHM_GRAMMAR_MASK",
        trigger_flags=("STRATA_SHM_GRAMMAR_MASK",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:shm_grammar_mask:\s*active|STRATA_SHM_GRAMMAR_MASK=1\s+active)"),
            _rx(r"\[strata-agx\]\s*server-env:.*STRATA_SHM_GRAMMAR_MASK"),
        ),
        fallback_patterns=(
            _rx(r"shm_grammar_mask.*(?:failed|fallback|disabled)"),
        ),
        sources=("engine", "server"),
    ),
    LeverSpec(
        name="BADMIT_SUBCOHORT_STREAM",
        trigger_flags=("STRATA_BADMIT_SUBCOHORT_STREAM",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:badmit_subcohort_stream:\s*active|STRATA_BADMIT_SUBCOHORT_STREAM=1\s+active)"),
            _rx(r"\[strata-agx\]\s*server-env:.*STRATA_BADMIT_SUBCOHORT_STREAM"),
        ),
        sources=("engine", "server"),
    ),
    LeverSpec(
        name="SLOT_READ_COLD_NODRAIN",
        trigger_flags=("STRATA_SLOT_READ_COLD_NODRAIN",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:slot_read_cold_nodrain:\s*active|STRATA_SLOT_READ_COLD_NODRAIN=1\s+active)"),
            _rx(r"\[strata-agx\]\s*server-env:.*STRATA_SLOT_READ_COLD_NODRAIN"),
        ),
        sources=("engine", "server"),
    ),
    LeverSpec(
        name="BADMIT_MTP_RING_ASYNC",
        trigger_flags=("STRATA_BADMIT_MTP_RING_ASYNC",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:badmit_mtp_ring_async:\s*active|STRATA_BADMIT_MTP_RING_ASYNC=1\s+active)"),
            _rx(r"\[strata-agx\]\s*server-env:.*STRATA_BADMIT_MTP_RING_ASYNC"),
        ),
        sources=("engine", "server"),
    ),
    LeverSpec(
        name="CONTIG_SNAPSHOT_MTP",
        trigger_flags=("STRATA_CONTIG_SNAPSHOT_MTP",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:contig_snapshot_mtp:\s*active|STRATA_CONTIG_SNAPSHOT_MTP=1\s+active)"),
            _rx(r"\[strata-agx\]\s*server-env:.*STRATA_CONTIG_SNAPSHOT_MTP"),
        ),
        sources=("engine", "server"),
    ),
    LeverSpec(
        name="BGENI_BINARY_IPC",
        trigger_flags=("STRATA_BGENI_BINARY_IPC",),
        active_patterns=(
            _rx(r"\bINFO\s+bgeni_bin=1\b"),
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:bgeni_binary_ipc:\s*active|STRATA_BGENI_BINARY_IPC=1\s+active)"),
            _rx(r"\[strata-agx\]\s*server-env:.*STRATA_BGENI_BINARY_IPC"),
        ),
        sources=("engine", "server"),
    ),
    LeverSpec(
        name="BADMIT_VISION_PACK",
        trigger_flags=("STRATA_BADMIT_VISION_PACK",),
        active_patterns=(
            _rx(r"\bINFO\s+badmit_vision_pack=1\b"),
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*(?:badmit_vision_pack:\s*active|STRATA_BADMIT_VISION_PACK=1\s+active)"),
            _rx(r"\[strata-agx\]\s*server-env:.*STRATA_BADMIT_VISION_PACK"),
        ),
        sources=("engine", "server"),
    ),
    LeverSpec(
        name="ADMIT_COHORT_AUTO_WIDTH",
        trigger_flags=("STRATA_ADMIT_COHORT_AUTO_WIDTH",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*STRATA_ADMIT_COHORT_AUTO_WIDTH=1\s+active"),
            _rx(r"\[strata-agx\]\s*server-env:.*STRATA_ADMIT_COHORT_AUTO_WIDTH"),
        ),
        sources=("server",),
    ),
    LeverSpec(
        name="ASGI_ZERO_PARSE_ROUTE",
        trigger_flags=("STRATA_ASGI_ZERO_PARSE_ROUTE",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*STRATA_ASGI_ZERO_PARSE_ROUTE=1\s+active"),
            _rx(r"\[strata-agx\]\s*server-env:.*STRATA_ASGI_ZERO_PARSE_ROUTE"),
        ),
        sources=("server",),
    ),
    LeverSpec(
        name="CHBL_VISION_FAST_TIER",
        trigger_flags=("STRATA_CHBL_VISION_FAST_TIER",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*STRATA_CHBL_VISION_FAST_TIER=1\s+active"),
            _rx(r"\[strata-agx\]\s*server-env:.*STRATA_CHBL_VISION_FAST_TIER"),
        ),
        sources=("server",),
    ),
    LeverSpec(
        name="HTTP_KEEPALIVE_11",
        trigger_flags=("STRATA_HTTP_KEEPALIVE_11",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*STRATA_HTTP_KEEPALIVE_11=1\s+active"),
            _rx(r"\[strata-agx\]\s*server-env:.*STRATA_HTTP_KEEPALIVE_11"),
        ),
        sources=("server",),
    ),
    # --- Ampere Non-P2P Handoffs, Green Context Spec, WDDM Lock-Free Decode ---
    LeverSpec(
        name="SM86_PF_HANDOFF_WC",
        trigger_flags=("STRATA_SM86_PF_HANDOFF_WC",),
        require_positive_int=True,
        active_patterns=(
            _rx(r"strata-agx\s+prefill:\s*STRATA_SM86_PF_HANDOFF_WC=\d+\s+active"),
        ),
        fallback_patterns=(
            _rx(r"strata-agx\s+prefill:\s*STRATA_SM86_PF_HANDOFF_WC=\d+\s+(?:skipped|init\s+failed)"),
            _rx(r"prefill_agx:\s*STRATA_SM86_PF_HANDOFF_WC\s+watchdog\s+fault"),
        ),
    ),
    LeverSpec(
        name="SM86_GREEN_CTX",
        trigger_flags=("STRATA_SM86_GREEN_CTX",),
        active_patterns=(
            _rx(r"strata-agx\s+green_ctx:\s*STRATA_SM86_GREEN_CTX=\S+\s+resolved\s+on\s+CUDA\d+"),
        ),
        fallback_patterns=(
            _rx(r"strata-agx\s+green_ctx:\s*STRATA_SM86_GREEN_CTX=\S+\s+ignored\s+on\s+CUDA\d+"),
        ),
    ),
    LeverSpec(
        name="SM86_WDDM_LOCKFREE_DEC",
        trigger_flags=("STRATA_SM86_WDDM_LOCKFREE_DEC",),
        active_patterns=(
            _rx(r"strata-agx\s+verify:\s*WDDM\s+lock-free\s+decode\s+handoff\s+active"),
        ),
    ),
    # --- Planar Q6_K LM-Head, Non-P2P WC Bridge, FlashSpecVerify ---
    LeverSpec(
        name="SPLIT_HEAD_PLANAR_Q6K",
        trigger_flags=("STRATA_SPLIT_HEAD_PLANAR_Q6K",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*split_head_planar_q6k:\s*active"),
            _rx(r"strata-agx:\s*STRATA_SPLIT_HEAD_TP4=1:[^\n]*\bplanar=1\b"),
        ),
        fallback_patterns=(
            _rx(r"split_head_planar_q6k:\s*declined"),
        ),
    ),
    LeverSpec(
        name="SPLIT_HEAD_TP2_WC_BRIDGE",
        trigger_flags=("STRATA_SPLIT_HEAD_TP2_WC_BRIDGE",),
        active_patterns=(
            _rx(r"strata-agx:\s*STRATA_SPLIT_HEAD_TP4=1:[^\n]*\bwc=1\b"),
        ),
        fallback_patterns=(
            _rx(r"STRATA_SPLIT_HEAD_TP2_WC_BRIDGE=1\s+init\s+failed"),
        ),
    ),
    LeverSpec(
        name="SPLIT_HEAD_FLASH_SPEC_VERIFY",
        trigger_flags=("STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx:?)\s*split_head_flash_spec_verify:\s*active"),
            _rx(r"strata-agx:\s*STRATA_SPLIT_HEAD_TP4=1:[^\n]*(?:FlashSample-16B|flash=1)"),
            _rx(r"split_head_bm64:\s*active[^\n]*\bflash=1\b"),
        ),
    ),
    # --- GDN TC FP16-Cross / EX2, Pieced P2P DMA CE, Vision CUDA Graph / Zero-Copy / Pipeline ---
    LeverSpec(
        name="GDN_TC_FP16_CROSS",
        trigger_flags=("STRATA_GDN_TC_FP16_CROSS",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*gdn_tc_fp16_cross:\s*active"),
        ),
    ),
    LeverSpec(
        name="GDN_TC_BASE2_EX2",
        trigger_flags=("STRATA_GDN_TC_BASE2_EX2",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*gdn_tc_base2_ex2:\s*active"),
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*gdn_tc_fp16_cross:\s*active[^\n]*\bbase2=1\b"),
        ),
    ),
    LeverSpec(
        name="PF_P2P_PIECED_DMA_CE",
        trigger_flags=("STRATA_PF_P2P_PIECED_DMA_CE",),
        active_patterns=(
            _rx(r"strata-agx\s+prefill:\s*pieced\s+P2P\s+DMA\s+CE\s+handoff\s+active"),
        ),
        fallback_patterns=(
            _rx(r"strata-agx\s+prefill:\s*0-ULP\s+FP32\s+async\s+H2D\s+skipped"),
        ),
    ),
    LeverSpec(
        name="VIT_CUDA_GRAPH",
        trigger_flags=("STRATA_VIT_CUDA_GRAPH",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*vision_graph_pipeline:\s*active[^\n]*\bgraph=1\b"),
        ),
        fallback_patterns=(
            _rx(r"vision_graph_pipeline:\s*(?:kernel\s+launch\s+error|cuBLAS\s+GEMM\s+failed|invalid)"),
        ),
        sources=("engine", "server", "vision"),
    ),
    LeverSpec(
        name="VISION_PIPELINE_DEPTH",
        trigger_flags=("STRATA_VISION_PIPELINE_DEPTH",),
        require_positive_int=True,
        min_value=2.0,
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*vision_graph_pipeline:\s*active[^\n]*\bdepth=2\b"),
        ),
        sources=("engine", "server", "vision"),
    ),
    LeverSpec(
        name="VISION_ZERO_COPY_OUT",
        trigger_flags=("STRATA_VISION_ZERO_COPY_OUT",),
        active_patterns=(
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*vision_graph_pipeline:\s*active[^\n]*\bzero_copy_out=1\b"),
            _rx(r"(?:\[strata-agx\]|strata-agx)\s*vision_zero_copy_out:\s*CUDA-IPC-only\s+SHM\s+publication\s+active"),
        ),
        fallback_patterns=(
            _rx(r"vision_shm_ipc:\s*ERROR\s+CUDA-IPC-only\s+D2D\s+upload\s+failed"),
        ),
        sources=("engine", "server", "vision"),
    ),
)

# Dynamic family patterns for split-L2 and DMA CE flags (matches both current & future semantic names).
_SPLIT_L2_FLAG_RE = re.compile(r"^STRATA_(?:[A-Z0-9]+_)+L2_PERSIST(?:_MIB|_SPLIT)?$")
_DMA_CE_FLAG_RE = re.compile(r"^STRATA_(?:[A-Z0-9]+_)*DMA_CE$")


def _is_split_l2_flag(name: str) -> bool:
    return name not in _EXPLICIT_SINGLE_L2_FLAGS and bool(_SPLIT_L2_FLAG_RE.match(name))


def _is_generic_dma_ce_flag(name: str) -> bool:
    return name not in _EXPLICIT_PIECED_DMA_CE_FLAGS and bool(_DMA_CE_FLAG_RE.match(name))


def _is_unwired_triple_pipe_flag(name: str) -> bool:
    return name not in _WIRED_TRIPLE_PIPE_FLAGS and bool(_UNWIRED_TRIPLE_PIPE_RE.match(name))

_SPLIT_L2_ACTIVE_RE = _rx(r"strata-agx\s+[a-z0-9]+-l2:\s*(?:armed|adopted\s+existing\s+limit)\s+on\s+dev=\d+")
_SPLIT_L2_FALLBACK_RE = _rx(r"strata-agx\s+[a-z0-9]+-l2:\s*(?:skipped\s+on\s+dev=\d+|cudaDeviceSetLimit.*unsupported)")
_DMA_CE_ACTIVE_RE = _rx(r"(?:\[strata-agx\]|strata-agx|\[[a-z0-9_-]*dma[_-]ce\])\s*(?:dma[_-]ce:\s*active|P2P\s+CE\s+async\s+stream\s+active)")
_DMA_CE_FALLBACK_RE = _rx(r"(?:dma[_-]ce|dma-ce).*(?:failed|disabled|unavailable)")


# ---------------------------------------------------------------------------
# Core checks
# ---------------------------------------------------------------------------

def _check_flag_reachability(
    env: Mapping[str, Any],
    vision_env: Mapping[str, Any],
    reader_index: ReaderIndex,
    *,
    allow_unwired: bool,
    findings: list[Finding],
) -> dict[str, int]:
    all_checked = 0
    dead_count = 0
    unknown_count = 0
    unwired_count = 0

    def check_map(src_map: Mapping[str, Any], scope: str) -> None:
        nonlocal all_checked, dead_count, unknown_count, unwired_count
        for raw_key, raw_val in sorted(src_map.items()):
            key = str(raw_key)
            all_checked += 1

            # Permanently banned flags (including CUDA_LAUNCH_BLOCKING=1).
            if key in PERMANENTLY_BANNED_FLAGS and is_truthy(raw_val):
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="BANNED_FLAG",
                        subject=f"{scope}.{key}",
                        message=f"{key}={raw_val!r} is permanently banned: {PERMANENTLY_BANNED_FLAGS[key]}",
                        remedy=f"Remove or zero {key} in config.",
                    )
                )
                continue

            if not key.startswith("STRATA_"):
                if key in _ALLOWED_NON_STRATA_ENV_EXACT or key.startswith(_ALLOWED_NON_STRATA_ENV_PREFIXES):
                    continue
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="UNKNOWN_ENV_KEY",
                        subject=f"{scope}.{key}",
                        message=f"Unrecognized non-STRATA environment variable {key!r} in {scope}.",
                        remedy="Remove typo or verify expected environment variable spelling.",
                    )
                )
                unknown_count += 1
                continue

            # Explicit dead aliases (e.g. STRATA_SPLIT_HEAD_ZERO_DRAM).
            if key in KNOWN_DEAD_ALIASES:
                dead_count += 1
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="DEAD_ALIAS",
                        subject=f"{scope}.{key}",
                        message=f"{key} is a dead alias with 0 live runtime readers. {KNOWN_DEAD_ALIASES[key]}",
                        remedy=KNOWN_DEAD_ALIASES[key],
                    )
                )
                continue

            if key in reader_index.register_retired:
                dead_count += 1
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="RETIRED_FLAG",
                        subject=f"{scope}.{key}",
                        message=f"{key} is marked retired in settings-register.json and no longer read.",
                        remedy=f"Remove retired flag {key} from config.",
                    )
                )
                continue

            if key in reader_index.metadata_dead_aliases and key not in reader_index.all_live_readers:
                dead_count += 1
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="DEAD_ALIAS",
                        subject=f"{scope}.{key}",
                        message=f"{key} is a metadata-only alias with 0 code readers ({reader_index.metadata_dead_aliases[key]}).",
                        remedy=f"Replace dead alias {key} with its active replacement flag.",
                    )
                )
                continue

            in_cpp = key in reader_index.cpp_readers
            in_vis = key in reader_index.vision_readers
            in_py = key in reader_index.python_readers
            in_reg = key in reader_index.register_active
            in_launch = key in reader_index.register_launch_env

            if not (in_cpp or in_vis or in_py):
                if in_reg:
                    dead_count += 1
                    findings.append(
                        Finding(
                            severity="FAIL",
                            code="DEAD_FLAG_NO_READER",
                            subject=f"{scope}.{key}",
                            message=f"{key} exists in settings-register.json but has 0 live readers in engine/ or terminal/serve/.",
                            remedy=f"Re-sync settings-register.json and remove dead flag {key}.",
                        )
                    )
                else:
                    unknown_count += 1
                    suggestions = difflib.get_close_matches(key, sorted(reader_index.all_known_names), n=3, cutoff=0.72)
                    hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
                    findings.append(
                        Finding(
                            severity="FAIL",
                            code="UNKNOWN_FLAG",
                            subject=f"{scope}.{key}",
                            message=f"{key} is unrecognized / misspelled (not in settings-register.json and 0 code readers).{hint}",
                            remedy=f"Fix typo or remove {key}.{hint}",
                        )
                    )
                continue

            # If read by C++ engine (engine/src or engine/include), it must also be registered.
            if in_cpp and reader_index.register_active and not (in_reg or in_launch):
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="UNREGISTERED_ENGINE_FLAG",
                        subject=f"{scope}.{key}",
                        message=f"{key} is read in C++ ({reader_index.cpp_readers[key][0]}) but missing from settings-register.json.",
                        remedy="Run python3 tools/agx/sync_settings_register.py to register the flag.",
                    )
                )

            # Unwired standalone flags requested ON without --allow-unwired.
            if not allow_unwired and is_truthy(raw_val):
                unwired_reason = UNWIRED_STANDALONE_FLAGS.get(key)
                if not unwired_reason and _is_split_l2_flag(key):
                    unwired_reason = (
                        "Split-L2 helper has 0 production cudaAccessPolicyWindow callers; "
                        "use STRATA_L2_PERSIST_MIB / STRATA_L2_MTP_DENSE_PIN (Ada) or STRATA_SM86_L2_PERSIST_MIB (Ampere)."
                    )
                if not unwired_reason and _is_unwired_triple_pipe_flag(key):
                    unwired_reason = (
                        "Legacy standalone microbench flag is unwired; use STRATA_MOE_W64_TRIPLE_PIPE=1 "
                        "paired with STRATA_SM86_W64_EXACT_4CTA=2."
                    )
                if unwired_reason:
                    unwired_count += 1
                    findings.append(
                        Finding(
                            severity="FAIL",
                            code="UNWIRED_STANDALONE",
                            subject=f"{scope}.{key}",
                            message=f"{key}={raw_val!r} is requested ON, but {unwired_reason}",
                            remedy=f"Set {key}=0 for live serving or pass --allow-unwired for standalone validation.",
                        )
                    )

    check_map(env, "env")
    if vision_env:
        check_map(vision_env, "vision.env")
        # Detect silent override contradiction: top-level env enables a vision flag, vision.env disables it.
        for k, v in sorted(vision_env.items()):
            ks = str(k)
            if ks.startswith("STRATA_") and ks in env and is_truthy(env[ks]) and not is_truthy(v):
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="VISION_ENV_CONTRADICTION",
                        subject=f"vision.env.{ks}",
                        message=f"config.env sets {ks}={env[ks]!r} ON, but config.vision.env silently overrides it to {v!r}.",
                        remedy=f"Align {ks} between config.env and config.vision.env.",
                    )
                )

    return {
        "checked_env_keys": all_checked,
        "dead_flags": dead_count,
        "unknown_flags": unknown_count,
        "unwired_flags": unwired_count,
    }


def _check_conflicts_and_hardware_rules(
    cfg: Mapping[str, Any],
    env: Mapping[str, Any],
    profile: HostProfileSpec,
    *,
    protected_gpu_mask: int,
    protected_vram_floor_mib: int,
    vram_floor_mib: int,
    findings: list[Finding],
) -> None:
    # 1. Conflicting L2 persistence policies.
    l2_families: dict[str, list[str]] = {}
    for raw_k, raw_v in env.items():
        k = str(raw_k)
        if not is_truthy(raw_v):
            continue
        if k == "STRATA_L2_PERSIST_MIB":
            l2_families.setdefault("ad102_l2", []).append(f"{k}={raw_v}")
        elif k == "STRATA_SM86_L2_PERSIST_MIB":
            l2_families.setdefault("sm86_l2", []).append(f"{k}={raw_v}")
        elif _is_split_l2_flag(k):
            l2_families.setdefault("split_l2", []).append(f"{k}={raw_v}")

    if len(l2_families) > 1:
        desc = "; ".join(f"{fam}: {', '.join(items)}" for fam, items in sorted(l2_families.items()))
        findings.append(
            Finding(
                severity="FAIL",
                code="CONFLICTING_L2_PERSIST",
                subject="L2_PERSIST",
                message=f"Multiple L2 persistence policies enabled simultaneously ({desc}); only ONE policy may own cudaLimitPersistingL2CacheSize.",
                remedy="Enable strictly one L2 persistence policy per host profile.",
            )
        )

    # Profile-specific L2 bounds (GA102 6 MiB L2 has a 3.5 MiB anti-thrash ceiling; AD102 has 49.5 MiB max).
    if profile.name == "ampere":
        for k in ("STRATA_SM86_L2_PERSIST_MIB", "STRATA_L2_PERSIST_MIB"):
            val = env_float(env, k, default=0.0)
            if val > profile.l2_max_persist_mib:
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="ILLEGAL_L2_CAP",
                        subject=k,
                        message=f"{k}={val} MiB exceeds Ampere 6 MiB L2 anti-thrash ceiling ({profile.l2_max_persist_mib} MiB).",
                        remedy=f"Set STRATA_SM86_L2_PERSIST_MIB <= {profile.l2_max_persist_mib} (e.g. 2.8-3.0).",
                    )
                )
        if env_float(env, "STRATA_L2_PERSIST_MIB", default=0.0) > 0.0:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="WRONG_ARCH_L2_FLAG",
                    subject="STRATA_L2_PERSIST_MIB",
                    message="STRATA_L2_PERSIST_MIB is the AD102 policy; on Ampere use STRATA_SM86_L2_PERSIST_MIB (<= 3.5 MiB).",
                    remedy="Replace STRATA_L2_PERSIST_MIB with STRATA_SM86_L2_PERSIST_MIB=2.8 on Ampere.",
                )
            )
        vis_section = cfg.get("vision") if isinstance(cfg.get("vision"), Mapping) else {}
        vis_env_m = vis_section.get("env") if isinstance(vis_section.get("env"), Mapping) else {}
        if env_int(env, "STRATA_VIT_FP8_TC", default=0) > 0 or env_int(vis_env_m, "STRATA_VIT_FP8_TC", default=0) > 0:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="WRONG_ARCH_FP8_FLAG",
                    subject="STRATA_VIT_FP8_TC",
                    message="STRATA_VIT_FP8_TC > 0 requires sm_89+ FP8 tensor cores; unsupported on Ampere sm_86.",
                    remedy="Set STRATA_VIT_FP8_TC=0 on Ampere host profile.",
                )
            )
        if env_truthy(env, "STRATA_L2_MTP_DENSE_PIN"):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="WRONG_ARCH_L2_FLAG",
                    subject="STRATA_L2_MTP_DENSE_PIN",
                    message="STRATA_L2_MTP_DENSE_PIN=1 pins ~39.3 MiB MTP dense weights and requires >= 40 MiB L2 (Ada); unsupported on 6 MiB Ampere L2.",
                    remedy="Set STRATA_L2_MTP_DENSE_PIN=0 on Ampere.",
                )
            )
        if env_int(env, "STRATA_PP4_RAMP_CHUNKS", default=0) > 0:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="WRONG_ARCH_PIPELINE_FLAG",
                    subject="STRATA_PP4_RAMP_CHUNKS",
                    message="STRATA_PP4_RAMP_CHUNKS > 0 requires >= 4 pipeline stages; silent no-op on 2-stage Ampere.",
                    remedy="Set STRATA_PP4_RAMP_CHUNKS=0 on 2-GPU Ampere.",
                )
            )
        if env_truthy(env, "STRATA_PF_P2P_PIECED_DMA_CE"):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="WRONG_ARCH_PIPELINE_FLAG",
                    subject="STRATA_PF_P2P_PIECED_DMA_CE",
                    message="STRATA_PF_P2P_PIECED_DMA_CE=1 requires direct BAR1-P2P links; use STRATA_SM86_PF_HANDOFF_WC on non-P2P Ampere.",
                    remedy="Set STRATA_PF_P2P_PIECED_DMA_CE=0 on non-P2P Ampere.",
                )
            )
    elif profile.name == "ada":
        if env_float(env, "STRATA_SM86_L2_PERSIST_MIB", default=0.0) > 0.0:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="WRONG_ARCH_L2_FLAG",
                    subject="STRATA_SM86_L2_PERSIST_MIB",
                    message="STRATA_SM86_L2_PERSIST_MIB is the Ampere small-L2 policy; on Ada use STRATA_L2_PERSIST_MIB (<= 49.5 MiB).",
                    remedy="Use STRATA_L2_PERSIST_MIB=48 on Ada.",
                )
            )
        val = env_float(env, "STRATA_L2_PERSIST_MIB", default=0.0)
        if val > 54.0:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="ILLEGAL_L2_CAP",
                    subject="STRATA_L2_PERSIST_MIB",
                    message=f"STRATA_L2_PERSIST_MIB={val} MiB exceeds AD102 persisting L2 hardware cap (49.5 MiB).",
                    remedy="Set STRATA_L2_PERSIST_MIB <= 49.5 (e.g. 48).",
                )
            )
        if env_truthy(env, "STRATA_L2_MTP_DENSE_PIN") and 0.0 < val < 40.0:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="ILLEGAL_L2_CAP",
                    subject="STRATA_L2_PERSIST_MIB",
                    message=(
                        f"STRATA_L2_PERSIST_MIB={val} MiB caps unified l2-arbiter set-aside below ~39.3 MiB "
                        "required by STRATA_L2_MTP_DENSE_PIN=1."
                    ),
                    remedy="Set STRATA_L2_PERSIST_MIB=0 (let arbiter own 48-49.5 MiB) or >= 48.",
                )
            )

    # 2. Silent-shadowing, dependency, range & mutual-exclusion dispatch rules.
    has_split_head = env_truthy(env, "STRATA_SPLIT_HEAD_TP4") or env_truthy(env, "STRATA_SPLIT_HEAD_BM64_TOPK64")
    if env_truthy(env, "STRATA_SPLIT_HEAD_FLASH_SAMPLING") and not has_split_head:
        findings.append(
            Finding(
                severity="FAIL",
                code="SILENT_NOOP_PAIRING",
                subject="STRATA_SPLIT_HEAD_FLASH_SAMPLING",
                message="STRATA_SPLIT_HEAD_FLASH_SAMPLING=1 requires STRATA_SPLIT_HEAD_TP4=1 or STRATA_SPLIT_HEAD_BM64_TOPK64=1.",
                remedy="Enable STRATA_SPLIT_HEAD_TP4=1 or STRATA_SPLIT_HEAD_BM64_TOPK64=1, or set STRATA_SPLIT_HEAD_FLASH_SAMPLING=0.",
            )
        )
    if env_truthy(env, "STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY") and not has_split_head:
        findings.append(
            Finding(
                severity="FAIL",
                code="SILENT_NOOP_PAIRING",
                subject="STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY",
                message="STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY=1 requires STRATA_SPLIT_HEAD_TP4=1 or STRATA_SPLIT_HEAD_BM64_TOPK64=1.",
                remedy="Enable STRATA_SPLIT_HEAD_TP4=1 or STRATA_SPLIT_HEAD_BM64_TOPK64=1, or set STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY=0.",
            )
        )
    if env_truthy(env, "STRATA_SPLIT_HEAD_PLANAR_Q6K") and not has_split_head:
        findings.append(
            Finding(
                severity="FAIL",
                code="SILENT_NOOP_PAIRING",
                subject="STRATA_SPLIT_HEAD_PLANAR_Q6K",
                message="STRATA_SPLIT_HEAD_PLANAR_Q6K=1 requires STRATA_SPLIT_HEAD_TP4=1 or STRATA_SPLIT_HEAD_BM64_TOPK64=1.",
                remedy="Enable STRATA_SPLIT_HEAD_TP4=1 or STRATA_SPLIT_HEAD_BM64_TOPK64=1, or set STRATA_SPLIT_HEAD_PLANAR_Q6K=0.",
            )
        )
    if env_truthy(env, "STRATA_SPLIT_HEAD_TP2_WC_BRIDGE") and not env_truthy(env, "STRATA_SPLIT_HEAD_TP4"):
        findings.append(
            Finding(
                severity="FAIL",
                code="SILENT_NOOP_PAIRING",
                subject="STRATA_SPLIT_HEAD_TP2_WC_BRIDGE",
                message="STRATA_SPLIT_HEAD_TP2_WC_BRIDGE=1 is wired ONLY inside STRATA_SPLIT_HEAD_TP4=1.",
                remedy="Enable STRATA_SPLIT_HEAD_TP4=1 or set STRATA_SPLIT_HEAD_TP2_WC_BRIDGE=0.",
            )
        )
    tp_sync_raw = env_str(env, "STRATA_SPLIT_HEAD_TP4_SYNC_MODE")
    if tp_sync_raw:
        tp_sync = tp_sync_raw.lower()
        if tp_sync not in ("events", "sem", "ll"):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="INVALID_FLAG_VALUE",
                    subject="STRATA_SPLIT_HEAD_TP4_SYNC_MODE",
                    message=f"STRATA_SPLIT_HEAD_TP4_SYNC_MODE={tp_sync_raw!r} is invalid; expected one of 'events', 'sem', 'll'.",
                    remedy="Set STRATA_SPLIT_HEAD_TP4_SYNC_MODE to events, sem, or ll.",
                )
            )
        elif tp_sync in ("sem", "ll"):
            if not env_truthy(env, "STRATA_SPLIT_HEAD_TP4"):
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="SILENT_NOOP_PAIRING",
                        subject="STRATA_SPLIT_HEAD_TP4_SYNC_MODE",
                        message=f"STRATA_SPLIT_HEAD_TP4_SYNC_MODE={tp_sync!r} requires STRATA_SPLIT_HEAD_TP4=1.",
                        remedy="Enable STRATA_SPLIT_HEAD_TP4=1 or unset STRATA_SPLIT_HEAD_TP4_SYNC_MODE.",
                    )
                )
            if env_truthy(env, "STRATA_SPLIT_HEAD_TP2_WC_BRIDGE") or profile.name == "ampere":
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="MUTUAL_EXCLUSION",
                        subject="STRATA_SPLIT_HEAD_TP4_SYNC_MODE",
                        message=f"STRATA_SPLIT_HEAD_TP4_SYNC_MODE={tp_sync!r} requires direct BAR1-P2P and cannot pair with non-P2P WC bridge / Ampere host bounce.",
                        remedy="Use STRATA_SPLIT_HEAD_TP4_SYNC_MODE=events on non-P2P hosts.",
                    )
                )

    if env_truthy(env, "STRATA_MARLIN_M1_SPLITK2") and not env_truthy(env, "STRATA_MARLIN_REPACK"):
        findings.append(
            Finding(
                severity="FAIL",
                code="SILENT_NOOP_PAIRING",
                subject="STRATA_MARLIN_M1_SPLITK2",
                message="STRATA_MARLIN_M1_SPLITK2=1 requires STRATA_MARLIN_REPACK=1; otherwise it is a silent no-op.",
                remedy="Enable STRATA_MARLIN_REPACK=1 or set STRATA_MARLIN_M1_SPLITK2=0.",
            )
        )

    if env_truthy(env, "STRATA_T32_DENSE_2CTA") and env_int(env, "STRATA_T32_DENSE_EXACT", default=0) <= 0:
        findings.append(
            Finding(
                severity="FAIL",
                code="INCOMPLETE_DEPENDENCY",
                subject="STRATA_T32_DENSE_2CTA",
                message="STRATA_T32_DENSE_2CTA=1 requires STRATA_T32_DENSE_EXACT=1 (eligible_gate in native_mmvq.cu).",
                remedy="Set STRATA_T32_DENSE_EXACT=1 alongside STRATA_T32_DENSE_2CTA=1.",
            )
        )

    if env_truthy(env, "STRATA_MOE_W64_TRIPLE_PIPE"):
        if env_int(env, "STRATA_SM86_W64_EXACT_4CTA", default=0) <= 0:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="SILENT_NOOP_PAIRING",
                    subject="STRATA_MOE_W64_TRIPLE_PIPE",
                    message="STRATA_MOE_W64_TRIPLE_PIPE=1 is dispatched ONLY inside STRATA_SM86_W64_EXACT_4CTA >= 1.",
                    remedy="Set STRATA_SM86_W64_EXACT_4CTA=2 alongside STRATA_MOE_W64_TRIPLE_PIPE=1.",
                )
            )
        if env_int(env, "STRATA_MOE_W64_TC", default=0) != 10:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="INCOMPLETE_DEPENDENCY",
                    subject="STRATA_MOE_W64_TRIPLE_PIPE",
                    message=(
                        f"STRATA_MOE_W64_TRIPLE_PIPE=1 requires STRATA_MOE_W64_TC=10 "
                        f"(got {env_int(env, 'STRATA_MOE_W64_TC', default=0)})."
                    ),
                    remedy="Set STRATA_MOE_W64_TC=10 alongside STRATA_SM86_W64_EXACT_4CTA=2 and STRATA_MOE_W64_TRIPLE_PIPE=1.",
                )
            )

    if env_truthy(env, "STRATA_DENSE_Q6K_NOSPILL") and env_truthy(env, "STRATA_Q6K_TC_EXACT"):
        findings.append(
            Finding(
                severity="FAIL",
                code="MUTUAL_EXCLUSION",
                subject="STRATA_DENSE_Q6K_NOSPILL",
                message="STRATA_Q6K_TC_EXACT=1 intercepts Q6_K T=9..16 ahead of STRATA_DENSE_Q6K_NOSPILL=1.",
                remedy="Set STRATA_Q6K_TC_EXACT=0 when enabling STRATA_DENSE_Q6K_NOSPILL=1 on Q6_K T=9..16.",
            )
        )

    if env_truthy(env, "STRATA_MTP_FULL_CHAIN_GRAPH") and not (
        env_truthy(env, "STRATA_MTP_CHAIN_WIDE") or env_int(env, "STRATA_GROUP_DIST_MTP", default=0) > 0
    ):
        findings.append(
            Finding(
                severity="FAIL",
                code="INCOMPLETE_DEPENDENCY",
                subject="STRATA_MTP_FULL_CHAIN_GRAPH",
                message="STRATA_MTP_FULL_CHAIN_GRAPH=1 requires STRATA_MTP_CHAIN_WIDE=1 or STRATA_GROUP_DIST_MTP >= 1.",
                remedy="Enable STRATA_MTP_CHAIN_WIDE=1 / STRATA_GROUP_DIST_MTP alongside STRATA_MTP_FULL_CHAIN_GRAPH=1.",
            )
        )

    if env_int(env, "STRATA_GREEN_PREFILL_SMS", default=0) > 0 and env_str(env, "STRATA_SM86_GREEN_CTX"):
        findings.append(
            Finding(
                severity="FAIL",
                code="MUTUAL_EXCLUSION",
                subject="STRATA_SM86_GREEN_CTX",
                message="STRATA_GREEN_PREFILL_SMS > 0 takes precedence and silently shadows STRATA_SM86_GREEN_CTX in green_resolve_prefill_sms_agx.",
                remedy="Choose either STRATA_GREEN_PREFILL_SMS or STRATA_SM86_GREEN_CTX, not both.",
            )
        )

    if env_truthy(env, "STRATA_PF_MOE_HYBRID_DISPATCH"):
        if not (env_truthy(env, "STRATA_KQP_CUDA") and env_truthy(env, "STRATA_KQP_CUDA_FAST")):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="INCOMPLETE_DEPENDENCY",
                    subject="STRATA_PF_MOE_HYBRID_DISPATCH",
                    message="STRATA_PF_MOE_HYBRID_DISPATCH=1 requires both STRATA_KQP_CUDA=1 and STRATA_KQP_CUDA_FAST=1 for T<=1024 KQP delegation.",
                    remedy="Set STRATA_KQP_CUDA=1 and STRATA_KQP_CUDA_FAST=1 alongside STRATA_PF_MOE_HYBRID_DISPATCH=1.",
                )
            )
    elif (
        env_truthy(env, "STRATA_KQP_CUDA")
        and env_truthy(env, "STRATA_PF_E4M3_DM16")
        and env_str(env, "STRATA_PF_MOE_I8_2CTA") is None
    ):
        findings.append(
            Finding(
                severity="FAIL",
                code="PF_DM16_E4M3_HIJACK",
                subject="STRATA_PF_E4M3_DM16",
                message=(
                    "STRATA_PF_E4M3_DM16=1 with unset STRATA_PF_MOE_I8_2CTA silently hijacks KQP into kscalar v2 "
                    "in moe_prefill_i8_2cta_agx.cu."
                ),
                remedy="Pass explicit STRATA_PF_MOE_I8_2CTA=0 for pure-KQP arms, or enable STRATA_PF_MOE_HYBRID_DISPATCH=1.",
            )
        )

    if env_truthy(env, "STRATA_MARLIN_REPACK"):
        raw_moe_conflicts = [
            f
            for f in (
                "STRATA_SM86_W64_EXACT_4CTA",
                "STRATA_MOE_W64_TRIPLE_PIPE",
                "STRATA_SH9_MAX_N",
                "STRATA_PF_MOE_HYBRID_DISPATCH",
                "STRATA_PF_MOE_KSCALAR_V3",
            )
            if env_truthy(env, f)
        ]
        if raw_moe_conflicts:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_MARLIN_REPACK",
                    message=(
                        f"STRATA_MARLIN_REPACK=1 intercepts MoE dispatch before raw-layout kernels and silently shadows: "
                        f"{', '.join(raw_moe_conflicts)}."
                    ),
                    remedy="Test Marlin and raw-layout MoE stacks (4CTA / SH9 / Hybrid kscalar) in separate arms.",
                )
            )

    if env_int(env, "STRATA_QSA_INDEXER_TC_ZEROSHADOW", default=0) > 0:
        if env_truthy(env, "STRATA_SELECT_F16_EXACT"):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_SELECT_F16_EXACT",
                    message="STRATA_SELECT_F16_EXACT is a dead no-op whenever STRATA_QSA_INDEXER_TC_ZEROSHADOW > 0.",
                    remedy="Remove STRATA_SELECT_F16_EXACT when ZeroShadow QSA indexer is enabled.",
                )
            )
        if env_truthy(env, "STRATA_QSA_COARSE_S4"):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_QSA_COARSE_S4",
                    message="STRATA_QSA_INDEXER_TC_ZEROSHADOW > 0 unconditionally shadows STRATA_QSA_COARSE_S4=1.",
                    remedy="Disable STRATA_QSA_COARSE_S4 or set STRATA_QSA_INDEXER_TC_ZEROSHADOW=0.",
                )
            )

    if env_truthy(env, "STRATA_DEC_QSA_GATE_EPILOGUE"):
        if env_truthy(env, "STRATA_QSA_SPLIT_ATTN"):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_DEC_QSA_GATE_EPILOGUE",
                    message="STRATA_DEC_QSA_GATE_EPILOGUE=1 silently declines when STRATA_QSA_SPLIT_ATTN=1.",
                    remedy="Keep STRATA_QSA_SPLIT_ATTN=0 when enabling STRATA_DEC_QSA_GATE_EPILOGUE=1.",
                )
            )
        if env_truthy(env, "STRATA_QSA_SPLITKV_WORKSTEAL"):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_DEC_QSA_GATE_EPILOGUE",
                    message="STRATA_DEC_QSA_GATE_EPILOGUE=1 is silently bypassed when STRATA_QSA_SPLITKV_WORKSTEAL=1.",
                    remedy="Set STRATA_QSA_SPLITKV_WORKSTEAL=0 when enabling STRATA_DEC_QSA_GATE_EPILOGUE=1.",
                )
            )
        if env_truthy(env, "STRATA_QSA_WORKSTEAL_T32"):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_QSA_WORKSTEAL_T32",
                    message="STRATA_DEC_QSA_GATE_EPILOGUE=1 suppresses STRATA_QSA_WORKSTEAL_T32 work-stealing at n_q > 16.",
                    remedy="Disable STRATA_QSA_WORKSTEAL_T32 when running STRATA_DEC_QSA_GATE_EPILOGUE=1 (or vice versa).",
                )
            )
        if "STRATA_QIL" in env and env["STRATA_QIL"] is not None:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_QIL",
                    message=(
                        f"Defining STRATA_QIL={env['STRATA_QIL']!r} in config.env (even '0') silently disables "
                        "STRATA_DEC_QSA_GATE_EPILOGUE=1 because core_hooks.hpp checks getenv('STRATA_QIL') != nullptr."
                    ),
                    remedy="Remove/unset STRATA_QIL completely from config.env when enabling STRATA_DEC_QSA_GATE_EPILOGUE=1.",
                )
            )

    if env_truthy(env, "STRATA_HC_WIDE_FUSED") and env_truthy(env, "STRATA_HC_SOA128") and not env_truthy(env, "STRATA_HC_SOA128_WIDE"):
        findings.append(
            Finding(
                severity="FAIL",
                code="MUTUAL_EXCLUSION",
                subject="STRATA_HC_WIDE_FUSED",
                message="STRATA_HC_WIDE_FUSED=1 disables STRATA_HC_SOA128=1 at load time.",
                remedy="Choose either STRATA_HC_SOA128=1 or STRATA_HC_WIDE_FUSED=1, not both.",
            )
        )
    if env_truthy(env, "STRATA_HC_SOA128_WIDE"):
        if not env_truthy(env, "STRATA_HC_SOA128"):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="INCOMPLETE_DEPENDENCY",
                    subject="STRATA_HC_SOA128_WIDE",
                    message="STRATA_HC_SOA128_WIDE=1 requires STRATA_HC_SOA128=1 (weights must be repacked in SoA128 layout).",
                    remedy="Set STRATA_HC_SOA128=1 alongside STRATA_HC_SOA128_WIDE=1.",
                )
            )
        if env_str(env, "STRATA_HC_Q8_TC") in ("0", "2"):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="INCOMPLETE_DEPENDENCY",
                    subject="STRATA_HC_SOA128_WIDE",
                    message=f"STRATA_HC_SOA128_WIDE=1 requires STRATA_HC_Q8_TC=1 (got {env_str(env, 'STRATA_HC_Q8_TC')!r}).",
                    remedy="Set STRATA_HC_Q8_TC=1 (or unset it) when enabling STRATA_HC_SOA128_WIDE=1.",
                )
            )
        if env_truthy(env, "STRATA_HC_WIDE_FUSED"):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_HC_WIDE_FUSED",
                    message="STRATA_HC_SOA128_WIDE=1 intercepts T=9..64 before STRATA_HC_WIDE_FUSED=1.",
                    remedy="Set STRATA_HC_WIDE_FUSED=0 when enabling STRATA_HC_SOA128_WIDE=1.",
                )
            )
        if env_truthy(env, "STRATA_DEC_FUSE_EPILOGUE_Q8"):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_DEC_FUSE_EPILOGUE_Q8",
                    message=(
                        "STRATA_HC_SOA128=1 + STRATA_HC_SOA128_WIDE=1 silently disables STRATA_DEC_FUSE_EPILOGUE_Q8=1 "
                        "and fused output_hc peer broadcast in verify_agx.cpp."
                    ),
                    remedy="A/B STRATA_HC_SOA128_WIDE=1 and STRATA_DEC_FUSE_EPILOGUE_Q8=1 in separate arms.",
                )
            )

    if env_truthy(env, "STRATA_PF_MHC_RMSNORM_REORDER"):
        mhc_conflicts = [f for f in ("STRATA_PF_HC_DOWN_SILU_BF16", "STRATA_PF_HCDOWN") if env_truthy(env, f)]
        if env_int(env, "STRATA_PF_FUSE_INJECT", default=0) == 2:
            mhc_conflicts.append("STRATA_PF_FUSE_INJECT=2")
        if mhc_conflicts:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_PF_MHC_RMSNORM_REORDER",
                    message=f"STRATA_PF_MHC_RMSNORM_REORDER=1 conflicts with / shadows {', '.join(mhc_conflicts)} in prefill.cpp.",
                    remedy="Disable conflicting prefill HC down/inject flags when enabling STRATA_PF_MHC_RMSNORM_REORDER=1.",
                )
            )

    if env_truthy(env, "STRATA_GDN_Y_F16_NORM_I8") or env_truthy(env, "STRATA_PF_PRODUCER_EPILOGUE_I8"):
        w8a8_raw = env_str(env, "STRATA_PF_GEMM_W8A8")
        if w8a8_raw is not None and not is_truthy(w8a8_raw):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="INCOMPLETE_DEPENDENCY",
                    subject="STRATA_PF_GEMM_W8A8",
                    message="STRATA_GDN_Y_F16_NORM_I8 / STRATA_PF_PRODUCER_EPILOGUE_I8 require W8A8 prefill GEMM (STRATA_PF_GEMM_W8A8=1).",
                    remedy="Enable STRATA_PF_GEMM_W8A8=1 or disable pre-quantized INT8 epilogue flags.",
                )
            )
        if env_truthy(env, "STRATA_GDN_TC_TILES4_FUSE_NORM"):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_GDN_TC_TILES4_FUSE_NORM",
                    message=(
                        "STRATA_GDN_TC_TILES4_FUSE_NORM=1 sets normed=true in GDN TC scan and silently shadows "
                        "STRATA_GDN_Y_F16_NORM_I8 / STRATA_PF_PRODUCER_EPILOGUE_I8."
                    ),
                    remedy="Set STRATA_GDN_TC_TILES4_FUSE_NORM=0 when enabling STRATA_GDN_Y_F16_NORM_I8 / STRATA_PF_PRODUCER_EPILOGUE_I8.",
                )
            )

    if env_truthy(env, "STRATA_FUSE_COMMIT_MEGA"):
        mega_conflicts = [
            f
            for f in ("STRATA_PLE_HISTORY_REWIND", "STRATA_QSA_COARSE_S4", "STRATA_ROPE_TABLE")
            if env_truthy(env, f)
        ]
        if mega_conflicts:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_FUSE_COMMIT_MEGA",
                    message=f"STRATA_FUSE_COMMIT_MEGA=1 is incompatible with {', '.join(mega_conflicts)} (declines or mismatches 1-row PLE rewind layout).",
                    remedy="Run STRATA_FUSE_COMMIT_MEGA=1 and conflicting commit/PLE-rewind options in separate arms.",
                )
            )

    if env_truthy(env, "STRATA_DEC_HANDOFF_BF16", "STRATA_QWEN4_DEC_HANDOFF_BF16"):
        preempted = [
            f
            for f in (
                "STRATA_DEC_P2P_DIRECT",
                "STRATA_DEC_P2P_DIRECT_W32",
                "STRATA_DEC_HANDOFF_FP32_FUSED",
                "STRATA_SM86_WDDM_LOCKFREE_DEC",
            )
            if env_truthy(env, f)
        ]
        if preempted:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_DEC_HANDOFF_BF16",
                    message=f"STRATA_DEC_HANDOFF_BF16=1 preempts {', '.join(preempted)}; FP32 direct/fused/WDDM decode handoff will not run.",
                    remedy="Set STRATA_DEC_HANDOFF_BF16=0 when benchmarking FP32 decode handoffs.",
                )
            )

    if env_truthy(env, "STRATA_SM86_WDDM_LOCKFREE_DEC"):
        wddm_conflicts = [
            f
            for f in ("STRATA_DEC_P2P_DIRECT", "STRATA_DEC_P2P_DIRECT_W32", "STRATA_DEC_HANDOFF_FP32_FUSED")
            if env_truthy(env, f)
        ]
        if wddm_conflicts:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_SM86_WDDM_LOCKFREE_DEC",
                    message=f"STRATA_SM86_WDDM_LOCKFREE_DEC=1 conflicts with {', '.join(wddm_conflicts)}.",
                    remedy="Select one FP32 decode handoff transport per arm.",
                )
            )

    if env_int(env, "STRATA_PF_P2P_DIRECT", default=0) > 0:
        pf_shadowed = [str(k) for k, v in env.items() if _is_generic_dma_ce_flag(str(k)) and is_truthy(v)]
        if env_truthy(env, "STRATA_PF_P2P_PIECED_DMA_CE"):
            pf_shadowed.append("STRATA_PF_P2P_PIECED_DMA_CE")
        if env_int(env, "STRATA_SM86_PF_HANDOFF_WC", default=0) > 0:
            pf_shadowed.append("STRATA_SM86_PF_HANDOFF_WC")
        if pf_shadowed:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_PF_P2P_DIRECT",
                    message=f"STRATA_PF_P2P_DIRECT={env_int(env, 'STRATA_PF_P2P_DIRECT')} shadows {', '.join(pf_shadowed)} in prefill handoffs.",
                    remedy="Set STRATA_PF_P2P_DIRECT=0 to run DMA CE / pieced P2P / WC prefill handoffs, or disable the shadowed flags.",
                )
            )
    elif env_truthy(env, "STRATA_PF_P2P_PIECED_DMA_CE"):
        if env_int(env, "STRATA_SM86_PF_HANDOFF_WC", default=0) > 0:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_PF_P2P_PIECED_DMA_CE",
                    message="STRATA_PF_P2P_PIECED_DMA_CE=1 (direct P2P) and STRATA_SM86_PF_HANDOFF_WC > 0 (non-P2P host WC) target mutually exclusive topologies.",
                    remedy="Enable only the transport matching the host topology.",
                )
            )
        pieced_shadowed = [str(k) for k, v in env.items() if _is_generic_dma_ce_flag(str(k)) and is_truthy(v)]
        if pieced_shadowed:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_PF_P2P_PIECED_DMA_CE",
                    message=(
                        f"STRATA_PF_P2P_PIECED_DMA_CE=1 returns before generic DMA CE P2P routing and silently shadows "
                        f"{', '.join(sorted(pieced_shadowed))}."
                    ),
                    remedy="Disable generic DMA CE flags (set =0) when STRATA_PF_P2P_PIECED_DMA_CE=1 is active.",
                )
            )

    # Fleet / admission dependencies.
    if env_truthy(env, "STRATA_CONTIG_SNAPSHOT_MTP") and not env_truthy(env, "STRATA_CONTIG_SNAPSHOT_CLONE"):
        findings.append(
            Finding(
                severity="FAIL",
                code="INCOMPLETE_DEPENDENCY",
                subject="STRATA_CONTIG_SNAPSHOT_MTP",
                message="STRATA_CONTIG_SNAPSHOT_MTP=1 requires STRATA_CONTIG_SNAPSHOT_CLONE=1.",
                remedy="Enable STRATA_CONTIG_SNAPSHOT_CLONE=1 alongside STRATA_CONTIG_SNAPSHOT_MTP=1.",
            )
        )
    if env_truthy(env, "STRATA_SLOT_READ_COLD_NODRAIN") and not env_truthy(env, "STRATA_SLOT_READ_COLD"):
        findings.append(
            Finding(
                severity="FAIL",
                code="INCOMPLETE_DEPENDENCY",
                subject="STRATA_SLOT_READ_COLD_NODRAIN",
                message="STRATA_SLOT_READ_COLD_NODRAIN=1 requires STRATA_SLOT_READ_COLD=1.",
                remedy="Enable STRATA_SLOT_READ_COLD=1 alongside STRATA_SLOT_READ_COLD_NODRAIN=1.",
            )
        )
    if env_truthy(env, "STRATA_BADMIT_VISION_PACK") and not env_truthy(env, "STRATA_MROPE_DECOUPLED_PREFILL"):
        findings.append(
            Finding(
                severity="FAIL",
                code="INCOMPLETE_DEPENDENCY",
                subject="STRATA_BADMIT_VISION_PACK",
                message="STRATA_BADMIT_VISION_PACK=1 fails closed without STRATA_MROPE_DECOUPLED_PREFILL=1.",
                remedy="Enable STRATA_MROPE_DECOUPLED_PREFILL=1 alongside STRATA_BADMIT_VISION_PACK=1.",
            )
        )

    # Invariant [pp4-micro-chunk-mutual-exclusion]: STRATA_PP4_MICRO_CHUNK=1 shrinks cap 4096->2048 and silently disables PP4_RAMP_CHUNKS / PREFILL_TAIL_BALANCE.
    if env_truthy(env, "STRATA_PP4_MICRO_CHUNK"):
        pp4_shadowed = []
        if env_int(env, "STRATA_PP4_RAMP_CHUNKS", default=0) > 0:
            pp4_shadowed.append("STRATA_PP4_RAMP_CHUNKS")
        if env_truthy(env, "STRATA_PREFILL_TAIL_BALANCE"):
            pp4_shadowed.append("STRATA_PREFILL_TAIL_BALANCE")
        if pp4_shadowed:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_PP4_MICRO_CHUNK",
                    message=(
                        f"STRATA_PP4_MICRO_CHUNK=1 shrinks prefill chunk cap 4096->2048 and silently disables "
                        f"{', '.join(pp4_shadowed)}."
                    ),
                    remedy="Set STRATA_PP4_MICRO_CHUNK=0 when enabling STRATA_PP4_RAMP_CHUNKS or STRATA_PREFILL_TAIL_BALANCE.",
                )
            )

    # Invariant [vit-fp8-tc-graph-pipeline-exclusion]: STRATA_VIT_FP8_TC=1|2 disables vision_graph_pipeline (CUDA graph / zero-copy out / depth=2); use 0 or 3.
    vis_sec_all = cfg.get("vision") if isinstance(cfg.get("vision"), Mapping) else {}
    vis_env_all = vis_sec_all.get("env") if isinstance(vis_sec_all.get("env"), Mapping) else {}
    merged_vis_cfg = dict(env)
    merged_vis_cfg.update(vis_env_all)
    vit_fp8_eff = env_int(merged_vis_cfg, "STRATA_VIT_FP8_TC", default=0)
    if vit_fp8_eff in (1, 2):
        vis_pipe_on = []
        if env_truthy(merged_vis_cfg, "STRATA_VIT_CUDA_GRAPH"):
            vis_pipe_on.append("STRATA_VIT_CUDA_GRAPH")
        if env_truthy(merged_vis_cfg, "STRATA_VISION_ZERO_COPY_OUT"):
            vis_pipe_on.append("STRATA_VISION_ZERO_COPY_OUT")
        if env_int(merged_vis_cfg, "STRATA_VISION_PIPELINE_DEPTH", default=1) >= 2:
            vis_pipe_on.append("STRATA_VISION_PIPELINE_DEPTH")
        if vis_pipe_on:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="MUTUAL_EXCLUSION",
                    subject="STRATA_VIT_FP8_TC",
                    message=(
                        f"STRATA_VIT_FP8_TC={vit_fp8_eff} disables vision_graph_pipeline and silently shadows "
                        f"{', '.join(vis_pipe_on)} (use STRATA_VIT_FP8_TC=0 or 3)."
                    ),
                    remedy="Set STRATA_VIT_FP8_TC=0 (FP16 0-ULP) or 3 (K_GRP=128) when using vision_graph_pipeline.",
                )
            )

    # Range & KV-mode checks.
    for scope_m in (env, vis_env_all):
        if "STRATA_VIT_FP8_TC" in scope_m and scope_m["STRATA_VIT_FP8_TC"] is not None:
            v_fp8 = parse_int(scope_m["STRATA_VIT_FP8_TC"], -1)
            if v_fp8 < 0 or v_fp8 > 3:
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="INVALID_FLAG_VALUE",
                        subject="STRATA_VIT_FP8_TC",
                        message=f"STRATA_VIT_FP8_TC={scope_m['STRATA_VIT_FP8_TC']!r} is out of valid range 0..3.",
                        remedy="Set STRATA_VIT_FP8_TC to 0, 1, 2, or 3.",
                    )
                )
        if "STRATA_VISION_PIPELINE_DEPTH" in scope_m and scope_m["STRATA_VISION_PIPELINE_DEPTH"] is not None:
            v_dep = parse_int(scope_m["STRATA_VISION_PIPELINE_DEPTH"], -1)
            if v_dep < 1 or v_dep > 2:
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="INVALID_FLAG_VALUE",
                        subject="STRATA_VISION_PIPELINE_DEPTH",
                        message=f"STRATA_VISION_PIPELINE_DEPTH={scope_m['STRATA_VISION_PIPELINE_DEPTH']!r} is out of valid range 1..2.",
                        remedy="Set STRATA_VISION_PIPELINE_DEPTH to 1 (serial) or 2 (overlapped).",
                    )
                )
    if "STRATA_GRAPH_KEY_COLLAPSE" in env and env["STRATA_GRAPH_KEY_COLLAPSE"] is not None:
        gkc = parse_int(env["STRATA_GRAPH_KEY_COLLAPSE"], -1)
        if gkc < 0 or gkc > 2:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="INVALID_FLAG_VALUE",
                    subject="STRATA_GRAPH_KEY_COLLAPSE",
                    message=f"STRATA_GRAPH_KEY_COLLAPSE={env['STRATA_GRAPH_KEY_COLLAPSE']!r} is out of valid range 0..2.",
                    remedy="Set STRATA_GRAPH_KEY_COLLAPSE to 0, 1, or 2.",
                )
            )
    if "STRATA_TOKEN_TREE_ISO2_FORK_THRESH" in env and env["STRATA_TOKEN_TREE_ISO2_FORK_THRESH"] is not None:
        ft = parse_float(env["STRATA_TOKEN_TREE_ISO2_FORK_THRESH"], -1.0)
        if ft < 0.05 or ft > 0.95:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="INVALID_FLAG_VALUE",
                    subject="STRATA_TOKEN_TREE_ISO2_FORK_THRESH",
                    message=f"STRATA_TOKEN_TREE_ISO2_FORK_THRESH={env['STRATA_TOKEN_TREE_ISO2_FORK_THRESH']!r} is outside [0.05, 0.95].",
                    remedy="Set STRATA_TOKEN_TREE_ISO2_FORK_THRESH within [0.05, 0.95] (default 0.60).",
                )
            )

    # 3-Pool/4-Pool MTP must exclude any protected GPU bitmask via STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS.
    mtp_pools = env_int(env, "STRATA_GROUP_DIST_MTP", "STRATA_GROUP_DIST_MTP_POOLS", default=0)
    if protected_gpu_mask and mtp_pools >= 3:
        excl_raw = env_str(env, "STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS") or ""
        excl_devs = {int(tok.strip()) for tok in excl_raw.split(",") if tok.strip().isdigit()}
        missing_prot = [d for d in mask_indices(protected_gpu_mask) if d not in excl_devs]
        if missing_prot:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="PROTECTED_GPU_WEAR",
                    subject="STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS",
                    message=(
                        f"STRATA_GROUP_DIST_MTP={mtp_pools} with protected GPU bitmask 0x{protected_gpu_mask:x} "
                        f"does not exclude protected GPU(s) {missing_prot} via STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS={excl_raw!r}."
                    ),
                    remedy=f"Set STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS={','.join(str(d) for d in mask_indices(protected_gpu_mask))!r}.",
                )
            )

    cli_args_pre = [str(a) for a in (cfg.get("args") or ())]
    if env_truthy(env, "STRATA_QSA_DEC_Q4_VEC128") and any(a in ("--kv-fp8", "--kv-q8") for a in cli_args_pre):
        findings.append(
            Finding(
                severity="FAIL",
                code="MUTUAL_EXCLUSION",
                subject="STRATA_QSA_DEC_Q4_VEC128",
                message="STRATA_QSA_DEC_Q4_VEC128=1 requires Q4_0 KV cache (kv_mode==2); incompatible with --kv-fp8 / --kv-q8.",
                remedy="Remove --kv-fp8/--kv-q8 or set STRATA_QSA_DEC_Q4_VEC128=0.",
            )
        )

    # Wide-window WT=32 pairing rule: S > 16 requires single-pass T=17..32 exact dense kernels.
    wide_mtp = env_int(env, "STRATA_PIPED_MTP_WIDE", default=0)
    piped_mtp = env_int(env, "STRATA_PIPED_MTP", default=0)
    jetspec = env_truthy(env, "STRATA_JETSPEC_BUDGET")
    spec_budget = env_int(env, "STRATA_SPEC_ROW_BUDGET", default=0)
    if (wide_mtp >= 2 or piped_mtp >= 2 or jetspec or spec_budget > 16) and env_int(
        env, "STRATA_T32_DENSE_EXACT", default=0
    ) <= 0:
        findings.append(
            Finding(
                severity="FAIL",
                code="WT32_CLIFF_UNPAIRED",
                subject="STRATA_T32_DENSE_EXACT",
                message=(
                    f"Wide verify window requested (STRATA_PIPED_MTP_WIDE={wide_mtp}, STRATA_PIPED_MTP={piped_mtp}, "
                    f"STRATA_JETSPEC_BUDGET={int(jetspec)}, STRATA_SPEC_ROW_BUDGET={spec_budget}) "
                    "without STRATA_T32_DENSE_EXACT=1, triggering 2x dense weight DRAM reads at n=17..32."
                ),
                remedy="Set STRATA_T32_DENSE_EXACT=1 alongside WT=32 wide windows.",
            )
        )

    # TP sharded head requires --mtp-draft-vocab when --mtp is passed in CLI args.
    cli_args = [str(a) for a in (cfg.get("args") or ())]
    if env_truthy(env, "STRATA_SPLIT_HEAD_TP4") and "--mtp" in cli_args and "--mtp-draft-vocab" not in cli_args:
        findings.append(
            Finding(
                severity="FAIL",
                code="MISSING_CLI_ARG",
                subject="STRATA_SPLIT_HEAD_TP4",
                message="STRATA_SPLIT_HEAD_TP4=1 with --mtp requires --mtp-draft-vocab in config['args'].",
                remedy="Add --mtp-draft-vocab to config['args'] when enabling sharded LM head with MTP.",
            )
        )

    # 3. Protected-GPU hardware wear & VRAM floor laws.
    if env_truthy(env, "STRATA_SPLIT_HEAD_TP4"):
        tp_mask = env_int(env, "STRATA_SPLIT_HEAD_TP4_MASK", default=0xF)
        if protected_gpu_mask and (tp_mask & protected_gpu_mask) != 0:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="PROTECTED_GPU_WEAR",
                    subject="STRATA_SPLIT_HEAD_TP4_MASK",
                    message=(
                        f"STRATA_SPLIT_HEAD_TP4_MASK=0x{tp_mask:x} overlaps protected GPU bitmask "
                        f"0x{protected_gpu_mask:x} (violates zero-extra-wear protection on logical GPU(s) {mask_indices(tp_mask & protected_gpu_mask)})."
                    ),
                    remedy=f"Clear protected bit(s) in STRATA_SPLIT_HEAD_TP4_MASK (e.g. 0x{tp_mask & ~protected_gpu_mask:x}).",
                )
            )
        tp_floor = env_int(env, "STRATA_SPLIT_HEAD_TP4_MIN_FREE_MIB", default=0)
        if tp_floor > 0 and tp_floor < vram_floor_mib:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="VRAM_FLOOR_VIOLATION",
                    subject="STRATA_SPLIT_HEAD_TP4_MIN_FREE_MIB",
                    message=f"STRATA_SPLIT_HEAD_TP4_MIN_FREE_MIB={tp_floor} MiB is below host floor ({vram_floor_mib} MiB).",
                    remedy=f"Raise STRATA_SPLIT_HEAD_TP4_MIN_FREE_MIB >= {vram_floor_mib}.",
                )
            )

    # Park ring per-device floor check (default "600,512,600,600", hard minimum >= 350 MiB).
    if env_truthy(env, "STRATA_PARK_PER_DEVICE_RING"):
        raw_floors = env_str(env, "STRATA_PARK_RING_FLOOR_MIB_BY_DEV")
        if raw_floors:
            floor_vals = [parse_int(tok, -1) for tok in raw_floors.split(",") if tok.strip() != ""]
            for idx, fl in enumerate(floor_vals):
                req_min = 350
                if fl < req_min:
                    findings.append(
                        Finding(
                            severity="FAIL",
                            code="VRAM_FLOOR_VIOLATION",
                            subject=f"STRATA_PARK_RING_FLOOR_MIB_BY_DEV[{idx}]",
                            message=f"Park ring VRAM floor on logical GPU{idx} is {fl} MiB (< required {req_min} MiB).",
                            remedy=f"Set logical GPU{idx} floor >= {req_min} MiB in STRATA_PARK_RING_FLOOR_MIB_BY_DEV.",
                        )
                    )

    # Vision workers must not be placed on a protected GPU.
    if protected_gpu_mask:
        vis_devs_raw = env_str(env, "STRATA_VISION_GPU_DEVS", "STRATA_VISION_GPU_DEV")
        if vis_devs_raw and vis_devs_raw.lower() not in ("auto", "max_free"):
            for tok in vis_devs_raw.split(","):
                tok = tok.strip()
                if tok.isdigit():
                    d = int(tok)
                    if protected_gpu_mask & (1 << d):
                        findings.append(
                            Finding(
                                severity="FAIL",
                                code="PROTECTED_GPU_WEAR",
                                subject="STRATA_VISION_GPU_DEVS",
                                message=f"Vision worker assigned to protected logical GPU{d} (protected mask 0x{protected_gpu_mask:x}).",
                                remedy=f"Remove logical GPU{d} from STRATA_VISION_GPU_DEVS.",
                            )
                        )

    # Hard reserve floor sanity checks (>= 600 MiB general reserve; PLE reserve >= 350 MiB matching kPleVramMinReserveMib).
    ple_res = env_int(env, "STRATA_PLE_VRAM_RESERVE_MIB", default=0)
    if ple_res > 0 and ple_res < 350:
        findings.append(
            Finding(
                severity="FAIL",
                code="VRAM_FLOOR_VIOLATION",
                subject="STRATA_PLE_VRAM_RESERVE_MIB",
                message=f"STRATA_PLE_VRAM_RESERVE_MIB={ple_res} MiB is below 350 MiB safety floor (kPleVramMinReserveMib).",
                remedy="Set STRATA_PLE_VRAM_RESERVE_MIB >= 350.",
            )
        )
    for res_key in ("STRATA_PF_W8A8_RESERVE_MIB", "STRATA_PF_W16_RESERVE_MIB", "STRATA_PF_W8I8_KGRP_RESERVE_MIB"):
        if res_key in env and env[res_key] is not None and str(env[res_key]).strip() != "":
            rv = env_int(env, res_key, default=-1)
            if 0 < rv < 600:
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="VRAM_FLOOR_VIOLATION",
                        subject=res_key,
                        message=f"{res_key}={rv} MiB is below the 600 MiB hard VRAM reserve floor.",
                        remedy=f"Set {res_key} >= 600 (e.g. 1024).",
                    )
                )


def _check_baseline_winners_and_suite_a(
    env: Mapping[str, Any],
    profile: HostProfileSpec,
    *,
    baseline_config: Mapping[str, Any] | None,
    check_profile_baseline: bool,
    allow_drop: set[str],
    suite_a_ref: Mapping[str, Any] | list[Any] | None,
    findings: list[Finding],
) -> None:
    # (a) Baseline winner drop guard.
    required_flags: list[tuple[str, str]] = []
    if baseline_config is not None:
        base_env = baseline_config.get("env") or {}
        for k, v in sorted(base_env.items()):
            ks = str(k)
            if ks.startswith("STRATA_") and is_truthy(v) and ks not in allow_drop:
                required_flags.append((ks, f"baseline config ({ks}={v!r})"))
    elif check_profile_baseline:
        for ks in profile.baseline_winners:
            if ks not in allow_drop:
                required_flags.append((ks, f"{profile.name} profile baseline"))

    for flag, origin in required_flags:
        if flag == "STRATA_PP4_MICRO_CHUNK" and (
            env_int(env, "STRATA_PP4_RAMP_CHUNKS", default=0) > 0
            or env_truthy(env, "STRATA_PREFILL_TAIL_BALANCE")
        ):
            # PP4 ramp chunks / tail balance supersede legacy PP4 micro-chunking cleanly.
            continue
        if not env_truthy(env, flag):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="BASELINE_WINNER_DROPPED",
                    subject=flag,
                    message=f"Required baseline winner {flag} from {origin} was silently dropped or zeroed ({env.get(flag)!r}).",
                    remedy=f"Restore {flag} in config['env'] or pass --allow-drop {flag} for an explicit ablation.",
                )
            )

    # (c) Suite A reference precision provenance match.
    if suite_a_ref is not None:
        if not isinstance(suite_a_ref, Mapping):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="SUITE_A_REF_UNPROVENANCED",
                    subject="suite_a_ref",
                    message="Suite A reference JSON is a bare list without strata_kl_suite_a_v2 handoff provenance metadata.",
                    remedy="Recapture reference with kl_suite_extended.py --envelope so pf_handoff_bf16/dec_handoff_bf16 are pinned.",
                )
            )
            return
        meta = suite_a_ref.get("metadata") if isinstance(suite_a_ref.get("metadata"), Mapping) else suite_a_ref
        if "pf_handoff_bf16" not in meta and "dec_handoff_bf16" not in meta and "ground_truth_fp32" not in meta:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="SUITE_A_REF_UNPROVENANCED",
                    subject="suite_a_ref",
                    message="Suite A reference JSON lacks pf_handoff_bf16 / dec_handoff_bf16 / ground_truth_fp32 provenance fields.",
                    remedy="Use a strata_kl_suite_a_v2 envelope reference snapshot.",
                )
            )
            return

        gt_fp32 = bool(meta.get("ground_truth_fp32", False))
        ref_pf = 0 if gt_fp32 and "pf_handoff_bf16" not in meta else parse_int(meta.get("pf_handoff_bf16"), 0)
        ref_dec = 0 if gt_fp32 and "dec_handoff_bf16" not in meta else parse_int(meta.get("dec_handoff_bf16"), 0)
        cfg_pf = env_int(env, "STRATA_PF_HANDOFF_BF16", default=0)
        cfg_dec = 1 if env_truthy(env, "STRATA_DEC_HANDOFF_BF16", "STRATA_QWEN4_DEC_HANDOFF_BF16") else 0

        if cfg_pf != ref_pf or cfg_dec != ref_dec:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="SUITE_A_HANDOFF_MISMATCH",
                    subject="suite_a_ref",
                    message=(
                        f"Handoff precision mismatch vs Suite A reference: config has "
                        f"PF_HANDOFF_BF16={cfg_pf}, DEC_HANDOFF_BF16={cfg_dec}, but reference has "
                        f"pf_handoff_bf16={ref_pf}, dec_handoff_bf16={ref_dec} (ground_truth_fp32={gt_fp32})."
                    ),
                    remedy="Match config handoff precision to the Suite A reference or select the matching FP32/BF16 reference.",
                )
            )


def _check_w8a8_residency(
    env: Mapping[str, Any],
    engine_log: str,
    expected_w8a8_gpus: int,
    findings: list[Finding],
) -> dict[str, Any]:
    w8a8_env = env_str(env, "STRATA_PF_GEMM_W8A8")
    w8a8_cache_env = env_str(env, "STRATA_PF_W8A8_CACHE")
    w8a8_requested = (w8a8_env is not None and is_truthy(w8a8_env)) and (
        w8a8_cache_env is None or is_truthy(w8a8_cache_env)
    )
    # Also enforce W8A8 check if STRATA_PF_W8A8_RESERVE_MIB is explicitly tuned and W8A8 isn't turned off.
    if not w8a8_requested and "STRATA_PF_W8A8_RESERVE_MIB" in env and (w8a8_env is None or is_truthy(w8a8_env)) and (
        w8a8_cache_env is None or is_truthy(w8a8_cache_env)
    ):
        w8a8_requested = True

    cache_active_lines = re.findall(
        r"prefill gemm:\s*persistent row-scaled W8A8 dense weight cache active\s*\(budget\s+\d+\s+MiB,\s*reserve\s+\d+\s+MiB\)",
        engine_log,
        re.IGNORECASE,
    )
    partial_misses = re.findall(
        r"WARNING:\s*W8A8 dense weight cache partial-miss on dev=(\d+)\s*\(([^)]+)\)",
        engine_log,
        re.IGNORECASE,
    )
    uncached_fallback = re.search(
        r"prefill gemm:\s*W8A8 INT8 Tensor Core path active\s*\([^)]*not bit-exact to FP16\)",
        engine_log,
        re.IGNORECASE,
    )
    cached_tc_active = re.search(
        r"prefill gemm:\s*W8A8 INT8 Tensor Core path active\s*\([^)]*cached weights \+ shared X_i8\)",
        engine_log,
        re.IGNORECASE,
    )

    if w8a8_requested:
        for dev, reason in partial_misses:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="W8A8_PARTIAL_MISS",
                    subject=f"W8A8.dev{dev}",
                    message=f"W8A8 dense weight cache partial-miss on dev={dev} ({reason}).",
                    remedy="Lower STRATA_PF_W8A8_RESERVE_MIB (e.g. 1024, >= 600 floor) or free stage VRAM.",
                )
            )
        if uncached_fallback:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="W8A8_UNCACHED_FALLBACK",
                    subject="W8A8",
                    message="W8A8 fell back to uncached per-call dequant+quant path ('not bit-exact to FP16').",
                    remedy="Verify W8A8 cache budget and VRAM headroom across all stage GPUs.",
                )
            )
        if len(cache_active_lines) < expected_w8a8_gpus:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="W8A8_UNDER_CACHED",
                    subject="W8A8",
                    message=(
                        f"W8A8 persistent dense weight cache activated on {len(cache_active_lines)}/{expected_w8a8_gpus} GPUs "
                        f"(requires >= {expected_w8a8_gpus}/{expected_w8a8_gpus})."
                    ),
                    remedy="Ensure prefill ran across all stages and every GPU has free VRAM > entry + STRATA_PF_W8A8_RESERVE_MIB.",
                )
            )
        if not cached_tc_active:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="W8A8_BANNER_MISSING",
                    subject="W8A8",
                    message="Missing W8A8 cached-weights Tensor Core activation banner ('cached weights + shared X_i8').",
                    remedy="Run at least one prefill prompt and verify STRATA_PF_GEMM_W8A8=1 fired.",
                )
            )

    return {
        "w8a8_requested": w8a8_requested,
        "w8a8_active_gpus": len(cache_active_lines),
        "w8a8_expected_gpus": expected_w8a8_gpus if w8a8_requested else 0,
        "w8a8_partial_misses": len(partial_misses),
    }


def _check_expert_residency(
    engine_log: str,
    expected_experts: int,
    findings: list[Finding],
) -> dict[str, Any]:
    # Per-stage lines:
    # Peer stages (CUDA1..N-1):
    #   strata generate: layer split: CUDA1 runs layers 10-20, expert cache 2816 slots (15.51 GiB), 2816 of its 2816 profiled pairs; slot 0 verified
    # Primary stage (CUDA0) prints its cache on its own line:
    #   strata generate: expert cache 2560 slots, 14.10 GiB of VRAM; policy is
    # Global summary line:
    #   strata generate: every expert is in the GPU caches (10240 of 10240): ...
    stage_matches = re.findall(
        r"layer split:\s*CUDA(\d+)\s+runs\s+layers\s+(\d+)-(\d+),\s*expert cache\s+(\d+)\s+slots[^,]*,\s*(\d+)\s+of\s+its\s+(\d+)\s+profiled\s+pairs",
        engine_log,
        re.IGNORECASE,
    )
    primary_cache_matches = re.findall(
        r"strata\s+generate:\s*expert\s+cache\s+(\d+)\s+slots,\s*[0-9.]+\s+GiB\s+of\s+VRAM",
        engine_log,
        re.IGNORECASE,
    )
    every_expert_matches = re.findall(
        r"every\s+expert\s+is\s+in\s+the\s+GPU\s+caches(?:\s+again)?\s*\((\d+)\s+of\s+(\d+)\)",
        engine_log,
        re.IGNORECASE,
    )
    pct_matches = re.findall(
        r"layer split:\s*(\d+(?:\.\d+)?)%\s+of\s+the\s+experts\s+resident",
        engine_log,
        re.IGNORECASE,
    )
    all_nibble = re.search(
        r"all\s+(\d+)\s+experts\s+of\s+all\s+(\d+)\s+layers\s+are\s+VRAM-resident",
        engine_log,
        re.IGNORECASE,
    )
    hold_matches = re.findall(
        r"the\s+expert\s+caches\s+hold\s+(\d+)\s+of\s+(\d+)\s+slots",
        engine_log,
        re.IGNORECASE,
    )
    all_resident_flag = bool(
        re.search(r"(?:all experts resident|100%\s+VRAM\s+resident:\s*zero-doorbell\s+graph)", engine_log, re.IGNORECASE)
    )

    fallback_patterns = (
        _rx(r"have\s+experts\s+out\s+of\s+VRAM"),
        _rx(r"experts\s+no\s+longer\s+resident"),
        _rx(r"remain\s+on\s+the\s+mmap\s+fallback"),
        _rx(r"0-slot\s+expert\s+cache\s+mode"),
        _rx(r"refuses\s+the\s+start:.*experts\s+out\s+of\s+CUDA"),
        _rx(r"expert\s+cache:\s*no\s+room|expert\s+cache:\s*nothing\s+filled"),
    )
    for pat in fallback_patterns:
        m = pat.search(engine_log)
        if m:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="EXPERTS_NON_RESIDENT_FALLBACK",
                    subject="EXPERT_RESIDENCY",
                    message=f"Detected non-resident expert fallback in engine.log: {m.group(0)!r}.",
                    remedy="Check VRAM headroom, --layer-split balance, and --no-prefill-borrow.",
                )
            )

    resident_total = 0
    profiled_total = 0
    if stage_matches:
        seen_stages: dict[tuple[str, str, str], tuple[int, int]] = {}
        for dev, l0, l1, _slots, res_s, prof_s in stage_matches:
            res_n, prof_n = int(res_s), int(prof_s)
            seen_stages[(dev, l0, l1)] = (res_n, prof_n)
            if res_n < prof_n:
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="EXPERTS_INCOMPLETE_STAGE",
                        subject=f"EXPERT_RESIDENCY.CUDA{dev}",
                        message=f"CUDA{dev} layers {l0}-{l1} has only {res_n}/{prof_n} experts VRAM-resident.",
                        remedy="Rebalance --layer-split or reduce VRAM consumers so every stage holds 100% of its experts.",
                    )
                )
        resident_total = sum(v[0] for v in seen_stages.values())
        profiled_total = sum(v[1] for v in seen_stages.values())
        seen_devs = {dev for dev, _, _ in seen_stages}
        if "0" not in seen_devs and primary_cache_matches:
            primary_slots = int(primary_cache_matches[-1])
            resident_total += primary_slots
            profiled_total += primary_slots
        if every_expert_matches:
            ev_held, ev_total = int(every_expert_matches[-1][0]), int(every_expert_matches[-1][1])
            if ev_held < ev_total:
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="EXPERTS_BELOW_EXPECTED",
                        subject="EXPERT_RESIDENCY",
                        message=f"GPU expert caches report only {ev_held}/{ev_total} experts resident.",
                        remedy="Ensure 100% of experts stay VRAM-resident across all stages.",
                    )
                )
            else:
                resident_total = max(resident_total, ev_held)
                profiled_total = max(profiled_total, ev_total)
        if expected_experts > 0 and resident_total < expected_experts:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="EXPERTS_BELOW_EXPECTED",
                    subject="EXPERT_RESIDENCY",
                    message=f"Only {resident_total}/{expected_experts} experts are VRAM-resident across stages (profiled={profiled_total}).",
                    remedy=f"Ensure all {expected_experts}/{expected_experts} experts are resident in VRAM.",
                )
            )
    elif every_expert_matches:
        ev_held, ev_total = int(every_expert_matches[-1][0]), int(every_expert_matches[-1][1])
        resident_total, profiled_total = ev_held, ev_total
        if ev_held < ev_total or (expected_experts > 0 and ev_held < expected_experts):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="EXPERTS_BELOW_EXPECTED",
                    subject="EXPERT_RESIDENCY",
                    message=f"GPU expert caches report {ev_held}/{ev_total} experts resident (expected >= {expected_experts}).",
                    remedy=f"Ensure all {expected_experts or ev_total} experts fit in VRAM.",
                )
            )
    elif all_nibble:
        resident_total = int(all_nibble.group(1))
        profiled_total = resident_total
        if expected_experts > 0 and resident_total < expected_experts:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="EXPERTS_BELOW_EXPECTED",
                    subject="EXPERT_RESIDENCY",
                    message=f"Only {resident_total}/{expected_experts} experts VRAM-resident.",
                    remedy=f"Ensure all {expected_experts}/{expected_experts} experts fit in VRAM.",
                )
            )
    elif hold_matches:
        held, cap = int(hold_matches[-1][0]), int(hold_matches[-1][1])
        resident_total, profiled_total = held, cap
        if held < cap or (expected_experts > 0 and held < expected_experts):
            findings.append(
                Finding(
                    severity="FAIL",
                    code="EXPERTS_BELOW_EXPECTED",
                    subject="EXPERT_RESIDENCY",
                    message=f"Expert caches hold {held}/{cap} slots (expected >= {expected_experts}).",
                    remedy="Verify VRAM budget so 100% of experts stay VRAM-resident.",
                )
            )
    elif pct_matches:
        pct = float(pct_matches[-1])
        if pct < 100.0:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="EXPERTS_BELOW_100_PCT",
                    subject="EXPERT_RESIDENCY",
                    message=f"Layer split reports only {pct:.1f}% of experts resident (requires 100%).",
                    remedy="Free VRAM or rebalance --layer-split to reach 100% expert residency.",
                )
            )
        resident_total = expected_experts if pct >= 100.0 else 0
        profiled_total = expected_experts
    elif all_resident_flag:
        resident_total = expected_experts
        profiled_total = expected_experts
    else:
        findings.append(
            Finding(
                severity="FAIL",
                code="EXPERT_RESIDENCY_UNPROVEN",
                subject="EXPERT_RESIDENCY",
                message="engine.log contains no expert residency startup lines (cannot prove 100% VRAM residency).",
                remedy="Pass the complete startup engine.log from boot.",
            )
        )

    for pct_s in pct_matches:
        if float(pct_s) < 100.0:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="EXPERTS_BELOW_100_PCT",
                    subject="EXPERT_RESIDENCY",
                    message=f"Layer split reported {float(pct_s):.1f}% expert residency (< 100%).",
                    remedy="Ensure all stages hold 100% of their experts in VRAM.",
                )
            )

    return {
        "experts_resident": resident_total,
        "experts_expected": expected_experts or profiled_total,
        "expert_stages_parsed": len(stage_matches),
    }


def _detect_ple_io_mode(
    cfg: Mapping[str, Any] | None,
    engine_log: str,
    server_log: str = "",
) -> str:
    if cfg:
        for k in ("ple_io", "ple-io"):
            v = cfg.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip().lower()
        for k in ("args", "engine_args", "extra_args", "serve_args", "cmd", "command"):
            raw = cfg.get(k)
            if isinstance(raw, str):
                m = re.search(r"--ple-io(?:\s+|=)(ram|anon|mmap|direct)\b", raw, re.IGNORECASE)
                if m:
                    return m.group(1).lower()
            elif isinstance(raw, (list, tuple)):
                cli_args = [str(a) for a in raw]
                for i, arg in enumerate(cli_args):
                    if arg == "--ple-io" and i + 1 < len(cli_args):
                        return cli_args[i + 1].strip().lower()
                    if arg.startswith("--ple-io="):
                        return arg.split("=", 1)[1].strip().lower()
    for text in (engine_log, server_log):
        if not text:
            continue
        m = re.search(r"PLE\s+table\s+[^(]*\(--ple-io(?:\s+|=)(ram|anon|mmap|direct)\)", text, re.IGNORECASE)
        if m:
            return m.group(1).lower()
        m = re.search(r"--ple-io(?:\s+|=)(ram|anon|mmap|direct)\b", text, re.IGNORECASE)
        if m:
            return m.group(1).lower()
    return ""


def _check_ple_health(
    env: Mapping[str, Any],
    engine_log: str,
    findings: list[Finding],
    cfg: Mapping[str, Any] | None = None,
    server_log: str = "",
) -> dict[str, Any]:
    ple_fail_patterns = (
        (_rx(r"(?:ple_ram|ple_vram|ple_compact|\bPLE\b).*EINVAL|EINVAL.*(?:ple_ram|ple_vram|ple_compact|\bPLE\b)"), "PLE_EINVAL"),
        (_rx(r"strata-agx\s+ple_vram:\s*inactive\s*\(([^)]*)\)"), "PLE_VRAM_INACTIVE"),
        (_rx(r"strata-agx\s+ple_compact:\s*inactive\s*\(([^)]*)\)"), "PLE_COMPACT_INACTIVE"),
        (_rx(r"(?:resident|unlocked\s+mmap)\s+PLE\s+table\s+failed.*keeping\s+direct\s+reads"), "PLE_CPU_DISK_FALLBACK"),
        (_rx(r"PLE\s+table:\s*(?:mmap\s+fallback\s+failed|the\s+lock\s+in\s+RAM\s+failed)"), "PLE_CPU_DISK_FALLBACK"),
        (_rx(r"strata\s+generate:\s*the\s+PLE\s+(?:buffers\s+failed|run\s+is\s+not\s+ready)"), "PLE_INIT_FAILED"),
    )
    for pat, code in ple_fail_patterns:
        m = pat.search(engine_log)
        if m:
            findings.append(
                Finding(
                    severity="FAIL",
                    code=code,
                    subject="PLE",
                    message=f"PLE failure / fallback detected in engine.log: {m.group(0)!r}.",
                    remedy="Check THP/UVA registration, PLE VRAM budgets, and free VRAM reserve (>= 1200 MiB).",
                )
            )

    ple_vram_requested = (
        env_int(env, "STRATA_PLE_VRAM_CACHE_MIB", default=0) > 0
        or env_int(env, "STRATA_PLE_VRAM_PER_GPU_MIB", default=0) > 0
        or bool(env_str(env, "STRATA_PLE_VRAM_PER_GPU_MIB_LIST"))
    )
    ple_compact_requested = env_int(env, "STRATA_PLE_VRAM_COMPACT", default=0) > 0

    ple_io_mode = _detect_ple_io_mode(cfg, engine_log, server_log)

    ple_ram_m = re.search(
        r"strata-agx\s+ple_ram:\s*loaded\s+([0-9.]+)\s+GiB\s+via\s+([^(]+)\(uva_rw=(\d+),\s*subpage=(\d+)\)",
        engine_log,
        re.IGNORECASE,
    )
    if env_truthy(env, "STRATA_PLE_HUGEPAGE_RAM"):
        if not ple_ram_m:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="PLE_RAM_BANNER_MISSING",
                    subject="STRATA_PLE_HUGEPAGE_RAM",
                    message="STRATA_PLE_HUGEPAGE_RAM=1 requested, but 'strata-agx ple_ram: loaded ...' banner is missing.",
                    remedy="Verify hugepage/THP PLE RAM loader ran cleanly at startup.",
                )
            )
        else:
            via = ple_ram_m.group(2).strip()
            uva_rw = int(ple_ram_m.group(3))
            uva_required = (ple_io_mode != "ram") or ple_vram_requested or ple_compact_requested
            if "4 KiB" in via or (uva_required and uva_rw == 0):
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="PLE_RAM_DEGRADED",
                        subject="STRATA_PLE_HUGEPAGE_RAM",
                        message=(
                            f"PLE RAM degraded: loaded via {via!r} with uva_rw={uva_rw} "
                            f"(expected 2 MiB THP{' with uva_rw=1' if uva_required else ''})."
                        ),
                        remedy="Verify transparent hugepages and UVA registration on the host.",
                    )
                )

    ple_vram_m = re.search(
        r"strata-agx\s+ple_vram:\s*(\d+)\s+shards?",
        engine_log,
        re.IGNORECASE,
    )
    ple_compact_m = re.search(
        r"strata-agx\s+ple_compact:\s*(?!inactive)(\d+)\s+shards?|strata-agx\s+ple_compact:.*active",
        engine_log,
        re.IGNORECASE,
    )

    if ple_compact_requested:
        if not ple_compact_m:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="PLE_COMPACT_BANNER_MISSING",
                    subject="STRATA_PLE_VRAM_COMPACT",
                    message="STRATA_PLE_VRAM_COMPACT > 0 requested, but active ple_compact banner is missing.",
                    remedy="Check per-GPU VRAM headroom and BAR1-P2P availability.",
                )
            )
    elif ple_vram_requested:
        if not ple_vram_m or int(ple_vram_m.group(1)) < 1:
            findings.append(
                Finding(
                    severity="FAIL",
                    code="PLE_VRAM_BANNER_MISSING",
                    subject="STRATA_PLE_VRAM_CACHE",
                    message="Distributed PLE VRAM cache requested, but active 'strata-agx ple_vram: <N> shards' banner is missing.",
                    remedy="Verify PLE VRAM per-GPU budgets and reserve floor (>= 1200 MiB).",
                )
            )

    return {
        "ple_ram_active": bool(ple_ram_m),
        "ple_vram_shards": int(ple_vram_m.group(1)) if ple_vram_m else 0,
        "ple_compact_active": bool(ple_compact_m),
    }


def _check_vmswap_and_runtime_alarms(
    engine_log: str,
    server_log: str,
    vision_log: str,
    proc_status: str,
    *,
    max_batch_captures: int,
    max_graph_evictions: int,
    protected_gpu_mask: int,
    env: Mapping[str, Any],
    cfg: Mapping[str, Any],
    findings: list[Finding],
) -> dict[str, Any]:
    combined = "\n".join(x for x in (engine_log, server_log, vision_log, proc_status) if x)

    # 1. VmSwap == 0 gate (match genuine Linux /proc/<pid>/status VmSwap / vmswap_kb / host_swap_mib only;
    #    never match LoRA GPU base-swap buffer `swap_mib=...` telemetry).
    max_swap_kb = 0
    for m in re.finditer(r"\bVmSwap\s*[:=]\s*(\d+)\s*(kB|KiB|MB|MiB|B)?", combined, re.IGNORECASE):
        val = int(m.group(1))
        unit = (m.group(2) or "kB").lower()
        kb = val * 1024 if unit in ("mb", "mib") else (val if unit in ("kb", "kib") else (val + 1023) // 1024)
        max_swap_kb = max(max_swap_kb, kb)
    for m in re.finditer(r"\bvmswap_kb\s*[:=]\s*(\d+)", combined, re.IGNORECASE):
        max_swap_kb = max(max_swap_kb, int(m.group(1)))
    for m in re.finditer(r"\bhost_swap_mib\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", combined, re.IGNORECASE):
        mib = float(m.group(1))
        if mib > 0.0:
            max_swap_kb = max(max_swap_kb, int(mib * 1024.0))
    if max_swap_kb > 0:
        findings.append(
            Finding(
                severity="FAIL",
                code="VMSWAP_NONZERO",
                subject="VmSwap",
                message=f"Non-zero VmSwap detected ({max_swap_kb} kB > 0); engine must run with VmSwap=0.",
                remedy="Investigate host RAM pressure and restore memory.high=max / VmSwap=0.",
            )
        )

    # 2. Graph-capture storm threshold (#1033 check b).
    batch_captures = len(re.findall(r"strata\s+verify:\s*captured\s+the\s+batch\s+window", engine_log, re.IGNORECASE))
    evict_counts = [
        int(m.group(1))
        for m in re.finditer(
            r"strata\s+verify:\s*no\s+VRAM\s+for\s+a\s+new\s+window\s+graph:\s*freed\s+the\s+graphs\s+of\s+(\d+)\s+older\s+batch\s+slot\s+layouts",
            engine_log,
            re.IGNORECASE,
        )
    ]
    total_evictions = sum(evict_counts)
    if batch_captures > max_batch_captures:
        findings.append(
            Finding(
                severity="FAIL",
                code="GRAPH_CAPTURE_STORM",
                subject="BATCH_GRAPH_CAPTURES",
                message=(
                    f"Batch window CUDA Graph capture storm: {batch_captures} captures exceeds threshold "
                    f"<= {max_batch_captures} (evicted layouts={total_evictions})."
                ),
                remedy="Enable STRATA_GRAPH_KEY_COLLAPSE=1, raise STRATA_BATCH_GRAPH_CAP, and verify WT=32 pairing.",
            )
        )
    if total_evictions > max_graph_evictions:
        findings.append(
            Finding(
                severity="FAIL",
                code="GRAPH_EVICTION_STORM",
                subject="BATCH_GRAPH_EVICTIONS",
                message=f"Excessive CUDA Graph LRU evictions: {total_evictions} layouts evicted (> {max_graph_evictions}).",
                remedy="Increase VRAM headroom or STRATA_BATCH_GRAPH_CAP and enable STRATA_GRAPH_KEY_COLLAPSE=1.",
            )
        )

    # 3. Protected GPU runtime log check for TP sharded head shards.
    if protected_gpu_mask:
        for tp_line in re.findall(r"strata-agx:\s*STRATA_SPLIT_HEAD_TP4=1:[^\n]+", engine_log, re.IGNORECASE):
            for dev_s in re.findall(r"\bGPU(\d+)\[", tp_line):
                dev = int(dev_s)
                if protected_gpu_mask & (1 << dev):
                    findings.append(
                        Finding(
                            severity="FAIL",
                            code="PROTECTED_GPU_WEAR_RUNTIME",
                            subject=f"TP_SHARD.GPU{dev}",
                            message=f"Runtime TP sharded head placed a vocab shard on protected logical GPU{dev}: {tp_line.strip()}",
                            remedy=f"Clear bit 0x{1 << dev:x} in STRATA_SPLIT_HEAD_TP4_MASK.",
                        )
                    )

    # 4. Vision GPU-vs-CPU silent fallback check when GPU vision is expected.
    vis_cfg = cfg.get("vision") if isinstance(cfg.get("vision"), Mapping) else {}
    gpu_vision_expected = bool(vis_cfg.get("gpu")) or env_truthy(env, "STRATA_VISION_FORBID_CPU", "STRATA_VISION_GPU_FORCE")
    if gpu_vision_expected:
        vis_text = "\n".join(x for x in (engine_log, server_log, vision_log) if x)
        vis_cpu_fallbacks = (
            _rx(r"strata-vision:\s*own\s+tower[^\n]*on\s+the\s+CPU"),
            _rx(r"images:\s*the\s+picture\s+reader\s+did\s+not\s+start"),
            _rx(r"using\s+the\s+CPU\s+encoder\s+for\s+this\s+picture"),
            _rx(r"the\s+CPU\s+encoder\s+reads\s+it"),
            _rx(r"GPU\s+vision\s+startup\s+failed"),
        )
        for pat in vis_cpu_fallbacks:
            m = pat.search(vis_text)
            if m:
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="VISION_CPU_FALLBACK",
                        subject="VISION",
                        message=f"GPU vision fell back to CPU or failed to start: {m.group(0)!r}.",
                        remedy="Check vision GPU VRAM headroom and strata-vision GPU worker startup logs.",
                    )
                )

    # 5. Severe runtime integrity / LOW-VRAM alarms.
    for pat, code in (
        (_rx(r"SILENT\s+BITFLIP\s+DETECTED|CONFIRMED\s+VRAM\s+CORRUPTION"), "VRAM_CORRUPTION"),
        (_rx(r"of\s+VRAM\s+free\s+with\s+everything\s+loaded\s*-\s*LOW"), "LOW_VRAM_ALARM"),
    ):
        m = pat.search(combined)
        if m:
            findings.append(
                Finding(
                    severity="FAIL",
                    code=code,
                    subject="RUNTIME_HEALTH",
                    message=f"Critical runtime health alarm in logs: {m.group(0)!r}.",
                    remedy="Inspect GPU VRAM health and free headroom before trusting benchmark/serving output.",
                )
            )

    return {
        "max_vmswap_kb": max_swap_kb,
        "batch_window_captures": batch_captures,
        "batch_graph_evictions": total_evictions,
    }


def _check_requested_levers(
    env: Mapping[str, Any],
    vision_env: Mapping[str, Any],
    *,
    engine_log: str,
    server_log: str,
    vision_log: str,
    findings: list[Finding],
) -> tuple[list[str], list[str]]:
    merged_env = dict(env)
    merged_env.update(vision_env)

    logs_by_source = {
        "engine": engine_log,
        "server": server_log,
        "vision": vision_log,
    }

    activated: list[str] = []
    missing: list[str] = []

    def lever_requested(spec: LeverSpec) -> bool:
        for flag in spec.trigger_flags:
            if spec.require_positive_int:
                val = env_float(merged_env, flag, default=0.0)
                if spec.min_value > 0.0:
                    if val >= spec.min_value:
                        return True
                elif val > 0.0:
                    return True
            else:
                if env_truthy(merged_env, flag):
                    return True
        return False

    for spec in LEVER_SPECS:
        if not lever_requested(spec):
            continue
        haystack = "\n".join(logs_by_source[s] for s in spec.sources if logs_by_source.get(s))
        fb_hit = None
        for fb in spec.fallback_patterns:
            m = fb.search(haystack)
            if m:
                fb_hit = m.group(0)
                break
        if fb_hit:
            missing.append(spec.name)
            findings.append(
                Finding(
                    severity="FAIL",
                    code="LEVER_SILENT_FALLBACK",
                    subject=spec.name,
                    message=f"Requested lever {spec.name} ({', '.join(spec.trigger_flags)}) showed fallback/decline warning: {fb_hit!r}.",
                    remedy="Inspect dispatch preconditions and VRAM headroom so the lever fires cleanly.",
                )
            )
            continue

        matched = any(pat.search(haystack) for pat in spec.active_patterns)
        if not matched:
            missing.append(spec.name)
            findings.append(
                Finding(
                    severity="FAIL",
                    code="LEVER_BANNER_MISSING",
                    subject=spec.name,
                    message=(
                        f"Requested lever {spec.name} ({', '.join(spec.trigger_flags)}) is ON in config "
                        f"but emitted NO activation banner in {', '.join(spec.sources)} log(s)."
                    ),
                    remedy=f"Confirm {spec.name} actually dispatched on silicon and emits its 1-line [strata-agx] activation banner.",
                )
            )
            continue

        # Extra cross-checks for TP4 shard count & FlashSampling mode.
        if spec.name == "TP_SHARDED_HEAD":
            tp_m = re.search(
                r"strata-agx:\s*STRATA_SPLIT_HEAD_TP4=1:\s*([2-4])-way\s+vocab-sharded\s+head\s*\(mask=0x([0-9a-f]+),\s*mode=([^)\n]+)[^\n]*",
                haystack,
                re.IGNORECASE,
            )
            if tp_m:
                actual_ways = int(tp_m.group(1))
                tp_full_line = tp_m.group(0)
                req_mask = env_int(merged_env, "STRATA_SPLIT_HEAD_TP4_MASK", default=0)
                if req_mask > 0 and popcount(req_mask) >= 2 and actual_ways != popcount(req_mask):
                    missing.append(spec.name)
                    findings.append(
                        Finding(
                            severity="FAIL",
                            code="TP_SHARD_COUNT_MISMATCH",
                            subject=spec.name,
                            message=(
                                f"STRATA_SPLIT_HEAD_TP4_MASK=0x{req_mask:x} requested {popcount(req_mask)}-way sharded head, "
                                f"but engine activated {actual_ways}-way."
                            ),
                            remedy="Verify per-GPU VRAM headroom against STRATA_SPLIT_HEAD_TP4_MIN_FREE_MIB.",
                        )
                    )
                    continue
                if env_truthy(merged_env, "STRATA_SPLIT_HEAD_FLASH_SAMPLING") and not re.search(
                    r"(?:FlashSample-16B|flash=1)", tp_full_line, re.IGNORECASE
                ):
                    missing.append("SPLIT_HEAD_FLASH_SAMPLING")
                    findings.append(
                        Finding(
                            severity="FAIL",
                            code="FLASH_SAMPLING_INACTIVE",
                            subject="STRATA_SPLIT_HEAD_FLASH_SAMPLING",
                            message=f"STRATA_SPLIT_HEAD_FLASH_SAMPLING=1 requested, but TP head banner did not confirm FlashSampling: {tp_full_line.strip()!r}.",
                            remedy="Verify FlashSampling activated inside TP sharded head.",
                        )
                    )
                    continue
                req_sync = (env_str(merged_env, "STRATA_SPLIT_HEAD_TP4_SYNC_MODE") or "").lower()
                if req_sync in ("sem", "ll") and not re.search(
                    rf"\bsync={re.escape(req_sync)}\b", tp_full_line, re.IGNORECASE
                ):
                    missing.append("SPLIT_HEAD_TP4_SYNC_MODE")
                    findings.append(
                        Finding(
                            severity="FAIL",
                            code="TP_SYNC_MODE_MISMATCH",
                            subject="STRATA_SPLIT_HEAD_TP4_SYNC_MODE",
                            message=f"STRATA_SPLIT_HEAD_TP4_SYNC_MODE={req_sync!r} requested, but TP head banner did not confirm sync={req_sync}: {tp_full_line.strip()!r}.",
                            remedy="Verify direct BAR1-P2P semaphore/LL transport initialized without falling back to events.",
                        )
                    )
                    continue

        # Extra cross-check for GRAPH_KEY_COLLAPSE=2 canonical uniform bucketing mode.
        if spec.name == "GRAPH_KEY_COLLAPSE":
            req_gkc = env_int(merged_env, "STRATA_GRAPH_KEY_COLLAPSE", "STRATA_GRAPH_COLLAPSE", default=0)
            if req_gkc == 2 and not re.search(
                r"graph_key_collapse:\s*active[^\n]*(?:mode=2|canonical)", haystack, re.IGNORECASE
            ):
                missing.append(spec.name)
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="GRAPH_COLLAPSE_MODE_MISMATCH",
                        subject="STRATA_GRAPH_KEY_COLLAPSE",
                        message="STRATA_GRAPH_KEY_COLLAPSE=2 requested, but banner did not confirm mode=2 / canonical-uniform bucketing.",
                        remedy="Verify canonical uniform-width group bucketing initialized cleanly.",
                    )
                )
                continue

        # Extra cross-check for VIT_FP8_TC=3 K_GRP=128 mode & protect_ends parity.
        if spec.name == "VIT_FP8_TC":
            req_fp8 = env_int(merged_env, "STRATA_VIT_FP8_TC", default=0)
            if req_fp8 == 3 and not re.search(
                r"vit_fp8_tc:\s*active[^\n]*\bmode=3\b[^\n]*\bkgrp=128\b", haystack, re.IGNORECASE
            ):
                missing.append(spec.name)
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="VIT_FP8_MODE_MISMATCH",
                        subject="STRATA_VIT_FP8_TC",
                        message="STRATA_VIT_FP8_TC=3 requested, but log banner did not confirm mode=3 with kgrp=128.",
                        remedy="Verify K_GRP=128 block-scaled FP8 ViT GEMM activated on sm_89.",
                    )
                )
                continue

        # Extra check for BM64 skipping 277.6 MiB bit-plane LM head & grammar-mask telemetry when TP4 is off.
        if spec.name == "BM64_ZERO_DRAM" and not env_truthy(merged_env, "STRATA_SPLIT_HEAD_TP4"):
            if re.search(r"strata:\s*exact\s+bit-plane\s+LM\s+head\s+enabled", haystack, re.IGNORECASE):
                missing.append(spec.name)
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="BM64_BITPLANE_NOT_SKIPPED",
                        subject=spec.name,
                        message="STRATA_SPLIT_HEAD_BM64_TOPK64=1 requested, yet upstream bit-plane LM head was allocated anyway.",
                        remedy="Verify native_head.cpp hook skips bitplane allocation when BM64 is active.",
                    )
                )
                continue
            if env_truthy(merged_env, "STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK") and re.search(
                r"split_head_bm64:\s*active[^\n]*\bgmask=0\b", haystack, re.IGNORECASE
            ):
                missing.append(spec.name)
                findings.append(
                    Finding(
                        severity="FAIL",
                        code="BM64_GRAMMAR_MASK_INACTIVE",
                        subject="STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK",
                        message="STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK=1 requested, but split_head_bm64 reported gmask=0.",
                        remedy="Check STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK propagation into SplitHeadBm64State.",
                    )
                )
                continue

        activated.append(spec.name)

    # Dynamic split-L2 lever check (works before and after semantic flag renames).
    split_l2_flags = [k for k, v in merged_env.items() if _is_split_l2_flag(str(k)) and is_truthy(v)]
    if split_l2_flags:
        if _SPLIT_L2_FALLBACK_RE.search(engine_log):
            missing.append("L2_PERSIST_SPLIT")
            findings.append(
                Finding(
                    severity="FAIL",
                    code="LEVER_SILENT_FALLBACK",
                    subject="L2_PERSIST_SPLIT",
                    message=f"Split L2 persist ({', '.join(split_l2_flags)}) was skipped/unsupported in engine.log.",
                    remedy="Verify Linux bare-metal CUDA driver support for cudaLimitPersistingL2CacheSize.",
                )
            )
        elif not _SPLIT_L2_ACTIVE_RE.search(engine_log):
            missing.append("L2_PERSIST_SPLIT")
            findings.append(
                Finding(
                    severity="FAIL",
                    code="LEVER_BANNER_MISSING",
                    subject="L2_PERSIST_SPLIT",
                    message=f"Split L2 persist ({', '.join(split_l2_flags)}) requested ON but no armed/adopted banner found in engine.log.",
                    remedy="Confirm L2 persistence helper initialized on device.",
                )
            )
        else:
            activated.append("L2_PERSIST_SPLIT")

    # Dynamic DMA CE lever check (prefill/vision off-SM copy engine; excludes pieced P2P DMA CE).
    dma_ce_flags = [k for k, v in merged_env.items() if _is_generic_dma_ce_flag(str(k)) and is_truthy(v)]
    if dma_ce_flags:
        hay = "\n".join(x for x in (engine_log, vision_log) if x)
        if _DMA_CE_FALLBACK_RE.search(hay):
            missing.append("DMA_CE")
            findings.append(
                Finding(
                    severity="FAIL",
                    code="LEVER_SILENT_FALLBACK",
                    subject="DMA_CE",
                    message=f"Hardware DMA CE ({', '.join(dma_ce_flags)}) reported fallback/failure.",
                    remedy="Ensure bare-metal asyncEngineCount >= 2 and P2P access is healthy.",
                )
            )
        elif not _DMA_CE_ACTIVE_RE.search(hay):
            missing.append("DMA_CE")
            findings.append(
                Finding(
                    severity="FAIL",
                    code="LEVER_BANNER_MISSING",
                    subject="DMA_CE",
                    message=f"Hardware DMA CE ({', '.join(dma_ce_flags)}) requested ON but no activation banner found.",
                    remedy="Ensure prefill/vision ran on asyncEngineCount >= 2 and emitted [strata-agx] dma_ce: active.",
                )
            )
        else:
            activated.append("DMA_CE")

    return activated, missing


# ---------------------------------------------------------------------------
# Public top-level verification API
# ---------------------------------------------------------------------------

def verify_active_kernels(
    *,
    config: Mapping[str, Any],
    engine_log: str,
    server_log: str = "",
    vision_log: str = "",
    proc_status: str = "",
    host_profile: str = "ada",
    reader_index: ReaderIndex | None = None,
    repo_root: Path = ROOT,
    baseline_config: Mapping[str, Any] | None = None,
    check_profile_baseline: bool = True,
    allow_drop: Sequence[str] = (),
    suite_a_ref: Mapping[str, Any] | list[Any] | None = None,
    protected_gpu_mask: int = 0,
    protected_vram_floor_mib: int = 1200,
    expected_w8a8_gpus: int | None = None,
    expected_experts: int | None = None,
    vram_floor_mib: int | None = None,
    max_batch_captures: int | None = None,
    max_graph_evictions: int | None = None,
    allow_unwired: bool = False,
) -> VerificationReport:
    if host_profile not in HOST_PROFILES:
        raise ValueError(f"Unknown host_profile {host_profile!r}; expected one of {sorted(HOST_PROFILES)}")

    profile = HOST_PROFILES[host_profile]
    eff_w8a8 = expected_w8a8_gpus if expected_w8a8_gpus is not None else profile.expected_w8a8_gpus
    eff_experts = expected_experts if expected_experts is not None else profile.expected_experts
    eff_vram_floor = vram_floor_mib if vram_floor_mib is not None else profile.vram_floor_mib
    eff_max_cap = max_batch_captures if max_batch_captures is not None else profile.max_batch_captures
    eff_max_evict = max_graph_evictions if max_graph_evictions is not None else profile.max_graph_evictions

    engine_text = normalize_eol(engine_log)
    server_text = normalize_eol(server_log)
    vision_text = normalize_eol(vision_log)
    proc_text = normalize_eol(proc_status)

    findings: list[Finding] = []

    # Phase 1: Input integrity & fail-closed empty-log refusal.
    if not isinstance(config, Mapping):
        findings.append(Finding("FAIL", "INVALID_CONFIG", "config", "config.json root must be a JSON object."))
        return VerificationReport(False, host_profile, {"engine_log_lines": 0}, [], [], findings)

    env_raw = config.get("env")
    if not isinstance(env_raw, Mapping):
        findings.append(Finding("FAIL", "INVALID_CONFIG", "config.env", "config.json must contain an 'env' JSON object."))
        env: dict[str, Any] = {}
    else:
        env = {str(k): v for k, v in env_raw.items() if v is not None}

    vis_section = config.get("vision") if isinstance(config.get("vision"), Mapping) else {}
    vis_env_raw = vis_section.get("env") if isinstance(vis_section.get("env"), Mapping) else {}
    vis_env = {str(k): v for k, v in vis_env_raw.items() if v is not None}

    eng_lines = [ln for ln in engine_text.split("\n") if ln.strip()]
    if not eng_lines:
        findings.append(
            Finding(
                severity="FAIL",
                code="EMPTY_ENGINE_LOG",
                subject="engine.log",
                message="engine.log is empty; refusing to return PASS without startup/runtime log evidence.",
                remedy="Capture the full engine stderr log from startup through warm requests.",
            )
        )
    elif not re.search(r"\b(?:strata|strata-agx|prefill gemm|layer split|expert cache)\b", engine_text, re.IGNORECASE):
        findings.append(
            Finding(
                severity="FAIL",
                code="UNRECOGNIZED_ENGINE_LOG",
                subject="engine.log",
                message=f"engine.log ({len(eng_lines)} non-empty lines) contains no recognizable Strata engine output.",
                remedy="Verify the correct engine stderr log file was passed to --engine-log.",
            )
        )

    idx = reader_index if reader_index is not None else build_reader_index(repo_root)
    if idx.scanned_cpp_files == 0 and not idx.register_active and not idx.all_live_readers:
        findings.append(
            Finding(
                severity="FAIL",
                code="EMPTY_READER_INDEX",
                subject="repo_root",
                message=f"Scanned 0 engine source files and 0 settings-register entries under {repo_root}; refusing vacuous flag check.",
                remedy="Pass --repo-root pointing to the Strata-AGX checkout.",
            )
        )

    # Phase 2: Flag reachability.
    flag_counts = _check_flag_reachability(
        env,
        vis_env,
        idx,
        allow_unwired=allow_unwired,
        findings=findings,
    )

    # Phase 3: Conflicts, mutual exclusions & hardware safety.
    _check_conflicts_and_hardware_rules(
        config,
        env,
        profile,
        protected_gpu_mask=protected_gpu_mask,
        protected_vram_floor_mib=protected_vram_floor_mib,
        vram_floor_mib=eff_vram_floor,
        findings=findings,
    )

    # Phase 4: Baseline winner drop guard & Suite A reference provenance.
    _check_baseline_winners_and_suite_a(
        env,
        profile,
        baseline_config=baseline_config,
        check_profile_baseline=check_profile_baseline,
        allow_drop={s.strip() for s in allow_drop if s.strip()},
        suite_a_ref=suite_a_ref,
        findings=findings,
    )

    # Phase 5: W8A8 per-GPU residency.
    w8a8_counts = _check_w8a8_residency(env, engine_text, eff_w8a8, findings)

    # Phase 6: Expert residency (10,240/10,240 or 100%).
    expert_counts = _check_expert_residency(engine_text, eff_experts, findings)

    # Phase 7: PLE health & zero-fallback.
    ple_counts = _check_ple_health(env, engine_text, findings, cfg=config, server_log=server_text)

    # Phase 8: VmSwap, capture storms, protected GPU runtime shards, vision fallback, critical alarms.
    runtime_counts = _check_vmswap_and_runtime_alarms(
        engine_text,
        server_text,
        vision_text,
        proc_text,
        max_batch_captures=eff_max_cap,
        max_graph_evictions=eff_max_evict,
        protected_gpu_mask=protected_gpu_mask,
        env=env,
        cfg=config,
        findings=findings,
    )

    # Phase 9: Requested lever activation banners.
    activated, missing = _check_requested_levers(
        env,
        vis_env,
        engine_log=engine_text,
        server_log=server_text,
        vision_log=vision_text,
        findings=findings,
    )

    fail_count = sum(1 for f in findings if f.severity == "FAIL")
    warn_count = sum(1 for f in findings if f.severity == "WARN")
    counts: dict[str, Any] = {
        "engine_log_lines": len(eng_lines),
        "server_log_lines": len([ln for ln in server_text.split("\n") if ln.strip()]),
        "scanned_cpp_files": idx.scanned_cpp_files,
        "scanned_py_files": idx.scanned_py_files,
        "register_active_flags": len(idx.register_active),
        "levers_activated": len(activated),
        "levers_missing_or_fallback": len(missing),
        "failures": fail_count,
        "warnings": warn_count,
    }
    counts.update(flag_counts)
    counts.update(w8a8_counts)
    counts.update(expert_counts)
    counts.update(ple_counts)
    counts.update(runtime_counts)

    return VerificationReport(
        ok=(fail_count == 0),
        host_profile=host_profile,
        counts=counts,
        activated_levers=activated,
        missing_levers=missing,
        findings=findings,
    )


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def _load_json_file(path: Path, label: str) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return json.loads(read_text_lf(path))


def _format_summary(report: VerificationReport) -> str:
    c = report.counts
    verdict = "PASS" if report.ok else "FAIL"
    lines = [
        (
            f"[verify-active-kernels] {verdict} profile={report.host_profile} "
            f"checked_env={c.get('checked_env_keys', 0)} "
            f"levers={c.get('levers_activated', 0)}/{c.get('levers_activated', 0) + c.get('levers_missing_or_fallback', 0)} "
            f"w8a8_gpus={c.get('w8a8_active_gpus', 0)}/{c.get('w8a8_expected_gpus', 0)} "
            f"experts={c.get('experts_resident', 0)}/{c.get('experts_expected', 0)} "
            f"batch_captures={c.get('batch_window_captures', 0)} "
            f"vmswap_kb={c.get('max_vmswap_kb', 0)} "
            f"failures={c.get('failures', 0)}"
        )
    ]
    if report.activated_levers:
        lines.append("  activated: " + ", ".join(report.activated_levers))
    if report.missing_levers:
        lines.append("  missing/fallback: " + ", ".join(report.missing_levers))
    for f in report.findings:
        tail = f" -> {f.remedy}" if f.remedy else ""
        lines.append(f"  [{f.severity}] {f.code} ({f.subject}): {f.message}{tail}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Fail-closed Strata-AGX engine-log & config active-kernel proof instrument."
    )
    ap.add_argument("--config", type=Path, required=True, help="Path to serving config.json.")
    ap.add_argument("--engine-log", type=Path, required=True, help="Path to engine stderr log.")
    ap.add_argument("--server-log", type=Path, default=None, help="Optional path to server.py log.")
    ap.add_argument("--vision-log", type=Path, default=None, help="Optional path to strata-vision stderr log.")
    ap.add_argument("--proc-status", type=Path, default=None, help="Optional /proc/<pid>/status snapshot for VmSwap check.")
    ap.add_argument("--host-profile", choices=("ada", "ampere", "custom"), default="ada", help="Hardware profile (default: ada).")
    ap.add_argument("--repo-root", type=Path, default=ROOT, help="Path to Strata-AGX checkout (default: auto).")
    ap.add_argument("--settings-register", type=Path, default=None, help="Override path to settings-register.json.")
    ap.add_argument("--baseline-config", type=Path, default=None, help="Baseline config.json whose enabled winners must not be dropped.")
    ap.add_argument("--no-baseline-check", action="store_true", help="Disable default profile baseline-winner drop guard (for default=0 ablations).")
    ap.add_argument("--allow-drop", default="", help="Comma-separated baseline flags explicitly allowed to be dropped.")
    ap.add_argument("--suite-a-ref", type=Path, default=None, help="Optional Suite A v2 reference JSON for handoff precision provenance check.")
    ap.add_argument("--protected-gpu-mask", default="0", help="Hex/int logical GPU bitmask protected from extra LM-head/vision wear (e.g. 0x2).")
    ap.add_argument("--protected-vram-floor-mib", type=int, default=1200, help="VRAM floor MiB enforced on protected GPUs (default: 1200).")
    ap.add_argument("--expected-w8a8-gpus", type=int, default=None, help="Override expected W8A8 cached GPU count.")
    ap.add_argument("--expected-experts", type=int, default=None, help="Override expected VRAM-resident expert count.")
    ap.add_argument("--vram-floor-mib", type=int, default=None, help="Override minimum VRAM floor MiB.")
    ap.add_argument("--max-batch-captures", type=int, default=None, help="Override batch window CUDA graph capture storm threshold.")
    ap.add_argument("--max-graph-evictions", type=int, default=None, help="Override batch graph LRU eviction threshold.")
    ap.add_argument("--allow-unwired", action="store_true", help="Allow standalone-only unwired flags to be set ON.")
    ap.add_argument("--json", dest="json_out", type=Path, default=None, help="Optional path to write JSON report.")
    args = ap.parse_args(argv)

    try:
        cfg = _load_json_file(args.config, "config.json")
        if not args.engine_log.is_file():
            raise FileNotFoundError(f"engine.log not found: {args.engine_log}")
        eng_log = read_text_lf(args.engine_log)
        srv_log = read_text_lf(args.server_log) if (args.server_log and args.server_log.is_file()) else ""
        if args.server_log and not args.server_log.is_file():
            raise FileNotFoundError(f"server.log not found: {args.server_log}")
        vis_log = read_text_lf(args.vision_log) if (args.vision_log and args.vision_log.is_file()) else ""
        if args.vision_log and not args.vision_log.is_file():
            raise FileNotFoundError(f"vision.log not found: {args.vision_log}")
        proc_st = read_text_lf(args.proc_status) if (args.proc_status and args.proc_status.is_file()) else ""
        if args.proc_status and not args.proc_status.is_file():
            raise FileNotFoundError(f"proc_status not found: {args.proc_status}")
        base_cfg = _load_json_file(args.baseline_config, "baseline config") if args.baseline_config else None
        suite_ref = _load_json_file(args.suite_a_ref, "Suite A reference") if args.suite_a_ref else None
        prot_mask = parse_int(args.protected_gpu_mask, 0)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[verify-active-kernels] FAIL INPUT_ERROR: {exc}", file=sys.stderr)
        return 1

    idx = build_reader_index(
        args.repo_root,
        settings_register_path=args.settings_register,
    )
    report = verify_active_kernels(
        config=cfg,
        engine_log=eng_log,
        server_log=srv_log,
        vision_log=vis_log,
        proc_status=proc_st,
        host_profile=args.host_profile,
        reader_index=idx,
        repo_root=args.repo_root,
        baseline_config=base_cfg,
        check_profile_baseline=not args.no_baseline_check,
        allow_drop=[s.strip() for s in args.allow_drop.split(",") if s.strip()],
        suite_a_ref=suite_ref,
        protected_gpu_mask=prot_mask,
        protected_vram_floor_mib=args.protected_vram_floor_mib,
        expected_w8a8_gpus=args.expected_w8a8_gpus,
        expected_experts=args.expected_experts,
        vram_floor_mib=args.vram_floor_mib,
        max_batch_captures=args.max_batch_captures,
        max_graph_evictions=args.max_graph_evictions,
        allow_unwired=args.allow_unwired,
    )

    summary = _format_summary(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8", newline="\n")
    print(summary, file=sys.stdout if report.ok else sys.stderr)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
