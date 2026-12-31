#!/usr/bin/env python3
"""Parameterized Multi-Quant & LoRA Pareto Matrix Auditor and Evaluation Harness.

Provides 100% offline read-only GGUF / PEFT Safetensors header auditing, calibrated multi-GPU
VRAM feasibility checking, theoretical decode/prefill roofline modeling, parameterized live
evaluation orchestration across sibling AGX quality/vision harnesses, and multi-objective
Pareto-frontier dominance ranking with Markdown + JSON receipt generation.

Zero hardcoded LAN IPs, hostnames, credentials, or private filesystem paths: all endpoints,
API keys, and model directories are parameterized via CLI flags or environment variables.

Subcommands:
  - `audit-assets` : Read-only GGUF + PEFT LoRA header audit, kernel coverage %, VRAM matrix,
                     and theoretical roofline (zero GPU load).
  - `rank`         : Compute multi-objective Pareto-frontier dominance ranking from candidate
                     evaluation JSON records and emit JSON + Markdown receipts.
  - `run`          : Execute (or dry-run) a parameterized multi-quant x LoRA evaluation matrix
                     orchestrating Suite A Extended KL, coding AST / tool_call / needle recall
                     (`repeat_penalty=1.0`), 1px micro-text vision OCR, and multi-slot ITL/TTFT.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
from dataclasses import asdict, dataclass
import http.client
import json
import math
import os
from pathlib import Path
import re
import ssl
import struct
import sys
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.parse
import uuid

_TOOLS_AGX_DIR = Path(__file__).resolve().parent
if str(_TOOLS_AGX_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_AGX_DIR))

import bench_vision_fullres_and_concurrency as vision_bench  # noqa: E402
import kl_suite_extended as kl_ext  # noqa: E402
import lora_scale_eval_harness as lora_eval  # noqa: E402

MIB = float(1024 ** 2)
GIB = float(1024 ** 3)
DEFAULT_MIN_HEADROOM_MIB = 600.0
DEFAULT_URL = os.environ.get("STRATA_PARETO_URL", "http://127.0.0.1:8080/v1/chat/completions")
DEFAULT_MODEL = os.environ.get("STRATA_PARETO_MODEL", "model")

# Exact GGUF type table matching engine/include/strata/artifact/gguf_reader.hpp:
# type_id -> (name, elements_per_block, bytes_per_block)
GGUF_TYPE_TABLE: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}

GGUF_NAME_TO_ID: dict[str, int] = {v[0]: k for k, v in GGUF_TYPE_TABLE.items()}

_GGUF_META_SCALAR_FMTS: dict[int, str] = {
    0: "<B",   # U8
    1: "<b",   # I8
    2: "<H",   # U16
    3: "<h",   # I16
    4: "<I",   # U32
    5: "<i",   # I32
    6: "<f",   # F32
    7: "<?",   # BOOL
    10: "<Q",  # U64
    11: "<q",  # I64
    12: "<d",  # F64
}

# AGX MoE CUDA Kernel Coverage Sets (type IDs matching strata::quant::Type)
KSCALAR_2CTA_PREFILL_TYPES: frozenset[int] = frozenset({10, 11, 12, 13, 23, 42})
SIGNED_IQ_2CTA_PREFILL_TYPES: frozenset[int] = frozenset({16, 17, 18, 21, 22, 29})
FULL_2CTA_PREFILL_TYPES: frozenset[int] = KSCALAR_2CTA_PREFILL_TYPES | SIGNED_IQ_2CTA_PREFILL_TYPES
SHORT_BATCH_MMA_DECODE_TYPES: frozenset[int] = frozenset({10, 11, 12, 18, 21, 23})
MARLIN_REPACK_V2_TYPES: frozenset[int] = frozenset({12, 21, 23})

# Exact Marlin pack-trunk40 v2 tile storage overhead multipliers relative to raw GGUF super-blocks:
# Q4_K: 2368/2304 (+2.78%), IQ4_XS: 2240/2176 (+2.94%), IQ3_S: 2240/1760 (+27.27%).
MARLIN_REPACK_OVERHEAD_FRAC: dict[int, float] = {
    12: (2368.0 - 2304.0) / 2304.0,
    23: (2240.0 - 2176.0) / 2176.0,
    21: (2240.0 - 1760.0) / 1760.0,
}

# PEFT LoRA Qwen4-35B-A3B dense/shared_expert target geometry matching peft_lora_loader.hpp
PEFT_TARGET_SPECS: dict[str, tuple[str, int, int]] = {
    "linear_attn.in_proj_qkv": ("kGdnQkv", 2048, 8192),
    "linear_attn.in_proj_z": ("kGdnZ", 2048, 4096),
    "linear_attn.in_proj_a": ("kGdnA", 2048, 32),
    "linear_attn.in_proj_b": ("kGdnB", 2048, 32),
    "linear_attn.out_proj": ("kGdnOut", 4096, 2048),
    "self_attn.q_proj": ("kQsaQ", 2048, 8192),
    "self_attn.k_proj": ("kQsaK", 2048, 512),
    "self_attn.v_proj": ("kQsaV", 2048, 512),
    "self_attn.o_proj": ("kQsaO", 4096, 2048),
    "mlp.gate": ("kMoeGate", 2048, 256),
    "mlp.shared_expert.gate_proj": ("kShGate", 2048, 512),
    "mlp.shared_expert.up_proj": ("kShUp", 2048, 512),
    "mlp.shared_expert.down_proj": ("kShDown", 512, 2048),
}

QWEN4_DENSE_SHEXP_MAX_HOOKS = 310  # 30*5 GDN + 10*4 QSA + 40*3 shared_expert
MAX_SUPPORTED_LORA_RANK = 256

_REJECTED_LORA_SUBTREES = (
    "mtp.",
    "visual.",
    "vision_tower.",
    "vision_model.",
    "mm_projector.",
)


# ----------------------------------------------------------------------------
# Hardware Profiles & Calibrated VRAM Accounting
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class HardwareProfile:
    name: str
    arch: str
    n_gpus: int
    vram_per_gpu_mib: float
    driver_and_runtime_overhead_mib: float
    layer_splits: tuple[int, ...]
    batch_slots: int
    max_context: int
    kv_resident: int
    mem_bw_gb_s_per_gpu: float
    int8_tops_per_gpu: float
    prefill_buf_mib: float = 1004.0
    verify_win_mib: float = 97.9
    allocator_slack_mib: float = 235.0
    w8a8_cache_mib: float = 1536.0
    w8a8_reserve_mib: float = 1024.0
    ple_vram_mib: float = 0.0
    group_dist_mtp: bool = False
    min_headroom_floor_mib: float = DEFAULT_MIN_HEADROOM_MIB


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "ada_4x4090_24x262k": HardwareProfile(
        name="ada_4x4090_24x262k",
        arch="sm_89",
        n_gpus=4,
        vram_per_gpu_mib=24564.0,
        driver_and_runtime_overhead_mib=1220.0,
        layer_splits=(10, 20, 32),
        batch_slots=24,
        max_context=262144,
        kv_resident=262144,
        mem_bw_gb_s_per_gpu=960.0,
        int8_tops_per_gpu=660.6,
        w8a8_cache_mib=1536.0,
        w8a8_reserve_mib=1024.0,
        ple_vram_mib=2056.0,
        group_dist_mtp=True,
        min_headroom_floor_mib=DEFAULT_MIN_HEADROOM_MIB,
    ),
    "ada_4x4090_24x262k_s9_21_33": HardwareProfile(
        name="ada_4x4090_24x262k_s9_21_33",
        arch="sm_89",
        n_gpus=4,
        vram_per_gpu_mib=24564.0,
        driver_and_runtime_overhead_mib=1220.0,
        layer_splits=(9, 21, 33),
        batch_slots=24,
        max_context=262144,
        kv_resident=262144,
        mem_bw_gb_s_per_gpu=960.0,
        int8_tops_per_gpu=660.6,
        w8a8_cache_mib=1536.0,
        w8a8_reserve_mib=1024.0,
        ple_vram_mib=2056.0,
        group_dist_mtp=True,
        min_headroom_floor_mib=DEFAULT_MIN_HEADROOM_MIB,
    ),
    "ampere_2x3090_12x262k_fullkv": HardwareProfile(
        name="ampere_2x3090_12x262k_fullkv",
        arch="sm_86",
        n_gpus=2,
        vram_per_gpu_mib=24576.0,
        driver_and_runtime_overhead_mib=1400.0,
        layer_splits=(20,),
        batch_slots=12,
        max_context=262144,
        kv_resident=262144,
        mem_bw_gb_s_per_gpu=888.0,
        int8_tops_per_gpu=284.0,
        w8a8_cache_mib=1536.0,
        w8a8_reserve_mib=1024.0,
        ple_vram_mib=0.0,
        group_dist_mtp=False,
        min_headroom_floor_mib=DEFAULT_MIN_HEADROOM_MIB,
    ),
    "ampere_2x3090_12x262k_kv131k": HardwareProfile(
        name="ampere_2x3090_12x262k_kv131k",
        arch="sm_86",
        n_gpus=2,
        vram_per_gpu_mib=24576.0,
        driver_and_runtime_overhead_mib=1400.0,
        layer_splits=(20,),
        batch_slots=12,
        max_context=262144,
        kv_resident=131072,
        mem_bw_gb_s_per_gpu=888.0,
        int8_tops_per_gpu=284.0,
        w8a8_cache_mib=1536.0,
        w8a8_reserve_mib=1024.0,
        ple_vram_mib=0.0,
        group_dist_mtp=False,
        min_headroom_floor_mib=DEFAULT_MIN_HEADROOM_MIB,
    ),
}


def kv_bytes_per_cell_per_layer(kv_mode: str, n_head_kv: int = 2, head_dim: int = 256) -> int:
    """Exact KV pool bytes per cell per QSA layer (matches engine/include/strata/program/kve3_auto.hpp)."""
    mode = kv_mode.strip().lower()
    if n_head_kv <= 0 or head_dim <= 0:
        raise ValueError("n_head_kv and head_dim must be positive")
    if mode == "q4_0":
        return n_head_kv * (head_dim // 32) * 18 * 2
    if mode == "k8v4":
        return n_head_kv * head_dim + n_head_kv * (head_dim // 64) * 2 + n_head_kv * (head_dim // 32) * 18
    if mode in ("int8", "q8_0"):
        return n_head_kv * head_dim * 2 + n_head_kv * (head_dim // 64) * 4
    if mode == "fp8":
        return n_head_kv * head_dim * 2 + n_head_kv * (head_dim // 64) * 4
    if mode in ("fp16", "f16", "bf16"):
        return n_head_kv * head_dim * 4
    raise ValueError(f"Unsupported kv_mode: {kv_mode!r}")


# ----------------------------------------------------------------------------
# Read-Only GGUF Header Parser & Tensor Audit
# ----------------------------------------------------------------------------

def _read_exact(fh: Any, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise EOFError(f"Unexpected EOF: needed {n} bytes, got {len(data)}")
    return data


def _read_gguf_string(fh: Any) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _read_gguf_meta_value(fh: Any, vtype: int) -> Any:
    if vtype == 8:
        return _read_gguf_string(fh)
    if vtype == 9:
        etype, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if etype in _GGUF_META_SCALAR_FMTS:
            sz = struct.calcsize(_GGUF_META_SCALAR_FMTS[etype])
            if count > 64:
                fh.seek(count * sz, os.SEEK_CUR)
                return f"<array[{count}] type={etype}>"
            return [struct.unpack(_GGUF_META_SCALAR_FMTS[etype], _read_exact(fh, sz))[0] for _ in range(count)]
        if etype == 8:
            if count > 32:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", _read_exact(fh, 8))
                    fh.seek(slen, os.SEEK_CUR)
                return f"<str_array[{count}]>"
            return [_read_gguf_string(fh) for _ in range(count)]
        return [_read_gguf_meta_value(fh, etype) for _ in range(count)]
    fmt = _GGUF_META_SCALAR_FMTS.get(vtype)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF metadata type id: {vtype}")
    return struct.unpack(fmt, _read_exact(fh, struct.calcsize(fmt)))[0]


def tensor_nbytes(dims: Sequence[int], qtype: int) -> int:
    nelem = 1
    for d in dims:
        nelem *= int(d)
    info = GGUF_TYPE_TABLE.get(int(qtype))
    if info is None:
        return 0
    _, block_elems, block_bytes = info
    if block_elems <= 1:
        return nelem * block_bytes
    if nelem % block_elems != 0:
        return ((nelem + block_elems - 1) // block_elems) * block_bytes
    return (nelem // block_elems) * block_bytes


def classify_gguf_tensor(name: str) -> tuple[int | None, str]:
    m = re.match(r"^blk\.(\d+)\.(.+)$", name)
    if not m:
        if any(tok in name for tok in ("token_embd", "per_layer_token_embd", "output")):
            return None, "embed_head"
        return None, "other"
    layer = int(m.group(1))
    suffix = m.group(2)
    if suffix in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_gate_up_exps.weight"):
        return layer, "moe_gu"
    if suffix == "ffn_down_exps.weight":
        return layer, "moe_down"
    if "shexp" in suffix or suffix == "ffn_gate_inp.weight":
        return layer, "shared_or_router"
    if any(tok in suffix for tok in ("norm", "bias", "ssm_conv1d", "ssm_a", "ssm_dt", "scale")):
        return layer, "norms_misc"
    return layer, "dense_proj"


def parse_gguf_header(path: str | Path) -> dict[str, Any]:
    """Read ONLY the GGUF v2/v3 header (metadata + tensor directory); zero weight reads."""
    p = Path(path)
    st = p.stat()
    with p.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic {magic!r} in {p}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {p}")

        metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_string(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            val = _read_gguf_meta_value(fh, vtype)
            if not key.startswith("tokenizer."):
                metadata[key] = val

        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_gguf_string(fh)
            (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
            dims = [int(struct.unpack("<Q", _read_exact(fh, 8))[0]) for _ in range(n_dims)]
            qtype, offset = struct.unpack("<IQ", _read_exact(fh, 12))
            tname = GGUF_TYPE_TABLE.get(qtype, (f"UNKNOWN_{qtype}", 1, 0))[0]
            nbytes = tensor_nbytes(dims, qtype)
            nelem = 1
            for d in dims:
                nelem *= d
            layer, role = classify_gguf_tensor(name)
            tensors.append(
                {
                    "name": name,
                    "dims": dims,
                    "nelem": nelem,
                    "type_id": int(qtype),
                    "type": tname,
                    "bytes": nbytes,
                    "offset": int(offset),
                    "layer": layer,
                    "role": role,
                }
            )

    return {
        "file_name": p.name,
        "file_bytes": int(st.st_size),
        "file_gib": round(st.st_size / GIB, 4),
        "gguf_version": int(version),
        "n_tensors": int(n_tensors),
        "n_kv": int(n_kv),
        "metadata": metadata,
        "tensors": tensors,
    }


def compute_kernel_coverage(layers: Mapping[int, dict[str, Any]], trunk_layers: int = 40) -> dict[str, Any]:
    """Compute exact AGX MoE kernel coverage across trunk layers `0..trunk_layers-1` and optional MTP."""
    def _eval_set(allowed: frozenset[int], *, include_marlin_overhead: bool = False) -> dict[str, Any]:
        pairs_ok = 0
        mats_ok = 0
        bytes_ok = 0
        total_layers = 0
        total_mats = 0
        total_bytes = 0
        uncovered_layers: list[str] = []
        marlin_extra_bytes = 0.0

        for lyr in range(trunk_layers):
            info = layers.get(lyr)
            if not info or not info.get("moe_gu_type_ids") or not info.get("moe_down_type_ids"):
                continue
            total_layers += 1
            total_mats += 2
            gu_id = int(info["moe_gu_type_ids"][0])
            dn_id = int(info["moe_down_type_ids"][0])
            gu_name = GGUF_TYPE_TABLE.get(gu_id, (f"T{gu_id}", 1, 0))[0]
            dn_name = GGUF_TYPE_TABLE.get(dn_id, (f"T{dn_id}", 1, 0))[0]
            gu_b = int(info["moe_gu_bytes"])
            dn_b = int(info["moe_down_bytes"])
            total_bytes += gu_b + dn_b

            gu_ok = gu_id in allowed
            dn_ok = dn_id in allowed
            if gu_ok and dn_ok:
                pairs_ok += 1
            else:
                uncovered_layers.append(f"L{lyr:02d}({gu_name}/{dn_name})")
            if gu_ok:
                mats_ok += 1
                bytes_ok += gu_b
                if include_marlin_overhead:
                    marlin_extra_bytes += gu_b * MARLIN_REPACK_OVERHEAD_FRAC.get(gu_id, 0.0)
            if dn_ok:
                mats_ok += 1
                bytes_ok += dn_b
                if include_marlin_overhead:
                    marlin_extra_bytes += dn_b * MARLIN_REPACK_OVERHEAD_FRAC.get(dn_id, 0.0)

        out: dict[str, Any] = {
            "trunk_layers_audited": total_layers,
            "pair_covered": pairs_ok,
            "pair_coverage_pct": round((100.0 * pairs_ok / total_layers), 2) if total_layers else 0.0,
            "matrix_covered": mats_ok,
            "matrix_total": total_mats,
            "matrix_coverage_pct": round((100.0 * mats_ok / total_mats), 2) if total_mats else 0.0,
            "moe_byte_coverage_pct": round((100.0 * bytes_ok / total_bytes), 2) if total_bytes else 0.0,
            "uncovered_layers": uncovered_layers,
        }
        if include_marlin_overhead:
            out["marlin_repack_overhead_mib"] = round(marlin_extra_bytes / MIB, 2)
        return out

    mtp_info = layers.get(trunk_layers)
    mtp_cov: dict[str, Any] | None = None
    if mtp_info and mtp_info.get("moe_gu_type_ids") and mtp_info.get("moe_down_type_ids"):
        gu_id = int(mtp_info["moe_gu_type_ids"][0])
        dn_id = int(mtp_info["moe_down_type_ids"][0])
        mtp_cov = {
            "layer": trunk_layers,
            "gu_type": GGUF_TYPE_TABLE.get(gu_id, (f"T{gu_id}", 1, 0))[0],
            "down_type": GGUF_TYPE_TABLE.get(dn_id, (f"T{dn_id}", 1, 0))[0],
            "kscalar_2cta_prefill": gu_id in KSCALAR_2CTA_PREFILL_TYPES and dn_id in KSCALAR_2CTA_PREFILL_TYPES,
            "signed_iq_2cta_prefill": gu_id in FULL_2CTA_PREFILL_TYPES and dn_id in FULL_2CTA_PREFILL_TYPES,
            "short_batch_mma_decode": gu_id in SHORT_BATCH_MMA_DECODE_TYPES and dn_id in SHORT_BATCH_MMA_DECODE_TYPES,
            "marlin_repack_v2": gu_id in MARLIN_REPACK_V2_TYPES and dn_id in MARLIN_REPACK_V2_TYPES,
        }

    return {
        "kscalar_2cta_prefill": _eval_set(KSCALAR_2CTA_PREFILL_TYPES),
        "signed_iq_2cta_prefill": _eval_set(FULL_2CTA_PREFILL_TYPES),
        "short_batch_mma_decode": _eval_set(SHORT_BATCH_MMA_DECODE_TYPES),
        "marlin_repack_v2": _eval_set(MARLIN_REPACK_V2_TYPES, include_marlin_overhead=True),
        "mtp_layer": mtp_cov,
    }


def audit_gguf_checkpoint(path: str | Path, *, trunk_layers: int = 40) -> dict[str, Any]:
    """Perform a full read-only GGUF layer-type, weight-size, and kernel-coverage audit."""
    hdr = parse_gguf_header(path)
    type_counts: Counter[str] = Counter()
    type_bytes: Counter[str] = Counter()
    role_bytes: Counter[str] = Counter()
    moe_pair_counts: Counter[str] = Counter()
    dense_type_bytes: Counter[str] = Counter()
    shared_type_bytes: Counter[str] = Counter()

    layers_acc: dict[int, dict[str, Any]] = {}
    non_layer_summary: list[dict[str, Any]] = []
    trunk_gpu_bytes = 0
    trunk_gpu_params = 0
    output_head_type = "UNKNOWN"
    output_head_bytes = 0
    token_embd_bytes = 0

    for t in hdr["tensors"]:
        tname = t["type"]
        nb = int(t["bytes"])
        ne = int(t["nelem"])
        lyr = t["layer"]
        role = t["role"]

        type_counts[tname] += 1
        type_bytes[tname] += nb
        role_bytes[role] += nb

        if lyr is None:
            non_layer_summary.append(
                {
                    "name": t["name"],
                    "type": tname,
                    "dims": t["dims"],
                    "bytes": nb,
                    "mib": round(nb / MIB, 2),
                }
            )
            if t["name"] == "output.weight":
                output_head_type = tname
                output_head_bytes = nb
                trunk_gpu_bytes += nb
                trunk_gpu_params += ne
            elif t["name"] == "token_embd.weight":
                token_embd_bytes = nb
            elif t["name"] != "per_layer_token_embd.weight":
                trunk_gpu_bytes += nb
                trunk_gpu_params += ne
            continue

        entry = layers_acc.setdefault(
            int(lyr),
            {
                "layer": int(lyr),
                "is_qsa": (int(lyr) < trunk_layers and ((int(lyr) + 1) % 4 == 0)),
                "moe_gu_type_ids": set(),
                "moe_down_type_ids": set(),
                "dense_type_bytes": Counter(),
                "shared_type_bytes": Counter(),
                "moe_gu_bytes": 0,
                "moe_down_bytes": 0,
                "dense_bytes": 0,
                "shared_bytes": 0,
                "norms_bytes": 0,
                "total_bytes": 0,
                "tensor_count": 0,
            },
        )
        entry["tensor_count"] += 1
        entry["total_bytes"] += nb
        if lyr < trunk_layers:
            trunk_gpu_bytes += nb
            trunk_gpu_params += ne
        if role == "moe_gu":
            entry["moe_gu_type_ids"].add(int(t["type_id"]))
            entry["moe_gu_bytes"] += nb
        elif role == "moe_down":
            entry["moe_down_type_ids"].add(int(t["type_id"]))
            entry["moe_down_bytes"] += nb
        elif role == "dense_proj":
            entry["dense_type_bytes"][tname] += nb
            entry["dense_bytes"] += nb
            if lyr < trunk_layers:
                dense_type_bytes[tname] += nb
        elif role == "shared_or_router":
            entry["shared_type_bytes"][tname] += nb
            entry["shared_bytes"] += nb
            if lyr < trunk_layers:
                shared_type_bytes[tname] += nb
        else:
            entry["norms_bytes"] += nb

    layers_out: dict[int, dict[str, Any]] = {}
    trunk_moe_bytes = 0
    trunk_dense_bytes = 0
    trunk_shared_bytes = 0
    for lyr in sorted(layers_acc):
        e = layers_acc[lyr]
        gu_ids = sorted(e["moe_gu_type_ids"])
        dn_ids = sorted(e["moe_down_type_ids"])
        gu_names = [GGUF_TYPE_TABLE.get(i, (f"T{i}", 1, 0))[0] for i in gu_ids]
        dn_names = [GGUF_TYPE_TABLE.get(i, (f"T{i}", 1, 0))[0] for i in dn_ids]
        moe_tot = int(e["moe_gu_bytes"]) + int(e["moe_down_bytes"])
        if lyr < trunk_layers:
            trunk_moe_bytes += moe_tot
            trunk_dense_bytes += int(e["dense_bytes"])
            trunk_shared_bytes += int(e["shared_bytes"])
            if gu_names and dn_names:
                moe_pair_counts[f"{gu_names[0]}/{dn_names[0]}"] += 1
        layers_out[lyr] = {
            "layer": lyr,
            "is_qsa": bool(e["is_qsa"]),
            "moe_gu_type_ids": gu_ids,
            "moe_gu_types": gu_names,
            "moe_down_type_ids": dn_ids,
            "moe_down_types": dn_names,
            "moe_gu_bytes": int(e["moe_gu_bytes"]),
            "moe_down_bytes": int(e["moe_down_bytes"]),
            "moe_total_bytes": moe_tot,
            "dense_bytes": int(e["dense_bytes"]),
            "shared_bytes": int(e["shared_bytes"]),
            "norms_bytes": int(e["norms_bytes"]),
            "total_bytes": int(e["total_bytes"]),
            "dense_type_bytes": dict(e["dense_type_bytes"]),
            "shared_type_bytes": dict(e["shared_type_bytes"]),
            "tensor_count": int(e["tensor_count"]),
        }

    q8_dense_b = int(dense_type_bytes.get("Q8_0", 0))
    bf16_dense_b = int(dense_type_bytes.get("BF16", 0))
    quant_dense_total = max(1, trunk_dense_bytes - bf16_dense_b)
    dense_q8_purity_pct = round(100.0 * q8_dense_b / quant_dense_total, 2) if trunk_dense_bytes > 0 else 0.0

    bpw_excl_embed = round((8.0 * trunk_gpu_bytes / trunk_gpu_params), 3) if trunk_gpu_params > 0 else 0.0
    coverage = compute_kernel_coverage(layers_out, trunk_layers=trunk_layers)

    return {
        "file_name": hdr["file_name"],
        "file_bytes": hdr["file_bytes"],
        "file_gib": hdr["file_gib"],
        "gguf_version": hdr["gguf_version"],
        "n_tensors": hdr["n_tensors"],
        "n_kv": hdr["n_kv"],
        "has_mtp_blk40": trunk_layers in layers_out,
        "trunk_layers_present": sum(1 for l in range(trunk_layers) if l in layers_out),
        "trunk_on_gpu_gib": round(trunk_gpu_bytes / GIB, 4),
        "trunk_moe_gib": round(trunk_moe_bytes / GIB, 4),
        "trunk_dense_gib": round(trunk_dense_bytes / GIB, 4),
        "trunk_shared_gib": round(trunk_shared_bytes / GIB, 4),
        "token_embd_mib": round(token_embd_bytes / MIB, 2),
        "output_head_type": output_head_type,
        "output_head_mib": round(output_head_bytes / MIB, 2),
        "bpw_excl_embed": bpw_excl_embed,
        "dense_q8_native_pct": dense_q8_purity_pct,
        "dense_type_mib": {k: round(v / MIB, 2) for k, v in sorted(dense_type_bytes.items(), key=lambda kv: -kv[1])},
        "moe_pair_counts": dict(moe_pair_counts),
        "type_counts": dict(type_counts),
        "type_gib": {k: round(v / GIB, 4) for k, v in sorted(type_bytes.items(), key=lambda kv: -kv[1])},
        "role_gib": {k: round(v / GIB, 4) for k, v in role_bytes.items()},
        "kernel_coverage": coverage,
        "non_layer_tensors": non_layer_summary,
        "layers": {str(k): v for k, v in layers_out.items()},
    }


# ----------------------------------------------------------------------------
# Read-Only PEFT Safetensors LoRA Auditor
# ----------------------------------------------------------------------------

def parse_peft_key(key: str) -> tuple[str, Any]:
    """Mirror engine/include/strata/agx/peft_lora_loader.hpp::parse_peft_module_key."""
    if key.startswith("layers."):
        pos = 7
    else:
        idx = key.find(".layers.")
        if idx < 0:
            return ("ignored", "missing_layers_prefix")
        prefix = key[: idx + 1]
        if any(bad in prefix for bad in _REJECTED_LORA_SUBTREES):
            return ("rejected_subtree", prefix)
        pos = idx + 8

    dot = key.find(".", pos)
    if dot <= pos:
        return ("ignored", "missing_layer_index")
    layer_str = key[pos:dot]
    if not layer_str.isdigit():
        return ("ignored", "non_numeric_layer")
    layer = int(layer_str)
    rest = key[dot + 1 :]

    for marker, is_a in ((".lora_A", True), (".lora_B", False), (".lora_a", True), (".lora_b", False)):
        mpos = rest.rfind(marker)
        if mpos >= 0:
            tail = rest[mpos + len(marker) :]
            if tail and tail != ".weight":
                if len(tail) <= 8 or not tail.startswith(".") or not tail.endswith(".weight"):
                    return ("ignored", "invalid_tail")
                mid = tail[1:-7]
                if not mid or "." in mid:
                    return ("ignored", "invalid_adapter_tag")
            mod = rest[:mpos]
            if mod in PEFT_TARGET_SPECS:
                return ("ok", (layer, mod, is_a))
            return ("unmapped_module", mod)
    return ("ignored", "not_lora_ab")


def audit_lora_adapter(
    path: str | Path,
    *,
    n_layers: int = 40,
    max_rank: int = MAX_SUPPORTED_LORA_RANK,
) -> dict[str, Any]:
    """Read-only header audit of a PEFT LoRA directory or `adapter_model.safetensors`."""
    p = Path(path)
    if p.is_dir():
        sf_path = p / "adapter_model.safetensors"
        cfg_path = p / "adapter_config.json"
        adapter_name = p.name
    else:
        sf_path = p
        cfg_path = p.parent / "adapter_config.json"
        adapter_name = p.parent.name

    if not sf_path.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {sf_path}")

    cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    st = sf_path.stat()
    with sf_path.open("rb") as fh:
        (hdr_len,) = struct.unpack("<Q", _read_exact(fh, 8))
        if hdr_len == 0 or hdr_len > (128 << 20):
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {sf_path}")
        hdr = json.loads(_read_exact(fh, hdr_len).decode("utf-8"))

    hdr.pop("__metadata__", None)

    dtypes: Counter[str] = Counter()
    module_counts: Counter[str] = Counter()
    ranks_observed: set[int] = set()
    layers_seen: set[int] = set()
    pairs: dict[tuple[int, str], dict[str, list[int]]] = defaultdict(dict)
    skipped: list[dict[str, Any]] = []
    dim_mismatches: list[dict[str, Any]] = []
    out_of_range_layers: list[int] = []
    total_params = 0
    payload_bytes = 0

    for key, meta in hdr.items():
        dtype = str(meta["dtype"])
        shape = [int(x) for x in meta["shape"]]
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        dtypes[dtype] += 1
        payload_bytes += max(0, off1 - off0)
        nelem = 1
        for d in shape:
            nelem *= d
        total_params += nelem

        status, detail = parse_peft_key(key)
        if status != "ok":
            skipped.append({"key": key, "status": status, "detail": detail})
            continue
        layer, mod, is_a = detail
        if layer < 0 or layer >= n_layers:
            out_of_range_layers.append(layer)
            continue
        layers_seen.add(layer)
        pairs[(layer, mod)]["A" if is_a else "B"] = shape
        if is_a and shape:
            ranks_observed.add(int(shape[0]))
            module_counts[mod] += 1

    complete_hooks = 0
    incomplete_hooks = 0
    delta_fp32_bytes = 0
    delta_fp16_bytes = 0
    rank_limit_exceeded = False

    for (layer, mod), ab in sorted(pairs.items()):
        if "A" not in ab or "B" not in ab:
            incomplete_hooks += 1
            continue
        a_sh, b_sh = ab["A"], ab["B"]
        if len(a_sh) != 2 or len(b_sh) != 2 or a_sh[0] != b_sh[1]:
            dim_mismatches.append({"layer": layer, "module": mod, "A": a_sh, "B": b_sh, "reason": "rank_mismatch"})
            continue
        rank, in_dim, out_dim = a_sh[0], a_sh[1], b_sh[0]
        if rank <= 0 or rank > max_rank:
            rank_limit_exceeded = True
        _, exp_in, exp_out = PEFT_TARGET_SPECS[mod]
        if in_dim != exp_in or out_dim != exp_out:
            dim_mismatches.append(
                {"layer": layer, "module": mod, "A": a_sh, "B": b_sh, "expected_in_out": [exp_in, exp_out]}
            )
            continue
        complete_hooks += 1
        elems = rank * in_dim + out_dim * rank
        delta_fp32_bytes += elems * 4
        delta_fp16_bytes += elems * 2

    cfg_r = int(cfg.get("r") or (next(iter(ranks_observed)) if len(ranks_observed) == 1 else 0))
    cfg_alpha = float(cfg.get("lora_alpha") if cfg.get("lora_alpha") is not None else cfg_r)
    use_rslora = bool(cfg.get("use_rslora", False))
    use_dora = bool(cfg.get("use_dora", False))
    base_scale = (cfg_alpha / math.sqrt(cfg_r)) if (use_rslora and cfg_r > 0) else ((cfg_alpha / cfg_r) if cfg_r > 0 else 0.0)

    full_dense_shexp_mods = {k for k in PEFT_TARGET_SPECS if k != "mlp.gate"}
    missing_from_310 = sorted(full_dense_shexp_mods - set(module_counts))
    compatible = (
        complete_hooks > 0
        and incomplete_hooks == 0
        and len(dim_mismatches) == 0
        and len(out_of_range_layers) == 0
        and not rank_limit_exceeded
        and not use_dora
    )

    return {
        "name": adapter_name,
        "file_bytes": int(st.st_size),
        "file_mib": round(st.st_size / MIB, 3),
        "rank_config": cfg_r,
        "ranks_observed": sorted(ranks_observed),
        "lora_alpha": cfg_alpha,
        "base_alpha_scale": round(base_scale, 4),
        "use_rslora": use_rslora,
        "use_dora": use_dora,
        "lora_dropout": float(cfg.get("lora_dropout") or 0.0),
        "total_tensors": len(hdr),
        "total_params": total_params,
        "payload_bytes": payload_bytes,
        "dtypes": dict(dtypes),
        "layers_covered": len(layers_seen),
        "layer_range": [min(layers_seen), max(layers_seen)] if layers_seen else [],
        "complete_hooks": complete_hooks,
        "incomplete_hooks": incomplete_hooks,
        "max_dense_shexp_hooks": QWEN4_DENSE_SHEXP_MAX_HOOKS,
        "coverage_vs_310_pct": round(100.0 * complete_hooks / QWEN4_DENSE_SHEXP_MAX_HOOKS, 2),
        "exact_310_full_surface": complete_hooks == QWEN4_DENSE_SHEXP_MAX_HOOKS,
        "adapter_internal_coverage_pct": round(
            100.0 * complete_hooks / max(1, complete_hooks + incomplete_hooks), 2
        ),
        "module_counts": dict(sorted(module_counts.items())),
        "missing_from_310_modules": missing_from_310,
        "skipped_count": len(skipped),
        "skipped_samples": skipped[:5],
        "dim_mismatches": dim_mismatches,
        "out_of_range_layers": out_of_range_layers,
        "rank_limit_exceeded": rank_limit_exceeded,
        "runtime_delta_fp32_mib": round(delta_fp32_bytes / MIB, 3),
        "runtime_delta_fp16_mib": round(delta_fp16_bytes / MIB, 3),
        "strata_loader_compatible": compatible,
    }


# ----------------------------------------------------------------------------
# Calibrated Multi-GPU VRAM Feasibility & Theoretical Roofline
# ----------------------------------------------------------------------------

def check_vram_feasibility(
    checkpoint_audit: Mapping[str, Any],
    profile: HardwareProfile,
    kv_mode: str,
    *,
    lora_rank: int = 8,
    lora_hooks: int = 310,
    lora_promote_q8: bool = True,
    marlin_repack: bool = False,
    n_head_kv: int = 2,
    head_dim: int = 256,
    trunk_layers: int = 40,
) -> dict[str, Any]:
    """Compute calibrated per-GPU VRAM footprint and enforce the >= 600 MiB/GPU headroom floor."""
    splits = tuple(profile.layer_splits)
    if len(splits) + 1 != profile.n_gpus:
        raise ValueError(f"Expected {profile.n_gpus - 1} layer splits for {profile.n_gpus} GPUs, got {splits}")
    bounds = [0, *splits, trunk_layers]

    kv_bpc = kv_bytes_per_cell_per_layer(kv_mode, n_head_kv=n_head_kv, head_dim=head_dim)
    # QSA indexer K pool uses FP8 E4M3 (128 B/cell + ~1 B block scale/meta = 129 B/cell).
    qsa_layer_slot_mib = profile.kv_resident * (kv_bpc + 129) / MIB
    gdn_layer_slot_mib = 2.125
    solo_extra_mib = 72.1
    hc_q8_per_layer_mib = 8.4

    layers_map = checkpoint_audit.get("layers", {})
    out_head_mib = float(checkpoint_audit.get("output_head_mib", 397.85))

    per_gpu: list[dict[str, Any]] = []
    failure_reasons: list[str] = []

    for gi in range(profile.n_gpus):
        lb, le = bounds[gi], bounds[gi + 1]
        n_stage = le - lb
        n_qsa = sum(1 for l in range(lb, le) if (l + 1) % 4 == 0)
        n_gdn = n_stage - n_qsa

        moe_bytes = 0
        marlin_extra_bytes = 0.0
        dense_raw_bytes = 0
        shared_norms_bytes = 0

        for l in range(lb, le):
            linfo = layers_map.get(str(l)) or layers_map.get(l)
            if linfo is None:
                continue
            gu_b = int(linfo.get("moe_gu_bytes", 0))
            dn_b = int(linfo.get("moe_down_bytes", 0))
            moe_bytes += gu_b + dn_b
            if marlin_repack:
                gu_ids = linfo.get("moe_gu_type_ids") or []
                dn_ids = linfo.get("moe_down_type_ids") or []
                if gu_ids:
                    marlin_extra_bytes += gu_b * MARLIN_REPACK_OVERHEAD_FRAC.get(int(gu_ids[0]), 0.0)
                if dn_ids:
                    marlin_extra_bytes += dn_b * MARLIN_REPACK_OVERHEAD_FRAC.get(int(dn_ids[0]), 0.0)
            dense_raw_bytes += int(linfo.get("dense_bytes", 0))
            shared_norms_bytes += int(linfo.get("shared_bytes", 0)) + int(linfo.get("norms_bytes", 0))

        # Native Q8_0 dense baseline: ~39.3 MiB/GDN layer + ~43.8 MiB/QSA layer + ~2.72 MiB BF16 misc.
        promote_mib = 0.0
        if lora_promote_q8 and lora_rank > 0:
            expected_q8_dense_mib = n_gdn * 39.3 + n_qsa * 43.8 + n_stage * 2.72
            promote_mib = max(0.0, expected_q8_dense_mib - (dense_raw_bytes / MIB))

        dense_mib = (dense_raw_bytes + shared_norms_bytes) / MIB + promote_mib + n_stage * hc_q8_per_layer_mib
        lm_head_mib = (out_head_mib + 277.6 + 8.0) if gi == profile.n_gpus - 1 else 0.0
        moe_mib = (moe_bytes + marlin_extra_bytes) / MIB

        slot_mib = n_qsa * qsa_layer_slot_mib + n_gdn * gdn_layer_slot_mib
        sessions_mib = (profile.batch_slots + 1) * slot_mib + solo_extra_mib

        mtp_mib = 0.0
        if gi == profile.n_gpus - 1:
            mtp_mib = 548.0 + 116.8 + profile.batch_slots * 30.3
        elif profile.group_dist_mtp and gi == 0 and profile.n_gpus >= 4:
            mtp_mib = 548.0 + 116.8

        lora_mib = 0.0
        if lora_rank > 0:
            base_r8_fp32_mib = 40.371 if lora_hooks >= QWEN4_DENSE_SHEXP_MAX_HOOKS else 36.5625
            lora_mib = base_r8_fp32_mib * (lora_rank / 8.0) * (n_stage / float(trunk_layers)) + (
                4096.0 * lora_rank * 4.0 / MIB
            )

        ple_mib = 0.0
        if profile.ple_vram_mib > 0.0:
            ple_mib = profile.ple_vram_mib if (gi == 0 and profile.n_gpus >= 4) else (profile.ple_vram_mib / profile.n_gpus)

        fixed_used_mib = (
            profile.driver_and_runtime_overhead_mib
            + dense_mib
            + lm_head_mib
            + moe_mib
            + sessions_mib
            + mtp_mib
            + lora_mib
            + profile.prefill_buf_mib
            + profile.verify_win_mib
            + profile.allocator_slack_mib
            + ple_mib
        )
        free_before_w8a8_mib = profile.vram_per_gpu_mib - fixed_used_mib
        actual_w8a8_mib = (
            max(0.0, min(profile.w8a8_cache_mib, free_before_w8a8_mib - profile.w8a8_reserve_mib))
            if profile.w8a8_cache_mib > 0.0
            else 0.0
        )
        free_final_mib = free_before_w8a8_mib - actual_w8a8_mib

        per_gpu.append(
            {
                "gpu": gi,
                "layer_range": f"[{lb},{le})",
                "qsa_layers": n_qsa,
                "gdn_layers": n_gdn,
                "moe_mib": round(moe_mib, 1),
                "marlin_extra_mib": round(marlin_extra_bytes / MIB, 1),
                "dense_and_head_mib": round(dense_mib + lm_head_mib, 1),
                "sessions_mib": round(sessions_mib, 1),
                "mtp_mib": round(mtp_mib, 1),
                "lora_delta_mib": round(lora_mib, 1),
                "ple_vram_mib": round(ple_mib, 1),
                "w8a8_cache_mib": round(actual_w8a8_mib, 1),
                "free_before_w8a8_mib": round(free_before_w8a8_mib, 1),
                "free_vram_mib": round(free_final_mib, 1),
            }
        )

    min_gpu = min(per_gpu, key=lambda r: r["free_vram_mib"])
    min_free_mib = float(min_gpu["free_vram_mib"])
    all_experts_resident = min_free_mib >= 0.0
    meets_floor = min_free_mib >= profile.min_headroom_floor_mib

    if not all_experts_resident:
        failure_reasons.append(
            f"OOM / expert spill on GPU{min_gpu['gpu']} ({min_free_mib:.1f} MiB < 0 MiB)"
        )
    elif not meets_floor:
        failure_reasons.append(
            f"Headroom below floor on GPU{min_gpu['gpu']} ({min_free_mib:.1f} MiB < {profile.min_headroom_floor_mib:.1f} MiB)"
        )

    # Host UVA KV pinned RAM needed when kv_resident < max_context.
    n_qsa_total = sum(1 for l in range(trunk_layers) if (l + 1) % 4 == 0)
    host_uva_kv_gib = 0.0
    if profile.kv_resident < profile.max_context:
        host_uva_kv_gib = round(
            (profile.batch_slots + 1) * n_qsa_total * profile.max_context * (kv_bpc + 129) / GIB, 2
        )

    return {
        "profile": profile.name,
        "arch": profile.arch,
        "kv_mode": kv_mode,
        "batch_slots": profile.batch_slots,
        "max_context": profile.max_context,
        "kv_resident": profile.kv_resident,
        "kv_bytes_per_cell": kv_bpc,
        "layer_splits": list(splits),
        "lora_rank": lora_rank,
        "marlin_repack": marlin_repack,
        "min_headroom_floor_mib": profile.min_headroom_floor_mib,
        "bottleneck_gpu": int(min_gpu["gpu"]),
        "min_free_vram_mib": round(min_free_mib, 1),
        "w8a8_active_gpus": sum(1 for r in per_gpu if r["w8a8_cache_mib"] >= 256.0),
        "all_experts_resident": all_experts_resident,
        "meets_headroom_floor": meets_floor,
        "feasible": all_experts_resident and meets_floor,
        "host_uva_kv_gib": host_uva_kv_gib,
        "failure_reasons": failure_reasons,
        "per_gpu": per_gpu,
    }


def compute_theoretical_roofline(
    checkpoint_audit: Mapping[str, Any],
    profile: HardwareProfile,
    kv_mode: str,
    *,
    active_experts: int = 8,
    total_experts: int = 256,
    qsa_selected_cells: int = 2051,
    n_qsa_layers: int = 10,
    mtp_spec_factor: float = 1.65,
) -> dict[str, Any]:
    """First-principles memory-bandwidth & INT8 tensor-core roofline bounds."""
    moe_bytes = float(checkpoint_audit.get("trunk_moe_gib", 12.2)) * GIB
    dense_bytes = float(checkpoint_audit.get("trunk_dense_gib", 1.7)) * GIB
    shared_bytes = float(checkpoint_audit.get("trunk_shared_gib", 0.2)) * GIB
    head_bytes = float(checkpoint_audit.get("output_head_mib", 397.85)) * MIB

    active_moe_c1 = moe_bytes * (float(active_experts) / float(total_experts))
    kv_bpc = kv_bytes_per_cell_per_layer(kv_mode)
    kv_scan_per_slot = n_qsa_layers * qsa_selected_cells * (kv_bpc + 129)

    # C=1 single-stream active weight + KV bytes read across all GPUs per forward pass.
    bytes_per_tok_c1 = active_moe_c1 + dense_bytes + shared_bytes + head_bytes + kv_scan_per_slot
    agg_bw_bytes_s = profile.n_gpus * profile.mem_bw_gb_s_per_gpu * 1e9 * 0.82  # 82% practical DRAM eff.
    c1_bw_ceiling_base = agg_bw_bytes_s / max(1.0, bytes_per_tok_c1)
    c1_bw_ceiling_mtp = c1_bw_ceiling_base * mtp_spec_factor

    # Batched B-slot decode: unique experts touched per layer via occupancy E[U] = E*(1 - (1 - k/E)^B).
    b = max(1, profile.batch_slots)
    expected_unique_frac = 1.0 - ((1.0 - float(active_experts) / float(total_experts)) ** b)
    bytes_per_step_batched = (
        moe_bytes * expected_unique_frac
        + dense_bytes
        + shared_bytes
        + head_bytes
        + b * kv_scan_per_slot
    )
    batched_steps_s = agg_bw_bytes_s / max(1.0, bytes_per_step_batched)
    batched_agg_tok_s_ceiling = batched_steps_s * b * mtp_spec_factor

    # Compute-bound prefill ceiling (Qwen4-35B-A3B ~6.2 GFLOP/tok active GEMM FLOPs across 40 layers).
    active_flops_per_tok = 6.2e9
    cov = checkpoint_audit.get("kernel_coverage", {})
    prefill_i8_frac = float(cov.get("signed_iq_2cta_prefill", {}).get("moe_byte_coverage_pct", 100.0)) / 100.0
    eff_tops = profile.n_gpus * profile.int8_tops_per_gpu * 1e12 * (0.22 * prefill_i8_frac + 0.06 * (1.0 - prefill_i8_frac))
    prefill_compute_ceiling_tok_s = eff_tops / active_flops_per_tok

    return {
        "profile": profile.name,
        "kv_mode": kv_mode,
        "c1_active_read_mib": round(bytes_per_tok_c1 / MIB, 2),
        "batched_unique_expert_frac": round(expected_unique_frac, 4),
        "batched_step_read_gib": round(bytes_per_step_batched / GIB, 3),
        "c1_bw_ceiling_tok_s": round(c1_bw_ceiling_base, 1),
        "c1_mtp_ceiling_tok_s": round(c1_bw_ceiling_mtp, 1),
        "batched_agg_ceiling_tok_s": round(batched_agg_tok_s_ceiling, 1),
        "prefill_tc_ceiling_tok_s": round(prefill_compute_ceiling_tok_s, 1),
    }


# ----------------------------------------------------------------------------
# Multi-Slot Streaming Latency / Throughput Probe (Parameterized, Mockable)
# ----------------------------------------------------------------------------

def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * q))))
    return round(float(sorted_vals[idx]), 2)


def _default_stream_chat_request(
    url: str,
    model: str,
    payload: dict[str, Any],
    *,
    api_key: str = "",
    timeout_s: float = 180.0,
    insecure: bool = False,
) -> dict[str, Any]:
    target = lora_eval.normalize_chat_url(url)
    parsed = urllib.parse.urlparse(target)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Unsupported endpoint URL: {url!r}")
    body = {"model": model, **payload, "stream": True}
    headers = {
        "Content-Type": "application/json",
        "X-Session-ID": f"pareto-slot-{uuid.uuid4().hex[:10]}",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if parsed.scheme == "https":
        ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            parsed.hostname, parsed.port or 443, context=ctx, timeout=timeout_s
        )
    else:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout_s)
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")

    t0 = time.perf_counter()
    first_tok: float | None = None
    prev_tok: float | None = None
    itls_ms: list[float] = []
    tokens = 0
    try:
        conn.request("POST", path, body=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            raw = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status}: {raw[:240]}")
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            now = time.perf_counter()
            if first_tok is None:
                first_tok = now
            elif prev_tok is not None:
                itls_ms.append((now - prev_tok) * 1000.0)
            prev_tok = now
            tokens += 1
    finally:
        conn.close()
    end = time.perf_counter()
    return {
        "ok": True,
        "ttft_ms": round(((first_tok or end) - t0) * 1000.0, 2),
        "wall_ms": round((end - t0) * 1000.0, 2),
        "tokens": tokens,
        "itls_ms": itls_ms,
    }


def run_fleet_latency_probe(
    url: str,
    model: str,
    *,
    concurrency: int = 36,
    max_tokens: int = 256,
    lora_scale: float = 0.0,
    api_key: str = "",
    insecure: bool = False,
    timeout_s: float = 180.0,
    stream_transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Measure concurrent multi-slot (default 36-slot) ITL, TTFT, and aggregate throughput."""
    def _one(slot_idx: int) -> dict[str, Any]:
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Slot #{slot_idx}: Write a concise Python implementation of an LRU cache "
                        f"with O(1) get/put and brief complexity notes."
                    ),
                }
            ],
            "temperature": 0.0,
            "seed": 42 + slot_idx,
            "repetition_penalty": 1.0,
            "repeat_penalty": 1.0,
            "lora_scale": float(lora_scale),
            "max_tokens": int(max_tokens),
            "stream": True,
        }
        try:
            if stream_transport is not None:
                return stream_transport(payload)
            return _default_stream_chat_request(
                url, model, payload, api_key=api_key, timeout_s=timeout_s, insecure=insecure
            )
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "ttft_ms": 0.0, "wall_ms": 0.0, "tokens": 0, "itls_ms": []}

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        results = list(ex.map(_one, range(concurrency)))
    wall_s = max(1e-6, time.perf_counter() - t0)

    ok_res = [r for r in results if r.get("ok")]
    all_itls = sorted(float(x) for r in ok_res for x in r.get("itls_ms", []))
    all_ttfts = sorted(float(r.get("ttft_ms", 0.0)) for r in ok_res)
    total_tokens = sum(int(r.get("tokens", 0)) for r in ok_res)
    measured_wall_s = max(wall_s, max((float(r.get("wall_ms", 0.0)) / 1000.0 for r in ok_res), default=wall_s))
    agg_tok_s = total_tokens / max(1e-6, measured_wall_s)

    return {
        "concurrency": concurrency,
        "ok_slots": len(ok_res),
        "failed_slots": concurrency - len(ok_res),
        "total_tokens": total_tokens,
        "wall_s": round(measured_wall_s, 3),
        "agg_tok_s": round(agg_tok_s, 2),
        "ttft_p50_ms": _percentile(all_ttfts, 0.50),
        "ttft_p95_ms": _percentile(all_ttfts, 0.95),
        "itl_p50_ms": _percentile(all_itls, 0.50),
        "itl_p95_ms": _percentile(all_itls, 0.95),
        "itl_p99_ms": _percentile(all_itls, 0.99),
    }


# ----------------------------------------------------------------------------
# Candidate Orchestration Across All 4 Evaluation Pillars
# ----------------------------------------------------------------------------

def evaluate_candidate(
    spec: Mapping[str, Any],
    *,
    ref_kl_snapshot: Sequence[dict[str, Any]] | None = None,
    kl_transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    lora_transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    vision_runner: Callable[[str, str, list[float]], dict[str, Any]] | None = None,
    stream_transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    api_key: str = "",
    insecure: bool = False,
    timeout_s: float = 180.0,
    allow_unsafe_exec: bool = False,
) -> dict[str, Any]:
    """Run all 4 evaluation pillars for one `(checkpoint, kv_mode, lora, lora_scale)` candidate."""
    cand_id = str(spec["candidate_id"])
    url = str(spec.get("url") or DEFAULT_URL)
    model = str(spec.get("model") or DEFAULT_MODEL)
    kv_mode = str(spec.get("kv_mode") or "q4_0")
    lora_name = str(spec.get("lora_name") or "none")
    lora_scale = float(spec.get("lora_scale", 0.0))
    fleet_slots = int(spec.get("fleet_slots", 36))
    profile_name = str(spec.get("profile") or "ada_4x4090_24x262k")
    profile = HARDWARE_PROFILES.get(profile_name, HARDWARE_PROFILES["ada_4x4090_24x262k"])

    # Optional offline GGUF / VRAM feasibility audit
    vram_report: dict[str, Any] | None = None
    roofline: dict[str, Any] | None = None
    if spec.get("checkpoint_audit"):
        ckpt_audit = spec["checkpoint_audit"]
        vram_report = check_vram_feasibility(
            ckpt_audit,
            profile,
            kv_mode,
            lora_rank=int(spec.get("lora_rank", 0 if lora_name == "none" else 8)),
            lora_hooks=int(spec.get("lora_hooks", 310)),
        )
        roofline = compute_theoretical_roofline(ckpt_audit, profile, kv_mode)
    elif spec.get("gguf_path") and Path(str(spec["gguf_path"])).is_file():
        ckpt_audit = audit_gguf_checkpoint(str(spec["gguf_path"]))
        vram_report = check_vram_feasibility(
            ckpt_audit,
            profile,
            kv_mode,
            lora_rank=int(spec.get("lora_rank", 0 if lora_name == "none" else 8)),
            lora_hooks=int(spec.get("lora_hooks", 310)),
        )
        roofline = compute_theoretical_roofline(ckpt_audit, profile, kv_mode)

    # (a) Suite A Extended KL
    kl_rows = kl_ext.capture_suite_a(
        url, model, api_key=api_key, insecure=insecure, timeout_s=timeout_s, transport=kl_transport
    )
    if ref_kl_snapshot is not None:
        kl_cmp = kl_ext.compare_suite_a(ref_kl_snapshot, kl_rows)
    else:
        kl_cmp = kl_ext.compare_suite_a(kl_rows, kl_rows)

    # (b) Coding AST + <tool_call> JSON + <think> cleanliness + Needle recall (repeat_penalty=1.0)
    suite = lora_eval.default_probe_suite(needle_filler_lines=int(spec.get("needle_filler_lines", 40)))
    lora_report = lora_eval.run_lora_scale_sweep(
        url,
        model,
        scales=(lora_scale,),
        tasks=suite,
        api_key=api_key,
        insecure=insecure,
        timeout_s=timeout_s,
        allow_unsafe_exec=allow_unsafe_exec,
        transport=lora_transport,
    )
    lora_row = lora_report["summary"][0]

    # (c) 1px micro-text vision OCR audit (scale=0.0 vs active scale)
    vis_scales = [0.0] if abs(lora_scale) <= 1e-6 else [0.0, lora_scale]
    if vision_runner is not None:
        vis_raw = vision_runner(url, model, vis_scales)
    else:
        vis_raw = vision_bench.run_lora_kl_visual_qa_audit(url, api_key or None, model, vis_scales)
    ocr_hits = 0
    ocr_total = 0
    vision_max_kl = 0.0
    for case in (vis_raw.get("cases") or {}).values():
        per_sc = case.get("per_scale") or {}
        active_entry = per_sc.get(str(lora_scale)) or per_sc.get("0.0") or {}
        ocr_hits += int(active_entry.get("ocr_exact_hits", 0))
        ocr_total += int(active_entry.get("ocr_total_needles", 0))
        for cmp_entry in (case.get("comparisons") or {}).values():
            vision_max_kl = max(vision_max_kl, float(cmp_entry.get("first_token_topk_kl", 0.0)))
    vision_ocr_accuracy = round(ocr_hits / ocr_total, 4) if ocr_total > 0 else 0.0

    # (d) Multi-slot ITL / TTFT / Throughput / Roofline
    fleet_raw = run_fleet_latency_probe(
        url,
        model,
        concurrency=fleet_slots,
        max_tokens=int(spec.get("fleet_max_tokens", 128)),
        lora_scale=lora_scale,
        api_key=api_key,
        insecure=insecure,
        timeout_s=timeout_s,
        stream_transport=stream_transport,
    )

    min_free_vram_mib = float(
        spec.get("measured_min_free_vram_mib")
        if spec.get("measured_min_free_vram_mib") is not None
        else (vram_report["min_free_vram_mib"] if vram_report is not None else 0.0)
    )
    vram_feasible = (
        bool(vram_report["feasible"])
        if vram_report is not None
        else (min_free_vram_mib >= profile.min_headroom_floor_mib)
    )
    roofline_eff_pct = (
        round(100.0 * fleet_raw["agg_tok_s"] / max(1e-6, roofline["batched_agg_ceiling_tok_s"]), 2)
        if roofline is not None
        else None
    )

    return {
        "candidate_id": cand_id,
        "checkpoint": str(spec.get("checkpoint") or model),
        "kv_mode": kv_mode,
        "lora_name": lora_name,
        "lora_scale": lora_scale,
        "profile": profile.name,
        "repeat_penalty_enforced_1_0": bool(lora_row["repeat_penalty_enforced_1_0"]),
        "suite_a_max_kl": float(kl_cmp["overall_max_kl"]),
        "suite_a_short_max_kl": float(kl_cmp["short_prompt_gate"]["max_kl"]),
        "kl_gate_pass": bool(kl_cmp["pass"]),
        "behavioral_composite": float(lora_row["composite_score"]),
        "tool_call_score": float(lora_row["tool_call_score"]),
        "coding_score": float(lora_row["coding_score"]),
        "think_cleanliness_score": float(lora_row["think_cleanliness_score"]),
        "needle_score": float(lora_row["needle_score"]),
        "median_reasoning_tokens": int(lora_row["median_reasoning_tokens"]),
        "behavioral_safety_pass": bool(lora_row["safety_gate_pass"]),
        "vision_ocr_accuracy": vision_ocr_accuracy,
        "vision_ocr_hits": f"{ocr_hits}/{ocr_total}",
        "vision_max_kl": round(vision_max_kl, 6),
        "vision_ocr_pass": ocr_total > 0 and ocr_hits == ocr_total,
        "fleet_slots": fleet_slots,
        "fleet_ok_slots": int(fleet_raw["ok_slots"]),
        "fleet_agg_tok_s": float(fleet_raw["agg_tok_s"]),
        "ttft_p50_ms": float(fleet_raw["ttft_p50_ms"]),
        "ttft_p95_ms": float(fleet_raw["ttft_p95_ms"]),
        "itl_p50_ms": float(fleet_raw["itl_p50_ms"]),
        "itl_p95_ms": float(fleet_raw["itl_p95_ms"]),
        "itl_p99_ms": float(fleet_raw["itl_p99_ms"]),
        "min_free_vram_mib": round(min_free_vram_mib, 1),
        "vram_feasible": vram_feasible,
        "roofline_eff_pct": roofline_eff_pct,
        "details": {
            "kl": kl_cmp,
            "lora": lora_row,
            "vision": vis_raw,
            "fleet": fleet_raw,
            "vram": vram_report,
            "roofline": roofline,
        },
    }


# ----------------------------------------------------------------------------
# Multi-Objective Pareto-Frontier Dominance Ranking & Receipt Generator
# ----------------------------------------------------------------------------

# (metric_key, direction: +1 maximize / -1 minimize, utility_weight)
DEFAULT_PARETO_OBJECTIVES: tuple[tuple[str, int, float], ...] = (
    ("suite_a_max_kl", -1, 0.22),
    ("behavioral_composite", +1, 0.28),
    ("vision_ocr_accuracy", +1, 0.14),
    ("fleet_agg_tok_s", +1, 0.18),
    ("itl_p95_ms", -1, 0.10),
    ("min_free_vram_mib", +1, 0.08),
)


def _passes_hard_safety_gates(rec: Mapping[str, Any], min_headroom_mib: float) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not bool(rec.get("vram_feasible", float(rec.get("min_free_vram_mib", 0.0)) >= min_headroom_mib)):
        reasons.append(f"vram_headroom<{min_headroom_mib:.0f}MiB")
    if float(rec.get("min_free_vram_mib", 0.0)) < min_headroom_mib:
        msg = f"min_free_vram_mib={rec.get('min_free_vram_mib')} < {min_headroom_mib:.0f}"
        if msg not in reasons:
            reasons.append(msg)
    if not bool(rec.get("repeat_penalty_enforced_1_0", True)):
        reasons.append("repeat_penalty!=1.0")
    if not bool(rec.get("kl_gate_pass", True)):
        reasons.append("kl_gate_failed")
    if not bool(rec.get("behavioral_safety_pass", True)):
        reasons.append("behavioral_safety_failed")
    if not bool(rec.get("vision_ocr_pass", True)):
        reasons.append("vision_ocr_failed")
    return len(reasons) == 0, reasons


def _dominates(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    objectives: Sequence[tuple[str, int, float]],
    eps: float = 1e-9,
) -> bool:
    """Return True iff candidate `a` Pareto-dominates `b` across all objectives."""
    strictly_better = False
    for key, direction, _ in objectives:
        va = float(a.get(key, 0.0)) * direction
        vb = float(b.get(key, 0.0)) * direction
        if va < vb - eps:
            return False
        if va > vb + eps:
            strictly_better = True
    return strictly_better


def rank_pareto_frontier(
    candidates: Sequence[Mapping[str, Any]],
    *,
    objectives: Sequence[tuple[str, int, float]] = DEFAULT_PARETO_OBJECTIVES,
    min_headroom_mib: float = DEFAULT_MIN_HEADROOM_MIB,
) -> dict[str, Any]:
    """Perform strict safety-gated non-dominated sorting (NSGA-II fronts) + normalized utility ranking."""
    enriched: list[dict[str, Any]] = []
    for raw in candidates:
        rec = dict(raw)
        ok, reasons = _passes_hard_safety_gates(rec, min_headroom_mib)
        rec["hard_gates_pass"] = ok
        rec["hard_gate_failures"] = reasons
        rec["pareto_rank"] = None
        rec["is_pareto_frontier"] = False
        rec["dominated_by"] = []
        rec["dominates"] = []
        enriched.append(rec)

    feasible = [r for r in enriched if r["hard_gates_pass"]]
    infeasible = [r for r in enriched if not r["hard_gates_pass"]]

    # Compute exact dominance relations among feasible candidates.
    for a in feasible:
        for b in feasible:
            if a["candidate_id"] == b["candidate_id"]:
                continue
            if _dominates(a, b, objectives):
                a["dominates"].append(b["candidate_id"])
                b["dominated_by"].append(a["candidate_id"])

    # Iterative non-dominated front peeling (Rank 1 = Pareto frontier, Rank 2 = next front, ...).
    remaining = list(feasible)
    front_idx = 1
    while remaining:
        rem_ids = {r["candidate_id"] for r in remaining}
        front = [r for r in remaining if not any(dom in rem_ids for dom in r["dominated_by"])]
        if not front:
            for r in remaining:
                r["pareto_rank"] = front_idx
            break
        for r in front:
            r["pareto_rank"] = front_idx
            r["is_pareto_frontier"] = front_idx == 1
        front_ids = {r["candidate_id"] for r in front}
        remaining = [r for r in remaining if r["candidate_id"] not in front_ids]
        front_idx += 1

    # Normalized utility tie-breaker across feasible candidates (min-max normalized per objective).
    pool = feasible if feasible else enriched
    ranges: dict[str, tuple[float, float]] = {}
    for key, _, _ in objectives:
        vals = [float(r.get(key, 0.0)) for r in pool]
        ranges[key] = (min(vals), max(vals)) if vals else (0.0, 0.0)

    total_w = sum(w for _, _, w in objectives) or 1.0
    for r in enriched:
        score = 0.0
        for key, direction, weight in objectives:
            lo, hi = ranges[key]
            v = float(r.get(key, 0.0))
            if hi - lo <= 1e-12:
                norm = 1.0
            else:
                norm = (v - lo) / (hi - lo) if direction > 0 else (hi - v) / (hi - lo)
            score += (weight / total_w) * max(0.0, min(1.0, norm))
        r["utility_score"] = round(score, 4)

    feasible.sort(key=lambda r: (r["pareto_rank"] or 999, -r["utility_score"], r["candidate_id"]))
    infeasible.sort(key=lambda r: (-r["utility_score"], r["candidate_id"]))
    ordered = feasible + infeasible
    frontier_ids = [r["candidate_id"] for r in feasible if r["is_pareto_frontier"]]
    winner = feasible[0]["candidate_id"] if feasible else None

    return {
        "gate": "quant_pareto_matrix",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "min_headroom_floor_mib": min_headroom_mib,
        "objectives": [
            {"metric": k, "direction": "maximize" if d > 0 else "minimize", "weight": w}
            for k, d, w in objectives
        ],
        "total_candidates": len(ordered),
        "feasible_count": len(feasible),
        "infeasible_count": len(infeasible),
        "pareto_frontier_ids": frontier_ids,
        "recommended_winner": winner,
        "ranked": ordered,
    }


def render_markdown_report(
    *,
    asset_audit: Mapping[str, Any] | None = None,
    pareto_result: Mapping[str, Any] | None = None,
) -> str:
    """Render a crisp publication-grade Markdown receipt for asset audits and Pareto rankings."""
    lines: list[str] = ["# Multi-Quant & LoRA Pareto Matrix Receipt", ""]

    if asset_audit:
        ckpts = asset_audit.get("checkpoints") or []
        if ckpts:
            lines.append("## 1. Staged Checkpoint Header & Kernel Coverage Audit")
            lines.append("")
            lines.append(
                "| Checkpoint | File (GiB) | Trunk MoE (GiB) | BPW | Out Head | Dense Q8% | 2-CTA Prefill | Short-MMA Decode | Marlin v2 |"
            )
            lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|")
            for c in ckpts:
                cov = c.get("kernel_coverage", {})
                p2 = cov.get("signed_iq_2cta_prefill", {})
                sm = cov.get("short_batch_mma_decode", {})
                mr = cov.get("marlin_repack_v2", {})
                lines.append(
                    f"| `{c['file_name']}` | {c['file_gib']:.3f} | {c['trunk_moe_gib']:.3f} | {c['bpw_excl_embed']:.2f} "
                    f"| `{c['output_head_type']}` | {c['dense_q8_native_pct']:.1f}% "
                    f"| {p2.get('pair_covered', 0)}/40 ({p2.get('moe_byte_coverage_pct', 0):.1f}%) "
                    f"| {sm.get('pair_covered', 0)}/40 ({sm.get('moe_byte_coverage_pct', 0):.1f}%) "
                    f"| {mr.get('pair_covered', 0)}/40 ({mr.get('moe_byte_coverage_pct', 0):.1f}%) |"
                )
            lines.append("")

        loras = asset_audit.get("loras") or []
        if loras:
            lines.append("## 2. PEFT LoRA Compatibility Audit")
            lines.append("")
            lines.append("| Adapter | Rank `r` | Alpha | Base Scale | Hooks vs `310` | Delta FP32 (MiB) | Missing Modules | Compatible |")
            lines.append("|---|---:|---:|---:|---:|---:|---|---|")
            for l in loras:
                missing = ", ".join(l.get("missing_from_310_modules") or []) or "none"
                lines.append(
                    f"| `{l['name']}` | {l['rank_config']} | {l['lora_alpha']:.0f} | {l['base_alpha_scale']:.2f} "
                    f"| {l['complete_hooks']}/310 ({l['coverage_vs_310_pct']:.1f}%) "
                    f"| {l['runtime_delta_fp32_mib']:.2f} | `{missing}` | {'PASS' if l['strata_loader_compatible'] else 'FAIL'} |"
                )
            lines.append("")

        vram_rows = asset_audit.get("vram_matrix") or []
        if vram_rows:
            lines.append("## 3. Multi-GPU VRAM Feasibility Matrix (`>= 600 MiB/GPU` Floor)")
            lines.append("")
            lines.append("| Checkpoint | Profile | KV Mode | Bottleneck GPU | Min Free (MiB) | W8A8 GPUs | Host UVA KV (GiB) | Verdict |")
            lines.append("|---|---|---|---:|---:|---:|---:|---|")
            for v in vram_rows:
                lines.append(
                    f"| `{v['checkpoint']}` | `{v['profile']}` | `{v['kv_mode']}` | GPU{v['bottleneck_gpu']} "
                    f"| {v['min_free_vram_mib']:.1f} | {v['w8a8_active_gpus']} | {v['host_uva_kv_gib']:.2f} "
                    f"| {'PASS' if v['feasible'] else 'FAIL'} |"
                )
            lines.append("")

    if pareto_result:
        lines.append("## 4. Multi-Objective Pareto-Frontier Dominance Ranking")
        lines.append("")
        lines.append(
            f"- **Recommended Winner:** `{pareto_result.get('recommended_winner')}`"
        )
        lines.append(
            f"- **Pareto Frontier (Rank 1):** {', '.join(f'`{x}`' for x in pareto_result.get('pareto_frontier_ids', [])) or 'none'}"
        )
        lines.append(
            f"- **Feasible / Total:** `{pareto_result.get('feasible_count', 0)}/{pareto_result.get('total_candidates', 0)}`"
        )
        lines.append("")
        lines.append(
            "| Rank | Candidate | KV | LoRA | Max KL | Beh. Score | Vision OCR | Agg tok/s | ITL P95 (ms) | Min Free (MiB) | Utility | Gates |"
        )
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in pareto_result.get("ranked", []):
            rank_str = f"F{r['pareto_rank']}" if r.get("pareto_rank") is not None else "INFEAS"
            gate_str = "PASS" if r.get("hard_gates_pass") else ("FAIL: " + "; ".join(r.get("hard_gate_failures", [])))
            lines.append(
                f"| {rank_str} | `{r['candidate_id']}` | `{r.get('kv_mode', '')}` | `{r.get('lora_name', 'none')}:{r.get('lora_scale', 0.0)}` "
                f"| {float(r.get('suite_a_max_kl', 0.0)):.5f} | {float(r.get('behavioral_composite', 0.0)):.3f} "
                f"| {float(r.get('vision_ocr_accuracy', 0.0)) * 100.0:.1f}% | {float(r.get('fleet_agg_tok_s', 0.0)):.1f} "
                f"| {float(r.get('itl_p95_ms', 0.0)):.2f} | {float(r.get('min_free_vram_mib', 0.0)):.1f} "
                f"| {float(r.get('utility_score', 0.0)):.4f} | {gate_str} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_receipts(
    payload: Mapping[str, Any],
    markdown: str,
    *,
    output_json: str = "",
    output_md: str = "",
) -> None:
    if output_json:
        p = Path(output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if output_md:
        p = Path(output_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(markdown, encoding="utf-8")


# ----------------------------------------------------------------------------
# CLI Entrypoint
# ----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Strata-AGX Multi-Quant & LoRA Offline Asset Auditor and Pareto Evaluation Matrix."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit-assets", help="Read-only GGUF + LoRA header audit, VRAM matrix, and roofline.")
    p_aud.add_argument("--gguf", action="append", default=[], help="Path to a GGUF checkpoint (repeatable).")
    p_aud.add_argument("--lora", action="append", default=[], help="Path to a PEFT LoRA directory or safetensors (repeatable).")
    p_aud.add_argument("--kv-modes", default="q4_0,k8v4", help="Comma-separated KV formats (default: q4_0,k8v4).")
    p_aud.add_argument(
        "--profiles",
        default="ada_4x4090_24x262k,ampere_2x3090_12x262k_fullkv,ampere_2x3090_12x262k_kv131k",
        help="Comma-separated hardware profile names.",
    )
    p_aud.add_argument("--lora-rank", type=int, default=8)
    p_aud.add_argument("--lora-hooks", type=int, default=310)
    p_aud.add_argument("--marlin-repack", action="store_true")
    p_aud.add_argument("--output-json", default="")
    p_aud.add_argument("--output-md", default="")

    p_rank = sub.add_parser("rank", help="Rank candidate JSON records via Pareto-frontier dominance.")
    p_rank.add_argument("--candidates-json", required=True, help="JSON list (or dict with 'candidates' key).")
    p_rank.add_argument("--min-headroom-mib", type=float, default=DEFAULT_MIN_HEADROOM_MIB)
    p_rank.add_argument("--output-json", default="")
    p_rank.add_argument("--output-md", default="")

    p_run = sub.add_parser("run", help="Orchestrate parameterized multi-quant x LoRA matrix evaluation.")
    p_run.add_argument("--matrix-config", required=True, help="JSON file describing candidate matrix arms.")
    p_run.add_argument("--ref-kl-json", default="", help="Optional reference Suite A KL snapshot JSON.")
    p_run.add_argument("--api-key", default="")
    p_run.add_argument("--api-key-file", default="")
    p_run.add_argument("--insecure", action="store_true")
    p_run.add_argument("--timeout", type=float, default=180.0)
    p_run.add_argument("--min-headroom-mib", type=float, default=DEFAULT_MIN_HEADROOM_MIB)
    p_run.add_argument("--dry-run", action="store_true", help="Validate config & run offline asset/VRAM audit only.")
    p_run.add_argument("--allow-unsafe-exec", action="store_true", help="Explicitly opt in to executing model-generated coding probes locally.")
    p_run.add_argument("--output-json", default="")
    p_run.add_argument("--output-md", default="")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "audit-assets":
        kv_modes = [m.strip() for m in args.kv_modes.split(",") if m.strip()]
        profile_names = [p.strip() for p in args.profiles.split(",") if p.strip()]
        profiles = [HARDWARE_PROFILES[n] for n in profile_names]

        checkpoints = [audit_gguf_checkpoint(p) for p in args.gguf]
        loras = [audit_lora_adapter(p) for p in args.lora]
        vram_matrix: list[dict[str, Any]] = []
        rooflines: list[dict[str, Any]] = []
        for ckpt in checkpoints:
            for prof in profiles:
                for kvm in kv_modes:
                    vr = check_vram_feasibility(
                        ckpt,
                        prof,
                        kvm,
                        lora_rank=args.lora_rank,
                        lora_hooks=args.lora_hooks,
                        marlin_repack=args.marlin_repack,
                    )
                    vr["checkpoint"] = ckpt["file_name"]
                    vram_matrix.append(vr)
                    rf = compute_theoretical_roofline(ckpt, prof, kvm)
                    rf["checkpoint"] = ckpt["file_name"]
                    rooflines.append(rf)

        payload = {
            "mode": "audit-assets",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "checkpoints": checkpoints,
            "loras": loras,
            "vram_matrix": vram_matrix,
            "rooflines": rooflines,
        }
        md = render_markdown_report(asset_audit=payload)
        write_receipts(payload, md, output_json=args.output_json, output_md=args.output_md)
        print(json.dumps({"checkpoints": len(checkpoints), "loras": len(loras), "vram_rows": len(vram_matrix)}, indent=2))
        return 0

    if args.cmd == "rank":
        raw = json.loads(Path(args.candidates_json).read_text(encoding="utf-8"))
        cands = raw.get("candidates", raw) if isinstance(raw, dict) else raw
        ranked = rank_pareto_frontier(cands, min_headroom_mib=args.min_headroom_mib)
        md = render_markdown_report(pareto_result=ranked)
        write_receipts(ranked, md, output_json=args.output_json, output_md=args.output_md)
        print(json.dumps({k: v for k, v in ranked.items() if k != "ranked"}, indent=2))
        return 0 if ranked["recommended_winner"] is not None else 1

    if args.cmd == "run":
        cfg = json.loads(Path(args.matrix_config).read_text(encoding="utf-8"))
        arms = cfg.get("candidates", cfg) if isinstance(cfg, dict) else cfg
        if args.dry_run:
            vram_rows = []
            for arm in arms:
                prof = HARDWARE_PROFILES.get(str(arm.get("profile", "ada_4x4090_24x262k")), HARDWARE_PROFILES["ada_4x4090_24x262k"])
                if arm.get("gguf_path") and Path(str(arm["gguf_path"])).is_file():
                    ca = audit_gguf_checkpoint(str(arm["gguf_path"]))
                    vr = check_vram_feasibility(ca, prof, str(arm.get("kv_mode", "q4_0")))
                    vr["checkpoint"] = ca["file_name"]
                    vram_rows.append(vr)
            payload = {"mode": "dry-run", "planned_candidates": len(arms), "vram_matrix": vram_rows}
            md = render_markdown_report(asset_audit=payload)
            write_receipts(payload, md, output_json=args.output_json, output_md=args.output_md)
            print(json.dumps(payload, indent=2))
            return 0

        key = kl_ext.resolve_api_key(args.api_key, args.api_key_file, env_var="STRATA_PARETO_API_KEY")
        ref_snap = json.loads(Path(args.ref_kl_json).read_text(encoding="utf-8")) if args.ref_kl_json else None
        results = [
            evaluate_candidate(
                arm,
                ref_kl_snapshot=ref_snap,
                api_key=key,
                insecure=args.insecure,
                timeout_s=args.timeout,
                allow_unsafe_exec=args.allow_unsafe_exec,
            )
            for arm in arms
        ]
        ranked = rank_pareto_frontier(results, min_headroom_mib=args.min_headroom_mib)
        md = render_markdown_report(pareto_result=ranked)
        write_receipts(ranked, md, output_json=args.output_json, output_md=args.output_md)
        print(json.dumps({k: v for k, v in ranked.items() if k != "ranked"}, indent=2))
        return 0 if ranked["recommended_winner"] is not None else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
