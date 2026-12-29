#!/usr/bin/env python3
"""Strata-AGX Automated Continuous Roofline, KL, Cold-Drop & Thermal Pareto Leaderboard.

Offline-first, parameterized CLI suite that ingests structured evaluation receipts:
  1. Engine throughput & roofline sweeps (C1, SUSTAINED_24/12, FANOUT_24, BURST_12,
     PF_32K/47K/64K/131K/194K, 36-slot dual-node bursts, GPU vision 1080p/1440p latency).
  2. Extended KL receipts from `tools/agx/kl_suite_extended.py` (Suite A Extended KL,
     short-prompt T<256 precision gate, row-invariant check, router-flips, cross-node
     sm_89 vs sm_86 agreement).
  3. Cold-drop bitwise determinism receipts from `tools/agx/cold_drop_determinism_gate.py`
     (8/8 identical SHA-256 outputs).
  4. Prometheus text exposition metrics (e.g. `:9405/metrics` + engine metrics) and
     silicon-health sentinel JSON snapshots (T_vram, T_core, power_watts, free_vram_mib,
     remap_uncorrectable, remap_pending, xid_count, aer_uncorrectable, VmSwap).

Enforces strict promotion gates (any violation marks the candidate REJECTED regardless of
throughput), computes exact hardware roofline % SOL (sm_89 and sm_86 P2 profiles), ranks
passing arms via 4-objective Pareto non-dominated sorting across:
  (throughput, KL divergence, thermal margin, VRAM headroom)
and renders deterministic, config-bound Markdown (with valid YAML frontmatter) and JSON
leaderboard receipts.

Zero hardcoded LAN IPs, hostnames, credentials, PCI bus IDs, or private paths.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence
import urllib.request


# ---------------------------------------------------------------------------
# Hardware Roofline Profiles & Model Physics
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HardwareProfile:
    """Per-GPU and aggregate hardware compute/bandwidth/power specification."""

    name: str
    arch: str
    gpu_count: int
    int8_tops_per_gpu: float
    mem_bw_gbs_per_gpu: float
    mem_clock_mhz: int
    power_limit_watts_per_gpu: float
    vram_mib_per_gpu: float = 24576.0
    pstate_label: str = "P2"
    hmma_f32_tflops_per_gpu: float = 331.6

    @property
    def total_int8_tops(self) -> float:
        return self.int8_tops_per_gpu * self.gpu_count

    @property
    def total_hmma_f32_tflops(self) -> float:
        return self.hmma_f32_tflops_per_gpu * self.gpu_count

    @property
    def total_mem_bw_gbs(self) -> float:
        return self.mem_bw_gbs_per_gpu * self.gpu_count

    @property
    def ridge_ops_per_byte(self) -> float:
        if self.mem_bw_gbs_per_gpu <= 0.0:
            return 0.0
        # (TOPS * 1e12 ops/s) / (GB/s * 1e9 bytes/s) = TOPS * 1e3 / GB/s
        return (self.int8_tops_per_gpu * 1000.0) / self.mem_bw_gbs_per_gpu


@dataclass(frozen=True)
class ModelPhysics:
    """First-principles MoE + hybrid-attention footprint & FLOP model for roofline ceilings."""

    name: str = "Qwen4-35B-A3B-Q4_K_S"
    active_params_b: float = 3.0
    dense_bytes_gb: float = 1.65
    moe_total_bytes_gb: float = 18.85
    num_experts: int = 256
    active_experts: int = 8
    kv_bytes_per_tok_kb: float = 5.76  # --kv q4_0: 10 QSA layers * 2 KV heads * 256 dim * 2 (K,V) * 18/32 B = 5.76 KB/tok
    full_attn_layers: int = 10
    attn_dim: int = 4096  # n_q_heads (16) * head_dim (256)
    hc_gops_per_tok: float = 0.671  # 40 layers * 2 halves hyper-connection projections (BF16/HMMA)
    qsa_ix_budget: int = 2048  # Sparse QSA top-K KV budget per query token
    idx_q_heads: int = 4
    idx_key_dim: int = 128
    idx_block: int = 4
    prefill_chunk_tokens: int = 4096
    flash_attn_block_m: int = 128  # FlashAttention query tile rows B_r

    def active_expert_fraction(self, batch_size: int) -> float:
        """Expected fraction of routed experts touched in a batch of size B."""
        b = max(1, int(batch_size))
        if self.num_experts <= 0 or self.active_experts <= 0:
            return 0.0
        p_single = min(1.0, float(self.active_experts) / float(self.num_experts))
        return 1.0 - ((1.0 - p_single) ** b)

    def sparse_qsa_k_eff(self, context_tokens: int) -> float:
        """Exact causal average attended keys per token under sparse QSA top-K budget."""
        length = max(1, int(context_tokens))
        budget = min(length, max(1, int(self.qsa_ix_budget)))
        return float(budget) * (1.0 - float(budget) / (2.0 * float(length)))

    def prefill_qsa_gops(self, context_tokens: int) -> float:
        """Exact sparse QSA attention + pooled indexer GOp/tok for causal prompt length L."""
        length = max(1, int(context_tokens))
        k_eff = self.sparse_qsa_k_eff(length)
        # 2 * QK^T + 2 * PV over sparse k_eff keys across full-attention layers
        qsa_gops = (4.0 * self.full_attn_layers * self.attn_dim * k_eff) / 1e9
        # Causal pooled indexer: L / (2 * idx_block) blocks * 2 * full_attn_layers * idx_q_heads * idx_key_dim
        idx_blk = max(1, int(self.idx_block))
        idx_gops = (
            2.0
            * self.full_attn_layers
            * self.idx_q_heads
            * self.idx_key_dim
            * (float(length) / (2.0 * float(idx_blk)))
        ) / 1e9
        return qsa_gops + idx_gops

    def prefill_token_i8_gops(self) -> float:
        """INT8 Tensor Core linear GEMM operations (GOp/tok) during prefill."""
        return 2.0 * self.active_params_b

    def prefill_token_hmma_gops(self, context_tokens: int) -> float:
        """HMMA.F32 Tensor Core operations (HC + sparse QSA + pooled indexer, GOp/tok) during prefill."""
        return self.hc_gops_per_tok + self.prefill_qsa_gops(context_tokens)

    def decode_step_bytes_gb(self, batch_size: int, context_tokens: int = 2048) -> float:
        """Total HBM/GDDR bytes read per decode step for a batch of B sequences."""
        b = max(1, int(batch_size))
        ctx = max(0, int(context_tokens))
        weight_gb = self.dense_bytes_gb + self.active_expert_fraction(b) * self.moe_total_bytes_gb
        kv_gb = (b * ctx * self.kv_bytes_per_tok_kb) / (1024.0 * 1024.0)
        return weight_gb + kv_gb

    def decode_step_gops(self, batch_size: int, context_tokens: int = 2048) -> float:
        """Total INT8/MAC operations (in GOp) per decode step across B sequences."""
        b = max(1, int(batch_size))
        ctx = max(0, int(context_tokens))
        linear_gops = 2.0 * self.active_params_b * b
        # Sparse QSA attends at most qsa_ix_budget keys per decode token
        k_eff = min(ctx, max(1, int(self.qsa_ix_budget))) if ctx > 0 else 0
        attn_gops = (4.0 * self.full_attn_layers * self.attn_dim * k_eff * b) / 1e9
        return linear_gops + attn_gops

    def prefill_token_gops(self, context_tokens: int) -> float:
        """Average total operations (GOp) per prefill token for a causal prompt of length L."""
        return self.prefill_token_i8_gops() + self.prefill_token_hmma_gops(context_tokens)

    def prefill_token_bytes_gb(self, context_tokens: int) -> float:
        """Amortized memory traffic (GB) per prefill token over a prefill chunk."""
        chunk = max(1, int(self.prefill_chunk_tokens))
        br = max(1, int(self.flash_attn_block_m))
        weight_gb = (self.dense_bytes_gb + self.active_expert_fraction(chunk) * self.moe_total_bytes_gb) / chunk
        kv_write_gb = self.kv_bytes_per_tok_kb / (1024.0 * 1024.0)
        # Sparse QSA reads k_eff selected KV blocks once per B_r query rows
        k_eff = self.sparse_qsa_k_eff(context_tokens) if int(context_tokens) > 0 else 0.0
        attn_kv_read_gb = (k_eff * self.kv_bytes_per_tok_kb) / (1024.0 * 1024.0 * br)
        return weight_gb + kv_write_gb + attn_kv_read_gb


# Canonical hardware profiles (longevity P2 clocks; extensible via manifest/CLI).
BUILTIN_HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "sm_89": HardwareProfile(
        name="4x sm_89 (10,001 MHz P2)",
        arch="sm_89",
        gpu_count=4,
        int8_tops_per_gpu=660.6,
        mem_bw_gbs_per_gpu=912.0,
        mem_clock_mhz=10001,
        power_limit_watts_per_gpu=400.0,
        vram_mib_per_gpu=24576.0,
        pstate_label="10,001 MHz P2",
        hmma_f32_tflops_per_gpu=331.6,
    ),
    "sm_89_1x": HardwareProfile(
        name="1x sm_89 (10,001 MHz P2)",
        arch="sm_89",
        gpu_count=1,
        int8_tops_per_gpu=660.6,
        mem_bw_gbs_per_gpu=912.0,
        mem_clock_mhz=10001,
        power_limit_watts_per_gpu=400.0,
        vram_mib_per_gpu=24576.0,
        pstate_label="10,001 MHz P2",
        hmma_f32_tflops_per_gpu=331.6,
    ),
    "sm_86": HardwareProfile(
        name="2x sm_86 (9,251 MHz P2)",
        arch="sm_86",
        gpu_count=2,
        int8_tops_per_gpu=284.0,
        mem_bw_gbs_per_gpu=864.0,
        mem_clock_mhz=9251,
        power_limit_watts_per_gpu=300.0,
        vram_mib_per_gpu=24576.0,
        pstate_label="9,251 MHz P2",
        hmma_f32_tflops_per_gpu=142.0,
    ),
    "sm_86_1x": HardwareProfile(
        name="1x sm_86 (9,251 MHz P2)",
        arch="sm_86",
        gpu_count=1,
        int8_tops_per_gpu=284.0,
        mem_bw_gbs_per_gpu=864.0,
        mem_clock_mhz=9251,
        power_limit_watts_per_gpu=300.0,
        vram_mib_per_gpu=24576.0,
        pstate_label="9,251 MHz P2",
        hmma_f32_tflops_per_gpu=142.0,
    ),
    "dual_node": HardwareProfile(
        name="Dual-Node Fleet (4x sm_89 + 2x sm_86 P2)",
        arch="dual_node",
        gpu_count=6,
        # Exact aggregate across 4x sm_89 (2642.4 TOPS, 1326.4 TF, 3648 GB/s) + 2x sm_86 (568.0 TOPS, 284.0 TF, 1728 GB/s)
        int8_tops_per_gpu=(4 * 660.6 + 2 * 284.0) / 6.0,
        mem_bw_gbs_per_gpu=(4 * 912.0 + 2 * 864.0) / 6.0,
        mem_clock_mhz=10001,
        power_limit_watts_per_gpu=400.0,
        vram_mib_per_gpu=24576.0,
        pstate_label="P2 Fleet",
        hmma_f32_tflops_per_gpu=(4 * 331.6 + 2 * 142.0) / 6.0,
    ),
}


def resolve_hardware_profile(
    spec: str | Mapping[str, Any] | HardwareProfile | None,
    *,
    gpu_count_override: int | None = None,
) -> HardwareProfile:
    """Resolve a profile name, inline dict, or HardwareProfile into a HardwareProfile."""
    if isinstance(spec, HardwareProfile):
        prof = spec
    elif isinstance(spec, Mapping):
        base_name = str(spec.get("base") or spec.get("arch") or "sm_89").lower()
        base = BUILTIN_HARDWARE_PROFILES.get(base_name, BUILTIN_HARDWARE_PROFILES["sm_89"])
        prof = HardwareProfile(
            name=str(spec.get("name") or base.name),
            arch=str(spec.get("arch") or base.arch),
            gpu_count=int(spec.get("gpu_count", base.gpu_count)),
            int8_tops_per_gpu=float(spec.get("int8_tops_per_gpu", base.int8_tops_per_gpu)),
            mem_bw_gbs_per_gpu=float(spec.get("mem_bw_gbs_per_gpu", base.mem_bw_gbs_per_gpu)),
            mem_clock_mhz=int(spec.get("mem_clock_mhz", base.mem_clock_mhz)),
            power_limit_watts_per_gpu=float(spec.get("power_limit_watts_per_gpu", base.power_limit_watts_per_gpu)),
            vram_mib_per_gpu=float(spec.get("vram_mib_per_gpu", base.vram_mib_per_gpu)),
            pstate_label=str(spec.get("pstate_label") or base.pstate_label),
            hmma_f32_tflops_per_gpu=float(spec.get("hmma_f32_tflops_per_gpu", base.hmma_f32_tflops_per_gpu)),
        )
    else:
        key = str(spec or "sm_89").strip().lower()
        if key not in BUILTIN_HARDWARE_PROFILES:
            raise ValueError(f"Unknown hardware profile {spec!r}; choose from {sorted(BUILTIN_HARDWARE_PROFILES)}")
        prof = BUILTIN_HARDWARE_PROFILES[key]

    if gpu_count_override is not None and gpu_count_override > 0:
        prof = HardwareProfile(
            name=f"{gpu_count_override}x {prof.arch} ({prof.pstate_label})",
            arch=prof.arch,
            gpu_count=int(gpu_count_override),
            int8_tops_per_gpu=prof.int8_tops_per_gpu,
            mem_bw_gbs_per_gpu=prof.mem_bw_gbs_per_gpu,
            mem_clock_mhz=prof.mem_clock_mhz,
            power_limit_watts_per_gpu=prof.power_limit_watts_per_gpu,
            vram_mib_per_gpu=prof.vram_mib_per_gpu,
            pstate_label=prof.pstate_label,
            hmma_f32_tflops_per_gpu=prof.hmma_f32_tflops_per_gpu,
        )
    return prof


def resolve_model_physics(spec: Mapping[str, Any] | ModelPhysics | None) -> ModelPhysics:
    if isinstance(spec, ModelPhysics):
        return spec
    if not isinstance(spec, Mapping):
        return ModelPhysics()
    default = ModelPhysics()
    return ModelPhysics(
        name=str(spec.get("name", default.name)),
        active_params_b=float(spec.get("active_params_b", default.active_params_b)),
        dense_bytes_gb=float(spec.get("dense_bytes_gb", default.dense_bytes_gb)),
        moe_total_bytes_gb=float(spec.get("moe_total_bytes_gb", default.moe_total_bytes_gb)),
        num_experts=int(spec.get("num_experts", default.num_experts)),
        active_experts=int(spec.get("active_experts", default.active_experts)),
        kv_bytes_per_tok_kb=float(spec.get("kv_bytes_per_tok_kb", default.kv_bytes_per_tok_kb)),
        full_attn_layers=int(spec.get("full_attn_layers", default.full_attn_layers)),
        attn_dim=int(spec.get("attn_dim", default.attn_dim)),
        hc_gops_per_tok=float(spec.get("hc_gops_per_tok", default.hc_gops_per_tok)),
        qsa_ix_budget=int(spec.get("qsa_ix_budget", default.qsa_ix_budget)),
        idx_q_heads=int(spec.get("idx_q_heads", default.idx_q_heads)),
        idx_key_dim=int(spec.get("idx_key_dim", default.idx_key_dim)),
        idx_block=int(spec.get("idx_block", default.idx_block)),
        prefill_chunk_tokens=int(spec.get("prefill_chunk_tokens", default.prefill_chunk_tokens)),
        flash_attn_block_m=int(spec.get("flash_attn_block_m", default.flash_attn_block_m)),
    )


# ---------------------------------------------------------------------------
# Sweep Normalization & Roofline % SOL Calculator
# ---------------------------------------------------------------------------

# Canonical sweep descriptors: (kind, default_batch_size, default_context_tokens)
SWEEP_SPECS: dict[str, tuple[str, int, int]] = {
    "C1": ("decode", 1, 2048),
    "SUSTAINED_12": ("decode", 12, 2048),
    "SUSTAINED_24": ("decode", 24, 2048),
    "FANOUT_24": ("decode", 24, 1024),
    "BURST_12": ("decode", 12, 1024),
    "DUAL_NODE_36": ("decode", 36, 2048),
    "PF_32K": ("prefill", 1, 32768),
    "PF_47K": ("prefill", 1, 47000),
    "PF_64K": ("prefill", 1, 65536),
    "PF_131K": ("prefill", 1, 131072),
    "PF_194K": ("prefill", 1, 194000),
}

SWEEP_ALIASES: dict[str, str] = {
    "C1": "C1",
    "C1_DECODE": "C1",
    "SUSTAINED_24": "SUSTAINED_24",
    "SUSTAINED_24_512": "SUSTAINED_24",
    "SUSTAINED_12": "SUSTAINED_12",
    "SUSTAINED_12_512": "SUSTAINED_12",
    "FANOUT_24": "FANOUT_24",
    "FANOUT_24_256": "FANOUT_24",
    "BURST_12": "BURST_12",
    "BURST_12_128": "BURST_12",
    "DUAL_NODE_36": "DUAL_NODE_36",
    "FLEET_36": "DUAL_NODE_36",
    "BURST_36": "DUAL_NODE_36",
    "36_SLOT": "DUAL_NODE_36",
    "36_SLOT_BURST": "DUAL_NODE_36",
    "PF_32K": "PF_32K",
    "PF_32000": "PF_32K",
    "PF_47K": "PF_47K",
    "PF_47000": "PF_47K",
    "PF_64K": "PF_64K",
    "PF_64000": "PF_64K",
    "PF_131K": "PF_131K",
    "PF_131000": "PF_131K",
    "PF_194K": "PF_194K",
    "PF_194000": "PF_194K",
}

PRIMARY_DECODE_PRIORITY: tuple[str, ...] = (
    "SUSTAINED_24",
    "DUAL_NODE_36",
    "SUSTAINED_12",
    "FANOUT_24",
    "BURST_12",
    "C1",
)


@dataclass
class SweepRooflineResult:
    sweep_id: str
    kind: str  # "decode" | "prefill"
    measured_tok_s: float
    batch_size: int
    context_tokens: int
    ceiling_tok_s: float
    sol_pct: float
    bound_regime: str  # "memory_bound" | "compute_bound"
    arithmetic_intensity: float
    bw_ceiling_tok_s: float
    compute_ceiling_tok_s: float
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class VisionMetrics:
    latency_1080p_ms: float | None = None
    latency_1440p_ms: float | None = None
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    coding_itl_p99_ms: float | None = None
    coding_max_stall_ms: float | None = None
    tokens_1080p: int | None = None
    tokens_1440p: int | None = None


def normalize_sweep_name(raw_name: str) -> str:
    key = re.sub(r"[^A-Za-z0-9]+", "_", raw_name.strip()).strip("_").upper()
    return SWEEP_ALIASES.get(key, key)


def compute_sweep_roofline(
    sweep_id: str,
    measured_tok_s: float,
    profile: HardwareProfile,
    physics: ModelPhysics,
    *,
    kind: str | None = None,
    batch_size: int | None = None,
    context_tokens: int | None = None,
    bytes_per_step_gb: float | None = None,
    gops_per_step: float | None = None,
    extra: dict[str, Any] | None = None,
) -> SweepRooflineResult:
    """Compute exact theoretical roofline ceiling and % SOL for a decode or prefill sweep."""
    canonical = normalize_sweep_name(sweep_id)
    spec_kind, spec_batch, spec_ctx = SWEEP_SPECS.get(
        canonical,
        ("prefill" if canonical.startswith("PF_") else "decode", 1, 2048),
    )
    eff_kind = kind or spec_kind
    eff_batch = max(1, int(batch_size if batch_size is not None else spec_batch))
    eff_ctx = max(1, int(context_tokens if context_tokens is not None else spec_ctx))

    agg_bw_gbs = max(1e-9, profile.total_mem_bw_gbs)
    agg_gops_s = max(1e-9, profile.total_int8_tops * 1000.0)  # 1 TOPS = 1000 GOp/s
    agg_hmma_gops_s = max(1e-9, profile.total_hmma_f32_tflops * 1000.0)  # 1 TFLOPS = 1000 GOp/s

    if eff_kind == "prefill":
        step_bytes_gb = (
            float(bytes_per_step_gb) if bytes_per_step_gb is not None else physics.prefill_token_bytes_gb(eff_ctx)
        )
        t_mem_s = step_bytes_gb / agg_bw_gbs
        if gops_per_step is not None:
            step_gops = float(gops_per_step)
            t_cmp_s = step_gops / agg_gops_s
        else:
            i8_gops = physics.prefill_token_i8_gops()
            hmma_gops = physics.prefill_token_hmma_gops(eff_ctx)
            step_gops = i8_gops + hmma_gops
            t_cmp_s = (i8_gops / agg_gops_s) + (hmma_gops / agg_hmma_gops_s)
        bw_ceil = 1.0 / max(t_mem_s, 1e-12)
        cmp_ceil = 1.0 / max(t_cmp_s, 1e-12)
        ceil_tok_s = min(bw_ceil, cmp_ceil)
        ai = step_gops / max(step_bytes_gb, 1e-12)
        regime = "memory_bound" if t_mem_s >= t_cmp_s else "compute_bound"
    else:
        step_gops = float(gops_per_step) if gops_per_step is not None else physics.decode_step_gops(eff_batch, eff_ctx)
        step_bytes_gb = (
            float(bytes_per_step_gb)
            if bytes_per_step_gb is not None
            else physics.decode_step_bytes_gb(eff_batch, eff_ctx)
        )
        t_mem_s = step_bytes_gb / agg_bw_gbs
        t_cmp_s = step_gops / agg_gops_s
        bw_ceil = eff_batch / max(t_mem_s, 1e-12)
        cmp_ceil = eff_batch / max(t_cmp_s, 1e-12)
        ceil_tok_s = min(bw_ceil, cmp_ceil)
        ai = step_gops / max(step_bytes_gb, 1e-12)
        regime = "memory_bound" if t_mem_s >= t_cmp_s else "compute_bound"

    sol_pct = (100.0 * float(measured_tok_s) / ceil_tok_s) if ceil_tok_s > 0.0 else 0.0
    return SweepRooflineResult(
        sweep_id=canonical,
        kind=eff_kind,
        measured_tok_s=round(float(measured_tok_s), 2),
        batch_size=eff_batch,
        context_tokens=eff_ctx,
        ceiling_tok_s=round(ceil_tok_s, 2),
        sol_pct=round(sol_pct, 2),
        bound_regime=regime,
        arithmetic_intensity=round(ai, 2),
        bw_ceiling_tok_s=round(bw_ceil, 2),
        compute_ceiling_tok_s=round(cmp_ceil, 2),
        extra=dict(extra or {}),
    )


def parse_sweeps_payload(
    payload: Any,
    profile: HardwareProfile,
    physics: ModelPhysics,
) -> tuple[dict[str, SweepRooflineResult], VisionMetrics]:
    """Ingest sweep throughput receipts and optional embedded vision metrics."""
    sweeps_out: dict[str, SweepRooflineResult] = {}
    vision = VisionMetrics()

    if payload is None:
        return sweeps_out, vision

    raw_sweeps: dict[str, Any] = {}
    if isinstance(payload, Mapping):
        if isinstance(payload.get("sweeps"), Mapping):
            raw_sweeps = dict(payload["sweeps"])
        elif isinstance(payload.get("sweeps"), list):
            for entry in payload["sweeps"]:
                if isinstance(entry, Mapping) and (entry.get("id") or entry.get("name")):
                    raw_sweeps[str(entry.get("id") or entry.get("name"))] = entry
        else:
            # Flat mapping of sweep names -> numeric tok/s or dicts
            for k, v in payload.items():
                if k in ("vision", "vision_metrics", "metadata", "hardware_profile", "model_physics"):
                    continue
                if isinstance(v, (int, float)) or (
                    isinstance(v, Mapping)
                    and any(
                        fld in v
                        for fld in ("tok_s", "client_tok_s", "engine_tok_s", "agg_tok_s", "prefill_tok_s", "measured_tok_s")
                    )
                ):
                    raw_sweeps[k] = v

        # Embedded vision section if present
        vis_obj = payload.get("vision") or payload.get("vision_metrics")
        if isinstance(vis_obj, Mapping):
            vision = parse_vision_payload(vis_obj, base=vision)
        else:
            vision = parse_vision_payload(payload, base=vision)
    elif isinstance(payload, list):
        for entry in payload:
            if isinstance(entry, Mapping) and (entry.get("id") or entry.get("name")):
                raw_sweeps[str(entry.get("id") or entry.get("name"))] = entry

    for raw_key, val in raw_sweeps.items():
        if isinstance(val, (int, float)):
            tok_s = float(val)
            res = compute_sweep_roofline(raw_key, tok_s, profile, physics)
        elif isinstance(val, Mapping):
            tok_s_val = None
            for fld in ("measured_tok_s", "tok_s", "client_tok_s", "agg_tok_s", "prefill_tok_s", "engine_tok_s"):
                if val.get(fld) is not None:
                    tok_s_val = float(val[fld])
                    break
            if tok_s_val is None:
                continue
            extra = {
                k: v
                for k, v in val.items()
                if k
                in (
                    "engine_tok_s",
                    "client_tok_s",
                    "wall_s",
                    "wall_ms",
                    "itl_p50_ms",
                    "itl_p99_ms",
                    "ttft_p50_ms",
                    "admit_ms",
                    "ok_requests",
                    "failed_requests",
                )
            }
            res = compute_sweep_roofline(
                raw_key,
                tok_s_val,
                profile,
                physics,
                kind=str(val["kind"]) if val.get("kind") else None,
                batch_size=int(val["batch_size"]) if val.get("batch_size") is not None else (
                    int(val["concurrency"]) if val.get("concurrency") is not None else None
                ),
                context_tokens=int(val["context_tokens"]) if val.get("context_tokens") is not None else (
                    int(val["prompt_tokens"]) if val.get("prompt_tokens") is not None else None
                ),
                bytes_per_step_gb=float(val["bytes_per_step_gb"]) if val.get("bytes_per_step_gb") is not None else None,
                gops_per_step=float(val["gops_per_step"]) if val.get("gops_per_step") is not None else None,
                extra=extra,
            )
        else:
            continue
        sweeps_out[res.sweep_id] = res

    return sweeps_out, vision


def parse_vision_payload(payload: Mapping[str, Any] | None, *, base: VisionMetrics | None = None) -> VisionMetrics:
    """Ingest GPU vision 1080p/1440p latency from bench_vision_fullres_and_concurrency.py or flat dicts."""
    vm = VisionMetrics(**asdict(base)) if base is not None else VisionMetrics()
    if not isinstance(payload, Mapping):
        return vm

    if payload.get("vision_1080p_ms") is not None:
        vm.latency_1080p_ms = float(payload["vision_1080p_ms"])
    if payload.get("latency_1080p_ms") is not None:
        vm.latency_1080p_ms = float(payload["latency_1080p_ms"])
    if payload.get("vision_1440p_ms") is not None:
        vm.latency_1440p_ms = float(payload["vision_1440p_ms"])
    if payload.get("latency_1440p_ms") is not None:
        vm.latency_1440p_ms = float(payload["latency_1440p_ms"])

    # Native bench_vision_fullres_and_concurrency.py canary section
    canary = payload.get("canary_zero_downscale") or payload.get("canary")
    if isinstance(canary, Mapping):
        cases = canary.get("cases")
        if isinstance(cases, Mapping):
            c1080 = cases.get("1080p")
            if isinstance(c1080, Mapping):
                if c1080.get("wall_ms_median") is not None:
                    vm.latency_1080p_ms = float(c1080["wall_ms_median"])
                if c1080.get("tokens") is not None:
                    vm.tokens_1080p = int(c1080["tokens"])
            c1440 = cases.get("1440p")
            if isinstance(c1440, Mapping):
                if c1440.get("wall_ms_median") is not None:
                    vm.latency_1440p_ms = float(c1440["wall_ms_median"])
                if c1440.get("tokens") is not None:
                    vm.tokens_1440p = int(c1440["tokens"])

    mixed = payload.get("mixed_burst")
    if isinstance(mixed, Mapping):
        if mixed.get("vision_ttft_p50_ms") is not None:
            vm.ttft_p50_ms = float(mixed["vision_ttft_p50_ms"])
        if mixed.get("vision_ttft_p95_ms") is not None:
            vm.ttft_p95_ms = float(mixed["vision_ttft_p95_ms"])
        if mixed.get("coding_itl_p99_ms") is not None:
            vm.coding_itl_p99_ms = float(mixed["coding_itl_p99_ms"])
        if mixed.get("coding_max_stall_gap_ms") is not None:
            vm.coding_max_stall_ms = float(mixed["coding_max_stall_gap_ms"])
    return vm


# ---------------------------------------------------------------------------
# Prometheus Text Exposition & Silicon Telemetry Parsing
# ---------------------------------------------------------------------------

_PROM_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?:\{(?P<labels>[^}]*)\})?\s+"
    r"(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?Inf|NaN)"
    r"(?:\s+(?P<timestamp>\d+))?$"
)
_PROM_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


@dataclass(frozen=True)
class PromSample:
    name: str
    labels: dict[str, str]
    value: float
    timestamp_ms: int | None = None


def parse_prometheus_text(text: str) -> list[PromSample]:
    """Parse Prometheus text exposition format into structured samples."""
    samples: list[PromSample] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name = m.group("name")
        labels_str = m.group("labels") or ""
        labels: dict[str, str] = {}
        if labels_str:
            for lm in _PROM_LABEL_RE.finditer(labels_str):
                k = lm.group(1)
                v = lm.group(2).replace(r"\\", "\\").replace(r"\"", '"').replace(r"\n", "\n")
                labels[k] = v
        val_str = m.group("value")
        try:
            val = float(val_str)
        except ValueError:
            continue
        if math.isnan(val):
            continue
        ts_str = m.group("timestamp")
        ts = int(ts_str) if ts_str is not None else None
        samples.append(PromSample(name=name, labels=labels, value=val, timestamp_ms=ts))
    return samples


@dataclass
class GpuTelemetry:
    gpu_id: str
    pci_bdf: str = ""
    gpu_index: str = ""
    model: str = ""
    protected: bool = False
    t_vram_c: float | None = None
    t_core_c: float | None = None
    power_watts: float | None = None
    power_limit_watts: float | None = None
    free_vram_mib: float | None = None
    remap_uncorrectable: int | None = None
    baseline_remap_uncorrectable: int = 0
    new_remaps: int | None = None
    remap_pending: int = 0
    xid_count: int | None = None
    baseline_xid_count: int = 0
    new_xids: int | None = None
    aer_uncorrectable: int | None = None
    baseline_aer_uncorrectable: int = 0
    new_aer_uncorrectable: int | None = None

    def effective_new_remaps(self) -> int:
        if self.new_remaps is not None:
            return max(0, int(self.new_remaps))
        if self.remap_uncorrectable is not None:
            return max(0, int(self.remap_uncorrectable) - int(self.baseline_remap_uncorrectable))
        return 0

    def effective_new_xids(self) -> int:
        if self.new_xids is not None:
            return max(0, int(self.new_xids))
        if self.xid_count is not None:
            return max(0, int(self.xid_count) - int(self.baseline_xid_count))
        return 0

    def effective_new_aer(self) -> int:
        if self.new_aer_uncorrectable is not None:
            return max(0, int(self.new_aer_uncorrectable))
        if self.aer_uncorrectable is not None:
            return max(0, int(self.aer_uncorrectable) - int(self.baseline_aer_uncorrectable))
        return 0


@dataclass
class TelemetrySummary:
    present: bool = False
    gpus: dict[str, GpuTelemetry] = field(default_factory=dict)
    vm_swap_kb: float = 0.0
    min_free_vram_mib: float | None = None
    max_t_vram_c: float | None = None
    max_protected_t_vram_c: float | None = None
    max_t_core_c: float | None = None
    max_power_watts: float | None = None
    power_limit_exceeded: bool = False
    total_remap_uncorrectable: int = 0
    total_new_remaps: int = 0
    total_remap_pending: int = 0
    total_xids: int = 0
    total_new_xids: int = 0
    total_aer_uncorrectable: int = 0
    total_new_aer_uncorrectable: int = 0
    sensor_degraded: bool = False


def _norm_bdf(val: str) -> str:
    return val.strip().lower()


def _gpu_key(labels: Mapping[str, str]) -> tuple[str, str, str]:
    bdf = _norm_bdf(labels.get("pci_bdf") or labels.get("bdf") or labels.get("pci_bus_id") or "")
    idx = str(labels.get("gpu") or labels.get("index") or "").strip()
    dev = str(labels.get("device") or "").strip()
    gid = bdf or idx or dev or "gpu0"
    return gid, bdf, idx


def _max_opt(cur: float | None, val: float) -> float:
    return val if cur is None else max(cur, val)


def _min_opt(cur: float | None, val: float) -> float:
    return val if cur is None else min(cur, val)


def _max_opt_int(cur: int | None, val: int) -> int:
    return val if cur is None else max(cur, val)


def ingest_telemetry(
    *,
    prometheus_text: str | None = None,
    sentinel_json: Mapping[str, Any] | None = None,
    protected_gpus: Sequence[str] = (),
    baseline_remaps: Mapping[str, int] | None = None,
    default_power_limit_watts: float = 400.0,
) -> TelemetrySummary:
    """Merge Prometheus text metrics and Sentinel JSON into a unified TelemetrySummary."""
    summary = TelemetrySummary()
    prot_set = {_norm_bdf(x) for x in protected_gpus if str(x).strip()}
    base_remaps_norm = {_norm_bdf(k): int(v) for k, v in (baseline_remaps or {}).items()}

    def _get_gpu(key: str, *, pci_bdf: str = "", gpu_index: str = "", model: str = "") -> GpuTelemetry:
        # Re-use existing entry if pci_bdf, gpu_index, or gpu_id matches
        norm_key = _norm_bdf(key)
        norm_bdf = _norm_bdf(pci_bdf)
        norm_idx = str(gpu_index).strip().lower()
        for existing_k, g in summary.gpus.items():
            matched = False
            if norm_bdf and g.pci_bdf and g.pci_bdf == norm_bdf:
                matched = True
            elif norm_idx and g.gpu_index and g.gpu_index.lower() == norm_idx:
                matched = True
            elif _norm_bdf(existing_k) == norm_key or _norm_bdf(g.gpu_id) == norm_key:
                matched = True
            if matched:
                if norm_bdf and not g.pci_bdf:
                    g.pci_bdf = norm_bdf
                if norm_idx and not g.gpu_index:
                    g.gpu_index = gpu_index.strip()
                if model and not g.model:
                    g.model = model
                return g
        g = GpuTelemetry(gpu_id=key, pci_bdf=norm_bdf, gpu_index=gpu_index.strip(), model=model)
        summary.gpus[key] = g
        return g

    host_xids = 0
    host_new_xids = 0
    host_new_remaps = 0
    host_aer = 0
    host_new_aer = 0

    # 1. Parse Prometheus text samples
    if prometheus_text:
        samples = parse_prometheus_text(prometheus_text)
        if samples:
            summary.present = True
        for s in samples:
            lname = s.name.lower()
            key, bdf, idx = _gpu_key(s.labels)
            model = s.labels.get("model", "")

            if lname in ("vram_temp_celsius", "gpu_vram_temp_celsius", "t_vram_celsius") or (
                "vram_temp" in lname and "celsius" in lname
            ):
                g = _get_gpu(key, pci_bdf=bdf, gpu_index=idx, model=model)
                g.t_vram_c = _max_opt(g.t_vram_c, s.value)
            elif lname in ("gpu_core_temp_celsius", "gpu_temp_celsius", "t_core_celsius") or (
                "core_temp" in lname and "celsius" in lname
            ):
                g = _get_gpu(key, pci_bdf=bdf, gpu_index=idx, model=model)
                g.t_core_c = _max_opt(g.t_core_c, s.value)
            elif lname in ("gpu_power_watts", "power_watts", "dcgm_fi_dev_power_usage"):
                g = _get_gpu(key, pci_bdf=bdf, gpu_index=idx, model=model)
                g.power_watts = _max_opt(g.power_watts, s.value)
            elif lname in ("gpu_power_limit_watts", "power_limit_watts"):
                g = _get_gpu(key, pci_bdf=bdf, gpu_index=idx, model=model)
                g.power_limit_watts = s.value
            elif lname in ("strata_engine_vram_free_mib", "gpu_vram_free_mib", "vram_free_mib"):
                g = _get_gpu(key, pci_bdf=bdf, gpu_index=idx, model=model)
                g.free_vram_mib = _min_opt(g.free_vram_mib, s.value)
            elif lname in ("strata_engine_vram_free_min_mib", "vram_free_min_mib"):
                summary.min_free_vram_mib = _min_opt(summary.min_free_vram_mib, s.value)
            elif "remap_uncorrectable" in lname or "remapped_rows_uncorrectable" in lname:
                g = _get_gpu(key, pci_bdf=bdf, gpu_index=idx, model=model)
                g.remap_uncorrectable = _max_opt_int(g.remap_uncorrectable, int(round(s.value)))
            elif "remap_pending" in lname or "remapped_rows_pending" in lname:
                g = _get_gpu(key, pci_bdf=bdf, gpu_index=idx, model=model)
                g.remap_pending = max(g.remap_pending, int(round(s.value)))
            elif "xid_count" in lname or "xid_errors" in lname or lname == "gpu_xids":
                if s.labels:
                    g = _get_gpu(key, pci_bdf=bdf, gpu_index=idx, model=model)
                    g.xid_count = _max_opt_int(g.xid_count, int(round(s.value)))
                else:
                    host_xids = max(host_xids, int(round(s.value)))
                    host_new_xids = max(host_new_xids, int(round(s.value)))
            elif "aer_uncorrectable" in lname:
                if s.labels:
                    g = _get_gpu(key, pci_bdf=bdf, gpu_index=idx, model=model)
                    g.aer_uncorrectable = _max_opt_int(g.aer_uncorrectable, int(round(s.value)))
                else:
                    host_aer = max(host_aer, int(round(s.value)))
                    host_new_aer = max(host_new_aer, int(round(s.value)))
            elif lname in ("process_vm_swap_kib", "strata_vm_swap_kb", "vm_swap_kb", "vmswap_kb"):
                summary.vm_swap_kb = max(summary.vm_swap_kb, s.value)
            elif lname in ("process_vm_swap_bytes", "vm_swap_bytes"):
                summary.vm_swap_kb = max(summary.vm_swap_kb, s.value / 1024.0)
            elif lname == "sensor_degraded_fail_safe" and s.value >= 1.0:
                summary.sensor_degraded = True

    # 2. Merge Sentinel / Hardware Telemetry JSON
    if isinstance(sentinel_json, Mapping) and sentinel_json:
        summary.present = True
        for swap_key in ("vm_swap_kb", "VmSwap_kb", "VmSwap", "vmswap_kb", "swap_kb"):
            if sentinel_json.get(swap_key) is not None:
                raw_sw = sentinel_json[swap_key]
                if isinstance(raw_sw, str):
                    m_sw = re.search(r"([0-9]+(?:\.[0-9]+)?)", raw_sw)
                    if m_sw:
                        summary.vm_swap_kb = max(summary.vm_swap_kb, float(m_sw.group(1)))
                else:
                    summary.vm_swap_kb = max(summary.vm_swap_kb, float(raw_sw))

        if sentinel_json.get("min_free_vram_mib") is not None:
            summary.min_free_vram_mib = _min_opt(summary.min_free_vram_mib, float(sentinel_json["min_free_vram_mib"]))
        if sentinel_json.get("free_vram_mib") is not None and "gpus" not in sentinel_json:
            summary.min_free_vram_mib = _min_opt(summary.min_free_vram_mib, float(sentinel_json["free_vram_mib"]))
        if sentinel_json.get("power_limit_exceeded"):
            summary.power_limit_exceeded = True
        if sentinel_json.get("sensor_degraded"):
            summary.sensor_degraded = True

        # Top-level host/aggregate counters when GPUs are not itemized (or in addition to GPUs)
        gpu_records: list[tuple[str, Mapping[str, Any]]] = []
        raw_gpus = sentinel_json.get("gpus")
        if isinstance(raw_gpus, list):
            for idx, item in enumerate(raw_gpus):
                if isinstance(item, Mapping):
                    gid = str(item.get("pci_bdf") or item.get("gpu_id") or item.get("gpu") or f"gpu{idx}")
                    gpu_records.append((gid, item))
        elif isinstance(raw_gpus, Mapping):
            for gid, item in raw_gpus.items():
                if isinstance(item, Mapping):
                    gpu_records.append((str(gid), item))
        else:
            # Flat single-GPU or host-summary sentinel snapshot
            has_gpu_fields = any(
                k in sentinel_json
                for k in (
                    "T_vram",
                    "t_vram_c",
                    "vram_temp_c",
                    "T_core",
                    "t_core_c",
                    "core_temp_c",
                    "power_watts",
                    "remap_uncorrectable",
                    "new_remaps",
                    "remap_pending",
                    "xid_count",
                    "new_xids",
                    "xids",
                    "aer_uncorrectable",
                    "free_vram_mib",
                )
            )
            if has_gpu_fields:
                gid = str(sentinel_json.get("pci_bdf") or sentinel_json.get("gpu_id") or "gpu0")
                gpu_records.append((gid, sentinel_json))

        for gid, rec in gpu_records:
            bdf = str(rec.get("pci_bdf") or rec.get("bdf") or (gid if ":" in gid else ""))
            gidx = str(rec.get("gpu") if rec.get("gpu") is not None else (rec.get("index") if rec.get("index") is not None else ""))
            g = _get_gpu(gid, pci_bdf=bdf, gpu_index=gidx, model=str(rec.get("model") or ""))
            if rec.get("protected"):
                g.protected = True
            for k in ("T_vram", "t_vram_c", "vram_temp_c", "vram_temp_celsius"):
                if rec.get(k) is not None:
                    g.t_vram_c = _max_opt(g.t_vram_c, float(rec[k]))
            for k in ("T_core", "t_core_c", "core_temp_c", "gpu_core_temp_celsius"):
                if rec.get(k) is not None:
                    g.t_core_c = _max_opt(g.t_core_c, float(rec[k]))
            for k in ("power_watts", "gpu_power_watts", "peak_power_watts"):
                if rec.get(k) is not None:
                    g.power_watts = _max_opt(g.power_watts, float(rec[k]))
            for k in ("power_limit_watts", "power_cap_watts"):
                if rec.get(k) is not None:
                    g.power_limit_watts = float(rec[k])
            if rec.get("free_vram_mib") is not None:
                g.free_vram_mib = _min_opt(g.free_vram_mib, float(rec["free_vram_mib"]))
            if rec.get("remap_uncorrectable") is not None:
                g.remap_uncorrectable = _max_opt_int(g.remap_uncorrectable, int(rec["remap_uncorrectable"]))
            if rec.get("baseline_remap_uncorrectable") is not None:
                g.baseline_remap_uncorrectable = int(rec["baseline_remap_uncorrectable"])
            if rec.get("new_remaps") is not None:
                g.new_remaps = _max_opt_int(g.new_remaps, int(rec["new_remaps"]))
            if rec.get("remap_pending") is not None:
                g.remap_pending = max(g.remap_pending, int(rec["remap_pending"]))
            for k in ("xid_count", "xids"):
                if rec.get(k) is not None:
                    g.xid_count = _max_opt_int(g.xid_count, int(rec[k]))
            if rec.get("baseline_xid_count") is not None:
                g.baseline_xid_count = int(rec["baseline_xid_count"])
            if rec.get("new_xids") is not None:
                g.new_xids = _max_opt_int(g.new_xids, int(rec["new_xids"]))
            if rec.get("aer_uncorrectable") is not None:
                g.aer_uncorrectable = _max_opt_int(g.aer_uncorrectable, int(rec["aer_uncorrectable"]))
            if rec.get("baseline_aer_uncorrectable") is not None:
                g.baseline_aer_uncorrectable = int(rec["baseline_aer_uncorrectable"])
            if rec.get("new_aer_uncorrectable") is not None:
                g.new_aer_uncorrectable = _max_opt_int(g.new_aer_uncorrectable, int(rec["new_aer_uncorrectable"]))

        # Also check host-level xids / new_remaps / aer_uncorrectable when gpus list existed separately
        if "gpus" in sentinel_json:
            for k in ("new_xids", "xid_count", "xids"):
                if sentinel_json.get(k) is not None:
                    host_new_xids = max(host_new_xids, int(sentinel_json[k]))
                    host_xids = max(host_xids, int(sentinel_json[k]))
            if sentinel_json.get("new_remaps") is not None:
                host_new_remaps = max(host_new_remaps, int(sentinel_json["new_remaps"]))
            if sentinel_json.get("aer_uncorrectable") is not None:
                host_aer = max(host_aer, int(sentinel_json["aer_uncorrectable"]))
                host_new_aer = max(host_new_aer, int(sentinel_json["aer_uncorrectable"]))

    # 3. Apply protected GPU markers, baseline remaps, power limit defaults, and roll up aggregates
    gpu_remap_total = 0
    gpu_new_remaps = 0
    gpu_remap_pending = 0
    gpu_xids_total = 0
    gpu_new_xids = 0
    gpu_aer_total = 0
    gpu_new_aer = 0

    for g in summary.gpus.values():
        keys = {_norm_bdf(g.gpu_id), _norm_bdf(g.pci_bdf), _norm_bdf(g.gpu_index)} - {""}
        if keys & prot_set:
            g.protected = True
        for candidate_key in (_norm_bdf(g.pci_bdf), _norm_bdf(g.gpu_id), _norm_bdf(g.gpu_index)):
            if candidate_key and candidate_key in base_remaps_norm and g.baseline_remap_uncorrectable == 0:
                g.baseline_remap_uncorrectable = base_remaps_norm[candidate_key]
        if g.power_limit_watts is None:
            g.power_limit_watts = default_power_limit_watts

        if g.t_vram_c is not None:
            summary.max_t_vram_c = _max_opt(summary.max_t_vram_c, g.t_vram_c)
            if g.protected:
                summary.max_protected_t_vram_c = _max_opt(summary.max_protected_t_vram_c, g.t_vram_c)
        if g.t_core_c is not None:
            summary.max_t_core_c = _max_opt(summary.max_t_core_c, g.t_core_c)
        if g.power_watts is not None:
            summary.max_power_watts = _max_opt(summary.max_power_watts, g.power_watts)
            if g.power_limit_watts is not None and g.power_watts > g.power_limit_watts:
                summary.power_limit_exceeded = True
        if g.free_vram_mib is not None:
            summary.min_free_vram_mib = _min_opt(summary.min_free_vram_mib, g.free_vram_mib)

        gpu_remap_total += int(g.remap_uncorrectable or 0)
        gpu_new_remaps += g.effective_new_remaps()
        gpu_remap_pending += int(g.remap_pending or 0)
        gpu_xids_total += int(g.xid_count or 0)
        gpu_new_xids += g.effective_new_xids()
        gpu_aer_total += int(g.aer_uncorrectable or 0)
        gpu_new_aer += g.effective_new_aer()

    summary.total_remap_uncorrectable = gpu_remap_total
    summary.total_new_remaps = max(gpu_new_remaps, host_new_remaps)
    summary.total_remap_pending = gpu_remap_pending
    summary.total_xids = max(gpu_xids_total, host_xids)
    summary.total_new_xids = max(gpu_new_xids, host_new_xids)
    summary.total_aer_uncorrectable = max(gpu_aer_total, host_aer)
    summary.total_new_aer_uncorrectable = max(gpu_new_aer, host_new_aer)

    # If no GPU was explicitly marked protected, treat max_t_vram_c as protected ceiling target.
    if summary.max_protected_t_vram_c is None and summary.max_t_vram_c is not None:
        summary.max_protected_t_vram_c = summary.max_t_vram_c

    return summary


# ---------------------------------------------------------------------------
# KL & Cold-Drop Ingestion
# ---------------------------------------------------------------------------

@dataclass
class KlSummary:
    present: bool = False
    suite_a_pass: bool | None = None
    overall_max_kl: float | None = None
    overall_mean_kl: float | None = None
    short_prompt_pass: bool | None = None
    short_prompt_max_kl: float | None = None
    short_prompt_top1: str = ""
    total_top1_match: str = ""
    row_invariant_pass: bool | None = None
    row_invariant_max_kl: float | None = None
    router_flips_pass: bool | None = None
    router_total_flips: int | None = None
    cross_node_present: bool = False
    cross_node_pass: bool | None = None
    cross_node_max_kl: float | None = None
    cross_node_needle_agreement: str = ""
    failures: list[str] = field(default_factory=list)

    @property
    def worst_same_node_kl(self) -> float | None:
        vals = [
            v
            for v in (self.overall_max_kl, self.short_prompt_max_kl, self.row_invariant_max_kl)
            if v is not None
        ]
        return max(vals) if vals else None


@dataclass
class ColdDropSummary:
    present: bool = False
    passed: bool | None = None
    matching_runs: int = 0
    expected_runs: int = 8
    unique_hashes: int = 0
    determinism_ratio: str = "0/8"
    canonical_sha256: str = ""
    mem_offset_mhz: int | None = None
    failures: list[str] = field(default_factory=list)


def _find_short_prompt_block(kl_obj: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Locate the T<256 short-prompt precision gate block regardless of exact suffix."""
    for key, val in kl_obj.items():
        if isinstance(val, Mapping) and (key == "short_prompt_gate" or key.startswith("short_prompt_gate_")):
            return val
    return None


def parse_kl_receipts(
    kl_payload: Mapping[str, Any] | None = None,
    *,
    cross_node_payload: Mapping[str, Any] | None = None,
    row_invariant_payload: Mapping[str, Any] | None = None,
    router_flips_payload: Mapping[str, Any] | None = None,
) -> KlSummary:
    """Ingest native JSON receipts from tools/agx/kl_suite_extended.py."""
    ks = KlSummary()

    # Support bundled KL dict containing suite_a / cross_node / row_invariant / router_flips
    suite_a: Mapping[str, Any] | None = None
    if isinstance(kl_payload, Mapping):
        if "suite_a" in kl_payload and isinstance(kl_payload["suite_a"], Mapping):
            suite_a = kl_payload["suite_a"]
            if cross_node_payload is None and isinstance(kl_payload.get("cross_node"), Mapping):
                cross_node_payload = kl_payload["cross_node"]
            if row_invariant_payload is None and isinstance(kl_payload.get("row_invariant"), Mapping):
                row_invariant_payload = kl_payload["row_invariant"]
            if router_flips_payload is None and isinstance(kl_payload.get("router_flips"), Mapping):
                router_flips_payload = kl_payload["router_flips"]
        elif kl_payload.get("gate") == "cross_node_sm89_vs_sm86":
            cross_node_payload = kl_payload
        elif kl_payload.get("gate") == "row_invariant_reduction":
            row_invariant_payload = kl_payload
        elif kl_payload.get("gate") == "moe_40_layer_router_flips":
            router_flips_payload = kl_payload
        else:
            suite_a = kl_payload

    if isinstance(suite_a, Mapping) and suite_a:
        ks.present = True
        if "pass" in suite_a:
            ks.suite_a_pass = bool(suite_a["pass"])
        for fld in ("overall_max_kl", "max_kl", "sym_kl"):
            if suite_a.get(fld) is not None:
                ks.overall_max_kl = float(suite_a[fld])
                break
        for fld in ("overall_mean_kl", "mean_kl"):
            if suite_a.get(fld) is not None:
                ks.overall_mean_kl = float(suite_a[fld])
                break
        ks.total_top1_match = str(suite_a.get("total_top1_match") or suite_a.get("top1_match") or "")
        sp = _find_short_prompt_block(suite_a)
        if sp is not None:
            if "pass" in sp:
                ks.short_prompt_pass = bool(sp["pass"])
            if sp.get("max_kl") is not None:
                ks.short_prompt_max_kl = float(sp["max_kl"])
            ks.short_prompt_top1 = str(sp.get("top1_match") or "")
        for err in suite_a.get("failures") or []:
            ks.failures.append(str(err))

    if isinstance(row_invariant_payload, Mapping) and row_invariant_payload:
        ks.present = True
        if "pass" in row_invariant_payload:
            ks.row_invariant_pass = bool(row_invariant_payload["pass"])
        if row_invariant_payload.get("max_kl") is not None:
            ks.row_invariant_max_kl = float(row_invariant_payload["max_kl"])
        for err in row_invariant_payload.get("failures") or []:
            ks.failures.append(str(err))

    if isinstance(router_flips_payload, Mapping) and router_flips_payload:
        ks.present = True
        if "pass" in router_flips_payload:
            ks.router_flips_pass = bool(router_flips_payload["pass"])
        if router_flips_payload.get("total_flips") is not None:
            ks.router_total_flips = int(router_flips_payload["total_flips"])
        for err in router_flips_payload.get("failures") or []:
            ks.failures.append(str(err))

    if isinstance(cross_node_payload, Mapping) and cross_node_payload:
        ks.present = True
        ks.cross_node_present = True
        if "pass" in cross_node_payload:
            ks.cross_node_pass = bool(cross_node_payload["pass"])
        if cross_node_payload.get("max_kl") is not None:
            ks.cross_node_max_kl = float(cross_node_payload["max_kl"])
        ks.cross_node_needle_agreement = str(cross_node_payload.get("needle_agreement") or "")
        for err in cross_node_payload.get("failures") or []:
            ks.failures.append(str(err))

    return ks


def parse_cold_drop_receipt(payload: Mapping[str, Any] | None) -> ColdDropSummary:
    """Ingest native JSON receipt from tools/agx/cold_drop_determinism_gate.py."""
    cd = ColdDropSummary()
    if not isinstance(payload, Mapping) or not payload:
        return cd
    cd.present = True
    if "pass" in payload:
        cd.passed = bool(payload["pass"])
    cd.expected_runs = int(payload.get("expected_runs", 8))
    cd.matching_runs = int(payload.get("matching_runs", 0))
    cd.unique_hashes = int(payload.get("unique_hashes", 0))
    cd.determinism_ratio = str(payload.get("determinism_ratio") or f"{cd.matching_runs}/{cd.expected_runs}")
    cd.canonical_sha256 = str(payload.get("canonical_sha256") or "")
    if payload.get("mem_offset_mhz") is not None:
        cd.mem_offset_mhz = int(payload["mem_offset_mhz"])
    cd.failures = [str(f) for f in (payload.get("failures") or [])]
    return cd


# ---------------------------------------------------------------------------
# Strict Promotion Gate Evaluator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GatePolicy:
    max_kl: float = 1e-4
    cross_node_max_kl: float = 0.15
    min_cold_drop_matches: int = 8
    max_vm_swap_kb: float = 0.0
    min_free_vram_mib: float = 600.0
    max_protected_vram_temp_c: float = 76.0
    max_global_vram_temp_c: float = 82.0
    max_new_remaps: int = 0
    max_remap_pending: int = 0
    max_new_xids: int = 0
    max_new_aer_uncorrectable: int = 0
    power_tolerance_watts: float = 0.0
    require_all_gates: bool = False


def evaluate_promotion_gates(
    kl: KlSummary,
    cold_drop: ColdDropSummary,
    telemetry: TelemetrySummary,
    policy: GatePolicy,
) -> tuple[str, list[str]]:
    """Evaluate all strict promotion gates. Any violation -> REJECTED regardless of tok/s."""
    violations: list[str] = []

    # 1. KL divergence & T<256 precision & cross-node agreement
    if kl.present:
        worst_kl = kl.worst_same_node_kl
        if worst_kl is not None and worst_kl > policy.max_kl:
            violations.append(f"KL_EXCEEDED: max_kl={worst_kl:.6g} > {policy.max_kl:.6g}")
        if kl.short_prompt_max_kl is not None and kl.short_prompt_max_kl > policy.max_kl:
            msg = f"SHORT_PROMPT_KL_EXCEEDED: T<256 max_kl={kl.short_prompt_max_kl:.6g} > {policy.max_kl:.6g}"
            if not any("KL_EXCEEDED" in v for v in violations):
                violations.append(msg)
        if kl.short_prompt_pass is False:
            violations.append("SHORT_PROMPT_GATE_FAILED: T<256 precision gate returned fail")
        if kl.suite_a_pass is False:
            violations.append("SUITE_A_KL_FAILED: Suite A Extended KL gate returned fail")
        if kl.row_invariant_pass is False:
            violations.append("ROW_INVARIANT_FAILED: solo vs batch reduction mismatch")
        if kl.router_flips_pass is False:
            violations.append(f"ROUTER_FLIPS_FAILED: total_flips={kl.router_total_flips}")
        if kl.cross_node_present:
            if kl.cross_node_pass is False:
                violations.append("CROSS_NODE_FAILED: sm_89 vs sm_86 agreement gate returned fail")
            elif kl.cross_node_max_kl is not None and kl.cross_node_max_kl > policy.cross_node_max_kl:
                violations.append(
                    f"CROSS_NODE_KL_EXCEEDED: max_kl={kl.cross_node_max_kl:.6g} > {policy.cross_node_max_kl:.6g}"
                )
    elif policy.require_all_gates:
        violations.append("MISSING_KL_RECEIPT: Suite A Extended KL proof required")

    # 2. 8/8 Cold-Drop bitwise determinism
    if cold_drop.present:
        if (
            cold_drop.matching_runs < policy.min_cold_drop_matches
            or cold_drop.matching_runs < cold_drop.expected_runs
            or cold_drop.unique_hashes != 1
            or cold_drop.passed is False
        ):
            violations.append(
                f"COLD_DROP_FAILED: {cold_drop.matching_runs}/{cold_drop.expected_runs} matched "
                f"(require >={policy.min_cold_drop_matches}/{policy.min_cold_drop_matches}, "
                f"unique_hashes={cold_drop.unique_hashes})"
            )
    elif policy.require_all_gates:
        violations.append("MISSING_COLD_DROP_RECEIPT: 8/8 determinism proof required")

    # 3. Thermal, power, VRAM floor, VmSwap, row-remap, Xid, AER gates
    if telemetry.present:
        if telemetry.vm_swap_kb > policy.max_vm_swap_kb:
            violations.append(f"VMSWAP_NONZERO: VmSwap={telemetry.vm_swap_kb:.1f} kB > {policy.max_vm_swap_kb:.1f} kB")

        if telemetry.min_free_vram_mib is not None and telemetry.min_free_vram_mib < policy.min_free_vram_mib:
            violations.append(
                f"VRAM_FLOOR_VIOLATED: min_free_vram={telemetry.min_free_vram_mib:.1f} MiB < {policy.min_free_vram_mib:.1f} MiB"
            )

        # Per-GPU power limit check
        power_breaches: list[str] = []
        for g in telemetry.gpus.values():
            if g.power_watts is not None and g.power_limit_watts is not None:
                if g.power_watts > (g.power_limit_watts + policy.power_tolerance_watts):
                    power_breaches.append(f"{g.pci_bdf or g.gpu_id}={g.power_watts:.1f}W>{g.power_limit_watts:.1f}W")
        if power_breaches:
            violations.append(f"POWER_LIMIT_EXCEEDED: {', '.join(power_breaches)}")
        elif telemetry.power_limit_exceeded:
            violations.append("POWER_LIMIT_EXCEEDED: telemetry flagged power limit breach")

        # Protected GPU VRAM temperature gate (<= 76C) & global VRAM temperature cap
        protected_gpus = [g for g in telemetry.gpus.values() if g.protected]
        if protected_gpus:
            for g in protected_gpus:
                if g.t_vram_c is not None and g.t_vram_c > policy.max_protected_vram_temp_c:
                    violations.append(
                        f"PROTECTED_VRAM_TEMP_EXCEEDED: {g.pci_bdf or g.gpu_id} "
                        f"T_vram={g.t_vram_c:.1f}C > {policy.max_protected_vram_temp_c:.1f}C"
                    )
            for g in telemetry.gpus.values():
                if not g.protected and g.t_vram_c is not None and g.t_vram_c > policy.max_global_vram_temp_c:
                    violations.append(
                        f"GLOBAL_VRAM_TEMP_EXCEEDED: {g.pci_bdf or g.gpu_id} "
                        f"T_vram={g.t_vram_c:.1f}C > {policy.max_global_vram_temp_c:.1f}C"
                    )
        elif telemetry.max_t_vram_c is not None and telemetry.max_t_vram_c > policy.max_protected_vram_temp_c:
            violations.append(
                f"PROTECTED_VRAM_TEMP_EXCEEDED: T_vram={telemetry.max_t_vram_c:.1f}C > {policy.max_protected_vram_temp_c:.1f}C"
            )

        if telemetry.total_new_remaps > policy.max_new_remaps:
            violations.append(
                f"NEW_ROW_REMAPS: new_remaps={telemetry.total_new_remaps} > {policy.max_new_remaps}"
            )
        if telemetry.total_remap_pending > policy.max_remap_pending:
            violations.append(
                f"REMAP_PENDING: remap_pending={telemetry.total_remap_pending} > {policy.max_remap_pending}"
            )
        if telemetry.total_new_xids > policy.max_new_xids:
            violations.append(f"XID_ERRORS: new_xids={telemetry.total_new_xids} > {policy.max_new_xids}")
        if telemetry.total_new_aer_uncorrectable > policy.max_new_aer_uncorrectable:
            violations.append(
                f"AER_UNCORRECTABLE: aer_uncorrectable={telemetry.total_new_aer_uncorrectable} > "
                f"{policy.max_new_aer_uncorrectable}"
            )
    elif policy.require_all_gates:
        violations.append("MISSING_TELEMETRY_RECEIPT: thermal/power/VRAM/Xid proof required")

    status = "PASS" if not violations else "REJECTED"
    return status, violations


# ---------------------------------------------------------------------------
# Candidate Evaluation & 4-Objective Pareto Frontier Ranking
# ---------------------------------------------------------------------------

@dataclass
class ArmEvaluation:
    arm_id: str
    label: str
    profile: HardwareProfile
    model_physics: ModelPhysics
    status: str  # "PASS" | "REJECTED"
    violations: list[str]
    primary_metric: str
    primary_tok_s: float
    decode_sol_pct: float
    prefill_sol_pct: float
    peak_sol_pct: float
    kl_score: float  # lower is better
    thermal_margin_c: float  # higher is better (protected_cap - observed_t_vram)
    vram_headroom_mib: float  # higher is better (min_free_vram - floor)
    sweeps: dict[str, SweepRooflineResult]
    vision: VisionMetrics
    kl: KlSummary
    cold_drop: ColdDropSummary
    telemetry: TelemetrySummary
    pareto_rank: int | None = None
    is_pareto_optimal: bool = False
    dominated_by: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _select_primary_metric(
    sweeps: Mapping[str, SweepRooflineResult],
    preferred: str | None = None,
) -> tuple[str, float]:
    if preferred:
        norm = normalize_sweep_name(preferred)
        if norm in sweeps:
            return norm, sweeps[norm].measured_tok_s
    for key in PRIMARY_DECODE_PRIORITY:
        if key in sweeps:
            return key, sweeps[key].measured_tok_s
    if sweeps:
        best = max(sweeps.values(), key=lambda s: (s.measured_tok_s, s.sweep_id))
        return best.sweep_id, best.measured_tok_s
    return "NONE", 0.0


def evaluate_arm(
    arm_id: str,
    *,
    label: str = "",
    profile: HardwareProfile | str | Mapping[str, Any] | None = None,
    gpu_count_override: int | None = None,
    model_physics: ModelPhysics | Mapping[str, Any] | None = None,
    sweeps_payload: Any = None,
    vision_payload: Mapping[str, Any] | None = None,
    kl_payload: Mapping[str, Any] | None = None,
    cross_node_payload: Mapping[str, Any] | None = None,
    row_invariant_payload: Mapping[str, Any] | None = None,
    router_flips_payload: Mapping[str, Any] | None = None,
    cold_drop_payload: Mapping[str, Any] | None = None,
    prometheus_text: str | None = None,
    sentinel_json: Mapping[str, Any] | None = None,
    protected_gpus: Sequence[str] = (),
    baseline_remaps: Mapping[str, int] | None = None,
    policy: GatePolicy | None = None,
    primary_metric: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> ArmEvaluation:
    """Ingest all receipts for one candidate arm, compute roofline % SOL, and run promotion gates."""
    eff_policy = policy or GatePolicy()
    eff_profile = resolve_hardware_profile(profile, gpu_count_override=gpu_count_override)
    eff_physics = resolve_model_physics(model_physics)

    sweeps, vision = parse_sweeps_payload(sweeps_payload, eff_profile, eff_physics)
    if vision_payload is not None:
        vision = parse_vision_payload(vision_payload, base=vision)

    kl = parse_kl_receipts(
        kl_payload,
        cross_node_payload=cross_node_payload,
        row_invariant_payload=row_invariant_payload,
        router_flips_payload=router_flips_payload,
    )
    cold_drop = parse_cold_drop_receipt(cold_drop_payload)
    telemetry = ingest_telemetry(
        prometheus_text=prometheus_text,
        sentinel_json=sentinel_json,
        protected_gpus=protected_gpus,
        baseline_remaps=baseline_remaps,
        default_power_limit_watts=eff_profile.power_limit_watts_per_gpu,
    )

    status, violations = evaluate_promotion_gates(kl, cold_drop, telemetry, eff_policy)

    p_name, p_tok_s = _select_primary_metric(sweeps, preferred=primary_metric)
    decode_sols = [s.sol_pct for s in sweeps.values() if s.kind == "decode"]
    prefill_sols = [s.sol_pct for s in sweeps.values() if s.kind == "prefill"]
    all_sols = [s.sol_pct for s in sweeps.values()]

    kl_score = kl.worst_same_node_kl if kl.worst_same_node_kl is not None else 0.0
    observed_prot_vram = telemetry.max_protected_t_vram_c
    thermal_margin = (
        round(eff_policy.max_protected_vram_temp_c - observed_prot_vram, 2)
        if observed_prot_vram is not None
        else 0.0
    )
    vram_headroom = (
        round(telemetry.min_free_vram_mib - eff_policy.min_free_vram_mib, 1)
        if telemetry.min_free_vram_mib is not None
        else 0.0
    )

    return ArmEvaluation(
        arm_id=str(arm_id),
        label=str(label or arm_id),
        profile=eff_profile,
        model_physics=eff_physics,
        status=status,
        violations=violations,
        primary_metric=p_name,
        primary_tok_s=round(p_tok_s, 2),
        decode_sol_pct=round(max(decode_sols), 2) if decode_sols else 0.0,
        prefill_sol_pct=round(max(prefill_sols), 2) if prefill_sols else 0.0,
        peak_sol_pct=round(max(all_sols), 2) if all_sols else 0.0,
        kl_score=kl_score,
        thermal_margin_c=thermal_margin,
        vram_headroom_mib=vram_headroom,
        sweeps=sweeps,
        vision=vision,
        kl=kl,
        cold_drop=cold_drop,
        telemetry=telemetry,
        metadata=dict(metadata or {}),
    )


def pareto_dominates(a: ArmEvaluation, b: ArmEvaluation, *, eps: float = 1e-12) -> bool:
    """Return True iff PASS arm `a` Pareto-dominates PASS arm `b` on (throughput, KL, thermal, VRAM)."""
    if a.status != "PASS" or b.status != "PASS":
        return False

    # Maximize throughput, minimize KL (maximize -KL), maximize thermal_margin_c, maximize vram_headroom_mib
    ge_all = (
        a.primary_tok_s >= b.primary_tok_s - eps
        and a.kl_score <= b.kl_score + eps
        and a.thermal_margin_c >= b.thermal_margin_c - eps
        and a.vram_headroom_mib >= b.vram_headroom_mib - eps
    )
    if not ge_all:
        return False
    gt_any = (
        a.primary_tok_s > b.primary_tok_s + eps
        or a.kl_score < b.kl_score - eps
        or a.thermal_margin_c > b.thermal_margin_c + eps
        or a.vram_headroom_mib > b.vram_headroom_mib + eps
    )
    return gt_any


def rank_pareto_frontier(arms: Sequence[ArmEvaluation]) -> list[ArmEvaluation]:
    """Perform exact non-dominated sorting across PASS arms; REJECTED arms sort below all PASS arms."""
    passing = [a for a in arms if a.status == "PASS"]
    rejected = [a for a in arms if a.status != "PASS"]

    for a in arms:
        a.pareto_rank = None
        a.is_pareto_optimal = False
        a.dominated_by = []

    # Record full dominance graph across all PASS arms
    for b in passing:
        b.dominated_by = sorted(a.arm_id for a in passing if a.arm_id != b.arm_id and pareto_dominates(a, b))

    # Iterative peeling into Pareto fronts 1, 2, 3...
    remaining = list(passing)
    front_idx = 1
    while remaining:
        front = [
            cand
            for cand in remaining
            if not any(other.arm_id != cand.arm_id and pareto_dominates(other, cand) for other in remaining)
        ]
        if not front:
            # Defensive fallback (impossible under transitive strict order)
            front = list(remaining)
        for item in front:
            item.pareto_rank = front_idx
            item.is_pareto_optimal = front_idx == 1
        front_ids = {item.arm_id for item in front}
        remaining = [item for item in remaining if item.arm_id not in front_ids]
        front_idx += 1

    passing.sort(
        key=lambda a: (
            a.pareto_rank if a.pareto_rank is not None else 10**9,
            -a.primary_tok_s,
            a.kl_score,
            -a.thermal_margin_c,
            -a.vram_headroom_mib,
            a.arm_id,
        )
    )
    rejected.sort(key=lambda a: (-a.primary_tok_s, a.arm_id))
    return passing + rejected


# ---------------------------------------------------------------------------
# Structured JSON & Obsidian Markdown Receipt Rendering
# ---------------------------------------------------------------------------

def build_leaderboard_receipt(
    arms: Sequence[ArmEvaluation],
    policy: GatePolicy,
    *,
    title: str = "Strata-AGX Continuous Roofline, KL, Cold-Drop & Thermal Pareto Leaderboard",
    date_str: str | None = None,
    project: str = "strata-agx",
) -> dict[str, Any]:
    """Assemble deterministic JSON leaderboard receipt with canonical SHA-256 digest."""
    ranked = rank_pareto_frontier(arms)
    eff_date = date_str or datetime.date.today().isoformat()
    passing = [a for a in ranked if a.status == "PASS"]
    rejected = [a for a in ranked if a.status != "PASS"]
    frontier = [a.arm_id for a in passing if a.is_pareto_optimal]

    def _serialize_arm(a: ArmEvaluation) -> dict[str, Any]:
        return {
            "arm_id": a.arm_id,
            "label": a.label,
            "status": a.status,
            "pareto_rank": a.pareto_rank,
            "is_pareto_optimal": a.is_pareto_optimal,
            "dominated_by": list(a.dominated_by),
            "violations": list(a.violations),
            "hardware_profile": {
                **asdict(a.profile),
                "total_int8_tops": round(a.profile.total_int8_tops, 2),
                "total_mem_bw_gbs": round(a.profile.total_mem_bw_gbs, 2),
                "ridge_ops_per_byte": round(a.profile.ridge_ops_per_byte, 2),
            },
            "model_physics": asdict(a.model_physics),
            "objectives": {
                "primary_metric": a.primary_metric,
                "primary_tok_s": a.primary_tok_s,
                "decode_sol_pct": a.decode_sol_pct,
                "prefill_sol_pct": a.prefill_sol_pct,
                "peak_sol_pct": a.peak_sol_pct,
                "kl_score": a.kl_score,
                "thermal_margin_c": a.thermal_margin_c,
                "vram_headroom_mib": a.vram_headroom_mib,
            },
            "sweeps": {k: asdict(v) for k, v in sorted(a.sweeps.items())},
            "vision": asdict(a.vision),
            "kl": asdict(a.kl),
            "cold_drop": asdict(a.cold_drop),
            "telemetry": {
                "present": a.telemetry.present,
                "vm_swap_kb": a.telemetry.vm_swap_kb,
                "min_free_vram_mib": a.telemetry.min_free_vram_mib,
                "max_t_vram_c": a.telemetry.max_t_vram_c,
                "max_protected_t_vram_c": a.telemetry.max_protected_t_vram_c,
                "max_t_core_c": a.telemetry.max_t_core_c,
                "max_power_watts": a.telemetry.max_power_watts,
                "power_limit_exceeded": a.telemetry.power_limit_exceeded,
                "total_remap_uncorrectable": a.telemetry.total_remap_uncorrectable,
                "total_new_remaps": a.telemetry.total_new_remaps,
                "total_remap_pending": a.telemetry.total_remap_pending,
                "total_xids": a.telemetry.total_xids,
                "total_new_xids": a.telemetry.total_new_xids,
                "total_aer_uncorrectable": a.telemetry.total_aer_uncorrectable,
                "total_new_aer_uncorrectable": a.telemetry.total_new_aer_uncorrectable,
                "sensor_degraded": a.telemetry.sensor_degraded,
                "gpus": {
                    k: {
                        **asdict(g),
                        "effective_new_remaps": g.effective_new_remaps(),
                        "effective_new_xids": g.effective_new_xids(),
                        "effective_new_aer": g.effective_new_aer(),
                    }
                    for k, g in sorted(a.telemetry.gpus.items())
                },
            },
            "metadata": a.metadata,
        }

    payload: dict[str, Any] = {
        "schema_version": "strata-agx-pareto-leaderboard/v1",
        "title": title,
        "date": eff_date,
        "project": project,
        "summary": {
            "total_arms": len(ranked),
            "passed_arms": len(passing),
            "rejected_arms": len(rejected),
            "pareto_frontier_ids": frontier,
            "all_gates_passed": len(ranked) > 0 and len(rejected) == 0,
        },
        "gate_policy": asdict(policy),
        "arms": [_serialize_arm(a) for a in ranked],
    }
    canonical_bytes = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(canonical_bytes).hexdigest()
    return payload


def _fmt_opt(val: float | int | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "unmeasured"
    return f"{val:{fmt}}{suffix}"


def render_obsidian_markdown(receipt: Mapping[str, Any]) -> str:
    """Render deterministic, config-bound Obsidian Evidence Markdown with valid YAML frontmatter."""
    title = str(receipt["title"])
    date_str = str(receipt["date"])
    project = str(receipt.get("project") or "strata-agx")
    summary = receipt["summary"]
    policy = receipt["gate_policy"]
    arms = receipt["arms"]
    digest = str(receipt.get("receipt_sha256") or "")

    safe_title = title.replace('"', '\\"')
    frontier_str = ", ".join(f"`{x}`" for x in summary["pareto_frontier_ids"]) or "None"
    verdict = "PASS" if summary["all_gates_passed"] else ("PARTIAL" if summary["passed_arms"] > 0 else "REJECTED")

    lines: list[str] = [
        "---",
        f'title: "{safe_title}"',
        "truth_class: evidence",
        "status: sealed",
        f'updated: "{date_str}"',
        "privacy: private",
        f"project: {project}",
        "tags: [evidence, strata-agx, pareto-leaderboard, roofline, kl-gate, cold-drop, thermal]",
        "---",
        "",
        f"# {title}",
        "",
        f"> **Verdict:** **{verdict}** — `{summary['passed_arms']}/{summary['total_arms']}` arms passed all promotion gates, "
        f"`{summary['rejected_arms']}` rejected. **Pareto Frontier (Rank 1):** {frontier_str}.  ",
        f"> **Config-Bound Receipt SHA-256:** `{digest}`",
        "",
        "## 1. Strict Promotion Gate Policy",
        "",
        "| Gate | Hard Limit | Action on Violation |",
        "|---|---|---|",
        f"| Suite A Extended KL & `T<256` Precision | `max_kl <= {policy['max_kl']:.1e}` | `REJECTED` |",
        f"| Cross-Node `sm_89` vs `sm_86` Agreement | `max_kl <= {policy['cross_node_max_kl']:.3f}` & needle parity | `REJECTED` |",
        f"| Cold-Drop Bitwise Determinism | `{policy['min_cold_drop_matches']}/{policy['min_cold_drop_matches']}` identical SHA-256 (`unique_hashes == 1`) | `REJECTED` |",
        f"| Process Swap (`VmSwap`) | `<= {policy['max_vm_swap_kb']:.0f} kB` | `REJECTED` |",
        f"| Free VRAM Floor | `>= {policy['min_free_vram_mib']:.0f} MiB` on all GPUs | `REJECTED` |",
        f"| Protected GPU VRAM Temp (`T_vram`) | `<= {policy['max_protected_vram_temp_c']:.1f}°C` (global `<= {policy['max_global_vram_temp_c']:.1f}°C`) | `REJECTED` |",
        "| Per-GPU Power Cap | `power_watts <= profile_limit` | `REJECTED` |",
        f"| Silicon Reliability (`remaps` / `Xids` / `AER`) | `new_remaps <= {policy['max_new_remaps']}`, `pending <= {policy['max_remap_pending']}`, `new_xids <= {policy['max_new_xids']}`, `new_aer <= {policy['max_new_aer_uncorrectable']}` | `REJECTED` |",
        "",
        "## 2. Pareto-Frontier Leaderboard",
        "",
        "| Rank | Pareto Front | Arm | Status | Profile | Primary Metric (`tok/s`) | Peak Decode `% SOL` | Peak Prefill `% SOL` | Max KL | Cold-Drop | Protected `T_vram` (Margin) | Min Free VRAM | Peak Power | `VmSwap` | Notes / Dominance |",
        "|---:|---:|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]

    for idx, arm in enumerate(arms, 1):
        obj = arm["objectives"]
        hp = arm["hardware_profile"]
        kl = arm["kl"]
        cd = arm["cold_drop"]
        tel = arm["telemetry"]

        front_disp = f"**F{arm['pareto_rank']}**" if arm["is_pareto_optimal"] else (
            f"F{arm['pareto_rank']}" if arm["pareto_rank"] is not None else "EXCLUDED"
        )
        status_disp = "**PASS**" if arm["status"] == "PASS" else "**REJECTED**"
        kl_disp = f"{obj['kl_score']:.2e}" if kl["present"] else "unmeasured"
        cd_disp = cd["determinism_ratio"] if cd["present"] else "unmeasured"
        if tel["max_protected_t_vram_c"] is not None:
            tvram_disp = f"{tel['max_protected_t_vram_c']:.1f}°C (`{obj['thermal_margin_c']:+.1f}°C`)"
        else:
            tvram_disp = "unmeasured"
        vram_disp = _fmt_opt(tel["min_free_vram_mib"], ".0f", " MiB")
        pwr_disp = _fmt_opt(tel["max_power_watts"], ".1f", " W")
        swap_disp = f"{tel['vm_swap_kb']:.0f} kB" if tel["present"] else "unmeasured"

        if arm["status"] != "PASS":
            notes = "; ".join(arm["violations"])
        elif arm["is_pareto_optimal"]:
            notes = "Pareto-optimal"
        else:
            notes = "Dominated by: " + ", ".join(arm["dominated_by"])

        lines.append(
            f"| {idx} | {front_disp} | `{arm['arm_id']}` | {status_disp} | {hp['name']} | "
            f"`{obj['primary_metric']}` **{obj['primary_tok_s']:.2f}** | {obj['decode_sol_pct']:.1f}% | "
            f"{obj['prefill_sol_pct']:.1f}% | {kl_disp} | {cd_disp} | {tvram_disp} | {vram_disp} | "
            f"{pwr_disp} | {swap_disp} | {notes} |"
        )

    lines.extend([
        "",
        "## 3. Roofline `% SOL` Breakdown by Sweep",
        "",
        "| Arm | Profile (`TOPS` / `GB/s` / Ridge) | Sweep | Regime | Batch | Context | Measured (`tok/s`) | Roofline Ceiling (`tok/s`) | `% SOL` | AI (`ops/B`) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])

    sweep_rows_added = 0
    for arm in arms:
        hp = arm["hardware_profile"]
        hw_str = f"{hp['arch']}×{hp['gpu_count']} (`{hp['total_int8_tops']:.1f}` / `{hp['total_mem_bw_gbs']:.0f}` / `{hp['ridge_ops_per_byte']:.1f}`)"
        for sid, sw in arm["sweeps"].items():
            sweep_rows_added += 1
            lines.append(
                f"| `{arm['arm_id']}` | {hw_str} | `{sid}` | `{sw['bound_regime']}` | {sw['batch_size']} | "
                f"{sw['context_tokens']} | {sw['measured_tok_s']:.2f} | {sw['ceiling_tok_s']:.2f} | "
                f"**{sw['sol_pct']:.2f}%** | {sw['arithmetic_intensity']:.1f} |"
            )
    if sweep_rows_added == 0:
        lines.append("| — | — | — | — | — | — | — | — | — | — |")

    # Vision latency table (only if any arm reports vision data)
    vision_arms = [
        a for a in arms
        if any(
            a["vision"].get(k) is not None
            for k in ("latency_1080p_ms", "latency_1440p_ms", "ttft_p50_ms", "coding_itl_p99_ms")
        )
    ]
    if vision_arms:
        lines.extend([
            "",
            "## 4. GPU Vision Full-Resolution & Mixed-Burst Latency",
            "",
            "| Arm | 1080p Encode (`ms`) | 1440p Encode (`ms`) | Vision TTFT P50 (`ms`) | Vision TTFT P95 (`ms`) | Coding ITL P99 (`ms`) | Max Coding Stall (`ms`) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for arm in vision_arms:
            v = arm["vision"]
            lines.append(
                f"| `{arm['arm_id']}` | {_fmt_opt(v['latency_1080p_ms'], '.2f')} | {_fmt_opt(v['latency_1440p_ms'], '.2f')} | "
                f"{_fmt_opt(v['ttft_p50_ms'], '.2f')} | {_fmt_opt(v['ttft_p95_ms'], '.2f')} | "
                f"{_fmt_opt(v['coding_itl_p99_ms'], '.2f')} | {_fmt_opt(v['coding_max_stall_ms'], '.2f')} |"
            )

    sec_num = 5 if vision_arms else 4
    lines.extend([
        "",
        f"## {sec_num}. Numerical Fidelity & Determinism Ledger",
        "",
        "| Arm | Suite A Max KL | `T<256` Gate (`max_kl`) | Top-1 Match | Cross-Node (`sm_89` vs `sm_86`) | Cold-Drop SHA-256 |",
        "|---|---:|---|---|---|---|",
    ])
    for arm in arms:
        kl = arm["kl"]
        cd = arm["cold_drop"]
        sa_kl = _fmt_opt(kl["overall_max_kl"], ".2e")
        sp_gate = (
            f"{'PASS' if kl['short_prompt_pass'] else 'FAIL'} ({kl['short_prompt_max_kl']:.2e})"
            if kl["short_prompt_max_kl"] is not None
            else ("PASS" if kl["short_prompt_pass"] else ("FAIL" if kl["short_prompt_pass"] is False else "unmeasured"))
        )
        cn_disp = (
            f"{'PASS' if kl['cross_node_pass'] else 'FAIL'} (`max_kl={kl['cross_node_max_kl']:.4f}`, needles `{kl['cross_node_needle_agreement']}`)"
            if kl["cross_node_present"] and kl["cross_node_max_kl"] is not None
            else ("PASS" if kl["cross_node_pass"] else ("FAIL" if kl["cross_node_pass"] is False else "unmeasured"))
        )
        cd_disp = (
            f"`{cd['determinism_ratio']}` (`{cd['canonical_sha256'][:12]}`)"
            if cd["present"] and cd["canonical_sha256"]
            else (f"`{cd['determinism_ratio']}`" if cd["present"] else "unmeasured")
        )
        lines.append(
            f"| `{arm['arm_id']}` | {sa_kl} | {sp_gate} | `{kl['total_top1_match'] or 'unmeasured'}` | {cn_disp} | {cd_disp} |"
        )

    lines.extend([
        "",
        f"## {sec_num + 1}. Thermal, Power & Silicon Reliability Ledger",
        "",
        "| Arm | GPU / PCI BDF | Protected | `T_vram` | `T_core` | Power / Cap | Free VRAM | Remaps (`new` / `pending`) | New Xids | New AER |",
        "|---|---|---|---:|---:|---|---:|---|---:|---:|",
    ])
    gpu_rows = 0
    for arm in arms:
        gpus = arm["telemetry"]["gpus"]
        for gid, g in gpus.items():
            gpu_rows += 1
            bdf_disp = g["pci_bdf"] or gid
            prot_disp = "YES" if g["protected"] else "no"
            pwr = (
                f"{g['power_watts']:.1f} / {g['power_limit_watts']:.0f} W"
                if g["power_watts"] is not None and g["power_limit_watts"] is not None
                else _fmt_opt(g["power_watts"], ".1f", " W")
            )
            remaps = f"{g['remap_uncorrectable'] or 0} (`+{g['effective_new_remaps']}` / `{g['remap_pending']}`)"
            lines.append(
                f"| `{arm['arm_id']}` | `{bdf_disp}` | {prot_disp} | {_fmt_opt(g['t_vram_c'], '.1f', '°C')} | "
                f"{_fmt_opt(g['t_core_c'], '.1f', '°C')} | {pwr} | {_fmt_opt(g['free_vram_mib'], '.0f', ' MiB')} | "
                f"{remaps} | {g['effective_new_xids']} | {g['effective_new_aer']} |"
            )
    if gpu_rows == 0:
        lines.append("| — | — | — | — | — | — | — | — | — | — |")

    rejected_arms = [a for a in arms if a["status"] != "PASS"]
    if rejected_arms:
        lines.extend([
            "",
            f"## {sec_num + 2}. Rejected Arms Audit Log",
            "",
        ])
        for arm in rejected_arms:
            lines.append(f"- **`{arm['arm_id']}` (`REJECTED`)**:")
            for v in arm["violations"]:
                lines.append(f"  - `{v}`")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# File / Manifest Loading & CLI
# ---------------------------------------------------------------------------

def _load_json_opt(path_str: str | None, *, base_dir: Path | None = None) -> Any:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return json.loads(p.read_text(encoding="utf-8"))


def _load_text_opt(path_str: str | None, *, base_dir: Path | None = None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return p.read_text(encoding="utf-8")


def _fetch_prometheus_url(url: str, timeout_s: float = 10.0) -> str:
    req = urllib.request.Request(url, headers={"Accept": "text/plain"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", errors="replace")


def load_arms_from_manifest(
    manifest_path: Path,
    *,
    policy: GatePolicy,
    primary_metric: str | None = None,
    cli_protected_gpus: Sequence[str] = (),
    cli_baseline_remaps: Mapping[str, int] | None = None,
    power_limit_override: float | None = None,
) -> tuple[list[ArmEvaluation], dict[str, Any]]:
    """Load and evaluate all arms declared in a manifest JSON file."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    raw_arms = data.get("arms")
    if not isinstance(raw_arms, list):
        raise ValueError(f"Manifest {manifest_path} must contain an 'arms' list.")

    manifest_prot = list(data.get("protected_gpus") or []) + list(cli_protected_gpus)
    manifest_base_remaps: dict[str, int] = {
        str(k): int(v) for k, v in (data.get("baseline_remaps") or {}).items()
    }
    if cli_baseline_remaps:
        manifest_base_remaps.update(cli_baseline_remaps)

    evaluated: list[ArmEvaluation] = []
    for idx, spec in enumerate(raw_arms):
        if not isinstance(spec, Mapping):
            raise ValueError(f"Manifest arm #{idx} is not a JSON object.")
        arm_id = str(spec.get("arm_id") or spec.get("id") or f"arm-{idx}")
        sweeps_data = spec.get("sweeps")
        if sweeps_data is None and spec.get("sweeps_json"):
            sweeps_data = _load_json_opt(str(spec["sweeps_json"]), base_dir=base_dir)

        vision_data = spec.get("vision")
        if vision_data is None and spec.get("vision_json"):
            vision_data = _load_json_opt(str(spec["vision_json"]), base_dir=base_dir)

        kl_data = spec.get("kl")
        if kl_data is None and spec.get("kl_json"):
            kl_data = _load_json_opt(str(spec["kl_json"]), base_dir=base_dir)

        cn_data = spec.get("cross_node")
        if cn_data is None and spec.get("cross_node_json"):
            cn_data = _load_json_opt(str(spec["cross_node_json"]), base_dir=base_dir)

        ri_data = spec.get("row_invariant")
        if ri_data is None and spec.get("row_invariant_json"):
            ri_data = _load_json_opt(str(spec["row_invariant_json"]), base_dir=base_dir)

        rf_data = spec.get("router_flips")
        if rf_data is None and spec.get("router_flips_json"):
            rf_data = _load_json_opt(str(spec["router_flips_json"]), base_dir=base_dir)

        cd_data = spec.get("cold_drop")
        if cd_data is None and spec.get("cold_drop_json"):
            cd_data = _load_json_opt(str(spec["cold_drop_json"]), base_dir=base_dir)

        prom_text = spec.get("prometheus_text")
        if prom_text is None and spec.get("prometheus_file"):
            prom_text = _load_text_opt(str(spec["prometheus_file"]), base_dir=base_dir)

        sentinel_data = spec.get("sentinel") or spec.get("telemetry")
        if sentinel_data is None and spec.get("sentinel_json"):
            sentinel_data = _load_json_opt(str(spec["sentinel_json"]), base_dir=base_dir)

        arm_prot = list(manifest_prot) + list(spec.get("protected_gpus") or [])
        arm_remaps = dict(manifest_base_remaps)
        for k, v in (spec.get("baseline_remaps") or {}).items():
            arm_remaps[str(k)] = int(v)

        arm_profile: Any = spec.get("hardware_profile") or spec.get("profile") or data.get("hardware_profile") or "sm_89"
        if power_limit_override is not None and power_limit_override > 0.0:
            base_prof = resolve_hardware_profile(arm_profile)
            arm_profile = {**asdict(base_prof), "power_limit_watts_per_gpu": float(power_limit_override)}

        ev = evaluate_arm(
            arm_id,
            label=str(spec.get("label") or arm_id),
            profile=arm_profile,
            gpu_count_override=int(spec["gpu_count"]) if spec.get("gpu_count") is not None else None,
            model_physics=spec.get("model_physics") or data.get("model_physics"),
            sweeps_payload=sweeps_data,
            vision_payload=vision_data,
            kl_payload=kl_data,
            cross_node_payload=cn_data,
            row_invariant_payload=ri_data,
            router_flips_payload=rf_data,
            cold_drop_payload=cd_data,
            prometheus_text=str(prom_text) if prom_text is not None else None,
            sentinel_json=sentinel_data if isinstance(sentinel_data, Mapping) else None,
            protected_gpus=arm_prot,
            baseline_remaps=arm_remaps,
            policy=policy,
            primary_metric=primary_metric or data.get("primary_metric"),
            metadata=spec.get("metadata") if isinstance(spec.get("metadata"), Mapping) else None,
        )
        evaluated.append(ev)

    return evaluated, data


def _parse_kv_int_args(items: Sequence[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected KEY=INT format, got {raw!r}")
        k, v = raw.split("=", 1)
        out[k.strip()] = int(v.strip())
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Strata-AGX Automated Continuous Roofline, KL, Cold-Drop & Thermal Pareto Leaderboard."
    )
    ap.add_argument("--manifest", default="", help="Path to multi-arm JSON manifest.")
    ap.add_argument("--arm-id", default="candidate", help="Arm identifier for single-arm CLI mode.")
    ap.add_argument("--label", default="", help="Human-readable label for single-arm CLI mode.")
    ap.add_argument(
        "--profile",
        default="sm_89",
        choices=sorted(BUILTIN_HARDWARE_PROFILES),
        help="Hardware roofline profile (default: sm_89).",
    )
    ap.add_argument("--gpu-count", type=int, default=0, help="Override GPU count for hardware profile.")
    ap.add_argument("--sweeps-json", default="", help="Engine throughput/roofline sweeps JSON file.")
    ap.add_argument("--vision-json", default="", help="GPU vision latency JSON receipt.")
    ap.add_argument("--kl-json", default="", help="Suite A Extended KL receipt JSON.")
    ap.add_argument("--cross-node-json", default="", help="Cross-node sm_89 vs sm_86 agreement JSON.")
    ap.add_argument("--row-invariant-json", default="", help="Row-invariant reduction receipt JSON.")
    ap.add_argument("--router-flips-json", default="", help="40-layer MoE router-flip receipt JSON.")
    ap.add_argument("--cold-drop-json", default="", help="8/8 Cold-Drop determinism receipt JSON.")
    ap.add_argument("--prometheus-file", default="", help="Offline Prometheus text exposition snapshot file.")
    ap.add_argument("--prometheus-url", default="", help="Optional live Prometheus scrape URL (opt-in only).")
    ap.add_argument("--sentinel-json", default="", help="Silicon/thermal sentinel JSON snapshot.")
    ap.add_argument(
        "--protected-gpu",
        action="append",
        default=[],
        help="Protected GPU PCI BDF or index gated at --max-protected-vram-temp-c (repeatable).",
    )
    ap.add_argument(
        "--baseline-remap",
        action="append",
        default=[],
        help="Pre-existing remapped row baseline as GPU_OR_BDF=COUNT (repeatable).",
    )

    # Gate thresholds
    ap.add_argument("--max-kl", type=float, default=1e-4, help="Max allowed Suite A KL (default: 1e-4).")
    ap.add_argument("--cross-node-max-kl", type=float, default=0.15, help="Max cross-node KL (default: 0.15).")
    ap.add_argument("--min-cold-drop", type=int, default=8, help="Required identical cold-drop runs (default: 8).")
    ap.add_argument("--min-free-vram-mib", type=float, default=600.0, help="Min free VRAM floor in MiB (default: 600).")
    ap.add_argument(
        "--max-protected-vram-temp-c",
        type=float,
        default=76.0,
        help="Max VRAM temperature on protected GPU in Celsius (default: 76.0).",
    )
    ap.add_argument(
        "--max-global-vram-temp-c",
        type=float,
        default=82.0,
        help="Max VRAM temperature on non-protected GPUs in Celsius (default: 82.0).",
    )
    ap.add_argument("--max-vm-swap-kb", type=float, default=0.0, help="Max allowed VmSwap in kB (default: 0).")
    ap.add_argument(
        "--max-power-watts",
        type=float,
        default=0.0,
        help="Optional per-GPU power cap override in watts (default: use hardware profile limit).",
    )
    ap.add_argument("--require-all-gates", action="store_true", help="Reject arms missing KL/Cold-Drop/telemetry receipts.")

    # Ranking & output options
    ap.add_argument("--primary-metric", default="", help="Primary sweep metric for Pareto throughput axis.")
    ap.add_argument("--title", default="", help="Leaderboard receipt title.")
    ap.add_argument("--date", default="", help="Deterministic YYYY-MM-DD date for YAML frontmatter.")
    ap.add_argument("--project", default="strata-agx", help="YAML frontmatter project field.")
    ap.add_argument("--out-md", default="", help="Write Markdown Obsidian Evidence receipt to this path.")
    ap.add_argument("--out-json", default="", help="Write structured JSON receipt to this path.")
    ap.add_argument("--check-gates", action="store_true", help="Exit 0 if gated arms PASS, 1 if any REJECTED.")
    ap.add_argument("--candidate", default="", help="With --check-gates, check only this specific arm_id.")
    ap.add_argument(
        "--allow-rejected-peers",
        action="store_true",
        help="With --check-gates (without --candidate), exit 0 iff >=1 arm sits on the Pareto frontier.",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    policy = GatePolicy(
        max_kl=args.max_kl,
        cross_node_max_kl=args.cross_node_max_kl,
        min_cold_drop_matches=args.min_cold_drop,
        max_vm_swap_kb=args.max_vm_swap_kb,
        min_free_vram_mib=args.min_free_vram_mib,
        max_protected_vram_temp_c=args.max_protected_vram_temp_c,
        max_global_vram_temp_c=args.max_global_vram_temp_c,
        require_all_gates=args.require_all_gates,
    )
    baseline_remaps = _parse_kv_int_args(args.baseline_remap)

    manifest_meta: dict[str, Any] = {}
    if args.manifest:
        arms, manifest_meta = load_arms_from_manifest(
            Path(args.manifest),
            policy=policy,
            primary_metric=args.primary_metric or None,
            cli_protected_gpus=args.protected_gpu,
            cli_baseline_remaps=baseline_remaps,
            power_limit_override=args.max_power_watts if args.max_power_watts > 0.0 else None,
        )
    else:
        prom_text = _load_text_opt(args.prometheus_file or None)
        if not prom_text and args.prometheus_url:
            prom_text = _fetch_prometheus_url(args.prometheus_url)
        profile_spec: str | dict[str, Any] = args.profile
        if args.max_power_watts > 0.0:
            profile_spec = {"base": args.profile, "power_limit_watts_per_gpu": args.max_power_watts}
        arm = evaluate_arm(
            args.arm_id,
            label=args.label or args.arm_id,
            profile=profile_spec,
            gpu_count_override=args.gpu_count if args.gpu_count > 0 else None,
            sweeps_payload=_load_json_opt(args.sweeps_json or None),
            vision_payload=_load_json_opt(args.vision_json or None),
            kl_payload=_load_json_opt(args.kl_json or None),
            cross_node_payload=_load_json_opt(args.cross_node_json or None),
            row_invariant_payload=_load_json_opt(args.row_invariant_json or None),
            router_flips_payload=_load_json_opt(args.router_flips_json or None),
            cold_drop_payload=_load_json_opt(args.cold_drop_json or None),
            prometheus_text=prom_text,
            sentinel_json=_load_json_opt(args.sentinel_json or None),
            protected_gpus=args.protected_gpu,
            baseline_remaps=baseline_remaps,
            policy=policy,
            primary_metric=args.primary_metric or None,
        )
        arms = [arm]

    title = (
        args.title
        or str(manifest_meta.get("title") or "")
        or "Strata-AGX Continuous Roofline, KL, Cold-Drop & Thermal Pareto Leaderboard"
    )
    date_str = args.date or str(manifest_meta.get("date") or "") or datetime.date.today().isoformat()
    project = args.project if args.project != "strata-agx" else str(manifest_meta.get("project") or args.project)

    receipt = build_leaderboard_receipt(arms, policy, title=title, date_str=date_str, project=project)
    markdown = render_obsidian_markdown(receipt)

    if args.out_json:
        p_json = Path(args.out_json)
        p_json.parent.mkdir(parents=True, exist_ok=True)
        p_json.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.out_md:
        p_md = Path(args.out_md)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(markdown, encoding="utf-8")

    if not args.out_json and not args.out_md:
        print(markdown)
    else:
        print(
            json.dumps(
                {
                    "summary": receipt["summary"],
                    "receipt_sha256": receipt["receipt_sha256"],
                    "out_json": args.out_json or None,
                    "out_md": args.out_md or None,
                },
                indent=2,
            )
        )

    if args.check_gates:
        if not receipt["arms"]:
            return 1
        if args.candidate:
            matches = [a for a in receipt["arms"] if a["arm_id"] == args.candidate]
            return 0 if (matches and matches[0]["status"] == "PASS") else 1
        if args.allow_rejected_peers:
            return 0 if len(receipt["summary"]["pareto_frontier_ids"]) > 0 else 1
        return 0 if receipt["summary"]["all_gates_passed"] else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
