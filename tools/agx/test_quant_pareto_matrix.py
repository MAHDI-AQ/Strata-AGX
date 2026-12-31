"""Offline pytest suite for tools/agx/quant_pareto_matrix.py.

Covers:
  1. Synthetic GGUF v3 binary header parsing, layer-type classification, and AGX kernel coverage %.
  2. Synthetic PEFT Safetensors LoRA header parsing (`310/310` vs `250/310`, subtree rejection, dim/rank checks).
  3. Calibrated multi-GPU VRAM feasibility checking (`>= 600 MiB/GPU` floor on 4x4090 & 2x3090, q4_0 vs k8v4)
     and first-principles roofline bounds.
  4. Multi-objective Pareto-frontier dominance ranking (NSGA-II front peeling + hard safety-gate filtering).
  5. Mock end-to-end 4-pillar candidate evaluation (`repeat_penalty=1.0` enforced) and CLI JSON/Markdown receipts.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys

import pytest

TOOLS_AGX_DIR = Path(__file__).resolve().parent
if str(TOOLS_AGX_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_AGX_DIR))

import quant_pareto_matrix as qpm  # noqa: E402


# ----------------------------------------------------------------------------
# Synthetic Binary Fixture Builders (Header-Only, Zero Payload Bloat)
# ----------------------------------------------------------------------------

def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_qwen4_gguf(
    path: Path,
    layer_pairs: list[tuple[int, int]],
    *,
    dense_type_id: int = 8,
    output_head_type_id: int = 14,
    include_mtp_blk40: bool = True,
) -> Path:
    """Write a valid GGUF v3 header with Qwen4-35B-A3B tensor dimensions (header only, tiny file)."""
    assert len(layer_pairs) == 40
    meta_entries = [
        ("general.architecture", 8, _pack_gguf_str("qwen4moe")),
        ("qwen4moe.block_count", 4, struct.pack("<I", 40)),
        ("qwen4moe.expert_count", 4, struct.pack("<I", 256)),
        ("qwen4moe.expert_used_count", 4, struct.pack("<I", 8)),
    ]

    tensors: list[tuple[str, list[int], int]] = [
        ("token_embd.weight", [2048, 248320], 30),           # BF16
        ("output.weight", [2048, 248320], output_head_type_id),
        ("output_hc_down.weight", [8192, 256], 30),
        ("output_hc_up.weight", [256, 8192], 30),
        ("output_hc_norm.weight", [8192], 0),
    ]

    for lyr, (gu_t, dn_t) in enumerate(layer_pairs):
        is_qsa = (lyr + 1) % 4 == 0
        # Routed MoE experts: 256 experts x (2048 x 512) for gate, up, down
        tensors.append((f"blk.{lyr}.ffn_gate_exps.weight", [2048, 512, 256], gu_t))
        tensors.append((f"blk.{lyr}.ffn_up_exps.weight", [2048, 512, 256], gu_t))
        tensors.append((f"blk.{lyr}.ffn_down_exps.weight", [512, 2048, 256], dn_t))
        # Shared expert + router
        tensors.append((f"blk.{lyr}.ffn_gate_shexp.weight", [2048, 512], 8))
        tensors.append((f"blk.{lyr}.ffn_up_shexp.weight", [2048, 512], 8))
        tensors.append((f"blk.{lyr}.ffn_down_shexp.weight", [512, 2048], 8))
        tensors.append((f"blk.{lyr}.ffn_gate_inp.weight", [2048, 256], 0))
        # Dense attention / GDN projections
        if is_qsa:
            tensors.append((f"blk.{lyr}.attn_q.weight", [2048, 8192], dense_type_id))
            tensors.append((f"blk.{lyr}.attn_k.weight", [2048, 512], dense_type_id))
            tensors.append((f"blk.{lyr}.attn_v.weight", [2048, 512], dense_type_id))
            tensors.append((f"blk.{lyr}.attn_output.weight", [4096, 2048], dense_type_id))
            tensors.append((f"blk.{lyr}.indexer.k_proj.weight", [2048, 128], 30))
        else:
            tensors.append((f"blk.{lyr}.attn_qkv.weight", [2048, 8192], dense_type_id))
            tensors.append((f"blk.{lyr}.attn_gate.weight", [2048, 4096], dense_type_id))
            tensors.append((f"blk.{lyr}.ssm_out.weight", [4096, 2048], dense_type_id))
            tensors.append((f"blk.{lyr}.ssm_alpha.weight", [2048, 32], 30))
            tensors.append((f"blk.{lyr}.ssm_beta.weight", [2048, 32], 30))
        tensors.append((f"blk.{lyr}.attn_norm.weight", [2048], 0))

    if include_mtp_blk40:
        tensors.append(("blk.40.ffn_gate_exps.weight", [2048, 512, 256], 12))
        tensors.append(("blk.40.ffn_up_exps.weight", [2048, 512, 256], 12))
        tensors.append(("blk.40.ffn_down_exps.weight", [512, 2048, 256], 12))
        tensors.append(("blk.40.attn_q.weight", [2048, 8192], 8))
        tensors.append(("blk.40.ffn_gate_shexp.weight", [2048, 512], 8))

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(meta_entries)))
    for k, vt, raw_val in meta_entries:
        buf.extend(_pack_gguf_str(k))
        buf.extend(struct.pack("<I", vt))
        buf.extend(raw_val)

    offset = 0
    for name, dims, qtype in tensors:
        buf.extend(_pack_gguf_str(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", qtype, offset))
        offset += qpm.tensor_nbytes(dims, qtype)

    path.write_bytes(bytes(buf))
    return path


def _write_synthetic_lora_dir(
    root: Path,
    *,
    rank: int,
    alpha: float,
    include_gdn_ab: bool = True,
    use_rslora: bool = False,
    use_dora: bool = False,
    add_visual_tensor: bool = False,
    corrupt_dim_layer0: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "r": rank,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
        "use_dora": use_dora,
        "lora_dropout": 0.0,
    }
    (root / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    hdr: dict[str, dict] = {}
    off = 0

    def _add(key: str, shape: list[int], dtype: str = "F32") -> None:
        nonlocal off
        elems = 1
        for d in shape:
            elems *= d
        nb = elems * (4 if dtype == "F32" else 2)
        hdr[key] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb

    for lyr in range(40):
        is_qsa = (lyr + 1) % 4 == 0
        mods = ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"]
        if is_qsa:
            mods.extend(["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"])
        else:
            mods.extend(["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"])
            if include_gdn_ab:
                mods.extend(["linear_attn.in_proj_a", "linear_attn.in_proj_b"])
        for mod in mods:
            _, in_d, out_d = qpm.PEFT_TARGET_SPECS[mod]
            if corrupt_dim_layer0 and lyr == 0 and mod == "linear_attn.in_proj_qkv":
                in_d += 64
            pfx = f"base_model.model.model.language_model.layers.{lyr}.{mod}"
            _add(f"{pfx}.lora_A.weight", [rank, in_d])
            _add(f"{pfx}.lora_B.weight", [out_d, rank])

    if add_visual_tensor:
        _add("base_model.model.visual.layers.0.self_attn.q_proj.lora_A.weight", [rank, 1152])
        _add("base_model.model.mtp.layers.0.self_attn.q_proj.lora_A.weight", [rank, 2048])

    hdr_bytes = json.dumps(hdr).encode("utf-8")
    (root / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes)
    return root


def _make_q4ks_pairs() -> list[tuple[int, int]]:
    # Matches actual Q4_K_S layer distribution: L0 Q2_K/IQ4_XS, L1/L2/L12 Q3_K/IQ4_XS, L13 Q3_K/Q4_K, rest IQ4_XS/Q4_K
    pairs = [(23, 23)] * 40
    pairs[0] = (10, 23)
    for l in (1, 2, 12):
        pairs[l] = (11, 23)
    pairs[13] = (11, 12)
    for l in (7, 9, 16, 22, 23, 25, 27, 29, 34, 37):
        pairs[l] = (23, 12)
    for l in (10, 20):
        pairs[l] = (12, 12)
    pairs[39] = (12, 23)
    return pairs


def _make_iq3s_pairs() -> list[tuple[int, int]]:
    # Matches actual Swift IQ3_S layer distribution with 6 IQ2/IQ1_M layers + 34 IQ3_S/IQ3_XXS layers
    pairs = [(21, 21)] * 40
    pairs[0] = (16, 21)   # IQ2_XXS / IQ3_S
    pairs[1] = (29, 21)   # IQ1_M / IQ3_S
    pairs[2] = (16, 22)   # IQ2_XXS / IQ2_S
    pairs[3] = (17, 21)   # IQ2_XS / IQ3_S
    pairs[4] = (22, 21)   # IQ2_S / IQ3_S
    pairs[22] = (22, 21)  # IQ2_S / IQ3_S
    for l in (8, 9, 11, 12, 13, 18, 37):
        pairs[l] = (18, 21)  # IQ3_XXS / IQ3_S
    for l in (15, 35):
        pairs[l] = (21, 18)  # IQ3_S / IQ3_XXS
    return pairs


# ----------------------------------------------------------------------------
# 1. Synthetic GGUF Header Parsing & Kernel Coverage Tests
# ----------------------------------------------------------------------------

def test_synthetic_gguf_q4ks_and_iq3s_header_and_kernel_coverage(tmp_path: Path):
    q4_path = _write_synthetic_qwen4_gguf(tmp_path / "q4ks.gguf", _make_q4ks_pairs(), dense_type_id=8)
    iq3_path = _write_synthetic_qwen4_gguf(tmp_path / "iq3s.gguf", _make_iq3s_pairs(), dense_type_id=13)

    a_q4 = qpm.audit_gguf_checkpoint(q4_path)
    a_iq3 = qpm.audit_gguf_checkpoint(iq3_path)

    assert a_q4["gguf_version"] == 3
    assert a_q4["trunk_layers_present"] == 40
    assert a_q4["has_mtp_blk40"] is True
    assert a_q4["output_head_type"] == "Q6_K"
    assert a_q4["dense_q8_native_pct"] == 100.0
    assert a_q4["trunk_moe_gib"] == pytest.approx(15.7812, abs=0.05)

    # Q4_K_S kernel coverage: 100% K-scalar prefill, 100% signed-IQ+KS prefill, 100% short-MMA, 35/40 Marlin v2
    cov_q4 = a_q4["kernel_coverage"]
    assert cov_q4["kscalar_2cta_prefill"]["pair_covered"] == 40
    assert cov_q4["signed_iq_2cta_prefill"]["pair_covered"] == 40
    assert cov_q4["short_batch_mma_decode"]["pair_covered"] == 40
    assert cov_q4["marlin_repack_v2"]["pair_covered"] == 35
    assert cov_q4["marlin_repack_v2"]["matrix_covered"] == 75
    assert len(cov_q4["marlin_repack_v2"]["uncovered_layers"]) == 5
    assert cov_q4["mtp_layer"]["gu_type"] == "Q4_K"
    assert cov_q4["mtp_layer"]["marlin_repack_v2"] is True

    # IQ3_S kernel coverage: 0/40 K-scalar, 40/40 signed-IQ 2-CTA prefill, 34/40 short-MMA (misses 6 IQ2/IQ1_M!), 25/40 Marlin v2
    assert a_iq3["trunk_moe_gib"] == pytest.approx(12.2188, abs=0.05)
    assert a_iq3["dense_q8_native_pct"] == 0.0  # synthetic dense used Q5_K
    cov_iq3 = a_iq3["kernel_coverage"]
    assert cov_iq3["kscalar_2cta_prefill"]["pair_covered"] == 0
    assert cov_iq3["signed_iq_2cta_prefill"]["pair_covered"] == 40
    assert cov_iq3["short_batch_mma_decode"]["pair_covered"] == 34
    assert cov_iq3["short_batch_mma_decode"]["matrix_covered"] == 73
    assert len(cov_iq3["short_batch_mma_decode"]["uncovered_layers"]) == 6
    assert cov_iq3["marlin_repack_v2"]["pair_covered"] == 25
    assert cov_iq3["marlin_repack_v2"]["marlin_repack_overhead_mib"] > 2000.0


def test_parse_gguf_rejects_invalid_magic_and_version(tmp_path: Path):
    bad_magic = tmp_path / "bad.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(ValueError, match="Invalid GGUF magic"):
        qpm.parse_gguf_header(bad_magic)

    bad_ver = tmp_path / "v99.gguf"
    bad_ver.write_bytes(b"GGUF" + struct.pack("<IQQ", 99, 0, 0))
    with pytest.raises(ValueError, match="Unsupported GGUF version"):
        qpm.parse_gguf_header(bad_ver)


# ----------------------------------------------------------------------------
# 2. PEFT Safetensors LoRA Header Audit Tests
# ----------------------------------------------------------------------------

def test_lora_audit_310_full_surface_vs_250_omitting_gdn_ab(tmp_path: Path):
    d310 = _write_synthetic_lora_dir(tmp_path / "adapter_r8", rank=8, alpha=16, include_gdn_ab=True)
    d250 = _write_synthetic_lora_dir(
        tmp_path / "adapter_r32", rank=32, alpha=64, include_gdn_ab=False, add_visual_tensor=True
    )
    dbad = _write_synthetic_lora_dir(tmp_path / "adapter_bad", rank=16, alpha=32, corrupt_dim_layer0=True)
    ddora = _write_synthetic_lora_dir(tmp_path / "adapter_dora", rank=8, alpha=16, use_dora=True)

    r310 = qpm.audit_lora_adapter(d310)
    assert r310["complete_hooks"] == 310
    assert r310["exact_310_full_surface"] is True
    assert r310["coverage_vs_310_pct"] == 100.0
    assert r310["base_alpha_scale"] == 2.0
    assert r310["missing_from_310_modules"] == []
    assert r310["strata_loader_compatible"] is True
    assert r310["runtime_delta_fp32_mib"] == pytest.approx(40.371, abs=0.05)

    r250 = qpm.audit_lora_adapter(d250)
    assert r250["complete_hooks"] == 250
    assert r250["exact_310_full_surface"] is False
    assert r250["coverage_vs_310_pct"] == pytest.approx(80.65, abs=0.02)
    assert r250["missing_from_310_modules"] == ["linear_attn.in_proj_a", "linear_attn.in_proj_b"]
    assert r250["skipped_count"] == 2  # visual.* and mtp.* cleanly rejected
    assert r250["strata_loader_compatible"] is True
    assert r250["runtime_delta_fp32_mib"] == pytest.approx(146.25, abs=0.05)

    rbad = qpm.audit_lora_adapter(dbad)
    assert len(rbad["dim_mismatches"]) == 1
    assert rbad["strata_loader_compatible"] is False

    rdora = qpm.audit_lora_adapter(ddora)
    assert rdora["use_dora"] is True
    assert rdora["strata_loader_compatible"] is False

    drslora = _write_synthetic_lora_dir(tmp_path / "adapter_rslora", rank=16, alpha=32, use_rslora=True)
    rrs = qpm.audit_lora_adapter(drslora)
    assert rrs["use_rslora"] is True
    assert rrs["base_alpha_scale"] == pytest.approx(32.0 / 4.0, abs=1e-4)
    assert rrs["strata_loader_compatible"] is True

    dover = _write_synthetic_lora_dir(tmp_path / "adapter_r512", rank=512, alpha=512)
    rover = qpm.audit_lora_adapter(dover)
    assert rover["rank_limit_exceeded"] is True
    assert rover["strata_loader_compatible"] is False


# ----------------------------------------------------------------------------
# 3. Calibrated Multi-GPU VRAM Feasibility & Roofline Tests
# ----------------------------------------------------------------------------

def test_vram_budget_feasibility_4x4090_and_2x3090_with_600mib_floor(tmp_path: Path):
    assert qpm.kv_bytes_per_cell_per_layer("q4_0") == 576
    assert qpm.kv_bytes_per_cell_per_layer("k8v4") == 816
    assert qpm.kv_bytes_per_cell_per_layer("int8") == 1056
    assert qpm.kv_bytes_per_cell_per_layer("fp16") == 2048

    a_q4 = qpm.audit_gguf_checkpoint(_write_synthetic_qwen4_gguf(tmp_path / "q4.gguf", _make_q4ks_pairs()))
    a_iq3 = qpm.audit_gguf_checkpoint(_write_synthetic_qwen4_gguf(tmp_path / "iq3.gguf", _make_iq3s_pairs()))

    p_ada = qpm.HARDWARE_PROFILES["ada_4x4090_24x262k"]
    p_amp_full = qpm.HARDWARE_PROFILES["ampere_2x3090_12x262k_fullkv"]
    p_amp_131 = qpm.HARDWARE_PROFILES["ampere_2x3090_12x262k_kv131k"]

    # 4x4090 24x262K: Q4_K_S + q4_0 MUST pass >= 600 MiB floor (calibrated near ~1,024-1,250 MiB on GPU2)
    v_ada_q4_q40 = qpm.check_vram_feasibility(a_q4, p_ada, "q4_0", lora_rank=8)
    assert v_ada_q4_q40["feasible"] is True
    assert v_ada_q4_q40["min_free_vram_mib"] >= 600.0
    assert v_ada_q4_q40["bottleneck_gpu"] == 2

    # 4x4090 24x262K: Q4_K_S + k8v4 MUST FAIL (OOM on 3-QSA bottleneck GPU)
    v_ada_q4_k8v4 = qpm.check_vram_feasibility(a_q4, p_ada, "k8v4", lora_rank=8)
    assert v_ada_q4_k8v4["feasible"] is False
    assert v_ada_q4_k8v4["min_free_vram_mib"] < 600.0
    assert len(v_ada_q4_k8v4["failure_reasons"]) >= 1

    # 4x4090 24x262K: IQ3_S + q4_0 has substantially higher pre-W8A8 and post-W8A8 headroom than Q4_K_S + q4_0
    v_ada_iq3_q40 = qpm.check_vram_feasibility(a_iq3, p_ada, "q4_0", lora_rank=8)
    assert v_ada_iq3_q40["feasible"] is True
    assert v_ada_iq3_q40["min_free_vram_mib"] > v_ada_q4_q40["min_free_vram_mib"] + 500.0
    assert v_ada_iq3_q40["per_gpu"][2]["free_before_w8a8_mib"] > v_ada_q4_q40["per_gpu"][2]["free_before_w8a8_mib"] + 900.0

    # 2x3090 12x262K full-KV fails for Q4_K_S, while kv_resident=131072 passes with >= 600 MiB & host UVA KV > 0
    v_amp_full_q4 = qpm.check_vram_feasibility(a_q4, p_amp_full, "q4_0", lora_rank=8)
    assert v_amp_full_q4["feasible"] is False

    v_amp_131_q4 = qpm.check_vram_feasibility(a_q4, p_amp_131, "q4_0", lora_rank=8)
    assert v_amp_131_q4["feasible"] is True
    assert v_amp_131_q4["min_free_vram_mib"] >= 600.0
    assert v_amp_131_q4["host_uva_kv_gib"] > 20.0

    v_amp_131_iq3_k8v4 = qpm.check_vram_feasibility(a_iq3, p_amp_131, "k8v4", lora_rank=8)
    assert v_amp_131_iq3_k8v4["feasible"] is True

    # Marlin repack overhead increases IQ3_S VRAM usage meaningfully more than Q4_K_S
    v_marlin_iq3 = qpm.check_vram_feasibility(a_iq3, p_ada, "q4_0", marlin_repack=True)
    v_marlin_q4 = qpm.check_vram_feasibility(a_q4, p_ada, "q4_0", marlin_repack=True)
    iq3_extra = sum(g["marlin_extra_mib"] for g in v_marlin_iq3["per_gpu"])
    q4_extra = sum(g["marlin_extra_mib"] for g in v_marlin_q4["per_gpu"])
    assert iq3_extra > q4_extra * 4.0

    # Theoretical roofline ordering
    rf_ada_iq3 = qpm.compute_theoretical_roofline(a_iq3, p_ada, "q4_0")
    rf_ada_q4 = qpm.compute_theoretical_roofline(a_q4, p_ada, "q4_0")
    rf_amp_q4 = qpm.compute_theoretical_roofline(a_q4, p_amp_131, "q4_0")
    assert rf_ada_iq3["c1_bw_ceiling_tok_s"] > rf_ada_q4["c1_bw_ceiling_tok_s"]
    assert rf_ada_q4["batched_agg_ceiling_tok_s"] > rf_amp_q4["batched_agg_ceiling_tok_s"]


# ----------------------------------------------------------------------------
# 4. Pareto-Frontier Dominance Ranking Tests
# ----------------------------------------------------------------------------

def test_pareto_dominance_ranking_and_hard_safety_gate_filtering():
    candidates = [
        # F1 frontier #1: highest quality / lowest KL, solid throughput
        {
            "candidate_id": "swift_q4ks_q4_loraA",
            "kv_mode": "q4_0",
            "lora_name": "adapter_a",
            "lora_scale": 0.5,
            "suite_a_max_kl": 0.0004,
            "behavioral_composite": 0.98,
            "vision_ocr_accuracy": 1.0,
            "fleet_agg_tok_s": 2350.0,
            "itl_p95_ms": 18.5,
            "min_free_vram_mib": 1200.0,
            "vram_feasible": True,
            "repeat_penalty_enforced_1_0": True,
            "kl_gate_pass": True,
            "behavioral_safety_pass": True,
            "vision_ocr_pass": True,
        },
        # F1 frontier #2: higher throughput & huge VRAM headroom, slightly higher KL
        {
            "candidate_id": "swift_iq3s_q4_loraA",
            "kv_mode": "q4_0",
            "lora_name": "adapter_a",
            "lora_scale": 0.5,
            "suite_a_max_kl": 0.0012,
            "behavioral_composite": 0.96,
            "vision_ocr_accuracy": 1.0,
            "fleet_agg_tok_s": 2680.0,
            "itl_p95_ms": 15.2,
            "min_free_vram_mib": 3900.0,
            "vram_feasible": True,
            "repeat_penalty_enforced_1_0": True,
            "kl_gate_pass": True,
            "behavioral_safety_pass": True,
            "vision_ocr_pass": True,
        },
        # F2 dominated: strictly worse than swift_q4ks_q4_loraA on EVERY objective!
        {
            "candidate_id": "dominated_cand",
            "kv_mode": "q4_0",
            "lora_name": "adapter_b",
            "lora_scale": 0.5,
            "suite_a_max_kl": 0.0030,
            "behavioral_composite": 0.90,
            "vision_ocr_accuracy": 1.0,
            "fleet_agg_tok_s": 2100.0,
            "itl_p95_ms": 24.0,
            "min_free_vram_mib": 900.0,
            "vram_feasible": True,
            "repeat_penalty_enforced_1_0": True,
            "kl_gate_pass": True,
            "behavioral_safety_pass": True,
            "vision_ocr_pass": True,
        },
        # Infeasible: VRAM headroom < 600 MiB/GPU (must be rejected even with strong metrics!)
        {
            "candidate_id": "vram_floor_breach",
            "kv_mode": "k8v4",
            "lora_name": "adapter_a",
            "lora_scale": 0.5,
            "suite_a_max_kl": 0.0001,
            "behavioral_composite": 1.0,
            "vision_ocr_accuracy": 1.0,
            "fleet_agg_tok_s": 2900.0,
            "itl_p95_ms": 12.0,
            "min_free_vram_mib": 76.0,
            "vram_feasible": False,
            "repeat_penalty_enforced_1_0": True,
            "kl_gate_pass": True,
            "behavioral_safety_pass": True,
            "vision_ocr_pass": True,
        },
        # Infeasible: repeat_penalty != 1.0 violation
        {
            "candidate_id": "repeat_penalty_violation",
            "kv_mode": "q4_0",
            "lora_name": "adapter_c",
            "lora_scale": 0.75,
            "suite_a_max_kl": 0.0005,
            "behavioral_composite": 0.99,
            "vision_ocr_accuracy": 1.0,
            "fleet_agg_tok_s": 2400.0,
            "itl_p95_ms": 17.0,
            "min_free_vram_mib": 1500.0,
            "vram_feasible": True,
            "repeat_penalty_enforced_1_0": False,
            "kl_gate_pass": True,
            "behavioral_safety_pass": True,
            "vision_ocr_pass": True,
        },
    ]

    res = qpm.rank_pareto_frontier(candidates)
    assert res["feasible_count"] == 3
    assert res["infeasible_count"] == 2
    assert set(res["pareto_frontier_ids"]) == {"swift_q4ks_q4_loraA", "swift_iq3s_q4_loraA"}
    assert res["recommended_winner"] in {"swift_q4ks_q4_loraA", "swift_iq3s_q4_loraA"}

    by_id = {r["candidate_id"]: r for r in res["ranked"]}
    assert by_id["dominated_cand"]["pareto_rank"] == 2
    assert "swift_q4ks_q4_loraA" in by_id["dominated_cand"]["dominated_by"]
    assert by_id["vram_floor_breach"]["pareto_rank"] is None
    assert by_id["vram_floor_breach"]["hard_gates_pass"] is False
    assert by_id["repeat_penalty_violation"]["pareto_rank"] is None
    assert "repeat_penalty!=1.0" in by_id["repeat_penalty_violation"]["hard_gate_failures"]

    # All-infeasible set returns no winner
    all_bad = qpm.rank_pareto_frontier([candidates[3], candidates[4]])
    assert all_bad["feasible_count"] == 0
    assert all_bad["recommended_winner"] is None
    assert all_bad["pareto_frontier_ids"] == []


# ----------------------------------------------------------------------------
# 5. Mock End-to-End 4-Pillar Evaluation & CLI Receipt Generation Tests
# ----------------------------------------------------------------------------

def _mock_chat_resp(
    content: str,
    *,
    reasoning: str = "",
    tool_calls: list | None = None,
    finish: str = "stop",
    top_lp: dict[str, float] | None = None,
    prompt_tokens: int = 128,
) -> dict:
    msg: dict = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    choice: dict = {"index": 0, "message": msg, "finish_reason": finish}
    if top_lp is not None:
        ordered = sorted(top_lp.items(), key=lambda kv: -kv[1])
        choice["logprobs"] = {
            "content": [
                {
                    "token": ordered[0][0],
                    "logprob": ordered[0][1],
                    "top_logprobs": [{"token": t, "logprob": lp} for t, lp in ordered],
                }
            ]
        }
    return {
        "choices": [choice],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 16,
            "completion_tokens_details": {"reasoning_tokens": 14},
        },
    }


def test_mock_end_to_end_evaluation_and_cli_receipts(tmp_path: Path):
    q4_path = _write_synthetic_qwen4_gguf(tmp_path / "model_q4ks.gguf", _make_q4ks_pairs())
    lora_dir = _write_synthetic_lora_dir(tmp_path / "lora_r8", rank=8, alpha=16, include_gdn_ab=True)

    base_lp = {"OK": math.log(0.85), "YES": math.log(0.10), "NO": math.log(0.04)}
    seen_rp: list[tuple[float, float]] = []

    def kl_transport(payload: dict) -> dict:
        return _mock_chat_resp("OK", top_lp=base_lp, prompt_tokens=64)

    def lora_transport(payload: dict) -> dict:
        seen_rp.append((float(payload["repetition_penalty"]), float(payload["repeat_penalty"])))
        prompt = payload["messages"][0]["content"]
        if "Search directory" in prompt:
            args = {"directory": "engine/src/agx", "pattern": "kgrp32", "max_results": 10}
            return _mock_chat_resp("", reasoning="Searching.", tool_calls=[{"id": "1", "type": "function", "function": {"name": "search_files", "arguments": json.dumps(args)}}], finish="tool_calls")
        if "apply_patch" in prompt:
            args = {"path": "app/config.py", "edits": [{"old_text": "TIMEOUT = 5", "new_text": "TIMEOUT = 30"}]}
            return _mock_chat_resp("", reasoning="Patching.", tool_calls=[{"id": "2", "type": "function", "function": {"name": "apply_patch", "arguments": json.dumps(args)}}], finish="tool_calls")
        if "censored_sym_kl" in prompt:
            args = {"directory": "tools/agx", "pattern": "censored_sym_kl"}
            return _mock_chat_resp("", reasoning="Locating.", tool_calls=[{"id": "3", "type": "function", "function": {"name": "search_files", "arguments": json.dumps(args)}}], finish="tool_calls")
        if "17 * 23" in prompt:
            return _mock_chat_resp("391", reasoning="17*23=391.")
        if "merge_intervals" in prompt:
            return _mock_chat_resp(
                "```python\ndef merge_intervals(intervals):\n    if not intervals:\n        return []\n    intervals = sorted(intervals)\n    out = [list(intervals[0])]\n    for s, e in intervals[1:]:\n        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n        else:\n            out.append([s, e])\n    return out\n```",
                reasoning="Sort and merge.",
            )
        if "is_balanced" in prompt:
            return _mock_chat_resp(
                "```python\ndef is_balanced(s: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    st = []\n    for ch in s:\n        if ch in '([{':\n            st.append(ch)\n        elif ch in pairs:\n            if not st or st.pop() != pairs[ch]:\n                return False\n    return not st\n```",
                reasoning="Stack check.",
            )
        if "vault passkey" in prompt:
            line = next(ln for ln in prompt.splitlines() if "The vault passkey is " in ln)
            key = line.split("The vault passkey is ", 1)[1].split(".")[0]
            return _mock_chat_resp(key, reasoning="Needle found.")
        raise AssertionError(f"Unexpected probe prompt: {prompt[:60]}")

    def vision_runner(url: str, model: str, scales: list[float]) -> dict:
        return {
            "scales": scales,
            "cases": {
                "ocr_1080p_microtext": {
                    "per_scale": {str(s): {"ocr_exact_hits": 2, "ocr_total_needles": 2} for s in scales},
                    "comparisons": {"0.0_vs_0.5": {"first_token_topk_kl": 0.0002}},
                },
                "ocr_1440p_microtext": {
                    "per_scale": {str(s): {"ocr_exact_hits": 2, "ocr_total_needles": 2} for s in scales},
                    "comparisons": {"0.0_vs_0.5": {"first_token_topk_kl": 0.0003}},
                },
            },
        }

    def stream_transport(payload: dict) -> dict:
        assert payload["repeat_penalty"] == 1.0
        assert payload["repetition_penalty"] == 1.0
        return {"ok": True, "ttft_ms": 140.0, "wall_ms": 1950.0, "tokens": 128, "itls_ms": [14.5, 15.0, 15.5]}

    cand = qpm.evaluate_candidate(
        {
            "candidate_id": "q4ks_q4_r8_0p5",
            "checkpoint": "model_q4ks",
            "gguf_path": str(q4_path),
            "kv_mode": "q4_0",
            "lora_name": "lora_r8",
            "lora_scale": 0.5,
            "lora_rank": 8,
            "lora_hooks": 310,
            "fleet_slots": 36,
            "needle_filler_lines": 10,
            "profile": "ada_4x4090_24x262k",
        },
        kl_transport=kl_transport,
        lora_transport=lora_transport,
        vision_runner=vision_runner,
        stream_transport=stream_transport,
        allow_unsafe_exec=True,
    )

    assert all(rp == (1.0, 1.0) for rp in seen_rp)
    assert cand["repeat_penalty_enforced_1_0"] is True
    assert cand["kl_gate_pass"] is True
    assert cand["behavioral_composite"] == 1.0
    assert cand["vision_ocr_accuracy"] == 1.0
    assert cand["vision_ocr_hits"] == "4/4"
    assert cand["fleet_ok_slots"] == 36
    assert cand["vram_feasible"] is True
    assert cand["min_free_vram_mib"] >= 600.0
    assert cand["roofline_eff_pct"] is not None

    # CLI audit-assets + rank + run --dry-run end-to-end receipt tests
    aud_json = tmp_path / "audit.json"
    aud_md = tmp_path / "audit.md"
    rc_aud = qpm.main(
        [
            "audit-assets",
            "--gguf",
            str(q4_path),
            "--lora",
            str(lora_dir),
            "--kv-modes",
            "q4_0,k8v4",
            "--profiles",
            "ada_4x4090_24x262k,ampere_2x3090_12x262k_kv131k",
            "--output-json",
            str(aud_json),
            "--output-md",
            str(aud_md),
        ]
    )
    assert rc_aud == 0
    aud_payload = json.loads(aud_json.read_text(encoding="utf-8"))
    assert len(aud_payload["checkpoints"]) == 1
    assert len(aud_payload["loras"]) == 1
    assert len(aud_payload["vram_matrix"]) == 4
    md_text = aud_md.read_text(encoding="utf-8")
    assert "## 1. Staged Checkpoint Header & Kernel Coverage Audit" in md_text
    assert "## 3. Multi-GPU VRAM Feasibility Matrix" in md_text

    cands_in = tmp_path / "cands.json"
    cands_in.write_text(json.dumps([cand]), encoding="utf-8")
    rank_json = tmp_path / "rank.json"
    rank_md = tmp_path / "rank.md"
    rc_rank = qpm.main(["rank", "--candidates-json", str(cands_in), "--output-json", str(rank_json), "--output-md", str(rank_md)])
    assert rc_rank == 0
    rank_payload = json.loads(rank_json.read_text(encoding="utf-8"))
    assert rank_payload["recommended_winner"] == "q4ks_q4_r8_0p5"
    assert "## 4. Multi-Objective Pareto-Frontier Dominance Ranking" in rank_md.read_text(encoding="utf-8")

    dry_cfg = tmp_path / "matrix.json"
    dry_cfg.write_text(json.dumps([{"candidate_id": "dry1", "gguf_path": str(q4_path), "kv_mode": "q4_0"}]), encoding="utf-8")
    dry_json = tmp_path / "dry.json"
    assert qpm.main(["run", "--matrix-config", str(dry_cfg), "--dry-run", "--output-json", str(dry_json)]) == 0
    assert json.loads(dry_json.read_text(encoding="utf-8"))["planned_candidates"] == 1


def test_public_boundary_hygiene_no_hardcoded_lan_ips():
    import re

    lan_ip_re = re.compile(r"\b(?:192\.168|10\.\d+|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b")
    for fname in ("quant_pareto_matrix.py", "test_quant_pareto_matrix.py"):
        text = (TOOLS_AGX_DIR / fname).read_text(encoding="utf-8")
        assert lan_ip_re.search(text) is None, f"Hardcoded private IP found in {fname}"

