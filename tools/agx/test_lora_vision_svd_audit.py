"""Comprehensive unit tests for `tools/agx/lora_vision_svd_audit.py`.

Verifies:
  1. Pure-NumPy GGUF v2/v3 parsing (F32, F16, BF16, alignment, reversed ne dims, errors).
  2. Pure-NumPy safetensors read/write round-trip (F32, F16, BF16, metadata, vision/MTP skip).
  3. Exact QR-factored Frobenius overlap, spectral norm perturbation, principal angles,
     and full projector enrichment vs explicit dense `B @ A` computation.
  4. Offline `--project-out` orthogonal projection (`A_l' = A_l (I - U_k U_k^T)`):
     exact orthogonality `||B_l A_l' U_vis,k||_F < 1e-6` after safetensors reload,
     exact Frobenius energy retention `1 - overlap^2`, layer/module filtering,
     bias-direction augmentation, and output-side left-projection.
  5. End-to-end CLI execution and clean exit codes (`0` success, `2` user/input error).
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Mapping

import pytest

np = pytest.importorskip("numpy")

TOOLS_AGX_DIR = Path(__file__).resolve().parent
if str(TOOLS_AGX_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_AGX_DIR))

import lora_vision_svd_audit as mod  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal Synthetic GGUF v3 & PEFT Adapter Builders (Zero External Files)
# ---------------------------------------------------------------------------

def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_synthetic_gguf(
    path: Path,
    tensors: Mapping[str, tuple[np.ndarray, int]],
    *,
    metadata: Mapping[str, tuple[int, Any]] | None = None,
    alignment: int = 32,
) -> Path:
    """Write a valid GGUF v3 file with F32/F16/BF16 tensors (C-shape reversed to GGUF ne)."""
    kvs = dict(metadata or {})
    kvs.setdefault("general.architecture", (8, "clip"))
    kvs.setdefault("general.alignment", (4, alignment))

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))

    for k, (vt, val) in kvs.items():
        buf += _pack_gguf_str(k)
        buf += struct.pack("<I", vt)
        if vt == 4:
            buf += struct.pack("<I", int(val))
        elif vt == 6:
            buf += struct.pack("<f", float(val))
        elif vt == 7:
            buf += struct.pack("<?", bool(val))
        elif vt == 8:
            buf += _pack_gguf_str(str(val))
        elif vt == 9:
            elem_type, items = val
            buf += struct.pack("<IQ", elem_type, len(items))
            for item in items:
                if elem_type == 7:
                    buf += struct.pack("<?", bool(item))
                elif elem_type == 6:
                    buf += struct.pack("<f", float(item))
                elif elem_type == 8:
                    buf += _pack_gguf_str(str(item))
                else:
                    raise ValueError(f"Unsupported array elem_type {elem_type}")
        else:
            raise ValueError(f"Unsupported synthetic KV type {vt}")

    payloads: list[tuple[int, bytes]] = []
    rel_offset = 0
    for name, (arr, gtype) in tensors.items():
        if gtype == mod.GGML_TYPE_F32:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif gtype == mod.GGML_TYPE_F16:
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif gtype == mod.GGML_TYPE_BF16:
            raw = mod.f32_to_bf16_bytes(arr)
        else:
            raise ValueError(f"Unsupported gtype {gtype}")
        # Align each tensor relative to data_start
        pad_rel = ((rel_offset + alignment - 1) // alignment) * alignment - rel_offset
        rel_offset += pad_rel
        buf += _pack_gguf_str(name)
        gguf_dims = tuple(reversed(arr.shape))
        buf += struct.pack("<I", len(gguf_dims))
        for d in gguf_dims:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", gtype, rel_offset)
        payloads.append((pad_rel, raw))
        rel_offset += len(raw)

    hdr_pad = ((len(buf) + alignment - 1) // alignment) * alignment - len(buf)
    buf += b"\x00" * hdr_pad
    for pad_rel, raw in payloads:
        buf += b"\x00" * pad_rel
        buf += raw

    path.write_bytes(bytes(buf))
    return path


def make_synthetic_fixture(
    tmp_path: Path,
    *,
    d_vis: int = 64,
    d_in_proj: int = 96,
    rank: int = 4,
    k_planted: int = 8,
    dtype: str = "F32",
    seed: int = 1234,
) -> tuple[Path, Path, np.ndarray, np.ndarray]:
    """Create a synthetic mmproj GGUF + multi-layer PEFT LoRA directory with known geometry."""
    rng = np.random.default_rng(seed)

    # Build orthonormal basis Q in R^{d_vis x d_vis} and sharply decaying visual spectrum
    Q, _ = np.linalg.qr(rng.standard_normal((d_vis, d_vis)))
    V_right, _ = np.linalg.qr(rng.standard_normal((d_in_proj, d_vis)))
    s_vals = np.concatenate(
        [
            np.linspace(5.0, 2.5, k_planted),
            np.linspace(0.6, 0.1, d_vis - k_planted),
        ]
    )
    W_mmproj = (Q * s_vals[None, :]) @ V_right.T  # (d_vis, d_in_proj)
    # Bias deliberately has a strong component outside U[:, :k_planted] to test --include-bias-dir
    b_mmproj = 0.6 * Q[:, 0] + 0.8 * Q[:, k_planted + 2]

    mmproj_path = write_synthetic_gguf(
        tmp_path / "mmproj-synth.gguf",
        {
            "mm.2.weight": (W_mmproj.astype(np.float32), mod.GGML_TYPE_BF16 if dtype == "BF16" else mod.GGML_TYPE_F32),
            "mm.2.bias": (b_mmproj.astype(np.float32), mod.GGML_TYPE_F32),
        },
        metadata={
            "clip.vision.projection_dim": (4, d_vis),
            "clip.vision.is_deepstack_layers": (9, (7, [False, False, False])),
        },
    )

    lora_dir = tmp_path / "lora-synth"
    lora_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": rank * 2,
        "use_rslora": False,
        "alpha_pattern": {},
    }
    (lora_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensors: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}

    def _add_pair(prefix: str, layer: int, module: str, A: np.ndarray, B: np.ndarray) -> None:
        ak = f"{prefix}.layers.{layer}.{module}.lora_A.weight"
        bk = f"{prefix}.layers.{layer}.{module}.lora_B.weight"
        tensors[ak] = A.astype(np.float64)
        tensors[bk] = B.astype(np.float64)
        dtypes[ak] = dtype
        dtypes[bk] = dtype

    pfx = "base_model.model.model.language_model"
    # L0: strongly aligned with U_vis[:, :k_planted] (overlap == 1.0)
    A_aligned = rng.standard_normal((rank, k_planted)) @ Q[:, :k_planted].T
    B_aligned = rng.standard_normal((32, rank))
    _add_pair(pfx, 0, "linear_attn.in_proj_z", A_aligned, B_aligned)

    # L0: strictly orthogonal to U_vis[:, :k_planted] (overlap == 0.0)
    A_ortho = rng.standard_normal((rank, d_vis - k_planted)) @ Q[:, k_planted:].T
    B_ortho = rng.standard_normal((32, rank))
    _add_pair(pfx, 0, "linear_attn.in_proj_qkv", A_ortho, B_ortho)

    # L1: exact known angle alpha = 30 deg between rank-1 row vector and u_0
    alpha_rad = math.radians(30.0)
    v_known = math.cos(alpha_rad) * Q[:, 0] + math.sin(alpha_rad) * Q[:, k_planted]
    A_angle = np.zeros((rank, d_vis), dtype=np.float64)
    A_angle[0, :] = v_known
    B_angle = np.zeros((24, rank), dtype=np.float64)
    B_angle[:, 0] = rng.standard_normal(24)
    _add_pair(pfx, 1, "mlp.shared_expert.gate_proj", A_angle, B_angle)

    # L1: output-side projection (out_dim == d_vis, in_dim == 32)
    A_out = rng.standard_normal((rank, 32))
    B_out = Q[:, :k_planted] @ rng.standard_normal((k_planted, rank)) + 0.5 * rng.standard_normal((d_vis, rank))
    _add_pair(pfx, 1, "linear_attn.out_proj", A_out, B_out)

    # L2: realistic random coding adapter (low natural overlap, high energy retention)
    _add_pair(pfx, 2, "linear_attn.in_proj_z", rng.standard_normal((rank, d_vis)) * 0.05, rng.standard_normal((40, rank)) * 0.05)
    # L3: full attention QSA layer (input + output)
    _add_pair(pfx, 3, "self_attn.q_proj", rng.standard_normal((rank, d_vis)) * 0.05, rng.standard_normal((48, rank)) * 0.05)
    _add_pair(pfx, 3, "self_attn.o_proj", rng.standard_normal((rank, 48)) * 0.05, rng.standard_normal((d_vis, rank)) * 0.05)

    # L10: deep layer (should remain untouched when --project-layers 0-7)
    _add_pair(pfx, 10, "linear_attn.in_proj_z", rng.standard_normal((rank, d_vis)) * 0.08, rng.standard_normal((40, rank)) * 0.08)

    # Non-language-model vision/MTP tensors that must be skipped by parser and preserved verbatim
    tensors["base_model.model.visual.blocks.0.attn.qkv.lora_A.weight"] = rng.standard_normal((rank, 16))
    dtypes["base_model.model.visual.blocks.0.attn.qkv.lora_A.weight"] = dtype
    tensors["base_model.model.mtp.layers.0.self_attn.q_proj.lora_A.weight"] = rng.standard_normal((rank, d_vis))
    dtypes["base_model.model.mtp.layers.0.self_attn.q_proj.lora_A.weight"] = dtype

    mod.write_safetensors(lora_dir / "adapter_model.safetensors", tensors, dtypes, metadata={"format": "pt"})
    return mmproj_path, lora_dir, Q, s_vals


# ---------------------------------------------------------------------------
# 1. GGUF & Safetensors Binary Round-Trip Tests
# ---------------------------------------------------------------------------

def test_gguf_parsing_f32_f16_bf16_and_errors(tmp_path: Path):
    rng = np.random.default_rng(7)
    w_f32 = rng.standard_normal((12, 20)).astype(np.float32)
    w_f16 = rng.standard_normal((8, 16)).astype(np.float16).astype(np.float32)
    w_bf16 = rng.standard_normal((10, 14)).astype(np.float32)
    b_f32 = rng.standard_normal((12,)).astype(np.float32)

    gg = write_synthetic_gguf(
        tmp_path / "test.gguf",
        {
            "mm.2.weight": (w_f32, mod.GGML_TYPE_F32),
            "mm.1.weight": (w_f16, mod.GGML_TYPE_F16),
            "mm.0.weight": (w_bf16, mod.GGML_TYPE_BF16),
            "mm.2.bias": (b_f32, mod.GGML_TYPE_F32),
        },
        alignment=64,
    )
    kvs, tensors, _ = mod.read_gguf_header(gg)
    assert kvs["general.alignment"] == 64
    assert tensors["mm.2.weight"].gguf_dims == (20, 12)
    assert tensors["mm.2.weight"].shape == (12, 20)

    loaded_f32 = mod.load_gguf_tensor_f64(gg, "mm.2.weight")
    loaded_f16 = mod.load_gguf_tensor_f64(gg, "mm.1.weight")
    loaded_bf16 = mod.load_gguf_tensor_f64(gg, "mm.0.weight")
    loaded_bias = mod.load_gguf_tensor_f64(gg, "mm.2.bias")

    np.testing.assert_allclose(loaded_f32, w_f32, rtol=0, atol=1e-7)
    np.testing.assert_allclose(loaded_f16, w_f16, rtol=0, atol=1e-5)
    np.testing.assert_allclose(loaded_bf16, w_bf16, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(loaded_bias, b_f32, rtol=0, atol=1e-7)

    with pytest.raises(KeyError, match="missing.weight"):
        mod.load_gguf_tensor_f64(gg, "missing.weight")

    bad_file = tmp_path / "bad.gguf"
    bad_file.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(ValueError, match="Not a GGUF"):
        mod.read_gguf_header(bad_file)


def test_safetensors_roundtrip_all_dtypes_and_metadata(tmp_path: Path):
    rng = np.random.default_rng(11)
    tensors = {
        "a_f32": rng.standard_normal((4, 16)),
        "b_bf16": rng.standard_normal((8, 4)),
        "c_f16": rng.standard_normal((4, 8)),
    }
    dtypes = {"a_f32": "F32", "b_bf16": "BF16", "c_f16": "F16"}
    out = mod.write_safetensors(
        tmp_path / "roundtrip.safetensors",
        tensors,
        dtypes,
        metadata={"format": "pt", "custom_tag": "unit-test"},
    )
    loaded = mod.load_safetensors(out)
    assert loaded.metadata == {"custom_tag": "unit-test", "format": "pt"}
    assert loaded.dtypes == dtypes
    np.testing.assert_allclose(loaded.tensors["a_f32"], tensors["a_f32"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(loaded.tensors["b_bf16"], tensors["b_bf16"], rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(loaded.tensors["c_f16"], tensors["c_f16"], rtol=2e-3, atol=2e-3)


def test_peft_key_parser_matches_language_model_and_rejects_vision_mtp():
    assert mod.parse_peft_lora_key(
        "base_model.model.model.language_model.layers.12.linear_attn.in_proj_z.lora_A.weight"
    ) == (12, "linear_attn.in_proj_z", True)
    assert mod.parse_peft_lora_key(
        "layers.3.self_attn.q_proj.lora_B.default.weight"
    ) == (3, "self_attn.q_proj", False)
    assert mod.parse_peft_lora_key("base_model.model.visual.blocks.0.attn.qkv.lora_A.weight") is None
    assert mod.parse_peft_lora_key("base_model.model.vision_tower.layers.0.self_attn.q_proj.lora_A.weight") is None
    assert mod.parse_peft_lora_key("base_model.model.mtp.layers.0.self_attn.q_proj.lora_A.weight") is None


# ---------------------------------------------------------------------------
# 2. Exact Subspace Overlap, Principal Angles & QR Equivalence Tests
# ---------------------------------------------------------------------------

def test_exact_math_against_explicit_dense_delta_w(tmp_path: Path):
    mmproj_path, lora_dir, Q, _ = make_synthetic_fixture(tmp_path, d_vis=64, d_in_proj=96, rank=4, k_planted=8)
    W_mmproj = mod.load_gguf_tensor_f64(mmproj_path, "mm.2.weight")
    b_mmproj = mod.load_gguf_tensor_f64(mmproj_path, "mm.2.bias")

    vis_svd = mod.extract_visual_subspace(W_mmproj, bias=b_mmproj, svd_method="svd")
    vis_eigh = mod.extract_visual_subspace(W_mmproj, bias=b_mmproj, svd_method="eigh")
    np.testing.assert_allclose(vis_svd.S, vis_eigh.S, rtol=1e-11, atol=1e-11)

    sf_path, cfg_path = mod.resolve_peft_paths(lora_dir)
    sf = mod.load_safetensors(sf_path)
    cfg = mod.load_peft_config(cfg_path)

    audit_svd = mod.audit_lora_vs_mmproj(vis_svd, sf, cfg, lora_scale=0.5, k=8, shallow_layers="0-7")
    audit_eigh = mod.audit_lora_vs_mmproj(vis_eigh, sf, cfg, lora_scale=0.5, k=8, shallow_layers="0-7")
    assert audit_svd["counts"]["total_pairs"] == 8
    assert audit_svd["counts"]["skipped_tensors"] == 2

    by_id = {(r["layer"], r["module"]): r for r in audit_svd["adapters"]}
    by_id_eigh = {(r["layer"], r["module"]): r for r in audit_eigh["adapters"]}

    # 1. Verify QR metrics match explicit materialized (B @ A) to 1e-12 across every input & output module
    Uk = vis_svd.U[:, :8]
    for r in audit_svd["adapters"]:
        A = sf.tensors[r["a_key"]]
        B = sf.tensors[r["b_key"]]
        dW = r["effective_scale"] * (B @ A)
        assert r["frob_scaled"] == pytest.approx(float(np.linalg.norm(dW, "fro")), rel=1e-11, abs=1e-12)
        assert r["spec_scaled"] == pytest.approx(float(np.linalg.svd(dW, compute_uv=False)[0]), rel=1e-11, abs=1e-12)
        if r["side"] == "input_residual":
            dW_U = dW @ Uk
            assert r["vis_frob_scaled"] == pytest.approx(float(np.linalg.norm(dW_U, "fro")), rel=1e-11, abs=1e-12)
            assert r["vis_spec_scaled"] == pytest.approx(float(np.linalg.svd(dW_U, compute_uv=False)[0]), rel=1e-11, abs=1e-12)
            assert r["w_mmproj_frob_scaled"] == pytest.approx(float(np.linalg.norm(dW @ W_mmproj, "fro")), rel=1e-11, abs=1e-12)
        elif r["side"] == "output_residual":
            U_dW = Uk.T @ dW
            assert r["vis_frob_scaled"] == pytest.approx(float(np.linalg.norm(U_dW, "fro")), rel=1e-11, abs=1e-12)
            assert r["vis_spec_scaled"] == pytest.approx(float(np.linalg.svd(U_dW, compute_uv=False)[0]), rel=1e-11, abs=1e-12)
        # eigh vs svd agreement
        r_e = by_id_eigh[(r["layer"], r["module"])]
        assert r["overlap_frob"] == pytest.approx(r_e["overlap_frob"], rel=1e-10, abs=1e-11)

    # 2. Planted fully aligned L0 in_proj_z
    r_al = by_id[(0, "linear_attn.in_proj_z")]
    assert r_al["overlap_frob"] == pytest.approx(1.0, abs=1e-6)
    assert r_al["principal_angles"]["theta_min_deg"] == pytest.approx(0.0, abs=1e-3)
    assert r_al["energy_retained_if_projected"] == pytest.approx(0.0, abs=1e-6)
    assert r_al["nearly_orthogonal"] is False

    # 3. Planted strictly orthogonal L0 in_proj_qkv
    r_or = by_id[(0, "linear_attn.in_proj_qkv")]
    assert r_or["overlap_frob"] < 1e-6
    assert r_or["principal_angles"]["theta_min_deg"] == pytest.approx(90.0, abs=1e-4)
    assert r_or["energy_retained_if_projected"] == pytest.approx(1.0, abs=1e-6)
    assert r_or["nearly_orthogonal"] is True

    # 4. Planted exact 30-degree angle on L1 gate_proj
    r_ang = by_id[(1, "mlp.shared_expert.gate_proj")]
    assert r_ang["overlap_frob"] == pytest.approx(math.cos(math.radians(30.0)), abs=1e-5)
    assert r_ang["principal_angles"]["theta_min_deg"] == pytest.approx(30.0, abs=1e-4)
    assert r_ang["energy_retained_if_projected"] == pytest.approx(math.sin(math.radians(30.0)) ** 2, abs=1e-5)


def test_zero_adapter_and_rank_deficient_b_are_safe():
    rng = np.random.default_rng(19)
    W = rng.standard_normal((32, 48))
    vis = mod.extract_visual_subspace(W, svd_method="svd")
    A_zero = np.zeros((4, 32), dtype=np.float64)
    B_zero = np.zeros((16, 4), dtype=np.float64)
    A_rd = rng.standard_normal((4, 32))
    B_rd = np.zeros((16, 4), dtype=np.float64)
    B_rd[:, 0] = rng.standard_normal(16)  # rank-1 B with nominal rank 4
    sf = mod.SafetensorsData(
        tensors={
            "layers.0.linear_attn.in_proj_z.lora_A.weight": A_zero,
            "layers.0.linear_attn.in_proj_z.lora_B.weight": B_zero,
            "layers.0.linear_attn.in_proj_qkv.lora_A.weight": A_rd,
            "layers.0.linear_attn.in_proj_qkv.lora_B.weight": B_rd,
        },
        dtypes={
            "layers.0.linear_attn.in_proj_z.lora_A.weight": "F32",
            "layers.0.linear_attn.in_proj_z.lora_B.weight": "F32",
            "layers.0.linear_attn.in_proj_qkv.lora_A.weight": "F32",
            "layers.0.linear_attn.in_proj_qkv.lora_B.weight": "F32",
        },
        metadata={},
    )
    cfg = mod.PeftAdapterConfig(found=True, r=4, lora_alpha=8.0, use_rslora=False, alpha_pattern={}, raw={})
    res = mod.audit_lora_vs_mmproj(vis, sf, cfg, k=4)
    by_mod = {r["module"]: r for r in res["adapters"]}
    assert by_mod["linear_attn.in_proj_z"]["overlap_frob"] == 0.0
    assert by_mod["linear_attn.in_proj_z"]["energy_retained_if_projected"] == 1.0
    assert by_mod["linear_attn.in_proj_qkv"]["principal_angles"]["effective_rank"] == 1


# ---------------------------------------------------------------------------
# 3. Offline Orthogonal-Projection Adapter Builder (`--project-out`) Tests
# ---------------------------------------------------------------------------

def test_project_out_exact_orthogonality_energy_retention_and_layer_scope(tmp_path: Path):
    mmproj_path, lora_dir, _, _ = make_synthetic_fixture(tmp_path, d_vis=64, d_in_proj=96, rank=4, k_planted=8)
    W_mmproj = mod.load_gguf_tensor_f64(mmproj_path, "mm.2.weight")
    b_mmproj = mod.load_gguf_tensor_f64(mmproj_path, "mm.2.bias")
    vis = mod.extract_visual_subspace(W_mmproj, bias=b_mmproj, svd_method="svd")

    sf_path, cfg_path = mod.resolve_peft_paths(lora_dir)
    sf_orig = mod.load_safetensors(sf_path)
    cfg = mod.load_peft_config(cfg_path)

    projected, report = mod.project_out_visual_subspace(
        vis,
        sf_orig,
        cfg,
        lora_scale=0.5,
        project_k=8,
        project_layers="0-3",
        include_bias_dir=True,
    )
    out_dir = tmp_path / "lora-projected"
    sf_out, cfg_out = mod.save_projected_peft_adapter(out_dir, projected, cfg_path, report)
    assert sf_out.is_file()
    assert cfg_out is not None and cfg_out.is_file()
    assert (out_dir / "svd_projection_report.json").is_file()

    # Reload from disk and explicitly verify dense orthogonality & bit-identical deep layers
    sf_reloaded = mod.load_safetensors(sf_out)
    assert sf_reloaded.metadata["strata_svd_projected"] == "true"
    assert sf_reloaded.metadata["strata_svd_project_k"] == "8"
    assert sf_reloaded.metadata["strata_svd_project_k_eff"] == "9"  # 8 + residual bias direction

    Uk_bias = mod.build_projection_basis(vis, 8, include_bias_dir=True)
    # Every projected shallow input module satisfies ||B A' U_vis||_F < 1e-6 AND ||B A' b2||_2 < 1e-6
    assert report["projected_pairs"] == 5
    assert report["max_post_vis_frob_raw"] < 1e-6
    for rec in report["projected_modules"]:
        pfx = "base_model.model.model.language_model"
        ak = f"{pfx}.layers.{rec['layer']}.{rec['module']}.lora_A.weight"
        bk = f"{pfx}.layers.{rec['layer']}.{rec['module']}.lora_B.weight"
        A_p = sf_reloaded.tensors[ak]
        B_p = sf_reloaded.tensors[bk]
        A_0 = sf_orig.tensors[ak]
        B_0 = sf_orig.tensors[bk]
        dW_p = B_p @ A_p
        dW_0 = B_0 @ A_0
        assert float(np.linalg.norm(dW_p @ Uk_bias, "fro")) < 1e-6
        assert float(np.linalg.norm(dW_p @ b_mmproj)) < 1e-6
        # Verify exact Frobenius energy retention identity
        f2_0 = float(np.linalg.norm(dW_0, "fro") ** 2)
        f2_p = float(np.linalg.norm(dW_p, "fro") ** 2)
        expected_ret = f2_p / f2_0 if f2_0 > 0 else 1.0
        assert rec["energy_retained"] == pytest.approx(expected_ret, abs=1e-6)
        assert rec["energy_retained"] == pytest.approx(1.0 - rec["pre_overlap"] ** 2, abs=1e-5)

    # Layer 10 (outside 0-3) and skipped vision/MTP tensors must be bit-identical
    deep_a = "base_model.model.model.language_model.layers.10.linear_attn.in_proj_z.lora_A.weight"
    vis_a = "base_model.model.visual.blocks.0.attn.qkv.lora_A.weight"
    np.testing.assert_array_equal(sf_reloaded.tensors[deep_a], sf_orig.tensors[deep_a])
    np.testing.assert_array_equal(sf_reloaded.tensors[vis_a], sf_orig.tensors[vis_a])


def test_project_out_preserves_gt97_percent_energy_on_realistic_coding_adapters(tmp_path: Path):
    """Realistic random-subspace coding adapters in d=256 with k=4 preserve >97% Frobenius energy."""
    rng = np.random.default_rng(2026)
    d_vis = 256
    W_mm = rng.standard_normal((d_vis, 384))
    vis = mod.extract_visual_subspace(W_mm, svd_method="svd")

    tensors: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    for layer in range(8):
        for name in ("linear_attn.in_proj_z", "linear_attn.in_proj_qkv", "mlp.shared_expert.gate_proj"):
            ak = f"layers.{layer}.{name}.lora_A.weight"
            bk = f"layers.{layer}.{name}.lora_B.weight"
            tensors[ak] = rng.standard_normal((8, d_vis)) * 0.02
            tensors[bk] = rng.standard_normal((64, 8)) * 0.02
            dtypes[ak] = "F32"
            dtypes[bk] = "F32"

    sf = mod.SafetensorsData(tensors=tensors, dtypes=dtypes, metadata={"format": "pt"})
    cfg = mod.PeftAdapterConfig(found=True, r=8, lora_alpha=16.0, use_rslora=False, alpha_pattern={}, raw={})
    _, report = mod.project_out_visual_subspace(vis, sf, cfg, project_k=4, project_layers="0-7")

    assert report["projected_pairs"] == 24
    assert report["max_post_vis_frob_raw"] < 1e-6
    assert report["global_energy_retained"] > 0.97
    assert report["projected_subset_energy_retained"] > 0.97


def test_project_output_side_and_min_overlap_filter(tmp_path: Path):
    mmproj_path, lora_dir, _, _ = make_synthetic_fixture(tmp_path, d_vis=64, d_in_proj=96, rank=4, k_planted=8)
    vis = mod.extract_visual_subspace(mod.load_gguf_tensor_f64(mmproj_path, "mm.2.weight"), svd_method="svd")
    sf_path, cfg_path = mod.resolve_peft_paths(lora_dir)
    sf_orig = mod.load_safetensors(sf_path)
    cfg = mod.load_peft_config(cfg_path)

    # Filter out L0 in_proj_qkv (overlap=0.0) using min_overlap_to_project=0.1 and include output side
    projected, report = mod.project_out_visual_subspace(
        vis,
        sf_orig,
        cfg,
        project_k=8,
        project_layers="0-1",
        project_output_side=True,
        min_overlap_to_project=0.1,
    )
    proj_mods = {(r["layer"], r["module"]): r for r in report["projected_modules"]}
    assert (0, "linear_attn.in_proj_z") in proj_mods
    assert (0, "linear_attn.in_proj_qkv") not in proj_mods  # already orthogonal -> skipped
    assert (1, "linear_attn.out_proj") in proj_mods
    assert proj_mods[(1, "linear_attn.out_proj")]["side"] == "output_residual"

    # Verify left-orthogonality ||U_k^T (B' A)||_F < 1e-6 on L1 out_proj
    pfx = "base_model.model.model.language_model"
    A_out = projected.tensors[f"{pfx}.layers.1.linear_attn.out_proj.lora_A.weight"]
    B_out = projected.tensors[f"{pfx}.layers.1.linear_attn.out_proj.lora_B.weight"]
    Uk = vis.U[:, :8]
    assert float(np.linalg.norm(Uk.T @ (B_out @ A_out), "fro")) < 1e-6


def test_bf16_projection_rslora_alpha_pattern_and_direct_safetensors_file(tmp_path: Path):
    mmproj_path, lora_dir, _, _ = make_synthetic_fixture(
        tmp_path, d_vis=48, d_in_proj=64, rank=4, k_planted=6, dtype="BF16", seed=99
    )
    # Override adapter_config.json with use_rslora=True + alpha_pattern
    cfg_path = lora_dir / "adapter_config.json"
    cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_obj["use_rslora"] = True
    cfg_obj["alpha_pattern"] = {"layers.0.linear_attn.in_proj_z": 12.0, "gate_proj": 6.0}
    cfg_path.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")

    W_mm = mod.load_gguf_tensor_f64(mmproj_path, "mm.2.weight")
    vis = mod.extract_visual_subspace(W_mm, svd_method="svd")
    sf_path, cfg_p = mod.resolve_peft_paths(lora_dir)
    sf = mod.load_safetensors(sf_path)
    cfg = mod.load_peft_config(cfg_p)

    audit = mod.audit_lora_vs_mmproj(vis, sf, cfg, lora_scale=0.5, k=6)
    by_id = {(r["layer"], r["module"]): r for r in audit["adapters"]}
    # use_rslora=True divides alpha by sqrt(rank)=2.0, then * lora_scale=0.5
    assert by_id[(0, "linear_attn.in_proj_z")]["effective_scale"] == pytest.approx((12.0 / 2.0) * 0.5)
    assert by_id[(1, "mlp.shared_expert.gate_proj")]["effective_scale"] == pytest.approx((6.0 / 2.0) * 0.5)
    assert by_id[(2, "linear_attn.in_proj_z")]["effective_scale"] == pytest.approx((8.0 / 2.0) * 0.5)

    # Emit directly to a .safetensors file path in F32 (--output-dtype F32 upgrades BF16 cleanly)
    out_sf = tmp_path / "projected_direct.safetensors"
    projected, report = mod.project_out_visual_subspace(
        vis, sf, cfg, project_k=6, project_layers="0-2", output_dtype="F32"
    )
    sf_written, cfg_written = mod.save_projected_peft_adapter(out_sf, projected, cfg_p, report)
    assert sf_written == out_sf and out_sf.is_file()
    assert cfg_written is None
    reloaded = mod.load_safetensors(out_sf)
    assert all(dt == "F32" for dt in reloaded.dtypes.values())
    assert report["max_post_vis_frob_raw"] < 1e-6


# ---------------------------------------------------------------------------
# 4. End-to-End CLI & Exit Code Tests
# ---------------------------------------------------------------------------

def test_cli_end_to_end_audit_project_reaudit_and_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    mmproj_path, lora_dir, _, _ = make_synthetic_fixture(tmp_path, d_vis=64, d_in_proj=96, rank=4, k_planted=8)
    json_audit = tmp_path / "audit.json"
    out_adapter_dir = tmp_path / "projected-adapter"

    rc = mod.main(
        [
            "--mmproj", str(mmproj_path),
            "--lora", str(lora_dir),
            "--k", "8",
            "--k-sweep", "1,4,8,16",
            "--project-out", str(out_adapter_dir),
            "--project-layers", "0-3",
            "--json-out", str(json_audit),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Strata-AGX Multimodal LoRA vs mmproj SVD Subspace Audit" in stdout
    assert "Offline Orthogonal Projection Builder Result" in stdout

    data = json.loads(json_audit.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert data["counts"]["total_pairs"] == 8
    assert data["projection"]["projected_pairs"] == 5
    assert data["projection"]["max_post_vis_frob_raw"] < 1e-6

    # Re-audit the newly emitted drop-in PEFT adapter directory -> shallow overlaps must be < 1e-6!
    json_reaudit = tmp_path / "reaudit.json"
    rc2 = mod.main(
        [
            "--mmproj", str(mmproj_path),
            "--lora", str(out_adapter_dir),
            "--k", "8",
            "--json-out", str(json_reaudit),
            "--quiet",
        ]
    )
    assert rc2 == 0
    re_data = json.loads(json_reaudit.read_text(encoding="utf-8"))
    for r in re_data["adapters"]:
        if r["layer"] <= 3 and r["side"] == "input_residual":
            assert r["vis_frob_raw"] < 1e-6

    # Error exit code 2 on missing mmproj / invalid scale / bad tensor
    rc_bad_file = mod.main(["--mmproj", str(tmp_path / "nope.gguf"), "--lora", str(lora_dir)])
    assert rc_bad_file == 2
    assert "ERROR:" in capsys.readouterr().err

    rc_bad_scale = mod.main(["--mmproj", str(mmproj_path), "--lora", str(lora_dir), "--lora-scale", "-1.0"])
    assert rc_bad_scale == 2
    assert "ERROR:" in capsys.readouterr().err

    rc_bad_tensor = mod.main(
        ["--mmproj", str(mmproj_path), "--lora", str(lora_dir), "--mmproj-tensor", "nonexistent.weight"]
    )
    assert rc_bad_tensor == 2
    assert "ERROR:" in capsys.readouterr().err
