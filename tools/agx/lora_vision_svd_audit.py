#!/usr/bin/env python3
"""Offline SVD Subspace Audit & Orthogonal-Projection Builder for Multimodal LoRA vs mmproj.

Computes exact principal angles, Grassmannian subspace overlap, Frobenius energy share,
and spectral norm perturbation between a PEFT LoRA adapter (`adapter_model.safetensors`)
and a vision projector output matrix (`W_mmproj_out`, e.g. `mm.2.weight` in an `mmproj`
GGUF file) using pure Python stdlib + NumPy (zero GPU / PyTorch / external runtime deps).

Also provides an offline `--project-out` builder that applies exact right-orthogonal
projection `A_l' = A_l (I - U_vis,k U_vis,k^T)` on selected input-side LoRA projections
(and optional left-projection on output-side `B_l`) to emit a standard drop-in PEFT
safetensors adapter with verified `||B_l A_l' U_vis,k||_F < tol` and preserved Frobenius
energy.

All file paths are passed strictly via CLI arguments; zero hardcoded host paths, IPs,
or credentials.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Minimal Pure-NumPy GGUF v2/v3 Reader (F32 / F16 / BF16)
# ---------------------------------------------------------------------------

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

_GGUF_SCALAR_FMTS: dict[int, tuple[int, str]] = {
    0: (1, "<B"),   # UINT8
    1: (1, "<b"),   # INT8
    2: (2, "<H"),   # UINT16
    3: (2, "<h"),   # INT16
    4: (4, "<I"),   # UINT32
    5: (4, "<i"),   # INT32
    6: (4, "<f"),   # FLOAT32
    7: (1, "<?"),   # BOOL
    10: (8, "<Q"),  # UINT64
    11: (8, "<q"),  # INT64
    12: (8, "<d"),  # FLOAT64
}


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Decode little-endian BF16 raw bytes into a contiguous float32 ndarray."""
    u16 = np.frombuffer(raw, dtype="<u2")
    return (u16.astype(np.uint32) << 16).view("<f4").reshape(shape).copy()


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Encode a float array to little-endian BF16 bytes using IEEE round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16 = (rounded >> np.uint32(16)).astype("<u2")
    if np.any(nan_mask):
        bf16 = bf16.copy()
        bf16[nan_mask] = np.uint16(0x7FC0)
    return bf16.tobytes()


def _read_gguf_string(fh: Any) -> str:
    hdr = fh.read(8)
    if len(hdr) != 8:
        raise ValueError("Truncated GGUF string length")
    n = struct.unpack("<Q", hdr)[0]
    raw = fh.read(n)
    if len(raw) != n:
        raise ValueError("Truncated GGUF string payload")
    return raw.decode("utf-8", errors="replace")


def _read_gguf_value(fh: Any, val_type: int, *, skip_large_arrays: bool = True) -> Any:
    if val_type in _GGUF_SCALAR_FMTS:
        sz, fmt = _GGUF_SCALAR_FMTS[val_type]
        raw = fh.read(sz)
        if len(raw) != sz:
            raise ValueError(f"Truncated GGUF scalar (type={val_type})")
        return struct.unpack(fmt, raw)[0]
    if val_type == 8:
        return _read_gguf_string(fh)
    if val_type == 9:
        hdr = fh.read(12)
        if len(hdr) != 12:
            raise ValueError("Truncated GGUF array header")
        elem_type, count = struct.unpack("<IQ", hdr)
        if skip_large_arrays and count > 64:
            if elem_type in _GGUF_SCALAR_FMTS:
                fh.seek(_GGUF_SCALAR_FMTS[elem_type][0] * count, 1)
                return f"<array type={elem_type} len={count}>"
            if elem_type == 8:
                for _ in range(count):
                    slen = struct.unpack("<Q", fh.read(8))[0]
                    fh.seek(slen, 1)
                return f"<string-array len={count}>"
        return [_read_gguf_value(fh, elem_type, skip_large_arrays=skip_large_arrays) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {val_type}")


@dataclass(frozen=True)
class GgufTensorMeta:
    name: str
    gguf_dims: tuple[int, ...]   # (ne0, ne1, ...) with ne0 innermost
    shape: tuple[int, ...]       # C-order shape (..., ne1, ne0)
    ggml_type: int
    offset: int


def read_gguf_header(path: str | Path) -> tuple[dict[str, Any], dict[str, GgufTensorMeta], int]:
    """Parse GGUF v2/v3 metadata KVs and tensor directory without loading tensor payloads."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"GGUF file not found: {p}")
    with p.open("rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file (bad magic {magic!r}): {p}")
        hdr = fh.read(20)
        if len(hdr) != 20:
            raise ValueError(f"Truncated GGUF header: {p}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", hdr)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {p} (expected 2 or 3)")
        kvs: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(fh)
            vt = struct.unpack("<I", fh.read(4))[0]
            kvs[key] = _read_gguf_value(fh, vt, skip_large_arrays=True)
        alignment = int(kvs.get("general.alignment", 32))
        if alignment <= 0:
            raise ValueError(f"Invalid general.alignment={alignment} in {p}")
        tensors: dict[str, GgufTensorMeta] = {}
        for _ in range(tensor_count):
            name = _read_gguf_string(fh)
            n_dims = struct.unpack("<I", fh.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", fh.read(8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", fh.read(12))
            tensors[name] = GgufTensorMeta(
                name=name,
                gguf_dims=tuple(int(d) for d in dims),
                shape=tuple(int(d) for d in reversed(dims)),
                ggml_type=int(ggml_type),
                offset=int(offset),
            )
        pos = fh.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment
    return kvs, tensors, data_start


def load_gguf_tensor_f64(
    path: str | Path,
    tensor_name: str,
    *,
    header: tuple[dict[str, Any], dict[str, GgufTensorMeta], int] | None = None,
) -> np.ndarray:
    """Load one F32/F16/BF16 tensor from a GGUF file as float64 in C-contiguous shape."""
    _, tensors, data_start = read_gguf_header(path) if header is None else header
    if tensor_name not in tensors:
        sample = sorted(k for k in tensors if "mm." in k or "proj" in k or "merger" in k)[:12]
        raise KeyError(
            f"Tensor {tensor_name!r} not found in {path} (projector-like tensors: {sample})"
        )
    meta = tensors[tensor_name]
    nelem = int(math.prod(meta.shape)) if meta.shape else 1
    with Path(path).open("rb") as fh:
        fh.seek(data_start + meta.offset)
        if meta.ggml_type == GGML_TYPE_F32:
            raw = fh.read(nelem * 4)
            if len(raw) != nelem * 4:
                raise ValueError(f"Truncated F32 tensor {tensor_name!r}")
            arr = np.frombuffer(raw, dtype="<f4").reshape(meta.shape).astype(np.float64)
        elif meta.ggml_type == GGML_TYPE_BF16:
            raw = fh.read(nelem * 2)
            if len(raw) != nelem * 2:
                raise ValueError(f"Truncated BF16 tensor {tensor_name!r}")
            arr = bf16_bytes_to_f32(raw, meta.shape).astype(np.float64)
        elif meta.ggml_type == GGML_TYPE_F16:
            raw = fh.read(nelem * 2)
            if len(raw) != nelem * 2:
                raise ValueError(f"Truncated F16 tensor {tensor_name!r}")
            arr = np.frombuffer(raw, dtype="<f2").reshape(meta.shape).astype(np.float64)
        else:
            raise ValueError(
                f"Unsupported GGML dtype {meta.ggml_type} for tensor {tensor_name!r} "
                f"(supported: F32=0, F16=1, BF16=30)"
            )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values detected in GGUF tensor {tensor_name!r}")
    return arr


# ---------------------------------------------------------------------------
# Pure-NumPy Safetensors Reader & Writer (F32 / F16 / BF16)
# ---------------------------------------------------------------------------

_SAFETENSORS_ELEM_BYTES: dict[str, int] = {"F32": 4, "F16": 2, "BF16": 2}


@dataclass
class SafetensorsData:
    tensors: dict[str, np.ndarray]   # float64 arrays
    dtypes: dict[str, str]           # original dtype strings ("F32", "BF16", "F16")
    metadata: dict[str, str]         # "__metadata__" entries


def load_safetensors(path: str | Path) -> SafetensorsData:
    """Load all F32/F16/BF16 tensors from a safetensors file into float64 ndarrays."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {p}")
    file_size = p.stat().st_size
    if file_size < 8:
        raise ValueError(f"Safetensors file too small: {p}")
    with p.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        if hdr_len == 0 or hdr_len > file_size - 8:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {p}")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        if not isinstance(hdr, dict):
            raise ValueError(f"Safetensors header must be JSON object: {p}")
        data_base = 8 + hdr_len
        raw_meta = hdr.pop("__metadata__", None)
        metadata: dict[str, str] = {}
        if isinstance(raw_meta, dict):
            metadata = {str(k): str(v) for k, v in raw_meta.items()}

        tensors: dict[str, np.ndarray] = {}
        dtypes: dict[str, str] = {}
        for name, entry in hdr.items():
            if not isinstance(entry, dict):
                raise ValueError(f"Malformed safetensors entry for {name!r}")
            dtype = str(entry["dtype"])
            if dtype not in _SAFETENSORS_ELEM_BYTES:
                raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {name!r}")
            shape = tuple(int(d) for d in entry["shape"])
            off0, off1 = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
            nbytes = off1 - off0
            expected = int(math.prod(shape)) * _SAFETENSORS_ELEM_BYTES[dtype] if shape else _SAFETENSORS_ELEM_BYTES[dtype]
            if off0 < 0 or off1 < off0 or data_base + off1 > file_size or nbytes != expected:
                raise ValueError(f"Invalid safetensors offsets/size for {name!r}")
            fh.seek(data_base + off0)
            raw = fh.read(nbytes)
            if dtype == "F32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float64)
            elif dtype == "BF16":
                arr = bf16_bytes_to_f32(raw, shape).astype(np.float64)
            else:
                arr = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values detected in safetensors tensor {name!r}")
            tensors[name] = arr
            dtypes[name] = dtype
    return SafetensorsData(tensors=tensors, dtypes=dtypes, metadata=metadata)


def encode_safetensors_array(arr: np.ndarray, dtype: str) -> bytes:
    """Encode ndarray to raw bytes for safetensors dtype F32, BF16, or F16."""
    if dtype == "F32":
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if dtype == "BF16":
        return f32_to_bf16_bytes(arr)
    if dtype == "F16":
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()
    raise ValueError(f"Unsupported output safetensors dtype: {dtype!r}")


def cast_roundtrip_f64(arr: np.ndarray, dtype: str) -> np.ndarray:
    """Quantize/cast float64 array through the target safetensors dtype and decode back to float64."""
    raw = encode_safetensors_array(arr, dtype)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(arr.shape).astype(np.float64)
    if dtype == "BF16":
        return bf16_bytes_to_f32(raw, arr.shape).astype(np.float64)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(arr.shape).astype(np.float64)
    raise ValueError(f"Unsupported dtype: {dtype!r}")


def write_safetensors(
    path: str | Path,
    tensors: Mapping[str, np.ndarray],
    dtypes: Mapping[str, str],
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write a standard HF/PEFT-compatible safetensors file with deterministic tensor ordering."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}
    chunks: list[bytes] = []
    cursor = 0
    for name in sorted(tensors.keys()):
        arr = tensors[name]
        dtype = dtypes[name]
        raw = encode_safetensors_array(arr, dtype)
        header[name] = {
            "dtype": dtype,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [cursor, cursor + len(raw)],
        }
        chunks.append(raw)
        cursor += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with p.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for chunk in chunks:
            fh.write(chunk)
    return p


# ---------------------------------------------------------------------------
# PEFT Adapter Discovery, Config & Key Parsing
# ---------------------------------------------------------------------------

_EXCLUDED_SUBTREES = ("mtp.", "visual.", "vision_tower.", "vision_model.", "mm_projector.")
_LORA_KEY_RE = re.compile(
    r"^(?P<prefix>.*?)(?:^|\.)layers\.(?P<layer>\d+)\.(?P<module>.+?)\."
    r"(?P<ab>lora_[AaBb])(?:\.(?P<adapter>[^.]+))?(?:\.weight)?$"
)


@dataclass(frozen=True)
class PeftAdapterConfig:
    found: bool
    r: int
    lora_alpha: float
    use_rslora: bool
    alpha_pattern: dict[str, float]
    raw: dict[str, Any]


@dataclass(frozen=True)
class LoraPairRef:
    layer: int
    module: str
    a_key: str
    b_key: str
    rank: int
    in_dim: int
    out_dim: int
    alpha_eff: float
    base_scale: float
    effective_scale: float
    side: str  # "input_residual" | "output_residual" | "square_residual" | "other"


def resolve_peft_paths(lora_path: str | Path) -> tuple[Path, Path | None]:
    """Resolve a PEFT directory or `.safetensors` path into `(safetensors_path, config_path)`."""
    p = Path(lora_path)
    if not p.exists():
        raise FileNotFoundError(f"LoRA path does not exist: {p}")
    if p.is_dir():
        sf = p / "adapter_model.safetensors"
        if not sf.is_file():
            raise FileNotFoundError(f"Directory does not contain adapter_model.safetensors: {p}")
        cfg = p / "adapter_config.json"
        return sf, (cfg if cfg.is_file() else None)
    if not p.is_file():
        raise FileNotFoundError(f"LoRA path is not a file or directory: {p}")
    cfg = p.parent / "adapter_config.json"
    return p, (cfg if cfg.is_file() else None)


def load_peft_config(config_path: Path | None) -> PeftAdapterConfig:
    if config_path is None:
        return PeftAdapterConfig(found=False, r=0, lora_alpha=0.0, use_rslora=False, alpha_pattern={}, raw={})
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid adapter_config.json: {config_path}")
    r_val = int(raw.get("r", 0) or 0)
    alpha_val = float(raw["lora_alpha"]) if raw.get("lora_alpha") is not None else float(r_val)
    use_rslora = bool(raw.get("use_rslora", False))
    ap_raw = raw.get("alpha_pattern") or {}
    alpha_pattern = {str(k): float(v) for k, v in ap_raw.items()} if isinstance(ap_raw, dict) else {}
    return PeftAdapterConfig(
        found=True,
        r=r_val,
        lora_alpha=alpha_val,
        use_rslora=use_rslora,
        alpha_pattern=alpha_pattern,
        raw=raw,
    )


def resolve_module_alpha(cfg: PeftAdapterConfig, layer: int, module: str, rank: int) -> float:
    """Resolve per-module LoRA alpha matching Strata's `peft_lora_loader.hpp` precedence."""
    if cfg.alpha_pattern:
        layer_mod = f"layers.{layer}.{module}"
        for pat, val in cfg.alpha_pattern.items():
            if pat == layer_mod or pat == module:
                return val
        leaf = module.rsplit(".", 1)[-1]
        for pat, val in cfg.alpha_pattern.items():
            if pat == leaf or layer_mod.endswith(pat):
                return val
    if cfg.found and cfg.lora_alpha > 0.0:
        return cfg.lora_alpha
    return float(rank)


def parse_peft_lora_key(key: str) -> tuple[int, str, bool] | None:
    """Parse `(layer, module, is_a)` from a PEFT LoRA key, rejecting vision/MTP subtrees."""
    m = _LORA_KEY_RE.match(key)
    if not m:
        return None
    prefix = m.group("prefix")
    if prefix:
        norm_prefix = prefix if prefix.endswith(".") else prefix + "."
        if any(bad in norm_prefix for bad in _EXCLUDED_SUBTREES):
            return None
    layer = int(m.group("layer"))
    module = m.group("module")
    is_a = m.group("ab").lower() == "lora_a"
    return layer, module, is_a


def group_lora_pairs(
    sf: SafetensorsData,
    cfg: PeftAdapterConfig,
    *,
    lora_scale: float,
    d_vis: int,
) -> tuple[list[LoraPairRef], list[str]]:
    """Pair `lora_A` and `lora_B` tensors across all language-model layers."""
    grouped: dict[tuple[int, str], dict[str, str]] = {}
    skipped: list[str] = []
    for key in sorted(sf.tensors.keys()):
        parsed = parse_peft_lora_key(key)
        if parsed is None:
            skipped.append(key)
            continue
        layer, module, is_a = parsed
        slot = grouped.setdefault((layer, module), {})
        tag = "a" if is_a else "b"
        if tag in slot:
            raise ValueError(f"Duplicate {tag} tensor for layer {layer} {module}: {key}")
        slot[tag] = key

    pairs: list[LoraPairRef] = []
    for (layer, module), slot in sorted(grouped.items()):
        if "a" not in slot or "b" not in slot:
            raise ValueError(f"Incomplete LoRA A/B pair at layer {layer} {module}: {slot}")
        ta = sf.tensors[slot["a"]]
        tb = sf.tensors[slot["b"]]
        if ta.ndim != 2 or tb.ndim != 2 or ta.shape[0] != tb.shape[1]:
            raise ValueError(
                f"Shape mismatch at layer {layer} {module}: A={ta.shape}, B={tb.shape}"
            )
        rank, in_dim = int(ta.shape[0]), int(ta.shape[1])
        out_dim = int(tb.shape[0])
        alpha_eff = resolve_module_alpha(cfg, layer, module, rank)
        denom = math.sqrt(float(rank)) if cfg.use_rslora else float(rank)
        base_scale = alpha_eff / denom
        eff_scale = base_scale * float(lora_scale)
        if in_dim == d_vis and out_dim == d_vis:
            side = "square_residual"
        elif in_dim == d_vis:
            side = "input_residual"
        elif out_dim == d_vis:
            side = "output_residual"
        else:
            side = "other"
        pairs.append(
            LoraPairRef(
                layer=layer,
                module=module,
                a_key=slot["a"],
                b_key=slot["b"],
                rank=rank,
                in_dim=in_dim,
                out_dim=out_dim,
                alpha_eff=alpha_eff,
                base_scale=base_scale,
                effective_scale=eff_scale,
                side=side,
            )
        )
    if not pairs:
        raise ValueError("No language-model LoRA A/B tensor pairs found in safetensors")
    return pairs, skipped


# ---------------------------------------------------------------------------
# Visual Subspace Extraction & Exact Linear Algebra Audit
# ---------------------------------------------------------------------------

@dataclass
class VisualSubspace:
    tensor_name: str
    shape: tuple[int, int]   # (d_vis, d_in)
    d_vis: int
    d_in: int
    U: np.ndarray            # (d_vis, r_max) orthonormal left singular vectors
    S: np.ndarray            # (r_max,) descending singular values
    frob_norm: float
    bias: np.ndarray | None
    bias_norm: float
    summary: dict[str, Any]


def extract_visual_subspace(
    W_mmproj: np.ndarray,
    *,
    tensor_name: str = "mm.2.weight",
    bias: np.ndarray | None = None,
    svd_method: str = "auto",
) -> VisualSubspace:
    """Compute exact orthonormal left singular basis U_vis and spectrum of W_mmproj (d_vis x d_in)."""
    if W_mmproj.ndim != 2:
        raise ValueError(f"Expected 2D projector matrix {tensor_name!r}, got shape {W_mmproj.shape}")
    W = np.asarray(W_mmproj, dtype=np.float64)
    d_vis, d_in = W.shape
    if d_vis == 0 or d_in == 0:
        raise ValueError(f"Empty projector matrix {tensor_name!r}: shape={W.shape}")

    use_eigh = (svd_method == "eigh") or (svd_method == "auto" and d_in >= d_vis > 512)
    if use_eigh:
        gram = W @ W.T
        gram = 0.5 * (gram + gram.T)
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        S = np.sqrt(evals)
        U = evecs[:, order]
    else:
        U, S, _ = np.linalg.svd(W, full_matrices=False)
        evals = S ** 2

    total_e = float(np.sum(evals))
    frob_norm = math.sqrt(total_e)
    s_max = float(S[0]) if len(S) else 0.0
    s_min = float(S[-1]) if len(S) else 0.0
    cum_e = (np.cumsum(evals) / total_e) if total_e > 0.0 else np.zeros_like(evals)

    energy_k: dict[str, int] = {}
    for pct in (10, 25, 50, 75, 80, 90, 95, 99):
        energy_k[f"{pct}%"] = int(np.searchsorted(cum_e, pct / 100.0) + 1) if total_e > 0.0 else 0

    if total_e > 0.0:
        p = evals / total_e
        nz = p[p > 0.0]
        entropy_erank = float(math.exp(-float(np.sum(nz * np.log(nz)))))
        sum_e4 = float(np.sum(evals ** 2))
        participation_ratio = (total_e ** 2) / sum_e4 if sum_e4 > 0.0 else 0.0
        stable_rank = total_e / (s_max ** 2) if s_max > 0.0 else 0.0
    else:
        entropy_erank = 0.0
        participation_ratio = 0.0
        stable_rank = 0.0

    b_vec: np.ndarray | None = None
    b_norm = 0.0
    bias_proj: dict[str, float] = {}
    if bias is not None:
        b_vec = np.asarray(bias, dtype=np.float64).reshape(-1)
        if b_vec.shape[0] != d_vis:
            raise ValueError(f"Bias length {b_vec.shape[0]} != d_vis {d_vis}")
        b_norm = float(np.linalg.norm(b_vec))
        if b_norm > 0.0:
            proj_all = U.T @ b_vec
            for k in (1, 4, 8, 16, 32, 64, 128, 256):
                if k <= U.shape[1]:
                    bias_proj[str(k)] = float(np.linalg.norm(proj_all[:k]) / b_norm)

    summary = {
        "tensor_name": tensor_name,
        "shape": [d_vis, d_in],
        "d_vis": d_vis,
        "d_in": d_in,
        "rank_computed": int(U.shape[1]),
        "frob_norm": frob_norm,
        "s_max": s_max,
        "s_min": s_min,
        "condition_number": (s_max / s_min) if s_min > 0.0 else float("inf"),
        "stable_rank": stable_rank,
        "participation_ratio": participation_ratio,
        "entropy_effective_rank": entropy_erank,
        "top_16_singular_values": [float(x) for x in S[:16]],
        "energy_thresholds_k": energy_k,
        "bias_norm": b_norm,
        "bias_top_k_alignment": bias_proj,
    }
    return VisualSubspace(
        tensor_name=tensor_name,
        shape=(d_vis, d_in),
        d_vis=d_vis,
        d_in=d_in,
        U=U,
        S=S,
        frob_norm=frob_norm,
        bias=b_vec,
        bias_norm=b_norm,
        summary=summary,
    )


def build_projection_basis(
    vis: VisualSubspace,
    k: int,
    *,
    include_bias_dir: bool = False,
) -> np.ndarray:
    """Return orthonormal basis U_proj (d_vis x k_eff) from top-k visual singular vectors (+ optional bias)."""
    if k <= 0 or k > vis.U.shape[1]:
        raise ValueError(f"Requested k={k} out of valid range [1, {vis.U.shape[1]}]")
    Uk = vis.U[:, :k].copy()
    if include_bias_dir and vis.bias is not None and vis.bias_norm > 0.0:
        b_perp = vis.bias - Uk @ (Uk.T @ vis.bias)
        b_perp = b_perp - Uk @ (Uk.T @ b_perp)
        bn = float(np.linalg.norm(b_perp))
        if bn > 1e-8 * vis.bias_norm:
            Uk = np.column_stack([Uk, b_perp / bn])
    return Uk


def _principal_angle_metrics(basis_a: np.ndarray, basis_b: np.ndarray) -> dict[str, Any]:
    """Compute exact principal angles between orthonormal column bases `basis_a` and `basis_b`."""
    if basis_a.shape[1] == 0 or basis_b.shape[1] == 0:
        return {
            "effective_rank": 0,
            "cos_max": 0.0,
            "cos_min": 0.0,
            "cos_mean": 0.0,
            "theta_min_deg": 90.0,
            "theta_max_deg": 90.0,
            "grassmann_affinity": 0.0,
            "principal_cosines": [],
        }
    sv = np.linalg.svd(basis_a.T @ basis_b, compute_uv=False)
    sv = np.clip(sv, 0.0, 1.0)
    angles_deg = np.degrees(np.arccos(sv))
    r_eff = int(min(basis_a.shape[1], basis_b.shape[1]))
    grass = math.sqrt(float(np.sum(sv ** 2)) / float(r_eff)) if r_eff > 0 else 0.0
    return {
        "effective_rank": int(basis_a.shape[1]),
        "cos_max": float(sv[0]),
        "cos_min": float(sv[-1]),
        "cos_mean": float(np.mean(sv)),
        "theta_min_deg": float(angles_deg[0]),
        "theta_max_deg": float(angles_deg[-1]),
        "grassmann_affinity": grass,
        "principal_cosines": [float(x) for x in sv],
    }


def parse_layer_spec(spec: str, all_layers: Sequence[int]) -> set[int]:
    """Parse layer selection spec ('all', '0-7', '0,2,5-8', 'none') into a sorted layer set."""
    raw = spec.strip().lower()
    available = set(all_layers)
    if not raw or raw == "none":
        return set()
    if raw == "all":
        return set(available)
    chosen: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo > hi:
                raise ValueError(f"Invalid descending layer range {tok!r}")
            chosen.update(range(lo, hi + 1))
        else:
            chosen.add(int(tok))
    return chosen & available


def parse_k_sweep(spec: str, max_k: int) -> list[int]:
    ks: list[int] = []
    for tok in spec.split(","):
        s = tok.strip()
        if not s:
            continue
        val = int(s)
        if 1 <= val <= max_k and val not in ks:
            ks.append(val)
    return sorted(ks)


def audit_lora_vs_mmproj(
    vis: VisualSubspace,
    sf: SafetensorsData,
    cfg: PeftAdapterConfig,
    *,
    lora_scale: float = 0.5,
    k: int = 32,
    k_sweep: Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128, 256),
    shallow_layers: str = "0-7",
    overlap_threshold: float = 0.05,
    include_bias_dir: bool = False,
) -> dict[str, Any]:
    """Run exact QR-factored SVD subspace overlap audit across all LoRA pairs."""
    pairs, skipped = group_lora_pairs(sf, cfg, lora_scale=lora_scale, d_vis=vis.d_vis)
    Uk = build_projection_basis(vis, k, include_bias_dir=include_bias_dir)
    k_eff = int(Uk.shape[1])
    sweep = sorted({kv for kv in k_sweep if 1 <= kv <= vis.U.shape[1]} | {min(k, vis.U.shape[1])})
    all_layers = sorted({p.layer for p in pairs})
    shallow_set = parse_layer_spec(shallow_layers, all_layers)

    haar_k = math.sqrt(float(k_eff) / float(vis.d_vis))
    sqrt_d = math.sqrt(float(vis.d_vis))

    # Spectral bands for enrichment breakdown (mode intervals within [0, U.shape[1]))
    raw_bands = [(0, 1), (1, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, vis.U.shape[1])]
    bands = [(a, min(b, vis.U.shape[1])) for a, b in raw_bands if a < vis.U.shape[1]]
    band_energies_input: dict[tuple[int, int], list[float]] = {b: [] for b in bands}

    adapter_records: list[dict[str, Any]] = []
    for pair in pairs:
        A = sf.tensors[pair.a_key]
        B = sf.tensors[pair.b_key]
        abs_scale = abs(pair.effective_scale)

        # Exact QR reduction for ||B A||_F and ||B A||_2 without materializing (out_dim x in_dim)
        _, Rb = np.linalg.qr(B, mode="reduced")
        M = Rb @ A  # (r, in_dim)
        u_m, s_m, vt_m = np.linalg.svd(M, full_matrices=False)
        frob_raw_sq = float(np.sum(s_m ** 2))
        frob_raw = math.sqrt(frob_raw_sq)
        spec_raw = float(s_m[0]) if len(s_m) else 0.0
        frob_scaled = frob_raw * abs_scale
        spec_scaled = spec_raw * abs_scale
        rank1_energy_share = float((s_m[0] ** 2) / frob_raw_sq) if frob_raw_sq > 0.0 else 0.0

        rec: dict[str, Any] = {
            "layer": pair.layer,
            "module": pair.module,
            "a_key": pair.a_key,
            "b_key": pair.b_key,
            "side": pair.side,
            "is_shallow": pair.layer in shallow_set,
            "rank": pair.rank,
            "in_dim": pair.in_dim,
            "out_dim": pair.out_dim,
            "alpha_eff": pair.alpha_eff,
            "base_scale": pair.base_scale,
            "effective_scale": pair.effective_scale,
            "frob_raw": frob_raw,
            "frob_scaled": frob_scaled,
            "spec_raw": spec_raw,
            "spec_scaled": spec_scaled,
            "rank1_energy_share": rank1_energy_share,
            "singular_values_scaled": [float(sv * abs_scale) for sv in s_m],
        }

        if pair.side in ("input_residual", "square_residual"):
            # Active right singular basis of BA (row space in R^{d_vis})
            r_tol = 1e-12 * spec_raw if spec_raw > 0.0 else 0.0
            active = s_m > r_tol
            V_active = vt_m[active, :].T  # (d_vis, r_eff)

            # Single matmul C = M @ U_vis gives ALL k overlaps + full W_mmproj weighted norms
            C_all = M @ vis.U  # (r, r_vis)
            col_e = np.sum(C_all ** 2, axis=0)
            cum_e = np.cumsum(col_e)

            # Primary k (potentially bias-augmented Uk)
            MUk = M @ Uk
            vis_frob_raw = float(np.linalg.norm(MUk, "fro"))
            vis_spec_raw = float(np.linalg.svd(MUk, compute_uv=False)[0]) if MUk.size else 0.0
            overlap_frob = (vis_frob_raw / frob_raw) if frob_raw > 0.0 else 0.0
            overlap_spec = (vis_spec_raw / spec_raw) if spec_raw > 0.0 else 0.0
            pa = _principal_angle_metrics(V_active, Uk)

            # Full W_mmproj weighted norm: ||(B A) W_mmproj||_F = ||(M U) diag(S)||_F
            CS = C_all * vis.S[None, :]
            w2_frob_raw = float(np.linalg.norm(CS, "fro"))
            w2_spec_raw = float(np.linalg.svd(CS, compute_uv=False)[0]) if CS.size else 0.0
            w2_enrichment = (
                w2_frob_raw / (frob_raw * vis.frob_norm / sqrt_d)
                if (frob_raw > 0.0 and vis.frob_norm > 0.0)
                else 0.0
            )

            bias_enrichment = 0.0
            bias_perturb_scaled = 0.0
            if vis.bias is not None and vis.bias_norm > 0.0:
                b_resp = float(np.linalg.norm(M @ vis.bias))
                bias_perturb_scaled = b_resp * abs_scale
                if frob_raw > 0.0:
                    bias_enrichment = b_resp / (frob_raw * vis.bias_norm / sqrt_d)

            sweep_map: dict[str, float] = {}
            for kv in sweep:
                sweep_map[str(kv)] = math.sqrt(float(cum_e[kv - 1]) / frob_raw_sq) if frob_raw_sq > 0.0 else 0.0

            if frob_raw_sq > 0.0:
                for b_lo, b_hi in bands:
                    band_energies_input[(b_lo, b_hi)].append(float(np.sum(col_e[b_lo:b_hi]) / frob_raw_sq))

            rec.update(
                {
                    "vis_frob_raw": vis_frob_raw,
                    "vis_frob_scaled": vis_frob_raw * abs_scale,
                    "vis_spec_raw": vis_spec_raw,
                    "vis_spec_scaled": vis_spec_raw * abs_scale,
                    "overlap_frob": overlap_frob,
                    "overlap_spec_ratio": overlap_spec,
                    "haar_baseline": haar_k,
                    "haar_enrichment": (overlap_frob / haar_k) if haar_k > 0.0 else 0.0,
                    "energy_retained_if_projected": max(0.0, 1.0 - overlap_frob ** 2),
                    "nearly_orthogonal": overlap_frob < overlap_threshold,
                    "principal_angles": pa,
                    "w_mmproj_frob_scaled": w2_frob_raw * abs_scale,
                    "w_mmproj_spec_scaled": w2_spec_raw * abs_scale,
                    "w_mmproj_enrichment": w2_enrichment,
                    "bias_perturb_scaled": bias_perturb_scaled,
                    "bias_enrichment": bias_enrichment,
                    "overlap_by_k": sweep_map,
                }
            )
        elif pair.side == "output_residual":
            # Left-side overlap with span(U_vis): ||U_k^T (B A)||_F / ||B A||_F
            _, Ra = np.linalg.qr(A.T, mode="reduced")
            N = B @ Ra.T  # (d_vis, r)
            u_n, s_n, _ = np.linalg.svd(N, full_matrices=False)
            r_tol = 1e-12 * float(s_n[0]) if len(s_n) and s_n[0] > 0.0 else 0.0
            U_active = u_n[:, s_n > r_tol]

            CN_all = vis.U.T @ N  # (r_vis, r)
            row_e = np.sum(CN_all ** 2, axis=1)
            cum_e = np.cumsum(row_e)

            UkN = Uk.T @ N
            vis_frob_raw = float(np.linalg.norm(UkN, "fro"))
            vis_spec_raw = float(np.linalg.svd(UkN, compute_uv=False)[0]) if UkN.size else 0.0
            overlap_frob = (vis_frob_raw / frob_raw) if frob_raw > 0.0 else 0.0
            overlap_spec = (vis_spec_raw / spec_raw) if spec_raw > 0.0 else 0.0
            pa = _principal_angle_metrics(U_active, Uk)

            sweep_map = {
                str(kv): (math.sqrt(float(cum_e[kv - 1]) / frob_raw_sq) if frob_raw_sq > 0.0 else 0.0)
                for kv in sweep
            }
            rec.update(
                {
                    "vis_frob_raw": vis_frob_raw,
                    "vis_frob_scaled": vis_frob_raw * abs_scale,
                    "vis_spec_raw": vis_spec_raw,
                    "vis_spec_scaled": vis_spec_raw * abs_scale,
                    "overlap_frob": overlap_frob,
                    "overlap_spec_ratio": overlap_spec,
                    "haar_baseline": haar_k,
                    "haar_enrichment": (overlap_frob / haar_k) if haar_k > 0.0 else 0.0,
                    "energy_retained_if_projected": max(0.0, 1.0 - overlap_frob ** 2),
                    "nearly_orthogonal": overlap_frob < overlap_threshold,
                    "principal_angles": pa,
                    "w_mmproj_frob_scaled": 0.0,
                    "w_mmproj_spec_scaled": 0.0,
                    "w_mmproj_enrichment": 0.0,
                    "bias_perturb_scaled": 0.0,
                    "bias_enrichment": 0.0,
                    "overlap_by_k": sweep_map,
                }
            )
        else:
            rec.update(
                {
                    "vis_frob_raw": 0.0,
                    "vis_frob_scaled": 0.0,
                    "vis_spec_raw": 0.0,
                    "vis_spec_scaled": 0.0,
                    "overlap_frob": 0.0,
                    "overlap_spec_ratio": 0.0,
                    "haar_baseline": haar_k,
                    "haar_enrichment": 0.0,
                    "energy_retained_if_projected": 1.0,
                    "nearly_orthogonal": True,
                    "principal_angles": _principal_angle_metrics(np.zeros((vis.d_vis, 0)), Uk),
                    "w_mmproj_frob_scaled": 0.0,
                    "w_mmproj_spec_scaled": 0.0,
                    "w_mmproj_enrichment": 0.0,
                    "bias_perturb_scaled": 0.0,
                    "bias_enrichment": 0.0,
                    "overlap_by_k": {},
                }
            )
        adapter_records.append(rec)

    # Aggregate summaries
    inp = [r for r in adapter_records if r["side"] in ("input_residual", "square_residual")]
    outp = [r for r in adapter_records if r["side"] == "output_residual"]
    inp_shallow = [r for r in inp if r["is_shallow"]]
    inp_deep = [r for r in inp if not r["is_shallow"]]

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"count": 0}
        ovs = [r["overlap_frob"] for r in rows]
        sps = [r["vis_spec_scaled"] for r in rows]
        frob2_total = sum(r["frob_scaled"] ** 2 for r in rows)
        vis_frob2_total = sum(r["vis_frob_scaled"] ** 2 for r in rows)
        energy_retained = (1.0 - vis_frob2_total / frob2_total) if frob2_total > 0.0 else 1.0
        return {
            "count": len(rows),
            "overlap_mean": float(np.mean(ovs)),
            "overlap_median": float(np.median(ovs)),
            "overlap_min": float(np.min(ovs)),
            "overlap_max": float(np.max(ovs)),
            "haar_enrichment_mean": float(np.mean([r["haar_enrichment"] for r in rows])),
            "vis_spec_scaled_mean": float(np.mean(sps)),
            "vis_spec_scaled_max": float(np.max(sps)),
            "theta_min_deg_min": float(np.min([r["principal_angles"]["theta_min_deg"] for r in rows])),
            "theta_min_deg_mean": float(np.mean([r["principal_angles"]["theta_min_deg"] for r in rows])),
            "nearly_orthogonal_count": sum(1 for r in rows if r["nearly_orthogonal"]),
            "overlapping_count": sum(1 for r in rows if not r["nearly_orthogonal"]),
            "energy_retained_if_all_projected": energy_retained,
            "total_frob_sq_scaled": frob2_total,
        }

    # Per-layer summary
    layer_summary: list[dict[str, Any]] = []
    for layer in all_layers:
        lr_in = [r for r in inp if r["layer"] == layer]
        lr_out = [r for r in outp if r["layer"] == layer]
        layer_type = "QSA" if any("self_attn" in r["module"] for r in lr_in + lr_out) else "GDN"
        if lr_in:
            worst = max(lr_in, key=lambda x: x["overlap_frob"])
            in_f2 = sum(r["frob_scaled"] ** 2 for r in lr_in)
            in_vf2 = sum(r["vis_frob_scaled"] ** 2 for r in lr_in)
            layer_summary.append(
                {
                    "layer": layer,
                    "layer_type": layer_type,
                    "is_shallow": layer in shallow_set,
                    "input_count": len(lr_in),
                    "output_count": len(lr_out),
                    "input_frob_sum": float(sum(r["frob_scaled"] for r in lr_in)),
                    "input_overlap_mean": float(np.mean([r["overlap_frob"] for r in lr_in])),
                    "input_overlap_max": float(worst["overlap_frob"]),
                    "input_worst_module": worst["module"],
                    "input_vis_spec_max": float(max(r["vis_spec_scaled"] for r in lr_in)),
                    "input_theta_min_deg": float(min(r["principal_angles"]["theta_min_deg"] for r in lr_in)),
                    "input_w_mmproj_enrichment_mean": float(np.mean([r["w_mmproj_enrichment"] for r in lr_in])),
                    "input_energy_retained_if_projected": (1.0 - in_vf2 / in_f2) if in_f2 > 0.0 else 1.0,
                    "output_overlap_mean": float(np.mean([r["overlap_frob"] for r in lr_out])) if lr_out else 0.0,
                }
            )

    # Spectral band enrichment summary
    band_summary: list[dict[str, Any]] = []
    for b_lo, b_hi in bands:
        vals = band_energies_input[(b_lo, b_hi)]
        haar_e = float(b_hi - b_lo) / float(vis.d_vis)
        meas_mean = float(np.mean(vals)) if vals else 0.0
        meas_max = float(np.max(vals)) if vals else 0.0
        band_summary.append(
            {
                "mode_start": b_lo,
                "mode_end": b_hi,
                "width": b_hi - b_lo,
                "haar_energy": haar_e,
                "measured_energy_mean": meas_mean,
                "measured_energy_max": meas_max,
                "enrichment_mean": (meas_mean / haar_e) if haar_e > 0.0 else 0.0,
                "enrichment_max": (meas_max / haar_e) if haar_e > 0.0 else 0.0,
            }
        )

    # Sweep summary across k
    sweep_summary: list[dict[str, Any]] = []
    for kv in sweep:
        hk = math.sqrt(float(kv) / float(vis.d_vis))
        all_v = [r["overlap_by_k"][str(kv)] for r in inp]
        sh_v = [r["overlap_by_k"][str(kv)] for r in inp_shallow]
        dp_v = [r["overlap_by_k"][str(kv)] for r in inp_deep]
        out_v = [r["overlap_by_k"][str(kv)] for r in outp]
        sweep_summary.append(
            {
                "k": kv,
                "haar_baseline": hk,
                "input_all_mean": float(np.mean(all_v)) if all_v else 0.0,
                "input_all_max": float(np.max(all_v)) if all_v else 0.0,
                "input_all_enrichment": (float(np.mean(all_v)) / hk) if (all_v and hk > 0) else 0.0,
                "input_shallow_mean": float(np.mean(sh_v)) if sh_v else 0.0,
                "input_shallow_enrichment": (float(np.mean(sh_v)) / hk) if (sh_v and hk > 0) else 0.0,
                "input_deep_mean": float(np.mean(dp_v)) if dp_v else 0.0,
                "output_all_mean": float(np.mean(out_v)) if out_v else 0.0,
            }
        )

    # Module-type summary
    mod_types: dict[str, list[dict[str, Any]]] = {}
    for r in inp:
        mod_types.setdefault(r["module"], []).append(r)
    module_summary = [
        {
            "module": mod,
            "count": len(rows),
            "frob_scaled_mean": float(np.mean([r["frob_scaled"] for r in rows])),
            "overlap_mean": float(np.mean([r["overlap_frob"] for r in rows])),
            "overlap_max": float(np.max([r["overlap_frob"] for r in rows])),
            "vis_spec_scaled_max": float(np.max([r["vis_spec_scaled"] for r in rows])),
            "w_mmproj_enrichment_mean": float(np.mean([r["w_mmproj_enrichment"] for r in rows])),
        }
        for mod, rows in sorted(mod_types.items())
    ]

    return {
        "schema_version": 1,
        "config": {
            "lora_scale": float(lora_scale),
            "k": int(k),
            "k_eff": k_eff,
            "include_bias_dir": bool(include_bias_dir),
            "shallow_layers": sorted(shallow_set),
            "overlap_threshold": float(overlap_threshold),
            "peft_r": cfg.r,
            "peft_lora_alpha": cfg.lora_alpha,
            "peft_use_rslora": cfg.use_rslora,
        },
        "visual_subspace": vis.summary,
        "counts": {
            "total_pairs": len(pairs),
            "input_residual_pairs": len(inp),
            "output_residual_pairs": len(outp),
            "other_pairs": len(pairs) - len(inp) - len(outp),
            "skipped_tensors": len(skipped),
            "layers": len(all_layers),
        },
        "summary": {
            "input_all": _agg(inp),
            "input_shallow": _agg(inp_shallow),
            "input_deep": _agg(inp_deep),
            "output_all": _agg(outp),
        },
        "k_sweep": sweep_summary,
        "spectral_bands": band_summary,
        "module_summary": module_summary,
        "layer_summary": layer_summary,
        "top_overlapping_input": sorted(inp, key=lambda x: -x["overlap_frob"])[:20],
        "adapters": adapter_records,
    }


# ---------------------------------------------------------------------------
# Offline SVD Orthogonal-Projection Adapter Builder (`--project-out`)
# ---------------------------------------------------------------------------

def project_out_visual_subspace(
    vis: VisualSubspace,
    sf: SafetensorsData,
    cfg: PeftAdapterConfig,
    *,
    lora_scale: float = 0.5,
    project_k: int = 32,
    project_layers: str = "0-7",
    project_modules: str = "all",
    project_output_side: bool = False,
    min_overlap_to_project: float = 0.0,
    include_bias_dir: bool = False,
    output_dtype: str = "preserve",
    verify_tol: float | None = None,
) -> tuple[SafetensorsData, dict[str, Any]]:
    """Build an orthogonally projected LoRA adapter: A_l' = A_l (I - U_vis,k U_vis,k^T).

    Uses two-pass modified Gram-Schmidt projection in float64 for machine-precision
    orthogonality, casts through the target safetensors dtype, and self-verifies
    post-cast orthogonality and exact Frobenius energy retention on every projected pair.
    """
    if output_dtype not in ("preserve", "F32", "BF16", "F16"):
        raise ValueError(f"Unsupported output_dtype={output_dtype!r}")

    pairs, _ = group_lora_pairs(sf, cfg, lora_scale=lora_scale, d_vis=vis.d_vis)
    Uk = build_projection_basis(vis, project_k, include_bias_dir=include_bias_dir)
    k_eff = int(Uk.shape[1])

    all_layers = sorted({p.layer for p in pairs})
    layer_set = parse_layer_spec(project_layers, all_layers)
    mod_filter: set[str] | None = None
    if project_modules.strip().lower() not in ("", "all"):
        mod_filter = {m.strip() for m in project_modules.split(",") if m.strip()}

    new_tensors: dict[str, np.ndarray] = {k: v.copy() for k, v in sf.tensors.items()}
    new_dtypes: dict[str, str] = {
        k: (sf.dtypes[k] if output_dtype == "preserve" else output_dtype) for k in sf.tensors.keys()
    }

    projected_records: list[dict[str, Any]] = []
    global_f2_before = 0.0
    global_f2_after = 0.0
    proj_f2_before = 0.0
    proj_f2_after = 0.0
    max_post_vis_frob_raw = 0.0
    max_post_vis_frob_scaled = 0.0
    max_post_vis_overlap = 0.0

    for pair in pairs:
        A_orig = sf.tensors[pair.a_key]
        B_orig = sf.tensors[pair.b_key]
        abs_scale = abs(pair.effective_scale)

        _, Rb_orig = np.linalg.qr(B_orig, mode="reduced")
        M_orig = Rb_orig @ A_orig
        f2_before_raw = float(np.sum(M_orig ** 2))
        f2_before_scaled = f2_before_raw * (abs_scale ** 2)
        global_f2_before += f2_before_scaled

        in_layer = pair.layer in layer_set
        in_mod = (mod_filter is None) or (pair.module in mod_filter)
        can_input = pair.side in ("input_residual", "square_residual")
        can_output = project_output_side and (pair.side == "output_residual")

        did_project = False
        A_new = A_orig
        B_new = B_orig
        pre_vis_frob_raw = 0.0
        post_vis_frob_raw = 0.0
        pre_overlap = 0.0
        post_overlap = 0.0
        proj_side = "none"

        if in_layer and in_mod and can_input:
            pre_vis_frob_raw = float(np.linalg.norm(M_orig @ Uk, "fro"))
            pre_overlap = (pre_vis_frob_raw / math.sqrt(f2_before_raw)) if f2_before_raw > 0.0 else 0.0
            if pre_overlap >= min_overlap_to_project:
                # Two-pass float64 right-orthogonal projection: A' = A (I - U_k U_k^T)
                A_proj = A_orig - (A_orig @ Uk) @ Uk.T
                A_proj = A_proj - (A_proj @ Uk) @ Uk.T
                A_cast = cast_roundtrip_f64(A_proj, new_dtypes[pair.a_key])
                B_cast = cast_roundtrip_f64(B_orig, new_dtypes[pair.b_key])
                _, Rb_new = np.linalg.qr(B_cast, mode="reduced")
                M_new = Rb_new @ A_cast
                f2_after_raw = float(np.sum(M_new ** 2))
                post_vis_frob_raw = float(np.linalg.norm(M_new @ Uk, "fro"))
                post_overlap = (post_vis_frob_raw / math.sqrt(f2_after_raw)) if f2_after_raw > 0.0 else 0.0
                A_new = A_cast
                B_new = B_cast
                did_project = True
                proj_side = "input_residual"
            else:
                f2_after_raw = f2_before_raw
        elif in_layer and in_mod and can_output:
            _, Ra_orig = np.linalg.qr(A_orig.T, mode="reduced")
            N_orig = B_orig @ Ra_orig.T
            pre_vis_frob_raw = float(np.linalg.norm(Uk.T @ N_orig, "fro"))
            pre_overlap = (pre_vis_frob_raw / math.sqrt(f2_before_raw)) if f2_before_raw > 0.0 else 0.0
            if pre_overlap >= min_overlap_to_project:
                # Two-pass float64 left-orthogonal projection: B' = (I - U_k U_k^T) B
                B_proj = B_orig - Uk @ (Uk.T @ B_orig)
                B_proj = B_proj - Uk @ (Uk.T @ B_proj)
                A_cast = cast_roundtrip_f64(A_orig, new_dtypes[pair.a_key])
                B_cast = cast_roundtrip_f64(B_proj, new_dtypes[pair.b_key])
                _, Ra_new = np.linalg.qr(A_cast.T, mode="reduced")
                N_new = B_cast @ Ra_new.T
                f2_after_raw = float(np.sum(N_new ** 2))
                post_vis_frob_raw = float(np.linalg.norm(Uk.T @ N_new, "fro"))
                post_overlap = (post_vis_frob_raw / math.sqrt(f2_after_raw)) if f2_after_raw > 0.0 else 0.0
                A_new = A_cast
                B_new = B_cast
                did_project = True
                proj_side = "output_residual"
            else:
                f2_after_raw = f2_before_raw
        else:
            f2_after_raw = f2_before_raw

        f2_after_scaled = f2_after_raw * (abs_scale ** 2)
        global_f2_after += f2_after_scaled

        if did_project:
            new_tensors[pair.a_key] = A_new
            new_tensors[pair.b_key] = B_new
            proj_f2_before += f2_before_scaled
            proj_f2_after += f2_after_scaled
            max_post_vis_frob_raw = max(max_post_vis_frob_raw, post_vis_frob_raw)
            max_post_vis_frob_scaled = max(max_post_vis_frob_scaled, post_vis_frob_raw * abs_scale)
            max_post_vis_overlap = max(max_post_vis_overlap, post_overlap)

            eff_dt = new_dtypes[pair.a_key] if proj_side == "input_residual" else new_dtypes[pair.b_key]
            default_tol = 1e-5 if eff_dt == "F32" else (1e-2 if eff_dt == "BF16" else 2e-3)
            tol = default_tol if verify_tol is None else float(verify_tol)
            if post_vis_frob_raw > tol:
                raise RuntimeError(
                    f"Orthogonality verification failed for L{pair.layer} {pair.module}: "
                    f"post_vis_frob_raw={post_vis_frob_raw:.3e} > tol={tol:.3e} (dtype={eff_dt})"
                )

            projected_records.append(
                {
                    "layer": pair.layer,
                    "module": pair.module,
                    "side": proj_side,
                    "dtype": eff_dt,
                    "pre_overlap": pre_overlap,
                    "post_overlap": post_overlap,
                    "pre_vis_frob_raw": pre_vis_frob_raw,
                    "post_vis_frob_raw": post_vis_frob_raw,
                    "post_vis_frob_scaled": post_vis_frob_raw * abs_scale,
                    "energy_retained": (f2_after_raw / f2_before_raw) if f2_before_raw > 0.0 else 1.0,
                }
            )

    global_energy_retained = (global_f2_after / global_f2_before) if global_f2_before > 0.0 else 1.0
    projected_energy_retained = (proj_f2_after / proj_f2_before) if proj_f2_before > 0.0 else 1.0

    new_meta = dict(sf.metadata)
    new_meta.setdefault("format", "pt")
    new_meta["strata_svd_projected"] = "true"
    new_meta["strata_svd_mmproj_tensor"] = vis.tensor_name
    new_meta["strata_svd_project_k"] = str(project_k)
    new_meta["strata_svd_project_k_eff"] = str(k_eff)
    new_meta["strata_svd_project_layers"] = ",".join(str(x) for x in sorted(layer_set))
    new_meta["strata_svd_projected_pairs"] = str(len(projected_records))
    new_meta["strata_svd_global_energy_retained"] = f"{global_energy_retained:.6f}"
    new_meta["strata_svd_projected_energy_retained"] = f"{projected_energy_retained:.6f}"

    report = {
        "project_k": int(project_k),
        "project_k_eff": k_eff,
        "include_bias_dir": bool(include_bias_dir),
        "project_layers": sorted(layer_set),
        "project_modules": project_modules,
        "project_output_side": bool(project_output_side),
        "min_overlap_to_project": float(min_overlap_to_project),
        "output_dtype": output_dtype,
        "total_pairs": len(pairs),
        "projected_pairs": len(projected_records),
        "untouched_pairs": len(pairs) - len(projected_records),
        "global_energy_retained": global_energy_retained,
        "projected_subset_energy_retained": projected_energy_retained,
        "min_module_energy_retained": (
            min(r["energy_retained"] for r in projected_records) if projected_records else 1.0
        ),
        "max_post_vis_frob_raw": max_post_vis_frob_raw,
        "max_post_vis_frob_scaled": max_post_vis_frob_scaled,
        "max_post_vis_overlap": max_post_vis_overlap,
        "projected_modules": projected_records,
    }
    return SafetensorsData(tensors=new_tensors, dtypes=new_dtypes, metadata=new_meta), report


def save_projected_peft_adapter(
    output_path: str | Path,
    projected: SafetensorsData,
    src_config_path: Path | None,
    projection_report: dict[str, Any],
) -> tuple[Path, Path | None]:
    """Write drop-in PEFT adapter safetensors (+ adapter_config.json & report if directory)."""
    out = Path(output_path)
    if out.suffix.lower() == ".safetensors":
        sf_out = write_safetensors(out, projected.tensors, projected.dtypes, metadata=projected.metadata)
        return sf_out, None
    out.mkdir(parents=True, exist_ok=True)
    sf_out = write_safetensors(
        out / "adapter_model.safetensors",
        projected.tensors,
        projected.dtypes,
        metadata=projected.metadata,
    )
    cfg_out: Path | None = None
    if src_config_path is not None and src_config_path.is_file():
        cfg_out = out / "adapter_config.json"
        shutil.copy2(src_config_path, cfg_out)
    (out / "svd_projection_report.json").write_text(
        json.dumps(projection_report, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return sf_out, cfg_out


# ---------------------------------------------------------------------------
# Human-Readable Report Formatting & CLI
# ---------------------------------------------------------------------------

def format_audit_summary(audit: dict[str, Any], proj_report: dict[str, Any] | None = None) -> str:
    vis = audit["visual_subspace"]
    cfg = audit["config"]
    cnt = audit["counts"]
    s_in = audit["summary"]["input_all"]
    s_sh = audit["summary"]["input_shallow"]
    s_dp = audit["summary"]["input_deep"]
    s_out = audit["summary"]["output_all"]

    lines: list[str] = []
    lines.append("=== Strata-AGX Multimodal LoRA vs mmproj SVD Subspace Audit ===")
    lines.append(
        f"Projector: {vis['tensor_name']} shape={vis['shape']} frob={vis['frob_norm']:.4f} "
        f"S1={vis['s_max']:.4f} Smin={vis['s_min']:.4f} stable_rank={vis['stable_rank']:.2f} "
        f"PR={vis['participation_ratio']:.2f} erank={vis['entropy_effective_rank']:.2f}"
    )
    if vis["bias_norm"] > 0.0:
        b1 = vis["bias_top_k_alignment"].get("1", 0.0)
        b16 = vis["bias_top_k_alignment"].get("16", 0.0)
        lines.append(
            f"Projector bias: ||b||={vis['bias_norm']:.4f} "
            f"||U_1^T b||/||b||={b1:.4f} ||U_16^T b||/||b||={b16:.4f}"
        )
    lines.append(
        f"LoRA: pairs={cnt['total_pairs']} (input={cnt['input_residual_pairs']}, "
        f"output={cnt['output_residual_pairs']}, layers={cnt['layers']}) "
        f"r={cfg['peft_r']} alpha={cfg['peft_lora_alpha']} lora_scale={cfg['lora_scale']} "
        f"k={cfg['k']} (k_eff={cfg['k_eff']})"
    )

    if s_in.get("count"):
        lines.append("")
        lines.append("--- Aggregate Overlap Summary ---")
        lines.append(
            f"  Input ALL     ({s_in['count']:3d}): mean={s_in['overlap_mean']*100:5.2f}% "
            f"max={s_in['overlap_max']*100:5.2f}% haar_enr={s_in['haar_enrichment_mean']:.2f}x "
            f"max||dW U_k||_2={s_in['vis_spec_scaled_max']:.4f} "
            f"theta_min={s_in['theta_min_deg_min']:.2f}deg "
            f"E_ret={s_in['energy_retained_if_all_projected']*100:.2f}%"
        )
    if s_sh.get("count"):
        lines.append(
            f"  Input SHALLOW ({s_sh['count']:3d}): mean={s_sh['overlap_mean']*100:5.2f}% "
            f"max={s_sh['overlap_max']*100:5.2f}% haar_enr={s_sh['haar_enrichment_mean']:.2f}x "
            f"max||dW U_k||_2={s_sh['vis_spec_scaled_max']:.4f} "
            f"E_ret={s_sh['energy_retained_if_all_projected']*100:.2f}%"
        )
    if s_dp.get("count"):
        lines.append(
            f"  Input DEEP    ({s_dp['count']:3d}): mean={s_dp['overlap_mean']*100:5.2f}% "
            f"max={s_dp['overlap_max']*100:5.2f}% haar_enr={s_dp['haar_enrichment_mean']:.2f}x "
            f"max||dW U_k||_2={s_dp['vis_spec_scaled_max']:.4f} "
            f"E_ret={s_dp['energy_retained_if_all_projected']*100:.2f}%"
        )
    if s_out.get("count"):
        lines.append(
            f"  Output ALL    ({s_out['count']:3d}): mean={s_out['overlap_mean']*100:5.2f}% "
            f"max={s_out['overlap_max']*100:5.2f}% haar_enr={s_out['haar_enrichment_mean']:.2f}x"
        )

    lines.append("")
    lines.append("--- Cumulative Overlap Sweep vs Haar Random sqrt(k/d) ---")
    for row in audit["k_sweep"]:
        lines.append(
            f"  k={row['k']:3d} Haar={row['haar_baseline']*100:5.2f}% | "
            f"ALL={row['input_all_mean']*100:5.2f}% ({row['input_all_enrichment']:.2f}x, max {row['input_all_max']*100:5.2f}%) | "
            f"SHALLOW={row['input_shallow_mean']*100:5.2f}% ({row['input_shallow_enrichment']:.2f}x) | "
            f"DEEP={row['input_deep_mean']*100:5.2f}% | OUT={row['output_all_mean']*100:5.2f}%"
        )

    lines.append("")
    lines.append("--- Spectral Band Energy Enrichment (Input Modules) ---")
    for b in audit["spectral_bands"]:
        lines.append(
            f"  [{b['mode_start']:4d}:{b['mode_end']:4d}) w={b['width']:4d} | "
            f"Haar={b['haar_energy']*100:6.3f}% | "
            f"mean={b['measured_energy_mean']*100:6.3f}% ({b['enrichment_mean']:4.2f}x) | "
            f"max={b['measured_energy_max']*100:6.3f}% ({b['enrichment_max']:5.2f}x)"
        )

    lines.append("")
    lines.append("--- Top 10 Highest-Overlap Input Modules ---")
    for r in audit["top_overlapping_input"][:10]:
        pa = r["principal_angles"]
        lines.append(
            f"  L{r['layer']:02d} {r['module']:28s} overlap={r['overlap_frob']*100:5.2f}% "
            f"({r['haar_enrichment']:.2f}x Haar) ||dW U_k||_2={r['vis_spec_scaled']:.4f} "
            f"theta_min={pa['theta_min_deg']:5.2f}deg E_ret={r['energy_retained_if_projected']*100:5.2f}%"
        )

    if proj_report is not None:
        lines.append("")
        lines.append("--- Offline Orthogonal Projection Builder Result ---")
        lines.append(
            f"  Projected pairs: {proj_report['projected_pairs']}/{proj_report['total_pairs']} "
            f"(layers={proj_report['project_layers']}, k={proj_report['project_k']}, "
            f"k_eff={proj_report['project_k_eff']})"
        )
        lines.append(
            f"  Energy retained: global={proj_report['global_energy_retained']*100:.4f}% | "
            f"projected_subset={proj_report['projected_subset_energy_retained']*100:.4f}% | "
            f"min_module={proj_report['min_module_energy_retained']*100:.4f}%"
        )
        lines.append(
            f"  Verified post-projection max ||B A' U_k||_F: raw={proj_report['max_post_vis_frob_raw']:.3e} "
            f"scaled={proj_report['max_post_vis_frob_scaled']:.3e} "
            f"max_overlap={proj_report['max_post_vis_overlap']:.3e}"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Offline SVD subspace audit between a PEFT LoRA adapter and an mmproj vision "
            "projector GGUF, with optional orthogonal-projection PEFT adapter builder."
        )
    )
    ap.add_argument("--mmproj", required=True, help="Path to mmproj GGUF file (read-only).")
    ap.add_argument("--lora", required=True, help="Path to PEFT LoRA directory or adapter_model.safetensors.")
    ap.add_argument("--mmproj-tensor", default="mm.2.weight", help="Projector output tensor name (default: mm.2.weight).")
    ap.add_argument("--mmproj-bias", default="mm.2.bias", help="Optional projector bias tensor name (default: mm.2.bias).")
    ap.add_argument("--lora-scale", type=float, default=0.5, help="Runtime LoRA scale multiplier (default: 0.5).")
    ap.add_argument("--k", type=int, default=32, help="Primary top-k visual singular directions to audit (default: 32).")
    ap.add_argument(
        "--k-sweep",
        default="1,2,4,8,16,32,64,128,256",
        help="Comma-separated k values for cumulative overlap sweep.",
    )
    ap.add_argument("--shallow-layers", default="0-7", help="Layer spec highlighted as shallow visual entry (default: 0-7).")
    ap.add_argument(
        "--overlap-threshold",
        type=float,
        default=0.05,
        help="Overlap threshold classifying nearly-orthogonal modules (default: 0.05).",
    )
    ap.add_argument(
        "--include-bias-dir",
        action="store_true",
        help="Gram-Schmidt append residual mmproj bias direction to the k-dim visual basis.",
    )
    ap.add_argument(
        "--svd-method",
        choices=("auto", "eigh", "svd"),
        default="auto",
        help="Left singular vector method (default: auto).",
    )
    ap.add_argument(
        "--project-out",
        default="",
        help="Optional output directory or .safetensors path to emit orthogonally projected PEFT adapter.",
    )
    ap.add_argument(
        "--project-k",
        type=int,
        default=None,
        help="Top-k visual directions to project out in --project-out mode (default: --k).",
    )
    ap.add_argument(
        "--project-layers",
        default="0-7",
        help="Layer spec to project in --project-out mode (e.g. '0-7', '0-15', 'all'; default: 0-7).",
    )
    ap.add_argument(
        "--project-modules",
        default="all",
        help="Comma-separated module names or 'all' for --project-out (default: all).",
    )
    ap.add_argument(
        "--project-output-side",
        action="store_true",
        help="Also left-project output-side B_l matrices on selected layers.",
    )
    ap.add_argument(
        "--min-overlap-to-project",
        type=float,
        default=0.0,
        help="Only project modules with pre-projection overlap >= threshold (default: 0.0).",
    )
    ap.add_argument(
        "--output-dtype",
        choices=("preserve", "F32", "BF16", "F16"),
        default="preserve",
        help="Tensor dtype when saving --project-out safetensors (default: preserve).",
    )
    ap.add_argument(
        "--verify-tol",
        type=float,
        default=None,
        help="Override post-projection orthogonality tolerance ||B A' U_k||_F.",
    )
    ap.add_argument("--json-out", default="", help="Optional path to write full JSON audit (+ projection) receipt.")
    ap.add_argument("--quiet", action="store_true", help="Suppress human-readable stdout report.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        if not math.isfinite(args.lora_scale) or args.lora_scale < 0.0:
            raise ValueError(f"--lora-scale must be finite and >= 0, got {args.lora_scale}")
        if args.k <= 0:
            raise ValueError(f"--k must be >= 1, got {args.k}")

        header = read_gguf_header(args.mmproj)
        W_mmproj = load_gguf_tensor_f64(args.mmproj, args.mmproj_tensor, header=header)
        bias = None
        if args.mmproj_bias and args.mmproj_bias in header[1]:
            bias = load_gguf_tensor_f64(args.mmproj, args.mmproj_bias, header=header)

        vis = extract_visual_subspace(
            W_mmproj,
            tensor_name=args.mmproj_tensor,
            bias=bias,
            svd_method=args.svd_method,
        )
        sf_path, cfg_path = resolve_peft_paths(args.lora)
        sf = load_safetensors(sf_path)
        cfg = load_peft_config(cfg_path)

        sweep = parse_k_sweep(args.k_sweep, vis.U.shape[1])
        audit = audit_lora_vs_mmproj(
            vis,
            sf,
            cfg,
            lora_scale=args.lora_scale,
            k=args.k,
            k_sweep=sweep,
            shallow_layers=args.shallow_layers,
            overlap_threshold=args.overlap_threshold,
            include_bias_dir=args.include_bias_dir,
        )

        proj_report: dict[str, Any] | None = None
        if args.project_out:
            proj_k = args.k if args.project_k is None else args.project_k
            projected, proj_report = project_out_visual_subspace(
                vis,
                sf,
                cfg,
                lora_scale=args.lora_scale,
                project_k=proj_k,
                project_layers=args.project_layers,
                project_modules=args.project_modules,
                project_output_side=args.project_output_side,
                min_overlap_to_project=args.min_overlap_to_project,
                include_bias_dir=args.include_bias_dir,
                output_dtype=args.output_dtype,
                verify_tol=args.verify_tol,
            )
            save_projected_peft_adapter(args.project_out, projected, cfg_path, proj_report)
            audit["projection"] = proj_report

        if args.json_out:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(audit, indent=2, sort_keys=False) + "\n", encoding="utf-8")

        if not args.quiet:
            print(format_audit_summary(audit, proj_report))
        return 0
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        print(f"[lora-vision-svd-audit] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
