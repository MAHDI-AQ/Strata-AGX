"""Lazy/persistent GPU vision configuration, full-resolution zero-downscale (`STRATA_VISION_ZERO_DOWNSCALE`),
out-of-lock async concurrent GPU encoding (`STRATA_VISION_ASYNC_ENCODE`), and real-`Vision` `VisionPool` wiring.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
import shutil
import subprocess as _local_subprocess
import threading
import time
from typing import Any

from serve import qwen4_kind
from serve import vision as vision_pool_api
from serve.agx import vision_shm_ipc as _vision_shm_ipc

_SERVER_NS: dict[str, Any] | None = None

# Default px-per-token alias ratio retained for backward compatibility with existing --vision-max-pixels tests.
_VISION_PX_PER_TOKEN = 28 * 28
# Default native full-resolution token ceiling when STRATA_VISION_ZERO_DOWNSCALE=1 is enabled
# (covers 1080p=2,040, 1440p=3,600, and 4K=8,160 Qwen4 ViT tokens without silent downscale or refusal).
_ZERO_DOWNSCALE_MIN_MAX_TOKENS = 8192

# Thread-local flag scoping out-of-lock async vision encoding strictly to vision prepare/tokenize paths.
_ASYNC_VISION_TLS = threading.local()
# Global lock guarding per-service `_active_vision_encodes` refcount against `_vision_idle_down`.
_ACTIVE_ENCODE_LOCK = threading.Lock()


def _inc_active_encodes(svc: Any) -> None:
    with _ACTIVE_ENCODE_LOCK:
        svc._active_vision_encodes = int(getattr(svc, "_active_vision_encodes", 0) or 0) + 1
    vision_pool_api.vision_inflight_enter()


def _dec_active_encodes(svc: Any) -> None:
    with _ACTIVE_ENCODE_LOCK:
        svc._active_vision_encodes = max(0, int(getattr(svc, "_active_vision_encodes", 0) or 0) - 1)
    vision_pool_api.vision_inflight_exit()


def _truthy_env(name: str, env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    if isinstance(cfg_env, dict) and name in cfg_env and cfg_env[name] is not None:
        raw: str | None = str(cfg_env[name])
    else:
        src = os.environ if env is None else env
        raw = src.get(name)
    if raw is None:
        return False
    return str(raw).strip().lower() in ("1", "true", "on", "yes")


def vision_zero_downscale_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): preserve 100% native pixels (ceil-pad only, zero downscale/resample)."""
    return _truthy_env("STRATA_VISION_ZERO_DOWNSCALE", env=env, cfg_env=cfg_env)


def vision_async_encode_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): run persistent GPU VisionPool encoding outside Service.fifo / engine.ctl."""
    return _truthy_env("STRATA_VISION_ASYNC_ENCODE", env=env, cfg_env=cfg_env)


def vision_gpu_force_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): force `cfg['vision']['gpu'] = True` (never silently run CPU vision)."""
    return _truthy_env("STRATA_VISION_GPU_FORCE", env=env, cfg_env=cfg_env)


def vision_persistent_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): keep GPU vision workers warm & persistent (`elastic=False`, zero cold-spawn stall)."""
    return _truthy_env("STRATA_VISION_PERSISTENT", env=env, cfg_env=cfg_env)


def vision_forbid_cpu_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): fail loudly if GPU vision cannot start rather than silently falling back to CPU."""
    return _truthy_env("STRATA_VISION_FORBID_CPU", env=env, cfg_env=cfg_env)


def _int_env(
    name: str,
    default: int,
    lo: int,
    hi: int,
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> int:
    if isinstance(cfg_env, dict) and name in cfg_env and cfg_env[name] is not None:
        raw: str | None = str(cfg_env[name])
    else:
        src = os.environ if env is None else env
        raw = src.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        val = int(str(raw).strip())
    except ValueError:
        return default
    return max(lo, min(hi, val))


def vit_cuda_graph_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): enable fixed-resolution ViT CUDA Graph capture/replay & ULDC RoPE LUT."""
    return _truthy_env("STRATA_VIT_CUDA_GRAPH", env=env, cfg_env=cfg_env)


def vision_zero_copy_out_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): keep ViT output on GPU for CUDA-IPC-only / direct pinned SHM publication."""
    return _truthy_env("STRATA_VISION_ZERO_COPY_OUT", env=env, cfg_env=cfg_env)


def vision_pipeline_depth(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> int:
    """Parse `STRATA_VISION_PIPELINE_DEPTH` clamped to [1, 2] (default 1 = sequential)."""
    return _int_env("STRATA_VISION_PIPELINE_DEPTH", 1, 1, 2, env=env, cfg_env=cfg_env)


def vit_fp8_tc_mode(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> int:
    """Parse `STRATA_VIT_FP8_TC` clamped to [0, 3] (default 0 = disabled)."""
    return _int_env("STRATA_VIT_FP8_TC", 0, 0, 3, env=env, cfg_env=cfg_env)


def vit_fp8_protect_ends_level(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> int:
    """Parse `STRATA_VIT_FP8_PROTECT_ENDS` clamped to [0, 3] (default 0 = patch_embd only)."""
    return _int_env("STRATA_VIT_FP8_PROTECT_ENDS", 0, 0, 3, env=env, cfg_env=cfg_env)


def vit_fa2_hd72_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): fused sm_80+ head_dim=72 ViT FlashAttention-2 with direct FP16 output."""
    return _truthy_env("STRATA_VIT_FA2_HD72", env=env, cfg_env=cfg_env)


def vit_fp8_fa2_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): Ada sm_89 660 TF FP8 E4M3 ViT FA2 + SageAttention K/V smooth."""
    return _truthy_env("STRATA_VIT_FP8_FA2", env=env, cfg_env=cfg_env)


def vit_fp8_fa2_protect_ends_level(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> int:
    """Parse `STRATA_VIT_FP8_FA2_PROTECT_ENDS` clamped to [0, 3] (default 0 = inherit FP8 protect_ends)."""
    return _int_env("STRATA_VIT_FP8_FA2_PROTECT_ENDS", 0, 0, 3, env=env, cfg_env=cfg_env)


def vit_int8_tc_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): Ampere/Ada sm_80+ 284 TOPS INT8 IMMA K_GRP=128 ViT Linear (2x3090 fast path)."""
    return _truthy_env("STRATA_VIT_INT8_TC", env=env, cfg_env=cfg_env)


def vit_int8_protect_ends_level(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> int:
    """Parse `STRATA_VIT_INT8_PROTECT_ENDS` clamped to [0, 3] (default 0 = inherit FP8 protect_ends)."""
    return _int_env("STRATA_VIT_INT8_PROTECT_ENDS", 0, 0, 3, env=env, cfg_env=cfg_env)


def vision_low_prio_stream_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): create ViT CUDA stream at lowest device priority for zero-jank LLM overlap."""
    return _truthy_env("STRATA_VISION_LOW_PRIO_STREAM", env=env, cfg_env=cfg_env)


def vision_prewarm_fhd_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): pre-warm 1920x1088 FHD ViT shape & CUDA graph at startup before READY."""
    return _truthy_env("STRATA_VISION_PREWARM_FHD", env=env, cfg_env=cfg_env)


def _raw_env_value(name: str, env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> str | None:
    if isinstance(cfg_env, dict) and name in cfg_env and cfg_env[name] is not None:
        val = str(cfg_env[name]).strip()
        if val != "":
            return val
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is not None:
        val = str(raw).strip()
        if val != "":
            return val
    return None


def vit_fp8_fast_accum_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Fast accumulation on ViT FP8 TC path (`STRATA_VIT_FP8_FAST_ACCUM`, matches C++ default=1)."""
    raw = _raw_env_value("STRATA_VIT_FP8_FAST_ACCUM", env=env, cfg_env=cfg_env)
    if raw is None:
        return True
    return raw.lower() not in ("0", "false", "off", "no")


def vit_fp8_f16_out_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Deprecated alias for `STRATA_VIT_FP8_OUT_F16` (`default=0`)."""
    return _truthy_env("STRATA_VIT_FP8_OUT_F16", env=env, cfg_env=cfg_env) or _truthy_env(
        "STRATA_VIT_FP8_F16_OUT", env=env, cfg_env=cfg_env
    )


def vit_fp8_out_f16_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): enable FP16 output on ViT FP8 path (`STRATA_VIT_FP8_OUT_F16`)."""
    return _truthy_env("STRATA_VIT_FP8_OUT_F16", env=env, cfg_env=cfg_env) or _truthy_env(
        "STRATA_VIT_FP8_F16_OUT", env=env, cfg_env=cfg_env
    )


def vision_tex_hw_mode_env(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> int:
    """Parse `STRATA_VISION_TEX_HW` (0=off, 1=point, 2=linear)."""
    if isinstance(cfg_env, dict) and "STRATA_VISION_TEX_HW" in cfg_env and cfg_env["STRATA_VISION_TEX_HW"] is not None:
        raw: str | None = str(cfg_env["STRATA_VISION_TEX_HW"])
    else:
        src = os.environ if env is None else env
        raw = src.get("STRATA_VISION_TEX_HW")
    if raw is None:
        return 0
    s = str(raw).strip().lower()
    if s in ("2", "linear"):
        return 2
    if s in ("1", "true", "on", "yes", "point"):
        return 1
    return 0


def vit_rows_env(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> int:
    """Parse `STRATA_VIT_ROWS` positive chunk row count (0 when unset/invalid)."""
    return _int_env("STRATA_VIT_ROWS", 0, 0, 65536, env=env, cfg_env=cfg_env)


def propagate_vision_pipeline_env(
    nv: dict[str, Any],
    *,
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> bool:
    """Propagate opt-in ViT CUDA Graph, zero-copy output, pipeline depth, FA2/FP8-FA2/INT8-TC,
    FP8 fast-accum/f16-out, TEX hardware prep, chunk rows, and low-priority stream flags into
    `cfg['vision']['env']`.

    Leaves `nv` untouched (returning False) when all flags are at their default-OFF values and never
    clobbers explicit per-worker overrides already present in `nv['env']`.
    """
    graph_on = vit_cuda_graph_enabled(env=env, cfg_env=cfg_env)
    zc_on = vision_zero_copy_out_enabled(env=env, cfg_env=cfg_env)
    depth = vision_pipeline_depth(env=env, cfg_env=cfg_env)
    fp8_mode = vit_fp8_tc_mode(env=env, cfg_env=cfg_env)
    fp8_ends = vit_fp8_protect_ends_level(env=env, cfg_env=cfg_env)
    fa2_on = vit_fa2_hd72_enabled(env=env, cfg_env=cfg_env)
    fp8_fa2_on = vit_fp8_fa2_enabled(env=env, cfg_env=cfg_env)
    fp8_fa2_ends = vit_fp8_fa2_protect_ends_level(env=env, cfg_env=cfg_env)
    int8_tc_on = vit_int8_tc_enabled(env=env, cfg_env=cfg_env)
    int8_ends = vit_int8_protect_ends_level(env=env, cfg_env=cfg_env)
    low_prio_on = vision_low_prio_stream_enabled(env=env, cfg_env=cfg_env)
    prewarm_fhd_on = vision_prewarm_fhd_enabled(env=env, cfg_env=cfg_env)
    fp8_fast_accum_raw = _raw_env_value("STRATA_VIT_FP8_FAST_ACCUM", env=env, cfg_env=cfg_env)
    fp8_out_f16 = vit_fp8_out_f16_enabled(env=env, cfg_env=cfg_env)
    tex_hw_mode = vision_tex_hw_mode_env(env=env, cfg_env=cfg_env)
    vit_rows = vit_rows_env(env=env, cfg_env=cfg_env)
    if (
        not graph_on
        and not zc_on
        and depth <= 1
        and fp8_mode == 0
        and fp8_ends == 0
        and not fa2_on
        and not fp8_fa2_on
        and fp8_fa2_ends == 0
        and not int8_tc_on
        and int8_ends == 0
        and not low_prio_on
        and not prewarm_fhd_on
        and fp8_fast_accum_raw is None
        and not fp8_out_f16
        and tex_hw_mode == 0
        and vit_rows == 0
    ):
        return False

    v_env = dict(nv.get("env") or {})
    changed = False
    if graph_on and "STRATA_VIT_CUDA_GRAPH" not in v_env:
        v_env["STRATA_VIT_CUDA_GRAPH"] = "1"
        changed = True
    if zc_on and "STRATA_VISION_ZERO_COPY_OUT" not in v_env:
        v_env["STRATA_VISION_ZERO_COPY_OUT"] = "1"
        changed = True
    if depth >= 2 and "STRATA_VISION_PIPELINE_DEPTH" not in v_env:
        v_env["STRATA_VISION_PIPELINE_DEPTH"] = str(depth)
        changed = True
    if fp8_mode > 0 and "STRATA_VIT_FP8_TC" not in v_env:
        v_env["STRATA_VIT_FP8_TC"] = str(fp8_mode)
        changed = True
    if fp8_ends > 0 and "STRATA_VIT_FP8_PROTECT_ENDS" not in v_env:
        v_env["STRATA_VIT_FP8_PROTECT_ENDS"] = str(fp8_ends)
        changed = True
    if fa2_on and "STRATA_VIT_FA2_HD72" not in v_env:
        v_env["STRATA_VIT_FA2_HD72"] = "1"
        changed = True
    if fp8_fa2_on and "STRATA_VIT_FP8_FA2" not in v_env:
        v_env["STRATA_VIT_FP8_FA2"] = "1"
        changed = True
    if fp8_fa2_ends > 0 and "STRATA_VIT_FP8_FA2_PROTECT_ENDS" not in v_env:
        v_env["STRATA_VIT_FP8_FA2_PROTECT_ENDS"] = str(fp8_fa2_ends)
        changed = True
    if int8_tc_on and "STRATA_VIT_INT8_TC" not in v_env:
        v_env["STRATA_VIT_INT8_TC"] = "1"
        changed = True
    if int8_ends > 0 and "STRATA_VIT_INT8_PROTECT_ENDS" not in v_env:
        v_env["STRATA_VIT_INT8_PROTECT_ENDS"] = str(int8_ends)
        changed = True
    if low_prio_on and "STRATA_VISION_LOW_PRIO_STREAM" not in v_env:
        v_env["STRATA_VISION_LOW_PRIO_STREAM"] = "1"
        changed = True
    if prewarm_fhd_on and "STRATA_VISION_PREWARM_FHD" not in v_env:
        v_env["STRATA_VISION_PREWARM_FHD"] = "1"
        changed = True
    if fp8_fast_accum_raw is not None and "STRATA_VIT_FP8_FAST_ACCUM" not in v_env:
        v_env["STRATA_VIT_FP8_FAST_ACCUM"] = "0" if fp8_fast_accum_raw.lower() in ("0", "false", "off", "no") else "1"
        changed = True
    if fp8_out_f16 and "STRATA_VIT_FP8_OUT_F16" not in v_env:
        v_env["STRATA_VIT_FP8_OUT_F16"] = "1"
        changed = True
    if tex_hw_mode > 0 and "STRATA_VISION_TEX_HW" not in v_env:
        v_env["STRATA_VISION_TEX_HW"] = str(tex_hw_mode)
        changed = True
    if vit_rows > 0 and "STRATA_VIT_ROWS" not in v_env:
        v_env["STRATA_VIT_ROWS"] = str(vit_rows)
        changed = True

    if changed:
        nv["env"] = v_env
    return changed


def _subprocess_mod():
    if _SERVER_NS is not None and "subprocess" in _SERVER_NS:
        return _SERVER_NS["subprocess"]
    return _local_subprocess


def pick_max_free_vram_gpu(
    visible_raw: str | None = None,
    *,
    exclude_devs_raw: str | None = None,
    exclude_pci_raw: str | None = None,
) -> int | None:
    """Best-effort logical GPU index with maximum free VRAM via nvidia-smi (startup-only),
    strictly respecting protected-GPU exclusions (`STRATA_VISION_EXCLUDE_GPU_DEVS` /
    `STRATA_VISION_EXCLUDE_PCI_BUS_IDS`)."""
    visible_tokens: list[str] | None = None
    if visible_raw is not None:
        s = visible_raw.strip()
        if not s or s.lower() == "nodevfiles" or s == "-1":
            return None
        tokens = [tok.strip() for tok in s.split(",") if tok.strip()]
        if not tokens:
            return None
        visible_tokens = tokens
    try:
        out = _subprocess_mod().check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
            stderr=_local_subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        )
    except Exception:  # noqa: BLE001
        out = None
    if out is None:
        try:
            out = _subprocess_mod().check_output(
                ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                stderr=_local_subprocess.DEVNULL,
                timeout=2.0,
                text=True,
            )
        except Exception:  # noqa: BLE001
            return None
    by_phys: dict[int, int] = {}
    by_uuid: dict[str, tuple[int, int]] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            phys = int(parts[0])
            free_mib = int(float(parts[-1]))
        except ValueError:
            continue
        by_phys[phys] = free_mib
        if len(parts) >= 3 and parts[1]:
            by_uuid[parts[1]] = (phys, free_mib)
    if not by_phys:
        return None
    allowed_phys = set(
        vision_pool_api.filter_excluded_vision_gpus(
            sorted(by_phys),
            exclude_devs_raw=exclude_devs_raw,
            exclude_pci_raw=exclude_pci_raw,
            smi_runner=_subprocess_mod().check_output,
        )
    )
    if not allowed_phys:
        return None
    best_dev: int | None = None
    best_free = -1
    if visible_tokens is None:
        for idx, free_mib in by_phys.items():
            if idx not in allowed_phys:
                continue
            if free_mib > best_free:
                best_free = free_mib
                best_dev = idx
        return best_dev
    for logical_idx, tok in enumerate(visible_tokens):
        phys_idx: int | None = None
        free_mib: int | None = None
        if tok.isdigit():
            phys_idx = int(tok)
            free_mib = by_phys.get(phys_idx)
        else:
            hit = by_uuid.get(tok)
            if hit is None:
                for u, pair in by_uuid.items():
                    if u.startswith(tok):
                        hit = pair
                        break
            if hit is not None:
                phys_idx, free_mib = hit
        if phys_idx is not None and phys_idx not in allowed_phys:
            continue
        if free_mib is not None and free_mib > best_free:
            best_free = free_mib
            best_dev = logical_idx
    return best_dev


def detect_visible_gpu_count(cfg: dict, visible_raw: str | None) -> int | None:
    """Best-effort logical GPU count from CUDA_VISIBLE_DEVICES, --layer-split, or nvidia-smi."""
    if visible_raw is not None:
        s = visible_raw.strip()
        if not s or s.lower() == "nodevfiles" or s == "-1":
            return None
        tokens = [tok.strip() for tok in s.split(",") if tok.strip()]
        if tokens:
            return len(tokens)
    args = list(cfg.get("args") or []) if isinstance(cfg, dict) else []
    for i, a in enumerate(args):
        split_val = None
        if a == "--layer-split" and i + 1 < len(args):
            split_val = str(args[i + 1])
        elif isinstance(a, str) and a.startswith("--layer-split="):
            split_val = a.split("=", 1)[1]
        if split_val is not None:
            parts = [p.strip() for p in split_val.split(",") if p.strip()]
            if parts:
                return len(parts) + 1
    try:
        out = _subprocess_mod().check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            stderr=_local_subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        )
        idxs = [line.strip() for line in out.splitlines() if line.strip().isdigit()]
        if idxs:
            return len(idxs)
    except Exception:  # noqa: BLE001
        pass
    return None


def resolve_vision_gpu_dev(
    raw: str | None,
    *,
    visible_raw: str | None = None,
    exclude_devs_raw: str | None = None,
    exclude_pci_raw: str | None = None,
) -> int | None:
    """Parse STRATA_VISION_GPU_DEV: non-negative GPU index, or 'auto'/'max_free'."""
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    if s.lower() in ("auto", "max_free"):
        return pick_max_free_vram_gpu(
            visible_raw=visible_raw,
            exclude_devs_raw=exclude_devs_raw,
            exclude_pci_raw=exclude_pci_raw,
        )
    try:
        dev = int(s)
    except ValueError:
        return None
    return dev if dev >= 0 else None


def map_max_pixels_to_tokens(max_pixels: int) -> int:
    """Map `--vision-max-pixels` / `vision_max_pixels` to `strata-vision --max-tokens`."""
    px = int(max_pixels)
    if px <= 0:
        return 0
    return max(1, (px + _VISION_PX_PER_TOKEN - 1) // _VISION_PX_PER_TOKEN)


def apply_vision_max_tokens_cfg(cfg: dict) -> dict:
    """Apply `STRATA_VISION_MAX_TOKENS`, `STRATA_VISION_ZERO_DOWNSCALE`, and `--vision-max-pixels` onto `cfg['vision']`.

    Preserves caller's dict untouched when no override/alias is present so upstream unit tests
    expecting identity return remain green.
    """
    vis = cfg.get("vision")
    if not isinstance(vis, dict):
        return cfg
    cfg_env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
    zero_downscale = vision_zero_downscale_enabled(cfg_env=cfg_env)
    if "STRATA_VISION_MAX_TOKENS" in cfg_env and cfg_env["STRATA_VISION_MAX_TOKENS"] is not None:
        raw_mt: str | None = str(cfg_env["STRATA_VISION_MAX_TOKENS"])
    else:
        raw_mt = os.environ.get("STRATA_VISION_MAX_TOKENS")
    args = [str(a) for a in (cfg.get("args") or [])]
    max_px = vis.get("max_pixels")
    for idx, a in enumerate(args):
        if a == "--vision-max-pixels" and idx + 1 < len(args):
            try:
                max_px = int(args[idx + 1])
            except ValueError:
                pass
        elif a.startswith("--vision-max-pixels="):
            try:
                max_px = int(a.split("=", 1)[1])
            except ValueError:
                pass

    nv = dict(vis)
    changed = False

    if raw_mt is not None and str(raw_mt).strip():
        try:
            mt_val = max(0, int(str(raw_mt).strip()))
            nv["max_tokens"] = mt_val
            changed = True
        except ValueError:
            pass
    elif vis.get("max_tokens") is None and max_px is not None:
        try:
            nv["max_tokens"] = map_max_pixels_to_tokens(int(max_px))
            changed = True
        except (TypeError, ValueError):
            pass

    if zero_downscale:
        # Ensure strata-vision receives STRATA_VISION_ZERO_DOWNSCALE=1 and never clamps 1080p/1440p/4K.
        cur_mt = nv.get("max_tokens")
        if cur_mt is None:
            nv["max_tokens"] = _ZERO_DOWNSCALE_MIN_MAX_TOKENS
        else:
            try:
                cur_mt_i = int(cur_mt)
                if cur_mt_i != 0 and cur_mt_i < _ZERO_DOWNSCALE_MIN_MAX_TOKENS:
                    nv["max_tokens"] = _ZERO_DOWNSCALE_MIN_MAX_TOKENS
            except (TypeError, ValueError):
                nv["max_tokens"] = _ZERO_DOWNSCALE_MIN_MAX_TOKENS
        v_env = dict(nv.get("env") or {})
        v_env["STRATA_VISION_ZERO_DOWNSCALE"] = "1"
        if nv.get("gpu") is True and "STRATA_VIT_SCORES" not in v_env and "STRATA_VIT_SCORES" not in os.environ:
            if isinstance(cfg_env, dict) and "STRATA_VISION_VIT_SCORES" in cfg_env and cfg_env["STRATA_VISION_VIT_SCORES"] is not None:
                vit_scores = str(cfg_env["STRATA_VISION_VIT_SCORES"])
            else:
                vit_scores = os.environ.get("STRATA_VISION_VIT_SCORES") or "64"
            if str(vit_scores).strip():
                v_env["STRATA_VIT_SCORES"] = str(vit_scores).strip()
        nv["env"] = v_env
        changed = True

    eff_env: dict[str, str] = dict(os.environ)
    for k, v in cfg_env.items():
        if v is not None:
            eff_env[str(k)] = str(v)

    if _vision_shm_ipc.vision_shm_ipc_enabled(env=eff_env):
        v_env = dict(nv.get("env") or {})
        v_env.setdefault("STRATA_VISION_SHM_IPC", "1")
        # Strictly keep STRATA_VISION_CUDA_IPC=0 on WSL2 (/dev/dxg does not support CUDA IPC).
        if _vision_shm_ipc.vision_cuda_ipc_enabled(env=eff_env) and not _vision_shm_ipc.is_wsl2_dxg_present():
            v_env.setdefault("STRATA_VISION_CUDA_IPC", "1")
        if _vision_shm_ipc.vision_shm_full_crc_enabled(env=eff_env):
            v_env.setdefault("STRATA_VISION_SHM_FULL_CRC", "1")
        nv["env"] = v_env
        changed = True

    from serve.agx import vision_batch_delta as _agx_vbd
    if _agx_vbd.propagate_vision_batch_delta_env(nv, cfg_env=cfg_env):
        changed = True
    from serve.agx import vulcan_vision_tex as _agx_vtex
    if _agx_vtex.propagate_vision_tex_hw_env(nv, cfg_env=cfg_env):
        changed = True
    if propagate_vision_pipeline_env(nv, cfg_env=cfg_env):
        changed = True
    if changed:
        cfg["vision"] = nv
    return cfg


def apply_vision_lazy_env(cfg: dict) -> dict:
    """Opt-in vision configuration: GPU force/pinning, persistent warm VisionPool, zero-downscale, and lazy mode."""
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict) and cfg["env"]:
        from serve.agx import refresh_all_env_settings

        refresh_all_env_settings(cfg)
    if not isinstance(cfg, dict) or not isinstance(cfg.get("vision"), dict):
        return cfg
    cfg_env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}

    if isinstance(cfg.get("vision"), dict):
        if vision_gpu_force_enabled(cfg_env=cfg_env) and cfg["vision"].get("gpu") is not True:
            cfg["vision"] = {**cfg["vision"], "gpu": True}
        if vision_forbid_cpu_enabled(cfg_env=cfg_env):
            if cfg["vision"].get("gpu") is not True:
                raise SystemExit(
                    "[strata] STRATA_VISION_FORBID_CPU=1 requires GPU vision (cfg['vision']['gpu'] is not True); "
                    "enable vision.gpu=true or set STRATA_VISION_GPU_FORCE=1"
                )
            cfg["vision"] = {**cfg["vision"], "forbid_cpu_fallback": True}

    cfg = apply_vision_max_tokens_cfg(cfg)

    def _vis_env(name: str, default: str | None = None) -> str | None:
        if name in cfg_env and cfg_env[name] is not None:
            return str(cfg_env[name])
        if name in os.environ:
            return os.environ.get(name)
        return default

    visible_raw = _vis_env("CUDA_VISIBLE_DEVICES")
    excl_devs_raw = _vis_env("STRATA_VISION_EXCLUDE_GPU_DEVS")
    excl_pci_raw = _vis_env("STRATA_VISION_EXCLUDE_PCI_BUS_IDS")
    gpu_devs = vision_pool_api.parse_vision_gpu_devs(
        _vis_env("STRATA_VISION_GPU_DEVS"),
        visible_raw=visible_raw,
        exclude_devs_raw=excl_devs_raw,
        exclude_pci_raw=excl_pci_raw,
    )
    gpu_dev = resolve_vision_gpu_dev(
        _vis_env("STRATA_VISION_GPU_DEV"),
        visible_raw=visible_raw,
        exclude_devs_raw=excl_devs_raw,
        exclude_pci_raw=excl_pci_raw,
    )
    persistent = vision_persistent_enabled(cfg_env=cfg_env)
    n_gpus = None
    if _vis_env("STRATA_VISION_LAZY") != "1" or persistent:
        if isinstance(cfg.get("vision"), dict):
            nv_off = dict(cfg["vision"])
            changed = False
            if persistent and nv_off.get("elastic") is not False:
                nv_off["elastic"] = False
                changed = True
            if nv_off.get("gpu") is True:
                if len(gpu_devs) >= 2:
                    nv_off["cuda_devices"] = gpu_devs
                    changed = True
                elif len(gpu_devs) == 1:
                    nv_off["cuda_device"] = gpu_devs[0]
                    changed = True
                elif gpu_dev is not None:
                    n_gpus = detect_visible_gpu_count(cfg, visible_raw)
                    if n_gpus is not None and n_gpus > 0 and gpu_dev >= n_gpus:
                        gpu_dev = 0
                    nv_off["cuda_device"] = gpu_dev
                    changed = True
                elif isinstance(nv_off.get("cuda_device"), str) and nv_off["cuda_device"].strip().lower() in ("auto", "max_free"):
                    nv_off.pop("cuda_device", None)
                    changed = True
            if (
                cfg.get("backend")
                and isinstance(nv_off.get("cuda_devices"), list)
                and len(nv_off["cuda_devices"]) >= 2
                and nv_off.get("gpu") is True
                and nv_off.get("_agx_backend") != cfg["backend"]
            ):
                nv_off["_agx_backend"] = cfg["backend"]
                changed = True
            if changed:
                cfg["vision"] = nv_off
        return cfg
    try:
        idle = float(_vis_env("STRATA_VISION_IDLE_S", "300.0"))
    except (TypeError, ValueError):
        idle = 300.0
    v = cfg.get("vision") or {}
    nv = {**v, "elastic": True, "elastic_idle_s": idle}
    if nv.get("gpu") is True:
        n_gpus = detect_visible_gpu_count(cfg, visible_raw)
        if len(gpu_devs) >= 2:
            nv["cuda_devices"] = gpu_devs
        elif len(gpu_devs) == 1:
            nv["cuda_device"] = gpu_devs[0]
        elif gpu_dev is not None:
            if n_gpus is not None and n_gpus > 0 and gpu_dev >= n_gpus:
                gpu_dev = 0
            nv["cuda_device"] = gpu_dev
        elif "cuda_device" not in nv or nv["cuda_device"] is None:
            nv["cuda_device"] = 0 if (n_gpus is not None and n_gpus <= 2) else 2
        elif isinstance(nv["cuda_device"], str) and nv["cuda_device"].strip().lower() in ("auto", "max_free"):
            if n_gpus is not None and n_gpus > 0:
                nv["cuda_device"] = 0 if n_gpus <= 2 else 2
            else:
                nv.pop("cuda_device", None)
        elif n_gpus is not None and n_gpus > 0:
            try:
                if int(nv["cuda_device"]) >= n_gpus:
                    nv["cuda_device"] = 0
            except (TypeError, ValueError):
                nv["cuda_device"] = 0 if n_gpus <= 2 else 2
        flag = "--vision-reserve-mib" if qwen4_kind.is_strata_build(cfg) else "--vram-reserve-mib"
        args = list(cfg.get("args") or [])
        if flag not in args and not any(isinstance(a, str) and a.startswith(f"{flag}=") for a in args):
            args += [flag, "1280"]
            cfg["args"] = args
    if (
        cfg.get("backend")
        and isinstance(nv.get("cuda_devices"), list)
        and len(nv["cuda_devices"]) >= 2
        and nv.get("gpu") is True
        and nv.get("_agx_backend") != cfg["backend"]
    ):
        nv["_agx_backend"] = cfg["backend"]
    cfg["vision"] = nv
    return cfg


def create_vision(
    reader_class: Any,
    vcfg: dict,
    cfg: dict,
    env: dict,
    lazy: bool,
    log: Any,
):
    """Instantiate VisionPool (multi-GPU) or single Vision reader, preserving Vision.reader_args()."""
    ns = _SERVER_NS or {}
    vision_env_fn = ns.get("vision_env")
    client_gone_cls = ns.get("ClientGone", RuntimeError)
    pool_devs = vcfg.get("cuda_devices")
    if isinstance(pool_devs, list) and len(pool_devs) >= 2 and vcfg.get("gpu") is True:
        vision = vision_pool_api.VisionPool(
            vcfg,
            [int(d) for d in pool_devs],
            worker_factory=reader_class,
            base_env=env,
            log=log,
            lazy=lazy,
            backend=cfg.get("backend"),
            cancel_exc_cls=client_gone_cls,
        )
        print(
            f"[strata] vision pool: {len(vision.workers)} GPU worker(s) on devices "
            f"{[s.device for s in vision._slots]}",
            flush=True,
        )
        return vision
    v_env = vision_env_fn(cfg, env) if vision_env_fn is not None else env
    return reader_class(vcfg, log=log, env=v_env, lazy=lazy)


def _refresh_env_settings(cfg: dict[str, Any] | None = None) -> None:
    """Keep server namespace flags synced when `cfg['env']` is propagated."""
    ns = _SERVER_NS
    if ns is None:
        return
    ns["VISION_ZERO_DOWNSCALE"] = vision_zero_downscale_enabled()
    ns["VISION_ASYNC_ENCODE"] = vision_async_encode_enabled()
    ns["VISION_PERSISTENT"] = vision_persistent_enabled()
    ns["VISION_FORBID_CPU"] = vision_forbid_cpu_enabled()


def _install_vision_worker_extensions(server_ns: dict[str, Any]) -> None:
    """Extend `Vision` cleanly (0 extra hunks in server.py) for shared `work_dir`, `encode_bytes_to`,
    and `forbid_cpu_fallback` so `VisionPool` works seamlessly with real `Vision` workers."""
    Vision = server_ns.get("Vision")
    if Vision is None or getattr(Vision, "_agx_vision_worker_ext", False):
        return

    orig_init = Vision.__init__
    orig_shutdown = Vision.shutdown

    def _agx_vision_init(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False, *, work_dir: Path | None = None):
        forbid_cpu = bool(cfg.get("forbid_cpu_fallback")) or vision_forbid_cpu_enabled()
        if forbid_cpu and cfg.get("gpu") is not True:
            raise SystemExit(
                "[strata] STRATA_VISION_FORBID_CPU=1 / forbid_cpu_fallback=True rejected non-GPU vision config"
            )
        if work_dir is not None or (forbid_cpu and cfg.get("gpu") is True):
            # Defer auto-start until shared work_dir and forbid_cpu_fallback are applied.
            orig_init(self, cfg, log=log, env=env, lazy=True)
            if work_dir is not None:
                old_dir = getattr(self, "dir", None)
                self.dir = Path(work_dir)
                self.dir.mkdir(parents=True, exist_ok=True)
                self._owns_dir = False
                if old_dir is not None and old_dir != self.dir:
                    shutil.rmtree(old_dir, ignore_errors=True)
            else:
                self._owns_dir = True
            if forbid_cpu and cfg.get("gpu") is True:
                self.fallback = None
                self.cpu_spawn = None
            if not lazy and not self.elastic:
                try:
                    self._start()
                except Exception as exc:
                    if getattr(self, "_owns_dir", True):
                        self.shutdown()
                    else:
                        self.close()
                    if forbid_cpu:
                        raise SystemExit(
                            f"[strata] GPU vision startup failed with forbid_cpu_fallback=True: {exc}"
                        ) from exc
                    raise
            return
        orig_init(self, cfg, log=log, env=env, lazy=lazy)
        self._owns_dir = True

    def _agx_vision_shutdown(self):
        if getattr(self, "_owns_dir", True):
            return orig_shutdown(self)
        with self.lock:
            self.close()

    def _agx_vision_encode_bytes_to(self, data: bytes, img_name: str, out_name: str) -> int:
        """Encode raw normalized image bytes to `self.dir / out_name` under this worker's own lock."""
        vis_encode_s = server_ns.get("VISION_ENCODE_S", 300.0)
        with self.lock:
            if self._ensure_dir() and self.alive():
                self.restart()
            if self.proc is None or self.proc.stdin is None:
                raise ValueError("the picture reader is not running")
            img = self.dir / img_name
            img.write_bytes(data)
            try:
                self.proc.stdin.write(f"ENC {img_name} {out_name}\n")
                self.proc.stdin.flush()
                try:
                    line = self._readline(vis_encode_s, "the image could not be read").strip()
                    if line.startswith("ERR cannot read the image"):
                        converted = self.normalize(data, force=True)
                        if converted != data:
                            img.write_bytes(converted)
                            self.proc.stdin.write(f"ENC {img_name} {out_name}\n")
                            self.proc.stdin.flush()
                            line = self._readline(vis_encode_s, "the image could not be read").strip()
                except RuntimeError as e:
                    self.stopped = True
                    raise ValueError(str(e)) from None
            finally:
                img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError(
                    "the image could not be read: "
                    + (line[4:] if line.startswith("ERR") else "the vision encoder stopped")
                )
            n_tokens = int(line.split()[1])
            self.warn_if_over_limit(n_tokens)
            return n_tokens

    Vision.__init__ = _agx_vision_init
    Vision.shutdown = _agx_vision_shutdown
    Vision.encode_bytes_to = _agx_vision_encode_bytes_to
    Vision._agx_vision_worker_ext = True


def _install_async_vision_encode(server_ns: dict[str, Any]) -> None:
    """Stage 1: Opt-in (`STRATA_VISION_ASYNC_ENCODE=1`) out-of-lock concurrent GPU encoding.

    When enabled on an alive non-elastic VisionPool / GPU reader, image encoding runs completely
    outside `Service.fifo` and `StrataEngine.ctl`, allowing 4-12+ concurrent `.png` uploads to
    encode in parallel across GPU vision workers while all 24 text slots decode without stalls.
    """
    Service = server_ns.get("Service")
    if Service is None or getattr(Service, "_agx_async_vision_installed", False):
        return

    orig_turn = Service._turn
    orig_prepare = Service._prepare
    orig_expand = Service.expand_image_tokens
    orig_tool_imgs = Service._note_unreadable_tool_images
    orig_vision_up = getattr(Service, "_vision_up", None)
    orig_idle_down = getattr(Service, "_vision_idle_down", None)

    @contextlib.contextmanager
    def _agx_turn(self, cancel=None):
        if getattr(_ASYNC_VISION_TLS, "bypass_turn", False):
            if cancel is not None and cancel.is_set():
                raise server_ns.get("ClientGone", RuntimeError)()
            yield
            return
        with orig_turn(self, cancel):
            yield

    def _agx_vision_up(self, *args, **kwargs):
        v = getattr(self, "vision", None)
        # Fast-path matching `server.py:6191`: alive or non-elastic readers need no spawn/vram call.
        if v is None or not getattr(v, "elastic", False) or (hasattr(v, "alive") and bool(v.alive())):
            return
        # Always serialize actual `_vision_up` fallbacks under `orig_turn`.
        if getattr(_ASYNC_VISION_TLS, "bypass_turn", False):
            prev = _ASYNC_VISION_TLS.bypass_turn
            _ASYNC_VISION_TLS.bypass_turn = False
            try:
                with orig_turn(self):
                    return orig_vision_up(self, *args, **kwargs)
            finally:
                _ASYNC_VISION_TLS.bypass_turn = prev
        return orig_vision_up(self, *args, **kwargs)

    def _agx_vision_idle_down(self, force: bool = False):
        with _ACTIVE_ENCODE_LOCK:
            if int(getattr(self, "_active_vision_encodes", 0) or 0) > 0:
                return "busy"
        return orig_idle_down(self, force=force)

    def _prepare_async_scope(svc, cancel=None) -> bool:
        if not vision_async_encode_enabled():
            return False
        v = getattr(svc, "vision", None)
        if v is None:
            return False
        # Bypass `self.fifo` ONLY for non-elastic (persistent) alive GPU vision pools/readers.
        if getattr(v, "elastic", False):
            return False
        return hasattr(v, "alive") and bool(v.alive())

    def _agx_prepare(self, messages, tools, kwargs, max_new, force, req, cancel, retained):
        bypass = _prepare_async_scope(self, cancel)
        prev = getattr(_ASYNC_VISION_TLS, "bypass_turn", False)
        if bypass:
            _inc_active_encodes(self)
            _ASYNC_VISION_TLS.bypass_turn = True
        try:
            return orig_prepare(self, messages, tools, kwargs, max_new, force, req, cancel, retained)
        finally:
            _ASYNC_VISION_TLS.bypass_turn = prev
            if bypass:
                _dec_active_encodes(self)

    def _agx_expand_image_tokens(self, images, ids, cancel=None, fetched=None, count_only=False):
        bypass = _prepare_async_scope(self, cancel)
        prev = getattr(_ASYNC_VISION_TLS, "bypass_turn", False)
        if bypass:
            _inc_active_encodes(self)
            _ASYNC_VISION_TLS.bypass_turn = True
        try:
            return orig_expand(self, images, ids, cancel=cancel, fetched=fetched, count_only=count_only)
        finally:
            _ASYNC_VISION_TLS.bypass_turn = prev
            if bypass:
                _dec_active_encodes(self)

    def _agx_note_unreadable_tool_images(self, messages, cancel=None, retained=None):
        had_tool_img = any(
            isinstance(m, dict)
            and m.get("role") == "tool"
            and isinstance(m.get("content"), list)
            and any(isinstance(it, dict) and it.get("type") == "image" for it in m["content"])
            for m in (messages or ())
        )
        bypass = had_tool_img and _prepare_async_scope(self, cancel)
        prev = getattr(_ASYNC_VISION_TLS, "bypass_turn", False)
        if bypass:
            _inc_active_encodes(self)
            _ASYNC_VISION_TLS.bypass_turn = True
        try:
            return orig_tool_imgs(self, messages, cancel=cancel, retained=retained)
        finally:
            _ASYNC_VISION_TLS.bypass_turn = prev
            if bypass:
                _dec_active_encodes(self)
            if had_tool_img and getattr(self, "vision", None) is not None:
                self.last_image_at = time.time()

    Service._turn = _agx_turn
    if orig_vision_up is not None:
        Service._vision_up = _agx_vision_up
    if orig_idle_down is not None:
        Service._vision_idle_down = _agx_vision_idle_down
    Service._prepare = _agx_prepare
    Service.expand_image_tokens = _agx_expand_image_tokens
    Service._note_unreadable_tool_images = _agx_note_unreadable_tool_images
    Service._agx_async_vision_installed = True


def install(server_ns: dict[str, Any]) -> None:
    global _SERVER_NS
    _SERVER_NS = server_ns
    server_ns["vision_pool_api"] = vision_pool_api
    server_ns["_pick_max_free_vram_gpu"] = pick_max_free_vram_gpu
    server_ns["_detect_visible_gpu_count"] = detect_visible_gpu_count
    server_ns["_resolve_vision_gpu_dev"] = resolve_vision_gpu_dev
    server_ns["apply_vision_lazy_env"] = apply_vision_lazy_env
    server_ns["_agx_create_vision"] = create_vision
    Vision = server_ns.get("Vision")
    if Vision is not None and not getattr(Vision, "_agx_pool_new_wrapped", False):
        orig_vision_new = Vision.__new__

        def _agx_vision_new(cls, *args, **kwargs):
            vcfg = args[0] if args else kwargs.get("cfg")
            if (
                isinstance(vcfg, dict)
                and isinstance(vcfg.get("cuda_devices"), list)
                and len(vcfg["cuda_devices"]) >= 2
                and vcfg.get("gpu") is True
            ):
                log = args[1] if len(args) > 1 else kwargs.get("log")
                env = args[2] if len(args) > 2 else kwargs.get("env")
                lazy = args[3] if len(args) > 3 else kwargs.get("lazy", False)
                return create_vision(cls, vcfg, {"backend": vcfg.get("_agx_backend")}, env or {}, bool(lazy), log)
            return orig_vision_new(cls)

        Vision.__new__ = _agx_vision_new
        Vision._agx_pool_new_wrapped = True
    _install_vision_worker_extensions(server_ns)
    _install_async_vision_encode(server_ns)
    from serve.agx import vision_batch_delta as _agx_vbd
    _agx_vbd.install(server_ns)
    _refresh_env_settings()
