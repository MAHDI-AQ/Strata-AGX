"""serve/agx/vision_tex_dma.py - Opt-in NVDEC/nvJPEG + TEX Hardware Vision & DMA CE Env Sidecar.

Strictly opt-in (`default=0`):
  * `STRATA_VISION_TEX_HW=1`: Propagates fixed-function `TEX` (`cudaTextureObject_t`,
    `cudaReadModeNormalizedFloat`, `cudaFilterModePoint`, `cudaAddressModeBorder`) + optional
    `dlopen` `nvJPEG` zero-SM 1440p patch pre-processing into `cfg['vision']['env']`.
    Value `2` enables optional linear TEX resize when `STRATA_VISION_ZERO_DOWNSCALE=0`.
  * `STRATA_VISION_DMA_CE=1` / `STRATA_VISION_DMA_CE_MIN_KIB` (clamped `16..4096`, default `64`):
    Propagates dedicated Hardware DMA Copy Engine async stream routing into engine/vision env.

Leaves upstream `terminal/serve/server.py` untouched (hooks via `vision_lazy.py`).
"""
from __future__ import annotations

import os
from typing import Any

_DMA_CE_MIN_KIB_LO = 16
_DMA_CE_MIN_KIB_HI = 4096
_DMA_CE_MIN_KIB_DEFAULT = 64


def _env_lookup(
    name: str,
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> str | None:
    if env is not None:
        raw = env.get(name)
        if raw is not None:
            return raw
        if isinstance(cfg_env, dict) and cfg_env.get(name) is not None:
            return str(cfg_env[name])
        return None
    if isinstance(cfg_env, dict) and name in cfg_env and cfg_env[name] is not None:
        return str(cfg_env[name])
    return os.environ.get(name)


def vision_tex_hw_mode(
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> int:
    """Return `STRATA_VISION_TEX_HW` mode (`0`=off, `1`=point TEX + nvJPEG, `2`=point 1:1 + linear resize)."""
    raw = _env_lookup("STRATA_VISION_TEX_HW", env=env, cfg_env=cfg_env)
    if raw is None:
        return 0
    s = str(raw).strip().lower()
    if s in ("", "0", "false", "off", "no"):
        return 0
    if s in ("2", "linear"):
        return 2
    if s in ("1", "true", "on", "yes", "point"):
        return 1
    return 0


def vision_tex_hw_enabled(
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> bool:
    """Opt-in (`default=0`): enable NVDEC/nvJPEG + TEX fixed-function patch pre-processor."""
    return vision_tex_hw_mode(env=env, cfg_env=cfg_env) >= 1


_WARNED_VISION_ALIASES: set[str] = set()


def _env_alias_lookup(
    canonical: str,
    legacy: str,
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> str | None:
    """Dual-read helper: canonical name takes strict precedence over 1-release legacy alias."""
    raw = _env_lookup(canonical, env=env, cfg_env=cfg_env)
    if raw is not None and str(raw).strip() != "":
        return raw
    leg = _env_lookup(legacy, env=env, cfg_env=cfg_env)
    if leg is not None and str(leg).strip() != "":
        key = f"{legacy}>{canonical}"
        if key not in _WARNED_VISION_ALIASES:
            _WARNED_VISION_ALIASES.add(key)
            import sys as _sys
            print(
                f"[strata-agx] deprecated env: {legacy} -> use {canonical} (1-release compatibility alias)",
                file=_sys.stderr,
            )
    return leg


def dma_ce_enabled(
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> bool:
    """Opt-in (`default=0`): enable dedicated Hardware DMA Copy Engine async stream routing."""
    raw = _env_alias_lookup("STRATA_VISION_DMA_CE", "STRATA_VULCAN_DMA_CE", env=env, cfg_env=cfg_env)
    if raw is None:
        return False
    return str(raw).strip().lower() in ("1", "true", "on", "yes")


def dma_ce_min_kib(
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> int:
    """Parse `STRATA_VISION_DMA_CE_MIN_KIB` (legacy alias `STRATA_VULCAN_DMA_CE_MIN_KIB`) clamped to [16, 4096]."""
    raw = _env_alias_lookup("STRATA_VISION_DMA_CE_MIN_KIB", "STRATA_VULCAN_DMA_CE_MIN_KIB", env=env, cfg_env=cfg_env)
    if raw is None or not str(raw).strip():
        return _DMA_CE_MIN_KIB_DEFAULT
    try:
        val = int(str(raw).strip())
    except ValueError:
        return _DMA_CE_MIN_KIB_DEFAULT
    return max(_DMA_CE_MIN_KIB_LO, min(_DMA_CE_MIN_KIB_HI, val))


def propagate_vision_tex_hw_env(
    nv: dict[str, Any],
    *,
    env: dict[str, str] | None = None,
    cfg_env: dict[str, Any] | None = None,
) -> bool:
    """Propagate opt-in `STRATA_VISION_TEX_HW` (and DMA CE settings) into `cfg['vision']['env']`.

    Preserves `nv` untouched (returning False) when all opt-in flags are disabled (`default=0`).
    """
    mode = vision_tex_hw_mode(env=env, cfg_env=cfg_env)
    dma_on = dma_ce_enabled(env=env, cfg_env=cfg_env)
    if mode == 0 and not dma_on:
        return False

    v_env = dict(nv.get("env") or {})
    changed = False

    if mode >= 1 and "STRATA_VISION_TEX_HW" not in v_env:
        v_env["STRATA_VISION_TEX_HW"] = str(mode)
        changed = True
    if dma_on:
        if "STRATA_VISION_DMA_CE" not in v_env:
            v_env["STRATA_VISION_DMA_CE"] = "1"
            changed = True
        min_kib_raw = _env_alias_lookup("STRATA_VISION_DMA_CE_MIN_KIB", "STRATA_VULCAN_DMA_CE_MIN_KIB", env=env, cfg_env=cfg_env)
        if min_kib_raw is not None and str(min_kib_raw).strip() and "STRATA_VISION_DMA_CE_MIN_KIB" not in v_env:
            v_env["STRATA_VISION_DMA_CE_MIN_KIB"] = str(dma_ce_min_kib(env=env, cfg_env=cfg_env))
            changed = True

    if changed:
        nv["env"] = v_env
    return changed


def install(server_ns: dict[str, Any]) -> None:
    """Expose Hardware TEX/DMA helpers on `serve.server` namespace without adding server.py hunks."""
    server_ns["vision_tex_hw_mode"] = vision_tex_hw_mode
    server_ns["vision_tex_hw_enabled"] = vision_tex_hw_enabled
    server_ns["dma_ce_enabled"] = dma_ce_enabled
    server_ns["dma_ce_min_kib"] = dma_ce_min_kib
    server_ns["propagate_vision_tex_hw_env"] = propagate_vision_tex_hw_env
