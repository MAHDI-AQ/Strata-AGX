"""AGX env-config helpers: DeepSeek slot defaults, batch telemetry, and LoRA env."""
from __future__ import annotations

import os
from serve.agx.lora_api import apply_lora_env

DS41_SLOT_KEEP_DEFAULT = "1"
DS41_SLOT_GB_DEFAULT = "2"


def deepseek_slot_env(env: dict, cfg: dict) -> None:
    """Default DeepSeek 4.1 slot keep/folder settings unless explicitly set."""
    if not isinstance(cfg, dict):
        return
    if str(cfg.get("family") or "").lower().startswith("deepseek"):
        env.setdefault("STRATA_DS4_SLOT_KEEP", DS41_SLOT_KEEP_DEFAULT)
        env.setdefault("STRATA_DS4_SLOT_GB", DS41_SLOT_GB_DEFAULT)


def configure_agx_child_env(env: dict, cfg: dict) -> dict:
    """Apply opt-in AGX child-process env hooks (static LoRA, DeepSeek slot defaults)."""
    deepseek_slot_env(env, cfg)
    apply_lora_env(env, cfg)
    return env


def read_int_env(name: str, default: int, *, lo: int | None = None, hi: int | None = None) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    if lo is not None:
        val = max(lo, val)
    if hi is not None:
        val = min(hi, val)
    return val
