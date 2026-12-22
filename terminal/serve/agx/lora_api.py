"""AGX static LoRA serving/config extension hooks (default OFF)."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AgxLoraConfig:
    path: str = ""
    scale: float = 1.0
    enabled: bool = False


def read_lora_config(cfg: dict | None = None) -> AgxLoraConfig:
    """Read opt-in static LoRA settings from env or config without altering default serving."""
    env_path = (os.environ.get("STRATA_LORA_PATH") or "").strip()
    cfg_path = ""
    cfg_scale = 1.0
    if isinstance(cfg, dict):
        lora = cfg.get("lora")
        if isinstance(lora, dict):
            cfg_path = str(lora.get("path") or "").strip()
            try:
                cfg_scale = float(lora.get("scale", 1.0))
            except (TypeError, ValueError):
                cfg_scale = 1.0
    path = env_path or cfg_path
    if "STRATA_LORA_SCALE" in os.environ:
        try:
            cfg_scale = float(os.environ["STRATA_LORA_SCALE"])
        except (TypeError, ValueError):
            pass
    return AgxLoraConfig(path=path, scale=cfg_scale, enabled=bool(path))


def apply_lora_env(env: dict, cfg: dict | None = None) -> dict:
    """Propagate opt-in static LoRA env vars into child engine env when configured."""
    lc = read_lora_config(cfg)
    if lc.enabled:
        env.setdefault("STRATA_LORA_PATH", lc.path)
        env.setdefault("STRATA_LORA_SCALE", str(lc.scale))
    return env
