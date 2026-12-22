"""AGX lazy Vision sidecar & multi-GPU VisionPool config helpers."""
from __future__ import annotations

import os
import subprocess

from serve import qwen4_kind
from serve import vision as vision_pool_api


def _pick_max_free_vram_gpu(visible_raw: str | None = None) -> int | None:
    """Query nvidia-smi for the CUDA device index with the highest free VRAM (MiB), respecting CUDA_VISIBLE_DEVICES."""
    cvd_raw = os.environ.get("CUDA_VISIBLE_DEVICES") if visible_raw is None else visible_raw
    visible_tokens: list[str] | None = None
    need_uuid = False
    if cvd_raw is not None:
        s = cvd_raw.strip()
        if not s or s.lower() == "nodevfiles" or s == "-1":
            return None
        visible_tokens = [tok.strip() for tok in s.split(",") if tok.strip()]
        if not visible_tokens:
            return None
        for tok in visible_tokens:
            if not tok.isdigit():
                need_uuid = True
                break
    query = "index,uuid,memory.free" if need_uuid else "index,memory.free"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        )
    except Exception:  # noqa: BLE001 - optional host probe
        return None
    by_phys: dict[int, int] = {}
    by_uuid: dict[str, int] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if need_uuid:
            if len(parts) < 3:
                continue
            try:
                idx = int(parts[0])
                uuid = parts[1]
                free_mib = int(float(parts[2]))
            except ValueError:
                continue
            if idx >= 0:
                by_phys[idx] = free_mib
                if uuid:
                    by_uuid[uuid] = free_mib
        else:
            if len(parts) < 2:
                continue
            try:
                idx = int(parts[0])
                free_mib = int(float(parts[1]))
            except ValueError:
                continue
            if idx >= 0:
                by_phys[idx] = free_mib
    best_dev: int | None = None
    best_free = -1
    if visible_tokens is None:
        for idx, free_mib in by_phys.items():
            if free_mib > best_free:
                best_free = free_mib
                best_dev = idx
        return best_dev
    for logical_idx, tok in enumerate(visible_tokens):
        free_mib: int | None = None
        if tok.isdigit():
            free_mib = by_phys.get(int(tok))
        else:
            free_mib = by_uuid.get(tok)
            if free_mib is None:
                for u, fm in by_uuid.items():
                    if u.startswith(tok):
                        free_mib = fm
                        break
        if free_mib is not None and free_mib > best_free:
            best_free = free_mib
            best_dev = logical_idx
    return best_dev


def _detect_visible_gpu_count(cfg: dict, visible_raw: str | None) -> int | None:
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
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        )
        idxs = [line.strip() for line in out.splitlines() if line.strip().isdigit()]
        if idxs:
            return len(idxs)
    except Exception:  # noqa: BLE001 - optional host probe
        pass
    return None


def _resolve_vision_gpu_dev(raw: str | None, *, visible_raw: str | None = None) -> int | None:
    """Parse STRATA_VISION_GPU_DEV: non-negative GPU index, or 'auto'/'max_free' to pick max-free-VRAM GPU."""
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    if s.lower() in ("auto", "max_free"):
        return _pick_max_free_vram_gpu(visible_raw=visible_raw)
    try:
        dev = int(s)
    except ValueError:
        return None
    return dev if dev >= 0 else None


def apply_vision_lazy_env(cfg: dict) -> dict:
    """Opt-in (default OFF): STRATA_VISION_LAZY=1 makes the image reader elastic with a long idle."""
    cfg_env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}

    def _vis_env(name: str, default: str | None = None) -> str | None:
        if name in os.environ:
            return os.environ.get(name)
        if name in cfg_env and cfg_env[name] is not None:
            return str(cfg_env[name])
        return default

    visible_raw = _vis_env("CUDA_VISIBLE_DEVICES")
    gpu_devs = vision_pool_api.parse_vision_gpu_devs(_vis_env("STRATA_VISION_GPU_DEVS"), visible_raw=visible_raw)
    gpu_dev = _resolve_vision_gpu_dev(_vis_env("STRATA_VISION_GPU_DEV"), visible_raw=visible_raw)
    n_gpus = None
    if _vis_env("STRATA_VISION_LAZY") != "1":
        if isinstance(cfg.get("vision"), dict) and cfg["vision"].get("gpu") is True:
            nv_off = dict(cfg["vision"])
            if len(gpu_devs) >= 2:
                nv_off["cuda_devices"] = gpu_devs
                cfg["vision"] = nv_off
            elif len(gpu_devs) == 1:
                nv_off["cuda_device"] = gpu_devs[0]
                cfg["vision"] = nv_off
            elif gpu_dev is not None:
                n_gpus = _detect_visible_gpu_count(cfg, visible_raw)
                if n_gpus is not None and n_gpus > 0 and gpu_dev >= n_gpus:
                    gpu_dev = 0
                nv_off["cuda_device"] = gpu_dev
                cfg["vision"] = nv_off
            elif isinstance(nv_off.get("cuda_device"), str) and nv_off["cuda_device"].strip().lower() in ("auto", "max_free"):
                nv_off.pop("cuda_device", None)
                cfg["vision"] = nv_off
        return cfg
    try:
        idle = float(_vis_env("STRATA_VISION_IDLE_S", "300.0"))
    except (TypeError, ValueError):
        idle = 300.0
    v = cfg.get("vision") or {}
    nv = {**v, "elastic": True, "elastic_idle_s": idle}
    if nv.get("gpu") is True:
        n_gpus = _detect_visible_gpu_count(cfg, visible_raw)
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
    cfg["vision"] = nv
    return cfg


def apply_vision_env_overrides(cfg: dict, env: dict, out: dict, *, gpu_dev_override: int | None = None) -> dict:
    """Apply AGX CUDA device pin / CUDA_DEVICE_ORDER overrides for Vision sidecar."""
    v = cfg.get("vision") or {}
    if v.get("gpu") is True:
        dev = gpu_dev_override if gpu_dev_override is not None else v.get("cuda_device")
        if dev is not None and not isinstance(dev, bool):
            try:
                dev_int = int(dev)
                if dev_int >= 0:
                    out["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                    out["CUDA_VISIBLE_DEVICES"] = str(dev_int)
            except (TypeError, ValueError):
                pass
    return out
