"""Automatic Vision LoRA Bypass (`lora_scale=0.0`) and per-request `lora_scale` IPC integration."""
from __future__ import annotations

import contextvars
import math
import os
from typing import Any

from serve.frontend import IMAGE_PARTS, VISION_TAGS, images_of

VISION_START = "<|vision_start|>"
IMAGE_PAD = "<|image_pad|>"
VIDEO_PAD = "<|video_pad|>"

VISION_ZERO_DRAIN_MODES = ("off", "keep_lora", "prefill_only", "fast_d2d")

# Per-task/thread fallback when `cancel` is None or does not allow attribute assignment.
_AGX_HAS_VISION_CV: contextvars.ContextVar[bool] = contextvars.ContextVar("strata_agx_has_vision", default=False)


def vision_zero_drain_mode(env: dict[str, str] | None = None) -> str:
    """Parse opt-in `STRATA_VISION_ZERO_DRAIN_LORA` mode (default `'off'`).

    Supported values:
      - `'off'` (default): drain active coding slots and run exclusive solo `GENI` on scale mismatch.
      - `'keep_lora'`: keep configured trunk `lora_scale` (via `STRATA_VISION_LORA_SCALE` or engine default)
        on vision turns so multimodal requests admit via `BGENI` with 0 ms swap and 0 slot drain.
      - `'prefill_only'`: admit multimodal requests via `BGENI` with `lora_scale=0.0` during vision prefill
        only (pausing only the current pipeline step, never draining coding slots), then restore default scale
        before concurrent 24-slot decode resumes.
      - `'fast_d2d'`: same zero-drain `BGENI` prefill conditioning as `'prefill_only'` paired with GPU-resident
        dual-slab D2D weight swapping (`< 1.5 ms` swap on stage GPUs with VRAM headroom).
    """
    src = os.environ if env is None else env
    raw = (src.get("STRATA_VISION_ZERO_DRAIN_LORA") or "").strip().lower()
    if raw in ("keep_lora", "prefill_only", "fast_d2d"):
        return raw
    return "off"


def vision_lora_scale_override(
    default_scale: float | None = None,
    env: dict[str, str] | None = None,
) -> float | None:
    """Return configured opt-in vision `lora_scale` override, or `None` to preserve automatic `0.0` bypass."""
    src = os.environ if env is None else env
    raw = src.get("STRATA_VISION_LORA_SCALE")
    if raw is not None and str(raw).strip() != "":
        try:
            return validate_lora_scale(float(str(raw).strip()))
        except ValueError:
            pass
    if vision_zero_drain_mode(env=src) == "keep_lora" and default_scale is not None:
        return validate_lora_scale(default_scale)
    return None


def validate_lora_scale(value: Any) -> float:
    """Validate an explicit or resolved `lora_scale` value (finite float >= 0.0)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"lora_scale={value!r}: expected a finite non-negative number")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"lora_scale={value!r}: expected a finite non-negative number")
    return val


def parse_default_lora_scale(
    cfg: dict | None = None,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> float | None:
    """Extract configured default LoRA scale (`--lora FILE[:SCALE]` / `STRATA_LORA_SCALE` / `cfg['lora_scale']`).

    Returns `None` when no LoRA is configured unless `STRATA_LORA_SCALE` / `cfg['lora_scale']` is set.
    """
    src_env = os.environ if env is None else env
    raw_env = src_env.get("STRATA_LORA_SCALE")
    if raw_env is not None and str(raw_env).strip() != "":
        return validate_lora_scale(float(str(raw_env).strip()))
    if isinstance(cfg, dict):
        if cfg.get("lora_scale") is not None:
            return validate_lora_scale(cfg["lora_scale"])
        if args is None:
            raw_args = cfg.get("args")
            if isinstance(raw_args, list):
                args = [str(a) for a in raw_args]
    if args:
        for i, a in enumerate(args):
            spec = None
            if a == "--lora" and i + 1 < len(args):
                spec = str(args[i + 1])
            elif isinstance(a, str) and a.startswith("--lora="):
                spec = a.split("=", 1)[1]
            if spec:
                # Handle Windows drive letters (C:\path\to\lora.safetensors:0.5) cleanly.
                _, sep, tail = spec.rpartition(":")
                if sep and tail and not tail.startswith(("\\", "/")):
                    try:
                        return validate_lora_scale(float(tail))
                    except ValueError:
                        pass
                return 0.5
    return None


def detect_vision_in_messages(messages: list[dict] | None) -> bool:
    """True when ANY message (current turn or prior history) contains multimodal image parts."""
    if not messages:
        return False
    if images_of(messages):
        return True
    for m in messages:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype in IMAGE_PARTS or "image_url" in part or "input_image" in part:
                    return True
                if ptype == "image":
                    return True
        elif isinstance(content, str):
            if any(tag in content for tag in (VISION_START, IMAGE_PAD, VIDEO_PAD)):
                return True
    return False


def _vision_special_token_ids(tok: Any) -> set[int]:
    if tok is None or not hasattr(tok, "encode"):
        return set()
    cached = getattr(tok, "_agx_vision_special_ids", None)
    if cached is not None:
        return cached
    out: set[int] = set()
    for tag in (VISION_START, IMAGE_PAD, VIDEO_PAD):
        try:
            sp = tok.encode(tag, parse_special=True)
            pl = tok.encode(tag, parse_special=False)
            if len(sp) == 1 and sp != pl:
                out.add(int(sp[0]))
        except Exception:
            continue
    try:
        setattr(tok, "_agx_vision_special_ids", out)
    except Exception:
        pass
    return out


def detect_vision_in_tokens(ids: Any, tok: Any = None) -> bool:
    """True when prompt token IDs contain any vision special token (`<|vision_start|>`, `<|image_pad|>`, `<|video_pad|>`)."""
    if not ids:
        return False
    v_ids = _vision_special_token_ids(tok)
    if not v_ids:
        return False
    return any(int(t) in v_ids for t in ids)


def has_vision_context(
    *,
    messages: list[dict] | None = None,
    ids: Any = None,
    tok: Any = None,
    embeddings: Any = None,
) -> bool:
    """Detect whether the request carries multimodal images, vision tokens, or image embeddings."""
    if embeddings:
        return True
    if detect_vision_in_messages(messages):
        return True
    if detect_vision_in_tokens(ids, tok):
        return True
    return False


def resolve_request_lora_scale(
    req: dict | None,
    *,
    messages: list[dict] | None = None,
    ids: Any = None,
    tok: Any = None,
    embeddings: Any = None,
    default_scale: float | None = None,
) -> float | None:
    """Resolve effective per-request `lora_scale`.

    Precedence:
      1. Explicit caller `"lora_scale"` in `req` (validated finite >= 0.0).
      2. Automatic vision bypass (`0.0`) whenever multimodal image parts, vision tokens, or embeddings exist.
      3. Configured default scale (e.g. `0.5` when LoRA is active, restoring scale on text-only turns), else `None`.
    """
    if isinstance(req, dict) and req.get("lora_scale") is not None:
        return validate_lora_scale(req["lora_scale"])
    if has_vision_context(messages=messages, ids=ids, tok=tok, embeddings=embeddings):
        ovr = vision_lora_scale_override(default_scale=default_scale)
        return ovr if ovr is not None else 0.0
    if default_scale is not None:
        return validate_lora_scale(default_scale)
    return None


def apply_vision_lora_bypass(
    req: dict | None,
    *,
    messages: list[dict] | None = None,
    ids: Any = None,
    tok: Any = None,
    embeddings: Any = None,
    default_scale: float | None = 0.5,
) -> dict:
    """Return a copy of `req` (or `{}`) with resolved `lora_scale` applied when applicable."""
    out = dict(req or {})
    resolved = resolve_request_lora_scale(
        out,
        messages=messages,
        ids=ids,
        tok=tok,
        embeddings=embeddings,
        default_scale=default_scale,
    )
    if resolved is not None:
        out["lora_scale"] = resolved
    return out


def default_lora_scale_of(engine: Any) -> float | None:
    """Resolve the engine's already-active default `lora_scale`, or `None` if no LoRA is configured."""
    default_scale = getattr(engine, "_agx_lora_default_scale", None)
    if default_scale is None:
        spawn = getattr(engine, "spawn", None)
        s_args = spawn[1] if (isinstance(spawn, tuple) and len(spawn) > 1 and isinstance(spawn[1], list)) else None
        s_env = spawn[4] if (isinstance(spawn, tuple) and len(spawn) > 4 and isinstance(spawn[4], dict)) else None
        try:
            default_scale = parse_default_lora_scale(args=s_args, env=s_env)
        except ValueError:
            default_scale = None
    return default_scale


def strip_default_lora_scale_for_wire(engine: Any, sampling: dict | None, *, embeddings: Any = None) -> dict:
    """Return a copy of `sampling` omitting redundant `lora_scale` when it matches the active engine default.

    Keeps `lora_scale=` on the wire strictly for:
      1. Non-default overrides (e.g. vision bypass `0.0` or explicit caller overrides), AND
      2. Vision requests (`embeddings` present), so the C++ engine's raw-GENI/BGENI safety net never
         forces `0.0` when `STRATA_VISION_ZERO_DRAIN_LORA=keep_lora` intentionally keeps default scale.
    """
    out = dict(sampling or {})
    if out.get("lora_scale") is None or embeddings:
        return out
    default_scale = default_lora_scale_of(engine)
    if default_scale is None:
        return out
    try:
        if abs(float(validate_lora_scale(out["lora_scale"])) - float(default_scale)) <= 1e-6:
            out.pop("lora_scale", None)
    except ValueError:
        pass
    return out


def needs_exclusive_lora_solo(
    engine: Any,
    sampling: dict | None,
    embeddings: Any = None,
) -> bool:
    """True when a request needs a drained, exclusive-solo `GEN`/`GENI` turn to swap LoRA weights safely.

    Whenever a default LoRA scale is configured on the engine and a request resolves to a different
    `lora_scale` (for example vision auto-bypass `0.0` vs text default `0.5`, or an explicit caller
    override), concurrent batch slots must drain first UNLESS opt-in `STRATA_VISION_ZERO_DRAIN_LORA`
    (`keep_lora`, `prefill_only`, or `fast_d2d`) handles the vision turn safely via `BGENI`.
    """
    default_scale = default_lora_scale_of(engine)
    if default_scale is None:
        return False
    mode = vision_zero_drain_mode()
    if isinstance(sampling, dict) and sampling.get("lora_scale") is not None:
        try:
            req_scale = float(validate_lora_scale(sampling["lora_scale"]))
        except ValueError:
            return True
        if abs(req_scale - float(default_scale)) <= 1e-6:
            return False
        if embeddings and mode in ("prefill_only", "fast_d2d"):
            return False
        return True
    if embeddings:
        ovr = vision_lora_scale_override(default_scale=default_scale)
        eff = ovr if ovr is not None else 0.0
        if abs(float(eff) - float(default_scale)) <= 1e-6:
            return False
        if mode in ("prefill_only", "fast_d2d"):
            return False
        return True
    return False


_SERVER_NS: dict[str, Any] = {}


def _refresh_env_settings(cfg: dict[str, Any] | None = None) -> None:
    """Sync LoRA / vision zero-drain settings into server namespace after `cfg['env']` propagation."""
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k in ("STRATA_VISION_ZERO_DRAIN_LORA", "STRATA_VISION_LORA_SCALE", "STRATA_LORA_SCALE"):
            if k in cfg["env"] and cfg["env"][k] is not None:
                os.environ.setdefault(k, str(cfg["env"][k]))
    _SERVER_NS["VISION_ZERO_DRAIN_LORA"] = vision_zero_drain_mode()
    _SERVER_NS["VISION_LORA_SCALE"] = vision_lora_scale_override()


def install(server_ns: dict[str, Any]) -> None:
    """Wire automatic Vision LoRA bypass into Service and `lora_scale=` serialization into StrataEngine."""
    global _SERVER_NS
    _SERVER_NS = server_ns
    _refresh_env_settings()
    StrataEngine = server_ns["StrataEngine"]
    Service = server_ns["Service"]

    orig_sampling_keys = StrataEngine.sampling_keys

    @staticmethod
    def _agx_sampling_keys(
        sampling: dict,
        *,
        hy4: bool = False,
        inkling: bool = False,
        ling32: bool = False,
        split: bool = False,
        nemochonk: bool = False,
        muse: bool = False,
    ) -> str:
        keys = orig_sampling_keys(
            sampling,
            hy4=hy4,
            inkling=inkling,
            ling32=ling32,
            split=split,
            nemochonk=nemochonk,
            muse=muse,
        )
        if not (hy4 or inkling or ling32 or nemochonk or muse or split) and isinstance(sampling, dict):
            ls = sampling.get("lora_scale")
            if ls is not None:
                val = validate_lora_scale(ls)
                keys += f" lora_scale={val!r}"
        return keys

    StrataEngine.sampling_keys = _agx_sampling_keys

    orig_service_init = Service.__init__

    def _agx_service_init(self, *args, **kwargs):
        orig_service_init(self, *args, **kwargs)
        eng_spawn = getattr(self.engine, "spawn", None)
        eng_args = eng_spawn[1] if (isinstance(eng_spawn, tuple) and len(eng_spawn) > 1 and isinstance(eng_spawn[1], list)) else None
        eng_env = eng_spawn[4] if (isinstance(eng_spawn, tuple) and len(eng_spawn) > 4 and isinstance(eng_spawn[4], dict)) else None
        self.lora_default_scale = parse_default_lora_scale(args=eng_args, env=eng_env)
        if self.engine is not None:
            try:
                self.engine._agx_lora_default_scale = self.lora_default_scale
            except AttributeError:
                pass

    Service.__init__ = _agx_service_init

    orig_prepare = Service._prepare

    def _agx_prepare(self, messages, tools, kwargs, max_new, force, req, cancel, retained):
        ids, thinking, eff_max_new = orig_prepare(self, messages, tools, kwargs, max_new, force, req, cancel, retained)
        emb = (
            getattr(self.embeddings, "path", None)
            or getattr(self.embeddings, "hy4", None)
            or getattr(self.embeddings, "inkling", None)
        )
        vis_flag = has_vision_context(
            messages=messages,
            ids=ids,
            tok=getattr(self, "tok", None),
            embeddings=emb,
        )
        if cancel is not None:
            try:
                setattr(cancel, "_agx_has_vision", vis_flag)
                _AGX_HAS_VISION_CV.set(False)
                return ids, thinking, eff_max_new
            except (AttributeError, TypeError):
                pass
        _AGX_HAS_VISION_CV.set(vis_flag)
        return ids, thinking, eff_max_new

    Service._prepare = _agx_prepare

    orig_run = Service._run

    def _agx_run(
        self,
        ids,
        thinking,
        tools,
        max_new,
        sampling,
        cancel,
        force=None,
        declared_only=False,
        deferred=False,
        *,
        raw=False,
    ):
        prep_has_vis: bool | None = None
        if cancel is not None:
            marker = getattr(cancel, "_agx_has_vision", None)
            if marker is not None:
                prep_has_vis = bool(marker)
                try:
                    delattr(cancel, "_agx_has_vision")
                except (AttributeError, TypeError):
                    try:
                        setattr(cancel, "_agx_has_vision", None)
                    except (AttributeError, TypeError):
                        pass
        if prep_has_vis is None:
            prep_has_vis = bool(_AGX_HAS_VISION_CV.get())
        _AGX_HAS_VISION_CV.set(False)
        emb_active = bool(
            getattr(self.embeddings, "path", None)
            or getattr(self.embeddings, "hy4", None)
            or getattr(self.embeddings, "inkling", None)
        )
        eff_sampling = sampling
        explicit = sampling.get("lora_scale") if isinstance(sampling, dict) else None
        default_scale = getattr(self, "lora_default_scale", None)
        has_vis = prep_has_vis or emb_active or detect_vision_in_tokens(ids, getattr(self, "tok", None))
        if explicit is not None:
            val = validate_lora_scale(explicit)
            if isinstance(sampling, dict) and val != explicit:
                eff_sampling = {**sampling, "lora_scale": val}
        elif has_vis:
            vis_ovr = vision_lora_scale_override(default_scale=default_scale)
            eff_scale = vis_ovr if vis_ovr is not None else 0.0
            eff_sampling = {**(sampling or {}), "lora_scale": eff_scale}
        elif default_scale is not None:
            eff_sampling = {**(sampling or {}), "lora_scale": validate_lora_scale(default_scale)}
        return orig_run(
            self,
            ids,
            thinking,
            tools,
            max_new,
            eff_sampling,
            cancel,
            force=force,
            declared_only=declared_only,
            deferred=deferred,
            raw=raw,
        )

    Service._run = _agx_run
