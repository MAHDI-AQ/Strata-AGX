"""Strata-AGX Python Serving Sidecar (`serve.agx`).

Installs all AGX serving extensions (`ipc_zerocopy`, `jinja_fast`, `sse_fast`,
`vision_lazy`, `lora_api`, `prefix_cache`, `nvme_tier`, `badmit`) cleanly onto
`serve.server` via `install_agx_extensions(globals())` while keeping upstream
`terminal/serve/server.py` at <= 4 surgical hooks (<= 5 lines each).
"""
from __future__ import annotations

import os
from typing import Any

from serve.agx import (
    badmit,
    cache_warm,
    chbl_router,
    gil_perf,
    gpustack_chbl_asgi,
    ipc_zerocopy,
    jinja_fast,
    lora_api,
    nvme_tier,
    prediction_shadow,
    prefix_cache,
    shm_grammar_mask,
    sse_fast,
    think_tool_guard,
    tok_fast_marked,
    tool_schema_shadow,
    vision_batch_delta,
    vision_lazy,
    vision_libspng,
    vision_shm_ipc,
    vision_stream_prefill,
    vram_canary_idle,
    vulcan_vision_tex,
)

_INSTALLED_ATTR = "_agx_extensions_installed"
_SERVER_NS: dict[str, Any] | None = None
_BANNER_LOCK = __import__("threading").Lock()
_EMITTED_FLAG_BANNERS: set[str] = set()
_PY_BANNER_FLAGS = (
    "STRATA_ADMIT_COHORT_AUTO_WIDTH",
    "STRATA_ASGI_ZERO_PARSE_ROUTE",
    "STRATA_CHBL_VISION_FAST_TIER",
    "STRATA_HTTP_KEEPALIVE_11",
)


def _emit_flag_banner_once(flag_name: str) -> bool:
    """Emit one-shot `[strata-agx] <flag_name>=1 active` stderr banner (once per process)."""
    with _BANNER_LOCK:
        if flag_name in _EMITTED_FLAG_BANNERS:
            return False
        _EMITTED_FLAG_BANNERS.add(flag_name)
    try:
        import sys
        sys.stderr.write(f"[strata-agx] {flag_name}=1 active\n")
        sys.stderr.flush()
    except Exception:
        pass
    return True
_ENV_MODULES = (
    ipc_zerocopy,
    jinja_fast,
    sse_fast,
    gil_perf,
    vision_lazy,
    vision_libspng,
    vision_shm_ipc,
    vision_stream_prefill,
    lora_api,
    chbl_router,
    gpustack_chbl_asgi,
    prediction_shadow,
    prefix_cache,
    nvme_tier,
    badmit,
    cache_warm,
    shm_grammar_mask,
    think_tool_guard,
    tok_fast_marked,
    tool_schema_shadow,
    vision_batch_delta,
    vram_canary_idle,
    vulcan_vision_tex,
)


def _timeout_env_val(name: str, default: float) -> float | None:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        v = float(raw)
    except ValueError:
        return default
    return None if v <= 0 else v


def _refresh_server_globals(cfg: dict[str, Any] | None = None) -> None:
    """Refresh frozen import-time globals in `serve.server` and `serve.server_parts/*` from `os.environ`."""
    ns = _SERVER_NS
    if ns is None:
        return

    # Stream write timeout (server.py:528)
    raw_swt = os.environ.get("STRATA_STREAM_WRITE_TIMEOUT_S")
    if raw_swt is not None and str(raw_swt).strip() != "":
        try:
            ns["STREAM_WRITE_TIMEOUT_S"] = float(raw_swt or 0)
        except ValueError:
            pass
    else:
        ns["STREAM_WRITE_TIMEOUT_S"] = 60.0

    # Timeout globals (server.py:543-603)
    ns["ENGINE_STALL_S"] = _timeout_env_val("STRATA_ENGINE_STALL_S", 90.0)
    ns["VISION_READY_S"] = _timeout_env_val("STRATA_VISION_READY_S", 300.0)
    ns["VISION_ENCODE_S"] = _timeout_env_val("STRATA_VISION_ENCODE_S", 300.0)
    ns["ENGINE_READY_S"] = _timeout_env_val("STRATA_ENGINE_READY_S", 900.0)
    ns["PEER_STALL_S"] = _timeout_env_val("STRATA_PEER_STALL_S", 120.0)

    # Start retries (server.py:644)
    raw_sr = os.environ.get("STRATA_START_RETRIES")
    if raw_sr is not None and str(raw_sr).strip() != "":
        try:
            ns["START_RETRIES"] = max(0, int(raw_sr or 0))
        except ValueError:
            pass
    else:
        ns["START_RETRIES"] = 3

    # Engine shutdown wait overrides (only overwrite when explicitly configured in env)
    for env_k, ns_k in (
        ("STRATA_ENGINE_QUIT_WAIT_S", "ENGINE_QUIT_WAIT_S"),
        ("STRATA_ENGINE_TERM_WAIT_S", "ENGINE_TERM_WAIT_S"),
        ("STRATA_ENGINE_KILL_WAIT_S", "ENGINE_KILL_WAIT_S"),
    ):
        raw_w = os.environ.get(env_k)
        if raw_w is not None and str(raw_w).strip() != "":
            try:
                ns[ns_k] = max(1, int(raw_w))
            except ValueError:
                pass

    # PAR_COUNTERS (server_parts/base.py:315 + server.py:111)
    par_counters = os.environ.get("STRATA_PAR_COUNTERS") == "1"
    ns["PAR_COUNTERS"] = par_counters
    try:
        from serve.server_parts import base as _srv_base
        _srv_base.PAR_COUNTERS = par_counters
    except Exception:
        pass

    # _BTRACE (server_parts/engines.py:438 + server.py:230)
    btrace_on = bool(os.environ.get("STRATA_BATCH_TRACE"))
    ns["_BTRACE"] = btrace_on
    try:
        from serve.server_parts import engines as _srv_engines
        _srv_engines._BTRACE = btrace_on
    except Exception:
        pass

    # WRITTEN_CALLS (frontend.py:1395 + server.py:371)
    written_on = os.environ.get("STRATA_TOOL_ARGS_AS_WRITTEN", "1") != "0"
    wc = ns.get("WRITTEN_CALLS")
    if wc is not None and hasattr(wc, "enabled"):
        wc.enabled = written_on
    try:
        from serve import frontend as _srv_frontend
        fwc = getattr(_srv_frontend, "WRITTEN_CALLS", None)
        if fwc is not None and hasattr(fwc, "enabled"):
            fwc.enabled = written_on
    except Exception:
        pass

    # HTTP Server.request_queue_size (server_parts/http_api.py:45)
    raw_bl = os.environ.get("STRATA_HTTP_BACKLOG")
    if raw_bl is not None and str(raw_bl).strip() != "":
        try:
            backlog = max(5, int(raw_bl))
        except ValueError:
            backlog = None
    else:
        backlog = 256
    if backlog is not None:
        srv_cls = ns.get("Server")
        if srv_cls is not None:
            srv_cls.request_queue_size = backlog
        try:
            from serve.server_parts import http_api as _srv_http
            if hasattr(_srv_http, "Server"):
                _srv_http.Server.request_queue_size = backlog
        except Exception:
            pass


def propagate_cfg_env(cfg: dict[str, Any] | None, *, environ: dict[str, str] | None = None) -> dict[str, str]:
    """Propagate `STRATA_*` entries from `cfg['env']` into `os.environ` without clobbering shell overrides."""
    if not isinstance(cfg, dict):
        return {}
    cfg_env = cfg.get("env")
    if not isinstance(cfg_env, dict):
        return {}
    target = os.environ if environ is None else environ
    applied: dict[str, str] = {}
    for k, v in cfg_env.items():
        if v is None:
            continue
        sk = str(k)
        if not sk.startswith("STRATA_"):
            continue
        sv = str(v)
        if sk not in target:
            target[sk] = sv
            applied[sk] = sv
    return applied


def refresh_all_env_settings(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    """Propagate `cfg['env']` (`STRATA_*`) into `os.environ` and refresh server globals & all AGX sidecars."""
    applied = propagate_cfg_env(cfg)
    _refresh_server_globals(cfg)
    for mod in _ENV_MODULES:
        fn = getattr(mod, "_refresh_env_settings", None)
        if callable(fn):
            fn(cfg)
    for flag_name in _PY_BANNER_FLAGS:
        raw_v = os.environ.get(flag_name, "0").strip().lower()
        if raw_v in ("1", "true", "yes", "on"):
            _emit_flag_banner_once(flag_name)
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict) and cfg["env"]:
        import sys
        active = sorted(
            f"{k}={v}" for k, v in cfg["env"].items()
            if str(k).startswith("STRATA_") and v is not None and str(v).strip() not in ("", "0", "false", "off")
        )
        if active:
            try:
                sys.stderr.write(f"[strata-agx] server-env: active=[{','.join(active)}]\n")
                sys.stderr.flush()
            except Exception:
                pass
    return applied


def install_agx_extensions(server_ns: dict[str, Any]) -> None:
    """Idempotently install all Strata-AGX sidecar extensions into `serve.server`."""
    global _SERVER_NS
    if server_ns.get(_INSTALLED_ATTR):
        _SERVER_NS = server_ns
        return
    _SERVER_NS = server_ns
    ipc_zerocopy.install(server_ns)
    jinja_fast.install(server_ns)
    sse_fast.install(server_ns)
    gil_perf.install(server_ns)
    vision_lazy.install(server_ns)
    vision_libspng.install(server_ns)
    vision_shm_ipc.install(server_ns)
    vision_stream_prefill.install(server_ns)
    vision_batch_delta.install(server_ns)
    lora_api.install(server_ns)
    prediction_shadow.install(server_ns)
    prefix_cache.install(server_ns)
    nvme_tier.install(server_ns)
    badmit.install(server_ns)
    cache_warm.install(server_ns)
    think_tool_guard.install(server_ns)
    shm_grammar_mask.install(server_ns)
    tok_fast_marked.install(server_ns)
    tool_schema_shadow.install(server_ns)
    vram_canary_idle.install(server_ns)
    vulcan_vision_tex.install(server_ns)
    server_ns["propagate_cfg_env"] = propagate_cfg_env
    server_ns["refresh_all_env_settings"] = refresh_all_env_settings
    server_ns[_INSTALLED_ATTR] = True


__all__ = [
    "badmit",
    "cache_warm",
    "chbl_router",
    "gil_perf",
    "gpustack_chbl_asgi",
    "install_agx_extensions",
    "ipc_zerocopy",
    "jinja_fast",
    "lora_api",
    "nvme_tier",
    "prediction_shadow",
    "prefix_cache",
    "propagate_cfg_env",
    "refresh_all_env_settings",
    "shm_grammar_mask",
    "sse_fast",
    "think_tool_guard",
    "tok_fast_marked",
    "tool_schema_shadow",
    "vision_batch_delta",
    "vision_lazy",
    "vision_libspng",
    "vision_shm_ipc",
    "vision_stream_prefill",
    "vram_canary_idle",
    "vulcan_vision_tex",
]
