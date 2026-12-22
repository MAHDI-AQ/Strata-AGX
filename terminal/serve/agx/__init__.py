"""AGX Serving Extensions facade (`terminal/serve/agx/`).

Keeps upstream `terminal/serve/server.py` at <= 8 clean 1-2 line `# AGX-HOOK:` sites
while providing all AGX serving features:
- BADMIT cohort admission, SessionLeaseRegistry, HRRN, Group-Spread, Adaptive Yield
- Tier-2 shadow cache, O(delta) slot_held_crc, Merkle prefix router, /v1/cache/warm
- R7-6 zero-copy array('i') tokenization & binary/delta IPC
- Single-pass Jinja2 message prefix cache & _OffloadTokenizerProxy
- orjson SSE fast path, _SseKeepalivePump, TCP_NODELAY, service_tier harmonization
- Lazy Vision sidecar & multi-GPU VisionPool hooks
- NVMe spill persistence, singleflight hydrate, reaper & session router bridge
- Static LoRA serving/config hooks
"""
from __future__ import annotations

import array
import contextlib
import ctypes
import functools
import logging
import multiprocessing
import os
import threading
import time
import types
import weakref
import zlib
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

from serve.agx import (
    api_ext,
    badmit,
    engine_ext,
    env_config,
    ipc_zerocopy,
    jinja_fast,
    lora_api,
    nvme_tier,
    prefix_cache,
    service_ext,
    sse_fast,
    vision_lazy,
)
from serve.agx._runtime import bind_server_ns


@dataclass
class AgxServerExt:
    """Facade holding references to all AGX serving extension modules."""

    badmit: Any = badmit
    prefix_cache: Any = prefix_cache
    ipc_zerocopy: Any = ipc_zerocopy
    jinja_fast: Any = jinja_fast
    sse_fast: Any = sse_fast
    lora_api: Any = lora_api
    vision_lazy: Any = vision_lazy
    nvme_tier: Any = nvme_tier
    env_config: Any = env_config
    def apply_config_env(self, cfg: dict | None) -> None:
        """Inject cfg['env'] into os.environ (process env wins) and refresh AGX/server env globals."""
        env_map = (cfg or {}).get("env") if isinstance(cfg, dict) else None
        if isinstance(env_map, dict):
            for k, v in env_map.items():
                sk = str(k)
                if sk not in os.environ:
                    os.environ[sk] = str(v)
        ns = self._server_ns or {}
        refresh = ns.get("_refresh_env_settings")
        if callable(refresh):
            refresh()

    def build_closers(self, httpd, svc, engine, vision, hub, shutdown_deadline: float | None = None) -> list:
        """Anti-Xid shutdown order: stop reaper/lineage and GPU vision BEFORE engine.close(), clean dir AFTER."""
        deadline = (time.monotonic() + 105.0) if shutdown_deadline is None else shutdown_deadline
        ns = self._server_ns or {}
        is_strata = isinstance(engine, ns.get("StrataEngine", ()))
        close_engine = (
            (lambda: engine.close(deadline=deadline))
            if is_strata
            else getattr(engine, "close", None)
        )
        return [
            httpd.shutdown,
            getattr(getattr(svc, "nvme_reaper", None), "stop", None),
            getattr(getattr(svc, "lineage_store", None), "close", None),
            vision.close if vision else None,
            close_engine,
            vision.cleanup_dir if vision else None,
            hub.close if hub is not None else None,
        ]

    installed: bool = False
    _server_ns: dict[str, Any] = None  # type: ignore[assignment]


agx_ext = AgxServerExt()


def _rebind_fn(fn: Any, ns: dict[str, Any]) -> Any:
    """Return a function sharing `ns` as its globals so mock.patch.object(server, ...) works cleanly."""
    if isinstance(fn, (staticmethod, classmethod)):
        inner = fn.__func__
        return type(fn)(_rebind_fn(inner, ns))
    if not isinstance(fn, types.FunctionType):
        return fn
    # Preserve @contextlib.contextmanager wrappers without rebinding stdlib contextlib.helper!
    code = getattr(fn, "__code__", None)
    if code is not None and (code.co_filename or "").endswith("contextlib.py") and hasattr(fn, "__wrapped__"):
        inner = _rebind_fn(fn.__wrapped__, ns)
        return contextlib.contextmanager(inner)
    if not (fn.__module__ or "").startswith("serve.agx"):
        return fn
    rebound = types.FunctionType(fn.__code__, ns, fn.__name__, fn.__defaults__, fn.__closure__)
    rebound.__kwdefaults__ = fn.__kwdefaults__
    rebound.__doc__ = fn.__doc__
    rebound.__annotations__ = fn.__annotations__
    rebound.__module__ = fn.__module__
    return rebound


def _rebind_class_methods(cls: type, ns: dict[str, Any]) -> type:
    """Rebind methods defined on an AGX class so they read globals from `server` namespace."""
    for name, val in list(cls.__dict__.items()):
        if isinstance(val, (types.FunctionType, staticmethod, classmethod)):
            setattr(cls, name, _rebind_fn(val, ns))
    return cls


def _make_conv_cache_log_wrapper(orig_cls: type, ns: dict[str, Any]) -> None:
    """Extend upstream ConvCacheLog with AGX NVMe spill metrics regex & fields."""
    orig_cls.NVME_METRICS = nvme_tier.NVME_METRICS
    orig_init = orig_cls.__init__
    orig_poll = orig_cls.poll

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if not hasattr(self, "lock"):
            self.lock = threading.Lock()
        self.state.setdefault("nvme_spill_write_bytes_base", 0)
        self.state.setdefault("nvme_spill_write_bytes_leaf", 0)
        self.state.setdefault("nvme_spill_read_bytes", 0)
        self.state.setdefault("nvme_spill_cancelled", 0)

    def poll(self, *args, **kwargs):
        st = orig_poll(self, *args, **kwargs)
        path = args[0] if args else getattr(self, "path", None)
        if not path:
            return st
        pos = getattr(self, "_agx_nvme_pos", 0)
        try:
            with self.lock:
                size = os.path.getsize(path)
                if size < pos:
                    pos = 0
                if size > pos:
                    with open(path, "rb") as f:
                        f.seek(pos)
                        data = f.read(min(size - pos, 262144))
                    end = data.rfind(b"\n") + 1
                    if end > 0:
                        self._agx_nvme_pos = pos + end
                        for line in data[:end].decode("utf-8", "replace").splitlines():
                            if "strata nvme: metrics" in line:
                                nm = orig_cls.NVME_METRICS.search(line)
                                if nm:
                                    self.state["nvme_spill_write_bytes_base"] = int(nm.group(1))
                                    self.state["nvme_spill_write_bytes_leaf"] = int(nm.group(2))
                                    self.state["nvme_spill_read_bytes"] = int(nm.group(3))
                                    self.state["nvme_spill_cancelled"] = int(nm.group(4))
                                    st = dict(self.state)
        except OSError:
            pass
        return st

    orig_cls.__init__ = __init__
    orig_cls.poll = poll


def _wrap_engine_init(orig_cls: type, ns: dict[str, Any]) -> None:
    """Wrap upstream StrataEngine.__init__ to initialize AGX fields after upstream __init__."""
    orig_init = orig_cls.__init__

    def __init__(self, *args, **kwargs):
        # Create NVMe IPC queue/lock BEFORE orig_init starts self._pump so _pump never caches nvme_lines=None.
        if not hasattr(self, "nvme_lines"):
            import queue as _q
            self.nvme_lines = _q.Queue()
        if not hasattr(self, "_nvme_cmd_lock"):
            self._nvme_cmd_lock = threading.Lock()
        orig_init(self, *args, **kwargs)
        # Initialize AGX engine fields cleanly while preserving all v0.2.37 attributes.
        self.merkle_h0_hex = getattr(self, "merkle_h0_hex", "")
        self.merkle_h0_bytes = getattr(self, "merkle_h0_bytes", None)
        self._nvme_status_last = getattr(self, "_nvme_status_last", 0.0)
        batch_n = int(getattr(self, "batch", 0) or 0)
        if not hasattr(self, "slot_held_crc"):
            self.slot_held_crc = [None] * batch_n
        if not hasattr(self, "slot_held_meta"):
            self.slot_held_meta = [None] * batch_n
        if not hasattr(self, "session_leases"):
            self.session_leases = ns["SessionLeaseRegistry"](default_ttl=180.0)
        if not hasattr(self, "mtp_piped"):
            info = getattr(self, "info", {}) or {}
            self.mtp_piped = (
                str(info.get("mtp_piped") or "") == "1"
                or (
                    os.environ.get("STRATA_GROUP_SPREAD_MTP") == "1"
                    and bool(int(os.environ.get("STRATA_PIPED_MTP") or "0"))
                )
            )
        self._ctl_seq = getattr(self, "_ctl_seq", 0)
        self._pre_admit = getattr(self, "_pre_admit", 0)
        self._idle_coalesce_waiters = getattr(self, "_idle_coalesce_waiters", 0)
        if "_slot_waiters" not in self.__dict__:
            self._slot_waiters = {}
        if "_admit_tickets" not in self.__dict__:
            self._admit_tickets = []
        if "_ctl_fifo_q" not in self.__dict__:
            import collections as _col
            self._ctl_fifo_q = _col.deque()
        if "_ctl_owner" not in self.__dict__:
            self._ctl_owner = None
        if "_idle_coalesce_gen" not in self.__dict__:
            self._idle_coalesce_gen = 0
        if "slot_live" not in self.__dict__:
            self.slot_live = [None] * batch_n
        self._agx_ext = agx_ext

    orig_cls.__init__ = __init__


def _wrap_service_init(orig_cls: type, ns: dict[str, Any]) -> None:
    """Wrap upstream Service.__init__ to initialize AGX lease/cache/reaper/prep fields."""
    orig_init = orig_cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._agx_ext = agx_ext
        if self.engine is not None and hasattr(self.tok, "inflight_count"):
            try:
                setattr(self.engine, "_tok_proxy", self.tok)
            except Exception:
                pass
        self.answer_room_reserve_frac = getattr(self, "answer_room_reserve_frac", 0.25)
        self._prep_lock = getattr(self, "_prep_lock", threading.Lock())
        self._prep_hint = getattr(self, "_prep_hint", None)
        self._prep_hint_tls = getattr(self, "_prep_hint_tls", threading.local())
        import collections as _col
        self._msg_prefix_cache = _col.OrderedDict()
        self._dummy_prefix_cache = {}
        self._gen_tail_cache = {}
        self._msg_prefix_lock = threading.Lock()
        self._msg_cache_lock = self._msg_prefix_lock
        self._active_responses = {}
        self._active_responses_lock = threading.Lock()
        existing_leases = getattr(self.engine, "session_leases", None)
        self.nvme_reaper = ns["NvmeReaper"](active_keys_fn=None)
        if existing_leases is not None:
            self.session_leases = existing_leases
            self.session_leases.tbw_budget = self.nvme_reaper.tbw_budget
        else:
            self.session_leases = ns["SessionLeaseRegistry"](
                default_ttl=180.0,
                cache_dir=self.nvme_reaper.root_dir,
                tbw_budget=self.nvme_reaper.tbw_budget,
            )
        self.nvme_reaper._active_keys_fn = self.session_leases.active_nvme_keys
        self.lineage_store = ns["ResponseLineageStore"](root_dir=self.nvme_reaper.root_dir)
        self.base_singleflight = ns["BasePrefixSingleflight"]()
        if self.engine is not None:
            try:
                self.engine.nvme_reaper = self.nvme_reaper
                self.engine.lineage_store = self.lineage_store
                self.engine.base_singleflight = self.base_singleflight
            except Exception:
                pass
        if ns["_nvme_env_flag"]("STRATA_NVME_REAPER", "0"):
            self.nvme_reaper.start()
        self._cache_telemetry_lock = getattr(self, "_cache_telemetry_lock", threading.Lock())
        if not hasattr(self, "_last_cache_info"):
            self._last_cache_info = {}

    orig_cls.__init__ = __init__


def _wrap_vision_init(orig_cls: type) -> None:
    """Preserve upstream Vision.__init__ and support non-owning shared work_dir for VisionPool."""
    orig_init = orig_cls.__init__
    orig_cleanup = getattr(orig_cls, "cleanup_dir", None)

    def __init__(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False,
                 work_dir=None, *args, **kwargs):
        self._owns_dir = work_dir is None
        orig_init(self, cfg, log=log, env=env, lazy=lazy, *args, **kwargs)
        if work_dir is not None:
            import shutil as _shutil
            old_dir = getattr(self, "dir", None)
            if old_dir is not None and old_dir != work_dir:
                try:
                    _shutil.rmtree(old_dir, ignore_errors=True)
                except OSError:
                    pass
            self.dir = work_dir
            self._owns_dir = False

    def cleanup_dir(self):
        if not getattr(self, "_owns_dir", True):
            return
        if callable(orig_cleanup):
            return orig_cleanup(self)
        import shutil as _shutil
        d = getattr(self, "dir", None)
        if d is not None:
            try:
                _shutil.rmtree(d, ignore_errors=True)
            except OSError:
                pass

    orig_cls.__init__ = __init__
    orig_cls.cleanup_dir = cleanup_dir
    orig_cls._agx_ext = agx_ext


def install_agx(ns: dict[str, Any]) -> AgxServerExt:
    """Install all AGX serving extensions into the host `serve.server` globals dict."""
    if agx_ext.installed and ns.get("_AGX_INSTALLED"):
        return agx_ext

    bind_server_ns(ns)

    # Ensure stdlib helpers expected by AGX methods exist in host server globals
    from serve.frontend import _has_image, _text_of
    for _k, _v in (
        ("array", array),
        ("ctypes", ctypes),
        ("functools", functools),
        ("logging", logging),
        ("logger", logging.getLogger("strata.serve")),
        ("multiprocessing", multiprocessing),
        ("weakref", weakref),
        ("zlib", zlib),
        ("OrderedDict", OrderedDict),
        ("ProcessPoolExecutor", ProcessPoolExecutor),
        ("dataclass", dataclass),
        ("_has_image", _has_image),
        ("_text_of", _text_of),
        ("DS41_SLOT_KEEP_DEFAULT", env_config.DS41_SLOT_KEEP_DEFAULT),
        ("DS41_SLOT_GB_DEFAULT", env_config.DS41_SLOT_GB_DEFAULT),
    ):
        ns.setdefault(_k, _v)

    # 1. Export all AGX helper symbols & constants into serve.server globals (backward-compat imports)
    export_dicts = [
        {
            "_orjson": sse_fast._orjson,
            "_ORJSON": sse_fast._ORJSON,
            "_json_dumps_bytes": sse_fast._json_dumps_bytes,
            "_json_loads_body": sse_fast._json_loads_body,
            "_sse_keepalive_s": sse_fast._sse_keepalive_s,
            "_SseKeepalivePump": sse_fast._SseKeepalivePump,
            "_sse_post_loop_guard": sse_fast._sse_post_loop_guard,
            "harmonize_service_tier": sse_fast.harmonize_service_tier,
            "_fast_prompt_prep_enabled": ipc_zerocopy._fast_prompt_prep_enabled,
            "_bin_token_ipc_enabled": ipc_zerocopy._bin_token_ipc_enabled,
            "_to_i32_array": ipc_zerocopy._to_i32_array,
            "_pack_ids_i32": ipc_zerocopy._pack_ids_i32,
            "_select_bin_ids": ipc_zerocopy._select_bin_ids,
            "_zero_copy_ids_enabled": ipc_zerocopy._zero_copy_ids_enabled,
            "_append_tokens": ipc_zerocopy._append_tokens,
            "_concat_i32_prefix": ipc_zerocopy._concat_i32_prefix,
            "_encode_marked_i32": ipc_zerocopy._encode_marked_i32,
            "_lcp_len_zero_copy": ipc_zerocopy._lcp_len_zero_copy,
            "_prefix_eq_zero_copy": ipc_zerocopy._prefix_eq_zero_copy,
            "_prefix_crc32_zero_copy": ipc_zerocopy._prefix_crc32_zero_copy,
            "_parse_done_dict": ipc_zerocopy._parse_done_dict,
            "vision_pool_api": vision_lazy.vision_pool_api,
            "_pick_max_free_vram_gpu": vision_lazy._pick_max_free_vram_gpu,
            "_detect_visible_gpu_count": vision_lazy._detect_visible_gpu_count,
            "_resolve_vision_gpu_dev": vision_lazy._resolve_vision_gpu_dev,
            "apply_vision_lazy_env": vision_lazy.apply_vision_lazy_env,
            "read_lora_config": lora_api.read_lora_config,
            "apply_lora_env": lora_api.apply_lora_env,
            "agx_ext": agx_ext,
        },
        jinja_fast.GLOBALS_EXPORT,
        prefix_cache.GLOBALS_EXPORT,
        nvme_tier.GLOBALS_EXPORT,
        badmit.GLOBALS_EXPORT,
        api_ext.GLOBALS_EXPORT,
    ]
    _AGX_REBIND_CLASSES = {
        "_OffloadTokenizerProxy",
        "_SseKeepalivePump",
        "SessionLeaseRegistry",
        "AdmitTicket",
        "AdmissionPrepGuard",
        "Tier2ShadowEntry",
        "_RequestOwned",
    }
    for d in export_dicts:
        for k, v in d.items():
            if isinstance(v, type) and k in _AGX_REBIND_CLASSES:
                ns[k] = _rebind_class_methods(v, ns)
            elif isinstance(v, types.FunctionType) and v.__module__.startswith("serve.agx"):
                ns[k] = _rebind_fn(v, ns)
            else:
                ns[k] = v

    # Ensure _json_loads_body sees server._ORJSON when patched in tests!
    ns["_json_loads_body"] = _rebind_fn(sse_fast._json_loads_body, ns)
    ns["_json_dumps_bytes"] = _rebind_fn(sse_fast._json_dumps_bytes, ns)
    ns["_bin_token_ipc_enabled"] = _rebind_fn(ipc_zerocopy._bin_token_ipc_enabled, ns)
    ns["_fast_prompt_prep_enabled"] = _rebind_fn(ipc_zerocopy._fast_prompt_prep_enabled, ns)
    ns["_zero_copy_ids_enabled"] = _rebind_fn(ipc_zerocopy._zero_copy_ids_enabled, ns)
    ns["_to_i32_array"] = _rebind_fn(ipc_zerocopy._to_i32_array, ns)
    ns["_pack_ids_i32"] = _rebind_fn(ipc_zerocopy._pack_ids_i32, ns)
    ns["_select_bin_ids"] = _rebind_fn(ipc_zerocopy._select_bin_ids, ns)
    ns["_concat_i32_prefix"] = _rebind_fn(ipc_zerocopy._concat_i32_prefix, ns)
    ns["_encode_marked_i32"] = _rebind_fn(ipc_zerocopy._encode_marked_i32, ns)
    ns["_lcp_len_zero_copy"] = _rebind_fn(ipc_zerocopy._lcp_len_zero_copy, ns)
    ns["_prefix_eq_zero_copy"] = _rebind_fn(ipc_zerocopy._prefix_eq_zero_copy, ns)
    ns["_prefix_crc32_zero_copy"] = _rebind_fn(ipc_zerocopy._prefix_crc32_zero_copy, ns)

    # Also ensure _OffloadTokenizerProxy and apply_vision_lazy_env see server globals
    ns["_OffloadTokenizerProxy"] = _rebind_class_methods(jinja_fast._OffloadTokenizerProxy, ns)
    ns["_SseKeepalivePump"] = _rebind_class_methods(sse_fast._SseKeepalivePump, ns)
    ns["apply_vision_lazy_env"] = _rebind_fn(vision_lazy.apply_vision_lazy_env, ns)
    ns["_pick_max_free_vram_gpu"] = _rebind_fn(vision_lazy._pick_max_free_vram_gpu, ns)
    ns["_detect_visible_gpu_count"] = _rebind_fn(vision_lazy._detect_visible_gpu_count, ns)
    ns["_resolve_vision_gpu_dev"] = _rebind_fn(vision_lazy._resolve_vision_gpu_dev, ns)

    # 2. Attach AGX methods onto ConvCacheLog, StrataEngine, Vision, Service
    ConvCacheLog = ns.get("ConvCacheLog")
    if ConvCacheLog is not None:
        _make_conv_cache_log_wrapper(ConvCacheLog, ns)

    StrataEngine = ns.get("StrataEngine")
    if StrataEngine is not None:
        StrataEngine._parse_done_dict = staticmethod(_rebind_fn(ipc_zerocopy._parse_done_dict, ns))
        StrataEngine.OWN_SLOT_WAIT_S = 5.0
        for methods in (
            prefix_cache.ENGINE_METHODS,
            nvme_tier.ENGINE_METHODS,
            badmit.ENGINE_METHODS,
            engine_ext.ENGINE_METHODS,
        ):
            for name, fn in methods.items():
                setattr(StrataEngine, name, _rebind_fn(fn, ns))
        _wrap_engine_init(StrataEngine, ns)

    Vision = ns.get("Vision")
    if Vision is not None:
        for name, fn in engine_ext.VISION_METHODS.items():
            setattr(Vision, name, _rebind_fn(fn, ns))
        _wrap_vision_init(Vision)

    Service = ns.get("Service")
    if Service is not None:
        for methods in (
            jinja_fast.SERVICE_METHODS,
            prefix_cache.SERVICE_METHODS,
            badmit.SERVICE_METHODS,
            service_ext.SERVICE_METHODS,
        ):
            for name, fn in methods.items():
                setattr(Service, name, _rebind_fn(fn, ns))
        _wrap_service_init(Service, ns)

    # Keep upstream apply_vision_defaults + chain AGX apply_vision_lazy_env without modifying _main
    _base_apply_vision_defaults = ns.get("apply_vision_defaults")
    if callable(_base_apply_vision_defaults):
        def _agx_apply_vision_defaults(cfg):
            return ns["apply_vision_lazy_env"](_base_apply_vision_defaults(cfg))
        ns["apply_vision_defaults"] = _agx_apply_vision_defaults

    # Keep upstream apply_vision_defaults + wrap child_env for LoRA env propagation
    _base_child_env = ns.get("child_env")
    if callable(_base_child_env):
        def _agx_child_env(cfg, *, offline: bool = False):
            env = _base_child_env(cfg, offline=offline)
            env_config.configure_agx_child_env(env, cfg)
            return env
        ns["child_env"] = _agx_child_env

    # Keep server._refresh_env_settings() syncing both `ns` (rebound callables) and `badmit` module globals.
    _base_refresh_env = ns.get("_refresh_env_settings")
    if callable(_base_refresh_env):
        _badmit_scalar_keys = tuple(
            k for k, v in badmit.GLOBALS_EXPORT.items()
            if not callable(v) and not isinstance(v, (type, types.ModuleType))
        )

        @functools.wraps(_base_refresh_env)
        def _refresh_env_synced():
            res = _base_refresh_env()
            for _k in _badmit_scalar_keys:
                if _k in ns:
                    setattr(badmit, _k, ns[_k])
            return res

        ns["_refresh_env_settings"] = _refresh_env_synced

    agx_ext._server_ns = ns
    ns["_AGX_INSTALLED"] = True
    agx_ext.installed = True
    return agx_ext
