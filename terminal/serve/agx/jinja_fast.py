"""Fast prompt prep, orjson serialization, and preforked tokenizer offload pool."""
from __future__ import annotations

import array
import atexit
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import threading
from typing import Any
import weakref

from serve.agx.ipc_zerocopy import bin_token_ipc_enabled, to_i32_array

try:
    import orjson as _ORJSON
except ImportError:
    _ORJSON = None

_TOK_WORKER_INST = None
_PREFORK_TOK = None
_ACTIVE_OFFLOAD_POOLS: list[weakref.ref[ProcessPoolExecutor]] = []
_ACTIVE_OFFLOAD_POOLS_LOCK = threading.Lock()


def _shutdown_offload_pool(pool: ProcessPoolExecutor | None) -> None:
    if pool is None:
        return
    try:
        pool.shutdown(wait=False, cancel_futures=True)
    except TypeError:
        try:
            pool.shutdown(wait=False)
        except Exception:
            pass
    except Exception:
        pass


def _shutdown_all_offload_pools() -> None:
    with _ACTIVE_OFFLOAD_POOLS_LOCK:
        refs = list(_ACTIVE_OFFLOAD_POOLS)
        _ACTIVE_OFFLOAD_POOLS.clear()
    for ref in refs:
        pool = ref()
        if pool is not None:
            _shutdown_offload_pool(pool)


atexit.register(_shutdown_all_offload_pools)


def fast_prompt_prep_enabled() -> bool:
    return os.environ.get("STRATA_FAST_PROMPT_PREP", "0").strip() == "1"


def orjson_enabled() -> bool:
    raw = os.environ.get("STRATA_ORJSON")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in ("1", "true", "on", "yes")
    return bin_token_ipc_enabled() or fast_prompt_prep_enabled()


def json_loads_body(raw: bytes):
    if _ORJSON is not None and orjson_enabled():
        try:
            return _ORJSON.loads(raw)
        except Exception as exc:
            raise json.JSONDecodeError(str(exc), "", 0) from exc
    return json.loads(raw)


def json_dumps_bytes(obj: Any) -> bytes:
    if _ORJSON is not None and orjson_enabled():
        try:
            return _ORJSON.dumps(obj)
        except TypeError:
            pass
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _tok_worker_noop() -> bool:
    return _TOK_WORKER_INST is not None


def _parse_tok_worker_affinity(raw: str) -> set[int]:
    cpus: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            bounds = tok.split("-", 1)
            try:
                lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
            except ValueError:
                continue
            if 0 <= lo <= hi:
                cpus.update(range(lo, hi + 1))
        else:
            try:
                cpu = int(tok)
            except ValueError:
                continue
            if cpu >= 0:
                cpus.add(cpu)
    return cpus


def _tok_worker_init(tpath_str: str) -> None:
    global _TOK_WORKER_INST
    raw_affinity = os.environ.get("STRATA_TOK_WORKER_AFFINITY", "").strip()
    if raw_affinity and hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        try:
            requested = _parse_tok_worker_affinity(raw_affinity)
            allowed = requested & set(os.sched_getaffinity(0))
            if allowed:
                os.sched_setaffinity(0, allowed)
        except (OSError, AttributeError):
            pass
    if _PREFORK_TOK is not None:
        _TOK_WORKER_INST = _PREFORK_TOK
        return
    import strata_tokenizer as ST

    tp = Path(tpath_str)
    vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (tp / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tp / "token_type.json").read_text())
    tcfg = {}
    try:
        tcfg = json.loads((tp / "tokenizer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    _TOK_WORKER_INST = ST.Tokenizer(
        tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None
    )


def tok_offload_workers_from_env(default: int = 8) -> int:
    raw = os.environ.get("STRATA_TOK_OFFLOAD_WORKERS") or os.environ.get("STRATA_TOKENIZER_WORKERS")
    if raw is None or not str(raw).strip():
        return max(0, min(64, int(default)))
    try:
        return max(0, min(64, int(str(raw).strip())))
    except ValueError:
        return max(0, min(64, int(default)))


def _tok_worker_encode(text: str, args, kwargs):
    ids = _TOK_WORKER_INST.encode(text, *args, **kwargs)
    if isinstance(ids, list):
        if not ids:
            return array.array("i")
        lo, hi = min(ids), max(ids)
        if 0 <= lo and hi <= 0x7FFFFFFF:
            return array.array("i", ids)
        if 0 <= lo and hi <= 0xFFFFFFFF:
            return array.array("I", ids)
    return ids


def _tok_worker_encode_marked(text: str, args, kwargs):
    ids, marks = _TOK_WORKER_INST.encode_marked(text, *args, **kwargs)
    if isinstance(ids, list):
        if not ids:
            return array.array("i"), marks
        lo, hi = min(ids), max(ids)
        if 0 <= lo and hi <= 0x7FFFFFFF:
            return array.array("i", ids), marks
        if 0 <= lo and hi <= 0xFFFFFFFF:
            return array.array("I", ids), marks
    return ids, marks


class OffloadTokenizerProxy:
    """Process-pool offload proxy for long prompt tokenization."""

    def __init__(self, tok: Any, pool: ProcessPoolExecutor | None):
        self._tok = tok
        self._pool = pool
        self._inflight_lock = threading.Lock()
        self._inflight = 0
        try:
            self._min_chars = max(0, int(os.environ.get("STRATA_TOK_OFFLOAD_MIN_CHARS", "4096")))
        except ValueError:
            self._min_chars = 4096

    @property
    def inflight_count(self) -> int:
        with self._inflight_lock:
            return self._inflight

    def encode_array(self, text: str, *args, **kwargs):
        with self._inflight_lock:
            self._inflight += 1
        try:
            if self._pool is not None and isinstance(text, str) and len(text) >= self._min_chars:
                try:
                    res = self._pool.submit(_tok_worker_encode, text, args, kwargs).result()
                    if isinstance(res, array.array) and res.typecode == "i":
                        return res
                    return to_i32_array(res) or res
                except Exception:
                    pass
            ids = self._tok.encode(text, *args, **kwargs)
            arr = to_i32_array(ids)
            return arr if arr is not None else ids
        finally:
            with self._inflight_lock:
                self._inflight = max(0, self._inflight - 1)

    def encode(self, text: str, *args, **kwargs):
        with self._inflight_lock:
            self._inflight += 1
        try:
            if self._pool is not None and isinstance(text, str) and len(text) >= self._min_chars:
                try:
                    res = self._pool.submit(_tok_worker_encode, text, args, kwargs).result()
                    return res.tolist() if isinstance(res, array.array) else res
                except Exception:
                    pass
            return self._tok.encode(text, *args, **kwargs)
        finally:
            with self._inflight_lock:
                self._inflight = max(0, self._inflight - 1)

    def encode_marked_array(self, text: str, *args, **kwargs):
        with self._inflight_lock:
            self._inflight += 1
        try:
            if self._pool is not None and isinstance(text, str) and len(text) >= self._min_chars:
                try:
                    ids, marks = self._pool.submit(_tok_worker_encode_marked, text, args, kwargs).result()
                    if isinstance(ids, array.array) and ids.typecode == "i":
                        return ids, marks
                    arr = to_i32_array(ids)
                    return (arr if arr is not None else ids), marks
                except Exception:
                    pass
            ids, marks = self._tok.encode_marked(text, *args, **kwargs)
            arr = to_i32_array(ids)
            return (arr if arr is not None else ids), marks
        finally:
            with self._inflight_lock:
                self._inflight = max(0, self._inflight - 1)

    def encode_marked(self, text: str, *args, **kwargs):
        with self._inflight_lock:
            self._inflight += 1
        try:
            if self._pool is not None and isinstance(text, str) and len(text) >= self._min_chars:
                try:
                    ids, marks = self._pool.submit(_tok_worker_encode_marked, text, args, kwargs).result()
                    return (ids.tolist() if isinstance(ids, array.array) else ids), marks
                except Exception:
                    pass
            return self._tok.encode_marked(text, *args, **kwargs)
        finally:
            with self._inflight_lock:
                self._inflight = max(0, self._inflight - 1)

    def close(self) -> None:
        pool = self._pool
        self._pool = None
        _shutdown_offload_pool(pool)

    def __getattr__(self, name: str):
        return getattr(self._tok, name)


class _TrackingTokenizerProxy:
    """Thin thread-safe `inflight_count` wrapper so `engine._tok_proxy` tracks active tokenization."""

    def __init__(self, tok: Any) -> None:
        self._tok = tok
        self._inflight_lock = threading.Lock()
        self._inflight = 0

    @property
    def inflight_count(self) -> int:
        with self._inflight_lock:
            return self._inflight

    def encode(self, *args, **kwargs):
        with self._inflight_lock:
            self._inflight += 1
        try:
            return self._tok.encode(*args, **kwargs)
        finally:
            with self._inflight_lock:
                self._inflight = max(0, self._inflight - 1)

    def encode_array(self, *args, **kwargs):
        with self._inflight_lock:
            self._inflight += 1
        try:
            fn = getattr(self._tok, "encode_array", None)
            if callable(fn):
                return fn(*args, **kwargs)
            ids = self._tok.encode(*args, **kwargs)
            arr = to_i32_array(ids)
            return arr if arr is not None else ids
        finally:
            with self._inflight_lock:
                self._inflight = max(0, self._inflight - 1)

    def encode_marked(self, *args, **kwargs):
        with self._inflight_lock:
            self._inflight += 1
        try:
            return self._tok.encode_marked(*args, **kwargs)
        finally:
            with self._inflight_lock:
                self._inflight = max(0, self._inflight - 1)

    def encode_marked_array(self, *args, **kwargs):
        with self._inflight_lock:
            self._inflight += 1
        try:
            fn = getattr(self._tok, "encode_marked_array", None)
            if callable(fn):
                return fn(*args, **kwargs)
            ids, marks = self._tok.encode_marked(*args, **kwargs)
            arr = to_i32_array(ids)
            return (arr if arr is not None else ids), marks
        finally:
            with self._inflight_lock:
                self._inflight = max(0, self._inflight - 1)

    def __getattr__(self, name: str):
        return getattr(self._tok, name)


def _should_wrap_tracking_tokenizer() -> bool:
    if os.environ.get("STRATA_BATCH_ADMIT", "").strip() == "1":
        return True
    raw_ic = os.environ.get("STRATA_BADMIT_IDLE_COALESCE_MS", "").strip()
    if raw_ic:
        try:
            if float(raw_ic) > 0.0:
                return True
        except ValueError:
            pass
    if fast_prompt_prep_enabled():
        return True
    raw_ow = (
        os.environ.get("STRATA_TOK_OFFLOAD_WORKERS", "").strip()
        or os.environ.get("STRATA_TOKENIZER_WORKERS", "").strip()
    )
    if raw_ow:
        try:
            if int(raw_ow) > 0:
                return True
        except ValueError:
            pass
    return False


def maybe_wrap_tokenizer(tok: Any, tpath: Path, tcfg: dict | None = None):
    """Wrap tokenizer with OffloadTokenizerProxy when STRATA_FAST_PROMPT_PREP=1 or offload workers > 0."""
    global _PREFORK_TOK
    fast_prep = fast_prompt_prep_enabled()
    has_offload_env = bool(
        os.environ.get("STRATA_TOK_OFFLOAD_WORKERS", "").strip()
        or os.environ.get("STRATA_TOKENIZER_WORKERS", "").strip()
    )
    if not (fast_prep or has_offload_env):
        return tok
    if not (tpath / "vocab.json").exists():
        return tok
    n_workers = tok_offload_workers_from_env(8)
    if n_workers <= 0:
        return tok
    pool: ProcessPoolExecutor | None = None
    try:
        mp_ctx = multiprocessing.get_context("fork") if hasattr(os, "fork") else multiprocessing.get_context("spawn")
        _PREFORK_TOK = tok if hasattr(os, "fork") else None
        pool = ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp_ctx,
            initializer=_tok_worker_init,
            initargs=(str(tpath),),
        )
        if fast_prep:
            warm_futs = [pool.submit(_tok_worker_noop) for _ in range(n_workers)]
            for wf in warm_futs:
                wf.result(timeout=15.0)
        with _ACTIVE_OFFLOAD_POOLS_LOCK:
            _ACTIVE_OFFLOAD_POOLS[:] = [r for r in _ACTIVE_OFFLOAD_POOLS if r() is not None]
            _ACTIVE_OFFLOAD_POOLS.append(weakref.ref(pool))
        return OffloadTokenizerProxy(tok, pool)
    except Exception:
        _shutdown_offload_pool(pool)
        return tok
    finally:
        _PREFORK_TOK = None


_SERVER_NS: dict[str, Any] = {}


def _refresh_env_settings(cfg: dict | None = None) -> None:
    """Sync prompt-prep / tokenizer offload env settings into server namespace after `cfg['env']` propagation."""
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k in (
            "STRATA_FAST_PROMPT_PREP",
            "STRATA_ORJSON",
            "STRATA_TOK_OFFLOAD_WORKERS",
            "STRATA_TOKENIZER_WORKERS",
            "STRATA_TOK_OFFLOAD_MIN_CHARS",
        ):
            if k in cfg["env"] and cfg["env"][k] is not None:
                os.environ.setdefault(k, str(cfg["env"][k]))
    ns = _SERVER_NS
    ns["FAST_PROMPT_PREP"] = fast_prompt_prep_enabled()
    ns["TOK_OFFLOAD_WORKERS"] = tok_offload_workers_from_env(8)
    try:
        ns["TOK_OFFLOAD_MIN_CHARS"] = max(0, int(os.environ.get("STRATA_TOK_OFFLOAD_MIN_CHARS", "4096")))
    except ValueError:
        ns["TOK_OFFLOAD_MIN_CHARS"] = 4096


class _FastJsonModule:
    """Thin `json` module proxy for `serve.server` routing `loads()` through `orjson` when active."""

    def __init__(self, mod: Any) -> None:
        self._mod = mod

    def loads(self, s: Any, *args: Any, **kwargs: Any):
        if not args and not kwargs and _ORJSON is not None and orjson_enabled():
            try:
                return _ORJSON.loads(s)
            except Exception as exc:
                raise self._mod.JSONDecodeError(str(exc), "", 0) from exc
        return self._mod.loads(s, *args, **kwargs)

    def dumps(self, obj: Any, *args: Any, **kwargs: Any):
        if not args and _ORJSON is not None and orjson_enabled():
            if not kwargs or (len(kwargs) == 1 and kwargs.get("ensure_ascii") is False):
                try:
                    return _ORJSON.dumps(obj).decode("utf-8")
                except TypeError:
                    pass
        return self._mod.dumps(obj, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._mod, name)


def install(server_ns: dict[str, Any]) -> None:
    global _SERVER_NS
    _SERVER_NS = server_ns
    _refresh_env_settings()
    server_ns["_ORJSON"] = _ORJSON
    server_ns["_fast_prompt_prep_enabled"] = fast_prompt_prep_enabled
    server_ns["_json_loads_body"] = json_loads_body
    server_ns["_json_dumps_bytes"] = json_dumps_bytes
    if not isinstance(server_ns.get("json"), _FastJsonModule):
        server_ns["json"] = _FastJsonModule(server_ns.get("json", json))
    server_ns["_tok_worker_noop"] = _tok_worker_noop
    server_ns["_tok_worker_init"] = _tok_worker_init
    server_ns["_tok_offload_workers_from_env"] = tok_offload_workers_from_env
    server_ns["_tok_worker_encode"] = _tok_worker_encode
    server_ns["_tok_worker_encode_marked"] = _tok_worker_encode_marked
    server_ns["_OffloadTokenizerProxy"] = OffloadTokenizerProxy
    server_ns["_TrackingTokenizerProxy"] = _TrackingTokenizerProxy
    server_ns["_agx_maybe_wrap_tokenizer"] = maybe_wrap_tokenizer

    Service = server_ns.get("Service")
    if Service is not None and not server_ns.get("_agx_jinja_tok_proxy_installed"):
        orig_init = Service.__init__

        def _agx_jinja_tok_init(self, engine, tokenizer, *args, **kwargs):
            wrapped_tok = tokenizer
            if wrapped_tok is not None and not hasattr(wrapped_tok, "inflight_count"):
                if _should_wrap_tracking_tokenizer():
                    wrapped_tok = _TrackingTokenizerProxy(wrapped_tok)
            if engine is not None and wrapped_tok is not None and hasattr(wrapped_tok, "inflight_count"):
                try:
                    setattr(engine, "_tok_proxy", wrapped_tok)
                except Exception:
                    pass
            return orig_init(self, engine, wrapped_tok, *args, **kwargs)

        Service.__init__ = _agx_jinja_tok_init
        server_ns["_agx_jinja_tok_proxy_installed"] = True
