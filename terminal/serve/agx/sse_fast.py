"""AGX fast JSON/SSE helpers, keepalive pump, and service_tier harmonization."""
from __future__ import annotations

import contextlib
import json
import math
import os
import socket
import threading
import time

try:
    import orjson as _ORJSON
except ImportError:
    _ORJSON = None

_orjson = _ORJSON


def _json_dumps_bytes(obj) -> bytes:
    if _ORJSON is not None:
        try:
            return _ORJSON.dumps(obj)
        except TypeError:
            pass
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _bin_token_ipc_enabled() -> bool:
    return os.environ.get("STRATA_BIN_TOKEN_IPC", "0").strip() == "1"


def _json_loads_body(raw: bytes):
    if _bin_token_ipc_enabled() and _ORJSON is not None:
        try:
            return _ORJSON.loads(raw)
        except Exception as exc:
            raise json.JSONDecodeError(str(exc), "", 0) from exc
    return json.loads(raw)


def _sse_keepalive_s() -> float:
    """Opt-in SSE `: keepalive\\n\\n` comment heartbeat interval in seconds (`STRATA_SSE_KEEPALIVE_S`, default 0)."""
    raw = os.environ.get("STRATA_SSE_KEEPALIVE_S", "0").strip()
    if not raw or raw == "0":
        return 0.0
    try:
        val = float(raw)
    except ValueError:
        return 0.0
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return max(0.05, val)


def harmonize_service_tier(req: dict | None) -> str | None:
    """Return normalized requested service_tier for AGX scheduling/telemetry without altering usage.service_tier."""
    if not isinstance(req, dict):
        return None
    raw = req.get("service_tier")
    if not isinstance(raw, str):
        return None
    val = raw.strip().lower()
    return val if val in ("auto", "default", "flex", "priority", "scale", "standard_only") else None


def apply_tcp_nodelay(sock) -> None:
    """Disable Nagle's algorithm on HTTP/SSE client sockets unless opted out."""
    if os.environ.get("STRATA_HTTP_TCP_NODELAY", "1").strip() == "0":
        return
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


class _SseKeepalivePump:
    """Opt-in background SSE `: keepalive\\n\\n` emitter (`STRATA_SSE_KEEPALIVE_S > 0`).

    Emits an SSE comment heartbeat every `interval_s` seconds while a stream waits in queue
    or runs a long cold prefill so upstream proxies/tunnels never hit idle read timeouts.
    """

    def __init__(self, interval_s: float, ensure_sse, wfile, cancel: threading.Event, on_disconnect, connection=None):
        self.interval_s = float(interval_s)
        self.lock = threading.Lock()
        self._ensure_sse = ensure_sse
        self._wfile = wfile
        self._cancel = cancel
        self._on_disconnect = on_disconnect
        self._connection = connection
        self._stop = threading.Event()
        self._stopped = False
        self._wedged = False
        self._last_tx = time.monotonic()
        self._thread: threading.Thread | None = None

    def start(self) -> "_SseKeepalivePump":
        self._last_tx = time.monotonic()
        t = threading.Thread(target=self._run, daemon=True, name="strata-sse-keepalive")
        self._thread = t
        t.start()
        return self

    def mark_tx(self) -> None:
        self._last_tx = time.monotonic()

    @property
    def wedged(self) -> bool:
        return self._wedged

    def stop(self, join_timeout: float | None = None) -> bool:
        """Stop the pump without racing `self._wfile`."""
        self._stop.set()
        if self.lock.acquire(blocking=False):
            try:
                self._stopped = True
            finally:
                self.lock.release()
        t = self._thread
        if t is not None and t.is_alive():
            timeout = max(1.0, min(5.0, self.interval_s * 2.0)) if join_timeout is None else max(0.0, float(join_timeout))
            t.join(timeout=timeout)
            if t.is_alive() and self._connection is not None:
                try:
                    self._connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                t.join(timeout=0.5)
            if t.is_alive():
                self._wedged = True
                return False
        with self.lock:
            self._stopped = True
        self._wedged = False
        return True

    @contextlib.contextmanager
    def post_loop_write_guard(self):
        """Hold `self.lock` around post-loop SSE/error writes when safe; yield False if wedged."""
        if self._wedged or (self._thread is not None and self._thread.is_alive()):
            yield False
            return
        with self.lock:
            self._stopped = True
            yield True

    def _run(self) -> None:
        while not self._stop.is_set() and not self._cancel.is_set():
            elapsed = time.monotonic() - self._last_tx
            wait = self.interval_s - elapsed
            if wait > 0.0:
                if self._stop.wait(timeout=wait):
                    return
                continue
            with self.lock:
                if self._stopped or self._stop.is_set() or self._cancel.is_set():
                    return
                if time.monotonic() - self._last_tx < self.interval_s:
                    continue
                try:
                    self._ensure_sse()
                    self._wfile.write(b": keepalive\n\n")
                    self._wfile.flush()
                    self._last_tx = time.monotonic()
                except (OSError, ValueError):
                    self._on_disconnect()
                    return


@contextlib.contextmanager
def _sse_post_loop_guard(ka_pump: _SseKeepalivePump | None):
    """Yield True under `ka_pump.lock` when post-loop `wfile` writes are safe, else False."""
    if ka_pump is None:
        yield True
        return
    with ka_pump.post_loop_write_guard() as can_write:
        yield can_write
