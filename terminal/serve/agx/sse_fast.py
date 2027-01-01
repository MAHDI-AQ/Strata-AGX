"""SSE keepalive pump (`STRATA_SSE_KEEPALIVE_S`), pre-compiled template SSE framing,
and micro-batched burst write coalescing (`STRATA_SSE_FAST_BATCH=1`, default=0).

Pre-encodes the invariant request envelope bytes once per request and JSON-escapes delta text
in CPython's C `encode_basestring`, avoiding per-token Python dict/`json.dumps` allocations
(each emitted SSE chunk still allocates a Python `bytes` frame).
"""
from __future__ import annotations

import contextlib
import heapq
from http.server import BaseHTTPRequestHandler
import json
from json.encoder import encode_basestring as _encode_json_str
import math
import os
import select
import selectors
import socket
import threading
import time
import uuid
from typing import Any, Callable, Iterable, Sequence
import weakref

SSE_KEEPALIVE_BYTES = b": keep-alive\n\n"
SSE_DONE_BYTES = b"data: [DONE]\n\n"
DEFAULT_HTTP_KEEPALIVE_TIMEOUT_S = 15
DEFAULT_HTTP_KEEPALIVE_MAX_REQS = 256


def sse_keepalive_s() -> float:
    raw = os.environ.get("STRATA_SSE_KEEPALIVE_S", "").strip()
    if not raw:
        return 0.0
    try:
        val = float(raw)
    except ValueError:
        return 0.0
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return max(0.05, val)


def sse_fast_batch_enabled() -> bool:
    """Opt-in pre-compiled template SSE framing & micro-batch coalescing (`STRATA_SSE_FAST_BATCH=1`)."""
    return os.environ.get("STRATA_SSE_FAST_BATCH", "0").strip() == "1"


def epoll_client_watch_enabled() -> bool:
    """Single shared `selectors.DefaultSelector` (`epoll`/OS selector) disconnect watcher.

    Active when `STRATA_EPOLL_CLIENT_WATCH=1`, or automatically with `STRATA_SSE_FAST_BATCH=1`
    unless explicitly disabled via `STRATA_EPOLL_CLIENT_WATCH=0`.
    """
    raw = os.environ.get("STRATA_EPOLL_CLIENT_WATCH")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in ("1", "true", "on", "yes")
    return sse_fast_batch_enabled()


_FAST_SSE_FRAME_TAG = object()
_DIRECT_SSE_TLS = threading.local()
_WAKE_SENTINEL = object()


_WIN_WS2_LIB: Any = None
_WIN_FIONREAD = 0x4004667F


def _win_sock_bytes_available(sock: Any) -> int | None:
    """Query unread bytes on a Windows socket via `ioctlsocket(FIONREAD)` without mutating socket timeout/FIONBIO."""
    global _WIN_WS2_LIB
    if os.name != "nt":
        return None
    try:
        import ctypes

        if _WIN_WS2_LIB is None:
            lib = ctypes.WinDLL("ws2_32", winmode=0x00000800)
            lib.ioctlsocket.argtypes = [ctypes.c_size_t, ctypes.c_long, ctypes.POINTER(ctypes.c_ulong)]
            lib.ioctlsocket.restype = ctypes.c_int
            _WIN_WS2_LIB = lib
        fd = sock.fileno()
        if fd < 0:
            return None
        avail = ctypes.c_ulong(0)
        rc = _WIN_WS2_LIB.ioctlsocket(ctypes.c_size_t(fd), ctypes.c_long(_WIN_FIONREAD), ctypes.byref(avail))
        if rc != 0:
            return None
        return int(avail.value)
    except (OSError, ValueError, TypeError, AttributeError):
        return None


class _WatchedClientEntry:
    __slots__ = ("sock", "cancel", "done", "on_disconnect", "io_lock")

    def __init__(self, sock: Any, cancel: threading.Event, done: threading.Event, on_disconnect: Callable[[], None]) -> None:
        self.sock = sock
        self.cancel = cancel
        self.done = done
        self.on_disconnect = on_disconnect
        self.io_lock = threading.Lock()


class _SharedDisconnectWatcher:
    """Single shared OS-selector (`epoll`/`kqueue`/`select`) disconnect watcher.

    Replaces 24-36 per-request 10 Hz polling threads (`240-360` GIL wakeups/sec) with ONE
    daemon thread sleeping at 0 Hz until a client socket signals FIN/EOF/RST or unregisters.
    Synchronous `unregister()` holds `self._lock` so HTTP/1.1 keep-alive Request #2 can NEVER
    race with a stale `MSG_PEEK`.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sel: selectors.BaseSelector | None = None
        self._wake_r: Any = None
        self._wake_w: Any = None
        self._wake_is_socket = False
        self._thread: threading.Thread | None = None
        self._entries: dict[int, _WatchedClientEntry] = {}

    def _ensure_started_locked(self) -> bool:
        if self._sel is not None and self._thread is not None and self._thread.is_alive():
            return True
        try:
            sel = selectors.DefaultSelector()
            if os.name == "nt":
                sr, sw = socket.socketpair()
                sr.setblocking(False)
                sw.setblocking(False)
                sel.register(sr, selectors.EVENT_READ, _WAKE_SENTINEL)
                self._wake_r, self._wake_w, self._wake_is_socket = sr, sw, True
            else:
                r_fd, w_fd = os.pipe()
                os.set_blocking(r_fd, False)
                os.set_blocking(w_fd, False)
                sel.register(r_fd, selectors.EVENT_READ, _WAKE_SENTINEL)
                self._wake_r, self._wake_w, self._wake_is_socket = r_fd, w_fd, False
            self._sel = sel
            t = threading.Thread(target=self._run, daemon=True, name="strata-client-watch-epoll")
            self._thread = t
            t.start()
            return True
        except Exception:
            return False

    def _wake_locked(self) -> None:
        w = self._wake_w
        if w is None:
            return
        try:
            if self._wake_is_socket:
                w.send(b"x")
            else:
                os.write(w, b"x")
        except OSError:
            pass

    def _drain_wake(self) -> None:
        r = self._wake_r
        if r is None:
            return
        try:
            if self._wake_is_socket:
                while r.recv(256):
                    pass
            else:
                while os.read(r, 256):
                    pass
        except OSError:
            pass

    def register(
        self,
        sock: Any,
        cancel: threading.Event,
        done: threading.Event,
        on_disconnect: Callable[[], None],
    ) -> _WatchedClientEntry | None:
        if sock is None:
            return None
        try:
            fd = sock.fileno()
            if fd < 0:
                return None
        except (OSError, ValueError, AttributeError):
            return None
        entry = _WatchedClientEntry(sock, cancel, done, on_disconnect)
        with self._lock:
            if not self._ensure_started_locked():
                return None
            assert self._sel is not None
            old = self._entries.pop(fd, None)
            if old is not None:
                try:
                    self._sel.unregister(old.sock)
                except (KeyError, ValueError, OSError):
                    pass
            try:
                self._sel.register(sock, selectors.EVENT_READ, entry)
            except (KeyError, ValueError, OSError):
                return None
            self._entries[fd] = entry
            self._wake_locked()
        return entry

    def unregister(self, entry: _WatchedClientEntry | None) -> None:
        if entry is None:
            return
        entry.done.set()
        with self._lock:
            sel = self._sel
            if sel is not None:
                try:
                    sel.unregister(entry.sock)
                except (KeyError, ValueError, OSError):
                    pass
            # Remove by identity even if fd already closed.
            try:
                fd = entry.sock.fileno()
            except (OSError, ValueError):
                fd = -1
            if fd >= 0 and self._entries.get(fd) is entry:
                del self._entries[fd]
            else:
                for k_fd, val in list(self._entries.items()):
                    if val is entry:
                        del self._entries[k_fd]
            self._wake_locked()
        with entry.io_lock:
            pass

    def active_count(self) -> int:
        with self._lock:
            return len(self._entries)

    def _run(self) -> None:
        while True:
            sel = self._sel
            if sel is None:
                return
            try:
                events = sel.select(timeout=1.0)
            except (OSError, ValueError):
                # Clean up any closed socket registrations safely under lock.
                with self._lock:
                    for fd, ent in list(self._entries.items()):
                        try:
                            if ent.done.is_set() or ent.cancel.is_set() or ent.sock.fileno() < 0:
                                sel.unregister(ent.sock)
                                del self._entries[fd]
                        except (KeyError, ValueError, OSError):
                            self._entries.pop(fd, None)
                time.sleep(0.01)
                continue

            to_fire: list[Callable[[], None]] = []
            for key, _mask in events:
                data = key.data
                if data is _WAKE_SENTINEL:
                    self._drain_wake()
                    continue
                entry: _WatchedClientEntry = data
                with self._lock:
                    if self._entries.get(key.fd) is not entry:
                        continue
                    if entry.done.is_set() or entry.cancel.is_set():
                        try:
                            sel.unregister(entry.sock)
                        except (KeyError, ValueError, OSError):
                            pass
                        if self._entries.get(key.fd) is entry:
                            self._entries.pop(key.fd, None)
                        continue
                    sock = entry.sock
                gone = False
                skip_unregister = False
                unreg_on_err = False
                peek_flags = socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)
                has_dontwait = hasattr(socket, "MSG_DONTWAIT")
                try:
                    if not has_dontwait:
                        # Never mutate shared socket timeout (settimeout(0.0) toggles FIONBIO and races wfile.write()).
                        if os.name == "nt":
                            with entry.io_lock:
                                if entry.done.is_set() or entry.cancel.is_set():
                                    skip_unregister = True
                                else:
                                    avail = _win_sock_bytes_available(sock)
                                    if avail is None:
                                        unreg_on_err = True
                                    else:
                                        gone = (avail == 0)
                        else:
                            unreg_on_err = True
                    else:
                        with entry.io_lock:
                            if entry.done.is_set() or entry.cancel.is_set():
                                skip_unregister = True
                            else:
                                peek = sock.recv(1, peek_flags)
                                gone = (peek == b"")
                except BlockingIOError:
                    skip_unregister = True
                except (ConnectionError, TimeoutError):
                    gone = True
                except (OSError, ValueError):
                    unreg_on_err = True
                if skip_unregister:
                    continue
                with self._lock:
                    if self._entries.get(key.fd) is not entry:
                        continue
                    # Either disconnected OR unread bytes (pipelined HTTP/1.1): unregister so epoll never busy-spins.
                    try:
                        sel.unregister(entry.sock)
                    except (KeyError, ValueError, OSError):
                        pass
                    self._entries.pop(key.fd, None)
                    if not unreg_on_err and gone and not entry.done.is_set():
                        entry.done.set()
                        to_fire.append(entry.on_disconnect)
            for cb in to_fire:
                try:
                    cb()
                except Exception:
                    pass


_SHARED_DISCONNECT_WATCHER = _SharedDisconnectWatcher()


def http_tcp_nodelay_enabled() -> bool:
    """Opt-in (`default=0`): enable `TCP_NODELAY` on every accepted HTTP socket (`STRATA_HTTP_TCP_NODELAY=1`)."""
    return os.environ.get("STRATA_HTTP_TCP_NODELAY", "0").strip().lower() in ("1", "true", "on", "yes")


def _enable_tcp_keepalive(conn: Any) -> None:
    """Enable TCP keepalive with short idle/probe intervals so dropped peers are detected."""
    try:
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    except OSError:
        return
    for opt_name, opt_val in (
        ("TCP_KEEPIDLE", 15),
        ("TCP_KEEPINTVL", 5),
        ("TCP_KEEPCNT", 3),
    ):
        opt = getattr(socket, opt_name, None)
        if opt is not None:
            try:
                conn.setsockopt(socket.IPPROTO_TCP, opt, opt_val)
            except OSError:
                pass


def http_keepalive_11_enabled() -> bool:
    """Opt-in (`default=0`): enable persistent HTTP/1.1 keep-alive connections (`STRATA_HTTP_KEEPALIVE_11=1`)."""
    return os.environ.get("STRATA_HTTP_KEEPALIVE_11", "0").strip().lower() in ("1", "true", "on", "yes")


def http_keepalive_timeout_s() -> float:
    """Idle keep-alive socket timeout between requests in seconds (`STRATA_HTTP_KEEPALIVE_TIMEOUT_S`, default 15)."""
    raw = os.environ.get("STRATA_HTTP_KEEPALIVE_TIMEOUT_S", "").strip()
    if not raw:
        return float(DEFAULT_HTTP_KEEPALIVE_TIMEOUT_S)
    try:
        val = float(raw)
    except ValueError:
        return float(DEFAULT_HTTP_KEEPALIVE_TIMEOUT_S)
    if not math.isfinite(val):
        return float(DEFAULT_HTTP_KEEPALIVE_TIMEOUT_S)
    return max(1.0, min(300.0, val))


def http_keepalive_max_reqs() -> int:
    """Max requests served per persistent HTTP/1.1 keep-alive connection (`STRATA_HTTP_KEEPALIVE_MAX_REQS`, default 256)."""
    raw = os.environ.get("STRATA_HTTP_KEEPALIVE_MAX_REQS", "").strip()
    if not raw:
        return DEFAULT_HTTP_KEEPALIVE_MAX_REQS
    try:
        val = int(raw)
    except ValueError:
        return DEFAULT_HTTP_KEEPALIVE_MAX_REQS
    return max(1, min(10000, val))


def validate_http11_request_framing(headers: Any) -> tuple[bool, str]:
    """RFC 9112 §6.1 / §6.3 request framing & smuggling validator for persistent HTTP/1.1 connections.

    Rejects:
      - Simultaneous `Transfer-Encoding` and `Content-Length` headers (CL.TE / TE.CL smuggling).
      - Multiple conflicting or malformed `Content-Length` values (including comma lists).
      - `Transfer-Encoding` whose final coding is not `chunked` or that repeats `chunked`.
    """
    if headers is None:
        return True, ""
    if hasattr(headers, "get_all"):
        te_list = [str(v) for v in (headers.get_all("Transfer-Encoding") or []) if v is not None]
        cl_list = [str(v) for v in (headers.get_all("Content-Length") or []) if v is not None]
    else:
        te_v = headers.get("Transfer-Encoding") if hasattr(headers, "get") else None
        cl_v = headers.get("Content-Length") if hasattr(headers, "get") else None
        te_list = [str(te_v)] if te_v is not None else []
        cl_list = [str(cl_v)] if cl_v is not None else []

    if te_list and cl_list:
        return False, "ambiguous HTTP/1.1 framing: both Transfer-Encoding and Content-Length present"

    if te_list:
        codings: list[str] = []
        for raw in te_list:
            for part in raw.split(","):
                c = part.strip().lower()
                if c:
                    codings.append(c)
        if not codings or codings[-1] != "chunked" or codings.count("chunked") > 1:
            return False, "unsupported or invalid Transfer-Encoding framing"

    if cl_list:
        parsed_vals: set[int] = set()
        for raw in cl_list:
            for part in raw.split(","):
                s = part.strip()
                if not s or not (s.isascii() and s.isdigit()):
                    return False, "invalid Content-Length header"
                parsed_vals.add(int(s))
        if len(parsed_vals) != 1:
            return False, "conflicting Content-Length headers"

    return True, ""


def _connection_header_tokens(headers: Any) -> set[str]:
    if headers is None:
        return set()
    if hasattr(headers, "get_all"):
        raw_vals = headers.get_all("Connection") or []
    else:
        v = headers.get("Connection") if hasattr(headers, "get") else None
        raw_vals = [v] if v is not None else []
    tokens: set[str] = set()
    for raw in raw_vals:
        for tok in str(raw).split(","):
            t = tok.strip().lower()
            if t:
                tokens.add(t)
    return tokens


class _KeepaliveTrackedChunkedWriter:
    """Thin wrapper around `_ChunkedWriter` recording write/finish errors so keep-alive closes cleanly."""

    def __init__(self, inner: Any, handler: Any) -> None:
        self._inner = inner
        self._handler = handler

    def write(self, data: bytes | bytearray | memoryview):
        try:
            return self._inner.write(data)
        except OSError:
            self._handler._agx_sse_had_error = True
            self._handler.close_connection = True
            raise

    def flush(self) -> None:
        try:
            self._inner.flush()
        except OSError:
            self._handler._agx_sse_had_error = True
            self._handler.close_connection = True
            raise

    def finish(self) -> None:
        was_finished = bool(getattr(self._inner, "_finished", False))
        try:
            self._inner.finish()
        except OSError:
            self._handler._agx_sse_had_error = True
            self._handler.close_connection = True
            raise
        if was_finished and self._handler._agx_sse_had_error:
            self._handler.close_connection = True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def sse_batch_window_ms() -> float:
    """Micro-batch coalescing window in ms (`STRATA_SSE_BATCH_MS`, default 1.5 ms, range 0.0..10.0)."""
    raw = os.environ.get("STRATA_SSE_BATCH_MS", "").strip()
    if not raw:
        return 1.5
    try:
        val = float(raw)
    except ValueError:
        return 1.5
    if not math.isfinite(val):
        return 1.5
    return max(0.0, min(10.0, val))


def sse_batch_max_frames() -> int:
    raw = os.environ.get("STRATA_SSE_BATCH_MAX_FRAMES", "").strip()
    if not raw:
        return 16
    try:
        val = int(raw)
    except ValueError:
        return 16
    return max(1, min(256, val))


def sse_batch_max_bytes() -> int:
    raw = os.environ.get("STRATA_SSE_BATCH_MAX_BYTES", "").strip()
    if not raw:
        return 8192
    try:
        val = int(raw)
    except ValueError:
        return 8192
    return max(256, min(131072, val))


class SseKeepalivePump:
    """Opt-in background SSE `: keepalive\n\n` emitter (`STRATA_SSE_KEEPALIVE_S > 0`).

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

    def start(self) -> "SseKeepalivePump":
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
def sse_post_loop_guard(ka_pump: SseKeepalivePump | None):
    """Yield True under `ka_pump.lock` when post-loop `wfile` writes are safe, else False."""
    if ka_pump is None:
        yield True
        return
    with ka_pump.post_loop_write_guard() as can_write:
        yield can_write


# =================================================================================================
# Pre-Compiled Template Fast SSE Framer + Micro-Batched Coalescing Writer
# =================================================================================================

class FastSseFramer:
    """Pre-compiled per-request SSE byte template framer avoiding per-token `json.dumps`.

    Pre-encodes the invariant `(id, object, created, model)` JSON envelope once per request and
    JSON-escapes ONLY the delta text via CPython's C `json.encoder.encode_basestring`, producing
    exact byte-for-byte OpenAI SSE wire compatibility (`data: {...}\\n\\n` + `[DONE]`).
    """

    __slots__ = (
        "cid",
        "created",
        "model",
        "obj",
        "_base_prefix",
        "_content_prefix",
        "_reasoning_prefix",
        "_delta_suffix",
        "_role_bytes",
        "_text_cmpl_prefix",
        "_text_cmpl_suffix",
        "_tool_args_prefixes",
        "_tool_args_suffix",
        "_finish_prefix",
        "_finish_suffix",
        "_usage_tail_prefix",
    )

    def __init__(
        self,
        cid: str,
        created: int,
        model: str,
        *,
        obj: str = "chat.completion.chunk",
    ) -> None:
        self.cid = str(cid)
        self.created = int(created)
        self.model = str(model)
        self.obj = str(obj)

        cid_j = _encode_json_str(self.cid)
        obj_j = _encode_json_str(self.obj)
        model_j = _encode_json_str(self.model)
        base_head = f'data: {{"id": {cid_j}, "object": {obj_j}, "created": {self.created}, "model": {model_j}, "choices": '
        self._base_prefix = base_head.encode("utf-8")

        self._content_prefix = self._base_prefix + b'[{"index": 0, "delta": {"content": '
        self._reasoning_prefix = self._base_prefix + b'[{"index": 0, "delta": {"reasoning_content": '
        self._delta_suffix = b'}, "finish_reason": null}]}\n\n'
        self._role_bytes = (
            self._base_prefix
            + b'[{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]}\n\n'
        )
        self._text_cmpl_prefix = self._base_prefix + b'[{"text": '
        self._text_cmpl_suffix = b', "index": 0, "logprobs": null, "finish_reason": null}]}\n\n'
        self._tool_args_prefixes: dict[int, bytes] = {}
        self._tool_args_suffix = b'}}]}, "finish_reason": null}]}\n\n'
        self._finish_prefix = self._base_prefix + b'[{"index": 0, "delta": {}, "finish_reason": '
        self._finish_suffix = b'}]}\n\n'
        self._usage_tail_prefix = self._base_prefix + b'[], "usage": '

    def matches(self, cid: str, created: int, model: str, obj: str) -> bool:
        return self.cid == cid and self.created == created and self.model == model and self.obj == obj

    def role_chunk_bytes(self) -> bytes:
        return self._role_bytes

    def format_content_delta(self, text: str) -> bytes:
        return self._content_prefix + _encode_json_str(text).encode("utf-8") + self._delta_suffix

    def format_reasoning_delta(self, text: str) -> bytes:
        return self._reasoning_prefix + _encode_json_str(text).encode("utf-8") + self._delta_suffix

    def format_text_completion_delta(self, text: str) -> bytes:
        return self._text_cmpl_prefix + _encode_json_str(text).encode("utf-8") + self._text_cmpl_suffix

    def format_tool_args_delta(self, index: int, arguments_delta: str) -> bytes:
        pfx = self._tool_args_prefixes.get(index)
        if pfx is None:
            pfx = (
                self._base_prefix
                + f'[{{"index": 0, "delta": {{"tool_calls": [{{"index": {int(index)}, "function": {{"arguments": '.encode("utf-8")
            )
            self._tool_args_prefixes[index] = pfx
        return pfx + _encode_json_str(arguments_delta).encode("utf-8") + self._tool_args_suffix

    def format_tool_start(self, index: int, call_id: str, name: str) -> bytes:
        id_b = _encode_json_str(str(call_id)).encode("utf-8")
        name_b = _encode_json_str(str(name)).encode("utf-8")
        return (
            self._base_prefix
            + f'[{{"index": 0, "delta": {{"tool_calls": [{{"index": {int(index)}, "id": '.encode("utf-8")
            + id_b
            + b', "type": "function", "function": {"name": '
            + name_b
            + b', "arguments": ""}}]}, "finish_reason": null}]}\n\n'
        )

    def format_tool_call_full(self, index: int, call_id: str, name: str, arguments: Any) -> bytes:
        args_str = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
        id_b = _encode_json_str(str(call_id)).encode("utf-8")
        name_b = _encode_json_str(str(name)).encode("utf-8")
        args_b = _encode_json_str(args_str).encode("utf-8")
        return (
            self._base_prefix
            + f'[{{"index": 0, "delta": {{"tool_calls": [{{"index": {int(index)}, "id": '.encode("utf-8")
            + id_b
            + b', "type": "function", "function": {"name": '
            + name_b
            + b', "arguments": '
            + args_b
            + b'}}]}, "finish_reason": null}]}\n\n'
        )

    def format_finish_chunk(
        self,
        finish_reason: str | None,
        *,
        usage: dict[str, Any] | None = None,
        timings: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        split_usage: bool = False,
    ) -> bytes:
        if usage is None and timings is None and not extra:
            fin_b = b"null" if finish_reason is None else _encode_json_str(str(finish_reason)).encode("utf-8")
            return self._finish_prefix + fin_b + self._finish_suffix

        chunk: dict[str, Any] = {
            "id": self.cid,
            "object": self.obj,
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        if usage is not None:
            chunk["usage"] = usage
        if timings is not None:
            chunk["timings"] = timings
        if extra:
            chunk.update(extra)
        return self.format_chunk(chunk, split_usage=split_usage)

    def format_chunk(self, chunk: dict[str, Any] | None, *, split_usage: bool = False) -> bytes:
        """Fast drop-in SSE encoder for any chunk dict from `openai_chunks` or `/v1/completions`."""
        if chunk is None:
            return SSE_KEEPALIVE_BYTES

        # Fast-path hot streaming chunks (zero json.dumps invocation!).
        if len(chunk) == 5 and "usage" not in chunk:
            choices = chunk.get("choices")
            if isinstance(choices, list) and len(choices) == 1:
                c0 = choices[0]
                if isinstance(c0, dict):
                    if self.obj == "chat.completion.chunk" and len(c0) == 3 and c0.get("index") == 0 and c0.get("finish_reason") is None:
                        delta = c0.get("delta")
                        if isinstance(delta, dict):
                            dlen = len(delta)
                            if dlen == 1:
                                if "content" in delta:
                                    val = delta["content"]
                                    if isinstance(val, str):
                                        return self._content_prefix + _encode_json_str(val).encode("utf-8") + self._delta_suffix
                                elif "reasoning_content" in delta:
                                    val = delta["reasoning_content"]
                                    if isinstance(val, str):
                                        return self._reasoning_prefix + _encode_json_str(val).encode("utf-8") + self._delta_suffix
                                elif "tool_calls" in delta:
                                    tcs = delta["tool_calls"]
                                    if isinstance(tcs, list) and len(tcs) == 1:
                                        tc0 = tcs[0]
                                        if (
                                            isinstance(tc0, dict)
                                            and len(tc0) == 2
                                            and "index" in tc0
                                            and "function" in tc0
                                        ):
                                            fn = tc0["function"]
                                            if isinstance(fn, dict) and len(fn) == 1 and "arguments" in fn and isinstance(fn["arguments"], str):
                                                return self.format_tool_args_delta(int(tc0["index"]), fn["arguments"])
                            elif dlen == 2 and delta.get("role") == "assistant" and delta.get("content") == "":
                                return self._role_bytes
                    elif (
                        self.obj == "text_completion"
                        and len(c0) == 4
                        and c0.get("index") == 0
                        and c0.get("logprobs") is None
                        and c0.get("finish_reason") is None
                        and isinstance(c0.get("text"), str)
                    ):
                        return self._text_cmpl_prefix + _encode_json_str(c0["text"]).encode("utf-8") + self._text_cmpl_suffix

        # Exact schema-preserving path for finish/usage/logprobs/tool_start/mcp/progress chunks.
        if split_usage and chunk.get("usage") is not None:
            head = {k: v for k, v in chunk.items() if k != "usage"}
            if self.obj == "text_completion":
                tail = {**chunk, "choices": []}
            else:
                tail = {
                    "id": chunk["id"],
                    "object": chunk["object"],
                    "created": chunk["created"],
                    "model": chunk["model"],
                    "choices": [],
                    "usage": chunk["usage"],
                }
            return (
                b"data: "
                + json.dumps(head, ensure_ascii=False).encode("utf-8")
                + b"\n\ndata: "
                + json.dumps(tail, ensure_ascii=False).encode("utf-8")
                + b"\n\n"
            )
        return b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n\n"


class _IdleFlushScheduler:
    """Single shared daemon timer heap flushing slow buffered SSE frames within `batch_window_s`.

    Avoids spawning an OS timer thread per burst while guaranteeing single slow tokens never
    stall indefinitely waiting for the next token or EOS.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._heap: list[tuple[float, int, weakref.ReferenceType[Any]]] = []
        self._seq = 0
        self._started = False

    def schedule(self, deadline: float, writer: "FastSseBatchWriter") -> None:
        wref = weakref.ref(writer)
        with self._cv:
            if not self._started:
                self._started = True
                th = threading.Thread(target=self._run, name="strata-sse-idle-flusher", daemon=True)
                th.start()
            self._seq += 1
            prev_top = self._heap[0][0] if self._heap else None
            heapq.heappush(self._heap, (deadline, self._seq, wref))
            if prev_top is None or deadline < prev_top:
                self._cv.notify()

    def _run(self) -> None:
        while True:
            due: list[weakref.ReferenceType[Any]] = []
            with self._cv:
                while not self._heap:
                    self._cv.wait()
                now = time.monotonic()
                while self._heap and self._heap[0][0] <= now:
                    due.append(heapq.heappop(self._heap)[2])
                if not due:
                    wait_s = self._heap[0][0] - now
                    if wait_s > 0.0:
                        self._cv.wait(timeout=wait_s)
                    continue
            for wref in due:
                writer = wref()
                if writer is not None:
                    writer._flush_if_expired(time.monotonic())


_IDLE_FLUSH_SCHEDULER = _IdleFlushScheduler()


class FastSseBatchWriter:
    """Micro-batched SSE socket writer coalescing burst frames into single `write` + `flush` syscalls.

    Invariants:
      - Zero TTFT penalty: the very first data frame flushes immediately.
      - Control/terminal frames (`flush_now=True`, keepalive, finish/usage, `[DONE]`) flush immediately.
      - Active decode bursts coalesce up to `batch_window_ms` (default 1.5 ms), `max_frames` (16),
        or `max_bytes` (8192), emitting ONE `b"".join(...)` + ONE `wfile.write` + ONE `wfile.flush`.
      - Bounded idle-flush timer flushes slow single tokens promptly once `batch_window_ms` elapses.
    """

    __slots__ = (
        "__weakref__",
        "_wfile",
        "batch_window_s",
        "max_frames",
        "max_bytes",
        "_clock",
        "_idle_flush",
        "_lock",
        "_buf",
        "_buf_bytes",
        "_batch_start",
        "_first_sent",
        "_closed",
        "_async_err",
        "frames_in",
        "writes_out",
        "flushes_out",
        "bytes_out",
    )

    def __init__(
        self,
        wfile: Any,
        *,
        batch_window_ms: float | None = None,
        max_frames: int | None = None,
        max_bytes: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        idle_flush: bool | None = None,
    ) -> None:
        self._wfile = wfile
        w_ms = sse_batch_window_ms() if batch_window_ms is None else max(0.0, float(batch_window_ms))
        self.batch_window_s = w_ms / 1000.0
        self.max_frames = sse_batch_max_frames() if max_frames is None else max(1, int(max_frames))
        self.max_bytes = sse_batch_max_bytes() if max_bytes is None else max(256, int(max_bytes))
        self._clock = clock
        self._idle_flush = (clock is time.monotonic) if idle_flush is None else bool(idle_flush)
        self._lock = threading.Lock()
        self._buf: list[bytes] = []
        self._buf_bytes = 0
        self._batch_start: float | None = None
        self._first_sent = False
        self._closed = False
        self._async_err: BaseException | None = None

        self.frames_in = 0
        self.writes_out = 0
        self.flushes_out = 0
        self.bytes_out = 0

    def _check_async_err_locked(self) -> None:
        if self._async_err is not None:
            err = self._async_err
            self._async_err = None
            raise err

    def write_frame(self, frame: bytes, *, flush_now: bool = False) -> None:
        if not frame:
            return
        schedule_deadline: float | None = None
        with self._lock:
            self._check_async_err_locked()
            self.frames_in += 1

            # Zero TTFT penalty: flush the very first frame immediately.
            if not self._first_sent:
                self._first_sent = True
                self._emit_raw_locked(frame)
                return

            if flush_now or self.batch_window_s <= 0.0 or self.max_frames <= 1:
                if self._buf:
                    self._buf.append(frame)
                    self._buf_bytes += len(frame)
                    self._flush_locked()
                else:
                    self._emit_raw_locked(frame)
                return

            now = self._clock()
            was_empty = not self._buf
            if was_empty:
                self._batch_start = now
            self._buf.append(frame)
            self._buf_bytes += len(frame)

            if (
                len(self._buf) >= self.max_frames
                or self._buf_bytes >= self.max_bytes
                or (self._batch_start is not None and (now - self._batch_start) >= self.batch_window_s)
            ):
                self._flush_locked()
            elif was_empty and self._idle_flush and not self._closed:
                schedule_deadline = time.monotonic() + self.batch_window_s

        if schedule_deadline is not None:
            _IDLE_FLUSH_SCHEDULER.schedule(schedule_deadline, self)

    def write_batch(self, frames: Sequence[bytes], *, flush_now: bool = True) -> None:
        """Coalesce a pre-formed sequence of SSE frames into a single `write` syscall."""
        schedule_deadline: float | None = None
        with self._lock:
            self._check_async_err_locked()
            if not frames:
                if flush_now and self._buf:
                    self._flush_locked()
                return
            self._first_sent = True
            self.frames_in += len(frames)
            if not self._buf and flush_now:
                payload = frames[0] if len(frames) == 1 else b"".join(frames)
                self._emit_raw_locked(payload)
                return
            was_empty = not self._buf
            if was_empty:
                self._batch_start = self._clock()
            for f in frames:
                if f:
                    self._buf.append(f)
                    self._buf_bytes += len(f)
            if flush_now or len(self._buf) >= self.max_frames or self._buf_bytes >= self.max_bytes:
                self._flush_locked()
            elif was_empty and self._buf and self._idle_flush and self.batch_window_s > 0.0 and not self._closed:
                schedule_deadline = time.monotonic() + self.batch_window_s

        if schedule_deadline is not None:
            _IDLE_FLUSH_SCHEDULER.schedule(schedule_deadline, self)

    def _flush_locked(self) -> int:
        if not self._buf:
            return 0
        payload = self._buf[0] if len(self._buf) == 1 else b"".join(self._buf)
        self._buf.clear()
        self._buf_bytes = 0
        self._batch_start = None
        self._emit_raw_locked(payload)
        return len(payload)

    def _flush_if_expired(self, now: float) -> int:
        with self._lock:
            if self._closed or not self._buf or self._batch_start is None:
                return 0
            # Re-check elapsed age using writer's own clock when real monotonic is used.
            cur = self._clock() if self._clock is time.monotonic else now
            if (cur - self._batch_start) < self.batch_window_s:
                return 0
            try:
                return self._flush_locked()
            except BaseException as exc:  # noqa: BLE001
                self._async_err = exc
                return 0

    def flush(self) -> int:
        with self._lock:
            self._check_async_err_locked()
            return self._flush_locked()

    def write_done(self) -> None:
        """Flush any buffered frames together with `data: [DONE]\\n\\n` in one write syscall."""
        with self._lock:
            self._check_async_err_locked()
            if self._buf:
                self._buf.append(SSE_DONE_BYTES)
                self._buf_bytes += len(SSE_DONE_BYTES)
                self._flush_locked()
            else:
                self._emit_raw_locked(SSE_DONE_BYTES)

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def _emit_raw_locked(self, payload: bytes) -> None:
        self._wfile.write(payload)
        self._wfile.flush()
        self.writes_out += 1
        self.flushes_out += 1
        self.bytes_out += len(payload)


def _chunk_needs_immediate_flush(chunk: dict[str, Any] | None) -> bool:
    if chunk is None:
        return True
    if "usage" in chunk or "prompt_progress" in chunk or "strata_mcp" in chunk:
        return True
    choices = chunk.get("choices")
    if isinstance(choices, list) and choices:
        c0 = choices[0]
        if isinstance(c0, dict):
            if c0.get("finish_reason") is not None:
                return True
            delta = c0.get("delta")
            if isinstance(delta, dict) and ("role" in delta or "tool_calls" in delta):
                # Flush role & tool_start promptly; tool_args can micro-batch.
                tcs = delta.get("tool_calls")
                if tcs is None:
                    return True
                if isinstance(tcs, list) and tcs and isinstance(tcs[0], dict) and "id" in tcs[0]:
                    return True
    return False


def write_openai_sse_stream(
    chunks: Iterable[dict[str, Any] | None],
    wfile: Any,
    *,
    split_usage: bool = False,
    batch_window_ms: float | None = None,
    max_frames: int | None = None,
    max_bytes: int | None = None,
    write_done: bool = False,
    framer: FastSseFramer | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastSseBatchWriter:
    """Stream OpenAI chat/text completion chunks using `FastSseFramer` + `FastSseBatchWriter`."""
    writer = FastSseBatchWriter(
        wfile,
        batch_window_ms=batch_window_ms,
        max_frames=max_frames,
        max_bytes=max_bytes,
        clock=clock,
    )
    active_framer = framer
    try:
        for c in chunks:
            if c is None:
                writer.write_frame(SSE_KEEPALIVE_BYTES, flush_now=True)
                continue
            if isinstance(c, tuple) and len(c) == 3 and c[0] is _FAST_SSE_FRAME_TAG:
                writer.write_frame(c[1], flush_now=bool(c[2]))
                continue
            cid = c.get("id")
            created = c.get("created")
            model = c.get("model")
            obj = c.get("object", "chat.completion.chunk")
            if cid is not None and created is not None and model is not None:
                if active_framer is None or not active_framer.matches(str(cid), int(created), str(model), str(obj)):
                    active_framer = FastSseFramer(str(cid), int(created), str(model), obj=str(obj))
            if active_framer is not None:
                frame = active_framer.format_chunk(c, split_usage=split_usage)
            else:
                frame = b"data: " + json.dumps(c, ensure_ascii=False).encode("utf-8") + b"\n\n"
            writer.write_frame(frame, flush_now=_chunk_needs_immediate_flush(c))
        if write_done:
            writer.write_done()
        else:
            writer.flush()
    finally:
        writer.close()
    return writer


class _FastSseStreamDrainer:
    """Zero-hunk `server.py` adapter returned from `_capture()` when `STRATA_SSE_FAST_BATCH=1`.

    On first iteration (strictly AFTER `Handler._sse()` upgrades `self.wfile`), drains the
    underlying chunk generator directly through `FastSseFramer` + `FastSseBatchWriter`, then
    stops cleanly so `server.py` emits `data: [DONE]\\n\\n` and keeps all error handlers intact.
    """

    def __init__(self, items: Any, handler: Any, *, split_usage: bool) -> None:
        self._items = items
        self._handler = handler
        self._split_usage = bool(split_usage)
        self._done = False

    def __iter__(self) -> "_FastSseStreamDrainer":
        return self

    def __next__(self) -> Any:
        if self._done:
            raise StopIteration
        self._done = True
        self._handler._agx_last_sse_writer = write_openai_sse_stream(
            self._items,
            self._handler.wfile,
            split_usage=self._split_usage,
            write_done=False,
        )
        raise StopIteration

    def close(self) -> None:
        close_fn = getattr(self._items, "close", None)
        if callable(close_fn):
            close_fn()


_SERVER_NS: dict[str, Any] = {}


def _refresh_env_settings(cfg: dict | None = None) -> None:
    """Sync SSE keepalive, fast batch, and HTTP/1.1 keep-alive env settings into server namespace."""
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k in (
            "STRATA_SSE_KEEPALIVE_S",
            "STRATA_SSE_FAST_BATCH",
            "STRATA_SSE_BATCH_MS",
            "STRATA_SSE_BATCH_MAX_FRAMES",
            "STRATA_SSE_BATCH_MAX_BYTES",
            "STRATA_HTTP_TCP_NODELAY",
            "STRATA_HTTP_KEEPALIVE_11",
            "STRATA_HTTP_KEEPALIVE_TIMEOUT_S",
            "STRATA_HTTP_KEEPALIVE_MAX_REQS",
        ):
            if k in cfg["env"] and cfg["env"][k] is not None:
                os.environ.setdefault(k, str(cfg["env"][k]))
    _SERVER_NS["SSE_KEEPALIVE_S"] = sse_keepalive_s()
    _SERVER_NS["SSE_FAST_BATCH"] = sse_fast_batch_enabled()
    _SERVER_NS["HTTP_TCP_NODELAY"] = http_tcp_nodelay_enabled()
    _SERVER_NS["HTTP_KEEPALIVE_11"] = http_keepalive_11_enabled()
    _SERVER_NS["HTTP_KEEPALIVE_TIMEOUT_S"] = http_keepalive_timeout_s()
    _SERVER_NS["HTTP_KEEPALIVE_MAX_REQS"] = http_keepalive_max_reqs()


class _KeepaliveLockedWriter:
    """Thread-safe proxy around `_ChunkedWriter` serializing main-thread SSE writes with `SseKeepalivePump`."""

    def __init__(self, inner: Any, pump: SseKeepalivePump) -> None:
        self._inner = inner
        self._pump = pump

    def write(self, data: bytes | bytearray | memoryview):
        with self._pump.lock:
            res = self._inner.write(data)
            self._pump.mark_tx()
            return res

    def flush(self) -> None:
        with self._pump.lock:
            self._inner.flush()
            self._pump.mark_tx()

    def writelines(self, lines: Iterable[bytes]) -> None:
        with self._pump.lock:
            self._inner.writelines(lines)
            self._pump.mark_tx()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def install(server_ns: dict[str, Any]) -> None:
    global _SERVER_NS
    _SERVER_NS = server_ns
    if server_ns.get("_agx_sse_fast_installed"):
        _refresh_env_settings()
        return
    _refresh_env_settings()
    server_ns["_sse_keepalive_s"] = sse_keepalive_s
    server_ns["_SseKeepalivePump"] = SseKeepalivePump
    server_ns["_sse_post_loop_guard"] = sse_post_loop_guard
    server_ns["_sse_fast_batch_enabled"] = sse_fast_batch_enabled
    server_ns["_http_tcp_nodelay_enabled"] = http_tcp_nodelay_enabled
    server_ns["_http_keepalive_11_enabled"] = http_keepalive_11_enabled
    server_ns["_http_keepalive_timeout_s"] = http_keepalive_timeout_s
    server_ns["_http_keepalive_max_reqs"] = http_keepalive_max_reqs
    server_ns["validate_http11_request_framing"] = validate_http11_request_framing
    server_ns["FastSseFramer"] = FastSseFramer
    server_ns["FastSseBatchWriter"] = FastSseBatchWriter
    server_ns["write_openai_sse_stream"] = write_openai_sse_stream
    server_ns["epoll_client_watch_enabled"] = epoll_client_watch_enabled
    server_ns["_SHARED_DISCONNECT_WATCHER"] = _SHARED_DISCONNECT_WATCHER

    # A1: Emit each HTTP chunk in a single `write(hdr + data + b"\r\n")` call rather than 3-segment `writelines`.
    ChunkedWriter = server_ns.get("_ChunkedWriter")
    if ChunkedWriter is not None and not getattr(ChunkedWriter, "_agx_writelines_patched", False):
        def _agx_chunked_write(self, data: bytes) -> int:
            if not data or self._finished:
                return 0
            hdr = f"{len(data):x}\r\n".encode("ascii")
            try:
                self._raw.write(hdr + data + b"\r\n")
            except OSError:
                self._finished = True
                raise
            return len(data)

        ChunkedWriter.write = _agx_chunked_write
        ChunkedWriter._agx_writelines_patched = True

    # A1: Direct `Event -> FastSseFramer` bypass inside `openai_chunks` when `_DIRECT_SSE_TLS.active` is set
    # (live streaming `/v1/chat/completions` with `STRATA_SSE_FAST_BATCH=1`, no logprobs/monitor/validator/progress/MCP).
    orig_openai_chunks = server_ns.get("openai_chunks")
    if callable(orig_openai_chunks) and not getattr(orig_openai_chunks, "_agx_direct_sse_wrapped", False):
        SERVICE_TIER_REPORTED = server_ns.get("SERVICE_TIER_REPORTED", "default")
        EngineDied = server_ns["EngineDied"]
        top_logprobs = server_ns["top_logprobs"]

        def _agx_openai_chunks(svc: Any, req: dict, ids, thinking, tools, max_new, cancel, run=None, force=None):
            direct_cfg = getattr(_DIRECT_SSE_TLS, "cfg", None)
            if (
                direct_cfg is None
                or run is not None
                or req.get("return_progress")
                or top_logprobs(req) is not None
            ):
                yield from orig_openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run, force=force)
                return

            split_usage = bool(direct_cfg[0])
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            model = svc.model_for(req)
            framer = FastSseFramer(cid, created, model)
            opened = False
            calls = 0
            streamed: dict[str, int] = {}
            finished: set[str] = set()
            answered_done = False
            born = getattr(svc.engine, "gen", None)

            for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, declared_only=True):
                born = getattr(svc.engine, "gen", born)
                if kind == "ping":
                    yield None
                elif kind == "event":
                    ev = x
                    ek = ev.kind
                    if ek == "reasoning" and ev.text:
                        if not opened:
                            opened = True
                            yield (_FAST_SSE_FRAME_TAG, framer.role_chunk_bytes(), True)
                        yield (_FAST_SSE_FRAME_TAG, framer.format_reasoning_delta(ev.text), False)
                    elif ek == "content" and ev.text:
                        if not opened:
                            opened = True
                            yield (_FAST_SSE_FRAME_TAG, framer.role_chunk_bytes(), True)
                        yield (_FAST_SSE_FRAME_TAG, framer.format_content_delta(ev.text), False)
                    elif ek == "tool_start":
                        idx_c = calls
                        streamed[ev.call.id] = idx_c
                        calls += 1
                        if not opened:
                            opened = True
                            yield (_FAST_SSE_FRAME_TAG, framer.role_chunk_bytes(), True)
                        yield (_FAST_SSE_FRAME_TAG, framer.format_tool_start(idx_c, ev.call.id, ev.call.name), True)
                    elif ek == "tool_args":
                        if not opened:
                            opened = True
                            yield (_FAST_SSE_FRAME_TAG, framer.role_chunk_bytes(), True)
                        yield (_FAST_SSE_FRAME_TAG, framer.format_tool_args_delta(streamed[ev.call.id], ev.text), False)
                    elif ek == "tool_call" and ev.call.id in streamed:
                        finished.add(ev.call.id)
                    elif ek == "tool_call":
                        if not opened:
                            opened = True
                            yield (_FAST_SSE_FRAME_TAG, framer.role_chunk_bytes(), True)
                        yield (
                            _FAST_SSE_FRAME_TAG,
                            framer.format_tool_call_full(calls, ev.call.id, ev.call.name, ev.call.arguments),
                            True,
                        )
                        calls += 1
                else:
                    answered_done = True
                    if not opened:
                        opened = True
                        yield (_FAST_SSE_FRAME_TAG, framer.role_chunk_bytes(), True)
                    whole = calls and streamed.keys() <= finished
                    finish = (
                        "tool_calls"
                        if whole and x["finish"] == "stop"
                        else {"cancel": "stop"}.get(x["finish"], x["finish"])
                    )
                    pt = x.get("prompt_tokens", len(ids))
                    usage = {
                        "prompt_tokens": pt,
                        "completion_tokens": x["completion_tokens"],
                        "total_tokens": pt + x["completion_tokens"],
                        "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0},
                        "completion_tokens_details": {"reasoning_tokens": x.get("reasoning_tokens") or 0},
                        "service_tier": SERVICE_TIER_REPORTED,
                    }
                    if req.get("strata_predict"):
                        got = getattr(svc.engine, "last", None) or {}
                        if got.get("pred_drafted") and "pred_accepted" in got:
                            usage["completion_tokens_details"].update(
                                accepted_prediction_tokens=got["pred_accepted"],
                                rejected_prediction_tokens=max(0, got["pred_drafted"] - got["pred_accepted"]),
                            )
                    extra: dict[str, Any] = {}
                    if x.get("rejected_tool_calls"):
                        extra["strata_rejected_tool_calls"] = x["rejected_tool_calls"]
                    if x.get("unread_tool_markup"):
                        extra["strata_unread_tool_markup"] = x["unread_tool_markup"]
                    frame = framer.format_finish_chunk(
                        finish,
                        usage=usage,
                        timings=x.get("timings"),
                        extra=extra or None,
                        split_usage=split_usage,
                    )
                    yield (_FAST_SSE_FRAME_TAG, frame, True)
            if not answered_done and not cancel.is_set():
                print(
                    "[strata] a request ended without an answer and without a finish reason; it is answered as an error",
                    flush=True,
                )
                ended = svc.end_engine_if_unchanged(born)
                lost = EngineDied("the engine ended the request without an answer")
                lost.restarts = bool(ended)
                raise lost

        _agx_openai_chunks._agx_direct_sse_wrapped = True
        server_ns["openai_chunks"] = _agx_openai_chunks

    orig_make_handler = server_ns.get("make_handler")
    if callable(orig_make_handler):
        def _agx_fast_sse_make_handler(svc: Any):
            BaseHandler = orig_make_handler(svc)

            class AgxFastSseHandler(BaseHandler):
                _agx_fast_sse_ctx: tuple[bool, bool] | None = None
                _agx_last_sse_writer: FastSseBatchWriter | None = None
                _agx_ka_cancel: threading.Event | None = None
                _agx_ka_pump: SseKeepalivePump | None = None
                _agx_ka_reqs: int = 0
                _agx_ka_eligible: bool = False
                _agx_ka_active: bool = False
                _agx_watch_thread: threading.Thread | None = None
                _agx_watch_entry: _WatchedClientEntry | None = None
                _agx_resp_code: int = 0
                _agx_resp_has_cl: bool = False
                _agx_resp_has_chunked: bool = False
                _agx_in_sse: bool = False
                _agx_sse_had_error: bool = False

                def setup(self):
                    super().setup()
                    self._agx_ka_reqs = 0
                    self._agx_ka_eligible = False
                    self._agx_ka_active = False
                    self._agx_watch_thread = None
                    self._agx_watch_entry = None
                    conn = getattr(self, "connection", None)
                    if conn is not None:
                        if http_tcp_nodelay_enabled():
                            try:
                                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                            except OSError:
                                pass
                        _enable_tcp_keepalive(conn)

                def _agx_join_watch_client(self) -> None:
                    done = getattr(self, "watch_done", None)
                    if done is not None:
                        done.set()
                    ent = self._agx_watch_entry
                    self._agx_watch_entry = None
                    if ent is not None:
                        _SHARED_DISCONNECT_WATCHER.unregister(ent)
                    t = self._agx_watch_thread
                    self._agx_watch_thread = None
                    if t is not None and t.is_alive():
                        t.join(timeout=2.0)
                        if t.is_alive():
                            # Fail closed: never allow Request #2 while a watcher still touches this socket.
                            self.close_connection = True
                    self.watch_done = None
                    self.cancel_event = None

                def handle_one_request(self):
                    ka_on = http_keepalive_11_enabled()
                    self._agx_ka_active = ka_on
                    self._agx_ka_eligible = False
                    self._agx_resp_code = 0
                    self._agx_resp_has_cl = False
                    self._agx_resp_has_chunked = False
                    self._agx_in_sse = False
                    self._agx_sse_had_error = False
                    if ka_on:
                        self.protocol_version = "HTTP/1.1"
                        self.body_read = False
                        self.record = None
                        if self._agx_ka_reqs > 0:
                            conn = getattr(self, "connection", None)
                            if conn is not None:
                                try:
                                    conn.settimeout(http_keepalive_timeout_s())
                                except OSError:
                                    pass
                    try:
                        super().handle_one_request()
                    finally:
                        self._agx_stop_keepalive()
                        if self._agx_watch_entry is not None:
                            self._agx_join_watch_client()
                        elif ka_on:
                            self._agx_join_watch_client()
                        if ka_on:
                            sse_unfinished = (
                                self._sse_writer is not None
                                and not bool(getattr(self._sse_writer, "_finished", False))
                            )
                            if self._agx_sse_had_error or not self._agx_ka_eligible or sse_unfinished:
                                self.close_connection = True
                            if self._agx_ka_reqs >= http_keepalive_max_reqs():
                                self.close_connection = True
                            if not self.close_connection:
                                self.protocol_version = "HTTP/1.1"

                def parse_request(self):
                    if self._agx_ka_active:
                        self.protocol_version = "HTTP/1.1"
                    ok = super().parse_request()
                    if not ok:
                        if self._agx_ka_active:
                            self._agx_ka_eligible = False
                            self.close_connection = True
                        return False
                    if not self._agx_ka_active:
                        return True
                    # Restore active request stall timeout once request line + headers arrived.
                    conn = getattr(self, "connection", None)
                    if conn is not None:
                        try:
                            conn.settimeout(self.timeout)
                        except OSError:
                            pass
                    self._agx_ka_reqs += 1
                    valid_framing, err_msg = validate_http11_request_framing(self.headers)
                    if not valid_framing:
                        self._agx_ka_eligible = False
                        self.close_connection = True
                        if hasattr(self, "_json"):
                            self._json(400, {"error": {"type": "invalid_request_error", "message": err_msg}})
                        else:
                            self.send_error(400, err_msg)
                        return False
                    conn_tokens = _connection_header_tokens(self.headers)
                    req_ver = getattr(self, "request_version", "HTTP/1.0")
                    max_reqs = http_keepalive_max_reqs()
                    self._agx_ka_eligible = (
                        req_ver == "HTTP/1.1"
                        and "close" not in conn_tokens
                        and self._agx_ka_reqs < max_reqs
                    )
                    self.close_connection = not self._agx_ka_eligible
                    return True

                def send_response(self, code, message=None):
                    self._agx_resp_code = int(code)
                    self._agx_resp_has_cl = False
                    self._agx_resp_has_chunked = False
                    super().send_response(code, message)

                def send_header(self, keyword, value):
                    if self._agx_ka_active:
                        kl = str(keyword).lower()
                        if kl == "content-length":
                            self._agx_resp_has_cl = True
                        elif kl == "transfer-encoding" and "chunked" in str(value).lower():
                            self._agx_resp_has_chunked = True
                    super().send_header(keyword, value)

                def end_headers(self):
                    if not self._agx_ka_active:
                        return super().end_headers()
                    code = self._agx_resp_code
                    frame_safe = (
                        self._agx_resp_has_cl
                        or self._agx_resp_has_chunked
                        or code in (204, 304)
                        or (100 <= code < 200)
                    )
                    fatal_status = code in (400, 408, 413, 414, 431, 500, 503)
                    keep_alive = (
                        self._agx_ka_eligible
                        and frame_safe
                        and not fatal_status
                        and not self._agx_sse_had_error
                        and (not self.close_connection or self._agx_in_sse)
                    )
                    # Strip any prior `Connection:` / `Keep-Alive:` headers (e.g. `_sse()`'s `Connection: close`).
                    hbuf = getattr(self, "_headers_buffer", None)
                    if isinstance(hbuf, list):
                        self._headers_buffer = [
                            line for line in hbuf
                            if not line.lower().startswith((b"connection:", b"keep-alive:"))
                        ]
                    if keep_alive:
                        self.close_connection = False
                        rem = max(0, http_keepalive_max_reqs() - self._agx_ka_reqs)
                        ka_to = int(round(http_keepalive_timeout_s()))
                        BaseHTTPRequestHandler.send_header(self, "Connection", "keep-alive")
                        BaseHTTPRequestHandler.send_header(self, "Keep-Alive", f"timeout={ka_to}, max={rem}")
                    else:
                        self._agx_ka_eligible = False
                        self.close_connection = True
                        BaseHTTPRequestHandler.send_header(self, "Connection", "close")
                    BaseHTTPRequestHandler.end_headers(self)

                def _drain_body(self):
                    if not self._agx_ka_active:
                        return super()._drain_body()
                    headers = getattr(self, "headers", None)
                    if self.body_read or headers is None or self.close_connection or not self._agx_ka_eligible:
                        return
                    if self._chunked():
                        try:
                            lim = _SERVER_NS.get("body_limit", lambda: 64 * 1024 * 1024)()
                            self._read_chunked(lim, keep=False, deadline=time.monotonic() + self.DRAIN_SECONDS)
                            self.body_read = True
                        except Exception:
                            self._agx_ka_eligible = False
                            self.close_connection = True
                        return
                    try:
                        left = int(headers.get("Content-Length", 0))
                    except ValueError:
                        self._agx_ka_eligible = False
                        self.close_connection = True
                        return
                    if left <= 0:
                        self.body_read = True
                        return
                    deadline = time.monotonic() + self.DRAIN_SECONDS
                    try:
                        while left > 0 and (wait := deadline - time.monotonic()) > 0:
                            self.connection.settimeout(wait)
                            piece = self.rfile.read1(min(left, 1 << 20))
                            if not piece:
                                break
                            left -= len(piece)
                    except OSError:
                        pass
                    if left > 0:
                        # Incomplete drain: NEVER reuse TCP stream with unread bytes from Request #1.
                        self._agx_ka_eligible = False
                        self.close_connection = True
                    else:
                        self.body_read = True

                def _watch_client(self, cancel):
                    self._agx_ka_cancel = cancel
                    if epoll_client_watch_enabled():
                        done = self.watch_done = threading.Event()
                        self.cancel_event = cancel
                        cancel._strata_key = getattr(self, "key_id", None)
                        status_lock = getattr(svc, "status_lock", None)
                        active_cancels = getattr(svc, "active_cancels", None)
                        if status_lock is not None and active_cancels is not None:
                            with status_lock:
                                active_cancels.add(cancel)

                        def _on_disc() -> None:
                            if hasattr(self, "_note"):
                                self._note(outcome="disconnected")
                            if hasattr(svc, "note_client_disconnect"):
                                svc.note_client_disconnect(
                                    cancel,
                                    "the client closed its connection (seen by shared epoll watcher)",
                                )
                            else:
                                cancel.set()

                        ent = _SHARED_DISCONNECT_WATCHER.register(self.connection, cancel, done, _on_disc)
                        if ent is not None:
                            self._agx_watch_entry = ent
                            return
                    if not self._agx_ka_active:
                        return super()._watch_client(cancel)
                    done = self.watch_done = threading.Event()
                    self.cancel_event = cancel
                    cancel._strata_key = getattr(self, "key_id", None)
                    status_lock = getattr(svc, "status_lock", None)
                    active_cancels = getattr(svc, "active_cancels", None)
                    if status_lock is not None and active_cancels is not None:
                        with status_lock:
                            active_cancels.add(cancel)
                    sock = self.connection

                    def _watch_keepalive():
                        while not done.wait(0.1) and not cancel.is_set():
                            if done.is_set():
                                return
                            try:
                                readable, _, _ = select.select([sock], [], [], 0)
                                if done.is_set():
                                    return
                                gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                            except (ConnectionError, TimeoutError):
                                gone = True
                            except (OSError, ValueError):
                                return
                            if gone and not done.is_set():
                                if hasattr(self, "_note"):
                                    self._note(outcome="disconnected")
                                if hasattr(svc, "note_client_disconnect"):
                                    svc.note_client_disconnect(
                                        cancel,
                                        "the client closed its connection (seen by keep-alive client watcher)",
                                    )
                                else:
                                    cancel.set()
                                return

                    t = threading.Thread(target=_watch_keepalive, daemon=True, name="strata-client-watch")
                    self._agx_watch_thread = t
                    t.start()

                def _sse(self):
                    self._agx_in_sse = True
                    try:
                        super()._sse()
                    finally:
                        self._agx_in_sse = False
                    if self._agx_ka_active and self._sse_writer is not None:
                        tracked = _KeepaliveTrackedChunkedWriter(self._sse_writer, self)
                        self._sse_writer = tracked
                        self.wfile = tracked
                        if self._agx_ka_eligible and not self._agx_sse_had_error:
                            self.close_connection = False
                    ka_s = sse_keepalive_s()
                    if ka_s > 0.0 and self._agx_ka_pump is None:
                        cancel_ev = self._agx_ka_cancel
                        if cancel_ev is None:
                            cancel_ev = threading.Event()
                            self._agx_ka_cancel = cancel_ev
                        raw_wfile = self.wfile

                        def _on_ka_disconnect() -> None:
                            cancel_ev.set()

                        pump = SseKeepalivePump(
                            ka_s,
                            lambda: None,
                            raw_wfile,
                            cancel_ev,
                            _on_ka_disconnect,
                            connection=getattr(self, "connection", None),
                        )
                        self._agx_ka_pump = pump
                        self.wfile = _KeepaliveLockedWriter(raw_wfile, pump)
                        pump.start()

                def _agx_stop_keepalive(self) -> None:
                    pump = self._agx_ka_pump
                    self._agx_ka_pump = None
                    self._agx_ka_cancel = None
                    if pump is not None:
                        pump.stop()
                        cur_w = getattr(self, "wfile", None)
                        if isinstance(cur_w, _KeepaliveLockedWriter):
                            self.wfile = cur_w._inner

                def _openai(self, req: dict[str, Any]):
                    use_fast = sse_fast_batch_enabled() and isinstance(req, dict) and bool(req.get("stream"))
                    use_direct = False
                    if use_fast:
                        stream_options = req.get("stream_options")
                        split_usage = isinstance(stream_options, dict) and bool(stream_options.get("include_usage"))
                        self._agx_fast_sse_ctx = (True, split_usage)
                        use_direct = (
                            getattr(self, "record", None) is None
                            and req.get("response_format") is None
                            and not req.get("strata_mcp")
                            and not req.get("return_progress")
                        )
                        if use_direct:
                            _DIRECT_SSE_TLS.cfg = (split_usage,)
                    try:
                        return super()._openai(req)
                    finally:
                        if use_direct:
                            _DIRECT_SSE_TLS.cfg = None
                        self._agx_fast_sse_ctx = None
                        self._agx_stop_keepalive()

                def _completions(self, req: dict[str, Any]):
                    use_fast = sse_fast_batch_enabled() and isinstance(req, dict) and bool(req.get("stream"))
                    if use_fast:
                        stream_options = req.get("stream_options")
                        split_usage = isinstance(stream_options, dict) and bool(stream_options.get("include_usage"))
                        self._agx_fast_sse_ctx = (True, split_usage)
                    try:
                        return super()._completions(req)
                    finally:
                        self._agx_fast_sse_ctx = None
                        self._agx_stop_keepalive()

                def _responses(self, req: dict[str, Any]):
                    try:
                        return super()._responses(req)
                    finally:
                        self._agx_stop_keepalive()

                def _anthropic(self, req: dict[str, Any]):
                    try:
                        return super()._anthropic(req)
                    finally:
                        self._agx_stop_keepalive()

                def _capture(self, items: Any, api: str):
                    captured = super()._capture(items, api)
                    ctx = self._agx_fast_sse_ctx
                    if ctx is not None and ctx[0] and api in ("openai", "completions"):
                        return _FastSseStreamDrainer(captured, self, split_usage=ctx[1])
                    return captured

            return AgxFastSseHandler

        server_ns["make_handler"] = _agx_fast_sse_make_handler
    server_ns["_agx_sse_fast_installed"] = True
