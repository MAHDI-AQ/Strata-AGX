"""Runtime bridge binding terminal/serve/agx/ to the host serve.server namespace.

Allows AGX methods extracted into terminal/serve/agx/ to resolve module-level flags
(e.g. BATCH_ADMIT, ADMIT_FIFO, _ORJSON) through serve.server so existing unit tests
that call unittest.mock.patch.object(server, "BATCH_ADMIT", True) keep working cleanly.
"""
from __future__ import annotations

from typing import Any

_SERVER_NS: dict[str, Any] = {}


def bind_server_ns(ns: dict[str, Any]) -> None:
    """Bind the live globals() dict of serve.server."""
    _SERVER_NS.clear()
    _SERVER_NS.update(ns)
    # Keep a live reference to the dict itself for mutation visibility!
    global _LIVE_NS
    _LIVE_NS = ns


_LIVE_NS: dict[str, Any] = {}


def srv_ns() -> dict[str, Any]:
    return _LIVE_NS if _LIVE_NS else _SERVER_NS


def srv_get(name: str, default: Any = None) -> Any:
    return srv_ns().get(name, default)


def srv_set(name: str, value: Any) -> None:
    if _LIVE_NS:
        _LIVE_NS[name] = value
    _SERVER_NS[name] = value
