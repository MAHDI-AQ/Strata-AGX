"""Opt-in Gem #2 BurstEdit OpenAI `prediction` shadow view (`STRATA_BURST_EDIT=1`, default 0).

Parses standard OpenAI `prediction` (`{"type": "content", "content": "..."}` or content-part list),
encodes up to 16,384 tokens cleanly via the loaded tokenizer, and forwards sideband `pred_ids=`
on `BGENB`/`BGEND`/`BGEN`/`BADMIT` headers so C++ `SuffixDrafter` can lock onto expected edit
spans with zero extra prefill tokens, zero KV consumption, and zero `server.py` hunks.
"""
from __future__ import annotations

import os
from typing import Any

MAX_PREDICTION_TOKENS = 16384

_SERVER_NS: dict[str, Any] = {}
_BURST_EDIT_ON: bool = False


def burst_edit_enabled() -> bool:
    """True when opt-in `STRATA_BURST_EDIT=1` is enabled (default False)."""
    if "STRATA_BURST_EDIT" in os.environ:
        return os.environ["STRATA_BURST_EDIT"].strip() == "1"
    return _BURST_EDIT_ON


def _refresh_env_settings(cfg: dict[str, Any] | None = None) -> None:
    global _BURST_EDIT_ON
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        v = cfg["env"].get("STRATA_BURST_EDIT")
        if v is not None:
            os.environ.setdefault("STRATA_BURST_EDIT", str(v))
    _BURST_EDIT_ON = os.environ.get("STRATA_BURST_EDIT", "0").strip() == "1"
    if _SERVER_NS:
        _SERVER_NS["BURST_EDIT"] = _BURST_EDIT_ON


def extract_prediction_text(req: dict[str, Any] | None) -> str | None:
    """Extract plain text from OpenAI `req['prediction']`, or None if absent/empty.

    Supports both:
      - `{"type": "content", "content": "full expected text"}`
      - `{"type": "content", "content": [{"type": "text", "text": "..."}, ...]}`
    Raises ValueError on malformed non-dict or invalid `prediction` payloads.
    """
    if not isinstance(req, dict):
        return None
    pred = req.get("prediction")
    if pred is None:
        return None
    if not isinstance(pred, dict):
        raise ValueError("prediction must be an object with 'type' and 'content'")
    ptype = pred.get("type")
    if ptype != "content":
        raise ValueError(f"unsupported prediction.type: {ptype!r}")
    content = pred.get("content")
    if content is None:
        return None
    if isinstance(content, str):
        return content if content else None
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            else:
                raise ValueError("prediction.content list elements must be {'type': 'text', 'text': str}")
        joined = "".join(parts)
        return joined if joined else None
    raise ValueError("prediction.content must be a string or list of text parts")


def encode_prediction_ids(tok: Any, req: dict[str, Any] | None, *, max_tokens: int = MAX_PREDICTION_TOKENS) -> list[int]:
    """Encode OpenAI `prediction` content into `<= max_tokens` non-negative token IDs."""
    text = extract_prediction_text(req)
    if not text or tok is None:
        return []
    enc = getattr(tok, "encode", None)
    if not callable(enc):
        return []
    try:
        raw_ids = enc(text, parse_special=False)
    except TypeError:
        try:
            raw_ids = enc(text, add_special_tokens=False)
        except TypeError:
            raw_ids = enc(text)
    if not raw_ids:
        return []
    cap = max(1, min(int(max_tokens), MAX_PREDICTION_TOKENS))
    out: list[int] = []
    for t in raw_ids:
        if len(out) >= cap:
            break
        if isinstance(t, bool) or not isinstance(t, int) or t < 0:
            continue
        out.append(int(t))
    return out


def format_pred_ids_wire(sampling: dict[str, Any] | None, *, max_tokens: int = MAX_PREDICTION_TOKENS) -> str:
    """Format ` pred_ids=<t0,t1,...>` sideband wire option when `STRATA_BURST_EDIT=1` is active."""
    if not burst_edit_enabled() or not isinstance(sampling, dict):
        return ""
    raw = sampling.get("strata_predict")
    if not isinstance(raw, (list, tuple)) or not raw:
        return ""
    cap = max(1, min(int(max_tokens), MAX_PREDICTION_TOKENS))
    clean: list[str] = []
    for t in raw:
        if len(clean) >= cap:
            break
        if isinstance(t, bool) or not isinstance(t, int) or t < 0:
            return ""
        clean.append(str(t))
    if not clean:
        return ""
    return " pred_ids=" + ",".join(clean)


def install(server_ns: dict[str, Any]) -> None:
    """Install BurstEdit `Service.validate_loop_request` + `Service.run` hooks cleanly (0 `server.py` hunks!)."""
    global _SERVER_NS
    _SERVER_NS = server_ns
    _refresh_env_settings()

    Service = server_ns.get("Service")
    if Service is None or getattr(Service, "_agx_burst_edit_installed", False):
        return

    orig_validate = getattr(Service, "validate_loop_request", None)
    if callable(orig_validate):
        def _agx_burst_edit_validate(self, req, *args, **kwargs):
            # Validate OpenAI `prediction` BEFORE `self._sse()` commits HTTP 200 so malformed
            # payloads return HTTP 400 cleanly on BOTH streaming and non-streaming endpoints!
            if burst_edit_enabled() and isinstance(req, dict) and req.get("prediction") is not None:
                extract_prediction_text(req)
            return orig_validate(self, req, *args, **kwargs)

        Service.validate_loop_request = _agx_burst_edit_validate

    orig_run = Service.run

    def _agx_burst_edit_service_run(self, ids, thinking, tools, max_new, req, cancel, *args, **kwargs):
        if (
            burst_edit_enabled()
            and isinstance(req, dict)
            and req.get("prediction") is not None
            and not req.get("strata_predict")
        ):
            pred_ids = encode_prediction_ids(getattr(self, "tok", None), req)
            if pred_ids:
                req = {**req, "strata_predict": pred_ids}
        return orig_run(self, ids, thinking, tools, max_new, req, cancel, *args, **kwargs)

    Service.run = _agx_burst_edit_service_run
    Service._agx_burst_edit_installed = True
