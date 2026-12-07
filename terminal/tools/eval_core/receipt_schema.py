"""Canonical `agx-eval-receipt/v1` builder, validator, and freshness gate."""
from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path
from typing import Any, Mapping

RECEIPT_SCHEMA_VERSION = "agx-eval-receipt/v1"
ALLOWED_VERDICTS = frozenset({"PASS", "FAIL", "CALIBRATION", "CONFOUNDED"})

REQUIRED_TOP_FIELDS = (
    "schema_version",
    "timestamp_utc",
    "git_sha",
    "binary_sha256",
    "config_sha256",
    "hardware_coord",
    "regime",
    "metrics",
    "statistical_tests",
    "hardware_safety",
    "verdict",
)

REQUIRED_REGIME_FIELDS = (
    "concurrency",
    "prompt_len",
    "ignore_eos",
    "temp",
    "seed",
    "flags_active",
)

REQUIRED_SAFETY_FIELDS = (
    "new_xids",
    "min_vram_free_mib",
    "max_temp_c",
    "vm_swap_kb",
    "sm89_disallowed_spills",
)

_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class ReceiptValidationError(ValueError):
    """Raised when an `agx-eval-receipt/v1` payload is malformed, stale, or violates safety invariants."""


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_iso_utc(ts: str) -> _dt.datetime:
    if not isinstance(ts, str) or not ts.strip():
        raise ReceiptValidationError("timestamp_utc must be a non-empty ISO-8601 UTC string")
    norm = ts.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    try:
        dt = _dt.datetime.fromisoformat(norm)
    except ValueError as exc:
        raise ReceiptValidationError(f"Invalid ISO-8601 timestamp_utc: {ts!r}") from exc
    if dt.tzinfo is None:
        raise ReceiptValidationError(f"timestamp_utc must include explicit UTC timezone offset: {ts!r}")
    return dt.astimezone(_dt.timezone.utc)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def validate_eval_receipt(
    receipt: Mapping[str, Any],
    *,
    max_age_seconds: float | None = None,
    now_utc: _dt.datetime | None = None,
    enforce_safety_pass: bool = False,
    min_vram_free_mib: float = 600.0,
    max_temp_c: float = 75.0,
) -> dict[str, Any]:
    """Validate an `agx-eval-receipt/v1` dictionary; raises `ReceiptValidationError` on any schema defect."""
    if not isinstance(receipt, Mapping):
        raise ReceiptValidationError("Receipt must be a JSON object")

    missing = [k for k in REQUIRED_TOP_FIELDS if k not in receipt]
    if missing:
        raise ReceiptValidationError(f"Missing required top-level receipt fields: {missing}")

    if receipt["schema_version"] != RECEIPT_SCHEMA_VERSION:
        raise ReceiptValidationError(
            f"Unsupported schema_version {receipt['schema_version']!r}; expected {RECEIPT_SCHEMA_VERSION!r}"
        )

    ts_dt = _parse_iso_utc(receipt["timestamp_utc"])
    if max_age_seconds is not None:
        ref_now = now_utc.astimezone(_dt.timezone.utc) if now_utc is not None else _dt.datetime.now(_dt.timezone.utc)
        age = (ref_now - ts_dt).total_seconds()
        if age > max_age_seconds or age < -300.0:
            raise ReceiptValidationError(
                f"Receipt timestamp_utc {receipt['timestamp_utc']} failed freshness window (age={age:.1f}s, max={max_age_seconds}s)"
            )

    git_sha = receipt["git_sha"]
    if not isinstance(git_sha, str) or not _HEX_SHA_RE.match(git_sha):
        raise ReceiptValidationError(f"git_sha must be a 7..64 hex commit SHA, got {git_sha!r}")

    for sha_field in ("binary_sha256", "config_sha256"):
        val = receipt[sha_field]
        if not isinstance(val, str) or not (_HEX64_RE.match(val) or val == "off_box_http"):
            raise ReceiptValidationError(f"{sha_field} must be a 64-hex SHA256 (or 'off_box_http'), got {val!r}")

    hw_coord = receipt["hardware_coord"]
    if not ((isinstance(hw_coord, str) and hw_coord.strip()) or (isinstance(hw_coord, Mapping) and len(hw_coord) > 0)):
        raise ReceiptValidationError("hardware_coord must be a non-empty string or mapping")

    regime = receipt["regime"]
    if not isinstance(regime, Mapping):
        raise ReceiptValidationError("regime must be an object")
    missing_reg = [k for k in REQUIRED_REGIME_FIELDS if k not in regime]
    if missing_reg:
        raise ReceiptValidationError(f"Missing required regime fields: {missing_reg}")
    if not isinstance(regime["concurrency"], int) or isinstance(regime["concurrency"], bool) or regime["concurrency"] < 1:
        raise ReceiptValidationError("regime.concurrency must be a positive integer")
    if not isinstance(regime["prompt_len"], int) or isinstance(regime["prompt_len"], bool) or regime["prompt_len"] < 0:
        raise ReceiptValidationError("regime.prompt_len must be a non-negative integer")
    if not isinstance(regime["ignore_eos"], bool):
        raise ReceiptValidationError("regime.ignore_eos must be a boolean")
    if not _is_real_number(regime["temp"]) or float(regime["temp"]) < 0.0:
        raise ReceiptValidationError("regime.temp must be a non-negative number")
    if not isinstance(regime["seed"], int) or isinstance(regime["seed"], bool):
        raise ReceiptValidationError("regime.seed must be an integer")
    if not isinstance(regime["flags_active"], (list, Mapping)):
        raise ReceiptValidationError("regime.flags_active must be a list or mapping")

    if not isinstance(receipt["metrics"], Mapping):
        raise ReceiptValidationError("metrics must be an object")
    if not isinstance(receipt["statistical_tests"], Mapping):
        raise ReceiptValidationError("statistical_tests must be an object")

    safety = receipt["hardware_safety"]
    if not isinstance(safety, Mapping):
        raise ReceiptValidationError("hardware_safety must be an object")
    missing_saf = [k for k in REQUIRED_SAFETY_FIELDS if k not in safety]
    if missing_saf:
        raise ReceiptValidationError(f"Missing required hardware_safety fields: {missing_saf}")
    for int_key in ("new_xids", "vm_swap_kb", "sm89_disallowed_spills"):
        v = safety[int_key]
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise ReceiptValidationError(f"hardware_safety.{int_key} must be a non-negative integer")
    for num_key in ("min_vram_free_mib", "max_temp_c"):
        if not _is_real_number(safety[num_key]):
            raise ReceiptValidationError(f"hardware_safety.{num_key} must be numeric")

    verdict = receipt["verdict"]
    if verdict not in ALLOWED_VERDICTS:
        raise ReceiptValidationError(f"verdict must be one of {sorted(ALLOWED_VERDICTS)}, got {verdict!r}")

    if enforce_safety_pass or verdict == "PASS":
        if safety["new_xids"] != 0:
            raise ReceiptValidationError(f"PASS receipt cannot have new_xids={safety['new_xids']}")
        if safety["sm89_disallowed_spills"] != 0:
            raise ReceiptValidationError(
                f"PASS receipt cannot have sm89_disallowed_spills={safety['sm89_disallowed_spills']}"
            )
        if safety["vm_swap_kb"] != 0:
            raise ReceiptValidationError(f"PASS receipt cannot have vm_swap_kb={safety['vm_swap_kb']}")
        if float(safety["min_vram_free_mib"]) < min_vram_free_mib:
            raise ReceiptValidationError(
                f"PASS receipt min_vram_free_mib={safety['min_vram_free_mib']} < {min_vram_free_mib}"
            )
        if float(safety["max_temp_c"]) > max_temp_c:
            raise ReceiptValidationError(f"PASS receipt max_temp_c={safety['max_temp_c']} > {max_temp_c}")
        if enforce_safety_pass:
            if float(safety["max_temp_c"]) <= 0.0:
                raise ReceiptValidationError(f"PASS receipt cannot have max_temp_c={safety['max_temp_c']} <= 0.0")
            if safety.get("collector_ok") is False:
                raise ReceiptValidationError("PASS receipt cannot have collector_ok=False")
            if safety.get("pass") is False:
                raise ReceiptValidationError(f"PASS receipt cannot have hardware_safety.pass=False ({safety.get('fail_reasons')})")
        if enforce_safety_pass:
            if float(safety["max_temp_c"]) <= 0.0:
                raise ReceiptValidationError(f"PASS receipt cannot have max_temp_c={safety['max_temp_c']} <= 0.0")
            if safety.get("collector_ok") is False:
                raise ReceiptValidationError("PASS receipt cannot have collector_ok=False")
            if safety.get("pass") is False:
                raise ReceiptValidationError(f"PASS receipt cannot have hardware_safety.pass=False ({safety.get('fail_reasons')})")
        if enforce_safety_pass:
            if float(safety["max_temp_c"]) <= 0.0:
                raise ReceiptValidationError(f"PASS receipt cannot have max_temp_c={safety['max_temp_c']} <= 0.0")
            if safety.get("collector_ok") is False:
                raise ReceiptValidationError("PASS receipt cannot have collector_ok=False")
            if safety.get("pass") is False:
                raise ReceiptValidationError(f"PASS receipt cannot have hardware_safety.pass=False ({safety.get('fail_reasons')})")

    return dict(receipt)


def build_eval_receipt(
    *,
    git_sha: str,
    binary_sha256: str,
    config_sha256: str,
    hardware_coord: str | Mapping[str, Any],
    regime: Mapping[str, Any],
    metrics: Mapping[str, Any],
    statistical_tests: Mapping[str, Any],
    hardware_safety: Mapping[str, Any],
    verdict: str,
    timestamp_utc: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct and schema-validate a canonical `agx-eval-receipt/v1` payload."""
    payload: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": timestamp_utc or _utc_now_iso(),
        "git_sha": git_sha,
        "binary_sha256": binary_sha256,
        "config_sha256": config_sha256,
        "hardware_coord": dict(hardware_coord) if isinstance(hardware_coord, Mapping) else str(hardware_coord),
        "regime": dict(regime),
        "metrics": dict(metrics),
        "statistical_tests": dict(statistical_tests),
        "hardware_safety": dict(hardware_safety),
        "verdict": verdict,
    }
    if extra:
        for k, v in extra.items():
            if k not in payload:
                payload[k] = v
    return validate_eval_receipt(payload)


def write_eval_receipt(path: str | Path, receipt: Mapping[str, Any]) -> Path:
    """Validate and atomically write an `agx-eval-receipt/v1` JSON file."""
    checked = validate_eval_receipt(receipt)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(json.dumps(checked, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest
