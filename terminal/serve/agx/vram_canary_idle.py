# -*- coding: utf-8 -*-
"""Layer-3 Periodic Idle Mini Cold-Drop Determinism Canary (`serve.agx.vram_canary_idle`).

Opt-in idle loop (`STRATA_IDLE_GOLDEN_CANARY_S`, default `0` = OFF) firing a
16-token `temperature=0, seed=42, top_p=1.0, repetition_penalty=1.0` deterministic
golden check ONLY while the server is quiescently idle (zero active requests,
zero active decode slots, not draining). Any SHA-256 divergence is atomically
written to `/run/strata-vram-corruption.json` (or `STRATA_VRAM_CORRUPTION_REPORT_PATH`)
matching the canonical schema shared with C++ Layers 1 & 2.

Installs cleanly via `serve.agx.install_agx_extensions(globals())` with ZERO
upstream diff hunks in `terminal/serve/server.py`.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import tempfile
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

_ACTIVE_CANARIES: list[weakref.ref["IdleGoldenCanaryMonitor"]] = []
_ACTIVE_CANARIES_LOCK = threading.Lock()


def _stop_active_canaries() -> None:
    with _ACTIVE_CANARIES_LOCK:
        refs = list(_ACTIVE_CANARIES)
        _ACTIVE_CANARIES.clear()
    for ref in refs:
        mon = ref()
        if mon is not None:
            try:
                mon.stop(timeout_s=1.0)
            except Exception:
                pass


atexit.register(_stop_active_canaries)

logger = logging.getLogger("strata.agx.vram_canary_idle")

DEFAULT_CORRUPTION_REPORT_PATH = "/run/strata-vram-corruption.json"
DEFAULT_GOLDEN_MAX_TOKENS = 16
DEFAULT_GOLDEN_SEED = 42
DEFAULT_MIN_IDLE_S = 5.0

MINI_COLD_DROP_PROMPT = (
    "Deterministic hardware integrity verification probe. "
    "Compute the exact sequence of the first 8 Fibonacci numbers starting from 1, 1 "
    "separated by single commas, then output the exact token CHECKSUM-42."
)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def idle_golden_canary_interval_s() -> float:
    """Return configured idle golden canary interval in seconds (0 = disabled by default)."""
    return max(0.0, _env_float("STRATA_IDLE_GOLDEN_CANARY_S", 0.0))


def corruption_report_path() -> str:
    """Return configured atomic corruption report JSON path."""
    raw = os.environ.get("STRATA_VRAM_CORRUPTION_REPORT_PATH", "").strip()
    return raw if raw else DEFAULT_CORRUPTION_REPORT_PATH


def canonical_mini_cold_drop_digest(content: str, reasoning: str = "", finish_reason: str = "") -> str:
    """Compute canonical SHA-256 digest over deterministic generation output fields."""
    obj = {
        "content": str(content or ""),
        "reasoning_content": str(reasoning or ""),
        "finish_reason": str(finish_reason or ""),
    }
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def first_char_divergence(expected: str, actual: str) -> int:
    """Return index of first differing character, or -1 if strings are identical."""
    if expected == actual:
        return -1
    lim = min(len(expected), len(actual))
    for idx in range(lim):
        if expected[idx] != actual[idx]:
            return idx
    return lim


def build_layer3_corruption_report(
    *,
    expected_sha256: str,
    actual_sha256: str,
    max_tokens: int = DEFAULT_GOLDEN_MAX_TOKENS,
    seed: int = DEFAULT_GOLDEN_SEED,
    char_offset: int = -1,
    pci_bdf: str = "0000:00:00.0",
    gpu_device: int = -1,
    slab_name: str = "idle_golden_mini_cold_drop",
    lora_epoch: int = 0,
    lora_scale: float = 0.0,
) -> dict[str, Any]:
    """Build canonical schema_version=1 corruption report dict matching C++ Layers 1 & 2."""
    now_s = time.time()
    return {
        "schema_version": 1,
        "status": "CORRUPTION_DETECTED",
        "severity": "CRITICAL",
        "action_recommended": "EMERGENCY_STOP",
        "detected_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_s)),
        "detected_at_unix_ms": int(now_s * 1000),
        "pid": os.getpid(),
        "detection_layer": "layer3_idle_golden_canary",
        "gpu_device": int(gpu_device),
        "pci_bdf": str(pci_bdf or "0000:00:00.0").lower(),
        "slab_name": str(slab_name),
        "slab_bytes": 0,
        "lora_epoch": int(lora_epoch),
        "lora_scale": float(lora_scale),
        "expected_crc32": "0x00000000",
        "actual_crc32": "0x00000000",
        "xor_diff_mask": "0x00000000",
        "canary_page": {
            "corrupt_words": 0,
            "first_bad_word_index": 0,
            "expected_word": "0x00000000",
            "actual_word": "0x00000000",
            "word_xor_diff_mask": "0x00000000",
        },
        "stage_nonfinite": {
            "triggered": False,
            "stage_idx": -1,
            "layer_begin": 0,
            "layer_end": 0,
            "nan_count": 0,
            "inf_count": 0,
            "first_bad_index": 0,
            "token_pos": -1,
            "golden_check_passed": False,
            "golden_expected_token": -1,
            "golden_actual_token": -1,
        },
        "idle_golden_canary": {
            "triggered": True,
            "expected_sha256": str(expected_sha256),
            "actual_sha256": str(actual_sha256),
            "max_tokens": int(max_tokens),
            "seed": int(seed),
            "char_offset": int(char_offset),
        },
    }


def write_corruption_report_atomic(path: str | Path, report: Mapping[str, Any]) -> Path:
    """Atomically write JSON report via same-directory temp file + fsync + os.replace."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(report), indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        try:
            os.chmod(tmp_path, 0o644)
        except OSError:
            pass
        os.replace(tmp_path, dst)
        if hasattr(os, "O_RDONLY"):
            try:
                dfd = os.open(str(dst.parent), os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            except OSError:
                pass
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


@dataclass(frozen=True)
class IdleGoldenRunResult:
    """Single execution result from the Layer-3 idle golden canary."""

    executed: bool
    passed: bool
    baseline_captured: bool
    skipped_reason: str = ""
    sha256: str = ""
    expected_sha256: str = ""
    char_offset: int = -1
    report_path: str = ""
    elapsed_ms: float = 0.0


def _default_service_runner(
    svc: Any,
    *,
    prompt: str,
    max_tokens: int,
    seed: int,
    cancel: threading.Event,
) -> dict[str, str]:
    """Execute a 16-token temperature=0 seed=42 deterministic check directly on `Service`."""
    custom = getattr(svc, "run_idle_golden_probe", None)
    if callable(custom):
        out = custom(prompt=prompt, max_tokens=max_tokens, seed=seed, cancel=cancel)
        return {
            "content": str(out.get("content", "")),
            "reasoning_content": str(out.get("reasoning_content", "")),
            "finish_reason": str(out.get("finish_reason", "stop")),
        }

    if hasattr(svc, "load") and callable(svc.load):
        svc.load()

    messages = [{"role": "user", "content": prompt}]
    req = {
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": int(seed),
        "max_tokens": int(max_tokens),
        "repetition_penalty": 1.0,
        "stream": False,
        "strata_checkpoint": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    sampling = {
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": int(seed),
        "repetition_penalty": 1.0,
        "strata_checkpoint": False,
    }
    ids, thinking, _max_new = svc.prepare(messages, None, {"enable_thinking": False}, max_tokens, force=None, req=req, cancel=cancel)
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = ""
    for kind, payload in svc._run(ids, thinking, None, max_tokens, sampling, cancel):
        if cancel.is_set():
            raise RuntimeError("idle golden canary cancelled")
        if kind == "event" and payload is not None:
            ev_kind = getattr(payload, "kind", None)
            ev_text = getattr(payload, "text", None)
            if isinstance(ev_text, str) and ev_text:
                if ev_kind in ("content", "text", "delta"):
                    content_parts.append(ev_text)
                elif ev_kind == "reasoning":
                    reasoning_parts.append(ev_text)
        elif kind in ("text", "content", "delta") and isinstance(payload, str):
            content_parts.append(payload)
        elif kind == "reasoning" and isinstance(payload, str):
            reasoning_parts.append(payload)
        elif kind == "done" and isinstance(payload, Mapping):
            finish_reason = str(payload.get("finish") or payload.get("finish_reason") or "stop")
    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "finish_reason": finish_reason or "stop",
    }


class IdleGoldenCanaryMonitor:
    """Periodic idle 16-token `temperature=0, seed=42` Mini Cold-Drop canary daemon."""

    def __init__(
        self,
        svc: Any,
        *,
        interval_s: float | None = None,
        report_path: str | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        min_idle_s: float | None = None,
        expected_sha256: str = "",
        prompt: str = MINI_COLD_DROP_PROMPT,
        runner: Callable[..., Mapping[str, Any]] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._svc = svc
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self.interval_s = float(interval_s if interval_s is not None else idle_golden_canary_interval_s())
        self.report_path = str(report_path if report_path is not None else corruption_report_path())
        self.max_tokens = max(
            1, int(max_tokens if max_tokens is not None else _env_int("STRATA_IDLE_GOLDEN_CANARY_TOKENS", DEFAULT_GOLDEN_MAX_TOKENS))
        )
        self.seed = int(seed if seed is not None else _env_int("STRATA_IDLE_GOLDEN_CANARY_SEED", DEFAULT_GOLDEN_SEED))
        self.min_idle_s = max(
            0.0, float(min_idle_s if min_idle_s is not None else _env_float("STRATA_IDLE_GOLDEN_MIN_IDLE_S", DEFAULT_MIN_IDLE_S))
        )
        self.prompt = prompt
        self._runner = runner

        self._golden_sha256: str = str(expected_sha256 or os.environ.get("STRATA_IDLE_GOLDEN_EXPECTED_SHA256", "")).strip()
        self._golden_text: str = ""
        self._golden_epoch: int = -1
        self._last_busy_at: float = self._clock()
        self._last_run_at: float = 0.0

        self.runs_completed: int = 0
        self.runs_skipped_busy: int = 0
        self.mismatches_detected: int = 0
        self.last_sha256: str = ""
        self.last_error: str = ""

    def enabled(self) -> bool:
        return self.interval_s > 0.0

    def _service_epoch(self) -> int:
        eng = getattr(self._svc, "engine", None)
        if eng is not None:
            le = getattr(eng, "load_epoch", None)
            if le is not None:
                return int(le)
            gen = getattr(eng, "gen", None)
            if gen is not None:
                return int(gen)
        return int(getattr(self._svc, "started_at", 0) or 0)

    def _is_quiescent_idle(self) -> tuple[bool, str]:
        svc = self._svc
        if svc is None:
            return False, "no_service"
        if getattr(svc, "draining", False):
            return False, "draining"
        status_lock = getattr(svc, "status_lock", None)
        if status_lock is not None:
            with status_lock:
                if getattr(svc, "draining", False):
                    return False, "draining"
                if int(getattr(svc, "admission_reserved", 0) or 0) > 0:
                    return False, "busy_admission"
                if len(getattr(svc, "active_cancels", ()) or ()) > 0:
                    return False, "busy_active_request"
        else:
            if int(getattr(svc, "admission_reserved", 0) or 0) > 0:
                return False, "busy_admission"
        eng = getattr(svc, "engine", None)
        if eng is not None:
            if getattr(eng, "ended", False) or getattr(eng, "closing", False):
                return False, "engine_not_running"
        return True, ""

    def run_once(self, *, force_idle_check: bool = True) -> IdleGoldenRunResult:
        """Execute a single quiescent 16-token deterministic golden probe."""
        t0 = self._clock()
        if force_idle_check:
            idle_ok, why = self._is_quiescent_idle()
            if not idle_ok:
                with self._lock:
                    self._last_busy_at = t0
                    self.runs_skipped_busy += 1
                return IdleGoldenRunResult(executed=False, passed=True, baseline_captured=False, skipped_reason=why)
            with self._lock:
                idle_for = t0 - self._last_busy_at
            if self.min_idle_s > 0.0 and idle_for < self.min_idle_s:
                return IdleGoldenRunResult(
                    executed=False, passed=True, baseline_captured=False, skipped_reason="idle_grace_window"
                )

        # Reserve exclusive idle slot cleanly without contending with active user traffic.
        svc = self._svc
        reserved = False
        reserve_fn = getattr(svc, "reserve_inference", None)
        release_fn = getattr(svc, "release_inference", None)
        status_lock = getattr(svc, "status_lock", None)
        if callable(reserve_fn):
            if status_lock is not None:
                with status_lock:
                    if getattr(svc, "draining", False) or int(getattr(svc, "admission_reserved", 0) or 0) > 0:
                        with self._lock:
                            self._last_busy_at = self._clock()
                            self.runs_skipped_busy += 1
                        return IdleGoldenRunResult(
                            executed=False, passed=True, baseline_captured=False, skipped_reason="busy_race"
                        )
            r = reserve_fn()
            if r is not True:
                with self._lock:
                    self._last_busy_at = self._clock()
                    self.runs_skipped_busy += 1
                return IdleGoldenRunResult(
                    executed=False, passed=True, baseline_captured=False, skipped_reason="reserve_declined"
                )
            reserved = True

        cancel = threading.Event()
        try:
            epoch_before = self._service_epoch()
            if self._runner is not None:
                raw = self._runner(
                    prompt=self.prompt,
                    max_tokens=self.max_tokens,
                    seed=self.seed,
                    cancel=cancel,
                )
            else:
                raw = _default_service_runner(
                    svc,
                    prompt=self.prompt,
                    max_tokens=self.max_tokens,
                    seed=self.seed,
                    cancel=cancel,
                )
            epoch_after = self._service_epoch()
            elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
            if self._stop.is_set() or cancel.is_set():
                return IdleGoldenRunResult(
                    executed=False, passed=True, baseline_captured=False, skipped_reason="cancelled", elapsed_ms=elapsed_ms
                )
            if epoch_before != epoch_after:
                return IdleGoldenRunResult(
                    executed=False, passed=True, baseline_captured=False, skipped_reason="epoch_changed", elapsed_ms=elapsed_ms
                )

            content = str(raw.get("content") or "")
            reasoning = str(raw.get("reasoning_content") or "")
            finish = str(raw.get("finish_reason") or "")
            digest = canonical_mini_cold_drop_digest(content, reasoning, finish)
            combined_text = content + ("\n" + reasoning if reasoning else "")

            with self._lock:
                self._last_run_at = self._clock()
                self.runs_completed += 1
                self.last_sha256 = digest
                self.last_error = ""

                # Capture or reset baseline on first run or engine epoch transition (unless pinned explicitly).
                pinned_env = os.environ.get("STRATA_IDLE_GOLDEN_EXPECTED_SHA256", "").strip()
                if not self._golden_sha256 or (self._golden_epoch >= 0 and self._golden_epoch != epoch_after and not pinned_env):
                    self._golden_sha256 = digest
                    self._golden_text = combined_text
                    self._golden_epoch = epoch_after
                    return IdleGoldenRunResult(
                        executed=True,
                        passed=True,
                        baseline_captured=True,
                        sha256=digest,
                        expected_sha256=digest,
                        elapsed_ms=elapsed_ms,
                    )

                if self._golden_epoch < 0:
                    self._golden_epoch = epoch_after

                expected = self._golden_sha256
                if digest == expected:
                    return IdleGoldenRunResult(
                        executed=True,
                        passed=True,
                        baseline_captured=False,
                        sha256=digest,
                        expected_sha256=expected,
                        elapsed_ms=elapsed_ms,
                    )

                # Deterministic SHA-256 mismatch -> write atomic corruption report!
                self.mismatches_detected += 1
                char_off = first_char_divergence(self._golden_text, combined_text) if self._golden_text else 0
                rep = build_layer3_corruption_report(
                    expected_sha256=expected,
                    actual_sha256=digest,
                    max_tokens=self.max_tokens,
                    seed=self.seed,
                    char_offset=char_off,
                )
            written = write_corruption_report_atomic(self.report_path, rep)
            logger.critical(
                "CRITICAL Layer-3 idle golden canary SHA-256 mismatch: expected=%s actual=%s char_offset=%d report=%s",
                expected,
                digest,
                char_off,
                written,
            )
            return IdleGoldenRunResult(
                executed=True,
                passed=False,
                baseline_captured=False,
                sha256=digest,
                expected_sha256=expected,
                char_offset=char_off,
                report_path=str(written),
                elapsed_ms=elapsed_ms,
            )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Layer-3 idle golden canary probe error (non-fatal): %s", exc)
            return IdleGoldenRunResult(
                executed=False,
                passed=True,
                baseline_captured=False,
                skipped_reason=f"error:{type(exc).__name__}",
                elapsed_ms=max(0.0, (self._clock() - t0) * 1000.0),
            )
        finally:
            if reserved and callable(release_fn):
                release_fn()

    def _loop(self) -> None:
        poll_s = min(1.0, max(0.05, self.interval_s / 4.0))
        while not self._stop.wait(timeout=poll_s):
            idle_ok, _ = self._is_quiescent_idle()
            now = self._clock()
            if not idle_ok:
                with self._lock:
                    self._last_busy_at = now
                continue
            with self._lock:
                due = (self._last_run_at <= 0.0) or ((now - self._last_run_at) >= self.interval_s)
                long_enough = (now - self._last_busy_at) >= self.min_idle_s
            if due and long_enough:
                self.run_once(force_idle_check=True)

    def start(self) -> bool:
        if not self.enabled():
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="strata-idle-golden-canary", daemon=True)
            self._thread.start()
        with _ACTIVE_CANARIES_LOCK:
            _ACTIVE_CANARIES[:] = [r for r in _ACTIVE_CANARIES if r() is not None]
            _ACTIVE_CANARIES.append(weakref.ref(self))
        return True

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        with self._lock:
            th = self._thread
            self._thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=timeout_s)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled(),
                "interval_s": self.interval_s,
                "max_tokens": self.max_tokens,
                "seed": self.seed,
                "report_path": self.report_path,
                "golden_sha256": self._golden_sha256,
                "golden_epoch": self._golden_epoch,
                "runs_completed": self.runs_completed,
                "runs_skipped_busy": self.runs_skipped_busy,
                "mismatches_detected": self.mismatches_detected,
                "last_sha256": self.last_sha256,
                "last_error": self.last_error,
                "running": bool(self._thread is not None and self._thread.is_alive()),
            }


_SERVER_NS: dict[str, Any] = {}


def _refresh_env_settings(cfg: dict[str, Any] | None = None) -> None:
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k in (
            "STRATA_IDLE_GOLDEN_CANARY_S",
            "STRATA_IDLE_GOLDEN_CANARY_TOKENS",
            "STRATA_IDLE_GOLDEN_CANARY_SEED",
            "STRATA_IDLE_GOLDEN_MIN_IDLE_S",
            "STRATA_IDLE_GOLDEN_EXPECTED_SHA256",
            "STRATA_VRAM_CORRUPTION_REPORT_PATH",
        ):
            if k in cfg["env"] and cfg["env"][k] is not None:
                os.environ.setdefault(k, str(cfg["env"][k]))
    _SERVER_NS["IDLE_GOLDEN_CANARY_S"] = idle_golden_canary_interval_s()


def install(server_ns: dict[str, Any]) -> None:
    """Attach opt-in Layer-3 IdleGoldenCanaryMonitor to `Service` with zero hunks in `server.py`."""
    global _SERVER_NS
    _SERVER_NS = server_ns
    _refresh_env_settings()

    Service = server_ns["Service"]
    orig_service_init = Service.__init__
    orig_begin_drain = getattr(Service, "begin_drain", None)

    if not getattr(orig_service_init, "_agx_canary_wrapped", False):
        def _agx_canary_service_init(self, *args, **kwargs):
            orig_service_init(self, *args, **kwargs)
            self.vram_canary_monitor = IdleGoldenCanaryMonitor(self)
            if self.vram_canary_monitor.enabled():
                self.vram_canary_monitor.start()

        _agx_canary_service_init._agx_canary_wrapped = True
        Service.__init__ = _agx_canary_service_init

    if callable(orig_begin_drain) and not getattr(orig_begin_drain, "_agx_canary_wrapped", False):
        def _agx_canary_begin_drain(self, *args, **kwargs):
            mon = getattr(self, "vram_canary_monitor", None)
            if mon is not None:
                try:
                    mon.stop(timeout_s=1.0)
                except Exception:
                    pass
            return orig_begin_drain(self, *args, **kwargs)

        _agx_canary_begin_drain._agx_canary_wrapped = True
        Service.begin_drain = _agx_canary_begin_drain

    for close_name in ("close", "shutdown"):
        orig_close = getattr(Service, close_name, None)
        if callable(orig_close) and not getattr(orig_close, "_agx_canary_wrapped", False):
            def _make_close_wrapper(_orig):
                def _agx_canary_close(self, *args, **kwargs):
                    mon = getattr(self, "vram_canary_monitor", None)
                    if mon is not None:
                        try:
                            mon.stop(timeout_s=1.0)
                        except Exception:
                            pass
                    return _orig(self, *args, **kwargs)
                _agx_canary_close._agx_canary_wrapped = True
                return _agx_canary_close

            setattr(Service, close_name, _make_close_wrapper(orig_close))

    server_ns["IdleGoldenCanaryMonitor"] = IdleGoldenCanaryMonitor


__all__ = [
    "DEFAULT_CORRUPTION_REPORT_PATH",
    "DEFAULT_GOLDEN_MAX_TOKENS",
    "DEFAULT_GOLDEN_SEED",
    "MINI_COLD_DROP_PROMPT",
    "IdleGoldenCanaryMonitor",
    "IdleGoldenRunResult",
    "build_layer3_corruption_report",
    "canonical_mini_cold_drop_digest",
    "corruption_report_path",
    "first_char_divergence",
    "idle_golden_canary_interval_s",
    "install",
    "write_corruption_report_atomic",
]
