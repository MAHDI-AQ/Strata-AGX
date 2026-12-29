# -*- coding: utf-8 -*-
"""Offline unit tests for Layer-3 Periodic Idle Mini Cold-Drop Determinism Canary & Drill CLI."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TERMINAL_DIR = ROOT / "terminal"
TOOLS_AGX_DIR = ROOT / "tools" / "agx"
for p in (TERMINAL_DIR, TOOLS_AGX_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve.agx import vram_canary_idle as vci  # noqa: E402
import vram_integrity_drill as drill  # noqa: E402


class _FakeEngine:
    def __init__(self, epoch: int = 1) -> None:
        self.load_epoch = epoch
        self.ended = False
        self.closing = False


class _FakeService:
    def __init__(self, epoch: int = 1) -> None:
        self.status_lock = threading.Lock()
        self.draining = False
        self.admission_reserved = 0
        self.active_cancels: set[threading.Event] = set()
        self.engine = _FakeEngine(epoch=epoch)
        self.started_at = epoch

    def reserve_inference(self) -> bool | None:
        with self.status_lock:
            if self.draining:
                return None
            self.admission_reserved += 1
            return True

    def release_inference(self) -> None:
        with self.status_lock:
            self.admission_reserved = max(0, self.admission_reserved - 1)


class TestVramCanaryIdle(unittest.TestCase):
    def test_default_disabled_starts_no_thread(self) -> None:
        old = os.environ.pop("STRATA_IDLE_GOLDEN_CANARY_S", None)
        try:
            svc = _FakeService()
            mon = vci.IdleGoldenCanaryMonitor(svc)
            self.assertFalse(mon.enabled())
            self.assertFalse(mon.start())
            self.assertFalse(mon.status()["running"])
        finally:
            if old is not None:
                os.environ["STRATA_IDLE_GOLDEN_CANARY_S"] = old

    def test_skips_when_server_busy_or_draining(self) -> None:
        svc = _FakeService()
        called = {"n": 0}

        def _runner(**_kw):
            called["n"] += 1
            return {"content": "ok", "reasoning_content": "", "finish_reason": "stop"}

        with tempfile.TemporaryDirectory() as td:
            mon = vci.IdleGoldenCanaryMonitor(
                svc,
                interval_s=30.0,
                report_path=str(Path(td) / "corruption.json"),
                min_idle_s=0.0,
                runner=_runner,
            )
            svc.admission_reserved = 1
            r_busy = mon.run_once(force_idle_check=True)
            self.assertFalse(r_busy.executed)
            self.assertEqual(r_busy.skipped_reason, "busy_admission")
            self.assertEqual(called["n"], 0)

            svc.admission_reserved = 0
            svc.draining = True
            r_drain = mon.run_once(force_idle_check=True)
            self.assertFalse(r_drain.executed)
            self.assertEqual(r_drain.skipped_reason, "draining")
            self.assertEqual(called["n"], 0)

    def test_baseline_clean_and_sha256_mismatch_writes_atomic_json(self) -> None:
        svc = _FakeService(epoch=1)
        seq = [
            {"content": "1, 1, 2, 3, 5, 8, 13, 21 CHECKSUM-42", "reasoning_content": "", "finish_reason": "stop"},
            {"content": "1, 1, 2, 3, 5, 8, 13, 21 CHECKSUM-42", "reasoning_content": "", "finish_reason": "stop"},
            {"content": "1, 1, 2, 3, 5, 8, 13, 99 CHECKSUM-42", "reasoning_content": "", "finish_reason": "stop"},
        ]
        pos = {"i": 0}

        def _runner(*, prompt: str, max_tokens: int, seed: int, cancel: threading.Event):
            self.assertEqual(max_tokens, 16)
            self.assertEqual(seed, 42)
            self.assertIn("Fibonacci", prompt)
            self.assertFalse(cancel.is_set())
            out = seq[pos["i"]]
            pos["i"] += 1
            return out

        with tempfile.TemporaryDirectory() as td:
            rep_path = Path(td) / "strata-vram-corruption.json"
            mon = vci.IdleGoldenCanaryMonitor(
                svc,
                interval_s=10.0,
                report_path=str(rep_path),
                min_idle_s=0.0,
                runner=_runner,
            )
            r0 = mon.run_once(force_idle_check=True)
            self.assertTrue(r0.executed and r0.passed and r0.baseline_captured)
            self.assertFalse(rep_path.exists())

            r1 = mon.run_once(force_idle_check=True)
            self.assertTrue(r1.executed and r1.passed and not r1.baseline_captured)
            self.assertEqual(r1.sha256, r0.sha256)
            self.assertFalse(rep_path.exists())

            r2 = mon.run_once(force_idle_check=True)
            self.assertTrue(r2.executed and not r2.passed)
            self.assertEqual(r2.expected_sha256, r0.sha256)
            self.assertNotEqual(r2.sha256, r0.sha256)
            self.assertGreaterEqual(r2.char_offset, 0)
            self.assertTrue(rep_path.exists())

            doc = json.loads(rep_path.read_text(encoding="utf-8"))
            self.assertEqual(drill.validate_corruption_report(doc), [])
            self.assertEqual(doc["detection_layer"], "layer3_idle_golden_canary")
            self.assertEqual(doc["idle_golden_canary"]["expected_sha256"], r0.sha256)
            self.assertEqual(doc["idle_golden_canary"]["actual_sha256"], r2.sha256)
            self.assertEqual(doc["idle_golden_canary"]["max_tokens"], 16)
            self.assertEqual(doc["idle_golden_canary"]["seed"], 42)
            leftovers = [p.name for p in Path(td).iterdir() if ".tmp." in p.name]
            self.assertEqual(leftovers, [])
            self.assertEqual(svc.admission_reserved, 0)

    def test_engine_epoch_transition_rebaselines_without_false_positive(self) -> None:
        svc = _FakeService(epoch=1)
        outputs = [
            {"content": "epoch-1-output", "reasoning_content": "", "finish_reason": "stop"},
            {"content": "epoch-2-output", "reasoning_content": "", "finish_reason": "stop"},
            {"content": "epoch-2-output", "reasoning_content": "", "finish_reason": "stop"},
        ]
        pos = {"i": 0}

        def _runner(**_kw):
            out = outputs[pos["i"]]
            pos["i"] += 1
            return out

        with tempfile.TemporaryDirectory() as td:
            rep_path = Path(td) / "epoch.json"
            mon = vci.IdleGoldenCanaryMonitor(
                svc, interval_s=10.0, report_path=str(rep_path), min_idle_s=0.0, runner=_runner
            )
            r0 = mon.run_once(force_idle_check=True)
            self.assertTrue(r0.passed and r0.baseline_captured)
            svc.engine.load_epoch = 2
            r1 = mon.run_once(force_idle_check=True)
            self.assertTrue(r1.passed and r1.baseline_captured)
            r2 = mon.run_once(force_idle_check=True)
            self.assertTrue(r2.passed and not r2.baseline_captured)
            self.assertFalse(rep_path.exists())

    def test_synthetic_drill_and_validator_cli(self) -> None:
        res = drill.run_synthetic_drill()
        self.assertTrue(res["pass"], msg=json.dumps(res, indent=2))
        self.assertEqual(res["schema_errors"], [])
        self.assertEqual(res["layer3_idle_golden"]["leftover_tmp_files"], [])
        self.assertEqual(drill.main(["--mode", "synthetic"]), 0)


if __name__ == "__main__":
    unittest.main()
