"""Unit tests for `terminal/tools/agx_sdlc_gate.py` (public-boundary cleanliness,
A1/B/A2 drift detection, hardware safety checks, and receipt emission)."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import agx_sdlc_gate  # noqa: E402
from eval_core.receipt_schema import validate_eval_receipt  # noqa: E402


PRIVATE_BOUNDARY_RE = re.compile(
    r"(/home/[A-Za-z0-9_.-]+|/srv/[A-Za-z0-9_.-]+|192" + r"\.168\.|gpu" + r"stack|strata-" + r"serve)",
    re.IGNORECASE,
)


def _sample_run(exe_sha: str, sd_tok_s: float = 720.0, itl_ms: float = 24.0, **tel_overrides) -> dict:
    tel = {
        "new_xids": 0,
        "min_vram_free_mib": 918,
        "max_pswpin_delta": 0,
        "max_d_state_count": 0,
        "min_mem_available_mib": 24000,
        "vm_swap_kb": 0,
        "max_temp_c": 66.5,
        "aborted": False,
    }
    tel.update(tel_overrides)
    return {
        "git_sha": "de602cee15d7",
        "config_sha256": "c" * 64,
        "strata_process": {"exe_sha256": exe_sha},
        "needles_passed": 8,
        "needles_total": 8,
        "leaks": 0,
        "max_expert_reads_mb": 0.0,
        "telemetry": tel,
        "cells": [
            {"cell_id": "SD_c8", "family": "SD", "agg_decode_tok_s": sd_tok_s, "itl_p95_ms": itl_ms},
        ],
    }


class TestAgxSdlcGate(unittest.TestCase):
    def test_zero_public_boundary_hits_across_agx_sdlc_gate_and_eval_core(self) -> None:
        targets = [TOOLS_DIR / "agx_sdlc_gate.py", *sorted((TOOLS_DIR / "eval_core").glob("*.py"))]
        self.assertGreaterEqual(len(targets), 6)
        for p in targets:
            text = p.read_text(encoding="utf-8")
            hits = PRIVATE_BOUNDARY_RE.findall(text)
            self.assertEqual(hits, [], f"Public boundary leak in {p.name}: {hits}")

    def test_default_repo_resolves_relative_to_checkout(self) -> None:
        self.assertEqual(agx_sdlc_gate.DEFAULT_REPO, TOOLS_DIR.parents[1])

    def test_gate_pass_and_receipt_emission(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td)
            fake_bin = tpath / "strata"
            fake_bin.write_bytes(b"fake-strata-binary")
            sha = hashlib.sha256(b"fake-strata-binary").hexdigest()

            cand_path = tpath / "cand.json"
            base_path = tpath / "base.json"
            rec_path = tpath / "receipt.json"
            cand_path.write_text(json.dumps(_sample_run(sha, sd_tok_s=740.0, itl_ms=22.0)), encoding="utf-8")
            base_path.write_text(json.dumps(_sample_run(sha, sd_tok_s=720.0, itl_ms=24.0)), encoding="utf-8")

            with mock.patch.object(agx_sdlc_gate, "check_sm89_spills", return_value=(True, 0, "sm89_disallowed_spills=0")):
                rc = agx_sdlc_gate.main(
                    [
                        "--candidate", str(cand_path),
                        "--baseline", str(base_path),
                        "--binary", str(fake_bin),
                        "--emit-receipt", str(rec_path),
                    ]
                )
            self.assertEqual(rc, 0)
            loaded = validate_eval_receipt(json.loads(rec_path.read_text(encoding="utf-8")))
            self.assertEqual(loaded["verdict"], "PASS")
            self.assertEqual(loaded["binary_sha256"], sha)

    def test_gate_rejects_spill_xid_thermal_and_aba_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td)
            fake_bin = tpath / "strata"
            fake_bin.write_bytes(b"bin-v2")
            sha = hashlib.sha256(b"bin-v2").hexdigest()

            # 1. Spill failure
            with mock.patch.object(agx_sdlc_gate, "check_sm89_spills", return_value=(False, 2, "2 disallowed")):
                res = agx_sdlc_gate.evaluate_gate(
                    _sample_run(sha), _sample_run(sha), repo_path=agx_sdlc_gate.DEFAULT_REPO, bin_path=fake_bin
                )
                self.assertEqual(res["verdict"], "FAIL")

            # 2. Thermal cap (> 75C) failure
            with mock.patch.object(agx_sdlc_gate, "check_sm89_spills", return_value=(True, 0, "ok")):
                hot = agx_sdlc_gate.evaluate_gate(
                    _sample_run(sha, max_temp_c=76.2),
                    _sample_run(sha),
                    repo_path=agx_sdlc_gate.DEFAULT_REPO,
                    bin_path=fake_bin,
                )
                self.assertEqual(hot["verdict"], "FAIL")

            # 3. Interleaved A1/B/A2 temporal drift -> CONFOUNDED (only when all hard gates pass)
            with mock.patch.object(agx_sdlc_gate, "check_sm89_spills", return_value=(True, 0, "ok")):
                conf = agx_sdlc_gate.evaluate_gate(
                    _sample_run(sha, sd_tok_s=730.0),
                    _sample_run(sha, sd_tok_s=700.0),
                    base_a2=_sample_run(sha, sd_tok_s=760.0),
                    repo_path=agx_sdlc_gate.DEFAULT_REPO,
                    bin_path=fake_bin,
                )
                self.assertEqual(conf["verdict"], "CONFOUNDED")

            # 4. Hard failure (e.g. Xid > 0 or spill > 0) + CONFOUNDED_DRIFT -> strictly FAIL (never masked as CONFOUNDED)
            with mock.patch.object(agx_sdlc_gate, "check_sm89_spills", return_value=(True, 0, "ok")):
                hard_over_conf = agx_sdlc_gate.evaluate_gate(
                    _sample_run(sha, sd_tok_s=730.0, new_xids=1),
                    _sample_run(sha, sd_tok_s=700.0),
                    base_a2=_sample_run(sha, sd_tok_s=760.0),
                    repo_path=agx_sdlc_gate.DEFAULT_REPO,
                    bin_path=fake_bin,
                )
                self.assertEqual(hard_over_conf["verdict"], "FAIL")


if __name__ == "__main__":
    unittest.main()
