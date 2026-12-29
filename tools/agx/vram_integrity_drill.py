#!/usr/bin/env python3
"""Strata-AGX 3-Layer Non-ECC VRAM Integrity Guard Drill & Report Validator.

Supports three safe operational modes (zero hardcoded LAN IPs or credentials):
  1. `--mode synthetic`: offline self-test exercising IEEE-CRC32 1-bit flip detection,
     Layer-3 Mini Cold-Drop determinism mismatch handling, and atomic JSON report writing.
  2. `--mode live`: runs a 16-token `temperature=0, seed=42` Mini Cold-Drop golden probe
     against a target OpenAI-compatible endpoint (`--url` / `STRATA_GATE_URL`) and emits
     an atomic corruption report on SHA-256 mismatch.
  3. `--validate-report PATH`: validates any `/run/strata-vram-corruption.json` artifact
     against the canonical schema shared across C++ Layers 1 & 2 and Python Layer 3.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import ssl
import sys
import tempfile
import time
import urllib.parse
import uuid
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
TERMINAL_DIR = ROOT / "terminal"
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve.agx.vram_canary_idle import (  # noqa: E402
    DEFAULT_GOLDEN_MAX_TOKENS,
    DEFAULT_GOLDEN_SEED,
    MINI_COLD_DROP_PROMPT,
    IdleGoldenCanaryMonitor,
    build_layer3_corruption_report,
    canonical_mini_cold_drop_digest,
    first_char_divergence,
    write_corruption_report_atomic,
)

_HEX32_RE = re.compile(r"^0x[0-9a-f]{8}$")
_BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
_VALID_LAYERS = {
    "layer1_crc32_slab",
    "layer1_canary_page",
    "layer2_nan_pinpoint",
    "layer2_nan_pinpoint+layer1_crc",
    "layer3_idle_golden_canary",
}


def validate_corruption_report(doc: Mapping[str, Any]) -> list[str]:
    """Validate a parsed corruption JSON report against canonical schema_version=1."""
    errors: list[str] = []
    if not isinstance(doc, Mapping):
        return ["report root must be a JSON object"]
    if doc.get("schema_version") != 1:
        errors.append(f"schema_version must be 1, got {doc.get('schema_version')!r}")
    if doc.get("status") != "CORRUPTION_DETECTED":
        errors.append(f"status must be CORRUPTION_DETECTED, got {doc.get('status')!r}")
    if doc.get("severity") != "CRITICAL":
        errors.append(f"severity must be CRITICAL, got {doc.get('severity')!r}")
    if doc.get("action_recommended") != "EMERGENCY_STOP":
        errors.append(f"action_recommended must be EMERGENCY_STOP, got {doc.get('action_recommended')!r}")
    layer = doc.get("detection_layer")
    if layer not in _VALID_LAYERS:
        errors.append(f"invalid detection_layer: {layer!r}")
    bdf = str(doc.get("pci_bdf") or "")
    if not _BDF_RE.match(bdf):
        errors.append(f"pci_bdf must match lowercase 0000:xx:yy.z, got {bdf!r}")
    if not str(doc.get("slab_name") or "").strip():
        errors.append("slab_name must be non-empty")
    for field in ("expected_crc32", "actual_crc32", "xor_diff_mask"):
        val = str(doc.get(field) or "")
        if not _HEX32_RE.match(val):
            errors.append(f"{field} must match 0xHHHHHHHH, got {val!r}")
    if layer in ("layer1_crc32_slab", "layer1_canary_page"):
        exp_i = int(str(doc.get("expected_crc32", "0x0")), 16)
        act_i = int(str(doc.get("actual_crc32", "0x0")), 16)
        xor_i = int(str(doc.get("xor_diff_mask", "0x0")), 16)
        if xor_i == 0:
            errors.append("layer1 fault must carry non-zero xor_diff_mask")
        if exp_i != act_i and xor_i != (exp_i ^ act_i):
            errors.append("xor_diff_mask must equal expected_crc32 ^ actual_crc32")
    if layer == "layer3_idle_golden_canary":
        ig = doc.get("idle_golden_canary")
        if not isinstance(ig, Mapping) or not ig.get("triggered"):
            errors.append("layer3 report must set idle_golden_canary.triggered=true")
        elif not ig.get("expected_sha256") or not ig.get("actual_sha256") or ig.get("expected_sha256") == ig.get("actual_sha256"):
            errors.append("layer3 report must record distinct expected_sha256 and actual_sha256")
    return errors


def run_synthetic_drill(work_dir: Path | None = None) -> dict[str, Any]:
    """Run an offline synthetic 3-layer drill verifying 1-bit flip detection & atomic JSON reports."""
    tmp_cm = tempfile.TemporaryDirectory(prefix="strata-vram-drill-") if work_dir is None else None
    root = Path(tmp_cm.name) if tmp_cm is not None else Path(work_dir)
    try:
        # 1. Layer-1 IEEE-CRC32 1-bit flip drill
        slab = bytearray(bytes((i * 37 + 11) & 0xFF for i in range(65536)))
        expected_crc = zlib.crc32(slab) & 0xFFFFFFFF
        slab[12345] ^= 0x08  # Inject exact 1-bit flip
        actual_crc = zlib.crc32(slab) & 0xFFFFFFFF
        xor_diff = expected_crc ^ actual_crc
        assert xor_diff != 0, "1-bit flip must change IEEE-CRC32"

        # 2. Layer-3 Idle Mini Cold-Drop drill (clean baseline + clean check + injected 1-char bitflip)
        report_file = root / "strata-vram-corruption.json"
        responses = [
            {"content": "1, 1, 2, 3, 5, 8, 13, 21 CHECKSUM-42", "reasoning_content": "", "finish_reason": "stop"},
            {"content": "1, 1, 2, 3, 5, 8, 13, 21 CHECKSUM-42", "reasoning_content": "", "finish_reason": "stop"},
            {"content": "1, 1, 2, 3, 5, 8, 13, 22 CHECKSUM-42", "reasoning_content": "", "finish_reason": "stop"},
        ]
        idx = {"n": 0}

        def _mock_runner(*, prompt: str, max_tokens: int, seed: int, cancel: Any) -> dict[str, str]:
            assert max_tokens == DEFAULT_GOLDEN_MAX_TOKENS
            assert seed == DEFAULT_GOLDEN_SEED
            r = responses[idx["n"]]
            idx["n"] += 1
            return r

        class _IdleSvc:
            draining = False
            admission_reserved = 0
            active_cancels: set = set()
            engine = None
            started_at = 1

        mon = IdleGoldenCanaryMonitor(
            _IdleSvc(),
            interval_s=30.0,
            report_path=str(report_file),
            min_idle_s=0.0,
            runner=_mock_runner,
        )
        r0 = mon.run_once(force_idle_check=True)
        r1 = mon.run_once(force_idle_check=True)
        assert r0.executed and r0.passed and r0.baseline_captured
        assert r1.executed and r1.passed and not report_file.exists()
        r2 = mon.run_once(force_idle_check=True)
        assert r2.executed and not r2.passed and report_file.exists()

        parsed = json.loads(report_file.read_text(encoding="utf-8"))
        schema_errors = validate_corruption_report(parsed)
        leftover_tmp = [p.name for p in root.iterdir() if ".tmp." in p.name]
        ok = (len(schema_errors) == 0) and (len(leftover_tmp) == 0) and (xor_diff != 0)
        return {
            "mode": "synthetic",
            "pass": ok,
            "layer1_crc32_1bit_flip": {
                "expected_crc32": f"0x{expected_crc:08x}",
                "actual_crc32": f"0x{actual_crc:08x}",
                "xor_diff_mask": f"0x{xor_diff:08x}",
            },
            "layer3_idle_golden": {
                "baseline_sha256": r0.sha256,
                "clean_match": r1.passed,
                "bitflip_caught": not r2.passed,
                "char_offset": r2.char_offset,
                "leftover_tmp_files": leftover_tmp,
            },
            "schema_errors": schema_errors,
        }
    finally:
        if tmp_cm is not None:
            tmp_cm.cleanup()


def _normalize_chat_url(url: str) -> str:
    u = url.strip().rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return u + "/chat/completions"
    return u + "/v1/chat/completions"


def _post_live_probe(
    url: str,
    model: str,
    *,
    prompt: str,
    max_tokens: int,
    seed: int,
    api_key: str,
    insecure: bool,
    timeout_s: float,
) -> dict[str, str]:
    target = _normalize_chat_url(url)
    parsed = urllib.parse.urlparse(target)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Unsupported endpoint URL: {url!r}")
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": int(seed),
        "max_tokens": int(max_tokens),
        "repetition_penalty": 1.0,
        "stream": False,
        "strata_checkpoint": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {
        "Content-Type": "application/json",
        "X-Session-ID": f"vram-canary-{uuid.uuid4().hex[:10]}",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if parsed.scheme == "https":
        ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            parsed.hostname, parsed.port or 443, context=ctx, timeout=timeout_s
        )
    else:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout_s)
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    try:
        conn.request("POST", path, body=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {raw[:300]}")
        data = json.loads(raw)
        ch0 = (data.get("choices") or [{}])[0]
        msg = ch0.get("message") or {}
        return {
            "content": str(msg.get("content") or ""),
            "reasoning_content": str(msg.get("reasoning_content") or ""),
            "finish_reason": str(ch0.get("finish_reason") or "stop"),
        }
    finally:
        conn.close()


def run_live_drill(
    url: str,
    model: str,
    *,
    runs: int = 2,
    max_tokens: int = DEFAULT_GOLDEN_MAX_TOKENS,
    seed: int = DEFAULT_GOLDEN_SEED,
    expected_sha256: str = "",
    report_path: str = "",
    api_key: str = "",
    insecure: bool = False,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    digests: list[str] = []
    texts: list[str] = []
    for _ in range(max(1, int(runs))):
        out = _post_live_probe(
            url,
            model,
            prompt=MINI_COLD_DROP_PROMPT,
            max_tokens=max_tokens,
            seed=seed,
            api_key=api_key,
            insecure=insecure,
            timeout_s=timeout_s,
        )
        digests.append(canonical_mini_cold_drop_digest(out["content"], out["reasoning_content"], out["finish_reason"]))
        texts.append(out["content"])

    ref_sha = expected_sha256.strip() or digests[0]
    mismatches = [i for i, d in enumerate(digests) if d != ref_sha]
    passed = len(mismatches) == 0
    written_report = ""
    if not passed and report_path:
        bad_i = mismatches[0]
        rep = build_layer3_corruption_report(
            expected_sha256=ref_sha,
            actual_sha256=digests[bad_i],
            max_tokens=max_tokens,
            seed=seed,
            char_offset=first_char_divergence(texts[0], texts[bad_i]),
        )
        written_report = str(write_corruption_report_atomic(report_path, rep))

    return {
        "mode": "live",
        "pass": passed,
        "runs": len(digests),
        "expected_sha256": ref_sha,
        "digests": digests,
        "mismatch_indices": mismatches,
        "report_path": written_report,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Strata-AGX 3-Layer Non-ECC VRAM Integrity Drill & Validator.")
    ap.add_argument("--mode", choices=("synthetic", "live"), default="synthetic")
    ap.add_argument("--validate-report", default="", help="Validate an existing JSON corruption report file.")
    ap.add_argument("--url", default=os.environ.get("STRATA_GATE_URL", "http://127.0.0.1:8080/v1/chat/completions"))
    ap.add_argument("--model", default=os.environ.get("STRATA_GATE_MODEL", "model"))
    ap.add_argument("--api-key", default="")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--insecure", action="store_true")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_GOLDEN_MAX_TOKENS)
    ap.add_argument("--seed", type=int, default=DEFAULT_GOLDEN_SEED)
    ap.add_argument("--expected-sha256", default="")
    ap.add_argument("--report-path", default="")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.validate_report:
        p = Path(args.validate_report)
        doc = json.loads(p.read_text(encoding="utf-8"))
        errs = validate_corruption_report(doc)
        res = {"mode": "validate", "path": str(p), "pass": len(errs) == 0, "errors": errs}
        print(json.dumps(res, indent=2))
        return 0 if res["pass"] else 1

    if args.mode == "synthetic":
        res = run_synthetic_drill()
        print(json.dumps(res, indent=2))
        return 0 if res["pass"] else 1

    key = args.api_key.strip()
    if not key and args.api_key_file:
        key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    if not key:
        key = os.environ.get("STRATA_GATE_API_KEY", "").strip()

    res = run_live_drill(
        args.url,
        args.model,
        runs=args.runs,
        max_tokens=args.max_tokens,
        seed=args.seed,
        expected_sha256=args.expected_sha256,
        report_path=args.report_path,
        api_key=key,
        insecure=args.insecure,
        timeout_s=args.timeout,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
