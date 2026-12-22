#!/usr/bin/env python3
"""Deterministically merge tools/agx/settings_agx_metadata.json onto upstream settings-register.json.

This prevents 2,000-hunk merge conflicts on generated terminal/data/settings-register.json and
docs/SETTINGS.md across upstream upgrades. By default runs in --check mode (no writes unless --write).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UPSTREAM = ROOT / "terminal" / "data" / "settings-register.json"
DEFAULT_OVERLAY = ROOT / "tools" / "agx" / "settings_agx_metadata.json"
DEFAULT_OUT = ROOT / "terminal" / "data" / "settings-register-agx.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def merge_register(upstream: dict, overlay: dict) -> dict:
    merged = dict(upstream)
    agx_flags = overlay.get("flags", {})
    if not isinstance(agx_flags, dict):
        raise ValueError("overlay['flags'] must be an object")
    merged["agx_flags"] = {k: agx_flags[k] for k in sorted(agx_flags)}
    return merged


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    ap.add_argument("--overlay", type=Path, default=DEFAULT_OVERLAY)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--write", action="store_true", help="Write merged JSON to --out")
    ap.add_argument("--check", action="store_true", help="Verify overlay schema and that --out (if present) is up to date")
    args = ap.parse_args()

    if not args.upstream.is_file():
        print(f"sync_settings_register: missing upstream register: {args.upstream}", file=sys.stderr)
        return 2
    if not args.overlay.is_file():
        print(f"sync_settings_register: missing AGX overlay: {args.overlay}", file=sys.stderr)
        return 2

    upstream = load_json(args.upstream)
    overlay = load_json(args.overlay)
    merged = merge_register(upstream, overlay)
    rendered = json.dumps(merged, indent=2) + "\n"

    if args.write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        print(f"sync_settings_register: wrote {args.out} ({len(merged['agx_flags'])} AGX flags)")
        return 0

    if args.check:
        if args.out.is_file() and args.out.read_text(encoding="utf-8") != rendered:
            print(f"sync_settings_register: {args.out} is out of date; rerun with --write", file=sys.stderr)
            return 1
        print(f"sync_settings_register: OK ({len(merged['agx_flags'])} AGX flags validated)")
        return 0

    print(f"sync_settings_register: dry-run OK ({len(merged['agx_flags'])} AGX flags; pass --write to emit {args.out})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
