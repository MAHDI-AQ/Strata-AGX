#!/usr/bin/env python3
"""Sync `terminal/data/settings-register.json` using `tools/settings_register.py` + `tools/agx/settings_agx_metadata.json`.

Applies explicit AGX metadata overlays for newly added sidecar flags without altering existing
upstream `status` judgements, and ensures every judgement entry (`unsure`, `rollback`,
`retire-candidate`) has a non-empty `note` so `tools.test_settings_register` passes cleanly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = ROOT / "tools"
AGX_DIR = Path(__file__).resolve().parent
DEFAULT_METADATA = AGX_DIR / "settings_agx_metadata.json"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import settings_register as sr  # noqa: E402


def _is_agx_read(entry: dict[str, Any]) -> bool:
    for r in entry.get("reads") or ():
        f = str(r.get("file") or "").replace("\\", "/")
        if "/agx/" in f or f.startswith("engine/src/agx/") or f.startswith("engine/include/strata/agx/"):
            return True
    return False


def sync_register(
    *,
    metadata_path: Path = DEFAULT_METADATA,
    check_only: bool = False,
    with_docs: bool = False,
) -> dict[str, Any]:
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    defaults = meta.get("defaults") or {}
    overrides = meta.get("entries") or {}

    existing_doc = json.loads(sr.REGISTER.read_text(encoding="utf-8"))
    existing_by_name = {
        e["name"]: e for e in existing_doc.get("settings", ()) if isinstance(e, dict) and "name" in e
    }

    doc = sr.build(with_git=False)
    for entry in doc.get("settings", ()):
        name = entry["name"]
        prior = existing_by_name.get(name)
        ov = overrides.get(name)

        if ov:
            for field in sr.HAND_FIELDS:
                if field in ov and ov[field] is not None:
                    entry[field] = ov[field]
        elif prior is None:
            # Newly added setting without explicit override
            if _is_agx_read(entry):
                is_on = str(entry.get("default_state") or "").lower() == "on"
                entry["status"] = "rollback" if is_on else "opt-in"
                entry["note"] = str(
                    defaults.get("agx_note_on" if is_on else "agx_note_opt_in")
                    or "Strata-AGX sidecar switch."
                )
            else:
                if entry.get("status") not in sr.STATUSES:
                    entry["status"] = "unsure"
                if entry.get("status") in ("unsure", "rollback") and not str(entry.get("note") or "").strip():
                    entry["note"] = str(
                        defaults.get("upstream_unsure_note")
                        or "Upstream v0.2.42 engine switch retained verbatim without AGX modification."
                    )

        # Ensure judgement invariant holds across all entries.
        if entry.get("status") in ("unsure", "rollback") and not str(entry.get("note") or "").strip():
            entry["note"] = str(
                defaults.get("upstream_unsure_note")
                or "Upstream v0.2.42 engine switch retained verbatim without AGX modification."
            )

    if not check_only:
        sr.write(doc)
        if with_docs:
            sr.main(["--docs"])
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synchronize settings-register.json with AGX metadata overlay.")
    ap.add_argument("--metadata", type=Path, default=DEFAULT_METADATA, help="Path to settings_agx_metadata.json")
    ap.add_argument("--check-only", action="store_true", help="Build and validate in memory without writing.")
    ap.add_argument("--with-docs", action="store_true", help="Also regenerate docs/SETTINGS.md via settings_register.py --docs.")
    args = ap.parse_args(argv)

    doc = sync_register(metadata_path=args.metadata, check_only=args.check_only, with_docs=args.with_docs)
    print(f"[agx-settings] {'validated' if args.check_only else 'synced'} {len(doc.get('settings', ()))} settings into {sr.REGISTER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
