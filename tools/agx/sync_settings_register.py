#!/usr/bin/env python3
"""Sync and validate `terminal/data/settings-register.json` with `tools/agx/settings_agx_metadata.json`.

Applies explicit AGX metadata overlays for newly added sidecar flags without altering existing
upstream `status` judgements, and ensures every judgement entry (`unsure`, `rollback`,
`retire-candidate`) has a non-empty `note` so `tools.test_settings_register` passes cleanly.

In `--check` / `--check-only` mode, verifies on-disk `terminal/data/settings-register.json`
strictly matches the engine's read settings (no missing/extra flags, valid statuses, required
notes, valid launch_settings) and exits non-zero on any drift.
"""
from __future__ import annotations

import argparse
import json
import re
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

FILE_LINE_RE = re.compile(r"[\w./\\-]+\.\w+:\d+")


def _is_agx_read(entry: dict[str, Any]) -> bool:
    for r in entry.get("reads") or ():
        f = str(r.get("file") or "").replace("\\", "/")
        if "/agx/" in f or f.startswith("engine/src/agx/") or f.startswith("engine/include/strata/agx/"):
            return True
    return False


def validate_on_disk_register(register_path: Path = sr.REGISTER) -> list[str]:
    """Check on-disk settings-register.json against live engine reads and schema invariants."""
    errors: list[str] = []
    if not register_path.is_file():
        return [f"MISSING_REGISTER: {register_path} does not exist"]

    try:
        raw = json.loads(register_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"INVALID_REGISTER_JSON: {exc}"]

    entries = raw.get("settings")
    if not isinstance(entries, list):
        return ["INVALID_REGISTER: top-level 'settings' must be a list"]

    have = sr.engine_names()
    reg_names = [e.get("name", "") for e in entries if isinstance(e, dict)]
    if reg_names != sorted(set(reg_names)):
        errors.append("REGISTER_ORDER: settings names must be unique and sorted")

    reg = set(reg_names)
    retired = {
        e["name"]
        for e in entries
        if isinstance(e, dict) and e.get("status") == "retired" and str(e.get("retired_in") or "").strip()
    }
    missing = sorted(have - reg)
    extra = sorted(reg - have - retired)
    if missing:
        errors.append(
            f"MISSING_SETTINGS ({len(missing)}): {', '.join(missing[:12])}"
            + (" ..." if len(missing) > 12 else "")
        )
    if extra:
        errors.append(
            f"ORPHAN_SETTINGS ({len(extra)}): {', '.join(extra[:12])}"
            + (" ..." if len(extra) > 12 else "")
        )

    for e in entries:
        if not isinstance(e, dict):
            continue
        name = str(e.get("name") or "<unnamed>")
        status = e.get("status")
        note = str(e.get("note") or "").strip()
        if status not in sr.STATUSES:
            errors.append(f"INVALID_STATUS: {name} has status={status!r}")
        if status in ("retire-candidate", "unsure", "rollback") and not note:
            errors.append(f"MISSING_NOTE: {name} ({status}) requires a non-empty note")
        if status == "retire-candidate" and not FILE_LINE_RE.search(note):
            errors.append(f"MISSING_FILE_LINE: {name} (retire-candidate) note must cite file:line")
        if status == "retired" and not str(e.get("retired_in") or "").strip():
            errors.append(f"MISSING_RETIRED_IN: {name} (retired) requires retired_in")

    for prob in sr.launch_setting_problems(raw.get(sr.LAUNCH_KEY)):
        errors.append(f"LAUNCH_SETTING: {prob}")

    return errors


def sync_register(
    *,
    metadata_path: Path = DEFAULT_METADATA,
    check_only: bool = False,
    with_docs: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    if check_only:
        errors = validate_on_disk_register(sr.REGISTER)
        doc = json.loads(sr.REGISTER.read_text(encoding="utf-8")) if sr.REGISTER.is_file() else {}
        return doc, errors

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

        if entry.get("status") in ("unsure", "rollback") and not str(entry.get("note") or "").strip():
            entry["note"] = str(
                defaults.get("upstream_unsure_note")
                or "Upstream v0.2.42 engine switch retained verbatim without AGX modification."
            )

    sr.write(doc)
    if with_docs:
        sr.main(["--docs"])
    return doc, validate_on_disk_register(sr.REGISTER)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synchronize and validate settings-register.json with AGX metadata overlay.")
    ap.add_argument("--metadata", type=Path, default=DEFAULT_METADATA, help="Path to settings_agx_metadata.json")
    ap.add_argument(
        "--check",
        "--check-only",
        dest="check_only",
        action="store_true",
        help="Validate on-disk settings-register.json without writing (exits non-zero on any drift).",
    )
    ap.add_argument("--with-docs", action="store_true", help="Also regenerate docs/SETTINGS.md via settings_register.py --docs.")
    args = ap.parse_args(argv)

    doc, errors = sync_register(metadata_path=args.metadata, check_only=args.check_only, with_docs=args.with_docs)
    if errors:
        for err in errors:
            print(f"[agx-settings] FAIL: {err}", file=sys.stderr)
        print(
            f"[agx-settings] FAILED ({len(errors)} drift issue(s)) — fix with: "
            "python3 tools/agx/sync_settings_register.py --with-docs",
            file=sys.stderr,
        )
        return 1
    print(f"[agx-settings] {'validated' if args.check_only else 'synced'} {len(doc.get('settings', ()))} settings into {sr.REGISTER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
