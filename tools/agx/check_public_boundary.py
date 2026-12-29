#!/usr/bin/env python3
"""Public repository boundary & hygiene gate for Strata-AGX.

Runs in GitHub Actions (agx-ci.yml) and via local pre-push hooks.
Uses strictly generic patterns (never embeds private hostnames or personal identifiers).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

BANNED_BRANCH_RE = re.compile(
    r"^(?:w\d+/|train/|lever/|legacy/|c\d+/|blitz/|rt/|archive/|green$)",
    re.IGNORECASE,
)
ALLOWED_PUBLIC_BRANCH_RE = re.compile(
    r"^(?:main|(?:feat|fix|perf|docs|chore|release)/[a-z0-9][a-z0-9._-]*)$"
)
ALLOWED_PR_PREFIX_RE = re.compile(r"^\[(?:Engine|GUI|TUI|Benchmark|Docs|Other)\]\s+\S")

GENERIC_LEAK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("rfc1918_ip", re.compile(r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.25\.\d{1,3}\.\d{1,3})\b")),
    ("os_home_path", re.compile(r"(?:[A-Za-z]:[/\\]Users[/\\][^/\\\s`'\"]+[/\\]|/home/[a-zA-Z0-9._-]+/|/srv/lab/)")),
    ("internal_card_id", re.compile(r"\bK-(?:S\d+|I\d+|INF\d+)\b")),
    ("private_vault_ref", re.compile(r"\b(?:02-AI-And-Infrastructure|Handoffs/current\.md|lab_board\.py)\b")),
]
FORBIDDEN_PUBLIC_PATHS: tuple[str, ...] = (
    ".agent",
    ".agents",
    ".github/FUNDING.yml",
)
AGENTS_FORBIDDEN_PHRASES: tuple[str, ...] = (
    "@chief-architect-advisor",
    "Niko1221/Strata/releases/latest",
    "local-agent-lab",
)
AGENTS_MAX_LINES = 100


def check_repo_tree(root: Path) -> list[str]:
    violations: list[str] = []

    # 1. Forbidden root / upstream-override artifacts
    for rel in FORBIDDEN_PUBLIC_PATHS:
        if (root / rel).exists():
            violations.append(f"FORBIDDEN_PATH: '{rel}' must not exist on public Strata-AGX")

    # 2. Upstream metadata contract
    base_json = root / "tools" / "agx" / "upstream_base.json"
    if not base_json.is_file():
        violations.append("MISSING_UPSTREAM_BASE: tools/agx/upstream_base.json is required")
    else:
        try:
            data = json.loads(base_json.read_text(encoding="utf-8"))
            for key in ("upstream_version", "upstream_base_sha", "agx_release"):
                if not str(data.get(key, "")).strip():
                    violations.append(f"INVALID_UPSTREAM_BASE: missing '{key}' in tools/agx/upstream_base.json")
        except json.JSONDecodeError as exc:
            violations.append(f"INVALID_UPSTREAM_BASE: JSON parse error: {exc}")

    # 3. README.md must retain Strata-AGX identity (catch accidental upstream clobber)
    readme = root / "README.md"
    if not readme.is_file():
        violations.append("MISSING_README: README.md is missing")
    else:
        rtxt = readme.read_text(encoding="utf-8", errors="replace")
        if "Strata-AGX" not in rtxt:
            violations.append("README_CLOBBER: README.md does not identify Strata-AGX (possible upstream overwrite)")
        for label, rx in GENERIC_LEAK_PATTERNS:
            for m in rx.finditer(rtxt):
                violations.append(f"README_LEAK({label}): {m.group(0)}")
                break

    # 4. Self-contained public AGENTS.md guard
    agents = root / "AGENTS.md"
    if agents.is_file():
        atxt = agents.read_text(encoding="utf-8", errors="replace")
        alines = atxt.splitlines()
        if len(alines) > AGENTS_MAX_LINES:
            violations.append(f"AGENTS_TOO_LONG: AGENTS.md has {len(alines)} lines (limit <= {AGENTS_MAX_LINES})")
        for phrase in AGENTS_FORBIDDEN_PHRASES:
            if phrase in atxt:
                violations.append(f"AGENTS_CONTAMINATED: AGENTS.md contains forbidden phrase '{phrase}'")
        for label, rx in GENERIC_LEAK_PATTERNS:
            for m in rx.finditer(atxt):
                violations.append(f"AGENTS_LEAK({label}): {m.group(0)}")
                break

    # 5. Sidecar docs/agx/ hub and preserved docs/assets/ PNGs
    if not (root / "docs" / "agx" / "README.md").is_file():
        violations.append("MISSING_AGX_DOCS_HUB: docs/agx/README.md is required")
    assets_dir = root / "docs" / "assets"
    pngs = list(assets_dir.glob("*.png")) if assets_dir.is_dir() else []
    if len(pngs) < 19:
        violations.append(f"SHOWCASE_ASSETS_MISSING: found {len(pngs)} PNGs in docs/assets/ (expected >= 19 preserved charts)")

    # 6. Scan Strata-AGX owned public docs for generic leaks
    scan_docs = [root / "CHANGELOG.md"]
    if (root / "docs" / "agx").is_dir():
        scan_docs.extend(sorted((root / "docs" / "agx").glob("*.md")))
    for p in scan_docs:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        rel = p.relative_to(root).as_posix()
        for label, rx in GENERIC_LEAK_PATTERNS:
            for m in rx.finditer(txt):
                violations.append(f"DOC_LEAK({label}) in {rel}: {m.group(0)}")
                break

    return violations


def check_branch_name(branch: str) -> list[str]:
    if not branch:
        return []
    if BANNED_BRANCH_RE.match(branch):
        return [f"BANNED_BRANCH: '{branch}' is an internal dev branch prefix (push to private remote instead)"]
    if not ALLOWED_PUBLIC_BRANCH_RE.match(branch):
        return [f"INVALID_PUBLIC_BRANCH: '{branch}' must be 'main' or '(feat|fix|perf|docs|chore|release)/<slug>'"]
    return []


def check_pr_title(title: str) -> list[str]:
    if not title:
        return []
    if not ALLOWED_PR_PREFIX_RE.match(title):
        return [f"INVALID_PR_TITLE: '{title}' must start with [Engine], [GUI], [TUI], [Benchmark], [Docs], or [Other]"]
    for label, rx in GENERIC_LEAK_PATTERNS:
        if rx.search(title):
            return [f"PR_TITLE_LEAK({label}): '{title}'"]
    return []


def check_commit_messages(root: Path, base: str, head: str) -> list[str]:
    if not base or not head:
        return []
    r = subprocess.run(
        ["git", "-C", str(root), "log", "--format=%h %s", f"{base}..{head}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if r.returncode != 0:
        return []
    violations: list[str] = []
    for line in r.stdout.splitlines():
        for label, rx in GENERIC_LEAK_PATTERNS:
            if rx.search(line):
                violations.append(f"COMMIT_MSG_LEAK({label}): {line[:100]}")
                break
    return violations


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strata-AGX public boundary & portfolio hygiene gate.")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--mode", choices=("ci", "push", "repo"), default="repo")
    ap.add_argument("--branch", default="")
    ap.add_argument("--pr-title", default="")
    ap.add_argument("--base", default="")
    ap.add_argument("--head", default="")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args(argv)

    violations: list[str] = []
    violations.extend(check_repo_tree(args.root))
    violations.extend(check_branch_name(args.branch))
    violations.extend(check_pr_title(args.pr_title))
    if args.mode in ("push", "ci") and args.base and args.head:
        violations.extend(check_commit_messages(args.root, args.base, args.head))

    if violations:
        for v in violations:
            print(f"FAIL: {v}", file=sys.stderr)
        print(f"PUBLIC_BOUNDARY_CHECK: FAIL ({len(violations)} violation(s))", file=sys.stderr)
        return 1
    print("PUBLIC_BOUNDARY_CHECK: PASS (0 violations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
