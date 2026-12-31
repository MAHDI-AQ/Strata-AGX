#!/usr/bin/env python3
"""Enforce Strata-AGX hook-budget and sidecar boundary invariants against upstream v0.2.42.

Rules enforced on all non-AGX upstream files:
  1. New diff hunks on upstream files have at most `--max-hunk-lines` (default 5) added/removed lines.
  2. `terminal/serve/server.py` has at most `--max-server-hunks` (default 4) diff hunks for fresh diffs.
  3. Zero new `__global__` CUDA kernels in upstream files outside `agx/` sidecar directories.

When `tools/agx/hook_budget_baseline.json` is present, `run_check()` applies the reconciled
per-file caps and pre-existing legacy `__global__` allowlist for v0.2.43-agx diffs so any
further hunk growth, newly touched upstream file over budget, or new non-`agx/` kernel fails.
"""
from __future__ import annotations

import argparse
import collections
import fnmatch
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = Path(__file__).resolve().parent / "hook_budget_baseline.json"

AGX_EXEMPT_GLOBS = (
    ".github/workflows/agx-*.yml",
    "clients/*",
    "clients/**",
    "configs/*",
    "configs/**",
    "engine/cmake/agx_*.cmake",
    "engine/include/strata/agx/*",
    "engine/include/strata/agx/**",
    "engine/src/agx/*",
    "engine/src/agx/**",
    "recipes/community/*",
    "recipes/community/**",
    "scripts/render_showcase_v3.py",
    "scripts/showcase_fonts/*",
    "terminal/serve/agx/*",
    "terminal/serve/agx/**",
    "terminal/serve/nvme_reaper.py",
    "terminal/serve/nvme_session_streamer.py",
    "terminal/serve/nvme_streamer.c",
    "terminal/serve/session_router.py",
    "terminal/serve/vision.py",
    "terminal/serve/test_agx_*.py",
    "terminal/serve/tests/test_agx_*.py",
    "terminal/strata_control/consumer_recipes.py",
    "terminal/tests/terminal/test_consumer_recipes.py",
    "tests/test_agx_*.py",
    "tests/test_community_recipes.py",
    "tools/agx/*",
    "tools/agx/**",
    "tools/agx_ab_verify.py",
    "tools/agx_wizard.py",
    "tools/test_agx_wizard.py",
    "terminal/data/settings-register.json",
    "docs/*",
    "docs/**",
)

KERNEL_SUFFIXES = (".cu", ".cuh", ".cpp", ".hpp", ".cc", ".h", ".inl", ".inc")
GLOBAL_RE = re.compile(r"\b__global__\b")


@dataclass
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added_lines: list[str]
    removed_lines: list[str]

    @property
    def max_changed_lines(self) -> int:
        return max(len(self.added_lines), len(self.removed_lines))


@dataclass
class FileDiff:
    path: str
    hunks: list[Hunk]

    @property
    def max_hunk_lines(self) -> int:
        return max((h.max_changed_lines for h in self.hunks), default=0)

    @property
    def total_added(self) -> int:
        return sum(len(h.added_lines) for h in self.hunks)

    @property
    def total_removed(self) -> int:
        return sum(len(h.removed_lines) for h in self.hunks)


def is_agx_exempt(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return any(fnmatch.fnmatch(norm, pat) for pat in AGX_EXEMPT_GLOBS)


def parse_unified_diff(diff_text: str) -> list[FileDiff]:
    files: list[FileDiff] = []
    cur_file: FileDiff | None = None
    cur_hunk: Hunk | None = None
    old_rem = 0
    new_rem = 0
    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

    for line in diff_text.splitlines():
        if old_rem > 0 or new_rem > 0:
            if line.startswith("+"):
                if cur_hunk is not None:
                    cur_hunk.added_lines.append(line[1:])
                new_rem = max(0, new_rem - 1)
                continue
            if line.startswith("-"):
                if cur_hunk is not None:
                    cur_hunk.removed_lines.append(line[1:])
                old_rem = max(0, old_rem - 1)
                continue
            if line.startswith(" ") or line == "":
                old_rem = max(0, old_rem - 1)
                new_rem = max(0, new_rem - 1)
                continue
            if line.startswith("\\"):
                continue
        if line.startswith("diff --git "):
            cur_hunk = None
            cur_file = None
            old_rem = 0
            new_rem = 0
            continue
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                cur_file = None
                continue
            if target.startswith("b/"):
                target = target[2:]
            cur_file = FileDiff(path=target.replace("\\", "/"), hunks=[])
            files.append(cur_file)
            cur_hunk = None
            continue
        if line.startswith("--- ") or line.startswith("index ") or line.startswith("new file") or line.startswith("deleted file"):
            continue
        if cur_file is None:
            continue
        m = hunk_re.match(line)
        if m:
            old_count = int(m.group(2) if m.group(2) is not None else 1)
            new_count = int(m.group(4) if m.group(4) is not None else 1)
            cur_hunk = Hunk(
                old_start=int(m.group(1)),
                old_count=old_count,
                new_start=int(m.group(3)),
                new_count=new_count,
                added_lines=[],
                removed_lines=[],
            )
            cur_file.hunks.append(cur_hunk)
            old_rem = old_count
            new_rem = new_count
            continue
        if cur_hunk is None:
            continue
    return files


def load_baseline(baseline_path: Path | None = None) -> dict:
    p = baseline_path if baseline_path is not None else BASELINE_PATH
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def audit_changes(
    file_diffs: list[FileDiff],
    *,
    untracked_files: list[tuple[str, str]] | None = None,
    max_hunk_lines: int = 5,
    max_server_hunks: int = 4,
    baseline: dict | None = None,
) -> list[str]:
    file_budgets = (baseline or {}).get("file_budgets") or {}
    legacy_globals: collections.Counter[tuple[str, str]] = collections.Counter(
        (str(e.get("file", "")), str(e.get("line_text", "")))
        for e in ((baseline or {}).get("legacy_global_allowlist") or ())
        if isinstance(e, dict)
    )
    errors: list[str] = []
    for fd in file_diffs:
        if is_agx_exempt(fd.path):
            continue
        cap = file_budgets.get(fd.path) or {}
        eff_max_hunk = max(max_hunk_lines, int(cap.get("max_hunk_lines", max_hunk_lines)))
        eff_max_hunks = int(cap["max_hunks"]) if "max_hunks" in cap else None
        if eff_max_hunks is not None and len(fd.hunks) > eff_max_hunks:
            errors.append(
                f"{fd.path}: {len(fd.hunks)} hunks exceeds reconciled baseline <= {eff_max_hunks}"
            )
        elif fd.path == "terminal/serve/server.py" and eff_max_hunks is None and len(fd.hunks) > max_server_hunks:
            errors.append(
                f"{fd.path}: {len(fd.hunks)} hunks exceeds limit <= {max_server_hunks}"
            )
        for idx, h in enumerate(fd.hunks, 1):
            if h.max_changed_lines > eff_max_hunk:
                errors.append(
                    f"{fd.path}: hunk #{idx} at +{h.new_start} has {h.max_changed_lines} changed lines "
                    f"(+{len(h.added_lines)}/-{len(h.removed_lines)} > limit {eff_max_hunk})"
                )
            for added in h.added_lines:
                if GLOBAL_RE.search(added):
                    key = (fd.path, added.strip())
                    if legacy_globals[key] > 0:
                        legacy_globals[key] -= 1
                    else:
                        errors.append(
                            f"{fd.path}: forbidden new `__global__` kernel outside `agx/` at +{h.new_start}: {added.strip()}"
                        )
    for rel_path, content in untracked_files or []:
        norm = rel_path.replace("\\", "/")
        if is_agx_exempt(norm):
            continue
        if norm.endswith(KERNEL_SUFFIXES) and GLOBAL_RE.search(content):
            errors.append(f"{norm}: forbidden untracked `__global__` kernel outside `agx/`")
    return errors


def detect_default_base(repo_root: Path) -> str:
    for ref in ("64056e7d7", "v0.2.42", "origin/main", "HEAD"):
        res = subprocess.run(
            ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            return ref
    return "HEAD"


def run_check(
    repo_root: Path,
    *,
    base: str | None = None,
    max_hunk_lines: int = 5,
    max_server_hunks: int = 4,
    use_baseline: bool = True,
) -> tuple[bool, list[FileDiff], list[str], str]:
    base_ref = base or detect_default_base(repo_root)
    diff_res = subprocess.run(
        ["git", "diff", "-U0", "--ignore-cr-at-eol", base_ref],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    file_diffs = parse_unified_diff(diff_res.stdout)
    untracked_res = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    untracked_pairs: list[tuple[str, str]] = []
    for rel in untracked_res.stdout.splitlines():
        rel = rel.strip()
        if not rel or is_agx_exempt(rel):
            continue
        if rel.endswith(KERNEL_SUFFIXES):
            p = repo_root / rel
            if p.is_file():
                untracked_pairs.append((rel, p.read_text(encoding="utf-8", errors="replace")))
    bl = load_baseline(repo_root / "tools" / "agx" / "hook_budget_baseline.json") if use_baseline else None
    errors = audit_changes(
        file_diffs,
        untracked_files=untracked_pairs,
        max_hunk_lines=max_hunk_lines,
        max_server_hunks=max_server_hunks,
        baseline=bl,
    )
    return len(errors) == 0, file_diffs, errors, base_ref


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate Strata-AGX hook budget & zero __global__ outside agx/.")
    ap.add_argument("--base", default=None, help="Git base commit/tag (default: auto-detect v0.2.42/64056e7d7).")
    ap.add_argument("--max-hunk-lines", type=int, default=5, help="Max changed lines per upstream hunk (default: 5).")
    ap.add_argument("--max-server-hunks", type=int, default=4, help="Max hunks in terminal/serve/server.py (default: 4).")
    args = ap.parse_args(argv)

    ok, file_diffs, errors, base_ref = run_check(
        ROOT,
        base=args.base,
        max_hunk_lines=args.max_hunk_lines,
        max_server_hunks=args.max_server_hunks,
    )
    upstream = [fd for fd in file_diffs if not is_agx_exempt(fd.path)]
    srv = next((fd for fd in upstream if fd.path == "terminal/serve/server.py"), None)
    srv_hunks = len(srv.hunks) if srv else 0
    print(f"[agx-hooks] base={base_ref} upstream_files={len(upstream)} server_hunks={srv_hunks}/{args.max_server_hunks} max_hunk_lines={args.max_hunk_lines}")
    for fd in upstream:
        print(f"  {fd.path}: hunks={len(fd.hunks)} max_hunk={fd.max_hunk_lines} (+{fd.total_added}/-{fd.total_removed})")
    if not ok:
        for err in errors:
            print(f"[agx-hooks] FAIL: {err}", file=sys.stderr)
        return 1
    print("[agx-hooks] PASS: all upstream hooks within budget and 0 __global__ kernels outside agx/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
