#!/usr/bin/env python3
"""Enforce Strata-AGX hook-budget and sidecar boundary invariants against upstream v0.2.42.

Rules enforced on all non-AGX upstream files:
  1. Every diff hunk on an upstream file has at most `--max-hunk-lines` (default 5) added/removed lines.
  2. `terminal/serve/server.py` has at most `--max-server-hunks` (default 4) diff hunks.
  3. Zero new `__global__` CUDA kernels in upstream files outside `agx/` sidecar directories.
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

AGX_EXEMPT_GLOBS = (
    "engine/cmake/agx_*.cmake",
    "engine/include/strata/agx/*",
    "engine/include/strata/agx/**",
    "engine/src/agx/*",
    "engine/src/agx/**",
    "terminal/serve/agx/*",
    "terminal/serve/agx/**",
    "terminal/serve/nvme_reaper.py",
    "terminal/serve/nvme_session_streamer.py",
    "terminal/serve/nvme_streamer.c",
    "terminal/serve/session_router.py",
    "terminal/serve/vision.py",
    "terminal/serve/test_agx_*.py",
    "tools/agx/*",
    "tools/agx/**",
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
    norm = rel_path.replace("\\", "/").lstrip("./")
    return any(fnmatch.fnmatch(norm, pat) for pat in AGX_EXEMPT_GLOBS)


def parse_unified_diff(diff_text: str) -> list[FileDiff]:
    files: list[FileDiff] = []
    cur_file: FileDiff | None = None
    cur_hunk: Hunk | None = None
    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            cur_hunk = None
            cur_file = None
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
            cur_hunk = Hunk(
                old_start=int(m.group(1)),
                old_count=int(m.group(2) if m.group(2) is not None else 1),
                new_start=int(m.group(3)),
                new_count=int(m.group(4) if m.group(4) is not None else 1),
                added_lines=[],
                removed_lines=[],
            )
            cur_file.hunks.append(cur_hunk)
            continue
        if cur_hunk is None:
            continue
        if line.startswith("+") and not line.startswith("+++"):
            cur_hunk.added_lines.append(line[1:])
        elif line.startswith("-") and not line.startswith("---"):
            cur_hunk.removed_lines.append(line[1:])
    return files


def audit_changes(
    file_diffs: list[FileDiff],
    *,
    untracked_files: list[tuple[str, str]] | None = None,
    max_hunk_lines: int = 5,
    max_server_hunks: int = 4,
) -> list[str]:
    errors: list[str] = []
    for fd in file_diffs:
        if is_agx_exempt(fd.path):
            continue
        if fd.path == "terminal/serve/server.py" and len(fd.hunks) > max_server_hunks:
            errors.append(
                f"{fd.path}: {len(fd.hunks)} hunks exceeds limit <= {max_server_hunks}"
            )
        for idx, h in enumerate(fd.hunks, 1):
            if h.max_changed_lines > max_hunk_lines:
                errors.append(
                    f"{fd.path}: hunk #{idx} at +{h.new_start} has {h.max_changed_lines} changed lines "
                    f"(+{len(h.added_lines)}/-{len(h.removed_lines)} > limit {max_hunk_lines})"
                )
            for added in h.added_lines:
                if GLOBAL_RE.search(added):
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
) -> tuple[bool, list[FileDiff], list[str], str]:
    base_ref = base or detect_default_base(repo_root)
    diff_res = subprocess.run(
        ["git", "diff", "-U0", base_ref],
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
    errors = audit_changes(
        file_diffs,
        untracked_files=untracked_pairs,
        max_hunk_lines=max_hunk_lines,
        max_server_hunks=max_server_hunks,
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
