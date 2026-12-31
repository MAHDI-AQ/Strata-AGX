#!/usr/bin/env python3
"""Safe PR creation helper for Strata-AGX (enforces title-area + verified Linux CI receipt).

Usage:
    python3 tools/agx/open_pr.py --title "[Engine] short summary" --body-file pr.md
    python3 tools/agx/open_pr.py --title "[Docs] update guide" --body "..." --dry-run
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import local_ci_mirror as lcm  # noqa: E402


def _origin_repo_slug(repo: Path) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo), "remote", "get-url", "origin"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return ""
    url = r.stdout.strip().rstrip("/")
    m = re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?$", url, re.IGNORECASE)
    return m.group(1) if m else ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate PR title & local Linux CI receipt before opening a GitHub PR.")
    ap.add_argument("--repo", type=Path, default=REPO_ROOT)
    ap.add_argument("--github-repo", default="", help="Target GitHub owner/repo (defaults to origin remote).")
    ap.add_argument("--title", required=True, help="PR title starting with [Engine], [GUI], [TUI], [Benchmark], [Docs], or [Other].")
    ap.add_argument("--base", default="main")
    ap.add_argument("--body", default="")
    ap.add_argument("--body-file", type=Path, default=None)
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--allow-host-receipt", action="store_true", help="Allow non-Linux receipt when Linux parity backend is unavailable.")
    ap.add_argument("--dry-run", action="store_true", help="Validate title + receipt and print gh command without opening PR.")
    args = ap.parse_args(argv)

    repo = args.repo.resolve()
    branch = lcm.current_branch(repo)
    if not branch or branch == "main":
        print(f"[open-pr] FAIL: Must run from a clean feature/release branch, not '{branch or 'detached HEAD'}'", file=sys.stderr)
        return 1

    ok_t, msg_t = lcm.check_title_area(args.title)
    if not ok_t:
        print(f"[open-pr] FAIL: {msg_t}", file=sys.stderr)
        return 1

    boundary_cmd = [
        sys.executable,
        str(repo / "tools/agx/check_public_boundary.py"),
        "--root",
        str(repo),
        "--branch",
        branch,
        "--pr-title",
        args.title,
    ]
    if args.base:
        r_base = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--verify", f"{args.base}^{{commit}}"],
            capture_output=True,
            text=True,
        )
        if r_base.returncode != 0:
            r_base = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "--verify", f"origin/{args.base}^{{commit}}"],
                capture_output=True,
                text=True,
            )
        if r_base.returncode != 0:
            print(f"[open-pr] FAIL: --base '{args.base}' does not resolve to a local commit", file=sys.stderr)
            return 1
        boundary_cmd.extend(["--mode", "push", "--strict", "--base", r_base.stdout.strip(), "--head", "HEAD"])
    r_b = subprocess.run(
        boundary_cmd,
        capture_output=True,
        text=True,
    )
    if r_b.returncode != 0:
        print(f"[open-pr] FAIL: check_public_boundary rejected branch/title:\n{r_b.stderr or r_b.stdout}", file=sys.stderr)
        return 1

    ok_rec, msg_rec = lcm.verify_receipt(repo, "HEAD", require_linux=not args.allow_host_receipt)
    if not ok_rec:
        print(
            f"[open-pr] FAIL: No valid pre-push CI receipt for HEAD ({msg_rec}).\n"
            f"Run first:\n  python3 tools/agx/local_ci_mirror.py --pre-push --linux-mirror --pr-title {args.title!r}",
            file=sys.stderr,
        )
        return 1

    gh_exe = shutil.which("gh") or "gh"
    gh_repo = args.github_repo or _origin_repo_slug(repo)
    cmd = [gh_exe, "pr", "create"]
    if gh_repo:
        cmd.extend(["-R", gh_repo])
    cmd.extend(["--base", args.base, "--head", branch, "--title", args.title])
    if args.body_file is not None:
        cmd.extend(["--body-file", str(args.body_file)])
    elif args.body:
        cmd.extend(["--body", args.body])
    else:
        cmd.append("--fill")
    if args.draft:
        cmd.append("--draft")

    print(f"[open-pr] VERIFIED: {msg_t} | {msg_rec}")
    if args.dry_run:
        print("[open-pr] DRY-RUN:", " ".join(cmd))
        return 0
    return subprocess.run(cmd, cwd=str(repo)).returncode


if __name__ == "__main__":
    raise SystemExit(main())
