#!/usr/bin/env python3
"""Single-Source-of-Truth Local & GitHub Actions CI Mirror for Strata-AGX.

Mirrors the 4 active public CI workflows listed in `tools/agx/ci_mirror_manifest.json`
(`agx-ci.yml`, `docs.yml`, `title-area.yml`, `scripts-test.yml`) locally against a clean
`git archive` snapshot (defaulting to Linux ext4 + Python 3.12 + Node 22 parity via Docker
or WSL2 on Windows) so commits fail locally instead of publicly. The remaining 10 upstream
workflows (`backends.yml`, `check.yml`, `docker-images.yml`, `intake.yml`, `intel-runner.yml`,
`metal-build.yml`, `reopen.yml`, `snapshot.yml`, `terminal-minimal-server.yml`,
`terminal-portable-monitor.yml`) are NOT mirrored by this script.

Examples:
    # Fast working-tree check during development (~8s)
    python3 tools/agx/local_ci_mirror.py --live --profile fast

    # Auto-fix deterministic generated artifacts (settings register, capabilities, recipes)
    python3 tools/agx/local_ci_mirror.py --fix --live --profile fast

    # Full pre-push clean-snapshot Linux parity mirror + receipt (mandatory before origin push)
    python3 tools/agx/local_ci_mirror.py --pre-push --linux-mirror --pr-title "[Engine] summary"

    # GitHub Actions SSOT entrypoint (.github/workflows/agx-ci.yml)
    python3 tools/agx/local_ci_mirror.py --live --profile ci --branch "$BRANCH" --pr-title "$TITLE"
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MANIFEST_REL = "tools/agx/ci_mirror_manifest.json"
DEFAULT_DOCKER_IMAGE = os.environ.get("AGX_CI_DOCKER_IMAGE", "agx-ci-mirror:ubuntu24-py312-node22")
REQUIRED_TITLE_AREAS = ("[Engine]", "[GUI]", "[TUI]", "[Benchmark]", "[Docs]", "[Other]")
ALLOWED_PR_TITLE_RE = re.compile(r"^\[(?:Engine|GUI|TUI|Benchmark|Docs|Other)\] \S")
RECEIPT_VERSION = 1
DEFAULT_RECEIPT_MAX_AGE_S = 86400


def _git(repo: Path, *args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def resolve_commit_and_tree(repo: Path, ref: str) -> tuple[str, str]:
    r_c = _git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
    if r_c.returncode != 0:
        raise RuntimeError(f"Cannot resolve commit for ref '{ref}': {r_c.stderr.strip()}")
    commit_sha = r_c.stdout.strip()
    r_t = _git(repo, "rev-parse", "--verify", f"{commit_sha}^{{tree}}")
    if r_t.returncode != 0:
        raise RuntimeError(f"Cannot resolve tree for commit '{commit_sha}': {r_t.stderr.strip()}")
    return commit_sha, r_t.stdout.strip()


def git_common_dir(repo: Path) -> Path:
    r = _git(repo, "rev-parse", "--git-common-dir")
    if r.returncode != 0:
        raise RuntimeError(f"Not a git repository: {repo}")
    p = Path(r.stdout.strip())
    return p if p.is_absolute() else (repo / p).resolve()


def blob_sha256(repo: Path, ref: str, rel_path: str) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo), "show", f"{ref}:{rel_path}"],
        capture_output=True,
    )
    if r.returncode != 0:
        return ""
    return hashlib.sha256(r.stdout).hexdigest()


def current_branch(repo: Path) -> str:
    r = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    if r.returncode != 0:
        return ""
    br = r.stdout.strip()
    return "" if br == "HEAD" else br


def tracked_tree_dirty(repo: Path) -> list[str]:
    r = _git(repo, "status", "--porcelain", "--untracked-files=no")
    if r.returncode != 0:
        return []
    return [line for line in r.stdout.splitlines() if line.strip()]


def load_manifest(root: Path) -> dict[str, Any]:
    path = root / MANIFEST_REL
    if not path.is_file():
        raise FileNotFoundError(f"Missing CI mirror manifest: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def check_title_area(pr_title: str) -> tuple[bool, str]:
    if not pr_title:
        return True, "no --pr-title supplied (skipped)"
    if not ALLOWED_PR_TITLE_RE.match(pr_title):
        return (
            False,
            f"PR title '{pr_title}' must start with one of {', '.join(REQUIRED_TITLE_AREAS)} followed by a description",
        )
    return True, f"Title OK: {pr_title}"


def check_workflow_parity(root: Path, manifest: dict[str, Any]) -> tuple[bool, str]:
    errors: list[str] = []
    wf_dir = root / ".github" / "workflows"
    active = manifest.get("active_workflows") or {}
    for wf_name in active:
        wf_path = wf_dir / wf_name
        if not wf_path.is_file():
            errors.append(f"missing active workflow file .github/workflows/{wf_name}")
            continue
        txt = wf_path.read_text(encoding="utf-8", errors="replace")
        if wf_name == "agx-ci.yml" and "tools/agx/local_ci_mirror.py" not in txt:
            errors.append("agx-ci.yml must invoke tools/agx/local_ci_mirror.py as single source of truth")
        if wf_name == "docs.yml" and "tools/check --only docs" not in txt:
            errors.append("docs.yml no longer invokes 'tools/check --only docs' — update ci_mirror_manifest.json")
        if wf_name == "scripts-test.yml" and "node --test .github/scripts/item-check.test.js" not in txt:
            errors.append("scripts-test.yml command changed — update ci_mirror_manifest.json")
        if wf_name == "title-area.yml":
            for area in REQUIRED_TITLE_AREAS:
                if area not in txt:
                    errors.append(f"title-area.yml missing expected prefix {area}")
    if errors:
        return False, "; ".join(errors)
    return True, f"verified {len(active)} active workflow definitions match {MANIFEST_REL}"


def _node_major(node_exe: str) -> int | None:
    try:
        r = subprocess.run([node_exe, "--version"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    m = re.match(r"^v?(\d+)", r.stdout.strip())
    return int(m.group(1)) if m else None


def _run_step(
    name: str,
    cmd: list[str],
    *,
    cwd: Path,
    timeout: int = 180,
) -> dict[str, Any]:
    t0 = time.monotonic()
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        r = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        ok = r.returncode == 0
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        return {
            "step": name,
            "ok": ok,
            "rc": r.returncode,
            "seconds": round(time.monotonic() - t0, 2),
            "output": out[-2500:],
        }
    except subprocess.TimeoutExpired:
        return {
            "step": name,
            "ok": False,
            "rc": 124,
            "seconds": round(time.monotonic() - t0, 2),
            "output": f"TIMEOUT after {timeout}s: {' '.join(cmd)}",
        }
    except OSError as exc:
        return {
            "step": name,
            "ok": False,
            "rc": 127,
            "seconds": round(time.monotonic() - t0, 2),
            "output": f"EXEC_ERROR: {exc}",
        }


def run_deterministic_fixes(root: Path, py_exe: str) -> list[dict[str, Any]]:
    fixes = [
        ("fix:settings-register", [py_exe, "tools/agx/sync_settings_register.py", "--with-docs"]),
        ("fix:capability-table", [py_exe, "tools/capability_table.py", "--write"]),
        ("fix:community-recipes", [py_exe, "tools/agx_wizard.py", "--render-community-recipes"]),
    ]
    results = []
    for name, cmd in fixes:
        results.append(_run_step(name, cmd, cwd=root, timeout=120))
    return results


def check_py312_syntax(root: Path) -> tuple[bool, str]:
    """Ensure AGX/CI/terminal/scripts Python files parse strictly under Python 3.12 grammar."""
    files: list[Path] = []
    for rel in (
        "tools/agx",
        "tools/agx_wizard.py",
        "tools/test_agx_wizard.py",
        "tests/test_community_recipes.py",
        "terminal",
        "scripts",
    ):
        p = root / rel
        if p.is_dir():
            files.extend(sorted(p.rglob("*.py")))
        elif p.is_file():
            files.append(p)
    errors: list[str] = []
    for f in files:
        try:
            src = f.read_text(encoding="utf-8-sig")
            ast.parse(src, filename=str(f), feature_version=(3, 12))
        except (SyntaxError, UnicodeDecodeError) as exc:
            lineno = getattr(exc, "lineno", "?")
            msg = getattr(exc, "msg", str(exc))
            errors.append(f"{f.relative_to(root).as_posix()}:{lineno}: PY312_SYNTAX_ERROR: {msg}")
    if errors:
        return False, "\n".join(errors)
    return True, f"parsed {len(files)} Python files under strict Python 3.12 AST grammar"


def check_blob_hygiene(repo: Path, ref: str, base: str = "") -> tuple[bool, str]:
    """Check git tree for case collisions, CRLF in LF blobs (changed files), and exec bits on shell entrypoints."""
    errors: list[str] = []
    r_tree = _git(repo, "ls-tree", "-r", ref)
    if r_tree.returncode != 0:
        return False, f"git ls-tree failed for {ref}: {r_tree.stderr.strip()}"

    seen_lower: dict[str, str] = {}
    modes: dict[str, tuple[str, str]] = {}
    for line in r_tree.stdout.splitlines():
        if "\t" not in line:
            continue
        meta, path = line.split("\t", 1)
        parts = meta.split()
        if len(parts) < 3:
            continue
        mode, _kind, oid = parts[0], parts[1], parts[2]
        modes[path] = (mode, oid)
        low = path.lower()
        if low in seen_lower and seen_lower[low] != path:
            errors.append(f"CASE_COLLISION: '{seen_lower[low]}' collides with '{path}' on case-insensitive FS")
        seen_lower[low] = path

    # Enforce 100755 on AGX shell scripts
    for path, (mode, _oid) in modes.items():
        if path.startswith("tools/agx/") and path.endswith(".sh"):
            if mode != "100755":
                errors.append(f"MISSING_EXECUTABLE_MODE_100755: {path} has git mode {mode}")

    # Check raw git blobs of changed files (or AGX files if no base) for unintended CRLF
    check_paths: list[str] = []
    if base:
        r_diff = _git(repo, "diff", "--name-only", "--diff-filter=AM", base, ref)
        if r_diff.returncode == 0:
            check_paths = [p.strip() for p in r_diff.stdout.splitlines() if p.strip()]
    else:
        check_paths = [p for p in modes if p.startswith(("tools/agx/", "docs/agx/", ".github/workflows/agx-"))]

    crlf_allowed_ext = (".bat", ".cmd", ".ps1", ".png", ".jpg", ".jpeg", ".webp", ".pdf", ".zip", ".gz", ".ico", ".woff2")
    for path in check_paths:
        if path.lower().endswith(crlf_allowed_ext) or path not in modes:
            continue
        if path.startswith(("terminal/bench/prompts/", "engine/tests/data/native_experts/", "terminal/data/quant_quality/", "terminal/serve/web/vendor/", "terminal/tools/image/gate/data/")):
            continue
        oid = modes[path][1]
        blob = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", oid], capture_output=True)
        if blob.returncode == 0 and b"\x00" not in blob.stdout[:8192] and b"\r\n" in blob.stdout:
            errors.append(f"CRLF_IN_GIT_BLOB: {path} contains raw CRLF bytes (normalize to LF)")

    if errors:
        return False, "\n".join(errors[:20])
    return True, f"checked {len(modes)} paths (0 case collisions), {len(check_paths)} blobs (0 CRLF), exec modes OK"


def steps_for_profile(profile: str, only: list[str] | None = None) -> list[str]:
    if profile == "fast":
        seq = ["title-area", "workflow-parity", "py312-syntax", "boundary", "settings-sync", "docs-fast", "agx-pytest", "scripts-test"]
    elif profile == "ci":
        seq = ["title-area", "workflow-parity", "py312-syntax", "boundary", "settings-sync", "check-no-ggml", "agx-pytest", "scripts-test"]
    elif profile == "push":
        seq = ["title-area", "workflow-parity", "py312-syntax", "boundary", "settings-sync", "docs", "check-no-ggml", "agx-pytest", "scripts-test"]
    else:
        raise ValueError(f"Unknown profile: {profile}")
    if only:
        only_set = {s.strip() for s in only if s.strip()}
        return [s for s in seq if s in only_set]
    return seq


def run_steps_in_tree(
    root: Path,
    *,
    profile: str,
    py_exe: str,
    branch: str = "",
    pr_title: str = "",
    base: str = "",
    head: str = "",
    git_dir: Path | None = None,
    mode: str = "ci",
    only: list[str] | None = None,
    skip_git_history_in_boundary: bool = False,
    denylist: str = "",
    strict: bool = False,
) -> tuple[bool, list[dict[str, Any]]]:
    manifest = load_manifest(root)
    steps = steps_for_profile(profile, only=only)
    results: list[dict[str, Any]] = []
    node_exe = shutil.which("node")
    node_min = int(manifest.get("node_min_major", 22))
    eff_denylist = denylist or os.environ.get("PRIVACY_DENYLIST_PATH", "")

    for step in steps:
        t0 = time.monotonic()
        if step == "title-area":
            ok, msg = check_title_area(pr_title)
            results.append({"step": step, "ok": ok, "rc": 0 if ok else 1, "seconds": round(time.monotonic() - t0, 2), "output": msg})
            continue

        if step == "workflow-parity":
            ok, msg = check_workflow_parity(root, manifest)
            results.append({"step": step, "ok": ok, "rc": 0 if ok else 1, "seconds": round(time.monotonic() - t0, 2), "output": msg})
            continue

        if step == "py312-syntax":
            ok, msg = check_py312_syntax(root)
            results.append({"step": step, "ok": ok, "rc": 0 if ok else 1, "seconds": round(time.monotonic() - t0, 2), "output": msg})
            continue

        if step == "boundary":
            cmd = [py_exe, "tools/agx/check_public_boundary.py", "--root", str(root), "--mode", mode]
            if strict or mode in ("ci", "push"):
                cmd.append("--strict")
            if eff_denylist:
                cmd.extend(["--denylist", eff_denylist])
            if branch:
                cmd.extend(["--branch", branch])
            if pr_title:
                cmd.extend(["--pr-title", pr_title])
            if skip_git_history_in_boundary:
                cmd.append("--skip-git-history")
            elif base and head:
                cmd.extend(["--base", base, "--head", head])
                if git_dir is not None:
                    cmd.extend(["--git-dir", str(git_dir)])
            results.append(_run_step(step, cmd, cwd=root, timeout=60))
            continue

        if step == "settings-sync":
            results.append(_run_step(step, [py_exe, "tools/agx/sync_settings_register.py", "--check"], cwd=root, timeout=90))
            continue

        if step == "check-no-ggml":
            results.append(_run_step(step, [py_exe, "tools/check_no_ggml.py", "--sources"], cwd=root, timeout=120))
            continue

        if step == "docs":
            with tempfile.TemporaryDirectory(prefix="agx-docs-") as scratch:
                cmd = [
                    py_exe,
                    "tools/check",
                    "--only",
                    "docs",
                    "--strict",
                    "--keep",
                    "--scratch",
                    scratch,
                    "--json",
                    str(Path(scratch) / "result.json"),
                ]
                res = _run_step(step, cmd, cwd=root, timeout=240)
                if not res["ok"]:
                    docs_log = Path(scratch) / "docs.log"
                    if docs_log.is_file():
                        tail = docs_log.read_text(encoding="utf-8", errors="replace")[-1800:]
                        res["output"] = (res["output"] + "\n--- docs.log ---\n" + tail).strip()
                results.append(res)
            continue

        if step == "docs-fast":
            sub_cmds = [
                [py_exe, "tools/check_links.py"],
                [py_exe, "tools/release_manifest.py", "--check"],
                [py_exe, "tools/capability_table.py", "--check"],
                [py_exe, "tools/settings_register.py", "--check"],
            ]
            combined_out: list[str] = []
            ok = True
            rc = 0
            for sc in sub_cmds:
                sr = _run_step(step, sc, cwd=root, timeout=60)
                combined_out.append(f"$ {' '.join(sc[1:])}\n{sr['output']}")
                if not sr["ok"]:
                    ok = False
                    rc = sr["rc"]
            results.append({
                "step": step,
                "ok": ok,
                "rc": rc,
                "seconds": round(time.monotonic() - t0, 2),
                "output": "\n".join(combined_out)[-2500:],
            })
            continue

        if step == "agx-pytest":
            # Fail closed if pytest, pytest-timeout, or serving test deps are missing
            probe = _run_step(step, [py_exe, "-c", "import pytest, pytest_timeout, jinja2, regex, numpy, PIL"], cwd=root, timeout=20)
            if not probe["ok"]:
                probe["output"] = "FAIL-CLOSED: pytest, pytest-timeout, jinja2, regex, numpy, and pillow are required (" + probe["output"] + ")"
                results.append(probe)
                continue
            raw_targets = list(manifest.get("pytest_targets") or [])
            targets: list[str] = []
            for t in raw_targets:
                if any(ch in t for ch in ("*", "?", "[")):
                    matches = sorted(p.relative_to(root).as_posix() for p in root.glob(t) if p.is_file())
                    if not matches:
                        results.append({
                            "step": step,
                            "ok": False,
                            "rc": 1,
                            "seconds": round(time.monotonic() - t0, 2),
                            "output": f"FAIL-CLOSED: pytest_targets pattern matched 0 files: {t}",
                        })
                        targets = []
                        break
                    targets.extend(matches)
                else:
                    targets.append(t)
            if not targets and raw_targets:
                continue
            r1 = _run_step(step, [py_exe, "-m", "pytest", "--timeout=30", "-q", *targets], cwd=root, timeout=180)
            hook_target = str(manifest.get("pytest_hook_target") or "")
            hook_filter = str(manifest.get("pytest_hook_filter") or "")
            if r1["ok"] and hook_target:
                cmd2 = [py_exe, "-m", "pytest", "--timeout=30", "-q", hook_target]
                if hook_filter:
                    cmd2.extend(["-k", hook_filter])
                r2 = _run_step(step, cmd2, cwd=root, timeout=120)
                r1["ok"] = r2["ok"]
                r1["rc"] = r2["rc"]
                r1["seconds"] = round(r1["seconds"] + r2["seconds"], 2)
                r1["output"] = (r1["output"] + "\n" + r2["output"]).strip()[-2500:]
            results.append(r1)
            continue

        if step == "scripts-test":
            if not node_exe:
                results.append({
                    "step": step,
                    "ok": False,
                    "rc": 127,
                    "seconds": round(time.monotonic() - t0, 2),
                    "output": "FAIL-CLOSED: 'node' executable not found (Node >= 22 required for scripts-test.yml parity)",
                })
                continue
            major = _node_major(node_exe)
            if major is None or major < node_min:
                results.append({
                    "step": step,
                    "ok": False,
                    "rc": 1,
                    "seconds": round(time.monotonic() - t0, 2),
                    "output": f"FAIL-CLOSED: Node v{major} < required v{node_min}",
                })
                continue
            results.append(_run_step(step, [node_exe, "--test", ".github/scripts/item-check.test.js"], cwd=root, timeout=60))
            continue

    all_ok = all(r["ok"] for r in results)
    return all_ok, results


def _docker_image_ready(image: str) -> bool:
    docker = shutil.which("docker")
    if not docker:
        return False
    try:
        r = subprocess.run([docker, "image", "inspect", image], capture_output=True, timeout=10)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _wsl_linux_ready(distro: str = "Ubuntu") -> tuple[bool, str]:
    if os.name != "nt" or not shutil.which("wsl"):
        return False, ""
    probe = (
        'for cand in "${AGX_CI_LINUX_PYTHON:-}" /opt/agx-ci-venv/bin/python '
        '"$HOME/.local/share/strata-ci-venv/bin/python" "$HOME/.local/bin/python3.12" '
        '$(command -v python3.12 2>/dev/null || true); do '
        'if [ -n "$cand" ] && [ -x "$cand" ]; then '
        'if "$cand" -c "import sys, pytest, pytest_timeout, jinja2, regex, numpy, PIL; assert sys.version_info[:2] == (3, 12)" 2>/dev/null; then '
        'echo "$cand"; exit 0; fi; fi; done; exit 1'
    )
    b64 = base64.b64encode(probe.encode("utf-8")).decode("ascii")
    try:
        r = subprocess.run(
            ["wsl", "-d", distro, "--", "bash", "-c", f"printf %s {b64} | base64 -d | bash"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if r.returncode == 0 and r.stdout.strip():
            return True, r.stdout.strip().splitlines()[-1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return False, ""


def detect_backend(requested: str, *, require_linux: bool) -> tuple[str, str]:
    """Return (backend_name, detail_or_python_path)."""
    is_linux = sys.platform.startswith("linux")
    if requested == "docker":
        if _docker_image_ready(DEFAULT_DOCKER_IMAGE):
            return "docker", DEFAULT_DOCKER_IMAGE
        raise RuntimeError(
            f"Docker image '{DEFAULT_DOCKER_IMAGE}' not found. Build once with:\n"
            f"  docker build -t {DEFAULT_DOCKER_IMAGE} -f tools/agx/ci_mirror.Dockerfile tools/agx/"
        )
    if requested == "wsl":
        ok, py = _wsl_linux_ready()
        if ok:
            return "wsl", py
        raise RuntimeError(
            "WSL2 Ubuntu Python 3.12 + pytest test deps venv not ready. Provision once with:\n"
            "  wsl -d Ubuntu -- bash -lc 'python3.12 -m venv /opt/agx-ci-venv && /opt/agx-ci-venv/bin/pip install pytest pytest-timeout jinja2 regex numpy pillow'"
        )
    if requested == "native":
        if require_linux and not is_linux:
            raise RuntimeError("--require-linux cannot run with --backend native on non-Linux OS")
        return ("native-linux" if is_linux else "native-host"), sys.executable

    # auto selection
    if is_linux:
        if _docker_image_ready(DEFAULT_DOCKER_IMAGE) and sys.version_info[:2] != (3, 12):
            return "docker", DEFAULT_DOCKER_IMAGE
        return "native-linux", sys.executable
    if _docker_image_ready(DEFAULT_DOCKER_IMAGE):
        return "docker", DEFAULT_DOCKER_IMAGE
    ok_wsl, wsl_py = _wsl_linux_ready()
    if ok_wsl:
        return "wsl", wsl_py
    if require_linux:
        raise RuntimeError(
            "FAIL-CLOSED (--require-linux): Neither Docker image "
            f"'{DEFAULT_DOCKER_IMAGE}' nor WSL2 Python 3.12 CI venv is ready.\n"
            "Bootstrap WSL2 once: wsl -d Ubuntu -- bash -lc 'python3.12 -m venv /opt/agx-ci-venv && /opt/agx-ci-venv/bin/pip install pytest pytest-timeout jinja2 regex numpy pillow'\n"
            f"Or Docker once: docker build -t {DEFAULT_DOCKER_IMAGE} -f tools/agx/ci_mirror.Dockerfile tools/agx/"
        )
    return "native-host", sys.executable


def _run_clean_snapshot_linux(
    repo: Path,
    ref: str,
    *,
    backend: str,
    detail: str,
    profile: str,
    branch: str,
    pr_title: str,
    only: list[str] | None,
    denylist: str = "",
    strict: bool = False,
) -> tuple[bool, dict[str, Any]]:
    eff_denylist = denylist or os.environ.get("PRIVACY_DENYLIST_PATH", "")
    host_denylist: Path | None = None
    if eff_denylist:
        host_denylist = Path(eff_denylist).expanduser().resolve()
        if not host_denylist.is_file():
            return False, {"ok": False, "error": f"Explicit denylist not found: {host_denylist}", "results": []}

    inner_args = [
        "tools/agx/local_ci_mirror.py",
        "--live",
        "--profile",
        profile,
        "--mode",
        "push",
        "--skip-git-history",
        "--json",
    ]
    if strict:
        inner_args.append("--strict")
    if branch:
        inner_args.extend(["--branch", branch])
    if pr_title:
        inner_args.extend(["--pr-title", pr_title])
    if only:
        inner_args.extend(["--only", ",".join(only)])

    joined_args = " ".join(shlex.quote(a) for a in inner_args)
    if backend == "docker":
        py_bin = "/opt/agx-ci-venv/bin/python"
        bash_script = (
            "set -euo pipefail\n"
            "mkdir -p /work/repo\n"
            "tar -x -C /work/repo\n"
            "cd /work/repo\n"
            f"{shlex.quote(py_bin)} {joined_args}\n"
        )
        b64 = base64.b64encode(bash_script.encode("utf-8")).decode("ascii")
        docker_extra: list[str] = []
        if host_denylist is not None:
            docker_extra.extend([
                "-v",
                f"{host_denylist}:/etc/agx-privacy-denylist.txt:ro",
                "-e",
                "PRIVACY_DENYLIST_PATH=/etc/agx-privacy-denylist.txt",
            ])
        runner_cmd = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network=none",
            "--tmpfs",
            "/work:rw,exec,size=1g",
            *docker_extra,
            "--entrypoint",
            "/bin/bash",
            detail,
            "-c",
            f"bash <(printf %s {b64} | base64 -d)",
        ]
    elif backend == "wsl":
        py_bin = detail
        wsl_deny_line = ""
        if host_denylist is not None:
            deny_b64 = base64.b64encode(host_denylist.read_bytes()).decode("ascii")
            wsl_deny_line = (
                'dl=$(mktemp /tmp/agx-deny-XXXXXX)\n'
                'trap \'rm -rf "$d" "$dl"\' EXIT\n'
                f'printf %s {deny_b64} | base64 -d > "$dl"\n'
                'export PRIVACY_DENYLIST_PATH="$dl"\n'
            )
        bash_script = (
            "set -euo pipefail\n"
            'd=$(mktemp -d /tmp/agx-ci-XXXXXX)\n'
            + (wsl_deny_line if wsl_deny_line else 'trap \'rm -rf "$d"\' EXIT\n')
            + 'tar -x -C "$d"\n'
            'cd "$d"\n'
            f"{shlex.quote(py_bin)} {joined_args}\n"
        )
        b64 = base64.b64encode(bash_script.encode("utf-8")).decode("ascii")
        runner_cmd = [
            "wsl",
            "-d",
            "Ubuntu",
            "--",
            "bash",
            "-c",
            f"bash <(printf %s {b64} | base64 -d)",
        ]
    else:
        raise ValueError(f"Unsupported remote linux backend: {backend}")

    arch = subprocess.Popen(["git", "-C", str(repo), "archive", "--format=tar", ref], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert arch.stdout is not None
    r = subprocess.run(
        runner_cmd,
        stdin=arch.stdout,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    arch.stdout.close()
    arch_err = (arch.stderr.read().decode("utf-8", errors="replace") if arch.stderr else "").strip()
    arch.wait()
    if arch.returncode != 0 and r.returncode == 0:
        return False, {"ok": False, "error": f"git archive failed ({arch.returncode}): {arch_err}", "results": []}

    raw_out = (r.stdout or "").strip()
    payload: dict[str, Any] | None = None
    # Parse last JSON object printed on stdout
    for line in reversed(raw_out.splitlines()):
        line_s = line.strip()
        if line_s.startswith("{") and line_s.endswith("}"):
            try:
                payload = json.loads(line_s)
                break
            except json.JSONDecodeError:
                continue
    if payload is None:
        return False, {
            "ok": False,
            "error": f"Linux backend '{backend}' failed (rc={r.returncode}): {(r.stderr or raw_out)[-1500:]}",
            "results": [],
        }
    return bool(payload.get("ok")) and r.returncode == 0, payload


def _run_clean_snapshot_local(
    repo: Path,
    ref: str,
    *,
    py_exe: str,
    profile: str,
    branch: str,
    pr_title: str,
    base: str,
    head: str,
    only: list[str] | None,
    denylist: str = "",
    strict: bool = False,
) -> tuple[bool, dict[str, Any]]:
    gdir = git_common_dir(repo)
    with tempfile.TemporaryDirectory(prefix="agx-ci-snap-") as td:
        snap = Path(td)
        arch = subprocess.Popen(["git", "-C", str(repo), "archive", "--format=tar", ref], stdout=subprocess.PIPE)
        assert arch.stdout is not None
        import tarfile

        with tarfile.open(fileobj=arch.stdout, mode="r|") as tf:
            tf.extractall(path=snap, filter="data")
        arch.stdout.close()
        arch.wait()
        if arch.returncode != 0:
            return False, {"ok": False, "error": f"git archive failed for {ref}", "results": []}
        ok, results = run_steps_in_tree(
            snap,
            profile=profile,
            py_exe=py_exe,
            branch=branch,
            pr_title=pr_title,
            base=base,
            head=head,
            git_dir=gdir,
            mode="push",
            only=only,
            denylist=denylist,
            strict=strict,
        )
        return ok, {
            "ok": ok,
            "os_platform": sys.platform,
            "python_version": platform.python_version(),
            "node_version": _node_major(shutil.which("node") or "") or "",
            "results": results,
        }


def receipt_path(repo: Path, commit_sha: str) -> Path:
    return git_common_dir(repo) / "agx-ci-receipts" / f"{commit_sha}.json"


def write_receipt(
    repo: Path,
    *,
    commit_sha: str,
    tree_sha: str,
    backend: str,
    profile: str,
    payload: dict[str, Any],
) -> Path:
    rp = receipt_path(repo, commit_sha)
    rp.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "receipt_version": RECEIPT_VERSION,
        "commit_sha": commit_sha,
        "tree_sha": tree_sha,
        "mirror_sha256": blob_sha256(repo, commit_sha, "tools/agx/local_ci_mirror.py"),
        "manifest_sha256": blob_sha256(repo, commit_sha, MANIFEST_REL),
        "backend": backend,
        "os_platform": payload.get("os_platform", sys.platform),
        "python_version": payload.get("python_version", platform.python_version()),
        "node_version": payload.get("node_version", ""),
        "profile": profile,
        "steps_passed": [r["step"] for r in payload.get("results", []) if r.get("ok")],
        "utc_ts": datetime.now(timezone.utc).isoformat(),
    }
    rp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return rp


def verify_receipt(
    repo: Path,
    ref: str,
    *,
    require_linux: bool = True,
    max_age_s: int = DEFAULT_RECEIPT_MAX_AGE_S,
) -> tuple[bool, str]:
    try:
        commit_sha, tree_sha = resolve_commit_and_tree(repo, ref)
    except RuntimeError as exc:
        return False, str(exc)
    rp = receipt_path(repo, commit_sha)
    if not rp.is_file():
        return False, f"no cached CI receipt for {commit_sha[:12]}"
    try:
        data = json.loads(rp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, f"corrupt receipt JSON: {exc}"
    if data.get("receipt_version") != RECEIPT_VERSION:
        return False, "stale receipt schema version"
    if data.get("commit_sha") != commit_sha or data.get("tree_sha") != tree_sha:
        return False, "receipt commit/tree SHA mismatch"
    if data.get("profile") != "push":
        return False, f"receipt profile is '{data.get('profile')}', need 'push'"
    required_steps = set(steps_for_profile("push"))
    passed_steps = set(data.get("steps_passed") or ())
    missing_steps = sorted(required_steps - passed_steps)
    if missing_steps:
        return False, f"receipt missing required push steps: {', '.join(missing_steps)}"
    if require_linux and data.get("backend") not in ("docker", "wsl", "native-linux"):
        return False, f"receipt backend '{data.get('backend')}' is not a Linux parity backend"
    cur_mirror = blob_sha256(repo, commit_sha, "tools/agx/local_ci_mirror.py")
    cur_manifest = blob_sha256(repo, commit_sha, MANIFEST_REL)
    if not cur_mirror or data.get("mirror_sha256") != cur_mirror:
        return False, "receipt mirror_sha256 mismatch"
    if not cur_manifest or data.get("manifest_sha256") != cur_manifest:
        return False, "receipt manifest_sha256 mismatch"
    try:
        ts = datetime.fromisoformat(str(data.get("utc_ts", "")))
        age = (datetime.now(timezone.utc) - ts).total_seconds()
        if age < -60 or age > max_age_s:
            return False, f"receipt expired (age={int(age)}s > {max_age_s}s)"
    except ValueError:
        return False, "invalid receipt utc_ts"
    return True, f"valid {data['backend']} receipt ({data.get('python_version')}) @ {commit_sha[:12]}"


def _print_report(results: list[dict[str, Any]], *, backend: str, profile: str, total_s: float) -> None:
    print(f"\n[agx-ci-mirror] profile={profile} backend={backend} total={total_s:.2f}s")
    print(f"{'STEP':<18} {'STATUS':<8} {'TIME':>6}")
    for r in results:
        st = "PASS" if r["ok"] else f"FAIL({r['rc']})"
        print(f"{r['step']:<18} {st:<8} {r['seconds']:>5.2f}s")
        if not r["ok"] and r.get("output"):
            print("  --- failure output ---")
            for ln in r["output"].splitlines()[-25:]:
                print(f"  {ln}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strata-AGX Single-Source-of-Truth Local & CI Mirror.")
    ap.add_argument("--repo", type=Path, default=REPO_ROOT, help="Repository root.")
    ap.add_argument("--ref", default="HEAD", help="Git ref/commit SHA to test in clean-snapshot mode.")
    ap.add_argument("--live", action="store_true", help="Run directly on the live working tree (no git archive).")
    ap.add_argument("--profile", choices=("fast", "push", "ci"), default="fast")
    ap.add_argument("--pre-push", action="store_true", help="Shorthand for clean-snapshot --profile push + dirty check + receipt.")
    ap.add_argument("--linux-mirror", "--require-linux", dest="require_linux", action="store_true", help="Fail closed unless executed on Linux parity backend (docker/wsl/native-linux).")
    ap.add_argument("--backend", choices=("auto", "docker", "wsl", "native"), default="auto")
    ap.add_argument("--mode", choices=("", "ci", "push", "repo"), default="")
    ap.add_argument("--branch", default="", help="Target branch name for public boundary check.")
    ap.add_argument("--pr-title", default="", help="Pull request title to validate against title-area.yml & boundary.")
    ap.add_argument("--check-pr-title", default="", help="Validate a PR title only and exit.")
    ap.add_argument("--base", default="", help="Base commit SHA for commit/diff leak scanning.")
    ap.add_argument("--head", default="", help="Head commit SHA for commit/diff leak scanning.")
    ap.add_argument("--only", default="", help="Comma-separated subset of steps to run.")
    ap.add_argument("--fix", action="store_true", help="Run deterministic autofixes before checks (live working tree only).")
    ap.add_argument("--write-receipt", action="store_true", help="Write local commit receipt on green --profile push.")
    ap.add_argument("--check-receipt", action="store_true", help="Check cached commit receipt for --ref and exit.")
    ap.add_argument("--denylist", default=os.environ.get("PRIVACY_DENYLIST_PATH", ""), help="Optional external privacy denylist path (forwarded to boundary gate and Linux backends).")
    ap.add_argument("--skip-git-history", action="store_true", help="Internal flag when running inside a .git-less clean archive.")
    ap.add_argument("--strict", action="store_true", help="Fail closed on missing tools, denylist, or diff ranges.")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit single-line JSON report to stdout.")
    args = ap.parse_args(argv)

    repo = args.repo.resolve()
    t0 = time.monotonic()

    if args.check_pr_title:
        ok_t, msg_t = check_title_area(args.check_pr_title)
        r_b = _run_step(
            "boundary-title",
            [
                sys.executable,
                str(repo / "tools/agx/check_public_boundary.py"),
                "--root",
                str(repo),
                *(["--denylist", args.denylist] if args.denylist else []),
                "--pr-title",
                args.check_pr_title,
            ],
            cwd=repo,
            timeout=30,
        )
        ok = ok_t and r_b["ok"]
        print(msg_t if ok else f"FAIL: {msg_t}\n{r_b['output']}", file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1

    if args.check_receipt:
        ok, msg = verify_receipt(repo, args.ref, require_linux=args.require_linux)
        print(f"[agx-ci-receipt] {'OK' if ok else 'MISS'}: {msg}")
        return 0 if ok else 1

    profile = "push" if args.pre_push else args.profile
    mode = args.mode or ("push" if (args.pre_push or profile == "push") else ("ci" if profile == "ci" else "repo"))
    write_rec = args.write_receipt or args.pre_push
    only_list = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
    branch = args.branch or current_branch(repo)

    if args.fix:
        fix_res = run_deterministic_fixes(repo, sys.executable)
        bad_fixes = [r for r in fix_res if not r["ok"]]
        if bad_fixes:
            _print_report(fix_res, backend="fix", profile=profile, total_s=time.monotonic() - t0)
            return 1

    if args.pre_push and not args.live:
        dirty = tracked_tree_dirty(repo)
        if dirty:
            print(
                "[agx-ci-mirror] FAIL: Tracked working-tree changes exist. Commit or stash before --pre-push "
                "so the exact pushed commit is verified:\n  " + "\n  ".join(dirty[:15]),
                file=sys.stderr,
            )
            return 1

    if args.live:
        ok, results = run_steps_in_tree(
            repo,
            profile=profile,
            py_exe=sys.executable,
            branch=branch,
            pr_title=args.pr_title,
            base=args.base,
            head=args.head,
            mode=mode,
            only=only_list,
            skip_git_history_in_boundary=args.skip_git_history,
            denylist=args.denylist,
            strict=args.strict,
        )
        payload = {
            "ok": ok,
            "backend": "native-linux" if sys.platform.startswith("linux") else "native-host",
            "os_platform": sys.platform,
            "python_version": platform.python_version(),
            "node_version": _node_major(shutil.which("node") or "") or "",
            "profile": profile,
            "results": results,
        }
        if args.as_json:
            print(json.dumps(payload))
        else:
            _print_report(results, backend=payload["backend"], profile=profile, total_s=time.monotonic() - t0)
        return 0 if ok else 1

    # Clean git-archive snapshot mode (never fooled by dirty working trees or untracked files!)
    commit_sha, tree_sha = resolve_commit_and_tree(repo, args.ref)
    base_sha = args.base
    if not base_sha and mode == "push":
        r_mb = _git(repo, "merge-base", "origin/main", commit_sha)
        if r_mb.returncode == 0 and r_mb.stdout.strip() and r_mb.stdout.strip() != commit_sha:
            base_sha = r_mb.stdout.strip()
        else:
            r_p = _git(repo, "rev-parse", "--verify", f"{commit_sha}~1")
            base_sha = r_p.stdout.strip() if (r_p.returncode == 0 and r_p.stdout.strip()) else ("0" * 40)

    try:
        backend, detail = detect_backend(args.backend, require_linux=args.require_linux)
    except RuntimeError as exc:
        print(f"[agx-ci-mirror] {exc}", file=sys.stderr)
        return 2

    if backend in ("docker", "wsl"):
        ok, payload = _run_clean_snapshot_linux(
            repo,
            commit_sha,
            backend=backend,
            detail=detail,
            profile=profile,
            branch=branch,
            pr_title=args.pr_title,
            only=only_list,
            denylist=args.denylist,
            strict=args.strict,
        )
        # Also run host git-blob hygiene (case collisions, raw CRLF, +x) & git-history boundary scan
        if not only_list or "blob-hygiene" in only_list:
            t_bh = time.monotonic()
            ok_bh, msg_bh = check_blob_hygiene(repo, commit_sha, base=base_sha)
            payload.setdefault("results", []).append({
                "step": "blob-hygiene",
                "ok": ok_bh,
                "rc": 0 if ok_bh else 1,
                "seconds": round(time.monotonic() - t_bh, 2),
                "output": msg_bh,
            })
            ok = ok and ok_bh
            payload["ok"] = ok
        if base_sha and not args.skip_git_history and (
            not only_list or "boundary" in only_list or "boundary-history" in only_list
        ):
            gdir = git_common_dir(repo)
            hist_res = _run_step(
                "boundary-history",
                [
                    sys.executable,
                    str(repo / "tools/agx/check_public_boundary.py"),
                    "--root",
                    str(repo),
                    "--git-dir",
                    str(gdir),
                    "--mode",
                    "push",
                    "--strict",
                    *(["--denylist", args.denylist] if args.denylist else []),
                    "--branch",
                    branch,
                    "--base",
                    base_sha,
                    "--head",
                    commit_sha,
                ],
                cwd=repo,
                timeout=60,
            )
            payload.setdefault("results", []).append(hist_res)
            ok = ok and hist_res["ok"]
            payload["ok"] = ok
    else:
        ok, payload = _run_clean_snapshot_local(
            repo,
            commit_sha,
            py_exe=detail,
            profile=profile,
            branch=branch,
            pr_title=args.pr_title,
            base=base_sha,
            head=commit_sha,
            only=only_list,
            denylist=args.denylist,
            strict=args.strict,
        )
        if not only_list or "blob-hygiene" in only_list:
            t_bh = time.monotonic()
            ok_bh, msg_bh = check_blob_hygiene(repo, commit_sha, base=base_sha)
            payload.setdefault("results", []).append({
                "step": "blob-hygiene",
                "ok": ok_bh,
                "rc": 0 if ok_bh else 1,
                "seconds": round(time.monotonic() - t_bh, 2),
                "output": msg_bh,
            })
            ok = ok and ok_bh
            payload["ok"] = ok

    payload["backend"] = backend
    payload["commit_sha"] = commit_sha
    payload["tree_sha"] = tree_sha

    if ok and write_rec and profile == "push" and not only_list:
        rp = write_receipt(
            repo,
            commit_sha=commit_sha,
            tree_sha=tree_sha,
            backend=backend,
            profile=profile,
            payload=payload,
        )
        payload["receipt"] = str(rp)

    if args.as_json:
        print(json.dumps(payload))
    else:
        if payload.get("error"):
            print(f"[agx-ci-mirror] ERROR: {payload['error']}", file=sys.stderr)
        _print_report(payload.get("results", []), backend=backend, profile=profile, total_s=time.monotonic() - t0)
        if ok and payload.get("receipt"):
            print(f"[agx-ci-mirror] RECEIPT: {payload['receipt']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
