#!/usr/bin/env python3
"""Public repository boundary & hygiene gate for Strata-AGX.

Runs in GitHub Actions (agx-ci.yml) and via local pre-push hooks.
Uses strictly generic structural patterns plus an optional external denylist
file referenced via PRIVACY_DENYLIST_PATH or --denylist (never embeds private
hostnames, user paths, or personal/repository identifiers).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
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
ALLOWED_PR_PREFIX_RE = re.compile(r"^\[(?:Engine|GUI|TUI|Benchmark|Docs|Other)\] \S")

ZERO_SHA = "0" * 40
EMPTY_TREE_SHA = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

GENERIC_LEAK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("rfc1918_ip", re.compile(r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b")),
    (
        "os_home_path",
        re.compile(r"(?:[A-Za-z]:[/\\]Users[/\\][^/\\\s`'\"<>]+[/\\]?|/home/[a-zA-Z0-9._-]+/|/mnt/c/Users/|/srv/(?!gguf/|models/|bench/)[a-zA-Z0-9._-]+/)"),
    ),
    (
        "private_key_block",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"),
    ),
    ("spec_id", re.compile(r"(?<![A-Za-z0-9_+\/-])U(?!128\b)\d{3}(?![A-Za-z0-9_])")),
    (
        "generic_ticket_id",
        re.compile(
            r"(?<![A-Za-z0-9])(?:[A-Z]-(?:[A-Z]{1,3}\d{2,}|REL-[A-Za-z0-9-]+)|K-(?:SLOP|AUD\d*|PUB\d*)-[A-Za-z0-9-]+)(?![A-Za-z0-9])"
        ),
    ),
    ("lesson_id", re.compile(r"(?i)(?<![A-Za-z0-9#])l[3-9]\d{2}(?![A-Za-z0-9])")),
    ("dossier_trap", re.compile(r"\b(?:Dossier\s+Trap|P0\s+Trap)\s*#\s*\d+", re.IGNORECASE)),
]

_URL_RE = re.compile(r"https?://\S+")
_GITHUB_LINE_ANCHOR_RE = re.compile(r"#L\d+(?:-L\d+)?(?![A-Za-z0-9_])")
_CPP_PREPROC_RE = re.compile(
    r"^\s*#\s*(?:include|define|undef|if|ifdef|ifndef|elif|else|endif|pragma|error|warning|line)\b"
)
_SLASH_COMMENT_SUFFIXES: frozenset[str] = frozenset(
    {
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hh",
        ".hpp",
        ".hxx",
        ".cu",
        ".cuh",
        ".hip",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".mjs",
        ".cjs",
        ".go",
        ".rs",
        ".java",
        ".kt",
        ".swift",
        ".mm",
        ".m",
        ".metal",
        ".wgsl",
        ".glsl",
    }
)
_HASH_COMMENT_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".sh",
        ".bash",
        ".zsh",
        ".yml",
        ".yaml",
        ".toml",
        ".cfg",
        ".ini",
        ".cmake",
        ".mk",
        ".ps1",
        ".rb",
        ".pl",
    }
)
_HASH_COMMENT_PREFIX_RE = re.compile(r"^\s*#(?!\s*!)")
_HASH_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)(#(?!!).*)$")
_SLASH_COMMENT_PREFIX_RE = re.compile(r"^\s*(?://+|/\*|\*(?:\s|$))")
_SLASH_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)(//.*|/\*.*)$")
_COMMENT_PREFIX_RE = re.compile(r"^\s*(?://+|/\*|\*(?:\s|$)|#(?!\s*!))")
_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)(//.*|#(?!!).*)$")
_NON_COMMENT_SUFFIXES: frozenset[str] = frozenset({".md", ".txt", ".rst", ".json", ".html", ".css", ".svg"})

DIFF_COMMENT_SLOP_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("comment_internal_ruling", re.compile(r"\b(?:Ruling\s*\d+|RULING4_FAIL|ruling4_violations)\b", re.IGNORECASE)),
    ("comment_internal_rule_num", re.compile(r"\bRule\s+(?:2[5-9]|[3-9]\d)\b", re.IGNORECASE)),
    ("comment_internal_slang", re.compile(r"\b(?:yapping|YAPPING_[A-Z0-9_]+)\b", re.IGNORECASE)),
    (
        "comment_internal_ticket",
        re.compile(r"(?<![A-Za-z0-9])K-(?:SLOP|AUD\d*|PUB\d*)-[A-Za-z0-9-]+(?![A-Za-z0-9])"),
    ),
    ("comment_hype_cheerleading", re.compile(r"(?:[A-Za-z0-9\)]!{2,}|!{3,})")),
]


_DUMMY_UDP_PROBE_RE = re.compile(r'connect\(\(\s*["\']10\.255\.255\.255["\']\s*,\s*1\s*\)\)')
_UPSTREAM_BUILD_BOX_RE = re.compile(r"\bl620\b", re.IGNORECASE)


def _search_pattern(
    label: str,
    rx: re.Pattern[str],
    text: str,
    *,
    allow_upstream_build_box: bool = False,
) -> re.Match[str] | None:
    if label == "rfc1918_ip":
        text = _DUMMY_UDP_PROBE_RE.sub("", text)
    if label == "lesson_id":
        text = _URL_RE.sub("", text)
        text = _GITHUB_LINE_ANCHOR_RE.sub("", text)
        if allow_upstream_build_box:
            text = _UPSTREAM_BUILD_BOX_RE.sub("", text)
    return rx.search(text)


def _extract_comment_text(rel: str, line: str) -> str | None:
    """Return comment text from an added source line, or None for non-comment/doc lines."""
    suffix = Path(rel).suffix.lower()
    if suffix in _NON_COMMENT_SUFFIXES:
        return None
    if line.lstrip().startswith("#!"):
        return None
    if suffix in _HASH_COMMENT_SUFFIXES:
        if _HASH_COMMENT_PREFIX_RE.match(line):
            return line
        m = _HASH_INLINE_COMMENT_RE.search(line)
        return m.group(1) if m else None
    if _CPP_PREPROC_RE.match(line):
        return None
    if suffix in _SLASH_COMMENT_SUFFIXES:
        if _SLASH_COMMENT_PREFIX_RE.match(line):
            return line
        m = _SLASH_INLINE_COMMENT_RE.search(line)
        return m.group(1) if m else None
    if _COMMENT_PREFIX_RE.match(line):
        return line
    m = _INLINE_COMMENT_RE.search(line)
    if m:
        return m.group(1)
    return None


def _is_zero_sha(sha: str) -> bool:
    return bool(sha) and set(sha) == {"0"}

# Patterns that commonly appear as synthetic placeholders or upstream hardware/line refs in
# unmodified upstream tests/tools (still enforced on all AGX-owned files, docs, configs,
# recipes, scripts, and all diffs).
UPSTREAM_TEST_EXEMPT_LABELS: frozenset[str] = frozenset({"rfc1918_ip", "os_home_path", "lesson_id"})

FORBIDDEN_PUBLIC_PATHS: tuple[str, ...] = (
    ".agent",
    ".agents",
    ".github/FUNDING.yml",
)
AGENTS_FORBIDDEN_PHRASES: tuple[str, ...] = (
    "Niko1221/Strata/releases/latest",
)
AGENTS_MAX_LINES = 80

SCAN_EXACT_FILES: tuple[str, ...] = (
    "README.md",
    "CHANGELOG.md",
    "AGENTS.md",
    "llms.txt",
    "THIRD_PARTY_NOTICES.md",
)
SCAN_PREFIXES: tuple[str, ...] = (
    ".github/",
    "clients/",
    "tests/",
    "docs/agx/",
    "docs/results/",
    "docs/explorer/",
    "configs/",
    "recipes/",
    "scripts/",
    "tools/",
    "terminal/",
    "engine/src/agx/",
    "engine/include/strata/agx/",
)
SELF_SKIP_FILES: frozenset[str] = frozenset(
    {
        "tools/agx/check_public_boundary.py",
        "tools/agx/test_check_public_boundary.py",
        "tools/agx/test_local_ci_mirror.py",
    }
)
BINARY_SUFFIXES: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".bmp",
        ".ico",
        ".ttf",
        ".otf",
        ".woff",
        ".woff2",
        ".bin",
        ".gguf",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".a",
        ".o",
        ".pyc",
        ".zip",
        ".gz",
        ".tar",
    }
)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_FORBIDDEN_CHUNKS: frozenset[bytes] = frozenset({b"tEXt", b"iTXt", b"zTXt", b"eXIf"})
UPSTREAM_TERMINAL_PREFIX = "terminal/"


def load_external_denylist(denylist_path: str | Path | None) -> list[tuple[str, re.Pattern[str]]]:
    """Load optional external denylist patterns from a file outside the repository.

    Format: one entry per line; blank lines and '#' comments are ignored.
    Lines starting with 're:' are compiled as case-insensitive regexes; all other
    lines are matched as case-insensitive literals.
    """
    if not denylist_path:
        return []
    p = Path(denylist_path)
    if not p.is_file():
        raise FileNotFoundError(f"Explicit external denylist file not found: {p}")
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for idx, raw in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("re:"):
            expr = line[3:].strip()
            if not expr:
                continue
            try:
                patterns.append((f"ext_denylist:{idx}", re.compile(expr, re.IGNORECASE)))
            except re.error as exc:
                raise ValueError(f"Invalid regex at external denylist line {idx}: {exc}") from exc
        else:
            patterns.append((f"ext_denylist:{idx}", re.compile(re.escape(line), re.IGNORECASE)))
    return patterns


def _all_patterns(extra_patterns: list[tuple[str, re.Pattern[str]]] | None = None) -> list[tuple[str, re.Pattern[str]]]:
    if not extra_patterns:
        return GENERIC_LEAK_PATTERNS
    return [*GENERIC_LEAK_PATTERNS, *extra_patterns]


def _is_agx_owned_or_scanned_path(rel: str) -> bool:
    if rel in SCAN_EXACT_FILES:
        return True
    if any(rel.startswith(prefix) for prefix in SCAN_PREFIXES):
        return True
    if "agx" in rel.lower():
        return True
    return False


def _load_modified_upstream_files(root: Path) -> frozenset[str]:
    found: set[str] = set()
    budget_p = root / "tools" / "agx" / "hook_budget_baseline.json"
    if budget_p.is_file():
        try:
            data = json.loads(budget_p.read_text(encoding="utf-8"))
            fb = data.get("file_budgets")
            if isinstance(fb, dict):
                found.update(str(k).replace("\\", "/") for k in fb.keys())
        except (OSError, json.JSONDecodeError):
            pass
    return frozenset(found)


def _is_unmodified_upstream_terminal_file(
    rel: str,
    root: Path | None = None,
    modified_upstream: frozenset[str] | None = None,
) -> bool:
    if not rel.startswith((UPSTREAM_TERMINAL_PREFIX, "tools/release_grid/")):
        return False
    low = rel.lower()
    if "/agx/" in low or "agx" in Path(rel).name.lower():
        return False
    mod_set = modified_upstream if modified_upstream is not None else (
        _load_modified_upstream_files(root) if root is not None else frozenset()
    )
    if rel.replace("\\", "/") in mod_set:
        return False
    return True


def _list_repo_files(root: Path, *, git_dir: Path | None = None) -> list[str]:
    if git_dir or (root / ".git").exists():
        git_cmd = ["git", "--git-dir", str(git_dir)] if git_dir else ["git", "-C", str(root)]
        r = subprocess.run(
            [*git_cmd, "ls-files"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if r.returncode == 0 and r.stdout.strip():
            return sorted(set(r.stdout.splitlines()))

    # Fallback for .git-less clean archives / synthetic test trees
    found: set[str] = set()
    for rel in SCAN_EXACT_FILES:
        if (root / rel).is_file():
            found.add(rel)
    for prefix in (*SCAN_PREFIXES, "docs/assets/"):
        base = root / prefix.rstrip("/")
        if base.is_dir():
            for p in base.rglob("*"):
                if p.is_file():
                    found.add(p.relative_to(root).as_posix())
    for p in root.rglob("*"):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            if "agx" in rel.lower():
                found.add(rel)
    return sorted(found)


def check_png_metadata(png_path: Path, rel: str) -> list[str]:
    """Inspect binary PNG chunk headers for metadata chunks (tEXt, iTXt, zTXt, eXIf)."""
    violations: list[str] = []
    try:
        data = png_path.read_bytes()
    except OSError as exc:
        return [f"PNG_READ_ERROR in {rel}: {exc}"]
    if not data.startswith(PNG_SIGNATURE):
        return [f"PNG_INVALID_SIGNATURE in {rel}"]
    off = len(PNG_SIGNATURE)
    if off == len(data):
        # Minimal header-only PNG fixture allowed in synthetic unit tests
        return []
    found_chunks: list[str] = []
    while off + 8 <= len(data):
        length = struct.unpack(">I", data[off : off + 4])[0]
        ctype = data[off + 4 : off + 8]
        next_off = off + 12 + length
        if next_off > len(data):
            violations.append(f"PNG_TRUNCATED_CHUNK in {rel}: offset={off} length={length}")
            break
        if ctype in PNG_FORBIDDEN_CHUNKS:
            found_chunks.append(ctype.decode("ascii", errors="replace"))
        off = next_off
        if ctype == b"IEND":
            break
    if found_chunks:
        violations.append(f"PNG_METADATA_CHUNK in {rel}: {','.join(sorted(set(found_chunks)))}")
    return violations


def check_repo_tree(
    root: Path,
    *,
    git_dir: Path | None = None,
    extra_patterns: list[tuple[str, re.Pattern[str]]] | None = None,
    include_upstream_terminal_host_patterns: bool = False,
) -> list[str]:
    violations: list[str] = []
    patterns = _all_patterns(extra_patterns)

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

    # 5. Sidecar docs/agx/ hub and preserved docs/assets/ PNGs
    if not (root / "docs" / "agx" / "README.md").is_file():
        violations.append("MISSING_AGX_DOCS_HUB: docs/agx/README.md is required")
    assets_dir = root / "docs" / "assets"
    pngs = sorted(assets_dir.glob("*.png")) if assets_dir.is_dir() else []
    if len(pngs) < 17:
        violations.append(f"SHOWCASE_ASSETS_MISSING: found {len(pngs)} PNGs in docs/assets/ (expected >= 17 preserved charts)")

    # 6. Scan tracked/AGX files, configs, recipes, scripts, tools, terminal, explorer, docs, results, and PNG metadata
    tracked_files = _list_repo_files(root, git_dir=git_dir)
    modified_upstream = _load_modified_upstream_files(root)
    for rel in tracked_files:
        p = root / rel
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix == ".png" and (rel.startswith(("docs/assets/", "docs/agx/", "docs/explorer/")) or "agx" in rel.lower()):
            violations.extend(check_png_metadata(p, rel))
            continue
        if rel in SELF_SKIP_FILES or suffix in BINARY_SUFFIXES:
            continue
        if not _is_agx_owned_or_scanned_path(rel):
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        exempt_upstream = (not include_upstream_terminal_host_patterns) and _is_unmodified_upstream_terminal_file(rel, root=root, modified_upstream=modified_upstream)
        is_agx_owned = (
            rel in ("README.md", "AGENTS.md", "CHANGELOG.md")
            or "/agx/" in f"/{rel}"
            or rel.startswith(("docs/agx/", "tools/agx/", "configs/", "recipes/"))
        )
        if rel == "README.md":
            prefix = "README_LEAK"
        elif rel == "AGENTS.md":
            prefix = "AGENTS_LEAK"
        elif rel == "CHANGELOG.md" or rel.startswith("docs/agx/"):
            prefix = "DOC_LEAK"
        else:
            prefix = "FILE_LEAK"
        for label, rx in patterns:
            if exempt_upstream and label in UPSTREAM_TEST_EXEMPT_LABELS:
                continue
            m = _search_pattern(label, rx, txt, allow_upstream_build_box=(not is_agx_owned))
            if m:
                shown = m.group(0) if not label.startswith("ext_denylist:") else "<redacted-external-match>"
                if prefix in ("README_LEAK", "AGENTS_LEAK"):
                    violations.append(f"{prefix}({label}): {shown}")
                else:
                    violations.append(f"{prefix}({label}) in {rel}: {shown}")

    # 7. Workflow inventory allowlist (blocks unreviewed upstream workflow auto-enable)
    manifest_p = root / "tools" / "agx" / "ci_mirror_manifest.json"
    wf_dir = root / ".github" / "workflows"
    wf_files = sorted(wf_dir.glob("*.y*ml")) if wf_dir.is_dir() else []
    if wf_files:
        if not manifest_p.is_file():
            violations.append(
                "MISSING_CI_MIRROR_MANIFEST: tools/agx/ci_mirror_manifest.json is required when .github/workflows/ exists"
            )
        else:
            try:
                manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                violations.append(f"INVALID_CI_MIRROR_MANIFEST: JSON parse error: {exc}")
            else:
                raw_known = manifest_data.get("known_workflows") if isinstance(manifest_data, dict) else None
                if not isinstance(raw_known, list) or not raw_known:
                    violations.append("INVALID_CI_MIRROR_MANIFEST: missing non-empty 'known_workflows' list")
                else:
                    known = {str(x) for x in raw_known if str(x).strip()}
                    for wf in wf_files:
                        if wf.name not in known:
                            violations.append(
                                f"UNAPPROVED_WORKFLOW_FILE: .github/workflows/{wf.name} not in ci_mirror_manifest.json"
                            )

    return violations


def check_branch_name(branch: str) -> list[str]:
    if not branch:
        return []
    if BANNED_BRANCH_RE.match(branch):
        return [f"BANNED_BRANCH: '{branch}' is an internal dev branch prefix (push to private remote instead)"]
    if not ALLOWED_PUBLIC_BRANCH_RE.match(branch):
        return [f"INVALID_PUBLIC_BRANCH: '{branch}' must be 'main' or '(feat|fix|perf|docs|chore|release)/<slug>'"]
    return []


def check_pr_title(
    title: str,
    *,
    extra_patterns: list[tuple[str, re.Pattern[str]]] | None = None,
) -> list[str]:
    if not title:
        return []
    if not ALLOWED_PR_PREFIX_RE.match(title):
        return [f"INVALID_PR_TITLE: '{title}' must start with [Engine], [GUI], [TUI], [Benchmark], [Docs], or [Other]"]
    for label, rx in _all_patterns(extra_patterns):
        if _search_pattern(label, rx, title):
            shown = title if not label.startswith("ext_denylist:") else "<redacted-external-match>"
            return [f"PR_TITLE_LEAK({label}): '{shown}'"]
    return []


def check_commit_messages(
    root: Path,
    base: str,
    head: str,
    *,
    git_dir: Path | None = None,
    extra_patterns: list[tuple[str, re.Pattern[str]]] | None = None,
    strict: bool = False,
) -> list[str]:
    if not head or _is_zero_sha(head):
        return ["GIT_LOG_FAILED: missing or zero HEAD SHA"] if strict else []
    git_cmd = ["git", "--git-dir", str(git_dir)] if git_dir else ["git", "-C", str(root)]
    if not base or _is_zero_sha(base):
        log_args = ["log", "-n", "50", "--format=%h %s", head]
    else:
        log_args = ["log", "--format=%h %s", f"{base}..{head}"]
    r = subprocess.run(
        [*git_cmd, *log_args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if r.returncode != 0:
        err = (r.stderr or r.stdout or "").strip().splitlines()
        detail = err[0][:120] if err else f"exit {r.returncode}"
        return [f"GIT_LOG_FAILED: unable to inspect commit messages ({detail})"]
    violations: list[str] = []
    patterns = _all_patterns(extra_patterns)
    for line in r.stdout.splitlines():
        for label, rx in patterns:
            if _search_pattern(label, rx, line):
                shown = line[:100] if not label.startswith("ext_denylist:") else f"{line[:10]} <redacted-external-match>"
                violations.append(f"COMMIT_MSG_LEAK({label}): {shown}")
                break
    return violations


def check_added_diff_leaks(
    root: Path,
    base: str,
    head: str,
    *,
    git_dir: Path | None = None,
    extra_patterns: list[tuple[str, re.Pattern[str]]] | None = None,
    max_violations: int = 200,
    strict: bool = False,
) -> list[str]:
    if not head or _is_zero_sha(head):
        return ["GIT_DIFF_FAILED: missing or zero HEAD SHA"] if strict else []
    git_cmd = ["git", "--git-dir", str(git_dir)] if git_dir else ["git", "-C", str(root)]
    diff_base = EMPTY_TREE_SHA if (not base or _is_zero_sha(base)) else base
    r = subprocess.run(
        [*git_cmd, "diff", "--unified=0", diff_base, head],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if r.returncode != 0:
        err = (r.stderr or r.stdout or "").strip().splitlines()
        detail = err[0][:120] if err else f"exit {r.returncode}"
        return [f"GIT_DIFF_FAILED: unable to diff {diff_base}..{head} ({detail})"]
    violations: list[str] = []
    seen_per_file_label: set[tuple[str, str]] = set()
    patterns = _all_patterns(extra_patterns)
    cur_file = "<unknown>"
    skip_file = False
    for raw in r.stdout.splitlines():
        if raw.startswith("+++ b/"):
            cur_file = raw[6:]
            skip_file = cur_file in SELF_SKIP_FILES or Path(cur_file).suffix.lower() in BINARY_SUFFIXES
        elif raw.startswith("+") and not raw.startswith("+++"):
            if skip_file:
                continue
            line = raw[1:]
            for label, rx in patterns:
                key = (cur_file, label)
                if key in seen_per_file_label:
                    continue
                m = _search_pattern(label, rx, line)
                if m:
                    seen_per_file_label.add(key)
                    shown = m.group(0) if not label.startswith("ext_denylist:") else "<redacted-external-match>"
                    violations.append(f"DIFF_LEAK({label}) in {cur_file}: {shown}")
                    if len(violations) >= max_violations:
                        return violations
            comment_txt = _extract_comment_text(cur_file, line)
            if comment_txt:
                for label, rx in DIFF_COMMENT_SLOP_PATTERNS:
                    key = (cur_file, label)
                    if key in seen_per_file_label:
                        continue
                    m = rx.search(comment_txt)
                    if m:
                        seen_per_file_label.add(key)
                        violations.append(f"DIFF_COMMENT_SLOP({label}) in {cur_file}: {m.group(0)}")
                        if len(violations) >= max_violations:
                            return violations
    return violations


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strata-AGX public boundary & portfolio hygiene gate.")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--git-dir", type=Path, default=None, help="Optional git-dir when --root is a .git-less clean archive.")
    ap.add_argument("--mode", choices=("ci", "push", "repo"), default="repo")
    ap.add_argument("--branch", default="")
    ap.add_argument("--pr-title", default="")
    ap.add_argument("--base", default="")
    ap.add_argument("--head", default="")
    ap.add_argument(
        "--denylist",
        default=os.environ.get("PRIVACY_DENYLIST_PATH", ""),
        help="Optional path to external private denylist file (defaults to PRIVACY_DENYLIST_PATH env var); fails closed if set and missing.",
    )
    ap.add_argument(
        "--skip-git-history",
        action="store_true",
        help="Skip commit/diff history scan inside a .git-less clean archive.",
    )
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args(argv)

    violations: list[str] = []
    extra_patterns: list[tuple[str, re.Pattern[str]]] = []
    if args.denylist:
        try:
            extra_patterns = load_external_denylist(args.denylist)
        except (FileNotFoundError, ValueError, OSError) as exc:
            violations.append(f"DENYLIST_ERROR: {exc}")

    violations.extend(
        check_repo_tree(
            args.root,
            git_dir=args.git_dir,
            extra_patterns=extra_patterns,
        )
    )
    violations.extend(check_branch_name(args.branch))
    violations.extend(check_pr_title(args.pr_title, extra_patterns=extra_patterns))
    if args.mode in ("push", "ci") and not args.skip_git_history:
        if args.base and args.head:
            violations.extend(
                check_commit_messages(
                    args.root,
                    args.base,
                    args.head,
                    git_dir=args.git_dir,
                    extra_patterns=extra_patterns,
                    strict=args.strict,
                )
            )
            violations.extend(
                check_added_diff_leaks(
                    args.root,
                    args.base,
                    args.head,
                    git_dir=args.git_dir,
                    extra_patterns=extra_patterns,
                    strict=args.strict,
                )
            )
        elif args.strict:
            violations.append(
                f"MISSING_DIFF_RANGE: --base and --head are required under --mode {args.mode} --strict"
            )

    if violations:
        for v in violations:
            print(f"FAIL: {v}", file=sys.stderr)
        print(f"PUBLIC_BOUNDARY_CHECK: FAIL ({len(violations)} violation(s))", file=sys.stderr)
        return 1
    print("PUBLIC_BOUNDARY_CHECK: PASS (0 violations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
