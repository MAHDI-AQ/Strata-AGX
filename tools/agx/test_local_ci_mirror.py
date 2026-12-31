"""Unit & adversarial negative-control tests for tools/agx/local_ci_mirror.py and boundary gates."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_public_boundary as cpb  # noqa: E402
import local_ci_mirror as lcm  # noqa: E402


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.setdefault("GIT_AUTHOR_NAME", "CI Test")
    env.setdefault("GIT_AUTHOR_EMAIL", "ci-test@example.com")
    env.setdefault("GIT_COMMITTER_NAME", "CI Test")
    env.setdefault("GIT_COMMITTER_EMAIL", "ci-test@example.com")
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def _init_mini_repo(root: Path) -> None:
    _git(root, "init", "-b", "main")
    _git(root, "config", "core.autocrlf", "false")
    (root / ".github" / "workflows").mkdir(parents=True)
    (root / "tools" / "agx").mkdir(parents=True)
    (root / "docs" / "agx").mkdir(parents=True)
    (root / "docs" / "assets").mkdir(parents=True)

    (root / "tools" / "agx" / "upstream_base.json").write_text(
        json.dumps({"upstream_version": "0.2.42", "upstream_base_sha": "abcdef1234", "agx_release": "v0.2.42-agx"}),
        encoding="utf-8",
    )
    (root / "tools" / "agx" / "ci_mirror_manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "known_workflows": ["agx-ci.yml", "docs.yml", "title-area.yml", "scripts-test.yml"],
                "active_workflows": {
                    "agx-ci.yml": {"name": "AGX Sidecar Gates"},
                    "docs.yml": {"name": "Docs"},
                    "title-area.yml": {"name": "Title area"},
                    "scripts-test.yml": {"name": "Scripts test"},
                },
            }
        ),
        encoding="utf-8",
    )
    (root / ".github" / "workflows" / "agx-ci.yml").write_text("run: python tools/agx/local_ci_mirror.py --live --profile ci\n", encoding="utf-8")
    (root / ".github" / "workflows" / "docs.yml").write_text("run: python tools/check --only docs\n", encoding="utf-8")
    (root / ".github" / "workflows" / "scripts-test.yml").write_text("run: node --test .github/scripts/item-check.test.js\n", encoding="utf-8")
    (root / ".github" / "workflows" / "title-area.yml").write_text(
        '"[Engine] "?*|"[GUI] "?*|"[TUI] "?*|"[Benchmark] "?*|"[Docs] "?*|"[Other] "?*\n',
        encoding="utf-8",
    )
    (root / "README.md").write_text("# Strata-AGX\nClean README.\n", encoding="utf-8")
    (root / "AGENTS.md").write_text("# Strata-AGX\nVersion 0.2.42, engine 0.1.94.\n", encoding="utf-8")
    (root / "CHANGELOG.md").write_text("# Changelog\n", encoding="utf-8")
    (root / "docs" / "agx" / "README.md").write_text("# Docs Hub\n", encoding="utf-8")
    for i in range(19):
        (root / "docs" / "assets" / f"fig{i}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "tools" / "agx" / "local_ci_mirror.py").write_text("# mirror stub\n", encoding="utf-8")
    (root / "tools" / "check").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "update-index", "--chmod=+x", "tools/check")
    _git(root, "commit", "-m", "[Docs] initial clean baseline")


class TestLocalCiMirror(unittest.TestCase):
    def test_live_repo_manifest_and_workflow_parity(self) -> None:
        manifest = lcm.load_manifest(REPO_ROOT)
        ok, msg = lcm.check_workflow_parity(REPO_ROOT, manifest)
        self.assertTrue(ok, msg)
        ok_syn, msg_syn = lcm.check_py312_syntax(REPO_ROOT)
        self.assertTrue(ok_syn, msg_syn)

    def test_nc07_pr_title_strict_ascii_space_and_quotes(self) -> None:
        # Reject missing prefix and NBSP (\u00a0) that would fail title-area.yml
        self.assertFalse(lcm.check_title_area("feat(agx): missing prefix")[0])
        self.assertFalse(lcm.check_title_area("[Engine]\u00a0non-breaking-space")[0])
        self.assertTrue(cpb.check_pr_title("[Engine]\u00a0non-breaking-space"))
        # Accept valid title containing backticks & quotes (safe under env: binding)
        title_quotes = '[Engine] Fix `STRATA_Q4_OPT` & "ram" mode'
        self.assertTrue(lcm.check_title_area(title_quotes)[0])
        self.assertEqual(cpb.check_pr_title(title_quotes), [])

    def test_nc05_py314_only_syntax_rejected_under_py312_ast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tools" / "agx").mkdir(parents=True)
            # PEP 758 bracketless multiple-except (valid in Python 3.14, SyntaxError in Python 3.12!)
            (root / "tools" / "agx" / "bad_py314.py").write_text(
                "def f():\n    try:\n        return 1\n    except ValueError, KeyError:\n        return 0\n",
                encoding="utf-8",
            )
            ok, msg = lcm.check_py312_syntax(root)
            self.assertFalse(ok)
            self.assertIn("PY312_SYNTAX_ERROR", msg)

    def test_nc08_recursive_docs_and_diff_leaks_and_nc10_unapproved_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_mini_repo(root)
            self.assertEqual(cpb.check_repo_tree(root), [])

            # NC-08: nested docs/agx/sub/deep.md leak + code added-diff leak
            (root / "docs" / "agx" / "sub").mkdir(parents=True)
            (root / "docs" / "agx" / "sub" / "deep.md").write_text("Host 192.168.0.50\n", encoding="utf-8")
            (root / "tools" / "agx" / "leak.py").write_text("PATH = '/srv/lab/secret'\n", encoding="utf-8")
            # NC-10: unapproved new workflow file
            (root / ".github" / "workflows" / "unapproved-upstream.yml").write_text("name: Bad\n", encoding="utf-8")

            base = _git(root, "rev-parse", "HEAD").stdout.strip()
            _git(root, "add", "-A")
            _git(root, "commit", "-m", "[Engine] add bad artifacts")
            head = _git(root, "rev-parse", "HEAD").stdout.strip()

            tree_v = cpb.check_repo_tree(root)
            self.assertTrue(any("DOC_LEAK(rfc1918_ip)" in v and "sub/deep.md" in v for v in tree_v), tree_v)
            self.assertTrue(any("UNAPPROVED_WORKFLOW_FILE" in v for v in tree_v), tree_v)

            diff_v = cpb.check_added_diff_leaks(root, base, head)
            self.assertTrue(any("DIFF_LEAK(os_home_path)" in v and "tools/agx/leak.py" in v for v in diff_v), diff_v)

    def test_nc04_crlf_blob_and_missing_exec_bit_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_mini_repo(root)
            base = _git(root, "rev-parse", "HEAD").stdout.strip()

            # Inject raw CRLF into a tracked markdown file & add non-executable .sh under tools/agx/
            (root / "docs" / "agx" / "crlf.md").write_bytes(b"# Bad CRLF\r\nline2\r\n")
            (root / "tools" / "agx" / "helper.sh").write_bytes(b"#!/bin/sh\necho ok\n")
            _git(root, "add", "-A")
            _git(root, "update-index", "--chmod=-x", "tools/agx/helper.sh")
            _git(root, "commit", "-m", "[Docs] inject crlf and non-exec sh")
            head = _git(root, "rev-parse", "HEAD").stdout.strip()

            ok, msg = lcm.check_blob_hygiene(root, head, base=base)
            self.assertFalse(ok)
            self.assertIn("CRLF_IN_GIT_BLOB", msg)
            self.assertIn("MISSING_EXECUTABLE_MODE_100755", msg)

    def test_receipt_invalidation_on_commit_change(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_mini_repo(root)
            c1, t1 = lcm.resolve_commit_and_tree(root, "HEAD")
            all_push_results = [{"step": s, "ok": True} for s in lcm.steps_for_profile("push")]
            lcm.write_receipt(
                root,
                commit_sha=c1,
                tree_sha=t1,
                backend="wsl",
                profile="push",
                payload={"os_platform": "linux", "python_version": "3.12.13", "node_version": 22, "results": all_push_results},
            )
            ok1, msg1 = lcm.verify_receipt(root, c1, require_linux=True)
            self.assertTrue(ok1, msg1)

            # Partial steps_passed receipt MUST be rejected!
            lcm.write_receipt(
                root,
                commit_sha=c1,
                tree_sha=t1,
                backend="wsl",
                profile="push",
                payload={"os_platform": "linux", "python_version": "3.12.13", "node_version": 22, "results": [{"step": "docs", "ok": True}]},
            )
            ok_partial, msg_partial = lcm.verify_receipt(root, c1, require_linux=True)
            self.assertFalse(ok_partial)
            self.assertIn("missing required push steps", msg_partial)

            # Restore full receipt then verify new commit invalidates it!
            lcm.write_receipt(
                root,
                commit_sha=c1,
                tree_sha=t1,
                backend="wsl",
                profile="push",
                payload={"os_platform": "linux", "python_version": "3.12.13", "node_version": 22, "results": all_push_results},
            )
            (root / "README.md").write_text("# Strata-AGX\nUpdated.\n", encoding="utf-8")
            _git(root, "add", "README.md")
            _git(root, "commit", "-m", "[Docs] update readme")
            c2, _ = lcm.resolve_commit_and_tree(root, "HEAD")
            ok2, _ = lcm.verify_receipt(root, c2, require_linux=True)
            self.assertFalse(ok2)

    def test_sync_settings_register_check_fails_on_drift(self) -> None:
        import sync_settings_register as ssr

        with tempfile.TemporaryDirectory() as td:
            bad_reg = Path(td) / "settings-register.json"
            bad_reg.write_text(json.dumps({"version": 1, "settings": []}), encoding="utf-8")
            errs = ssr.validate_on_disk_register(bad_reg)
            self.assertTrue(any("MISSING_SETTINGS" in e for e in errs), errs)

    def test_fast_live_profile_defaults_boundary_to_repo_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_mini_repo(root)
            # Copy real check_public_boundary.py so --live --profile fast --only boundary executes it end-to-end
            src_cpb = (REPO_ROOT / "tools" / "agx" / "check_public_boundary.py").read_text(encoding="utf-8")
            (root / "tools" / "agx" / "check_public_boundary.py").write_text(src_cpb, encoding="utf-8")
            rc = lcm.main(["--repo", str(root), "--live", "--profile", "fast", "--only", "boundary", "--json"])
            self.assertEqual(rc, 0)

    def test_only_list_gates_boundary_history_in_linux_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_mini_repo(root)
            calls: list[str] = []

            def _fake_step(name, *args, **kwargs):
                calls.append(name)
                return {"step": name, "ok": True, "rc": 0, "seconds": 0.0, "output": "ok"}

            with (
                mock.patch.object(lcm, "detect_backend", return_value=("docker", "docker")),
                mock.patch.object(lcm, "_run_clean_snapshot_linux", return_value=(True, {"ok": True, "results": []})),
                mock.patch.object(lcm, "check_blob_hygiene", return_value=(True, "ok")),
                mock.patch.object(lcm, "_run_step", side_effect=_fake_step),
            ):
                rc1 = lcm.main([
                    "--repo", str(root), "--profile", "fast", "--only", "docs",
                    "--base", "HEAD", "--head", "HEAD", "--json",
                ])
                self.assertEqual(rc1, 0)
                self.assertNotIn("boundary-history", calls)
                rc2 = lcm.main([
                    "--repo", str(root), "--profile", "fast", "--only", "boundary-history",
                    "--base", "HEAD", "--head", "HEAD", "--json",
                ])
                self.assertEqual(rc2, 0)
                self.assertIn("boundary-history", calls)


if __name__ == "__main__":
    unittest.main()
