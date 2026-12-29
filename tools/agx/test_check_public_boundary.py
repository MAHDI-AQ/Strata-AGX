"""Unit tests for tools/agx/check_public_boundary.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_public_boundary as cpb  # noqa: E402


class TestCheckPublicBoundary(unittest.TestCase):
    def _make_clean_tree(self, root: Path) -> None:
        (root / "tools" / "agx").mkdir(parents=True)
        (root / "tools" / "agx" / "upstream_base.json").write_text(
            json.dumps({"upstream_version": "0.2.42", "upstream_base_sha": "abcdef1234", "agx_release": "v0.2.42-agx"}),
            encoding="utf-8",
        )
        (root / "README.md").write_text("# Strata-AGX\nClean public README.\n", encoding="utf-8")
        (root / "AGENTS.md").write_text("# Strata-AGX Contributor Guide\nClean self-contained guide.\n", encoding="utf-8")
        (root / "CHANGELOG.md").write_text("# Changelog\n## v0.2.42-agx\n", encoding="utf-8")
        (root / "docs" / "agx").mkdir(parents=True)
        (root / "docs" / "agx" / "README.md").write_text("# Strata-AGX Docs\n", encoding="utf-8")
        (root / "docs" / "assets").mkdir(parents=True)
        for i in range(19):
            (root / "docs" / "assets" / f"fig{i}.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    def test_clean_tree_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_clean_tree(root)
            self.assertEqual(cpb.check_repo_tree(root), [])

    def test_blocks_forbidden_paths_and_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_clean_tree(root)
            (root / ".github").mkdir()
            (root / ".github" / "FUNDING.yml").write_text("github: someone\n", encoding="utf-8")
            (root / "docs" / "agx" / "bad.md").write_text("See 192.168.0.99 and K-S999\n", encoding="utf-8")
            v = cpb.check_repo_tree(root)
            self.assertTrue(any("FORBIDDEN_PATH" in x for x in v))
            self.assertTrue(any("rfc1918_ip" in x for x in v))
            self.assertTrue(any("internal_card_id" in x for x in v))

    def test_branch_and_pr_title_checks(self) -> None:
        self.assertEqual(cpb.check_branch_name("main"), [])
        self.assertEqual(cpb.check_branch_name("release/v0.2.42-agx"), [])
        self.assertTrue(cpb.check_branch_name("w51/internal-wave"))
        self.assertTrue(cpb.check_branch_name("train/w29-stack"))
        self.assertTrue(cpb.check_branch_name("green"))
        self.assertEqual(cpb.check_pr_title("[Engine] Release v0.2.42-agx dual-rig CUDA updates"), [])
        self.assertTrue(cpb.check_pr_title("random title"))
        self.assertTrue(cpb.check_pr_title("[Engine] Fix K-S132 bug"))


if __name__ == "__main__":
    unittest.main()
