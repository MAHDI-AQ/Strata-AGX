"""Unit tests for tools/agx/check_public_boundary.py."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_public_boundary as cpb  # noqa: E402


def _make_png(chunks: list[tuple[bytes, bytes]]) -> bytes:
    buf = bytearray(b"\x89PNG\r\n\x1a\n")
    for ctype, data in chunks:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        buf.extend(struct.pack(">I", len(data)))
        buf.extend(ctype)
        buf.extend(data)
        buf.extend(struct.pack(">I", crc))
    return bytes(buf)


class TestCheckPublicBoundary(unittest.TestCase):
    def _make_clean_tree(self, root: Path) -> None:
        (root / "tools" / "agx").mkdir(parents=True)
        (root / "tools" / "agx" / "upstream_base.json").write_text(
            json.dumps({"upstream_version": "0.2.42", "upstream_base_sha": "abcdef1234", "agx_release": "v0.2.42-agx"}),
            encoding="utf-8",
        )
        (root / "README.md").write_text("# Strata-AGX\nClean public README with U+0020 and USB and U128.\n", encoding="utf-8")
        (root / "AGENTS.md").write_text("# Strata-AGX Contributor Guide\nClean self-contained guide.\n", encoding="utf-8")
        (root / "CHANGELOG.md").write_text("# Changelog\n## v0.2.42-agx\n", encoding="utf-8")
        (root / "docs" / "agx").mkdir(parents=True)
        (root / "docs" / "agx" / "README.md").write_text("# Strata-AGX Docs\n", encoding="utf-8")
        (root / "docs" / "assets").mkdir(parents=True)
        clean_png = _make_png([(b"IHDR", b"\x00" * 13), (b"IEND", b"")])
        for i in range(17):
            (root / "docs" / "assets" / f"fig{i}.png").write_bytes(clean_png)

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
            syn_home = "/" + "home" + "/alice/work"
            (root / "docs" / "agx" / "bad.md").write_text(
                f"See 192.168.0.99 and 10.0.0.1 and X-T999 and U144 and {syn_home}\n",
                encoding="utf-8",
            )
            (root / "clients").mkdir()
            (root / "clients" / "cfg.json").write_text('{"host": "172.16.0.4"}\n', encoding="utf-8")
            (root / "docs" / "assets" / "dirty.png").write_bytes(
                _make_png([(b"IHDR", b"\x00" * 13), (b"tEXt", b"Software\x00test"), (b"IEND", b"")])
            )
            v = cpb.check_repo_tree(root)
            self.assertTrue(any("FORBIDDEN_PATH" in x for x in v))
            self.assertTrue(any("rfc1918_ip" in x and "bad.md" in x for x in v))
            self.assertTrue(any("rfc1918_ip" in x and "clients/cfg.json" in x for x in v))
            self.assertTrue(any("os_home_path" in x for x in v))
            self.assertTrue(any("generic_ticket_id" in x for x in v))
            self.assertTrue(any("spec_id" in x for x in v))
            self.assertTrue(any("PNG_METADATA_CHUNK" in x and "tEXt" in x for x in v))

    def test_external_denylist_redacts_match_and_fails_closed_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_clean_tree(root)
            denylist = root / "external_deny.txt"
            denylist.write_text("# comment\nsuper-secret-token\nre:priv-[0-9]+\n", encoding="utf-8")
            (root / "docs" / "agx" / "ext.md").write_text("Contains super-secret-token and priv-42.\n", encoding="utf-8")
            extra = cpb.load_external_denylist(denylist)
            v = cpb.check_repo_tree(root, extra_patterns=extra)
            self.assertTrue(any("ext_denylist:" in x and "<redacted-external-match>" in x for x in v))
            self.assertFalse(any("super-secret-token" in x or "priv-42" in x for x in v))

            # Explicit missing denylist MUST fail closed
            missing = root / "does_not_exist.txt"
            with self.assertRaises(FileNotFoundError):
                cpb.load_external_denylist(missing)
            rc = cpb.main(["--root", str(root), "--denylist", str(missing)])
            self.assertEqual(rc, 1)

            # Invalid regex in external denylist MUST fail closed
            bad_rx = root / "bad_regex_deny.txt"
            bad_rx.write_text("re:[unclosed\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                cpb.load_external_denylist(bad_rx)
            rc_bad = cpb.main(["--root", str(root), "--denylist", str(bad_rx)])
            self.assertEqual(rc_bad, 1)

    def test_corrupt_or_missing_ci_mirror_manifest_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_clean_tree(root)
            (root / ".github" / "workflows").mkdir(parents=True)
            (root / ".github" / "workflows" / "extra.yml").write_text("name: Extra\n", encoding="utf-8")
            v_missing = cpb.check_repo_tree(root)
            self.assertTrue(any("MISSING_CI_MIRROR_MANIFEST" in x for x in v_missing), v_missing)
            (root / "tools" / "agx" / "ci_mirror_manifest.json").write_text("{corrupt", encoding="utf-8")
            v = cpb.check_repo_tree(root)
            self.assertTrue(any("INVALID_CI_MIRROR_MANIFEST" in x for x in v), v)

    def test_no_false_positive_on_benign_numbered_doc_names(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_clean_tree(root)
            (root / "docs" / "agx" / "02-SIZES-AND-TARGETS.md").write_text(
                "# Sizes and Targets\nSee 02-SIZES-AND-TARGETS.md for model sizing.\n",
                encoding="utf-8",
            )
            self.assertEqual(cpb.check_repo_tree(root), [])

    def test_strict_push_and_ci_require_base_and_head(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_clean_tree(root)
            rc_push = cpb.main(["--root", str(root), "--mode", "push", "--strict"])
            rc_ci = cpb.main(["--root", str(root), "--mode", "ci", "--strict"])
            self.assertEqual(rc_push, 1)
            self.assertEqual(rc_ci, 1)
            # Clean archive opt-out (--skip-git-history) succeeds when tree is clean
            rc_arch = cpb.main(["--root", str(root), "--mode", "push", "--strict", "--skip-git-history"])
            self.assertEqual(rc_arch, 0)

    def test_no_false_positive_on_ks1_const_or_upstream_test_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_clean_tree(root)
            (root / "terminal" / "tests" / "terminal").mkdir(parents=True)
            synthetic_ip = ".".join(["192", "168", "1", "5"])
            synthetic_home = "/" + "home" + "/user/"
            (root / "terminal" / "tests" / "terminal" / "test_upstream_net.py").write_text(
                f'IP = "{synthetic_ip}"\nHOME = "{synthetic_home}"\nK_S1 = 8\n',
                encoding="utf-8",
            )
            self.assertEqual(cpb.check_repo_tree(root), [])

    def test_branch_and_pr_title_checks(self) -> None:
        self.assertEqual(cpb.check_branch_name("main"), [])
        self.assertEqual(cpb.check_branch_name("release/v0.2.42-agx"), [])
        self.assertTrue(cpb.check_branch_name("w51/internal-wave"))
        self.assertTrue(cpb.check_branch_name("train/w29-stack"))
        self.assertTrue(cpb.check_branch_name("green"))
        self.assertEqual(cpb.check_pr_title("[Engine] Release v0.2.42-agx dual-rig CUDA updates"), [])
        self.assertTrue(cpb.check_pr_title("random title"))
        self.assertTrue(cpb.check_pr_title("[Engine] Fix X-T132 bug"))

    def test_zero_sha_and_invalid_base_never_silently_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test User"], cwd=root, check=True, capture_output=True)
            (root / "notes.md").write_text("Leaked host 192.168.1.55 and U144\n", encoding="utf-8")
            subprocess.run(["git", "add", "notes.md"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "Add X-T999 notes"], cwd=root, check=True, capture_output=True)

            zero_sha = "0" * 40
            msg_v = cpb.check_commit_messages(root, zero_sha, "HEAD", strict=True)
            diff_v = cpb.check_added_diff_leaks(root, zero_sha, "HEAD", strict=True)
            self.assertTrue(any("COMMIT_MSG_LEAK(generic_ticket_id)" in x for x in msg_v), msg_v)
            self.assertTrue(any("DIFF_LEAK(rfc1918_ip)" in x for x in diff_v), diff_v)
            self.assertTrue(any("DIFF_LEAK(spec_id)" in x for x in diff_v), diff_v)

            bad_sha = "deadbeef" * 5
            bad_msg_v = cpb.check_commit_messages(root, bad_sha, "HEAD", strict=True)
            bad_diff_v = cpb.check_added_diff_leaks(root, bad_sha, "HEAD", strict=True)
            self.assertTrue(any("GIT_LOG_FAILED" in x for x in bad_msg_v), bad_msg_v)
            self.assertTrue(any("GIT_DIFF_FAILED" in x for x in bad_diff_v), bad_diff_v)

    def test_lesson_id_and_dossier_trap_detection_without_false_positives(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_clean_tree(root)
            # Benign tokens that must NOT trigger lesson_id or dossier_trap:
            (root / "docs" / "agx" / "clean_tech.md").write_text(
                "Cache tiers L1, L2, L3, L4 and tile size L256 / L128 / L512x512.\n"
                "Ref link: https://example.com/repo/blob/main/file.py#L286-L300\n"
                "Relative anchor: [file.py](file.py#L286-L300) and bare #L286-L300\n",
                encoding="utf-8",
            )
            # Unmodified upstream terminal file with GPU codename L620 must stay exempt:
            (root / "terminal" / "tests" / "terminal").mkdir(parents=True)
            (root / "terminal" / "tests" / "terminal" / "test_upstream_sku.py").write_text(
                'L620 = ("cuda", ["sm_120"], 73728)\n',
                encoding="utf-8",
            )
            self.assertEqual(cpb.check_repo_tree(root), [])

            # Real leaks in AGX-owned code/docs MUST be caught:
            (root / "engine" / "src" / "agx").mkdir(parents=True)
            (root / "engine" / "src" / "agx" / "kernel.cu").write_text(
                "// L431-safe contraction honoring Dossier Trap #3 and P0 Trap #14\n",
                encoding="utf-8",
            )
            (root / "docs" / "agx" / "leaked_lesson.md").write_text(
                "Follow L464 before deployment.\n",
                encoding="utf-8",
            )
            (root / "tools" / "agx" / "leaked_lower.py").write_text(
                'GATE = "cold_drop_determinism_l328"\nKEY = "l407_pass"\n',
                encoding="utf-8",
            )
            (root / "tools" / "agx" / "hook_budget_baseline.json").write_text(
                json.dumps({"file_budgets": {"terminal/serve/mod_upstream.py": {"max_hunks": 1}}}),
                encoding="utf-8",
            )
            (root / "terminal" / "serve").mkdir(parents=True)
            (root / "terminal" / "serve" / "mod_upstream.py").write_text(
                "# internal ref l407\n",
                encoding="utf-8",
            )
            v = cpb.check_repo_tree(root)
            self.assertTrue(any("FILE_LEAK(lesson_id)" in x and "kernel.cu" in x and "L431" in x for x in v), v)
            self.assertTrue(any("FILE_LEAK(dossier_trap)" in x and "kernel.cu" in x for x in v), v)
            self.assertTrue(any("DOC_LEAK(lesson_id)" in x and "leaked_lesson.md" in x and "L464" in x for x in v), v)
            self.assertTrue(any("FILE_LEAK(lesson_id)" in x and "leaked_lower.py" in x and "l328" in x for x in v), v)
            self.assertTrue(any("FILE_LEAK(lesson_id)" in x and "mod_upstream.py" in x and "l407" in x for x in v), v)

    def test_diff_comment_slop_caught_only_in_code_comments(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test User"], cwd=root, check=True, capture_output=True)
            (root / "clean.cpp").write_text("int f(int x) { return !!x; }\n", encoding="utf-8")
            (root / "doc.md").write_text("# Clean Heading\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "initial"], cwd=root, check=True, capture_output=True)
            base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()

            # Clean non-comment code (C++ `!!flag`, preprocessor `#if`, `#` in C++ string, normal comments, L256) must pass:
            (root / "clean.cpp").write_text(
                "#include <cstdint>\n"
                "// Tile L256 cache L3/L4 helper\n"
                'const char* tag = "Item #1: ok!!";\n'
                "int f(int x) { return !!x; }\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "clean.cpp"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "clean update"], cwd=root, check=True, capture_output=True)
            self.assertEqual(cpb.check_added_diff_leaks(root, base, "HEAD", strict=True), [])

            base2 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
            (root / "slop.py").write_text(
                "a = 1 # Rule 25\n"
                "b = 2 # enforce Ruling 4 and yapping gate for K-SLOP-02 FAST!!\n"
                "# See L431 and Dossier Trap #3\n"
                "x = 1\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "slop.py"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "add slop"], cwd=root, check=True, capture_output=True)
            v = cpb.check_added_diff_leaks(root, base2, "HEAD", strict=True)
            for expected in (
                "DIFF_LEAK(generic_ticket_id)",
                "DIFF_LEAK(lesson_id)",
                "DIFF_LEAK(dossier_trap)",
                "DIFF_COMMENT_SLOP(comment_internal_ruling)",
                "DIFF_COMMENT_SLOP(comment_internal_rule_num)",
                "DIFF_COMMENT_SLOP(comment_internal_slang)",
                "DIFF_COMMENT_SLOP(comment_internal_ticket)",
                "DIFF_COMMENT_SLOP(comment_hype_cheerleading)",
            ):
                self.assertTrue(any(expected in x for x in v), f"Missing {expected} in {v}")
            # PR title catches K-SLOP-02 and real lesson IDs, but spares GPG-PUB-KEY-... and #L286-L300 anchors
            self.assertTrue(any("PR_TITLE_LEAK(generic_ticket_id)" in x for x in cpb.check_pr_title("[Engine] Fix K-SLOP-02")))
            self.assertTrue(any("PR_TITLE_LEAK(lesson_id)" in x for x in cpb.check_pr_title("[Engine] Fix L431 regression")))
            self.assertEqual(cpb.check_pr_title("[Engine] Refresh GPG-PUB-KEY-INTEL mirror"), [])
            self.assertEqual(cpb.check_pr_title("[Docs] Clarify anchor #L286-L300 in guide"), [])

    def test_hash_only_languages_ignore_floor_division_and_catch_case_insensitive_slop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test User"], cwd=root, check=True, capture_output=True)
            (root / "math_ops.py").write_text("x = 1\n", encoding="utf-8")
            (root / "cfg.yml").write_text("name: base\n", encoding="utf-8")
            (root / "run.sh").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "initial"], cwd=root, check=True, capture_output=True)
            base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()

            # Python floor-division `//` and shell/yaml `//` without `#` must NOT be treated as comments:
            (root / "math_ops.py").write_text(
                "ruling4_violations = 0\n"
                "ratio = total // max(1, ruling4_violations)\n"
                "msg = 'ok!!' if (a // b) else 'no'\n",
                encoding="utf-8",
            )
            (root / "cfg.yml").write_text("expr: a // ruling4_violations\n", encoding="utf-8")
            (root / "run.sh").write_text("#!/bin/sh\necho 'a // ruling4_violations'\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "clean floor div"], cwd=root, check=True, capture_output=True)
            self.assertEqual(cpb.check_added_diff_leaks(root, base, "HEAD", strict=True), [])

            # Case-insensitive ruling / rule_num inside real hash comments MUST still be caught:
            base2 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
            (root / "math_ops.py").write_text(
                "x = a // b  # lowercase ruling 4 check\n"
                "y = a // b  # RULE 25 enforcement\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "math_ops.py"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "case insensitive comment slop"], cwd=root, check=True, capture_output=True)
            v = cpb.check_added_diff_leaks(root, base2, "HEAD", strict=True)
            self.assertTrue(any("DIFF_COMMENT_SLOP(comment_internal_ruling)" in x for x in v), v)
            self.assertTrue(any("DIFF_COMMENT_SLOP(comment_internal_rule_num)" in x for x in v), v)


if __name__ == "__main__":
    unittest.main()
