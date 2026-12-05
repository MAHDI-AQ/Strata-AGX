"""Offline unit tests for AbanteAI/LoCoDiff-bench cache hydration."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

TERMINAL_ROOT = Path(__file__).resolve().parents[2]
if str(TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(TERMINAL_ROOT))

from benchmarks.eval_harness.dataset_loader import (  # noqa: E402
    hydrate_locodiff_cache,
    load_pinned_task_rows,
)


def _add_tar_text(tf: tarfile.TarFile, arcname: str, text: str) -> None:
    raw = text.encode("utf-8")
    info = tarfile.TarInfo(name=arcname)
    info.size = len(raw)
    tf.addfile(info, io.BytesIO(raw))


class TestLoCoDiffHydration(unittest.TestCase):
    def test_hydrate_locodiff_cache_from_tarball_roundtrip(self):
        with tempfile.TemporaryDirectory(prefix="locodiff_test_") as tmp:
            root = Path(tmp)
            tar_path = root / "locodiff.tar.gz"
            cache_dir = root / "cache"

            expected_a = "def hello():\r\n    return 'world'\r\n"
            prompt_a = "# Instructions\nReconstruct file A\ndiff --git a/a.py b/a.py\n+def hello():\n"
            expected_b = "const x = 42;\n"
            prompt_b = "# Instructions\nReconstruct file B\ndiff --git a/b.js b/b.js\n+const x = 42;\n"

            meta = [
                {
                    "run_timestamp_utc": "2025-04-25T21:25:51Z",
                    "benchmark_cases_added": [
                        {
                            "benchmark_case_prefix": "repo_a_py",
                            "original_filename": "a.py",
                            "repo_name": "org/repo",
                            "repo_commit_hash": "1" * 40,
                            "prompt_tokens": 24500,
                            "expected_tokens": 120,
                            "num_commits": 14,
                        }
                    ],
                }
            ]
            with tarfile.open(tar_path, mode="w:gz") as tf:
                prefix = "LoCoDiff-bench-f6fb4be4db4298616c4a20ec8bcc396b010b0d6d/locodiff-250425/prompts"
                _add_tar_text(tf, f"{prefix}/metadata.json", json.dumps(meta))
                _add_tar_text(tf, f"{prefix}/repo_a_py_prompt.txt", prompt_a)
                _add_tar_text(tf, f"{prefix}/repo_a_py_expectedoutput.txt", expected_a)
                _add_tar_text(tf, f"{prefix}/repo_b_js_prompt.txt", prompt_b)
                _add_tar_text(tf, f"{prefix}/repo_b_js_expectedoutput.txt", expected_b)
                # Traversal / unrelated entries must be ignored cleanly.
                _add_tar_text(tf, "../escape_prompt.txt", "bad")
                _add_tar_text(tf, "LoCoDiff-bench-x/README.md", "readme")

            ds_dir = hydrate_locodiff_cache(cache_dir, tarball_path=tar_path)
            self.assertTrue((ds_dir / "data.jsonl").is_file())
            self.assertTrue((ds_dir / "manifest_pin.json").is_file())

            rows = load_pinned_task_rows("abanteai/locodiff-bench", cache_root=cache_dir)
            self.assertEqual(len(rows), 2)
            by_id = {r["task_id"]: r for r in rows}
            self.assertEqual(by_id["repo_a_py"]["context_tokens_rung"], 24500)
            self.assertEqual(by_id["repo_a_py"]["repo_name"], "org/repo")
            self.assertEqual(by_id["repo_a_py"]["num_commits"], 14)
            want_sha_a = hashlib.sha256(expected_a.replace("\r\n", "\n").strip().encode("utf-8")).hexdigest()
            self.assertEqual(by_id["repo_a_py"]["expected_patch_sha256"], want_sha_a)
            # Case absent from metadata falls back cleanly to len(prompt)//4.
            self.assertEqual(by_id["repo_b_js"]["context_tokens_rung"], len(prompt_b) // 4)

    def test_hydrate_locodiff_fails_closed_on_missing_expected(self):
        with tempfile.TemporaryDirectory(prefix="locodiff_bad_") as tmp:
            root = Path(tmp)
            tar_path = root / "bad.tar.gz"
            with tarfile.open(tar_path, mode="w:gz") as tf:
                _add_tar_text(tf, "top/locodiff-250425/prompts/only_prompt_prompt.txt", "git log ...")
            with self.assertRaises(ValueError):
                hydrate_locodiff_cache(root / "cache", tarball_path=tar_path)


if __name__ == "__main__":
    unittest.main()
