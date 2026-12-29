"""Unit tests for `tools/agx/check_agx_hooks.py`."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools" / "agx") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "agx"))

import check_agx_hooks as cah  # noqa: E402


class TestCheckAgxHooks(unittest.TestCase):
    def test_upstream_hook_within_budget_passes(self):
        diff = "\n".join(
            [
                "diff --git a/terminal/serve/server.py b/terminal/serve/server.py",
                "index 111..222 100644",
                "--- a/terminal/serve/server.py",
                "+++ b/terminal/serve/server.py",
                "@@ -100 +100,2 @@",
                "-    old()",
                "+    # AGX-HOOK:x",
                "+    new()",
            ]
        )
        fds = cah.parse_unified_diff(diff)
        self.assertEqual(cah.audit_changes(fds, max_hunk_lines=5, max_server_hunks=4), [])

    def test_oversized_hunk_fails(self):
        diff = "\n".join(
            [
                "diff --git a/engine/src/core/foo.cpp b/engine/src/core/foo.cpp",
                "--- a/engine/src/core/foo.cpp",
                "+++ b/engine/src/core/foo.cpp",
                "@@ -10,0 +11,6 @@",
                "+line1",
                "+line2",
                "+line3",
                "+line4",
                "+line5",
                "+line6",
            ]
        )
        fds = cah.parse_unified_diff(diff)
        errs = cah.audit_changes(fds, max_hunk_lines=5, max_server_hunks=4)
        self.assertTrue(any("exceeds" in e or "> limit 5" in e for e in errs))

    def test_too_many_server_hunks_fails(self):
        diff = "\n".join(
            [
                "diff --git a/terminal/serve/server.py b/terminal/serve/server.py",
                "--- a/terminal/serve/server.py",
                "+++ b/terminal/serve/server.py",
                "@@ -10 +10 @@",
                "+a",
                "@@ -20 +21 @@",
                "+b",
                "@@ -30 +32 @@",
                "+c",
                "@@ -40 +43 @@",
                "+d",
                "@@ -50 +54 @@",
                "+e",
            ]
        )
        fds = cah.parse_unified_diff(diff)
        errs = cah.audit_changes(fds, max_hunk_lines=5, max_server_hunks=4)
        self.assertTrue(any("5 hunks exceeds limit <= 4" in e for e in errs))

    def test_global_kernel_outside_agx_fails_but_inside_agx_passes(self):
        bad_diff = "\n".join(
            [
                "diff --git a/engine/src/kernels/cuda/foo.cu b/engine/src/kernels/cuda/foo.cu",
                "--- a/engine/src/kernels/cuda/foo.cu",
                "+++ b/engine/src/kernels/cuda/foo.cu",
                "@@ -1,0 +2 @@",
                "+__global__ void illegal_kernel() {}",
            ]
        )
        errs = cah.audit_changes(cah.parse_unified_diff(bad_diff))
        self.assertTrue(any("__global__" in e for e in errs))

        good_diff = "\n".join(
            [
                "diff --git a/engine/src/agx/cuda/good_agx.cu b/engine/src/agx/cuda/good_agx.cu",
                "--- a/engine/src/agx/cuda/good_agx.cu",
                "+++ b/engine/src/agx/cuda/good_agx.cu",
                "@@ -1,0 +2 @@",
                "+__global__ void legal_agx_kernel() {}",
            ]
        )
        self.assertEqual(cah.audit_changes(cah.parse_unified_diff(good_diff)), [])

    def test_repo_live_hook_budget(self):
        ok, _, errs, _ = cah.run_check(ROOT)
        self.assertTrue(ok, f"Unexpected hook budget violations: {errs}")


if __name__ == "__main__":
    unittest.main()
