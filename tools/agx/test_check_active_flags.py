#!/usr/bin/env python3
"""Unit tests for tools/agx/check_active_flags.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_active_flags as caf  # noqa: E402


class CheckActiveFlagsTests(unittest.TestCase):
    def _write(self, root: Path, rel: str, text: str) -> Path:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def test_static_detects_live_orphan_dead_comment_and_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write(
                root,
                "engine/include/strata/agx/env_decode.hpp",
                """
                inline bool live_wrap() noexcept { return parse_flag_01("STRATA_LIVE_WRAP"); }
                inline bool orphan_fn() noexcept { return parse_env_bool("STRATA_ORPHAN_FN"); }
                """,
            )
            self._write(
                root,
                "engine/include/strata/agx/env_prefill.hpp",
                """
                struct F {
                    bool live_field = false;
                    int64_t dead_field = 0;
                    int64_t twoline_field = 0;
                    int state_mode = 0;
                    std::string ring_spec;
                };
                inline void load(F& f) {
                    f.live_field = env_on("STRATA_LIVE_FIELD");
                    f.dead_field = env_i64("STRATA_DEAD_FIELD", 0);
                    const int64_t tw = env_i64("STRATA_TWOLINE_LIVE", 0);
                    f.twoline_field = tw > 0 ? tw : 0;
                    {
                        const char* s16 = std::getenv("STRATA_BLOCK_MODE");
                        if (s16 && s16[0] == '1') {
                            f.state_mode = 1;
                        } else {
                            f.state_mode = 0;
                        }
                    }
                    if (const char* m = std::getenv("STRATA_IF_INIT_STR"); m != nullptr && m[0] != '\0') {
                        f.ring_spec = std::string(m);
                    }
                    const int64_t dead_local = env_i64("STRATA_DEAD_LOCAL_ADJACENT", 0);
                    (void)dead_local;
                    f.live_field = env_on("STRATA_LIVE_AFTER_DEAD");
                }
                """,
            )
            self._write(
                root,
                "engine/src/core/live.cpp",
                """
                // std::getenv("STRATA_COMMENTED_ONLY");
                void run(F& f) {
                    if (decode_env::live_wrap()) {}
                    if (f.live_field) {}
                    if (f.twoline_field > 0) {}
                    if (f.state_mode > 0) {}
                    if (!f.ring_spec.empty()) {}
                    const char* a = std::getenv("STRATA_DIRECT_ATOI");
                    if (a && std::atoi(a) != 0) {}
                }
                """,
            )
            self._write(
                root,
                "engine/src/core/orphan_test.cpp",
                'void t() { const char* v = std::getenv("STRATA_TEST_ONLY"); (void)v; }\n',
            )
            self._write(
                root,
                "terminal/serve/test_dummy.py",
                'VAL = os.environ.get("STRATA_PY_TEST_ONLY", "0")\n',
            )
            self._write(
                root,
                "terminal/serve/server.py",
                'VAL = os.environ.get("STRATA_PY_FLAG", "0")\n',
            )
            env = {
                "STRATA_LIVE_WRAP": "1",
                "STRATA_ORPHAN_FN": "1",
                "STRATA_LIVE_FIELD": "1",
                "STRATA_DEAD_FIELD": "1024",
                "STRATA_TWOLINE_LIVE": "2048",
                "STRATA_BLOCK_MODE": "1",
                "STRATA_IF_INIT_STR": "512,512",
                "STRATA_DEAD_LOCAL_ADJACENT": "1",
                "STRATA_LIVE_AFTER_DEAD": "1",
                "STRATA_DIRECT_ATOI": "1",
                "STRATA_COMMENTED_ONLY": "1",
                "STRATA_MISSING": "1",
                "STRATA_TEST_ONLY": "1",
                "STRATA_PY_TEST_ONLY": "1",
                "STRATA_PY_FLAG": "1",
            }
            res = {r.flag: r for r in caf.scan_static_reachability(env, root / "engine", root / "terminal")}
            self.assertEqual(res["STRATA_LIVE_WRAP"].status, "OK")
            self.assertEqual(res["STRATA_LIVE_WRAP"].predicate, "!=0")
            self.assertEqual(res["STRATA_ORPHAN_FN"].status, "ORPHAN_DEAD")
            self.assertEqual(res["STRATA_ORPHAN_FN"].predicate, "exact-1")
            self.assertEqual(res["STRATA_LIVE_FIELD"].status, "OK")
            self.assertEqual(res["STRATA_DEAD_FIELD"].status, "ORPHAN_DEAD")
            self.assertEqual(res["STRATA_DEAD_FIELD"].predicate, "i64")
            self.assertEqual(res["STRATA_TWOLINE_LIVE"].status, "OK")
            self.assertEqual(res["STRATA_TWOLINE_LIVE"].predicate, "i64")
            self.assertEqual(res["STRATA_BLOCK_MODE"].status, "OK")
            self.assertEqual(res["STRATA_IF_INIT_STR"].status, "OK")
            self.assertEqual(res["STRATA_DEAD_LOCAL_ADJACENT"].status, "ORPHAN_DEAD")
            self.assertEqual(res["STRATA_LIVE_AFTER_DEAD"].status, "OK")
            self.assertEqual(res["STRATA_DIRECT_ATOI"].status, "OK")
            self.assertEqual(res["STRATA_DIRECT_ATOI"].predicate, "atoi")
            self.assertEqual(res["STRATA_COMMENTED_ONLY"].status, "NO_READER")
            self.assertEqual(res["STRATA_MISSING"].status, "NO_READER")
            self.assertEqual(res["STRATA_TEST_ONLY"].status, "TEST_ONLY")
            self.assertEqual(res["STRATA_PY_TEST_ONLY"].status, "NO_READER")
            self.assertEqual(res["STRATA_PY_FLAG"].status, "TERMINAL_ONLY")

    def test_banner_check_and_unexpected_active_banner(self) -> None:
        good_log = "\n".join([
            "strata: STRATA_HC_SOA128=1: repacked 16 HC Q8_0 matrices",
            "strata verify: STRATA_QWEN4_GDN_PINGPONG=1 active on CUDA0",
            "strata-agx: graph_key_collapse active (slots=24)",
            "strata batch: STRATA_PIPED_CONCURRENT=1 active",
            "strata prefill: STRATA_PREFILL_DISJOINT_DRAFT_SCRATCH=1 active on CUDA3",
            "strata generate: STRATA_SHARED_KV_POOL=1: 4 stage arena(s)",
            "strata-agx: PleVramCache active on CUDA0",
            "strata generate: STRATA_BOOT_WEIGHT_CRC=1 PASS 4/4 GPUs",
            "strata prefill: PP4 micro-chunking enabled",
            "strata prefill: async PP4 ring enabled",
            "strata: Ada (sm_89): 2 speed switches on by default (STRATA_SM89_PERF=0 turns them off): FOO BAR",
        ])
        checks, viol = caf.check_runtime_banners(good_log)
        self.assertEqual([c for c in checks if c["status"] == "FAIL_MISSING"], [])
        self.assertEqual(viol, [])

        bad_log = (
            "strata: Ada (sm_89): 3 speed switches on by default "
            "(STRATA_SM89_PERF=0 turns them off): FOO VHEAD_BITPLANE Q80_ROWS1\n"
        )
        checks_bad, viol_bad = caf.check_runtime_banners(bad_log, cfg_env={"STRATA_HC_SOA128": "1"})
        self.assertEqual(checks_bad[0]["status"], "FAIL_MISSING")
        self.assertEqual(len(viol_bad), 2)

        with tempfile.TemporaryDirectory() as td:
            log_path = self._write(Path(td), "bad.log", bad_log)
            import io
            from contextlib import redirect_stdout

            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc_json = caf.main(["--log", str(log_path), "--json"])
            self.assertEqual(rc_json, 1)
            payload = json.loads(buf_json.getvalue())
            self.assertEqual(len(payload["banners"]["unexpected_active_banners"]), 2)

            buf_txt = io.StringIO()
            with redirect_stdout(buf_txt):
                rc_txt = caf.main(["--log", str(log_path)])
            self.assertEqual(rc_txt, 1)
            txt = buf_txt.getvalue()
            self.assertIn("UNEXPECTED_ACTIVE_BANNERS=2", txt)
            self.assertIn("[ARCH_BANNER_FAIL]", txt)

    def test_cli_json_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write(root, "engine/src/a.cpp", 'void f() { auto v = std::getenv("STRATA_X"); }\n')
            self._write(root, "engine/include/b.hpp", "")
            cfg = self._write(root, "cfg.json", json.dumps({"env": {"STRATA_X": "1"}}))
            rc = caf.main(["--config", str(cfg), "--src", str(root / "engine"), "--json"])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
