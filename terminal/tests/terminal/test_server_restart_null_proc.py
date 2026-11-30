"""Regression tests for StrataEngine.restart when self.proc is None after EngineDied."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import server as srv  # noqa: E402


class TestServerRestartNullProc(unittest.TestCase):
    def test_restart_handles_engine_died_with_none_proc(self) -> None:
        eng = srv.StrataEngine.__new__(srv.StrataEngine)
        eng.proc = None
        eng.info = {"model": "test"}
        eng.spawn = ("/bin/true", [])
        eng.RESTART_RETRY_S = 0.0

        def failing_init(*_args) -> None:
            eng.proc = None
            raise srv.EngineDied("simulated failure before Popen")

        with mock.patch.object(srv.StrataEngine, "close", autospec=True), \
             mock.patch.object(srv.StrataEngine, "__init__", autospec=True, side_effect=failing_init):
            with self.assertRaises(srv.EngineDied):
                eng.restart(tries=2)

        self.assertFalse(eng.starting)
        self.assertTrue(eng.ended)

    def test_restart_waits_when_proc_is_present_and_recovers(self) -> None:
        eng = srv.StrataEngine.__new__(srv.StrataEngine)
        eng.proc = None
        eng.info = {"model": "test"}
        eng.spawn = ("/bin/true", [])
        eng.RESTART_RETRY_S = 0.0

        fake_proc = mock.Mock()
        fake_proc.wait.side_effect = subprocess.TimeoutExpired(cmd="strata", timeout=60)
        attempts = 0

        def flaky_init(_self, *_args) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                eng.proc = fake_proc
                raise srv.EngineDied("simulated first-try hang")
            eng.proc = mock.Mock()
            eng.ended = False

        with mock.patch.object(srv.StrataEngine, "close", autospec=True), \
             mock.patch.object(srv.StrataEngine, "__init__", autospec=True, side_effect=flaky_init):
            eng.restart(tries=2)

        fake_proc.wait.assert_called_once_with(timeout=60)
        self.assertFalse(eng.starting)
        self.assertFalse(eng.ended)


if __name__ == "__main__":
    unittest.main()
