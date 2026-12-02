"""Bounded, process-group-isolated subprocess sandbox for code execution gates.

Guarantees:
1. Never runs unbounded: mandatory wall timeout on every execution.
2. Self/ancestor-safe cleanup: spawns children in a dedicated session / process group
   and terminates ONLY that child group on timeout (never touching os.getpid() or ancestors).
3. Scrubs ambient credentials/tokens and disables interactive stdin.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


_SENSITIVE_ENV_SUBSTRINGS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH")
_SAFE_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "LD_LIBRARY_PATH",
    "LIBRARY_PATH",
    "CPATH",
    "LANG",
    "LC_ALL",
)


@dataclass(frozen=True)
class SandboxResult:
    exit_code: int | None
    timed_out: bool
    duration_ms: float
    stdout: str
    stderr: str


def _build_clean_env(workdir: str, extra_env: Mapping[str, str] | None = None) -> dict[str, str]:
    env: dict[str, str] = {}
    for k in _SAFE_ENV_KEYS:
        val = os.environ.get(k)
        if val is not None and not any(tok in k.upper() for tok in _SENSITIVE_ENV_SUBSTRINGS):
            env[k] = val
    env.update(
        {
            "HOME": workdir,
            "TMPDIR": workdir,
            "TMP": workdir,
            "TEMP": workdir,
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "PIP_NO_INPUT": "1",
        }
    )
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    return env


def _kill_child_tree_only(proc: subprocess.Popen) -> None:
    """Terminate strictly `proc`'s own child tree, guarding against self/parent PID collision."""
    self_pid = os.getpid()
    parent_pid = os.getppid()
    if proc.pid in (self_pid, parent_pid) or proc.pid <= 1:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    else:
        try:
            pgid = os.getpgid(proc.pid)
            if pgid not in (os.getpgrp(), self_pid, parent_pid) and pgid > 1:
                os.killpg(pgid, signal.SIGTERM)
                time.sleep(0.15)
                os.killpg(pgid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            pass
        except PermissionError:
            proc.kill()


def run_sandboxed_command(
    cmd: Sequence[str],
    *,
    timeout_s: float = 15.0,
    cwd: str | Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    files: Mapping[str, str | bytes] | None = None,
    max_output_bytes: int = 262_144,
) -> SandboxResult:
    """Execute `cmd` inside an isolated temporary directory with a hard wall timeout."""
    if timeout_s <= 0.0 or timeout_s > 600.0:
        raise ValueError(f"timeout_s must be in (0, 600], got {timeout_s}")

    with tempfile.TemporaryDirectory(prefix="strata_eval_sbx_") as tmpdir:
        run_dir = str(Path(cwd).resolve()) if cwd is not None else tmpdir
        run_root = Path(run_dir).resolve()
        if files:
            for rel_name, content in files.items():
                dest = (run_root / rel_name).resolve()
                if not dest.is_relative_to(run_root):
                    raise ValueError(f"Sandbox file path escapes workdir: {rel_name}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, bytes):
                    dest.write_bytes(content)
                else:
                    dest.write_text(content, encoding="utf-8")

        popen_kwargs: dict = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        else:
            popen_kwargs["start_new_session"] = True

        t0 = time.monotonic()
        proc = subprocess.Popen(
            list(cmd),
            cwd=run_dir,
            env=_build_clean_env(tmpdir, extra_env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **popen_kwargs,
        )
        timed_out = False
        try:
            out_b, err_b = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_child_tree_only(proc)
            try:
                out_b, err_b = proc.communicate(timeout=3.0)
            except Exception:
                out_b, err_b = b"", b""
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return SandboxResult(
            exit_code=None if timed_out else proc.returncode,
            timed_out=timed_out,
            duration_ms=elapsed_ms,
            stdout=(out_b or b"")[:max_output_bytes].decode("utf-8", errors="replace"),
            stderr=(err_b or b"")[:max_output_bytes].decode("utf-8", errors="replace"),
        )


def run_python_snippet(
    solution_code: str,
    test_code: str = "",
    *,
    python_exe: str | None = None,
    timeout_s: float = 15.0,
) -> SandboxResult:
    """Execute a Python solution + assertion suite inside an isolated sandbox."""
    combined = solution_code if not test_code else f"{solution_code}\n\n{test_code}\n"
    exe = python_exe or sys.executable
    return run_sandboxed_command(
        [exe, "-I", "solution.py"],
        timeout_s=timeout_s,
        files={"solution.py": combined},
    )


def compile_and_run_cpp(
    cpp_source: str,
    *,
    std: str = "c++20",
    compiler: str | None = None,
    compile_timeout_s: float = 30.0,
    run_timeout_s: float = 15.0,
) -> SandboxResult:
    """Compile and execute a standalone C++ snippet inside a single temporary directory."""
    cxx = compiler or shutil.which("g++-13") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not cxx:
        return SandboxResult(exit_code=127, timed_out=False, duration_ms=0.0, stdout="", stderr="No C++ compiler found")

    bin_name = "prog.exe" if os.name == "nt" else "prog"
    with tempfile.TemporaryDirectory(prefix="strata_cpp_sbx_") as tmpdir:
        src_path = Path(tmpdir) / "main.cpp"
        bin_path = Path(tmpdir) / bin_name
        src_path.write_text(cpp_source, encoding="utf-8")
        c_res = run_sandboxed_command(
            [cxx, f"-std={std}", "-O2", "-Wall", str(src_path), "-o", str(bin_path)],
            timeout_s=compile_timeout_s,
            cwd=tmpdir,
        )
        if c_res.timed_out or c_res.exit_code != 0:
            return c_res
        return run_sandboxed_command([str(bin_path)], timeout_s=run_timeout_s, cwd=tmpdir)
