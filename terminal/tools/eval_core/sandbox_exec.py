"""Bounded, process-group-isolated subprocess sandbox for code execution gates.

Guarantees:
1. Never runs unbounded: mandatory wall timeout on every execution.
2. Self/ancestor-safe cleanup: spawns children in a dedicated session / process group
   and terminates ONLY that child group on timeout (never touching os.getpid() or ancestors).
3. Scrubs ambient credentials/tokens and disables interactive stdin.
"""
from __future__ import annotations

import ctypes
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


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
_DEFAULT_MAX_OUTPUT_BYTES = 262_144
_VALID_ISOLATIONS = frozenset({"process", "docker", "bwrap"})
_DEFAULT_DOCKER_SANDBOX_IMAGE = "python:3.12-slim"


@dataclass(frozen=True)
class SandboxResult:
    exit_code: int | None
    timed_out: bool
    duration_ms: float
    stdout: str
    stderr: str


def _is_sensitive_env_key(key: str) -> bool:
    upper = str(key).upper()
    return any(tok in upper for tok in _SENSITIVE_ENV_SUBSTRINGS)


def _build_clean_env(
    workdir: str,
    extra_env: Mapping[str, str] | None = None,
    *,
    fail_closed_on_secret_env: bool = True,
) -> dict[str, str]:
    env: dict[str, str] = {}
    for k in _SAFE_ENV_KEYS:
        val = os.environ.get(k)
        if val is not None and not _is_sensitive_env_key(k):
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
        for k, v in extra_env.items():
            ks = str(k)
            if _is_sensitive_env_key(ks):
                if fail_closed_on_secret_env:
                    raise ValueError(f"Refusing to pass sensitive environment variable into sandbox: {ks}")
                continue
            env[ks] = str(v)
    return env


class _BoundedPipeReader:
    """Drain a subprocess pipe in a daemon thread while capping retained bytes."""

    def __init__(self, pipe: Any, max_bytes: int) -> None:
        self._pipe = pipe
        self._max_bytes = max(0, int(max_bytes))
        self._buf = bytearray()
        self.truncated = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        pipe = self._pipe
        if pipe is None:
            return
        try:
            while True:
                chunk = pipe.read(16_384)
                if not chunk:
                    break
                rem = self._max_bytes - len(self._buf)
                if rem > 0:
                    if len(chunk) <= rem:
                        self._buf.extend(chunk)
                    else:
                        self._buf.extend(chunk[:rem])
                        self.truncated = True
                else:
                    self.truncated = True
        except (OSError, ValueError):
            pass

    def join_and_get(self, timeout_s: float = 1.0) -> bytes:
        self._thread.join(timeout=timeout_s)
        return bytes(self._buf)


def _create_windows_job(
    *,
    strict_rlimits: bool = True,
    active_process_limit: int = 64,
    memory_limit_bytes: int = 512 * 1024 * 1024,
) -> int | None:
    """Create a kill-on-close Windows Job Object to contain child process trees."""
    if os.name != "nt":
        return None
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None

        limit_flags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        if strict_rlimits:
            if active_process_limit > 0:
                limit_flags |= 0x00000008  # JOB_OBJECT_LIMIT_ACTIVE_PROCESS
                info.BasicLimitInformation.ActiveProcessLimit = int(active_process_limit)
            if memory_limit_bytes > 0:
                limit_flags |= 0x00000100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
                info.ProcessMemoryLimit = int(memory_limit_bytes)
        info.BasicLimitInformation.LimitFlags = limit_flags

        ok = kernel32.SetInformationJobObject(
            job,
            9,  # JobObjectExtendedLimitInformation
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _assign_windows_job(job_handle: int | None, proc: subprocess.Popen[bytes]) -> bool:
    if os.name != "nt" or not job_handle:
        return False
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        proc_handle = int(getattr(proc, "_handle", 0) or 0)
        if not proc_handle:
            return False
        return bool(kernel32.AssignProcessToJobObject(wintypes.HANDLE(job_handle), wintypes.HANDLE(proc_handle)))
    except Exception:
        return False


def _terminate_and_close_windows_job(job_handle: int | None, *, terminate: bool = False) -> None:
    if os.name != "nt" or not job_handle:
        return
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if terminate:
            kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            kernel32.TerminateJobObject.restype = wintypes.BOOL
            kernel32.TerminateJobObject(wintypes.HANDLE(job_handle), 1)
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(wintypes.HANDLE(job_handle))
    except Exception:
        pass


def _make_posix_preexec(
    *,
    timeout_s: float,
    strict_rlimits: bool,
    rlimit_as_bytes: int,
    rlimit_nofile: int,
    rlimit_nproc: int,
    rlimit_fsize_bytes: int,
) -> Any:
    if os.name == "nt":
        return None

    cpu_limit_s = max(1, int(math.ceil(timeout_s)) + 1)

    def _apply() -> None:
        # Attempt PR_SET_NO_NEW_PRIVS on Linux so executed snippets cannot escalate privileges.
        try:
            libc = ctypes.CDLL(None)
            libc.prctl(38, 1, 0, 0, 0)
        except Exception:
            pass
        if not strict_rlimits:
            return
        try:
            import resource
        except ImportError:
            return

        def _cap(res_name: str, limit_val: int) -> None:
            res_id = getattr(resource, res_name, None)
            if res_id is None or limit_val <= 0:
                return
            try:
                _soft, hard = resource.getrlimit(res_id)
                eff = limit_val if hard == resource.RLIM_INFINITY else min(limit_val, hard)
                resource.setrlimit(res_id, (eff, eff))
            except (ValueError, OSError):
                pass

        _cap("RLIMIT_CPU", cpu_limit_s)
        _cap("RLIMIT_AS", rlimit_as_bytes)
        _cap("RLIMIT_FSIZE", rlimit_fsize_bytes)
        _cap("RLIMIT_NOFILE", rlimit_nofile)
        _cap("RLIMIT_NPROC", rlimit_nproc)

    return _apply


def _kill_child_tree_only(proc: subprocess.Popen[Any], *, job_handle: int | None = None) -> None:
    """Terminate strictly `proc`'s own child tree, guarding against self/parent PID collision."""
    self_pid = os.getpid()
    parent_pid = os.getppid()
    if proc.pid in (self_pid, parent_pid) or proc.pid <= 1:
        return
    if os.name == "nt":
        if job_handle:
            _terminate_and_close_windows_job(job_handle, terminate=True)
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        except Exception:
            try:
                proc.kill()
            except OSError:
                pass
    else:
        try:
            pgid = os.getpgid(proc.pid)
            if pgid not in (os.getpgrp(), self_pid, parent_pid) and pgid > 1:
                os.killpg(pgid, signal.SIGTERM)
                time.sleep(0.15)
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        except ProcessLookupError:
            pass
        except PermissionError:
            pass
        # Also kill proc.pid directly in case the child called os.setsid() to escape pgid.
        try:
            if proc.poll() is None:
                os.kill(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass


def _close_pipes_safe(proc: subprocess.Popen[Any]) -> None:
    for stream in (proc.stdout, proc.stderr, proc.stdin):
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


def _wrap_command_for_isolation(
    cmd: Sequence[str],
    *,
    isolation: str,
    run_dir: str,
    env: Mapping[str, str],
    docker_image: str,
    rlimit_as_bytes: int,
    rlimit_nproc: int,
    interactive_stdin: bool = False,
) -> tuple[list[str], bool]:
    """Return `(wrapped_cmd, is_isolated_container)` for optional docker/bwrap isolation."""
    if isolation == "process":
        return list(cmd), False
    if isolation == "docker":
        docker_bin = shutil.which("docker")
        if not docker_bin:
            raise RuntimeError("isolation='docker' requested but 'docker' binary not found in PATH")
        mem_mb = max(64, int(math.ceil(rlimit_as_bytes / (1024 * 1024)))) if rlimit_as_bytes > 0 else 512
        pids = max(16, int(rlimit_nproc)) if rlimit_nproc > 0 else 64
        wrapped = [
            docker_bin,
            "run",
            *(["-i"] if interactive_stdin else []),
            "--rm",
            "--network=none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            f"--memory={mem_mb}m",
            f"--pids-limit={pids}",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "-v",
            f"{run_dir}:/work:ro",
            "-w",
            "/work",
            "-e",
            "HOME=/tmp",
            "-e",
            "TMPDIR=/tmp",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONUNBUFFERED=1",
            docker_image,
            *cmd,
        ]
        return wrapped, True
    if isolation == "bwrap":
        bwrap_bin = shutil.which("bwrap")
        if not bwrap_bin:
            raise RuntimeError("isolation='bwrap' requested but 'bwrap' binary not found in PATH")
        wrapped = [
            bwrap_bin,
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--ro-bind",
            "/",
            "/",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
            run_dir,
            "/work",
            "--chdir",
            "/work",
            "--clearenv",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "TMPDIR",
            "/tmp",
            "--setenv",
            "PATH",
            env.get("PATH", "/usr/bin:/bin"),
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--setenv",
            "PYTHONUNBUFFERED",
            "1",
            *cmd,
        ]
        return wrapped, True
    raise ValueError(f"Unsupported sandbox isolation mode: {isolation!r} (expected {sorted(_VALID_ISOLATIONS)})")


def run_sandboxed_command(
    cmd: Sequence[str],
    *,
    timeout_s: float = 15.0,
    cwd: str | Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    files: Mapping[str, str | bytes] | None = None,
    max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
    isolation: str | None = None,
    docker_image: str = _DEFAULT_DOCKER_SANDBOX_IMAGE,
    strict_rlimits: bool = True,
    rlimit_as_bytes: int = 512 * 1024 * 1024,
    rlimit_nofile: int = 128,
    rlimit_nproc: int = 64,
    rlimit_fsize_bytes: int = 16 * 1024 * 1024,
    fail_closed_on_secret_env: bool = True,
    stdin_data: bytes | str | None = None,
) -> SandboxResult:
    """Execute `cmd` inside an isolated temporary directory with bounded output and hard wall timeout."""
    if timeout_s <= 0.0 or timeout_s > 600.0:
        raise ValueError(f"timeout_s must be in (0, 600], got {timeout_s}")
    eff_max_out = max(1, int(max_output_bytes))
    eff_isolation = (isolation or os.environ.get("STRATA_SANDBOX_ISOLATION") or "process").strip().lower()
    if eff_isolation not in _VALID_ISOLATIONS:
        raise ValueError(f"Unsupported sandbox isolation mode: {eff_isolation!r}")
    stdin_bytes: bytes | None
    if stdin_data is None:
        stdin_bytes = None
    elif isinstance(stdin_data, bytes):
        stdin_bytes = stdin_data
    else:
        stdin_bytes = str(stdin_data).encode("utf-8")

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

        clean_env = _build_clean_env(
            tmpdir,
            extra_env,
            fail_closed_on_secret_env=fail_closed_on_secret_env,
        )
        launch_cmd, in_container = _wrap_command_for_isolation(
            cmd,
            isolation=eff_isolation,
            run_dir=run_dir,
            env=clean_env,
            docker_image=docker_image,
            rlimit_as_bytes=rlimit_as_bytes,
            rlimit_nproc=rlimit_nproc,
            interactive_stdin=stdin_bytes is not None,
        )

        popen_kwargs: dict[str, Any] = {"close_fds": True}
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        else:
            popen_kwargs["start_new_session"] = True
            if not in_container:
                popen_kwargs["preexec_fn"] = _make_posix_preexec(
                    timeout_s=timeout_s,
                    strict_rlimits=strict_rlimits,
                    rlimit_as_bytes=rlimit_as_bytes,
                    rlimit_nofile=rlimit_nofile,
                    rlimit_nproc=rlimit_nproc,
                    rlimit_fsize_bytes=rlimit_fsize_bytes,
                )

        job_handle: int | None = None
        if os.name == "nt" and not in_container:
            job_handle = _create_windows_job(
                strict_rlimits=strict_rlimits,
                active_process_limit=rlimit_nproc,
                memory_limit_bytes=rlimit_as_bytes,
            )

        t0 = time.monotonic()
        proc: subprocess.Popen[bytes] | None = None
        out_reader: _BoundedPipeReader | None = None
        err_reader: _BoundedPipeReader | None = None
        stdin_writer: threading.Thread | None = None
        timed_out = False
        job_closed = False
        try:
            proc = subprocess.Popen(
                launch_cmd,
                cwd=run_dir,
                env=clean_env,
                stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **popen_kwargs,
            )
            if job_handle:
                if not _assign_windows_job(job_handle, proc):
                    _terminate_and_close_windows_job(job_handle, terminate=False)
                    job_handle = None
            out_reader = _BoundedPipeReader(proc.stdout, eff_max_out)
            err_reader = _BoundedPipeReader(proc.stderr, eff_max_out)
            if stdin_bytes is not None and proc.stdin is not None:
                stdin_pipe = proc.stdin
                payload = stdin_bytes

                def _feed_stdin() -> None:
                    try:
                        if payload:
                            stdin_pipe.write(payload)
                        stdin_pipe.flush()
                    except (BrokenPipeError, OSError, ValueError):
                        pass
                    finally:
                        try:
                            stdin_pipe.close()
                        except Exception:
                            pass

                stdin_writer = threading.Thread(target=_feed_stdin, daemon=True)
                stdin_writer.start()
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_child_tree_only(proc, job_handle=job_handle)
                job_closed = True
                try:
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
            # Allow bounded reader threads a short window to flush trailing bytes;
            # closing pipes afterwards guarantees leaked grandchildren never hang us.
            join_wait = 0.25 if timed_out else 1.0
            out_b = out_reader.join_and_get(timeout_s=join_wait)
            err_b = err_reader.join_and_get(timeout_s=join_wait)
            if stdin_writer is not None:
                stdin_writer.join(timeout=0.25)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            exit_code = None if timed_out else proc.returncode
        finally:
            if proc is not None:
                if proc.poll() is None:
                    _kill_child_tree_only(proc, job_handle=None if job_closed else job_handle)
                    job_closed = True
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
                _close_pipes_safe(proc)
            if job_handle and not job_closed:
                _terminate_and_close_windows_job(job_handle, terminate=False)
            if out_reader is not None:
                out_reader.join_and_get(timeout_s=0.1)
            if err_reader is not None:
                err_reader.join_and_get(timeout_s=0.1)
            if stdin_writer is not None:
                stdin_writer.join(timeout=0.1)

        return SandboxResult(
            exit_code=exit_code,
            timed_out=timed_out,
            duration_ms=elapsed_ms,
            stdout=out_b[:eff_max_out].decode("utf-8", errors="replace"),
            stderr=err_b[:eff_max_out].decode("utf-8", errors="replace"),
        )


def run_python_snippet(
    solution_code: str,
    test_code: str = "",
    *,
    python_exe: str | None = None,
    timeout_s: float = 15.0,
    max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
    isolation: str | None = None,
    extra_env: Mapping[str, str] | None = None,
    strict_rlimits: bool = True,
    stdin_data: bytes | str | None = None,
) -> SandboxResult:
    """Execute a Python solution + assertion suite inside an isolated sandbox."""
    combined = solution_code if not test_code else f"{solution_code}\n\n{test_code}\n"
    eff_isolation = (isolation or os.environ.get("STRATA_SANDBOX_ISOLATION") or "process").strip().lower()
    if eff_isolation == "docker":
        cmd = ["python3", "-I", "/work/solution.py"]
    else:
        exe = python_exe or sys.executable
        cmd = [exe, "-I", "solution.py"]
    return run_sandboxed_command(
        cmd,
        timeout_s=timeout_s,
        files={"solution.py": combined},
        max_output_bytes=max_output_bytes,
        isolation=eff_isolation,
        extra_env=extra_env,
        strict_rlimits=strict_rlimits,
        stdin_data=stdin_data,
    )


def compile_and_run_cpp(
    cpp_source: str,
    *,
    std: str = "c++20",
    compiler: str | None = None,
    compile_timeout_s: float = 30.0,
    run_timeout_s: float = 15.0,
    max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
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
            max_output_bytes=max_output_bytes,
            strict_rlimits=False,
        )
        if c_res.timed_out or c_res.exit_code != 0:
            return c_res
        return run_sandboxed_command(
            [str(bin_path)],
            timeout_s=run_timeout_s,
            cwd=tmpdir,
            max_output_bytes=max_output_bytes,
            strict_rlimits=True,
        )
