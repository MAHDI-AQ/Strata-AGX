"""Bounded Python / symbolic verification sandbox for peer teamwork.

Anti-cheat boundary:
- Runs ONLY public smoke tests (if provided in the problem statement) and
  peer-authored adversarial checks or math verification scripts.
- NEVER receives or executes hidden ground-truth benchmark tests.
- Reuses process-group-isolated subprocess cleanup so timed-out child trees
  are killed cleanly on both Windows and POSIX without affecting the host.
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

_TERMINAL_ROOT = Path(__file__).resolve().parents[3]
if str(_TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_ROOT))

_DEFAULT_MAX_OUTPUT_BYTES = 262_144
_DEFAULT_MAX_TESTS_PER_PEER = 5
_DEFAULT_MAX_MATRIX_WALL_S = 60.0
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

try:
    from tools.eval_core.sandbox_exec import SandboxResult, run_python_snippet
except ImportError:  # pragma: no cover - standalone fallback

    @dataclass(frozen=True)
    class SandboxResult:  # type: ignore[no-redef]
        exit_code: int | None
        timed_out: bool
        duration_ms: float
        stdout: str
        stderr: str

    def _build_clean_env_fallback(
        workdir: str,
        extra_env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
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
            for k, v in extra_env.items():
                if any(tok in str(k).upper() for tok in _SENSITIVE_ENV_SUBSTRINGS):
                    raise ValueError(f"Refusing to pass sensitive environment variable into sandbox: {k}")
                env[str(k)] = str(v)
        return env

    class _BoundedPipeReaderFallback:
        def __init__(self, pipe: Any, max_bytes: int) -> None:
            self._pipe = pipe
            self._max_bytes = max(0, int(max_bytes))
            self._buf = bytearray()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

        def _run(self) -> None:
            if self._pipe is None:
                return
            try:
                while True:
                    chunk = self._pipe.read(16_384)
                    if not chunk:
                        break
                    rem = self._max_bytes - len(self._buf)
                    if rem > 0:
                        self._buf.extend(chunk[:rem])
            except (OSError, ValueError):
                pass

        def join_and_get(self, timeout_s: float = 1.0) -> bytes:
            self._thread.join(timeout=timeout_s)
            return bytes(self._buf)

    def _posix_preexec_fallback(timeout_s: float) -> Any:
        if os.name == "nt":
            return None
        cpu_s = max(1, int(math.ceil(timeout_s)) + 1)

        def _apply() -> None:
            try:
                libc = ctypes.CDLL(None)
                libc.prctl(38, 1, 0, 0, 0)
            except Exception:
                pass
            try:
                import resource
            except ImportError:
                return
            for name, val in (
                ("RLIMIT_CPU", cpu_s),
                ("RLIMIT_AS", 512 * 1024 * 1024),
                ("RLIMIT_FSIZE", 16 * 1024 * 1024),
                ("RLIMIT_NOFILE", 128),
                ("RLIMIT_NPROC", 64),
            ):
                rid = getattr(resource, name, None)
                if rid is None:
                    continue
                try:
                    _s, h = resource.getrlimit(rid)
                    eff = val if h == resource.RLIM_INFINITY else min(val, h)
                    resource.setrlimit(rid, (eff, eff))
                except (ValueError, OSError):
                    pass

        return _apply

    def _kill_child_tree_fallback(proc: subprocess.Popen[bytes]) -> None:
        self_pid = os.getpid()
        parent_pid = os.getppid()
        if proc.pid in (self_pid, parent_pid) or proc.pid <= 1:
            return
        if os.name == "nt":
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
            except (OSError, ProcessLookupError):
                pass
            try:
                if proc.poll() is None:
                    os.kill(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass

    def run_python_snippet(  # type: ignore[no-redef]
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
        del isolation, strict_rlimits
        if timeout_s <= 0.0 or timeout_s > 600.0:
            raise ValueError(f"timeout_s must be in (0, 600], got {timeout_s}")
        eff_max = max(1, int(max_output_bytes))
        stdin_bytes: bytes | None
        if stdin_data is None:
            stdin_bytes = None
        elif isinstance(stdin_data, bytes):
            stdin_bytes = stdin_data
        else:
            stdin_bytes = str(stdin_data).encode("utf-8")
        combined = solution_code if not test_code else f"{solution_code}\n\n{test_code}\n"
        exe = python_exe or sys.executable
        with tempfile.TemporaryDirectory(prefix="teamwork_sbx_") as tmpdir:
            script = Path(tmpdir) / "solution.py"
            script.write_text(combined, encoding="utf-8")
            clean_env = _build_clean_env_fallback(tmpdir, extra_env)
            popen_kwargs: dict[str, Any] = {"close_fds": True}
            if os.name == "nt":
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            else:
                popen_kwargs["start_new_session"] = True
                popen_kwargs["preexec_fn"] = _posix_preexec_fallback(timeout_s)
            t0 = time.monotonic()
            proc: subprocess.Popen[bytes] | None = None
            out_r: _BoundedPipeReaderFallback | None = None
            err_r: _BoundedPipeReaderFallback | None = None
            stdin_writer: threading.Thread | None = None
            timed_out = False
            try:
                proc = subprocess.Popen(
                    [exe, "-I", str(script)],
                    cwd=tmpdir,
                    env=clean_env,
                    stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    **popen_kwargs,
                )
                out_r = _BoundedPipeReaderFallback(proc.stdout, eff_max)
                err_r = _BoundedPipeReaderFallback(proc.stderr, eff_max)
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
                    _kill_child_tree_fallback(proc)
                    try:
                        proc.wait(timeout=3.0)
                    except Exception:
                        pass
                join_wait = 0.25 if timed_out else 1.0
                out_b = out_r.join_and_get(timeout_s=join_wait)
                err_b = err_r.join_and_get(timeout_s=join_wait)
                if stdin_writer is not None:
                    stdin_writer.join(timeout=0.25)
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                exit_code = None if timed_out else proc.returncode
            finally:
                if proc is not None:
                    if proc.poll() is None:
                        _kill_child_tree_fallback(proc)
                        try:
                            proc.wait(timeout=2.0)
                        except Exception:
                            pass
                    for stream in (proc.stdout, proc.stderr, proc.stdin):
                        if stream is not None:
                            try:
                                stream.close()
                            except Exception:
                                pass
                if out_r is not None:
                    out_r.join_and_get(timeout_s=0.1)
                if err_r is not None:
                    err_r.join_and_get(timeout_s=0.1)
                if stdin_writer is not None:
                    stdin_writer.join(timeout=0.1)
            return SandboxResult(
                exit_code=exit_code,
                timed_out=timed_out,
                duration_ms=elapsed_ms,
                stdout=out_b[:eff_max].decode("utf-8", errors="replace"),
                stderr=err_b[:eff_max].decode("utf-8", errors="replace"),
            )


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _strip_thinking(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 15)] + "\n...[truncated]"


def extract_python_blocks(text: str) -> list[str]:
    """Extract fenced Python code blocks after stripping any thinking blocks."""
    cleaned = _strip_thinking(text)
    blocks = [m.group(1).strip() for m in _CODE_FENCE_RE.finditer(cleaned) if m.group(1).strip()]
    return blocks


def extract_primary_python_code(text: str) -> str:
    """Return the last fenced Python block (typical final revision) or empty string."""
    blocks = extract_python_blocks(text)
    if blocks:
        return blocks[-1]
    return ""


@dataclass(frozen=True)
class VerificationOutcome:
    """Bounded execution result for one candidate or verification snippet."""

    passed: bool
    exit_code: int | None
    timed_out: bool
    duration_ms: float
    stdout: str
    stderr: str
    kind: str = "code"
    error_summary: str = ""

    def to_compact_feedback(self, *, max_chars: int = 600) -> str:
        if self.passed:
            out = self.stdout.strip()
            suffix = f" stdout={_truncate(out, 160)!r}" if out else ""
            return f"PASS ({self.duration_ms:.0f}ms){suffix}"
        if self.timed_out:
            return f"TIMEOUT ({self.duration_ms:.0f}ms): execution exceeded sandbox wall limit"
        detail = self.error_summary or self.stderr.strip() or self.stdout.strip() or f"exit_code={self.exit_code}"
        return f"FAIL (exit={self.exit_code}, {self.duration_ms:.0f}ms): {_truncate(detail, max_chars)}"

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "duration_ms": round(self.duration_ms, 2),
            "kind": self.kind,
            "error_summary": self.error_summary,
        }


@dataclass(frozen=True)
class CandidateMatrixScore:
    """Verification matrix summary for one peer candidate."""

    peer_index: int
    passes_public_tests: bool
    other_peer_tests_passed: int
    other_peer_tests_total: int
    own_tests_passed: int
    own_tests_total: int
    code_lines: int
    failure_summaries: tuple[str, ...] = field(default_factory=tuple)
    executions_run: int = 0
    executions_timed_out: int = 0
    budget_exhausted: bool = False
    test_pass_signature: tuple[bool, ...] = field(default_factory=tuple)

    @property
    def total_verified_score(self) -> tuple[int, int, int, int]:
        return (
            1 if self.passes_public_tests else 0,
            self.other_peer_tests_passed,
            self.own_tests_passed,
            -self.code_lines,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "peer_index": self.peer_index,
            "passes_public_tests": self.passes_public_tests,
            "other_peer_tests_passed": self.other_peer_tests_passed,
            "other_peer_tests_total": self.other_peer_tests_total,
            "own_tests_passed": self.own_tests_passed,
            "own_tests_total": self.own_tests_total,
            "code_lines": self.code_lines,
            "failure_summaries": list(self.failure_summaries),
            "executions_run": self.executions_run,
            "executions_timed_out": self.executions_timed_out,
            "budget_exhausted": self.budget_exhausted,
            "test_pass_signature": list(self.test_pass_signature),
        }


def _summarize_error(res: SandboxResult) -> str:
    if res.timed_out:
        return "Sandbox execution timed out"
    if res.exit_code == 0:
        return ""
    lines = [ln.strip() for ln in (res.stderr or "").splitlines() if ln.strip()]
    if lines:
        return _truncate(lines[-1], 300)
    return f"Non-zero exit code ({res.exit_code})"


_LCB_FUNC_HARNESS_MARKER = "# --- LiveCodeBench functional test harness ---"
_LCB_PREAMBLE_FOR_SANDBOX = (
    "import sys\n"
    "sys.setrecursionlimit(10**6)\n"
    "from typing import *\n"
    "import collections\n"
    "from collections import Counter, defaultdict, deque, OrderedDict\n"
    "import math\n"
    "from math import gcd, lcm, sqrt, inf, ceil, floor, comb, perm, factorial\n"
    "import itertools\n"
    "from itertools import accumulate, combinations, permutations, product, groupby\n"
    "import heapq\n"
    "from heapq import heappush, heappop, heapify\n"
    "import bisect\n"
    "from bisect import bisect_left, bisect_right, insort\n"
    "import functools\n"
    "from functools import lru_cache, cache, reduce, cmp_to_key\n"
    "import re\n"
    "import string\n"
    "from string import ascii_lowercase, ascii_uppercase\n"
)
_FUTURE_IMPORT_LINE_RE = re.compile(r"^\s*from\s+__future__\s+import\b")


def _prepend_preamble_preserving_future(code: str, preamble: str) -> str:
    """Prepend `preamble` while keeping any `from __future__ import ...` lines at the top."""
    src = code or ""
    if not src.strip():
        return preamble
    future_lines: list[str] = []
    body_lines: list[str] = []
    in_future_parens = False
    for line in src.splitlines():
        if in_future_parens:
            future_lines.append(line)
            if ")" in line:
                in_future_parens = False
            continue
        if _FUTURE_IMPORT_LINE_RE.match(line):
            future_lines.append(line)
            if "(" in line and ")" not in line:
                in_future_parens = True
            continue
        body_lines.append(line)
    parts: list[str] = []
    if future_lines:
        parts.append("\n".join(future_lines))
    parts.append(preamble.rstrip("\n"))
    parts.append("\n".join(body_lines))
    return "\n".join(parts) + "\n"


def verify_code_candidate(
    solution_code: str,
    test_code: str = "",
    *,
    timeout_s: float = 6.0,
    max_output_chars: int = 1600,
    max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
    isolation: str | None = None,
    kind: str = "code",
    stdin_data: bytes | str | None = None,
) -> VerificationOutcome:
    """Execute `solution_code` + optional `test_code` in an isolated bounded Python sandbox."""
    if not (solution_code or "").strip() and not (test_code or "").strip():
        return VerificationOutcome(
            passed=False,
            exit_code=1,
            timed_out=False,
            duration_ms=0.0,
            stdout="",
            stderr="Empty code snippet",
            kind=kind,
            error_summary="Empty code snippet",
        )
    eff_solution = solution_code
    if _LCB_FUNC_HARNESS_MARKER in (test_code or "") and "sys.setrecursionlimit(10**6)" not in (eff_solution or ""):
        eff_solution = _prepend_preamble_preserving_future(eff_solution, _LCB_PREAMBLE_FOR_SANDBOX)
    res = run_python_snippet(
        solution_code=eff_solution,
        test_code=test_code,
        timeout_s=timeout_s,
        max_output_bytes=max_output_bytes,
        isolation=isolation,
        stdin_data=stdin_data,
    )
    passed = (not res.timed_out) and (res.exit_code == 0)
    return VerificationOutcome(
        passed=passed,
        exit_code=res.exit_code,
        timed_out=res.timed_out,
        duration_ms=res.duration_ms,
        stdout=_truncate(res.stdout, max_output_chars),
        stderr=_truncate(res.stderr, max_output_chars),
        kind=kind,
        error_summary="" if passed else _summarize_error(res),
    )


def verify_math_script(
    script_code: str,
    *,
    timeout_s: float = 5.0,
    max_output_chars: int = 1200,
    max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
    isolation: str | None = None,
) -> VerificationOutcome:
    """Run a peer-authored math / symbolic Python check (uses SymPy if installed, else stdlib)."""
    prelude = (
        "import math, fractions, decimal, itertools\n"
        "try:\n"
        "    import sympy as sp\n"
        "except Exception:\n"
        "    sp = None\n"
    )
    return verify_code_candidate(
        solution_code=prelude,
        test_code=script_code,
        timeout_s=timeout_s,
        max_output_chars=max_output_chars,
        max_output_bytes=max_output_bytes,
        isolation=isolation,
        kind="math",
    )


_VERIFIED_ANSWER_RE = re.compile(r"(?im)^\s*VERIFIED_ANSWER\s*:\s*(.+?)\s*$")


def math_script_substantiates_answer(
    script_code: str,
    outcome: VerificationOutcome,
    expected_answer: str,
) -> bool:
    """Return True only if a passing math script substantively checks `expected_answer`.

    Rejects vacuous exit-0 scripts such as `print('ok')`, `pass`, `assert True`, or
    scripts emitting a conflicting `VERIFIED_ANSWER:` marker.
    """
    if not outcome.passed:
        return False
    exp_raw = (expected_answer or "").strip()
    if not exp_raw:
        return False

    def _norm_simple(val: str) -> str:
        s = re.sub(r"\s+", " ", (val or "").strip().strip("$`").rstrip("."))
        if re.fullmatch(r"[+-]?\d+\.0+", s):
            s = s.split(".", 1)[0]
        return s

    exp_norm = _norm_simple(exp_raw)
    markers = _VERIFIED_ANSWER_RE.findall(outcome.stdout or "")
    if markers:
        return _norm_simple(markers[-1]) == exp_norm

    try:
        tree = ast.parse(script_code or "")
    except SyntaxError:
        return False

    asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    if not asserts:
        return False
    # Accept a non-trivial assert that directly compares against the expected answer.
    for node in asserts:
        test = node.test
        if isinstance(test, ast.Constant):
            continue
        if isinstance(test, ast.Compare):
            rhs_texts: list[str] = []
            for comp in [test.left, *test.comparators]:
                if isinstance(comp, ast.Constant) and not isinstance(comp.value, bool):
                    rhs_texts.append(_norm_simple(str(comp.value)))
                elif isinstance(comp, ast.UnaryOp) and isinstance(comp.operand, ast.Constant):
                    sign = "-" if isinstance(comp.op, ast.USub) else ""
                    rhs_texts.append(_norm_simple(f"{sign}{comp.operand.value}"))
            if exp_norm in rhs_texts:
                return True
    return False


def deduplicate_peer_tests(
    peer_tests_by_author: Mapping[int, Sequence[str]],
    *,
    max_tests_per_peer: int = _DEFAULT_MAX_TESTS_PER_PEER,
) -> list[tuple[int, str]]:
    """Deduplicate non-empty peer test snippets with a hard per-peer cap."""
    seen_hashes: set[str] = set()
    deduped: list[tuple[int, str]] = []
    cap = max(0, int(max_tests_per_peer))
    for author_idx in sorted(peer_tests_by_author.keys()):
        added_for_author = 0
        for raw_test in peer_tests_by_author[author_idx]:
            if cap > 0 and added_for_author >= cap:
                break
            cleaned = (raw_test or "").strip()
            if not cleaned:
                continue
            digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            deduped.append((author_idx, cleaned))
            added_for_author += 1
    return deduped


def run_adversarial_test_matrix(
    candidates_code: Sequence[str],
    peer_tests_by_author: Mapping[int, Sequence[str]],
    *,
    public_smoke_test: str = "",
    timeout_s: float = 6.0,
    max_tests_per_peer: int = _DEFAULT_MAX_TESTS_PER_PEER,
    max_total_wall_s: float = _DEFAULT_MAX_MATRIX_WALL_S,
    isolation: str | None = None,
) -> list[CandidateMatrixScore]:
    """Evaluate every peer's code against public smoke tests + bounded deduplicated peer tests.

    Distinguishes `other_peer_tests_passed` from `own_tests_passed` so a peer
    cannot inflate its own score with trivial self-authored assertions, and
    enforces both `max_tests_per_peer` and `max_total_wall_s` caps to block DoS.
    """
    deduped_tests = deduplicate_peer_tests(
        peer_tests_by_author,
        max_tests_per_peer=max_tests_per_peer,
    )
    deadline = time.monotonic() + max(0.1, float(max_total_wall_s))
    scores: list[CandidateMatrixScore] = []

    for peer_idx, code in enumerate(candidates_code):
        code_clean = (code or "").strip()
        code_lines = len([ln for ln in code_clean.splitlines() if ln.strip()]) if code_clean else 10_000
        failures: list[str] = []
        exec_run = 0
        exec_timed_out = 0
        budget_exhausted = False
        pass_sig: list[bool] = []

        if not code_clean:
            scores.append(
                CandidateMatrixScore(
                    peer_index=peer_idx,
                    passes_public_tests=False,
                    other_peer_tests_passed=0,
                    other_peer_tests_total=sum(1 for a, _ in deduped_tests if a != peer_idx),
                    own_tests_passed=0,
                    own_tests_total=sum(1 for a, _ in deduped_tests if a == peer_idx),
                    code_lines=code_lines,
                    failure_summaries=("No executable Python code block found",),
                    executions_run=0,
                    executions_timed_out=0,
                    budget_exhausted=False,
                    test_pass_signature=tuple([False] * (1 + len(deduped_tests))),
                )
            )
            continue

        rem_s = deadline - time.monotonic()
        if rem_s <= 0.05:
            budget_exhausted = True
            passes_public = False
            pass_sig.append(False)
            failures.append("[budget] Matrix wall-clock budget exhausted before public check")
        elif (public_smoke_test or "").strip():
            pub_outcome = verify_code_candidate(
                code_clean,
                public_smoke_test,
                timeout_s=min(timeout_s, rem_s),
                isolation=isolation,
                kind="public_smoke",
            )
            exec_run += 1
            if pub_outcome.timed_out:
                exec_timed_out += 1
            passes_public = pub_outcome.passed
            pass_sig.append(passes_public)
            if not pub_outcome.passed:
                failures.append(f"[public_smoke] {pub_outcome.to_compact_feedback(max_chars=240)}")
        else:
            # Verify at least clean syntax/import execution when no public smoke test exists.
            syntax_outcome = verify_code_candidate(
                code_clean,
                "",
                timeout_s=min(timeout_s, rem_s),
                isolation=isolation,
                kind="syntax_exec",
            )
            exec_run += 1
            if syntax_outcome.timed_out:
                exec_timed_out += 1
            passes_public = syntax_outcome.passed
            pass_sig.append(passes_public)
            if not syntax_outcome.passed:
                failures.append(f"[module_exec] {syntax_outcome.to_compact_feedback(max_chars=240)}")

        other_passed = 0
        other_total = 0
        own_passed = 0
        own_total = 0
        for test_idx, (author_idx, test_snippet) in enumerate(deduped_tests):
            rem_s = deadline - time.monotonic()
            if rem_s <= 0.05:
                budget_exhausted = True
                if author_idx == peer_idx:
                    own_total += 1
                else:
                    other_total += 1
                pass_sig.append(False)
                failures.append(f"[budget] Skipped test_{test_idx}: matrix wall-clock budget exhausted")
                continue

            outcome = verify_code_candidate(
                code_clean,
                test_snippet,
                timeout_s=min(timeout_s, rem_s),
                isolation=isolation,
                kind="peer_test",
            )
            exec_run += 1
            if outcome.timed_out:
                exec_timed_out += 1
            pass_sig.append(outcome.passed)
            if author_idx == peer_idx:
                own_total += 1
                if outcome.passed:
                    own_passed += 1
                else:
                    failures.append(f"[own_test_{test_idx}] {outcome.to_compact_feedback(max_chars=240)}")
            else:
                other_total += 1
                if outcome.passed:
                    other_passed += 1
                else:
                    failures.append(f"[peer_test_{test_idx}] {outcome.to_compact_feedback(max_chars=240)}")

        scores.append(
            CandidateMatrixScore(
                peer_index=peer_idx,
                passes_public_tests=passes_public,
                other_peer_tests_passed=other_passed,
                other_peer_tests_total=other_total,
                own_tests_passed=own_passed,
                own_tests_total=own_total,
                code_lines=code_lines,
                failure_summaries=tuple(failures[:6]),
                executions_run=exec_run,
                executions_timed_out=exec_timed_out,
                budget_exhausted=budget_exhausted,
                test_pass_signature=tuple(pass_sig),
            )
        )

    return scores
