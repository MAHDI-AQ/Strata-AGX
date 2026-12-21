"""Bounded Python / symbolic verification sandbox for peer teamwork.

Anti-cheat boundary:
- Runs ONLY public smoke tests (if provided in the problem statement) and
  peer-authored adversarial checks or math verification scripts.
- NEVER receives or executes hidden ground-truth benchmark tests.
- Reuses process-group-isolated subprocess cleanup so timed-out child trees
  are killed cleanly on both Windows and POSIX without affecting the host.
"""
from __future__ import annotations

import hashlib
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

_TERMINAL_ROOT = Path(__file__).resolve().parents[3]
if str(_TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_ROOT))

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

    def _kill_child_tree_fallback(proc: subprocess.Popen[bytes]) -> None:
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
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    proc.kill()
            except OSError:
                proc.kill()

    def run_python_snippet(  # type: ignore[no-redef]
        solution_code: str,
        test_code: str = "",
        *,
        python_exe: str | None = None,
        timeout_s: float = 15.0,
    ) -> SandboxResult:
        if timeout_s <= 0.0 or timeout_s > 600.0:
            raise ValueError(f"timeout_s must be in (0, 600], got {timeout_s}")
        combined = solution_code if not test_code else f"{solution_code}\n\n{test_code}\n"
        exe = python_exe or sys.executable
        with tempfile.TemporaryDirectory(prefix="teamwork_sbx_") as tmpdir:
            script = Path(tmpdir) / "solution.py"
            script.write_text(combined, encoding="utf-8")
            popen_kwargs: dict = {}
            if os.name == "nt":
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            else:
                popen_kwargs["start_new_session"] = True
            t0 = time.monotonic()
            proc = subprocess.Popen(
                [exe, "-I", str(script)],
                cwd=tmpdir,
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
                _kill_child_tree_fallback(proc)
                try:
                    out_b, err_b = proc.communicate(timeout=3.0)
                except Exception:
                    out_b, err_b = b"", b""
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return SandboxResult(
                exit_code=None if timed_out else proc.returncode,
                timed_out=timed_out,
                duration_ms=elapsed_ms,
                stdout=(out_b or b"").decode("utf-8", errors="replace"),
                stderr=(err_b or b"").decode("utf-8", errors="replace"),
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


def verify_code_candidate(
    solution_code: str,
    test_code: str = "",
    *,
    timeout_s: float = 6.0,
    max_output_chars: int = 1600,
    kind: str = "code",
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
    res = run_python_snippet(
        solution_code=solution_code,
        test_code=test_code,
        timeout_s=timeout_s,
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
        kind="math",
    )


def deduplicate_peer_tests(
    peer_tests_by_author: Mapping[int, Sequence[str]],
) -> list[tuple[int, str]]:
    """Deduplicate non-empty peer test snippets while preserving author attribution."""
    seen_hashes: set[str] = set()
    deduped: list[tuple[int, str]] = []
    for author_idx in sorted(peer_tests_by_author.keys()):
        for raw_test in peer_tests_by_author[author_idx]:
            cleaned = (raw_test or "").strip()
            if not cleaned:
                continue
            digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            deduped.append((author_idx, cleaned))
    return deduped


def run_adversarial_test_matrix(
    candidates_code: Sequence[str],
    peer_tests_by_author: Mapping[int, Sequence[str]],
    *,
    public_smoke_test: str = "",
    timeout_s: float = 6.0,
) -> list[CandidateMatrixScore]:
    """Evaluate every peer's code against public smoke tests + deduplicated peer tests.

    Distinguishes `other_peer_tests_passed` from `own_tests_passed` so a peer
    cannot inflate its own score with trivial self-authored assertions.
    """
    deduped_tests = deduplicate_peer_tests(peer_tests_by_author)
    scores: list[CandidateMatrixScore] = []

    for peer_idx, code in enumerate(candidates_code):
        code_clean = (code or "").strip()
        code_lines = len([ln for ln in code_clean.splitlines() if ln.strip()]) if code_clean else 10_000
        failures: list[str] = []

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
                )
            )
            continue

        if (public_smoke_test or "").strip():
            pub_outcome = verify_code_candidate(
                code_clean,
                public_smoke_test,
                timeout_s=timeout_s,
                kind="public_smoke",
            )
            passes_public = pub_outcome.passed
            if not pub_outcome.passed:
                failures.append(f"[public_smoke] {pub_outcome.to_compact_feedback(max_chars=240)}")
        else:
            # Verify at least clean syntax/import execution when no public smoke test exists.
            syntax_outcome = verify_code_candidate(
                code_clean,
                "",
                timeout_s=timeout_s,
                kind="syntax_exec",
            )
            passes_public = syntax_outcome.passed
            if not syntax_outcome.passed:
                failures.append(f"[module_exec] {syntax_outcome.to_compact_feedback(max_chars=240)}")

        other_passed = 0
        other_total = 0
        own_passed = 0
        own_total = 0
        for test_idx, (author_idx, test_snippet) in enumerate(deduped_tests):
            outcome = verify_code_candidate(
                code_clean,
                test_snippet,
                timeout_s=timeout_s,
                kind="peer_test",
            )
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
            )
        )

    return scores
