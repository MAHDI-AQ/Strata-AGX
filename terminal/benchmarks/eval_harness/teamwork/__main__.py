#!/usr/bin/env python3
"""CLI entrypoint for the 3-Peer Equal-Teamwork Protocol Runner.

Executes the 3-peer equal-teamwork protocol (`blind R1 -> anonymized R2 ->
anti-sycophancy R3 + deterministic zero-judge consensus`, plus `majvote` and
`single` ablations) over any OpenAI-compatible `--base-url` gateway on JSONL
or Parquet benchmark files (AIME 2026, LiveCodeBench, HLE, GPQA, or generic
teamwork JSONL), emitting resumable `TeamworkCaseRecord` JSONL compatible with
`summarize_teamwork.py`.

Discloses `3x` test-time compute explicitly (effective concurrent slots,
output token multiplier, total token multiplier, wall-time multiplier, prefix
cache hit rate, and `R->W` / `W->R` flip audit).
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

_TERMINAL_ROOT = Path(__file__).resolve().parents[3]
if str(_TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_ROOT))

from benchmarks.eval_harness.teamwork.prompts import normalize_answer
from benchmarks.eval_harness.teamwork.protocol import (
    EvaluatorFn,
    TeamworkCase,
    TeamworkCaseRecord,
    TeamworkConfig,
    default_exact_evaluator,
    run_benchmark_teamwork,
)
from benchmarks.eval_harness.teamwork.sandbox import verify_code_candidate
from benchmarks.eval_harness.teamwork.summarize_teamwork import (
    render_markdown_report,
    summarize_records,
)

try:
    from benchmarks.eval_harness.dataset_loader import (
        assert_no_banned_model_identifier,
        load_pinned_task_rows,
    )
except ImportError:  # pragma: no cover - standalone fallback
    _FALLBACK_BANNED = re.compile(r"(claude|anthropic|sonnet|opus|haiku)", re.IGNORECASE)

    def assert_no_banned_model_identifier(model_name: str) -> str:
        cleaned = (model_name or "").strip()
        if not cleaned or _FALLBACK_BANNED.search(cleaned):
            raise ValueError(f"Model identifier rejected by policy: {model_name!r}")
        return cleaned

    load_pinned_task_rows = None  # type: ignore[assignment]


try:
    from benchmarks.serving_eval.agx_stateful_goodput_sweep import validate_gateway_base_url
except ImportError:  # pragma: no cover - standalone fallback
    import urllib.parse

    def validate_gateway_base_url(base_url: str, *, allow_isolated_test_port: bool = False) -> str:
        parsed = urllib.parse.urlsplit((base_url or "").strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid gateway base_url: {base_url!r}")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if port == 8096:
            raise ValueError("Raw engine port 8096 is blocked; route through the serving gateway")
        if port == 18096 and not allow_isolated_test_port:
            raise ValueError("Isolated port 18096 requires allow_isolated_test_port=True")
        return base_url.rstrip("/")


SUITE_DEFAULT_DOMAINS: dict[str, str] = {
    "aime2026": "math",
    "math": "math",
    "livecodebench_fresh": "code",
    "lcb_fresh": "code",
    "livecodebench": "code",
    "code": "code",
    "hle": "general",
    "gpqa": "general",
    "gpqa_diamond": "general",
    "general": "general",
}

SUITE_DISPLAY_NAMES: dict[str, str] = {
    "aime2026": "AIME 2026",
    "livecodebench_fresh": "LiveCodeBench (fresh)",
    "lcb_fresh": "LiveCodeBench (fresh)",
    "livecodebench": "LiveCodeBench",
    "hle": "HLE (text-only)",
    "gpqa": "GPQA Diamond",
    "gpqa_diamond": "GPQA Diamond",
    "general": "General",
    "math": "Math",
    "code": "Code",
}

_MCQ_OPTION_LINE_RE = re.compile(r"(?m)^\s*[Aa][\)\.]\s+")
_SINGLE_LETTER_MCQ_RE = re.compile(r"^[A-Ja-j]$")
_DEF_NAME_RE = re.compile(r"(?m)^\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_FUTURE_IMPORT_LINE_RE = re.compile(r"^\s*from\s+__future__\s+import\b")
_LCB_MAX_SMOKE_CASES = 6
_LCB_STDIN_HARNESS_MARKER = "# --- LiveCodeBench stdin/stdout test harness ---"

LCB_OFFICIAL_PREAMBLE = (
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


def prepend_lcb_preamble(code: str) -> str:
    """Prepend the official LiveCodeBench typing/stdlib preamble while keeping `__future__` imports first."""
    src = code or ""
    if not src.strip():
        return LCB_OFFICIAL_PREAMBLE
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
    parts.append(LCB_OFFICIAL_PREAMBLE.rstrip("\n"))
    parts.append("\n".join(body_lines))
    return "\n".join(parts) + "\n"


def _normalize_lcb_stdout(text: str) -> str:
    return "\n".join(ln.rstrip() for ln in (text or "").strip().splitlines())


def load_env_file(env_file: str | Path) -> dict[str, str]:
    """Parse a simple `KEY=VALUE` env file without echoing secret values."""
    path = Path(env_file)
    if not path.is_file():
        raise FileNotFoundError(f"Env file does not exist: {path}")
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def resolve_api_key(
    *,
    explicit_key: str = "",
    api_key_env: str = "OPENAI_API_KEY",
    env_file: str | Path | None = None,
) -> str:
    """Resolve gateway bearer token strictly from env-file / environment / explicit arg."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    if env_file is not None:
        env_map = load_env_file(env_file)
        candidate = env_map.get(api_key_env) or env_map.get("OPENAI_API_KEY") or env_map.get("GPUSTACK_API_KEY") or ""
        if candidate.strip():
            return candidate.strip()
    return (os.environ.get(api_key_env) or "").strip()


def _first_present_str(row: Mapping[str, Any], keys: Sequence[str]) -> str:
    """Return the first non-None, non-empty string representation (preserves `0`)."""
    for key in keys:
        if key in row and row[key] is not None:
            val = str(row[key]).strip()
            if val != "":
                return val
    return ""


def _format_gpqa_choices(row: Mapping[str, Any]) -> str:
    """Format MCQ options when a GPQA-style row includes separate choice fields."""
    if isinstance(row.get("options"), list) and row["options"]:
        opts = row["options"]
        labels = "ABCDEFGHIJ"
        lines = [f"{labels[i] if i < len(labels) else i + 1}) {opt}" for i, opt in enumerate(opts)]
        return "\n".join(lines)
    if isinstance(row.get("choices"), Mapping):
        return "\n".join(f"{k}) {v}" for k, v in row["choices"].items())
    return ""


def parse_lcb_public_test_cases(raw_tc: Any) -> list[dict[str, Any]]:
    """Parse LiveCodeBench `public_test_cases` JSON string or list of dicts."""
    if raw_tc is None:
        return []
    parsed: Any = raw_tc
    if isinstance(raw_tc, str):
        stripped = raw_tc.strip()
        if not stripped:
            return []
        if not stripped.startswith("["):
            return []
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return []
    if not isinstance(parsed, list):
        return []
    valid: list[dict[str, Any]] = []
    for item in parsed:
        if isinstance(item, Mapping) and "input" in item and "output" in item:
            valid.append(
                {
                    "input": str(item.get("input", "")),
                    "output": str(item.get("output", "")),
                    "testtype": str(item.get("testtype") or "stdin").strip().lower(),
                }
            )
    return valid


def _infer_functional_entrypoint(starter_code: str, metadata: Mapping[str, Any]) -> str:
    fn = str(metadata.get("func_name") or "").strip()
    if fn:
        return fn
    if starter_code:
        # Prefer `class Solution:` method if present, else first top-level `def`.
        m_sol = re.search(r"class\s+Solution\b.*?\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", starter_code, re.DOTALL)
        if m_sol:
            return m_sol.group(1)
        for match in _DEF_NAME_RE.finditer(starter_code):
            name = match.group(1)
            if name != "Solution":
                return name
    return ""


def _parse_literal_or_json(text: str) -> Any:
    stripped = (text or "").strip()
    try:
        return json.loads(stripped)
    except Exception:
        pass
    try:
        return ast.literal_eval(stripped)
    except Exception:
        return stripped


def build_lcb_smoke_test_script(
    test_cases: Sequence[Mapping[str, Any]],
    *,
    starter_code: str = "",
    metadata: Mapping[str, Any] | None = None,
    max_cases: int = _LCB_MAX_SMOKE_CASES,
) -> str:
    """Compile structured LiveCodeBench `stdin`/`functional` test cases into runnable Python asserts.

    The returned script runs cleanly inside `sandbox.py` (which uses `stdin=DEVNULL`
    and executes `solution_code + "\\n\\n" + public_smoke_test`).
    """
    cases = list(test_cases)[: max(1, int(max_cases))]
    if not cases:
        return ""
    meta = metadata or {}
    has_functional = any(str(c.get("testtype") or "stdin").lower() == "functional" for c in cases)
    if has_functional:
        entry = _infer_functional_entrypoint(starter_code, meta)
        encoded = json.dumps(
            [
                {
                    "input": str(c.get("input", "")),
                    "output": str(c.get("output", "")),
                }
                for c in cases
            ],
            ensure_ascii=True,
        )
        return (
            "\n# --- LiveCodeBench functional test harness ---\n"
            "import ast as _agx_ast, json as _agx_json\n"
            f"_AGX_CASES = _agx_json.loads({encoded!r})\n"
            f"_AGX_ENTRY = {entry!r}\n"
            "def _agx_parse(_s):\n"
            "    _s = _s.strip()\n"
            "    for _fn in (_agx_json.loads, _agx_ast.literal_eval):\n"
            "        try:\n"
            "            return _fn(_s)\n"
            "        except Exception:\n"
            "            pass\n"
            "    return _s\n"
            "if 'Solution' in globals() and hasattr(globals()['Solution'], _AGX_ENTRY):\n"
            "    _agx_fn = getattr(globals()['Solution'](), _AGX_ENTRY)\n"
            "elif _AGX_ENTRY and _AGX_ENTRY in globals():\n"
            "    _agx_fn = globals()[_AGX_ENTRY]\n"
            "else:\n"
            "    raise AssertionError(f'Missing entrypoint {_AGX_ENTRY!r}')\n"
            "for _i, _tc in enumerate(_AGX_CASES):\n"
            "    _args = [_agx_parse(_ln) for _ln in _tc['input'].splitlines() if _ln.strip()]\n"
            "    _exp = _agx_parse(_tc['output'])\n"
            "    _got = _agx_fn(*_args)\n"
            "    assert _got == _exp, f'Case {_i} mismatch: got {_got!r}, expected {_exp!r}'\n"
        )

    # Pure stdin/stdout mode: execute the candidate script in a real subprocess with
    # `input=tc_in.encode("utf-8")` (`stdin=PIPE`) so `sys.stdin.buffer.read()` works natively.
    encoded = json.dumps(
        [
            {
                "input": str(c.get("input", "")),
                "output": str(c.get("output", "")),
            }
            for c in cases
        ],
        ensure_ascii=True,
    )
    return (
        f"\n{_LCB_STDIN_HARNESS_MARKER}\n"
        "import io as _agx_io, json as _agx_json, os as _agx_os, subprocess as _agx_sp, sys as _agx_sys, tempfile as _agx_tf, contextlib as _agx_ctx\n"
        f"_AGX_CASES = _agx_json.loads({encoded!r})\n"
        f"_AGX_MARKER = {_LCB_STDIN_HARNESS_MARKER!r}\n"
        "def _agx_norm_out(_s):\n"
        "    return '\\n'.join(_ln.rstrip() for _ln in _s.strip().splitlines())\n"
        "_agx_cand_src = ''\n"
        "_agx_file = globals().get('__file__')\n"
        "if isinstance(_agx_file, str) and _agx_os.path.isfile(_agx_file):\n"
        "    with open(_agx_file, 'r', encoding='utf-8') as _fh:\n"
        "        _agx_full = _fh.read()\n"
        "    if _AGX_MARKER in _agx_full:\n"
        "        _agx_cand_src = _agx_full.split(_AGX_MARKER, 1)[0]\n"
        "if _agx_cand_src.strip():\n"
        "    with _agx_tf.TemporaryDirectory(prefix='agx_lcb_smoke_') as _agx_td:\n"
        "        _agx_cand = _agx_os.path.join(_agx_td, 'cand.py')\n"
        "        with open(_agx_cand, 'w', encoding='utf-8') as _fh:\n"
        "            _fh.write(_agx_cand_src)\n"
        "        for _i, _tc in enumerate(_AGX_CASES):\n"
        "            _in_b = _tc['input'].encode('utf-8')\n"
        "            _exp = _agx_norm_out(_tc['output'])\n"
        "            try:\n"
        "                _p = _agx_sp.run([_agx_sys.executable, '-I', _agx_cand], input=_in_b, stdout=_agx_sp.PIPE, stderr=_agx_sp.PIPE, timeout=5.0)\n"
        "                _err_s = _p.stderr.decode('utf-8', errors='replace')[-240:]\n"
        "                assert _p.returncode == 0, f'Case {_i} exited {_p.returncode}: {_err_s}'\n"
        "                _got = _agx_norm_out(_p.stdout.decode('utf-8', errors='replace'))\n"
        "                if not _got and _exp:\n"
        "                    _p2 = _agx_sp.run([_agx_sys.executable, '-I', '-c', \"import runpy, sys; ns = runpy.run_path(sys.argv[1], run_name='__main__'); fn = ns.get('main') or ns.get('solve'); fn() if callable(fn) else None\", _agx_cand], input=_in_b, stdout=_agx_sp.PIPE, stderr=_agx_sp.PIPE, timeout=5.0)\n"
        "                    _err_s2 = _p2.stderr.decode('utf-8', errors='replace')[-240:]\n"
        "                    assert _p2.returncode == 0, f'Case {_i} exited {_p2.returncode}: {_err_s2}'\n"
        "                    _got = _agx_norm_out(_p2.stdout.decode('utf-8', errors='replace'))\n"
        "            except OSError:\n"
        "                _agx_entry = globals().get('main') or globals().get('solve')\n"
        "                if not callable(_agx_entry):\n"
        "                    raise\n"
        "                _old_in = _agx_sys.stdin\n"
        "                _buf = _agx_io.StringIO()\n"
        "                try:\n"
        "                    _agx_sys.stdin = _agx_io.TextIOWrapper(_agx_io.BytesIO(_in_b), encoding='utf-8')\n"
        "                    with _agx_ctx.redirect_stdout(_buf):\n"
        "                        _agx_entry()\n"
        "                finally:\n"
        "                    _agx_sys.stdin = _old_in\n"
        "                _got = _agx_norm_out(_buf.getvalue())\n"
        "            assert _got == _exp, f'Case {_i} mismatch: got {_got!r}, expected {_exp!r}'\n"
        "else:\n"
        "    _agx_entry = globals().get('main') or globals().get('solve')\n"
        "    if callable(_agx_entry):\n"
        "        for _i, _tc in enumerate(_AGX_CASES):\n"
        "            _old_in = _agx_sys.stdin\n"
        "            _buf = _agx_io.StringIO()\n"
        "            try:\n"
        "                _agx_sys.stdin = _agx_io.TextIOWrapper(_agx_io.BytesIO(_tc['input'].encode('utf-8')), encoding='utf-8')\n"
        "                with _agx_ctx.redirect_stdout(_buf):\n"
        "                    _agx_entry()\n"
        "            finally:\n"
        "                _agx_sys.stdin = _old_in\n"
        "            _got = _agx_norm_out(_buf.getvalue())\n"
        "            _exp = _agx_norm_out(_tc['output'])\n"
        "            assert _got == _exp, f'Case {_i} mismatch: got {_got!r}, expected {_exp!r}'\n"
    )


def _build_lcb_evaluator_script(
    code: str,
    test_cases: Sequence[Mapping[str, Any]],
    *,
    starter_code: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Build a standalone grading script with official LCB preamble and real subprocess stdin."""
    cases = list(test_cases)
    prepared_code = prepend_lcb_preamble(code)
    has_functional = any(str(c.get("testtype") or "stdin").lower() == "functional" for c in cases)
    if has_functional:
        return prepared_code + "\n\n" + build_lcb_smoke_test_script(
            cases,
            starter_code=starter_code,
            metadata=metadata,
            max_cases=len(cases),
        )
    encoded_cases = json.dumps(
        [{"input": str(c.get("input", "")), "output": str(c.get("output", ""))} for c in cases],
        ensure_ascii=True,
    )
    return (
        "import json, os, subprocess, sys, tempfile\n"
        f"_SRC = {prepared_code!r}\n"
        f"_CASES = json.loads({encoded_cases!r})\n"
        "def _norm(s):\n"
        "    return '\\n'.join(ln.rstrip() for ln in s.strip().splitlines())\n"
        "with tempfile.TemporaryDirectory(prefix='agx_lcb_eval_') as _td:\n"
        "    _cand = os.path.join(_td, 'cand.py')\n"
        "    with open(_cand, 'w', encoding='utf-8') as _fh:\n"
        "        _fh.write(_SRC)\n"
        "    for _i, _tc in enumerate(_CASES):\n"
        "        _in_b = _tc['input'].encode('utf-8')\n"
        "        _exp = _norm(_tc['output'])\n"
        "        _p = subprocess.run([sys.executable, '-I', _cand], input=_in_b, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5.0)\n"
        "        _err_s = _p.stderr.decode('utf-8', errors='replace')[-240:]\n"
        "        assert _p.returncode == 0, f'Case {_i} exited {_p.returncode}: {_err_s}'\n"
        "        _got = _norm(_p.stdout.decode('utf-8', errors='replace'))\n"
        "        if not _got and _exp:\n"
        "            _p2 = subprocess.run([sys.executable, '-I', '-c', \"import runpy, sys; ns = runpy.run_path(sys.argv[1], run_name='__main__'); fn = ns.get('main') or ns.get('solve'); fn() if callable(fn) else None\", _cand], input=_in_b, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5.0)\n"
        "            _err_s2 = _p2.stderr.decode('utf-8', errors='replace')[-240:]\n"
        "            assert _p2.returncode == 0, f'Case {_i} exited {_p2.returncode}: {_err_s2}'\n"
        "            _got = _norm(_p2.stdout.decode('utf-8', errors='replace'))\n"
        "        assert _got == _exp, f'Case {_i} mismatch: got {_got!r}, expected {_exp!r}'\n"
    )


def evaluate_lcb_case(
    case: TeamworkCase,
    answer: str,
    code: str = "",
    *,
    timeout_s: float = 6.0,
) -> bool:
    """Execute structured LiveCodeBench `stdin`/`functional` test cases for post-hoc grading."""
    candidate_code = (code or "").strip() or (answer or "").strip()
    if not candidate_code:
        return False
    test_cases = case.metadata.get("lcb_test_cases")
    if not isinstance(test_cases, list) or not test_cases:
        return False
    starter = str(case.metadata.get("starter_code") or "")
    prepared_code = prepend_lcb_preamble(candidate_code)
    has_functional = any(str(c.get("testtype") or "stdin").lower() == "functional" for c in test_cases)
    if has_functional:
        smoke = build_lcb_smoke_test_script(
            test_cases,
            starter_code=starter,
            metadata=case.metadata,
            max_cases=len(test_cases),
        )
        res = verify_code_candidate(prepared_code, smoke, timeout_s=timeout_s, kind="lcb_eval")
        return bool(res.passed)
    # Stdin/stdout mode: run each case directly in an isolated sandbox subprocess with real
    # `stdin=PIPE` bytes so `sys.stdin.buffer.read()` works natively without nested forks.
    auto_entry_footer = (
        "\n_agx_fn = globals().get('main') or globals().get('solve')\n"
        "if callable(_agx_fn):\n"
        "    _agx_fn()\n"
    )
    for tc in test_cases:
        tc_in = str(tc.get("input", ""))
        tc_out = _normalize_lcb_stdout(str(tc.get("output", "")))
        res = verify_code_candidate(
            prepared_code,
            "",
            timeout_s=timeout_s,
            kind="lcb_eval",
            stdin_data=tc_in.encode("utf-8"),
        )
        if not res.passed:
            return False
        got = _normalize_lcb_stdout(res.stdout)
        if not got and tc_out:
            res2 = verify_code_candidate(
                prepared_code,
                auto_entry_footer,
                timeout_s=timeout_s,
                kind="lcb_eval",
                stdin_data=tc_in.encode("utf-8"),
            )
            if not res2.passed:
                return False
            got = _normalize_lcb_stdout(res2.stdout)
        if got != tc_out:
            return False
    return True


def build_default_evaluator(*, sandbox_timeout_s: float = 6.0) -> EvaluatorFn:
    """Build post-hoc evaluator handling LCB structured tests and case-insensitive MCQ targets."""

    def _eval(case: TeamworkCase, answer: str, code: str = "") -> bool:
        if isinstance(case.metadata.get("lcb_test_cases"), list) and case.metadata["lcb_test_cases"]:
            return evaluate_lcb_case(case, answer, code, timeout_s=sandbox_timeout_s)
        target = (case.target or "").strip()
        if not target:
            return False
        cand = (answer or "").strip() or (code or "").strip()
        if _SINGLE_LETTER_MCQ_RE.match(target):
            norm_cand = normalize_answer(cand).upper()
            norm_tgt = normalize_answer(target).upper()
            return norm_cand == norm_tgt
        return default_exact_evaluator(case, answer, code)

    return _eval


def _build_public_smoke_test(row: Mapping[str, Any], metadata: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    raw = row.get("public_smoke_test")
    if isinstance(raw, str) and raw.strip():
        return raw.strip(), []
    raw_tc = row.get("test_cases") if row.get("test_cases") is not None else row.get("public_test_cases")
    lcb_cases = parse_lcb_public_test_cases(raw_tc)
    if lcb_cases:
        starter = str(row.get("starter_code") or "")
        # Stdin top-level scripts cannot run safely with `stdin=DEVNULL` in sandbox append mode,
        # so only emit in-process smoke script when functional OR `def main`/`def solve` is viable.
        script = build_lcb_smoke_test_script(lcb_cases, starter_code=starter, metadata=metadata)
        return script, lcb_cases
    if isinstance(raw_tc, str) and raw_tc.strip() and not raw_tc.strip().startswith("["):
        return raw_tc.strip(), []
    return "", []


def _infer_row_domain(row: Mapping[str, Any], default_domain: str) -> str:
    if default_domain in ("code", "math", "general"):
        return default_domain
    explicit = str(row.get("domain") or "").strip().lower()
    if explicit in ("code", "math", "general"):
        return explicit
    if row.get("question_content") or row.get("public_test_cases") or row.get("test_cases") or row.get("public_smoke_test"):
        return "code"
    if row.get("problem_idx") is not None or ("problem" in row and "question" not in row):
        return "math"
    return "general"


def row_to_teamwork_case(
    row: Mapping[str, Any],
    *,
    index: int,
    default_domain: str = "auto",
) -> TeamworkCase:
    """Convert one benchmark row into an anti-cheat isolated `TeamworkCase`.

    Supports native teamwork JSONL (`case_id`, `prompt`, `target`, `domain`,
    `public_smoke_test`), AIME 2026 (`id`/`problem_idx`, `problem`, `answer`),
    LiveCodeBench (`question_id`, `question_content`, `starter_code`,
    `public_test_cases`), HLE (`id`, `question`, `answer`), and GPQA
    (`record_id`/`question_id`, `question`/`Question`, `answer`/`Correct Answer`).
    """
    case_id = _first_present_str(
        row,
        ("case_id", "id", "question_id", "record_id", "problem_idx", "task_id"),
    ) or f"case-{index:04d}"

    prompt = _first_present_str(
        row,
        ("prompt", "question_content", "problem", "question", "Question"),
    )
    if not prompt:
        raise ValueError(f"Row {case_id!r} is missing a non-empty prompt/question/problem field")

    starter = str(row.get("starter_code") or "").strip()
    if starter and "Starter code:" not in prompt and starter not in prompt:
        prompt = f"{prompt}\n\nStarter code:\n```python\n{starter}\n```"

    choices_block = _format_gpqa_choices(row)
    if choices_block and choices_block not in prompt and not _MCQ_OPTION_LINE_RE.search(prompt):
        prompt = f"{prompt}\n\nChoices:\n{choices_block}"

    raw_target = row.get("target")
    if raw_target is None:
        raw_target = row.get("answer")
    if raw_target is None:
        raw_target = row.get("Correct Answer")
    target = "" if raw_target is None else str(raw_target).strip()

    domain = _infer_row_domain(row, default_domain)

    metadata: dict[str, Any] = {}
    raw_meta = row.get("metadata")
    if isinstance(raw_meta, Mapping):
        # Never carry huge hidden private_test_cases blobs in case metadata.
        metadata.update({k: v for k, v in raw_meta.items() if k != "private_test_cases"})
    elif isinstance(raw_meta, str) and raw_meta.strip():
        try:
            parsed_meta = json.loads(raw_meta)
            if isinstance(parsed_meta, Mapping):
                metadata.update({k: v for k, v in parsed_meta.items() if k != "private_test_cases"})
        except json.JSONDecodeError:
            pass
    for key in ("source", "suite", "contest_date", "difficulty", "category", "platform", "func_name"):
        if key in row and row[key] is not None and key not in metadata:
            metadata[key] = row[key]
    if starter and "starter_code" not in metadata:
        metadata["starter_code"] = starter

    public_smoke_test, lcb_cases = _build_public_smoke_test(row, metadata)
    if lcb_cases:
        metadata["lcb_test_cases"] = lcb_cases

    return TeamworkCase(
        case_id=case_id,
        prompt=prompt,
        domain=domain,
        target=target,
        public_smoke_test=public_smoke_test,
        metadata=metadata,
    )


def _iter_parquet_rows(path: Path) -> list[dict[str, Any]]:
    """Load rows from a `.parquet` file via `pyarrow` or `datasets` when installed."""
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        table = pq.read_table(str(path))
        return table.to_pylist()
    except ImportError:
        pass
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds = load_dataset("parquet", data_files=str(path), split="train")
        return [dict(r) for r in ds]
    except ImportError as exc:
        raise RuntimeError(
            f"Reading Parquet file {path} requires `pyarrow` or `datasets` to be installed."
        ) from exc


def _load_raw_rows(input_path: Path) -> list[dict[str, Any]]:
    if not input_path.exists():
        raise FileNotFoundError(f"Task input path does not exist: {input_path}")
    if input_path.is_dir():
        jsonl_files = sorted(input_path.glob("*.jsonl")) or sorted(input_path.rglob("*.jsonl"))
        if jsonl_files:
            rows: list[dict[str, Any]] = []
            for jf in jsonl_files:
                rows.extend(_load_raw_rows(jf))
            return rows
        parquet_files = sorted(input_path.glob("*.parquet")) or sorted(input_path.rglob("*.parquet"))
        if parquet_files:
            rows = []
            for pf in parquet_files:
                rows.extend(_iter_parquet_rows(pf))
            return rows
        raise FileNotFoundError(f"No .jsonl or .parquet files found under {input_path}")

    if input_path.suffix.lower() == ".parquet":
        return _iter_parquet_rows(input_path)

    rows = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if not isinstance(payload, Mapping):
                raise ValueError(f"{input_path}:{line_no}: expected JSON object per line")
            # Drop bulky unused private blobs immediately during streaming load.
            row_dict = dict(payload)
            row_dict.pop("private_test_cases", None)
            rows.append(row_dict)
    return rows


def load_cases_from_jsonl(
    jsonl_path: str | Path,
    *,
    default_domain: str = "auto",
    limit: int | None = None,
    min_contest_date: str = "",
) -> list[TeamworkCase]:
    """Load `TeamworkCase` items from a JSONL, Parquet, or dataset directory."""
    path = Path(jsonl_path)
    raw_rows = _load_raw_rows(path)
    cutoff = (min_contest_date or "").strip()[:10]
    cases: list[TeamworkCase] = []
    cap = int(limit) if limit is not None and int(limit) > 0 else None
    for row in raw_rows:
        if cutoff:
            cd = str(row.get("contest_date") or "").strip()[:10]
            if not cd or cd < cutoff:
                continue
        cases.append(row_to_teamwork_case(row, index=len(cases), default_domain=default_domain))
        if cap is not None and len(cases) >= cap:
            break
    if not cases:
        raise ValueError(f"No benchmark cases found in {path}")
    return cases


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.eval_harness.teamwork",
        description=(
            "Run the 3-Peer Equal-Teamwork Protocol CLI (blind R1 -> anonymized R2 -> "
            "anti-sycophancy R3 + deterministic consensus) over an OpenAI-compatible gateway."
        ),
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL") or os.environ.get("STRATA_BASE_URL") or "",
        help="OpenAI-compatible serving gateway base URL (e.g. https://gateway.example.com:18443/v1).",
    )
    parser.add_argument("--model", required=True, help="Served model identifier.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input JSONL, Parquet, or cached dataset directory.",
    )
    parser.add_argument(
        "--dataset-key",
        default="",
        help="Optional manifest.lock.json dataset key (used when --input is omitted).",
    )
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional offline dataset cache root.")
    parser.add_argument(
        "--suite",
        default="general",
        choices=tuple(sorted(SUITE_DEFAULT_DOMAINS.keys())),
        help="Benchmark suite tag (sets default domain and display label).",
    )
    parser.add_argument(
        "--min-contest-date",
        default="",
        help="Optional ISO date filter (defaults to 2025-05-01 for livecodebench_fresh/lcb_fresh).",
    )
    parser.add_argument(
        "--domain",
        default="auto",
        choices=("auto", "code", "math", "general"),
        help="Override task domain ('auto' infers from --suite or row fields).",
    )
    parser.add_argument(
        "--mode",
        default="anti_sycophancy",
        choices=("anti_sycophancy", "majvote", "single"),
        help="Execution mode: 3-peer anti_sycophancy, 3-peer majvote ablation, or 1x single baseline.",
    )
    parser.add_argument(
        "--concurrency",
        "--max-concurrent-cases",
        dest="max_concurrent_cases",
        type=int,
        default=7,
        help="Max concurrent cases (7 * 3 peers = 21 active gateway slots on a 24-slot pool).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of cases to run.")
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output resumable TeamworkCaseRecord JSONL path (summarize_teamwork.py compatible).",
    )
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional JSON summary output path.")
    parser.add_argument("--report-md", type=Path, default=None, help="Optional Markdown report output path.")
    parser.add_argument("--benchmark-name", default="", help="Optional benchmark display label override.")
    parser.add_argument("--api-key", default="", help="Bearer API key (prefer --env-file or --api-key-env).")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the gateway bearer token.")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional env file holding OPENAI_API_KEY.")
    parser.add_argument("--ca-cert", type=Path, default=None, help="Optional TLS CA certificate path.")
    parser.add_argument("--request-timeout-s", type=float, default=180.0)
    parser.add_argument("--sandbox-timeout-s", type=float, default=6.0)
    parser.add_argument("--no-sandbox", action="store_true", help="Disable bounded sandbox verification.")
    parser.add_argument("--early-exit-unanimous", action="store_true", help="Short-circuit R2/R3 on unanimous R1.")
    parser.add_argument("--max-tokens-r1", type=int, default=4096)
    parser.add_argument("--max-tokens-r2", type=int, default=1024)
    parser.add_argument("--max-tokens-r3", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default="", help="Optional run identifier prefix for peer session IDs.")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--allow-isolated-test-port", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration, load cases, and emit plan JSON without making HTTP requests.",
    )
    return parser


def build_plan_payload(
    *,
    cases: Sequence[TeamworkCase],
    config: TeamworkConfig,
    output_path: Path,
    benchmark_name: str,
) -> dict[str, Any]:
    """Build dry-run plan JSON with explicit 3x test-time compute slot disclosure."""
    peers_per_case = 1 if config.mode == "single" else config.n_peers
    effective_slots = config.max_concurrent_cases * peers_per_case
    return {
        "schema_version": "agx-teamwork-plan/v1",
        "benchmark": benchmark_name,
        "mode": config.mode,
        "model": config.model,
        "base_url": config.base_url,
        "run_id": config.run_id,
        "n_cases": len(cases),
        "n_peers_per_case": peers_per_case,
        "max_concurrent_cases": config.max_concurrent_cases,
        "effective_concurrent_slots": effective_slots,
        "test_time_compute_disclosure": (
            "1x single-agent baseline"
            if config.mode == "single"
            else "3x equal-peer test-time compute (blind R1 -> anonymized R2 -> R3 consensus)"
            if config.mode == "anti_sycophancy"
            else "3x majority-vote ablation (blind R1 only)"
        ),
        "enable_sandbox_verification": config.enable_sandbox_verification,
        "early_exit_unanimous": config.early_exit_unanimous,
        "peer_lenses": [
            {"index": lens.index, "name": lens.name, "temperature": lens.temperature}
            for lens in config.peer_lenses
        ],
        "output_jsonl": str(output_path),
    }


def _write_summary_outputs(
    records: Sequence[TeamworkCaseRecord],
    *,
    benchmark_name: str,
    model_label: str,
    bootstrap_resamples: int,
    seed: int,
    summary_json: Path | None,
    report_md: Path | None,
) -> dict[str, Any]:
    summary = summarize_records(
        records,
        benchmark_name=benchmark_name,
        model_label=model_label,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if report_md is not None:
        report_md.parent.mkdir(parents=True, exist_ok=True)
        report_md.write_text(render_markdown_report([summary]), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if not (args.base_url or "").strip():
        parser.error("--base-url is required (or set OPENAI_BASE_URL / STRATA_BASE_URL)")
    if args.input is None and not (args.dataset_key or "").strip():
        parser.error("Either --input or --dataset-key is required")

    clean_url = validate_gateway_base_url(
        args.base_url,
        allow_isolated_test_port=bool(args.allow_isolated_test_port),
    )
    clean_model = assert_no_banned_model_identifier(args.model)

    default_domain = args.domain
    if default_domain == "auto":
        default_domain = SUITE_DEFAULT_DOMAINS.get(args.suite, "auto")

    min_contest_date = (args.min_contest_date or "").strip()
    if not min_contest_date and args.suite in ("livecodebench_fresh", "lcb_fresh"):
        min_contest_date = "2025-05-01"

    if args.input is not None:
        cases = load_cases_from_jsonl(
            args.input,
            default_domain=default_domain,
            limit=args.limit,
            min_contest_date=min_contest_date,
        )
        default_label = args.input.stem
    else:
        if load_pinned_task_rows is None:
            raise RuntimeError("--dataset-key requires benchmarks.eval_harness.dataset_loader")
        raw_rows = load_pinned_task_rows(args.dataset_key, cache_root=args.cache_dir)
        cutoff = min_contest_date[:10]
        cases = []
        cap = int(args.limit) if args.limit is not None and int(args.limit) > 0 else None
        for row in raw_rows:
            if cutoff:
                cd = str(row.get("contest_date") or "").strip()[:10]
                if not cd or cd < cutoff:
                    continue
            cases.append(row_to_teamwork_case(row, index=len(cases), default_domain=default_domain))
            if cap is not None and len(cases) >= cap:
                break
        if not cases:
            raise ValueError(f"No benchmark cases loaded for dataset_key={args.dataset_key!r}")
        default_label = args.dataset_key

    benchmark_name = (args.benchmark_name or "").strip() or SUITE_DISPLAY_NAMES.get(args.suite, default_label)
    run_id = (args.run_id or "").strip() or f"tw-{uuid.uuid4().hex[:10]}"

    api_key = ""
    if not args.dry_run:
        api_key = resolve_api_key(
            explicit_key=args.api_key,
            api_key_env=args.api_key_env,
            env_file=args.env_file,
        )

    config = TeamworkConfig(
        model=clean_model,
        base_url=clean_url,
        api_key=api_key,
        ca_cert_path=args.ca_cert,
        mode=args.mode,
        n_peers=3,
        max_concurrent_cases=int(args.max_concurrent_cases),
        early_exit_unanimous=bool(args.early_exit_unanimous),
        enable_sandbox_verification=not bool(args.no_sandbox),
        sandbox_timeout_s=float(args.sandbox_timeout_s),
        request_timeout_s=float(args.request_timeout_s),
        max_tokens_r1=int(args.max_tokens_r1),
        max_tokens_r2=int(args.max_tokens_r2),
        max_tokens_r3=int(args.max_tokens_r3),
        seed=int(args.seed),
        run_id=run_id,
        allow_isolated_test_port=bool(args.allow_isolated_test_port),
    )

    if args.dry_run:
        plan = build_plan_payload(
            cases=cases,
            config=config,
            output_path=args.output,
            benchmark_name=benchmark_name,
        )
        print(json.dumps(plan, indent=2))
        return 0

    evaluator = build_default_evaluator(sandbox_timeout_s=config.sandbox_timeout_s)
    records = asyncio.run(
        run_benchmark_teamwork(
            cases,
            config,
            output_jsonl=args.output,
            evaluator=evaluator,
        )
    )
    summary = _write_summary_outputs(
        records,
        benchmark_name=benchmark_name,
        model_label=clean_model,
        bootstrap_resamples=int(args.bootstrap_resamples),
        seed=int(args.seed),
        summary_json=args.summary_json,
        report_md=args.report_md,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
