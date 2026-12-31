#!/usr/bin/env python3
"""check_active_flags.py: Static flag reachability & runtime banner gate.

Two verification modes (pure stdlib Python 3.10+, zero GPU access):

1. Static Reachability Mode (--config <json> --src <engine_dir>):
   For every STRATA_* env flag set in <json>["env"], scan <src>/{src,include}
   (ignoring comments) to prove:
     (a) >= 1 source reader exists, and
     (b) the flag is NOT an orphan declared only in env*.hpp / env.cpp / settings*
         with 0 live callers outside env/settings/test files.
   Also classifies each reader's parsing predicate (exact-1, atoi, !=0, i64, str)
   and flags terminal/-only Python server flags separately when terminal/ exists.

2. Runtime Banner Mode (--log <engine.log>):
   Checks a manifest of expected startup banners for key production flags, plus
   enforces the sm_89 default-filter check confirming VHEAD_BITPLANE,
   B6_MMVQ_ROWS, and Q80_ROWS1 are NOT auto-injected on STRATA_SM89_PERF lines.

Exit codes: 0 PASS, 1 FAIL, 2 usage error.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

CODE_EXT = {".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hpp", ".hh", ".inc", ".inl"}
PY_EXT = {".py"}
STRATA_RE = re.compile(r'"(STRATA_[A-Z0-9_]+)"')
PY_STRATA_RE = re.compile(r"""['"](STRATA_[A-Z0-9_]+)['"]""")

# Files that declare or register flags rather than consuming them at runtime.
ENV_DECL_BASENAMES = {
    "env.hpp",
    "env.cpp",
    "env_decode.hpp",
    "env_prefill.hpp",
    "env_conv_mtp.hpp",
    "settings_register.py",
    "settings.hpp",
    "settings.cpp",
}
TEST_NAME_RE = re.compile(r"(?:(?:_test|_parity|_contract_test)\.(?:c|cc|cpp|cu|hpp|py)$|^test_.*\.py$)")

# Architecture-gated sm_89 auto-default exclusions (must never appear on STRATA_SM89_PERF default line).
SM89_DISALLOWED_DEFAULTS = ("VHEAD_BITPLANE", "B6_MMVQ_ROWS", "Q80_ROWS1")
SM89_LINE_RE = re.compile(r"STRATA_SM89_PERF=0[^\n]*\):\s*(.+)$")

# Default compact runtime banner manifest.
# mode:
#   "required"   -> must match when enabled in config (or always when no --config passed)
#   "no_banner"  -> engine emits no startup banner; skip log failure and report info
BANNER_MANIFEST: Dict[str, Dict[str, object]] = {
    "STRATA_HC_SOA128": {
        "mode": "required",
        "pattern": r"STRATA_HC_SOA128=1:\s*repacked",
        "note": "native_dense.cpp in-place HC Q8_0 SoA128 repack",
    },
    "STRATA_SH9_VEC128": {
        "mode": "no_banner",
        "pattern": None,
        "note": "no runtime banner emitted; verified via static reachability",
    },
    "STRATA_QWEN4_GDN_PINGPONG": {
        "mode": "required",
        "pattern": r"STRATA_QWEN4_GDN_PINGPONG=1\s+active",
        "note": "verify_agx.cpp alternate S+conv4 ping-pong pool",
    },
    "STRATA_GRAPH_KEY_COLLAPSE": {
        "mode": "required",
        "pattern": r"graph_key_collapse\s+active",
        "note": "verify_agx.cpp collapsed batch graph keys",
    },
    "STRATA_PIPED_CONCURRENT": {
        "mode": "required",
        "pattern": r"STRATA_PIPED_CONCURRENT=1\s+active",
        "note": "generate.cpp concurrent prompt reader thread",
    },
    "STRATA_PREFILL_DISJOINT_DRAFT_SCRATCH": {
        "mode": "required",
        "pattern": r"STRATA_PREFILL_DISJOINT_DRAFT_SCRATCH=1\s+active",
        "note": "prefill.cpp dedicated draft_kv slab and stream",
    },
    "STRATA_SHARED_KV_POOL": {
        "mode": "required",
        "pattern": r"STRATA_SHARED_KV_POOL=1:",
        "note": "generate.cpp shared KV arena",
    },
    "STRATA_PLE_VRAM_CACHE_MIB": {
        "mode": "required",
        "pattern": r"PleVramCache\s+active",
        "note": "verify_agx.cpp PLE hot VRAM cache",
        "enabled_fn": "positive_int",
    },
    "STRATA_BOOT_WEIGHT_CRC": {
        "mode": "required",
        "pattern": r"STRATA_BOOT_WEIGHT_CRC=1\s+PASS",
        "note": "verify_kernels_agx.cu boot weight integrity CRC",
    },
    "STRATA_QWEN4_PF_MICRO_CHUNK": {
        "mode": "required",
        "pattern": r"PP4\s+micro-chunking\s+enabled",
        "note": "prefill_agx.cpp PP4 micro-chunking",
        "enabled_fn": "positive_int",
    },
    "STRATA_QWEN4_PF_ASYNC_RING_WINS": {
        "mode": "required",
        "pattern": r"async\s+PP4\s+ring\s+enabled",
        "note": "prefill_agx.cpp async PP4 ring windows",
        "enabled_fn": "gte_2",
    },
}

# Strip C/C++ line and block comments while preserving newlines and string literals.
_C_TOKEN_RE = re.compile(
    r'("(?:\\.|[^"\\])*")|(\'(?:\\.|[^\'\\])*\')|(//[^\n]*)|(/\*[\s\S]*?\*/)'
)


def strip_c_comments(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        if m.group(1) is not None or m.group(2) is not None:
            return m.group(0)
        s = m.group(0)
        return "\n" * s.count("\n")

    return _C_TOKEN_RE.sub(_repl, text)


def strip_py_comments(text: str) -> str:
    out_lines: List[str] = []
    for line in text.splitlines():
        in_str: Optional[str] = None
        escaped = False
        cut = len(line)
        for i, ch in enumerate(line):
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_str is not None:
                escaped = True
                continue
            if in_str is not None:
                if ch == in_str:
                    in_str = None
                continue
            if ch in ("'", '"'):
                in_str = ch
            elif ch == "#":
                cut = i
                break
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def is_env_decl_file(path: Path) -> bool:
    name = path.name.lower()
    if name in ENV_DECL_BASENAMES:
        return True
    if name.startswith("env_") and name.endswith((".h", ".hpp", ".cpp")):
        return True
    if name.startswith("settings") and name.endswith((".h", ".hpp", ".cpp", ".py")):
        return True
    return False


def is_test_file(path: Path) -> bool:
    return bool(TEST_NAME_RE.search(path.name.lower()))


def classify_predicate(snippet: str) -> str:
    s = snippet
    # Helper wrappers first (unambiguous semantics in env*.hpp).
    if "parse_env_bool(" in s:
        return "exact-1"
    if re.search(r"parse_flag_u64\(|parse_env_i64\(|env_i64\(|std::atoll\(|std::strtoull\(|std::strtoll\(", s):
        return "i64"
    if re.search(r"parse_flag_int\(|env_int\(|std::atoi\(|atoi\(", s):
        return "atoi"
    if re.search(r"parse_flag_01\(|env_flag_on\(|env_on\(|env_default_on\(", s):
        return "!=0"
    # Direct inline predicates around std::getenv / RuntimeConfig::value.
    if re.search(r"""v\[0\]\s*==\s*'1'|strcmp\([^)]*,\s*"1"\)\s*==\s*0|std::string_view\([^)]*\)\s*==\s*"1"|==\s*"1" """, s):
        return "exact-1"
    if re.search(r"atoll\(|strtoll\(|strtoull\(", s):
        return "i64"
    if re.search(r"atoi\(|strtol\(", s):
        return "atoi"
    if re.search(r"""v\[0\]\s*!=\s*'0'|strcmp\([^)]*,\s*"0"\)\s*!=\s*0|!=\s*"0"|!=\s*0""", s):
        return "!=0"
    return "str/other"


@dataclass
class FlagDecl:
    flag: str
    symbol: str
    kind: str  # "fn" or "field"
    predicate: str
    location: str


@dataclass
class FlagStatus:
    flag: str
    value: str
    status: str  # "OK", "ORPHAN_DEAD", "NO_READER", "TEST_ONLY", "TERMINAL_ONLY"
    predicate: str
    live_readers: List[str] = field(default_factory=list)
    decl_only: List[str] = field(default_factory=list)
    test_readers: List[str] = field(default_factory=list)
    terminal_readers: List[str] = field(default_factory=list)


def _iter_files(root: Path, exts: Set[str]) -> Iterable[Path]:
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".git", "build", "third_party")]
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.suffix.lower() in exts:
                yield p


def _extract_env_decls(path: Path, rel: str, clean_text: str) -> List[FlagDecl]:
    """Extract wrapper function or struct field bindings for STRATA_* flags."""
    decls: List[FlagDecl] = []
    # Track 2-line local bindings such as:
    #   const int64_t mc = env_i64("STRATA_FOO", 0);
    #   f.foo = mc > 0 ? mc : 0;
    locals_map: Dict[str, Tuple[str, str, str]] = {}
    current_fn: Optional[str] = None
    fn_brace_depth = 0
    lines = clean_text.splitlines()
    for i, line in enumerate(lines):
        fn_hdr = re.search(r"\binline\s+[\w:<>]+\s+(\w+)\s*\([^)]*\)\s*(?:noexcept\s*)?\{", line)
        if fn_hdr and current_fn is None:
            current_fn = fn_hdr.group(1)
            fn_brace_depth = line.count("{") - line.count("}")
        elif current_fn is not None:
            fn_brace_depth += line.count("{") - line.count("}")

        flags = STRATA_RE.findall(line)
        ctx_prev = lines[i - 1] if i > 0 else ""
        ctx_next = lines[i + 1] if i + 1 < len(lines) else ""

        if not flags:
            # Resolve f.field = ... <local_var> ...
            fm = re.search(r"\bf\.(\w+)\s*=\s*(.+);", line)
            if fm and locals_map:
                fld, rhs = fm.group(1), fm.group(2)
                for lvar, (fl, pred, loc) in locals_map.items():
                    if re.search(rf"\b{re.escape(lvar)}\b", rhs):
                        decls.append(FlagDecl(flag=fl, symbol=fld, kind="field", predicate=pred, location=loc))
            if current_fn is not None and fn_brace_depth <= 0:
                current_fn = None
                fn_brace_depth = 0
            continue

        # Classify predicate on the current line first so neighboring env decl lines never bleed in.
        window = line if classify_predicate(line) != "str/other" else (line + " " + ctx_next)

        # Pattern A: inline fn ... name(...) { ... "STRATA_FOO" ... } (supports multi-line bodies)
        enclosing_fn = fn_hdr.group(1) if fn_hdr else current_fn

        # Pattern B: f.field_name = ... "STRATA_FOO" ...
        field_match = re.search(r"\bf\.(\w+)\s*=", line)
        if not field_match and "=" in ctx_prev and ";" not in ctx_prev:
            field_match = re.search(r"\bf\.(\w+)\s*=", ctx_prev)
        if not field_match and i >= 2 and "=" in lines[i - 2] and ";" not in lines[i - 2]:
            field_match = re.search(r"\bf\.(\w+)\s*=", lines[i - 2])

        # Pattern C: if (f.field_name <= 0) f.field_name = ... "STRATA_FOO"
        if not field_match:
            field_match = re.search(r"if\s*\([^)]*\)\s*f\.(\w+)\s*=", line)

        # Pattern D: const <type> <var> = env_*("STRATA_FOO", ...);
        local_match = None
        if not field_match:
            local_match = re.search(
                r"\b(?:const\s+)?(?:unsigned\s+)?(?:int64_t|uint64_t|long\s+long|int|bool|auto|char\s*\*|const\s+char\s*\*)\s*(\w+)\s*=",
                line,
            )

        # Pattern E: if (const char* m = std::getenv("STRATA_FOO"); ...) { f.field = ... }
        # or standalone block { const char* s = std::getenv("STRATA_FOO"); ... if (s...) f.field = ...; }
        # Also supports multi-line ternary/alias reads referencing `lvar` directly after another STRATA_* decl.
        fwd_fields: List[str] = []
        if not field_match and local_match:
            lvar = local_match.group(1)
            lvar_re = re.compile(rf"\b{re.escape(lvar)}\b")
            scope_depth = line.count("{") - line.count("}")
            saw_lvar_branch = bool(re.search(r"\bif\s*\(", line) and lvar_re.search(line))
            saw_other_strata = False
            for j in range(i + 1, min(len(lines), i + 18)):
                ln_j = lines[j]
                if STRATA_RE.search(ln_j):
                    saw_other_strata = True
                    continue
                if not saw_other_strata and re.search(r"\b(?:if|else\s+if|switch)\s*\(", ln_j) and lvar_re.search(ln_j):
                    saw_lvar_branch = True
                fm_j = re.search(r"\bf\.(\w+)\s*=", ln_j)
                if fm_j:
                    rhs_window = ln_j + " " + " ".join(lines[j + 1 : min(len(lines), j + 4)])
                    if lvar_re.search(ln_j) or lvar_re.search(rhs_window.split(";")[0]) or (saw_lvar_branch and not saw_other_strata):
                        if fm_j.group(1) not in fwd_fields:
                            fwd_fields.append(fm_j.group(1))
                scope_depth += ln_j.count("{") - ln_j.count("}")
                if scope_depth < 0 or (scope_depth == 0 and "}" in ln_j and fwd_fields):
                    break

        # Prefer explicit field assignment (f.field = ...) or local binding (mc -> f.field) over enclosing fn.
        for flag in flags:
            pred = classify_predicate(window)
            loc = f"{rel}:{i + 1}"
            if field_match:
                decls.append(FlagDecl(flag=flag, symbol=field_match.group(1), kind="field", predicate=pred, location=loc))
            elif local_match:
                locals_map[local_match.group(1)] = (flag, pred, loc)
                for ff in fwd_fields:
                    decls.append(FlagDecl(flag=flag, symbol=ff, kind="field", predicate=pred, location=loc))
            elif enclosing_fn:
                decls.append(FlagDecl(flag=flag, symbol=enclosing_fn, kind="fn", predicate=pred, location=loc))

        if current_fn is not None and fn_brace_depth <= 0:
            current_fn = None
            fn_brace_depth = 0
    return decls


def scan_static_reachability(
    config_env: Dict[str, str],
    engine_dir: Path,
    terminal_dir: Optional[Path] = None,
) -> List[FlagStatus]:
    src_roots = [d for d in (engine_dir / "src", engine_dir / "include") if d.exists()]
    if not src_roots:
        raise FileNotFoundError(f"Neither src/ nor include/ found under {engine_dir}")

    target_flags = sorted(k for k in config_env if k.startswith("STRATA_"))
    target_set = set(target_flags)

    # Index raw text first; only strip comments on files that match a literal or wrapper token.
    raw_files: List[Tuple[str, bool, bool, str]] = []
    literal_hits: Dict[str, List[Tuple[str, bool, bool, str, int]]] = {f: [] for f in target_flags}
    decls_by_flag: Dict[str, List[FlagDecl]] = {f: [] for f in target_flags}

    repo_root = engine_dir.parent
    for root in src_roots:
        for path in _iter_files(root, CODE_EXT):
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            try:
                rel = path.relative_to(repo_root).as_posix()
            except ValueError:
                rel = path.as_posix()
            decl_f = is_env_decl_file(path)
            test_f = is_test_file(path)
            raw_files.append((rel, decl_f, test_f, raw))

            if decl_f or "STRATA_" in raw:
                clean = strip_c_comments(raw)
                if decl_f:
                    for d in _extract_env_decls(path, rel, clean):
                        if d.flag in target_set:
                            decls_by_flag[d.flag].append(d)
                if "STRATA_" in clean:
                    lines = clean.splitlines()
                    for idx, line in enumerate(lines):
                        if "STRATA_" not in line:
                            continue
                        for m in STRATA_RE.finditer(line):
                            fl = m.group(1)
                            if fl in target_set:
                                if _is_log_only_line(line):
                                    continue
                                pred_win = line if classify_predicate(line) != "str/other" else (
                                    line + " " + (lines[idx + 1] if idx + 1 < len(lines) else "")
                                )
                                literal_hits[fl].append((rel, decl_f, test_f, pred_win, idx + 1))

    # Build wrapper symbol map for flags lacking a direct live literal hit.
    sym_to_flags: Dict[str, List[FlagDecl]] = {}
    for fl in target_flags:
        has_direct_live = any((not d and not t) for _, d, t, _, _ in literal_hits[fl])
        if not has_direct_live:
            for d in decls_by_flag[fl]:
                sym_to_flags.setdefault(d.symbol, []).append(d)

    # Map alias/getter wrappers inside env*.hpp (both fn -> fn and multi-line fn -> env().field).
    alias_to_syms: Dict[str, Set[str]] = {}
    if sym_to_flags:
        fn_sym_set = {s for s, dlist in sym_to_flags.items() if any(d.kind == "fn" for d in dlist)}
        field_sym_set = {s for s, dlist in sym_to_flags.items() if any(d.kind == "field" for d in dlist)}
        fn_sym_re = re.compile(rf"\b({'|'.join(re.escape(s) for s in sorted(fn_sym_set))})\s*\(") if fn_sym_set else None
        fld_sym_re = re.compile(rf"(?:\.|->)({'|'.join(re.escape(s) for s in sorted(field_sym_set))})\b") if field_sym_set else None
        for rel, decl_f, _test_f, raw in raw_files:
            if not decl_f:
                continue
            clean = strip_c_comments(raw)
            cur_outer: Optional[str] = None
            cur_depth = 0
            for line in clean.splitlines():
                if cur_outer is None:
                    fn_m = re.search(r"\binline\s+(?:constexpr\s+)?[\w:<>]+\s+(\w+)\s*\([^)]*\)\s*(?:noexcept\s*)?\{", line)
                    if fn_m:
                        cur_outer = fn_m.group(1)
                        cur_depth = line.count("{") - line.count("}")
                    else:
                        continue
                else:
                    cur_depth += line.count("{") - line.count("}")
                if fn_sym_re:
                    for m in fn_sym_re.finditer(line):
                        sym = m.group(1)
                        if sym != cur_outer:
                            alias_to_syms.setdefault(cur_outer, set()).add(sym)
                if fld_sym_re:
                    for m in fld_sym_re.finditer(line):
                        sym = m.group(1)
                        if sym != cur_outer:
                            alias_to_syms.setdefault(cur_outer, set()).add(sym)
                if cur_depth <= 0:
                    cur_outer = None
                    cur_depth = 0

    # Compile a single combined regex for all fn symbols and one for all field symbols.
    fn_token_to_decls: Dict[str, List[FlagDecl]] = {}
    field_token_to_decls: Dict[str, List[FlagDecl]] = {}
    for sym, dlist in sym_to_flags.items():
        for d in dlist:
            target = fn_token_to_decls if d.kind == "fn" else field_token_to_decls
            target.setdefault(sym, []).append(d)
    for alias, orig_syms in alias_to_syms.items():
        for orig in orig_syms:
            for d in sym_to_flags[orig]:
                fn_token_to_decls.setdefault(alias, []).append(d)

    fn_re = re.compile(rf"\b({'|'.join(re.escape(s) for s in sorted(fn_token_to_decls))})\s*\(") if fn_token_to_decls else None
    field_re = re.compile(rf"(?:\.|->)({'|'.join(re.escape(s) for s in sorted(field_token_to_decls))})\b") if field_token_to_decls else None

    wrapper_live_hits: Dict[str, List[str]] = {f: [] for f in target_flags}
    wrapper_test_hits: Dict[str, List[str]] = {f: [] for f in target_flags}
    if fn_re or field_re:
        for rel, decl_f, test_f, raw in raw_files:
            if decl_f:
                continue
            # Fast prefilter on raw text before stripping comments.
            fn_hit = bool(fn_re and fn_re.search(raw))
            field_hit = bool(field_re and field_re.search(raw))
            if not fn_hit and not field_hit:
                continue
            clean = strip_c_comments(raw)
            dest = wrapper_test_hits if test_f else wrapper_live_hits
            if fn_hit and fn_re:
                seen_fn: Set[str] = set()
                for m in fn_re.finditer(clean):
                    tok = m.group(1)
                    if tok in seen_fn:
                        continue
                    seen_fn.add(tok)
                    ref = f"{rel}:{clean.count(chr(10), 0, m.start()) + 1}"
                    for d in fn_token_to_decls[tok]:
                        if ref not in dest[d.flag]:
                            dest[d.flag].append(ref)
            if field_hit and field_re:
                seen_fld: Set[str] = set()
                for m in field_re.finditer(clean):
                    tok = m.group(1)
                    if tok in seen_fld:
                        continue
                    seen_fld.add(tok)
                    ref = f"{rel}:{clean.count(chr(10), 0, m.start()) + 1}"
                    for d in field_token_to_decls[tok]:
                        if ref not in dest[d.flag]:
                            dest[d.flag].append(ref)

    # Scan terminal/ Python files (optional) to distinguish Python server flags from dead engine flags.
    terminal_hits: Dict[str, List[str]] = {f: [] for f in target_flags}
    if terminal_dir is not None and terminal_dir.exists():
        for path in _iter_files(terminal_dir, PY_EXT):
            if is_test_file(path) or is_env_decl_file(path):
                continue
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "STRATA_" not in raw:
                continue
            clean = strip_py_comments(raw)
            try:
                rel = path.relative_to(repo_root).as_posix()
            except ValueError:
                rel = path.as_posix()
            for idx, line in enumerate(clean.splitlines()):
                for m in PY_STRATA_RE.finditer(line):
                    fl = m.group(1)
                    if fl in target_set:
                        terminal_hits[fl].append(f"{rel}:{idx + 1}")

    results: List[FlagStatus] = []
    for fl in target_flags:
        hits = literal_hits[fl]
        live = [f"{r}:{ln}" for r, d, t, _s, ln in hits if not d and not t]
        decl_only = [f"{r}:{ln}" for r, d, t, _s, ln in hits if d and not t]
        tests = [f"{r}:{ln}" for r, d, t, _s, ln in hits if t]

        live.extend(wrapper_live_hits[fl])
        tests.extend(wrapper_test_hits[fl])

        # Determine predicate (prefer live direct reader, else env decl, else terminal).
        pred = "none"
        for _r, d, t, snip, _ln in hits:
            if not d and not t:
                pred = classify_predicate(snip)
                break
        if pred == "none" and decls_by_flag[fl]:
            pred = decls_by_flag[fl][0].predicate
        if pred == "none" and decl_only:
            for _r, d, _t, snip, _ln in hits:
                if d:
                    pred = classify_predicate(snip)
                    break
        if pred == "none" and terminal_hits[fl]:
            pred = "python"

        if live:
            status = "OK"
        elif terminal_hits[fl]:
            status = "TERMINAL_ONLY"
        elif decl_only or decls_by_flag[fl]:
            status = "ORPHAN_DEAD"
        elif tests:
            status = "TEST_ONLY"
        else:
            status = "NO_READER"

        results.append(
            FlagStatus(
                flag=fl,
                value=str(config_env[fl]),
                status=status,
                predicate=pred,
                live_readers=live[:5],
                decl_only=decl_only[:5],
                test_readers=tests[:5],
                terminal_readers=terminal_hits[fl][:5],
            )
        )
    return results


def _is_log_only_line(line: str) -> bool:
    """True when a line only prints/errors a flag name instead of reading it."""
    s = line.strip()
    if re.search(r"(getenv|RuntimeConfig::value|env_on|env_default_on|env_flag_on|env_int|env_i64|parse_flag_|parse_env_|off\(|on\()", s):
        return False
    if re.search(r"\b(?:fprintf|printf|snprintf|err\s*=|std::cerr|log_warn|log_info|pf_mark|push_back)\b", s):
        return True
    # Pure string literal inside nv_defaults table {"STRATA_FOO", "1"} IS a default setter, not a reader.
    if re.match(r"""^\{\s*"STRATA_[A-Z0-9_]+"\s*,""", s):
        return True
    return False


def _flag_enabled_in_config(flag: str, cfg_env: Optional[Dict[str, str]], spec: Dict[str, object]) -> bool:
    if cfg_env is None:
        return True
    val = str(cfg_env.get(flag, "")).strip()
    if not val or val in ("0", "false", "FALSE"):
        return False
    fn = spec.get("enabled_fn")
    if fn == "positive_int":
        try:
            return int(val) > 0
        except ValueError:
            return False
    if fn == "gte_2":
        try:
            return int(val) >= 2
        except ValueError:
            return False
    return True


def check_runtime_banners(
    log_text: str,
    cfg_env: Optional[Dict[str, str]] = None,
    manifest: Optional[Dict[str, Dict[str, object]]] = None,
) -> Tuple[List[Dict[str, object]], List[str]]:
    """Return (banner_checks, unexpected_active_banners)."""
    used_manifest = manifest if manifest is not None else BANNER_MANIFEST
    checks: List[Dict[str, object]] = []
    for flag, spec in used_manifest.items():
        mode = str(spec.get("mode", "required"))
        pattern = spec.get("pattern")
        enabled = _flag_enabled_in_config(flag, cfg_env, spec)
        if not enabled:
            checks.append({"flag": flag, "status": "SKIPPED_OFF", "matched": None, "note": spec.get("note", "")})
            continue
        if mode == "no_banner" or not pattern:
            checks.append({"flag": flag, "status": "NO_BANNER", "matched": None, "note": spec.get("note", "")})
            continue
        m = re.search(str(pattern), log_text)
        if m:
            line_start = log_text.rfind("\n", 0, m.start()) + 1
            line_end = log_text.find("\n", m.end())
            if line_end == -1:
                line_end = len(log_text)
            checks.append({
                "flag": flag,
                "status": "PASS",
                "matched": log_text[line_start:line_end].strip(),
                "note": spec.get("note", ""),
            })
        else:
            checks.append({
                "flag": flag,
                "status": "FAIL_MISSING",
                "matched": None,
                "note": f"missing regex {pattern!r}",
            })

    violations: List[str] = []
    for m in SM89_LINE_RE.finditer(log_text):
        listed = set(m.group(1).split())
        for banned in SM89_DISALLOWED_DEFAULTS:
            if banned in listed:
                violations.append(f"STRATA_SM89_PERF default line unexpectedly includes {banned}")
    return checks, violations


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Static flag reachability and runtime banner gate.")
    ap.add_argument("--config", type=Path, help="Model config JSON containing an 'env' dict.")
    ap.add_argument("--src", type=Path, default=Path("engine"), help="Engine directory containing src/ and include/.")
    ap.add_argument("--terminal", type=Path, default=None, help="Optional terminal/ directory for Python server flags.")
    ap.add_argument("--log", type=Path, help="Engine runtime log to verify active banners and sm_89 default exclusions.")
    ap.add_argument("--manifest", type=Path, help="Optional JSON banner manifest overriding the built-in manifest.")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    ap.add_argument("--fail-on-terminal-only", action="store_true", help="Fail if a flag is read only under terminal/.")
    ap.add_argument("--show-ok", action="store_true", help="Print OK flags in text output.")
    args = ap.parse_args(argv)

    if args.config is None and args.log is None:
        ap.error("Specify at least --config or --log.")

    cfg_env: Optional[Dict[str, str]] = None
    if args.config is not None:
        if not args.config.is_file():
            print(f"ERROR: config not found: {args.config}", file=sys.stderr)
            return 2
        cfg_data = json.loads(args.config.read_text(encoding="utf-8"))
        cfg_env = {str(k): str(v) for k, v in (cfg_data.get("env") or {}).items()}

    static_results: List[FlagStatus] = []
    dead_flags: List[FlagStatus] = []
    if cfg_env is not None:
        terminal_dir = args.terminal
        if terminal_dir is None:
            cand = args.src.parent / "terminal"
            terminal_dir = cand if cand.is_dir() else None
        try:
            static_results = scan_static_reachability(cfg_env, args.src, terminal_dir=terminal_dir)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        fail_statuses = {"ORPHAN_DEAD", "NO_READER", "TEST_ONLY"}
        if args.fail_on_terminal_only:
            fail_statuses.add("TERMINAL_ONLY")
        dead_flags = [r for r in static_results if r.status in fail_statuses]

    banner_checks: List[Dict[str, object]] = []
    unexpected_active_banners: List[str] = []
    missing_banners: List[Dict[str, object]] = []
    if args.log is not None:
        if not args.log.is_file():
            print(f"ERROR: log not found: {args.log}", file=sys.stderr)
            return 2
        manifest = None
        if args.manifest is not None:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        log_text = args.log.read_text(encoding="utf-8", errors="replace")
        banner_checks, unexpected_active_banners = check_runtime_banners(log_text, cfg_env=cfg_env, manifest=manifest)
        missing_banners = [c for c in banner_checks if c["status"] == "FAIL_MISSING"]

    ok = (not dead_flags) and (not missing_banners) and (not unexpected_active_banners)

    if args.as_json:
        payload = {
            "pass": ok,
            "static": {
                "total": len(static_results),
                "ok": sum(1 for r in static_results if r.status == "OK"),
                "terminal_only": sum(1 for r in static_results if r.status == "TERMINAL_ONLY"),
                "dead_count": len(dead_flags),
                "dead": [
                    {
                        "flag": r.flag,
                        "value": r.value,
                        "status": r.status,
                        "predicate": r.predicate,
                        "decl_only": r.decl_only,
                        "test_readers": r.test_readers,
                    }
                    for r in dead_flags
                ],
                "flags": [r.__dict__ for r in static_results] if args.show_ok else [],
            },
            "banners": {
                "checks": banner_checks,
                "missing_count": len(missing_banners),
                "unexpected_active_banners": unexpected_active_banners,
            },
        }
        print(json.dumps(payload, indent=2))
        return 0 if ok else 1

    if static_results:
        n_ok = sum(1 for r in static_results if r.status == "OK")
        n_term = sum(1 for r in static_results if r.status == "TERMINAL_ONLY")
        print(f"STATIC: {len(static_results)} STRATA_* flags | OK={n_ok} TERMINAL_ONLY={n_term} DEAD={len(dead_flags)}")
        if args.show_ok:
            for r in static_results:
                if r.status == "OK":
                    print(f"  [OK] {r.flag}={r.value} pred={r.predicate} -> {r.live_readers[0]}")
        for r in static_results:
            if r.status == "TERMINAL_ONLY":
                print(f"  [TERMINAL_ONLY] {r.flag}={r.value} -> {r.terminal_readers[0]}")
        for r in dead_flags:
            detail = r.decl_only[0] if r.decl_only else (r.test_readers[0] if r.test_readers else "no matches")
            print(f"  [{r.status}] {r.flag}={r.value} pred={r.predicate} ({detail})")

    if banner_checks:
        print(f"BANNERS: {len(banner_checks)} checks | MISSING={len(missing_banners)} UNEXPECTED_ACTIVE_BANNERS={len(unexpected_active_banners)}")
        for c in banner_checks:
            st = c["status"]
            extra = c["matched"] if c["matched"] else c["note"]
            print(f"  [{st}] {c['flag']}: {extra}")
        for v in unexpected_active_banners:
            print(f"  [ARCH_BANNER_FAIL] {v}")

    print(f"RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
