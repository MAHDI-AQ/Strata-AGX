"""Shared-prefix prompt builders and structured output parsers for 3 equal peers.

Prompt prefix discipline (maximizing prompt-cache reuse):
- System message is byte-identical across all 3 peers and all 3 rounds.
- The problem statement prefix in the user message is byte-identical across all
  3 peers; only a short trailing cognitive-lens suffix diverges at the end so
  shared root KV prefix caching hits cleanly across parallel slots.
- Round 1 has strictly zero peer cross-talk.
- Round 2 anonymizes and deterministically shuffles the other 2 peers' drafts
  as `[Candidate X]` and `[Candidate Y]` (eliminating position bias and peer IDs).
"""
from __future__ import annotations

import ast
import hashlib
import random
import re
from dataclasses import dataclass
from typing import Mapping, Sequence

from benchmarks.eval_harness.teamwork.sandbox import (
    extract_primary_python_code,
    extract_python_blocks,
)

SHARED_SYSTEM_PROMPT = (
    "You are an independent peer engineer solving a technical benchmark problem with "
    "rigorous verification. Think carefully from first principles, avoid unverified "
    "assumptions, and present clean, self-contained reasoning and final outputs."
)


@dataclass(frozen=True)
class PeerLens:
    """Orthogonal cognitive lens assigned to one of the 3 equal peers."""

    index: int
    name: str
    title: str
    temperature: float
    seed_offset: int
    round1_suffix: str


DEFAULT_PEER_LENSES: tuple[PeerLens, PeerLens, PeerLens] = (
    PeerLens(
        index=0,
        name="first_principles_formalizer",
        title="First-Principles Formalizer",
        temperature=0.2,
        seed_offset=0,
        round1_suffix=(
            "\n\n[Cognitive Lens: First-Principles Formalizer]\n"
            "Derive the minimal, direct solution from first principles. Keep invariants explicit. "
            "End with a clear `FINAL_ANSWER: <answer>` line (and a single fenced ```python block "
            "if code is requested)."
        ),
    ),
    PeerLens(
        index=1,
        name="edge_case_skeptic",
        title="Edge-Case Skeptic & Alternative Method",
        temperature=0.6,
        seed_offset=1,
        round1_suffix=(
            "\n\n[Cognitive Lens: Edge-Case Skeptic & Alternative Method]\n"
            "Start by listing boundary conditions, degenerate inputs, and hidden traps, then solve "
            "using an alternative derivation or independent check. End with a clear "
            "`FINAL_ANSWER: <answer>` line (and a single fenced ```python block if code is requested)."
        ),
    ),
    PeerLens(
        index=2,
        name="executable_verification_engineer",
        title="Executable-Verification Engineer",
        temperature=0.6,
        seed_offset=2,
        round1_suffix=(
            "\n\n[Cognitive Lens: Executable-Verification Engineer]\n"
            "Decompose the problem bottom-up and verify every intermediate step with concrete small "
            "examples or executable assertions. End with a clear `FINAL_ANSWER: <answer>` line "
            "(and a single fenced ```python block if code is requested)."
        ),
    ),
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FINAL_ANSWER_RE = re.compile(
    r"(?im)^\s*(?:(?:#{1,6}|[>\-*+])\s+)*"
    r"(?:\*{1,3}|_{1,2}|`)?FINAL_ANSWER(?:\*{1,3}|_{1,2}|`)?\s*:(?:\*{1,3}|_{1,2}|`)?\s*(.+?)\s*$"
)
_DECISION_RE = re.compile(r"(?im)^\s*(?:\*\*)?DECISION(?:\*\*)?\s*:\s*(KEPT|FLIPPED)\b")
_JUSTIFICATION_RE = re.compile(r"(?im)^\s*(?:\*\*)?JUSTIFICATION(?:\*\*)?\s*:\s*(.+?)\s*$")


def _strip_markdown_emphasis(value: str) -> str:
    """Strip surrounding markdown emphasis (`*`, `_`, `` ` ``) while preserving math expressions."""
    cleaned = (value or "").strip()
    if not cleaned:
        return ""
    while True:
        prev = cleaned
        for delim in ("***", "**", "__", "```", "`", "*", "_"):
            dlen = len(delim)
            if len(cleaned) >= 2 * dlen and cleaned.startswith(delim) and cleaned.endswith(delim):
                inner = cleaned[dlen:-dlen].strip()
                if inner and delim not in inner:
                    cleaned = inner
                    break
        if cleaned != prev:
            continue
        for delim in ("***", "**", "__", "```", "`"):
            dlen = len(delim)
            if cleaned.endswith(delim) and len(cleaned) > dlen:
                cleaned = cleaned[:-dlen].strip()
                break
            if cleaned.startswith(delim) and len(cleaned) > dlen:
                cleaned = cleaned[dlen:].strip()
                break
        if cleaned == prev:
            break
    return cleaned


def strip_thinking(text: str) -> str:
    """Remove `<think>...</think>` blocks before extracting answers or cross-critique drafts."""
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def _extract_last_boxed(text: str) -> str:
    """Extract the last balanced `\\boxed{...}` expression if present."""
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx < 0:
        return ""
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth == 0:
        return text[start : pos - 1].strip()
    return ""


def normalize_answer(answer: str) -> str:
    """Canonicalize an extracted answer for deterministic vote comparison."""
    cleaned = _strip_markdown_emphasis(strip_thinking(answer).strip())
    if cleaned.startswith("$") and cleaned.endswith("$") and len(cleaned) >= 2:
        cleaned = cleaned[1:-1].strip()
    cleaned = _strip_markdown_emphasis(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.rstrip(".")
    cleaned = _strip_markdown_emphasis(cleaned)
    # Normalize simple numeric representations like "42.0" -> "42"
    if re.fullmatch(r"[+-]?\d+\.0+", cleaned):
        cleaned = cleaned.split(".", 1)[0]
    return cleaned


def canonicalize_code(code: str) -> str:
    """Return a deterministic AST/source digest immune to comments and whitespace."""
    cleaned = strip_thinking(code).strip()
    if not cleaned:
        return ""
    try:
        tree = ast.parse(cleaned)
        canonical_repr = ast.dump(tree, annotate_fields=True, include_attributes=False)
        digest = hashlib.sha256(canonical_repr.encode("utf-8")).hexdigest()
        return f"ast_sha256:{digest}"
    except SyntaxError:
        collapsed = "\n".join(
            re.sub(r"\s+", " ", ln).strip()
            for ln in cleaned.splitlines()
            if ln.strip()
        )
        digest = hashlib.sha256(collapsed.encode("utf-8")).hexdigest()
        return f"raw_sha256:{digest}"


def extract_final_answer(text: str, *, domain: str = "general") -> str:
    """Extract the peer's final answer cleanly across code, math, and general domains.

    For `domain == "code"`, extracts the fenced Python code block FIRST so trivial
    `FINAL_ANSWER: solve` markers never collapse distinct implementations.
    """
    visible = strip_thinking(text)
    if not visible:
        return ""

    if domain == "code":
        code = extract_primary_python_code(visible)
        if code:
            return code

    matches = _FINAL_ANSWER_RE.findall(visible)
    if matches:
        return _strip_markdown_emphasis(matches[-1])

    boxed = _extract_last_boxed(visible)
    if boxed:
        return boxed

    non_empty = [ln.strip() for ln in visible.splitlines() if ln.strip()]
    return non_empty[-1] if non_empty else ""


def extract_revision_decision(text: str) -> tuple[str, str]:
    """Extract `(decision, justification)` from a Round 3 revision response."""
    visible = strip_thinking(text)
    dec_match = _DECISION_RE.search(visible)
    decision = dec_match.group(1).upper() if dec_match else "UNSPECIFIED"
    just_match = _JUSTIFICATION_RE.search(visible)
    justification = just_match.group(1).strip() if just_match else ""
    return decision, justification


def extract_critique_verification_blocks(text: str) -> list[str]:
    """Extract executable Python verification / adversarial test blocks from Round 2 critique."""
    return extract_python_blocks(text)


def build_shared_problem_prefix(problem_prompt: str, *, public_smoke_test: str = "") -> str:
    """Construct the byte-identical problem prefix shared by all 3 peers."""
    base = (problem_prompt or "").strip()
    if (public_smoke_test or "").strip():
        return (
            f"{base}\n\n"
            "[Public Smoke Check Provided With Task]\n"
            f"```python\n{public_smoke_test.strip()}\n```"
        )
    return base


def build_round1_messages(
    problem_prompt: str,
    lens: PeerLens,
    *,
    public_smoke_test: str = "",
) -> list[dict[str, str]]:
    """Build Round 1 blind independent solve messages with shared KV root prefix."""
    shared_prefix = build_shared_problem_prefix(problem_prompt, public_smoke_test=public_smoke_test)
    return [
        {"role": "system", "content": SHARED_SYSTEM_PROMPT},
        {"role": "user", "content": f"{shared_prefix}{lens.round1_suffix}"},
    ]


def anonymize_other_peers(
    case_id: str,
    reviewer_peer_index: int,
    round1_drafts: Sequence[str],
    *,
    seed: int = 42,
) -> list[tuple[str, int, str]]:
    """Return `[(label, source_peer_idx, visible_draft), ...]` shuffled per reviewer.

    Excludes the reviewer's own draft and strips `<think>` blocks + peer identifiers.
    """
    other_indices = [idx for idx in range(len(round1_drafts)) if idx != reviewer_peer_index]
    seed_material = f"{seed}:{case_id}:r2:{reviewer_peer_index}".encode("utf-8")
    rng_seed = int(hashlib.sha256(seed_material).hexdigest()[:16], 16)
    rng = random.Random(rng_seed)
    rng.shuffle(other_indices)
    labels = ("Candidate X", "Candidate Y", "Candidate Z")
    result: list[tuple[str, int, str]] = []
    for pos, peer_idx in enumerate(other_indices):
        label = labels[pos] if pos < len(labels) else f"Candidate {pos + 1}"
        visible_draft = strip_thinking(round1_drafts[peer_idx])
        result.append((label, peer_idx, visible_draft))
    return result


def build_round2_messages(
    problem_prompt: str,
    *,
    domain: str,
    anonymized_candidates: Sequence[tuple[str, int, str]],
    public_smoke_test: str = "",
) -> list[dict[str, str]]:
    """Build Round 2 anonymous adversarial cross-critique messages."""
    shared_prefix = build_shared_problem_prefix(problem_prompt, public_smoke_test=public_smoke_test)
    candidate_sections = [
        f"[{label}]\n{draft}" for label, _peer_idx, draft in anonymized_candidates
    ]
    joined_candidates = "\n\n---\n\n".join(candidate_sections)

    if domain == "code":
        domain_rules = (
            "Write concrete line-level defect citations AND at least 2 failing or edge-case "
            "Python `assert` checks inside a ```python block targeting hidden bugs, boundary "
            "inputs, or wrong complexity in the candidates above."
        )
    elif domain == "math":
        domain_rules = (
            "Attempt at least 1 concrete falsification per candidate (small-n substitution, "
            "boundary/parity check, algebraic counterexample). Include a self-contained ```python "
            "verification script (using stdlib math/fractions or sympy if available) that tests "
            "the claim numerically or symbolically."
        )
    else:
        domain_rules = (
            "Provide at least 1 concrete counter-argument, missing premise, or falsification "
            "test against each candidate's key claim."
        )

    critique_suffix = (
        "\n\n[Round 2: Anonymous Adversarial Cross-Critique]\n"
        "Review the two anonymized peer solutions below. Do NOT emit polite praise, 'looks good', "
        "or agreement without proof. Hunt specifically for hidden errors, edge cases, and faulty "
        f"assumptions.\n{domain_rules}\n\n{joined_candidates}"
    )
    return [
        {"role": "system", "content": SHARED_SYSTEM_PROMPT},
        {"role": "user", "content": f"{shared_prefix}{critique_suffix}"},
    ]


def build_round3_messages(
    problem_prompt: str,
    *,
    domain: str,
    own_round1_draft: str,
    peer_critiques: Sequence[str],
    peer_critique_labels: Sequence[str] | None = None,
    sandbox_feedback: str = "",
    public_smoke_test: str = "",
) -> list[dict[str, str]]:
    """Build Round 3 blind final revision messages with anti-sycophancy gate."""
    shared_prefix = build_shared_problem_prefix(problem_prompt, public_smoke_test=public_smoke_test)
    rendered_critiques: list[str] = []
    for i, c in enumerate(peer_critiques):
        label_note = ""
        if peer_critique_labels and i < len(peer_critique_labels) and peer_critique_labels[i]:
            label_note = f" — your Round 1 draft was labeled {peer_critique_labels[i]}"
        rendered_critiques.append(f"[Anonymous Critique {i + 1}{label_note}]\n{strip_thinking(c)}")
    critique_blocks = "\n\n".join(rendered_critiques)
    sandbox_section = (
        f"\n\n[Bounded Sandbox Verification Results]\n{sandbox_feedback.strip()}"
        if (sandbox_feedback or "").strip()
        else ""
    )

    if domain == "code":
        output_contract = (
            "Output:\n"
            "DECISION: KEPT or FLIPPED\n"
            "JUSTIFICATION: <specific bug or test result>\n"
            "```python\n<complete final verified solution>\n```\n"
            "(Do not summarize with only a function name; provide the complete runnable code block.)"
        )
    else:
        output_contract = (
            "Anti-sycophancy rule: you may output `DECISION: FLIPPED` ONLY if you cite a "
            "specific verified defect, counterexample, or arithmetic contradiction in your "
            "Round 1 derivation — never flip merely because another peer disagreed.\n"
            "Output:\n"
            "DECISION: KEPT or FLIPPED\n"
            "JUSTIFICATION: <specific verified reason>\n"
            "FINAL_ANSWER: <final answer>"
        )

    revision_suffix = (
        "\n\n[Round 3: Blind Final Revision]\n"
        f"[Your Round 1 Draft]\n{strip_thinking(own_round1_draft)}\n\n"
        f"{critique_blocks}"
        f"{sandbox_section}\n\n"
        f"{output_contract}"
    )
    return [
        {"role": "system", "content": SHARED_SYSTEM_PROMPT},
        {"role": "user", "content": f"{shared_prefix}{revision_suffix}"},
    ]


def summarize_peer_sandbox_feedback(
    peer_index: int,
    matrix_scores: Sequence[Mapping[str, object]] | None = None,
    math_outcomes: Sequence[tuple[str, str]] | None = None,
) -> str:
    """Format compact bounded sandbox outcomes for Round 3 prompts."""
    lines: list[str] = []
    if matrix_scores:
        for row in matrix_scores:
            if row.get("peer_index") == peer_index:
                lines.append(
                    f"Your Round 1 code: public_tests_pass={row.get('passes_public_tests')}, "
                    f"other_peer_tests={row.get('other_peer_tests_passed')}/{row.get('other_peer_tests_total')}"
                )
                for failure in row.get("failure_summaries", ()) or ():
                    lines.append(f"  - {failure}")
    if math_outcomes:
        for label, summary in math_outcomes:
            lines.append(f"{label}: {summary}")
    return "\n".join(lines)
