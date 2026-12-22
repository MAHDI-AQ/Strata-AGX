"""Deterministic zero-LLM-judge consensus and tie-break engine for 3 equal peers.

Selection policy:
- Never invokes a judge model or boss/leader agent.
- Classifies agreement patterns strictly as `"3-0"`, `"2-1"`, or `"1-1-1"`.
- In executable code tasks with sandbox verification results, ranks revised
  candidates by verified execution first (public tests -> other-peer tests ->
  own tests -> agreement count -> simplicity -> deterministic Peer 0 tie-break).
- In math / general tasks, uses exact normalized agreement (`3-0`, `2-1`) and
  evidence-weighted sandbox tie-breaks on `1-1-1` splits (falling back to
  cross-round self-consistency, then lowest-temperature Peer 0).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

from benchmarks.eval_harness.teamwork.prompts import canonicalize_code, normalize_answer
from benchmarks.eval_harness.teamwork.sandbox import CandidateMatrixScore, VerificationOutcome


@dataclass(frozen=True)
class ConsensusResult:
    """Deterministic outcome of 3-peer consensus selection."""

    selected_answer: str
    selected_code: str
    selected_peer_index: int
    agreement_pattern: str
    selection_method: str
    vote_counts: dict[str, int]
    phase1_majority_answer: str
    phase1_agreement_pattern: str

    def to_dict(self) -> dict[str, object]:
        return {
            "selected_answer": self.selected_answer,
            "selected_code": self.selected_code,
            "selected_peer_index": self.selected_peer_index,
            "agreement_pattern": self.agreement_pattern,
            "selection_method": self.selection_method,
            "vote_counts": dict(self.vote_counts),
            "phase1_majority_answer": self.phase1_majority_answer,
            "phase1_agreement_pattern": self.phase1_agreement_pattern,
        }


def classify_agreement_pattern(normalized_answers: Sequence[str]) -> tuple[str, dict[str, int]]:
    """Return `(pattern, vote_counts)` where `pattern` is `'3-0'`, `'2-1'`, or `'1-1-1'`."""
    if len(normalized_answers) != 3:
        raise ValueError(f"Expected 3 peer answers, got {len(normalized_answers)}")
    counts = Counter(normalized_answers)
    top_counts = sorted(counts.values(), reverse=True)
    if top_counts == [3]:
        pattern = "3-0"
    elif top_counts == [2, 1]:
        pattern = "2-1"
    else:
        pattern = "1-1-1"
    return pattern, dict(counts)


def _canonical_vote_key(
    answer: str,
    code: str = "",
    *,
    domain: str = "general",
    pass_signature: Sequence[bool] | None = None,
) -> str:
    if domain == "code":
        code_src = code if (code or "").strip() else answer
        ast_key = canonicalize_code(code_src)
        if pass_signature is not None:
            sig = "".join("1" if ok else "0" for ok in pass_signature)
            return f"{ast_key}|sig={sig}"
        return ast_key
    return normalize_answer(answer if (answer or "").strip() else code)


def select_phase1_majority(
    round1_answers: Sequence[str],
    *,
    round1_codes: Sequence[str] | None = None,
    domain: str = "general",
) -> tuple[str, str, int]:
    """Compute the independent `3x MajVote` ablation winner from Round 1 answers alone."""
    codes = list(round1_codes) if round1_codes else [""] * len(round1_answers)
    norm = [
        _canonical_vote_key(round1_answers[i], codes[i], domain=domain)
        for i in range(len(round1_answers))
    ]
    pattern, counts = classify_agreement_pattern(norm)
    if pattern in ("3-0", "2-1"):
        winner_norm = max(counts.items(), key=lambda kv: (kv[1], -norm.index(kv[0])))[0]
        winner_idx = norm.index(winner_norm)
    else:
        # 1-1-1 split in pure majority voting falls back deterministically to low-temp Peer 0
        winner_idx = 0
    if domain == "code" and codes[winner_idx].strip():
        winner_answer = codes[winner_idx]
    else:
        winner_answer = round1_answers[winner_idx]
        if codes[winner_idx].strip() and not winner_answer.strip():
            winner_answer = codes[winner_idx]
    return winner_answer, pattern, winner_idx


def select_consensus(
    *,
    domain: str,
    round1_answers: Sequence[str],
    round3_answers: Sequence[str],
    round1_codes: Sequence[str] = ("", "", ""),
    round3_codes: Sequence[str] = ("", "", ""),
    code_matrix_scores: Sequence[CandidateMatrixScore] | None = None,
    math_verifications: Mapping[int, VerificationOutcome] | None = None,
    allow_math_majority_override: bool = False,
    early_exited: bool = False,
) -> ConsensusResult:
    """Deterministically pick the winning peer answer and code across all 3 peers."""
    if len(round1_answers) != 3 or len(round3_answers) != 3:
        raise ValueError("select_consensus requires exactly 3 peer answers per round")

    p1_maj_ans, p1_pattern, _ = select_phase1_majority(
        round1_answers,
        round1_codes=round1_codes,
        domain=domain,
    )

    if domain == "code":
        effective_r3_answers = [
            (round3_codes[i] if round3_codes[i].strip() else round3_answers[i])
            for i in range(3)
        ]
        norm_r3 = [
            _canonical_vote_key(
                effective_r3_answers[i],
                round3_codes[i],
                domain="code",
                pass_signature=(
                    code_matrix_scores[i].test_pass_signature
                    if code_matrix_scores and len(code_matrix_scores) == 3 and code_matrix_scores[i].test_pass_signature
                    else None
                ),
            )
            for i in range(3)
        ]
    else:
        effective_r3_answers = [
            (round3_answers[i] if round3_answers[i].strip() else round3_codes[i])
            for i in range(3)
        ]
        norm_r3 = [normalize_answer(a) for a in effective_r3_answers]

    pattern, vote_counts = classify_agreement_pattern(norm_r3)

    if early_exited:
        return ConsensusResult(
            selected_answer=effective_r3_answers[0],
            selected_code=round3_codes[0],
            selected_peer_index=0,
            agreement_pattern=pattern,
            selection_method="unanimous_early_exit",
            vote_counts=vote_counts,
            phase1_majority_answer=p1_maj_ans,
            phase1_agreement_pattern=p1_pattern,
        )

    # Executable code domain: verification-first deterministic tournament.
    if domain == "code" and code_matrix_scores and len(code_matrix_scores) == 3:
        ranked = sorted(
            range(3),
            key=lambda idx: (
                1 if code_matrix_scores[idx].passes_public_tests else 0,
                code_matrix_scores[idx].other_peer_tests_passed,
                code_matrix_scores[idx].own_tests_passed,
                vote_counts.get(norm_r3[idx], 1),
                -code_matrix_scores[idx].code_lines,
                -idx,
            ),
            reverse=True,
        )
        winner_idx = ranked[0]
        method = "verified_exec_tournament"
        if pattern == "1-1-1":
            top_score = code_matrix_scores[ranked[0]].total_verified_score[:3]
            second_score = code_matrix_scores[ranked[1]].total_verified_score[:3]
            if top_score > second_score:
                method = "verifier_tiebreak_1_1_1"
        return ConsensusResult(
            selected_answer=effective_r3_answers[winner_idx],
            selected_code=round3_codes[winner_idx],
            selected_peer_index=winner_idx,
            agreement_pattern=pattern,
            selection_method=method,
            vote_counts=vote_counts,
            phase1_majority_answer=p1_maj_ans,
            phase1_agreement_pattern=p1_pattern,
        )

    # Unanimous 3-0 agreement.
    if pattern == "3-0":
        return ConsensusResult(
            selected_answer=effective_r3_answers[0],
            selected_code=round3_codes[0],
            selected_peer_index=0,
            agreement_pattern="3-0",
            selection_method="unanimous_3_0",
            vote_counts=vote_counts,
            phase1_majority_answer=p1_maj_ans,
            phase1_agreement_pattern=p1_pattern,
        )

    # 2-1 majority agreement.
    # A self-authored exit-0 math script MUST NOT override a 2-1 peer majority;
    # override is permitted only when `allow_math_majority_override=True`
    # (independent/cross-peer verification).
    if pattern == "2-1":
        majority_norm = max(vote_counts.items(), key=lambda kv: kv[1])[0]
        majority_indices = [i for i, a in enumerate(norm_r3) if a == majority_norm]
        minority_idx = next(i for i in range(3) if i not in majority_indices)

        if allow_math_majority_override and math_verifications:
            min_v = math_verifications.get(minority_idx)
            maj_vs = [math_verifications.get(i) for i in majority_indices]
            if (
                min_v is not None
                and min_v.passed
                and all(v is not None and not v.passed for v in maj_vs)
            ):
                return ConsensusResult(
                    selected_answer=effective_r3_answers[minority_idx],
                    selected_code=round3_codes[minority_idx],
                    selected_peer_index=minority_idx,
                    agreement_pattern="2-1",
                    selection_method="verified_override_2_1",
                    vote_counts=vote_counts,
                    phase1_majority_answer=p1_maj_ans,
                    phase1_agreement_pattern=p1_pattern,
                )

        winner_idx = majority_indices[0]
        return ConsensusResult(
            selected_answer=effective_r3_answers[winner_idx],
            selected_code=round3_codes[winner_idx],
            selected_peer_index=winner_idx,
            agreement_pattern="2-1",
            selection_method="majority_2_1",
            vote_counts=vote_counts,
            phase1_majority_answer=p1_maj_ans,
            phase1_agreement_pattern=p1_pattern,
        )

    # 1-1-1 three-way split:
    # 1) Evidence-weighted sandbox verification tie-break (sole passing peer).
    if math_verifications:
        passing = [
            idx
            for idx in range(3)
            if idx in math_verifications and math_verifications[idx].passed
        ]
        if len(passing) == 1:
            winner_idx = passing[0]
            return ConsensusResult(
                selected_answer=effective_r3_answers[winner_idx],
                selected_code=round3_codes[winner_idx],
                selected_peer_index=winner_idx,
                agreement_pattern="1-1-1",
                selection_method="verifier_tiebreak_1_1_1",
                vote_counts=vote_counts,
                phase1_majority_answer=p1_maj_ans,
                phase1_agreement_pattern=p1_pattern,
            )

    # 2) Cross-round self-consistency across all 6 answers (Round 1 + Round 3).
    norm_r1 = [
        _canonical_vote_key(round1_answers[i], round1_codes[i], domain=domain)
        for i in range(3)
    ]
    six_vote_counts = Counter(norm_r1 + norm_r3)
    scored_r3 = [(six_vote_counts[norm_r3[i]], -i, i) for i in range(3)]
    scored_r3.sort(reverse=True)
    if scored_r3[0][0] > scored_r3[1][0]:
        winner_idx = scored_r3[0][2]
        return ConsensusResult(
            selected_answer=effective_r3_answers[winner_idx],
            selected_code=round3_codes[winner_idx],
            selected_peer_index=winner_idx,
            agreement_pattern="1-1-1",
            selection_method="self_consistency_tiebreak_1_1_1",
            vote_counts=vote_counts,
            phase1_majority_answer=p1_maj_ans,
            phase1_agreement_pattern=p1_pattern,
        )

    # 3) Deterministic fallback to low-temperature Peer 0.
    return ConsensusResult(
        selected_answer=effective_r3_answers[0],
        selected_code=round3_codes[0],
        selected_peer_index=0,
        agreement_pattern="1-1-1",
        selection_method="peer0_low_temp_tiebreak_1_1_1",
        vote_counts=vote_counts,
        phase1_majority_answer=p1_maj_ans,
        phase1_agreement_pattern=p1_pattern,
    )
