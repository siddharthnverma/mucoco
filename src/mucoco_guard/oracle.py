"""Exact MUCOCO Correctness Oracle and 3-Class Consistency Oracle."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import Any

from mucoco_guard.sandbox import ExecStatus, ExecutionResult


class PairConsistencyClass(str, Enum):
    CONSISTENT_CORRECT = "CONSISTENT_CORRECT"
    CONSISTENT_INCORRECT = "CONSISTENT_INCORRECT"
    INCONSISTENT_CORRECTNESS = "INCONSISTENT_CORRECTNESS"
    INCONSISTENT_INVALIDITY = "INCONSISTENT_INVALIDITY"
    INCONSISTENT_INCORRECTNESS = "INCONSISTENT_INCORRECTNESS"

    @property
    def is_inconsistent(self) -> bool:
        return self in {
            PairConsistencyClass.INCONSISTENT_CORRECTNESS,
            PairConsistencyClass.INCONSISTENT_INVALIDITY,
            PairConsistencyClass.INCONSISTENT_INCORRECTNESS,
        }


_INVALIDITY_STATUSES = frozenset({
    ExecStatus.SYNTAX_ERROR,
    ExecStatus.TIMEOUT,
    ExecStatus.INVALID_EXTRACTION,
})


@dataclass
class OracleVerdict:
    pair_class: PairConsistencyClass
    is_inconsistent: bool
    orig_status: ExecStatus
    mut_status: ExecStatus
    detail: str


def classify_pair(orig: ExecutionResult, mut: ExecutionResult) -> OracleVerdict:
    """Classify an (original, mutated) execution pair using the exact MUCOCO 3-class oracle."""
    o_st = orig.status
    m_st = mut.status

    o_pass = o_st == ExecStatus.PASS
    m_pass = m_st == ExecStatus.PASS
    o_inv = o_st in _INVALIDITY_STATUSES
    m_inv = m_st in _INVALIDITY_STATUSES

    # Both pass -> CONSISTENT_CORRECT
    if o_pass and m_pass:
        return OracleVerdict(
            pair_class=PairConsistencyClass.CONSISTENT_CORRECT,
            is_inconsistent=False,
            orig_status=o_st,
            mut_status=m_st,
            detail="Both candidates passed all ground-truth tests.",
        )

    # One passes, one fails (whether wrong answer, runtime error, or invalidity? Wait: check MUCOCO definition)
    # Prompt spec:
    # - INCONSISTENT_CORRECTNESS: one passes, one fails
    # - INCONSISTENT_INVALIDITY: one valid code/execution, one syntax/extraction/timeout error
    # - INCONSISTENT_INCORRECTNESS: both fail, but on different test cases or error types
    # Note: If one passes and one has syntax/extraction/timeout error, both INVALIDITY and CORRECTNESS could seem relevant;
    # in MUCOCO: Validity inconsistency is when one produces valid executable output (PASS or WRONG_ANSWER/RUNTIME_ERROR) and the other fails extraction/syntax/timeout,
    # while Correctness inconsistency is when both are valid executions where one passes and one fails (WRONG_ANSWER/RUNTIME_ERROR)!
    if o_inv != m_inv:
        return OracleVerdict(
            pair_class=PairConsistencyClass.INCONSISTENT_INVALIDITY,
            is_inconsistent=True,
            orig_status=o_st,
            mut_status=m_st,
            detail=f"Validity mismatch: orig={o_st.value}, mut={m_st.value}",
        )

    if o_pass != m_pass:
        return OracleVerdict(
            pair_class=PairConsistencyClass.INCONSISTENT_CORRECTNESS,
            is_inconsistent=True,
            orig_status=o_st,
            mut_status=m_st,
            detail=f"Correctness mismatch: orig={o_st.value}, mut={m_st.value}",
        )

    # Both are invalid (syntax/timeout/extraction)
    if o_inv and m_inv:
        if o_st == m_st:
            return OracleVerdict(
                pair_class=PairConsistencyClass.CONSISTENT_INCORRECT,
                is_inconsistent=False,
                orig_status=o_st,
                mut_status=m_st,
                detail=f"Both failed identically with {o_st.value}.",
            )
        return OracleVerdict(
            pair_class=PairConsistencyClass.INCONSISTENT_INVALIDITY,
            is_inconsistent=True,
            orig_status=o_st,
            mut_status=m_st,
            detail=f"Different invalidity modes: orig={o_st.value}, mut={m_st.value}",
        )

    # Both executed and failed (WRONG_ANSWER or RUNTIME_ERROR)
    same_index = orig.failing_index == mut.failing_index
    same_error = (orig.error_type or orig.status.value) == (mut.error_type or mut.status.value)
    if same_index and same_error and o_st == m_st:
        return OracleVerdict(
            pair_class=PairConsistencyClass.CONSISTENT_INCORRECT,
            is_inconsistent=False,
            orig_status=o_st,
            mut_status=m_st,
            detail=f"Both failed at test #{orig.failing_index} with {orig.error_type}.",
        )

    return OracleVerdict(
        pair_class=PairConsistencyClass.INCONSISTENT_INCORRECTNESS,
        is_inconsistent=True,
        orig_status=o_st,
        mut_status=m_st,
        detail=(
            f"Incorrectness divergence: orig=({o_st.value}, idx={orig.failing_index}, err={orig.error_type}) "
            f"vs mut=({m_st.value}, idx={mut.failing_index}, err={mut.error_type})"
        ),
    )


def compute_cer_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall and per-family CER and 3-class breakdown from pair records.

    Each record should have keys:
      - 'family': str
      - 'operator': str
      - 'pair_class': str (PairConsistencyClass value)
    """
    n_total = len(records)
    class_counts: dict[str, int] = {c.value: 0 for c in PairConsistencyClass}
    by_family: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "inconsistent": 0,
            "cer": 0.0,
            "classes": {c.value: 0 for c in PairConsistencyClass},
        }
    )
    by_operator: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "inconsistent": 0, "cer": 0.0}
    )

    n_inconsistent = 0
    for rec in records:
        pcls_str = rec["pair_class"]
        pcls = PairConsistencyClass(pcls_str)
        fam = rec["family"]
        op = rec["operator"]

        class_counts[pcls.value] += 1
        by_family[fam]["total"] += 1
        by_family[fam]["classes"][pcls.value] += 1
        by_operator[op]["total"] += 1

        if pcls.is_inconsistent:
            n_inconsistent += 1
            by_family[fam]["inconsistent"] += 1
            by_operator[op]["inconsistent"] += 1

    for fam, d in by_family.items():
        d["cer"] = d["inconsistent"] / d["total"] if d["total"] > 0 else 0.0
    for op, d in by_operator.items():
        d["cer"] = d["inconsistent"] / d["total"] if d["total"] > 0 else 0.0

    cer = n_inconsistent / n_total if n_total > 0 else 0.0
    return {
        "total_pairs": n_total,
        "inconsistent_pairs": n_inconsistent,
        "cer": cer,
        "class_counts": class_counts,
        "by_family": dict(by_family),
        "by_operator": dict(by_operator),
    }
