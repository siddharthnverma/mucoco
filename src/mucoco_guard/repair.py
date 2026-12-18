"""Single-model metamorphic consensus and test-free self-repair loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mucoco_guard.fuzz_equiv import FuzzResult, check_differential_fuzz
from mucoco_guard.oracle import OracleVerdict, PairConsistencyClass, classify_pair
from mucoco_guard.sandbox import (
    ExecStatus,
    ExecutionResult,
    extract_python_code,
    normalize_entrypoint,
)


@dataclass
class RepairOutcome:
    triggered: bool
    trigger_reason: str
    repaired_raw: str | None = None
    repaired_code: str | None = None
    repaired_exec: ExecutionResult | None = None
    post_verdict: OracleVerdict | None = None
    fuzz_agreed_with_orig: bool | None = None
    fuzz_agreed_with_mut: bool | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "triggered": self.triggered,
            "trigger_reason": self.trigger_reason,
            "repaired_code": self.repaired_code,
            "repaired_exec": self.repaired_exec.to_dict() if self.repaired_exec else None,
            "post_pair_class": self.post_verdict.pair_class.value if self.post_verdict else None,
            "post_is_inconsistent": self.post_verdict.is_inconsistent if self.post_verdict else None,
            "fuzz_agreed_with_orig": self.fuzz_agreed_with_orig,
            "fuzz_agreed_with_mut": self.fuzz_agreed_with_mut,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def build_repair_prompt(
    orig_prompt: str,
    mut_prompt: str,
    orig_code: str | None,
    mut_code: str | None,
    orig_entrypoint: str,
    mut_entrypoint: str,
    fuzz_res: FuzzResult,
) -> str:
    """Build a test-free metamorphic self-repair prompt with NO ground-truth tests."""
    witness_section = "No concrete input witness was isolated (syntax or extraction divergence)."
    if fuzz_res.witness is not None:
        w = fuzz_res.witness
        witness_section = (
            f"Concrete disagreeing input x* = {orig_entrypoint}{w.format_input()}\n"
            f"  - Candidate A ({orig_entrypoint}) produced: {w.orig_output!r}\n"
            f"  - Candidate B ({mut_entrypoint}) produced: {w.mut_output!r}\n"
            f"  - Divergence reason: {w.reason}"
        )

    return (
        "You generated two candidate Python implementations for two semantically equivalent "
        "specifications of the same function, and differential testing detected a behavioral discrepancy.\n\n"
        f"=== Specification A (entrypoint: {orig_entrypoint}) ===\n"
        f"{orig_prompt.strip()}\n\n"
        f"=== Candidate A ===\n```python\n{(orig_code or '# <extraction/syntax failure>').strip()}\n```\n\n"
        f"=== Specification B (entrypoint: {mut_entrypoint}) ===\n"
        f"{mut_prompt.strip()}\n\n"
        f"=== Candidate B ===\n```python\n{(mut_code or '# <extraction/syntax failure>').strip()}\n```\n\n"
        f"=== Differential Fuzz Witness (Test-Free) ===\n"
        f"{witness_section}\n\n"
        f"Carefully reason about edge cases, loop bounds, boolean logic, and the specification. "
        f"Synthesize ONE unified, bug-free Python implementation named `{orig_entrypoint}` inside a "
        f"single ```python ... ``` code block. Return only the code block."
    )


def evaluate_repaired_verdict(
    orig_exec: ExecutionResult,
    mut_exec: ExecutionResult,
    repaired_exec: ExecutionResult,
) -> OracleVerdict:
    """Determine honest post-repair consistency verdict without allowing broken repairs to game CER."""
    r_st = repaired_exec.status
    if r_st == ExecStatus.PASS:
        return OracleVerdict(
            pair_class=PairConsistencyClass.CONSISTENT_CORRECT,
            is_inconsistent=False,
            orig_status=r_st,
            mut_status=r_st,
            detail="Unified repaired candidate passed all ground-truth tests.",
        )

    # Check against the stronger prior candidate so a regressing repair cannot look consistent
    prior_passed = orig_exec.status == ExecStatus.PASS or mut_exec.status == ExecStatus.PASS
    if prior_passed:
        ref = orig_exec if orig_exec.status == ExecStatus.PASS else mut_exec
        return classify_pair(ref, repaired_exec)

    # Neither prior passed: compare repaired against orig_exec
    return classify_pair(orig_exec, repaired_exec)


def run_metamorphic_repair(
    backend: Any,
    task: dict[str, Any],
    orig_prompt: str,
    mut_prompt: str,
    orig_code: str | None,
    mut_code: str | None,
    orig_entrypoint: str,
    mut_entrypoint: str,
    fuzz_res: FuzzResult,
    pre_risk: float,
    risk_threshold: float,
    orig_exec: ExecutionResult,
    mut_exec: ExecutionResult,
    baseline_verdict: OracleVerdict,
    execute_fn: Any,
    seed: int = 42,
) -> RepairOutcome:
    """Trigger single-model metamorphic self-repair iff the test-free detector flags inconsistency."""
    should_trigger = (fuzz_res.d_func > 0.0) or (pre_risk >= risk_threshold)
    if not should_trigger:
        return RepairOutcome(
            triggered=False,
            trigger_reason="No test-free discrepancy detected (D_func == 0 and risk < threshold).",
            post_verdict=baseline_verdict,
        )

    reason = (
        f"D_func={fuzz_res.d_func:.3f}"
        if fuzz_res.d_func > 0.0
        else f"Calibrated/pre-exec risk={pre_risk:.3f} >= {risk_threshold:.3f}"
    )

    repair_prompt = build_repair_prompt(
        orig_prompt=orig_prompt,
        mut_prompt=mut_prompt,
        orig_code=orig_code,
        mut_code=mut_code,
        orig_entrypoint=orig_entrypoint,
        mut_entrypoint=mut_entrypoint,
        fuzz_res=fuzz_res,
    )

    resp = backend.generate(
        prompt=repair_prompt,
        task_id=task["task_id"],
        variant="repair",
        entrypoint=orig_entrypoint,
        seed=seed,
        context={
            "task": task,
            "orig_code": orig_code,
            "mut_code": mut_code,
            "fuzz_res": fuzz_res,
        },
    )

    repaired_code, _ = extract_python_code(resp.text, expected_entrypoint=orig_entrypoint)
    if repaired_code is not None and mut_entrypoint != orig_entrypoint:
        repaired_code = normalize_entrypoint(repaired_code, mut_entrypoint, orig_entrypoint)

    repaired_exec: ExecutionResult = execute_fn(repaired_code, orig_entrypoint, task["tests"])
    post_verdict = evaluate_repaired_verdict(orig_exec, mut_exec, repaired_exec)

    # Check post-repair test-free fuzz agreement with orig and mut
    fuzz_vs_orig = check_differential_fuzz(
        orig_code=orig_code,
        mut_code=repaired_code,
        prompt=orig_prompt,
        orig_entrypoint=orig_entrypoint,
        mut_entrypoint=orig_entrypoint,
        seed=seed,
    )
    fuzz_vs_mut = check_differential_fuzz(
        orig_code=mut_code,
        mut_code=repaired_code,
        prompt=orig_prompt,
        orig_entrypoint=mut_entrypoint,
        mut_entrypoint=orig_entrypoint,
        seed=seed,
    )

    return RepairOutcome(
        triggered=True,
        trigger_reason=reason,
        repaired_raw=resp.text,
        repaired_code=repaired_code,
        repaired_exec=repaired_exec,
        post_verdict=post_verdict,
        fuzz_agreed_with_orig=(fuzz_vs_orig.d_func == 0.0),
        fuzz_agreed_with_mut=(fuzz_vs_mut.d_func == 0.0),
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        total_tokens=resp.total_tokens,
    )
