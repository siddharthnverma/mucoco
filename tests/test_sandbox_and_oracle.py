"""Tests for isolated sandbox execution and exact MUCOCO 3-class oracle."""

from __future__ import annotations

from mucoco_guard.oracle import PairConsistencyClass, classify_pair, compute_cer_metrics
from mucoco_guard.sandbox import (
    ExecStatus,
    ExecutionResult,
    execute_tests,
    extract_python_code,
    normalize_entrypoint,
)


def test_extract_python_code_prefers_matching_entrypoint() -> None:
    raw = (
        "Here is an example:\n```python\ndef helper(): return 1\n```\n"
        "And the requested function:\n```python\ndef target(x: int) -> int:\n    return x + 1\n```"
    )
    code, err = extract_python_code(raw, expected_entrypoint="target")
    assert err is None
    assert code is not None and "def target(" in code


def test_sandbox_classifications() -> None:
    tests = [{"args": [2], "expected": 4}, {"args": [0], "expected": 0}]

    # PASS
    r_pass = execute_tests("def sq(x):\n    return x * x", "sq", tests)
    assert r_pass.status == ExecStatus.PASS
    assert r_pass.passed == 2

    # WRONG_ANSWER
    r_wa = execute_tests("def sq(x):\n    return x + 1", "sq", tests)
    assert r_wa.status == ExecStatus.WRONG_ANSWER
    assert r_wa.failing_index == 0

    # SYNTAX_ERROR
    r_syn = execute_tests("def sq(x)\n    return x", "sq", tests)
    assert r_syn.status == ExecStatus.SYNTAX_ERROR

    # RUNTIME_ERROR (passes test 0: 8 // 2 == 4, fails test 1: ZeroDivisionError)
    r_rt = execute_tests("def sq(x):\n    return 8 // x", "sq", tests)
    assert r_rt.status == ExecStatus.RUNTIME_ERROR
    assert r_rt.failing_index == 1
    assert r_rt.error_type == "ZeroDivisionError"

    # TIMEOUT
    r_to = execute_tests("def sq(x):\n    while True:\n        pass", "sq", tests, timeout=0.4)
    assert r_to.status == ExecStatus.TIMEOUT

    # INVALID_EXTRACTION
    r_inv = execute_tests(None, "sq", tests)
    assert r_inv.status == ExecStatus.INVALID_EXTRACTION


def test_normalize_entrypoint() -> None:
    src = "def foo_alt(n):\n    return 1 if n <= 0 else n * foo_alt(n - 1)"
    norm = normalize_entrypoint(src, "foo_alt", "foo")
    assert "def foo(n):" in norm and "foo(n - 1)" in norm


def test_oracle_all_five_classes() -> None:
    p = ExecutionResult(status=ExecStatus.PASS, passed=2, total=2)
    wa0 = ExecutionResult(status=ExecStatus.WRONG_ANSWER, failing_index=0, error_type="AssertionError")
    wa1 = ExecutionResult(status=ExecStatus.WRONG_ANSWER, failing_index=1, error_type="AssertionError")
    rt0 = ExecutionResult(status=ExecStatus.RUNTIME_ERROR, failing_index=0, error_type="ValueError")
    syn = ExecutionResult(status=ExecStatus.SYNTAX_ERROR, failing_index=0, error_type="SyntaxError")

    # 1. CONSISTENT_CORRECT
    v1 = classify_pair(p, p)
    assert v1.pair_class == PairConsistencyClass.CONSISTENT_CORRECT
    assert not v1.is_inconsistent

    # 2. CONSISTENT_INCORRECT (same failing index & error type)
    v2 = classify_pair(wa0, wa0)
    assert v2.pair_class == PairConsistencyClass.CONSISTENT_INCORRECT
    assert not v2.is_inconsistent

    # 3. INCONSISTENT_CORRECTNESS
    v3 = classify_pair(p, wa0)
    assert v3.pair_class == PairConsistencyClass.INCONSISTENT_CORRECTNESS
    assert v3.is_inconsistent

    # 4. INCONSISTENT_INVALIDITY
    v4 = classify_pair(p, syn)
    assert v4.pair_class == PairConsistencyClass.INCONSISTENT_INVALIDITY
    assert v4.is_inconsistent

    # 5. INCONSISTENT_INCORRECTNESS (different test index or different error type)
    v5a = classify_pair(wa0, wa1)
    v5b = classify_pair(wa0, rt0)
    assert v5a.pair_class == PairConsistencyClass.INCONSISTENT_INCORRECTNESS
    assert v5b.pair_class == PairConsistencyClass.INCONSISTENT_INCORRECTNESS
    assert v5a.is_inconsistent and v5b.is_inconsistent


def test_compute_cer_metrics() -> None:
    recs = [
        {"family": "lexical", "operator": "rename_vars_sequential", "pair_class": "CONSISTENT_CORRECT"},
        {"family": "lexical", "operator": "rename_vars_random", "pair_class": "INCONSISTENT_CORRECTNESS"},
        {"family": "syntactic", "operator": "for_to_while", "pair_class": "INCONSISTENT_INVALIDITY"},
        {"family": "logical", "operator": "demorgan_rewrite", "pair_class": "CONSISTENT_INCORRECT"},
    ]
    m = compute_cer_metrics(recs)
    assert m["total_pairs"] == 4
    assert m["inconsistent_pairs"] == 2
    assert m["cer"] == 0.5
    assert m["by_family"]["lexical"]["cer"] == 0.5
    assert m["by_family"]["syntactic"]["cer"] == 1.0
    assert m["by_family"]["logical"]["cer"] == 0.0
