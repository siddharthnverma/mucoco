"""Tests for differential fuzzer, FASE-AST entropy, calibration primitives, and statistical tests."""

from __future__ import annotations

import numpy as np
import pytest

from mucoco_guard.fuzz_equiv import check_differential_fuzz, synthesize_fuzz_inputs
from mucoco_guard.uncertainty import (
    IsotonicCalibrator,
    PlattCalibrator,
    TemperatureScaler,
    auroc,
    brier_score,
    cross_validate_calibrators,
    expected_calibration_error,
    fase_ast_entropy,
    mcnemar_test,
    risk_coverage_curve,
    summarize_token_logprobs,
)


def test_synthesize_fuzz_inputs_parses_types_and_examples() -> None:
    prompt = '''
def clip_sum(nums: list[int], low: int) -> int:
    """Sum numbers >= low.
    >>> clip_sum([1, 5, 2], 2)
    7
    """
'''
    inputs = synthesize_fuzz_inputs(prompt, "clip_sum", n_inputs=25, seed=42)
    assert len(inputs) == 25
    assert inputs[0]["args"] == [[1, 5, 2], 2]
    assert all(isinstance(it["args"][0], list) and isinstance(it["args"][1], int) for it in inputs)


def test_differential_fuzz_finds_witness_and_agrees_on_equivalent() -> None:
    prompt = "def sum_pos(nums: list[int]) -> int:\n    pass"
    code_ok = "def sum_pos(nums: list[int]) -> int:\n    return sum(x for x in nums if x > 0)"
    code_eq = "def sum_pos_alt(v0: list[int]) -> int:\n    acc = 0\n    for x in v0:\n        if x > 0:\n            acc += x\n    return acc"
    code_bug = "def sum_pos(nums: list[int]) -> int:\n    return sum(x for x in nums if x >= 0) + (1 if len(nums) == 0 else 0)"

    res_eq = check_differential_fuzz(code_ok, code_eq, prompt, "sum_pos", "sum_pos_alt", n_inputs=25)
    assert res_eq.d_func == 0.0
    assert res_eq.witness is None

    res_bug = check_differential_fuzz(code_ok, code_bug, prompt, "sum_pos", "sum_pos", n_inputs=25)
    assert res_bug.d_func > 0.0
    assert res_bug.witness is not None
    assert res_bug.witness.orig_output != res_bug.witness.mut_output


def test_fase_ast_entropy_alpha_invariant() -> None:
    c1 = "def f(nums):\n    total = 0\n    for x in nums:\n        total += x\n    return total"
    c2 = "def f_alt(v0):\n    v1 = 0\n    for v2 in v0:\n        v1 += v2\n    return v1"
    c3 = "def f(nums):\n    if not nums:\n        return -1\n    return len(nums) * 2"

    assert fase_ast_entropy([c1, c2]) == pytest.approx(0.0, abs=1e-9)
    assert fase_ast_entropy([c1, c3]) > 0.2
    assert fase_ast_entropy([c1, c2, c3]) > 0.1


def test_token_uncertainty_with_and_without_logprobs() -> None:
    u_none = summarize_token_logprobs(None)
    assert not u_none.has_logprobs
    assert u_none.token_uncertainty == 0.5

    u_lp = summarize_token_logprobs([-0.05, -0.1, -0.2], [[-0.05, -3.0], [-0.1, -2.5], [-0.2, -1.8]])
    assert u_lp.has_logprobs
    assert 0.0 < u_lp.length_norm_prob < 1.0
    assert 0.0 < u_lp.normalized_entropy < 1.0


def test_pava_isotonic_monotonic_and_cv_calibration() -> None:
    rng = np.random.default_rng(0)
    x = np.linspace(0.05, 0.95, 120)
    probs_true = 1.0 / (1.0 + np.exp(-6.0 * (x - 0.5)))
    y = (rng.random(120) < probs_true).astype(int)

    iso = IsotonicCalibrator().fit(x, y)
    preds = iso.predict(np.linspace(0.0, 1.0, 50))
    assert np.all(np.diff(preds) >= -1e-12), "PAVA output must be monotonically non-decreasing"

    temp = TemperatureScaler().fit(x, y).predict(x)
    platt = PlattCalibrator().fit(x, y).predict(x)
    assert len(temp) == len(x) and len(platt) == len(x)

    cv = cross_validate_calibrators(x, y, n_folds=5, seed=42)
    assert set(cv.keys()) == {"raw", "temperature", "platt", "isotonic"}
    ece_u, _ = expected_calibration_error(cv["isotonic"], y, n_bins=8, adaptive=False)
    ece_a, _ = expected_calibration_error(cv["isotonic"], y, n_bins=8, adaptive=True)
    assert 0.0 <= ece_u <= 1.0 and 0.0 <= ece_a <= 1.0
    assert 0.0 <= brier_score(cv["isotonic"], y) <= 1.0
    assert auroc(x, y) > 0.72


def test_risk_coverage_and_mcnemar() -> None:
    risks = np.array([0.05, 0.10, 0.15, 0.20, 0.80, 0.90, 0.95, 0.99])
    errors = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    rc = risk_coverage_curve(risks, errors, max_abstention=0.50)
    assert rc["risks"][0] == pytest.approx(0.5)
    assert rc["risks"][-1] == pytest.approx(0.0)
    assert rc["aurc"] < 0.5

    m_diff = mcnemar_test([True, True, True, True, False], [False, False, False, True, False])
    assert m_diff["fixed_count"] == 3
    assert m_diff["regressed_count"] == 0
    assert m_diff["p_value"] == pytest.approx(0.25)

    m_same = mcnemar_test([True, False], [True, False])
    assert m_same["p_value"] == 1.0
