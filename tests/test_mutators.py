"""Tests for all 9 deterministic AST semantic-preserving mutation operators."""

from __future__ import annotations

import ast
import pytest

from mucoco_guard.mutators import ALL_OPERATORS, MutationFamily, OPERATOR_FAMILIES, mutate_code


SAMPLE_CODE = """
def analyze_items(nums: list[int], limit: int) -> int:
    total = 0
    if len(nums) == 0 or limit <= 0:
        return 0
    else:
        for val in nums:
            if not (val <= 0 or val > limit):
                total = total + val
            else:
                total = total + 0
    return total
""".strip()

SAMPLE_TESTS = [
    {"args": [[1, 2, 5, 10], 5], "expected": 8},
    {"args": [[], 5], "expected": 0},
    {"args": [[1, 2], 0], "expected": 0},
    {"args": [[-3, 0, 3, 4], 3], "expected": 3},
    {"args": [[5, 5, 5], 5], "expected": 15},
]


@pytest.mark.parametrize("operator", ALL_OPERATORS)
def test_all_nine_operators_preserve_syntax_and_semantics(operator: str) -> None:
    res = mutate_code(
        SAMPLE_CODE,
        operator=operator,
        entrypoint="analyze_items",
        seed=42,
        test_cases=SAMPLE_TESTS,
        verify_semantics=True,
    )
    assert res.syntax_valid is True, f"{operator} produced invalid syntax: {res.error}"
    assert res.semantics_verified is True, f"{operator} broke semantics: {res.error}"
    assert res.changed is True, f"{operator} was a no-op on sample code"
    ast.parse(res.mutated_code)


def test_operator_family_counts() -> None:
    counts = {fam: 0 for fam in MutationFamily}
    for fam in OPERATOR_FAMILIES.values():
        counts[fam] += 1
    assert counts[MutationFamily.LEXICAL] == 3
    assert counts[MutationFamily.SYNTACTIC] == 3
    assert counts[MutationFamily.LOGICAL] == 3


def test_rename_vars_sequential_and_random_deterministic() -> None:
    r1 = mutate_code(SAMPLE_CODE, "rename_vars_sequential", "analyze_items", seed=7, verify_semantics=False)
    r2 = mutate_code(SAMPLE_CODE, "rename_vars_sequential", "analyze_items", seed=7, verify_semantics=False)
    assert r1.mutated_code == r2.mutated_code
    assert "v0" in r1.mutated_code and "v1" in r1.mutated_code

    rr1 = mutate_code(SAMPLE_CODE, "rename_vars_random", "analyze_items", seed=13, verify_semantics=False)
    rr2 = mutate_code(SAMPLE_CODE, "rename_vars_random", "analyze_items", seed=13, verify_semantics=False)
    assert rr1.mutated_code == rr2.mutated_code
    assert "var_" in rr1.mutated_code


def test_rename_func_literal_updates_recursion() -> None:
    rec_code = """
def fact(n: int) -> int:
    if n <= 1:
        return 1
    else:
        return n * fact(n - 1)
""".strip()
    tests = [{"args": [0], "expected": 1}, {"args": [5], "expected": 120}]
    res = mutate_code(rec_code, "rename_func_literal", "fact", seed=42, test_cases=tests, verify_semantics=True)
    assert res.mutated_entrypoint == "fact_alt"
    assert "def fact_alt(" in res.mutated_code
    assert "fact_alt(n - 1)" in res.mutated_code
    assert res.semantics_verified is True


def test_for_to_while_preserves_continue_break_and_else() -> None:
    loop_code = """
def find_first_even(nums: list[int]) -> int:
    out = -1
    for x in nums:
        if x < 0:
            continue
        if x % 2 == 0:
            out = x
            break
    else:
        out = -99
    return out
""".strip()
    tests = [
        {"args": [[-2, 1, 3, 4, 6]], "expected": 4},
        {"args": [[-2, 1, 3]], "expected": -99},
        {"args": [[]], "expected": -99},
    ]
    res = mutate_code(loop_code, "for_to_while", "find_first_even", test_cases=tests, verify_semantics=True)
    assert res.syntax_valid and res.semantics_verified
    assert "while " in res.mutated_code and "for " not in res.mutated_code


def test_constant_unfold_ignores_booleans() -> None:
    bool_code = """
def flag_check(x: int) -> bool:
    if x > 0:
        return True
    else:
        return False
""".strip()
    tests = [{"args": [1], "expected": True}, {"args": [0], "expected": False}]
    res = mutate_code(bool_code, "constant_unfold", "flag_check", seed=5, test_cases=tests, verify_semantics=True)
    assert res.semantics_verified is True
    assert "True" in res.mutated_code and "False" in res.mutated_code


def test_commutative_swap_does_not_swap_string_concat() -> None:
    str_code = """
def join_tag(a: str, b: str) -> str:
    if a == b:
        return a + b
    else:
        return a + ':' + b
""".strip()
    tests = [{"args": ["hi", "there"], "expected": "hi:there"}, {"args": ["x", "x"], "expected": "xx"}]
    res = mutate_code(str_code, "commutative_swap", "join_tag", test_cases=tests, verify_semantics=True)
    assert res.semantics_verified is True
    assert "b == a" in res.mutated_code
