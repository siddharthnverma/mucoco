"""Curated 30-task self-contained Python benchmark + HumanEval/MBPP JSONL loader."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any


def _make_task(
    task_id: str,
    entrypoint: str,
    category: str,
    docstring: str,
    reference_code: str,
    tests: list[dict[str, Any]],
) -> dict[str, Any]:
    # Extract signature from reference_code
    tree = ast.parse(reference_code)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entrypoint)
    sig_args = ast.unparse(fn.args)
    ret_ann = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
    signature = f"def {entrypoint}({sig_args}){ret_ann}:"
    prompt = f'{signature}\n    """{docstring}"""'
    return {
        "task_id": task_id,
        "entrypoint": entrypoint,
        "category": category,
        "signature": signature,
        "docstring": docstring,
        "prompt": prompt,
        "reference_code": reference_code.strip(),
        "tests": tests,
    }


BUILTIN_TASKS: list[dict[str, Any]] = [
    _make_task(
        "MG-01",
        "count_valid_peaks",
        "loops_arrays",
        "Return the count of strictly local peaks in `nums` that are also strictly positive.\n"
        "An element nums[i] (0 < i < len(nums) - 1) is a valid peak if nums[i] > 0 and nums[i] > nums[i - 1] and nums[i] > nums[i + 1].\n"
        ">>> count_valid_peaks([1, 3, 2, 4, 1])\n2\n"
        ">>> count_valid_peaks([-1, 0, -1])\n0",
        """def count_valid_peaks(nums: list[int]) -> int:
    total = 0
    if len(nums) < 3:
        return 0
    else:
        for i in range(1, len(nums) - 1):
            curr = nums[i]
            if curr > 0 and (curr > nums[i - 1] and curr > nums[i + 1]):
                total = total + 1
            else:
                total = total + 0
    return total""",
        [
            {"args": [[1, 3, 2, 4, 1]], "expected": 2},
            {"args": [[-1, 0, -1]], "expected": 0},
            {"args": [[]], "expected": 0},
            {"args": [[5]], "expected": 0},
            {"args": [[1, 5]], "expected": 0},
            {"args": [[0, 2, 2, 1]], "expected": 0},
            {"args": [[-5, -2, -6]], "expected": 0},
            {"args": [[0, 1, 0, 2, 0, 3, 0]], "expected": 3},
        ],
    ),
    _make_task(
        "MG-02",
        "sum_even_in_range",
        "math_number",
        "Return the sum of all integers x in `nums` such that `low <= x <= high` and x is even.\n"
        ">>> sum_even_in_range([1, 2, 4, 7, 6], 2, 5)\n6\n"
        ">>> sum_even_in_range([-4, -2, 0, 3], -3, 1)\n-2",
        """def sum_even_in_range(nums: list[int], low: int, high: int) -> int:
    acc = 0
    if low > high:
        return 0
    else:
        for val in nums:
            if val % 2 == 0 and (val >= low and val <= high):
                acc = acc + val
            else:
                acc = acc + 0
    return acc""",
        [
            {"args": [[1, 2, 4, 7, 6], 2, 5], "expected": 6},
            {"args": [[-4, -2, 0, 3], -3, 1], "expected": -2},
            {"args": [[], 0, 10], "expected": 0},
            {"args": [[2, 4, 6], 5, 1], "expected": 0},
            {"args": [[0, 0, 2], 0, 2], "expected": 2},
            {"args": [[-6, -4, -1], -6, -4], "expected": -10},
            {"args": [[1, 3, 5], 0, 10], "expected": 0},
            {"args": [[10, 20, 30], 10, 30], "expected": 60},
        ],
    ),
    _make_task(
        "MG-03",
        "longest_streak_above",
        "loops_arrays",
        "Return the length of the longest contiguous subarray where every element is strictly greater than `threshold` and non-negative.\n"
        ">>> longest_streak_above([1, 5, 6, 2, 7, 8, 9], 3)\n3\n"
        ">>> longest_streak_above([-1, -2, 0], -5)\n1",
        """def longest_streak_above(nums: list[int], threshold: int) -> int:
    best = 0
    curr = 0
    if len(nums) == 0:
        return 0
    else:
        for x in nums:
            if x > threshold and x >= 0:
                curr = curr + 1
                if curr > best:
                    best = curr
                else:
                    best = best
            else:
                curr = 0
    return best""",
        [
            {"args": [[1, 5, 6, 2, 7, 8, 9], 3], "expected": 3},
            {"args": [[-1, -2, 0], -5], "expected": 1},
            {"args": [[], 0], "expected": 0},
            {"args": [[3, 3, 3], 3], "expected": 0},
            {"args": [[4, 5, 6, 7], 0], "expected": 4},
            {"args": [[-3, -2, -1], -10], "expected": 0},
            {"args": [[1, 2, 0, 3, 4], 0], "expected": 2},
            {"args": [[10], 5], "expected": 1},
        ],
    ),
    _make_task(
        "MG-04",
        "count_vowels_non_adjacent",
        "strings",
        "Count characters in `text` that are lowercase or uppercase vowels ('a','e','i','o','u') and NOT equal to the immediately preceding character (case-sensitive).\n"
        ">>> count_vowels_non_adjacent('baab')\n1\n"
        ">>> count_vowels_non_adjacent('aeiou')\n5",
        """def count_vowels_non_adjacent(text: str) -> int:
    vowels = 'aeiouAEIOU'
    count = 0
    prev = ''
    if len(text) == 0:
        return 0
    else:
        for ch in text:
            if ch in vowels and ch != prev:
                count = count + 1
            else:
                count = count + 0
            prev = ch
    return count""",
        [
            {"args": ["baab"], "expected": 1},
            {"args": ["aeiou"], "expected": 5},
            {"args": [""], "expected": 0},
            {"args": ["aaaa"], "expected": 1},
            {"args": ["aAaA"], "expected": 4},
            {"args": ["bcdfg"], "expected": 0},
            {"args": ["hello world"], "expected": 3},
            {"args": ["queue"], "expected": 4},
        ],
    ),
    _make_task(
        "MG-05",
        "clamp_and_sum",
        "math_number",
        "Clamp each integer x in `nums` into `[low, high]` (if x < low -> low; if x > high -> high; else x) and return the sum. If `low > high`, return 0.\n"
        ">>> clamp_and_sum([0, 5, 12], 1, 10)\n16\n"
        ">>> clamp_and_sum([-5, 2], 0, 3)\n2",
        """def clamp_and_sum(nums: list[int], low: int, high: int) -> int:
    total = 0
    if low > high or len(nums) == 0:
        return 0
    else:
        for val in nums:
            if val >= low and val <= high:
                total = total + val
            else:
                if val < low:
                    total = total + low
                else:
                    total = total + high
    return total""",
        [
            {"args": [[0, 5, 12], 1, 10], "expected": 16},
            {"args": [[-5, 2], 0, 3], "expected": 2},
            {"args": [[], 1, 5], "expected": 0},
            {"args": [[1, 2, 3], 5, 2], "expected": 0},
            {"args": [[-10, -5, 0], -3, -1], "expected": -7},
            {"args": [[5, 5, 5], 5, 5], "expected": 15},
            {"args": [[100], 0, 10], "expected": 10},
            {"args": [[-100], -5, 5], "expected": -5},
        ],
    ),
    _make_task(
        "MG-06",
        "unique_sorted_positives",
        "loops_arrays",
        "Return a sorted list of unique integers from `nums` that are strictly positive (> 0) and strictly less than `limit`.\n"
        ">>> unique_sorted_positives([3, -1, 3, 1, 10], 5)\n[1, 3]\n"
        ">>> unique_sorted_positives([0, -2], 5)\n[]",
        """def unique_sorted_positives(nums: list[int], limit: int) -> list[int]:
    result: list[int] = []
    if limit <= 1:
        return []
    else:
        for val in nums:
            if val > 0 and val < limit:
                if val not in result:
                    result.append(val)
                else:
                    result = result
            else:
                result = result
    result.sort()
    return result""",
        [
            {"args": [[3, -1, 3, 1, 10], 5], "expected": [1, 3]},
            {"args": [[0, -2], 5], "expected": []},
            {"args": [[], 10], "expected": []},
            {"args": [[1, 2, 3], 1], "expected": []},
            {"args": [[4, 2, 4, 1, 2], 5], "expected": [1, 2, 4]},
            {"args": [[5, 4, 3], 5], "expected": [3, 4]},
            {"args": [[1], 2], "expected": [1]},
            {"args": [[-5, 0, 2, 2], 3], "expected": [2]},
        ],
    ),
    _make_task(
        "MG-07",
        "count_matching_pairs",
        "algorithms",
        "Count index pairs (i, j) with i < j such that `nums[i] + nums[j] == target` and `nums[i] != nums[j]`.\n"
        ">>> count_matching_pairs([1, 3, 2, 2, 4], 5)\n3\n"
        ">>> count_matching_pairs([2, 2, 2], 4)\n0",
        """def count_matching_pairs(nums: list[int], target: int) -> int:
    pairs = 0
    n = len(nums)
    if n < 2:
        return 0
    else:
        for i in range(0, n):
            for j in range(i + 1, n):
                if nums[i] + nums[j] == target and nums[i] != nums[j]:
                    pairs = pairs + 1
                else:
                    pairs = pairs + 0
    return pairs""",
        [
            {"args": [[1, 3, 2, 2, 4], 5], "expected": 3},
            {"args": [[2, 2, 2], 4], "expected": 0},
            {"args": [[], 0], "expected": 0},
            {"args": [[5], 5], "expected": 0},
            {"args": [[-1, 6, 5, 0], 5], "expected": 2},
            {"args": [[1, 4, 1, 4], 5], "expected": 4},
            {"args": [[0, 0, 1], 1], "expected": 2},
            {"args": [[10, -5, 5, 0], 5], "expected": 2},
        ],
    ),
    _make_task(
        "MG-08",
        "is_balanced_brackets",
        "strings",
        "Return True if string `s` contains balanced parentheses '(' and ')' (ignoring all other characters if `ignore_other` is True; returning False on unknown chars if `ignore_other` is False).\n"
        ">>> is_balanced_brackets('(a + b)', True)\nTrue\n"
        ">>> is_balanced_brackets('(()', False)\nFalse",
        """def is_balanced_brackets(s: str, ignore_other: bool) -> bool:
    depth = 0
    if len(s) == 0:
        return True
    else:
        for ch in s:
            if ch == '(':
                depth = depth + 1
            else:
                if ch == ')':
                    depth = depth - 1
                    if depth < 0:
                        return False
                    else:
                        depth = depth
                else:
                    if not ignore_other and ch != '(':
                        return False
                    else:
                        depth = depth
    return depth == 0""",
        [
            {"args": ["(a + b)", True], "expected": True},
            {"args": ["(()", False], "expected": False},
            {"args": ["", False], "expected": True},
            {"args": [")(", True], "expected": False},
            {"args": ["(())()", False], "expected": True},
            {"args": ["(a)", False], "expected": False},
            {"args": ["abc", True], "expected": True},
            {"args": ["(()())", False], "expected": True},
        ],
    ),
    _make_task(
        "MG-09",
        "second_largest_distinct",
        "algorithms",
        "Return the second largest distinct integer in `nums`. If fewer than 2 distinct integers exist, return `None`.\n"
        ">>> second_largest_distinct([3, 1, 4, 4, 2])\n3\n"
        ">>> second_largest_distinct([5, 5])\nNone",
        """def second_largest_distinct(nums: list[int]) -> int | None:
    first: int | None = None
    second: int | None = None
    if len(nums) < 2:
        return None
    else:
        for val in nums:
            if first is None or val > first:
                if first is not None and val != first:
                    second = first
                else:
                    second = second
                first = val
            else:
                if val != first and (second is None or val > second):
                    second = val
                else:
                    second = second
    return second""",
        [
            {"args": [[3, 1, 4, 4, 2]], "expected": 3},
            {"args": [[5, 5]], "expected": None},
            {"args": [[]], "expected": None},
            {"args": [[1]], "expected": None},
            {"args": [[-10, -20, -5]], "expected": -10},
            {"args": [[1, 2]], "expected": 1},
            {"args": [[2, 1]], "expected": 1},
            {"args": [[0, 0, -1, -1]], "expected": -1},
        ],
    ),
    _make_task(
        "MG-10",
        "run_length_encode_counts",
        "strings",
        "Return a list of `[char, count]` pairs representing run-length encoding of `s` for runs of length >= `min_run` (with `min_run >= 1`).\n"
        ">>> run_length_encode_counts('aaabbc', 2)\n[['a', 3], ['b', 2]]\n"
        ">>> run_length_encode_counts('', 1)\n[]",
        """def run_length_encode_counts(s: str, min_run: int) -> list[list[str | int]]:
    out: list[list[str | int]] = []
    if len(s) == 0 or min_run < 1:
        return []
    else:
        curr = s[0]
        cnt = 0
        for ch in s:
            if ch == curr:
                cnt = cnt + 1
            else:
                if cnt >= min_run:
                    out.append([curr, cnt])
                else:
                    out = out
                curr = ch
                cnt = 1
        if cnt >= min_run:
            out.append([curr, cnt])
        else:
            out = out
    return out""",
        [
            {"args": ["aaabbc", 2], "expected": [["a", 3], ["b", 2]]},
            {"args": ["", 1], "expected": []},
            {"args": ["abc", 1], "expected": [["a", 1], ["b", 1], ["c", 1]]},
            {"args": ["abc", 2], "expected": []},
            {"args": ["aaaa", 3], "expected": [["a", 4]]},
            {"args": ["aabbaa", 2], "expected": [["a", 2], ["b", 2], ["a", 2]]},
            {"args": ["x", 1], "expected": [["x", 1]]},
            {"args": ["aaa", 0], "expected": []},
        ],
    ),
    _make_task(
        "MG-11",
        "filter_divisible_xor",
        "boolean_logic",
        "Return elements of `nums` divisible by EITHER `a` OR `b`, but NOT both (exclusive or). Ignore elements if `a <= 0` or `b <= 0` (return `[]`).\n"
        ">>> filter_divisible_xor([2, 3, 6, 9, 12], 2, 3)\n[2, 3, 9]\n"
        ">>> filter_divisible_xor([4, 6], 0, 2)\n[]",
        """def filter_divisible_xor(nums: list[int], a: int, b: int) -> list[int]:
    res: list[int] = []
    if a <= 0 or b <= 0:
        return []
    else:
        for val in nums:
            div_a = val % a == 0
            div_b = val % b == 0
            if (div_a and not div_b) or (div_b and not div_a):
                res.append(val)
            else:
                res = res
    return res""",
        [
            {"args": [[2, 3, 6, 9, 12], 2, 3], "expected": [2, 3, 9]},
            {"args": [[4, 6], 0, 2], "expected": []},
            {"args": [[], 2, 3], "expected": []},
            {"args": [[0, 2, 3, 6], 2, 3], "expected": [2, 3]},
            {"args": [[-2, -3, -6], 2, 3], "expected": [-2, -3]},
            {"args": [[4, 8, 12], 2, 4], "expected": []},
            {"args": [[5, 10, 15], 3, 5], "expected": [5, 10]},
            {"args": [[1, 7, 11], 2, 3], "expected": []},
        ],
    ),
    _make_task(
        "MG-12",
        "majority_sign",
        "boolean_logic",
        "Return 1 if there are strictly more positive (> 0) than negative (< 0) numbers in `nums`, -1 if strictly more negatives than positives, and 0 on a tie (zeros are ignored).\n"
        ">>> majority_sign([1, -2, 3, 0])\n1\n"
        ">>> majority_sign([-1, 1, 0])\n0",
        """def majority_sign(nums: list[int]) -> int:
    pos = 0
    neg = 0
    if len(nums) == 0:
        return 0
    else:
        for val in nums:
            if val > 0 and val != 0:
                pos = pos + 1
            else:
                if val < 0:
                    neg = neg + 1
                else:
                    pos = pos + 0
    if pos > neg:
        return 1
    else:
        if neg > pos:
            return -1
        else:
            return 0""",
        [
            {"args": [[1, -2, 3, 0]], "expected": 1},
            {"args": [[-1, 1, 0]], "expected": 0},
            {"args": [[]], "expected": 0},
            {"args": [[0, 0, 0]], "expected": 0},
            {"args": [[-5, -1, 2]], "expected": -1},
            {"args": [[10]], "expected": 1},
            {"args": [[-10]], "expected": -1},
            {"args": [[1, 2, -1, -2]], "expected": 0},
        ],
    ),
    _make_task(
        "MG-13",
        "max_subarray_bounded",
        "algorithms",
        "Return the maximum sum of any non-empty contiguous subarray of `nums` whose elements are all <= `cap`. Return 0 if no element is <= `cap` or `nums` is empty.\n"
        ">>> max_subarray_bounded([2, 3, 10, 4, -1, 3], 5)\n6\n"
        ">>> max_subarray_bounded([-5, -2, -8], 0)\n-2",
        """def max_subarray_bounded(nums: list[int], cap: int) -> int:
    found = False
    best = 0
    curr = 0
    if len(nums) == 0:
        return 0
    else:
        for val in nums:
            if val <= cap and (cap >= 0 or cap < 0):
                if not found:
                    found = True
                    curr = val
                    best = val
                else:
                    if curr + val > val:
                        curr = curr + val
                    else:
                        curr = val
                    if curr > best:
                        best = curr
                    else:
                        best = best
            else:
                curr = 0
                found = found
    if found:
        return best
    else:
        return 0""",
        [
            {"args": [[2, 3, 10, 4, -1, 3], 5], "expected": 6},
            {"args": [[-5, -2, -8], 0], "expected": -2},
            {"args": [[], 10], "expected": 0},
            {"args": [[10, 20], 5], "expected": 0},
            {"args": [[1, -2, 3, 4], 4], "expected": 7},
            {"args": [[-3, 10, -1], 5], "expected": -1},
            {"args": [[5, 5, 5], 5], "expected": 15},
            {"args": [[-10], -5], "expected": -10},
        ],
    ),
    _make_task(
        "MG-14",
        "merge_sorted_unique",
        "algorithms",
        "Merge two integer lists `a` and `b` into a single sorted list containing only elements that appear in BOTH lists if `intersect=True`, or in EITHER list if `intersect=False`, without duplicates.\n"
        ">>> merge_sorted_unique([3, 1, 2], [2, 4, 3], True)\n[2, 3]\n"
        ">>> merge_sorted_unique([1, 2], [2, 3], False)\n[1, 2, 3]",
        """def merge_sorted_unique(a: list[int], b: list[int], intersect: bool) -> list[int]:
    out: list[int] = []
    na = len(a)
    nb = len(b)
    if intersect and (na == 0 or nb == 0):
        return []
    else:
        for x in a:
            if intersect:
                if x in b and x not in out:
                    out.append(x)
                else:
                    out = out
            else:
                if x not in out:
                    out.append(x)
                else:
                    out = out
        if not intersect:
            for y in b:
                if y not in out:
                    out.append(y)
                else:
                    out = out
        else:
            out = out
    out.sort()
    return out""",
        [
            {"args": [[3, 1, 2], [2, 4, 3], True], "expected": [2, 3]},
            {"args": [[1, 2], [2, 3], False], "expected": [1, 2, 3]},
            {"args": [[], [1, 2], True], "expected": []},
            {"args": [[], [2, 1], False], "expected": [1, 2]},
            {"args": [[1, 1, 2], [1, 1], True], "expected": [1]},
            {"args": [[-1, 0], [0, 1], True], "expected": [0]},
            {"args": [[-1, 0], [0, 1], False], "expected": [-1, 0, 1]},
            {"args": [[5], [6], True], "expected": []},
        ],
    ),
    _make_task(
        "MG-15",
        "count_digit_anagrams",
        "math_number",
        "Count how many integers in `nums` (ignoring sign if negative) have the exact same sorted multiset of decimal digits as `abs(target)`.\n"
        ">>> count_digit_anagrams([123, 321, -213, 12, 1123], 132)\n3\n"
        ">>> count_digit_anagrams([0, 10, -0], 0)\n2",
        """def count_digit_anagrams(nums: list[int], target: int) -> int:
    key = sorted(str(abs(target)))
    count = 0
    if len(nums) == 0:
        return 0
    else:
        for val in nums:
            digits = sorted(str(abs(val)))
            if digits == key and len(digits) == len(key):
                count = count + 1
            else:
                count = count + 0
    return count""",
        [
            {"args": [[123, 321, -213, 12, 1123], 132], "expected": 3},
            {"args": [[0, 10, -0], 0], "expected": 2},
            {"args": [[], 5], "expected": 0},
            {"args": [[100, 10, 1], 100], "expected": 1},
            {"args": [[-45, 54, 405], -54], "expected": 2},
            {"args": [[7, 7, 7], 7], "expected": 3},
            {"args": [[12, 23], 34], "expected": 0},
            {"args": [[102, 201, 120], 12], "expected": 0},
        ],
    ),
    _make_task(
        "MG-16",
        "rotate_and_filter_positives",
        "loops_arrays",
        "Keep only elements > 0 from `nums`, then rotate the resulting list right by `k` steps (if `k >= 0`) or left by `-k` steps (if `k < 0`).\n"
        ">>> rotate_and_filter_positives([-1, 1, 2, 0, 3], 1)\n[3, 1, 2]\n"
        ">>> rotate_and_filter_positives([1, 2, 3], -1)\n[2, 3, 1]",
        """def rotate_and_filter_positives(nums: list[int], k: int) -> list[int]:
    pos: list[int] = []
    for val in nums:
        if val > 0 and val != 0:
            pos.append(val)
        else:
            pos = pos
    if len(pos) <= 1:
        return pos
    else:
        shift = k % len(pos)
        if shift == 0:
            return pos
        else:
            return pos[-shift:] + pos[:-shift]""",
        [
            {"args": [[-1, 1, 2, 0, 3], 1], "expected": [3, 1, 2]},
            {"args": [[1, 2, 3], -1], "expected": [2, 3, 1]},
            {"args": [[], 3], "expected": []},
            {"args": [[-5, 0, -2], 2], "expected": []},
            {"args": [[7], 10], "expected": [7]},
            {"args": [[1, 2, 3, 4], 4], "expected": [1, 2, 3, 4]},
            {"args": [[1, 2, 3, 4], 6], "expected": [3, 4, 1, 2]},
            {"args": [[1, 2, 3, 4], -2], "expected": [3, 4, 1, 2]},
        ],
    ),
    _make_task(
        "MG-17",
        "is_monotonic_tolerant",
        "boolean_logic",
        "Return True if `nums` is monotonically non-decreasing or non-increasing, allowing at most 1 adjacent step violation (where `strict=False`) or 0 violations (where `strict=True`).\n"
        ">>> is_monotonic_tolerant([1, 3, 2, 4], False)\nTrue\n"
        ">>> is_monotonic_tolerant([1, 3, 2, 4], True)\nFalse",
        """def is_monotonic_tolerant(nums: list[int], strict: bool) -> bool:
    n = len(nums)
    if n <= 2 and n >= 0:
        return True
    else:
        inc_viol = 0
        dec_viol = 0
        for i in range(1, len(nums)):
            if nums[i] < nums[i - 1]:
                inc_viol = inc_viol + 1
            else:
                inc_viol = inc_viol + 0
            if nums[i] > nums[i - 1]:
                dec_viol = dec_viol + 1
            else:
                dec_viol = dec_viol + 0
        limit = 0 if strict else 1
        return inc_viol <= limit or dec_viol <= limit""",
        [
            {"args": [[1, 3, 2, 4], False], "expected": True},
            {"args": [[1, 3, 2, 4], True], "expected": False},
            {"args": [[], True], "expected": True},
            {"args": [[5, 1], True], "expected": True},
            {"args": [[5, 4, 4, 2], True], "expected": True},
            {"args": [[1, 5, 2, 6, 3], False], "expected": False},
            {"args": [[3, 2, 5, 1], False], "expected": True},
            {"args": [[1, 2, 3, 4], True], "expected": True},
        ],
    ),
    _make_task(
        "MG-18",
        "word_score_filter",
        "strings",
        "Split `sentence` on whitespace and return the sum of lengths of words whose length is >= `min_len` and that start with an alphabetic character.\n"
        ">>> word_score_filter('hi 123 code world', 4)\n9\n"
        ">>> word_score_filter('', 2)\n0",
        """def word_score_filter(sentence: str, min_len: int) -> int:
    total = 0
    if len(sentence.strip()) == 0 or min_len < 0:
        return 0
    else:
        for word in sentence.split():
            if len(word) >= min_len and word[0].isalpha():
                total = total + len(word)
            else:
                total = total + 0
    return total""",
        [
            {"args": ["hi 123 code world", 4], "expected": 9},
            {"args": ["", 2], "expected": 0},
            {"args": ["   ", 1], "expected": 0},
            {"args": ["1abc 2def a123", 4], "expected": 4},
            {"args": ["a bb ccc", 2], "expected": 5},
            {"args": ["Hello!", 5], "expected": 6},
            {"args": ["x", 1], "expected": 1},
            {"args": ["test", -1], "expected": 0},
        ],
    ),
    _make_task(
        "MG-19",
        "gcd_of_filtered",
        "math_number",
        "Compute the greatest common divisor (GCD) of all positive (> 0) integers in `nums`. Return 0 if no positive integers exist.\n"
        ">>> gcd_of_filtered([-4, 12, 18, 0, 24])\n6\n"
        ">>> gcd_of_filtered([-5, 0])\n0",
        """def gcd_of_filtered(nums: list[int]) -> int:
    acc = 0
    if len(nums) == 0:
        return 0
    else:
        for val in nums:
            if val > 0 and val != 0:
                if acc == 0:
                    acc = val
                else:
                    a = acc
                    b = val
                    while b != 0:
                        tmp = a % b
                        a = b
                        b = tmp
                    acc = a
            else:
                acc = acc
    return acc""",
        [
            {"args": [[-4, 12, 18, 0, 24]], "expected": 6},
            {"args": [[-5, 0]], "expected": 0},
            {"args": [[]], "expected": 0},
            {"args": [[7]], "expected": 7},
            {"args": [[15, 25, 35]], "expected": 5},
            {"args": [[7, 13]], "expected": 1},
            {"args": [[0, 0, 10, 20]], "expected": 10},
            {"args": [[-12, -18]], "expected": 0},
        ],
    ),
    _make_task(
        "MG-20",
        "binary_gap_max",
        "math_number",
        "Return the length of the longest sequence of consecutive zeros surrounded by ones in the binary representation of positive integer `n`. Return 0 if `n <= 0` or no gap exists.\n"
        ">>> binary_gap_max(529)\n4\n"
        ">>> binary_gap_max(32)\n0",
        """def binary_gap_max(n: int) -> int:
    best = 0
    curr = 0
    seen_one = False
    if n <= 0:
        return 0
    else:
        bits = bin(n)[2:]
        for ch in bits:
            if ch == '1':
                if seen_one and curr > best:
                    best = curr
                else:
                    best = best
                seen_one = True
                curr = 0
            else:
                if seen_one:
                    curr = curr + 1
                else:
                    curr = 0
    return best""",
        [
            {"args": [529], "expected": 4},
            {"args": [32], "expected": 0},
            {"args": [0], "expected": 0},
            {"args": [-9], "expected": 0},
            {"args": [9], "expected": 2},
            {"args": [15], "expected": 0},
            {"args": [1041], "expected": 5},
            {"args": [1], "expected": 0},
        ],
    ),
    _make_task(
        "MG-21",
        "intervals_overlap_count",
        "algorithms",
        "Given a list of `[start, end]` intervals (inclusive, ignoring malformed ones where `start > end`), return the maximum number of intervals that contain the integer point `query`.\n"
        ">>> intervals_overlap_count([[1, 5], [3, 7], [6, 9], [5, 2]], 4)\n2\n"
        ">>> intervals_overlap_count([], 0)\n0",
        """def intervals_overlap_count(intervals: list[list[int]], query: int) -> int:
    hits = 0
    if len(intervals) == 0:
        return 0
    else:
        for iv in intervals:
            if len(iv) >= 2 and iv[0] <= iv[1]:
                if query >= iv[0] and query <= iv[1]:
                    hits = hits + 1
                else:
                    hits = hits + 0
            else:
                hits = hits + 0
    return hits""",
        [
            {"args": [[[1, 5], [3, 7], [6, 9], [5, 2]], 4], "expected": 2},
            {"args": [[], 0], "expected": 0},
            {"args": [[[1, 3], [3, 5]], 3], "expected": 2},
            {"args": [[[5, 1]], 3], "expected": 0},
            {"args": [[[-5, 0], [-2, 2]], -2], "expected": 2},
            {"args": [[[0, 0]], 0], "expected": 1},
            {"args": [[[1, 2], [4, 5]], 3], "expected": 0},
            {"args": [[[-10, 10], [-5, 5], [0, 0]], 0], "expected": 3},
        ],
    ),
    _make_task(
        "MG-22",
        "compress_spaces_title",
        "strings",
        "Collapse consecutive whitespace in `text` to a single space, strip leading/trailing whitespace, and capitalize words whose length >= `min_cap_len` (keeping shorter words lowercase).\n"
        ">>> compress_spaces_title('  the   QUICK  fox ', 4)\n'the Quick fox'\n"
        ">>> compress_spaces_title('   ', 2)\n''",
        """def compress_spaces_title(text: str, min_cap_len: int) -> str:
    words = text.split()
    out: list[str] = []
    if len(words) == 0 or min_cap_len < 0:
        return ''
    else:
        for w in words:
            if len(w) >= min_cap_len and w[0].isalpha():
                out.append(w[0].upper() + w[1:].lower())
            else:
                out.append(w.lower())
    return ' '.join(out)""",
        [
            {"args": ["  the   QUICK  fox ", 4], "expected": "the Quick fox"},
            {"args": ["   ", 2], "expected": ""},
            {"args": ["a b c", 1], "expected": "A B C"},
            {"args": ["HELLO world", 6], "expected": "hello world"},
            {"args": ["123abc test", 3], "expected": "123abc Test"},
            {"args": ["", 0], "expected": ""},
            {"args": ["foo", -1], "expected": ""},
            {"args": ["  ONE   two ", 3], "expected": "One Two"},
        ],
    ),
    _make_task(
        "MG-23",
        "count_inversions_bounded",
        "algorithms",
        "Count pairs (i, j) with i < j in `nums` such that `nums[i] > nums[j]` and `nums[i] - nums[j] <= max_diff`.\n"
        ">>> count_inversions_bounded([5, 3, 1, 4], 2)\n3\n"
        ">>> count_inversions_bounded([1, 2, 3], 5)\n0",
        """def count_inversions_bounded(nums: list[int], max_diff: int) -> int:
    inv = 0
    n = len(nums)
    if n < 2 or max_diff < 1:
        return 0
    else:
        for i in range(0, n):
            for j in range(i + 1, n):
                diff = nums[i] - nums[j]
                if diff > 0 and diff <= max_diff:
                    inv = inv + 1
                else:
                    inv = inv + 0
    return inv""",
        [
            {"args": [[5, 3, 1, 4], 2], "expected": 3},
            {"args": [[1, 2, 3], 5], "expected": 0},
            {"args": [[], 3], "expected": 0},
            {"args": [[5, 1], 0], "expected": 0},
            {"args": [[3, 2, 1], 1], "expected": 2},
            {"args": [[3, 2, 1], 2], "expected": 3},
            {"args": [[2, 2, 2], 1], "expected": 0},
            {"args": [[0, -1, -3], 2], "expected": 2},
        ],
    ),
    _make_task(
        "MG-24",
        "eval_rpn_safe",
        "algorithms",
        "Evaluate a Reverse Polish Notation token list supporting '+', '-', '*' (return None if stack underflows or an unknown token appears or result list is not length 1).\n"
        ">>> eval_rpn_safe(['2', '3', '+', '4', '*'])\n20\n"
        ">>> eval_rpn_safe(['1', '+'])\nNone",
        """def eval_rpn_safe(tokens: list[str]) -> int | None:
    stack: list[int] = []
    if len(tokens) == 0:
        return None
    else:
        for tok in tokens:
            if tok == '+' or tok == '-' or tok == '*':
                if len(stack) < 2:
                    return None
                else:
                    b = stack.pop()
                    a = stack.pop()
                    if tok == '+':
                        stack.append(a + b)
                    else:
                        if tok == '-':
                            stack.append(a - b)
                        else:
                            stack.append(a * b)
            else:
                if tok.lstrip('-').isdigit() and tok != '-':
                    stack.append(int(tok))
                else:
                    return None
    if len(stack) == 1:
        return stack[0]
    else:
        return None""",
        [
            {"args": [["2", "3", "+", "4", "*"]], "expected": 20},
            {"args": [["1", "+"]], "expected": None},
            {"args": [[]], "expected": None},
            {"args": [["5", "1", "-"]], "expected": 4},
            {"args": [["-2", "3", "*"]], "expected": -6},
            {"args": [["1", "2"]], "expected": None},
            {"args": [["3", "abc", "+"]], "expected": None},
            {"args": [["42"]], "expected": 42},
        ],
    ),
    _make_task(
        "MG-25",
        "dict_merge_sum",
        "loops_arrays",
        "Merge two `dict[str, int]` mappings by summing values for shared keys, keeping only keys whose final summed value is >= `min_val`.\n"
        ">>> dict_merge_sum({'a': 2, 'b': -1}, {'a': 3, 'c': 1}, 1)\n{'a': 5, 'c': 1}\n"
        ">>> dict_merge_sum({}, {}, 0)\n{}",
        """def dict_merge_sum(d1: dict[str, int], d2: dict[str, int], min_val: int) -> dict[str, int]:
    merged: dict[str, int] = {}
    for k in d1:
        merged[k] = d1[k]
    for k in d2:
        if k in merged:
            merged[k] = merged[k] + d2[k]
        else:
            merged[k] = d2[k]
    out: dict[str, int] = {}
    if len(merged) == 0 and len(out) == 0:
        return {}
    else:
        for k in merged:
            if merged[k] >= min_val:
                out[k] = merged[k]
            else:
                out = out
    return out""",
        [
            {"args": [{"a": 2, "b": -1}, {"a": 3, "c": 1}, 1], "expected": {"a": 5, "c": 1}},
            {"args": [{}, {}, 0], "expected": {}},
            {"args": [{"x": -5}, {"x": 5}, 0], "expected": {"x": 0}},
            {"args": [{"x": -5}, {"x": 5}, 1], "expected": {}},
            {"args": [{"a": 10}, {}, 5], "expected": {"a": 10}},
            {"args": [{}, {"b": -2}, -5], "expected": {"b": -2}},
            {"args": [{"a": 1, "b": 2}, {"b": -3, "c": 0}, 0], "expected": {"a": 1, "c": 0}},
            {"args": [{"k": 3}, {"k": 4}, 7], "expected": {"k": 7}},
        ],
    ),
    _make_task(
        "MG-26",
        "weighted_prefix_hits",
        "loops_arrays",
        "Return the number of indices i where the prefix sum `nums[0] + ... + nums[i]` is strictly positive AND strictly divisible by `divisor` (return 0 if `divisor <= 0`).\n"
        ">>> weighted_prefix_hits([2, 4, -3, 3], 3)\n3\n"
        ">>> weighted_prefix_hits([1, 2], 0)\n0",
        """def weighted_prefix_hits(nums: list[int], divisor: int) -> int:
    hits = 0
    running = 0
    if divisor <= 0 or len(nums) == 0:
        return 0
    else:
        for val in nums:
            running = running + val
            if running > 0 and running % divisor == 0:
                hits = hits + 1
            else:
                hits = hits + 0
    return hits""",
        [
            {"args": [[2, 4, -3, 3], 3], "expected": 3},
            {"args": [[1, 2], 0], "expected": 0},
            {"args": [[], 2], "expected": 0},
            {"args": [[-3, 3, 3], 3], "expected": 1},
            {"args": [[3, 0, 3], 3], "expected": 3},
            {"args": [[-6, -6], 3], "expected": 0},
            {"args": [[1, 1, 1, 1], 2], "expected": 2},
            {"args": [[5], -5], "expected": 0},
        ],
    ),
    _make_task(
        "MG-27",
        "hamming_mismatch_indices",
        "strings",
        "Compare strings `a` and `b` up to `min(len(a), len(b))` and return the list of indices where characters differ (case-insensitive if `ignore_case=True`, case-sensitive otherwise).\n"
        ">>> hamming_mismatch_indices('Abc', 'aXc', True)\n[1]\n"
        ">>> hamming_mismatch_indices('Abc', 'abc', False)\n[0]",
        """def hamming_mismatch_indices(a: str, b: str, ignore_case: bool) -> list[int]:
    diffs: list[int] = []
    limit = len(a) if len(a) < len(b) else len(b)
    if limit == 0 and len(diffs) == 0:
        return []
    else:
        for i in range(0, limit):
            ca = a[i].lower() if ignore_case else a[i]
            cb = b[i].lower() if ignore_case else b[i]
            if ca != cb:
                diffs.append(i)
            else:
                diffs = diffs
    return diffs""",
        [
            {"args": ["Abc", "aXc", True], "expected": [1]},
            {"args": ["Abc", "abc", False], "expected": [0]},
            {"args": ["", "abc", True], "expected": []},
            {"args": ["abc", "abcdef", False], "expected": []},
            {"args": ["xyz", "XYZ", True], "expected": []},
            {"args": ["xyz", "XYZ", False], "expected": [0, 1, 2]},
            {"args": ["a", "b", False], "expected": [0]},
            {"args": ["hello", "hxll", True], "expected": [1]},
        ],
    ),
    _make_task(
        "MG-28",
        "sum_prime_indices",
        "math_number",
        "Return the sum of elements in `nums` located at prime indices (2, 3, 5, 7, ...).\n"
        ">>> sum_prime_indices([10, 20, 30, 40, 50, 60])\n130\n"
        ">>> sum_prime_indices([1, 2])\n0",
        """def sum_prime_indices(nums: list[int]) -> int:
    total = 0
    n = len(nums)
    if n <= 2 and n >= 0:
        return 0
    else:
        for idx in range(2, len(nums)):
            is_prime = True
            d = 2
            while d * d <= idx:
                if idx % d == 0:
                    is_prime = False
                else:
                    is_prime = is_prime
                d = d + 1
            if is_prime and idx >= 2:
                total = total + nums[idx]
            else:
                total = total + 0
    return total""",
        [
            {"args": [[10, 20, 30, 40, 50, 60]], "expected": 130},
            {"args": [[1, 2]], "expected": 0},
            {"args": [[]], "expected": 0},
            {"args": [[0, 0, 5, 7, 100, 11]], "expected": 23},
            {"args": [[1, 1, 1, 1, 1, 1, 1, 1]], "expected": 4},
            {"args": [[100, 200, -5]], "expected": -5},
            {"args": [[1, 2, 3, 4]], "expected": 7},
            {"args": [[0] * 10], "expected": 0},
        ],
    ),
    _make_task(
        "MG-29",
        "partition_even_odd_sum",
        "loops_arrays",
        "Return `[even_sum, odd_sum]` for integers in `nums` that are strictly greater than `min_val`.\n"
        ">>> partition_even_odd_sum([1, 2, 3, 4, 5], 1)\n[6, 8]\n"
        ">>> partition_even_odd_sum([], 0)\n[0, 0]",
        """def partition_even_odd_sum(nums: list[int], min_val: int) -> list[int]:
    even_s = 0
    odd_s = 0
    if len(nums) == 0 and min_val == min_val:
        return [0, 0]
    else:
        for val in nums:
            if val > min_val:
                if val % 2 == 0:
                    even_s = even_s + val
                else:
                    odd_s = odd_s + val
            else:
                even_s = even_s + 0
    return [even_s, odd_s]""",
        [
            {"args": [[1, 2, 3, 4, 5], 1], "expected": [6, 8]},
            {"args": [[], 0], "expected": [0, 0]},
            {"args": [[-4, -3, -2, -1], -5], "expected": [-6, -4]},
            {"args": [[2, 4, 6], 10], "expected": [0, 0]},
            {"args": [[0, 1, 2], -1], "expected": [2, 1]},
            {"args": [[1, 1, 1], 0], "expected": [0, 3]},
            {"args": [[2, 2], 1], "expected": [4, 0]},
            {"args": [[-2, 0, 2], -2], "expected": [2, 0]},
        ],
    ),
    _make_task(
        "MG-30",
        "validate_password_rules",
        "boolean_logic",
        "Return True if `pwd` has length >= `min_len`, contains at least one digit, contains at least one uppercase letter, and contains no spaces.\n"
        ">>> validate_password_rules('Abc123', 6)\nTrue\n"
        ">>> validate_password_rules('abc 12', 6)\nFalse",
        """def validate_password_rules(pwd: str, min_len: int) -> bool:
    has_digit = False
    has_upper = False
    has_space = False
    if len(pwd) < min_len or min_len < 1:
        return False
    else:
        for ch in pwd:
            if ch.isdigit():
                has_digit = True
            else:
                has_digit = has_digit
            if ch.isupper():
                has_upper = True
            else:
                has_upper = has_upper
            if ch == ' ':
                has_space = True
            else:
                has_space = has_space
    return has_digit and has_upper and not has_space""",
        [
            {"args": ["Abc123", 6], "expected": True},
            {"args": ["abc 12", 6], "expected": False},
            {"args": ["", 1], "expected": False},
            {"args": ["Ab1", 4], "expected": False},
            {"args": ["abcdef1", 6], "expected": False},
            {"args": ["ABCDEF", 6], "expected": False},
            {"args": ["A1 B2c", 5], "expected": False},
            {"args": ["Z9xxxx", 6], "expected": True},
        ],
    ),
]


def load_tasks(dataset_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load built-in 30-task benchmark or an external HumanEval/MBPP JSONL file."""
    if dataset_path is None:
        return BUILTIN_TASKS

    p = Path(dataset_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {p}")

    tasks: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            task_id = str(row.get("task_id", f"EXT-{idx + 1:02d}"))
            entrypoint = row.get("entry_point") or row.get("entrypoint")
            prompt = row.get("prompt") or row.get("text", "")
            if not entrypoint:
                # Infer entrypoint from first def in prompt
                try:
                    t = ast.parse(prompt + "\n    pass")
                    fns = [n.name for n in t.body if isinstance(n, ast.FunctionDef)]
                    entrypoint = fns[0] if fns else "solution"
                except SyntaxError:
                    entrypoint = "solution"

            canonical = row.get("canonical_solution") or row.get("reference_code") or ""
            if canonical and f"def {entrypoint}" not in canonical:
                reference_code = f"{prompt.rstrip()}\n{canonical}"
            else:
                reference_code = canonical or f"{prompt.rstrip()}\n    pass"

            tests = row.get("tests") or []
            if not tests and row.get("test"):
                # HumanEval-style check(candidate) or MBPP assert_list
                test_src = row["test"]
                if isinstance(test_src, str):
                    tests = [{"assert_stmt": f"{test_src}\ncheck({entrypoint})"}] if "def check(" in test_src else [{"assert_stmt": test_src}]
            elif not tests and row.get("test_list"):
                tests = [{"assert_stmt": stmt} for stmt in row["test_list"]]

            tasks.append({
                "task_id": task_id,
                "entrypoint": entrypoint,
                "category": str(row.get("category", "external")),
                "signature": f"def {entrypoint}(...):",
                "docstring": prompt,
                "prompt": prompt,
                "reference_code": reference_code,
                "tests": tests,
            })
    return tasks
