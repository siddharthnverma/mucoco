"""Test-free differential fuzzing for functional equivalence (CodeGenUQ-style)."""

from __future__ import annotations

import ast
import math
import random
import re
from dataclasses import dataclass
from typing import Any

from mucoco_guard.sandbox import normalize_entrypoint, run_fuzz_inputs


@dataclass
class FuzzWitness:
    index: int
    args: list[Any]
    kwargs: dict[str, Any]
    orig_output: Any
    mut_output: Any
    reason: str

    def format_input(self) -> str:
        parts = [repr(a) for a in self.args]
        parts.extend(f"{k}={v!r}" for k, v in self.kwargs.items())
        return f"({', '.join(parts)})"


@dataclass
class FuzzResult:
    n_inputs: int
    n_disagreements: int
    d_func: float
    orig_batch_status: str
    mut_batch_status: str
    witness: FuzzWitness | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_inputs": self.n_inputs,
            "n_disagreements": self.n_disagreements,
            "d_func": round(self.d_func, 4),
            "orig_batch_status": self.orig_batch_status,
            "mut_batch_status": self.mut_batch_status,
            "witness": (
                {
                    "index": self.witness.index,
                    "args": self.witness.args,
                    "kwargs": self.witness.kwargs,
                    "formatted_input": self.witness.format_input(),
                    "orig_output": self.witness.orig_output,
                    "mut_output": self.witness.mut_output,
                    "reason": self.witness.reason,
                }
                if self.witness
                else None
            ),
        }


def _parse_signature_types(prompt_or_code: str, entrypoint: str) -> list[tuple[str, str]]:
    """Extract [(param_name, annotation_str), ...] from a function signature via AST."""
    # Try parsing the whole snippet or just the def header line
    candidates = [prompt_or_code]
    for line in prompt_or_code.splitlines():
        if re.match(rf"^\s*def\s+{re.escape(entrypoint)}\s*\(", line):
            candidates.append(line.strip() + "\n    pass")
            break
    # Also try extracting up to the colon of the def
    m = re.search(rf"(def\s+{re.escape(entrypoint)}\s*\([^)]*\)\s*(?:->\s*[^:]+)?\s*:)", prompt_or_code, re.DOTALL)
    if m:
        candidates.insert(0, m.group(1) + "\n    pass")

    for src in candidates:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == entrypoint:
                params: list[tuple[str, str]] = []
                for arg in list(node.args.posonlyargs) + list(node.args.args):
                    ann = ast.unparse(arg.annotation) if arg.annotation else "Any"
                    params.append((arg.arg, ann))
                return params
    return []


def _extract_docstring_examples(prompt: str, entrypoint: str) -> list[list[Any]]:
    """Extract argument tuples from docstring examples like `>>> func(1, [2, 3])` or `func(1, 2) -> 3`."""
    examples: list[list[Any]] = []
    # Match entrypoint(...) calls in docstring
    pattern = re.compile(rf"\b{re.escape(entrypoint)}\s*\(([^()\n]*(?:\([^()\n]*\)[^()\n]*)*)\)")
    for match in pattern.finditer(prompt):
        raw_args = match.group(1).strip()
        # Skip signature definition itself
        prefix = prompt[max(0, match.start() - 10) : match.start()]
        if "def " in prefix:
            continue
        if not raw_args:
            examples.append([])
            continue
        try:
            parsed = ast.literal_eval(f"({raw_args},)")
            if isinstance(parsed, tuple):
                examples.append([_json_safe(x) for x in parsed])
        except Exception:
            continue
    return examples


def _json_safe(val: Any) -> Any:
    if isinstance(val, tuple):
        return [_json_safe(v) for v in val]
    if isinstance(val, list):
        return [_json_safe(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    return val


def _edge_values_for_type(type_str: str, param_name: str, rng: random.Random) -> list[Any]:
    """Generate deterministic edge-case + random values for a Python type annotation."""
    t = type_str.strip().replace(" ", "")
    low = t.lower()

    # Optional / Union
    if "optional[" in low or "|none" in low or "none|" in low:
        inner = re.sub(r"Optional\[(.*)\]", r"\1", t, flags=re.IGNORECASE)
        inner = inner.replace("|None", "").replace("None|", "").strip()
        vals = _edge_values_for_type(inner, param_name, rng)
        return [None] + vals

    if low in {"int", "integer"} or (low == "any" and any(k in param_name.lower() for k in ("n", "num", "k", "count", "idx", "size", "step"))):
        edges = [0, 1, -1, 2, -5, 10, 42, 999]
        rands = [rng.randint(-50, 100) for _ in range(20)]
        return edges + rands

    if low in {"float", "number"}:
        edges = [0.0, 1.0, -1.0, 0.5, -2.5, 3.14, 100.0]
        rands = [round(rng.uniform(-50.0, 50.0), 3) for _ in range(20)]
        return edges + rands

    if low == "bool":
        return [True, False] * 14

    if low in {"str", "string"} or (low == "any" and any(k in param_name.lower() for k in ("s", "str", "text", "word", "char", "pat"))):
        edges = ["", "a", "aa", "ab", "aba", "hello", "Hello World!", "  spaces  ", "a1b2c3", "xyz"]
        alpha = "abcdxyz "
        rands = [
            "".join(rng.choices(alpha, k=rng.randint(0, 10)))
            for _ in range(18)
        ]
        return edges + rands

    if low.startswith(("list[int]", "sequence[int]", "iterable[int]")):
        edges = [[], [0], [1], [-1], [1, 1], [1, 2, 3], [3, 2, 1], [-3, 0, 3, 5], [10, 10, 2, 2]]
        rands = [
            [rng.randint(-20, 30) for _ in range(rng.randint(0, 8))]
            for _ in range(18)
        ]
        return edges + rands

    if low.startswith(("list[float]", "sequence[float]")):
        edges = [[], [0.0], [1.5, -1.5], [1.0, 2.0, 3.0], [3.5, 3.5, 0.0]]
        rands = [
            [round(rng.uniform(-10.0, 10.0), 2) for _ in range(rng.randint(0, 6))]
            for _ in range(22)
        ]
        return edges + rands

    if low.startswith(("list[str]", "sequence[str]")):
        edges = [[], [""], ["a"], ["a", "a"], ["ab", "cd", "ef"], ["hello", "world", ""]]
        words = ["a", "b", "ab", "ba", "cat", "dog", ""]
        rands = [
            [rng.choice(words) for _ in range(rng.randint(0, 6))]
            for _ in range(20)
        ]
        return edges + rands

    if low.startswith(("list[list", "list[tuple")):
        edges = [[], [[]], [[1, 2], [3, 4]], [[0, 0], [1, 1], [0, 0]], [[1, 3], [2, 6], [8, 10]]]
        rands = [
            [[rng.randint(-5, 10), rng.randint(-5, 15)] for _ in range(rng.randint(0, 5))]
            for _ in range(22)
        ]
        return edges + rands

    if low.startswith(("list", "sequence", "iterable")):
        edges = [[], [0], [1, 2], [2, 1, 2], [-1, 0, 1]]
        rands = [
            [rng.randint(-10, 20) for _ in range(rng.randint(0, 7))]
            for _ in range(22)
        ]
        return edges + rands

    if low.startswith("tuple"):
        edges = [[0, 0], [1, 2], [-1, 5], [10, 3]]
        rands = [[rng.randint(-10, 20), rng.randint(-10, 20)] for _ in range(24)]
        return edges + rands

    if low.startswith("dict"):
        edges = [{}, {"a": 1}, {"a": 1, "b": 2}, {"x": 0, "y": -1}]
        keys = ["a", "b", "c", "d"]
        rands = [
            {rng.choice(keys): rng.randint(-5, 10) for _ in range(rng.randint(0, 4))}
            for _ in range(23)
        ]
        return edges + rands

    # Generic fallback
    edges = [0, 1, -1, "", "abc", [], [1, 2, 1]]
    rands = [rng.randint(-10, 20) for _ in range(20)]
    return edges + rands


def synthesize_fuzz_inputs(
    prompt: str,
    entrypoint: str,
    n_inputs: int = 25,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Synthesize edge-case and random fuzz inputs from signature & docstring only."""
    rng = random.Random(seed)
    params = _parse_signature_types(prompt, entrypoint)
    doc_examples = _extract_docstring_examples(prompt, entrypoint)

    inputs: list[dict[str, Any]] = []
    seen_reprs: set[str] = set()

    # 1. Seed with any docstring examples (validating arity matches if known)
    for ex in doc_examples:
        if params and len(ex) != len(params):
            continue
        key = repr(ex)
        if key not in seen_reprs:
            seen_reprs.add(key)
            inputs.append({"args": ex, "kwargs": {}})
        if len(inputs) >= n_inputs:
            return inputs[:n_inputs]

    if not params:
        # Fallback if signature wasn't found
        for val in [0, 1, -1, 5, "", "aba", [], [1, 2, 3]]:
            args = [val]
            key = repr(args)
            if key not in seen_reprs:
                seen_reprs.add(key)
                inputs.append({"args": args, "kwargs": {}})
            if len(inputs) >= n_inputs:
                break
        while len(inputs) < n_inputs:
            inputs.append({"args": [rng.randint(-20, 50)], "kwargs": {}})
        return inputs[:n_inputs]

    # 2. Generate pool per parameter
    pools = [_edge_values_for_type(ann, name, rng) for name, ann in params]
    max_pool = max(len(p) for p in pools)

    # First pass: pair edge cases aligned by index
    for i in range(max_pool):
        if len(inputs) >= n_inputs:
            break
        args = [pool[i % len(pool)] for pool in pools]
        key = repr(args)
        if key not in seen_reprs:
            seen_reprs.add(key)
            inputs.append({"args": args, "kwargs": {}})

    # Second pass: random combinations until n_inputs reached
    attempts = 0
    while len(inputs) < n_inputs and attempts < n_inputs * 10:
        attempts += 1
        args = [rng.choice(pool) for pool in pools]
        key = repr(args)
        if key not in seen_reprs:
            seen_reprs.add(key)
            inputs.append({"args": args, "kwargs": {}})

    while len(inputs) < n_inputs:
        args = [rng.choice(pool) for pool in pools]
        inputs.append({"args": args, "kwargs": {}})

    return inputs[:n_inputs]


def _outputs_equivalent(r1: dict[str, Any], r2: dict[str, Any]) -> tuple[bool, str]:
    """Compare two per-input fuzz execution records."""
    ok1 = bool(r1.get("ok"))
    ok2 = bool(r2.get("ok"))
    if ok1 != ok2:
        return False, "Exception vs return value"
    if not ok1 and not ok2:
        e1 = r1.get("error_type")
        e2 = r2.get("error_type")
        if e1 == e2:
            return True, "Matching exception"
        return False, f"Different exceptions: {e1} vs {e2}"

    v1 = r1.get("value")
    v2 = r2.get("value")
    if _values_close(v1, v2):
        return True, "Equal"
    return False, f"Value divergence: {v1!r} != {v2!r}"


def _values_close(a: Any, b: Any) -> bool:
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            if math.isnan(a) and math.isnan(b):
                return True
            return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_values_close(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_values_close(a[k], b[k]) for k in a)
    return a == b


def _format_result(r: dict[str, Any]) -> Any:
    if r.get("ok"):
        return r.get("value")
    return f"<{r.get('error_type', 'Error')}: {r.get('error_message', '')}>"


def _input_complexity(item: dict[str, Any]) -> int:
    return len(repr(item.get("args", []))) + len(repr(item.get("kwargs", {})))


def check_differential_fuzz(
    orig_code: str | None,
    mut_code: str | None,
    prompt: str,
    orig_entrypoint: str,
    mut_entrypoint: str,
    n_inputs: int = 25,
    seed: int = 42,
    timeout: float = 2.0,
) -> FuzzResult:
    """Run test-free differential fuzzing between C_orig and C_mut."""
    inputs = synthesize_fuzz_inputs(prompt, orig_entrypoint, n_inputs=n_inputs, seed=seed)

    norm_mut_code = (
        normalize_entrypoint(mut_code, mut_entrypoint, orig_entrypoint)
        if mut_code is not None
        else None
    )

    orig_status, orig_res = run_fuzz_inputs(orig_code, orig_entrypoint, inputs, timeout=timeout)
    mut_status, mut_res = run_fuzz_inputs(norm_mut_code, orig_entrypoint, inputs, timeout=timeout)

    n_disagree = 0
    witnesses: list[tuple[int, FuzzWitness]] = []

    for idx, (inp, r1, r2) in enumerate(zip(inputs, orig_res, mut_res)):
        eq, reason = _outputs_equivalent(r1, r2)
        if not eq:
            n_disagree += 1
            w = FuzzWitness(
                index=idx,
                args=inp.get("args", []),
                kwargs=inp.get("kwargs", {}),
                orig_output=_format_result(r1),
                mut_output=_format_result(r2),
                reason=reason,
            )
            witnesses.append((_input_complexity(inp), w))

    # Select minimal complexity witness (tie-breaking by earliest index)
    best_witness = min(witnesses, key=lambda pair: (pair[0], pair[1].index))[1] if witnesses else None
    d_func = n_disagree / len(inputs) if inputs else 0.0

    return FuzzResult(
        n_inputs=len(inputs),
        n_disagreements=n_disagree,
        d_func=d_func,
        orig_batch_status=orig_status,
        mut_batch_status=mut_status,
        witness=best_witness,
    )
