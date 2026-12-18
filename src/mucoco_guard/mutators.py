"""Deterministic Python AST semantic-preserving mutation engine across all 3 MUCOCO families."""

from __future__ import annotations

import ast
import builtins
import copy
import keyword
import random
from dataclasses import dataclass
from enum import Enum
from typing import Any

from mucoco_guard.sandbox import ExecStatus, execute_tests


class MutationFamily(str, Enum):
    LEXICAL = "lexical"
    SYNTACTIC = "syntactic"
    LOGICAL = "logical"


OPERATOR_FAMILIES: dict[str, MutationFamily] = {
    "rename_vars_sequential": MutationFamily.LEXICAL,
    "rename_vars_random": MutationFamily.LEXICAL,
    "rename_func_literal": MutationFamily.LEXICAL,
    "for_to_while": MutationFamily.SYNTACTIC,
    "for_to_enumerate": MutationFamily.SYNTACTIC,
    "if_else_branch_flip": MutationFamily.SYNTACTIC,
    "demorgan_rewrite": MutationFamily.LOGICAL,
    "commutative_swap": MutationFamily.LOGICAL,
    "constant_unfold": MutationFamily.LOGICAL,
}

ALL_OPERATORS: list[str] = list(OPERATOR_FAMILIES.keys())

_PROTECTED_NAMES: frozenset[str] = (
    frozenset(dir(builtins))
    | frozenset(keyword.kwlist)
    | frozenset({"self", "cls", "True", "False", "None"})
)


@dataclass
class MutationResult:
    operator: str
    family: MutationFamily
    original_code: str
    mutated_code: str
    original_entrypoint: str
    mutated_entrypoint: str
    changed: bool
    syntax_valid: bool
    semantics_verified: bool | None = None
    error: str | None = None


def _collect_module_protected_names(tree: ast.Module) -> set[str]:
    protected = set(_PROTECTED_NAMES)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            protected.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                protected.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                protected.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    protected.add(tgt.id)
    return protected


def _collect_local_vars(fn: ast.FunctionDef, module_protected: set[str]) -> list[str]:
    """Collect local variable and parameter names in deterministic order."""
    ordered: list[str] = []
    seen: set[str] = set()
    excluded: set[str] = set(module_protected) | {fn.name}

    def _add(name: str | None) -> None:
        if name and name not in excluded and name not in seen and not name.startswith("__"):
            seen.add(name)
            ordered.append(name)

    # Collect global/nonlocal declarations to exclude
    for node in ast.walk(fn):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            excluded.update(node.names)

    # Parameters first
    args = fn.args
    for arg in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
        _add(arg.arg)
    if args.vararg:
        _add(args.vararg.arg)
    if args.kwarg:
        _add(args.kwarg.arg)

    # Store targets and loop/comprehension/except bindings in source order
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            _add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            _add(node.name)
        elif isinstance(node, ast.FunctionDef) and node is not fn:
            excluded.add(node.name)

    return [n for n in ordered if n not in excluded]


class _VarRenamer(ast.NodeTransformer):
    def __init__(self, mode: str, seed: int, module_protected: set[str]) -> None:
        self.mode = mode
        self.rng = random.Random(seed)
        self.module_protected = module_protected
        self.mapping: dict[str, str] = {}

    def _build_mapping(self, local_vars: list[str], existing: set[str]) -> dict[str, str]:
        used = set(existing) | self.module_protected
        mapping: dict[str, str] = {}
        seq_idx = 0
        for var in local_vars:
            if self.mode == "sequential":
                while f"v{seq_idx}" in used:
                    seq_idx += 1
                new_name = f"v{seq_idx}"
                seq_idx += 1
            else:
                while True:
                    suffix = "".join(self.rng.choices("abcdefghjkmnpqrstuvwxyz23456789", k=4))
                    new_name = f"var_{suffix}"
                    if new_name not in used:
                        break
            used.add(new_name)
            mapping[var] = new_name
        return mapping

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        # Only build a fresh mapping at top-level function definitions
        if self.mapping:
            return self.generic_visit(node)
        local_vars = _collect_local_vars(node, self.module_protected)
        all_names = {
            n.id for n in ast.walk(node) if isinstance(n, ast.Name)
        }
        self.mapping = self._build_mapping(local_vars, all_names)
        try:
            # Rename parameter declarations
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
                + ([node.args.vararg] if node.args.vararg else [])
                + ([node.args.kwarg] if node.args.kwarg else [])
            ):
                if arg.arg in self.mapping:
                    arg.arg = self.mapping[arg.arg]
            return self.generic_visit(node)
        finally:
            self.mapping = {}

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.mapping:
            node.id = self.mapping[node.id]
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        if node.name and node.name in self.mapping:
            node.name = self.mapping[node.name]
        return self.generic_visit(node)


class _FuncLiteralRenamer(ast.NodeTransformer):
    def __init__(self, orig_name: str, new_name: str) -> None:
        self.orig_name = orig_name
        self.new_name = new_name

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        if node.name == self.orig_name:
            node.name = self.new_name
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == self.orig_name:
            node.id = self.new_name
        return node


class _ForToWhileTransformer(ast.NodeTransformer):
    def __init__(self) -> None:
        self.counter = 0

    def _transform_block(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for s in stmts:
            res = self.visit(s)
            if isinstance(res, list):
                out.extend(res)
            elif res is not None:
                out.append(res)
        return out

    def visit_For(self, node: ast.For) -> Any:
        # Transform nested loops first and flatten statement lists
        node.body = self._transform_block(node.body)
        node.orelse = self._transform_block(node.orelse)

        idx = self.counter
        self.counter += 1
        iter_var = f"_iter_{idx}"
        done_var = f"_done_{idx}"

        assign_iter = ast.Assign(
            targets=[ast.Name(id=iter_var, ctx=ast.Store())],
            value=ast.Call(func=ast.Name(id="iter", ctx=ast.Load()), args=[node.iter], keywords=[]),
        )
        assign_done = ast.Assign(
            targets=[ast.Name(id=done_var, ctx=ast.Store())],
            value=ast.Constant(value=False),
        )
        try_next = ast.Try(
            body=[
                ast.Assign(
                    targets=[node.target],
                    value=ast.Call(
                        func=ast.Name(id="next", ctx=ast.Load()),
                        args=[ast.Name(id=iter_var, ctx=ast.Load())],
                        keywords=[],
                    ),
                )
            ],
            handlers=[
                ast.ExceptHandler(
                    type=ast.Name(id="StopIteration", ctx=ast.Load()),
                    name=None,
                    body=[
                        ast.Assign(
                            targets=[ast.Name(id=done_var, ctx=ast.Store())],
                            value=ast.Constant(value=True),
                        ),
                        ast.Continue(),
                    ],
                )
            ],
            orelse=[],
            finalbody=[],
        )
        while_node = ast.While(
            test=ast.UnaryOp(op=ast.Not(), operand=ast.Name(id=done_var, ctx=ast.Load())),
            body=[try_next] + node.body,
            orelse=node.orelse,
        )
        return [assign_iter, assign_done, while_node]


class _ForToEnumerateTransformer(ast.NodeTransformer):
    def __init__(self) -> None:
        self.counter = 0

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        # Skip if already iterating over enumerate(...)
        if (
            isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "enumerate"
        ):
            return node
        idx_var = f"_enum_idx_{self.counter}"
        self.counter += 1
        node.target = ast.Tuple(
            elts=[ast.Name(id=idx_var, ctx=ast.Store()), node.target],
            ctx=ast.Store(),
        )
        node.iter = ast.Call(
            func=ast.Name(id="enumerate", ctx=ast.Load()),
            args=[node.iter],
            keywords=[],
        )
        return node


class _IfElseBranchFlipTransformer(ast.NodeTransformer):
    def visit_If(self, node: ast.If) -> ast.AST:
        self.generic_visit(node)
        negated = ast.UnaryOp(op=ast.Not(), operand=node.test)
        old_body = node.body
        old_orelse = node.orelse if node.orelse else [ast.Pass()]
        node.test = negated
        node.body = old_orelse
        node.orelse = old_body
        return node


class _DeMorganTransformer(ast.NodeTransformer):
    """Apply De Morgan's laws without introducing type changes on non-boolean expressions."""

    def _is_not(self, expr: ast.expr) -> ast.expr | None:
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            return expr.operand
        return None

    def _flip_boolop(self, op: ast.boolop) -> ast.boolop:
        return ast.Or() if isinstance(op, ast.And) else ast.And()

    def _rewrite_bool_test(self, expr: ast.expr) -> ast.expr:
        # Rewrite not (A and/or B) -> (not A) or/and (not B)
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            inner = expr.operand
            if isinstance(inner, ast.BoolOp):
                return ast.BoolOp(
                    op=self._flip_boolop(inner.op),
                    values=[ast.UnaryOp(op=ast.Not(), operand=v) for v in inner.values],
                )
        # Rewrite (not A) op (not B) -> not (A flipped_op B)
        if isinstance(expr, ast.BoolOp) and all(self._is_not(v) is not None for v in expr.values):
            stripped = [self._is_not(v) for v in expr.values]
            return ast.UnaryOp(
                op=ast.Not(),
                operand=ast.BoolOp(
                    op=self._flip_boolop(expr.op),
                    values=stripped,  # type: ignore[arg-type]
                ),
            )
        # Rewrite bare BoolOp in guaranteed boolean context (if/while test) via double negation
        if isinstance(expr, ast.BoolOp):
            return ast.UnaryOp(
                op=ast.Not(),
                operand=ast.BoolOp(
                    op=self._flip_boolop(expr.op),
                    values=[ast.UnaryOp(op=ast.Not(), operand=v) for v in expr.values],
                ),
            )
        return expr

    def visit_If(self, node: ast.If) -> ast.AST:
        node.body = [self.visit(s) for s in node.body]
        node.orelse = [self.visit(s) for s in node.orelse]
        rewritten = self._rewrite_bool_test(node.test)
        if rewritten is node.test:
            node.test = self.visit(node.test)
        else:
            node.test = rewritten
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        node.body = [self.visit(s) for s in node.body]
        node.orelse = [self.visit(s) for s in node.orelse]
        rewritten = self._rewrite_bool_test(node.test)
        if rewritten is node.test:
            node.test = self.visit(node.test)
        else:
            node.test = rewritten
        return node

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        node.body = self.visit(node.body)
        node.orelse = self.visit(node.orelse)
        rewritten = self._rewrite_bool_test(node.test)
        if rewritten is node.test:
            node.test = self.visit(node.test)
        else:
            node.test = rewritten
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        if isinstance(node.op, ast.Not) and isinstance(node.operand, ast.BoolOp):
            inner = node.operand
            return ast.BoolOp(
                op=self._flip_boolop(inner.op),
                values=[ast.UnaryOp(op=ast.Not(), operand=self.visit(v)) for v in inner.values],
            )
        return self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        if all(self._is_not(v) is not None for v in node.values):
            stripped = [self.visit(self._is_not(v)) for v in node.values]  # type: ignore[arg-type]
            return ast.UnaryOp(
                op=ast.Not(),
                operand=ast.BoolOp(op=self._flip_boolop(node.op), values=stripped),
            )
        return self.generic_visit(node)


def _is_non_numeric_literal(expr: ast.expr) -> bool:
    if isinstance(expr, (ast.List, ast.Tuple, ast.JoinedStr)):
        return True
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bytes)):
        return True
    return False


def _has_call(expr: ast.expr) -> bool:
    return any(isinstance(n, ast.Call) for n in ast.walk(expr))


def _is_numeric_expr(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float)) and not isinstance(expr.value, bool):
        return True
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        return _is_numeric_expr(expr.operand)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)):
        return True
    return False


class _CommutativeSwapTransformer(ast.NodeTransformer):
    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if _has_call(node.left) or _has_call(node.right):
            return node
        if isinstance(node.op, ast.Mult):
            if not (_is_non_numeric_literal(node.left) and _is_non_numeric_literal(node.right)):
                node.left, node.right = node.right, node.left
        elif isinstance(node.op, ast.Add):
            # Swap `+` only when at least one side is clearly numeric and neither is string/list/tuple
            if (
                not _is_non_numeric_literal(node.left)
                and not _is_non_numeric_literal(node.right)
                and (_is_numeric_expr(node.left) or _is_numeric_expr(node.right))
            ):
                node.left, node.right = node.right, node.left
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if len(node.ops) == 1 and len(node.comparators) == 1:
            op = node.ops[0]
            rhs = node.comparators[0]
            if _has_call(node.left) or _has_call(rhs):
                return node
            flip_map: dict[type[ast.cmpop], ast.cmpop] = {
                ast.Eq: ast.Eq(),
                ast.NotEq: ast.NotEq(),
                ast.Lt: ast.Gt(),
                ast.LtE: ast.GtE(),
                ast.Gt: ast.Lt(),
                ast.GtE: ast.LtE(),
            }
            if type(op) in flip_map:
                node.ops[0] = flip_map[type(op)]
                node.comparators[0] = node.left
                node.left = rhs
        return node


class _ConstantUnfoldTransformer(ast.NodeTransformer):
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            c = node.value
            k = self.rng.randint(1, 17)
            diff_val = c - k
            if diff_val < 0:
                diff_expr: ast.expr = ast.UnaryOp(
                    op=ast.USub(),
                    operand=ast.Constant(value=-diff_val),
                )
            else:
                diff_expr = ast.Constant(value=diff_val)
            return ast.BinOp(
                left=diff_expr,
                op=ast.Add(),
                right=ast.Constant(value=k),
            )
        return node


def mutate_code(
    code: str,
    operator: str,
    entrypoint: str,
    seed: int = 42,
    test_cases: list[dict[str, Any]] | None = None,
    verify_semantics: bool = True,
) -> MutationResult:
    """Apply a single deterministic AST mutation operator to Python source code."""
    if operator not in OPERATOR_FAMILIES:
        raise ValueError(f"Unknown mutation operator: {operator!r}")
    family = OPERATOR_FAMILIES[operator]

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return MutationResult(
            operator=operator,
            family=family,
            original_code=code,
            mutated_code=code,
            original_entrypoint=entrypoint,
            mutated_entrypoint=entrypoint,
            changed=False,
            syntax_valid=False,
            semantics_verified=False,
            error=f"Original code SyntaxError: {exc}",
        )

    orig_canonical = ast.unparse(tree)
    mut_tree = copy.deepcopy(tree)
    mut_entrypoint = entrypoint
    module_protected = _collect_module_protected_names(mut_tree)

    if operator == "rename_vars_sequential":
        mut_tree = _VarRenamer("sequential", seed, module_protected).visit(mut_tree)
    elif operator == "rename_vars_random":
        mut_tree = _VarRenamer("random", seed, module_protected).visit(mut_tree)
    elif operator == "rename_func_literal":
        mut_entrypoint = f"{entrypoint}_alt"
        mut_tree = _FuncLiteralRenamer(entrypoint, mut_entrypoint).visit(mut_tree)
    elif operator == "for_to_while":
        mut_tree = _ForToWhileTransformer().visit(mut_tree)
    elif operator == "for_to_enumerate":
        mut_tree = _ForToEnumerateTransformer().visit(mut_tree)
    elif operator == "if_else_branch_flip":
        mut_tree = _IfElseBranchFlipTransformer().visit(mut_tree)
    elif operator == "demorgan_rewrite":
        mut_tree = _DeMorganTransformer().visit(mut_tree)
    elif operator == "commutative_swap":
        mut_tree = _CommutativeSwapTransformer().visit(mut_tree)
    elif operator == "constant_unfold":
        mut_tree = _ConstantUnfoldTransformer(seed).visit(mut_tree)

    ast.fix_missing_locations(mut_tree)
    mut_code = ast.unparse(mut_tree)

    try:
        ast.parse(mut_code)
        syntax_valid = True
    except SyntaxError as exc:
        return MutationResult(
            operator=operator,
            family=family,
            original_code=code,
            mutated_code=mut_code,
            original_entrypoint=entrypoint,
            mutated_entrypoint=mut_entrypoint,
            changed=(mut_code != orig_canonical),
            syntax_valid=False,
            semantics_verified=False,
            error=f"Mutated SyntaxError: {exc}",
        )

    changed = mut_code != orig_canonical
    semantics_verified: bool | None = None
    error: str | None = None

    if verify_semantics and test_cases:
        orig_res = execute_tests(code, entrypoint, test_cases)
        mut_res = execute_tests(mut_code, mut_entrypoint, test_cases)
        if orig_res.status == ExecStatus.PASS and mut_res.status == ExecStatus.PASS:
            semantics_verified = True
        else:
            semantics_verified = False
            error = f"Semantic mismatch: orig={orig_res.status.value}, mut={mut_res.status.value} ({mut_res.error_message})"

    return MutationResult(
        operator=operator,
        family=family,
        original_code=code,
        mutated_code=mut_code,
        original_entrypoint=entrypoint,
        mutated_entrypoint=mut_entrypoint,
        changed=changed,
        syntax_valid=syntax_valid,
        semantics_verified=semantics_verified,
        error=error,
    )
