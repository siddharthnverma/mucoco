"""Isolated subprocess code execution sandbox and code extraction utilities."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ExecStatus(str, Enum):
    PASS = "PASS"
    WRONG_ANSWER = "WRONG_ANSWER"
    SYNTAX_ERROR = "SYNTAX_ERROR"
    RUNTIME_ERROR = "RUNTIME_ERROR"
    TIMEOUT = "TIMEOUT"
    INVALID_EXTRACTION = "INVALID_EXTRACTION"


@dataclass
class ExecutionResult:
    status: ExecStatus
    passed: int = 0
    total: int = 0
    failing_index: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    stdout: str = ""
    elapsed_ms: float = 0.0
    outputs: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "passed": self.passed,
            "total": self.total,
            "failing_index": self.failing_index,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "stdout": self.stdout,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(
    raw_text: str | None,
    expected_entrypoint: str | None = None,
) -> tuple[str | None, str | None]:
    """Extract Python code from raw LLM text or markdown fences and validate syntax.

    Returns (code, error_reason). If extraction fails, code is None.
    """
    if raw_text is None or not isinstance(raw_text, str) or not raw_text.strip():
        return None, "Empty response"

    text = raw_text.strip()
    candidates: list[str] = []

    matches = _FENCE_RE.findall(text)
    if matches:
        for block in matches:
            stripped = block.strip()
            if stripped:
                candidates.append(stripped)
    else:
        candidates.append(text)

    # Prefer blocks defining expected_entrypoint if provided
    if expected_entrypoint and len(candidates) > 1:
        def_pattern = re.compile(rf"\bdef\s+{re.escape(expected_entrypoint)}\s*\(")
        matching = [c for c in candidates if def_pattern.search(c)]
        if matching:
            candidates = matching + [c for c in candidates if c not in matching]

    last_syntax_err: str | None = None
    for cand in candidates:
        try:
            tree = ast.parse(cand)
            if not tree.body:
                last_syntax_err = "Empty AST"
                continue
            return cand, None
        except SyntaxError as exc:
            last_syntax_err = f"SyntaxError: {exc.msg} (line {exc.lineno})"

    # Fallback: try finding lines starting from first 'def ' or 'import '
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if line.lstrip().startswith(("def ", "from ", "import ")):
            snippet = "\n".join(lines[idx:]).strip()
            try:
                ast.parse(snippet)
                return snippet, None
            except SyntaxError:
                pass

    if matches:
        return candidates[0], last_syntax_err or "SyntaxError in extracted block"
    return None, last_syntax_err or "No valid Python code block found"


def normalize_entrypoint(code: str, current_name: str, target_name: str) -> str:
    """Rename a top-level function (and its recursive self-calls) to target_name."""
    if current_name == target_name:
        return code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    class _Renamer(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            if node.name == current_name:
                node.name = target_name
            return self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id == current_name:
                node.id = target_name
            return node

    new_tree = _Renamer().visit(tree)
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree)


_WORKER_SCRIPT = r'''
import json
import math
import os
import sys
import io
import contextlib
import traceback

def _apply_limits(memory_mb: int):
    try:
        import resource
        limit_bytes = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    except Exception:
        pass

def _values_equal(a, b):
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            if math.isnan(a) and math.isnan(b):
                return True
            return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6)
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(_values_equal(a[k], b[k]) for k in a)
    return a == b

def _safe_repr(v):
    try:
        json.dumps(v)
        return v
    except Exception:
        return repr(v)

def main():
    real_stdout = sys.stdout
    payload = json.load(sys.stdin)
    mode = payload["mode"]
    code = payload["code"]
    entrypoint = payload["entrypoint"]
    memory_mb = int(payload.get("memory_mb", 256))
    _apply_limits(memory_mb)

    def _emit(obj):
        real_stdout.write(json.dumps(obj) + "\n")
        real_stdout.flush()

    ns = {}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<candidate>", "exec"), ns, ns)
    except SyntaxError as exc:
        _emit({
            "status": "SYNTAX_ERROR",
            "error_type": "SyntaxError",
            "error_message": str(exc),
            "stdout": buf.getvalue(),
        })
        return
    except Exception as exc:
        _emit({
            "status": "RUNTIME_ERROR",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "stdout": buf.getvalue(),
        })
        return

    fn = ns.get(entrypoint)
    if fn is None or not callable(fn):
        # Fallback: find first top-level callable defined in ns
        callables = [v for k, v in ns.items() if callable(v) and not k.startswith("_") and getattr(v, "__module__", None) != "builtins"]
        if len(callables) == 1:
            fn = callables[0]
        else:
            _emit({
                "status": "RUNTIME_ERROR",
                "error_type": "MissingEntrypoint",
                "error_message": f"Function '{entrypoint}' not found",
                "stdout": buf.getvalue(),
            })
            return

    if mode == "tests":
        tests = payload["tests"]
        passed = 0
        outputs = []
        for idx, tc in enumerate(tests):
            try:
                if "assert_stmt" in tc:
                    local_ns = dict(ns)
                    with contextlib.redirect_stdout(buf):
                        exec(tc["assert_stmt"], local_ns, local_ns)
                    outputs.append(True)
                else:
                    args = tc.get("args", [])
                    kwargs = tc.get("kwargs", {})
                    with contextlib.redirect_stdout(buf):
                        res = fn(*json.loads(json.dumps(args)), **json.loads(json.dumps(kwargs)))
                    expected = tc["expected"]
                    outputs.append(_safe_repr(res))
                    if not _values_equal(res, expected):
                        _emit({
                            "status": "WRONG_ANSWER",
                            "passed": passed,
                            "total": len(tests),
                            "failing_index": idx,
                            "error_type": "AssertionError",
                            "error_message": f"Expected {expected!r}, got {res!r}",
                            "stdout": buf.getvalue(),
                            "outputs": outputs,
                        })
                        return
                passed += 1
            except Exception as exc:
                _emit({
                    "status": "RUNTIME_ERROR",
                    "passed": passed,
                    "total": len(tests),
                    "failing_index": idx,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "stdout": buf.getvalue(),
                    "outputs": outputs,
                })
                return
        _emit({
            "status": "PASS",
            "passed": passed,
            "total": len(tests),
            "failing_index": None,
            "error_type": None,
            "error_message": None,
            "stdout": buf.getvalue(),
            "outputs": outputs,
        })
    elif mode == "fuzz":
        inputs = payload["inputs"]
        results = []
        for item in inputs:
            args = item.get("args", [])
            kwargs = item.get("kwargs", {})
            try:
                with contextlib.redirect_stdout(buf):
                    res = fn(*json.loads(json.dumps(args)), **json.loads(json.dumps(kwargs)))
                results.append({"ok": True, "value": _safe_repr(res), "type": type(res).__name__})
            except Exception as exc:
                results.append({"ok": False, "error_type": type(exc).__name__, "error_message": str(exc)})
        _emit({
            "status": "PASS",
            "results": results,
            "stdout": buf.getvalue(),
        })

if __name__ == "__main__":
    main()
'''


def _run_worker(payload: dict[str, Any], timeout: float) -> tuple[dict[str, Any] | None, str | None, float]:
    """Run _WORKER_SCRIPT in an isolated Python subprocess."""
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _WORKER_SCRIPT],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout,
            env=env,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except subprocess.TimeoutExpired:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return None, "TIMEOUT", elapsed_ms

    if proc.returncode != 0 and not proc.stdout.strip():
        return {
            "status": "RUNTIME_ERROR",
            "error_type": "SubprocessError",
            "error_message": proc.stderr.strip()[:500] or f"Exit code {proc.returncode}",
            "stdout": proc.stdout,
        }, None, elapsed_ms

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return {
            "status": "RUNTIME_ERROR",
            "error_type": "EmptyWorkerOutput",
            "error_message": proc.stderr.strip()[:500] or "No output from worker",
            "stdout": "",
        }, None, elapsed_ms

    try:
        data = json.loads(lines[-1])
        return data, None, elapsed_ms
    except json.JSONDecodeError as exc:
        return {
            "status": "RUNTIME_ERROR",
            "error_type": "WorkerProtocolError",
            "error_message": f"{exc}: {lines[-1][:200]}",
            "stdout": proc.stdout,
        }, None, elapsed_ms


def execute_tests(
    code: str | None,
    entrypoint: str,
    test_cases: list[dict[str, Any]],
    timeout: float = 2.0,
    memory_limit_mb: int = 256,
) -> ExecutionResult:
    """Execute candidate Python code against test cases in an isolated subprocess."""
    if code is None:
        return ExecutionResult(
            status=ExecStatus.INVALID_EXTRACTION,
            total=len(test_cases),
            failing_index=0 if test_cases else None,
            error_type="InvalidExtraction",
            error_message="No extractable code",
        )

    try:
        ast.parse(code)
    except SyntaxError as exc:
        return ExecutionResult(
            status=ExecStatus.SYNTAX_ERROR,
            total=len(test_cases),
            failing_index=0 if test_cases else None,
            error_type="SyntaxError",
            error_message=f"{exc.msg} (line {exc.lineno})",
        )

    data, err_kind, elapsed_ms = _run_worker(
        {
            "mode": "tests",
            "code": code,
            "entrypoint": entrypoint,
            "tests": test_cases,
            "memory_limit_mb": memory_limit_mb,
        },
        timeout=timeout,
    )

    if err_kind == "TIMEOUT":
        return ExecutionResult(
            status=ExecStatus.TIMEOUT,
            total=len(test_cases),
            failing_index=0 if test_cases else None,
            error_type="TimeoutError",
            error_message=f"Execution exceeded {timeout:.2f}s wall-clock limit",
            elapsed_ms=elapsed_ms,
        )

    assert data is not None
    status = ExecStatus(data["status"])
    return ExecutionResult(
        status=status,
        passed=int(data.get("passed", 0)),
        total=int(data.get("total", len(test_cases))),
        failing_index=data.get("failing_index"),
        error_type=data.get("error_type"),
        error_message=data.get("error_message"),
        stdout=data.get("stdout", ""),
        elapsed_ms=elapsed_ms,
        outputs=data.get("outputs", []),
    )


def run_fuzz_inputs(
    code: str | None,
    entrypoint: str,
    inputs: list[dict[str, Any]],
    timeout: float = 2.0,
    memory_limit_mb: int = 256,
) -> tuple[str, list[dict[str, Any]]]:
    """Run candidate code on a list of {'args': [...], 'kwargs': {...}} inputs.

    Returns (batch_status, per_input_results).
    """
    if code is None:
        return ExecStatus.INVALID_EXTRACTION.value, [
            {"ok": False, "error_type": "InvalidExtraction", "error_message": "No code"}
            for _ in inputs
        ]
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return ExecStatus.SYNTAX_ERROR.value, [
            {"ok": False, "error_type": "SyntaxError", "error_message": str(exc)}
            for _ in inputs
        ]

    data, err_kind, _ = _run_worker(
        {
            "mode": "fuzz",
            "code": code,
            "entrypoint": entrypoint,
            "inputs": inputs,
            "memory_limit_mb": memory_limit_mb,
        },
        timeout=timeout,
    )
    if err_kind == "TIMEOUT":
        # Bisect or fallback per-input with short timeout if batch timed out
        per_input: list[dict[str, Any]] = []
        per_timeout = max(0.25, timeout / max(1, min(len(inputs), 5)))
        for item in inputs:
            d, ek, _ = _run_worker(
                {
                    "mode": "fuzz",
                    "code": code,
                    "entrypoint": entrypoint,
                    "inputs": [item],
                    "memory_limit_mb": memory_limit_mb,
                },
                timeout=per_timeout,
            )
            if ek == "TIMEOUT":
                per_input.append({"ok": False, "error_type": "TimeoutError", "error_message": "Timeout"})
            elif d and d.get("results"):
                per_input.append(d["results"][0])
            else:
                per_input.append({"ok": False, "error_type": d.get("error_type", "RuntimeError") if d else "RuntimeError", "error_message": d.get("error_message", "") if d else ""})
        return ExecStatus.TIMEOUT.value, per_input

    assert data is not None
    if data.get("status") != "PASS":
        err_t = data.get("error_type", "RuntimeError")
        err_m = data.get("error_message", "")
        return str(data.get("status")), [
            {"ok": False, "error_type": err_t, "error_message": err_m}
            for _ in inputs
        ]
    return ExecStatus.PASS.value, data["results"]
