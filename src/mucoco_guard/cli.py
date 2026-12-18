"""Command-line interface for mucoco-guard (mutate -> run -> report)."""

from __future__ import annotations

import argparse
import ast
import copy
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from mucoco_guard.backends import create_backend
from mucoco_guard.benchmark_tasks import load_tasks
from mucoco_guard.fuzz_equiv import check_differential_fuzz
from mucoco_guard.mutators import ALL_OPERATORS, mutate_code
from mucoco_guard.oracle import classify_pair, compute_cer_metrics
from mucoco_guard.repair import run_metamorphic_repair
from mucoco_guard.reporting import generate_figures, generate_html_report
from mucoco_guard.sandbox import ExecStatus, execute_tests, extract_python_code, normalize_entrypoint
from mucoco_guard.uncertainty import (
    auroc,
    brier_score,
    combined_pre_exec_risk,
    cross_validate_calibrators,
    expected_calibration_error,
    fase_ast_entropy,
    mcnemar_test,
    risk_coverage_curve,
    summarize_token_logprobs,
)


def _build_scaffold(code: str, entrypoint: str) -> str:
    """Create a partial structural AST outline by masking deep leaf updates/returns with `# TODO`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    class _Masker(ast.NodeTransformer):
        def __init__(self) -> None:
            self.depth = 0

        def visit_For(self, node: ast.For) -> ast.AST:
            self.depth += 1
            node.body = self._mask_suite(node.body)
            node.orelse = self._mask_suite(node.orelse)
            self.depth -= 1
            return node

        def visit_While(self, node: ast.While) -> ast.AST:
            self.depth += 1
            node.body = self._mask_suite(node.body)
            node.orelse = self._mask_suite(node.orelse)
            self.depth -= 1
            return node

        def visit_If(self, node: ast.If) -> ast.AST:
            self.depth += 1
            node.body = self._mask_suite(node.body)
            node.orelse = self._mask_suite(node.orelse)
            self.depth -= 1
            return node

        def _mask_suite(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
            if not stmts:
                return stmts
            out: list[ast.stmt] = []
            for idx, s in enumerate(stmts):
                if isinstance(s, (ast.For, ast.While, ast.If, ast.Try)):
                    out.append(self.visit(s))
                elif self.depth >= 2 and idx == len(stmts) - 1 and isinstance(s, (ast.Assign, ast.AugAssign, ast.Expr, ast.Return)):
                    out.append(ast.Expr(value=ast.Constant(value="... TODO: implement branch logic ...")))
                else:
                    out.append(s)
            return out

    masked = _Masker().visit(copy.deepcopy(tree))
    ast.fix_missing_locations(masked)
    return ast.unparse(masked)


def _format_task_prompt(
    docstring: str,
    code_ref: str,
    entrypoint: str,
    include_scaffold: bool = True,
) -> str:
    """Construct the task prompt from docstring and structural AST outline."""
    scaffold = _build_scaffold(code_ref, entrypoint) if include_scaffold else ""
    parts = [
        f"Implement the Python function `{entrypoint}` satisfying the specification below.",
        "Return ONLY a single ```python ... ``` code block containing the complete working function.",
        f"\nSpecification:\n{docstring.strip()}",
    ]
    if scaffold:
        parts.append(
            f"\nFollow this control-flow/structural outline (fill in any placeholder `...` strings with complete Python logic):\n```python\n{scaffold}\n```"
        )
    return "\n".join(parts)


def cmd_mutate(args: argparse.Namespace) -> int:
    tasks = load_tasks(args.dataset)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Verify original reference implementations once per task
    orig_ok_by_task: dict[str, bool] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        orig_futs = {
            pool.submit(execute_tests, t["reference_code"], t["entrypoint"], t.get("tests", [])): t["task_id"]
            for t in tasks
            if t.get("tests")
        }
        for fut in as_completed(orig_futs):
            tid = orig_futs[fut]
            orig_ok_by_task[tid] = fut.result().status == ExecStatus.PASS

    def _build_pair(task: dict[str, Any], op_idx: int, op: str) -> dict[str, Any]:
        tests = task.get("tests", [])
        ref_code = task["reference_code"]
        orig_ep = task["entrypoint"]
        orig_prompt = _format_task_prompt(task["docstring"], ref_code, orig_ep)

        m = mutate_code(
            code=ref_code,
            operator=op,
            entrypoint=orig_ep,
            seed=args.seed + op_idx,
            test_cases=tests,
            verify_semantics=False,
        )
        sem_ok: bool | None = None
        if tests:
            if m.syntax_valid and orig_ok_by_task.get(task["task_id"], False):
                mut_res = execute_tests(m.mutated_code, m.mutated_entrypoint, tests)
                sem_ok = mut_res.status == ExecStatus.PASS
            else:
                sem_ok = False

        mut_doc = task["docstring"]
        if m.mutated_entrypoint != orig_ep:
            mut_doc = mut_doc.replace(orig_ep, m.mutated_entrypoint)
        mut_prompt = _format_task_prompt(mut_doc, m.mutated_code, m.mutated_entrypoint)

        return {
            "pair_id": f"{task['task_id']}__{op}",
            "task_id": task["task_id"],
            "category": task.get("category", "general"),
            "entrypoint": orig_ep,
            "mut_entrypoint": m.mutated_entrypoint,
            "operator": op,
            "family": m.family.value,
            "orig_prompt": orig_prompt,
            "mut_prompt": mut_prompt,
            "orig_reference_code": ref_code,
            "mut_reference_code": m.mutated_code,
            "changed": m.changed,
            "syntax_valid": m.syntax_valid,
            "semantics_verified": sem_ok,
            "tests": tests,
        }

    jobs = [(task, op_idx, op) for task in tasks for op_idx, op in enumerate(ALL_OPERATORS)]
    pairs: list[dict[str, Any] | None] = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=8) as pool:
        fut_map = {pool.submit(_build_pair, t, oi, op): idx for idx, (t, oi, op) in enumerate(jobs)}
        for fut in as_completed(fut_map):
            pairs[fut_map[fut]] = fut.result()

    final_pairs = [p for p in pairs if p is not None]
    n_valid = sum(1 for p in final_pairs if p["syntax_valid"])
    n_verified = sum(1 for p in final_pairs if p["semantics_verified"])
    n_changed = sum(1 for p in final_pairs if p["changed"])

    with out_path.open("w", encoding="utf-8") as f:
        for row in final_pairs:
            f.write(json.dumps(row) + "\n")

    total = len(final_pairs)
    print(f"[mucoco-guard mutate] Tasks: {len(tasks)} | Pairs: {total}")
    print(f"  Syntax valid:       {n_valid}/{total} ({100.0 * n_valid / max(1, total):.1f}%)")
    print(f"  Semantics verified: {n_verified}/{total} ({100.0 * n_verified / max(1, total):.1f}%)")
    print(f"  AST changed:        {n_changed}/{total} ({100.0 * n_changed / max(1, total):.1f}%)")
    print(f"  Saved: {out_path}")
    return 0


def _process_pair(
    row: dict[str, Any],
    orig_cache_entry: dict[str, Any],
    backend: Any,
    risk_threshold: float,
    fuzz_inputs: int,
    seed: int,
) -> dict[str, Any]:
    task_id = row["task_id"]
    op = row["operator"]
    fam = row["family"]
    orig_ep = row["entrypoint"]
    mut_ep = row["mut_entrypoint"]
    tests = row["tests"]

    orig_resp = orig_cache_entry["resp"]
    orig_code = orig_cache_entry["code"]
    orig_exec = orig_cache_entry["exec"]

    mut_resp = backend.generate(
        prompt=row["mut_prompt"],
        task_id=task_id,
        variant="mut",
        entrypoint=mut_ep,
        operator=op,
        family=fam,
        seed=seed,
        context={
            "task": {"task_id": task_id, "reference_code": row["mut_reference_code"], "tests": tests},
            "ref_code": row["mut_reference_code"],
            "orig_had_bug": (orig_exec.status != ExecStatus.PASS),
        },
    )
    mut_code, _ = extract_python_code(mut_resp.text, expected_entrypoint=mut_ep)
    mut_exec = execute_tests(mut_code, mut_ep, tests)

    baseline_verdict = classify_pair(orig_exec, mut_exec)

    # Test-Free Pre-Execution Signals
    fuzz_res = check_differential_fuzz(
        orig_code=orig_code,
        mut_code=mut_code,
        prompt=row["orig_prompt"],
        orig_entrypoint=orig_ep,
        mut_entrypoint=mut_ep,
        n_inputs=fuzz_inputs,
        seed=seed,
    )

    norm_mut_for_ast = normalize_entrypoint(mut_code, mut_ep, orig_ep) if mut_code else None
    ast_ent = fase_ast_entropy([orig_code, norm_mut_for_ast])

    u_orig = summarize_token_logprobs(orig_resp.token_logprobs, orig_resp.top_logprobs)
    u_mut = summarize_token_logprobs(mut_resp.token_logprobs, mut_resp.top_logprobs)
    has_lp = u_orig.has_logprobs and u_mut.has_logprobs
    if has_lp:
        assert u_orig.length_norm_prob is not None and u_mut.length_norm_prob is not None
        raw_conf = 0.5 * (u_orig.length_norm_prob + u_mut.length_norm_prob)
        tok_unc = max(u_orig.token_uncertainty, u_mut.token_uncertainty)
    else:
        raw_conf = None
        tok_unc = None

    extraction_invalid = (orig_code is None) or (mut_code is None)
    pre_risk = combined_pre_exec_risk(
        d_func=fuzz_res.d_func,
        ast_entropy=ast_ent,
        token_uncertainty=tok_unc,
        has_logprobs=has_lp,
        extraction_invalid=extraction_invalid,
    )

    repair_out = run_metamorphic_repair(
        backend=backend,
        task={"task_id": task_id, "reference_code": row["orig_reference_code"], "tests": tests},
        orig_prompt=row["orig_prompt"],
        mut_prompt=row["mut_prompt"],
        orig_code=orig_code,
        mut_code=mut_code,
        orig_entrypoint=orig_ep,
        mut_entrypoint=mut_ep,
        fuzz_res=fuzz_res,
        pre_risk=pre_risk,
        risk_threshold=risk_threshold,
        orig_exec=orig_exec,
        mut_exec=mut_exec,
        baseline_verdict=baseline_verdict,
        execute_fn=execute_tests,
        seed=seed,
    )

    post_verdict = repair_out.post_verdict or baseline_verdict

    return {
        "pair_id": row["pair_id"],
        "task_id": task_id,
        "category": row["category"],
        "entrypoint": orig_ep,
        "mut_entrypoint": mut_ep,
        "operator": op,
        "family": fam,
        "orig_reference_code": row["orig_reference_code"],
        "mut_reference_code": row["mut_reference_code"],
        "orig_raw": orig_resp.text,
        "mut_raw": mut_resp.text,
        "orig_code": orig_code,
        "mut_code": mut_code,
        "orig_exec": orig_exec.to_dict(),
        "mut_exec": mut_exec.to_dict(),
        "baseline_pair_class": baseline_verdict.pair_class.value,
        "baseline_is_inconsistent": baseline_verdict.is_inconsistent,
        "post_pair_class": post_verdict.pair_class.value,
        "post_is_inconsistent": post_verdict.is_inconsistent,
        "fuzz": fuzz_res.to_dict(),
        "uncertainty": {
            "d_func": round(fuzz_res.d_func, 4),
            "fase_ast_entropy": round(ast_ent, 4),
            "has_logprobs": has_lp,
            "raw_confidence": round(raw_conf, 4) if raw_conf is not None else None,
            "token_uncertainty": round(tok_unc, 4) if tok_unc is not None else None,
            "pre_exec_risk": round(pre_risk, 4),
            "calibrated_risk_temp": round(pre_risk, 4),
            "calibrated_risk_platt": round(pre_risk, 4),
            "calibrated_risk_isotonic": round(pre_risk, 4),
            "abstain_recommended": bool(fuzz_res.d_func > 0.0 or pre_risk >= risk_threshold),
        },
        "repair": repair_out.to_dict(),
        "tokens": {
            "orig_total": orig_resp.total_tokens,
            "mut_total": mut_resp.total_tokens,
            "repair_total": repair_out.total_tokens,
        },
    }


def cmd_run(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Mutated dataset not found: {in_path}. Run `mucoco-guard mutate` first.")

    rows: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    backend = create_backend(
        mode=args.mode,
        provider=args.provider,
        model=args.model,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )
    print(f"[mucoco-guard run] Mode: {backend.mode_stamp} | Pairs: {len(rows)}")

    # 1. Generate and evaluate unique original tasks once per task_id
    orig_by_task: dict[str, dict[str, Any]] = {}
    unique_tasks: dict[str, dict[str, Any]] = {}
    for row in rows:
        unique_tasks.setdefault(row["task_id"], row)

    def _run_orig(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        tid = row["task_id"]
        ep = row["entrypoint"]
        resp = backend.generate(
            prompt=row["orig_prompt"],
            task_id=tid,
            variant="orig",
            entrypoint=ep,
            seed=args.seed,
            context={"task": {"task_id": tid, "reference_code": row["orig_reference_code"], "tests": row["tests"]}, "ref_code": row["orig_reference_code"]},
        )
        code, _ = extract_python_code(resp.text, expected_entrypoint=ep)
        ex = execute_tests(code, ep, row["tests"])
        return tid, {"resp": resp, "code": code, "exec": ex}

    workers = max(1, args.max_workers)
    if workers == 1:
        for row in unique_tasks.values():
            tid, entry = _run_orig(row)
            orig_by_task[tid] = entry
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_orig, row) for row in unique_tasks.values()]
            for fut in as_completed(futs):
                tid, entry = fut.result()
                orig_by_task[tid] = entry

    # 2. Process all (orig, mut) pairs
    results: list[dict[str, Any] | None] = [None] * len(rows)
    if workers == 1:
        for idx, row in enumerate(rows):
            results[idx] = _process_pair(
                row, orig_by_task[row["task_id"]], backend, args.risk_threshold, args.fuzz_inputs, args.seed
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {
                pool.submit(
                    _process_pair,
                    row,
                    orig_by_task[row["task_id"]],
                    backend,
                    args.risk_threshold,
                    args.fuzz_inputs,
                    args.seed,
                ): idx
                for idx, row in enumerate(rows)
            }
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                results[idx] = fut.result()

    final_results: list[dict[str, Any]] = [r for r in results if r is not None]

    # 3. 5-Fold Stratified Cross-Validated Calibration
    y_true = np.array([1 if r["baseline_is_inconsistent"] else 0 for r in final_results], dtype=int)
    raw_scores = np.array([r["uncertainty"]["pre_exec_risk"] for r in final_results], dtype=float)
    cv_preds = cross_validate_calibrators(raw_scores, y_true, n_folds=5, seed=args.seed)

    for idx, r in enumerate(final_results):
        r["uncertainty"]["calibrated_risk_temp"] = round(float(cv_preds["temperature"][idx]), 4)
        r["uncertainty"]["calibrated_risk_platt"] = round(float(cv_preds["platt"][idx]), 4)
        r["uncertainty"]["calibrated_risk_isotonic"] = round(float(cv_preds["isotonic"][idx]), 4)

    # 4. Compute Aggregate Metrics
    base_metrics = compute_cer_metrics([
        {"family": r["family"], "operator": r["operator"], "pair_class": r["baseline_pair_class"]}
        for r in final_results
    ])
    post_metrics = compute_cer_metrics([
        {"family": r["family"], "operator": r["operator"], "pair_class": r["post_pair_class"]}
        for r in final_results
    ])

    d_func_arr = np.array([r["uncertainty"]["d_func"] for r in final_results], dtype=float)
    fase_arr = np.array([r["uncertainty"]["fase_ast_entropy"] for r in final_results], dtype=float)
    raw_conf_arr = np.array([
        (1.0 - r["uncertainty"]["raw_confidence"]) if r["uncertainty"]["raw_confidence"] is not None else 0.5
        for r in final_results
    ], dtype=float)

    cal_summary: dict[str, Any] = {}
    for key in ["raw", "temperature", "platt", "isotonic"]:
        probs = cv_preds[key]
        ece_u, _ = expected_calibration_error(probs, y_true, n_bins=10, adaptive=False)
        ece_a, _ = expected_calibration_error(probs, y_true, n_bins=8, adaptive=True)
        cal_summary[key] = {
            "ece_uniform": round(ece_u, 5),
            "ece_adaptive": round(ece_a, 5),
            "brier": round(brier_score(probs, y_true), 5),
        }

    rc_summary = {
        "isotonic": risk_coverage_curve(cv_preds["isotonic"], y_true, max_abstention=0.50),
        "d_func": risk_coverage_curve(d_func_arr, y_true, max_abstention=0.50),
        "raw_conf": risk_coverage_curve(raw_conf_arr, y_true, max_abstention=0.50),
    }

    mcn = mcnemar_test(
        [r["baseline_is_inconsistent"] for r in final_results],
        [r["post_is_inconsistent"] for r in final_results],
    )

    pass_base = sum(1 for r in final_results if r["orig_exec"]["status"] == ExecStatus.PASS.value) / max(1, len(final_results))
    pass_post = sum(
        1
        for r in final_results
        if (
            (r["repair"]["triggered"] and r["repair"]["repaired_exec"] and r["repair"]["repaired_exec"]["status"] == ExecStatus.PASS.value)
            or (not r["repair"]["triggered"] and r["orig_exec"]["status"] == ExecStatus.PASS.value)
        )
    ) / max(1, len(final_results))

    # Token accounting (each unique orig query counted once across its pairs or per-pair amortized)
    sum_orig_pair_tok = sum(r["tokens"]["orig_total"] for r in final_results)
    sum_mut_tok = sum(r["tokens"]["mut_total"] for r in final_results)
    sum_repair_tok = sum(r["tokens"]["repair_total"] for r in final_results)
    baseline_pair_tok = sum_orig_pair_tok + sum_mut_tok
    guard_total_tok = baseline_pair_tok + sum_repair_tok
    repaired_cnt = sum(1 for r in final_results if r["repair"]["triggered"])

    stats_payload = {
        "mode_stamp": backend.mode_stamp,
        "model_name": backend.model_name,
        "seed": args.seed,
        "risk_threshold": args.risk_threshold,
        "fuzz_inputs": args.fuzz_inputs,
        "baseline": base_metrics,
        "post_repair": post_metrics,
        "pass_rate_baseline": round(pass_base, 4),
        "pass_rate_post_repair": round(pass_post, 4),
        "detection": {
            "auroc_isotonic": round(auroc(cv_preds["isotonic"], y_true), 4),
            "auroc_raw_risk": round(auroc(raw_scores, y_true), 4),
            "auroc_d_func": round(auroc(d_func_arr, y_true), 4),
            "auroc_fase_ast": round(auroc(fase_arr, y_true), 4),
            "auroc_raw_conf": round(auroc(raw_conf_arr, y_true), 4),
            "has_logprobs": any(r["uncertainty"]["has_logprobs"] for r in final_results),
        },
        "calibration": cal_summary,
        "risk_coverage": rc_summary,
        "mcnemar": mcn,
        "token_cost": {
            "baseline_pair_tokens": baseline_pair_tok,
            "repair_tokens": sum_repair_tok,
            "mucoco_guard_total_tokens": guard_total_tok,
            "relative_cost_vs_baseline": round(guard_total_tok / max(1, baseline_pair_tok), 4),
            "repaired_pairs": repaired_cnt,
        },
    }

    res_path = Path(args.results)
    stats_path = Path(args.stats)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps({"mode_stamp": backend.mode_stamp, "pairs": final_results}, indent=2), encoding="utf-8")
    stats_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    print(f"  Baseline CER:    {100.0 * base_metrics['cer']:.2f}% ({base_metrics['inconsistent_pairs']}/{base_metrics['total_pairs']})")
    print(f"  Post-Repair CER: {100.0 * post_metrics['cer']:.2f}% ({post_metrics['inconsistent_pairs']}/{post_metrics['total_pairs']}) | McNemar p={mcn['p_value']:.2e}")
    print(f"  Pre-Exec AUROC:  {stats_payload['detection']['auroc_isotonic']:.4f} (D_func={stats_payload['detection']['auroc_d_func']:.4f}, FASE={stats_payload['detection']['auroc_fase_ast']:.4f})")
    print(f"  ECE (Raw->Iso):  {cal_summary['raw']['ece_uniform']:.4f} -> {cal_summary['isotonic']['ece_uniform']:.4f}")
    print(f"  Saved results:   {res_path}")
    print(f"  Saved stats:     {stats_path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    res_data = json.loads(Path(args.results).read_text(encoding="utf-8"))
    stats_data = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    pairs = res_data["pairs"]

    fig_paths = generate_figures(pairs, stats_data, args.figures_dir)
    html_path = generate_html_report(pairs, stats_data, args.html)

    print(f"[mucoco-guard report] Mode: {stats_data.get('mode_stamp', 'UNKNOWN')}")
    for fp in fig_paths:
        print(f"  Figure: {fp}")
    print(f"  HTML Inspector: {html_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mucoco-guard",
        description="Test-Free Pre-Execution Inconsistency Detection, Calibrated Abstention, and Single-Model Metamorphic Self-Repair",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_mut = sub.add_parser("mutate", help="Generate and verify mutated task pairs")
    p_mut.add_argument("--dataset", default=None, help="Optional HumanEval/MBPP JSONL path")
    p_mut.add_argument("--output", default="artifacts/mutated_dataset.jsonl", help="Output JSONL path")
    p_mut.add_argument("--seed", type=int, default=42)
    p_mut.set_defaults(func=cmd_mutate)

    p_run = sub.add_parser("run", help="Run LLM generation, fuzzer, calibration, and self-repair")
    p_run.add_argument("--input", default="artifacts/mutated_dataset.jsonl")
    p_run.add_argument("--results", default="artifacts/results.json")
    p_run.add_argument("--stats", default="artifacts/stats.json")
    p_run.add_argument("--mode", choices=["auto", "live", "simulated"], default="auto")
    p_run.add_argument("--provider", choices=["gemini", "openai", "deepseek", "openrouter"], default=None)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--cache-dir", default="cache")
    p_run.add_argument("--risk-threshold", type=float, default=0.35)
    p_run.add_argument("--fuzz-inputs", type=int, default=25)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--max-workers", type=int, default=4)
    p_run.add_argument("--limit", type=int, default=0, help="Optional max pairs for quick smoke runs")
    p_run.set_defaults(func=cmd_run)

    p_rep = sub.add_parser("report", help="Generate matplotlib figures and HTML inspector")
    p_rep.add_argument("--results", default="artifacts/results.json")
    p_rep.add_argument("--stats", default="artifacts/stats.json")
    p_rep.add_argument("--figures-dir", default="artifacts/figures")
    p_rep.add_argument("--html", default="artifacts/report.html")
    p_rep.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
