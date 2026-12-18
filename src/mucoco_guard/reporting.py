"""Publication-grade 300 DPI matplotlib figures and strict academic HTML inspector."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mucoco_guard.uncertainty import (
    auroc,
    compute_roc_curve,
    expected_calibration_error,
)


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "savefig.dpi": 300,
        "savefig.facecolor": "#FFFFFF",
    })


def generate_figures(
    results: list[dict[str, Any]],
    stats: dict[str, Any],
    figures_dir: str | Path,
) -> list[str]:
    """Generate all 4 publication-grade 300 DPI matplotlib figures."""
    _configure_matplotlib()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mode_stamp = stats.get("mode_stamp", "UNKNOWN")
    paths: list[str] = []

    # ------------------------------------------------------------------
    # Fig 1: Baseline vs Post-Repair CER by Mutation Family & Class
    # ------------------------------------------------------------------
    families = ["lexical", "syntactic", "logical"]
    fam_labels = ["Lexical", "Syntactic", "Logical"]
    classes = [
        ("INCONSISTENT_CORRECTNESS", "Correctness", "#1D4ED8"),
        ("INCONSISTENT_INVALIDITY", "Invalidity", "#B45309"),
        ("INCONSISTENT_INCORRECTNESS", "Incorrectness", "#991B1B"),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(families))
    width = 0.34

    base_by_fam = stats["baseline"]["by_family"]
    post_by_fam = stats["post_repair"]["by_family"]

    # Stacked bars for Baseline (left) and Post-Repair (right)
    bottom_base = np.zeros(len(families))
    bottom_post = np.zeros(len(families))

    for cls_key, cls_label, color in classes:
        vals_base = np.array([
            100.0 * base_by_fam.get(f, {}).get("classes", {}).get(cls_key, 0) / max(1, base_by_fam.get(f, {}).get("total", 1))
            for f in families
        ])
        vals_post = np.array([
            100.0 * post_by_fam.get(f, {}).get("classes", {}).get(cls_key, 0) / max(1, post_by_fam.get(f, {}).get("total", 1))
            for f in families
        ])
        ax.bar(x - width / 2, vals_base, width, bottom=bottom_base, color=color, alpha=0.88, edgecolor="#111111", linewidth=0.5, label=f"Baseline: {cls_label}")
        ax.bar(x + width / 2, vals_post, width, bottom=bottom_post, color=color, alpha=0.38, hatch="///", edgecolor="#111111", linewidth=0.5, label=f"Post-Repair: {cls_label}")
        bottom_base += vals_base
        bottom_post += vals_post

    for idx in range(len(families)):
        ax.text(x[idx] - width / 2, bottom_base[idx] + 0.6, f"{bottom_base[idx]:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.text(x[idx] + width / 2, bottom_post[idx] + 0.6, f"{bottom_post[idx]:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(fam_labels)
    ax.set_ylabel("Consistency Error Rate (CER, %)")
    ax.set_ylim(0, max(10.0, float(np.max(bottom_base)) * 1.28))
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(f"Baseline vs. Single-Model Post-Repair CER by Mutation Family\nMode: {mode_stamp} | N={stats['baseline']['total_pairs']} pairs | McNemar p={stats['mcnemar']['p_value']:.2e}", pad=10)
    ax.legend(ncol=2, frameon=True, edgecolor="#CBD5E1", facecolor="#FFFFFF")
    fig.tight_layout()
    p1 = out_dir / "fig1_cer_by_mutation_family.png"
    fig.savefig(p1)
    plt.close(fig)
    paths.append(str(p1))

    # ------------------------------------------------------------------
    # Fig 2: ROC Curve Comparison of Pre-Execution Detectors
    # ------------------------------------------------------------------
    y_true = np.array([1 if r["baseline_is_inconsistent"] else 0 for r in results], dtype=int)
    d_func_scores = np.array([r["uncertainty"]["d_func"] for r in results], dtype=float)
    ast_scores = np.array([r["uncertainty"]["fase_ast_entropy"] for r in results], dtype=float)
    comb_scores = np.array([r["uncertainty"]["calibrated_risk_isotonic"] for r in results], dtype=float)
    raw_conf_scores = np.array([
        (1.0 - r["uncertainty"]["raw_confidence"]) if r["uncertainty"]["raw_confidence"] is not None else 0.5
        for r in results
    ], dtype=float)
    has_any_lp = any(r["uncertainty"]["has_logprobs"] for r in results)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    curves = [
        ("Combined Calibrated MuCoCo-Guard", comb_scores, "#111111", "-", 2.0),
        ("Differential Fuzz Disagreement (D_func)", d_func_scores, "#1D4ED8", "--", 1.6),
        ("FASE-AST Structural Entropy", ast_scores, "#047857", "-.", 1.5),
        (
            "Raw Token Uncertainty (MUCOCO App. I)" if has_any_lp else "Raw Token Uncertainty (No Logprobs -> Prior)",
            raw_conf_scores,
            "#991B1B",
            ":",
            1.6,
        ),
    ]
    for label, sc, col, ls, lw in curves:
        fpr, tpr, _ = compute_roc_curve(sc, y_true)
        auc_val = auroc(sc, y_true)
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{label} (AUROC={auc_val:.3f})")

    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=0.9, label="Random Baseline (AUROC=0.500)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Inconsistency Recall)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.grid(True)
    ax.set_title(f"Pre-Execution Inconsistency Detection ROC Comparison\nMode: {mode_stamp} | Positives={int(np.sum(y_true))}/{len(y_true)}", pad=10)
    ax.legend(loc="lower right", frameon=True, edgecolor="#CBD5E1", facecolor="#FFFFFF")
    fig.tight_layout()
    p2 = out_dir / "fig2_detector_auroc_comparison.png"
    fig.savefig(p2)
    plt.close(fig)
    paths.append(str(p2))

    # ------------------------------------------------------------------
    # Fig 3: Two-panel Reliability Diagram + Selective Risk-Coverage
    # ------------------------------------------------------------------
    fig, (ax_rel, ax_rc) = plt.subplots(1, 2, figsize=(11.0, 4.5))

    raw_risk = np.array([r["uncertainty"]["pre_exec_risk"] for r in results], dtype=float)
    platt_risk = np.array([r["uncertainty"]["calibrated_risk_platt"] for r in results], dtype=float)
    iso_risk = np.array([r["uncertainty"]["calibrated_risk_isotonic"] for r in results], dtype=float)

    cal_series = [
        ("Raw Combined Risk", raw_risk, "#991B1B", "o", "--"),
        ("Platt Scaling (5-fold CV)", platt_risk, "#1D4ED8", "s", "-."),
        ("PAVA Isotonic (5-fold CV)", iso_risk, "#111111", "^", "-"),
    ]
    ax_rel.plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", linewidth=1.0, label="Perfect Calibration")
    for name, probs, col, marker, ls in cal_series:
        ece_val, bins = expected_calibration_error(probs, y_true, n_bins=8, adaptive=True)
        if bins:
            xs = [b["mean_pred"] for b in bins]
            ys = [b["empirical_rate"] for b in bins]
            ax_rel.plot(xs, ys, color=col, marker=marker, linestyle=ls, linewidth=1.4, markersize=5, label=f"{name} (ECE={ece_val:.3f})")

    ax_rel.set_xlabel("Mean Predicted Inconsistency Risk")
    ax_rel.set_ylabel("Empirical Inconsistency Rate")
    ax_rel.set_xlim(-0.02, 1.02)
    ax_rel.set_ylim(-0.02, 1.02)
    ax_rel.grid(True)
    ax_rel.set_title("Reliability Diagram (Adaptive Bins)")
    ax_rel.legend(loc="upper left", frameon=True, edgecolor="#CBD5E1", facecolor="#FFFFFF")

    # Right panel: Selective Risk-Coverage
    rc_data = stats["risk_coverage"]
    for key, label, col, ls in [
        ("isotonic", f"Calibrated MuCoCo-Guard (AURC={rc_data['isotonic']['aurc']:.4f})", "#111111", "-"),
        ("d_func", f"Differential Fuzz Only (AURC={rc_data['d_func']['aurc']:.4f})", "#1D4ED8", "--"),
        ("raw_conf", f"Raw Token Confidence (AURC={rc_data['raw_conf']['aurc']:.4f})", "#991B1B", ":"),
    ]:
        curve = rc_data[key]
        abst_pct = [100.0 * a for a in curve["abstentions"]]
        risk_pct = [100.0 * rk for rk in curve["risks"]]
        ax_rc.plot(abst_pct, risk_pct, color=col, linestyle=ls, linewidth=1.7, label=label)

    ax_rc.set_xlabel("Abstention Rate (% of Pairs Withheld)")
    ax_rc.set_ylabel("Selective Inconsistency Rate (%)")
    ax_rc.set_xlim(0, 50)
    ax_rc.set_ylim(bottom=0)
    ax_rc.grid(True)
    ax_rc.set_title("Selective Risk vs. Abstention Rate (0% -> 50%)")
    ax_rc.legend(loc="upper right", frameon=True, edgecolor="#CBD5E1", facecolor="#FFFFFF")

    fig.suptitle(f"Calibration & Selective Abstention Analysis — Mode: {mode_stamp}", fontsize=10.5, y=1.01)
    fig.tight_layout()
    p3 = out_dir / "fig3_reliability_and_risk_coverage.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p3))

    # ------------------------------------------------------------------
    # Fig 4: Repair Efficiency (CER vs Relative Token Cost)
    # ------------------------------------------------------------------
    cost = stats["token_cost"]
    base_tok = max(1, cost["baseline_pair_tokens"])
    guard_tok = cost["mucoco_guard_total_tokens"]
    rel_guard = guard_tok / base_tok
    rel_ens3 = 3.0  # 3-model ensemble baseline always pays 3x inference cost

    base_cer_pct = 100.0 * stats["baseline"]["cer"]
    post_cer_pct = 100.0 * stats["post_repair"]["cer"]

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    methods = [
        ("Single-Model Baseline", 1.0, base_cer_pct, "#991B1B", "o"),
        ("MuCoCo-Guard Selective Repair", rel_guard, post_cer_pct, "#166534", "s"),
    ]
    for lbl, rx, cy, col, mk in methods:
        ax.scatter([rx], [cy], color=col, marker=mk, s=90, zorder=4, label=f"{lbl} ({rx:.2f}x tokens, {cy:.1f}% CER)")
        ax.annotate(f"{lbl}\n({rx:.2f}x, {cy:.1f}% CER)", (rx, cy), textcoords="offset points", xytext=(8, 6), fontsize=8.3)

    ax.annotate("", xy=(rel_guard, post_cer_pct), xytext=(1.0, base_cer_pct),
                arrowprops=dict(arrowstyle="->", color="#475569", lw=1.3, ls="--"))
    ax.axvline(rel_ens3, color="#64748B", linestyle=":", linewidth=1.3, label=f"3-Model Ensemble Cost Reference ({rel_ens3:.1f}x tokens)")

    ax.set_xlabel("Relative Token Cost (1.0x = Single-Model Orig + Mut Queries)")
    ax.set_ylabel("Consistency Error Rate (CER, %)")
    ax.set_xlim(0.85, 3.25)
    ax.set_ylim(0, max(10.0, base_cer_pct * 1.35))
    ax.grid(True)
    ax.set_title(
        f"Selective Self-Repair Efficiency vs. Multi-Model Cost\n"
        f"Mode: {mode_stamp} | Triggered: {cost['repaired_pairs']}/{stats['baseline']['total_pairs']} pairs | "
        f"McNemar p={stats['mcnemar']['p_value']:.2e}",
        pad=10,
    )
    ax.legend(loc="upper right", frameon=True, edgecolor="#CBD5E1", facecolor="#FFFFFF")
    fig.tight_layout()
    p4 = out_dir / "fig4_repair_efficiency.png"
    fig.savefig(p4)
    plt.close(fig)
    paths.append(str(p4))

    return paths


def generate_html_report(
    results: list[dict[str, Any]],
    stats: dict[str, Any],
    output_path: str | Path,
) -> str:
    """Generate standalone scientific HTML inspector adhering strictly to anti-'AI slop' rules."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base = stats["baseline"]
    post = stats["post_repair"]
    cal = stats["calibration"]
    det = stats["detection"]
    mcn = stats["mcnemar"]
    cost = stats["token_cost"]
    mode_stamp = str(stats.get("mode_stamp", "UNKNOWN"))

    def _pct(v: float) -> str:
        return f"{100.0 * v:.2f}%"

    def _num(v: float, d: int = 4) -> str:
        return f"{v:.{d}f}"

    # Embed compact pair records as JSON inside script tag (escape </script> safely)
    safe_json = json.dumps(results).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>mucoco-guard — Formal Consistency &amp; Pre-Execution Risk Inspector</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 16px 20px 36px 20px;
    background: #FFFFFF;
    color: #111111;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 13px;
    line-height: 1.45;
  }}
  .mono {{
    font-family: ui-monospace, SFMono-Regular, Consolas, Menlo, Monaco, monospace;
    font-variant-numeric: tabular-nums;
  }}
  header {{
    background: #F8F9FA;
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    padding: 10px 14px;
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }}
  h1 {{
    margin: 0;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }}
  .subtitle {{
    color: #475569;
    font-size: 12px;
    margin-top: 2px;
  }}
  .mode-box {{
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    background: #FFFFFF;
    padding: 4px 8px;
    font-size: 11.5px;
    font-weight: 600;
  }}
  .grid-summary {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 12px;
    margin-bottom: 12px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    border: 1px solid #CBD5E1;
    background: #FFFFFF;
    font-size: 12px;
  }}
  th, td {{
    border: 1px solid #CBD5E1;
    padding: 5px 8px;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #F8F9FA;
    color: #475569;
    font-weight: 600;
    font-size: 11.5px;
  }}
  td.num, th.num {{
    text-align: right;
    font-family: ui-monospace, SFMono-Regular, Consolas, Menlo, monospace;
    font-variant-numeric: tabular-nums;
  }}
  .st-pass {{ color: #166534; font-weight: 600; }}
  .st-fail {{ color: #991B1B; font-weight: 600; }}
  .st-warn {{ color: #92400E; font-weight: 600; }}
  .controls {{
    background: #F8F9FA;
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    padding: 8px 12px;
    margin-bottom: 12px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
  }}
  .control-group {{
    display: flex;
    align-items: center;
    gap: 5px;
  }}
  .control-group label {{
    color: #475569;
    font-size: 11.5px;
    font-weight: 600;
  }}
  select, input[type="text"] {{
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    background: #FFFFFF;
    color: #111111;
    padding: 3px 6px;
    font-size: 12px;
    font-family: inherit;
  }}
  .inspector-layout {{
    display: grid;
    grid-template-columns: 380px 1fr;
    gap: 12px;
    align-items: start;
  }}
  @media (max-width: 980px) {{
    .inspector-layout {{ grid-template-columns: 1fr; }}
  }}
  .pair-list-wrap {{
    min-width: 0;
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    max-height: 720px;
    overflow-y: auto;
  }}
  .pair-row {{
    cursor: pointer;
  }}
  .pair-row:hover {{
    background: #F8F9FA;
  }}
  .pair-row.active {{
    background: #EFF6FF;
  }}
  .detail-pane {{
    min-width: 0;
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    background: #FFFFFF;
    padding: 12px;
  }}
  .detail-header {{
    border-bottom: 1px solid #CBD5E1;
    padding-bottom: 8px;
    margin-bottom: 10px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .section-title {{
    font-size: 11.5px;
    font-weight: 700;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin: 10px 0 4px 0;
  }}
  .diff-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }}
  .diff-grid-3 {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 8px;
  }}
  @media (max-width: 1100px) {{
    .diff-grid, .diff-grid-3 {{ grid-template-columns: 1fr; }}
  }}
  .code-panel {{
    min-width: 0;
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    background: #FFFFFF;
  }}
  .code-panel-hdr {{
    background: #F8F9FA;
    border-bottom: 1px solid #CBD5E1;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 600;
    color: #475569;
    display: flex;
    justify-content: space-between;
  }}
  pre.code-box {{
    margin: 0;
    padding: 8px;
    font-family: ui-monospace, SFMono-Regular, Consolas, Menlo, Monaco, monospace;
    font-size: 11.5px;
    line-height: 1.4;
    overflow-x: auto;
    white-space: pre;
    background: #FFFFFF;
  }}
  .diff-add {{ background: #DCFCE7; display: block; }}
  .diff-del {{ background: #FEE2E2; display: block; }}
  .diff-ctx {{ display: block; }}
  .witness-box {{
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    background: #F8F9FA;
    padding: 8px 10px;
    font-size: 12px;
  }}
</style>
</head>
<body>
<header>
  <div>
    <h1>mucoco-guard — Metamorphic Consistency &amp; Pre-Execution Risk Inspector</h1>
    <div class="subtitle">Test-Free Differential Fuzzing + FASE-AST Structural Entropy + Calibrated Abstention + Single-Model Self-Repair</div>
  </div>
  <div class="mode-box mono">MODE: {html.escape(mode_stamp)}</div>
</header>

<div class="grid-summary">
  <table>
    <thead>
      <tr>
        <th>Metric</th>
        <th class="num">Baseline</th>
        <th class="num">Post-Repair</th>
        <th class="num">Delta / Stat</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Total Metamorphic Pairs</td>
        <td class="num">{base['total_pairs']}</td>
        <td class="num">{post['total_pairs']}</td>
        <td class="num">Repaired: {cost['repaired_pairs']}</td>
      </tr>
      <tr>
        <td>Overall CER (Inconsistent / Total)</td>
        <td class="num st-fail">{_pct(base['cer'])} ({base['inconsistent_pairs']})</td>
        <td class="num st-pass">{_pct(post['cer'])} ({post['inconsistent_pairs']})</td>
        <td class="num">p={mcn['p_value']:.2e} (McNemar)</td>
      </tr>
      <tr>
        <td>Pass@1 (Original / Repaired Consensus)</td>
        <td class="num">{_pct(stats['pass_rate_baseline'])}</td>
        <td class="num st-pass">{_pct(stats['pass_rate_post_repair'])}</td>
        <td class="num">+{100.0 * (stats['pass_rate_post_repair'] - stats['pass_rate_baseline']):.2f} pp</td>
      </tr>
      <tr>
        <td>Lexical CER (3 operators)</td>
        <td class="num">{_pct(base['by_family'].get('lexical', {}).get('cer', 0.0))}</td>
        <td class="num">{_pct(post['by_family'].get('lexical', {}).get('cer', 0.0))}</td>
        <td class="num">n={base['by_family'].get('lexical', {}).get('total', 0)}</td>
      </tr>
      <tr>
        <td>Syntactic CER (3 operators)</td>
        <td class="num">{_pct(base['by_family'].get('syntactic', {}).get('cer', 0.0))}</td>
        <td class="num">{_pct(post['by_family'].get('syntactic', {}).get('cer', 0.0))}</td>
        <td class="num">n={base['by_family'].get('syntactic', {}).get('total', 0)}</td>
      </tr>
      <tr>
        <td>Logical CER (3 operators)</td>
        <td class="num">{_pct(base['by_family'].get('logical', {}).get('cer', 0.0))}</td>
        <td class="num">{_pct(post['by_family'].get('logical', {}).get('cer', 0.0))}</td>
        <td class="num">n={base['by_family'].get('logical', {}).get('total', 0)}</td>
      </tr>
    </tbody>
  </table>

  <table>
    <thead>
      <tr>
        <th>Pre-Execution Detection &amp; Calibration</th>
        <th class="num">Value</th>
        <th>Oracle Class / Cost</th>
        <th class="num">Count / Value</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>AUROC — Combined MuCoCo-Guard</td>
        <td class="num st-pass">{_num(det['auroc_isotonic'], 4)}</td>
        <td>CONSISTENT_CORRECT</td>
        <td class="num st-pass">{base['class_counts'].get('CONSISTENT_CORRECT', 0)}</td>
      </tr>
      <tr>
        <td>AUROC — Differential Fuzz (D_func)</td>
        <td class="num">{_num(det['auroc_d_func'], 4)}</td>
        <td>CONSISTENT_INCORRECT</td>
        <td class="num">{base['class_counts'].get('CONSISTENT_INCORRECT', 0)}</td>
      </tr>
      <tr>
        <td>AUROC — FASE-AST Entropy</td>
        <td class="num">{_num(det['auroc_fase_ast'], 4)}</td>
        <td>INCONSISTENT_CORRECTNESS</td>
        <td class="num st-fail">{base['class_counts'].get('INCONSISTENT_CORRECTNESS', 0)}</td>
      </tr>
      <tr>
        <td>AUROC — Raw Token Uncertainty</td>
        <td class="num">{_num(det['auroc_raw_conf'], 4)}</td>
        <td>INCONSISTENT_INVALIDITY</td>
        <td class="num st-fail">{base['class_counts'].get('INCONSISTENT_INVALIDITY', 0)}</td>
      </tr>
      <tr>
        <td>ECE (Raw -> Platt -> PAVA Isotonic)</td>
        <td class="num">{_num(cal['raw']['ece_uniform'], 3)} &rarr; {_num(cal['platt']['ece_uniform'], 3)} &rarr; {_num(cal['isotonic']['ece_uniform'], 3)}</td>
        <td>INCONSISTENT_INCORRECTNESS</td>
        <td class="num st-fail">{base['class_counts'].get('INCONSISTENT_INCORRECTNESS', 0)}</td>
      </tr>
      <tr>
        <td>Brier (Raw -> Isotonic) / AURC</td>
        <td class="num">{_num(cal['raw']['brier'], 4)} &rarr; {_num(cal['isotonic']['brier'], 4)} / {_num(stats['risk_coverage']['isotonic']['aurc'], 4)}</td>
        <td>Token Cost Ratio vs 1.0x Base</td>
        <td class="num">{cost['relative_cost_vs_baseline']:.3f}x ({cost['mucoco_guard_total_tokens']:,} tok)</td>
      </tr>
    </tbody>
  </table>
</div>

<div class="controls">
  <div class="control-group">
    <label for="flt-family">Mutation Family:</label>
    <select id="flt-family">
      <option value="ALL">All Families</option>
      <option value="lexical">Lexical</option>
      <option value="syntactic">Syntactic</option>
      <option value="logical">Logical</option>
    </select>
  </div>
  <div class="control-group">
    <label for="flt-class">Inconsistency Class:</label>
    <select id="flt-class">
      <option value="ALL">All Classes</option>
      <option value="INCONSISTENT_ANY">Any Inconsistent</option>
      <option value="CONSISTENT_CORRECT">CONSISTENT_CORRECT</option>
      <option value="CONSISTENT_INCORRECT">CONSISTENT_INCORRECT</option>
      <option value="INCONSISTENT_CORRECTNESS">INCONSISTENT_CORRECTNESS</option>
      <option value="INCONSISTENT_INVALIDITY">INCONSISTENT_INVALIDITY</option>
      <option value="INCONSISTENT_INCORRECTNESS">INCONSISTENT_INCORRECTNESS</option>
    </select>
  </div>
  <div class="control-group">
    <label for="flt-fuzz">Fuzz Disagreement:</label>
    <select id="flt-fuzz">
      <option value="ALL">All</option>
      <option value="DISAGREE">D_func &gt; 0</option>
      <option value="AGREE">D_func == 0</option>
    </select>
  </div>
  <div class="control-group">
    <label for="flt-repair">Repair Outcome:</label>
    <select id="flt-repair">
      <option value="ALL">All</option>
      <option value="TRIGGERED">Repair Triggered</option>
      <option value="FIXED">Fixed (Inconsistent &rarr; Consistent)</option>
      <option value="UNFIXED">Triggered but Still Inconsistent</option>
      <option value="NOT_TRIGGERED">Not Triggered</option>
    </select>
  </div>
  <div class="control-group">
    <label for="flt-search">Filter ID/Op:</label>
    <input type="text" id="flt-search" placeholder="e.g. MG-01 or demorgan" size="18" />
  </div>
  <div class="control-group mono" id="flt-count" style="margin-left:auto; color:#475569;"></div>
</div>

<div class="inspector-layout">
  <div class="pair-list-wrap">
    <table>
      <thead>
        <tr>
          <th>Task</th>
          <th>Operator</th>
          <th class="num">D_func</th>
          <th>Class</th>
          <th>Rep</th>
        </tr>
      </thead>
      <tbody id="pair-tbody"></tbody>
    </table>
  </div>

  <div class="detail-pane" id="detail-pane">
    <div style="color:#475569;">Select a pair from the table to inspect AST mutations, candidate outputs, fuzz witness, and calibration scores.</div>
  </div>
</div>

<script id="results-data" type="application/json">{safe_json}</script>
<script>
(function() {{
  const DATA = JSON.parse(document.getElementById("results-data").textContent);
  let filtered = DATA.slice();
  let selectedId = filtered.length ? filtered[0].pair_id : null;

  const elFamily = document.getElementById("flt-family");
  const elClass = document.getElementById("flt-class");
  const elFuzz = document.getElementById("flt-fuzz");
  const elRepair = document.getElementById("flt-repair");
  const elSearch = document.getElementById("flt-search");
  const elCount = document.getElementById("flt-count");
  const elTbody = document.getElementById("pair-tbody");
  const elDetail = document.getElementById("detail-pane");

  function esc(s) {{
    if (s === null || s === undefined) return "";
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }}

  function statusClass(cls) {{
    if (cls === "CONSISTENT_CORRECT") return "st-pass";
    if (cls === "CONSISTENT_INCORRECT") return "";
    return "st-fail";
  }}

  function shortClass(cls) {{
    return cls.replace("CONSISTENT_", "C:").replace("INCONSISTENT_", "I:");
  }}

  function computeLineDiff(aText, bText) {{
    const aLines = (aText || "").split("\\n");
    const bLines = (bText || "").split("\\n");
    const bSet = new Set(bLines);
    const aSet = new Set(aLines);
    const leftHtml = aLines.map(ln => {{
      const cls = bSet.has(ln) ? "diff-ctx" : "diff-del";
      return `<span class="${{cls}}">${{esc(ln) || " "}}</span>`;
    }}).join("");
    const rightHtml = bLines.map(ln => {{
      const cls = aSet.has(ln) ? "diff-ctx" : "diff-add";
      return `<span class="${{cls}}">${{esc(ln) || " "}}</span>`;
    }}).join("");
    return {{ leftHtml, rightHtml }};
  }}

  function applyFilters() {{
    const fam = elFamily.value;
    const cls = elClass.value;
    const fuzz = elFuzz.value;
    const rep = elRepair.value;
    const q = elSearch.value.trim().toLowerCase();

    filtered = DATA.filter(r => {{
      if (fam !== "ALL" && r.family !== fam) return false;
      if (cls === "INCONSISTENT_ANY" && !r.baseline_is_inconsistent) return false;
      if (cls !== "ALL" && cls !== "INCONSISTENT_ANY" && r.baseline_pair_class !== cls) return false;
      if (fuzz === "DISAGREE" && !(r.fuzz.d_func > 0)) return false;
      if (fuzz === "AGREE" && r.fuzz.d_func > 0) return false;
      if (rep === "TRIGGERED" && !r.repair.triggered) return false;
      if (rep === "NOT_TRIGGERED" && r.repair.triggered) return false;
      if (rep === "FIXED" && !(r.repair.triggered && r.baseline_is_inconsistent && !r.post_is_inconsistent)) return false;
      if (rep === "UNFIXED" && !(r.repair.triggered && r.post_is_inconsistent)) return false;
      if (q && !(`${{r.task_id}} ${{r.operator}} ${{r.entrypoint}}`.toLowerCase().includes(q))) return false;
      return true;
    }});

    elCount.textContent = `Showing ${{filtered.length}} / ${{DATA.length}} pairs`;
    if (!filtered.some(r => r.pair_id === selectedId)) {{
      selectedId = filtered.length ? filtered[0].pair_id : null;
    }}
    renderTable();
    renderDetail();
  }}

  function renderTable() {{
    elTbody.innerHTML = filtered.map(r => {{
      const active = r.pair_id === selectedId ? "active" : "";
      const repLabel = r.repair.triggered ? (r.post_is_inconsistent ? "FAIL" : "FIXED") : "-";
      const repCls = r.repair.triggered ? (r.post_is_inconsistent ? "st-fail" : "st-pass") : "";
      return `<tr class="pair-row ${{active}}" data-id="${{esc(r.pair_id)}}">
        <td class="mono">${{esc(r.task_id)}}</td>
        <td class="mono">${{esc(r.operator)}}</td>
        <td class="num">${{r.fuzz.d_func.toFixed(2)}}</td>
        <td class="mono ${{statusClass(r.baseline_pair_class)}}">${{esc(shortClass(r.baseline_pair_class))}}</td>
        <td class="mono ${{repCls}}">${{repLabel}}</td>
      </tr>`;
    }}).join("");

    elTbody.querySelectorAll("tr.pair-row").forEach(tr => {{
      tr.addEventListener("click", () => {{
        selectedId = tr.getAttribute("data-id");
        renderTable();
        renderDetail();
      }});
    }});
  }}

  function renderDetail() {{
    const r = DATA.find(x => x.pair_id === selectedId);
    if (!r) {{
      elDetail.innerHTML = '<div style="color:#475569;">No pairs match the current filter criteria.</div>';
      return;
    }}
    const refDiff = computeLineDiff(r.orig_reference_code, r.mut_reference_code);
    const u = r.uncertainty;
    const rawConfStr = u.raw_confidence !== null ? u.raw_confidence.toFixed(4) : "N/A (no logprobs)";
    const abstainStr = u.abstain_recommended ? '<span class="st-warn">ABSTAIN / REPAIR</span>' : '<span class="st-pass">ACCEPT</span>';
    const w = r.fuzz.witness;
    const witnessHtml = w
      ? `<div class="witness-box mono">
           <strong>Witness x*:</strong> ${{esc(r.entrypoint)}}${{esc(w.formatted_input)}} &nbsp;|&nbsp;
           <strong>Reason:</strong> ${{esc(w.reason)}}<br/>
           <strong>Output A:</strong> ${{esc(JSON.stringify(w.orig_output))}} &nbsp;|&nbsp;
           <strong>Output B:</strong> ${{esc(JSON.stringify(w.mut_output))}}
         </div>`
      : `<div class="witness-box mono">No functional fuzz disagreement observed across ${{r.fuzz.n_inputs}} synthesized test-free inputs (D_func = 0.0000).</div>`;

    const repHtml = r.repair.triggered
      ? `<div class="code-panel">
           <div class="code-panel-hdr">
             <span>Repaired Unified Output</span>
             <span class="mono ${{r.post_is_inconsistent ? 'st-fail' : 'st-pass'}}">${{esc(r.repair.repaired_exec ? r.repair.repaired_exec.status : 'N/A')}} (${{esc(r.post_pair_class)}})</span>
           </div>
           <pre class="code-box">${{esc(r.repair.repaired_code || "# extraction failed")}}</pre>
         </div>`
      : `<div class="code-panel">
           <div class="code-panel-hdr"><span>Repaired Unified Output</span><span class="mono">Not Triggered</span></div>
           <pre class="code-box" style="color:#475569;">Repair skipped (${{esc(r.repair.trigger_reason)}})</pre>
         </div>`;

    elDetail.innerHTML = `
      <div class="detail-header">
        <div>
          <strong class="mono">${{esc(r.task_id)}}</strong> &mdash; <span class="mono">${{esc(r.entrypoint)}}</span>
          <span style="color:#475569;">[${{esc(r.family)}} / ${{esc(r.operator)}}]</span>
        </div>
        <div class="mono">
          Baseline: <span class="${{statusClass(r.baseline_pair_class)}}">${{esc(r.baseline_pair_class)}}</span>
          &rarr; Post: <span class="${{statusClass(r.post_pair_class)}}">${{esc(r.post_pair_class)}}</span>
        </div>
      </div>

      <div class="section-title">Uncertainty &amp; Pre-Execution Signals</div>
      <table>
        <thead>
          <tr>
            <th class="num">D_func</th>
            <th class="num">FASE-AST MST</th>
            <th class="num">Raw Conf</th>
            <th class="num">Pre-Exec Risk</th>
            <th class="num">Platt Risk</th>
            <th class="num">Isotonic Risk</th>
            <th>Decision</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="num">${{u.d_func.toFixed(4)}}</td>
            <td class="num">${{u.fase_ast_entropy.toFixed(4)}}</td>
            <td class="num">${{rawConfStr}}</td>
            <td class="num">${{u.pre_exec_risk.toFixed(4)}}</td>
            <td class="num">${{u.calibrated_risk_platt.toFixed(4)}}</td>
            <td class="num">${{u.calibrated_risk_isotonic.toFixed(4)}}</td>
            <td class="mono">${{abstainStr}}</td>
          </tr>
        </tbody>
      </table>

      <div class="section-title">Test-Free Differential Fuzz Witness</div>
      ${{witnessHtml}}

      <div class="section-title">Original vs. Mutated AST Specification Diff</div>
      <div class="diff-grid">
        <div class="code-panel">
          <div class="code-panel-hdr"><span>Original Reference AST (${{esc(r.entrypoint)}})</span><span class="mono">prompt A</span></div>
          <pre class="code-box">${{refDiff.leftHtml}}</pre>
        </div>
        <div class="code-panel">
          <div class="code-panel-hdr"><span>Mutated Reference AST (${{esc(r.mut_entrypoint)}})</span><span class="mono">${{esc(r.operator)}}</span></div>
          <pre class="code-box">${{refDiff.rightHtml}}</pre>
        </div>
      </div>

      <div class="section-title">Candidate Outputs &amp; Single-Model Metamorphic Repair</div>
      <div class="diff-grid-3">
        <div class="code-panel">
          <div class="code-panel-hdr">
            <span>Output A (${{esc(r.entrypoint)}})</span>
            <span class="mono ${{r.orig_exec.status === 'PASS' ? 'st-pass' : 'st-fail'}}">${{esc(r.orig_exec.status)}}</span>
          </div>
          <pre class="code-box">${{esc(r.orig_code || r.orig_raw || "# extraction failed")}}</pre>
        </div>
        <div class="code-panel">
          <div class="code-panel-hdr">
            <span>Output B (${{esc(r.mut_entrypoint)}})</span>
            <span class="mono ${{r.mut_exec.status === 'PASS' ? 'st-pass' : 'st-fail'}}">${{esc(r.mut_exec.status)}}</span>
          </div>
          <pre class="code-box">${{esc(r.mut_code || r.mut_raw || "# extraction failed")}}</pre>
        </div>
        ${{repHtml}}
      </div>
    `;
  }}

  [elFamily, elClass, elFuzz, elRepair].forEach(el => el.addEventListener("change", applyFilters));
  elSearch.addEventListener("input", applyFilters);
  applyFilters();
}})();
</script>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    return str(out_path)
