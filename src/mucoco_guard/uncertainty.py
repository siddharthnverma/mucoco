"""Uncertainty quantification, FASE-AST structural entropy, calibration, and statistical metrics.

Zero scikit-learn dependency: implemented strictly using NumPy and SciPy.
"""

from __future__ import annotations

import ast
import builtins
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize, stats


_BUILTINS_SET = frozenset(dir(builtins)) | frozenset({"True", "False", "None"})


# ---------------------------------------------------------------------------
# 1. FASE-AST Structural Dissimilarity & MST Dispersion
# ---------------------------------------------------------------------------


def _alpha_normalize_tree(code: str) -> ast.AST | None:
    """Parse code and alpha-rename user-defined symbols to canonical placeholders."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    symbol_map: dict[str, str] = {}
    counter = 0

    def _get_sym(name: str) -> str:
        nonlocal counter
        if name in _BUILTINS_SET:
            return name
        if name not in symbol_map:
            symbol_map[name] = f"SYM_{counter}"
            counter += 1
        return symbol_map[name]

    class _AlphaRenamer(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            node.name = "FN_ENTRY"
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
                + ([node.args.vararg] if node.args.vararg else [])
                + ([node.args.kwarg] if node.args.kwarg else [])
            ):
                arg.arg = _get_sym(arg.arg)
            return self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> ast.AST:
            node.id = _get_sym(node.id)
            return node

        def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
            if node.name:
                node.name = _get_sym(node.name)
            return self.generic_visit(node)

    norm = _AlphaRenamer().visit(tree)
    ast.fix_missing_locations(norm)
    return norm


def extract_ast_multiset(code: str | None) -> Counter[str] | None:
    """Extract normalized AST node-type + parent-child edge multiset after alpha-renaming."""
    if not code:
        return None
    tree = _alpha_normalize_tree(code)
    if tree is None:
        return None

    counts: Counter[str] = Counter()

    def _walk(node: ast.AST, parent_label: str | None) -> None:
        label = type(node).__name__
        if isinstance(node, ast.Name):
            label = f"Name:{node.id}" if node.id in _BUILTINS_SET else "Name:SYM"
        elif isinstance(node, ast.Constant):
            label = f"Const:{type(node.value).__name__}"
        counts[f"N:{label}"] += 1
        if parent_label is not None:
            counts[f"E:{parent_label}->{label}"] += 1
        for child in ast.iter_child_nodes(node):
            _walk(child, label)

    _walk(tree, None)
    return counts


def weighted_jaccard_distance(c1: Counter[str] | None, c2: Counter[str] | None) -> float:
    """Compute weighted Jaccard distance in [0, 1] between two AST multisets."""
    if c1 is None and c2 is None:
        return 0.5
    if c1 is None or c2 is None:
        return 1.0
    keys = set(c1.keys()) | set(c2.keys())
    if not keys:
        return 0.0
    num = sum(min(c1[k], c2[k]) for k in keys)
    den = sum(max(c1[k], c2[k]) for k in keys)
    if den == 0:
        return 0.0
    return float(1.0 - (num / den))


def fase_ast_entropy(candidates: list[str | None]) -> float:
    """Compute normalized Kruskal Minimum Spanning Tree dispersion over AST multisets.

    Returns a structural uncertainty score in [0, 1].
    """
    k = len(candidates)
    if k < 2:
        return 0.0

    multisets = [extract_ast_multiset(c) for c in candidates]
    edges: list[tuple[float, int, int]] = []
    for i in range(k):
        for j in range(i + 1, k):
            d = weighted_jaccard_distance(multisets[i], multisets[j])
            edges.append((d, i, j))

    edges.sort(key=lambda e: e[0])
    parent = list(range(k))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    mst_weight = 0.0
    edges_used = 0
    for w, u, v in edges:
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[ru] = rv
            mst_weight += w
            edges_used += 1
            if edges_used == k - 1:
                break

    return float(mst_weight / max(1, k - 1))


# ---------------------------------------------------------------------------
# 2. Token Confidence & Combined Pre-Execution Risk Score
# ---------------------------------------------------------------------------


@dataclass
class TokenUncertainty:
    has_logprobs: bool
    mean_logprob: float | None
    length_norm_prob: float | None
    min_token_prob: float | None
    normalized_entropy: float | None
    token_uncertainty: float


def summarize_token_logprobs(
    token_logprobs: list[float] | None,
    top_logprobs: list[list[float]] | None = None,
) -> TokenUncertainty:
    """Compute length-normalized probability, min token prob, and normalized Shannon entropy."""
    if not token_logprobs:
        return TokenUncertainty(
            has_logprobs=False,
            mean_logprob=None,
            length_norm_prob=None,
            min_token_prob=None,
            normalized_entropy=None,
            token_uncertainty=0.5,
        )

    lp = np.asarray(token_logprobs, dtype=np.float64)
    lp = np.clip(lp, -30.0, 0.0)
    probs = np.exp(lp)
    mean_lp = float(np.mean(lp))
    len_norm_prob = float(np.exp(mean_lp))
    min_prob = float(np.min(probs))

    if top_logprobs and len(top_logprobs) == len(token_logprobs):
        entropies = []
        for top_lps in top_logprobs:
            if not top_lps:
                continue
            arr = np.exp(np.clip(np.asarray(top_lps, dtype=np.float64), -30.0, 0.0))
            s = float(np.sum(arr))
            if s > 0:
                arr = arr / s
                k = max(2, len(arr))
                h = -float(np.sum(arr * np.log(np.clip(arr, 1e-12, 1.0))))
                entropies.append(h / math.log(k))
        norm_ent = float(np.mean(entropies)) if entropies else _binary_entropy_mean(probs)
    else:
        norm_ent = _binary_entropy_mean(probs)

    tok_unc = float(np.clip(0.55 * (1.0 - len_norm_prob) + 0.25 * (1.0 - min_prob) + 0.20 * norm_ent, 0.0, 1.0))
    return TokenUncertainty(
        has_logprobs=True,
        mean_logprob=round(mean_lp, 6),
        length_norm_prob=round(len_norm_prob, 6),
        min_token_prob=round(min_prob, 6),
        normalized_entropy=round(norm_ent, 6),
        token_uncertainty=round(tok_unc, 6),
    )


def _binary_entropy_mean(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-9, 1.0 - 1e-9)
    h = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / math.log(2.0)
    return float(np.mean(h))


def combined_pre_exec_risk(
    d_func: float,
    ast_entropy: float,
    token_uncertainty: float | None,
    has_logprobs: bool,
    extraction_invalid: bool = False,
) -> float:
    """Compute unified pre-execution inconsistency risk score in [0, 1]."""
    if extraction_invalid:
        return 0.99
    if has_logprobs and token_uncertainty is not None:
        raw = 0.62 * d_func + 0.20 * ast_entropy + 0.18 * token_uncertainty
    else:
        raw = 0.72 * d_func + 0.28 * ast_entropy
    return float(np.clip(raw, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 3. Calibration Primitives (Pure NumPy / SciPy)
# ---------------------------------------------------------------------------


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    z = np.clip(logits, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _bce_loss(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs, 1e-7, 1.0 - 1e-7)
    y = np.asarray(labels, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


class TemperatureScaler:
    """Single-parameter temperature scaling on probability logits."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> "TemperatureScaler":
        logits = _probs_to_logits(probs)
        y = np.asarray(labels, dtype=np.float64)

        def _obj(t: float) -> float:
            return _bce_loss(_sigmoid(logits / t), y)

        res = optimize.minimize_scalar(_obj, bounds=(0.05, 10.0), method="bounded")
        self.temperature = float(res.x) if res.success else 1.0
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        logits = _probs_to_logits(probs)
        return _sigmoid(logits / self.temperature)


class PlattCalibrator:
    """Two-parameter Platt scaling sigma(a * z + b) with weak L2 regularization."""

    def __init__(self) -> None:
        self.a: float = 1.0
        self.b: float = 0.0

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> "PlattCalibrator":
        logits = _probs_to_logits(probs)
        y = np.asarray(labels, dtype=np.float64)

        def _obj(params: np.ndarray) -> float:
            a, b = params
            loss = _bce_loss(_sigmoid(a * logits + b), y)
            return loss + 1e-4 * ((a - 1.0) ** 2 + b ** 2)

        res = optimize.minimize(_obj, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
        if res.success:
            self.a = float(res.x[0])
            self.b = float(res.x[1])
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        logits = _probs_to_logits(probs)
        return _sigmoid(self.a * logits + self.b)


class IsotonicCalibrator:
    """Pure-NumPy Pool Adjacent Violators Algorithm (PAVA) monotonic calibrator."""

    def __init__(self) -> None:
        self.x_thresholds: np.ndarray = np.array([0.0, 1.0], dtype=np.float64)
        self.y_values: np.ndarray = np.array([0.0, 1.0], dtype=np.float64)

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "IsotonicCalibrator":
        x = np.asarray(scores, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        if len(x) == 0:
            return self

        order = np.argsort(x, kind="mergesort")
        x_sorted = x[order]
        y_sorted = y[order]

        # Collapse identical x values first by averaging their y and summing weights
        ux: list[float] = []
        blocks: list[list[float]] = []  # [sum_y, count, x_min, x_max]
        for xi, yi in zip(x_sorted, y_sorted):
            if ux and xi == ux[-1]:
                blocks[-1][0] += float(yi)
                blocks[-1][1] += 1.0
            else:
                ux.append(float(xi))
                blocks.append([float(yi), 1.0, float(xi), float(xi)])

        # PAVA stack
        pooled: list[list[float]] = []
        for blk in blocks:
            pooled.append(blk)
            while len(pooled) >= 2:
                prev_mean = pooled[-2][0] / pooled[-2][1]
                curr_mean = pooled[-1][0] / pooled[-1][1]
                if prev_mean > curr_mean:
                    last = pooled.pop()
                    pooled[-1][0] += last[0]
                    pooled[-1][1] += last[1]
                    pooled[-1][3] = last[3]
                else:
                    break

        xs = []
        ys = []
        for sum_y, cnt, xmin, xmax in pooled:
            mean_y = float(np.clip(sum_y / cnt, 1e-4, 1.0 - 1e-4))
            xs.append(xmin)
            ys.append(mean_y)
            if xmax > xmin:
                xs.append(xmax)
                ys.append(mean_y)

        self.x_thresholds = np.asarray(xs, dtype=np.float64)
        self.y_values = np.asarray(ys, dtype=np.float64)
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        x = np.asarray(scores, dtype=np.float64)
        return np.interp(x, self.x_thresholds, self.y_values)


def _stratified_folds(labels: np.ndarray, n_folds: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for i, idx in enumerate(pos_idx):
        folds[i % n_folds].append(int(idx))
    for i, idx in enumerate(neg_idx):
        folds[i % n_folds].append(int(idx))
    return [np.asarray(f, dtype=int) for f in folds if len(f) > 0]


def cross_validate_calibrators(
    scores: np.ndarray | list[float],
    labels: np.ndarray | list[int],
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run 5-fold stratified CV for Temperature, Platt, and PAVA Isotonic calibration."""
    s = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.int64)
    n = len(s)

    oof_temp = np.copy(s)
    oof_platt = np.copy(s)
    oof_iso = np.copy(s)

    # Guard against degenerate single-class or tiny sample sizes
    if n < 6 or len(np.unique(y)) < 2:
        return {
            "raw": s,
            "temperature": oof_temp,
            "platt": oof_platt,
            "isotonic": oof_iso,
        }

    eff_folds = min(n_folds, max(2, int(min(np.sum(y == 1), np.sum(y == 0)))))
    folds = _stratified_folds(y, eff_folds, seed=seed)

    for val_idx in folds:
        mask = np.ones(n, dtype=bool)
        mask[val_idx] = False
        tr_s, tr_y = s[mask], y[mask]
        va_s = s[val_idx]

        if len(np.unique(tr_y)) < 2:
            continue

        oof_temp[val_idx] = TemperatureScaler().fit(tr_s, tr_y).predict(va_s)
        oof_platt[val_idx] = PlattCalibrator().fit(tr_s, tr_y).predict(va_s)
        oof_iso[val_idx] = IsotonicCalibrator().fit(tr_s, tr_y).predict(va_s)

    return {
        "raw": s,
        "temperature": np.clip(oof_temp, 0.0, 1.0),
        "platt": np.clip(oof_platt, 0.0, 1.0),
        "isotonic": np.clip(oof_iso, 0.0, 1.0),
    }


# ---------------------------------------------------------------------------
# 4. Evaluation Metrics: ECE, Brier, AUROC, Risk-Coverage / AURC, McNemar
# ---------------------------------------------------------------------------


def expected_calibration_error(
    probs: np.ndarray | list[float],
    labels: np.ndarray | list[int],
    n_bins: int = 10,
    adaptive: bool = False,
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (uniform or adaptive quantile bins) and bin stats."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    n = len(p)
    if n == 0:
        return 0.0, []

    if adaptive:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(p, quantiles)
        edges[0] = -1e-9
        edges[-1] = 1.0 + 1e-9
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        edges[0] = -1e-9
        edges[-1] = 1.0 + 1e-9

    ece = 0.0
    bins_info: list[dict[str, float]] = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if adaptive and b < n_bins - 1 and lo == hi:
            continue
        mask = (p > lo) & (p <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        conf = float(np.mean(p[mask]))
        acc = float(np.mean(y[mask]))
        ece += (cnt / n) * abs(acc - conf)
        bins_info.append({
            "bin": b,
            "count": cnt,
            "mean_pred": round(conf, 4),
            "empirical_rate": round(acc, 4),
        })
    return float(ece), bins_info


def brier_score(probs: np.ndarray | list[float], labels: np.ndarray | list[int]) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def compute_roc_curve(
    scores: np.ndarray | list[float],
    labels: np.ndarray | list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (fpr, tpr, thresholds) for binary classification (higher score = positive)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0])

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    distinct = np.where(np.diff(s_sorted))[0]
    threshold_idxs = np.r_[distinct, len(y_sorted) - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    thresholds = np.r_[s_sorted[0] + 1e-6, s_sorted[threshold_idxs]]
    return fpr, tpr, thresholds


def auroc(scores: np.ndarray | list[float], labels: np.ndarray | list[int]) -> float:
    """Compute exact Area Under the ROC Curve using trapezoidal integration."""
    y = np.asarray(labels, dtype=np.int64)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, _ = compute_roc_curve(scores, y)
    return float(np.trapezoid(tpr, fpr))


def risk_coverage_curve(
    risk_scores: np.ndarray | list[float],
    errors: np.ndarray | list[int],
    max_abstention: float = 0.50,
    n_points: int = 26,
) -> dict[str, Any]:
    """Sweep abstention rate from 0% to max_abstention, keeping lowest-risk pairs."""
    r = np.asarray(risk_scores, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    n = len(r)
    if n == 0:
        return {"abstentions": [], "coverages": [], "risks": [], "aurc": 0.0}

    # Sort ascending by predicted risk (safest first)
    order = np.argsort(r, kind="mergesort")
    e_sorted = e[order]

    abstentions = np.linspace(0.0, max_abstention, n_points)
    coverages = []
    selective_risks = []
    for alpha in abstentions:
        keep = max(1, int(round((1.0 - alpha) * n)))
        cov = keep / n
        sel_risk = float(np.mean(e_sorted[:keep]))
        coverages.append(round(cov, 4))
        selective_risks.append(round(sel_risk, 6))

    # Area Under Risk-Coverage curve normalized over the swept coverage span
    cov_arr = np.asarray(coverages, dtype=np.float64)
    risk_arr = np.asarray(selective_risks, dtype=np.float64)
    # Sort ascending by coverage for integration
    c_order = np.argsort(cov_arr)
    cov_span = float(cov_arr[c_order[-1]] - cov_arr[c_order[0]])
    if cov_span > 1e-9:
        aurc = float(np.trapezoid(risk_arr[c_order], cov_arr[c_order]) / cov_span)
    else:
        aurc = float(risk_arr[0])

    return {
        "abstentions": [round(float(a), 4) for a in abstentions],
        "coverages": coverages,
        "risks": selective_risks,
        "aurc": round(aurc, 6),
    }


def mcnemar_test(
    before_inconsistent: np.ndarray | list[bool | int],
    after_inconsistent: np.ndarray | list[bool | int],
) -> dict[str, Any]:
    """Exact binomial McNemar's test comparing baseline vs. post-repair inconsistency."""
    b_arr = np.asarray(before_inconsistent, dtype=bool)
    a_arr = np.asarray(after_inconsistent, dtype=bool)
    if len(b_arr) != len(a_arr):
        raise ValueError("Arrays must have identical length")

    n01 = int(np.sum((~b_arr) & a_arr))   # consistent -> inconsistent (regression)
    n10 = int(np.sum(b_arr & (~a_arr)))   # inconsistent -> consistent (fixed)
    discordant = n01 + n10

    if discordant == 0:
        p_value = 1.0
        chi2_cc = 0.0
    else:
        res = stats.binomtest(min(n01, n10), n=discordant, p=0.5, alternative="two-sided")
        p_value = float(res.pvalue)
        chi2_cc = float(((abs(n10 - n01) - 1.0) ** 2) / discordant) if abs(n10 - n01) >= 1 else 0.0

    return {
        "n_total": int(len(b_arr)),
        "fixed_count": n10,
        "regressed_count": n01,
        "discordant": discordant,
        "p_value": p_value,
        "chi2_cc": round(chi2_cc, 4),
    }
