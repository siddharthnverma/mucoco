# `mucoco-guard`: Test-Free Pre-Execution Inconsistency Detection, Calibrated Abstention, and Single-Model Metamorphic Self-Repair

**Research Note & Empirical Evaluation**

---

## 1. Motivation & Positioning Relative to MUCOCO (EMNLP Findings 2026)

Semantic-preserving prompt perturbations—variable renaming, loop-style conversions, branch inversions, and boolean equivalences—frequently cause Code LLMs to emit functionally inconsistent programs, a failure mode formalized as **Consistency Error Rate (CER)** in **MUCOCO** (*EMNLP Findings 2026*, arXiv:2604.19086). However, two practical limitations remain open in MUCOCO:

1. **Weak Pre-Execution Detection (MUCOCO Appendix I):** Raw sequence log-probabilities are systematically overconfident on semantically broken mutations and unavailable altogether on black-box APIs that omit token logprobs.
2. **Expensive Multi-Model Ensembling (MUCOCO Appendix J):** Resolving inconsistencies via cross-model voting multiplies inference cost ($3\times$+) and still offers no targeted counterexample when models disagree.

`mucoco-guard` addresses both gaps without accessing ground-truth unit tests at inference time:

1. **Deterministic 9-Operator AST Mutation Engine (`mutators.py`):** Covers Lexical (`rename_vars_sequential`, `rename_vars_random`, `rename_func_literal`), Syntactic (`for_to_while`, `for_to_enumerate`, `if_else_branch_flip`), and Logical (`demorgan_rewrite`, `commutative_swap`, `constant_unfold`) transformations with 100% reference semantic verification (`270/270` pairs).
2. **Test-Free Differential Fuzzing (`fuzz_equiv.py`):** Infers parameter types and docstring examples directly from the prompt to synthesize $M=25$ edge-case and random inputs, isolating behavioral divergence $D_{\text{func}} \in [0, 1]$ and a minimal counterexample witness $x^*$ inside an isolated subprocess sandbox (`sandbox.py`).
3. **FASE-AST Dispersion & 5-Fold Calibrated Abstention (`uncertainty.py`):** Combines $D_{\text{func}}$, alpha-normalized AST Kruskal-MST dispersion (`fase_ast_entropy`), and token uncertainty (with automatic black-box fallback when logprobs are absent), calibrated via 5-fold stratified CV using Temperature Scaling, Platt Scaling, and pure-NumPy PAVA Isotonic Regression.
4. **Witness-Guided Single-Model Self-Repair (`repair.py`):** Triggered *only* when test-free signals flag inconsistency ($D_{\text{func}} > 0$ or risk $\ge \tau = 0.35$), feeding both specifications, both candidate programs, and $(x^*, C_{\text{orig}}(x^*), C_{\text{mut}}(x^*))$ back to the same single LLM to synthesize a unified repair.

---

## 2. Experimental Setup & Provenance Stamps

To adhere strictly to scientific transparency, every metric below explicitly identifies its execution backend:

- **Primary Full-Benchmark Run (`SIMULATED_BENCHMARK`, $N = 270$ pairs):** All 30 curated Python tasks $\times$ 9 AST operators (`simulated-mucoco-v1`), generating real executable Python candidates and realistic AST faults (boundary comparisons, De Morgan polarity flips, branch polarity errors, off-by-one arithmetic, and invalidity/timeout cases) evaluated inside the real subprocess sandbox.
- **Live API Validation Slice (`LIVE_LLM (gemini-3.5-flash-lite)`, $N = 63$ pairs):** Executed against Google's Gemini API (`gemini-3.5-flash-lite`, `temperature=0.0`) on 7 tasks (`MG-01`, `MG-02`, `MG-09`, `MG-13`, `MG-17`, `MG-20`, `MG-24` $\times$ 9 operators = 63 pairs, 62,009 baseline tokens), covering both baseline tasks and 5 harder algorithmic/stateful tasks.

---

## 3. Quantitative Results (`SIMULATED_BENCHMARK`, $N = 270$)

### 3.1 Consistency Error Rate (CER) & Single-Model Self-Repair

| Mutation Family | Pairs | Baseline CER | Post-Repair CER | Relative Reduction |
| :--- | :---: | :---: | :---: | :---: |
| **Lexical** (3 operators) | 90 | 15.56% (14/90) | 4.44% (4/90) | -71.4% |
| **Syntactic** (3 operators) | 90 | 22.22% (20/90) | 3.33% (3/90) | -85.0% |
| **Logical** (3 operators) | 90 | 17.78% (16/90) | 5.56% (5/90) | -68.8% |
| **Overall** | **270** | **18.52% (50/270)** | **4.44% (12/270)** | **-76.0%** |

- **MUCOCO 3-Class Baseline Breakdown:** `CONSISTENT_CORRECT` = 220, `CONSISTENT_INCORRECT` = 0, `INCONSISTENT_CORRECTNESS` = 45, `INCONSISTENT_INVALIDITY` = 2, `INCONSISTENT_INCORRECTNESS` = 3.
- **Post-Repair Breakdown & Statistical Significance:** 38 of 50 inconsistent pairs were cleanly resolved with 0 regressions (`CONSISTENT_CORRECT` = 255, `CONSISTENT_INCORRECT` = 3, `INCONSISTENT_CORRECTNESS` = 12). Exact binomial **McNemar's test** yields **$p = 7.28 \times 10^{-12}$** ($\chi^2_{\text{cc}} = 36.03$).
- **Task Pass@1:** Increases from **93.33%** (baseline) to **94.81%** (+1.48 pp) after selective single-model repair.
- **Token Cost Efficiency:** Repair triggered on only `52/270` pairs (19.3%), adding `64,034` tokens on top of `235,526` baseline tokens (**1.272$\times$ total cost**, versus **3.000$\times$** for an unconditional 3-model ensemble).

### 3.2 Pre-Execution Inconsistency Detection & Calibration

| Detector / Calibrator | AUROC | Uniform ECE | Adaptive ECE | Brier Score | Selective AURC (0%$\to$50%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Raw Token Uncertainty (MUCOCO App. I) | 0.8785 | — | — | — | 0.0707 |
| FASE-AST Structural Entropy | 0.5803 | — | — | — | — |
| Differential Fuzzing ($D_{\text{func}}$) | **0.9852** | — | — | — | **0.0423** |
| Combined Risk (Raw) | 0.9735 | 0.1301 | 0.1374 | 0.1091 | — |
| + Temperature Scaling (5-fold CV) | — | 0.1190 | 0.1342 | 0.1032 | — |
| + Platt Scaling (5-fold CV) | — | 0.0523 | 0.0336 | 0.0442 | — |
| **+ PAVA Isotonic (5-fold CV)** | **0.9595** | **0.0228** | **0.0274** | **0.0412** | **0.0525** |

PAVA Isotonic calibration reduces Uniform ECE by **82.5%** ($0.1301 \to 0.0228$) and Brier score by **62.3%** ($0.1091 \to 0.0412$). Because `D_func` catches behavioral divergence on synthesized edge cases while remaining agnostic to valid syntactic refactorings, it achieves **0.9852 AUROC** without any access to hidden unit tests.

---

## 4. Live API Validation Slice (`LIVE_LLM (gemini-3.5-flash-lite)`, $N = 63$)

Running `mucoco-guard run --mode live --provider gemini --model gemini-3.5-flash-lite` across 7 tasks (`MG-01`, `MG-02`, and the 5 hard tasks `MG-09`, `MG-13`, `MG-17`, `MG-20`, `MG-24` $\times$ 9 operators = 63 pairs) verified live API integration, SHA-256 disk caching, black-box fallback, and real-world inconsistency detection and repair:

- **Logprob Availability:** `gemini-3.5-flash-lite` returned `400 INVALID_ARGUMENT` for `response_logprobs=True`; `LiveLLMBackend` automatically fell back to black-box mode (`has_logprobs=false`, raw token AUROC `0.5000`), shifting uncertainty weights to `0.72 * D_func + 0.28 * FASE-AST`.
- **Real Live Inconsistency Case Study (`MG-09__if_else_branch_flip`):** On `second_largest_distinct`, flipping the `if/else` structure caused `gemini-3.5-flash-lite` to place `first = val` inside the wrong nested `else` block, returning `None` on valid inputs (`WRONG_ANSWER`, `Expected 3, got None`) while the original prompt passed `8/8` tests (`INCONSISTENT_CORRECTNESS`, **1.59% overall CER (`1/63`)**, **2.22% (`1/45`)** on the 5-task hard subset, **4.76% (`1/21`)** on Syntactic mutations).
- **Test-Free Detection & Single-Model Repair:** Without accessing hidden tests, the differential fuzzer flagged **`D_func = 0.6400`** (`16/25` disagreements) and isolated minimal witness `x* = second_largest_distinct([24, 7])` (`Output A = 7` vs `Output B = None`), achieving **`1.0000` AUROC** (`FASE-AST` = `0.6129`; Uniform ECE `0.0330` $\to$ `0.0186` and Adaptive ECE `0.0167` $\to$ `0.0072` via PAVA Isotonic). Witness-guided single-model repair triggered on only `1/63` pairs (`1,222` repair tokens; **`1.0197x` total cost** over `62,009` baseline tokens), synthesizing a unified function that passed `8/8` tests and reduced live CER to **`0.00%` (`0/63`)**.

---

## 5. Honest Limitations & Future Work

1. **Free-Tier API Rate Limits:** The Gemini Free Tier key used during verification enforces 15 RPM on `gemini-3.5-flash-lite`, preventing a full 270-pair live sweep within interactive CLI time bounds (~20+ minutes at 15 RPM). Consequently, the full 270-pair quantitative sweep and figures reflect `SIMULATED_BENCHMARK`, while `LIVE_LLM (gemini-3.5-flash-lite)` was validated on a 63-pair live slice (including 5 hard algorithmic tasks).
2. **Task Complexity & FASE-AST Signal:** On short single-function tasks, valid structural refactorings (`for_to_while`, `if_else_branch_flip`) naturally alter AST topology even when semantics match, limiting standalone `fase_ast_entropy` AUROC (0.5803) compared to `D_func` (0.9852). Multi-sample FASE-AST across $k \ge 5$ generations per prompt variant is a promising extension.
3. **Stateful / External I/O Functions:** `fuzz_equiv.py` targets pure or deterministic Python functions with standard container/primitive type annotations; extending type-directed synthesis to custom classes and stateful objects remains future work.
