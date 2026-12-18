# mucoco-guard

Test-free pre-execution inconsistency detection, calibrated abstention, and single-model metamorphic self-repair for code LLMs.

`mucoco-guard` builds on **MUCOCO** ([arXiv:2604.19086](https://arxiv.org/abs/2604.19086), EMNLP Findings 2026) and addresses two practical bottlenecks in metamorphic consistency testing: raw sequence log-probabilities are often poorly calibrated or omitted by black-box APIs (Appendix I), and multi-model ensembling multiplies inference cost without providing targeted counterexamples (Appendix J).

- **Live Interactive Inspector:** [mucoco.vercel.app](https://mucoco.vercel.app)
- **Research Note:** [REPORT.md](REPORT.md)

---

## Overview

Given a Python programming task, `mucoco-guard` applies deterministic AST transformations across three semantic-preserving operator families, runs both variants through a single LLM, and detects behavioral divergence **before touching any hidden ground-truth tests**:

```
  Prompt A (orig) ──┐                                  ┌──> C_orig ──┐
                    ├──> Single LLM + SHA-256 Cache ───┤             ├──> Test-Free Detector
  Prompt B (mut)  ──┘                                  └──> C_mut  ──┘    ├─ Differential Fuzzer (D_func, x*)
                                                                          ├─ FASE-AST MST Dispersion
                                                                          └─ Token Uncertainty (or black-box fallback)
                                                                                 │
                              D_func == 0 & risk < tau ──────────────────────────┼────────────────────────── D_func > 0 or risk >= tau
                                        │                                                                                │
                                        v                                                                                v
                                  Accept Pair                                                            Single-Model Self-Repair
                                (1.0x token cost)                                                Feeds A, B, C_orig, C_mut, witness x*
                                                                                                 back to same model -> unified C_rep
```

### Core Modules

| Module | Responsibility |
| --- | --- |
| [`mutators.py`](src/mucoco_guard/mutators.py) | 9 deterministic `ast.NodeTransformer` operators (3 lexical, 3 syntactic, 3 logical) with `ast.parse`/`ast.unparse` and reference execution checks. |
| [`sandbox.py`](src/mucoco_guard/sandbox.py) | Subprocess isolation with wall-clock timeouts, `resource.setrlimit` memory bounds on Unix, stdout redirection, and fenced-code extraction. |
| [`oracle.py`](src/mucoco_guard/oracle.py) | Exact MUCOCO 3-class consistency oracle (`INCONSISTENT_CORRECTNESS`, `INCONSISTENT_INVALIDITY`, `INCONSISTENT_INCORRECTNESS`) and per-family CER. |
| [`fuzz_equiv.py`](src/mucoco_guard/fuzz_equiv.py) | Type- and docstring-driven fuzzer synthesizing 25 edge-case/random inputs to measure `D_func` and isolate minimal counterexample `x*`. |
| [`uncertainty.py`](src/mucoco_guard/uncertainty.py) | Alpha-normalized AST Kruskal-MST dispersion (`fase_ast_entropy`), token logprob metrics, 5-fold CV Temperature/Platt/PAVA Isotonic calibration, ECE, Brier, AUROC, AURC, and McNemar's test (NumPy/SciPy only). |
| [`repair.py`](src/mucoco_guard/repair.py) | Witness-guided single-model consensus repair triggered selectively on flagged pairs without accessing ground-truth unit tests. |
| [`backends.py`](src/mucoco_guard/backends.py) | Thread-safe SHA-256 JSONL cache supporting Gemini (`google-genai`), OpenAI, DeepSeek, OpenRouter, and deterministic simulation (`--mode simulated`). |
| [`benchmark_tasks.py`](src/mucoco_guard/benchmark_tasks.py) | 30 self-contained Python tasks with type annotations and hidden unit tests, plus an external HumanEval/MBPP JSONL loader. |
| [`reporting.py`](src/mucoco_guard/reporting.py) | Generates 300 DPI `matplotlib` figures and a self-contained static HTML diff/witness inspector. |

---

## Mutation Operators

All 9 operators preserve Python syntax and pass reference-implementation test suites (`270/270` pairs verified across the 30 built-in tasks):

- **Lexical:** `rename_vars_sequential` (`v0, v1, ...`), `rename_vars_random` (seeded), `rename_func_literal` (updates entrypoint & recursive calls)
- **Syntactic:** `for_to_while` (`iter()`/`next()` lowering preserving `break`, `continue`, and `for...else`), `for_to_enumerate`, `if_else_branch_flip`
- **Logical:** `demorgan_rewrite`, `commutative_swap` (type-guarded for numeric `+`, `*`, and pure comparisons), `constant_unfold` (`c -> (c - k) + k`, excluding `bool`)

---

## Quantitative Results

Every run stamps its provenance (`SIMULATED_BENCHMARK` vs `LIVE_LLM (<model>)`). Because Gemini Free Tier enforces a 15 RPM quota (`429 RESOURCE_EXHAUSTED` on full sweeps), the 270-pair full evaluation below was run under `--mode simulated` (real candidate AST faults executed in the subprocess sandbox), supplemented by an 18-pair live validation slice on `gemini-3.5-flash-lite`.

### Full 270-Pair Sweep (`SIMULATED_BENCHMARK`, 30 tasks × 9 operators)

| Mutation Family | Pairs | Baseline CER | Post-Repair CER | Relative Change |
| --- | :---: | :---: | :---: | :---: |
| Lexical | 90 | 15.56% (14/90) | 4.44% (4/90) | -71.4% |
| Syntactic | 90 | 22.22% (20/90) | 3.33% (3/90) | -85.0% |
| Logical | 90 | 17.78% (16/90) | 5.56% (5/90) | -68.8% |
| **Overall** | **270** | **18.52% (50/270)** | **4.44% (12/270)** | **-76.0%** |

- **Statistical significance:** Exact binomial McNemar's test $p = 7.28 \times 10^{-12}$ (38 inconsistent pairs repaired, 0 regressions). Pass@1 improves from `93.33%` to `94.81%`.
- **Pre-execution detection AUROC:** `0.9852` (`D_func` alone), `0.9595` (5-fold CV isotonic combined), `0.8785` (raw token uncertainty), `0.5803` (FASE-AST alone).
- **Calibration (5-fold CV):** Uniform ECE drops from `0.1301` (raw) to `0.0523` (Platt) and `0.0228` (PAVA Isotonic); Brier score drops from `0.1091` to `0.0412`.
- **Token overhead:** Repair triggered on `52/270` pairs (`1.272x` total tokens vs `3.0x` for a 3-model ensemble).

### Live API Validation (`LIVE_LLM (gemini-3.5-flash-lite)`, $N = 63$ pairs)

Executed across 7 tasks (`MG-01`, `MG-02`, `MG-09`, `MG-13`, `MG-17`, `MG-20`, `MG-24` $\times$ 9 operators; `temperature=0.0`). Because `gemini-3.5-flash-lite` rejects `response_logprobs=True` (`400 INVALID_ARGUMENT`), raw token confidence is blind (`0.5000` AUROC) and the detector automatically switches to black-box weights (`0.72 * D_func + 0.28 * FASE-AST`):

- **Real live inconsistency caught and repaired:** On `MG-09` (`second_largest_distinct`) under `if_else_branch_flip`, the mutated branch structure caused the model to nest `first = val` inside the wrong `else` clause (`WRONG_ANSWER`: `Expected 3, got None`), yielding **`1.59%` baseline CER (`1/63`)** (`4.76%` on Syntactic mutations).
- **Test-free detection & self-repair:** `D_func = 0.6400` (`16/25` fuzz disagreements) isolated witness `x* = ([24, 7])` (`7 != None`), achieving **`1.0000` AUROC** (`FASE-AST` = `0.6129`; Uniform ECE `0.0330` $\to$ `0.0186` via PAVA Isotonic). Selective single-model repair triggered on only `1/63` pairs (`1,222` repair tokens; **`1.0197x` total cost** over `62,009` baseline tokens), resolving the bug and reducing live CER to **`0.00%` (`0/63`)**.

| | |
| :---: | :---: |
| ![CER by Mutation Family](public/figures/fig1_cer_by_mutation_family.png) | ![Detector AUROC Comparison](public/figures/fig2_detector_auroc_comparison.png) |
| ![Reliability and Risk-Coverage](public/figures/fig3_reliability_and_risk_coverage.png) | ![Repair Efficiency](public/figures/fig4_repair_efficiency.png) |

---

## Usage

### Installation

```bash
git clone https://github.com/siddharthnverma/mucoco.git
cd mucoco
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -e ".[dev]"
```

### Run Tests

```bash
pytest -v
```

### CLI Pipeline

```bash
# 1. Generate and semantically verify 270 mutated task pairs
mucoco-guard mutate --output artifacts/mutated_dataset.jsonl

# 2. Evaluate (auto-detects .env keys for live mode, or force --mode simulated)
mucoco-guard run \
  --input artifacts/mutated_dataset.jsonl \
  --results artifacts/results.json \
  --stats artifacts/stats.json \
  --mode simulated

# 3. Generate 300 DPI figures and standalone HTML inspector
mucoco-guard report \
  --results artifacts/results.json \
  --stats artifacts/stats.json \
  --figures-dir artifacts/figures \
  --html artifacts/report.html
```

To run against an external HumanEval/MBPP JSONL file or a live provider (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, or `OPENROUTER_API_KEY` in `.env`):

```bash
mucoco-guard mutate --dataset path/to/humaneval.jsonl --output artifacts/mutated_dataset.jsonl
mucoco-guard run --mode live --provider openai --model gpt-4o-mini
```

---

## References

- **MUCOCO** — *Measuring and Mitigating Consistency Errors in Code LLMs* (EMNLP Findings 2026, [arXiv:2604.19086](https://arxiv.org/abs/2604.19086))
- **ReCode** — Wang et al., *ReCode: Robustness Evaluation of Code Generation Models* (`amazon-science/recode`)
- **NatGen** — Chakraborty et al., *NatGen: Generative Pre-training by "Naturalizing" Source Code* (`saikat107/NatGen`)
- **CodeGenUQ / UQLM** — Differential execution consistency for test-free code uncertainty
- **FASE** — Structural AST dispersion for code uncertainty estimation ([arXiv:2606.09800](https://arxiv.org/abs/2606.09800))
- **EvalPlus & Turbulence** — Isolated execution sandboxing and formal diff inspection
