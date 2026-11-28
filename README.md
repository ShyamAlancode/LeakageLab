# LeakageLab: Credit-Card Fraud Evaluation Audit

[![CI](https://github.com/ShyamAlancode/LeakageLab/actions/workflows/ci.yml/badge.svg)](https://github.com/ShyamAlancode/LeakageLab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **"How I made a fraud model look 99% accurate — and why that was completely wrong."**

A reproducible evaluation audit demonstrating how common methodological shortcuts inflate credit-card fraud scores, and what honest evaluation looks like. **This is an evaluation audit, not a production fraud-detection system.**

### Key Takeaways (10-Seed Audit)
- **Accuracy trap:** Flagging nothing scores **99.83%** accuracy while catching **0.0%** of fraud.
- **Pre-split SMOTE inflation (seed-matched on original test rows):** PR-AUC rises by **+10.7 pts** (LightGBM), **+15.5 pts** (Random Forest), and **+3.0 pts** (Logistic Regression).
- **Time-ordered split:** No significant degradation detected on this 48-hour dataset.
- **Small positive counts:** Test sets hold only **74–95** frauds, so 95% bootstrap CIs are wide (~`±7–10` pts).

---

## The Problem

Fraud-detection papers and Kaggle notebooks routinely report 99%+ accuracy and near-perfect AUC on the ULB Credit Card Fraud dataset (`284,807` transactions; `283,726` after dropping `1,081` exact duplicates). This project audits **four recurring mistakes** and **quantifies how much each one distorts your numbers**.

## Results Table

Seeds: `[42, 0, 1, 7, 13, 17, 99, 100, 123, 999]` | Bootstrap iters: `200` | Alert budget: `0.50%`

| Setup | Model | Seeds | Positives | Accuracy | ROC-AUC | PR-AUC | PR-AUC 95% CI | Recall@Budget | Recall 95% CI | Prec@Budget | Cap |
|---|---|---:|---:|---|---|---|---|---|---|---|---|
| **Baseline: Flag Nothing (all genuine)** | — | 1 | 95 | 99.83% | 0.5000 | 0.0017 | — | 0.0% | — | 0.0% | 100.0% |
| **A: Leakage Trap (SMOTE Before Split)** | Logistic Regression | 10 | 56,651 | 94.45 ± 0.08% | 0.9885 ± 0.0002 | 0.9901 ± 0.0002 | [0.990, 0.991] | 1.0 ± 0.0% | [0.010, 0.010] | 100.0 ± 0.1% | 1.0% |
| **A: Leakage Trap (SMOTE Before Split)** | Random Forest | 10 | 56,651 | 98.91 ± 0.09% | 0.9993 ± 0.0001 | 0.9993 ± 0.0001 | [0.999, 0.999] | 1.0 ± 0.0% | [0.010, 0.010] | 100.0 ± 0.0% | 1.0% |
| **A: Leakage Trap (SMOTE Before Split)** | LightGBM | 10 | 56,651 | 98.92 ± 0.05% | 0.9995 ± 0.0000 | 0.9994 ± 0.0001 | [0.999, 0.999] | 1.0 ± 0.0% | [0.010, 0.010] | 100.0 ± 0.1% | 1.0% |
| **A': Leakage Trap (Original Test Rows Only)** | Logistic Regression | 10 | 98 (83–111) | 97.45 ± 0.08% | 0.9863 ± 0.0053 | 0.7441 ± 0.0574 | [0.585, 0.811] | 85.4 ± 3.3% | [0.775, 0.914] | 29.4 ± 2.9% | 100.0% |
| **A': Leakage Trap (Original Test Rows Only)** | Random Forest | 10 | 98 (83–111) | 99.80 ± 0.02% | 0.9995 ± 0.0004 | 0.9464 ± 0.0216 | [0.916, 0.980] | 99.3 ± 0.5% | [0.960, 1.000] | 34.2 ± 3.5% | 100.0% |
| **A': Leakage Trap (Original Test Rows Only)** | LightGBM | 10 | 98 (83–111) | 99.25 ± 0.05% | 0.9996 ± 0.0001 | 0.8807 ± 0.0443 | [0.844, 0.939] | 96.2 ± 1.3% | [0.919, 1.000] | 33.1 ± 3.1% | 100.0% |
| **B: Honest Split-First (SMOTE in Train Only)** | Logistic Regression | 10 | 95 | 97.46 ± 0.15% | 0.9743 ± 0.0116 | 0.7139 ± 0.0636 | [0.580, 0.772] | 83.8 ± 3.3% | [0.735, 0.888] | 28.1 ± 1.1% | 100.0% |
| **B: Honest Split-First (SMOTE in Train Only)** | Random Forest | 10 | 95 | 99.80 ± 0.05% | 0.9785 ± 0.0061 | 0.7918 ± 0.0439 | [0.714, 0.862] | 84.7 ± 3.3% | [0.755, 0.909] | 28.4 ± 1.1% | 100.0% |
| **B: Honest Split-First (SMOTE in Train Only)** | LightGBM | 10 | 95 | 99.26 ± 0.12% | 0.9719 ± 0.0077 | 0.7739 ± 0.0578 | [0.707, 0.854] | 84.4 ± 3.7% | [0.728, 0.882] | 28.3 ± 1.2% | 100.0% |
| **C: Time-Ordered Split (Out-of-Time Test)** | Logistic Regression | 10 | 74 | 97.34 ± 0.03% | 0.9854 ± 0.0001 | 0.7692 ± 0.0003 | [0.652, 0.856] | 84.1 ± 0.6% | [0.765, 0.917] | 22.0 ± 0.1% | 100.0% |
| **C: Time-Ordered Split (Out-of-Time Test)** | Random Forest | 10 | 74 | 99.87 ± 0.01% | 0.9850 ± 0.0021 | 0.8108 ± 0.0045 | [0.719, 0.882] | 85.5 ± 1.3% | [0.762, 0.924] | 22.4 ± 0.3% | 100.0% |
| **C: Time-Ordered Split (Out-of-Time Test)** | LightGBM | 10 | 74 | 99.27 ± 0.03% | 0.9804 ± 0.0013 | 0.7683 ± 0.0037 | [0.655, 0.834] | 79.6 ± 0.8% | [0.705, 0.892] | 20.8 ± 0.2% | 100.0% |

> **Alert budget & `Prec@Budget` ceiling**: At a 0.50% alert budget (`283` alerts on ~`56,746` test rows), `Prec@Budget` is bounded by `Positives / 283`: **33.6%** for `B` (`95` frauds) vs. **26.1%** for `C` (`74` frauds). Both `B` and `C` achieve ~84% of their respective ceilings, so the `Prec@Budget` difference reflects test fraud count rather than model quality. Use **`Recall@Budget`** as the headline operational metric.
>
> **Why Setup A's `Recall@Budget` is 1.0%**: SMOTE before splitting turns Setup A's test set into **~50% fraud** (`56,651` positives in `113,302` rows). Flagging the top `0.50%` (`566` rows) can cover at most `566 / 56,651 = 1.0%` of test frauds (`Cap = 1.0%`).
>
> **Uncertainty notation**: `±` values are the **standard deviation across 10 seeds** (note: `C` uses one fixed chronological test set so its `±` reflects SMOTE/model randomness only, whereas `B` varies both train/test splits and SMOTE/model randomness). **95% CIs** are **test-set bootstrap intervals from the first seed (`42`) only** (test-set sampling noise).

---

## Audit Findings

### Mistake 1 — SMOTE Before the Split (Per-Seed Paired Leakage Gaps)
Applying SMOTE to the full dataset **before** splitting interpolates synthetic fraud examples across the future train/test boundary. Evaluating Setup A′ (same leaked models tested *only* on original, non-synthetic test rows at real ~0.17% prevalence) against Setup B across the same 10 seeds separates leakage from test-prevalence distortion (seed-matched):

| Model | A′ Mean PR-AUC | B Mean PR-AUC | Per-Seed Paired Gap (`A′ − B`) |
|---|---:|---:|---:|
| **Logistic Regression** | 0.7441 | 0.7139 | **+3.0 ± 2.9 pts** |
| **LightGBM** | 0.8807 | 0.7739 | **+10.7 ± 3.3 pts** |
| **Random Forest** | 0.9464 | 0.7918 | **+15.5 ± 3.5 pts** |

- **Model-family pattern:** The linear model shows little inflation (`+3.0` pts) while tree ensembles show much more (`+10.7` and `+15.5` pts), consistent with [Roth (2026)](https://arxiv.org/abs/2604.04199), which reports that memorization leakage scales with model capacity while global scaling leakage alone has negligible impact (`|ΔAUC| ≤ 0.005`). This is consistent with **SMOTE before the split** being the main driver (though A′ leaks both scaler and SMOTE).
- **Why `A` vs `B` is misleading:** In Setup A, PR-AUC jumps to **0.9994** (LightGBM) and **0.9993** (Random Forest), but that mixes leakage with a ~50% fraud test prevalence (`56,651` positives) and is not comparable to ~0.17% prevalence.

![PR-AUC Across Evaluation Setups](outputs/figures/metric_inflation_barchart.png)
![Precision-Recall Curve Comparison](outputs/figures/pr_curves_comparison.png)

### Mistake 2 — Accuracy as Primary Metric
Raw accuracy in Setup B is **99.26 ± 0.12%** (LightGBM) and **97.46 ± 0.15%** (Logistic Regression). Yet the **Flag Nothing (all-genuine) baseline** achieves **99.83% accuracy** while catching **0.0% of fraud** (`PR-AUC = 0.0017`). Under a 0.50% alert budget (`Cap = 100.0%`), LightGBM catches **84.4 ± 3.7%** of frauds (`B`).

### Mistake 3 — Random Split vs. Time-Ordered Validation (No Significant Temporal Degradation Detected)
Moving from random split (`B`) to chronological out-of-time evaluation (`C`) changed LightGBM mean PR-AUC from **0.7739 ± 0.0578** to **0.7683 ± 0.0037** (`-0.6 pts`), while Random Forest changed from **0.7918** to **0.8108** and Logistic Regression rose from **0.7139** to **0.7692**. Seed-42 95% bootstrap CIs overlap heavily (`[0.707, 0.854]` vs. `[0.655, 0.834]`), so **no significant temporal degradation is detected** on this 48-hour dataset. LightGBM's low std across seeds in `C` (`0.0037`) also shows no training-seed collapse.

### Mistake 4 — Two Distinct Sources of Uncertainty
- **Test-set sampling noise (95% bootstrap CI, seed 42):** With only `95` (`B`) or `74` (`C`) positive examples in the test set, 95% bootstrap CIs on PR-AUC span ~`±7–10` points (e.g., `[0.707, 0.854]` for LightGBM `B`).
- **Training/split noise (`±` std across 10 seeds):** Repeating across 10 seeds measures sensitivity to train/test partitioning and SMOTE randomness (`±0.0578` PR-AUC for LightGBM `B`). Because these measure different sources of variation, they should be reported separately rather than added together.

---

## Financial Cost Analysis (`$15`/Alert Assumption, Validation-Selected Threshold)

To avoid **selection leakage** (picking a decision threshold on the test set), the cost-minimizing threshold is chosen on a **25% validation slice of the training set** (stratified for `B`, chronological tail of train for `C`) under an assumed **`$15` manual review cost per false positive**, then evaluated once on the untouched test set (seed `42`, LightGBM):

| Setup | Flag Nothing Loss | Default Threshold (`0.50`) | Validation-Selected Threshold |
|---|---:|---:|---:|
| **Setup B (Random Split)** | `$14,766` | `$8,492` | **`$4,400`** (`th = 0.87`) |
| **Setup C (Time-Ordered)** | `$7,728` | `$7,843` | **`$3,942`** (`th = 0.94`) |

Because SMOTE-balanced training shifts predicted probabilities upward, the default `0.50` threshold triggers excess false positives (in Setup C, costing slightly more than flagging nothing!). Validation-set threshold tuning cuts total cost roughly in half on both splits.

Cost-analysis caveats:
- The validation threshold comes from a model trained on 75% of the training data, then applied to the full-data model.
- For Setup C, the validation-picked threshold (`0.94`) costs `$3,942` vs. `$3,039` for the test-set minimum, so the threshold does not transfer perfectly.

| Setup B Cost Curve | Setup C Cost Curve |
|---|---|
| ![Setup B Cost Curve](outputs/figures/cost_threshold_curve_B.png) | ![Setup C Cost Curve](outputs/figures/cost_threshold_curve_C.png) |

---

## Limitations

- **Pre-release PCA leakage:** Features `V1–V28` in the ULB dataset were PCA-transformed on the full dataset before public release; LeakageLab cannot undo that upstream preprocessing.
- **Short time horizon:** The dataset spans only **48 hours** (`172,792` seconds), which is too short to capture long-term concept drift.
- **Single dataset:** Results are demonstrated on one public benchmark (`mlg-ulb/creditcardfraud`).
- **Duplicate removal:** `1,081` exact duplicate rows were dropped before splitting (`284,807 → 283,726`).
- **Small positive counts:** Test splits contain only `95` frauds (`B`) and `74` frauds (`C`), leading to wide PR-AUC confidence intervals.
- **Single-seed bootstrap CIs:** 95% bootstrap CIs are computed on the primary seed (`42`) only; the remaining 9 seeds contribute to the cross-seed `mean ± std`.

---

## Related Work

- **Hayat & Magnier (2025)**, *Data Leakage and Deceptive Performance: A Critical Examination of Credit Card Fraud Detection Methodologies*, Mathematics 13(16), 2563 ([arXiv:2506.02703](https://arxiv.org/abs/2506.02703), [DOI](https://doi.org/10.3390/math13162563)) — identifies preprocessing leakage, vague reporting, weak temporal validation and metric manipulation, with a case study on this dataset.
- **Kabane (2024)**, *Impact of Sampling Techniques and Data Leakage on XGBoost Performance in Credit Card Fraud Detection* ([arXiv:2412.07437](https://arxiv.org/abs/2412.07437)) — compares no sampling, post-split and pre-split sampling on ULB.
- **Baisholan et al. (2025)**, *A Systematic Review of Machine Learning in Credit Card Fraud Detection Under Original Class Imbalance*, Computers 14(10), 437 ([paper](https://www.mdpi.com/2073-431X/14/10/437)) — a systematic review restricted to studies that keep the original class imbalance; 44 of 663 full-text records met its inclusion criteria, and only 5 of those 44 reported AUC-PR.
- **Roth (2026, preprint)**, *Which Leakage Types Matter?* ([arXiv:2604.04199](https://arxiv.org/abs/2604.04199)) — finds scaler leakage negligible and memorization leakage scaling with model capacity.

---

## Project Structure

```
LeakageLab/
├── leakagelab/
│   ├── __init__.py        # Package root
│   ├── data.py            # Dataset loading, duplicate removal, train-only scaler splits
│   ├── models.py          # LR, RF, LightGBM factory
│   ├── metrics.py         # PR-AUC, alert budget metrics, vectorized bootstrap CI, cost analysis
│   ├── experiments.py     # Multi-seed Setup A / A' / B / C runners + val threshold selection
│   ├── visualize.py       # Publication figures
│   └── cli.py             # CLI entrypoint
├── notebooks/
│   └── 01_leakage_audit_walkthrough.ipynb
├── tests/
│   ├── test_bootstrap_fast.py
│   ├── test_data.py
│   ├── test_leakage.py
│   └── test_metrics.py
├── outputs/               # Generated results (CSV, Markdown, figures)
├── data/                  # creditcard.csv (download separately)
├── LICENSE                # MIT License
├── Makefile               # One-command reproduction
├── run_audit.py
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset
# kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip
# Place creditcard.csv in data/

# 3. Run the full 10-seed audit (or use Makefile)
make audit
# Equivalent to:
python run_audit.py --n-bootstrap 200 --seeds 42,0,1,7,13,17,99,100,123,999 --n-jobs 2

# If interrupted, resume from partial checkpoints:
python run_audit.py --n-bootstrap 200 --seeds 42,0,1,7,13,17,99,100,123,999 --n-jobs 2 --resume

# 4. Quick mode (single seed, 30 bootstrap iters) & tests
make quick   # python run_audit.py --quick
make test    # python -m pytest tests -v
```

---

## Tech Stack

Python · pandas · NumPy · scikit-learn · imbalanced-learn (SMOTE) · LightGBM · matplotlib · pytest

---

## License

MIT — see [LICENSE](LICENSE).
