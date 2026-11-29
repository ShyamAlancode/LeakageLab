# LeakageLab: Credit-Card Fraud Evaluation Audit

[![CI](https://github.com/ShyamAlancode/LeakageLab/actions/workflows/ci.yml/badge.svg)](https://github.com/ShyamAlancode/LeakageLab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **"How to make a fraud model look 0.999 PR-AUC — and what happens when you strip away the shortcuts."**

A reproducible evaluation audit demonstrating how common methodological shortcuts inflate credit-card fraud scores, whether SMOTE actually helps, and what honest evaluation looks like. **This is an evaluation audit, not a production fraud-detection system.**

### Key Takeaways (10-Seed Audit)
- **Accuracy trap:** Flagging nothing scores **99.83%** accuracy while catching **0.0%** of fraud.
- **Row-identical pre-split leakage (`A′ − B` across 10 seeds, exact same `95` test frauds):** PR-AUC inflates by **+14.2 ± 2.7 pts** (Random Forest), **+9.6 ± 2.6 pts** (LightGBM), and **+1.3 ± 0.8 pts** (Logistic Regression).
- **No-SMOTE control (`B0` vs `B`):** Without SMOTE, Random Forest (`0.8139`) and Logistic Regression (`0.7394`) match or beat SMOTE (`0.7918`, `0.7139`), while SMOTE shifts LightGBM probabilities enough to nearly double default-`0.50` financial cost (`$8,516` vs `$4,763`).
- **Time-ordered split:** With 1 split, `74` frauds, and a 48-hour span, **this dataset cannot answer long-term temporal drift**.

---

## The Problem

Fraud-detection papers and Kaggle notebooks routinely report 99%+ accuracy and near-perfect AUC on the ULB Credit Card Fraud dataset (`284,807` transactions; `283,726` after dropping `1,081` exact duplicates). This project audits **recurring evaluation mistakes** and **quantifies how much each one distorts your numbers**.

## Results Table

Seeds: `[42, 0, 1, 7, 13, 17, 99, 100, 123, 999]` | Bootstrap iters: `200` | Alert budget: `0.50%`

| Setup | Model | Seeds | Positives | Accuracy | ROC-AUC | PR-AUC | PR-AUC 95% CI | Recall@Budget | Recall 95% CI | Prec@Budget | Cap |
|---|---|---:|---:|---|---|---|---|---|---|---|---|
| **Baseline: Flag Nothing (all genuine)** | — | 1 | 95 | 99.83% | 0.5000 | 0.0017 | — | 0.0% | — | 0.0% | 100.0% |
| **A: Leakage Trap (SMOTE Before Split)** | Logistic Regression | 10 | 56,651 | 94.45 ± 0.08% | 0.9885 ± 0.0002 | 0.9901 ± 0.0002 | [0.990, 0.990] | 1.0 ± 0.0% | n/a (capped) | 100.0 ± 0.1% | 1.0% |
| **A: Leakage Trap (SMOTE Before Split)** | Random Forest | 10 | 56,651 | 98.91 ± 0.09% | 0.9993 ± 0.0001 | 0.9993 ± 0.0001 | [0.999, 0.999] | 1.0 ± 0.0% | n/a (capped) | 100.0 ± 0.0% | 1.0% |
| **A: Leakage Trap (SMOTE Before Split)** | LightGBM | 10 | 56,651 | 98.92 ± 0.05% | 0.9995 ± 0.0000 | 0.9994 ± 0.0001 | [0.999, 0.999] | 1.0 ± 0.0% | n/a (capped) | 100.0 ± 0.1% | 1.0% |
| **A': Leakage Trap (Row-Identical Test)** | Logistic Regression | 10 | 95 | 96.79 ± 0.08% | 0.9857 ± 0.0058 | 0.7273 ± 0.0609 | [0.635, 0.815] | 83.7 ± 3.6% | [0.764, 0.904] | 28.1 ± 1.2% | 100.0% |
| **A': Leakage Trap (Row-Identical Test)** | Random Forest | 10 | 95 | 99.71 ± 0.03% | 0.9997 ± 0.0003 | 0.9340 ± 0.0244 | [0.889, 0.968] | 99.1 ± 0.9% | [0.972, 1.000] | 33.3 ± 0.3% | 100.0% |
| **A': Leakage Trap (Row-Identical Test)** | LightGBM | 10 | 95 | 99.07 ± 0.04% | 0.9995 ± 0.0002 | 0.8696 ± 0.0387 | [0.806, 0.927] | 96.6 ± 1.6% | [0.928, 0.996] | 32.4 ± 0.5% | 100.0% |
| **B0: Honest Split-First (No SMOTE)** | Logistic Regression | 10 | 95 | 99.92 ± 0.01% | 0.9746 ± 0.0095 | 0.7394 ± 0.0469 | [0.646, 0.822] | 84.3 ± 2.9% | [0.767, 0.910] | 28.3 ± 1.0% | 100.0% |
| **B0: Honest Split-First (No SMOTE)** | Random Forest | 10 | 95 | 99.95 ± 0.01% | 0.9728 ± 0.0087 | 0.8139 ± 0.0386 | [0.738, 0.882] | 83.7 ± 2.8% | [0.761, 0.901] | 28.1 ± 0.9% | 100.0% |
| **B0: Honest Split-First (No SMOTE)** | LightGBM | 10 | 95 | 99.90 ± 0.04% | 0.8990 ± 0.0469 | 0.6563 ± 0.1137 | [0.563, 0.745] | 77.1 ± 5.7% | [0.691, 0.851] | 25.9 ± 1.9% | 100.0% |
| **B: Honest Split-First (SMOTE in Train Only)** | Logistic Regression | 10 | 95 | 97.46 ± 0.15% | 0.9743 ± 0.0116 | 0.7139 ± 0.0636 | [0.619, 0.806] | 83.8 ± 3.3% | [0.764, 0.905] | 28.1 ± 1.1% | 100.0% |
| **B: Honest Split-First (SMOTE in Train Only)** | Random Forest | 10 | 95 | 99.80 ± 0.05% | 0.9785 ± 0.0061 | 0.7918 ± 0.0439 | [0.712, 0.867] | 84.7 ± 3.3% | [0.777, 0.913] | 28.4 ± 1.1% | 100.0% |
| **B: Honest Split-First (SMOTE in Train Only)** | LightGBM | 10 | 95 | 99.26 ± 0.12% | 0.9719 ± 0.0077 | 0.7739 ± 0.0578 | [0.693, 0.851] | 84.4 ± 3.7% | [0.773, 0.912] | 28.3 ± 1.2% | 100.0% |
| **C0: Time-Ordered Split (No SMOTE)** | Logistic Regression | 10 | 74 | 99.93 ± 0.00% | 0.9787 ± 0.0000 | 0.7403 ± 0.0000 | [0.642, 0.830] | 83.8 ± 0.0% | [0.752, 0.915] | 21.9 ± 0.0% | 100.0% |
| **C0: Time-Ordered Split (No SMOTE)** | Random Forest | 10 | 74 | 99.96 ± 0.00% | 0.9839 ± 0.0028 | 0.7851 ± 0.0066 | [0.698, 0.870] | 81.2 ± 2.1% | [0.726, 0.898] | 21.2 ± 0.5% | 100.0% |
| **C0: Time-Ordered Split (No SMOTE)** | LightGBM | 10 | 74 | 99.89 ± 0.08% | 0.9019 ± 0.0801 | 0.6161 ± 0.1607 | [0.508, 0.717] | 74.9 ± 8.4% | [0.647, 0.839] | 19.6 ± 2.2% | 100.0% |
| **C: Time-Ordered Split (SMOTE in Train)** | Logistic Regression | 10 | 74 | 97.34 ± 0.03% | 0.9854 ± 0.0001 | 0.7692 ± 0.0003 | [0.665, 0.862] | 84.1 ± 0.6% | [0.762, 0.918] | 22.0 ± 0.1% | 100.0% |
| **C: Time-Ordered Split (SMOTE in Train)** | Random Forest | 10 | 74 | 99.87 ± 0.01% | 0.9850 ± 0.0021 | 0.8108 ± 0.0045 | [0.724, 0.888] | 85.5 ± 1.3% | [0.771, 0.930] | 22.4 ± 0.3% | 100.0% |
| **C: Time-Ordered Split (SMOTE in Train)** | LightGBM | 10 | 74 | 99.27 ± 0.03% | 0.9804 ± 0.0013 | 0.7683 ± 0.0037 | [0.676, 0.855] | 79.6 ± 0.8% | [0.703, 0.879] | 20.8 ± 0.2% | 100.0% |

> **Alert budget & `Prec@Budget` ceiling**: At a 0.50% alert budget (`283` alerts on ~`56,746` test rows), `Prec@Budget` is bounded by `Positives / 283`: **33.6%** for `B/B0/A'` (`95` frauds) vs. **26.1%** for `C/C0` (`74` frauds). Both `B` and `C` reach ~84% of their ceilings, so the `Prec@Budget` difference reflects test fraud count rather than model quality. Use **`Recall@Budget`** as the headline operational metric.
>
> **Why Setup A's `Recall@Budget` is 1.0%**: SMOTE before splitting turns Setup A's test set into **~50% fraud** (`56,651` positives in `113,302` rows). Flagging the top `0.50%` (`566` rows) can cover at most `566 / 56,651 = 1.0%` of test frauds (`Cap = 1.0%`), so its Recall CI is `n/a (capped)`.
>
> **Uncertainty notation**: `±` values are the **standard deviation across 10 seeds** (note: `C/C0` use one fixed chronological test set so their `±` reflects SMOTE/model randomness only, whereas `A'/B0/B` vary test splits too). **95% CIs** are **test-set bootstrap intervals averaged across all 10 seeds**.

---

## Audit Findings

### 1. Pre-Split Leakage (Row-Identical Paired `A′ − B` Gaps)
In Setup `A′`, the dataset is split *once* per seed into the exact same train/test indices as Setup `B`. `RobustScaler` and `SMOTE` are then fit on the full dataset, and the original test rows are excluded from training—leaving only the leaked scaler and synthetic SMOTE neighbors (interpolated from test frauds) in training, evaluated on the **exact same `95` test frauds** as `B`:

| Model | A′ Mean PR-AUC | B Mean PR-AUC | Row-Identical Paired Gap (`A′ − B`) |
|---|---:|---:|---:|
| **Logistic Regression** | 0.7273 | 0.7139 | **+1.3 ± 0.8 pts** |
| **LightGBM** | 0.8696 | 0.7739 | **+9.6 ± 2.6 pts** |
| **Random Forest** | 0.9340 | 0.7918 | **+14.2 ± 2.7 pts** |

- **Model-family pattern:** The linear model shows minimal inflation (`+1.3` pts) while tree ensembles show substantial inflation (`+9.6` and `+14.2` pts), consistent with [Roth (2026)](https://arxiv.org/abs/2604.04199), which reports that memorization leakage scales with model capacity while global scaling leakage alone is negligible (`|ΔAUC| ≤ 0.005`). This is consistent with **SMOTE before the split** being the main driver (though `A′` leaks both scaler and SMOTE).
- **Why `A` vs `B` is misleading:** In Setup A, PR-AUC jumps to **0.9994** (LightGBM) and **0.9993** (Random Forest), mixing leakage with a ~50% fraud test prevalence (`56,651` positives).

![PR-AUC Across Evaluation Setups](outputs/figures/metric_inflation_barchart.png)
![Precision-Recall Curve Comparison](outputs/figures/pr_curves_comparison.png)

### 2. No-SMOTE Control (`B0` vs `B` and `C0` vs `C`)
Comparing honest splits **without SMOTE (`B0`, `C0`)** against **with SMOTE (`B`, `C`)** shows that SMOTE is not universally helpful:
- **Logistic Regression & Random Forest:** Without SMOTE (`B0`), Random Forest (`0.8139`) and Logistic Regression (`0.7394`) outperform their SMOTE counterparts (`0.7918` and `0.7139`), and also achieve higher accuracy (`99.95%` and `99.92%`).
- **LightGBM:** Default un-tuned LightGBM without SMOTE suffers high variance (`0.6563 ± 0.1137` in `B0`, `0.6161 ± 0.1607` in `C0`), which SMOTE stabilizes (`0.7739 ± 0.0578` in `B`, `0.7683 ± 0.0037` in `C`)—at the cost of shifting predicted probabilities upward (see Financial Cost Analysis below).

### 3. Accuracy as Primary Metric
Raw accuracy in Setup B is **99.26 ± 0.12%** (LightGBM) and **97.46 ± 0.15%** (Logistic Regression). Yet the **Flag Nothing (all-genuine) baseline** achieves **99.83% accuracy** while catching **0.0% of fraud** (`PR-AUC = 0.0017`).

### 4. Time-Ordered Split (Underpowered on 48 Hours)
Moving from random split (`B`) to chronological out-of-time evaluation (`C`) changed LightGBM mean PR-AUC from **0.7739 ± 0.0578** to **0.7683 ± 0.0037** (`-0.6 pts`), while Random Forest changed from **0.7918** to **0.8108** and Logistic Regression rose from **0.7139** to **0.7692**. With only **1 chronological split, `74` test frauds, and a 48-hour window**, **this dataset cannot answer long-term temporal drift**.

### 5. Uncertainty & Fixed Hyperparameters
- **Test-set sampling noise (95% bootstrap CI, averaged across 10 seeds):** With `95` (`B`) or `74` (`C`) test frauds, 95% PR-AUC CIs span ~`±7–10` points (`[0.693, 0.851]` for LightGBM `B`).
- **Training/split noise (`±` std across 10 seeds):** Reported separately; these two sources of variance do not add.
- **No test-set hyperparameter tuning:** All models use fixed default parameters (`LogisticRegression(max_iter=1000)`, `RandomForest(n_estimators=50, max_depth=10)`, `LGBMClassifier(n_estimators=100, max_depth=6, lr=0.05)`). Tuning hyperparameters on the test set is another common source of leakage not exploited here.

---

## Financial Cost Analysis (10-Seed OOF Threshold Selection)

To avoid **selection leakage** (picking a decision threshold on the test set) and eliminate sample-size mismatches, the cost-minimizing threshold is selected using **5-fold out-of-fold (OOF) predictions on 100% of the training data** (SMOTE inside each fold for `B`/`C`; plain fit for `B0`/`C0`), then applied to the full-data model on the untouched test set across **all 10 seeds** (LightGBM):

- **Missed fraud cost** = transaction `Amount` in USD (`Flag Nothing Loss` = sum of all test fraud transaction amounts).
- **False-positive review cost** = **`$15` per flagged genuine transaction** (`$15`/alert assumption).

| Setup (LightGBM, 10 seeds) | Flag Nothing Loss | Default Threshold (`0.50`) | 5-Fold OOF-Selected Threshold |
|---|---:|---:|---:|
| **B: Honest (SMOTE)** | `$11,010 ± $2,300` | `$8,516 ± $1,214` | **`$3,534 ± $1,355`** (`th = 0.90`) |
| **B0: Honest (No SMOTE)** | `$11,010 ± $2,300` | **`$4,763 ± $1,459`** | `$5,153 ± $1,424` (`th = 0.65`) |
| **C: Time-Ordered (SMOTE)** | `$7,728 ± $0` | `$8,041 ± $301` | **`$3,721 ± $436`** (`th = 0.91`) |
| **C0: Time-Ordered (No SMOTE)** | `$7,728 ± $0` | `$3,721 ± $1,367` | **`$3,666 ± $1,232`** (`th = 0.79`) |

SMOTE-balanced training shifts probabilities upward so the default `0.50` threshold triggers excess false positives (`$8,516` in `B`, `$8,041` in `C`—worse than flagging nothing!). Without SMOTE (`B0`, `C0`), probabilities remain calibrated (`$4,763` and `$3,721` at `0.50`). After OOF threshold tuning (`th ≈ 0.90–0.91`), SMOTE achieves the lowest mean cost (`$3,534` in `B`, `$3,721` in `C`).

| Setup B Cost Curve (Seed 42) | Setup C Cost Curve (Seed 42) |
|---|---|
| ![Setup B Cost Curve](outputs/figures/cost_threshold_curve_B.png) | ![Setup C Cost Curve](outputs/figures/cost_threshold_curve_C.png) |

---

## Limitations

- **Pre-release PCA leakage:** Features `V1–V28` in the ULB dataset were PCA-transformed on the full dataset before public release; LeakageLab cannot undo that upstream preprocessing.
- **Short time horizon:** The dataset spans only **48 hours** (`172,792` seconds), which is too short to test long-term concept drift.
- **Single dataset:** Results are demonstrated on one public benchmark (`mlg-ulb/creditcardfraud`).
- **Duplicate removal:** `1,081` exact duplicate rows were dropped before splitting (`284,807 → 283,726`).
- **Small positive counts:** Test splits contain only `95` frauds (`B/B0/A'`) and `74` frauds (`C/C0`), leading to wide PR-AUC confidence intervals.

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
├── .github/workflows/ci.yml
├── leakagelab/
│   ├── __init__.py        # Package root
│   ├── data.py            # Dataset loading, duplicate removal, row-identical & train-only splits
│   ├── models.py          # LR, RF, LightGBM factory
│   ├── metrics.py         # PR-AUC, alert budget metrics, vectorized bootstrap CI, cost analysis
│   ├── experiments.py     # Multi-seed A / A' / B0 / B / C0 / C + 5-fold OOF cost analysis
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
