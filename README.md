# LeakageLab: Credit-Card Fraud Evaluation Audit

[![CI](https://github.com/ShyamAlancode/LeakageLab/actions/workflows/ci.yml/badge.svg)](https://github.com/ShyamAlancode/LeakageLab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **TL;DR:**
> 1. **Pre-split SMOTE inflates tree PR-AUC by +9.4 to +13.4 pts** even when test rows and training sizes are matched (`A′ − B`), while global scaling leakage alone adds ~**0.0 pts** (`A′-Scaler − B`) and Logistic Regression (`+0.5 ± 0.6` pts) shows no leak within noise.
> 2. **SMOTE hurts LR and gives no benefit for RF or tuned LightGBM on `5×2` random k-folds:** plain training (`B0`) beats SMOTE (`B`) for Logistic Regression (`+2.5 ± 1.4` pts, Nadeau–Bengio `95% CI [+0.6, +4.4]`), tends to beat SMOTE for Random Forest (`+3.7 ± 3.4` pts, `95% CI [-0.8, +8.3]`), and ties inner-val-tuned LightGBM (`+1.5 ± 2.2` pts, `95% CI [-1.4, +4.4]`). *(On one chronological window with `74` frauds, SMOTE scored slightly higher for all three models.)*
> 3. **Cost-optimal thresholding without SMOTE (`B0`)** was cheaper than SMOTE (`B`) in `9/10` folds at `$15`/false positive by about **`$305` per fold** on average (Nadeau–Bengio `95% CI [-$36, +$646]`, small and not clearly different from zero); the large difference is at the default `0.50` threshold (`$4,792` vs `$3,191` at `$15`, and `$10,259` vs `$3,334` at `$50`), where SMOTE models over-alert without threshold tuning.

A reproducible evaluation audit quantifying how common preprocessing, metric, and validation shortcuts distort credit-card fraud scores on the ULB dataset (`284,807` raw rows; `283,726` after dropping `1,081` exact duplicates, `473` frauds). **This is an evaluation audit, not a production fraud-detection system.**

---

## Core Results (`RepeatedStratifiedKFold 5×2`, `1,000` Bootstrap Iters)

Full 22-row breakdown (including `Setup A` with its artificial `50%`-fraud test set, `A′-Scaler`, and `C0`) is in [outputs/results_table.md](outputs/results_table.md).

| Setup | Model | Folds/Seeds | Positives | ROC-AUC | PR-AUC | PR-AUC 95% CI | Recall@Budget | Prec@Budget |
|---|---|---:|---:|---|---|---|---|---|
| **Baseline: Flag Nothing** | — | 1 | 95 | 0.5000 | 0.0017 | — | 0.0% | 0.0% |
| **A′: Matched-Size Row-Identical Leak** | Logistic Regression | 10 | 95 | 0.9861 ± 0.0052 | 0.7228 ± 0.0245 | [0.622, 0.821] | 85.2 ± 3.0% | 28.5 ± 1.0% |
| **A′: Matched-Size Row-Identical Leak** | Random Forest | 10 | 95 | 0.9997 ± 0.0003 | 0.9282 ± 0.0332 | [0.876, 0.972] | 99.1 ± 0.9% | 33.1 ± 0.2% |
| **A′: Matched-Size Row-Identical Leak** | LightGBM (tuned) | 10 | 95 | 0.9999 ± 0.0000 | 0.9264 ± 0.0173 | [0.881, 0.963] | 99.9 ± 0.3% | 33.4 ± 0.2% |
| **B0: Honest Split-First (No SMOTE)** | Logistic Regression | 10 | 95 | 0.9752 ± 0.0095 | 0.7427 ± 0.0230 | [0.649, 0.829] | 85.4 ± 2.9% | 28.6 ± 0.9% |
| **B0: Honest Split-First (No SMOTE)** | Random Forest | 10 | 95 | 0.9742 ± 0.0061 | 0.8311 ± 0.0270 | [0.756, 0.900] | 84.8 ± 2.8% | 28.3 ± 0.9% |
| **B0: Honest Split-First (No SMOTE)** | LightGBM (tuned) | 10 | 95 | 0.9809 ± 0.0063 | **0.8479 ± 0.0205** | [0.774, 0.914] | 87.5 ± 1.9% | 29.3 ± 0.5% |
| **B: Honest Split-First (SMOTE in Train)** | Logistic Regression | 10 | 95 | 0.9770 ± 0.0063 | 0.7179 ± 0.0220 | [0.616, 0.816] | 84.8 ± 2.6% | 28.3 ± 0.8% |
| **B: Honest Split-First (SMOTE in Train)** | Random Forest | 10 | 95 | 0.9813 ± 0.0055 | 0.7938 ± 0.0280 | [0.711, 0.873] | 85.8 ± 1.7% | 28.7 ± 0.5% |
| **B: Honest Split-First (SMOTE in Train)** | LightGBM (tuned) | 10 | 95 | 0.9759 ± 0.0067 | 0.8328 ± 0.0235 | [0.758, 0.901] | 87.2 ± 2.2% | 29.2 ± 0.7% |
| **C0: Time-Ordered (No SMOTE)** | LightGBM (tuned) | 10 | 74 | 0.9841 ± 0.0000 | 0.7830 ± 0.0000 | [0.684, 0.875] | 82.4 ± 0.0% | 21.6 ± 0.0% |
| **C: Time-Ordered (SMOTE in Train)** | LightGBM (tuned) | 10 | 74 | 0.9733 ± 0.0016 | 0.7953 ± 0.0018 | [0.706, 0.878] | 84.2 ± 1.6% | 22.0 ± 0.4% |

> **Why we lead with `A′` instead of `A`:** In Setup `A` (SMOTE before split, evaluated on the mixed synthetic/real test set), LightGBM reaches **0.9999 PR-AUC**—but that number is dominated by turning the test set into ~`50%` fraud (`56,651` positives), where a random classifier already scores `0.50` PR-AUC. Setup `A′` strips out that prevalence illusion by evaluating on the **exact same original test rows** as `B`, with synthetic training counts subsampled to match `B`.
>
> **CV & Tuning Schemes:** `A′`, `A′-Scaler`, `B0`, and `B` use `RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)` (2 disjoint 5-fold passes over all `283,726` rows; note that the two repeats reuse the same `473` frauds). LightGBM is tuned **once per fold on original pre-SMOTE `X_train`** using an inner `20%` validation slice (stratified for `A`–`B`; chronological last `20%` for `C`/`C0`), and the selected config is reused across matched setups (`A`, `A′`, `A′-Scaler`, `B`, `B0`; and `C`, `C0`). **Only LightGBM is tuned; Logistic Regression and Random Forest use fixed defaults**, which affects cross-model comparisons.
>
> **Interval types:** `PR-AUC 95% CI` in the table above is a **within-fold bootstrap** over test rows (averaged across folds), whereas the `A′ − B` and `B0 − B` intervals below are **across-fold** paired intervals.

---

## Audit Findings

### 1. Pre-Split Leakage Isolation (`A′ − B` and `A′-Scaler − B`)
Each fold of `A′` and `A′-Scaler` shares the **exact same test rows** and **matched training set size** as `B`. Because `5×2` repeated CV reuses the same `473` frauds, `95%` paired `t`-intervals below use the **Nadeau–Bengio corrected SE** ($\sqrt{1/10 + 0.25} \cdot s$; note that this correction is an approximation when applied to repeated `k`-fold CV):

| Model | `A′` PR-AUC | `A′-Scaler` PR-AUC | `B` PR-AUC | Full Leak (`A′ − B`) | Scaler-Only (`A′-Scaler − B`) |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.7228 | 0.7178 | 0.7179 | `+0.5 ± 0.6 pts` `[-0.3, +1.3]` | `0.0 ± 0.0 pts` |
| **LightGBM** | 0.9264 | 0.8329 | 0.8328 | **+9.4 ± 2.2 pts** `[+6.4, +12.3]` | `0.0 ± 0.4 pts` |
| **Random Forest** | 0.9282 | 0.7943 | 0.7938 | **+13.4 ± 2.8 pts** `[+9.8, +17.1]` | `+0.1 ± 0.2 pts` |

- **Pre-split SMOTE drives the tree-model gap; LR shows none within noise:** Scaler-only leakage (`A′-Scaler − B`) is essentially zero across all three models (`|Δ| ≤ 0.1` pts), consistent with [Roth (2026)](https://arxiv.org/abs/2604.04199), which finds that normalization leakage matters least while selection leakage matters most. Pre-split SMOTE adds `+9.4` pts to LightGBM and `+13.4` pts to Random Forest, whereas Logistic Regression (`+0.5 ± 0.6` pts, `95% CI [-0.3, +1.3]`) shows no leak within noise.

![PR-AUC Across Evaluation Setups](outputs/figures/metric_inflation_barchart.png)
![Precision-Recall Curve Comparison](outputs/figures/pr_curves_comparison.png)

### 2. No-SMOTE Control (`B0` vs `B` and `C0` vs `C`) & LightGBM Tuning
Once LightGBM's bin-sampling artifact (`bin_construct_sample_cnt=200000` subsampling `227k–510k` train rows, fixed at `10_000_000`) is fixed and hyperparameters are tuned on pre-SMOTE inner validation:
- **Random k-fold (`B0 − B`, `5×2` folds, Nadeau–Bengio 95% CIs):** Plain training (`B0`) beats SMOTE (`B`) for Logistic Regression (**`+2.5 ± 1.4 pts`**, `95% CI [+0.6, +4.4]`, `10/10` folds). For Random Forest, SMOTE gives no benefit and tends to be worse (`+3.7 ± 3.4 pts` for `B0`, `9/10` folds, corrected `95% CI [-0.8, +8.3]`). For pre-SMOTE-tuned LightGBM, `B0` and `B` tie statistically (`+1.5 ± 2.2 pts`, `7/10` folds, `95% CI [-1.4, +4.4]`; `0.8479` vs `0.8328`).
- **Single chronological test window (`C0` vs `C`, `74` frauds):** On this single test window, SMOTE scores slightly higher across all three models: LR (`0.7692` vs `0.7403`), RF (`0.8082` vs `0.7851`), and LightGBM (`0.7953` vs `0.7830`). Because `C`/`C0` share one fixed chronological test split (`74` frauds), their effective sample size is **one test window**.

### 3. Accuracy Trap & 48-Hour Temporal Window
- **Accuracy trap:** LightGBM `B` achieves **99.70% accuracy**, yet the **Flag Nothing** baseline already scores **99.83%** while catching **0.0%** of fraud (`PR-AUC = 0.0017`).
- **Temporal drift:** With only **1 chronological split, `74` test frauds, and a 48-hour span**, this dataset cannot answer long-term temporal drift.

---

## Financial Cost Analysis & Sensitivity (LightGBM Only)

To avoid test-set threshold leakage, thresholds are selected via **5-fold out-of-fold (OOF) predictions on `X_train`** (`StratifiedKFold` for `B`/`B0`; `TimeSeriesSplit` for `C`/`C0`, scoring only validation-covered rows). Cost analysis covers **LightGBM only** with a regularized config chosen as a reasonable default (`n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=50, reg_lambda=5.0`). Missed fraud cost = transaction `Amount` (USD).

| Cost Scenario | Setup | Flag Nothing | Default (`0.50`) | OOF-Selected Mean ± Std (Median) |
|---|---|---:|---:|---:|
| **`$5` / false positive** | `B` (SMOTE) | `$11,718` | `$3,230` | `$3,091 ± $1,498` (med `$3,031`, `th=0.71`) |
| **`$5` / false positive** | `B0` (No SMOTE) | `$11,718` | `$3,150` | `$3,073 ± $1,451` (med `$2,977`, `th=0.10`) |
| **`$15` / false positive** | `B` (SMOTE) | `$11,718` | `$4,792` | `$3,338 ± $1,494` (med `$3,451`, `th=0.87`) |
| **`$15` / false positive** | `B0` (No SMOTE) | `$11,718` | `$3,191` | `$3,033 ± $1,526` (med `$3,005`, `th=0.21`) |
| **`$50` / false positive** | `B` (SMOTE) | `$11,718` | `$10,259` | `$4,041 ± $1,895` (med `$3,675`, `th=0.95`) |
| **`$50` / false positive** | `B0` (No SMOTE) | `$11,718` | `$3,334` | `$3,346 ± $1,613` (med `$3,155`, `th=0.33`) |
| **`$15` / all alerts (FP+TP)** | `B` (SMOTE) | `$11,718` | `$6,023` | `$4,501 ± $1,478` (med `$4,666`, `th=0.88`) |
| **`$15` / all alerts (FP+TP)** | `B0` (No SMOTE) | `$11,718` | `$4,295` | `$4,180 ± $1,499` (med `$4,145`, `th=0.26`) |
| **`$15` / false positive** | `C` (SMOTE) | `$7,728` | `$3,791` | `$2,635 ± $489` (med `$2,436`, `th=0.84`) |
| **`$15` / false positive** | `C0` (No SMOTE) | `$7,728` | `$3,984` | `$2,759 ± $0` (med `$2,759`, `th=0.18`) |

At `$15`/false positive, no-SMOTE (`B0`) was cheaper than SMOTE (`B`) in `9/10` folds, by about **`$305` per fold** on average (Nadeau–Bengio `95% CI [-$36, +$646]`), so the OOF-tuned saving is small and not clearly different from zero; the main cost advantage of `B0` is at the default `0.50` threshold (`$3,191` vs `$4,792` at `$15`, and `$3,334` vs `$10,259` at `$50`). On the single chronological test window (`C` vs `C0`), the paired difference is `C − C0 = -$124 ± $489` (effectively a tie). Full sensitivity CSV (`B`, `B0`, `C`, `C0` across all 4 scenarios) is in [outputs/cost_sensitivity.csv](outputs/cost_sensitivity.csv).

| Setup B Cost Curve (Fold 0) | Setup C Cost Curve (Seed 42) |
|---|---|
| ![Setup B Cost Curve](outputs/figures/cost_threshold_curve_B.png) | ![Setup C Cost Curve](outputs/figures/cost_threshold_curve_C.png) |

---

## Limitations & Related Work

LeakageLab is a **replication and extension** of prior data-leakage studies: [Kabane (2024)](https://arxiv.org/abs/2412.07437) and [Hayat & Magnier (2025)](https://arxiv.org/abs/2506.02703) documented pre-split SMOTE leakage on the ULB benchmark, and [Demircioğlu (2024)](https://www.nature.com/articles/s41598-024-62585-z) showed high positive bias from oversampling before cross-validation in radiomics. Similarly, ERP-RiskBench ([Mishra, 2026](https://arxiv.org/abs/2603.06671)) reports that applying SMOTE before the split inflates AUPRC by more than `0.15` on the same credit-card dataset without specifying the evaluation setup (a plausible reading is that evaluating on a SMOTE-mixed test set like `Setup A` mixes test-set composition with leakage, whereas LeakageLab's row-identical `A′` design separates the two). LeakageLab extends these findings with **row-identical test sets, matched synthetic training counts, no-SMOTE and scaler-only controls, `5×2` disjoint k-fold evaluation, and OOF financial cost sensitivity**.

- **Pre-release PCA leakage:** Features `V1–V28` were PCA-transformed on the full ULB dataset before public release.
- **Short time horizon & small positive counts:** `48` hours (`172,792` seconds), `95` test frauds per k-fold (`B`/`B0`/`A′`), and `74` test frauds in the single `C`/`C0` window.
- **Duplicate removal:** `1,081` exact duplicate rows were dropped before splitting (`284,807 → 283,726`).

---

## Reproduce & Project Structure

```bash
pip install -r requirements.txt        # pinned runtime dependencies
pip install -r requirements-dev.txt    # optional: pytest, nbconvert
# Place creditcard.csv (mlg-ulb/creditcardfraud) in data/

# Full reproduction of all tables, figures, and LightGBM OOF cost sensitivity:
python run_audit.py --n-bootstrap 1000 --seeds 42,0,1,7,13,17,99,100,123,999 --n-jobs 2 --cost-models lightgbm

# Optional: rerun LightGBM only and merge into existing outputs/
# (uses the same seeds, n_bootstrap=1000, and alert_rate=0.005 as the main audit;
#  if running `run_audit.py --models lightgbm` directly, pass a separate `--output-dir`
#  so it does not overwrite the full 3-model tables in outputs/):
python scripts/rerun_lgbm_only.py

make test                              # python -m pytest tests -v
```

```
LeakageLab/
├── .github/workflows/ci.yml
├── leakagelab/
│   ├── __init__.py          # Package root (__version__ = "0.3.0")
│   ├── data.py              # Dedup, k-fold / temporal splits, matched-size A' & A'-Scaler
│   ├── models.py            # LR, RF, LightGBM factory + inner-val tuning
│   ├── metrics.py           # PR-AUC, alert budget, vectorized bootstrap CI, cost analysis
│   ├── experiments.py       # 5x2 k-fold A/A'/A'-Scaler/B0/B, C0/C, OOF cost & sensitivity
│   ├── visualize.py         # Publication figures
│   └── cli.py               # CLI entrypoint & run_metadata.json writer
├── notebooks/
│   └── 01_leakage_audit_walkthrough.ipynb
├── scripts/
│   └── rerun_lgbm_only.py   # LightGBM-only rerun & table merge helper
├── tests/                   # 31 synthetic unit & smoke tests
├── outputs/                 # results_table.md, cost_sensitivity.csv, run_metadata.json, figures/
├── requirements.txt         # Pinned runtime dependencies
├── requirements-dev.txt     # Pinned dev/test dependencies
├── Makefile
└── run_audit.py
```

## License

MIT — see [LICENSE](LICENSE).
