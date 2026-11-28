# LeakageLab Audit Results

Seeds: [42, 0, 1, 7, 13, 17, 99, 100, 123, 999] | Bootstrap iters: 200 | Alert budget: 0.50%

| Setup                                       | Model               |   Seeds |   Positives | Accuracy      | ROC-AUC         | PR-AUC          | PR-AUC 95%CI   | Recall@Budget   | Recall 95%CI   | Prec@Budget   | Cap    |
|---------------------------------------------|---------------------|---------|-------------|---------------|-----------------|-----------------|----------------|-----------------|----------------|---------------|--------|
| Baseline: Flag Nothing (all genuine)        | —                   |       1 |          95 | 99.83%        | 0.5000          | 0.0017          | —              | 0.0%            | —              | 0.0%          | 100.0% |
| A: Leakage Trap (SMOTE Before Split)        | logistic_regression |      10 |      56,651 | 94.45 ± 0.08% | 0.9885 ± 0.0002 | 0.9901 ± 0.0002 | [0.990, 0.991] | 1.0 ± 0.0%      | [0.010, 0.010] | 100.0 ± 0.1%  | 1.0%   |
| A: Leakage Trap (SMOTE Before Split)        | random_forest       |      10 |      56,651 | 98.91 ± 0.09% | 0.9993 ± 0.0001 | 0.9993 ± 0.0001 | [0.999, 0.999] | 1.0 ± 0.0%      | [0.010, 0.010] | 100.0 ± 0.0%  | 1.0%   |
| A: Leakage Trap (SMOTE Before Split)        | lightgbm            |      10 |      56,651 | 98.92 ± 0.05% | 0.9995 ± 0.0000 | 0.9994 ± 0.0001 | [0.999, 0.999] | 1.0 ± 0.0%      | [0.010, 0.010] | 100.0 ± 0.1%  | 1.0%   |
| A': Leakage Trap (Original Test Rows Only)  | logistic_regression |      10 |          98 | 97.45 ± 0.08% | 0.9863 ± 0.0053 | 0.7441 ± 0.0574 | [0.585, 0.811] | 85.4 ± 3.3%     | [0.775, 0.914] | 29.4 ± 2.9%   | 100.0% |
| A': Leakage Trap (Original Test Rows Only)  | random_forest       |      10 |          98 | 99.80 ± 0.02% | 0.9995 ± 0.0004 | 0.9464 ± 0.0216 | [0.916, 0.980] | 99.3 ± 0.5%     | [0.960, 1.000] | 34.2 ± 3.5%   | 100.0% |
| A': Leakage Trap (Original Test Rows Only)  | lightgbm            |      10 |          98 | 99.25 ± 0.05% | 0.9996 ± 0.0001 | 0.8807 ± 0.0443 | [0.844, 0.939] | 96.2 ± 1.3%     | [0.919, 1.000] | 33.1 ± 3.1%   | 100.0% |
| B: Honest Split-First (SMOTE in Train Only) | logistic_regression |      10 |          95 | 97.46 ± 0.15% | 0.9743 ± 0.0116 | 0.7139 ± 0.0636 | [0.580, 0.772] | 83.8 ± 3.3%     | [0.735, 0.888] | 28.1 ± 1.1%   | 100.0% |
| B: Honest Split-First (SMOTE in Train Only) | random_forest       |      10 |          95 | 99.80 ± 0.05% | 0.9785 ± 0.0061 | 0.7918 ± 0.0439 | [0.714, 0.862] | 84.7 ± 3.3%     | [0.755, 0.909] | 28.4 ± 1.1%   | 100.0% |
| B: Honest Split-First (SMOTE in Train Only) | lightgbm            |      10 |          95 | 99.26 ± 0.12% | 0.9719 ± 0.0077 | 0.7739 ± 0.0578 | [0.707, 0.854] | 84.4 ± 3.7%     | [0.728, 0.882] | 28.3 ± 1.2%   | 100.0% |
| C: Time-Ordered Split (Out-of-Time Test)    | logistic_regression |      10 |          74 | 97.34 ± 0.03% | 0.9854 ± 0.0001 | 0.7692 ± 0.0003 | [0.652, 0.856] | 84.1 ± 0.6%     | [0.765, 0.917] | 22.0 ± 0.1%   | 100.0% |
| C: Time-Ordered Split (Out-of-Time Test)    | random_forest       |      10 |          74 | 99.87 ± 0.01% | 0.9850 ± 0.0021 | 0.8108 ± 0.0045 | [0.719, 0.882] | 85.5 ± 1.3%     | [0.762, 0.924] | 22.4 ± 0.3%   | 100.0% |
| C: Time-Ordered Split (Out-of-Time Test)    | lightgbm            |      10 |          74 | 99.27 ± 0.03% | 0.9804 ± 0.0013 | 0.7683 ± 0.0037 | [0.655, 0.834] | 79.6 ± 0.8%     | [0.705, 0.892] | 20.8 ± 0.2%   | 100.0% |

> **Positives & Prec@Budget ceiling**: with 283 alerts (0.50% budget), Prec@Budget is bounded by `positives / 283` (33.6% for B vs 26.1% for C). Use `Recall@Budget` to compare B vs C.

> **Cap**: maximum achievable recall given the budget (alerts / test frauds). In Setup A (~50% fraud test set), flagging 0.50% of rows caps Recall@Budget at ~1.0%.

> **± values** are the std of point estimates across seeds (training/split noise; note C has a fixed test split while B varies test splits too). **95% CIs** are test-set bootstrap intervals from the first seed (42) only.
