# LeakageLab Audit Results

Seeds: [42, 0, 1, 7, 13, 17, 99, 100, 123, 999] | Bootstrap iters: 200 | Alert budget: 0.50%

| Setup                                       | Model               |   Seeds |   Positives | Accuracy      | ROC-AUC         | PR-AUC          | PR-AUC 95%CI   | Recall@Budget   | Recall 95%CI   | Prec@Budget   | Cap    |
|---------------------------------------------|---------------------|---------|-------------|---------------|-----------------|-----------------|----------------|-----------------|----------------|---------------|--------|
| Baseline: Flag Nothing (all genuine)        | —                   |       1 |          95 | 99.83%        | 0.5000          | 0.0017          | —              | 0.0%            | —              | 0.0%          | 100.0% |
| A: Leakage Trap (SMOTE Before Split)        | logistic_regression |      10 |      56,651 | 94.45 ± 0.08% | 0.9885 ± 0.0002 | 0.9901 ± 0.0002 | [0.990, 0.990] | 1.0 ± 0.0%      | n/a (capped)   | 100.0 ± 0.1%  | 1.0%   |
| A: Leakage Trap (SMOTE Before Split)        | random_forest       |      10 |      56,651 | 98.91 ± 0.09% | 0.9993 ± 0.0001 | 0.9993 ± 0.0001 | [0.999, 0.999] | 1.0 ± 0.0%      | n/a (capped)   | 100.0 ± 0.0%  | 1.0%   |
| A: Leakage Trap (SMOTE Before Split)        | lightgbm            |      10 |      56,651 | 98.92 ± 0.06% | 0.9994 ± 0.0000 | 0.9994 ± 0.0001 | [0.999, 0.999] | 1.0 ± 0.0%      | n/a (capped)   | 100.0 ± 0.0%  | 1.0%   |
| A': Leakage Trap (Row-Identical Test)       | logistic_regression |      10 |          95 | 96.79 ± 0.08% | 0.9857 ± 0.0058 | 0.7273 ± 0.0609 | [0.635, 0.815] | 83.7 ± 3.6%     | [0.764, 0.904] | 28.1 ± 1.2%   | 100.0% |
| A': Leakage Trap (Row-Identical Test)       | random_forest       |      10 |          95 | 99.71 ± 0.03% | 0.9997 ± 0.0003 | 0.9340 ± 0.0244 | [0.889, 0.968] | 99.1 ± 0.9%     | [0.972, 1.000] | 33.3 ± 0.3%   | 100.0% |
| A': Leakage Trap (Row-Identical Test)       | lightgbm            |      10 |          95 | 99.08 ± 0.06% | 0.9995 ± 0.0002 | 0.8698 ± 0.0394 | [0.808, 0.926] | 95.8 ± 1.6%     | [0.918, 0.992] | 32.2 ± 0.6%   | 100.0% |
| B0: Honest Split-First (No SMOTE)           | logistic_regression |      10 |          95 | 99.92 ± 0.01% | 0.9746 ± 0.0095 | 0.7394 ± 0.0469 | [0.646, 0.822] | 84.3 ± 2.9%     | [0.767, 0.910] | 28.3 ± 1.0%   | 100.0% |
| B0: Honest Split-First (No SMOTE)           | random_forest       |      10 |          95 | 99.95 ± 0.01% | 0.9728 ± 0.0087 | 0.8139 ± 0.0386 | [0.738, 0.882] | 83.7 ± 2.8%     | [0.761, 0.901] | 28.1 ± 0.9%   | 100.0% |
| B0: Honest Split-First (No SMOTE)           | lightgbm            |      10 |          95 | 99.85 ± 0.04% | 0.8869 ± 0.0461 | 0.5957 ± 0.0940 | [0.497, 0.693] | 74.5 ± 4.0%     | [0.660, 0.829] | 25.0 ± 1.4%   | 100.0% |
| B: Honest Split-First (SMOTE in Train Only) | logistic_regression |      10 |          95 | 97.46 ± 0.15% | 0.9743 ± 0.0116 | 0.7139 ± 0.0636 | [0.619, 0.806] | 83.8 ± 3.3%     | [0.764, 0.905] | 28.1 ± 1.1%   | 100.0% |
| B: Honest Split-First (SMOTE in Train Only) | random_forest       |      10 |          95 | 99.80 ± 0.05% | 0.9785 ± 0.0061 | 0.7918 ± 0.0439 | [0.712, 0.867] | 84.7 ± 3.3%     | [0.777, 0.913] | 28.4 ± 1.1%   | 100.0% |
| B: Honest Split-First (SMOTE in Train Only) | lightgbm            |      10 |          95 | 99.26 ± 0.12% | 0.9723 ± 0.0079 | 0.7775 ± 0.0622 | [0.697, 0.855] | 84.9 ± 3.2%     | [0.780, 0.917] | 28.5 ± 1.1%   | 100.0% |
| C0: Time-Ordered Split (No SMOTE)           | logistic_regression |      10 |          74 | 99.93 ± 0.00% | 0.9787 ± 0.0000 | 0.7403 ± 0.0000 | [0.642, 0.830] | 83.8 ± 0.0%     | [0.752, 0.915] | 21.9 ± 0.0%   | 100.0% |
| C0: Time-Ordered Split (No SMOTE)           | random_forest       |      10 |          74 | 99.96 ± 0.00% | 0.9839 ± 0.0028 | 0.7851 ± 0.0066 | [0.698, 0.870] | 81.2 ± 2.1%     | [0.726, 0.898] | 21.2 ± 0.5%   | 100.0% |
| C0: Time-Ordered Split (No SMOTE)           | lightgbm            |      10 |          74 | 99.92 ± 0.00% | 0.9271 ± 0.0000 | 0.6560 ± 0.0000 | [0.552, 0.758] | 77.0 ± 0.0%     | [0.683, 0.863] | 20.1 ± 0.0%   | 100.0% |
| C: Time-Ordered Split (SMOTE in Train)      | logistic_regression |      10 |          74 | 97.34 ± 0.03% | 0.9854 ± 0.0001 | 0.7692 ± 0.0003 | [0.665, 0.862] | 84.1 ± 0.6%     | [0.762, 0.918] | 22.0 ± 0.1%   | 100.0% |
| C: Time-Ordered Split (SMOTE in Train)      | random_forest       |      10 |          74 | 99.87 ± 0.01% | 0.9850 ± 0.0021 | 0.8108 ± 0.0045 | [0.724, 0.888] | 85.5 ± 1.3%     | [0.771, 0.930] | 22.4 ± 0.3%   | 100.0% |
| C: Time-Ordered Split (SMOTE in Train)      | lightgbm            |      10 |          74 | 99.25 ± 0.02% | 0.9794 ± 0.0014 | 0.7698 ± 0.0028 | [0.677, 0.857] | 79.3 ± 0.7%     | [0.697, 0.877] | 20.7 ± 0.2%   | 100.0% |

> **Positives & Prec@Budget ceiling**: with 283 alerts (0.50% budget), Prec@Budget is bounded by `positives / 283` (33.6% for B/B0/A' vs 26.1% for C/C0). Use `Recall@Budget` to compare B vs C.

> **Cap**: maximum achievable recall given the budget (alerts / test frauds). In Setup A (~50% fraud test set), flagging 0.50% of rows caps Recall@Budget at ~1.0%, so its Recall CI is `n/a (capped)`.

> **± values** are the std of point estimates across seeds (note C/C0 use a fixed test split while B/B0/A' vary test splits too). **95% CIs** are test-set bootstrap intervals averaged across all seeds.
