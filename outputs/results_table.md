# LeakageLab Audit Results

Version: 0.3.0 | Folds/Seeds: 10 | Bootstrap iters: 1000 | Alert budget: 0.50%

| Setup                                         | Model               |   Seeds |   Positives | Accuracy      | ROC-AUC         | PR-AUC          | PR-AUC 95%CI   | Recall@Budget   | Recall 95%CI   | Prec@Budget   | Cap    |
|-----------------------------------------------|---------------------|---------|-------------|---------------|-----------------|-----------------|----------------|-----------------|----------------|---------------|--------|
| Baseline: Flag Nothing (all genuine)          | —                   |       1 |          95 | 99.83%        | 0.5000          | 0.0017          | —              | 0.0%            | —              | 0.0%          | 100.0% |
| A: Leakage Trap (SMOTE Before Split)          | logistic_regression |      10 |      56,651 | 94.47 ± 0.05% | 0.9885 ± 0.0002 | 0.9901 ± 0.0001 | [0.990, 0.990] | 1.0 ± 0.0%      | n/a (capped)   | 100.0 ± 0.1%  | 1.0%   |
| A: Leakage Trap (SMOTE Before Split)          | random_forest       |      10 |      56,651 | 98.86 ± 0.06% | 0.9993 ± 0.0001 | 0.9993 ± 0.0001 | [0.999, 0.999] | 1.0 ± 0.0%      | n/a (capped)   | 100.0 ± 0.0%  | 1.0%   |
| A: Leakage Trap (SMOTE Before Split)          | lightgbm            |      10 |      56,651 | 99.79 ± 0.01% | 0.9999 ± 0.0000 | 0.9999 ± 0.0000 | [1.000, 1.000] | 1.0 ± 0.0%      | n/a (capped)   | 100.0 ± 0.0%  | 1.0%   |
| A': Leakage Trap (Matched-Size Row-Identical) | logistic_regression |      10 |          95 | 97.45 ± 0.05% | 0.9861 ± 0.0052 | 0.7228 ± 0.0245 | [0.622, 0.821] | 85.2 ± 3.0%     | [0.779, 0.919] | 28.5 ± 1.0%   | 100.0% |
| A': Leakage Trap (Matched-Size Row-Identical) | random_forest       |      10 |          95 | 99.80 ± 0.02% | 0.9997 ± 0.0003 | 0.9282 ± 0.0332 | [0.876, 0.972] | 99.1 ± 0.9%     | [0.972, 1.000] | 33.1 ± 0.2%   | 100.0% |
| A': Leakage Trap (Matched-Size Row-Identical) | lightgbm            |      10 |          95 | 99.67 ± 0.02% | 0.9999 ± 0.0000 | 0.9278 ± 0.0147 | [0.883, 0.964] | 99.9 ± 0.3%     | [0.996, 1.000] | 33.4 ± 0.2%   | 100.0% |
| A'-Scaler: Scaler-Only Leak (Row-Identical)   | logistic_regression |      10 |          95 | 97.43 ± 0.09% | 0.9771 ± 0.0063 | 0.7178 ± 0.0220 | [0.616, 0.816] | 84.7 ± 2.7%     | [0.772, 0.916] | 28.3 ± 0.8%   | 100.0% |
| A'-Scaler: Scaler-Only Leak (Row-Identical)   | random_forest       |      10 |          95 | 99.79 ± 0.04% | 0.9808 ± 0.0060 | 0.7943 ± 0.0273 | [0.711, 0.872] | 85.5 ± 2.0%     | [0.782, 0.922] | 28.6 ± 0.6%   | 100.0% |
| A'-Scaler: Scaler-Only Leak (Row-Identical)   | lightgbm            |      10 |          95 | 99.71 ± 0.02% | 0.9761 ± 0.0070 | 0.8332 ± 0.0255 | [0.758, 0.901] | 87.4 ± 2.2%     | [0.805, 0.937] | 29.2 ± 0.7%   | 100.0% |
| B0: Honest Split-First (No SMOTE)             | logistic_regression |      10 |          95 | 99.92 ± 0.01% | 0.9752 ± 0.0095 | 0.7427 ± 0.0230 | [0.649, 0.829] | 85.4 ± 2.9%     | [0.781, 0.921] | 28.6 ± 0.9%   | 100.0% |
| B0: Honest Split-First (No SMOTE)             | random_forest       |      10 |          95 | 99.95 ± 0.00% | 0.9742 ± 0.0061 | 0.8311 ± 0.0270 | [0.756, 0.900] | 84.8 ± 2.8%     | [0.773, 0.917] | 28.3 ± 0.9%   | 100.0% |
| B0: Honest Split-First (No SMOTE)             | lightgbm            |      10 |          95 | 99.96 ± 0.01% | 0.9809 ± 0.0063 | 0.8479 ± 0.0205 | [0.774, 0.914] | 87.5 ± 1.9%     | [0.806, 0.939] | 29.3 ± 0.5%   | 100.0% |
| B: Honest Split-First (SMOTE in Train Only)   | logistic_regression |      10 |          95 | 97.43 ± 0.09% | 0.9770 ± 0.0063 | 0.7179 ± 0.0220 | [0.616, 0.816] | 84.8 ± 2.6%     | [0.773, 0.916] | 28.3 ± 0.8%   | 100.0% |
| B: Honest Split-First (SMOTE in Train Only)   | random_forest       |      10 |          95 | 99.78 ± 0.04% | 0.9813 ± 0.0055 | 0.7938 ± 0.0280 | [0.711, 0.873] | 85.8 ± 1.7%     | [0.786, 0.924] | 28.7 ± 0.5%   | 100.0% |
| B: Honest Split-First (SMOTE in Train Only)   | lightgbm            |      10 |          95 | 99.70 ± 0.03% | 0.9760 ± 0.0068 | 0.8336 ± 0.0237 | [0.758, 0.901] | 87.3 ± 2.2%     | [0.804, 0.937] | 29.2 ± 0.6%   | 100.0% |
| C0: Time-Ordered Split (No SMOTE)             | logistic_regression |      10 |          74 | 99.93 ± 0.00% | 0.9787 ± 0.0000 | 0.7403 ± 0.0000 | [0.640, 0.833] | 83.8 ± 0.0%     | [0.751, 0.918] | 21.9 ± 0.0%   | 100.0% |
| C0: Time-Ordered Split (No SMOTE)             | random_forest       |      10 |          74 | 99.96 ± 0.00% | 0.9839 ± 0.0028 | 0.7851 ± 0.0066 | [0.693, 0.870] | 81.2 ± 2.1%     | [0.721, 0.897] | 21.2 ± 0.5%   | 100.0% |
| C0: Time-Ordered Split (No SMOTE)             | lightgbm            |      10 |          74 | 99.95 ± 0.00% | 0.9841 ± 0.0000 | 0.7830 ± 0.0000 | [0.684, 0.875] | 82.4 ± 0.0%     | [0.734, 0.907] | 21.6 ± 0.0%   | 100.0% |
| C: Time-Ordered Split (SMOTE in Train)        | logistic_regression |      10 |          74 | 97.34 ± 0.02% | 0.9854 ± 0.0001 | 0.7692 ± 0.0006 | [0.664, 0.863] | 83.8 ± 0.0%     | [0.757, 0.920] | 21.9 ± 0.0%   | 100.0% |
| C: Time-Ordered Split (SMOTE in Train)        | random_forest       |      10 |          74 | 99.88 ± 0.01% | 0.9852 ± 0.0027 | 0.8082 ± 0.0062 | [0.721, 0.888] | 84.9 ± 1.2%     | [0.762, 0.925] | 22.2 ± 0.3%   | 100.0% |
| C: Time-Ordered Split (SMOTE in Train)        | lightgbm            |      10 |          74 | 99.25 ± 0.02% | 0.9792 ± 0.0017 | 0.7703 ± 0.0047 | [0.677, 0.859] | 79.6 ± 0.4%     | [0.703, 0.884] | 20.8 ± 0.1%   | 100.0% |

> **Positives & Prec@Budget ceiling**: with `283` alerts (0.50% budget on ~`56,745` test rows), `Prec@Budget` is bounded by `positives / 283` (`33.6%` for B/B0/A' with `95` frauds vs `26.1%` for C/C0 with `74` frauds). Use `Recall@Budget` to compare B vs C.

> **Cap**: maximum achievable recall given the budget (alerts / test frauds). In Setup A (~50% fraud test set), flagging 0.50% of rows caps Recall@Budget at ~1.0%, so its Recall CI is `n/a (capped)`.

> **± values** are the std of point estimates across folds/seeds (A'/A'-Scaler/B0/B use disjoint RepeatedStratifiedKFold splits; C/C0 use one fixed chronological test split). **95% CIs** are test-set bootstrap intervals averaged across all folds/seeds.
