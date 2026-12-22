# Changelog

All notable changes to LeakageLab are documented in this file.

## [Unreleased]

## [0.5.3] - 2026-12-22

### Added
- Support for mixed-type `ColumnTransformer` DataFrames and string target labels in `leakagelab.audit()`.
- Weighted two-rater labelling scorer (`scripts/prevalence_labelling.py`) and Dataset × Model inflation matrix (`scripts/run_dataset_model_matrix.py`).

### Fixed
- Absolute `raw.githubusercontent.com` image URLs in `README.md` so figures render on PyPI.
- `fresh-install` CI job copies `scripts/` alongside `tests/` and guards `scripts.prevalence_labelling` import.

## [0.5.2] - 2026-12-21

### Changed
- Clarified RF (`about +12 to +13 pts`, `~0.5–1 pt` row-order variance) and LightGBM (`roughly +10 to +13 pts`, up to `~3 pts` variance) notes in `README.md` following ULB row-order verification.
- Restored key "why" comments in `leakagelab/auditor.py` (Nadeau–Bengio ratio, sklearn positive-label convention, fold-loop markers, row-origin fallback).

## [0.5.1] - 2026-12-20

### Fixed
- `leakagelab.audit()`: Fixed `match_train_size` for flipped minority labels (`0`) and non-`'auto'` sampling strategies via `imblearn.utils.check_sampling_strategy`, used exact test/train ratio for Nadeau–Bengio SE, raised on `groups=` with integer `cv` and missing test-fold classes, and supported `"passthrough"`/`None` steps and sparse transformers.
- `leakagelab.cli` & `experiments.py`: Ensured off-grid `--cost-per-alert` values (e.g., `20`) are included in OOF cost scenarios, added a data fingerprint to `--resume` cache keys, exited `2` on invalid CLI inputs with stderr warnings for dropped non-numeric columns, and warned when `len(seeds) > 10`.
- `leakagelab.metrics`: Used stable `argsort` in `calculate_metrics` to match `bootstrap_fast`, and validated `0 < alert_rate <= 1`.
- Packaging & CI: Bumped `setuptools>=77.0` in `pyproject.toml`, added Python `3.10–3.13` matrix + fresh-install smoke test in `ci.yml`, and added test/tag/`twine check` gates in `publish.yml`.

## [0.5.0] - 2026-12-18

### Added
- Support for undersamplers and hybrid samplers (e.g., `RandomUnderSampler`, `SMOTEENN`) in `leakagelab.audit()`, excluding original test rows from resampled training sets.
- Multi-class classification support (`pr_auc` macro average and `roc_auc` OvR macro) in `leakagelab.audit()`.
- `leakagelab audit <csv_path> --target <col>` CLI subcommand for zero-code CSV leakage audits.
- Updated GitHub Actions (`actions/checkout@v5`, `actions/setup-python@v6`) and PyPI `[project.urls]` metadata in `pyproject.toml`.

## [0.4.0] - 2026-12-18

### Added
- Pipeline-agnostic `leakagelab.audit(pipeline, X, y)` API with Nadeau–Bengio 95% CIs, duplicate-row detection, custom CV splitter + `groups` support, and `AuditReport`.
- Cross-dataset leakage taxonomy script (`scripts/run_leakage_taxonomy.py` -> `outputs/leakage_taxonomy.csv`).
- Public tutorial recipes audit (`scripts/audit_public_recipes.py` -> `outputs/public_recipes_audit.csv`).
- `CITATION.cff`, `ruff` linting in CI, and expanded CLI/visualization unit tests (41 tests).

### Fixed
- Eliminated `pytest` warnings (`LOKY_MAX_CPU_COUNT` at package import, feature-name alignment in scaler tests, empty-legend guard in `plot_precision_recall_comparison`, single-seed `std` guard in CLI).
- Pinned `ruff` lint selection in `pyproject.toml` for consistent CI runs.

## [0.3.0] - 2026-11-30

### Added
- Full `5×2` `RepeatedStratifiedKFold` ULB Credit Card Fraud audit (`Setup A`, `A'`, `A'-Scaler`, `B0`, `B`, `C0`, `C`) with matched-size row-identical `A'` and 1,000-iter vectorized bootstrap CIs (`bootstrap_fast`).
- 5-fold OOF financial cost sensitivity analysis (`$5`, `$15`, `$50` FP-only and `$15` all-alerts) and paired Nadeau–Bengio reporting (`outputs/paired_summary.csv`).
