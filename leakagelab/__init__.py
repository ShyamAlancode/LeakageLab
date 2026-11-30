"""LeakageLab: A Credit-Card Fraud Evaluation Audit."""

# Ensure lightgbm C DLL initializes before sklearn OpenMP runtime on Windows
import lightgbm  # noqa: F401

__version__ = "0.3.0"

