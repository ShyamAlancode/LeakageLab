"""LeakageLab: A Credit-Card Fraud Evaluation Audit."""

# Ensure lightgbm C DLL initializes before sklearn OpenMP runtime on Windows
import lightgbm  # noqa: F401

from .auditor import AuditReport, audit

__version__ = "0.4.0"
__all__ = ["AuditReport", "audit", "__version__"]

