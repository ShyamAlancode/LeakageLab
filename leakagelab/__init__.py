"""LeakageLab: A Credit-Card Fraud Evaluation Audit."""

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

from .auditor import AuditReport, audit

__version__ = "0.5.3"
__all__ = ["AuditReport", "audit", "__version__"]

