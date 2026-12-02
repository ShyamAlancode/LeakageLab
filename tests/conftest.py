"""Pytest session setup: ensure lightgbm initializes before sklearn on Windows."""

import lightgbm  # noqa: F401
import leakagelab  # noqa: F401
