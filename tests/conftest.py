"""Pytest session setup: ensure leakagelab (lightgbm) initializes before sklearn on Windows."""

import leakagelab  # noqa: F401
