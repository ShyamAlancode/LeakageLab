"""Root entry point for executing the LeakageLab audit."""

import lightgbm  # noqa: F401
from leakagelab.cli import main

if __name__ == "__main__":
    main()

