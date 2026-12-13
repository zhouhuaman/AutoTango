"""Module Execution Entrypoint: `python3 -m autotango <subcommand>`."""
from __future__ import annotations

import sys

from autotango.cli import main

if __name__ == "__main__":
    sys.exit(main())
