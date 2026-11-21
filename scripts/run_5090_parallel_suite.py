#!/usr/bin/env python3
"""Backward-compatible wrapper forwarding to scripts/run_parallel_suite.py."""
import os
import sys

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from scripts.run_parallel_suite import *  # noqa: F401,F403,E402
from scripts.run_parallel_suite import main  # noqa: E402

if __name__ == "__main__":
    main()
