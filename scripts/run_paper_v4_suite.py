#!/usr/bin/env python3
"""Paper-Matched FedHEP v4 Experiment Suite Launcher (Colab A100 / multi-GPU / local).

Thin wrapper around `scripts/run_parallel_suite.py` that selects `FEDHEP_SUITE=paper_v4`,
routes outputs to `outputs/paper_v4_suite`, and maps `--tracks` / `--datasets` /
`--include-v2` cleanly onto the orchestrator.

Examples:
    python scripts/run_paper_v4_suite.py --tracks 1,2,3,4,5 --seeds 42,123,7 --gpus 1 --workers-per-gpu 4
    python scripts/run_paper_v4_suite.py --fast-smoke --tracks 1,2,3,4,5 --seeds 42 --workers-per-gpu 2 --fresh
    python scripts/run_paper_v4_suite.py --status
"""
import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_out_root = os.environ.get("FEDHEP_OUT_ROOT") or os.path.join(_root, "outputs", "paper_v4_suite")
os.environ.setdefault("FEDHEP_SUITE", "paper_v4")
os.environ.setdefault("FEDHEP_OUT_ROOT", _out_root)
os.environ.setdefault("FEDHEP_RUN_DIR", os.path.join(_out_root, "run"))
if _root not in sys.path:
    sys.path.insert(0, _root)

argv = []
it = iter(sys.argv[1:])
for a in it:
    if a in ("--tracks", "--phases"):
        argv += ["--tiers", next(it)]
    elif a == "--datasets":
        os.environ["FEDHEP_PAPER_DATASETS"] = next(it)
    elif a == "--include-v2":
        os.environ["FEDHEP_INCLUDE_V2"] = "1"
    else:
        argv.append(a)
sys.argv = [sys.argv[0]] + argv

from scripts.run_parallel_suite import main  # noqa: E402

if __name__ == "__main__":
    main()
