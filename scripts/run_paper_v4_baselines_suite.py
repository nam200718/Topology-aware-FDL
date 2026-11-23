#!/usr/bin/env python3
"""No-Defense Reviewer-Baselines FedHEP v4 Suite Launcher (Colab A100 / multi-GPU / local).

Thin wrapper around `scripts/run_parallel_suite.py` selecting `FEDHEP_SUITE=paper_v4_baselines`,
routing outputs to `outputs/paper_v4_baselines_suite`, and defaulting to `--tracks 1,3,4,5`
(Track 2 Byzantine defense excluded while under redevelopment).

Examples:
    python scripts/run_paper_v4_baselines_suite.py --tracks 1 --datasets cifar100 --seeds 42 --gpus 1 --workers-per-gpu 4
    python scripts/run_paper_v4_baselines_suite.py --tracks 1,3,4,5 --seeds 42,123,7 --gpus 1 --workers-per-gpu 4
    python scripts/run_paper_v4_baselines_suite.py --fast-smoke --tracks 1,3,4,5 --datasets cifar100 --seeds 42 --fresh
"""
import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_out_root = os.environ.get("FEDHEP_OUT_ROOT") or os.path.join(_root, "outputs", "paper_v4_baselines_suite")
os.environ.setdefault("FEDHEP_SUITE", "paper_v4_baselines")
os.environ.setdefault("FEDHEP_OUT_ROOT", _out_root)
os.environ.setdefault("FEDHEP_RUN_DIR", os.path.join(_out_root, "run"))
if _root not in sys.path:
    sys.path.insert(0, _root)

argv = []
has_tiers = False
it = iter(sys.argv[1:])
for a in it:
    if a in ("--tracks", "--phases", "--tiers"):
        has_tiers = True
        argv += ["--tiers", next(it)]
    elif a == "--datasets":
        os.environ["FEDHEP_PAPER_DATASETS"] = next(it)
    else:
        argv.append(a)
if not has_tiers and "--status" not in argv:
    argv += ["--tiers", "1,3,4,5"]
sys.argv = [sys.argv[0]] + argv

from scripts.run_parallel_suite import main  # noqa: E402

if __name__ == "__main__":
    main()
