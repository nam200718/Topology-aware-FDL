#!/usr/bin/env python3
"""ResNet-9-only suite launcher (Colab / Kaggle / local).

Thin wrapper around the fault-tolerant orchestrator (heartbeat watchdog, resume, wall-clock limit)
that swaps in the ResNet-9 task catalog and a separate run directory.

    python scripts/run_resnet9_suite.py --phases 1,2 --seeds 42,123,7 --max-wall-hours 10
    python scripts/run_resnet9_suite.py --fast-smoke --phases 1,2,3     # end-to-end smoke test
    python scripts/run_resnet9_suite.py --status
"""
import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_out_root = os.environ.get("FEDHEP_OUT_ROOT") or os.path.join(_root, "outputs", "resnet9_suite")
os.environ.setdefault("FEDHEP_SUITE", "resnet9")
os.environ.setdefault("FEDHEP_OUT_ROOT", _out_root)
os.environ.setdefault("FEDHEP_RUN_DIR", os.path.join(_out_root, "run"))
if _root not in sys.path:
    sys.path.insert(0, _root)

# map the friendlier --phases flag onto the orchestrator's --tiers flag
argv = []
it = iter(sys.argv[1:])
for a in it:
    if a == "--phases":
        argv += ["--tiers", next(it)]
    else:
        argv.append(a)
sys.argv = [sys.argv[0]] + argv

from scripts.run_parallel_suite import main  # noqa: E402

if __name__ == "__main__":
    main()
