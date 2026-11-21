"""Task catalog for the ResNet-9-only suite (phases 0..3), consumed by run_parallel_suite.py
when FEDHEP_SUITE=resnet9 (set by scripts/run_resnet9_suite.py).

Phase ids (passed through the orchestrator's `--tiers` flag):
  0  LR / hyper-parameter screen (seed 0, one regime, short)  -> chooses nothing automatically;
                                                                 results are reported, defaults are pre-registered
  1  Main benchmark: baselines + controls + FedHEP v2/v3, 15 clients, 3 skews x seeds
  2  v3 leave-one-out ablation, 15 clients, moderate + severe x seeds
  3  Scale: 50 clients, C_p = 0.2, 2 skews x seeds, + efficiency profile

Design choice: one task = (phase, regime, seed) with ALL its methods inside, checkpointed per
method by the harness. On a single Colab GPU this keeps process start-up/data-loading amortized and
makes every task resumable at method granularity.
"""
from typing import Any, Dict, List

MAIN_METHODS = ["FedAvg", "FedRep", "Ditto", "FedRep+cached", "FedHEP v2", "FedHEP v3", "FedHEP v4"]
ABLATION_METHODS = ["FedHEP v4", "v4 (BMA unif)", "v4 (Prob-BMA)", "v4 (+gamma=0.5)", "v4 (-hungarian)", "v4 (-loo_gate)", "v3 efficiency-only"]
SCALE_METHODS = ["FedAvg", "FedRep", "Ditto", "FedHEP v2", "FedHEP v3", "v3 efficiency-only", "FedHEP v4"]

REGIME_ALPHA = {"moderate": "0.5", "severe": "0.1", "extreme": "0.05"}


def build_catalog(data_dir: str, seeds: List[int], phases: List[int], fast: bool) -> List[Dict[str, Any]]:
    R = (lambda full, smoke: smoke if fast else full)
    common = dict(data_dir=data_dir, dataset="cifar100")
    tasks: List[Dict[str, Any]] = []

    if 0 in phases:
        # Hyper-parameter screen for shared cached head options (kept for backward-compat)
        grid = [(2, 0.0), (2, 1.0), (4, 0.0), (4, 1.0)]
        for (eh, tau) in grid:
            tasks.append({
                "task_id": f"p0_screen_eh{eh}_tau{tau}_severe_s0",
                "tier": 0, "kind": "resnet9_job",
                "description": f"Screen extra_head={eh} la_tau={tau} (severe, seed 0)",
                "params": dict(common, seed=0, alpha="0.1", clients=15, clients_per_round=15,
                               rounds=R(30, 2), train_subset=R(20000, 900), test_subset=R(3000, 600),
                               methods=[f"screen:{eh}:{tau}:FedHEP", f"screen:{eh}:{tau}:FedRep"],
                               tag=f"screen_eh{eh}_tau{tau}"),
            })

    if 1 in phases:
        for s in seeds:
            for reg, alpha in REGIME_ALPHA.items():
                tasks.append({
                    "task_id": f"p1_main_{reg}_s{s}", "tier": 1, "kind": "resnet9_job",
                    "description": f"Main benchmark 15 clients ({reg}, seed {s})",
                    "params": dict(common, seed=s, alpha=alpha, clients=15, clients_per_round=15,
                                   rounds=R(50, 2), train_subset=R(20000, 900), test_subset=R(3000, 600),
                                   methods=MAIN_METHODS, tag=f"main_{reg}_s{s}"),
                })

    if 2 in phases:
        for s in seeds:
            for reg in ("moderate", "severe", "extreme"):
                tasks.append({
                    "task_id": f"p2_ablation_{reg}_s{s}", "tier": 2, "kind": "resnet9_job",
                    "description": f"v4 ablation ({reg}, seed {s})",
                    "params": dict(common, seed=s, alpha=REGIME_ALPHA[reg], clients=15, clients_per_round=15,
                                   rounds=R(50, 2), train_subset=R(20000, 900), test_subset=R(3000, 600),
                                   methods=ABLATION_METHODS, tag=f"ablation_{reg}_s{s}"),
                })

    if 3 in phases:
        for s in seeds:
            for reg in ("moderate", "severe"):
                tasks.append({
                    "task_id": f"p3_scale50_{reg}_s{s}", "tier": 3, "kind": "resnet9_job",
                    "description": f"50 clients, C_p=0.2 ({reg}, seed {s})",
                    "params": dict(common, seed=s, alpha=REGIME_ALPHA[reg], clients=50, clients_per_round=10,
                                   rounds=R(40, 2), train_subset=R(15000, 1500), test_subset=R(3000, 600),
                                   methods=SCALE_METHODS, tag=f"scale50_{reg}_s{s}"),
                })
        tasks.append({
            "task_id": "p3_efficiency_profile", "tier": 3, "kind": "resnet9_efficiency",
            "description": "Analytic FLOPs/bytes/state + measured wall-clock (ResNet-9)",
            "params": {},
        })
    return tasks
