"""Task catalog for the No-Defense Reviewer-Baselines FedHEP v4 Suite (Tracks 1, 3, 4, 5).

Consumed by scripts/run_parallel_suite.py when FEDHEP_SUITE=paper_v4_baselines
(set by scripts/run_paper_v4_baselines_suite.py).

Excludes Track 2 (Byzantine defense is under redevelopment) and evaluates Updated FedHEP
(topo_v4) against the reviewer-recommended baseline framework (FedAvg, FedAvg-FT, FedRS,
FedRep, FedBABU, FedRoD, IFCA, Ditto) under strict fp32, E=3 parity, and Matched Open-Set.

Tracks (passed via --tracks / --tiers):
  1  Personalization & Heterogeneity (Tables 1A FEMNIST & 1B CIFAR-100, 9 methods, N=15, R=25)
  3  50-Client Scalability with Partial Participation (Table 4, CIFAR-100, Cp=0.20, R=40, 7 methods)
  4  Client-Side Compute/Memory Profiling + MobileNetV3-Small Accuracy (Table 5, R=30, 6 methods)
  5  Matched N=15 Ablation & Coalition Valuation (Table 6, CIFAR-100, 5 regimes, 7 configs)
"""
import os
from typing import Any, Dict, List

from src.baselines.experiment_configs import (
    PAPER_V4_BASELINES_METHODS,
    PAPER_V4_BASELINES_MOBILENET_METHODS,
)

ALL_REGIMES = ("iid", "mild", "moderate", "severe", "extreme")
REGIME_ALPHA = {"moderate": "0.5", "severe": "0.1", "extreme": "0.05"}


def _selected_datasets() -> List[str]:
    raw = os.environ.get("FEDHEP_PAPER_DATASETS", "femnist,cifar100")
    ds = [x.strip().lower() for x in raw.split(",") if x.strip()]
    return ds or ["femnist", "cifar100"]


def build_catalog(
    data_dir: str,
    seeds: List[int],
    tracks: List[int],
    fast: bool = False,
) -> List[Dict[str, Any]]:
    R = (lambda full, smoke: smoke if fast else full)
    datasets = _selected_datasets()
    tasks: List[Dict[str, Any]] = []

    if 2 in tracks:
        print(
            "[paper_v4_baselines] Note: Track 2 (Byzantine defense) is excluded "
            "while the defense module is under redevelopment.",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Track 1: Multi-Regime Personalization (Tables 1A & 1B)
    # ------------------------------------------------------------------
    if 1 in tracks:
        t1_regimes = ("iid", "moderate", "extreme") if fast else ALL_REGIMES
        t1_methods = list(PAPER_V4_BASELINES_METHODS)

        if "femnist" in datasets:
            for s in seeds:
                for reg in t1_regimes:
                    tid = f"t1a_femnist_{reg}_s{s}"
                    tasks.append({
                        "task_id": tid,
                        "tier": 1,
                        "kind": "paper_v4_group",
                        "description": f"Track 1A FEMNIST ResNet-9 ({reg}, seed={s})",
                        "params": {
                            "track": 1,
                            "tag": tid,
                            "dataset": "femnist",
                            "model_name": "resnet9",
                            "regime": reg,
                            "seed": s,
                            "num_clients": 15,
                            "local_lr": 0.02,
                            "local_steps": 3,
                            "batch_size": 32,
                            "rounds": R(25, 2),
                            "train_subset": R(15000, 600),
                            "test_subset": R(3000, 300),
                            "data_dir": data_dir,
                            "methods": list(t1_methods),
                        },
                    })

        if "cifar100" in datasets:
            for s in seeds:
                for reg in t1_regimes:
                    tid = f"t1b_cifar100_{reg}_s{s}"
                    tasks.append({
                        "task_id": tid,
                        "tier": 1,
                        "kind": "paper_v4_group",
                        "description": f"Track 1B CIFAR-100 ResNet-9 ({reg}, seed={s})",
                        "params": {
                            "track": 1,
                            "tag": tid,
                            "dataset": "cifar100",
                            "model_name": "resnet9",
                            "regime": reg,
                            "seed": s,
                            "num_clients": 15,
                            "local_lr": 0.05,
                            "local_steps": 3,
                            "batch_size": 32,
                            "rounds": R(25, 2),
                            "train_subset": R(10000, 600),
                            "test_subset": R(3000, 300),
                            "data_dir": data_dir,
                            "methods": list(t1_methods),
                        },
                    })

    # ------------------------------------------------------------------
    # Track 3: 50-Client Partial-Participation Scalability
    # ------------------------------------------------------------------
    if 3 in tracks:
        t3_methods = ["FedAvg", "FedAvg-FT", "FedRep", "FedRoD", "IFCA", "Ditto", "FedHEP v4"]
        for s in seeds:
            for reg in ("moderate", "severe"):
                tid = f"t3_scale50_{reg}_s{s}"
                tasks.append({
                    "task_id": tid,
                    "tier": 3,
                    "kind": "resnet9_job",
                    "description": f"Track 3 Scale-50 Cp=0.20 ({reg}, seed={s})",
                    "params": {
                        "dataset": "cifar100",
                        "data_dir": data_dir,
                        "seed": s,
                        "alpha": REGIME_ALPHA[reg],
                        "clients": 50,
                        "clients_per_round": 10,
                        "rounds": R(40, 2),
                        "train_subset": R(15000, 1000),
                        "test_subset": R(3000, 400),
                        "methods": list(t3_methods),
                        "tag": tid,
                    },
                })

    # ------------------------------------------------------------------
    # Track 4: Client-Side Resource Profiling & MobileNetV3-Small Accuracy
    # ------------------------------------------------------------------
    if 4 in tracks:
        tasks.append({
            "task_id": "t4_hw_profile",
            "tier": 4,
            "kind": "paper_hw_profile",
            "description": "Track 4A Resource Profiling (ResNet-9 & MobileNetV3-Small, GPU + CPU proxy)",
            "params": {"fast": fast},
        })
        t4_methods = list(PAPER_V4_BASELINES_MOBILENET_METHODS)
        for s in seeds:
            for reg in ("moderate", "extreme"):
                tid = f"t4_mobilenet_{reg}_s{s}"
                tasks.append({
                    "task_id": tid,
                    "tier": 4,
                    "kind": "paper_v4_group",
                    "description": f"Track 4B MobileNetV3-Small CIFAR-100 ({reg}, seed={s})",
                    "params": {
                        "track": 4,
                        "tag": tid,
                        "dataset": "cifar100",
                        "model_name": "mobilenetv3",
                        "regime": reg,
                        "seed": s,
                        "num_clients": 15,
                        "local_lr": 0.02,
                        "local_steps": 3,
                        "batch_size": 32,
                        "rounds": R(30, 2),
                        "train_subset": R(10000, 600),
                        "test_subset": R(2000, 300),
                        "data_dir": data_dir,
                        "methods": list(t4_methods),
                    },
                })

    # ------------------------------------------------------------------
    # Track 5: CIFAR-100 Ablation & Coalition Valuation (Matched N=15)
    # ------------------------------------------------------------------
    if 5 in tracks:
        t5_regimes = ("iid", "extreme") if fast else ALL_REGIMES
        t5_methods = [
            "topo_v4_no_aclm",
            "topo_v4_no_parent",
            "topo_v4_no_hungarian",
            "topo_v4_no_loo_gate",
            "topo_v4_k1",
            "topo_v4_oracle_k3",
        ]
        t1b_covered = (1 in tracks) and ("cifar100" in datasets)
        t1b_regimes = set(("iid", "moderate", "extreme") if fast else ALL_REGIMES)
        for s in seeds:
            for reg in t5_regimes:
                methods_here = list(t5_methods)
                if not (t1b_covered and reg in t1b_regimes):
                    methods_here = ["topo_v4"] + methods_here
                tid = f"t5_ablation_{reg}_s{s}"
                tasks.append({
                    "task_id": tid,
                    "tier": 5,
                    "kind": "paper_v4_group",
                    "description": f"Track 5 Ablation CIFAR-100 ({reg}, seed={s})",
                    "params": {
                        "track": 5,
                        "tag": tid,
                        "dataset": "cifar100",
                        "model_name": "resnet9",
                        "regime": reg,
                        "seed": s,
                        "num_clients": 15,
                        "local_lr": 0.05,
                        "local_steps": 3,
                        "batch_size": 32,
                        "rounds": R(25, 2),
                        "train_subset": R(10000, 600),
                        "test_subset": R(3000, 300),
                        "data_dir": data_dir,
                        "methods": methods_here,
                    },
                })

    return tasks
