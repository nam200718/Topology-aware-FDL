"""Task catalog for the Paper-Matched FedHEP v4 Experiment Suite (Tracks 1..5).

Consumed by scripts/run_parallel_suite.py when FEDHEP_SUITE=paper_v4
(set by scripts/run_paper_v4_suite.py).

Tracks (passed via --tracks / --tiers):
  1  Personalization & Heterogeneity (Tables 1A FEMNIST & 1B CIFAR-100, N=15, R=25)
  2  Byzantine Multi-Attack Matrix (Table 3, CIFAR-100, alpha=0.5, 4 attacks x 5 rates, R=30)
  3  50-Client Scalability with Partial Participation (Table 4, CIFAR-100, Cp=0.2, R=40)
  4  Edge Runtime Profiling + MobileNetV3-Small Accuracy (Table 5, R=30)
  5  Ablation & Coalition Valuation (Table 6, CIFAR-100 matched N=15, 5 regimes, R=25)
"""
import os
from typing import Any, Dict, List

from src.baselines.experiment_configs import (
    PAPER_V4_PERSONALIZATION_METHODS,
    PAPER_V4_BYZANTINE_METHODS,
)

ALL_REGIMES = ("iid", "mild", "moderate", "severe", "extreme")
REGIME_ALPHA = {"moderate": "0.5", "severe": "0.1", "extreme": "0.05"}
ATTACK_TYPES = ("label_flip", "sign_flip", "gradient_ascent", "random_noise")
NONZERO_RATES = (0.1, 0.2, 0.3, 0.4)


def _env_flag(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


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
    include_v2 = _env_flag("FEDHEP_INCLUDE_V2", False)
    tasks: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Track 1: Multi-Regime Personalization (Tables 1A & 1B)
    # ------------------------------------------------------------------
    if 1 in tracks:
        t1_regimes = ("iid", "moderate", "extreme") if fast else ALL_REGIMES
        t1_methods = list(PAPER_V4_PERSONALIZATION_METHODS) + (["topo"] if include_v2 else [])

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
    # Track 2: CIFAR-100 Byzantine Multi-Attack Matrix (Table 3)
    # ------------------------------------------------------------------
    if 2 in tracks:
        t2_methods = list(PAPER_V4_BYZANTINE_METHODS) + (["topo_defended"] if include_v2 else [])
        t2_attacks = ("label_flip", "sign_flip") if fast else ATTACK_TYPES
        t2_rates = (0.2,) if fast else NONZERO_RATES

        for s in seeds:
            # Clean q=0.0 baseline computed once per seed and mapped to all 4 attacks
            clean_tid = f"t2_byz_clean_q0_s{s}"
            tasks.append({
                "task_id": clean_tid,
                "tier": 2,
                "kind": "paper_v4_group",
                "description": f"Track 2 Byzantine Clean q=0.0 (seed={s})",
                "params": {
                    "track": 2,
                    "tag": clean_tid,
                    "dataset": "cifar100",
                    "model_name": "resnet9",
                    "regime": "moderate",
                    "attack": "label_flip",
                    "byzantine_rate": 0.0,
                    "seed": s,
                    "num_clients": 15,
                    "local_lr": 0.05,
                    "local_steps": 3,
                    "batch_size": 32,
                    "rounds": R(30, 2),
                    "train_subset": R(10000, 600),
                    "test_subset": R(3000, 300),
                    "data_dir": data_dir,
                    "methods": list(t2_methods),
                },
            })

            for atk in t2_attacks:
                for rate in t2_rates:
                    q_tag = f"q{int(round(rate * 100)):02d}"
                    tid = f"t2_byz_{atk}_{q_tag}_s{s}"
                    tasks.append({
                        "task_id": tid,
                        "tier": 2,
                        "kind": "paper_v4_group",
                        "description": f"Track 2 Byzantine {atk} q={rate:.1f} (seed={s})",
                        "params": {
                            "track": 2,
                            "tag": tid,
                            "dataset": "cifar100",
                            "model_name": "resnet9",
                            "regime": "moderate",
                            "attack": atk,
                            "byzantine_rate": rate,
                            "seed": s,
                            "num_clients": 15,
                            "local_lr": 0.05,
                            "local_steps": 3,
                            "batch_size": 32,
                            "rounds": R(30, 2),
                            "train_subset": R(10000, 600),
                            "test_subset": R(3000, 300),
                            "data_dir": data_dir,
                            "methods": list(t2_methods),
                        },
                    })

    # ------------------------------------------------------------------
    # Track 3: 50-Client Partial-Participation Scalability (Table 4)
    # ------------------------------------------------------------------
    if 3 in tracks:
        t3_methods = ["FedAvg", "FedRep", "Ditto", "FedHEP v4"] + (["FedHEP v2"] if include_v2 else [])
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
    # Track 4: Edge Runtime Profiling & MobileNetV3-Small Accuracy (Table 5)
    # ------------------------------------------------------------------
    if 4 in tracks:
        tasks.append({
            "task_id": "t4_hw_profile",
            "tier": 4,
            "kind": "paper_hw_profile",
            "description": "Track 4A Edge Profiling (ResNet-9 & MobileNetV3-Small, B=16..128)",
            "params": {"fast": fast},
        })
        t4_methods = ["fedavg", "ditto", "topo_v4"] + (["topo"] if include_v2 else [])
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
    # Track 5: CIFAR-100 Ablation & Coalition Valuation (Table 6, matched N=15)
    # ------------------------------------------------------------------
    if 5 in tracks:
        t5_regimes = ("iid", "extreme") if fast else ALL_REGIMES
        t5_methods = ["topo_v4_no_aclm", "topo_v4_no_parent", "topo_v4_k1", "topo_v4_oracle_k3"]
        # Standalone Track 5 needs Full FedHEP v4 unless Track 1B already runs it for that regime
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
