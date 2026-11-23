"""Unit and integration tests for the no-defense reviewer-baselines Colab suite."""

import os
import sys

import numpy as np
import pytest
import torch

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

from src.baselines.experiment_configs import (
    PAPER_V4_BASELINES_ABLATION_METHODS,
    PAPER_V4_BASELINES_METHODS,
    PAPER_V4_BASELINES_MOBILENET_METHODS,
    create_personalization_config,
)
from src.baselines.factory import build_baseline_engine
from src.utils.random import set_seed


def _base_defaults(model_name: str):
    return {
        "dataset": "cifar100",
        "model_name": model_name,
        "num_clients": 5,
        "local_lr": 0.02 if model_name == "mobilenetv3" else 0.05,
        "local_steps": 2,
        "num_rounds": 2,
        "eval_interval": 1,
        "train_subset": 300,
        "test_subset": 150,
        "data_dir": os.path.join(_root, "data"),
    }


@pytest.mark.parametrize("method_id", ["fedavg_ft", "fedrs", "fedbabu", "fedrod", "ifca"])
@pytest.mark.parametrize("model_name", ["resnet9", "mobilenetv3"])
def test_new_baselines_run_2_rounds(tmp_path, method_id, model_name):
    set_seed(42)
    cfg = create_personalization_config(
        method_id=method_id,
        regime_id="moderate",
        base_defaults=_base_defaults(model_name),
        output_dir=str(tmp_path),
    )
    cfg.clients.local_batch_size = 16
    if method_id == "fedavg_ft":
        cfg.clients.ft_epochs = 2
    if method_id == "fedbabu":
        cfg.clients.babu_finetune_epochs = 2

    _, _, engine = build_baseline_engine(cfg, method_id=method_id, device="cpu")

    if method_id == "ifca":
        assert len(engine.cluster_models) == 3
        assert not torch.allclose(engine.cluster_models[0], engine.cluster_models[1])

    server_before = engine.server_weights.clone()
    engine.run()

    if method_id == "fedavg_ft":
        # Fine-tuning occurs during evaluation only; server weights must be updated only by FedAvg rounds,
        # and re-running evaluate_ensemble() must not mutate engine.server_weights.
        snap = engine.server_weights.clone()
        acc2, _ = engine.evaluate_ensemble()
        assert torch.equal(snap, engine.server_weights)
        assert not torch.equal(server_before, engine.server_weights)
        assert 0.0 <= acc2 <= 100.0

    last = engine.metrics.history[-1]
    assert last["evaluated"] is True
    for k in ("open_test_accuracy", "closed_test_accuracy", "bottom10_fairness"):
        val = float(last[k])
        assert np.isfinite(val)
        assert 0.0 <= val <= 100.0

    if method_id == "ifca":
        assert "cluster_churn_mean" in last
        assert 0.0 <= float(last["cluster_churn_mean"]) <= 1.0

    if method_id == "fedbabu":
        # Verify canonical FedBABU evaluates using aggregated server_weights body,
        # not pre-aggregation state.local_weights.
        set_seed(99)
        acc_server, _ = engine.evaluate_ensemble()
        for st in engine.clients_state.values():
            st.local_weights = torch.zeros_like(engine.server_weights)
        set_seed(99)
        acc_after_mut, _ = engine.evaluate_ensemble()
        assert acc_after_mut == pytest.approx(acc_server, abs=1e-5)


@pytest.mark.parametrize("method_id", ["topo_v4", "topo_v4_no_hungarian", "topo_v4_no_loo_gate"])
def test_topo_v4_ablations_and_diagnostics(tmp_path, method_id):
    set_seed(42)
    cfg = create_personalization_config(
        method_id=method_id,
        regime_id="moderate",
        base_defaults={
            **_base_defaults("resnet9"),
            "num_clients": 6,
            "local_steps": 3,
            "num_rounds": 3,
        },
        output_dir=str(tmp_path),
    )
    cfg.clients.local_batch_size = 16
    _, _, engine = build_baseline_engine(cfg, method_id=method_id, device="cpu")
    engine.run()
    last = engine.metrics.history[-1]
    assert "cluster_churn_mean" in last
    assert "loo_parent_active_rate" in last
    assert "mean_simplex_alpha" in last
    assert len(last["mean_simplex_alpha"]) == 3
    assert abs(sum(last["mean_simplex_alpha"]) - 1.0) < 1e-2
    assert 0.0 <= float(last["open_test_accuracy"]) <= 100.0
    assert 0.0 <= float(last["closed_test_accuracy"]) <= 100.0


def test_track3_runners_and_force_methods(tmp_path, monkeypatch):
    from scripts import run_resnet9_benchmark as R9

    args = R9.build_args(
        dataset="cifar100",
        clients=10,
        clients_per_round=4,
        rounds=2,
        local_epochs=2,
        batch_size=32,
        train_subset=300,
        test_subset=150,
        data_dir=os.path.join(_root, "data"),
        device="cpu",
        seed=42,
        alpha="0.5",
    )
    out_path = R9.run_job(
        args,
        methods=["FedAvg-FT", "FedRoD", "IFCA", "FedHEP v4"],
        tag="test_t3_baselines",
        out_root=str(tmp_path),
    )
    import json
    res = json.load(open(out_path))
    for lbl in ("FedAvg-FT", "FedRoD", "IFCA", "FedHEP v4"):
        assert lbl in res["methods"]
        entry = res["methods"][lbl]
        assert 0.0 <= entry["open"]["mean"] <= 100.0
        assert 0.0 <= entry["closed"]["mean"] <= 100.0
    assert "cluster_churn_mean" in res["methods"]["FedHEP v4"]
    assert "loo_parent_active_rate" in res["methods"]["FedHEP v4"]
    assert "mean_simplex_alpha" in res["methods"]["FedHEP v4"]
    assert "cluster_churn_mean" in res["methods"]["IFCA"]

    # Verify FEDHEP_FORCE_METHODS selectively overwrites only named methods
    t_prev = res["methods"]["FedRoD"]["seconds"]
    monkeypatch.setenv("FEDHEP_FORCE_METHODS", "IFCA")
    R9.run_job(
        args,
        methods=["FedRoD", "IFCA"],
        tag="test_t3_baselines",
        out_root=str(tmp_path),
    )
    res2 = json.load(open(out_path))
    assert res2["methods"]["FedRoD"]["seconds"] == t_prev


def test_baselines_catalog_excludes_track2():
    from scripts.paper_v4_baselines_catalog import build_catalog

    tasks = build_catalog(
        data_dir=os.path.join(_root, "data"),
        seeds=[42],
        tracks=[1, 2, 3, 4, 5],
        fast=True,
    )
    assert all(t["tier"] != 2 for t in tasks)
    assert all(not t["task_id"].startswith("t2_") for t in tasks)
    t1b = [t for t in tasks if t["task_id"].startswith("t1b_")]
    assert t1b[0]["params"]["methods"] == PAPER_V4_BASELINES_METHODS
    t4_mn = [t for t in tasks if t["task_id"].startswith("t4_mobilenet_")]
    assert t4_mn[0]["params"]["methods"] == PAPER_V4_BASELINES_MOBILENET_METHODS
    t5 = [t for t in tasks if t["task_id"].startswith("t5_ablation_")]
    assert "topo_v4_no_hungarian" in t5[0]["params"]["methods"]
    assert "topo_v4_no_loo_gate" in t5[0]["params"]["methods"]
    assert len(PAPER_V4_BASELINES_ABLATION_METHODS) == 7
