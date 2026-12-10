"""Unit and smoke tests for FedHEP v5 optimization levers and ablation screen."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.baselines.experiment_configs import create_personalization_config
from src.baselines.factory import build_baseline_engine
from src.utils.random import set_seed


def _small_defaults():
    return {
        "dataset": "cifar100",
        "model_name": "resnet9",
        "num_clients": 5,
        "local_lr": 0.05,
        "local_steps": 3,
        "num_rounds": 2,
        "eval_interval": 1,
        "train_subset": 240,
        "test_subset": 120,
        "data_dir": os.path.join(_ROOT, "data"),
    }


@pytest.mark.parametrize(
    "method_id",
    [
        "topo_v4_bal_root",
        "topo_v4_rs_root",
        "topo_v4_detach_local",
        "topo_v4_feat_adapter",
        "topo_v4_post_cal",
        "topo_v5",
        "topo_v5_rs",
        "topo_v5_cal",
        "topo_v51_bal_dl",
        "topo_v51_rs_dl",
        "topo_v51_bal_decoupled",
        "topo_v51_rs_decoupled",
        "topo_v51_bal_dl_cal",
        "topo_v51_rs_dl_cal",
        "topo_v51_bal_cal",
        "topo_v51_rs_cal",
    ],
)
def test_v5_levers_run_and_preserve_payload_and_state(tmp_path, method_id):
    set_seed(42)
    cfg = create_personalization_config(
        method_id=method_id,
        regime_id="moderate",
        base_defaults=_small_defaults(),
        output_dir=str(tmp_path),
    )
    cfg.clients.local_batch_size = 16
    _, _, engine = build_baseline_engine(cfg, method_id=method_id, device="cpu")
    expected_vec_len = engine.server_weights.numel()

    engine.run()
    last = engine.metrics.history[-1]
    assert last["evaluated"] is True
    assert np.isfinite(float(last["open_test_accuracy"]))
    assert np.isfinite(float(last["closed_test_accuracy"]))
    assert 0.0 <= float(last["open_test_accuracy"]) <= 100.0
    assert 0.0 <= float(last["closed_test_accuracy"]) <= 100.0

    # Local feature adapter must stay out of uploaded flat weights
    assert engine.server_weights.numel() == expected_vec_len
    for st in engine.clients_state.values():
        assert st.weights.numel() == expected_vec_len
        if getattr(cfg.clients, "hep_feature_adapter", False):
            assert st.local_feature_adapter is not None
            assert "gamma" in st.local_feature_adapter and "beta" in st.local_feature_adapter
        else:
            assert st.local_feature_adapter is None

    # Post-aggregation calibration during evaluation must not mutate client training state
    if getattr(cfg.clients, "hep_post_agg_calibrate", False):
        snap_heads = {
            cid: {k: v.clone() for k, v in st.local_head_state.items()}
            for cid, st in engine.clients_state.items()
            if st.local_head_state is not None
        }
        snap_alphas = {cid: list(st.ensemble_alpha) for cid, st in engine.clients_state.items()}
        rng_before = torch.get_rng_state()
        acc1, _ = engine.evaluate_ensemble(round_num=2)
        rng_after = torch.get_rng_state()
        assert torch.equal(rng_before, rng_after)
        acc2, _ = engine.evaluate_ensemble(round_num=2)
        assert acc1 == pytest.approx(acc2, abs=1e-5)
        for cid, head_sd in snap_heads.items():
            for k, t in head_sd.items():
                assert torch.equal(t, engine.clients_state[cid].local_head_state[k])
        for cid, al in snap_alphas.items():
            assert engine.clients_state[cid].ensemble_alpha == al


def test_v5_ablation_screen_fast_smoke(tmp_path):
    out_root = tmp_path / "v5_screen"
    cmd = [
        sys.executable,
        os.path.join(_ROOT, "scripts", "run_v5_ablation_screen.py"),
        "--out-root",
        str(out_root),
        "--seeds",
        "42,7",
        "--methods",
        "topo_v4,topo_v51_bal_dl_cal,topo_v51_rs_dl_cal",
        "--data-dir",
        os.path.join(_ROOT, "data"),
        "--fast-smoke",
    ]
    res = subprocess.run(cmd, cwd=_ROOT, capture_output=True, text=True)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"

    state = json.loads((out_root / "run" / "v5_screen_state.json").read_text())
    assert state["status"] == "COMPLETED"
    assert state["seeds"] == [42, 7]
    md_text = (out_root / "tables" / "V5_SCREEN_RESULTS.md").read_text()
    assert "FedHEP v4" in md_text
    assert "FedHEP v5.1 (Bal + DetachL + Cal)" in md_text
    assert "FedHEP v5.1 (FedRS + DetachL + Cal)" in md_text
    assert "±" in md_text
    assert (out_root / "tables" / "V5_SCREEN_CIFAR100.md").is_file()
    assert (out_root / "tables" / "v5_screen_summary.json").is_file()
    assert (out_root / "tables" / "v5_screen_cifar100_summary.json").is_file()


def test_resolve_devices_and_workers_dual_t4(monkeypatch):
    from types import SimpleNamespace
    import scripts.run_v5_ablation_screen as screen

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx: "Tesla T4")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(total_memory=15 * (1024 ** 3)),
    )

    devices, wpg, desc = screen.resolve_devices_and_workers(gpus="auto", workers_per_gpu="auto")
    assert devices == ["cuda:0", "cuda:1"]
    assert wpg == 1
    assert "2x Tesla T4" in desc

    devices_1, wpg_2, _ = screen.resolve_devices_and_workers(gpus="1", workers_per_gpu="2")
    assert devices_1 == ["cuda:0"]
    assert wpg_2 == 2
