"""Unit and CLI tests for the modular FedHEP v5 visualization module."""

import json
import os
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.experiments.v5_visualizer import V5ExperimentVisualizer, generate_v5_visualizations


def _write_synthetic_job(path: str, methods_spec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"config": {"dataset": "cifar100"}, "methods": {}}
    for mid, open_acc, b10, glob_acc, churn in methods_spec:
        entry = {
            "paper": {"mean": open_acc, "bottom10": b10},
            "open": {"mean": open_acc, "bottom10": b10},
            "closed": {"mean": open_acc + 0.2, "bottom10": b10 + 0.1},
            "global_acc": glob_acc,
            "seconds": 210.0,
            "rounds": 25,
            "history": [
                {"round": 5 * i, "paper": open_acc - 10 + 2 * i, "open": open_acc - 10 + 2 * i, "closed": open_acc - 10 + 2 * i}
                for i in range(1, 6)
            ],
        }
        if mid.startswith("topo"):
            entry["diagnostics"] = {
                "cluster_churn_mean": churn,
                "loo_parent_active_rate": 1.0,
                "mean_simplex_alpha": [0.25, 0.25, 0.50],
            }
        payload["methods"][mid] = entry
    with open(path, "w") as f:
        json.dump(payload, f)


def test_v5_visualizer_generates_all_plots_multiseed(tmp_path):
    out_root = tmp_path / "screen"
    baselines_root = tmp_path / "baselines"
    regimes = ["iid", "mild", "moderate", "severe", "extreme"]

    for s_idx, seed in enumerate([42, 7]):
        for r_idx, reg in enumerate(regimes):
            bump = 0.5 * s_idx + 4.0 * r_idx
            _write_synthetic_job(
                str(out_root / "jobs" / f"v5_screen_cifar100_{reg}_s{seed}.json"),
                [
                    ("topo_v4", 38.0 + bump, 33.0 + bump, 36.0 - r_idx, 0.30),
                    ("topo_v51_bal_dl", 39.0 + bump, 34.0 + bump, 37.5 - r_idx, 0.22),
                    ("topo_v51_rs_dl", 39.4 + bump, 34.1 + bump, 37.2 - r_idx, 0.25),
                    ("topo_v51_bal_dl_cal", 40.0 + bump, 34.8 + bump, 38.0 - r_idx, 0.20),
                ],
            )
            _write_synthetic_job(
                str(baselines_root / "jobs" / f"t1b_cifar100_{reg}_s{seed}.json"),
                [
                    ("fedbabu", 40.2 + bump, 33.8 + bump, 35.0, 0.0),
                    ("fedrod", 36.5 + bump, 31.0 + bump, 34.0, 0.0),
                ],
            )

    paths = generate_v5_visualizations(
        out_root=str(out_root),
        dataset="cifar100",
        seeds=[42, 7],
        baselines_dir=str(baselines_root),
        formats=("png", "pdf"),
    )
    expected_stems = [
        "cifar100_regime_profile",
        "cifar100_lever_delta",
        "cifar100_pareto_acc_b10",
        "cifar100_convergence",
        "cifar100_hep_diagnostics",
    ]
    assert len(paths) == 10
    for stem in expected_stems:
        for ext in ("png", "pdf"):
            fpath = out_root / "plots" / f"{stem}.{ext}"
            assert fpath.is_file(), f"Missing plot: {fpath}"
            assert fpath.stat().st_size > 1000, f"Empty plot: {fpath}"


def test_v5_visualizer_cli_and_empty_graceful(tmp_path):
    empty_root = tmp_path / "empty_screen"
    os.makedirs(empty_root / "jobs", exist_ok=True)
    vis = V5ExperimentVisualizer(out_root=str(empty_root), dataset="cifar100", seeds=[42])
    assert vis.generate_all() == []

    pop_root = tmp_path / "pop_screen"
    _write_synthetic_job(
        str(pop_root / "jobs" / "v5_screen_femnist_moderate_s42.json"),
        [
            ("topo_v4", 72.0, 61.0, 68.0, 0.25),
            ("topo_v51_rs_dl_cal", 74.5, 64.0, 70.0, 0.18),
        ],
    )
    res = subprocess.run(
        [
            sys.executable, "-m", "src.experiments.v5_visualizer",
            "--out-root", str(pop_root),
            "--dataset", "femnist",
            "--seeds", "42",
            "--formats", "png",
        ],
        cwd=_ROOT,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    pngs = list((pop_root / "plots").glob("femnist_*.png"))
    assert len(pngs) == 5
