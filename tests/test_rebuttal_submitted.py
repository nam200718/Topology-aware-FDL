"""Tests for the isolated Submitted FedHEP (topo) AAMAS rebuttal runner & summarizer."""

import hashlib
import json
import os
import subprocess
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from rebuttal_submitted.summarize_rebuttal_results import summarize


def _sha256(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_rebuttal_fast_smoke_end_to_end(tmp_path):
    out_root = tmp_path / "rebuttal_out"
    cmd = [
        sys.executable,
        os.path.join(_ROOT, "rebuttal_submitted", "run_rebuttal_submitted_suite.py"),
        "--out-root",
        str(out_root),
        "--data-dir",
        os.path.join(_ROOT, "data"),
        "--fast-smoke",
    ]
    res = subprocess.run(cmd, cwd=_ROOT, capture_output=True, text=True)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"

    state_path = out_root / "run" / "rebuttal_state.json"
    job_path = out_root / "jobs" / "rebuttal_cifar100_moderate_s42.json"
    md_path = out_root / "tables" / "REBUTTAL_SUBMITTED_RESULTS.md"
    sum_path = out_root / "tables" / "rebuttal_summary.json"

    assert state_path.is_file()
    assert job_path.is_file()
    assert md_path.is_file()
    assert sum_path.is_file()

    state = json.loads(state_path.read_text())
    assert state["status"] == "COMPLETED"
    assert state["tasks"]["rebuttal_cifar100_moderate_s42"]["status"] == "COMPLETED"

    job = json.loads(job_path.read_text())
    for mid in ("topo", "topo_no_aclm", "topo_no_parent"):
        assert mid in job["methods"]
        entry = job["methods"][mid]
        for proto in ("open", "closed"):
            assert 0.0 <= float(entry[proto]["mean"]) <= 100.0
            assert 0.0 <= float(entry[proto]["bottom10"]) <= 100.0
        diag = entry["diagnostics"]
        assert "cluster_churn_mean" in diag
        assert "num_recluster_events" in diag
        assert "cluster_churn_per_round" in diag
        assert isinstance(diag["num_recluster_events"], int)
        assert 0.0 <= float(diag["cluster_churn_mean"]) <= 1.0
        assert 0.0 <= float(diag["cluster_churn_per_round"]) <= 1.0

    md_text = md_path.read_text()
    assert "Table 1A — Matched Open-Set" in md_text
    assert "Table 1B — Matched Closed-Set" in md_text
    assert "Table 2 — Matched N=15 2x2 Ablation" in md_text
    assert "Table 3 — Submitted FedHEP (topo) Cluster Stability & Churn Telemetry" in md_text
    assert "Submitted FedHEP (topo)" in md_text


def test_rebuttal_readonly_baselines_merge(tmp_path):
    out_root = tmp_path / "rebuttal_out"
    jobs_dir = out_root / "jobs"
    jobs_dir.mkdir(parents=True)

    rebuttal_job = {
        "config": {"dataset": "cifar100", "regime": "moderate", "seed": 42},
        "methods": {
            "topo": {
                "open": {"mean": 45.0, "bottom10": 37.5},
                "closed": {"mean": 46.2, "bottom10": 38.0},
                "seconds": 120.0,
                "diagnostics": {
                    "num_recluster_events": 2,
                    "cluster_churn_mean": 0.2,
                    "cluster_churn_per_round": 0.016,
                    "mean_simplex_alpha": [0.4, 0.3, 0.3],
                },
            },
            "topo_no_aclm": {
                "open": {"mean": 44.1, "bottom10": 36.2},
                "closed": {"mean": 44.8, "bottom10": 36.5},
                "seconds": 115.0,
            },
            "topo_no_parent": {
                "open": {"mean": 43.2, "bottom10": 35.0},
                "closed": {"mean": 44.0, "bottom10": 35.4},
                "seconds": 110.0,
            },
        },
    }
    (jobs_dir / "rebuttal_cifar100_moderate_s42.json").write_text(json.dumps(rebuttal_job))

    baselines_dir = tmp_path / "readonly_baselines"
    baselines_dir.mkdir(parents=True)
    base_file = baselines_dir / "t1b_cifar100_moderate_s42.json"
    base_payload = {
        "config": {"dataset": "cifar100", "regime": "moderate", "seed": 42},
        "methods": {
            "fedavg": {"open": {"mean": 37.0, "bottom10": 30.0}, "closed": {"mean": 39.0, "bottom10": 33.0}, "seconds": 90.0},
            "fedbabu": {"open": {"mean": 47.6, "bottom10": 41.0}, "closed": {"mean": 48.1, "bottom10": 41.0}, "seconds": 85.0},
            "ditto": {"open": {"mean": 42.1, "bottom10": 35.9}, "closed": {"mean": 42.1, "bottom10": 35.9}, "seconds": 180.0},
            "topo_v4": {"open": {"mean": 99.9, "bottom10": 99.9}, "closed": {"mean": 99.9, "bottom10": 99.9}, "seconds": 1.0},
        },
    }
    base_file.write_text(json.dumps(base_payload))
    before_files = sorted(os.listdir(baselines_dir))
    before_sha = _sha256(str(base_file))
    before_mtime = base_file.stat().st_mtime_ns

    md_path = summarize(out_root=str(out_root), baselines_dir=str(baselines_dir), seed=42)

    assert sorted(os.listdir(baselines_dir)) == before_files
    assert _sha256(str(base_file)) == before_sha
    assert base_file.stat().st_mtime_ns == before_mtime

    md_text = open(md_path, "r").read()
    assert "FedAvg" in md_text
    assert "FedBABU" in md_text
    assert "Ditto" in md_text
    assert "Submitted FedHEP (topo)" in md_text
    assert "topo_v4" not in md_text
    assert "+1.20 pp" in md_text  # pure inference masking delta (46.2 - 45.0)
    assert "+0.90 pp" in md_text  # pure training ACLM delta (45.0 - 44.1)
    assert "+1.80 pp" in md_text  # parent head delta (45.0 - 43.2)


def test_rebuttal_colab_notebook_valid_and_isolated():
    nb_path = os.path.join(_ROOT, "rebuttal_submitted", "fedhep_rebuttal_submitted_l4_colab.ipynb")
    nb = json.loads(open(nb_path, "r").read())
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    joined = "\n".join("".join(c["source"]) for c in code_cells)
    assert "fedhep_aamas_rebuttal" in joined
    assert "run_rebuttal_submitted_suite.py" in joined
    assert "READONLY_BASELINES_JOBS" in joined
