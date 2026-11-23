"""Group worker runner for the Paper-Matched FedHEP v4 Experiment Suite.

Executes one catalog task (`kind == "paper_v4_group"`): a list of methods sharing the
same (track, dataset, model, regime/attack, seed) configuration under strict IEEE fp32
parity and symmetric matched Open-Set + Closed-Set evaluation. Checkpoints atomically
after each method in `<FEDHEP_OUT_ROOT>/jobs/<tag>.json`.
"""
import gc
import json
import os
import sys
import tempfile
import time
from typing import Any, Dict

import torch

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.baselines.experiment_configs import create_byzantine_config, create_personalization_config
from src.baselines.factory import build_baseline_engine, detect_accelerator
from src.utils.random import set_seed


def _enforce_strict_fp32():
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


def _atomic_write_json(path: str, data: Dict[str, Any]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=os.path.dirname(path), delete=False,
            prefix=f".{os.path.basename(path)}.", suffix=".tmp",
        ) as f:
            tmp_path = f.name
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except OSError:
        with open(path, "w") as f:
            json.dump(data, f, indent=2)


def _get_out_root() -> str:
    return os.environ.get("FEDHEP_OUT_ROOT") or os.path.join(_project_root, "outputs", "paper_v4_suite")


def _extract_method_result(engine, rounds: int, elapsed_s: float) -> Dict[str, Any]:
    history = engine.metrics.history or []
    eval_rows = [r for r in history if r.get("evaluated", True)]
    final = eval_rows[-1] if eval_rows else (history[-1] if history else {})

    paper_mean = float(final.get("ensemble_test_accuracy", final.get("test_accuracy", 0.0)))
    paper_b10 = float(final.get("bottom10_fairness", paper_mean))
    open_mean = float(final.get("open_test_accuracy", paper_mean))
    open_b10 = float(final.get("open_bottom10_fairness", paper_b10))
    closed_mean = float(final.get("closed_test_accuracy", paper_mean))
    closed_b10 = float(final.get("closed_bottom10_fairness", paper_b10))
    global_acc = float(final.get("test_accuracy", open_mean))

    compact_hist = []
    for row in eval_rows:
        compact_hist.append({
            "round": int(row.get("round", 0)),
            "paper": round(float(row.get("ensemble_test_accuracy", row.get("test_accuracy", 0.0))), 2),
            "open": round(float(row.get("open_test_accuracy", row.get("ensemble_test_accuracy", 0.0))), 2),
            "closed": round(float(row.get("closed_test_accuracy", row.get("ensemble_test_accuracy", 0.0))), 2),
        })

    out: Dict[str, Any] = {
        "paper": {"mean": round(paper_mean, 2), "bottom10": round(paper_b10, 2)},
        "open": {"mean": round(open_mean, 2), "bottom10": round(open_b10, 2)},
        "closed": {"mean": round(closed_mean, 2), "bottom10": round(closed_b10, 2)},
        "global_acc": round(global_acc, 2),
        "seconds": round(float(elapsed_s), 2),
        "rounds": int(rounds),
        "history": compact_hist,
    }
    if hasattr(engine, "clients_state"):
        isolated = sum(
            1 for st in engine.clients_state.values()
            if getattr(st, "is_confirmed_malicious", False)
        )
        if hasattr(engine, "trust_tracker"):
            out["isolated_clients"] = int(isolated)
    diag = {}
    for k in ("cluster_churn_mean", "num_recluster_events", "cluster_churn_per_round", "loo_parent_active_rate", "mean_simplex_alpha"):
        if k in final:
            diag[k] = final[k]
    if diag:
        out["diagnostics"] = diag
    return out


def run_task(params: Dict[str, Any], device: str = None, force: bool = False) -> str:
    """Execute a `paper_v4_group` task and save results under `<FEDHEP_OUT_ROOT>/jobs/<tag>.json`."""
    _enforce_strict_fp32()
    os.environ["HEP_DISABLE_ROUND_CHECKPOINT"] = "1"

    dev = device or detect_accelerator()
    out_root = _get_out_root()
    jobs_dir = os.path.join(out_root, "jobs")
    os.makedirs(jobs_dir, exist_ok=True)

    tag = str(params["tag"])
    out_path = os.path.join(jobs_dir, f"{tag}.json")

    res: Dict[str, Any] = {
        "config": {
            "track": int(params.get("track", 1)),
            "tag": tag,
            "dataset": params.get("dataset", "cifar100"),
            "model_name": params.get("model_name", "resnet9"),
            "regime": params.get("regime", "moderate"),
            "attack": params.get("attack", "none"),
            "byzantine_rate": float(params.get("byzantine_rate", 0.0)),
            "seed": int(params.get("seed", 42)),
            "num_clients": int(params.get("num_clients", 15)),
            "rounds": int(params.get("rounds", 25)),
            "local_steps": int(params.get("local_steps", 3)),
            "batch_size": int(params.get("batch_size", 32)),
            "local_lr": float(params.get("local_lr", 0.05)),
        },
        "methods": {},
    }
    if os.path.exists(out_path) and not force:
        try:
            loaded = json.load(open(out_path))
            if isinstance(loaded, dict) and "methods" in loaded:
                res = loaded
        except Exception:
            pass

    seed = int(params.get("seed", 42))
    rounds = int(params.get("rounds", 25))
    eval_interval = max(1, rounds // 5)
    base_defaults = {
        "dataset": params.get("dataset", "cifar100"),
        "model_name": params.get("model_name", "resnet9"),
        "num_clients": int(params.get("num_clients", 15)),
        "local_lr": float(params.get("local_lr", 0.05)),
        "local_steps": int(params.get("local_steps", 3)),
        "num_rounds": rounds,
        "eval_interval": eval_interval,
        "train_subset": params.get("train_subset"),
        "test_subset": params.get("test_subset"),
        "data_dir": params.get("data_dir", "./data"),
    }
    tmp_engine_dir = os.path.join(tempfile.gettempdir(), "fedhep_engine_tmp", tag)
    force_raw = os.environ.get("FEDHEP_FORCE_METHODS", "").strip()
    force_methods = {m.strip() for m in force_raw.split(",") if m.strip()} if force_raw else set()

    for method_id in params["methods"]:
        method_forced = force or ("all" in force_methods) or (method_id in force_methods)
        if method_id in res["methods"] and not method_forced:
            print(f"[paper_v4] {tag} | skip {method_id} (checkpointed)", flush=True)
            continue

        set_seed(seed)
        if str(dev).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        if int(params.get("track", 1)) == 2:
            cfg = create_byzantine_config(
                method_id=method_id,
                attack_type=str(params.get("attack", "label_flip")),
                byzantine_rate=float(params.get("byzantine_rate", 0.0)),
                regime_id=str(params.get("regime", "moderate")),
                base_defaults=base_defaults,
                output_dir=tmp_engine_dir,
            )
        else:
            cfg = create_personalization_config(
                method_id=method_id,
                regime_id=str(params.get("regime", "moderate")),
                base_defaults=base_defaults,
                output_dir=tmp_engine_dir,
            )

        cfg.env.seed = seed
        cfg.clients.local_batch_size = int(params.get("batch_size", 32))
        cfg.experiment_name = f"{tag}_{method_id}"
        cfg.eval_interval = eval_interval

        t0 = time.perf_counter()
        topo, agg, engine = build_baseline_engine(config=cfg, method_id=method_id, device=dev)
        engine.run()
        elapsed_s = time.perf_counter() - t0

        entry = _extract_method_result(engine, rounds=rounds, elapsed_s=elapsed_s)
        res["methods"][method_id] = entry
        _atomic_write_json(out_path, res)
        print(
            f"[paper_v4] {tag} | {method_id:18s} | "
            f"paper={entry['paper']['mean']:.2f}/{entry['paper']['bottom10']:.2f} "
            f"open={entry['open']['mean']:.2f}/{entry['open']['bottom10']:.2f} "
            f"closed={entry['closed']['mean']:.2f}/{entry['closed']['bottom10']:.2f} "
            f"({entry['seconds']:.1f}s)",
            flush=True,
        )

        del engine, topo, agg
        gc.collect()
        if str(dev).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out_path
