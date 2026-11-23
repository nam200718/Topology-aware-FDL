#!/usr/bin/env python3
"""Isolated runner for the Submitted FedHEP (topo) AAMAS Rebuttal Suite.

Executes `topo` (exact submitted algorithm) and its matched-N=15 ablations
(`topo_no_aclm`, `topo_no_parent`) in strict IEEE fp32 (`E=3`, `B=32`,
Matched Open-Set + Matched Closed-Set + cluster-churn telemetry), completely
isolated under `--out-root` (default: `outputs/rebuttal_submitted_suite`).
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from rebuttal_submitted.summarize_rebuttal_results import summarize  # noqa: E402


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: str, data: Dict[str, Any]):
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=parent, delete=False, prefix=f".{os.path.basename(path)}.", suffix=".tmp"
        ) as f:
            tmp_path = f.name
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except OSError:
        with open(path, "w") as f:
            json.dump(data, f, indent=2)


def resolve_device_and_workers(workers_per_gpu: str) -> Tuple[str, int, str]:
    """Resolve compute device and parallel worker count for local/L4/A100 hosts."""
    has_cuda = torch.cuda.is_available()
    device = "cuda:0" if has_cuda else "cpu"
    hw_desc = "cpu"

    if has_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        hw_desc = f"{gpu_name} ({vram_gb:.1f} GB)"
    else:
        vram_gb = 0.0
        gpu_name = ""

    raw = str(workers_per_gpu).strip().lower()
    if raw == "auto":
        if not has_cuda or vram_gb < 20.0:
            workers = 1
        elif "a100" in gpu_name.lower() and vram_gb >= 70.0:
            workers = 6
        elif "a100" in gpu_name.lower() or vram_gb >= 36.0:
            workers = 4
        else:
            workers = 2
    else:
        workers = max(1, int(raw))
    return device, workers, hw_desc


def build_rebuttal_tasks(
    regimes: List[str],
    seeds: List[int],
    methods: List[str],
    data_dir: str,
    fast_smoke: bool = False,
) -> List[Dict[str, Any]]:
    """Build atomic per-(regime, seed) task definitions for the submitted FedHEP suite."""
    if fast_smoke:
        return [
            {
                "track": 1,
                "tag": "rebuttal_cifar100_moderate_s42",
                "dataset": "cifar100",
                "model_name": "resnet9",
                "regime": "moderate",
                "seed": 42,
                "num_clients": 6,
                "local_lr": 0.05,
                "local_steps": 3,
                "batch_size": 32,
                "rounds": 2,
                "train_subset": 240,
                "test_subset": 120,
                "data_dir": data_dir,
                "methods": list(methods),
            }
        ]

    tasks: List[Dict[str, Any]] = []
    for seed in seeds:
        for regime in regimes:
            tasks.append(
                {
                    "track": 1,
                    "tag": f"rebuttal_cifar100_{regime}_s{seed}",
                    "dataset": "cifar100",
                    "model_name": "resnet9",
                    "regime": regime,
                    "seed": int(seed),
                    "num_clients": 15,
                    "local_lr": 0.05,
                    "local_steps": 3,
                    "batch_size": 32,
                    "rounds": 25,
                    "train_subset": 10000,
                    "test_subset": 3000,
                    "data_dir": data_dir,
                    "methods": list(methods),
                }
            )
    return tasks


def _execute_single_task(item: Tuple[Dict[str, Any], str, str, bool, int]) -> Dict[str, Any]:
    """Top-level spawn-safe worker executing one task into `<out_root>/jobs/<tag>.json`."""
    params, out_root, device, force, threads_per_worker = item
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

    os.environ["FEDHEP_OUT_ROOT"] = out_root
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    os.environ["MKL_NUM_THREADS"] = str(threads_per_worker)
    try:
        torch.set_num_threads(max(1, int(threads_per_worker)))
    except Exception:
        pass

    from scripts.run_paper_v4_benchmark import run_task

    tag = params["tag"]
    started_at = _utc_now()
    t0 = time.perf_counter()
    try:
        out_path = run_task(params, device=device, force=force)
        return {
            "tag": tag,
            "regime": params["regime"],
            "seed": params["seed"],
            "status": "COMPLETED",
            "started_at": started_at,
            "completed_at": _utc_now(),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "out_path": out_path,
            "error": None,
        }
    except Exception as exc:
        return {
            "tag": tag,
            "regime": params["regime"],
            "seed": params["seed"],
            "status": "FAILED",
            "started_at": started_at,
            "completed_at": _utc_now(),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "out_path": None,
            "error": repr(exc),
        }


def run_suite(
    out_root: str,
    baselines_dir: Optional[str] = None,
    regimes: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    methods: Optional[List[str]] = None,
    workers_per_gpu: str = "auto",
    data_dir: str = "./data",
    force: bool = False,
    fast_smoke: bool = False,
) -> Dict[str, Any]:
    """Run all submitted-FedHEP rebuttal tasks, save state DB, and build summary tables."""
    reg_list = regimes or ["iid", "mild", "moderate", "severe", "extreme"]
    seed_list = seeds or [42]
    method_list = methods or ["topo", "topo_no_aclm", "topo_no_parent"]

    out_root_abs = os.path.abspath(out_root)
    os.makedirs(os.path.join(out_root_abs, "jobs"), exist_ok=True)
    os.makedirs(os.path.join(out_root_abs, "run"), exist_ok=True)
    os.makedirs(os.path.join(out_root_abs, "tables"), exist_ok=True)

    device, workers, hw_desc = resolve_device_and_workers(workers_per_gpu)
    tasks = build_rebuttal_tasks(
        regimes=reg_list,
        seeds=seed_list,
        methods=method_list,
        data_dir=data_dir,
        fast_smoke=fast_smoke,
    )
    workers = min(workers, max(1, len(tasks)))
    threads_per_worker = max(1, (os.cpu_count() or 2) // max(1, workers))

    print(
        f"[rebuttal] Host={hw_desc} | device={device} | workers={workers} "
        f"| threads/worker={threads_per_worker} | tasks={len(tasks)} | out_root={out_root_abs}",
        flush=True,
    )

    state_path = os.path.join(out_root_abs, "run", "rebuttal_state.json")
    t_suite = time.perf_counter()
    state: Dict[str, Any] = {
        "created_at": _utc_now(),
        "completed_at": None,
        "status": "RUNNING",
        "device": device,
        "hardware": hw_desc,
        "workers": workers,
        "out_root": out_root_abs,
        "baselines_dir": baselines_dir,
        "fast_smoke": bool(fast_smoke),
        "elapsed_seconds": 0.0,
        "tasks": {
            t["tag"]: {
                "tag": t["tag"],
                "regime": t["regime"],
                "seed": t["seed"],
                "methods": t["methods"],
                "status": "PENDING",
            }
            for t in tasks
        },
    }
    _atomic_write_json(state_path, state)

    if workers > 1:
        # Ensure dataset cache is populated before parallel workers start
        from src.data.dataset import get_cifar100
        get_cifar100(data_dir=data_dir, train_subset=16, test_subset=16)

    prev_out_root = os.environ.get("FEDHEP_OUT_ROOT")
    work_items = [(t, out_root_abs, device, force, threads_per_worker) for t in tasks]
    results: List[Dict[str, Any]] = []
    try:
        if workers <= 1:
            for wi in work_items:
                res = _execute_single_task(wi)
                results.append(res)
                state["tasks"][res["tag"]].update(res)
                _atomic_write_json(state_path, state)
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=workers) as pool:
                for res in pool.imap_unordered(_execute_single_task, work_items):
                    results.append(res)
                    state["tasks"][res["tag"]].update(res)
                    _atomic_write_json(state_path, state)
    finally:
        if prev_out_root is None:
            os.environ.pop("FEDHEP_OUT_ROOT", None)
        else:
            os.environ["FEDHEP_OUT_ROOT"] = prev_out_root

    failed = [r for r in results if r["status"] != "COMPLETED"]
    state["status"] = "COMPLETED" if not failed else "FAILED"
    state["completed_at"] = _utc_now()
    state["elapsed_seconds"] = round(time.perf_counter() - t_suite, 2)
    _atomic_write_json(state_path, state)

    if failed:
        msgs = "; ".join(f"{r['tag']}: {r['error']}" for r in failed)
        raise RuntimeError(f"Rebuttal suite had {len(failed)} failed task(s): {msgs}")

    target_seeds = [42] if fast_smoke else seed_list
    primary_seed = 42 if 42 in target_seeds else target_seeds[0]
    md_path = summarize(
        out_root=out_root_abs,
        baselines_dir=baselines_dir,
        seed=primary_seed,
    )
    for extra_seed in target_seeds:
        if extra_seed != primary_seed:
            summarize(
                out_root=out_root_abs,
                baselines_dir=baselines_dir,
                seed=extra_seed,
                md_filename=f"REBUTTAL_SUBMITTED_RESULTS_s{extra_seed}.md",
                json_filename=f"rebuttal_summary_s{extra_seed}.json",
            )

    print(f"[rebuttal] Suite {state['status']} in {state['elapsed_seconds']}s -> {md_path}", flush=True)
    return state


def main():
    parser = argparse.ArgumentParser(description="Run isolated submitted-FedHEP rebuttal suite.")
    parser.add_argument(
        "--out-root",
        default=os.path.join(_PROJECT_ROOT, "outputs", "rebuttal_submitted_suite"),
        help="Isolated output directory (default: outputs/rebuttal_submitted_suite)",
    )
    parser.add_argument(
        "--baselines-dir",
        default=None,
        help="Optional read-only path to existing t1b_cifar100_*.json baseline checkpoints",
    )
    parser.add_argument("--regimes", default="iid,mild,moderate,severe,extreme", help="Comma-separated regimes")
    parser.add_argument("--seeds", default="42", help="Comma-separated random seeds (default: 42)")
    parser.add_argument(
        "--methods",
        default="topo,topo_no_aclm,topo_no_parent",
        help="Comma-separated method IDs (default: topo,topo_no_aclm,topo_no_parent)",
    )
    parser.add_argument(
        "--workers-per-gpu",
        default="auto",
        help="Parallel worker count ('auto' -> 2 on L4/20GB+, 1 on <20GB/CPU, or integer)",
    )
    parser.add_argument("--data-dir", default="./data", help="Dataset directory")
    parser.add_argument("--force", action="store_true", help="Re-run even if checkpointed")
    parser.add_argument(
        "--fast-smoke",
        action="store_true",
        help="Run a fast 2-round, 6-client moderate smoke verification",
    )
    args = parser.parse_args()

    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    run_suite(
        out_root=args.out_root,
        baselines_dir=args.baselines_dir,
        regimes=regimes,
        seeds=seeds,
        methods=methods,
        workers_per_gpu=args.workers_per_gpu,
        data_dir=args.data_dir,
        force=args.force,
        fast_smoke=args.fast_smoke,
    )


if __name__ == "__main__":
    main()
