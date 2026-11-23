#!/usr/bin/env python3
"""
Multi-GPU / Multi-Worker Parallel Experiment Orchestrator with Progress-Aware
Heartbeats & Checkpoint Resume (supports A100 multi-worker, L4, T4x2, 4x RTX 5090).

Key Features:
1. Dynamic Multi-GPU Work Queue across cuda:0..N (with CPU fallback).
2. Progress-Aware Stall Watchdog:
   - Never kills a task that is taking a long time as long as its heartbeat
     (round / client progress) advances within `--stall-timeout-sec` (default 180s).
   - Only kills and retries a worker if it makes ZERO progress for 180s (deadlock/hang).
3. Round-Level Checkpoint Resume:
   - Every Federated Engine task checkpoints after every round (`round_checkpoint.pt`).
   - If paused by `--stop` or `--max-wall-hours`, re-running resumes from `completed_round + 1`.
4. Pre-Flight Check (`--pre-flight`), Live Dashboard (`--status`), Graceful Stop (`--stop`),
   and Automatic Pickup Archive (`outputs/results_5090_pickup.tar.gz`).
"""

import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

RUN_DIR = os.environ.get("FEDHEP_RUN_DIR") or os.path.join(_project_root, "outputs", "5090_run")
STATE_DB_PATH = os.path.join(RUN_DIR, "state_db.json")
HEARTBEAT_DIR = os.environ.get("FEDHEP_HEARTBEAT_DIR") or os.path.join(RUN_DIR, "heartbeats")
LOGS_DIR = os.path.join(RUN_DIR, "logs")
TASKS_OUT_DIR = os.path.join(RUN_DIR, "tasks")
PID_FILE = os.path.join(RUN_DIR, "orchestrator.pid")
SUMMARY_MD_PATH = os.path.join(RUN_DIR, "SUMMARY_REPORT.md")
_suite_env = os.environ.get("FEDHEP_SUITE", "")
if _suite_env == "paper_v4_baselines":
    _default_pickup = "results_paper_v4_baselines_pickup.tar.gz"
elif _suite_env == "paper_v4":
    _default_pickup = "results_paper_v4_pickup.tar.gz"
else:
    _default_pickup = "results_5090_pickup.tar.gz"
PICKUP_ARCHIVE_PATH = os.path.join(_project_root, "outputs", _default_pickup)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: str, data: Dict[str, Any]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except OSError:
        # Direct write fallback for Google Drive FUSE mount where os.replace is unsupported
        with open(path, "w") as f:
            json.dump(data, f, indent=2)


def detect_gpu_slots(requested_gpus: Optional[int] = None, workers_per_gpu: int = 1) -> List[str]:
    """Return list of device slots (e.g. ['cuda:0', 'cuda:0'] when workers_per_gpu=2, or ['cpu'])."""
    import torch
    w = max(1, int(workers_per_gpu))
    n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_cuda > 0:
        count = min(n_cuda, requested_gpus) if requested_gpus else n_cuda
        return [f"cuda:{i}" for i in range(count) for _ in range(w)]
    count = (requested_gpus if requested_gpus else 1) * w
    return ["cpu" for _ in range(count)]


def build_task_catalog(
    data_dir: str = "./data",
    seeds: List[int] = [42, 123, 7],
    tiers: List[int] = [1, 2, 3, 4],
    fast_mode: bool = False,
) -> List[Dict[str, Any]]:
    """Build ordered list of atomic tasks across Priority Tiers 1..4."""
    suite = os.environ.get("FEDHEP_SUITE")
    if suite == "resnet9":
        from scripts.resnet9_catalog import build_catalog
        return build_catalog(data_dir=data_dir, seeds=seeds, phases=tiers, fast=fast_mode)
    if suite == "paper_v4":
        from scripts.paper_v4_catalog import build_catalog
        return build_catalog(data_dir=data_dir, seeds=seeds, tracks=tiers, fast=fast_mode)
    if suite == "paper_v4_baselines":
        from scripts.paper_v4_baselines_catalog import build_catalog
        return build_catalog(data_dir=data_dir, seeds=seeds, tracks=tiers, fast=fast_mode)
    tasks: List[Dict[str, Any]] = []

    # Tier 1: Hardware Efficiency & MobileNetV3 Edge Benchmark
    if 1 in tiers:
        tasks.append({
            "task_id": "tier1_hw_profile",
            "tier": 1,
            "kind": "script_hw_profile",
            "description": "Hardware latency & memory scaling profile (ResNet-9)",
            "params": {"data_dir": data_dir},
        })
        for s in seeds:
            tasks.append({
                "task_id": f"tier1_mobilenet_cifar100_s{s}",
                "tier": 1,
                "kind": "script_mobilenet",
                "description": f"MobileNetV3-Small CIFAR-100 benchmark (seed={s})",
                "params": {
                    "dataset": "cifar100",
                    "seed": s,
                    "rounds": 3 if fast_mode else 15,
                    "train_subset": 1000 if fast_mode else 10000,
                    "data_dir": data_dir,
                    "legacy_hep": False,
                },
            })
            tasks.append({
                "task_id": f"tier1_mobilenet_legacy_cifar100_s{s}",
                "tier": 1,
                "kind": "script_mobilenet",
                "description": f"MobileNetV3-Small CIFAR-100 Legacy FedHEP benchmark (seed={s})",
                "params": {
                    "dataset": "cifar100",
                    "seed": s,
                    "rounds": 3 if fast_mode else 15,
                    "train_subset": 1000 if fast_mode else 10000,
                    "data_dir": data_dir,
                    "legacy_hep": True,
                },
            })

    # Tier 2: 50-Client Partial Participation Scaling
    if 2 in tiers:
        for alpha in ["0.5", "0.1"]:
            for s in seeds:
                tasks.append({
                    "task_id": f"tier2_scale50_a{alpha}_s{s}",
                    "tier": 2,
                    "kind": "script_scale50",
                    "description": f"50-Client Partial Participation (alpha={alpha}, seed={s})",
                    "params": {
                        "dataset": "cifar100",
                        "alpha": alpha,
                        "seed": s,
                        "rounds": 4 if fast_mode else 40,
                        "train_subset": 2000 if fast_mode else 15000,
                        "data_dir": data_dir,
                    },
                })

    # Tier 3: 15-Client Personalization & Heterogeneity (CIFAR-100 & FEMNIST, 5 Regimes)
    if 3 in tiers:
        methods = ["topo", "topo_legacy", "fedavg", "fedprox", "scaffold", "ditto", "fedrep", "multikrum"]
        regimes = ["iid", "mild", "moderate", "severe", "extreme"]
        for dataset in ["cifar100", "femnist"]:
            num_rounds = (3 if fast_mode else (50 if dataset == "cifar100" else 25))
            tr_sub = (1000 if fast_mode else (20000 if dataset == "cifar100" else 15000))
            te_sub = (500 if fast_mode else 3000)
            for s in seeds:
                for regime in regimes:
                    for method in methods:
                        tasks.append({
                            "task_id": f"tier3_{dataset}_{method}_{regime}_s{s}",
                            "tier": 3,
                            "kind": "engine_personalization",
                            "description": f"{dataset.upper()} {method} {regime} (seed={s}, R={num_rounds})",
                            "params": {
                                "dataset": dataset,
                                "method": method,
                                "regime": regime,
                                "seed": s,
                                "num_rounds": num_rounds,
                                "eval_interval": max(1, num_rounds // 5),
                                "train_subset": tr_sub,
                                "test_subset": te_sub,
                                "data_dir": data_dir,
                            },
                        })

    # Tier 4: CIFAR-100 Ablation & Cluster Valuation Suite
    if 4 in tiers:
        ablation_methods = ["topo_legacy", "topo_no_aclm", "topo_no_parent", "topo_k1", "topo_oracle_k3"]
        ablation_regimes = ["moderate", "severe", "extreme"]
        num_rounds = 3 if fast_mode else 50
        tr_sub = 1000 if fast_mode else 20000
        te_sub = 500 if fast_mode else 3000
        for s in seeds:
            for regime in ablation_regimes:
                for method in ablation_methods:
                    tasks.append({
                        "task_id": f"tier4_ablation_cifar100_{method}_{regime}_s{s}",
                        "tier": 4,
                        "kind": "engine_personalization",
                        "description": f"Ablation CIFAR-100 {method} {regime} (seed={s})",
                        "params": {
                            "dataset": "cifar100",
                            "method": method,
                            "regime": regime,
                            "seed": s,
                            "num_rounds": num_rounds,
                            "eval_interval": max(1, num_rounds // 5),
                            "train_subset": tr_sub,
                            "test_subset": te_sub,
                            "data_dir": data_dir,
                        },
                    })

    return tasks


def execute_worker_task(task_json_str: str, device: str, heartbeat_file: str):
    """Execute a single atomic task inside an isolated worker process."""
    os.environ["FEDHEP_HEARTBEAT_FILE"] = heartbeat_file
    if "OMP_NUM_THREADS" in os.environ:
        try:
            import torch
            torch.set_num_threads(max(1, int(os.environ["OMP_NUM_THREADS"])))
        except Exception:
            pass
    if os.environ.get("FEDHEP_SUITE") in ("resnet9", "paper_v4", "paper_v4_baselines"):
        import torch
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False
    task = json.loads(task_json_str)
    task_id = task["task_id"]
    kind = task["kind"]
    params = task["params"]

    # Emit initial startup heartbeat
    _atomic_write_json(heartbeat_file, {
        "pid": os.getpid(),
        "task_id": task_id,
        "phase": "initializing",
        "round": 0,
        "client_id": -1,
        "timestamp": time.time(),
    })

    if kind == "resnet9_job":
        from scripts.run_resnet9_benchmark import run_task
        run_task(params, device)
        return

    if kind == "resnet9_efficiency":
        from scripts.resnet9_efficiency_report import main as eff_main
        eff_main(device=device)
        return

    if kind == "paper_v4_group":
        from scripts.run_paper_v4_benchmark import run_task
        run_task(params, device)
        return

    if kind == "paper_hw_profile":
        from scripts.paper_v4_hw_profile import main as hw_v4_main
        hw_v4_main(device=device, fast=bool(params.get("fast", False)))
        return

    if kind == "script_hw_profile":
        from scripts.profile_hardware_efficiency import main as hw_main
        hw_main()
        return

    if kind == "script_mobilenet":
        from scripts.run_mobilenet_benchmark import run_mobilenet_benchmark
        out_file = os.path.join(TASKS_OUT_DIR, f"{task_id}.json")
        is_legacy = bool(params.get("legacy_hep", False))
        run_mobilenet_benchmark(
            num_clients=15,
            num_rounds=params["rounds"],
            batch_size=32,
            device=device,
            train_subset=params.get("train_subset"),
            data_dir=params.get("data_dir", "./data"),
            dataset=params.get("dataset", "cifar100"),
            seed=params.get("seed", 42),
            legacy_hep=is_legacy,
            output_path=out_file,
        )
        if params.get("seed", 42) == 42:
            target_name = "mobilenet_legacy_benchmark_results.json" if is_legacy else "mobilenet_benchmark_results.json"
            shutil.copy(out_file, os.path.join(_project_root, "outputs", target_name))
        return

    if kind == "script_scale50":
        cmd = [
            sys.executable,
            os.path.join(_project_root, "scripts", "run_scale_50clients.py"),
            "--dataset", str(params["dataset"]),
            "--alpha", str(params["alpha"]),
            "--seed", str(params["seed"]),
            "--rounds", str(params["rounds"]),
            "--train-subset", str(params["train_subset"]),
            "--data-dir", str(params.get("data_dir", "./data")),
            "--device", str(device),
        ]
        subprocess.run(cmd, check=True)
        return

    if kind == "engine_personalization":
        from src.baselines.experiment_configs import create_personalization_config
        from src.baselines.factory import build_baseline_engine
        from src.utils.random import set_seed

        dataset = params["dataset"]
        method = params["method"]
        regime = params["regime"]
        seed = int(params["seed"])
        set_seed(seed)
        local_lr = 0.02 if dataset == "femnist" else 0.05

        task_out_dir = os.path.join(TASKS_OUT_DIR, task_id)
        cfg = create_personalization_config(
            method_id=method,
            regime_id=regime,
            base_defaults={
                "dataset": dataset,
                "model_name": "resnet9",
                "num_clients": 15,
                "local_lr": local_lr,
                "local_steps": 3,
                "num_rounds": int(params["num_rounds"]),
                "eval_interval": int(params["eval_interval"]),
                "train_subset": params.get("train_subset"),
                "test_subset": params.get("test_subset"),
                "data_dir": params.get("data_dir", "./data"),
            },
            output_dir=task_out_dir,
        )
        cfg.experiment_name = task_id
        cfg.env.seed = seed

        _, _, engine = build_baseline_engine(config=cfg, method_id=method, device=device)
        engine.run()

        # Extract final summary metrics to a compact JSON file for fast aggregation
        history = engine.metrics.history
        final_eval = next((r for r in reversed(history) if r.get("evaluated", True)), history[-1] if history else {})
        summary = {
            "task_id": task_id,
            "dataset": dataset,
            "method": method,
            "regime": regime,
            "seed": seed,
            "num_rounds": int(params["num_rounds"]),
            "test_accuracy": float(final_eval.get("test_accuracy", 0.0)),
            "ensemble_test_accuracy": float(final_eval.get("ensemble_test_accuracy", final_eval.get("test_accuracy", 0.0))),
            "bottom10_fairness": float(final_eval.get("bottom10_fairness", 0.0)),
            "completed_at": _utc_now(),
        }
        _atomic_write_json(os.path.join(TASKS_OUT_DIR, f"{task_id}_summary.json"), summary)
        return

    raise ValueError(f"Unknown task kind: {kind}")


def run_pre_flight(data_dir: str, requested_gpus: Optional[int] = None) -> int:
    """Run a 60-second pre-flight verification across all detected GPUs before user leaves."""
    print("=" * 72)
    print("  FedHEP 4x RTX 5090 Unattended Suite — Pre-Flight Verification")
    print("=" * 72)
    t0 = time.time()
    import torch
    slots = detect_gpu_slots(requested_gpus)
    print(f"[1/4] Hardware Check: PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    for idx, slot in enumerate(slots):
        if slot.startswith("cuda:"):
            dev_idx = int(slot.split(":")[1])
            props = torch.cuda.get_device_properties(dev_idx)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"      Slot {idx}: {slot} -> {props.name} ({vram_gb:.1f} GB VRAM)")
        else:
            print(f"      Slot {idx}: {slot} (CPU fallback)")

    # Check disk space
    os.makedirs(RUN_DIR, exist_ok=True)
    disk_stat = shutil.disk_usage(RUN_DIR)
    free_gb = disk_stat.free / (1024 ** 3)
    print(f"[2/4] Disk Check: {free_gb:.1f} GB free in {RUN_DIR}")
    if free_gb < 2.0:
        print("ERROR: Less than 2.0 GB free disk space. Aborting pre-flight.")
        return 1

    # Check dataset availability
    print(f"[3/4] Dataset Check ({data_dir}): loading CIFAR-100 subset...")
    from src.data.dataset import get_cifar100
    tr, te = get_cifar100(data_dir=data_dir, train_subset=256, test_subset=128, seed=42)
    print(f"      CIFAR-100 ready ({len(tr)} train, {len(te)} test subset verified).")

    # Spawn a 1-round FedHEP smoke test on each slot in parallel
    print(f"[4/4] Parallel Worker & Heartbeat Check across {len(slots)} slot(s)...")
    os.makedirs(HEARTBEAT_DIR, exist_ok=True)
    procs = []
    for idx, slot in enumerate(slots):
        hb_file = os.path.join(HEARTBEAT_DIR, f"preflight_slot{idx}.json")
        if os.path.exists(hb_file):
            os.remove(hb_file)
        smoke_task = {
            "task_id": f"preflight_slot{idx}",
            "tier": 0,
            "kind": "engine_personalization",
            "params": {
                "dataset": "cifar100",
                "method": "topo",
                "regime": "moderate",
                "seed": 42,
                "num_rounds": 1,
                "eval_interval": 1,
                "train_subset": 150,
                "test_subset": 60,
                "data_dir": data_dir,
            },
        }
        env = os.environ.copy()
        if len(slots) > 1:
            cpu_threads = str(max(1, min(2, (os.cpu_count() or 4) // len(slots))))
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env.setdefault(k, cpu_threads)
        if slot.startswith("cuda:"):
            env["CUDA_VISIBLE_DEVICES"] = slot.split(":")[1]
            worker_dev = "cuda:0"
        else:
            worker_dev = "cpu"
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker-task", json.dumps(smoke_task),
            "--worker-device", worker_dev,
            "--worker-heartbeat", hb_file,
        ]
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        procs.append((idx, slot, p, hb_file))

    failed = False
    for idx, slot, p, hb_file in procs:
        out, _ = p.communicate(timeout=180)
        if p.returncode != 0 or not os.path.exists(hb_file):
            print(f"      [FAIL] Slot {idx} ({slot}) exited with code {p.returncode}:\n{out}")
            failed = True
        else:
            hb_data = json.load(open(hb_file))
            print(f"      [PASS] Slot {idx} ({slot}) completed 1 round & emitted heartbeat (round={hb_data.get('round')}).")
        # Clean up preflight output
        shutil.rmtree(os.path.join(TASKS_OUT_DIR, f"preflight_slot{idx}"), ignore_errors=True)
        summary_f = os.path.join(TASKS_OUT_DIR, f"preflight_slot{idx}_summary.json")
        if os.path.exists(summary_f):
            os.remove(summary_f)

    if failed:
        print("=" * 72)
        print("  PRE-FLIGHT FAILED. Please inspect the error output above.")
        print("=" * 72)
        return 1

    elapsed = time.time() - t0
    print("=" * 72)
    print(f"  PRE-FLIGHT PASSED in {elapsed:.1f}s! All {len(slots)} slot(s) verified.")
    print("=" * 72)
    return 0


def generate_summary_and_bundle(state_db: Dict[str, Any]):
    """Aggregate all completed task summaries into SUMMARY_REPORT.md and bundle pickup archive."""
    os.makedirs(RUN_DIR, exist_ok=True)
    suite = os.environ.get("FEDHEP_SUITE")

    # Merge any completed scale50 runs (skip for isolated ResNet-9 / Paper v4 suite runs)
    if suite not in ("resnet9", "paper_v4", "paper_v4_baselines"):
        try:
            from scripts.run_scale_50clients import merge as merge_scale50
            if glob.glob(os.path.join(_project_root, "outputs", "scale50", "seed*_alpha*.json")):
                merge_scale50()
        except Exception:
            pass

    if suite in ("paper_v4", "paper_v4_baselines"):
        try:
            from scripts.aggregate_paper_v4_results import main as agg_paper_v4
            agg_paper_v4()
        except Exception as e:
            print(f"[warn] {suite} aggregation skipped: {e}", flush=True)
    else:
        try:
            from scripts.aggregate_resnet9_results import main as agg_resnet9
            agg_resnet9()
        except Exception:
            pass

    # Aggregate personalization/ablation summaries
    summaries = []
    for path in sorted(glob.glob(os.path.join(TASKS_OUT_DIR, "*_summary.json"))):
        try:
            summaries.append(json.load(open(path)))
        except Exception:
            pass

    lines = [
        "# FedHEP 4x RTX 5090 Unattended Suite — Summary Report",
        "",
        f"- **Generated At (UTC)**: `{_utc_now()}`",
        f"- **Suite Status**: `{state_db.get('suite_status', 'UNKNOWN')}`",
        f"- **Elapsed Wall-Clock Time**: `{state_db.get('elapsed_hours', 0.0):.2f} hours`",
        "",
        "## 1. Task Queue Breakdown",
        "",
    ]
    tasks = state_db.get("tasks", {})
    counts: Dict[str, int] = {}
    for t in tasks.values():
        st = t.get("status", "PENDING")
        counts[st] = counts.get(st, 0) + 1
    for st in ["COMPLETED", "RUNNING", "PAUSED_CHECKPOINTED", "PENDING", "FAILED"]:
        if st in counts:
            lines.append(f"- **{st}**: {counts[st]}")

    if summaries:
        lines.extend([
            "",
            "## 2. Personalization & Ablation Results (Mean ± Std across Seeds)",
            "",
            "| Dataset | Method | Regime | Personalized Acc (%) | Bottom-10% Fairness (%) | Seeds |",
            "| :--- | :--- | :--- | :---: | :---: | :---: |",
        ])
        grouped: Dict[tuple, List[Dict[str, Any]]] = {}
        for s in summaries:
            key = (s["dataset"], s["method"], s["regime"])
            grouped.setdefault(key, []).append(s)
        for (ds, m, reg), rows in sorted(grouped.items()):
            import numpy as np
            accs = np.array([r["ensemble_test_accuracy"] for r in rows])
            b10s = np.array([r["bottom10_fairness"] for r in rows])
            lines.append(
                f"| `{ds}` | `{m}` | `{reg}` | {accs.mean():.2f} ± {accs.std():.2f} | "
                f"{b10s.mean():.2f} ± {b10s.std():.2f} | {len(rows)} |"
            )

    with open(SUMMARY_MD_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")

    if os.path.abspath(RUN_DIR).startswith("/tmp"):
        return

    # Create pickup archive
    os.makedirs(os.path.dirname(PICKUP_ARCHIVE_PATH), exist_ok=True)
    with tarfile.open(PICKUP_ARCHIVE_PATH, "w:gz") as tar:
        if os.path.exists(RUN_DIR):
            arc = f"{suite}_run" if suite in ("paper_v4", "paper_v4_baselines") else "5090_run"
            tar.add(RUN_DIR, arcname=arc)
        if suite in ("paper_v4", "paper_v4_baselines"):
            extra_files = [os.environ.get("FEDHEP_OUT_ROOT", "")]
        else:
            extra_files = [
                os.path.join(_project_root, "outputs", "resnet9_suite"),
                os.environ.get("FEDHEP_OUT_ROOT", ""),
                os.path.join(_project_root, "outputs", "mobilenet_benchmark_results.json"),
                os.path.join(_project_root, "outputs", "scale_50clients_results.json"),
                os.path.join(_project_root, "outputs", "hardware_profiling"),
            ]
        for extra_file in dict.fromkeys(p for p in extra_files if p):
            if os.path.exists(extra_file):
                tar.add(extra_file, arcname=os.path.basename(extra_file))


def print_status():
    """Display human-readable status dashboard from state_db.json and live heartbeats."""
    if not os.path.exists(STATE_DB_PATH):
        print(f"No state database found at {STATE_DB_PATH}. Has the job been launched?")
        return
    db = json.load(open(STATE_DB_PATH))
    pid = db.get("orchestrator_pid")
    alive = False
    if pid:
        try:
            os.kill(int(pid), 0)
            alive = True
        except OSError:
            alive = False

    print("=" * 75)
    print(f"  FedHEP Parallel Suite Status | Orchestrator PID: {pid} ({'ALIVE' if alive else 'STOPPED'})")
    print(f"  Suite State: {db.get('suite_status')} | Elapsed: {db.get('elapsed_hours', 0.0):.2f}h / {db.get('max_wall_hours', 2.0):.2f}h")
    print("=" * 75)

    tasks = db.get("tasks", {})
    by_status: Dict[str, List[Dict[str, Any]]] = {}
    for t in tasks.values():
        by_status.setdefault(t["status"], []).append(t)

    for st in ["COMPLETED", "RUNNING", "PAUSED_CHECKPOINTED", "PENDING", "FAILED"]:
        print(f"  {st:<22}: {len(by_status.get(st, []))} task(s)")

    running = by_status.get("RUNNING", [])
    if running:
        print("\nActive GPU Workers (Live Heartbeats):")
        now = time.time()
        for t in running:
            tid = t["task_id"]
            hb_path = os.path.join(HEARTBEAT_DIR, f"{tid}.json")
            hb_info = "waiting for first heartbeat..."
            if os.path.exists(hb_path):
                try:
                    hb = json.load(open(hb_path))
                    age = now - float(hb.get("timestamp", now))
                    hb_info = f"round={hb.get('round')} client={hb.get('client_id', -1)} (heartbeat {age:.1f}s ago)"
                except Exception:
                    pass
            print(f"  - [{t.get('slot', 'gpu')}] {tid}: {hb_info}")
    print("=" * 75)


def stop_suite():
    """Gracefully stop running orchestrator via SIGTERM."""
    if not os.path.exists(PID_FILE):
        print("No running orchestrator PID file found.")
        return
    pid = int(open(PID_FILE).read().strip())
    try:
        os.kill(pid, signal.SIGTERM)
        print(f"Sent SIGTERM to orchestrator PID {pid}. Waiting for graceful checkpoint & archive...")
        for _ in range(30):
            time.sleep(1.0)
            try:
                os.kill(pid, 0)
            except OSError:
                print(f"Orchestrator stopped cleanly. Pickup archive ready at: {PICKUP_ARCHIVE_PATH}")
                return
    except OSError:
        print(f"Orchestrator PID {pid} is already stopped.")


def run_orchestrator(args):
    os.makedirs(RUN_DIR, exist_ok=True)
    os.makedirs(HEARTBEAT_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(TASKS_OUT_DIR, exist_ok=True)

    with open(PID_FILE, "w") as f:
        f.write(str(os.getpid()))

    tiers = [int(x.strip()) for x in args.tiers.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    catalog = build_task_catalog(
        data_dir=args.data_dir,
        seeds=seeds,
        tiers=tiers,
        fast_mode=args.fast_smoke,
    )

    # Load or initialize state_db.json
    if os.path.exists(STATE_DB_PATH) and not args.fresh:
        state_db = json.load(open(STATE_DB_PATH))
    else:
        state_db = {
            "created_at": _utc_now(),
            "suite_status": "RUNNING",
            "max_wall_hours": args.max_wall_hours,
            "elapsed_hours": 0.0,
            "tasks": {},
        }

    state_db["orchestrator_pid"] = os.getpid()
    state_db["suite_status"] = "RUNNING"
    state_db["max_wall_hours"] = args.max_wall_hours

    for item in catalog:
        tid = item["task_id"]
        if tid not in state_db["tasks"]:
            state_db["tasks"][tid] = {
                **item,
                "status": "PENDING",
                "attempts": 0,
                "slot": None,
                "started_at": None,
                "completed_at": None,
                "error": None,
            }
        else:
            # Recover interrupted RUNNING or PAUSED_CHECKPOINTED tasks
            prev_st = state_db["tasks"][tid]["status"]
            if prev_st in ("RUNNING", "PAUSED_CHECKPOINTED"):
                state_db["tasks"][tid]["status"] = "PENDING"
            elif prev_st == "FAILED" and args.retry_failed:
                state_db["tasks"][tid]["status"] = "PENDING"
                state_db["tasks"][tid]["attempts"] = 0

    _atomic_write_json(STATE_DB_PATH, state_db)

    slots = detect_gpu_slots(args.gpus, getattr(args, "workers_per_gpu", 1))
    active_workers: Dict[int, Dict[str, Any]] = {}  # slot_idx -> {proc, task_id, log_fh, hb_file, start_time, solo}
    stop_requested = False

    def _handle_signal(signum, _frame):
        nonlocal stop_requested
        print(f"\n[orchestrator] Received signal {signum}. Initiating graceful stop & checkpoint preservation...", flush=True)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGHUP, _handle_signal)

    start_wall = time.time()
    max_wall_sec = args.max_wall_hours * 3600.0
    print(f"[orchestrator] Started PID {os.getpid()} across {len(slots)} slot(s): {slots}", flush=True)
    print(f"[orchestrator] Stall timeout: {args.stall_timeout_sec}s (Progress-Aware) | Global wall cap: {args.max_wall_hours:.2f}h", flush=True)

    while True:
        now = time.time()
        elapsed_sec = now - start_wall
        state_db["elapsed_hours"] = round(elapsed_sec / 3600.0, 4)

        if elapsed_sec >= max_wall_sec and not stop_requested:
            print(f"[orchestrator] Global wall-clock cap ({args.max_wall_hours}h) reached. Pausing active tasks safely...", flush=True)
            stop_requested = True

        # 1. Inspect active workers
        for slot_idx in list(active_workers.keys()):
            w = active_workers[slot_idx]
            proc: subprocess.Popen = w["proc"]
            tid = w["task_id"]
            t_entry = state_db["tasks"][tid]
            hb_file = w["hb_file"]

            ret = proc.poll()
            if ret is not None:
                w["log_fh"].close()
                del active_workers[slot_idx]
                if ret == 0:
                    t_entry["status"] = "COMPLETED"
                    t_entry["completed_at"] = _utc_now()
                    print(f"[orchestrator] [DONE] {tid} on {slots[slot_idx]} ({now - w['start_time']:.1f}s)", flush=True)
                elif stop_requested:
                    t_entry["status"] = "PAUSED_CHECKPOINTED"
                    print(f"[orchestrator] [PAUSED] {tid} checkpointed for resume.", flush=True)
                else:
                    log_path = os.path.join(LOGS_DIR, f"{tid}.log")
                    tail_str = ""
                    if os.path.exists(log_path):
                        try:
                            with open(log_path, "r") as lf:
                                tail_lines = lf.readlines()[-15:]
                            tail_str = "\n      | " + "      | ".join(tail_lines).rstrip()
                        except Exception:
                            pass
                    if t_entry["attempts"] <= args.max_retries:
                        t_entry["status"] = "PENDING"
                        t_entry["error"] = f"Exited with code {ret}; queued for retry"
                        print(f"[orchestrator] [RETRY] {tid} exited with code {ret}; retrying from last round checkpoint.{tail_str}", flush=True)
                    else:
                        t_entry["status"] = "FAILED"
                        t_entry["error"] = f"Exited with code {ret} after {t_entry['attempts']} attempts"
                        print(f"[orchestrator] [FAIL] {tid} failed permanently (code {ret}).{tail_str}", flush=True)
                _atomic_write_json(STATE_DB_PATH, state_db)
                continue

            # Progress-Aware Heartbeat Watchdog check
            last_hb_ts = w["start_time"]
            if os.path.exists(hb_file):
                try:
                    hb_data = json.load(open(hb_file))
                    last_hb_ts = float(hb_data.get("timestamp", last_hb_ts))
                except Exception:
                    pass
            stall_age = now - last_hb_ts
            if stall_age > args.stall_timeout_sec:
                print(
                    f"[orchestrator] [WATCHDOG] {tid} on {slots[slot_idx]} emitted no heartbeat for "
                    f"{stall_age:.1f}s (> {args.stall_timeout_sec}s). Terminating process group...",
                    flush=True,
                )
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait()
                w["log_fh"].close()
                del active_workers[slot_idx]
                if t_entry["attempts"] <= args.max_retries:
                    t_entry["status"] = "PENDING"
                    t_entry["error"] = f"Watchdog stall ({stall_age:.0f}s); retrying from round checkpoint"
                else:
                    t_entry["status"] = "FAILED"
                    t_entry["error"] = f"Watchdog stall ({stall_age:.0f}s) after max retries"
                _atomic_write_json(STATE_DB_PATH, state_db)

        # 2. Handle graceful stop if requested
        if stop_requested:
            for slot_idx, w in list(active_workers.items()):
                proc = w["proc"]
                tid = w["task_id"]
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except OSError:
                    proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                w["log_fh"].close()
                state_db["tasks"][tid]["status"] = "PAUSED_CHECKPOINTED"
                del active_workers[slot_idx]
            state_db["suite_status"] = "PAUSED_CHECKPOINTED"
            _atomic_write_json(STATE_DB_PATH, state_db)
            break

        # 3. Assign pending tasks to free GPU slots (with solo barrier for efficiency profiling)
        pending_tasks = [
            t for t in catalog
            if state_db["tasks"][t["task_id"]]["status"] == "PENDING"
        ]
        if not pending_tasks and not active_workers:
            state_db["suite_status"] = "COMPLETED"
            _atomic_write_json(STATE_DB_PATH, state_db)
            break

        SOLO_KINDS = {"resnet9_efficiency", "paper_hw_profile", "script_hw_profile"}
        running_solo = any(w.get("solo", False) for w in active_workers.values())
        non_solo_pending = [t for t in pending_tasks if t.get("kind") not in SOLO_KINDS]
        solo_pending = [t for t in pending_tasks if t.get("kind") in SOLO_KINDS]

        for slot_idx, slot_dev in enumerate(slots):
            if slot_idx in active_workers or running_solo:
                continue
            if non_solo_pending:
                next_task = non_solo_pending.pop(0)
                is_solo = False
            elif solo_pending and not active_workers:
                next_task = solo_pending.pop(0)
                is_solo = True
                running_solo = True
            else:
                continue
            tid = next_task["task_id"]
            t_entry = state_db["tasks"][tid]
            t_entry["status"] = "RUNNING"
            t_entry["attempts"] += 1
            t_entry["slot"] = slot_dev
            t_entry["started_at"] = _utc_now()

            hb_file = os.path.join(HEARTBEAT_DIR, f"{tid}.json")
            _atomic_write_json(hb_file, {
                "pid": 0,
                "task_id": tid,
                "phase": "spawning",
                "round": 0,
                "client_id": -1,
                "timestamp": time.time(),
            })
            log_path = os.path.join(LOGS_DIR, f"{tid}.log")
            log_fh = open(log_path, "a")

            env = os.environ.copy()
            if len(slots) > 1:
                cpu_threads = str(max(1, min(2, (os.cpu_count() or 4) // len(slots))))
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    env.setdefault(k, cpu_threads)
            if slot_dev.startswith("cuda:"):
                env["CUDA_VISIBLE_DEVICES"] = slot_dev.split(":")[1]
                worker_device = "cuda:0"
            else:
                worker_device = "cpu"

            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--worker-task", json.dumps(next_task),
                "--worker-device", worker_device,
                "--worker-heartbeat", hb_file,
            ]
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
            )
            active_workers[slot_idx] = {
                "proc": proc,
                "task_id": tid,
                "log_fh": log_fh,
                "hb_file": hb_file,
                "start_time": time.time(),
                "solo": is_solo,
            }
            print(f"[orchestrator] [START] {tid} -> {slot_dev} (attempt {t_entry['attempts']})", flush=True)
            _atomic_write_json(STATE_DB_PATH, state_db)

        time.sleep(2.0)

    print("[orchestrator] Generating summary report and pickup archive...", flush=True)
    generate_summary_and_bundle(state_db)
    if os.path.exists(PID_FILE):
        os.remove(PID_FILE)
    print(f"[orchestrator] Suite finished with status {state_db['suite_status']}. Pickup archive: {PICKUP_ARCHIVE_PATH}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Unattended 4x RTX 5090 Parallel Experiment Orchestrator")
    parser.add_argument("--gpus", type=int, default=None, help="Number of GPUs to use (default: all detected)")
    parser.add_argument("--workers-per-gpu", type=int, default=1, help="Concurrent worker processes per GPU (e.g., 4 for A100)")
    parser.add_argument("--data-dir", type=str, default="./data", help="Dataset directory")
    parser.add_argument("--tiers", type=str, default="1,2,3,4", help="Comma-separated priority tiers to run")
    parser.add_argument("--seeds", type=str, default="42,123,7", help="Comma-separated random seeds")
    parser.add_argument("--stall-timeout-sec", type=float, default=180.0, help="Seconds without heartbeat progress before watchdog restarts worker")
    parser.add_argument("--max-wall-hours", type=float, default=2.0, help="Global wall-clock limit in hours before graceful checkpoint pause")
    parser.add_argument("--max-retries", type=int, default=1, help="Number of automatic retries per task on crash/stall")
    parser.add_argument("--pre-flight", action="store_true", help="Run 60s pre-flight verification across all GPUs and exit")
    parser.add_argument("--status", action="store_true", help="Print live status dashboard and exit")
    parser.add_argument("--stop", action="store_true", help="Gracefully stop running orchestrator, checkpoint active rounds, and bundle results")
    parser.add_argument("--retry-failed", action="store_true", help="Reset FAILED tasks to PENDING on resume")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing state_db.json and start fresh")
    parser.add_argument("--fast-smoke", action="store_true", help="Fast smoke test mode (reduced rounds/subsets)")

    # Internal worker arguments
    parser.add_argument("--worker-task", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-device", type=str, default="cpu", help=argparse.SUPPRESS)
    parser.add_argument("--worker-heartbeat", type=str, default="", help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args.worker_task is not None:
        execute_worker_task(args.worker_task, args.worker_device, args.worker_heartbeat)
        return

    if args.status:
        print_status()
        return

    if args.stop:
        stop_suite()
        return

    if args.pre_flight:
        sys.exit(run_pre_flight(args.data_dir, args.gpus))

    run_orchestrator(args)


if __name__ == "__main__":
    main()
