#!/usr/bin/env python3
"""Fast L4/A100/CPU screening runner for FedHEP v5 optimization levers.

Runs `topo_v4` alongside candidate v5/v5.1 levers across one or more seeds
in strict IEEE fp32 (`E=3`, `B=32`, Matched Open-Set) into an isolated
`--out-root` (default: `outputs/hep_v5_screen`).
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

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

DEFAULT_SCREEN_METHODS = (
    "topo_v4,"
    "topo_v4_bal_root,"
    "topo_v4_rs_root,"
    "topo_v4_detach_local,"
    "topo_v4_feat_adapter,"
    "topo_v4_post_cal,"
    "topo_v5,"
    "topo_v5_rs,"
    "topo_v5_cal"
)
REGIME_ORDER = ("iid", "mild", "moderate", "severe", "extreme")
REGIME_LABELS = {
    "iid": "IID (inf)",
    "mild": "Mild (1.0)",
    "moderate": "Mod (0.5)",
    "severe": "Sev (0.1)",
    "extreme": "Ext (0.05)",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: str, text: str):
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=parent, delete=False, prefix=f".{os.path.basename(path)}.", suffix=".tmp"
        ) as f:
            tmp_path = f.name
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except OSError:
        with open(path, "w") as f:
            f.write(text)


def _atomic_write_json(path: str, payload: Dict[str, Any]):
    _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def resolve_devices_and_workers(
    gpus: str = "auto",
    workers_per_gpu: str = "auto",
) -> Tuple[List[str], int, str]:
    """Detect available GPUs and resolve (device_list, workers_per_gpu, hw_desc)."""
    has_cuda = torch.cuda.is_available()
    if not has_cuda:
        raw = str(workers_per_gpu).strip().lower()
        wpg = 1 if raw == "auto" else max(1, int(raw))
        return ["cpu"], wpg, "cpu"

    n_cuda = max(1, torch.cuda.device_count())
    g_raw = str(gpus).strip().lower()
    num_gpus = n_cuda if g_raw == "auto" else min(n_cuda, max(1, int(g_raw)))
    devices = [f"cuda:{i}" for i in range(num_gpus)]

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    hw_desc = (
        f"{num_gpus}x {gpu_name} ({vram_gb:.1f} GB)"
        if num_gpus > 1
        else f"{gpu_name} ({vram_gb:.1f} GB)"
    )

    raw = str(workers_per_gpu).strip().lower()
    if raw == "auto":
        if vram_gb < 20.0:
            wpg = 1
        elif "a100" in gpu_name.lower() and vram_gb >= 70.0:
            wpg = 6
        elif "a100" in gpu_name.lower() or vram_gb >= 36.0:
            wpg = 4
        else:
            wpg = 2
    else:
        wpg = max(1, int(raw))
    return devices, wpg, hw_desc


def resolve_device_and_workers(workers_per_gpu: str) -> Tuple[str, int, str]:
    """Backwards-compatible single-device resolver."""
    devices, wpg, hw_desc = resolve_devices_and_workers(gpus="1", workers_per_gpu=workers_per_gpu)
    return devices[0], wpg, hw_desc


def build_screen_tasks(
    dataset: str,
    regimes: List[str],
    seed: int,
    methods: List[str],
    data_dir: str,
    fast_smoke: bool = False,
    seeds: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    ds = dataset.strip().lower()
    seed_list = [int(s) for s in seeds] if seeds else [int(seed)]
    if fast_smoke:
        return [
            {
                "track": 1,
                "tag": f"v5_screen_{ds}_moderate_s{s}",
                "dataset": ds,
                "model_name": "resnet9",
                "regime": "moderate",
                "seed": int(s),
                "num_clients": 6,
                "local_lr": 0.02 if ds == "femnist" else 0.05,
                "local_steps": 3,
                "batch_size": 32,
                "rounds": 2,
                "train_subset": 240,
                "test_subset": 120,
                "data_dir": data_dir,
                "methods": list(methods),
            }
            for s in seed_list
        ]

    train_sub = 15000 if ds == "femnist" else 10000
    lr = 0.02 if ds == "femnist" else 0.05
    tasks = []
    for s in seed_list:
        for reg in regimes:
            tasks.append(
                {
                    "track": 1,
                    "tag": f"v5_screen_{ds}_{reg}_s{s}",
                    "dataset": ds,
                    "model_name": "resnet9",
                    "regime": reg,
                    "seed": int(s),
                    "num_clients": 15,
                    "local_lr": lr,
                    "local_steps": 3,
                    "batch_size": 32,
                    "rounds": 25,
                    "train_subset": train_sub,
                    "test_subset": 3000,
                    "data_dir": data_dir,
                    "methods": list(methods),
                }
            )
    return tasks


def _execute_screen_task(item: Tuple[Dict[str, Any], str, str, bool, int, Optional[float]]) -> Dict[str, Any]:
    params, out_root, device, force, threads_per_worker, deadline_ts = item
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

    tag = params["tag"]
    started_at = _utc_now()
    if deadline_ts is not None and time.time() >= deadline_ts:
        return {
            "tag": tag,
            "regime": params["regime"],
            "seed": params["seed"],
            "device": device,
            "status": "SKIPPED_WALL_LIMIT",
            "started_at": started_at,
            "completed_at": _utc_now(),
            "elapsed_seconds": 0.0,
            "out_path": None,
            "error": None,
        }

    os.environ["FEDHEP_OUT_ROOT"] = out_root
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    os.environ["MKL_NUM_THREADS"] = str(threads_per_worker)
    try:
        torch.set_num_threads(max(1, int(threads_per_worker)))
    except Exception:
        pass

    from scripts.run_paper_v4_benchmark import run_task

    t0 = time.perf_counter()
    try:
        out_path = run_task(params, device=device, force=force)
        return {
            "tag": tag,
            "regime": params["regime"],
            "seed": params["seed"],
            "device": device,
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
            "device": device,
            "status": "FAILED",
            "started_at": started_at,
            "completed_at": _utc_now(),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "out_path": None,
            "error": repr(exc),
        }


def _multi_gpu_worker_loop(
    worker_device: str,
    out_root_abs: str,
    force: bool,
    threads_per_worker: int,
    deadline_ts: Optional[float],
    task_queue: Any,
    result_queue: Any,
):
    """Worker process pinned to one GPU, dynamically pulling tasks from task_queue."""
    while True:
        params = task_queue.get()
        if params is None:
            break
        res = _execute_screen_task(
            (params, out_root_abs, worker_device, force, threads_per_worker, deadline_ts)
        )
        result_queue.put(res)


def _resolve_baselines_jobs_dir(baselines_dir: Optional[str]) -> Optional[str]:
    if not baselines_dir or not os.path.isdir(baselines_dir):
        return None
    nested = os.path.join(baselines_dir, "jobs")
    return nested if os.path.isdir(nested) else baselines_dir


def summarize_screen(
    out_root: str,
    dataset: str,
    seed: int = 42,
    baselines_dir: Optional[str] = None,
    method_order: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    generate_plots: bool = True,
) -> str:
    """Summarize single- or multi-seed screening results into markdown & JSON tables."""
    seed_list = [int(s) for s in seeds] if seeds else [int(seed)]
    jobs_dir = os.path.join(out_root, "jobs")
    rows: Dict[Tuple[int, str, str], Dict[str, Any]] = {}
    present_regs: List[str] = []

    for reg in REGIME_ORDER:
        reg_has_data = False
        for s in seed_list:
            jpath = os.path.join(jobs_dir, f"v5_screen_{dataset}_{reg}_s{s}.json")
            if not os.path.isfile(jpath):
                continue
            data = json.load(open(jpath))
            methods = data.get("methods", {})
            if methods:
                reg_has_data = True
                for mid, entry in methods.items():
                    rows[(s, reg, mid)] = entry
        if reg_has_data:
            present_regs.append(reg)

    if not present_regs:
        present_regs = list(REGIME_ORDER)

    b_jobs = _resolve_baselines_jobs_dir(baselines_dir)
    prefix = "t1a_femnist" if dataset == "femnist" else "t1b_cifar100"
    baseline_anchors = ("fedbabu", "fedavg_ft", "fedrod", "ditto", "fedavg", "topo_v4")
    if b_jobs:
        for s in seed_list:
            for reg in present_regs:
                bpath = os.path.join(b_jobs, f"{prefix}_{reg}_s{s}.json")
                if os.path.isfile(bpath):
                    bdata = json.load(open(bpath)).get("methods", {})
                    for mid in baseline_anchors:
                        if mid in bdata and (s, reg, mid) not in rows:
                            rows[(s, reg, mid)] = bdata[mid]

    ordered = list(method_order or [])
    for mid in baseline_anchors:
        if any((s, r, mid) in rows for s in seed_list for r in present_regs) and mid not in ordered:
            ordered.append(mid)
    for _, _, mid in sorted(rows.keys()):
        if mid not in ordered:
            ordered.append(mid)

    from src.baselines.experiment_configs import METHODS
    method_by_id = {m["id"]: m for m in METHODS}
    seed_label = ",".join(str(s) for s in seed_list)

    md_lines = [
        f"# FedHEP v5 Lever Screening Results ({dataset.upper()}, ResNet-9, seeds={seed_label})\n",
        f"- **Output Root:** `{out_root}`",
        f"- **Read-Only Baselines:** `{b_jobs or 'none'}`\n",
    ]
    summary_payload: Dict[str, Any] = {
        "dataset": dataset,
        "seed": seed_list[0],
        "seeds": seed_list,
        "regimes": present_regs,
    }

    multi_seed = len(seed_list) > 1
    for proto, plabel in (("open", "Matched Open-Set (Primary)"), ("closed", "Matched Closed-Set (Secondary)")):
        md_lines.append(f"## {plabel}\n")
        header = "| Method | " + " | ".join(REGIME_LABELS.get(r, r) for r in present_regs) + " | Mean Acc | Mean B10 | Delta vs v4 | s/run |"
        sep = "| :--- | " + " | ".join([":-:"] * (len(present_regs) + 4)) + " |"
        md_lines.extend([header, sep])

        v4_seed_means = []
        for s in seed_list:
            s_vals = [
                float(rows[(s, r, "topo_v4")][proto]["mean"])
                for r in present_regs
                if (s, r, "topo_v4") in rows and proto in rows[(s, r, "topo_v4")]
            ]
            if s_vals:
                v4_seed_means.append(float(np.mean(s_vals)))
        v4_mean = float(np.mean(v4_seed_means)) if v4_seed_means else None
        proto_sum: Dict[str, Any] = {}

        for mid in ordered:
            if not any((s, r, mid) in rows for s in seed_list for r in present_regs):
                continue
            label = method_by_id[mid]["label"] if mid in method_by_id else mid
            cells, secs = [], []
            for reg in present_regs:
                reg_accs = [
                    float(rows[(s, reg, mid)][proto]["mean"])
                    for s in seed_list
                    if (s, reg, mid) in rows and proto in rows[(s, reg, mid)]
                ]
                reg_b10s = [
                    float(rows[(s, reg, mid)][proto]["bottom10"])
                    for s in seed_list
                    if (s, reg, mid) in rows and proto in rows[(s, reg, mid)]
                ]
                for s in seed_list:
                    entry = rows.get((s, reg, mid))
                    if entry and "seconds" in entry:
                        secs.append(float(entry["seconds"]))
                if reg_accs:
                    cells.append(f"{float(np.mean(reg_accs)):.2f} / {float(np.mean(reg_b10s)):.2f}")
                else:
                    cells.append("n/a")

            seed_accs, seed_b10s = [], []
            for s in seed_list:
                s_a = [
                    float(rows[(s, r, mid)][proto]["mean"])
                    for r in present_regs
                    if (s, r, mid) in rows and proto in rows[(s, r, mid)]
                ]
                s_b = [
                    float(rows[(s, r, mid)][proto]["bottom10"])
                    for r in present_regs
                    if (s, r, mid) in rows and proto in rows[(s, r, mid)]
                ]
                if s_a:
                    seed_accs.append(float(np.mean(s_a)))
                    seed_b10s.append(float(np.mean(s_b)))

            n_seeds_present = len(seed_accs)
            m_acc = round(float(np.mean(seed_accs)), 2) if seed_accs else None
            s_acc = round(float(np.std(seed_accs, ddof=0)), 2) if n_seeds_present > 1 else None
            m_b10 = round(float(np.mean(seed_b10s)), 2) if seed_b10s else None
            s_b10 = round(float(np.std(seed_b10s, ddof=0)), 2) if n_seeds_present > 1 else None
            m_sec = round(float(np.mean(secs)), 1) if secs else None

            delta_str = f"{m_acc - v4_mean:+.2f} pp" if (m_acc is not None and v4_mean is not None) else "n/a"
            if m_acc is None:
                m_str = "n/a"
            elif multi_seed and s_acc is not None:
                m_str = f"{m_acc:.2f}±{s_acc:.2f}%"
            elif multi_seed:
                m_str = f"{m_acc:.2f}% (1s)"
            else:
                m_str = f"{m_acc:.2f}%"

            if m_b10 is None:
                b_str = "n/a"
            elif multi_seed and s_b10 is not None:
                b_str = f"{m_b10:.2f}±{s_b10:.2f}%"
            elif multi_seed:
                b_str = f"{m_b10:.2f}% (1s)"
            else:
                b_str = f"{m_b10:.2f}%"

            s_str = f"{m_sec:.1f}" if m_sec is not None else "n/a"
            md_lines.append(f"| {label} | " + " | ".join(cells) + f" | {m_str} | {b_str} | {delta_str} | {s_str} |")
            proto_sum[mid] = {
                "mean_acc": m_acc,
                "std_acc": s_acc,
                "mean_b10": m_b10,
                "std_b10": s_b10,
                "num_seeds": n_seeds_present,
                "mean_seconds": m_sec,
            }
        md_lines.append("")
        summary_payload[proto] = proto_sum

    tables_dir = os.path.join(out_root, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    md_text = "\n".join(md_lines) + "\n"
    md_path = os.path.join(tables_dir, "V5_SCREEN_RESULTS.md")
    json_path = os.path.join(tables_dir, "v5_screen_summary.json")
    ds_md_path = os.path.join(tables_dir, f"V5_SCREEN_{dataset.upper()}.md")
    ds_json_path = os.path.join(tables_dir, f"v5_screen_{dataset.lower()}_summary.json")
    _atomic_write_text(md_path, md_text)
    _atomic_write_json(json_path, summary_payload)
    _atomic_write_text(ds_md_path, md_text)
    _atomic_write_json(ds_json_path, summary_payload)
    print(f"[v5_screen] Wrote {md_path} and {ds_md_path}", flush=True)
    if generate_plots:
        from src.experiments.v5_visualizer import generate_v5_visualizations
        generate_v5_visualizations(
            out_root=out_root,
            dataset=dataset,
            seeds=seed_list,
            baselines_dir=baselines_dir,
            method_order=method_order,
        )
    return md_path


def run_screen(
    out_root: str,
    dataset: str = "cifar100",
    regimes: Optional[List[str]] = None,
    seed: int = 42,
    seeds: Optional[List[int]] = None,
    methods: Optional[List[str]] = None,
    baselines_dir: Optional[str] = None,
    gpus: str = "auto",
    workers_per_gpu: str = "auto",
    data_dir: str = "./data",
    force: bool = False,
    fast_smoke: bool = False,
    generate_plots: bool = True,
    max_wall_hours: Optional[float] = None,
) -> Dict[str, Any]:
    reg_list = regimes or list(REGIME_ORDER)
    seed_list = [int(s) for s in seeds] if seeds else [int(seed)]
    method_list = methods or [m.strip() for m in DEFAULT_SCREEN_METHODS.split(",") if m.strip()]

    out_root_abs = os.path.abspath(out_root)
    os.makedirs(os.path.join(out_root_abs, "jobs"), exist_ok=True)
    os.makedirs(os.path.join(out_root_abs, "run"), exist_ok=True)
    os.makedirs(os.path.join(out_root_abs, "tables"), exist_ok=True)

    devices, wpg, hw_desc = resolve_devices_and_workers(gpus=gpus, workers_per_gpu=workers_per_gpu)
    tasks = build_screen_tasks(
        dataset=dataset,
        regimes=reg_list,
        seed=seed_list[0],
        seeds=seed_list,
        methods=method_list,
        data_dir=data_dir,
        fast_smoke=fast_smoke,
    )
    total_workers = min(len(devices) * wpg, max(1, len(tasks)))
    threads_per_worker = max(1, (os.cpu_count() or 2) // max(1, total_workers))
    deadline_ts = (time.time() + float(max_wall_hours) * 3600.0) if max_wall_hours else None

    print(
        f"[v5_screen] Host={hw_desc} | devices={devices} | wpg={wpg} | workers={total_workers} "
        f"| tasks={len(tasks)} | seeds={seed_list} | methods={len(method_list)} | out_root={out_root_abs}",
        flush=True,
    )

    state_path = os.path.join(out_root_abs, "run", "v5_screen_state.json")
    t0 = time.perf_counter()
    state: Dict[str, Any] = {
        "created_at": _utc_now(),
        "completed_at": None,
        "status": "RUNNING",
        "device": devices[0],
        "devices": devices,
        "hardware": hw_desc,
        "workers": total_workers,
        "workers_per_gpu": wpg,
        "dataset": dataset,
        "seed": seed_list[0],
        "seeds": seed_list,
        "out_root": out_root_abs,
        "tasks": {t["tag"]: {"tag": t["tag"], "regime": t["regime"], "seed": t["seed"], "status": "PENDING"} for t in tasks},
    }
    _atomic_write_json(state_path, state)

    if total_workers > 1:
        from src.data.dataset import get_cifar100, get_femnist
        if dataset.lower() == "femnist":
            get_femnist(data_dir=data_dir, train_subset=16, test_subset=16)
        else:
            get_cifar100(data_dir=data_dir, train_subset=16, test_subset=16)

    prev_out_root = os.environ.get("FEDHEP_OUT_ROOT")
    results: List[Dict[str, Any]] = []
    try:
        if total_workers <= 1:
            for t in tasks:
                res = _execute_screen_task(
                    (t, out_root_abs, devices[0], force, threads_per_worker, deadline_ts)
                )
                results.append(res)
                state["tasks"][res["tag"]].update(res)
                _atomic_write_json(state_path, state)
        else:
            ctx = mp.get_context("spawn")
            task_q = ctx.Queue()
            res_q = ctx.Queue()
            for t in tasks:
                task_q.put(t)
            for _ in range(total_workers):
                task_q.put(None)

            procs = []
            for w_idx in range(total_workers):
                dev = devices[w_idx % len(devices)]
                p = ctx.Process(
                    target=_multi_gpu_worker_loop,
                    args=(dev, out_root_abs, force, threads_per_worker, deadline_ts, task_q, res_q),
                )
                p.start()
                procs.append(p)

            for _ in range(len(tasks)):
                res = res_q.get()
                results.append(res)
                state["tasks"][res["tag"]].update(res)
                _atomic_write_json(state_path, state)
                print(
                    f"[v5_screen] {res['tag']} [{res.get('device', '?')}] -> {res['status']} ({res['elapsed_seconds']}s)",
                    flush=True,
                )

            for p in procs:
                p.join()
    finally:
        if prev_out_root is None:
            os.environ.pop("FEDHEP_OUT_ROOT", None)
        else:
            os.environ["FEDHEP_OUT_ROOT"] = prev_out_root

    failed = [r for r in results if r["status"] == "FAILED"]
    wall_skipped = [r for r in results if r["status"] == "SKIPPED_WALL_LIMIT"]
    if failed:
        state["status"] = "FAILED"
    elif wall_skipped:
        state["status"] = "PARTIAL_WALL_LIMIT"
    else:
        state["status"] = "COMPLETED"
    state["completed_at"] = _utc_now()
    state["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    _atomic_write_json(state_path, state)

    if failed:
        raise RuntimeError(f"v5 screen failed: {failed}")

    summarize_screen(
        out_root=out_root_abs,
        dataset=dataset,
        seed=seed_list[0],
        seeds=seed_list,
        baselines_dir=baselines_dir,
        method_order=method_list,
        generate_plots=generate_plots,
    )
    return state


def main():
    parser = argparse.ArgumentParser(description="Run FedHEP v5 lever screening suite.")
    parser.add_argument(
        "--out-root",
        default=os.path.join(_PROJECT_ROOT, "outputs", "hep_v5_screen"),
        help="Isolated output directory",
    )
    parser.add_argument("--dataset", default="cifar100", choices=["cifar100", "femnist"])
    parser.add_argument("--regimes", default="iid,mild,moderate,severe,extreme")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", default=None, help="Comma-separated seed list (overrides --seed)")
    parser.add_argument("--methods", default=DEFAULT_SCREEN_METHODS)
    parser.add_argument("--baselines-dir", default=None, help="Optional read-only baseline jobs dir")
    parser.add_argument("--gpus", default="auto", help="Number of GPUs to use or 'auto'")
    parser.add_argument("--workers-per-gpu", default="auto")
    parser.add_argument("--max-wall-hours", type=float, default=None, help="Optional soft wall-clock limit in hours")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fast-smoke", action="store_true")
    parser.add_argument("--no-plots", action="store_true", help="Skip plot generation")
    args = parser.parse_args()

    seed_list = (
        [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.seeds
        else [int(args.seed)]
    )

    run_screen(
        out_root=args.out_root,
        dataset=args.dataset,
        regimes=[r.strip() for r in args.regimes.split(",") if r.strip()],
        seed=seed_list[0],
        seeds=seed_list,
        methods=[m.strip() for m in args.methods.split(",") if m.strip()],
        baselines_dir=args.baselines_dir,
        gpus=args.gpus,
        workers_per_gpu=args.workers_per_gpu,
        data_dir=args.data_dir,
        force=args.force,
        fast_smoke=args.fast_smoke,
        generate_plots=not args.no_plots,
        max_wall_hours=args.max_wall_hours,
    )


if __name__ == "__main__":
    main()
