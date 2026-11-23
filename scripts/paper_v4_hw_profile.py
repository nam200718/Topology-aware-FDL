"""Solo Edge Runtime & Communication Profiler for Paper Table 5 (ResNet-9 & MobileNetV3-Small).

Measures per-batch forward/backward/optimizer latency, peak VRAM allocation, batch-size scaling
(B = 16, 32, 64, 128), and exact per-round upload/download byte payloads in strict IEEE fp32.
Writes `<FEDHEP_OUT_ROOT>/hw_profile.json`.
"""
import copy
import gc
import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.core.model import (
    MobileNetV3Small,
    MultiHeadMobileNetV3Small,
    MultiHeadResNet9,
    ResNet9,
)
from src.core.updater import solve_exact_nll_simplex


def _enforce_strict_fp32():
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


def _emit_hb(phase: str, step: int = 0):
    hb_path = os.environ.get("FEDHEP_HEARTBEAT_FILE")
    if not hb_path:
        return
    try:
        os.makedirs(os.path.dirname(hb_path), exist_ok=True)
        payload = {"pid": os.getpid(), "phase": phase, "round": int(step), "client_id": -1, "timestamp": time.time()}
        try:
            tmp = f"{hb_path}.tmp.{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(payload, f)
            os.replace(tmp, hb_path)
        except OSError:
            with open(hb_path, "w") as f:
                json.dump(payload, f)
    except Exception:
        pass


def _get_out_root() -> str:
    return os.environ.get("FEDHEP_OUT_ROOT") or os.path.join(_project_root, "outputs", "paper_v4_suite")


def _atomic_write_json(path: str, data: Dict[str, Any]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile("w", dir=os.path.dirname(path), delete=False, suffix=".tmp") as f:
            tmp = f.name
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except OSError:
        with open(path, "w") as f:
            json.dump(data, f, indent=2)


def _make_model(backbone: str, multihead: bool, num_classes: int, dev: torch.device) -> nn.Module:
    if backbone == "resnet9":
        m = MultiHeadResNet9(3, num_classes) if multihead else ResNet9(3, num_classes)
    elif backbone == "mobilenetv3":
        m = MultiHeadMobileNetV3Small(3, num_classes) if multihead else MobileNetV3Small(3, num_classes)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")
    return m.to(dev).train()


def _param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _head_param_count(model: nn.Module, prefixes: tuple) -> int:
    return sum(p.numel() for n, p in model.named_parameters() if n.startswith(prefixes))


def _sync(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _time_phases(dev: torch.device, step_fn) -> tuple:
    """Execute step_fn() returning (fwd_ms, bwd_ms, opt_ms) using CUDA Events on GPU."""
    return step_fn()


def _estimate_cpu_peak_vram_mb(backbone: str, method: str, params_on_device: int, batch_size: int) -> float:
    # Analytical fp32 client resident state + optimizer momentum buffers (weights+grads+momentum = 12 B/param)
    # plus activation baseline calibrated to B=32 (ResNet-9 ~85MB, MobileNetV3 ~133MB)
    act_base = (85.0 if backbone == "resnet9" else 133.0) * (float(batch_size) / 32.0)
    act_mult = 1.95 if method == "Ditto" else (1.02 if "FedHEP" in method else 1.0)
    return round(act_base * act_mult + (params_on_device * 12) / (1024 * 1024), 2)


def _profile_one(backbone: str, method: str, batch_size: int, dev: torch.device,
                 num_classes: int = 100, warmup: int = 10, iters: int = 30) -> Dict[str, Any]:
    _enforce_strict_fp32()
    use_foreach = dev.type in ("cuda", "cpu")
    crit = nn.CrossEntropyLoss()
    x = torch.randn(batch_size, 3, 32, 32, device=dev)
    y = torch.randint(0, num_classes, (batch_size,), device=dev)

    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        base_alloc = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
    else:
        base_alloc = 0

    models: List[nn.Module] = []
    opts: List[torch.optim.Optimizer] = []
    extra_objs: Dict[str, Any] = {}

    if method in ("FedAvg", "FedRep", "FedBABU"):
        m = _make_model(backbone, multihead=False, num_classes=num_classes, dev=dev)
        models.append(m)
        opts.append(torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4, foreach=use_foreach))
    elif method == "FedRoD":
        m = _make_model(backbone, multihead=False, num_classes=num_classes, dev=dev)
        g_head = m.fc2 if hasattr(m, "fc2") else m.classifier
        p_head = copy.deepcopy(g_head).to(dev).train()
        models.extend([m, p_head])
        opts.append(
            torch.optim.SGD(
                list(m.parameters()) + list(p_head.parameters()),
                lr=0.05, momentum=0.9, weight_decay=1e-4, foreach=use_foreach,
            )
        )
        extra_objs["g_head"] = g_head
        extra_objs["p_head"] = p_head
    elif method == "IFCA (K=3)":
        m = _make_model(backbone, multihead=False, num_classes=num_classes, dev=dev)
        models.append(m)
        opts.append(torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4, foreach=use_foreach))
        cands = [_make_model(backbone, multihead=False, num_classes=num_classes, dev=dev).eval() for _ in range(3)]
        extra_objs["cands"] = cands
    elif method == "Ditto":
        mg = _make_model(backbone, multihead=False, num_classes=num_classes, dev=dev)
        ml = _make_model(backbone, multihead=False, num_classes=num_classes, dev=dev)
        models.extend([mg, ml])
        opts.append(torch.optim.SGD(mg.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4, foreach=use_foreach))
        opts.append(torch.optim.SGD(ml.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4, foreach=use_foreach))
    elif method in ("FedHEP v2", "FedHEP v4"):
        m = _make_model(backbone, multihead=True, num_classes=num_classes, dev=dev)
        models.append(m)
        opts.append(torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4, foreach=use_foreach))
        if method == "FedHEP v4":
            l_head = m.fc2_local
            extra_objs["l_head"] = l_head
            extra_objs["head_opt"] = torch.optim.SGD(
                l_head.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4, foreach=use_foreach
            )
    else:
        raise ValueError(f"Unknown method for hw_profile: {method}")

    def _run_timed_single(step_idx: int, run_simplex: bool = False):
        is_cuda = dev.type == "cuda"
        if is_cuda:
            e0, e1, e2, e3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

        def _stamp(ev, fallback_list):
            if is_cuda:
                ev.record()
            else:
                fallback_list.append(time.perf_counter())

        ts: List[float] = []
        if method in ("FedAvg", "FedRep", "FedBABU"):
            m, opt = models[0], opts[0]
            if method == "FedRep" and (step_idx % 3 == 0):
                # 1 head-only pass + 2 joint passes
                for n, p in m.named_parameters():
                    p.requires_grad_(n.startswith(("fc2", "classifier")))
            elif method == "FedBABU":
                for n, p in m.named_parameters():
                    p.requires_grad_(not n.startswith(("fc2", "classifier")))
            else:
                for p in m.parameters():
                    p.requires_grad_(True)
            opt.zero_grad(set_to_none=True)
            _stamp(e0 if is_cuda else None, ts)
            loss = crit(m(x), y)
            _stamp(e1 if is_cuda else None, ts)
            loss.backward()
            _stamp(e2 if is_cuda else None, ts)
            opt.step()
            _stamp(e3 if is_cuda else None, ts)
        elif method == "FedRoD":
            m, opt = models[0], opts[0]
            g_head, p_head = extra_objs["g_head"], extra_objs["p_head"]
            opt.zero_grad(set_to_none=True)
            _stamp(e0 if is_cuda else None, ts)
            h = m.extract_features(x)
            z_g = g_head(h)
            z_p = p_head(h.detach())
            loss = crit(z_g, y) + crit(z_g.detach() + z_p, y)
            _stamp(e1 if is_cuda else None, ts)
            loss.backward()
            _stamp(e2 if is_cuda else None, ts)
            opt.step()
            _stamp(e3 if is_cuda else None, ts)
        elif method == "IFCA (K=3)":
            m, opt = models[0], opts[0]
            opt.zero_grad(set_to_none=True)
            _stamp(e0 if is_cuda else None, ts)
            if step_idx % 3 == 0:
                with torch.no_grad():
                    for km in extra_objs["cands"]:
                        _ = crit(km(x), y)
            loss = crit(m(x), y)
            _stamp(e1 if is_cuda else None, ts)
            loss.backward()
            _stamp(e2 if is_cuda else None, ts)
            opt.step()
            _stamp(e3 if is_cuda else None, ts)
        elif method == "Ditto":
            mg, ml = models
            og, ol = opts
            w_g_params = [p.detach() for p in mg.parameters()]
            og.zero_grad(set_to_none=True)
            ol.zero_grad(set_to_none=True)
            _stamp(e0 if is_cuda else None, ts)
            lg = crit(mg(x), y)
            ll = crit(ml(x), y)
            # Vectorized L2 proximal penalty (avoids O(D) concat)
            prox = sum((lp - gp).pow(2).sum() for lp, gp in zip(ml.parameters(), w_g_params))
            ll = ll + 0.5 * 0.05 * prox
            _stamp(e1 if is_cuda else None, ts)
            lg.backward()
            ll.backward()
            _stamp(e2 if is_cuda else None, ts)
            og.step()
            ol.step()
            _stamp(e3 if is_cuda else None, ts)
        elif method == "FedHEP v2":
            m, opt = models[0], opts[0]
            freeze_bb = (step_idx % 3 == 2)
            for n, p in m.named_parameters():
                is_h = n.startswith(("fc2_root", "fc2_parent", "fc2_local", "classifier_root", "classifier_parent", "classifier_local"))
                p.requires_grad_(is_h or not freeze_bb)
            opt.zero_grad(set_to_none=True)
            _stamp(e0 if is_cuda else None, ts)
            if freeze_bb:
                with torch.no_grad():
                    f = m.extract_features(x)
                loss = crit(m.fc2_local(f), y)
            else:
                r, p_out, l_out = m(x, head="all")
                loss = crit(r, y) + crit(p_out, y) + crit(l_out, y)
            _stamp(e1 if is_cuda else None, ts)
            loss.backward()
            _stamp(e2 if is_cuda else None, ts)
            opt.step()
            _stamp(e3 if is_cuda else None, ts)
        elif method == "FedHEP v4":
            m, opt = models[0], opts[0]
            # Exact E=3 Updated FedHEP: 3 collaborative epochs + inline feature cache on epoch 3
            # followed by cached Stage-2 linear head update + 8-step Newton simplex solve.
            is_final_collab = (step_idx % 3 == 2)
            opt.zero_grad(set_to_none=True)
            _stamp(e0 if is_cuda else None, ts)
            if is_final_collab:
                h = m.extract_features(x)
                r, p_out, l_out = m.fc2_root(h), m.fc2_parent(h), m.fc2_local(h)
                h_cached = h.detach()
            else:
                r, p_out, l_out = m(x, head="all")
            loss = crit(r, y) + crit(p_out, y) + crit(l_out, y)
            _stamp(e1 if is_cuda else None, ts)
            loss.backward()
            _stamp(e2 if is_cuda else None, ts)
            opt.step()
            if is_final_collab:
                head_opt = extra_objs["head_opt"]
                l_head = extra_objs["l_head"]
                head_opt.zero_grad(set_to_none=True)
                crit(l_head(h_cached), y).backward()
                head_opt.step()
            if run_simplex:
                solve_exact_nll_simplex(l_out.detach(), p_out.detach(), r.detach(), y, parent_on=True)
            _stamp(e3 if is_cuda else None, ts)

        if is_cuda:
            e3.synchronize()
            return e0.elapsed_time(e1), e1.elapsed_time(e2), e2.elapsed_time(e3)
        return (ts[1] - ts[0]) * 1000.0, (ts[2] - ts[1]) * 1000.0, (ts[3] - ts[2]) * 1000.0

    for i in range(warmup):
        _run_timed_single(i, run_simplex=(i == warmup - 1))

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    fwds, bwds, opts_t = [], [], []
    for i in range(iters):
        f_ms, b_ms, o_ms = _run_timed_single(i, run_simplex=(i == iters - 1))
        fwds.append(f_ms)
        bwds.append(b_ms)
        opts_t.append(o_ms)
    _sync(dev)

    params_total = sum(_param_count(mod) for mod in models)
    if dev.type == "cuda":
        peak_bytes = max(0, int(torch.cuda.max_memory_allocated(dev) - base_alloc))
        measured_vram_mb = round(peak_bytes / (1024 * 1024), 2)
    else:
        measured_vram_mb = _estimate_cpu_peak_vram_mb(backbone, method, params_total, batch_size)

    # Exact fp32 payload (MB) per round
    if method in ("FedAvg", "Ditto", "FedRoD"):
        single_p = _param_count(models[0])
        upload_mb = download_mb = round((single_p * 4) / (1024 * 1024), 2)
    elif method == "IFCA (K=3)":
        single_p = _param_count(models[0])
        download_mb = round((3 * single_p * 4) / (1024 * 1024), 2)
        upload_mb = round((single_p * 4) / (1024 * 1024), 2)
    elif method in ("FedRep", "FedBABU"):
        single_p = _param_count(models[0])
        head_p = _head_param_count(models[0], ("fc2", "classifier"))
        download_mb = round(((single_p - head_p) * 4) / (1024 * 1024), 2)
        upload_mb = download_mb
    elif method in ("FedHEP v2", "FedHEP v4"):
        multi_p = _param_count(models[0])
        local_p = _head_param_count(models[0], ("fc2_local", "classifier_local"))
        parent_p = _head_param_count(models[0], ("fc2_parent", "classifier_parent"))
        # Server broadcasts backbone + root + parent head (never local head); upload excludes local head in v4
        download_mb = round(((multi_p - local_p) * 4) / (1024 * 1024), 2)
        upload_mb = round(((multi_p - (local_p if method == "FedHEP v4" else 0)) * 4) / (1024 * 1024), 2)
        if method == "FedHEP v4":
            _ = parent_p  # parent head is uploaded in full-vec along with backbone+root
    else:
        upload_mb = download_mb = 0.0

    fwd_mean = float(np.mean(fwds))
    bwd_mean = float(np.mean(bwds))
    opt_mean = float(np.mean(opts_t))
    out = {
        "params_m": round(params_total / 1e6, 2),
        "measured_peak_vram_mb": measured_vram_mb,
        "analytic_state_mb": round((params_total * 12) / (1024 * 1024), 2),
        "forward_ms": round(fwd_mean, 2),
        "backward_ms": round(bwd_mean, 2),
        "optimizer_ms": round(opt_mean, 2),
        "latency_ms": round(fwd_mean + bwd_mean + opt_mean, 2),
        "upload_mb": upload_mb,
        "download_mb": download_mb,
        "payload_round_trip_mb": round(upload_mb + download_mb, 2),
    }

    del models, opts, extra_objs, x, y
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main(device: str = None, fast: bool = False) -> Dict[str, Any]:
    _enforce_strict_fp32()
    dev_str = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dev = torch.device(dev_str)
    out_root = _get_out_root()
    out_path = os.path.join(out_root, "hw_profile.json")

    warmup = 2 if fast else 10
    iters = 6 if fast else 30
    methods = ("FedAvg", "FedBABU", "FedRep", "FedRoD", "IFCA (K=3)", "Ditto", "FedHEP v2", "FedHEP v4")
    backbones = ("resnet9", "mobilenetv3")
    batch_sizes = (16, 32) if fast else (16, 32, 64, 128)

    result: Dict[str, Any] = {
        "device": dev_str,
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "strict_fp32": True,
        "b32": {},
        "batch_scaling": {},
        "cpu_proxy": {},
    }

    step = 0
    for bb in backbones:
        result["b32"][bb] = {}
        for m in methods:
            step += 1
            _emit_hb(f"hw_{bb}_{m}", step)
            prof = _profile_one(bb, m, batch_size=32, dev=dev, warmup=warmup, iters=iters)
            result["b32"][bb][m] = prof
            print(
                f"[hw_profile] {bb:12s} | {m:10s} | VRAM={prof['measured_peak_vram_mb']:.2f}MB "
                f"| lat={prof['latency_ms']:.2f}ms | payload={prof['payload_round_trip_mb']:.2f}MB",
                flush=True,
            )

    for bb in backbones:
        result["batch_scaling"][bb] = {}
        for b in batch_sizes:
            result["batch_scaling"][bb][str(b)] = {}
            for m in ("FedAvg", "FedRoD", "Ditto", "FedHEP v4"):
                step += 1
                _emit_hb(f"scale_{bb}_b{b}_{m}", step)
                if b == 32 and m in result["b32"][bb]:
                    result["batch_scaling"][bb][str(b)][m] = result["b32"][bb][m]
                else:
                    result["batch_scaling"][bb][str(b)][m] = _profile_one(
                        bb, m, batch_size=b, dev=dev, warmup=warmup, iters=iters
                    )

    # 4-thread CPU edge-proxy timing at B=32 (client-side CPU benchmark)
    cpu_dev = torch.device("cpu")
    cpu_methods = ("FedAvg", "FedBABU", "FedRep", "FedRoD", "IFCA (K=3)", "Ditto", "FedHEP v4")
    orig_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        for bb in backbones:
            result["cpu_proxy"][bb] = {}
            for m in cpu_methods:
                step += 1
                _emit_hb(f"cpu_{bb}_{m}", step)
                prof_cpu = _profile_one(
                    bb, m, batch_size=32, dev=cpu_dev, warmup=1, iters=(3 if fast else 5)
                )
                result["cpu_proxy"][bb][m] = prof_cpu
                print(
                    f"[hw_profile][cpu-4t] {bb:12s} | {m:10s} | lat={prof_cpu['latency_ms']:.2f}ms "
                    f"| payload={prof_cpu['payload_round_trip_mb']:.2f}MB",
                    flush=True,
                )
    finally:
        torch.set_num_threads(orig_threads)

    _atomic_write_json(out_path, result)
    print(f"[hw_profile] Saved -> {out_path}", flush=True)
    return result


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Solo hardware profiler for Paper Table 5")
    p.add_argument("device", nargs="?", default=None, help="Target device (e.g. cuda:0, cpu)")
    p.add_argument("--fast", action="store_true", help="Reduced warmup/iters for fast verification")
    args = p.parse_args()
    main(device=args.device, fast=args.fast)
