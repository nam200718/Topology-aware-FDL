"""Efficiency report for the ResNet-9 suite.

Part 1 (hardware-agnostic, primary): analytic FLOPs / bytes / persistent state per method
        (src/utils/efficiency.py).
Part 2 (hardware-specific, secondary): measured unit costs on the current device
        (median of 50 iterations after warm-up, fp32, same input pipeline for every method),
        composed with each method's pass counts into seconds per client-round.
"""
import json
import os
import sys
import time

import torch
import torch.nn as nn

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.core.model import ResNet9
from src.utils import efficiency as EFF

if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
    torch.backends.cuda.matmul.allow_tf32 = False
if hasattr(torch.backends, "cudnn"):
    torch.backends.cudnn.allow_tf32 = False

OUT = os.path.join(os.environ.get("FEDHEP_OUT_ROOT") or os.path.join(_project_root, "outputs", "resnet9_suite"),
                   "efficiency.json")


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def _median_time(fn, dev, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    _sync(dev)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        _sync(dev)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def measure_units(device: str, batch=64, num_classes=100):
    dev = torch.device(device)
    m = ResNet9(3, num_classes).to(dev).train()
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
    x = torch.randn(batch, 3, 32, 32, device=dev)
    y = torch.randint(0, num_classes, (batch,), device=dev)
    crit = nn.CrossEntropyLoss()
    head = nn.Linear(256, num_classes).to(dev)
    ho = torch.optim.SGD(head.parameters(), lr=0.01, momentum=0.9)
    h = torch.randn(batch, 256, device=dev)

    def full_step():
        opt.zero_grad(set_to_none=True)
        crit(m(x), y).backward()
        opt.step()

    def fwd_only():
        with torch.no_grad():
            m.extract_features(x)

    def head_step():
        ho.zero_grad(set_to_none=True)
        crit(head(h), y).backward()
        ho.step()

    return {"batch": batch, "train_step_s": _median_time(full_step, dev),
            "backbone_fwd_s": _median_time(fwd_only, dev), "head_step_s": _median_time(head_step, dev)}


def seconds_per_client_round(method, n_samples, E, units, extra_head=0):
    b = max(1, n_samples // units["batch"])
    T, F_, Hs = units["train_step_s"], units["backbone_fwd_s"], units["head_step_s"]
    if method == "FedAvg":
        return E * b * T
    if method == "Ditto":
        return 2 * E * b * T
    if method == "FedRep":
        return E * b * (F_ + Hs) + E * b * T
    if method == "FedRep+cached":
        return b * F_ + (E + extra_head) * b * Hs + E * b * T
    if method == "FedHEP v2":
        return max(1, E - 1) * b * (T + 2 * Hs) + b * (F_ + Hs)
    if method in ("FedHEP v3", "FedHEP v4"):
        return max(1, E - 1) * b * (T + 2 * Hs) + b * F_ + (1 + extra_head) * b * Hs
    raise ValueError(method)


def main(device="cpu"):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    result = {"device": device, "settings": {}}
    units = measure_units(device)
    result["unit_costs"] = units
    for label, n_clients, n_samples in (("15_clients", 15, 1333), ("50_clients", 50, 300)):
        table = EFF.full_table(n_clients=n_clients, n_samples=n_samples, E=3, extra_head_epochs=4)
        for m, row in table.items():
            if m.startswith("_"):
                continue
            row["measured_s_per_client_round"] = seconds_per_client_round(
                m, n_samples, 3, units, extra_head=4 if m == "FedHEP v3" else 0)
        result["settings"][label] = table
    json.dump(result, open(OUT, "w"), indent=2)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu"))
