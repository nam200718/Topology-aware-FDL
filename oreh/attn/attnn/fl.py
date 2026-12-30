"""Flat-vector FedAvg primitives on SimpleCNN (parameters only, parameters_to_vector order)."""
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector

from src.core.model import SimpleCNN

MODES = ("honest", "label_flip", "gradient_ascent")


def strict_fp32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def make_model(dataset: str = "mnist") -> SimpleCNN:
    """SimpleCNN: 1 channel for MNIST (80,202 params), 3 channels for CIFAR-10 (117,866 params). No BatchNorm."""
    return SimpleCNN(in_channels=3 if dataset == "cifar10" else 1, num_classes=10)


def layer_slices(model) -> List[Tuple[str, int, int]]:
    """(module prefix, start, end) in parameters_to_vector order."""
    out, start = [], 0
    for name, p in model.named_parameters():
        prefix, end = name.rsplit(".", 1)[0], start + p.numel()
        if out and out[-1][0] == prefix:
            out[-1] = (prefix, out[-1][1], end)
        else:
            out.append((prefix, start, end))
        start = end
    return out


def get_flat(model) -> torch.Tensor:
    return parameters_to_vector(model.parameters()).detach().clone()


def set_flat(model, w: torch.Tensor) -> None:
    """Copy w into the parameters. vector_to_parameters would make them views of w, so local SGD
    would then modify w in place (and the returned delta would be zero)."""
    with torch.no_grad():
        s = 0
        for p in model.parameters():
            p.copy_(w[s:s + p.numel()].view_as(p))
            s += p.numel()
    assert s == w.numel(), (s, w.numel())


def local_update(model, w, X, y, *, mode: str, cfg, rng: np.random.Generator) -> torch.Tensor:
    """Local SGD from w; returns the delta. Fresh optimiser on every call."""
    assert mode in MODES, mode
    set_flat(model, w)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum)
    m = len(X)
    bs = min(cfg.batch, m)
    stop = m - m % bs if m > bs else m   # drop_last = m > batch
    for _ in range(cfg.local_epochs):
        perm = torch.as_tensor(rng.permutation(m), device=X.device)
        for s in range(0, stop, bs):
            idx = perm[s:s + bs]
            xb, yb = X[idx], y[idx]
            if mode == "label_flip":
                yb = 9 - yb
            ce = F.cross_entropy(model(xb), yb, reduction="none")
            loss = -ce.clamp(max=cfg.ga_ce_cap).mean() if mode == "gradient_ascent" else ce.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if mode == "gradient_ascent":
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
    return get_flat(model) - w


@torch.no_grad()
def evaluate(model, w, Xte, yte, bs: int = 2000) -> float:
    set_flat(model, w)
    model.eval()
    correct = sum(int((model(Xte[s:s + bs]).argmax(1) == yte[s:s + bs]).sum()) for s in range(0, len(Xte), bs))
    return correct / max(1, len(Xte))
