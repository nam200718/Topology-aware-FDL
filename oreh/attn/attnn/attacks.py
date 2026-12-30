"""Malicious rows of one round, from honest / label-flip / gradient-ascent deltas of the same w_t."""
import math

import torch

from attnn.config import COLLUDING
from attnn.features import median0
from fedhep_plus.attacks import craft


def jitter(v: torch.Tensor, H: torch.Tensor, k: int, rho: float, gen: torch.Generator) -> torch.Tensor:
    """k copies of v, each with its own noise rho * std_honest * N(0, 1)."""
    sd = H.std(0, unbiased=False)
    return v.unsqueeze(0) + rho * sd * torch.randn(k, v.numel(), generator=gen, device=v.device)


def _take(src, idx: torch.Tensor) -> torch.Tensor:
    if isinstance(src, dict):
        return torch.stack([src[int(i)] for i in idx])
    return src[idx]


def malicious_rows(attack: str, *, HON, LF, GA, att_idx, n: int, rho: float, noise_scale: float,
                   cfg, gen: torch.Generator) -> torch.Tensor:
    """[k, D]. HON [n, D]; LF / GA: [n, D] or {client: delta}; colluders see the honest rows only."""
    att = torch.as_tensor(att_idx, dtype=torch.long, device=HON.device)
    k, D = att.numel(), HON.shape[1]
    keep = torch.ones(n, dtype=torch.bool, device=HON.device)
    keep[att] = False
    H = HON[keep]
    if attack in COLLUDING:
        return jitter(craft(attack, H, n, k, cfg.ipm_eps), H, k, rho, gen)
    if attack == "sign_flip":
        return -1.5 * HON[att]
    if attack == "label_flip":
        return _take(LF, att)
    if attack == "gradient_ascent":
        return -5.0 * HON[att] if cfg.ga_mode == "scaled" else _take(GA, att)
    if attack == "random_noise":
        z = torch.randn(k, D, generator=gen, device=HON.device)
        if cfg.noise_mode == "src":
            return 2.0 * z
        return noise_scale * median0(H.norm(dim=1)) / math.sqrt(D) * z
    raise ValueError(f"unknown attack {attack!r}")


def submitted_stack(HON: torch.Tensor, mal_rows: torch.Tensor, att_idx) -> torch.Tensor:
    U = HON.clone()
    U[torch.as_tensor(att_idx, dtype=torch.long, device=HON.device)] = mal_rows
    return U
