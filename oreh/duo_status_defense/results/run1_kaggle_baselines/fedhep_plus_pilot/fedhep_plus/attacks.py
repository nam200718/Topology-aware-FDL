"""Colluding model-poisoning payloads missing from the v5 updater, plus time schedules.

All payloads take the stacked honest deltas H [n_h, D] of the current round (restricted to
the shared parameter coordinates) and return one malicious delta [D] that every active
attacker sends. Attackers are assumed omniscient about honest updates (standard
worst-case assumption of ALIE / IPM / Min-Max / Min-Sum).

Payloads
    alie    Baruch et al., NeurIPS 2019: mu - z_max * sigma (coordinate-wise).
    ipm     Xie et al., UAI 2020: -eps * mu.
    ipm_cos Variant from oreh/attacks.py (NOT the published IPM): unit vector with cosine
            `eps` to the honest mean, scaled to the median honest norm.
    minmax  Shejwalkar & Houmansadr, NDSS 2021: mu + gamma * p, p = -sigma/||sigma||, largest
            gamma with max_j ||m - h_j|| <= max_{i,j} ||h_i - h_j||.
    minsum  Same, with sum_j ||m - h_j||^2 <= max_i sum_j ||h_i - h_j||^2.

Schedules (which rounds the attackers poison; otherwise they send their honest update)
    always, on_off (attack `on` rounds out of every `period`), delayed_onset (from `onset`).
"""
from typing import Optional

import torch

PAYLOADS = ("alie", "ipm", "ipm_cos", "minmax", "minsum")
# v5-native per-client attacks applied inside the read-only updater.
UPDATER_NATIVE = ("label_flip", "sign_flip", "gradient_ascent", "random_noise")


def alie_z_max(n_total: int, n_attackers: int) -> float:
    if n_attackers <= 0 or n_total <= n_attackers:
        return 0.0
    s = max(1, n_total // 2 - n_attackers + 1)
    p = min(max((n_total - s) / n_total, 0.5001), 0.9999)
    return max(0.1, float(torch.special.ndtri(torch.tensor(p, dtype=torch.float64))))


def alie(H: torch.Tensor, n_total: int, n_attackers: int) -> torch.Tensor:
    return H.mean(0) - alie_z_max(n_total, n_attackers) * H.std(0, unbiased=False)


def ipm(H: torch.Tensor, eps: float = 0.5) -> torch.Tensor:
    return -eps * H.mean(0)


def ipm_cos(H: torch.Tensor, eps: float = 0.1) -> torch.Tensor:
    mu = H.mean(0)
    mu_hat = mu / mu.norm().clamp_min(1e-12)
    v = -torch.sign(mu)
    v = v - (v @ mu_hat) * mu_hat
    v_hat = v / v.norm().clamp_min(1e-12)
    u = eps * mu_hat - (1.0 - eps ** 2) ** 0.5 * v_hat
    return u * H.norm(dim=1).median()


def _gamma_search(ok, gamma0: float = 10.0, steps: int = 30) -> float:
    lo, hi = 0.0, gamma0
    while ok(hi) and hi < 1e4:  # grow until the constraint fails
        lo, hi = hi, hi * 2
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def minmax(H: torch.Tensor) -> torch.Tensor:
    mu, sd = H.mean(0), H.std(0, unbiased=False)
    p = -sd / sd.norm().clamp_min(1e-12)
    bound = torch.cdist(H, H).max()
    ok = lambda g: bool((H - (mu + g * p)).norm(dim=1).max() <= bound)
    return mu + _gamma_search(ok) * p


def minsum(H: torch.Tensor) -> torch.Tensor:
    mu, sd = H.mean(0), H.std(0, unbiased=False)
    p = -sd / sd.norm().clamp_min(1e-12)
    bound = (torch.cdist(H, H) ** 2).sum(1).max()
    ok = lambda g: bool(((H - (mu + g * p)).norm(dim=1) ** 2).sum() <= bound)
    return mu + _gamma_search(ok) * p


def craft(payload: str, H: torch.Tensor, n_total: int, n_attackers: int,
          ipm_eps: float = 0.5) -> torch.Tensor:
    if payload == "alie":
        return alie(H, n_total, n_attackers)
    if payload == "ipm":
        return ipm(H, ipm_eps)
    if payload == "ipm_cos":
        return ipm_cos(H)
    if payload == "minmax":
        return minmax(H)
    if payload == "minsum":
        return minsum(H)
    raise ValueError(f"unknown payload {payload!r}")


def is_attack_round(schedule: str, round_num: int, on: int = 1, period: int = 4,
                    onset: Optional[int] = None) -> bool:
    if schedule == "always":
        return True
    if schedule == "on_off":
        return (round_num - 1) % period < on
    if schedule == "delayed_onset":
        return round_num >= int(onset or 1)
    raise ValueError(f"unknown schedule {schedule!r}")
