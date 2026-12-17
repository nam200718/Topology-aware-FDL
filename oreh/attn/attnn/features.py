"""Per-client features of one round of submitted deltas U [n, D] -> [n, 16] (plan section 2)."""
from typing import Optional

import torch

FEATURE_VERSION = 1
FEATURE_NAMES = ("cos_med", "cos_med_rz", "cos_prev", "log_norm_ratio", "norm_rz", "dist_med",
                 "frac_pos", "frac_pos_c", "frac_zero", "sign_agree", "max_cos_other", "mean_cos_other",
                 "layer_cos_mean", "layer_cos_min", "layer_lognorm_maxdev", "head_cos")
EPS = 1e-12


def median0(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """True median: mean of the two middle values when the size is even (torch.median is the lower one)."""
    n = x.shape[dim]
    s = x.sort(dim=dim).values
    return 0.5 * (s.narrow(dim, (n - 1) // 2, 1) + s.narrow(dim, n // 2, 1)).squeeze(dim)


def robust_z(x: torch.Tensor, floor) -> torch.Tensor:
    med = median0(x)
    mad = median0((x - med).abs())
    scale = torch.maximum(1.4826 * mad, torch.as_tensor(floor, dtype=x.dtype, device=x.device))
    return ((x - med) / scale).clamp(-10.0, 10.0)


def _cos_rows(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (A @ b) / (A.norm(dim=1) * b.norm()).clamp_min(EPS)


def _log_ratio(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.log(a.clamp_min(EPS) / b.clamp_min(EPS)).clamp(-10.0, 10.0)


def round_features(U: torch.Tensor, layers, g_prev: Optional[torch.Tensor] = None) -> torch.Tensor:
    """U [n, D] finite; layers = fl.layer_slices; g_prev = last global update (None at t = 0)."""
    U = U.float()
    assert bool(torch.isfinite(U).all()), "non-finite update"
    n = U.shape[0]
    zeros = U.new_zeros(n)
    m = median0(U)
    r = U.norm(dim=1)
    rt = median0(r)

    f0 = _cos_rows(U, m)
    f1 = robust_z(f0, 0.02)
    f2 = zeros if g_prev is None else _cos_rows(U, g_prev.float())
    f3 = _log_ratio(r, rt)
    f4 = robust_z(r, 0.05 * rt + EPS)
    f5 = ((U - m).norm(dim=1) / rt.clamp_min(EPS)).clamp(0.0, 50.0)
    f6 = (U > 0).float().mean(1)
    f7 = f6 - median0(f6)
    f8 = (U == 0).float().mean(1)
    nz = m != 0
    cnt = int(nz.sum())
    f9 = ((torch.sign(U) == torch.sign(m)) & nz).float().sum(1) / cnt if cnt else zeros + 0.5

    if n >= 2:
        Un = U / r.clamp_min(EPS).unsqueeze(1)
        C = Un @ Un.T
        f11 = (C.sum(1) - C.diagonal()) / (n - 1)
        f10 = C.fill_diagonal_(float("-inf")).max(1).values
    else:
        f10 = f11 = zeros

    lc, ln = [], []
    for _, s, e in layers:
        Ul, ml = U[:, s:e], m[s:e]
        lc.append(_cos_rows(Ul, ml))
        nl = Ul.norm(dim=1)
        ln.append(_log_ratio(nl, median0(nl)).abs())
    lc, ln = torch.stack(lc, 1), torch.stack(ln, 1)
    f12, f13, f14, f15 = lc.mean(1), lc.min(1).values, ln.max(1).values, lc[:, -1]

    out = torch.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15], 1)
    return out.float()
