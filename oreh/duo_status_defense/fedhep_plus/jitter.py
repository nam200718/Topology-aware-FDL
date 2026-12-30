"""Colluding attacks as one row per attacker, plus `minsum_jitter` (no two rows alike).

Kept out of attacks.py on purpose: attnn/generate.py hashes attacks.py to version its data.

minsum_jitter   Min-Sum delta m, plus noise drawn independently for each attacker and shaped by the
    honest coordinate-wise std. The noise norm is sqrt(1/c - 1) * ||m||, with c the median cosine
    between two honest updates, so two attackers are about as similar as two honest clients
    (cos = 1 / (1 + (1/c - 1)) = c). Each row is then scaled to the median honest norm. This hides
    the attack from a duplicate check at the price of a weaker harmful component.
"""
import torch

from . import attacks

PAYLOADS = (*attacks.PAYLOADS, "minsum_jitter")


def round_generator(seed: int, round_num: int, device) -> torch.Generator:
    """Own noise stream per (seed, round): never touches the global RNG, same for every defense."""
    return torch.Generator(device=device).manual_seed(int(seed) * 100003 + int(round_num))


def _median_pair_cos(H: torch.Tensor) -> float:
    n = H.shape[0]
    if n < 2:
        return 0.5
    U = H / H.norm(dim=1, keepdim=True).clamp_min(1e-12)
    C = U @ U.T
    i, j = torch.triu_indices(n, n, offset=1, device=H.device)
    return float(C[i, j].median().clamp(0.01, 0.99))


def craft_rows(payload: str, H: torch.Tensor, n_total: int, n_attackers: int,
               gen: torch.Generator) -> torch.Tensor:
    """[n_attackers, D] malicious deltas from the stacked honest deltas H [n_h, D]."""
    if payload != "minsum_jitter":
        return attacks.craft(payload, H, n_total, n_attackers).expand(n_attackers, -1)
    m = attacks.minsum(H)
    noise = H.std(0, unbiased=False) * torch.randn(n_attackers, H.shape[1], generator=gen,
                                                   device=H.device, dtype=H.dtype)
    size = (1.0 / _median_pair_cos(H) - 1.0) ** 0.5 * m.norm()
    rows = m + noise * (size / noise.norm(dim=1, keepdim=True).clamp_min(1e-12))
    return rows * (H.norm(dim=1).median() / rows.norm(dim=1, keepdim=True).clamp_min(1e-12))
