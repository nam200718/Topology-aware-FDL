"""Formula-based attacker score: client deltas of one round -> p_i in (0, 1).

Placeholder for the learned detector. Uses no labels, class masks or attacker identities.

Features per client, on the shared backbone + Root-head coordinates
    e_dir   1 - cos(delta_i, coordinate-wise median of the round)          (cross-sectional)
    e_norm  |log(||delta_i|| / median_j ||delta_j||) - baseline_i|        (own-history, see below)
    e_dup   max_{j != i} cos(delta_i, delta_j)   (near-identical colluders, cross-sectional)
    e_sign  |share of positive coordinates - round median|   (logged only, not scored)

e_dir and e_dup compare a client only against its peers in the same round, which is right
for things that are round-specific (whose direction looks like consensus, who duplicates
whom). e_norm is different: under non-IID label skew, honest clients legitimately differ in
update norm round after round (their local class mix is fixed), so comparing only against
the round's median flags the same honest clients repeatedly (confirmed empirically: a static
per-client norm bias gets one client in a 15-client round flagged on essentially every
round). `RoundScorer` fixes this with a slow per-client EMA baseline (momentum 0.9) of the
signed log-norm-ratio, subtracted before scoring; after a short warm-up a habitually-large
or -small honest client is judged against its own normal, not the crowd's. The baseline is
updated from every round's raw value with no gating, so a consistent attacker partly
desensitises its own future norm checks over several rounds — a known limitation of a
placeholder detector, not a tuned defense. The module-level `score_round` (stateless,
round-only) is kept for unit tests and for e_dir/e_dup, which need no history.

Each scored feature becomes a robust one-sided z-score (median / MAD over the round), then
    D2_i = sum_k max(z_ik, 0)^2,   p_i = sigmoid((D2_i - q) / 2)
q is the 0.98 quantile of chi2 with one d.o.f. per feature. This is a heuristic scale: p_i is
NOT a calibrated probability.

Published colluding attacks send identical vectors, which makes e_dup almost a give-away.
`use_dup=False` scores without it, to show how much of the result depends on that.

VERSIONS
    v1  as above: every feature one-sided, MAD floor 0.02 everywhere.
    v2  e_dir two-sided: ALIE / Min-Max / Min-Sum sit much CLOSER to the median than any honest
        client (e_dir 0.06-0.15 against about 0.8 in the seed-42 runs), which v1 clips to zero and
        so catches mostly through e_dup. MAD floor 0.05 for e_norm: 95 of v1's 99 honest flags
        came from that feature alone. Both were chosen on seed-42 logs.
"""
from typing import Dict, List, Optional, Tuple

import torch

FEATURES = ("e_dir", "e_norm", "e_dup", "e_sign")
CHI2_98 = {2: 7.824, 3: 9.837}
EPS = 1e-12
VERSIONS = {"v1": {}, "v2": {"two_sided_dir": True, "norm_floor": 0.05}}


def features(D: torch.Tensor) -> torch.Tensor:
    """D [n, d] finite deltas -> [n, 4]."""
    n = D.shape[0]
    norms = D.norm(dim=1)
    centre = D.median(dim=0).values
    e_dir = 1.0 - (D @ centre) / (norms * centre.norm()).clamp_min(EPS)
    e_norm = torch.log(norms.clamp_min(EPS) / norms.median().clamp_min(EPS)).abs()
    if n > 1:
        U = D / norms.clamp_min(EPS).unsqueeze(1)
        C = U @ U.T
        C.fill_diagonal_(-1.0)
        e_dup = C.max(dim=1).values
    else:
        e_dup = torch.zeros_like(e_norm)
    pos = (D > 0).float().mean(dim=1)
    e_sign = (pos - pos.median()).abs()
    return torch.stack([e_dir, e_norm, e_dup, e_sign], dim=1)


def probabilities(F: torch.Tensor, floor: float = 0.02, two_sided_dir: bool = False,
                  norm_floor: Optional[float] = None) -> torch.Tensor:
    """F [n, 2 or 3]: e_dir, e_norm and optionally e_dup. The defaults are detector v1."""
    med = F.median(dim=0).values
    mad = (F - med).abs().median(dim=0).values
    floors = torch.full_like(mad, floor)
    if norm_floor is not None:
        floors[1] = norm_floor
    dev = (F - med) / torch.maximum(1.4826 * mad, floors)
    z = dev.clamp(min=0.0)
    if two_sided_dir:
        z[:, 0] = dev[:, 0].abs()
    return torch.sigmoid(((z ** 2).sum(dim=1) - CHI2_98[F.shape[1]]) / 2.0)


def _signed_log_norm_ratio(D: torch.Tensor) -> torch.Tensor:
    norms = D.norm(dim=1)
    return torch.log(norms.clamp_min(EPS) / norms.median().clamp_min(EPS))


def score_round(deltas: Dict[int, torch.Tensor], index: torch.Tensor,
                use_dup: bool = True) -> Tuple[Dict[int, float], Dict[int, List[float]]]:
    """Return ({cid: p}, {cid: features}). Non-finite updates get p = 1. Stateless: scores
    e_norm against this round's median only (see module docstring for why that repeatedly
    flags some honest clients under non-IID data). Prefer `RoundScorer` for a real run."""
    p = {c: 1.0 for c in deltas}
    feats: Dict[int, List[float]] = {}
    ok = [c for c in deltas if bool(torch.isfinite(deltas[c]).all())]
    if len(ok) < 3:  # no meaningful cohort statistics
        p.update({c: 0.0 for c in ok})
        return p, feats
    F = features(torch.stack([deltas[c][index] for c in ok]).float())
    prob = probabilities(F[:, :3] if use_dup else F[:, :2])
    for k, c in enumerate(ok):
        p[c] = float(prob[k])
        feats[c] = [float(v) for v in F[k]]
    return p, feats


class RoundScorer:
    """Stateful scorer: as `score_round`, but e_norm is judged against each client's own
    EMA baseline instead of only this round's median (see module docstring)."""

    def __init__(self, momentum: float = 0.9, version: str = "v1"):
        self.momentum = momentum
        self.options = VERSIONS[version]
        self.baseline: Dict[int, float] = {}

    def score_round(self, deltas: Dict[int, torch.Tensor], index: torch.Tensor,
                    use_dup: bool = True) -> Tuple[Dict[int, float], Dict[int, List[float]]]:
        p = {c: 1.0 for c in deltas}
        feats: Dict[int, List[float]] = {}
        ok = [c for c in deltas if bool(torch.isfinite(deltas[c]).all())]
        if len(ok) < 3:
            p.update({c: 0.0 for c in ok})
            return p, feats
        D = torch.stack([deltas[c][index] for c in ok]).float()
        F = features(D)
        raw_norm = _signed_log_norm_ratio(D)
        # New clients default to baseline 0 (the round's own median), not their first
        # observed value: seeding a client's baseline with its own debut round would make
        # an attacker that is anomalous from round one invisible to this feature forever.
        base = torch.tensor([self.baseline.get(c, 0.0) for c in ok],
                            device=raw_norm.device, dtype=raw_norm.dtype)
        F[:, 1] = (raw_norm - base).abs()
        prob = probabilities(F[:, :3] if use_dup else F[:, :2], **self.options)
        for k, c in enumerate(ok):
            p[c] = float(prob[k])
            feats[c] = [float(v) for v in F[k]]
            prev = self.baseline.get(c, 0.0)
            self.baseline[c] = self.momentum * prev + (1.0 - self.momentum) * float(raw_norm[k])
        return p, feats
