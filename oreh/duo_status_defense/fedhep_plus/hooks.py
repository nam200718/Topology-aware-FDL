"""Idea 3 policies on top of the v5 DefenseHook contract.

The engine calls `observe_round(round, {cid: p})` once, after every client has trained and
before any update is accepted. The decision therefore applies to the same round.

SaturatingCounterHook   n-bit saturating counter per client (branch-predictor style), with an
    optional instant cutoff on top.
    good round (p <= threshold): c <- min(c_max, c + up)
    bad round  (p >  threshold): c <- max(0,     c - down)
    ACCEPT iff c >= (c_max + 1) / 2 AND (hard_tau is None or p <= hard_tau), otherwise IGNORE.
    `observe_round` runs before `pre_filter_client_update` in the same round (see engine.py),
    so the counter already reacts within a client's very first bad round whenever `down` is
    large enough to cross the accept/ignore line in one step — with the 2-bit default
    (c_max=3, accept_at=2), `counter_asym` (down=2) does this already and `hard_tau` is
    largely redundant for it. `counter_sym` (down=1) does not: one bad round only drops
    c from 3 to 2, which still clears accept_at, so a round this hook would otherwise accept
    on history alone can still be instantly rejected by `hard_tau` regardless of the counter.
    This is the fix for the report's on_off-schedule finding (sym alone missed ~95.6% of
    poisoned rounds under a 1-in-4 attack schedule; sym + hard_tau brought that to ~10%).
    There is no permanent rejection either way: an ignored client still receives the models,
    still trains and is still scored, so it can always return.
    Settings used by compare_runner: 2-bit +1/-2 (duo v1; one flag already means IGNORE, so it
    matched the bare rule p > threshold on 99.8% of the logged decisions), 3-bit +1/-4 (duo v2;
    several flags take several good rounds to clear) and 1-bit +1/-1, which IS the bare rule.
OracleHook              ignores exactly the true attackers: the upper bound for any filter.
SoftWeightHook          aggregation weight = n_samples * (1 - p), each client's update first
    clipped to `clip_mult` times this round's median update norm (component-wise after
    rescaling) — the rebuttal's own SCCF aggregation clips at 3x the lower-quartile norm
    before weighting; without this, a client given low weight for being suspicious can still
    push the aggregate a long way just by sending a very large update (a 20%-attacker,
    p=0.8-vs-0.1 example in the report keeps ~5% of the aggregate weight even down-weighted,
    which is harmless only once norms are bounded).
"""
from typing import Dict, List, Optional

import torch

from src.core.defense_hooks import DefenseHook


class SaturatingCounterHook(DefenseHook):
    def __init__(self, num_clients: int, bits: int = 2, up: int = 1, down: int = 1,
                 threshold: float = 0.5, hard_tau: Optional[float] = None):
        self.c_max = 2 ** bits - 1
        self.accept_at = (self.c_max + 1) // 2
        self.up, self.down, self.threshold, self.hard_tau = up, down, threshold, hard_tau
        self.counter: Dict[int, int] = {c: self.c_max for c in range(num_clients)}
        self.last_p: Dict[int, float] = {}

    def observe_round(self, round_num: int, p: Dict[int, float]):
        self.last_p = dict(p)
        for cid, prob in p.items():
            c = self.counter[cid]
            self.counter[cid] = (max(0, c - self.down) if prob > self.threshold
                                 else min(self.c_max, c + self.up))

    def accepted(self, cid: int) -> bool:
        if self.counter[cid] < self.accept_at:
            return False
        if self.hard_tau is not None and self.last_p.get(cid, 0.0) > self.hard_tau:
            return False
        return True

    def pre_filter_client_update(self, round_num, client_id, state, delta, ctx):
        # Non-finite updates are never aggregated, whatever the counter says.
        return self.accepted(client_id) and bool(torch.isfinite(delta).all()), state

    def filter_clustering_signals(self, round_num, signals, ctx):
        return {c: v for c, v in signals.items() if self.accepted(c)}


class OracleHook(DefenseHook):
    """Told who the attackers are. Not a defense, only a reference."""

    def __init__(self, attackers):
        self.attackers = frozenset(attackers)

    def pre_filter_client_update(self, round_num, client_id, state, delta, ctx):
        return client_id not in self.attackers and bool(torch.isfinite(delta).all()), state

    def filter_clustering_signals(self, round_num, signals, ctx):
        return {c: v for c, v in signals.items() if c not in self.attackers}


class SoftWeightHook(DefenseHook):
    def __init__(self, clip_mult: float = 3.0):
        self.p: Dict[int, float] = {}
        self.clip_mult = clip_mult

    def observe_round(self, round_num: int, p: Dict[int, float]):
        self.p = dict(p)

    def pre_filter_client_update(self, round_num, client_id, state, delta, ctx):
        return bool(torch.isfinite(delta).all()), state

    def _average(self, states: List, reference: torch.Tensor) -> Optional[torch.Tensor]:
        w = torch.tensor([s.data_samples * (1.0 - self.p.get(s.client_id, 0.0)) for s in states],
                         device=reference.device, dtype=reference.dtype)
        if float(w.sum()) <= 1e-8:
            return reference.clone()
        deltas = torch.stack([s.weights.to(reference.device) for s in states]) - reference
        norms = deltas.norm(dim=1)
        bound = self.clip_mult * norms.median().clamp_min(1e-12)
        scale = (bound / norms.clamp_min(1e-12)).clamp(max=1.0)
        clipped = reference + deltas * scale.unsqueeze(1)
        return (w / w.sum()) @ clipped

    def aggregate_cluster(self, round_num, head_id, member_states, reference, ctx):
        return self._average(member_states, reference)

    def aggregate_global(self, round_num, client_states, reference, ctx):
        return self._average(client_states, reference)
