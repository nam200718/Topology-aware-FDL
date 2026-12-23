"""v5 HierarchicalEnsembleEngine + colluding attacks + whole-round scoring (src/ untouched)."""
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from src.core.hierarchical_ensemble_engine import HierarchicalEnsembleEngine

from . import attacks, detector, jitter


def _index(ranges, device) -> torch.Tensor:
    return torch.cat([torch.arange(s, e, device=device) for s, e in ranges])


class PlusEngine(HierarchicalEnsembleEngine):
    def __init__(self, config, topology, aggregator, device="cpu", *, payload: str = "none",
                 schedule: str = "always", num_attackers: int = 0, schedule_args: Optional[dict] = None,
                 use_dup: bool = True, detector_version: str = "v1", count_ignored: bool = False):
        """`count_ignored=True` restores the v5 cluster size, which still counts ignored clients
        (duo v1 as it was run); see `_apply_cluster_momentum`."""
        super().__init__(config, topology, aggregator, device)
        known = ("none", *jitter.PAYLOADS, *attacks.UPDATER_NATIVE)
        if payload not in known:
            raise ValueError(f"payload must be one of {known}")
        if payload in attacks.UPDATER_NATIVE and schedule != "always":
            raise ValueError("updater-native attacks only support schedule='always'")
        self.payload, self.schedule, self.use_dup = payload, schedule, use_dup
        self.schedule_args = dict(schedule_args or {})
        n = config.clients.num_clients
        f = 0 if payload == "none" else int(num_attackers)
        if f and not 0 < f < n:
            raise ValueError("num_attackers must be in (0, num_clients)")
        # Exact attacker count, independent of the engine's own random streams.
        pick = np.random.RandomState(config.env.seed + 7919).choice(n, size=f, replace=False)
        self.attackers = sorted(int(c) for c in pick)
        for cid, st in self.clients_state.items():
            st.is_byzantine = cid in self.attackers
            st.byzantine_type = payload
        ps, dev = self.param_slices, self.server_weights.device
        # Every uploaded trainable coordinate; BN buffers and the private Local head are excluded.
        self.shared_index = _index([*ps.backbone, *ps.root_head, *ps.parent_head], dev)
        # Parent heads differ by cluster, so the detector compares backbone + Root only.
        self.score_index = _index([*ps.backbone, *ps.root_head], dev)
        self.scorer = detector.RoundScorer(version=detector_version)
        self.count_ignored = count_ignored
        self._ignored: List[int] = []  # participants whose update was ignored this round
        self.telemetry: List[Dict[str, Any]] = []

    def _attacking(self, round_num: int, participants: List[int]) -> List[int]:
        active = [c for c in participants if c in self.attackers]
        if not active or not attacks.is_attack_round(self.schedule, round_num, **self.schedule_args):
            return []
        return active

    def _apply_cluster_momentum(self, hid, new_weights, intra_cluster_deltas=None, cluster_size=None):
        """With cluster_momentum_beta < 0, v5 keeps a share 1 - n_active / n_members of the old
        Parent head, meant for clients that were not sampled. An ignored client was sampled and
        rejected on purpose, so it must not hold the Parent head back: leave it out of n_members."""
        if cluster_size is not None and not self.count_ignored:
            cluster_size -= sum(self.topology.get_neighbors(c)[0] == hid for c in self._ignored)
        super()._apply_cluster_momentum(hid, new_weights, intra_cluster_deltas=intra_cluster_deltas,
                                        cluster_size=cluster_size)

    def _poison(self, round_num, active, participants, trained, before):
        """Overwrite the shared coordinates of active attackers with their crafted deltas."""
        honest = [c for c in participants if c not in self.attackers]
        idx = self.shared_index
        H = torch.stack([(trained[c].weights - before[c])[idx] for c in honest]).float()
        gen = jitter.round_generator(self.config.env.seed, round_num, H.device)
        bad = jitter.craft_rows(self.payload, H, len(participants), len(active), gen)
        for c, row in zip(active, bad):
            w = trained[c].weights.clone()
            w[idx] = before[c][idx] + row.to(w.dtype)
            trained[c].weights = w
            if trained[c].parent_weights is not None:
                trained[c].parent_weights = w.clone()

    def _run_local_updates(self, round_num, participants, weights_before, use_root_head_cluster,
                           root_head_before, ctx):
        # Mirrors the v5 method, split into train-all -> attack -> score -> accept, because
        # colluding attacks and cohort scores both need every update of the round.
        num_total = self.config.clients.num_clients
        lr = self.get_current_lr(round_num)
        trained = {}
        for cid in participants:
            new = self.updater.update(
                state=self.clients_state[cid].copy(), client_dataset=self.client_train_datasets[cid],
                config=self.config.clients, rng=self.local_rng, current_lr=lr)
            new.participation_count = getattr(self.clients_state[cid], "participation_count", 0) + 1
            trained[cid] = new

        active = self._attacking(round_num, participants)
        if active and self.payload in jitter.PAYLOADS:
            self._poison(round_num, active, participants, trained, weights_before)

        deltas = {c: (trained[c].weights - weights_before[c]).detach() for c in participants}
        p, feats = self.scorer.score_round(deltas, self.score_index, self.use_dup)
        if hasattr(self.defense_hook, "observe_round"):
            self.defense_hook.observe_round(round_num, p)

        accepted, cur, cur_root = [], {}, {}
        for cid in participants:
            state = trained[cid]
            self.clients_state[cid] = state
            if getattr(state, "active_mask", None) is not None:
                ctx.active_masks[cid] = state.active_mask
            delta = deltas[cid]
            ok, state = self.defense_hook.pre_filter_client_update(round_num, cid, state, delta, ctx)
            self.clients_state[cid] = state
            self.last_sampled_round[cid] = round_num
            if hasattr(self, "_emit_heartbeat"):
                self._emit_heartbeat(round_num=round_num, client_id=cid)
            counter = getattr(self.defense_hook, "counter", None)
            self.telemetry.append(dict(
                round=round_num, cid=cid, attacker=cid in self.attackers, attacking=cid in active,
                p=p[cid], features=feats.get(cid), accepted=bool(ok),
                counter=None if counter is None else counter[cid]))
            if not ok:
                continue
            accepted.append(cid)
            cur[cid] = delta
            if use_root_head_cluster and root_head_before is not None:
                r = (self._extract_root_head_vector(state.weights) - root_head_before).detach().cpu()
                cur_root[cid] = r
                ema = min(0.5, float(len(participants)) / float(max(1, num_total)))
                old = self.all_root_head_deltas.get(cid)
                self.all_root_head_deltas[cid] = r.clone() if old is None else (1.0 - ema) * old + ema * r
            else:
                old = self.all_client_deltas.get(cid)
                self.all_client_deltas[cid] = delta.clone() if old is None else 0.5 * old + 0.5 * delta
        self._ignored = [c for c in participants if c not in cur]
        return accepted, cur, cur_root
