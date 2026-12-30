"""Duo-status as a wrapper around the server's aggregator.

    client updates -> score p_i -> counter -> drop ignored updates -> the method's own aggregator

Nothing else of the FL method changes: not its local training, its loss, its private parts or its
evaluation. An ignored client still receives the next model, trains and is scored."""
from typing import Any, Dict, List

import torch

from src.core.interfaces import Aggregator

from fedhep_plus.detector import RoundScorer


class DuoAggregator(Aggregator):
    """`hook` decides (SaturatingCounterHook or OracleHook); None accepts everyone and only logs."""

    def __init__(self, inner: Aggregator, engine, score_index: torch.Tensor, hook, detector_version: str):
        self.inner, self.engine, self.index, self.hook = inner, engine, score_index, hook
        self.scorer = RoundScorer(version=detector_version)
        self.telemetry: List[Dict[str, Any]] = []
        self.round = 0

    def aggregate(self, states):
        self.round += 1
        server = self.engine.server_weights  # what every client started this round from
        deltas = {s.client_id: (s.weights - server).detach() for s in states}
        p, feats = self.scorer.score_round(deltas, self.index)
        if hasattr(self.hook, "observe_round"):
            self.hook.observe_round(self.round, p)
        counter = getattr(self.hook, "counter", None)
        kept = []
        for s in states:
            c = s.client_id
            ok = self.hook is None or self.hook.pre_filter_client_update(self.round, c, s, deltas[c], None)[0]
            if ok:
                kept.append(s)
            attacker = c in self.engine.attackers
            self.telemetry.append(dict(
                round=self.round, cid=c, attacker=attacker, attacking=attacker, p=p[c],
                features=feats.get(c), accepted=bool(ok), counter=None if counter is None else counter[c]))
        return self.inner.aggregate(kept) if kept else server.clone()
