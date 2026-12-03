"""Unified Multi-Tier Defended Engine for Heterogeneous Federated Learning.

Thin compatibility wrapper around `HierarchicalEnsembleEngine` using
`MultiTierDefenseHook` (`src/defense/hooks.py`). All round execution, clustering,
partial participation, and personalization logic is inherited directly from
`HierarchicalEnsembleEngine` without duplicating `run_round()`.
"""

from typing import Dict, Optional

from src.core.hierarchical_ensemble_engine import HierarchicalEnsembleEngine
from src.defense.config import DefenseConfig
from src.defense.hooks import MultiTierDefenseHook


class UnifiedDefendedEngine(HierarchicalEnsembleEngine):
    """Unified Multi-Tier Defended Engine backed by `MultiTierDefenseHook`."""

    def __init__(
        self,
        config,
        topology,
        aggregator,
        device: str = "cpu",
        defense_config: Optional[DefenseConfig] = None,
    ):
        super().__init__(config, topology, aggregator, device)

        if defense_config is None:
            params = getattr(config.topology, "params", {})
            defense_config = DefenseConfig(
                defense_mode=params.get("defense_mode", "soft_cosine"),
                temperature=params.get("temperature", 0.5),
                temperature_decay=params.get("temperature_decay", 0.95),
                temperature_min=params.get("temperature_min", 0.1),
                defense_scope=params.get("defense_scope", "both"),
                norm_threshold=params.get("norm_threshold", 2.0),
            )

        self.defense_config = defense_config
        self._multi_tier_hook = MultiTierDefenseHook(
            num_clients=self.config.clients.num_clients,
            multihead_model=self.updater.multihead_model,
            defense_config=defense_config,
        )
        self.defense_hook = self._multi_tier_hook

        # Direct attribute references kept compatible with existing callers/tests
        self.trust_tracker = self._multi_tier_hook.trust_tracker
        self.cluster_defense_aggregator = self._multi_tier_hook.cluster_defense_aggregator
        self.global_defense_aggregator = self._multi_tier_hook.global_defense_aggregator

    @property
    def client_trust_scores(self) -> Dict[int, float]:
        return self._multi_tier_hook.client_trust_scores

    @client_trust_scores.setter
    def client_trust_scores(self, val: Dict[int, float]):
        self._multi_tier_hook.client_trust_scores = val

    @property
    def agent_reputations(self) -> Dict[int, float]:
        """Backward-compatible alias for client_trust_scores."""
        return self._multi_tier_hook.client_trust_scores

    @agent_reputations.setter
    def agent_reputations(self, val: Dict[int, float]):
        self._multi_tier_hook.client_trust_scores = val

    @property
    def reputation_momentum(self) -> float:
        return self._multi_tier_hook.reputation_momentum

    @reputation_momentum.setter
    def reputation_momentum(self, val: float):
        self._multi_tier_hook.reputation_momentum = float(val)

    @property
    def malicious_reputation_threshold(self) -> float:
        return self._multi_tier_hook.malicious_reputation_threshold

    @malicious_reputation_threshold.setter
    def malicious_reputation_threshold(self, val: float):
        self._multi_tier_hook.malicious_reputation_threshold = float(val)
