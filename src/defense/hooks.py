"""Defense hook implementations backed by `src.core.defense_hooks`."""
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.core.aggregator import (
    DeltaSpaceRobustAggregator,
    compute_buffer_slices,
    compute_classifier_slices,
)
from src.core.defense_hooks import (
    DefenseHook,
    NoOpDefenseHook,
    ParameterSlices,
    RoundContext,
    compute_model_parameter_slices,
)
from src.core.interfaces import ClientState
from src.defense.config import DefenseConfig
from src.defense.trust_tracker import TrustTracker


class MultiTierDefenseHook(DefenseHook):
    """Multi-tier Soft-Cosine defense hook backing UnifiedDefendedEngine."""

    def __init__(
        self,
        num_clients: int,
        multihead_model: nn.Module,
        defense_config: DefenseConfig,
    ):
        self.defense_config = defense_config
        self.trust_tracker = TrustTracker()

        buf_slices = compute_buffer_slices(multihead_model)
        cls_slice = compute_classifier_slices(multihead_model)
        norm_k = getattr(defense_config, "norm_bounding_multiplier", 3.0)
        adaptive_temp = getattr(defense_config, "adaptive_temperature", True)
        hard_rej = getattr(defense_config, "hard_rejection_enabled", True)
        hard_thresh = getattr(defense_config, "hard_rejection_threshold", -0.1)

        self.cluster_defense_aggregator = DeltaSpaceRobustAggregator(
            mode="soft_cosine",
            temperature=defense_config.temperature,
            norm_bound_k=norm_k,
            adaptive_temperature=adaptive_temp,
            hard_rejection=hard_rej,
            hard_threshold=hard_thresh,
            buffer_slices=buf_slices,
            classifier_slice=cls_slice,
        )
        self.global_defense_aggregator = DeltaSpaceRobustAggregator(
            mode="soft_cosine",
            temperature=defense_config.temperature,
            norm_bound_k=3.0,
            adaptive_temperature=True,
            hard_rejection=True,
            hard_threshold=-0.1,
            buffer_slices=buf_slices,
            classifier_slice=cls_slice,
        )

        self.client_trust_scores: Dict[int, float] = {cid: 1.0 for cid in range(num_clients)}
        self.reputation_momentum: float = 0.85
        self.malicious_reputation_threshold: float = getattr(
            defense_config, "malicious_reputation_threshold", 0.25
        )

    @staticmethod
    def _is_isolated(state: Optional[ClientState]) -> bool:
        return bool(getattr(state, "is_confirmed_malicious", False)) if state is not None else False

    def _clean_states(self, states: List[ClientState], ctx: RoundContext) -> List[ClientState]:
        return [
            s for s in states
            if not self._is_isolated(s) and not self._is_isolated(ctx.clients_state.get(s.client_id))
        ]

    @staticmethod
    def _stack_active_masks(
        states: List[ClientState], ctx: RoundContext, device: torch.device
    ) -> Optional[torch.Tensor]:
        masks = [ctx.active_masks.get(s.client_id) for s in states]
        if masks and all(m is not None for m in masks):
            return torch.stack(masks).to(device)
        return None

    def _update_trust_scores(
        self,
        round_num: int,
        log_key: int,
        clean_states: List[ClientState],
        deltas: List[torch.Tensor],
        last_trust: Optional[torch.Tensor],
        ctx: RoundContext,
        label: str,
    ):
        if last_trust is None:
            return
        valid_states = [
            s for s, d in zip(clean_states, deltas)
            if not (torch.isnan(d).any() or torch.isinf(d).any())
        ]
        trust_dict = {
            valid_states[i].client_id: float(last_trust[i].item())
            for i in range(min(len(valid_states), len(last_trust)))
        }
        self.trust_tracker.log(round_num, log_key, trust_dict)
        n_members = len(clean_states)
        for cid, t_score in trust_dict.items():
            norm_t = min(1.0, t_score * n_members)
            self.client_trust_scores[cid] = (
                self.reputation_momentum * self.client_trust_scores[cid]
                + (1.0 - self.reputation_momentum) * norm_t
            )
            if self.client_trust_scores[cid] < self.malicious_reputation_threshold:
                ctx.clients_state[cid].is_confirmed_malicious = True
                print(
                    f"[Round {round_num}] {label}: Client {cid} trust score decayed to "
                    f"{self.client_trust_scores[cid]:.3f} < {self.malicious_reputation_threshold} -> isolated."
                )

    def pre_filter_client_update(
        self,
        round_num: int,
        client_id: int,
        state: ClientState,
        delta: torch.Tensor,
        ctx: RoundContext,
    ) -> Tuple[bool, ClientState]:
        has_nan_inf = (
            torch.isnan(delta).any()
            or torch.isinf(delta).any()
            or (
                state.parent_weights is not None
                and (torch.isnan(state.parent_weights).any() or torch.isinf(state.parent_weights).any())
            )
        )
        if has_nan_inf:
            state.is_confirmed_malicious = True
            ctx.clients_state[client_id].is_confirmed_malicious = True
            print(f"[Round {round_num}] SENTINEL GUARD: Client {client_id} gradient explosion -> isolated.")
            return False, state

        if self._is_isolated(state) or self._is_isolated(ctx.clients_state.get(client_id)):
            return False, state

        return True, state

    def filter_clustering_signals(
        self,
        round_num: int,
        signals: Dict[int, torch.Tensor],
        ctx: RoundContext,
    ) -> Dict[int, torch.Tensor]:
        return {
            cid: vec for cid, vec in signals.items()
            if not self._is_isolated(ctx.clients_state.get(cid))
        }

    def aggregate_cluster(
        self,
        round_num: int,
        head_id: int,
        member_states: List[ClientState],
        reference: torch.Tensor,
        ctx: RoundContext,
    ) -> Optional[torch.Tensor]:
        clean = self._clean_states(member_states, ctx)
        if not clean:
            return reference.clone()

        if self.defense_config.defense_scope not in ("cluster", "both"):
            return ctx.default_aggregator.aggregate(clean)

        delta_ref = (
            ctx.root_reference
            if all(s.parent_weights is None for s in clean)
            else reference
        )
        p_deltas = [s.weights - delta_ref for s in clean]
        stacked_masks = self._stack_active_masks(clean, ctx, delta_ref.device)
        agg_delta = self.cluster_defense_aggregator.aggregate_deltas(
            p_deltas, reference=delta_ref, active_masks=stacked_masks
        )
        self._update_trust_scores(
            round_num=round_num,
            log_key=head_id,
            clean_states=clean,
            deltas=p_deltas,
            last_trust=self.cluster_defense_aggregator.get_last_trust_scores(),
            ctx=ctx,
            label="TRUST ISOLATION",
        )
        return delta_ref + agg_delta

    def aggregate_global(
        self,
        round_num: int,
        client_states: List[ClientState],
        reference: torch.Tensor,
        ctx: RoundContext,
    ) -> Optional[torch.Tensor]:
        clean = self._clean_states(client_states, ctx)
        if not clean:
            return reference.clone()

        if self.defense_config.defense_scope not in ("global", "both"):
            return ctx.default_aggregator.aggregate(clean)

        r_deltas = [s.weights - reference for s in clean]
        stacked_masks = self._stack_active_masks(clean, ctx, reference.device)
        agg_delta = self.global_defense_aggregator.aggregate_deltas(
            r_deltas, reference=reference, active_masks=stacked_masks
        )
        self._update_trust_scores(
            round_num=round_num,
            log_key=-1,
            clean_states=clean,
            deltas=r_deltas,
            last_trust=self.global_defense_aggregator.get_last_trust_scores(),
            ctx=ctx,
            label="GLOBAL TRUST ISOLATION",
        )
        return reference + agg_delta

    def get_round_metrics(self, round_num: int, ctx: RoundContext) -> Dict[str, Any]:
        isolated = sum(1 for st in ctx.clients_state.values() if self._is_isolated(st))
        return {"isolated_clients": int(isolated)}
