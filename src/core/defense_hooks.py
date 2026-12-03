"""Core defense plugin contract for HierarchicalEnsembleEngine.

Kept dependency-free of `src.defense.engine` so `HierarchicalEnsembleEngine`
and external defense modules can import `DefenseHook` without circular imports.
Re-exported from `src.defense.hooks` and `src.defense`.
"""
from abc import ABC
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.core.aggregator import compute_classifier_slices
from src.core.interfaces import Aggregator, ClientState


@dataclass
class ParameterSlices:
    """Coordinate ranges of model_to_vector entries grouped by semantic role."""

    backbone: List[Tuple[int, int]]
    root_head: List[Tuple[int, int]]
    parent_head: List[Tuple[int, int]]
    local_head: List[Tuple[int, int]]
    buffers: List[Tuple[int, int]]
    primary_classifier: Optional[Tuple[int, int]]


def compute_model_parameter_slices(model: nn.Module) -> ParameterSlices:
    """Partition `model.state_dict()` coordinate ranges in `model_to_vector` order."""
    param_keys = {k for k, _ in model.named_parameters()}
    backbone: List[Tuple[int, int]] = []
    root_head: List[Tuple[int, int]] = []
    parent_head: List[Tuple[int, int]] = []
    local_head: List[Tuple[int, int]] = []
    buffers: List[Tuple[int, int]] = []

    offset = 0
    for key, val in model.state_dict().items():
        numel = int(val.numel())
        span = (offset, offset + numel)
        if key not in param_keys:
            buffers.append(span)
        elif key.startswith("fc2_root.") or key.startswith("classifier_root."):
            root_head.append(span)
        elif key.startswith("fc2_parent.") or key.startswith("classifier_parent."):
            parent_head.append(span)
        elif key.startswith("fc2_local.") or key.startswith("classifier_local."):
            local_head.append(span)
        else:
            backbone.append(span)
        offset += numel

    return ParameterSlices(
        backbone=backbone,
        root_head=root_head,
        parent_head=parent_head,
        local_head=local_head,
        buffers=buffers,
        primary_classifier=compute_classifier_slices(model),
    )


@dataclass
class RoundContext:
    """Shared per-round metadata and parameter slices passed to DefenseHook callbacks."""

    round_num: int
    participants: List[int]
    num_total_clients: int
    root_reference: torch.Tensor
    parent_references: Dict[int, torch.Tensor]
    default_aggregator: Aggregator
    clients_state: Dict[int, ClientState]
    param_slices: Optional[ParameterSlices] = None
    active_masks: Dict[int, torch.Tensor] = field(default_factory=dict)


class DefenseHook(ABC):
    """Plugin interface for Byzantine detection and robust aggregation in FedHEP."""

    def pre_filter_client_update(
        self,
        round_num: int,
        client_id: int,
        state: ClientState,
        delta: torch.Tensor,
        ctx: RoundContext,
    ) -> Tuple[bool, ClientState]:
        """Inspect a client's round update before clustering and aggregation."""
        return True, state

    def filter_clustering_signals(
        self,
        round_num: int,
        signals: Dict[int, torch.Tensor],
        ctx: RoundContext,
    ) -> Dict[int, torch.Tensor]:
        """Sanitize or filter client update deltas passed to adaptive clustering."""
        return signals

    def aggregate_cluster(
        self,
        round_num: int,
        head_id: int,
        member_states: List[ClientState],
        reference: torch.Tensor,
        ctx: RoundContext,
    ) -> Optional[torch.Tensor]:
        """Aggregate cluster-tier updates; return None to fall back to engine default."""
        return None

    def aggregate_global(
        self,
        round_num: int,
        client_states: List[ClientState],
        reference: torch.Tensor,
        ctx: RoundContext,
    ) -> Optional[torch.Tensor]:
        """Aggregate global root-tier updates; return None to fall back to engine default."""
        return None

    def get_round_metrics(self, round_num: int, ctx: RoundContext) -> Dict[str, Any]:
        """Return optional defense telemetry merged into the round metrics log."""
        return {}


class NoOpDefenseHook(DefenseHook):
    """Default zero-overhead pass-through hook for undefended FedHEP runs."""
