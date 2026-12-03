"""Tests for the modular DefenseHook interface and UnifiedDefendedEngine integration."""

import os
import sys

import torch
from torch.utils.data import TensorDataset
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.baselines.experiment_configs import _TOPO_V4_BASE_PARAMS, create_byzantine_config
from src.core.aggregator import FedAvgAggregator
from src.core.hierarchical_ensemble_engine import HierarchicalEnsembleEngine
from src.core.model import (
    MultiHeadMobileNetV3Small,
    MultiHeadResNet9,
    MultiHeadSimpleCNN,
    model_to_vector,
)
from src.core.unified_defended_engine import UnifiedDefendedEngine
from src.config import ClientConfig, EnvironmentConfig, SimulationConfig, TopologyConfig
from src.data.dataset import ClientDataset, FastDataset
from src.defense import DefenseConfig, DefenseHook, RoundContext, compute_model_parameter_slices
from src.topologies.hierarchical import HierarchicalTopology


@pytest.mark.parametrize(
    "model_cls",
    [MultiHeadSimpleCNN, MultiHeadResNet9, MultiHeadMobileNetV3Small],
)
def test_parameter_slices_partition_complete(model_cls):
    model = model_cls(in_channels=3, num_classes=10)
    total_len = model_to_vector(model).numel()
    slices = compute_model_parameter_slices(model)

    assert len(slices.backbone) > 0
    assert len(slices.root_head) > 0
    assert len(slices.parent_head) > 0
    assert len(slices.local_head) > 0
    assert slices.primary_classifier is not None

    covered = []
    for span in (
        slices.backbone
        + slices.root_head
        + slices.parent_head
        + slices.local_head
        + slices.buffers
    ):
        s, e = span
        assert 0 <= s < e <= total_len
        covered.extend(range(s, e))

    assert len(covered) == total_len
    assert set(covered) == set(range(total_len))


class _RecordingDefenseHook(DefenseHook):
    def __init__(self, drop_client_id: int = 0):
        self.drop_client_id = drop_client_id
        self.pre_filter_calls = []
        self.cluster_signal_keys = []
        self.cluster_agg_members = {}
        self.global_agg_clients = []
        self.saw_param_slices = False

    def pre_filter_client_update(self, round_num, client_id, state, delta, ctx: RoundContext):
        self.pre_filter_calls.append(client_id)
        if ctx.param_slices is not None and len(ctx.param_slices.backbone) > 0:
            self.saw_param_slices = True
        if client_id == self.drop_client_id:
            state.is_confirmed_malicious = True
            return False, state
        return True, state

    def filter_clustering_signals(self, round_num, signals, ctx: RoundContext):
        filtered = {cid: v for cid, v in signals.items() if cid != self.drop_client_id}
        self.cluster_signal_keys.append(sorted(filtered.keys()))
        return filtered

    def aggregate_cluster(self, round_num, head_id, member_states, reference, ctx: RoundContext):
        self.cluster_agg_members[head_id] = [s.client_id for s in member_states]
        return ctx.default_aggregator.aggregate(member_states)

    def aggregate_global(self, round_num, client_states, reference, ctx: RoundContext):
        self.global_agg_clients = [s.client_id for s in client_states]
        return ctx.default_aggregator.aggregate(client_states)

    def get_round_metrics(self, round_num, ctx: RoundContext):
        return {"custom_hook_dropped": self.drop_client_id}


def test_custom_defense_hook_callbacks_and_filtering():
    sim_cfg = SimulationConfig(
        num_rounds=2,
        eval_interval=1,
        topology=TopologyConfig(
            type="hierarchical_ensemble",
            params={"num_clusters": 2, "cluster_method": "update_similarity", "warmup_min_rounds": 1, "warmup_max_rounds": 1},
        ),
        clients=ClientConfig(
            num_clients=4,
            model_name="simple_cnn",
            compute_optimization_mode="shared_backbone",
            hierarchical_ensemble=True,
            use_ensemble=True,
            local_steps=1,
            total_local_steps=1,
        ),
        env=EnvironmentConfig(seed=42, dataset="synthetic"),
    )
    topo = HierarchicalTopology(num_clusters=2)
    topo.build(num_clients=4, seed=42)
    hook = _RecordingDefenseHook(drop_client_id=0)
    engine = HierarchicalEnsembleEngine(sim_cfg, topo, FedAvgAggregator(), device="cpu", defense_hook=hook)

    x = torch.randn(40, 1, 28, 28)
    y = torch.randint(0, 10, (40,))
    fd = FastDataset(TensorDataset(x, y), device="cpu")
    engine.client_train_datasets = [ClientDataset(fd, list(range(i * 10, (i + 1) * 10))) for i in range(4)]
    engine.client_test_datasets = [ClientDataset(fd, list(range(i * 10, (i + 1) * 10))) for i in range(4)]

    engine.run_round(1)

    assert sorted(hook.pre_filter_calls) == [0, 1, 2, 3]
    assert hook.saw_param_slices is True
    assert 0 not in engine.all_client_deltas
    assert 0 not in hook.global_agg_clients
    assert sorted(hook.global_agg_clients) == [1, 2, 3]
    for members in hook.cluster_agg_members.values():
        assert 0 not in members
    assert len(hook.cluster_signal_keys) > 0
    assert 0 not in hook.cluster_signal_keys[-1]
    assert engine.metrics.history[-1]["custom_hook_dropped"] == 0


def test_unified_defended_engine_inherits_v4_features(tmp_path):
    cfg = create_byzantine_config(
        method_id="topo_v4_defended",
        attack_type="label_flip",
        byzantine_rate=0.0,
        regime_id="moderate",
        base_defaults={
            "dataset": "cifar100",
            "model_name": "resnet9",
            "num_clients": 6,
            "local_lr": 0.05,
            "local_steps": 3,
            "num_rounds": 2,
            "eval_interval": 1,
            "train_subset": 240,
            "test_subset": 120,
            "data_dir": os.path.join(_ROOT, "data"),
        },
        output_dir=str(tmp_path),
    )
    cfg.clients.participation_fraction = 0.67
    cfg.clients.local_batch_size = 16
    topo = HierarchicalTopology(num_clusters=3)
    topo.build(num_clients=6, seed=42)
    def_cfg = DefenseConfig(defense_mode="soft_cosine", temperature=0.5, defense_scope="both")
    engine = UnifiedDefendedEngine(cfg, topo, FedAvgAggregator(), device="cpu", defense_config=def_cfg)
    engine.run()

    last = engine.metrics.history[-1]
    assert last["evaluated"] is True
    assert "isolated_clients" in last
    assert last["isolated_clients"] == 0
    assert "cluster_churn_mean" in last
    assert "loo_parent_active_rate" in last
    assert not torch.isnan(engine.server_weights).any()
