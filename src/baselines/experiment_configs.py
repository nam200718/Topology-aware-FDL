"""Experiment definitions and configurations for CIFAR-100 baseline comparisons.

Restricted to exactly the 5 target baselines + proposed Topo method:
1. FedAvg
2. FedProx
3. Multi-Krum
4. SCAFFOLD
5. Ditto
6. Proposed Topo (HEP-FL / Defended HEP-FL)
"""
from typing import Dict, Any, List, Optional
from src.baselines.config import BaselineSimulationConfig, BaselineClientConfig
from src.config import TopologyConfig, RobustnessConfig, NonIIDConfig, EnvironmentConfig

# ============================================================
# DATASET DEFAULTS: CIFAR-100 (100 classes, 3x32x32)
# ============================================================
CIFAR100_DEFAULTS = dict(
    dataset="cifar100",
    model_name="resnet9",
    num_clients=15,
    local_lr=0.05,
    local_steps=3,
    num_rounds=20,
    eval_interval=5,
    train_subset=10000,
    test_subset=3000,
)

# Full evaluation defaults (for final paper tables)
CIFAR100_FULL_DEFAULTS = dict(
    dataset="cifar100",
    model_name="resnet9",
    num_clients=15,
    local_lr=0.05,
    local_steps=3,
    num_rounds=50,
    eval_interval=5,
    train_subset=None,
    test_subset=None,
)

# FEMNIST evaluation defaults (62 classes, 1x28x28, ResNet-9)
FEMNIST_DEFAULTS = dict(
    dataset="femnist",
    model_name="resnet9",
    num_clients=15,
    local_lr=0.02,
    local_steps=3,
    num_rounds=25,
    eval_interval=5,
    train_subset=15000,
    test_subset=3000,
)

_TOPO_V4_BASE_PARAMS = {
    "num_clusters": 3,
    "cluster_method": "update_similarity",
    "defense_mode": "none",
    "total_local_steps": 3,
    "ensemble_distillation": False,
    "hep_slim_state": True,
    "hep_exclude_local_upload": True,
    "hep_cached_spec": True,
    "hep_cache_bn_eval": False,
    "cached_head_epochs": 0,
    "head_logit_adjust_tau": 0.0,
    "aclm_freq_gamma": 0.0,
    "hep_norm_blend_logits": True,
    "hep_server_anchored_alpha": True,
    "hep_exact_simplex_alpha": True,
    "hep_hungarian_recluster": True,
    "hep_loo_parent_gate": True,
    "hep_inline_cache_collab": True,
    "hep_map_simplex_prior": True,
    "hep_root_head_clustering": True,
    "parent_gate_min_gap": 0.0,
    "s_afr_enabled": True,
    "s_afr_fade_tau": 0.0,
    "cluster_momentum_beta": -1.0,
}

_TOPO_V51_BASE_PARAMS = {
    **_TOPO_V4_BASE_PARAMS,
    "hep_root_loss_mode": "balanced_softmax",
    "hep_detach_local_backbone": True,
}

_TOPO_V62_BASE_PARAMS = {
    **_TOPO_V51_BASE_PARAMS,
    "hep_root_head_geometry": "cosine",
    "hep_root_cosine_scale": 0.0,
    "hep_server_momentum": -1.0,
    "hep_oof_simplex": True,
    "s_afr_staleness_window": 0,
    "s_afr_fade_tau": 0.0,
    "iid_route_threshold": 0.0,
    "hep_parent_loss_mode": "balanced_softmax",
    "hep_parent_row_agg": True,
    "hep_proportional_parent_bypass": True,
    "hep_cluster_strip_decay": True,
    "hep_warm_start_parent": True,
}

_TOPO_V62_MOD_PARAMS = {
    **_TOPO_V62_BASE_PARAMS,
    "hep_dynamic_clustering_mode": "modularity",
    "hep_cluster_signal_mode": "row_profile",
    "hep_per_client_parent_gate": True,
    "hep_recluster_post_agg": True,
    "hep_cluster_hysteresis": 0.02,
}


# ============================================================
# TARGET METHODS: Exactly 5 Baselines + Proposed Topo
# ============================================================
METHODS = [
    {
        "id": "fedavg",
        "label": "FedAvg",
        "topo": "star",
        "pers": "none",
        "description": "Canonical Federated Averaging (McMahan et al., 2017)",
    },
    {
        "id": "fedprox",
        "label": "FedProx",
        "topo": "star",
        "pers": "fedprox",
        "params": {"fedprox_mu": 0.01},
        "description": "Proximal regularization against client drift (Li et al., 2020)",
    },
    {
        "id": "multikrum",
        "label": "Multi-Krum",
        "topo": "star",
        "pers": "none",
        "params": {"krum_num_selected": 3},
        "description": "Byzantine-resilient Multi-Krum aggregation (Blanchard et al., 2017)",
    },
    {
        "id": "scaffold",
        "label": "SCAFFOLD",
        "topo": "star",
        "pers": "scaffold",
        "description": "Stochastic controlled averaging with control variates (Karimireddy et al., 2020)",
    },
    {
        "id": "ditto",
        "label": "Ditto",
        "topo": "star",
        "pers": "ditto",
        "params": {"ditto_lambda": 0.05},
        "description": "Personalized FL via local model proximal anchor (Li et al., 2021)",
    },
    {
        "id": "fedrep",
        "label": "FedRep",
        "topo": "star",
        "pers": "fedrep",
        "params": {"fedrep_head_epochs": 1},
        "description": "Federated representation learning with persistent private classifier head (Collins et al., 2021)",
    },
    {
        "id": "fedavg_ft",
        "label": "FedAvg-FT",
        "topo": "star",
        "pers": "fedavg_ft",
        "params": {"ft_epochs": 3},
        "description": "FedAvg with per-client local fine-tuning at evaluation",
    },
    {
        "id": "fedrs",
        "label": "FedRS",
        "topo": "star",
        "pers": "fedrs",
        "params": {"fedrs_alpha": 0.5},
        "description": "Federated Learning with Restricted Softmax (Li & Zhan, KDD 2021)",
    },
    {
        "id": "fedbabu",
        "label": "FedBABU",
        "topo": "star",
        "pers": "fedbabu",
        "params": {"babu_finetune_epochs": 3},
        "description": "Body-only federated training with frozen random head and deployment fine-tuning (Oh et al., ICLR 2022)",
    },
    {
        "id": "fedrod",
        "label": "FedRoD",
        "topo": "star",
        "pers": "fedrod",
        "params": {},
        "description": "Dual generic (Balanced Softmax) + personalized residual head FL (Chen & Chao, ICLR 2022)",
    },
    {
        "id": "ifca",
        "label": "IFCA",
        "topo": "star",
        "pers": "ifca",
        "params": {"num_clusters": 3},
        "description": "Iterative Federated Clustering Algorithm with K=3 cluster models (Ghosh et al., NeurIPS 2020)",
    },
    {
        "id": "topo",
        "label": "Proposed Topo (FedHEP)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {"num_clusters": 3, "cluster_method": "update_similarity", "defense_mode": "none"},
        "description": "Topology-aware Hierarchical Ensemble Partitioning (FedHEP)",
    },
    {
        "id": "topo_v3",
        "label": "FedHEP v3",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            "num_clusters": 3,
            "cluster_method": "update_similarity",
            "defense_mode": "none",
            "total_local_steps": 3,
            "hep_slim_state": True,
            "hep_exclude_local_upload": True,
            "hep_cached_spec": True,
            "cached_head_epochs": 4,
            "head_logit_adjust_tau": 1.0,
            "hep_fit_ensemble_alpha": True,
            "parent_gate_min_gap": 0.05,
        },
        "description": "FedHEP v3: cached-feature head training, head-only client state, fitted blend, gated Parent tier",
    },
    {
        "id": "topo_v4",
        "label": "FedHEP v4",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": dict(_TOPO_V4_BASE_PARAMS),
        "description": "Lean FedHEP v4: 1 structural param (K), zero magic numbers, bn_eval=False, unweighted ACLM, normalized server-anchored NLL simplex, Hungarian + LOO gate",
    },
    {
        "id": "topo_v4_defended",
        "label": "Defended FedHEP v4",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {**_TOPO_V4_BASE_PARAMS, "defense_mode": "soft_cosine"},
        "description": "Defended Lean FedHEP v4 with Skew-Calibrated Soft Cosine Filtering (SCCF) and Trust Isolation",
    },
    {
        "id": "topo_v4_no_aclm",
        "label": "FedHEP v4 (w/o ACLM)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "active_class_loss_mask": False,
            "active_class_inference_mask": False,
        },
        "description": "Ablation (v4): FedHEP v4 without Active-Class Logit Masking",
    },
    {
        "id": "topo_v4_no_parent",
        "label": "FedHEP v4 (w/o Parent Head)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "enable_parent_head": False,
        },
        "description": "Ablation (v4): 2-tier Bipartite FedHEP v4 (Root + Local, without Parent Head)",
    },
    {
        "id": "topo_v4_k1",
        "label": "FedHEP v4 (K=1 Grand Coalition)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "num_clusters": 1,
            "hep_loo_parent_gate": False,
            "parent_gate_min_gap": None,
        },
        "description": "Cluster Valuation (v4): Single grand coalition without peer sub-coalitions (K=1)",
    },
    {
        "id": "topo_v4_oracle_k3",
        "label": "FedHEP v4 (K=3 Oracle Bound)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "num_clusters": 3,
            "cluster_method": "label_aware",
        },
        "description": "Cluster Valuation (v4): Theoretical Pareto upper bound via ground-truth label distribution clustering",
    },
    {
        "id": "topo_v4_no_hungarian",
        "label": "FedHEP v4 (w/o Hungarian)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_hungarian_recluster": False,
        },
        "description": "Ablation (v4): Disable Hungarian cluster-ID alignment across re-clustering steps",
    },
    {
        "id": "topo_v4_no_loo_gate",
        "label": "FedHEP v4 (w/o LOO Gate)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_loo_parent_gate": False,
        },
        "description": "Ablation (v4): Disable Leave-One-Out parent-tier separability gate",
    },
    {
        "id": "topo_v4_bal_root",
        "label": "FedHEP v4 (Balanced Root)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_root_loss_mode": "balanced_softmax",
        },
        "description": "v5 Lever 1: Train fc2_root with Balanced Softmax log-prior adjustment",
    },
    {
        "id": "topo_v51_bal_dl",
        "label": "FedHEP v5.1 (Bal + DetachL)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_root_loss_mode": "balanced_softmax",
            "hep_detach_local_backbone": True,
        },
        "description": "Pruned v5.1 online: Balanced Softmax Root + detached Local head",
    },
    {
        "id": "topo_v6_dyn_autok",
        "label": "FedHEP v6 (Auto-K + Bypass)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V51_BASE_PARAMS,
            "hep_dynamic_clustering_mode": "auto_k",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
        },
        "description": "v6-P1 Lever: Null-calibrated auto-K dendrogram clustering + row-profile fingerprint + per-client Parent bypass + post-agg recluster",
    },
    {
        "id": "topo_v6_dyn_mod",
        "label": "FedHEP v6 (Modularity)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V51_BASE_PARAMS,
            "hep_dynamic_clustering_mode": "modularity",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
        },
        "description": "v6-P1 Lever: Modularity-based dynamic community clustering + row-profile + per-client Parent bypass + post-agg recluster",
    },
    {
        "id": "topo_v6_soft_graph",
        "label": "FedHEP v6 (Soft Graph)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V51_BASE_PARAMS,
            "hep_dynamic_clustering_mode": "soft_graph",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
        },
        "description": "v6-P1 Lever: Continuous soft-graph Parent synthesis + row-profile + per-client Parent bypass + post-agg update",
    },
    {
        "id": "topo_v6_parent_row",
        "label": "FedHEP v6 (Parent Bal+RowAgg)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V51_BASE_PARAMS,
            "hep_parent_loss_mode": "balanced_softmax",
            "hep_parent_row_agg": True,
        },
        "description": "v6-P1 Lever: Balanced Softmax on fc2_parent + row-wise active-delta Parent aggregation",
    },
    {
        "id": "topo_v6_oof",
        "label": "FedHEP v6 (OOF Simplex)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V51_BASE_PARAMS,
            "hep_oof_simplex": True,
        },
        "description": "v6-P1 Lever: Leak-free 80/20 out-of-fold simplex fitting",
    },
    {
        "id": "topo_v6_p1_autok",
        "label": "FedHEP v6-P1 (Auto-K)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V51_BASE_PARAMS,
            "hep_dynamic_clustering_mode": "auto_k",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
            "hep_parent_loss_mode": "balanced_softmax",
            "hep_parent_row_agg": True,
            "hep_oof_simplex": True,
        },
        "description": "Full FedHEP v6-P1 (Auto-K): dynamic auto-K + Parent Bal/RowAgg + OOF simplex",
    },
    {
        "id": "topo_v6_p1_mod",
        "label": "FedHEP v6-P1 (Modularity)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V51_BASE_PARAMS,
            "hep_dynamic_clustering_mode": "modularity",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
            "hep_parent_loss_mode": "balanced_softmax",
            "hep_parent_row_agg": True,
            "hep_oof_simplex": True,
        },
        "description": "Full FedHEP v6-P1 (Modularity): modularity communities + Parent Bal/RowAgg + OOF simplex",
    },
    {
        "id": "topo_v6_p1_graph",
        "label": "FedHEP v6-P1 (Soft Graph)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V51_BASE_PARAMS,
            "hep_dynamic_clustering_mode": "soft_graph",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
            "hep_parent_loss_mode": "balanced_softmax",
            "hep_parent_row_agg": True,
            "hep_oof_simplex": True,
        },
        "description": "Full FedHEP v6-P1 (Soft Graph): soft-graph Parent + Parent Bal/RowAgg + OOF simplex",
    },
    {
        "id": "topo_v6_fedavgm",
        "label": "FedHEP v6 (Auto FedAvgM)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V51_BASE_PARAMS,
            "hep_server_momentum": -1.0,
        },
        "description": "v6-P2 Lever: Parameter-free cosine-aligned server momentum on backbone + root_head slices only",
    },
    {
        "id": "topo_v6_cosine_root",
        "label": "FedHEP v6 (Cosine Root)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V51_BASE_PARAMS,
            "hep_root_head_geometry": "cosine",
            "hep_root_cosine_scale": 0.0,
        },
        "description": "v6-P2 Lever: Weight- and feature-normalized cosine classifier on fc2_root (auto sqrt(d) scale)",
    },
    {
        "id": "topo_v6_p12_autok_cos",
        "label": "FedHEP v6-P12 (Auto-K + Cos + M)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V51_BASE_PARAMS,
            "hep_dynamic_clustering_mode": "auto_k",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
            "hep_parent_loss_mode": "balanced_softmax",
            "hep_parent_row_agg": True,
            "hep_oof_simplex": True,
            "hep_server_momentum": -1.0,
            "hep_root_head_geometry": "cosine",
            "hep_root_cosine_scale": 0.0,
        },
        "description": "FedHEP v6-P1+P2: Auto-K dynamic clustering + Parent Bal/RowAgg + OOF + Auto FedAvgM + Auto Cosine Root",
    },
    {
        "id": "topo_v61_cos_mod_m_oof",
        "label": "FedHEP v6.1 (Cosine + Mod + M + OOF)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V51_BASE_PARAMS,
            "hep_root_head_geometry": "cosine",
            "hep_root_cosine_scale": 0.0,
            "hep_server_momentum": -1.0,
            "hep_dynamic_clustering_mode": "modularity",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
            "hep_oof_simplex": True,
        },
        "description": "FedHEP v6.1: Auto Cosine Root + Modularity adaptive clustering + Auto FedAvgM + OOF Simplex",
    },
    {
        "id": "topo_v61_cos_graph_m",
        "label": "FedHEP v6.1 (Cosine + Graph + RowAgg + M + OOF)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V51_BASE_PARAMS,
            "hep_root_head_geometry": "cosine",
            "hep_root_cosine_scale": 0.0,
            "hep_server_momentum": -1.0,
            "hep_dynamic_clustering_mode": "soft_graph",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
            "hep_parent_loss_mode": "balanced_softmax",
            "hep_parent_row_agg": True,
            "hep_oof_simplex": True,
        },
        "description": "FedHEP v6.1: Auto Cosine Root + Soft-Graph Parent + Parent Bal/RowAgg + Auto FedAvgM + OOF Simplex",
    },
    {
        "id": "topo_v62_no_parent",
        "label": "FedHEP v6.2 (No Parent, 2-Tier)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V62_BASE_PARAMS,
            "enable_parent_head": False,
            "hep_root_head_clustering": False,
            "parent_gate_min_gap": None,
        },
        "description": "v6.2 Parent Ablation: 2-tier (Root + Local) with proportional Parent bypass",
    },
    {
        "id": "topo_v62_random_parent",
        "label": "FedHEP v6.2 (Random Parent K=5)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V62_BASE_PARAMS,
            "cluster_method": "random",
            "num_clusters": 5,
            "hep_root_head_clustering": False,
            "hep_loo_parent_gate": False,
            "parent_gate_min_gap": None,
        },
        "description": "v6.2 Parent Ablation: Random static K=5 cluster Parent heads (negative control)",
    },
    {
        "id": "topo_v62_fixed_k3",
        "label": "FedHEP v6.2 (Fixed K=3)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V62_BASE_PARAMS,
            "hep_dynamic_clustering_mode": "fixed",
            "num_clusters": 3,
        },
        "description": "v6.2 Parent Ablation: Fixed K=3 update-similarity clustering",
    },
    {
        "id": "topo_v62_dyn_mod",
        "label": "FedHEP v6.2 (Modularity)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V62_BASE_PARAMS,
            "hep_dynamic_clustering_mode": "modularity",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
            "hep_cluster_hysteresis": 0.02,
        },
        "description": "v6.2 Final: Cosine Root + Modularity dynamic clustering + decay-strip + warm-start + hysteresis",
    },
    {
        "id": "topo_v62_dyn_autok",
        "label": "FedHEP v6.2 (Auto-K)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V62_BASE_PARAMS,
            "hep_dynamic_clustering_mode": "auto_k",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
            "hep_cluster_hysteresis": 0.02,
        },
        "description": "v6.2 Final: Cosine Root + Auto-K dynamic clustering + decay-strip + warm-start + hysteresis",
    },
    {
        "id": "topo_v62_soft_graph",
        "label": "FedHEP v6.2 (Soft Graph)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V62_BASE_PARAMS,
            "hep_dynamic_clustering_mode": "soft_graph",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
            "hep_soft_graph_adaptive": True,
        },
        "description": "v6.2 Final: Cosine Root + Adaptive Soft-Graph Parent + decay-strip + proportional bypass",
    },
    {
        "id": "topo_v62_oracle",
        "label": "FedHEP v6.2 (Oracle Communities)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V62_BASE_PARAMS,
            "cluster_method": "label_aware",
            "num_clusters": 5,
            "hep_root_head_clustering": False,
            "hep_loo_parent_gate": False,
            "parent_gate_min_gap": None,
        },
        "description": "v6.2 Parent Ablation: Oracle label-distribution clustering matched to true community count",
    },
    {
        "id": "topo_v62_abl_linear_root",
        "label": "FedHEP v6.2 (w/o Cosine Root)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {**_TOPO_V62_MOD_PARAMS, "hep_root_head_geometry": "linear"},
        "description": "Track 4 Ablation: Linear Root head instead of Cosine Root",
    },
    {
        "id": "topo_v62_abl_ce_root",
        "label": "FedHEP v6.2 (w/o Bal Softmax Root)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {**_TOPO_V62_MOD_PARAMS, "hep_root_loss_mode": "ce"},
        "description": "Track 4 Ablation: Standard CE on Root head instead of Balanced Softmax",
    },
    {
        "id": "topo_v62_abl_joint_local",
        "label": "FedHEP v6.2 (w/o Detach Local)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {**_TOPO_V62_MOD_PARAMS, "hep_detach_local_backbone": False},
        "description": "Track 4 Ablation: Allow Local head gradients into shared backbone",
    },
    {
        "id": "topo_v62_abl_no_row_agg",
        "label": "FedHEP v6.2 (w/o Parent Bal+RowAgg)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {**_TOPO_V62_MOD_PARAMS, "hep_parent_loss_mode": "aclm", "hep_parent_row_agg": False},
        "description": "Track 4 Ablation: ACLM Parent loss and standard FedAvg Parent aggregation",
    },
    {
        "id": "topo_v62_abl_no_warmstart",
        "label": "FedHEP v6.2 (w/o Warm-Start Parent)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {**_TOPO_V62_MOD_PARAMS, "hep_warm_start_parent": False},
        "description": "Track 4 Ablation: Initialize newly formed cluster heads from server_weights",
    },
    {
        "id": "topo_v62_abl_no_prop_bypass",
        "label": "FedHEP v6.2 (w/o Prop Bypass)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {**_TOPO_V62_MOD_PARAMS, "hep_proportional_parent_bypass": False},
        "description": "Track 4 Ablation: Legacy Parent bypass shifting 100% of Parent weight to Root",
    },
    {
        "id": "topo_v62_abl_no_aclm",
        "label": "FedHEP v6.2 (w/o ACLM)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V62_MOD_PARAMS,
            "active_class_loss_mask": False,
            "active_class_inference_mask": False,
        },
        "description": "Track 4 Ablation: Disable Active-Class Logit Masking",
    },
    {
        "id": "topo_v62_abl_no_safr",
        "label": "FedHEP v6.2 (w/o S-AFR)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {**_TOPO_V62_MOD_PARAMS, "s_afr_enabled": False},
        "description": "Track 4 Ablation: Disable Staleness-Aware Fallback Routing",
    },
    {
        "id": "topo_v62_abl_no_server_mom",
        "label": "FedHEP v6.2 (w/o Auto Server Momentum)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {**_TOPO_V62_MOD_PARAMS, "hep_server_momentum": 0.0},
        "description": "Track 4 Ablation: Disable parameter-free cosine-aligned server momentum",
    },
    {
        "id": "topo_v62_abl_no_oof",
        "label": "FedHEP v6.2 (w/o OOF Simplex)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {**_TOPO_V62_MOD_PARAMS, "hep_oof_simplex": False},
        "description": "Track 4 Ablation: Fit MAP-KL simplex in-sample instead of 80/20 out-of-fold",
    },
    # --- [EXPERIMENTAL / WIP] Opt-in A/B test presets (not finalized defaults; detach_p disproven, v63 unseen-only S-AFR untested) ---
    {
        "id": "topo_v62_mod_detach_p",
        "label": "FedHEP v6.2 (Modularity + Detach Parent)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {**_TOPO_V62_MOD_PARAMS, "hep_detach_parent_backbone": True},
        "description": "[EXPERIMENTAL / WIP] A/B Test: Detach fc2_parent gradients from shared backbone (Modularity)",
    },
    {
        "id": "topo_v62_sg_detach_p",
        "label": "FedHEP v6.2 (Soft Graph + Detach Parent)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V62_BASE_PARAMS,
            "hep_dynamic_clustering_mode": "soft_graph",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
            "hep_soft_graph_adaptive": True,
            "hep_detach_parent_backbone": True,
        },
        "description": "[EXPERIMENTAL / WIP] A/B Test: Detach fc2_parent gradients from shared backbone (Soft Graph)",
    },
    {
        "id": "topo_v62_no_parent_v63",
        "label": "FedHEP v6.3 (No Parent, Unseen-Only S-AFR)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V62_BASE_PARAMS,
            "enable_parent_head": False,
            "hep_root_head_clustering": False,
            "parent_gate_min_gap": None,
            "s_afr_unseen_only": True,
        },
        "description": "[EXPERIMENTAL / WIP] A/B Test: 2-tier (Root + Local) with S-AFR restricted to unseen holdout clients",
    },
    {
        "id": "topo_v62_mod_v63",
        "label": "FedHEP v6.3 (Modularity + DetachP + Unseen S-AFR)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V62_MOD_PARAMS,
            "hep_detach_parent_backbone": True,
            "s_afr_unseen_only": True,
        },
        "description": "[EXPERIMENTAL / WIP] A/B Test: Modularity with detached Parent head and unseen-only S-AFR",
    },
    {
        "id": "topo_v62_sg_v63",
        "label": "FedHEP v6.3 (Soft Graph + DetachP + Unseen S-AFR)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V62_BASE_PARAMS,
            "hep_dynamic_clustering_mode": "soft_graph",
            "hep_cluster_signal_mode": "row_profile",
            "hep_per_client_parent_gate": True,
            "hep_recluster_post_agg": True,
            "hep_soft_graph_adaptive": True,
            "hep_detach_parent_backbone": True,
            "s_afr_unseen_only": True,
        },
        "description": "[EXPERIMENTAL / WIP] A/B Test: Soft Graph with detached Parent head and unseen-only S-AFR",
    },
    # --- End [EXPERIMENTAL / WIP] presets ---
    {
        "id": "topo_legacy",
        "label": "FedHEP (Legacy v1)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            "num_clusters": 3,
            "cluster_method": "update_similarity",
            "defense_mode": "none",
            "total_local_steps": 5,
            "high_cardinality_two_stage": False,
            "ensemble_distillation": False,
            "head_training_schedule": "piecewise",
            "s_afr_enabled": False,
            "dynamic_temperature": False,
        },
        "description": "Legacy FedHEP prior to latency & root-distillation upgrades",
    },
    {
        "id": "topo_defended",
        "label": "Proposed Topo (Defended FedHEP)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {"num_clusters": 3, "cluster_method": "update_similarity", "defense_mode": "soft_cosine"},
        "description": "Topology-aware Hierarchical Ensemble with Byzantine Defense (Defended FedHEP)",
    },
    {
        "id": "topo_no_aclm",
        "label": "FedHEP (w/o ACLM)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            "num_clusters": 3,
            "cluster_method": "update_similarity",
            "active_class_loss_mask": False,
            "active_class_inference_mask": False,
        },
        "description": "Ablation: FedHEP without Active-Class Logit Masking",
    },
    {
        "id": "topo_no_parent",
        "label": "FedHEP (w/o Parent Head)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            "num_clusters": 3,
            "cluster_method": "update_similarity",
            "enable_parent_head": False,
        },
        "description": "Ablation: 2-tier Bipartite FedHEP (Root + Local, without Parent Head)",
    },
    {
        "id": "topo_k1",
        "label": "FedHEP (K=1 Grand Coalition)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            "num_clusters": 1,
            "cluster_method": "update_similarity",
        },
        "description": "Cluster Valuation: Single grand coalition without peer sub-coalitions (K=1)",
    },
    {
        "id": "topo_oracle_k3",
        "label": "FedHEP (K=3 Oracle Bound)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            "num_clusters": 3,
            "cluster_method": "label_aware",
        },
        "description": "Cluster Valuation: Theoretical Pareto upper bound via ground-truth label distribution clustering",
    },
]

# Personalization benchmark subset (excludes defense-only variant)
PERSONALIZATION_METHODS = ["fedavg", "fedprox", "multikrum", "scaffold", "ditto", "fedrep", "topo"]

# Byzantine benchmark methods
BYZANTINE_METHODS = ["fedavg", "fedprox", "multikrum", "scaffold", "ditto", "fedrep", "topo", "topo_defended"]

# Targeted Ablation & Cluster Valuation subset
ABLATION_METHODS = ["topo", "topo_no_aclm", "topo_no_parent", "topo_k1", "topo_oracle_k3"]

# Paper-matched FedHEP v4 suite subsets (Tracks 1, 2, 5)
PAPER_V4_PERSONALIZATION_METHODS = ["fedavg", "fedprox", "multikrum", "scaffold", "fedrep", "ditto", "topo_v4"]
PAPER_V4_BYZANTINE_METHODS = ["fedavg", "multikrum", "ditto", "topo_v4_defended"]
PAPER_V4_ABLATION_METHODS = ["topo_v4", "topo_v4_no_aclm", "topo_v4_no_parent", "topo_v4_k1", "topo_v4_oracle_k3"]

# Reviewer-recommended no-defense baselines suite subsets (FEDHEP_SUITE=paper_v4_baselines)
PAPER_V4_BASELINES_METHODS = [
    "fedavg", "fedavg_ft", "fedrs", "fedrep", "fedbabu", "fedrod", "ifca", "ditto", "topo_v4"
]
PAPER_V4_BASELINES_MOBILENET_METHODS = [
    "fedavg", "fedavg_ft", "fedrs", "fedrod", "ditto", "topo_v4"
]
PAPER_V4_BASELINES_ABLATION_METHODS = [
    "topo_v4",
    "topo_v4_no_aclm",
    "topo_v4_no_parent",
    "topo_v4_no_hungarian",
    "topo_v4_no_loo_gate",
    "topo_v4_k1",
    "topo_v4_oracle_k3",
]

# ============================================================
# HETEROGENEITY REGIMES (5 Dirichlet concentration levels)
# ============================================================
REGIMES = [
    {"id": "iid",      "label": "IID",                "non_iid": False, "alpha": 1.0},
    {"id": "mild",     "label": "Mild (alpha=1.0)",     "non_iid": True,  "alpha": 1.0},
    {"id": "moderate", "label": "Moderate (alpha=0.5)", "non_iid": True,  "alpha": 0.5},
    {"id": "severe",   "label": "Severe (alpha=0.1)",   "non_iid": True,  "alpha": 0.1},
    {"id": "extreme",  "label": "Extreme (alpha=0.05)", "non_iid": True,  "alpha": 0.05},
    {
        "id": "clustered_balanced",
        "label": "Clustered G=5 (Bal)",
        "non_iid": True,
        "alpha": 0.3,
        "partition_mode": "clustered_balanced",
        "num_communities": 5,
        "intra_alpha": 0.3,
        "community_overlap": 0.0,
        "outlier_fraction": 0.0,
    },
    {
        "id": "clustered_uneven",
        "label": "Clustered G=4+Out",
        "non_iid": True,
        "alpha": 0.3,
        "partition_mode": "clustered_uneven",
        "num_communities": 4,
        "intra_alpha": 0.3,
        "community_overlap": 0.0,
        "outlier_fraction": 0.10,
    },
    {
        "id": "clustered_overlap",
        "label": "Clustered G=5 (Ovlp)",
        "non_iid": True,
        "alpha": 0.3,
        "partition_mode": "clustered_overlap",
        "num_communities": 5,
        "intra_alpha": 0.3,
        "community_overlap": 0.20,
        "outlier_fraction": 0.0,
    },
]

# ============================================================
# BYZANTINE ATTACK SUITE (All 4 attack types supported by codebase)
# ============================================================
ATTACK_TYPES = [
    {"id": "label_flip",      "label": "Label Flipping"},
    {"id": "sign_flip",       "label": "Sign Flipping"},
    {"id": "gradient_ascent", "label": "Gradient Ascent"},
    {"id": "random_noise",    "label": "Gaussian Noise"},
]

BYZANTINE_RATES = [0.0, 0.1, 0.2, 0.3, 0.4]

# Seeds for multi-seed statistical significance
SEEDS = [42, 123, 7]


def get_method_meta(method_id: str) -> Dict[str, Any]:
    """Retrieve metadata dict for a method ID with aliases."""
    alias_map = {
        "fedhep": "topo",
        "fed_hep": "topo",
        "fed-hep": "topo",
        "fedhep_v4": "topo_v4",
        "fedhep-v4": "topo_v4",
        "v4": "topo_v4",
        "fedhep_v4_defended": "topo_v4_defended",
        "fedhep-v4-defended": "topo_v4_defended",
        "v4_defended": "topo_v4_defended",
        "v4_no_aclm": "topo_v4_no_aclm",
        "v4_no_parent": "topo_v4_no_parent",
        "v4_k1": "topo_v4_k1",
        "v4_oracle_k3": "topo_v4_oracle_k3",
        "v4_no_hungarian": "topo_v4_no_hungarian",
        "v4_no_loo_gate": "topo_v4_no_loo_gate",
        "fedavg-ft": "fedavg_ft",
        "fedavgft": "fedavg_ft",
        "fedhep_defended": "topo_defended",
        "fedhep-defended": "topo_defended",
        "fed_hep_defended": "topo_defended",
        "hep": "topo",
        "hep_fl": "topo",
        "hep-fl": "topo",
        "hep_defended": "topo_defended",
        "hep-fl_defended": "topo_defended",
        "defended_hep": "topo_defended",
        "defended_hep_fl": "topo_defended",
        "no_aclm": "topo_no_aclm",
        "no_parent": "topo_no_parent",
        "k1": "topo_k1",
        "oracle_k3": "topo_oracle_k3",
    }
    m_clean = str(method_id).strip().lower()
    canonical = alias_map.get(m_clean, m_clean)
    for m in METHODS:
        if m["id"] == canonical:
            return m
    valid = [m["id"] for m in METHODS] + list(alias_map.keys())
    raise ValueError(f"Unknown method ID: '{method_id}'. Valid methods/aliases: {valid}")


def get_regime_meta(regime_id: str) -> Dict[str, Any]:
    """Retrieve metadata dict for a heterogeneity regime ID with aliases."""
    alias_map = {
        "0.05": "extreme",
        "dirichlet_0.05": "extreme",
        "alpha_0.05": "extreme",
        "0.1": "severe",
        "dirichlet_0.1": "severe",
        "alpha_0.1": "severe",
        "0.5": "moderate",
        "dirichlet_0.5": "moderate",
        "alpha_0.5": "moderate",
        "1.0": "mild",
        "1": "mild",
        "dirichlet_1.0": "mild",
        "alpha_1.0": "mild",
        "inf": "iid",
        "dirichlet_inf": "iid",
        "clustered_bal": "clustered_balanced",
        "cluster_balanced": "clustered_balanced",
        "clustered_out": "clustered_uneven",
        "cluster_uneven": "clustered_uneven",
        "clustered_ovlp": "clustered_overlap",
        "cluster_overlap": "clustered_overlap",
    }
    r_clean = str(regime_id).strip().lower()
    canonical = alias_map.get(r_clean, r_clean)
    for r in REGIMES:
        if r["id"] == canonical:
            return r
    valid = [r["id"] for r in REGIMES] + list(alias_map.keys())
    raise ValueError(f"Unknown regime ID: '{regime_id}'. Valid regimes/aliases: {valid}")


def get_attack_meta(attack_id: str) -> Dict[str, Any]:
    """Retrieve metadata dict for a byzantine attack ID with aliases."""
    alias_map = {
        "noise": "random_noise",
        "gaussian": "random_noise",
        "gaussian_noise": "random_noise",
        "grad_ascent": "gradient_ascent",
        "ascent": "gradient_ascent",
    }
    a_clean = str(attack_id).strip().lower()
    canonical = alias_map.get(a_clean, a_clean)
    for a in ATTACK_TYPES:
        if a["id"] == canonical:
            return a
    valid = [a["id"] for a in ATTACK_TYPES] + list(alias_map.keys())
    raise ValueError(f"Unknown attack ID: '{attack_id}'. Valid attacks/aliases: {valid}")



_FORWARDED_CLIENT_PARAMS = (
    "fedprox_mu", "ditto_lambda", "krum_num_selected", "krum_num_byzantine",
    "fedrep_head_epochs", "fedrs_alpha", "ft_epochs", "babu_finetune_epochs",
    "babu_finetune_steps", "num_clusters",
    "active_class_loss_mask", "active_class_inference_mask",
    "enable_parent_head", "total_local_steps", "high_cardinality_two_stage",
    "ensemble_distillation", "distillation_lambda", "head_training_schedule",
    "s_afr_enabled", "s_afr_unseen_only", "s_afr_staleness_window", "iid_route_threshold",
    "dynamic_temperature", "binomial_anchor_min",
    "hep_slim_state", "hep_exclude_local_upload", "cached_head_epochs",
    "hep_cached_spec", "head_logit_adjust_tau", "hep_fit_ensemble_alpha",
    "parent_gate_min_gap", "hep_cache_bn_eval", "aclm_freq_gamma",
    "hep_norm_blend_logits", "hep_server_anchored_alpha", "hep_exact_simplex_alpha",
    "hep_hungarian_recluster", "hep_loo_parent_gate", "hep_inline_cache_collab",
    "hep_map_simplex_prior", "hep_root_head_clustering", "s_afr_fade_tau",
    "cluster_momentum_beta",
    "hep_root_loss_mode", "hep_detach_local_backbone", "hep_detach_parent_backbone",
    "hep_dynamic_clustering_mode", "hep_cluster_signal_mode", "hep_cluster_linkage",
    "hep_dynamic_k_max", "hep_dynamic_min_cluster_size", "hep_per_client_parent_gate",
    "hep_recluster_post_agg", "hep_soft_graph_temp", "hep_soft_graph_min_sim",
    "hep_parent_loss_mode", "hep_parent_row_agg", "hep_oof_simplex",
    "hep_server_momentum", "hep_root_head_geometry", "hep_root_cosine_scale",
    "hep_proportional_parent_bypass", "hep_cluster_strip_decay",
    "hep_cluster_hysteresis", "hep_soft_graph_adaptive", "hep_warm_start_parent",
    "participation_fraction", "holdout_client_fraction",
)


def create_personalization_config(
    method_id: str,
    regime_id: str,
    base_defaults: Optional[Dict[str, Any]] = None,
    output_dir: str = "./outputs/baselines_personalization",
) -> BaselineSimulationConfig:
    """Create simulation config for Personalization & Heterogeneity benchmark."""
    defaults = dict(CIFAR100_DEFAULTS)
    if base_defaults:
        defaults.update(base_defaults)

    method = get_method_meta(method_id)
    regime = get_regime_meta(regime_id)

    d_name = defaults.get("dataset", "cifar100")
    exp_name = f"{d_name}_{method_id}_{regime_id}"

    # Build client config
    client_kwargs = {
        "num_clients": defaults["num_clients"],
        "model_name": defaults["model_name"],
        "local_lr": defaults["local_lr"],
        "local_steps": defaults["local_steps"],
        "personalization_method": method["pers"],
    }
    if method_id.startswith("topo") or method_id.startswith("hep"):
        client_kwargs["use_ensemble"] = True
        client_kwargs["hierarchical_ensemble"] = True
        client_kwargs["compute_optimization_mode"] = "shared_backbone"
    else:
        client_kwargs["compute_optimization_mode"] = "none"

    if "participation_fraction" in defaults and defaults["participation_fraction"] is not None:
        client_kwargs["participation_fraction"] = float(defaults["participation_fraction"])
    if "holdout_client_fraction" in defaults and defaults["holdout_client_fraction"] is not None:
        client_kwargs["holdout_client_fraction"] = float(defaults["holdout_client_fraction"])
    if "params" in method:
        for k, v in method["params"].items():
            if k in _FORWARDED_CLIENT_PARAMS:
                client_kwargs[k] = v

    # Build topology config
    topo_type = method["topo"]
    topo_params = {}
    if topo_type == "hierarchical_ensemble":
        topo_params["num_clusters"] = method.get("params", {}).get("num_clusters", 3)
        topo_params["cluster_method"] = method.get("params", {}).get("cluster_method", "update_similarity")
        topo_params["defense_mode"] = method.get("params", {}).get("defense_mode", "none")
        if method["id"] == "topo_v62_oracle" and regime.get("partition_mode", "dirichlet") != "dirichlet":
            topo_params["num_clusters"] = int(regime.get("num_communities", 5))
    elif method["id"] == "ifca":
        topo_params["num_clusters"] = method.get("params", {}).get("num_clusters", 3)

    config = BaselineSimulationConfig(
        experiment_name=exp_name,
        num_rounds=defaults["num_rounds"],
        eval_interval=defaults["eval_interval"],
        env=EnvironmentConfig(
            output_dir=output_dir,
            seed=42,
            dataset=defaults["dataset"],
            train_subset=defaults.get("train_subset"),
            test_subset=defaults.get("test_subset"),
            data_dir=defaults.get("data_dir", "./data"),
        ),
        topology=TopologyConfig(
            type=topo_type,
            params=topo_params,
        ),
        clients=BaselineClientConfig(**client_kwargs),
        robustness=RobustnessConfig(
            byzantine_rate=0.0,
            byzantine_type="label_flip",
        ),
        non_iid=NonIIDConfig(
            enabled=regime["non_iid"],
            alpha=regime["alpha"] if regime["alpha"] is not None else 0.5,
            partition_mode=regime.get("partition_mode", "dirichlet"),
            num_communities=int(regime.get("num_communities", 5)),
            intra_alpha=float(regime.get("intra_alpha", 0.3)),
            community_overlap=float(regime.get("community_overlap", 0.0)),
            outlier_fraction=float(regime.get("outlier_fraction", 0.0)),
        ),
    )
    return config


def create_byzantine_config(
    method_id: str,
    attack_type: str,
    byzantine_rate: float,
    regime_id: str = "moderate",
    base_defaults: Optional[Dict[str, Any]] = None,
    output_dir: str = "./outputs/baselines_byzantine",
) -> BaselineSimulationConfig:
    """Create simulation config for Byzantine Robustness benchmark."""
    defaults = dict(CIFAR100_DEFAULTS)
    if base_defaults:
        defaults.update(base_defaults)

    method = get_method_meta(method_id)
    regime = get_regime_meta(regime_id)

    d_name = defaults.get("dataset", "cifar100")
    exp_name = f"{d_name}_byz_{method_id}_{attack_type}_f{int(byzantine_rate * 100)}"

    client_kwargs = {
        "num_clients": defaults["num_clients"],
        "model_name": defaults["model_name"],
        "local_lr": defaults["local_lr"],
        "local_steps": defaults["local_steps"],
        "personalization_method": method["pers"],
    }
    if method_id.startswith("topo") or method_id.startswith("hep"):
        client_kwargs["use_ensemble"] = True
        client_kwargs["hierarchical_ensemble"] = True
        client_kwargs["compute_optimization_mode"] = "shared_backbone"
    else:
        client_kwargs["compute_optimization_mode"] = "none"

    if "participation_fraction" in defaults and defaults["participation_fraction"] is not None:
        client_kwargs["participation_fraction"] = float(defaults["participation_fraction"])
    if "holdout_client_fraction" in defaults and defaults["holdout_client_fraction"] is not None:
        client_kwargs["holdout_client_fraction"] = float(defaults["holdout_client_fraction"])
    if "params" in method:
        for k, v in method["params"].items():
            if k in _FORWARDED_CLIENT_PARAMS:
                client_kwargs[k] = v

    topo_type = method["topo"]
    topo_params = {}
    if topo_type == "hierarchical_ensemble":
        topo_params["num_clusters"] = method.get("params", {}).get("num_clusters", 3)
        topo_params["cluster_method"] = method.get("params", {}).get("cluster_method", "update_similarity")
        topo_params["defense_mode"] = method.get("params", {}).get("defense_mode", "none")
        if method["id"] == "topo_v62_oracle" and regime.get("partition_mode", "dirichlet") != "dirichlet":
            topo_params["num_clusters"] = int(regime.get("num_communities", 5))

    config = BaselineSimulationConfig(
        experiment_name=exp_name,
        num_rounds=defaults["num_rounds"],
        eval_interval=defaults["eval_interval"],
        env=EnvironmentConfig(
            output_dir=output_dir,
            seed=42,
            dataset=defaults["dataset"],
            train_subset=defaults.get("train_subset"),
            test_subset=defaults.get("test_subset"),
            data_dir=defaults.get("data_dir", "./data"),
        ),
        topology=TopologyConfig(
            type=topo_type,
            params=topo_params,
        ),
        clients=BaselineClientConfig(**client_kwargs),
        robustness=RobustnessConfig(
            byzantine_rate=byzantine_rate,
            byzantine_type=attack_type,
        ),
        non_iid=NonIIDConfig(
            enabled=regime["non_iid"],
            alpha=regime["alpha"] if regime["alpha"] is not None else 0.5,
            partition_mode=regime.get("partition_mode", "dirichlet"),
            num_communities=int(regime.get("num_communities", 5)),
            intra_alpha=float(regime.get("intra_alpha", 0.3)),
            community_overlap=float(regime.get("community_overlap", 0.0)),
            outlier_fraction=float(regime.get("outlier_fraction", 0.0)),
        ),
    )
    return config
