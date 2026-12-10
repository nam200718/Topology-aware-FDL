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
        "id": "topo_v4_rs_root",
        "label": "FedHEP v4 (FedRS Root)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_root_loss_mode": "fedrs",
            "hep_root_rs_alpha": 0.5,
        },
        "description": "v5 Lever 1: Train fc2_root with FedRS restricted softmax scaling (alpha=0.5)",
    },
    {
        "id": "topo_v4_detach_local",
        "label": "FedHEP v4 (Detach Local + Cached Spec)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_detach_local_backbone": True,
            "cached_head_epochs": 2,
            "hep_unscaled_cached_spec": True,
        },
        "description": "v5 Lever 2: Detach fc2_local from backbone gradients + 3 unscaled cached Stage-2 epochs",
    },
    {
        "id": "topo_v4_feat_adapter",
        "label": "FedHEP v4 (Diagonal Feature Adapter)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_feature_adapter": True,
            "cached_head_epochs": 2,
            "hep_unscaled_cached_spec": True,
        },
        "description": "v5 Lever 4: Client-private diagonal FiLM feature adapter for fc2_local",
    },
    {
        "id": "topo_v4_post_cal",
        "label": "FedHEP v4 (Post-Agg Calibrated)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_post_agg_calibrate": True,
            "hep_post_agg_head_epochs": 3,
        },
        "description": "v5 Lever 3: Single-pass cached feature calibration of fc2_local on aggregated server_weights",
    },
    {
        "id": "topo_v5",
        "label": "FedHEP v5 (Online)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_root_loss_mode": "balanced_softmax",
            "hep_detach_local_backbone": True,
            "cached_head_epochs": 2,
            "hep_unscaled_cached_spec": True,
            "hep_local_head_wd": 5e-4,
            "hep_feature_adapter": True,
        },
        "description": "FedHEP v5 online candidate: Balanced Root + detached Local + unscaled cached Stage-2 + feature adapter",
    },
    {
        "id": "topo_v5_rs",
        "label": "FedHEP v5-RS (Online)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_root_loss_mode": "fedrs",
            "hep_root_rs_alpha": 0.5,
            "hep_detach_local_backbone": True,
            "cached_head_epochs": 2,
            "hep_unscaled_cached_spec": True,
            "hep_local_head_wd": 5e-4,
            "hep_feature_adapter": True,
        },
        "description": "FedHEP v5-RS online candidate: FedRS Root + detached Local + unscaled cached Stage-2 + feature adapter",
    },
    {
        "id": "topo_v5_cal",
        "label": "FedHEP v5 (Calibrated)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_root_loss_mode": "balanced_softmax",
            "hep_detach_local_backbone": True,
            "cached_head_epochs": 2,
            "hep_unscaled_cached_spec": True,
            "hep_local_head_wd": 5e-4,
            "hep_feature_adapter": True,
            "hep_post_agg_calibrate": True,
            "hep_post_agg_head_epochs": 3,
        },
        "description": "FedHEP v5 deployment-calibrated candidate (matched to FedBABU/FedAvg-FT)",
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
        "description": "Pruned v5.1 online: Balanced Softmax Root + detached Local head (no adapter / extra Stage-2)",
    },
    {
        "id": "topo_v51_rs_dl",
        "label": "FedHEP v5.1 (FedRS + DetachL)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_root_loss_mode": "fedrs",
            "hep_root_rs_alpha": 0.5,
            "hep_detach_local_backbone": True,
        },
        "description": "Pruned v5.1 online: FedRS Root + detached Local head (no adapter / extra Stage-2)",
    },
    {
        "id": "topo_v51_bal_decoupled",
        "label": "FedHEP v5.1 (Bal Decoupled)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_root_loss_mode": "balanced_softmax",
            "hep_detach_local_backbone": True,
            "hep_detach_parent_backbone": True,
            "hep_root_full_weight": True,
        },
        "description": "Pruned v5.1 online: full-weight Balanced Root + backbone-detached Parent & Local heads",
    },
    {
        "id": "topo_v51_rs_decoupled",
        "label": "FedHEP v5.1 (FedRS Decoupled)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_root_loss_mode": "fedrs",
            "hep_root_rs_alpha": 0.5,
            "hep_detach_local_backbone": True,
            "hep_detach_parent_backbone": True,
            "hep_root_full_weight": True,
        },
        "description": "Pruned v5.1 online: full-weight FedRS Root + backbone-detached Parent & Local heads",
    },
    {
        "id": "topo_v51_bal_dl_cal",
        "label": "FedHEP v5.1 (Bal + DetachL + Cal)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_root_loss_mode": "balanced_softmax",
            "hep_detach_local_backbone": True,
            "hep_post_agg_calibrate": True,
            "hep_post_agg_head_epochs": 3,
        },
        "description": "Pruned v5.1 calibrated: Balanced Softmax Root + detached Local + post-agg calibration",
    },
    {
        "id": "topo_v51_rs_dl_cal",
        "label": "FedHEP v5.1 (FedRS + DetachL + Cal)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_root_loss_mode": "fedrs",
            "hep_root_rs_alpha": 0.5,
            "hep_detach_local_backbone": True,
            "hep_post_agg_calibrate": True,
            "hep_post_agg_head_epochs": 3,
        },
        "description": "Pruned v5.1 calibrated: FedRS Root + detached Local + post-agg calibration",
    },
    {
        "id": "topo_v51_bal_cal",
        "label": "FedHEP v5.1 (Bal Decoupled + Cal)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_root_loss_mode": "balanced_softmax",
            "hep_detach_local_backbone": True,
            "hep_detach_parent_backbone": True,
            "hep_root_full_weight": True,
            "hep_post_agg_calibrate": True,
            "hep_post_agg_head_epochs": 3,
        },
        "description": "Pruned v5.1 calibrated: full-weight Balanced Root + detached Parent & Local + post-agg calibration",
    },
    {
        "id": "topo_v51_rs_cal",
        "label": "FedHEP v5.1 (FedRS Decoupled + Cal)",
        "topo": "hierarchical_ensemble",
        "pers": "none",
        "params": {
            **_TOPO_V4_BASE_PARAMS,
            "hep_root_loss_mode": "fedrs",
            "hep_root_rs_alpha": 0.5,
            "hep_detach_local_backbone": True,
            "hep_detach_parent_backbone": True,
            "hep_root_full_weight": True,
            "hep_post_agg_calibrate": True,
            "hep_post_agg_head_epochs": 3,
        },
        "description": "Pruned v5.1 calibrated: full-weight FedRS Root + detached Parent & Local + post-agg calibration",
    },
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
    "s_afr_enabled", "dynamic_temperature", "binomial_anchor_min",
    "hep_slim_state", "hep_exclude_local_upload", "cached_head_epochs",
    "hep_cached_spec", "head_logit_adjust_tau", "hep_fit_ensemble_alpha",
    "parent_gate_min_gap", "hep_cache_bn_eval", "aclm_freq_gamma",
    "hep_norm_blend_logits", "hep_server_anchored_alpha", "hep_exact_simplex_alpha",
    "hep_hungarian_recluster", "hep_loo_parent_gate", "hep_inline_cache_collab",
    "hep_map_simplex_prior", "hep_root_head_clustering", "s_afr_fade_tau",
    "cluster_momentum_beta",
    "hep_root_loss_mode", "hep_root_rs_alpha", "hep_detach_local_backbone",
    "hep_detach_parent_backbone", "hep_root_full_weight",
    "hep_unscaled_cached_spec", "hep_local_head_wd",
    "hep_feature_adapter", "hep_feature_adapter_wd",
    "hep_post_agg_calibrate", "hep_post_agg_head_epochs",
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
        ),
    )
    return config
