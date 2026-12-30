import copy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.core.aggregator import DeltaSpaceRobustAggregator, compute_buffer_slices
from src.core.base_engine import BaseEngine
from src.core.interfaces import ClientState
from src.core.model import vector_to_model, model_to_vector
from src.data.dataset import get_fast_dataloader
from src.core.defense_hooks import (
    DefenseHook,
    NoOpDefenseHook,
    RoundContext,
    compute_model_parameter_slices,
)
from src.core.dynamic_clustering import (
    DynamicClusterResult,
    compute_cluster_similarity_matrix,
    compute_clustering_recovery_metrics,
    compute_soft_graph_weights,
    reconcile_dynamic_cluster_heads,
    select_clusters_auto_k,
    select_clusters_modularity,
)


def _prediction_entropy(logits: torch.Tensor) -> float:
    """Mean Shannon entropy of softmax predictions, in nats."""
    p = F.softmax(logits, dim=1)
    return -(p * torch.log(p + 1e-8)).sum(dim=1).mean().item()


def compute_head_weights(weighting_mode, logits_root, logits_parent, logits_local,
                         head_losses, ensemble_alpha, loss_weight_beta, temperature,
                         static_weights):
    """Loss-calibrated dynamic 3-tier ensemble weighting (single source of truth).

    Replaces the four previously duplicated weighting blocks in evaluate_ensemble.
    Returns (w_local, w_parent, w_root).
    """
    if weighting_mode == "static":
        return static_weights

    l_local = head_losses.get("local", 0.0)
    l_parent = head_losses.get("parent", 0.0)
    l_root = head_losses.get("root", 0.0)

    if weighting_mode == "dynamic_confidence":
        h_root = _prediction_entropy(logits_root)
        h_parent = _prediction_entropy(logits_parent)
        h_local = _prediction_entropy(logits_local)
        score_local = -h_local - loss_weight_beta * l_local
        score_parent = -h_parent - loss_weight_beta * l_parent
        score_root = -h_root - loss_weight_beta * l_root
    elif weighting_mode == "dynamic_loss":
        score_local = -l_local
        score_parent = -l_parent
        score_root = -l_root
    else:
        raise ValueError(f"Unknown ensemble_weighting_mode '{weighting_mode}'")

    if ensemble_alpha is not None and len(ensemble_alpha) == 3:
        score_local += np.log(max(1e-4, ensemble_alpha[0]))
        score_parent += np.log(max(1e-4, ensemble_alpha[1]))
        score_root += np.log(max(1e-4, ensemble_alpha[2]))

    weights = F.softmax(torch.tensor([score_local, score_parent, score_root],
                                     dtype=torch.float32) / temperature, dim=0)
    return weights[0].item(), weights[1].item(), weights[2].item()


class HierarchicalEnsembleEngine(BaseEngine):
    """
    Engine for Hierarchical Ensemble Federated Learning.
    Supports Dual Aggregation, Dynamic Weighting (entropy & loss-calibrated),
    Shared Backbone Multi-Head compute optimization, and Privacy-Preserving Adaptive Update-Similarity Clustering.
    """
    def __init__(self, config, topology, aggregator, device="cpu", defense_hook: Optional[DefenseHook] = None):
        super().__init__(config, topology, aggregator, device)
        self.defense_hook: DefenseHook = defense_hook if defense_hook is not None else NoOpDefenseHook()
        self.param_slices = (
            compute_model_parameter_slices(self.updater.multihead_model)
            if hasattr(self.updater, "multihead_model")
            else None
        )

        # Initialize cluster heads
        self.cluster_heads_state = {}
        for hid in self.topology.get_server_connected_clients():
            head_state = ClientState(client_id=hid, initial_weights=self.server_weights.clone())
            self.cluster_heads_state[hid] = head_state

        # Adaptive Update-Similarity Clustering Params
        topo_params = config.topology.params
        self.cluster_method = topo_params.get("cluster_method", None)
        if self.cluster_method is None:
            self.cluster_method = "label_aware" if topo_params.get("cluster_by_label_dist", False) else "random"

        # Expose the topology's actual cluster count to client-side analytics
        # (dynamic anchor a_i = max(1/(2K), |Y_i|/C)); clamped like the
        # k-means builders so phantom empty heads cannot skew the anchor.
        self.config.clients.num_clusters = max(
            1, min(self.topology.num_clusters, self.config.clients.num_clients))

        self.warmup_min_rounds = topo_params.get("warmup_min_rounds", 2)
        self.warmup_max_rounds = topo_params.get("warmup_max_rounds", 10)
        self.stability_threshold = topo_params.get("stability_threshold", 0.30)
        self.misalignment_threshold = topo_params.get("misalignment_threshold", 0.15)
        # Fraction of misaligned clients that triggers re-clustering (was inline literal).
        self.misaligned_ratio_trigger = topo_params.get("misaligned_ratio_trigger", 0.15)
        # Intra-cluster cosine similarity above which cluster heads sync to the
        # global model instead of aggregating (prevents IID fragmentation).
        self.cluster_sync_sim_threshold = topo_params.get("cluster_sync_sim_threshold", 0.5)

        # Staleness tracking for S-AFR (partial-participation fairness routing)
        self.last_sampled_round = {}
        self.cluster_head_velocity = {}
        # Per-client directional affinity to its assigned vs. nearest-alternate
        # cluster centroid: cid -> (own_similarity, best_other_similarity)
        self.client_cluster_affinities = {}

        # Server-side robust aggregation over update deltas (zero client cost).
        # "fedavg" preserves legacy behavior exactly.
        agg_mode = getattr(self.config.clients, "robust_aggregation_mode", "fedavg")
        self.robust_aggregator = None
        if agg_mode != "fedavg":
            self.robust_aggregator = DeltaSpaceRobustAggregator(
                mode=agg_mode,
                beta=getattr(self.config.clients, "trimmed_mean_beta", 0.20),
                temperature=getattr(self.config.clients, "soft_cosine_temperature", 0.5),
                norm_bound_k=getattr(self.config.clients, "norm_bound_k", 3.0),
                buffer_slices=compute_buffer_slices(self.updater.multihead_model),
            )

        self.has_initial_clustered = False
        self.prev_update_deltas = {}
        self.all_client_deltas = {}
        self.all_root_head_deltas = {}
        self._root_head_ranges = None
        self._last_per_client_accuracy = {}
        self._cluster_churn_history = []
        self._loo_gate_history = []
        self._client_parent_enabled: Dict[int, bool] = {}
        self._soft_graph_weights: Dict[int, Dict[int, float]] = {}
        self._client_parent_heads: Dict[int, Dict[str, torch.Tensor]] = {}
        self._client_parent_start_weights: Dict[int, torch.Tensor] = {}
        self._parent_head_spec = None
        self._last_dynamic_num_clusters = int(self.topology.num_clusters)
        self._last_dynamic_cluster_sizes: List[int] = []
        self._last_effective_cluster_size: float = float(
            max(1, self.config.clients.num_clients) / max(1, self.topology.num_clusters)
        )
        self._server_momentum_buf: Optional[torch.Tensor] = None
        self._server_momentum_mask: Optional[torch.Tensor] = None
        self._cluster_head_trained: Dict[int, bool] = {}
        self._last_obs_count: int = 0
        self._last_loo_gap: float = 0.0
        self._last_tier_metrics: Dict[str, float] = {}
        self._last_recovery_metrics: Dict[str, float] = {}

    def _extract_root_head_vector(self, flat_weights: torch.Tensor) -> torch.Tensor:
        """Extract flat vector slice of fc2_root / classifier_root (cached ranges)."""
        if self._root_head_ranges is None:
            m = self.updater.multihead_model
            ranges = []
            offset = 0
            for key, val in m.state_dict().items():
                numel = val.numel()
                if key.startswith("fc2_root.") or key.startswith("classifier_root."):
                    ranges.append((offset, offset + numel))
                offset += numel
            self._root_head_ranges = ranges
        if not self._root_head_ranges:
            return flat_weights.detach()
        return torch.cat([flat_weights[s:e] for s, e in self._root_head_ranges]).detach()

    def _extract_parent_head_state(self, flat_weights: torch.Tensor):
        """Extract fc2_parent state_dict from flat model vector without deepcopying the model."""
        m = self.updater.multihead_model
        offset = 0
        out = {}
        for key, val in m.state_dict().items():
            numel = val.numel()
            if key.startswith("fc2_parent.") or key.startswith("classifier_parent."):
                short_key = key.split(".", 1)[1]
                out[short_key] = flat_weights[offset:offset + numel].reshape(val.shape).to(self.device).clone()
            offset += numel
        return out

    def _extract_root_head_state(self, flat_weights: torch.Tensor):
        """Extract fc2_root state_dict from flat model vector without deepcopying the model."""
        m = self.updater.multihead_model
        offset = 0
        out = {}
        for key, val in m.state_dict().items():
            numel = val.numel()
            if key.startswith("fc2_root.") or key.startswith("classifier_root."):
                short_key = key.split(".", 1)[1]
                out[short_key] = flat_weights[offset:offset + numel].reshape(val.shape).to(self.device).clone()
            offset += numel
        return out

    def _get_parent_head_spec(self):
        """Cached (w_start, w_end, b_start, b_end, num_classes, feat_dim) for fc2_parent."""
        if self._parent_head_spec is not None:
            return self._parent_head_spec
        m = getattr(self.updater, "multihead_model", None)
        if m is None:
            return None
        w_span = None
        b_span = None
        w_shape = None
        offset = 0
        for key, val in m.state_dict().items():
            numel = int(val.numel())
            if key in ("fc2_parent.weight", "classifier_parent.weight"):
                w_span = (offset, offset + numel)
                w_shape = tuple(val.shape)
            elif key in ("fc2_parent.bias", "classifier_parent.bias"):
                b_span = (offset, offset + numel)
            offset += numel
        if w_span is None or w_shape is None or len(w_shape) != 2:
            return None
        self._parent_head_spec = (
            w_span[0],
            w_span[1],
            b_span[0] if b_span is not None else None,
            b_span[1] if b_span is not None else None,
            int(w_shape[0]),
            int(w_shape[1]),
        )
        return self._parent_head_spec

    @staticmethod
    def _row_wise_delta_average(
        w_ref: torch.Tensor,
        dws: List[torch.Tensor],
        item_weights: List[float],
        b_ref: Optional[torch.Tensor] = None,
        dbs: Optional[List[torch.Tensor]] = None,
        fallback_w: Optional[torch.Tensor] = None,
        fallback_b: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Average class rows of fc2_parent only over clients with orthogonal non-decay updates."""
        dev = w_ref.device
        dtype = w_ref.dtype
        w_ref_sq = w_ref.pow(2).sum(dim=1, keepdim=True)
        active_rows = []
        for dw in dws:
            proj = ((dw * w_ref).sum(dim=1, keepdim=True) / (w_ref_sq + 1e-12)) * w_ref
            perp = torch.where(w_ref_sq > 1e-12, dw - proj, dw)
            active = (perp.norm(dim=1) > 1e-5) | (dw.norm(dim=1) > 1e-3)
            active_rows.append(active.to(dtype=dtype))

        wt_t = torch.tensor(item_weights, device=dev, dtype=dtype)
        if float(wt_t.sum().item()) <= 0.0:
            wt_t = torch.ones(len(dws), device=dev, dtype=dtype)

        weights_mc = torch.stack(active_rows, dim=0) * wt_t.unsqueeze(1)
        denom_c = weights_mc.sum(dim=0)
        has_active = denom_c > 0.0

        agg_dw = (weights_mc.unsqueeze(2) * torch.stack(dws, dim=0)).sum(dim=0) / denom_c.clamp(min=1e-12).unsqueeze(1)
        base_w = w_ref if fallback_w is None else fallback_w
        new_w = torch.where(has_active.unsqueeze(1), w_ref + agg_dw, base_w)

        new_b = None
        if b_ref is not None and dbs:
            agg_db = (weights_mc * torch.stack(dbs, dim=0)).sum(dim=0) / denom_c.clamp(min=1e-12)
            base_b = b_ref if fallback_b is None else fallback_b
            new_b = torch.where(has_active, b_ref + agg_db, base_b)
        return new_w, new_b

    def _aggregate_parent_row_wise(
        self,
        states: List[ClientState],
        reference: torch.Tensor,
        base_agg: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate fc2_parent class rows only across clients with orthogonal non-decay updates."""
        if len(states) <= 1:
            return base_agg
        spec = self._get_parent_head_spec()
        if spec is None:
            return base_agg
        w_s, w_e, b_s, b_e, c_num, d_feat = spec
        if len(reference) < w_e or len(base_agg) < w_e:
            return base_agg

        dev = base_agg.device
        ref_dev = reference.to(dev)
        w_ref = ref_dev[w_s:w_e].reshape(c_num, d_feat)
        b_ref = ref_dev[b_s:b_e] if (b_s is not None and b_e is not None) else None

        dws, dbs, s_weights = [], [], []
        for st in states:
            if len(st.weights) < w_e:
                continue
            sw = st.weights.to(dev)
            dws.append(sw[w_s:w_e].reshape(c_num, d_feat) - w_ref)
            s_weights.append(float(getattr(st, "data_samples", 1)))
            if b_ref is not None:
                dbs.append(sw[b_s:b_e] - b_ref)

        if len(dws) <= 1:
            return base_agg

        new_w, new_b = self._row_wise_delta_average(
            w_ref=w_ref,
            dws=dws,
            item_weights=s_weights,
            b_ref=b_ref,
            dbs=dbs if b_ref is not None else None,
        )
        out = base_agg.clone()
        out[w_s:w_e] = new_w.reshape(-1)
        if b_ref is not None and new_b is not None:
            out[b_s:b_e] = new_b
        return out

    def _synthesize_soft_graph_parent_heads(self):
        """Synthesize per-client fc2_parent state dicts from continuous soft-graph weights."""
        if not self._soft_graph_weights:
            return
        use_row_agg = bool(getattr(self.config.clients, "hep_parent_row_agg", False))
        global_parent_sd = self._extract_parent_head_state(self.server_weights)
        if not global_parent_sd or "weight" not in global_parent_sd:
            return

        client_parent_sds: Dict[int, Dict[str, torch.Tensor]] = {}
        for cid, st in self.clients_state.items():
            if getattr(st, "parent_head_state", None) is not None and "weight" in st.parent_head_state:
                client_parent_sds[cid] = {
                    k: v.to(self.device) for k, v in st.parent_head_state.items()
                }
            else:
                client_parent_sds[cid] = {k: v.to(self.device) for k, v in global_parent_sd.items()}

        new_heads: Dict[int, Dict[str, torch.Tensor]] = {}
        for cid, w_map in self._soft_graph_weights.items():
            items = [(float(wt), client_parent_sds[j]) for j, wt in w_map.items() if j in client_parent_sds and wt > 0.0]
            if not items:
                continue
            tot_w = sum(wt for wt, _ in items)
            if tot_w <= 1e-12:
                continue
            norm_items = [(wt / tot_w, sd) for wt, sd in items]

            ref_sd = self._client_parent_heads.get(cid, global_parent_sd)
            w_ref = ref_sd["weight"].to(self.device)
            has_bias = all("bias" in sd for _, sd in norm_items) and ("bias" in ref_sd)
            b_ref = ref_sd["bias"].to(self.device) if has_bias else None

            w_base = torch.zeros_like(w_ref)
            b_base = torch.zeros_like(b_ref) if has_bias else None
            for wt, sd in norm_items:
                w_base = w_base + wt * sd["weight"].to(self.device)
                if b_base is not None:
                    b_base = b_base + wt * sd["bias"].to(self.device)

            if use_row_agg and len(norm_items) > 1:
                # Track per-neighbor active rows against each neighbor's OWN round-start
                # fc2_parent weights (not cid's w_ref) to avoid conflating cross-client
                # drift with active local updates.
                neighbor_entries = [
                    (float(wt) / tot_w, j, client_parent_sds[j])
                    for j, wt in w_map.items()
                    if j in client_parent_sds and wt > 0.0
                ]
                global_w_ref = global_parent_sd["weight"].to(self.device)
                active_rows = []
                wts_list = []
                w_stack = []
                b_stack = []
                for wt, j_id, sd_j in neighbor_entries:
                    w_j = sd_j["weight"].to(self.device)
                    w_start_j = self._client_parent_start_weights.get(j_id, global_w_ref).to(
                        device=self.device, dtype=w_j.dtype
                    )
                    if w_start_j.shape != w_j.shape:
                        w_start_j = global_w_ref.to(device=self.device, dtype=w_j.dtype)
                    dw_j = w_j - w_start_j
                    ws_sq = w_start_j.pow(2).sum(dim=1, keepdim=True)
                    proj = ((dw_j * w_start_j).sum(dim=1, keepdim=True) / (ws_sq + 1e-12)) * w_start_j
                    perp = torch.where(ws_sq > 1e-12, dw_j - proj, dw_j)
                    active_j = (perp.norm(dim=1) > 1e-5) | (dw_j.norm(dim=1) > 1e-3)
                    active_rows.append(active_j.to(dtype=w_j.dtype))
                    wts_list.append(wt)
                    w_stack.append(w_j)
                    if has_bias:
                        b_stack.append(sd_j["bias"].to(self.device))

                wt_t = torch.tensor(wts_list, device=self.device, dtype=w_base.dtype)
                weights_mc = torch.stack(active_rows, dim=0) * wt_t.unsqueeze(1)
                denom_c = weights_mc.sum(dim=0)
                has_active = denom_c > 0.0
                agg_w = (weights_mc.unsqueeze(2) * torch.stack(w_stack, dim=0)).sum(dim=0) / denom_c.clamp(min=1e-12).unsqueeze(1)
                w_base = torch.where(has_active.unsqueeze(1), agg_w, w_base)
                if has_bias and b_base is not None:
                    agg_b = (weights_mc * torch.stack(b_stack, dim=0)).sum(dim=0) / denom_c.clamp(min=1e-12)
                    b_base = torch.where(has_active, agg_b, b_base)

            out_sd = {"weight": w_base.detach().clone()}
            if b_base is not None:
                out_sd["bias"] = b_base.detach().clone()
            new_heads[cid] = out_sd

        self._client_parent_heads = new_heads

    def _aggregate_states_robustly(self, states, reference):
        """Aggregate client states; robust modes operate on deltas vs. the
        round-start reference so directional filtering is well-defined."""
        if self.robust_aggregator is None or len(states) <= 1:
            return self.aggregator.aggregate(states)
        deltas = [s.weights - reference for s in states]
        return reference + self.robust_aggregator.aggregate_deltas(deltas)

    def _select_participants(self) -> List[int]:
        num_total = self.config.clients.num_clients
        holdout = getattr(self, "holdout_clients", set())
        eligible = [c for c in range(num_total) if c not in holdout]
        if not eligible:
            eligible = list(range(num_total))
        fraction = float(getattr(self.config.clients, "participation_fraction", 1.0))
        if fraction < 1.0 and len(eligible) > 1:
            k = max(1, int(round(fraction * len(eligible))))
            return sorted(self.rng.choice(eligible, size=k, replace=False).tolist())
        return eligible

    def _strip_radial_decay(self, r_delta: torch.Tensor, r_before: torch.Tensor) -> torch.Tensor:
        """Zero out class rows whose root-head update is pure radial weight decay."""
        c_num = int(getattr(self.updater, "num_classes", 100))
        d_total = int(r_delta.numel())
        if c_num <= 0 or d_total < c_num or r_before.numel() != d_total:
            return r_delta
        has_bias = False
        if d_total % c_num == 0:
            d_feat = d_total // c_num
        elif d_total > c_num and (d_total - c_num) % c_num == 0:
            d_feat = (d_total - c_num) // c_num
            has_bias = True
        else:
            return r_delta
        if d_feat < 1:
            return r_delta
        w_len = c_num * d_feat
        out = r_delta.clone()
        dw = out[:w_len].reshape(c_num, d_feat)
        w0 = r_before[:w_len].reshape(c_num, d_feat)
        w0_sq = w0.pow(2).sum(dim=1, keepdim=True)
        proj = ((dw * w0).sum(dim=1, keepdim=True) / (w0_sq + 1e-12)) * w0
        perp = torch.where(w0_sq > 1e-12, dw - proj, dw)
        inactive = (perp.norm(dim=1) <= 1e-5) & (dw.norm(dim=1) <= 1e-3)
        dw[inactive] = 0.0
        out[:w_len] = dw.reshape(-1)
        if has_bias:
            db = out[w_len:]
            if db.numel() == c_num:
                db[inactive] = 0.0
                out[w_len:] = db
        return out

    def _distribute_models(
        self,
        participants: List[int],
        use_shared_backbone: bool,
    ) -> Dict[int, torch.Tensor]:
        head_parent_states = {}
        if use_shared_backbone:
            expected_len = sum(v.numel() for v in self.updater.multihead_model.state_dict().values())
            for hid, h_state in self.cluster_heads_state.items():
                if h_state.weights is not None and len(h_state.weights) == expected_len:
                    head_parent_states[hid] = self._extract_parent_head_state(h_state.weights)

        dyn_mode = str(getattr(self.config.clients, "hep_dynamic_clustering_mode", "fixed"))
        use_soft_graph = dyn_mode == "soft_graph"
        per_client_gate = bool(getattr(self.config.clients, "hep_per_client_parent_gate", False))
        default_parent_en = False if (per_client_gate and dyn_mode != "fixed") else True

        weights_before = {}
        for client_id in participants:
            self.clients_state[client_id].weights = self.server_weights.clone()
            self.clients_state[client_id].parent_enabled = (
                bool(self._client_parent_enabled.get(client_id, default_parent_en)) if per_client_gate else True
            )
            head_id = self.topology.get_neighbors(client_id)[0]
            if not (use_shared_backbone and getattr(self.config.clients, "hep_slim_state", False)):
                if head_id in self.cluster_heads_state:
                    self.clients_state[client_id].parent_weights = self.cluster_heads_state[head_id].weights.clone()
                else:
                    self.clients_state[client_id].parent_weights = self.server_weights.clone()
            if use_soft_graph and client_id in self._client_parent_heads:
                self.clients_state[client_id].parent_head_state = {
                    k: v.clone() for k, v in self._client_parent_heads[client_id].items()
                }
                if "weight" in self._client_parent_heads[client_id]:
                    self._client_parent_start_weights[client_id] = (
                        self._client_parent_heads[client_id]["weight"].detach().clone()
                    )
            elif head_id in head_parent_states:
                self.clients_state[client_id].parent_head_state = {
                    k: v.clone() for k, v in head_parent_states[head_id].items()
                }
                if use_soft_graph and "weight" in head_parent_states[head_id]:
                    self._client_parent_start_weights[client_id] = (
                        head_parent_states[head_id]["weight"].detach().clone()
                    )
            elif use_soft_graph:
                gp_sd = self._extract_parent_head_state(self.server_weights)
                if gp_sd and "weight" in gp_sd:
                    self._client_parent_start_weights[client_id] = gp_sd["weight"].detach().clone()
            weights_before[client_id] = self.server_weights.clone()
        return weights_before

    def _run_local_updates(
        self,
        round_num: int,
        participants: List[int],
        weights_before: Dict[int, torch.Tensor],
        use_root_head_cluster: bool,
        root_head_before: Optional[torch.Tensor],
        ctx: RoundContext,
    ):
        num_total = self.config.clients.num_clients
        current_lr = self.get_current_lr(round_num)
        accepted_participants: List[int] = []
        current_deltas: Dict[int, torch.Tensor] = {}
        current_root_deltas: Dict[int, torch.Tensor] = {}

        for client_id in participants:
            state = self.clients_state[client_id].copy()
            client_ds = self.client_train_datasets[client_id]

            updated_state = self.updater.update(
                state=state,
                client_dataset=client_ds,
                config=self.config.clients,
                rng=self.local_rng,
                current_lr=current_lr,
            )
            updated_state.participation_count = (
                getattr(self.clients_state[client_id], "participation_count", 0) + 1
            )
            self.clients_state[client_id] = updated_state

            if getattr(updated_state, "active_mask", None) is not None:
                ctx.active_masks[client_id] = updated_state.active_mask

            delta = (updated_state.weights - weights_before[client_id]).detach()
            accepted, updated_state = self.defense_hook.pre_filter_client_update(
                round_num, client_id, updated_state, delta, ctx
            )
            self.clients_state[client_id] = updated_state
            self.last_sampled_round[client_id] = round_num
            if hasattr(self, "_emit_heartbeat"):
                self._emit_heartbeat(round_num=round_num, client_id=client_id)

            if not accepted:
                continue

            accepted_participants.append(client_id)
            current_deltas[client_id] = delta
            if use_root_head_cluster and root_head_before is not None:
                r_delta = (self._extract_root_head_vector(updated_state.weights) - root_head_before).detach().cpu()
                if getattr(self.config.clients, "hep_cluster_strip_decay", False):
                    r_delta = self._strip_radial_decay(r_delta, root_head_before.detach().cpu())
                current_root_deltas[client_id] = r_delta
                cp_ema = min(0.5, float(len(participants)) / float(max(1, num_total)))
                if client_id in self.all_root_head_deltas:
                    self.all_root_head_deltas[client_id] = (
                        (1.0 - cp_ema) * self.all_root_head_deltas[client_id] + cp_ema * r_delta
                    )
                else:
                    self.all_root_head_deltas[client_id] = r_delta.clone()
            else:
                if client_id in self.all_client_deltas:
                    self.all_client_deltas[client_id] = 0.5 * self.all_client_deltas[client_id] + 0.5 * delta
                else:
                    self.all_client_deltas[client_id] = delta.clone()

        return accepted_participants, current_deltas, current_root_deltas

    def _apply_parent_gate(self, round_num: int, obs_clients: List[int], delta_pool: Dict[int, torch.Tensor]):
        gate = getattr(self.config.clients, "parent_gate_min_gap", None)
        if gate is None:
            return
        if not hasattr(self, "_parent_static_enabled"):
            self._parent_static_enabled = bool(getattr(self.config.clients, "enable_parent_head", True))
        if getattr(self.config.clients, "hep_loo_parent_gate", False):
            gap = self._loo_cluster_separability(obs_clients, delta_pool)
            self.parent_gate_gap = gap
            self.config.clients.enable_parent_head = bool(self._parent_static_enabled and gap > gate)
            print(
                f"[Round {round_num}] LOO Parent-tier gate: separability gap={gap:.3f} "
                f"(> {gate}) -> parent_head={'ON' if self.config.clients.enable_parent_head else 'OFF'}"
            )
            return
        aff = self._client_cluster_affinities(obs_clients, delta_pool)
        if aff:
            gap = float(np.mean([own - other for own, other in aff.values()]))
            self.parent_gate_gap = gap
            self.config.clients.enable_parent_head = bool(self._parent_static_enabled and gap >= gate)
            print(
                f"[Round {round_num}] Parent-tier gate: separability gap={gap:.3f} "
                f"(min {gate}) -> parent_head={'ON' if self.config.clients.enable_parent_head else 'OFF'}"
            )

    def _update_clustering(
        self,
        round_num: int,
        participants: List[int],
        accepted_participants: List[int],
        current_deltas: Dict[int, torch.Tensor],
        current_root_deltas: Dict[int, torch.Tensor],
        use_root_head_cluster: bool,
        ctx: RoundContext,
    ):
        if self.cluster_method != "update_similarity":
            return

        num_total = self.config.clients.num_clients
        fraction = getattr(self.config.clients, "participation_fraction", 1.0)
        aff_deltas = current_root_deltas if use_root_head_cluster else current_deltas
        if accepted_participants:
            self.client_cluster_affinities.update(
                self._client_cluster_affinities(accepted_participants, aff_deltas)
            )

        if use_root_head_cluster:
            filtered_signals = self.defense_hook.filter_clustering_signals(
                round_num, self.all_root_head_deltas, ctx
            )
            dyn_mode = str(getattr(self.config.clients, "hep_dynamic_clustering_mode", "fixed"))
            sig_mode = str(getattr(self.config.clients, "hep_cluster_signal_mode", "full"))
            per_client_gate = bool(getattr(self.config.clients, "hep_per_client_parent_gate", False))
            post_agg_recluster = bool(getattr(self.config.clients, "hep_recluster_post_agg", False))
            use_dynamic_path = (
                dyn_mode != "fixed"
                or sig_mode != "full"
                or per_client_gate
                or post_agg_recluster
            )

            if use_dynamic_path:
                if post_agg_recluster:
                    if self.config.num_rounds <= 2:
                        is_trigger = (round_num == 1)
                    elif round_num >= self.config.num_rounds:
                        is_trigger = False
                    elif fraction < 1.0:
                        cycle = max(2, int(round(num_total / max(1, len(participants)))))
                        if self.config.num_rounds <= cycle:
                            is_trigger = (round_num == max(1, self.config.num_rounds - 1))
                        else:
                            is_trigger = (
                                round_num == cycle
                                or round_num == 2 * cycle
                                or (round_num > 2 * cycle and round_num % cycle == 0)
                            )
                    else:
                        interval = max(2, self.config.num_rounds // 5)
                        is_trigger = (
                            round_num in (2, 4)
                            or (round_num > 4 and round_num % interval == 0)
                        )
                else:
                    recluster_every = (
                        max(1, int(round(num_total / max(1, len(participants)))))
                        if fraction < 1.0
                        else max(1, self.config.num_rounds // max(1, self.topology.num_clusters))
                    )
                    is_trigger = (round_num == 1 or round_num % recluster_every == 0)

                if len(filtered_signals) >= 2 and is_trigger:
                    obs = sorted(filtered_signals.keys())
                    sim_mat, dist_mat, norm_emb = compute_cluster_similarity_matrix(
                        filtered_signals,
                        obs,
                        signal_mode=sig_mode,
                        num_classes=getattr(self.updater, "num_classes", 100),
                    )
                    if np.isfinite(dist_mat).all():
                        if dyn_mode == "soft_graph":
                            weights_map, p_en, n_eff_map = compute_soft_graph_weights(
                                sim_mat,
                                obs,
                                temp=float(getattr(self.config.clients, "hep_soft_graph_temp", 0.25)),
                                min_sim=float(getattr(self.config.clients, "hep_soft_graph_min_sim", 0.0)),
                                adaptive_threshold=bool(
                                    getattr(self.config.clients, "hep_soft_graph_adaptive", False)
                                ),
                            )
                            self._soft_graph_weights = weights_map
                            if per_client_gate:
                                self._client_parent_enabled.update(p_en)
                                for cid_obs, en_val in p_en.items():
                                    if cid_obs in self.clients_state:
                                        self.clients_state[cid_obs].parent_enabled = bool(en_val)
                            if self.has_initial_clustered:
                                self._cluster_churn_history.append(0.0)
                            self.has_initial_clustered = True
                            self._last_dynamic_num_clusters = len(obs)
                            self._last_dynamic_cluster_sizes = [1] * len(obs)
                            self._last_effective_cluster_size = (
                                float(np.mean(list(n_eff_map.values()))) if n_eff_map else 1.0
                            )
                            if post_agg_recluster:
                                self._synthesize_soft_graph_parent_heads()
                            if getattr(self, "client_communities", None) is not None:
                                self._last_recovery_metrics = compute_clustering_recovery_metrics(
                                    {}, self.client_communities, parent_enabled=self._client_parent_enabled
                                )
                            print(
                                f"[Round {round_num}] Soft-graph Parent clustering updated "
                                f"{len(obs)} client(s), mean n_eff={self._last_effective_cluster_size:.2f}."
                            )
                        else:
                            min_sz = max(2, int(getattr(self.config.clients, "hep_dynamic_min_cluster_size", 2)))
                            linkage = str(getattr(self.config.clients, "hep_cluster_linkage", "average"))
                            k_max = int(getattr(self.config.clients, "hep_dynamic_k_max", 0))
                            if dyn_mode == "auto_k":
                                res = select_clusters_auto_k(
                                    sim_mat,
                                    dist_mat,
                                    obs,
                                    k_max=k_max,
                                    min_cluster_size=min_sz,
                                    linkage=linkage,
                                    norm_embeddings=norm_emb,
                                    seed=int(self.config.env.seed) + round_num,
                                )
                            elif dyn_mode == "modularity":
                                res = select_clusters_modularity(
                                    sim_mat,
                                    obs,
                                    min_cluster_size=min_sz,
                                    seed=int(self.config.env.seed) + round_num,
                                )
                            else:
                                from src.core.dynamic_clustering import _compact_labels_result, _run_agglomerative

                                k_fixed = max(1, min(self.topology.num_clusters, len(obs)))
                                raw_lbls = _run_agglomerative(
                                    dist_mat,
                                    n_clusters=k_fixed,
                                    linkage=linkage,
                                    norm_embeddings=norm_emb,
                                )
                                res = _compact_labels_result(
                                    raw_lbls,
                                    sim_mat,
                                    obs,
                                    min_cluster_size=min_sz,
                                    force_disable_parent=False,
                                )

                            hyst = float(getattr(self.config.clients, "hep_cluster_hysteresis", 0.0))
                            skip_reconcile = (
                                hyst > 0.0
                                and self.has_initial_clustered
                                and len(obs) == self._last_obs_count
                                and self._last_dynamic_num_clusters >= 2
                                and res.num_active_clusters == self._last_dynamic_num_clusters
                                and res.mean_loo_gap < (self._last_loo_gap + hyst)
                            )

                            if skip_reconcile:
                                churn = 0.0
                                self._cluster_churn_history.append(0.0)
                                print(
                                    f"[Round {round_num}] Dynamic ({dyn_mode}/{sig_mode}) hysteresis kept "
                                    f"K={self._last_dynamic_num_clusters} (gap={res.mean_loo_gap:.3f} < "
                                    f"{self._last_loo_gap + hyst:.3f})."
                                )
                            else:
                                prev_to_head = (
                                    dict(self.topology.client_to_head)
                                    if hasattr(self.topology, "client_to_head")
                                    else {}
                                )
                                parent_ranges = (
                                    self.param_slices.parent_head if self.param_slices is not None else []
                                )
                                use_warm_start = bool(getattr(self.config.clients, "hep_warm_start_parent", False))
                                member_local_heads = None
                                if use_warm_start:
                                    member_local_heads = {
                                        cid: st.local_head_state
                                        for cid, st in self.clients_state.items()
                                        if getattr(st, "local_head_state", None) is not None
                                        and getattr(st, "participation_count", 0) > 0
                                    }
                                prev_head_trained = dict(self._cluster_head_trained)
                                new_to_head, new_heads_state, churn = reconcile_dynamic_cluster_heads(
                                    prev_to_head,
                                    res.labels,
                                    self.cluster_heads_state,
                                    self.server_weights,
                                    parent_ranges,
                                    old_head_trained=prev_head_trained if use_warm_start else None,
                                    member_local_heads=member_local_heads,
                                    parent_head_spec=self._get_parent_head_spec() if use_warm_start else None,
                                )
                                if hasattr(self.topology, "client_to_head"):
                                    self.topology.client_to_head = new_to_head
                                self.cluster_heads_state = new_heads_state
                                self.topology.num_clusters = len(new_heads_state)
                                self.config.clients.num_clusters = max(
                                    1, min(self.topology.num_clusters, num_total)
                                )
                                new_trained: Dict[int, bool] = {}
                                for hid in new_heads_state.keys():
                                    members_h = [c for c in obs if new_to_head.get(c) == hid]
                                    has_enabled_member = any(res.parent_enabled.get(c, False) for c in members_h)
                                    if not has_enabled_member:
                                        new_trained[hid] = False
                                    elif use_warm_start and member_local_heads and any(c in member_local_heads for c in members_h):
                                        new_trained[hid] = True
                                    else:
                                        new_trained[hid] = bool(prev_head_trained.get(hid, False))
                                self._cluster_head_trained = new_trained

                                if self.has_initial_clustered:
                                    self._cluster_churn_history.append(churn)
                                self.has_initial_clustered = True
                                self._last_dynamic_num_clusters = int(res.num_active_clusters)
                                self._last_dynamic_cluster_sizes = list(res.cluster_sizes)
                                self._last_effective_cluster_size = float(res.effective_cluster_size)
                                self._last_obs_count = len(obs)
                                self._last_loo_gap = float(res.mean_loo_gap)

                                if per_client_gate:
                                    self._client_parent_enabled.update(res.parent_enabled)
                                    for cid_obs, en_val in res.parent_enabled.items():
                                        if cid_obs in self.clients_state:
                                            self.clients_state[cid_obs].parent_enabled = bool(en_val)
                                    self.parent_gate_gap = float(res.mean_loo_gap)
                                else:
                                    self._apply_parent_gate(round_num, obs, filtered_signals)

                                if getattr(self, "client_communities", None) is not None and hasattr(self.topology, "client_to_head"):
                                    self._last_recovery_metrics = compute_clustering_recovery_metrics(
                                        self.topology.client_to_head,
                                        self.client_communities,
                                        parent_enabled=self._client_parent_enabled if per_client_gate else None,
                                    )
                                print(
                                    f"[Round {round_num}] Dynamic ({dyn_mode}/{sig_mode}) clustering: "
                                    f"active_K={res.num_active_clusters}, sizes={res.cluster_sizes}, "
                                    f"churn={churn:.3f}."
                                )
                return

            k_clusters = min(self.topology.num_clusters, len(filtered_signals))
            recluster_every = (
                max(1, int(round(num_total / max(1, len(participants)))))
                if fraction < 1.0
                else max(1, self.config.num_rounds // max(1, self.topology.num_clusters))
            )
            if (
                len(filtered_signals) >= k_clusters
                and k_clusters >= 2
                and (round_num == 1 or round_num % recluster_every == 0)
            ):
                from sklearn.cluster import AgglomerativeClustering
                from sklearn.metrics.pairwise import cosine_distances

                obs = sorted(filtered_signals.keys())
                mat = np.stack([filtered_signals[c].numpy() for c in obs], axis=0)
                prev_to_head = {}
                if round_num > 1:
                    try:
                        prev_to_head = {cid: self.topology.get_neighbors(cid)[0] for cid in range(num_total)}
                    except Exception:
                        prev_to_head = {}

                row_norms = np.linalg.norm(mat, axis=1, keepdims=True)
                mat_safe = np.where(row_norms > 1e-12, mat, 1e-12) if np.any(row_norms <= 1e-12) else mat
                d_mat = np.clip(cosine_distances(mat_safe), 0.0, 2.0)

                if np.isfinite(d_mat).all():
                    raw_labels = AgglomerativeClustering(
                        n_clusters=k_clusters, metric="precomputed", linkage="average"
                    ).fit_predict(d_mat)
                    if hasattr(self.topology, "client_to_head"):
                        for cid_obs, lbl in zip(obs, raw_labels):
                            self.topology.client_to_head[cid_obs] = -2 - int(lbl)
                        if prev_to_head and getattr(self.config.clients, "hep_hungarian_recluster", False):
                            self._align_cluster_ids_hungarian(prev_to_head, obs)
                        if prev_to_head:
                            churn = sum(
                                1 for cid_obs in obs
                                if prev_to_head.get(cid_obs) != self.topology.client_to_head.get(cid_obs)
                            ) / float(max(1, len(obs)))
                            self._cluster_churn_history.append(churn)
                    self.has_initial_clustered = True
                    print(
                        f"[Round {round_num}] Root-head Agglomerative Clustering updated "
                        f"{len(obs)} client(s) across {k_clusters} cluster(s)."
                    )
                    self._apply_parent_gate(round_num, obs, filtered_signals)
            return

        if not hasattr(self.topology, "build_update_similarity"):
            return

        should_recluster = False
        is_initial_trigger = False
        if not self.has_initial_clustered:
            if round_num >= self.warmup_min_rounds:
                stabilities = []
                for cid in accepted_participants:
                    if cid in self.prev_update_deltas:
                        d_prev = self.prev_update_deltas[cid]
                        d_curr = current_deltas[cid]
                        n_p, n_c = torch.norm(d_prev), torch.norm(d_curr)
                        if n_p > 1e-8 and n_c > 1e-8:
                            stabilities.append((torch.dot(d_prev, d_curr) / (n_p * n_c)).item())
                avg_stability = float(np.mean(stabilities)) if stabilities else 0.0
                if avg_stability >= self.stability_threshold or round_num >= self.warmup_max_rounds:
                    should_recluster = True
                    is_initial_trigger = True
        elif accepted_participants:
            misaligned_count = self._count_misaligned_clients(accepted_participants, current_deltas)
            if (misaligned_count / len(accepted_participants)) > self.misaligned_ratio_trigger:
                should_recluster = True

        if should_recluster:
            raw_pool = self.all_client_deltas if len(self.all_client_deltas) > len(current_deltas) else current_deltas
            cluster_deltas_pool = self.defense_hook.filter_clustering_signals(round_num, raw_pool, ctx)
            if cluster_deltas_pool:
                prev_to_head = {}
                if not is_initial_trigger:
                    try:
                        prev_to_head = {cid: self.topology.get_neighbors(cid)[0] for cid in range(num_total)}
                    except Exception:
                        prev_to_head = {}

                self.topology.build_update_similarity(
                    num_clients=num_total,
                    client_update_vectors=cluster_deltas_pool,
                    seed=self.config.env.seed + round_num,
                )

                if prev_to_head and hasattr(self.topology, "client_to_head"):
                    obs_keys = list(cluster_deltas_pool.keys())
                    if getattr(self.config.clients, "hep_hungarian_recluster", False):
                        self._align_cluster_ids_hungarian(prev_to_head, obs_keys)
                    churn = sum(
                        1 for cid_obs in obs_keys
                        if prev_to_head.get(cid_obs) != self.topology.client_to_head.get(cid_obs)
                    ) / float(max(1, len(obs_keys)))
                    self._cluster_churn_history.append(churn)

                if is_initial_trigger:
                    print(f"[Round {round_num}] Triggered Initial Update-Similarity Clustering. Resetting cluster heads to global model.")
                    for hid in self.cluster_heads_state.keys():
                        self.cluster_heads_state[hid].weights = self.server_weights.clone()
                    for cid in accepted_participants:
                        self.clients_state[cid].parent_head_state = None
                        self.clients_state[cid].local_head_state = None
                    self.has_initial_clustered = True
                else:
                    print(f"[Round {round_num}] Triggered Adaptive Re-Clustering due to client misalignment (>{100*self.misaligned_ratio_trigger:.0f}%). Carrying over head weights.")

                self._apply_parent_gate(round_num, list(cluster_deltas_pool.keys()), cluster_deltas_pool)

        self.prev_update_deltas.update(current_deltas)

    def _aggregate_clusters(
        self,
        round_num: int,
        cluster_updates_parent: Dict[int, List[ClientState]],
        parent_references: Dict[int, torch.Tensor],
        current_deltas: Dict[int, torch.Tensor],
        use_root_head_cluster: bool,
        avg_pairwise_sim: float,
        ctx: RoundContext,
    ):
        num_total = self.config.clients.num_clients
        dyn_mode = str(getattr(self.config.clients, "hep_dynamic_clustering_mode", "fixed"))
        per_client_gate = bool(getattr(self.config.clients, "hep_per_client_parent_gate", False))
        use_row_agg = bool(getattr(self.config.clients, "hep_parent_row_agg", False))

        if dyn_mode == "soft_graph" and self._soft_graph_weights:
            self._synthesize_soft_graph_parent_heads()

        for hid, states in cluster_updates_parent.items():
            if not states or hid not in self.cluster_heads_state:
                continue
            ref_w = parent_references.get(hid, self.cluster_heads_state[hid].weights)
            agg_states = states
            if per_client_gate:
                gated = [
                    s for s in states
                    if self._client_parent_enabled.get(s.client_id, getattr(s, "parent_enabled", True))
                ]
                if gated:
                    agg_states = gated
                    self._cluster_head_trained[hid] = True
            else:
                self._cluster_head_trained[hid] = True

            hook_out = self.defense_hook.aggregate_cluster(
                round_num, hid, agg_states, ref_w, ctx
            )
            if hook_out is not None:
                new_weights = hook_out
            elif (not use_root_head_cluster) and avg_pairwise_sim > self.cluster_sync_sim_threshold:
                new_weights = self.server_weights.clone()
            else:
                new_weights = self._aggregate_states_robustly(agg_states, ref_w)
                if use_row_agg:
                    new_weights = self._aggregate_parent_row_wise(agg_states, ref_w, new_weights)
            member_deltas = [current_deltas[s.client_id] for s in agg_states if s.client_id in current_deltas]
            n_k = sum(1 for cid in range(num_total) if self.topology.get_neighbors(cid)[0] == hid)
            self._apply_cluster_momentum(hid, new_weights, intra_cluster_deltas=member_deltas, cluster_size=n_k)

    def _get_server_momentum_mask(self, length: int, device) -> torch.Tensor:
        """Boolean mask marking ONLY backbone + root_head coordinates (never BN buffers or parent/local heads)."""
        if (
            self._server_momentum_mask is not None
            and self._server_momentum_mask.numel() == length
        ):
            if self._server_momentum_mask.device != device:
                self._server_momentum_mask = self._server_momentum_mask.to(device)
            return self._server_momentum_mask

        mask = torch.zeros(length, dtype=torch.bool, device=device)
        if self.param_slices is not None:
            for s, e in self.param_slices.backbone + self.param_slices.root_head:
                if 0 <= s < e <= length:
                    mask[s:e] = True
        else:
            mask.fill_(True)
            model = getattr(self.updater, "multihead_model", None) or getattr(self.updater, "global_model", None)
            if model is not None:
                for s, e in compute_buffer_slices(model):
                    if 0 <= s < e <= length:
                        mask[s:e] = False
        self._server_momentum_mask = mask
        return mask

    def _aggregate_global(
        self,
        round_num: int,
        all_root_contributions: List[ClientState],
        root_reference: torch.Tensor,
        ctx: RoundContext,
    ):
        if not all_root_contributions:
            return
        expected = len(root_reference)
        bad = [s.client_id for s in all_root_contributions if len(s.weights) != expected]
        if bad:
            print(f"[warn] dropping client updates with unexpected sizes: {bad}")
            all_root_contributions = [s for s in all_root_contributions if len(s.weights) == expected]
        if not all_root_contributions:
            return
        hook_out = self.defense_hook.aggregate_global(
            round_num, all_root_contributions, root_reference, ctx
        )
        agg_weights = (
            hook_out
            if hook_out is not None
            else self._aggregate_states_robustly(all_root_contributions, root_reference)
        )
        beta_s = float(getattr(self.config.clients, "hep_server_momentum", 0.0))
        if beta_s != 0.0:
            ref_dev = root_reference.to(agg_weights.device)
            delta = agg_weights - ref_dev
            mask = self._get_server_momentum_mask(delta.numel(), delta.device)
            if self._server_momentum_buf is None or self._server_momentum_buf.shape != delta.shape:
                self._server_momentum_buf = torch.zeros_like(delta)
            buf = self._server_momentum_buf.to(delta.device)
            if beta_s < 0.0:
                # Parameter-free cosine-aligned momentum:
                # beta_t = c_t / (1 + c_t) in [0, 0.5], where c_t = clamp(cos(delta_t, buf), 0, 1).
                # Automatically resets to 0.0 when update direction reverses (adaptive restart).
                d_m = delta[mask]
                b_m = buf[mask]
                d_norm = torch.linalg.norm(d_m)
                b_norm = torch.linalg.norm(b_m)
                if d_norm > 1e-12 and b_norm > 1e-12:
                    c_t = float(
                        torch.clamp(
                            torch.dot(d_m, b_m) / (d_norm * b_norm + 1e-12),
                            min=0.0,
                            max=1.0,
                        ).item()
                    )
                    eff_beta = c_t / (1.0 + c_t)
                else:
                    eff_beta = 0.0
            else:
                eff_beta = beta_s
            v_new = torch.where(mask, eff_beta * buf + delta, torch.zeros_like(delta))
            self._server_momentum_buf = v_new.detach()
            self.server_weights = ref_dev + torch.where(mask, v_new, delta)
        else:
            self.server_weights = agg_weights

    def evaluate_model(self, weights: torch.Tensor):
        geom = str(getattr(self.config.clients, "hep_root_head_geometry", "linear"))
        is_ensemble = getattr(self.config.clients, "use_ensemble", False) or getattr(self.config.clients, "hierarchical_ensemble", False)
        compute_mode = getattr(self.config.clients, "compute_optimization_mode", "shared_backbone")
        if geom == "linear" or not (is_ensemble and compute_mode == "shared_backbone"):
            return super().evaluate_model(weights)

        model = self.updater.multihead_model
        if not hasattr(model, "extract_features"):
            return super().evaluate_model(weights)

        vector_to_model(weights.to(self.device), model)
        model.eval()
        criterion = torch.nn.CrossEntropyLoss(reduction='sum')
        total_correct = 0
        total_samples = 0
        total_loss = 0.0
        ds_len = len(self.test_dataset) if hasattr(self.test_dataset, "__len__") else 1024
        test_batch_size = min(max(ds_len, 1), 1024)
        test_loader = get_fast_dataloader(self.test_dataset, batch_size=test_batch_size, shuffle=False)
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                feats = model.extract_features(images)
                outputs = self.updater.compute_root_logits(
                    feats, self.config.clients, root_head=model.fc2_root
                )
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                predicted = outputs.argmax(dim=1)
                total_samples += labels.size(0)
                total_correct += (predicted == labels).sum().item()
        acc = (100 * total_correct / total_samples) if total_samples > 0 else 0.0
        avg_loss = (total_loss / total_samples) if total_samples > 0 else 0.0
        return acc, avg_loss

    def _record_round_metrics(self, round_num: int, participants: List[int], ctx: RoundContext):
        num_total = self.config.clients.num_clients
        if not self.should_evaluate(round_num):
            self.metrics.log_round({
                "round": round_num,
                "participating_clients": len(participants),
                "total_clients_targeted": num_total,
                "evaluated": False,
            })
            return

        acc, test_loss = self.evaluate_model(self.server_weights)
        round_data: Dict[str, Any] = {
            "round": round_num,
            "test_accuracy": acc,
            "test_loss": test_loss,
            "participating_clients": len(participants),
            "total_clients_targeted": num_total,
            "evaluated": True,
            "cluster_churn_mean": (
                float(np.mean(self._cluster_churn_history)) if self._cluster_churn_history else 0.0
            ),
            "num_recluster_events": int(len(self._cluster_churn_history)),
            "cluster_churn_per_round": (
                float(np.sum(self._cluster_churn_history)) / float(max(1, round_num))
                if self._cluster_churn_history else 0.0
            ),
            "loo_parent_active_rate": (
                float(np.mean(self._loo_gate_history)) if self._loo_gate_history else 1.0
            ),
            "dynamic_num_clusters": int(self._last_dynamic_num_clusters),
            "dynamic_cluster_sizes": list(self._last_dynamic_cluster_sizes),
            "parent_active_client_frac": (
                float(np.mean([1.0 if v else 0.0 for v in self._client_parent_enabled.values()]))
                if self._client_parent_enabled
                else (1.0 if getattr(self.config.clients, "enable_parent_head", True) else 0.0)
            ),
            "mean_effective_cluster_size": float(self._last_effective_cluster_size),
        }
        alphas = [
            st.ensemble_alpha for st in self.clients_state.values()
            if getattr(st, "ensemble_alpha", None) is not None and len(st.ensemble_alpha) == 3
        ]
        if alphas:
            round_data["mean_simplex_alpha"] = [round(float(x), 4) for x in np.mean(alphas, axis=0)]

        if self.config.clients.use_ensemble or self.config.clients.hierarchical_ensemble:
            ens_acc, ens_loss = self.evaluate_ensemble(round_num)
            round_data["ensemble_test_accuracy"] = ens_acc
            round_data["ensemble_test_loss"] = ens_loss
            round_data["open_test_accuracy"] = float(getattr(self, "_last_open_acc", ens_acc))
            round_data["closed_test_accuracy"] = float(getattr(self, "_last_closed_acc", ens_acc))
            round_data.update(
                self._compute_holdout_metrics(getattr(self, "_last_per_client_open_accuracy", {}))
            )
            if self._last_tier_metrics:
                round_data.update(self._last_tier_metrics)
            if self._last_per_client_accuracy:
                accs = sorted(self._last_per_client_accuracy.values())
                round_data["worst_client_min_accuracy"] = float(accs[0])
                round_data["rawlsian_min_accuracy"] = float(accs[0])
                round_data["accuracy_variance"] = float(np.var(accs))
            if round_num == self.config.num_rounds and self._last_per_client_accuracy:
                accs = sorted(self._last_per_client_accuracy.values())
                k = max(1, int(np.ceil(0.1 * len(accs))))
                round_data["bottom10_fairness"] = float(np.mean(accs[:k]))
                round_data["open_bottom10_fairness"] = self._summarize_bottom10(
                    getattr(self, "_last_per_client_open_accuracy", {})
                )
                round_data["closed_bottom10_fairness"] = self._summarize_bottom10(
                    getattr(self, "_last_per_client_closed_accuracy", {})
                )
                round_data["per_client_accuracy"] = {
                    str(cid): round(acc, 4)
                    for cid, acc in sorted(self._last_per_client_accuracy.items())
                }

        if getattr(self, "client_communities", None) is not None and not self._last_recovery_metrics:
            dyn_mode = str(getattr(self.config.clients, "hep_dynamic_clustering_mode", "fixed"))
            if dyn_mode != "soft_graph" and hasattr(self.topology, "client_to_head"):
                per_client_gate = bool(getattr(self.config.clients, "hep_per_client_parent_gate", False))
                self._last_recovery_metrics = compute_clustering_recovery_metrics(
                    self.topology.client_to_head,
                    self.client_communities,
                    parent_enabled=self._client_parent_enabled if per_client_gate else None,
                )
        if self._last_recovery_metrics:
            round_data.update(self._last_recovery_metrics)

        hook_metrics = self.defense_hook.get_round_metrics(round_num, ctx)
        if hook_metrics:
            round_data.update(hook_metrics)

        self.metrics.log_round(round_data)

    def run_round(self, round_num: int):
        participants = self._select_participants()
        cluster_updates_parent = {hid: [] for hid in self.cluster_heads_state.keys()}
        cluster_updates_root = {hid: [] for hid in self.cluster_heads_state.keys()}

        root_reference = self.server_weights.clone()
        parent_references = {
            hid: self.cluster_heads_state[hid].weights.clone()
            for hid in self.cluster_heads_state.keys()
        }
        use_shared_backbone = (
            getattr(self.config.clients, "compute_optimization_mode", None) == "shared_backbone"
            and hasattr(self.updater, "multihead_model")
            and hasattr(self.updater.multihead_model, "fc2_parent")
        )
        use_root_head_cluster = bool(getattr(self.config.clients, "hep_root_head_clustering", False)) and use_shared_backbone
        root_head_before = self._extract_root_head_vector(self.server_weights) if use_root_head_cluster else None

        ctx = RoundContext(
            round_num=round_num,
            participants=participants,
            num_total_clients=self.config.clients.num_clients,
            root_reference=root_reference,
            parent_references=parent_references,
            default_aggregator=self.aggregator,
            clients_state=self.clients_state,
            param_slices=self.param_slices,
        )

        weights_before = self._distribute_models(participants, use_shared_backbone)
        accepted_participants, current_deltas, current_root_deltas = self._run_local_updates(
            round_num, participants, weights_before, use_root_head_cluster, root_head_before, ctx
        )

        post_agg_recluster = bool(getattr(self.config.clients, "hep_recluster_post_agg", False))
        if not post_agg_recluster:
            self._update_clustering(
                round_num,
                participants,
                accepted_participants,
                current_deltas,
                current_root_deltas,
                use_root_head_cluster,
                ctx,
            )

        for client_id in accepted_participants:
            updated_state = self.clients_state[client_id]
            head_id = self.topology.get_neighbors(client_id)[0]
            s_parent = updated_state.copy()
            if updated_state.parent_weights is not None:
                s_parent.weights = updated_state.parent_weights
            cluster_updates_parent.setdefault(head_id, []).append(s_parent)
            cluster_updates_root.setdefault(head_id, []).append(updated_state)

        avg_pairwise_sim = (
            0.0 if use_root_head_cluster
            else self._avg_intra_cluster_similarity(accepted_participants, current_deltas)
        )
        self._aggregate_clusters(
            round_num,
            cluster_updates_parent,
            parent_references,
            current_deltas,
            use_root_head_cluster,
            avg_pairwise_sim,
            ctx,
        )

        all_root_contributions = []
        for states in cluster_updates_root.values():
            all_root_contributions.extend(states)
        self._aggregate_global(round_num, all_root_contributions, root_reference, ctx)

        if post_agg_recluster:
            self._update_clustering(
                round_num,
                participants,
                accepted_participants,
                current_deltas,
                current_root_deltas,
                use_root_head_cluster,
                ctx,
            )

        if bool(getattr(self.config.clients, "hep_per_client_parent_gate", False)) and self._client_parent_enabled:
            active_frac = float(np.mean([1.0 if v else 0.0 for v in self._client_parent_enabled.values()]))
            self._loo_gate_history.append(active_frac > 0.0)
        else:
            self._loo_gate_history.append(bool(getattr(self.config.clients, "enable_parent_head", True)))
        self._record_round_metrics(round_num, participants, ctx)

    # ------------------------------------------------------------------
    # Clustering controller helpers
    # ------------------------------------------------------------------

    def _client_cluster_affinities(self, clients, current_deltas):
        """Directional affinity of each client to its own cluster centroid vs.
        the nearest alternate centroid: cid -> (own_sim, best_other_sim)."""
        cluster_centroids = {}
        for hid in self.cluster_heads_state.keys():
            member_cids = [cid for cid in clients if self.topology.get_neighbors(cid)[0] == hid]
            if member_cids:
                member_deltas = torch.stack([current_deltas[cid] for cid in member_cids])
                cluster_centroids[hid] = torch.mean(member_deltas, dim=0)

        affinities = {}
        if len(cluster_centroids) <= 1:
            return affinities

        for cid in clients:
            curr_head = self.topology.get_neighbors(cid)[0]
            d_cid = current_deltas[cid]
            norm_cid = torch.norm(d_cid)
            if norm_cid < 1e-8:
                continue

            sims = {}
            for hid, cent in cluster_centroids.items():
                norm_cent = torch.norm(cent)
                if norm_cent > 1e-8:
                    sims[hid] = (torch.dot(d_cid, cent) / (norm_cid * norm_cent)).item()

            if curr_head in sims:
                best_other_sim = max([s for h, s in sims.items() if h != curr_head], default=-1.0)
                affinities[cid] = (sims[curr_head], best_other_sim)
        return affinities

    def _align_cluster_ids_hungarian(self, old_to_head, obs_clients):
        """Preserve cluster head IDs across re-clustering via Hungarian overlap matching."""
        from scipy.optimize import linear_sum_assignment
        hids = sorted(self.cluster_heads_state.keys())
        k = len(hids)
        idx_map = {h: i for i, h in enumerate(hids)}
        cost = np.zeros((k, k), dtype=int)
        for cid in obs_clients:
            nh = self.topology.client_to_head.get(cid)
            oh = old_to_head.get(cid)
            if nh in idx_map and oh in idx_map:
                cost[idx_map[nh], idx_map[oh]] += 1
        r_ind, c_ind = linear_sum_assignment(-cost)
        remap = {hids[int(r)]: hids[int(c)] for r, c in zip(r_ind, c_ind)}
        for cid in obs_clients:
            nh = self.topology.client_to_head.get(cid)
            if nh is not None:
                self.topology.client_to_head[cid] = remap.get(nh, nh)

    def _loo_cluster_separability(self, clients, deltas) -> float:
        """Unbiased Leave-One-Out intra-cluster cosine margin (0.0 for singletons)."""
        hids = list(self.cluster_heads_state.keys())
        sums = {}
        cnts = {}
        valid = []
        for cid in clients:
            d = deltas.get(cid)
            if d is None:
                continue
            nd = torch.norm(d)
            if nd < 1e-8:
                continue
            hid = self.topology.get_neighbors(cid)[0]
            u = d / nd
            sums[hid] = u.clone() if hid not in sums else (sums[hid] + u)
            cnts[hid] = cnts.get(hid, 0) + 1
            valid.append((cid, hid, u))
        if not valid:
            return 0.0
        cents = {}
        for h, s in sums.items():
            ns = torch.norm(s)
            if ns > 1e-8:
                cents[h] = s / ns
        gaps = []
        for cid, hid, u in valid:
            if cnts.get(hid, 0) <= 1:
                own = 0.0
            else:
                lc = sums[hid] - u
                nlc = torch.norm(lc)
                own = float(torch.dot(u, lc / nlc).item()) if nlc > 1e-8 else 0.0
            other = max((float(torch.dot(u, c).item()) for h, c in cents.items() if h != hid), default=0.0)
            gaps.append(own - other)
        return float(np.mean(gaps)) if gaps else 0.0

    def _count_misaligned_clients(self, all_clients, current_deltas) -> int:
        """Count clients whose update direction matches another cluster centroid
        better than their own by more than misalignment_threshold."""
        affinities = self._client_cluster_affinities(all_clients, current_deltas)
        return sum(
            1 for own_sim, best_other_sim in affinities.values()
            if best_other_sim - own_sim > self.misalignment_threshold
        )

    def _avg_intra_cluster_similarity(self, all_clients, current_deltas) -> float:
        """O(N*K) mean cosine similarity of members to their cluster centroid."""
        cluster_sims = []
        for hid in self.cluster_heads_state.keys():
            member_cids = [cid for cid in all_clients if self.topology.get_neighbors(cid)[0] == hid and cid in current_deltas]
            if len(member_cids) > 1:
                member_deltas = torch.stack([current_deltas[cid] for cid in member_cids])
                centroid = torch.mean(member_deltas, dim=0)
                norm_cent = torch.norm(centroid)
                if norm_cent > 1e-8:
                    for cid in member_cids:
                        d_c = current_deltas[cid]
                        n_c = torch.norm(d_c)
                        if n_c > 1e-8:
                            cluster_sims.append((torch.dot(d_c, centroid) / (n_c * norm_cent)).item())
        return float(np.mean(cluster_sims)) if cluster_sims else 0.0

    # ------------------------------------------------------------------
    # Cluster-head server-side momentum
    # ------------------------------------------------------------------

    def _apply_cluster_momentum(self, hid, new_weights, intra_cluster_deltas=None, cluster_size=None):
        """Cluster momentum: exact participation share (beta < 0) or dynamic Kalman/MMSE (beta == 0)."""
        old = self.cluster_heads_state[hid].weights
        if old is None or old.shape != new_weights.shape:
            self.cluster_heads_state[hid].weights = new_weights
            return

        beta = getattr(self.config.clients, "cluster_momentum_beta", 0.0)
        if beta < 0.0:
            n_active = len(intra_cluster_deltas) if intra_cluster_deltas is not None else 0
            n_k = max(n_active, int(cluster_size or 0), 1)
            beta = 1.0 - float(n_active) / float(n_k)
        elif beta == 0.0 and intra_cluster_deltas is not None and len(intra_cluster_deltas) > 1:
            stacked_d = torch.stack(intra_cluster_deltas)
            mean_d = torch.mean(stacked_d, dim=0)
            norm_sq = torch.sum(mean_d ** 2).item()
            var_k = torch.mean(torch.sum((stacked_d - mean_d) ** 2, dim=1)).item()
            beta = float(var_k / (var_k + norm_sq + 1e-8))
            beta = min(0.90, max(0.10, beta))

        if beta > 0.0:
            self.cluster_heads_state[hid].weights = beta * old + (1.0 - beta) * new_weights
        else:
            self.cluster_heads_state[hid].weights = new_weights

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _apply_top2_routing(self, weights, client_id):
        """Gated Top-2 head routing (learnings doc §3 Rec. 2).

        Suppresses the drag-inducing third head when cluster affinity is clear:
        strong own-centroid similarity -> trust Root+Parent (drop Local noise);
        weak similarity -> fall back to Root+Local (drop cluster regularization).
        """
        cfg = self.config.clients
        if not getattr(cfg, "top2_routing", False):
            return weights
        aff = self.client_cluster_affinities.get(client_id)
        if aff is None:
            return weights

        own_sim, _ = aff
        w_local, w_parent, w_root = weights
        if own_sim >= self.cluster_sync_sim_threshold:
            w_local = 0.0
        else:
            w_parent = 0.0
        total = w_local + w_parent + w_root
        if total <= 1e-12:
            return (0.0, 0.0, 1.0)
        return (w_local / total, w_parent / total, w_root / total)

    def evaluate_ensemble(self, round_num: int = None):
        """
        Evaluate an ensemble of Root, Parent, and Local models.
        Supports Loss-Calibrated Dynamic Weighting incorporating prediction entropy and training loss.
        """
        clients_cfg = self.config.clients
        weighting_mode = clients_cfg.ensemble_weighting_mode
        compute_mode = clients_cfg.compute_optimization_mode
        loss_beta = clients_cfg.loss_weight_beta
        tau = clients_cfg.ensemble_temperature
        static_weights = (
            clients_cfg.ensemble_alpha,
            clients_cfg.ensemble_beta,
            max(0.0, 1.0 - clients_cfg.ensemble_alpha - clients_cfg.ensemble_beta),
        )
        temps = (clients_cfg.eval_temp_local, clients_cfg.eval_temp_parent, clients_cfg.eval_temp_root)
        iid_threshold = clients_cfg.iid_route_threshold

        criterion = torch.nn.CrossEntropyLoss(reduction='sum')
        total_correct = 0
        total_open_correct = 0
        total_closed_correct = 0
        total_root_solo_correct = 0
        total_parent_solo_correct = 0
        total_local_solo_correct = 0
        total_two_tier_open_correct = 0
        total_samples = 0
        total_loss = 0.0
        per_client_stats = {}
        per_client_open = {}
        per_client_closed = {}
        self._last_per_client_accuracy = {}
        self._last_per_client_open_accuracy = {}
        self._last_per_client_closed_accuracy = {}
        self._last_open_acc = 0.0
        self._last_closed_acc = 0.0
        self._last_tier_metrics = {}

        if compute_mode == "shared_backbone":
            multi_model = self.updater.multihead_model
            multi_model.eval()

            # Precompute global consensus backbone features and fc2_root logits once across the test dataset
            # when FastDataset tensors are available (eliminates N redundant backbone passes for non-extreme clients)
            server_w_dev = self.server_weights.to(self.device)
            vector_to_model(server_w_dev, multi_model)
            global_root_state = {k: v.clone() for k, v in multi_model.fc2_root.state_dict().items()}
            cluster_parent_states = {}
            for hid, h_state in self.cluster_heads_state.items():
                if h_state.weights is not None and len(h_state.weights) == len(server_w_dev):
                    cluster_parent_states[hid] = self._extract_parent_head_state(h_state.weights)

            has_fast_test = (
                hasattr(self.test_dataset, "images")
                and hasattr(self.test_dataset, "labels")
                and isinstance(self.test_dataset.images, torch.Tensor)
                and hasattr(self, "client_test_indices_t")
                and hasattr(multi_model, "extract_features")
            )
            features_global_all = None
            logits_root_all = None
            if has_fast_test and len(self.test_dataset.images) > 0:
                images_all = self.test_dataset.images
                with torch.no_grad():
                    if len(images_all) > 1024:
                        f_chunks, r_chunks = [], []
                        for start in range(0, len(images_all), 1024):
                            f_c = multi_model.extract_features(images_all[start:start + 1024])
                            f_chunks.append(f_c)
                            r_chunks.append(
                                self.updater.compute_root_logits(f_c, clients_cfg, root_head=multi_model.fc2_root)
                            )
                        features_global_all = torch.cat(f_chunks, dim=0)
                        logits_root_all = torch.cat(r_chunks, dim=0)
                    else:
                        features_global_all = multi_model.extract_features(images_all)
                        logits_root_all = self.updater.compute_root_logits(
                            features_global_all, clients_cfg, root_head=multi_model.fc2_root
                        )

            for client_id in range(self.config.clients.num_clients):
                state = self.clients_state[client_id]
                if getattr(state, "is_byzantine", False):
                    continue

                client_test_ds = self.client_test_datasets[client_id]
                if len(client_test_ds) == 0:
                    continue

                head_id = self.topology.get_neighbors(client_id)[0]
                client_r_skew = getattr(state, "r_skew", 0.5)
                staleness_win_cfg = getattr(clients_cfg, "s_afr_staleness_window", 0)
                if staleness_win_cfg is None or staleness_win_cfg <= 0:
                    fade_tau_cfg = getattr(clients_cfg, "s_afr_fade_tau", 0.0)
                    if fade_tau_cfg is not None and fade_tau_cfg > 0:
                        eff_win = float(fade_tau_cfg)
                    elif round_num is not None:
                        eff_win = max(1.0, float(round_num) / float(max(1, getattr(state, "participation_count", 1))))
                    else:
                        eff_win = 0.0
                else:
                    eff_win = float(staleness_win_cfg)
                is_stale = (
                    getattr(clients_cfg, "s_afr_enabled", False)
                    and round_num is not None
                    and (client_id not in self.last_sampled_round or (round_num - self.last_sampled_round[client_id]) > eff_win)
                )
                never_participated = getattr(state, "participation_count", 0) == 0

                use_soft_graph = (
                    getattr(clients_cfg, "hep_dynamic_clustering_mode", "fixed") == "soft_graph"
                )
                per_client_gate = bool(getattr(clients_cfg, "hep_per_client_parent_gate", False))
                dyn_mode_ev = str(getattr(clients_cfg, "hep_dynamic_clustering_mode", "fixed"))
                default_p_ev = False if (per_client_gate and dyn_mode_ev != "fixed") else True
                client_enable_parent = bool(getattr(self.config.clients, "enable_parent_head", True)) and (
                    bool(self._client_parent_enabled.get(client_id, default_p_ev))
                    if per_client_gate
                    else True
                )

                # Load cluster parent head and client local head
                cur_parent_sd = None
                if use_soft_graph and client_id in self._client_parent_heads:
                    cur_parent_sd = self._client_parent_heads[client_id]
                    multi_model.fc2_parent.load_state_dict(cur_parent_sd)
                elif head_id in cluster_parent_states:
                    cur_parent_sd = cluster_parent_states[head_id]
                    multi_model.fc2_parent.load_state_dict(cur_parent_sd)
                elif state.parent_head_state is not None:
                    cur_parent_sd = state.parent_head_state
                    multi_model.fc2_parent.load_state_dict(cur_parent_sd)
                if state.local_head_state is not None:
                    multi_model.fc2_local.load_state_dict(state.local_head_state)
                multi_model.fc2_root.load_state_dict(global_root_state)

                local_head_eval = multi_model.fc2_local
                eval_scales = getattr(state, "head_logit_scales", None)
                eval_alpha = getattr(state, "ensemble_alpha", None)

                fixed_blend_weights = self._safr_blend_weights(state, client_id, round_num, iid_threshold)

                # Fast path: use precomputed global consensus features when r_skew >= 0.3, stale, never sampled,
                # or when hep_root_head_clustering is enabled (shared backbone + LOO-gated heads)
                use_cached_global_feats = (
                    features_global_all is not None
                    and client_id in self.client_test_indices_t
                    and len(self.client_test_indices_t[client_id]) == len(client_test_ds)
                    and (
                        bool(getattr(clients_cfg, "hep_root_head_clustering", False))
                        or client_r_skew >= 0.3
                        or is_stale
                        or never_participated
                    )
                )

                if use_cached_global_feats:
                    idxs = self.client_test_indices_t[client_id]
                    with torch.no_grad():
                        c_feats = features_global_all[idxs]
                        labels = self.test_dataset.labels[idxs]
                        logits_root = logits_root_all[idxs]
                        logits_parent = multi_model.fc2_parent(c_feats)
                        logits_local = local_head_eval(c_feats)

                        scales = eval_scales
                        if scales is not None and len(scales) == 3:
                            logits_local = logits_local / max(1e-6, float(scales[0]))
                            logits_parent = logits_parent / max(1e-6, float(scales[1]))
                            logits_root = logits_root / max(1e-6, float(scales[2]))

                        b_weights = fixed_blend_weights
                        if b_weights is None:
                            if getattr(clients_cfg, "hep_exact_simplex_alpha", False) and eval_alpha is not None and len(eval_alpha) == 3:
                                b_weights = tuple(float(v) for v in eval_alpha)
                            else:
                                dynamic = compute_head_weights(
                                    weighting_mode, logits_root, logits_parent, logits_local,
                                    state.head_losses, eval_alpha,
                                    loss_beta, tau, static_weights)
                                b_weights = self._apply_top2_routing(dynamic, client_id)
                        w_local, w_parent, w_root = b_weights
                        if not client_enable_parent:
                            w_parent = 0.0
                            tot_w = w_local + w_root
                            if tot_w > 0:
                                w_local, w_root = w_local / tot_w, w_root / tot_w
                            else:
                                w_local, w_root = 0.5, 0.5
                        if getattr(clients_cfg, "hep_norm_blend_logits", False) and scales is not None:
                            t_l = t_p = t_r = 1.0
                        elif getattr(self.config.clients, "dynamic_temperature", True):
                            std_l = logits_local.std().item()
                            std_p = logits_parent.std().item()
                            std_r = logits_root.std().item()
                            if std_r > 1e-6:
                                t_l = max(0.2, min(2.0, std_l / std_r))
                                t_p = max(0.2, min(2.0, std_p / std_r))
                                t_r = 1.0
                            else:
                                t_l, t_p, t_r = temps
                        else:
                            t_l, t_p, t_r = temps

                        logits_ensemble = (
                            w_local * (logits_local / t_l)
                            + w_parent * (logits_parent / t_p)
                            + w_root * (logits_root / t_r)
                        )
                        tot_2t = w_local + w_root
                        if tot_2t > 1e-12:
                            w_l2, w_r2 = w_local / tot_2t, w_root / tot_2t
                        else:
                            w_l2, w_r2 = 0.5, 0.5
                        logits_2t = w_l2 * (logits_local / t_l) + w_r2 * (logits_root / t_r)
                        total_root_solo_correct += (logits_root.argmax(dim=1) == labels).sum().item()
                        total_parent_solo_correct += (logits_parent.argmax(dim=1) == labels).sum().item()
                        total_local_solo_correct += (logits_local.argmax(dim=1) == labels).sum().item()
                        total_two_tier_open_correct += (logits_2t.argmax(dim=1) == labels).sum().item()
                        loss = criterion(logits_ensemble, labels)
                        total_loss += loss.item()
                        open_pred = logits_ensemble.argmax(dim=1)
                        c_mask = (
                            state.active_mask.to(self.device)
                            if getattr(state, "active_mask", None) is not None
                            else self._get_client_active_mask(client_id).to(self.device)
                        ).unsqueeze(0)
                        closed_pred = logits_ensemble.masked_fill(~c_mask, -1e4).argmax(dim=1)
                        if getattr(self.config.clients, "active_class_inference_mask", True) and getattr(state, "active_mask", None) is not None:
                            predicted = closed_pred
                        else:
                            predicted = open_pred
                        c_total = labels.size(0)
                        c_correct = (predicted == labels).sum().item()
                        c_open = (open_pred == labels).sum().item()
                        c_closed = (closed_pred == labels).sum().item()
                        total_samples += c_total
                        total_correct += c_correct
                        total_open_correct += c_open
                        total_closed_correct += c_closed
                        if c_total > 0:
                            per_client_stats[client_id] = (c_correct / c_total) * 100.0
                            per_client_open[client_id] = (c_open / c_total) * 100.0
                            per_client_closed[client_id] = (c_closed / c_total) * 100.0
                    continue

                # Extreme-skew or non-FastDataset path: interpolate backbone between local and server_weights
                if not never_participated and state.weights is not None and len(state.weights) == len(server_w_dev):
                    rho_i = float(min(1.0, max(0.2, client_r_skew)))
                    interp_w = (1.0 - rho_i) * state.weights.to(self.device) + rho_i * server_w_dev
                    vector_to_model(interp_w, multi_model)
                else:
                    vector_to_model(server_w_dev, multi_model)

                if cur_parent_sd is not None:
                    multi_model.fc2_parent.load_state_dict(cur_parent_sd)
                elif head_id in cluster_parent_states:
                    multi_model.fc2_parent.load_state_dict(cluster_parent_states[head_id])
                elif state.parent_head_state is not None:
                    multi_model.fc2_parent.load_state_dict(state.parent_head_state)
                if state.local_head_state is not None:
                    multi_model.fc2_local.load_state_dict(state.local_head_state)
                multi_model.fc2_root.load_state_dict(global_root_state)
                multi_model.eval()

                c_correct, c_open, c_closed, c_total = 0, 0, 0, 0
                c_mask = (
                    state.active_mask.to(self.device)
                    if getattr(state, "active_mask", None) is not None
                    else self._get_client_active_mask(client_id).to(self.device)
                ).unsqueeze(0)
                test_loader = get_fast_dataloader(client_test_ds, batch_size=min(len(client_test_ds), 1024), shuffle=False)
                with torch.no_grad():
                    for images, labels in test_loader:
                        images, labels = images.to(self.device), labels.to(self.device)
                        if (
                            getattr(clients_cfg, "hep_root_head_geometry", "linear") != "linear"
                            and hasattr(multi_model, "extract_features")
                        ):
                            c_feats = multi_model.extract_features(images)
                            logits_root = self.updater.compute_root_logits(
                                c_feats, clients_cfg, root_head=multi_model.fc2_root
                            )
                            logits_parent = multi_model.fc2_parent(c_feats)
                            logits_local = local_head_eval(c_feats)
                        else:
                            logits_root, logits_parent, logits_local = multi_model(images, head="all")

                        scales = eval_scales
                        if scales is not None and len(scales) == 3:
                            logits_local = logits_local / max(1e-6, float(scales[0]))
                            logits_parent = logits_parent / max(1e-6, float(scales[1]))
                            logits_root = logits_root / max(1e-6, float(scales[2]))

                        b_weights = fixed_blend_weights
                        if b_weights is None:
                            if getattr(clients_cfg, "hep_exact_simplex_alpha", False) and eval_alpha is not None and len(eval_alpha) == 3:
                                b_weights = tuple(float(v) for v in eval_alpha)
                            else:
                                dynamic = compute_head_weights(
                                    weighting_mode, logits_root, logits_parent, logits_local,
                                    state.head_losses, eval_alpha,
                                    loss_beta, tau, static_weights)
                                b_weights = self._apply_top2_routing(dynamic, client_id)
                        w_local, w_parent, w_root = b_weights
                        if not client_enable_parent:
                            w_parent = 0.0
                            tot_w = w_local + w_root
                            if tot_w > 0:
                                w_local, w_root = w_local / tot_w, w_root / tot_w
                            else:
                                w_local, w_root = 0.5, 0.5
                        # Dynamic Logit Dispersion Temperature Matching
                        if getattr(clients_cfg, "hep_norm_blend_logits", False) and scales is not None:
                            t_l = t_p = t_r = 1.0
                        elif getattr(self.config.clients, "dynamic_temperature", True):
                            std_l = logits_local.std().item()
                            std_p = logits_parent.std().item()
                            std_r = logits_root.std().item()
                            if std_r > 1e-6:
                                t_l = max(0.2, min(2.0, std_l / std_r))
                                t_p = max(0.2, min(2.0, std_p / std_r))
                                t_r = 1.0
                            else:
                                t_l, t_p, t_r = temps
                        else:
                            t_l, t_p, t_r = temps

                        logits_ensemble = (
                            w_local * (logits_local / t_l)
                            + w_parent * (logits_parent / t_p)
                            + w_root * (logits_root / t_r)
                        )
                        tot_2t = w_local + w_root
                        if tot_2t > 1e-12:
                            w_l2, w_r2 = w_local / tot_2t, w_root / tot_2t
                        else:
                            w_l2, w_r2 = 0.5, 0.5
                        logits_2t = w_l2 * (logits_local / t_l) + w_r2 * (logits_root / t_r)
                        total_root_solo_correct += (logits_root.argmax(dim=1) == labels).sum().item()
                        total_parent_solo_correct += (logits_parent.argmax(dim=1) == labels).sum().item()
                        total_local_solo_correct += (logits_local.argmax(dim=1) == labels).sum().item()
                        total_two_tier_open_correct += (logits_2t.argmax(dim=1) == labels).sum().item()
                        loss = criterion(logits_ensemble, labels)
                        total_loss += loss.item()
                        open_pred = logits_ensemble.argmax(dim=1)
                        closed_pred = logits_ensemble.masked_fill(~c_mask, -1e4).argmax(dim=1)
                        if getattr(self.config.clients, "active_class_inference_mask", True) and getattr(state, "active_mask", None) is not None:
                            predicted = closed_pred
                        else:
                            predicted = open_pred
                        total_samples += labels.size(0)
                        hits = (predicted == labels).sum().item()
                        hits_open = (open_pred == labels).sum().item()
                        hits_closed = (closed_pred == labels).sum().item()
                        total_correct += hits
                        total_open_correct += hits_open
                        total_closed_correct += hits_closed
                        c_correct += hits
                        c_open += hits_open
                        c_closed += hits_closed
                        c_total += labels.size(0)
                if c_total > 0:
                    per_client_stats[client_id] = (c_correct / c_total) * 100.0
                    per_client_open[client_id] = (c_open / c_total) * 100.0
                    per_client_closed[client_id] = (c_closed / c_total) * 100.0
        else:
            root_model = self.updater.global_model
            parent_model = self.updater.parent_model
            local_model = self.updater.local_model

            root_model.eval()
            parent_model.eval()
            local_model.eval()

            for client_id in range(self.config.clients.num_clients):
                state = self.clients_state[client_id]
                if getattr(state, "is_byzantine", False):
                    continue

                vector_to_model(self.server_weights.to(self.device), root_model)
                head_id = self.topology.get_neighbors(client_id)[0]
                agg_parent_weights = self.cluster_heads_state[head_id].weights

                if state.parent_weights is not None:
                    vector_to_model(agg_parent_weights.to(self.device), parent_model)
                else:
                    vector_to_model(self.server_weights.to(self.device), parent_model)

                if state.local_weights is not None:
                    vector_to_model(state.local_weights.to(self.device), local_model)
                else:
                    vector_to_model(state.weights.to(self.device), local_model)

                client_test_ds = self.client_test_datasets[client_id]
                if len(client_test_ds) == 0:
                    continue

                c_correct, c_open, c_closed, c_total = 0, 0, 0, 0
                c_mask = (
                    state.active_mask.to(self.device)
                    if getattr(state, "active_mask", None) is not None
                    else self._get_client_active_mask(client_id).to(self.device)
                ).unsqueeze(0)
                test_loader = get_fast_dataloader(client_test_ds, batch_size=min(len(client_test_ds), 1024), shuffle=False)
                with torch.no_grad():
                    for images, labels in test_loader:
                        images, labels = images.to(self.device), labels.to(self.device)
                        logits_root = root_model(images)
                        logits_parent = parent_model(images)
                        logits_local = local_model(images)

                        dynamic = compute_head_weights(
                            weighting_mode, logits_root, logits_parent, logits_local,
                            state.head_losses, getattr(state, "ensemble_alpha", None),
                            loss_beta, tau, static_weights)
                        w_local, w_parent, w_root = self._apply_top2_routing(dynamic, client_id)

                        logits_ensemble = w_local * logits_local + w_parent * logits_parent + w_root * logits_root
                        loss = criterion(logits_ensemble, labels)
                        total_loss += loss.item()
                        open_pred = logits_ensemble.argmax(dim=1)
                        closed_pred = logits_ensemble.masked_fill(~c_mask, -1e4).argmax(dim=1)
                        if getattr(self.config.clients, "active_class_inference_mask", True) and getattr(state, "active_mask", None) is not None:
                            predicted = closed_pred
                        else:
                            predicted = open_pred
                        total_samples += labels.size(0)
                        hits = (predicted == labels).sum().item()
                        hits_open = (open_pred == labels).sum().item()
                        hits_closed = (closed_pred == labels).sum().item()
                        total_correct += hits
                        total_open_correct += hits_open
                        total_closed_correct += hits_closed
                        c_correct += hits
                        c_open += hits_open
                        c_closed += hits_closed
                        c_total += labels.size(0)
                if c_total > 0:
                    per_client_stats[client_id] = (c_correct / c_total) * 100.0
                    per_client_open[client_id] = (c_open / c_total) * 100.0
                    per_client_closed[client_id] = (c_closed / c_total) * 100.0

        if total_samples == 0:
            return 0.0, 0.0

        self._last_per_client_accuracy = per_client_stats
        self._last_per_client_open_accuracy = per_client_open
        self._last_per_client_closed_accuracy = per_client_closed
        avg_acc = (total_correct / total_samples) * 100.0
        self._last_open_acc = float((total_open_correct / total_samples) * 100.0)
        self._last_closed_acc = float((total_closed_correct / total_samples) * 100.0)
        if compute_mode == "shared_backbone":
            two_tier_acc = float((total_two_tier_open_correct / total_samples) * 100.0)
            self._last_tier_metrics = {
                "root_solo_acc": round(float((total_root_solo_correct / total_samples) * 100.0), 4),
                "parent_solo_acc": round(float((total_parent_solo_correct / total_samples) * 100.0), 4),
                "local_solo_acc": round(float((total_local_solo_correct / total_samples) * 100.0), 4),
                "two_tier_no_parent_open_acc": round(two_tier_acc, 4),
                "parent_inference_lift": round(self._last_open_acc - two_tier_acc, 4),
            }
        avg_loss = total_loss / total_samples
        return avg_acc, avg_loss

    # ------------------------------------------------------------------
    # Staleness-Aware Fallback Routing (S-AFR)
    # ------------------------------------------------------------------

    def _safr_blend_weights(self, state, client_id, round_num, iid_threshold):
        """Return fixed blend weights when S-AFR or hard-IID routing applies,
        else None (per-batch dynamic weighting)."""
        clients_cfg = self.config.clients
        client_r_skew = getattr(state, "r_skew", 0.5)

        # Uniform/IID regime: optional hard Root head routing (disabled when iid_threshold <= 0)
        if 0.0 < float(iid_threshold) <= 1.0 and client_r_skew >= float(iid_threshold):
            return (0.0, 0.0, 1.0)

        if not getattr(clients_cfg, "s_afr_enabled", False) or round_num is None:
            return None

        last_sampled = self.last_sampled_round.get(client_id, None)
        if last_sampled is None:
            if getattr(clients_cfg, "participation_fraction", 1.0) < 1.0:
                return (0.0, 0.0, 1.0)
            return None

        # [EXPERIMENTAL / WIP - untested] Optional unseen-only S-AFR routing (default False)
        if bool(getattr(clients_cfg, "s_afr_unseen_only", False)):
            return None

        staleness = round_num - last_sampled
        # Dynamic Poisson Staleness scale: tau_0 = 1 / C_p,i
        fade_tau = getattr(clients_cfg, "s_afr_fade_tau", None)
        if fade_tau is None or fade_tau <= 0:
            part_count = getattr(state, "participation_count", 1)
            tau_0 = max(1.0, float(round_num) / float(max(1, part_count)))
        else:
            tau_0 = float(fade_tau)

        staleness_win = getattr(clients_cfg, "s_afr_staleness_window", 0)
        if staleness_win is None or staleness_win <= 0:
            # Parameter-free continuous Poisson fade starting at staleness == tau_0 (no cliff jump)
            if staleness <= tau_0:
                return None
            fade = float(np.exp(-(staleness - tau_0) / tau_0))
        else:
            if staleness <= staleness_win:
                return None
            fade = float(np.exp(-staleness / tau_0))
        prior = getattr(state, "ensemble_alpha", None)
        if prior is not None and len(prior) == 3:
            w_local, w_parent = prior[0] * fade, prior[1] * fade
        else:
            w_local = clients_cfg.ensemble_alpha * fade
            w_parent = clients_cfg.ensemble_beta * fade
        w_root = max(0.0, 1.0 - w_local - w_parent)
        per_client_gate = bool(getattr(clients_cfg, "hep_per_client_parent_gate", False))
        dyn_mode_s = str(getattr(clients_cfg, "hep_dynamic_clustering_mode", "fixed"))
        default_p_s = False if (per_client_gate and dyn_mode_s != "fixed") else True
        client_enable_parent = bool(getattr(clients_cfg, "enable_parent_head", True)) and (
            bool(self._client_parent_enabled.get(client_id, default_p_s))
            if per_client_gate
            else True
        )
        if not client_enable_parent:
            w_parent = 0.0
            tot_w = w_local + w_root
            if tot_w > 0:
                w_local, w_root = w_local / tot_w, w_root / tot_w
            else:
                w_local, w_root = 0.5, 0.5
        return (w_local, w_parent, w_root)
