"""Dynamic clustering, row-profile similarity, soft-graph weights, and cluster-head reconciliation for FedHEP."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering

from src.core.interfaces import ClientState


@dataclass
class DynamicClusterResult:
    """Output of dynamic hard-clustering selection (auto-K or modularity)."""

    labels: Dict[int, int]
    parent_enabled: Dict[int, bool]
    num_active_clusters: int
    cluster_sizes: List[int]
    mean_loo_gap: float
    effective_cluster_size: float


def _to_numpy(vec) -> np.ndarray:
    if isinstance(vec, torch.Tensor):
        return vec.detach().cpu().float().numpy().reshape(-1)
    return np.asarray(vec, dtype=np.float32).reshape(-1)


def compute_cluster_similarity_matrix(
    signals: Dict[int, torch.Tensor],
    obs: List[int],
    signal_mode: str = "full",
    num_classes: int = 100,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Build symmetric pairwise similarity and distance matrices for observed clients.

    Returns ``(sim_mat, dist_mat, norm_embeddings)`` where ``sim_mat`` is in ``[-1, 1]``
    with unit diagonal and ``dist_mat = 1 - sim_mat`` in ``[0, 2]`` with zero diagonal.
    """
    m = len(obs)
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64), np.zeros((0, 0), dtype=np.float64), None
    if m == 1:
        emb = _to_numpy(signals[obs[0]]).astype(np.float64)[None, :]
        nrm = max(1e-12, float(np.linalg.norm(emb)))
        return np.ones((1, 1), dtype=np.float64), np.zeros((1, 1), dtype=np.float64), emb / nrm

    mat = np.stack([_to_numpy(signals[c]) for c in obs], axis=0).astype(np.float64)
    dim = mat.shape[1]
    c_num = int(num_classes)

    use_row_profile = False
    w_mat = None
    if signal_mode == "row_profile" and c_num > 0 and dim >= c_num:
        if dim % c_num == 0:
            d_feat = dim // c_num
            w_mat = mat.reshape(m, c_num, d_feat)
            use_row_profile = d_feat >= 1
        elif dim > c_num and (dim - c_num) % c_num == 0:
            d_feat = (dim - c_num) // c_num
            w_mat = mat[:, : c_num * d_feat].reshape(m, c_num, d_feat)
            use_row_profile = d_feat >= 1

    if use_row_profile and w_mat is not None:
        row_norms = np.linalg.norm(w_mat, axis=2)  # [M, C]
        norm_of_rows = np.maximum(np.linalg.norm(row_norms, axis=1, keepdims=True), 1e-12)
        r_unit = row_norms / norm_of_rows
        s_norm = np.clip(r_unit @ r_unit.T, 0.0, 1.0)

        w_flat = w_mat.reshape(m, -1)
        num_dir = w_flat @ w_flat.T
        denom_dir = (row_norms @ row_norms.T) + 1e-12
        s_dir = np.clip(num_dir / denom_dir, -1.0, 1.0)

        sim_mat = np.where(s_dir >= 0.0, s_norm * (0.5 + 0.5 * s_dir), s_norm * s_dir)
        w_flat_norms = np.maximum(np.linalg.norm(w_flat, axis=1, keepdims=True), 1e-12)
        norm_embeddings = w_flat / w_flat_norms
    else:
        norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
        norm_embeddings = mat / norms
        sim_mat = norm_embeddings @ norm_embeddings.T

    sim_mat = 0.5 * (sim_mat + sim_mat.T)
    np.fill_diagonal(sim_mat, 1.0)
    sim_mat = np.clip(sim_mat, -1.0, 1.0)
    sim_mat = np.nan_to_num(sim_mat, nan=0.0, posinf=1.0, neginf=-1.0)
    np.fill_diagonal(sim_mat, 1.0)

    dist_mat = np.clip(1.0 - sim_mat, 0.0, 2.0)
    np.fill_diagonal(dist_mat, 0.0)
    return sim_mat, dist_mat, norm_embeddings


def compute_loo_margins(
    sim_mat: np.ndarray,
    labels: np.ndarray,
    min_cluster_size: int = 2,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute per-client LOO intra-cluster similarity, best alternate similarity, and mean gain."""
    m = len(labels)
    if m == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), 0.0

    members: Dict[int, List[int]] = {}
    for idx, lbl in enumerate(labels):
        members.setdefault(int(lbl), []).append(idx)

    own = np.zeros(m, dtype=np.float64)
    best_other = np.zeros(m, dtype=np.float64)
    gains = np.zeros(m, dtype=np.float64)

    cluster_lists = {k: np.asarray(idxs, dtype=int) for k, idxs in members.items()}
    has_other = len(cluster_lists) > 1

    for i in range(m):
        k_i = int(labels[i])
        own_idxs = cluster_lists[k_i]
        sz = len(own_idxs)
        if sz <= 1:
            own_i = 0.0
        else:
            own_i = float((sim_mat[i, own_idxs].sum() - sim_mat[i, i]) / float(sz - 1))
        own[i] = own_i

        if has_other:
            best_o = max(
                float(sim_mat[i, idxs].mean())
                for k, idxs in cluster_lists.items()
                if k != k_i
            )
        else:
            best_o = 0.0
        best_other[i] = best_o

        if sz >= min_cluster_size and own_i > 0.0:
            gains[i] = max(0.0, own_i - best_o)

    return own, best_other, float(np.mean(gains))


def _run_agglomerative(
    dist_mat: np.ndarray,
    n_clusters: int,
    linkage: str = "average",
    norm_embeddings: Optional[np.ndarray] = None,
) -> np.ndarray:
    if linkage == "ward" and norm_embeddings is not None:
        return AgglomerativeClustering(
            n_clusters=n_clusters, metric="euclidean", linkage="ward"
        ).fit_predict(norm_embeddings)
    eff_linkage = "average" if linkage == "ward" else linkage
    return AgglomerativeClustering(
        n_clusters=n_clusters, metric="precomputed", linkage=eff_linkage
    ).fit_predict(dist_mat)


def _permute_offdiag_symmetric(
    sim_mat: np.ndarray, rng: np.random.RandomState
) -> Tuple[np.ndarray, np.ndarray]:
    m = sim_mat.shape[0]
    iu = np.triu_indices(m, k=1)
    vals = sim_mat[iu].copy()
    perm_vals = vals[rng.permutation(len(vals))]
    perm_sim = np.eye(m, dtype=np.float64)
    perm_sim[iu] = perm_vals
    perm_sim[(iu[1], iu[0])] = perm_vals
    perm_dist = np.clip(1.0 - perm_sim, 0.0, 2.0)
    np.fill_diagonal(perm_dist, 0.0)
    return perm_sim, perm_dist


def _compact_labels_result(
    raw_labels: np.ndarray,
    sim_mat: np.ndarray,
    obs: List[int],
    min_cluster_size: int,
    force_disable_parent: bool = False,
) -> DynamicClusterResult:
    m = len(obs)
    if m == 0:
        return DynamicClusterResult(
            labels={},
            parent_enabled={},
            num_active_clusters=1,
            cluster_sizes=[],
            mean_loo_gap=0.0,
            effective_cluster_size=0.0,
        )

    groups: Dict[int, List[int]] = {}
    for idx, lbl in enumerate(raw_labels):
        groups.setdefault(int(lbl), []).append(idx)

    # Order clusters deterministically: largest first, then smallest client_id
    ordered_groups = sorted(
        groups.values(),
        key=lambda idxs: (-len(idxs), min(obs[i] for i in idxs)),
    )
    compact_arr = np.zeros(m, dtype=int)
    cluster_sizes: List[int] = []
    for new_k, idxs in enumerate(ordered_groups):
        cluster_sizes.append(len(idxs))
        for i in idxs:
            compact_arr[i] = new_k

    own, best_other, mean_gap = compute_loo_margins(
        sim_mat, compact_arr, min_cluster_size=min_cluster_size
    )

    labels_dict: Dict[int, int] = {}
    parent_enabled: Dict[int, bool] = {}
    eff_sizes: List[float] = []
    for i, cid in enumerate(obs):
        k_i = int(compact_arr[i])
        sz = cluster_sizes[k_i]
        labels_dict[cid] = k_i
        eff_sizes.append(float(sz))
        if force_disable_parent:
            parent_enabled[cid] = False
        else:
            parent_enabled[cid] = bool(
                (sz >= min_cluster_size) and (own[i] > 0.0) and (own[i] >= best_other[i])
            )

    active_clusters = sum(1 for sz in cluster_sizes if sz >= min_cluster_size)
    if active_clusters == 0:
        active_clusters = 1

    return DynamicClusterResult(
        labels=labels_dict,
        parent_enabled=parent_enabled,
        num_active_clusters=int(active_clusters),
        cluster_sizes=cluster_sizes,
        mean_loo_gap=float(mean_gap),
        effective_cluster_size=float(np.mean(eff_sizes)) if eff_sizes else 0.0,
    )


def select_clusters_auto_k(
    sim_mat: np.ndarray,
    dist_mat: np.ndarray,
    obs: List[int],
    k_max: int = 0,
    min_cluster_size: int = 2,
    linkage: str = "average",
    norm_embeddings: Optional[np.ndarray] = None,
    seed: int = 42,
    n_null_trials: int = 20,
    min_loo_gap: float = 0.02,
) -> DynamicClusterResult:
    """Select cluster count K dynamically via null-calibrated LOO cosine separability."""
    m = len(obs)
    if m <= 1:
        return DynamicClusterResult(
            labels={c: 0 for c in obs},
            parent_enabled={c: False for c in obs},
            num_active_clusters=1,
            cluster_sizes=[m] if m > 0 else [],
            mean_loo_gap=0.0,
            effective_cluster_size=float(m),
        )

    off_vals = sim_mat[np.triu_indices(m, k=1)]
    mean_off = float(np.mean(off_vals)) if len(off_vals) > 0 else 0.0
    std_off = float(np.std(off_vals)) if len(off_vals) > 0 else 0.0

    if m < 2 * min_cluster_size or std_off < 1e-6:
        disable_all = (m < min_cluster_size) or (mean_off <= 0.0)
        return _compact_labels_result(
            np.zeros(m, dtype=int),
            sim_mat,
            obs,
            min_cluster_size=min_cluster_size,
            force_disable_parent=disable_all,
        )

    eff_k_max = k_max if k_max > 0 else max(2, min(m // max(2, min_cluster_size), 12))
    eff_k_max = min(eff_k_max, m - 1)
    if eff_k_max < 2:
        disable_all = mean_off <= 0.0
        return _compact_labels_result(
            np.zeros(m, dtype=int),
            sim_mat,
            obs,
            min_cluster_size=min_cluster_size,
            force_disable_parent=disable_all,
        )

    best_k = 1
    best_cal_score = 0.0
    best_labels = np.zeros(m, dtype=int)

    for k in range(2, eff_k_max + 1):
        lbls = _run_agglomerative(
            dist_mat, n_clusters=k, linkage=linkage, norm_embeddings=norm_embeddings
        )
        _, _, raw_score = compute_loo_margins(sim_mat, lbls, min_cluster_size=min_cluster_size)

        if n_null_trials > 0:
            rng = np.random.RandomState(int(seed) + k * 31)
            null_scores = []
            for _ in range(n_null_trials):
                p_sim, p_dist = _permute_offdiag_symmetric(sim_mat, rng)
                # Permuted distance matrix has no Euclidean embedding; use precomputed linkage
                p_linkage = "average" if linkage == "ward" else linkage
                p_lbls = _run_agglomerative(
                    p_dist, n_clusters=k, linkage=p_linkage, norm_embeddings=None
                )
                _, _, p_score = compute_loo_margins(
                    p_sim, p_lbls, min_cluster_size=min_cluster_size
                )
                null_scores.append(p_score)
            null_thresh = max(
                float(min_loo_gap),
                float(np.mean(null_scores) + 2.0 * np.std(null_scores)),
            )
        else:
            null_thresh = float(min_loo_gap)

        cal_score = raw_score - null_thresh
        if cal_score > best_cal_score:
            best_cal_score = cal_score
            best_k = k
            best_labels = lbls

    if best_k == 1 or best_cal_score <= 0.0:
        # Collapse to K=1 grand coalition: disable Parent head so Root serves all clients cleanly
        return _compact_labels_result(
            np.zeros(m, dtype=int),
            sim_mat,
            obs,
            min_cluster_size=min_cluster_size,
            force_disable_parent=True,
        )

    return _compact_labels_result(
        best_labels,
        sim_mat,
        obs,
        min_cluster_size=min_cluster_size,
        force_disable_parent=False,
    )


def _weighted_modularity(adj: np.ndarray, labels: np.ndarray) -> float:
    two_m = float(adj.sum())
    if two_m <= 1e-12:
        return 0.0
    deg = adj.sum(axis=1)
    q = 0.0
    for k in np.unique(labels):
        idxs = np.where(labels == k)[0]
        if len(idxs) == 0:
            continue
        in_w = float(adj[np.ix_(idxs, idxs)].sum())
        tot_d = float(deg[idxs].sum())
        q += (in_w / two_m) - (tot_d / two_m) ** 2
    return float(q)


def _greedy_modularity_labels(adj: np.ndarray) -> np.ndarray:
    m = adj.shape[0]
    try:
        import networkx as nx
        from networkx.algorithms.community import greedy_modularity_communities

        graph = nx.Graph()
        graph.add_nodes_from(range(m))
        rows, cols = np.where(np.triu(adj, k=1) > 1e-12)
        for i, j in zip(rows.tolist(), cols.tolist()):
            graph.add_edge(i, j, weight=float(adj[i, j]))
        if graph.number_of_edges() == 0:
            return np.arange(m, dtype=int)
        comms = greedy_modularity_communities(graph, weight="weight")
        labels = np.zeros(m, dtype=int)
        for c_idx, comm in enumerate(comms):
            for node in comm:
                labels[int(node)] = c_idx
        return labels
    except Exception:
        # Self-contained greedy modularity fallback
        two_m = float(adj.sum())
        if two_m <= 1e-12:
            return np.arange(m, dtype=int)
        labels = np.arange(m, dtype=int)
        improved = True
        deg = adj.sum(axis=1)
        while improved:
            improved = False
            for i in range(m):
                cur_c = labels[i]
                best_c = cur_c
                best_dq = 1e-9
                # Compute modularity gain of moving node i into neighbor communities
                cand_cs = set(int(labels[j]) for j in range(m) if adj[i, j] > 0)
                cand_cs.add(cur_c)
                deg_i = deg[i]
                # Remove i temporarily from cur_c
                cur_members = (labels == cur_c)
                cur_members[i] = False
                k_i_in_cur = float(adj[i, cur_members].sum())
                tot_cur = float(deg[cur_members].sum())
                loss_cur = k_i_in_cur - (deg_i * tot_cur) / two_m
                for c in cand_cs:
                    if c == cur_c:
                        continue
                    c_members = (labels == c)
                    k_i_in_c = float(adj[i, c_members].sum())
                    tot_c = float(deg[c_members].sum())
                    gain_c = k_i_in_c - (deg_i * tot_c) / two_m
                    dq = (gain_c - loss_cur) / two_m
                    if dq > best_dq:
                        best_dq = dq
                        best_c = c
                if best_c != cur_c:
                    labels[i] = best_c
                    improved = True
        return labels


def select_clusters_modularity(
    sim_mat: np.ndarray,
    obs: List[int],
    min_cluster_size: int = 2,
    seed: int = 42,
    n_null_trials: int = 20,
    min_loo_gap: float = 0.02,
) -> DynamicClusterResult:
    """Discover communities dynamically via modularity maximization with null calibration."""
    m = len(obs)
    if m < 2 * min_cluster_size:
        off_vals = sim_mat[np.triu_indices(m, k=1)] if m > 1 else np.zeros(0)
        mean_off = float(np.mean(off_vals)) if len(off_vals) > 0 else 0.0
        disable_all = (m < min_cluster_size) or (mean_off <= 0.0)
        return _compact_labels_result(
            np.zeros(m, dtype=int),
            sim_mat,
            obs,
            min_cluster_size=min_cluster_size,
            force_disable_parent=disable_all,
        )

    off_vals = sim_mat[np.triu_indices(m, k=1)]
    mean_off = float(np.mean(off_vals)) if len(off_vals) > 0 else 0.0
    std_off = float(np.std(off_vals)) if len(off_vals) > 0 else 0.0
    if std_off < 1e-6:
        return _compact_labels_result(
            np.zeros(m, dtype=int),
            sim_mat,
            obs,
            min_cluster_size=min_cluster_size,
            force_disable_parent=True,
        )
    tau_0 = max(0.0, mean_off)

    adj = np.maximum(0.0, sim_mat - tau_0)
    np.fill_diagonal(adj, 0.0)
    if float(adj.sum()) <= 1e-12:
        return _compact_labels_result(
            np.zeros(m, dtype=int),
            sim_mat,
            obs,
            min_cluster_size=min_cluster_size,
            force_disable_parent=True,
        )

    labels = _greedy_modularity_labels(adj)
    q_obs = _weighted_modularity(adj, labels)
    _, _, obs_loo_gap = compute_loo_margins(sim_mat, labels, min_cluster_size=min_cluster_size)

    _, counts = np.unique(labels, return_counts=True)
    has_valid_comm = bool(np.any(counts >= min_cluster_size))

    if n_null_trials > 0 and has_valid_comm and obs_loo_gap >= float(min_loo_gap):
        rng = np.random.RandomState(int(seed) + 97)
        q_nulls = []
        for _ in range(n_null_trials):
            p_sim, _ = _permute_offdiag_symmetric(sim_mat, rng)
            p_adj = np.maximum(0.0, p_sim - tau_0)
            np.fill_diagonal(p_adj, 0.0)
            p_lbls = _greedy_modularity_labels(p_adj)
            q_nulls.append(_weighted_modularity(p_adj, p_lbls))
        q_null_thresh = float(np.mean(q_nulls) + 2.0 * np.std(q_nulls))
    else:
        q_null_thresh = 0.0

    if (not has_valid_comm) or (obs_loo_gap < float(min_loo_gap)) or (q_obs <= max(0.05, q_null_thresh)):
        return _compact_labels_result(
            np.zeros(m, dtype=int),
            sim_mat,
            obs,
            min_cluster_size=min_cluster_size,
            force_disable_parent=True,
        )

    return _compact_labels_result(
        labels,
        sim_mat,
        obs,
        min_cluster_size=min_cluster_size,
        force_disable_parent=False,
    )


def compute_soft_graph_weights(
    sim_mat: np.ndarray,
    obs: List[int],
    temp: float = 0.25,
    min_sim: float = 0.0,
    adaptive_threshold: bool = False,
) -> Tuple[Dict[int, Dict[int, float]], Dict[int, bool], Dict[int, float]]:
    """Compute per-client soft peer-graph aggregation weights without self-domination."""
    m = len(obs)
    tau_0 = max(0.0, float(min_sim))
    eff_temp = max(1e-3, float(temp))

    weights: Dict[int, Dict[int, float]] = {}
    parent_enabled: Dict[int, bool] = {}
    n_eff_map: Dict[int, float] = {}

    mean_off = 0.0
    std_off = 0.0
    tau_eff = tau_0
    if adaptive_threshold and m >= 2:
        off_vals = sim_mat[np.triu_indices(m, k=1)]
        mean_off = float(np.mean(off_vals)) if len(off_vals) > 0 else 0.0
        std_off = float(np.std(off_vals)) if len(off_vals) > 0 else 0.0
        if std_off < 1e-6:
            for cid in obs:
                weights[cid] = {cid: 1.0}
                parent_enabled[cid] = False
                n_eff_map[cid] = 1.0
            return weights, parent_enabled, n_eff_map
        tau_eff = max(tau_0, mean_off + 0.25 * std_off)

    for i, cid in enumerate(obs):
        peers = [j for j in range(m) if j != i and sim_mat[i, j] > tau_eff]
        if not peers:
            weights[cid] = {cid: 1.0}
            parent_enabled[cid] = False
            n_eff_map[cid] = 1.0
            continue

        peer_sims = [float(sim_mat[i, j]) for j in peers]
        # Anchor self weight at mean peer similarity so self never dominates peers
        self_score = float(np.mean(peer_sims))
        scores = np.array([self_score] + peer_sims, dtype=np.float64) / eff_temp
        scores = scores - np.max(scores)
        exps = np.exp(scores)
        probs = exps / np.sum(exps)

        w_dict: Dict[int, float] = {cid: float(probs[0])}
        for idx_p, j in enumerate(peers):
            w_dict[obs[j]] = float(probs[idx_p + 1])

        n_eff = float(1.0 / max(1e-12, float(np.sum(probs ** 2))))
        weights[cid] = w_dict
        n_eff_map[cid] = n_eff
        if adaptive_threshold:
            parent_enabled[cid] = bool(
                (n_eff >= 1.5) and ((max(peer_sims) - mean_off) > max(0.03, 0.5 * std_off))
            )
        else:
            parent_enabled[cid] = bool((n_eff >= 1.5) and (max(peer_sims) > 0.05))

    return weights, parent_enabled, n_eff_map


def reconcile_dynamic_cluster_heads(
    old_to_head: Dict[int, int],
    new_labels: Dict[int, int],
    old_heads_state: Dict[int, ClientState],
    server_weights: torch.Tensor,
    parent_head_ranges: List[Tuple[int, int]],
    old_head_trained: Optional[Dict[int, bool]] = None,
    member_local_heads: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
    parent_head_spec: Optional[Tuple] = None,
) -> Tuple[Dict[int, int], Dict[int, ClientState], float]:
    """Reconcile dynamic cluster assignments with persistent cluster heads via rectangular Hungarian matching.

    Returns ``(new_client_to_head, new_heads_state, churn_rate)``.
    Compact active head IDs are guaranteed to be ``[-2, -3, ..., -2 - (K_new - 1)]``.
    """
    if not new_labels:
        return dict(old_to_head), dict(old_heads_state), 0.0

    obs = sorted(new_labels.keys())
    new_clusters = sorted(set(int(v) for v in new_labels.values()))
    k_new = len(new_clusters)
    new_c_to_idx = {c: i for i, c in enumerate(new_clusters)}

    old_hids = sorted(old_heads_state.keys())
    k_old = len(old_hids)
    old_h_to_idx = {h: i for i, h in enumerate(old_hids)}

    overlap = np.zeros((k_new, k_old), dtype=np.int64)
    if k_old > 0 and old_to_head:
        for cid in obs:
            nc = int(new_labels[cid])
            oh = old_to_head.get(cid)
            if oh in old_h_to_idx:
                overlap[new_c_to_idx[nc], old_h_to_idx[oh]] += 1

    # Rectangular Hungarian assignment maximizes overlap between new clusters and old heads
    row_ind, col_ind = linear_sum_assignment(-overlap) if k_old > 0 else (np.array([]), np.array([]))
    matched_old_for_new: Dict[int, Optional[int]] = {}
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if overlap[r, c] > 0:
            matched_old_for_new[new_clusters[r]] = old_hids[c]

    # Map each new cluster sequentially to compact head IDs [-2, -3, ...]
    # Order by matched old head ID (if any) for stability, else after matched clusters
    def _sort_key(nc: int):
        oh = matched_old_for_new.get(nc)
        return (0, -oh) if oh is not None else (1, nc)

    ordered_new_clusters = sorted(new_clusters, key=_sort_key)
    new_c_to_hid = {nc: -2 - idx for idx, nc in enumerate(ordered_new_clusters)}

    def _is_trained(hid_val: Optional[int]) -> bool:
        if hid_val is None:
            return False
        if old_head_trained is None:
            return True
        return bool(old_head_trained.get(hid_val, True))

    def _warm_start_from_members(init_vec: torch.Tensor, nc_val: int) -> torch.Tensor:
        if not member_local_heads or parent_head_spec is None:
            return init_vec
        w_s, w_e, b_s, b_e, c_num, d_feat = parent_head_spec
        if len(init_vec) < w_e:
            return init_vec
        member_sds = [
            member_local_heads[cid]
            for cid in obs
            if int(new_labels[cid]) == nc_val
            and cid in member_local_heads
            and "weight" in member_local_heads[cid]
        ]
        if not member_sds:
            return init_vec
        w_avg = torch.stack(
            [sd["weight"].to(init_vec.device, dtype=init_vec.dtype).reshape(-1) for sd in member_sds],
            dim=0,
        ).mean(dim=0)
        if w_avg.numel() == (w_e - w_s):
            init_vec[w_s:w_e] = w_avg
        if b_s is not None and b_e is not None:
            bias_tensors = [
                sd["bias"].to(init_vec.device, dtype=init_vec.dtype).reshape(-1)
                for sd in member_sds
                if "bias" in sd
            ]
            if bias_tensors and bias_tensors[0].numel() == (b_e - b_s):
                init_vec[b_s:b_e] = torch.stack(bias_tensors, dim=0).mean(dim=0)
        return init_vec

    new_heads_state: Dict[int, ClientState] = {}
    for nc in ordered_new_clusters:
        hid = new_c_to_hid[nc]
        row_idx = new_c_to_idx[nc]
        oh = matched_old_for_new.get(nc)

        row_counts = overlap[row_idx]
        has_trained_overlap = k_old > 0 and any(
            cnt > 0 and _is_trained(old_hids[j]) for j, cnt in enumerate(row_counts.tolist())
        )

        if oh is not None and _is_trained(oh) and oh in old_heads_state and old_heads_state[oh].weights is not None:
            init_w = old_heads_state[oh].weights.clone()
        elif has_trained_overlap:
            # Split or merge: inherit overlap-weighted parent-head weights on parent slices, server_weights elsewhere
            init_w = server_weights.clone()
            if parent_head_ranges:
                for s, e in parent_head_ranges:
                    acc_slice = torch.zeros(e - s, dtype=init_w.dtype, device=init_w.device)
                    used_ov = 0.0
                    for j, cnt in enumerate(row_counts.tolist()):
                        cand_hid = old_hids[j]
                        if cnt <= 0 or not _is_trained(cand_hid):
                            continue
                        cand_state = old_heads_state.get(cand_hid)
                        if cand_state is not None and cand_state.weights is not None and len(cand_state.weights) == len(init_w):
                            acc_slice = acc_slice + float(cnt) * cand_state.weights[s:e].to(init_w.device)
                            used_ov += float(cnt)
                    if used_ov > 0.0:
                        init_w[s:e] = acc_slice / used_ov
            else:
                trained_scores = [
                    cnt if _is_trained(old_hids[j]) else -1
                    for j, cnt in enumerate(row_counts.tolist())
                ]
                best_old = old_hids[int(np.argmax(trained_scores))]
                if old_heads_state[best_old].weights is not None:
                    init_w = old_heads_state[best_old].weights.clone()
        else:
            init_w = _warm_start_from_members(server_weights.clone(), nc)

        new_heads_state[hid] = ClientState(client_id=hid, initial_weights=init_w)

    new_client_to_head: Dict[int, int] = dict(old_to_head)
    for cid in obs:
        new_client_to_head[cid] = new_c_to_hid[int(new_labels[cid])]

    # If any unobserved clients existed in old_to_head, keep them mapped to valid compacted IDs
    valid_hids = set(new_heads_state.keys())
    default_hid = -2 if -2 in valid_hids else next(iter(valid_hids))
    for cid, prev_hid in list(new_client_to_head.items()):
        if cid not in new_labels and prev_hid not in valid_hids:
            new_client_to_head[cid] = default_hid

    # Measure churn relative to 1-to-1 matched predecessor heads (split/new clusters count as churn)
    if old_to_head and k_old > 0:
        changed = 0
        for cid in obs:
            nc = int(new_labels[cid])
            oh_prev = old_to_head.get(cid)
            oh_host = matched_old_for_new.get(nc)
            if oh_host is None or oh_prev != oh_host:
                changed += 1
        churn = float(changed) / float(max(1, len(obs)))
    else:
        churn = 0.0

    return new_client_to_head, new_heads_state, churn


def compute_clustering_recovery_metrics(
    pred_labels: Dict[int, int],
    true_communities: Dict[int, int],
    parent_enabled: Optional[Dict[int, bool]] = None,
) -> Dict[str, float]:
    """Compute ARI, NMI, purity on community clients and outlier bypass rate if outliers exist."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    out: Dict[str, float] = {}
    eval_cids = [
        cid for cid, g in sorted(true_communities.items())
        if int(g) >= 0 and cid in pred_labels
    ]
    if len(eval_cids) >= 2:
        y_true = np.array([int(true_communities[c]) for c in eval_cids], dtype=int)
        y_pred = np.array([int(pred_labels[c]) for c in eval_cids], dtype=int)
        out["cluster_ari"] = float(adjusted_rand_score(y_true, y_pred))
        out["cluster_nmi"] = float(normalized_mutual_info_score(y_true, y_pred))
        # Purity: sum over predicted clusters of majority true community count / N
        total_maj = 0
        for pl in np.unique(y_pred):
            members = y_true[y_pred == pl]
            _, cnts = np.unique(members, return_counts=True)
            total_maj += int(cnts.max())
        out["cluster_purity"] = float(total_maj) / float(len(y_true))

    outlier_cids = [
        cid for cid, g in sorted(true_communities.items())
        if int(g) < 0 and (parent_enabled is None or cid in parent_enabled)
    ]
    if outlier_cids and parent_enabled is not None:
        bypassed = sum(1 for cid in outlier_cids if not bool(parent_enabled.get(cid, False)))
        out["outlier_bypass_rate"] = float(bypassed) / float(len(outlier_cids))

    return out
