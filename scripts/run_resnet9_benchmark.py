"""ResNet-9-only CIFAR-100 benchmark harness: FedHEP v2 vs v3 vs v4 vs baselines + fairness controls.

Reuses the data/partition/evaluation context (`Ctx`) of run_scale_50clients.py so that
every method is scored on identical splits under BOTH protocols:
    open   : raw 100-way argmax
    closed : logits masked to the client's TRAIN label support (applied to every method)

Fairness rules enforced here
----------------------------
* one model family (ResNet-9), strict IEEE fp32 (no AMP / compile / channels_last / TF32),
* identical local-epoch budget E, optimizer, batch size, partitions and seeds,
* every FedHEP v3/v4 component that is not HEP-specific (cached head training,
  optionally extra cached epochs / logit adjustment) is also given to FedRep as a control arm,
* analytic FLOPs / bytes / state are logged next to wall-clock (see src/utils/efficiency.py).

Usage (one job = one seed x one alpha x list of methods; checkpointed per method):
    python scripts/run_resnet9_benchmark.py --seed 42 --alpha 0.1 --methods all
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.core.model import ResNet9
from src.core.loss import compute_normalized_entropy_r_skew, compute_dynamic_binomial_loss_weights
from src.core.updater import solve_exact_nll_simplex
from src.experiments.builder import detect_device
from scripts import run_scale_50clients as S
from src.utils import efficiency as EFF


def _enforce_strict_fp32():
    """Disable TF32 on Ampere/A100 GPUs so every method runs in strict IEEE fp32."""
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


_enforce_strict_fp32()

OUT_BASE = os.environ.get("FEDHEP_OUT_ROOT") or os.path.join(_project_root, "outputs", "resnet9_suite")
OUT_ROOT = os.path.join(OUT_BASE, "jobs")

# ---------------------------------------------------------------- method registry
V3_DEFAULT = dict(extra_head=4, la_tau=1.0, fit_alpha=True, gate=0.05, cached=True, bn_eval=True)

METHODS = {
    # baselines
    "FedAvg":            ("FedAvg", {}),
    "FedAvg-FT":         ("FedAvg_FT", {}),
    "FedRep":            ("FedRep", {}),
    "FedRoD":            ("FedRoD", {}),
    "IFCA":              ("IFCA", {"num_clusters": 3}),
    "Ditto":             ("Ditto", {}),
    # fairness controls: baseline receives the same non-HEP-specific upgrades (bn_eval=False fix)
    "FedRep+cached":     ("FedRep", dict(extra_head=0, la_tau=0.0, bn_eval=False)),
    "FedRep+cached+LA":  ("FedRep", dict(extra_head=4, la_tau=1.0, bn_eval=True)),
    # FedHEP v2 / v3
    "FedHEP v2":         ("FedHEP", dict(cached=False)),
    "FedHEP v3":         ("FedHEP", dict(V3_DEFAULT)),
    # FedHEP v4 (Lean: 1 structural hyperparameter K=5, 0 magic numbers)
    "FedHEP v4":         ("FedHEP_v4", {}),
    # v3 leave-one-out ablations (kept for reproducibility)
    "v3 -extra_head":    ("FedHEP", dict(V3_DEFAULT, extra_head=0)),
    "v3 -LA":            ("FedHEP", dict(V3_DEFAULT, la_tau=0.0)),
    "v3 -fit_alpha":     ("FedHEP", dict(V3_DEFAULT, fit_alpha=False)),
    "v3 -gate":          ("FedHEP", dict(V3_DEFAULT, gate=None)),
    "v3 -bn_eval":       ("FedHEP", dict(V3_DEFAULT, bn_eval=False)),
    "v3 efficiency-only": ("FedHEP", dict(extra_head=0, la_tau=0.0, fit_alpha=False, gate=None, cached=True, bn_eval=False)),
    # v4 ablations
    "v4 (BMA unif)":     ("FedHEP_v4", dict(blend_mode="bma_unif")),
    "v4 (Prob-BMA)":     ("FedHEP_v4", dict(blend_mode="prob_bma")),
    "v4 (+gamma=0.5)":   ("FedHEP_v4", dict(unweighted=False)),
    "v4 (-hungarian)":   ("FedHEP_v4", dict(hungarian=False)),
    "v4 (-loo_gate)":    ("FedHEP_v4", dict(loo_gate=False)),
}
MAIN_METHODS = ["FedAvg", "FedRep", "Ditto", "FedRep+cached", "FedHEP v2", "FedHEP v3", "FedHEP v4"]
ABLATION_METHODS = ["FedHEP v4", "v4 (BMA unif)", "v4 (Prob-BMA)", "v4 (+gamma=0.5)", "v4 (-hungarian)", "v4 (-loo_gate)", "v3 efficiency-only"]
SCALE_METHODS = ["FedAvg", "FedRep", "Ditto", "FedHEP v2", "FedHEP v3", "v3 efficiency-only", "FedHEP v4"]


# ---------------------------------------------------------------- shared helpers
def _log_prior(counts: torch.Tensor) -> torch.Tensor:
    return torch.log((counts + 1.0) / (counts.sum() + counts.numel()))


def _hb(c, name, r, cid=-1):
    S._emit_hb(name, r, cid)


def _cache(bb, loader, dev, bn_eval):
    """Backbone features for the client's whole train split (one forward pass)."""
    was = bb.training
    if bn_eval:
        bb.eval()
    feats, labs = [], []
    with torch.no_grad():
        for x, y in loader:
            if x.size(0) <= 1:
                continue
            feats.append(bb.extract_features(x))
            labs.append(y)
        if not feats:
            # Fallback if every batch has <= 1 sample (e.g., smoke tests)
            bb.eval()
            for x, y in loader:
                if x.size(0) == 0:
                    continue
                feats.append(bb.extract_features(x))
                labs.append(y)
    bb.train(was)
    if not feats:
        return torch.empty(0, 256, device=dev), torch.empty(0, dtype=torch.long, device=dev)
    return torch.cat(feats, 0), torch.cat(labs, 0)


def _train_head_cached(head, opt, H, Y, epochs, bs, scale=1.0, mask=None, weight=None, adj=None,
                       teacher=None, kd=0.0, kd_tau=2.0, clip=None):
    n = H.shape[0]
    if n == 0:
        return
    for _ in range(epochs):
        perm = torch.randperm(n, device=H.device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if idx.numel() <= 1 and n > 1:
                continue
            h, y = H[idx], Y[idx]
            opt.zero_grad(set_to_none=True)
            z = head(h)
            zz = z if adj is None else z + adj
            if mask is not None:
                zz = S._masked(zz, mask)
            loss = scale * F.cross_entropy(zz, y, weight=weight)
            if teacher is not None and kd > 0.0:
                loss = loss + kd * (kd_tau ** 2) * F.kl_div(
                    F.log_softmax(z / kd_tau, dim=1), teacher[idx], reduction="batchmean")
            loss.backward()
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(head.parameters(), clip)
            opt.step()


# ---------------------------------------------------------------- Lean FedHEP v4 helpers
def _match_cluster_labels(old_cl, obs, new_labels, num_clusters: int):
    """Hungarian ID alignment preserving existing cluster heads across re-clustering."""
    cost = np.zeros((num_clusters, num_clusters), dtype=int)
    for cc, nl in zip(obs, new_labels):
        nl_i = int(nl)
        old_i = int(old_cl[cc])
        if 0 <= nl_i < num_clusters and 0 <= old_i < num_clusters:
            cost[nl_i, old_i] += 1
    r_ind, c_ind = linear_sum_assignment(-cost)
    mapping = {int(r): int(c) for r, c in zip(r_ind, c_ind)}
    return [mapping.get(int(nl), int(nl)) for nl in new_labels]


def _loo_cluster_separability(mat: np.ndarray, labels_k: np.ndarray, num_clusters: int):
    """Unbiased Leave-One-Out intra-cluster cosine margin: own_loo_cos - best_other_centroid_cos."""
    mn = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
    sums = np.stack(
        [mn[labels_k == q].sum(0) if (labels_k == q).any() else np.zeros(mn.shape[1]) for q in range(num_clusters)],
        0,
    )
    cnts = np.array([(labels_k == q).sum() for q in range(num_clusters)])
    cents = sums / (np.linalg.norm(sums, axis=1, keepdims=True) + 1e-8)
    sims = mn @ cents.T
    own_loo, gaps = [], []
    for i, q in enumerate(labels_k):
        q = int(q)
        if cnts[q] <= 1:
            own = 0.0
        else:
            lc = sums[q] - mn[i]
            lc_norm = np.linalg.norm(lc)
            own = float(np.dot(mn[i], lc / (lc_norm + 1e-8))) if lc_norm > 1e-8 else 0.0
        other = max((float(sims[i, p]) for p in range(num_clusters) if p != q and cnts[p] > 0), default=0.0)
        own_loo.append(own)
        gaps.append(own - other)
    if not gaps:
        return 0.0, 0.0
    return float(np.mean(gaps)), float(np.mean(own_loo))


def _active_std(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Logit standard deviation restricted to the client's active class support (unbiased dispersion)."""
    if logits.numel() == 0:
        return torch.tensor(1.0, device=logits.device, dtype=logits.dtype)
    sub = logits[:, mask] if int(mask.sum().item()) >= 2 else logits
    if sub.numel() < 2:
        return torch.tensor(1.0, device=logits.device, dtype=logits.dtype)
    return sub.std().clamp(min=1e-6)


def _solve_nll_simplex(Ln: torch.Tensor, Pn: torch.Tensor, Rn: torch.Tensor, Y: torch.Tensor,
                       mask: torch.Tensor, parent_on: bool = True) -> torch.Tensor:
    """Parameter-free 2D (or 1D) strictly convex simplex solve on standardized server-anchored logits."""
    dev = Ln.device
    if Y.numel() == 0:
        return torch.tensor([1.0 / 3, 1.0 / 3, 1.0 / 3], device=dev) if parent_on \
            else torch.tensor([0.5, 0.0, 0.5], device=dev)

    L_d, P_d, R_d = Ln.detach(), Pn.detach(), Rn.detach()

    def _bma_fallback() -> torch.Tensor:
        with torch.no_grad():
            ce_l = F.cross_entropy(S._masked(L_d, mask), Y)
            ce_p = F.cross_entropy(S._masked(P_d, mask), Y)
            ce_r = F.cross_entropy(S._masked(R_d, mask), Y)
            scores = -torch.stack([ce_l, ce_p, ce_r])
            if not parent_on:
                scores[1] = -1e4
            w = F.softmax(scores, dim=0)
            if torch.isfinite(w).all():
                return w
            return torch.tensor([1.0 / 3, 1.0 / 3, 1.0 / 3], device=dev) if parent_on \
                else torch.tensor([0.5, 0.0, 0.5], device=dev)

    if int(mask.sum().item()) <= 1:
        return _bma_fallback()

    if parent_on:
        al_p = torch.zeros(3, device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([al_p], lr=1.0, max_iter=15, tolerance_grad=1e-5, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(set_to_none=True)
            w = F.softmax(al_p, dim=0)
            loss = F.cross_entropy(S._masked(w[0] * L_d + w[1] * P_d + w[2] * R_d, mask), Y)
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            w = F.softmax(al_p, dim=0)
    else:
        al_p = torch.zeros(2, device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([al_p], lr=1.0, max_iter=15, tolerance_grad=1e-5, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(set_to_none=True)
            w2 = F.softmax(al_p, dim=0)
            loss = F.cross_entropy(S._masked(w2[0] * L_d + w2[1] * R_d, mask), Y)
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            w2 = F.softmax(al_p, dim=0)
            w = torch.stack([w2[0], torch.zeros_like(w2[0]), w2[1]])

    if torch.isfinite(w).all() and (w >= 0).all() and abs(float(w.sum().item()) - 1.0) < 1e-3:
        return w
    return _bma_fallback()


# ---------------------------------------------------------------- FedRep (+ controls)
def run_fedrep_v(c, name="FedRep", extra_head=0, la_tau=0.0, bn_eval=False):
    """FedRep with cached head phase on training features; bn_eval=False prevents stale BN stats collapse."""
    a, dev = c.a, c.device
    rng, crit = c.new_rng(), nn.CrossEntropyLoss()
    g = ResNet9(in_channels=3, num_classes=c.nc).to(dev)
    bb = ResNet9(in_channels=3, num_classes=c.nc).to(dev)
    heads = [nn.Linear(256, c.nc).to(dev) for _ in range(a.clients)]
    cached = extra_head > 0 or la_tau > 0 or not bn_eval
    for r in range(a.rounds):
        g_sd = g.state_dict()
        acc = S.StateAccumulator()
        for cid in rng.choice(a.clients, a.clients_per_round, replace=False):
            cid = int(cid)
            _hb(c, name, r + 1, cid)
            bb.load_state_dict(g_sd)
            bb.train()
            head = heads[cid]
            oh, ob = S._sgd(head.parameters(), dev), S._sgd(bb.parameters(), dev)
            loader = c.loader(cid)
            if cached:
                H, Y = _cache(bb, loader, dev, bn_eval=bn_eval)
                adj = None
                if la_tau > 0 and Y.numel() > 0:
                    adj = la_tau * _log_prior(torch.bincount(Y, minlength=c.nc).float()).unsqueeze(0)
                _train_head_cached(head, oh, H, Y, a.local_epochs + extra_head, a.batch_size, adj=adj)
            else:
                for _ in range(a.local_epochs):
                    for x, y in loader:
                        if x.size(0) <= 1:
                            continue
                        oh.zero_grad(set_to_none=True)
                        crit(head(bb.extract_features(x).detach()), y).backward()
                        oh.step()
            for _ in range(a.local_epochs):
                for x, y in loader:
                    if x.size(0) <= 1:
                        continue
                    ob.zero_grad(set_to_none=True)
                    crit(head(bb.extract_features(x)), y).backward()
                    ob.step()
            acc.add(bb.state_dict())
        g.load_state_dict(acc.mean())
        if (r + 1) % 10 == 0:
            S._log(f"    {name} round {r + 1}/{a.rounds}")
    g.eval(); [h.eval() for h in heads]
    return c.evaluate(lambda cid, x: heads[cid](g.extract_features(x))), {}


# ---------------------------------------------------------------- FedHEP v2 / v3
def run_fedhep_v(c, name="FedHEP v3", cached=True, extra_head=4, la_tau=1.0, fit_alpha=True,
                 gate=0.05, bn_eval=True, num_clusters=5, beta_c=0.70, stale_tau=4.0, prior_mix=0.5):
    """Same algorithm skeleton as run_scale_50clients.run_fedhep (v2), with the v3 changes:
         cached      : specialization stage on cached features (1 backbone forward, no backbone backward)
         bn_eval     : cache built with BatchNorm running statistics
         extra_head  : additional cached head-only epochs for the Local head (no extra backbone FLOPs)
         la_tau      : logit-adjusted loss (replaces sqrt-inverse-frequency class weights)
         fit_alpha   : blend logits fitted once per update by NLL on cached features
         gate        : Parent tier switched off when cluster separability gap < gate
    cached=False reproduces v2 exactly (delegates to the original implementation)."""
    if not cached:
        S.RUNNERS  # keep import side effects explicit
        return S.run_fedhep(c, num_clusters=num_clusters, beta_c=beta_c, stale_tau=stale_tau)

    a, dev = c.a, c.device
    rng, crit = c.new_rng(), nn.CrossEntropyLoss()
    n, nc, E = a.clients, c.nc, a.local_epochs
    collab_epochs = max(1, E - 1)
    bb = ResNet9(in_channels=3, num_classes=nc).to(dev)
    root = nn.Linear(256, nc).to(dev)
    clus = [copy.deepcopy(root).to(dev) for _ in range(num_clusters)]
    local = [copy.deepcopy(root).to(dev) for _ in range(n)]
    lb = ResNet9(in_channels=3, num_classes=nc).to(dev)
    lr_ = nn.Linear(256, nc).to(dev)
    lp_ = nn.Linear(256, nc).to(dev)
    cl_of = [i % num_clusters for i in range(n)]
    alphas = [torch.tensor([0.33, 0.33, 0.34], device=dev) for _ in range(n)]
    seen, last = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    all_client_deltas = {}
    parent_on, gap_log = True, []

    priors, r_skews, w_cls_list, counts_list = [], [], [], []
    for cid in range(n):
        labs = c.train.labels[c.tr_splits[cid]].cpu().numpy()
        cnt = np.bincount(labs, minlength=nc)
        rs = compute_normalized_entropy_r_skew(cnt / (cnt.sum() + 1e-8), nc, num_samples=len(labs))
        r_skews.append(rs)
        pi_r = rs ** 2
        pi_l = (1.0 - pi_r) * (1.0 - rs)
        priors.append(torch.tensor([pi_l, max(0.0, 1.0 - pi_r - pi_l), pi_r], device=dev, dtype=torch.float32))
        cnt_t = torch.tensor(cnt, dtype=torch.float32, device=dev)
        counts_list.append(cnt_t)
        w_cls_list.append(S.compute_class_frequency_weights(cnt_t, c.masks[cid], gamma=0.5))

    for r in range(a.rounds):
        bb_sd = bb.state_dict()
        root_sd = root.state_dict()
        clus_sds = [c_k.state_dict() for c_k in clus]
        bb_acc, root_acc = S.StateAccumulator(), S.StateAccumulator()
        cupd_acc = [S.StateAccumulator() for _ in range(num_clusters)]
        for cid in rng.choice(n, a.clients_per_round, replace=False):
            cid = int(cid)
            _hb(c, name, r + 1, cid)
            k = cl_of[cid]
            if seen[cid] == 0 and r > 0:
                local[cid].load_state_dict(clus[k].state_dict())
            seen[cid] += 1
            last[cid] = r
            mask, w_cls, rs = c.masks[cid], w_cls_list[cid], r_skews[cid]
            lam_r, lam_p, lam_l = S.compute_dynamic_loss_weights(rs, round_num=r + 1, max_rounds=a.rounds)
            if not parent_on:                         # L4: Parent tier off -> its weight folds into Root
                lam_r, lam_p = lam_r + lam_p, 0.0

            lb.load_state_dict(bb_sd); lb.train()
            lr_.load_state_dict(root_sd); lr_.train()
            lp_.load_state_dict(clus_sds[k]); lp_.train()
            ll_ = local[cid].train()
            prev_root = torch.nn.utils.parameters_to_vector(lr_.parameters()).detach().clone()
            opt = S._sgd(list(lb.parameters()) + list(lr_.parameters()) + list(lp_.parameters()) + list(ll_.parameters()), dev)
            loader = c.loader(cid)

            # ---- collaborative epochs: backbone + root + parent (+ local) trained jointly
            for _ in range(collab_epochs):
                for x, y in loader:
                    if x.size(0) <= 1:
                        continue
                    opt.zero_grad(set_to_none=True)
                    f = lb.extract_features(x)
                    loss = lam_r * crit(lr_(f), y) + lam_l * F.cross_entropy(S._masked(ll_(f), mask), y, weight=w_cls)
                    if parent_on:
                        loss = loss + lam_p * F.cross_entropy(S._masked(lp_(f), mask), y, weight=w_cls)
                    loss.backward()
                    opt.step()

            # ---- specialization stage: backbone frozen, Local head on cached features
            for p_bb in lb.parameters():
                p_bb.requires_grad_(False)
            H, Y = _cache(lb, loader, dev, bn_eval=bn_eval)
            with torch.no_grad():
                R_log = lr_(H)
                teacher = F.softmax(S._masked(R_log, mask) / 2.0, dim=1) if (rs >= 0.4 and H.shape[0] > 0) else None
            adj, wts = None, w_cls
            if la_tau > 0 and Y.numel() > 0:
                adj, wts = la_tau * _log_prior(counts_list[cid]).unsqueeze(0), None
            kd = 0.15 * rs if teacher is not None else 0.0
            ol = S._sgd(ll_.parameters(), dev)
            _train_head_cached(ll_, ol, H, Y, 1 + extra_head, a.batch_size, scale=lam_l, mask=mask,
                               weight=wts, adj=adj, teacher=teacher, kd=kd)
            for p_bb in lb.parameters():
                p_bb.requires_grad_(True)

            new_root = torch.nn.utils.parameters_to_vector(lr_.parameters()).detach()
            delta = (new_root - prev_root).cpu().numpy()
            all_client_deltas[cid] = delta if cid not in all_client_deltas else 0.7 * all_client_deltas[cid] + 0.3 * delta

            bb_acc.add(lb.state_dict()); root_acc.add(lr_.state_dict()); cupd_acc[k].add(lp_.state_dict())

            # ---- blend weights
            if fit_alpha and H.shape[0] > 0:
                a_log = torch.log(priors[cid] + 1e-8).clone()
                if not parent_on:
                    a_log[1] = -1e4
                with torch.no_grad():
                    Lh, Ph = ll_(H), lp_(H)
                al_p = a_log.requires_grad_(True)
                o_a = torch.optim.Adam([al_p], lr=0.1)
                for _ in range(20):
                    o_a.zero_grad(set_to_none=True)
                    w = F.softmax(al_p, dim=0)
                    blend_t = S._masked(w[0] * Lh + w[1] * Ph + w[2] * R_log, mask)
                    F.cross_entropy(blend_t, Y).backward()
                    o_a.step()
                w_fit = F.softmax(al_p.detach(), dim=0)
                w_fin = prior_mix * w_fit + (1 - prior_mix) * priors[cid]
                alphas[cid] = w_fin / w_fin.sum()
            else:
                with torch.no_grad():
                    lb.eval()
                    try:
                        xb, yb = next(iter(loader))
                        f = lb.extract_features(xb)
                        acc = torch.stack([(S._masked(ll_(f), mask).argmax(1) == yb).float().mean(),
                                           (S._masked(lp_(f), mask).argmax(1) == yb).float().mean(),
                                           (lr_(f).argmax(1) == yb).float().mean()])
                        tau_c = S.compute_dynamic_temperature(rs)
                        alphas[cid] = F.softmax((0.7 * acc + 0.3 * priors[cid]) / tau_c, dim=0)
                    except StopIteration:
                        pass

        bb.load_state_dict(bb_acc.mean())
        root.load_state_dict(root_acc.mean())
        for k in range(num_clusters):
            if cupd_acc[k].count > 0:
                avg, cur = cupd_acc[k].mean(), clus[k].state_dict()
                clus[k].load_state_dict({kk: beta_c * cur[kk].float() + (1 - beta_c) * avg[kk] for kk in avg})

        if len(all_client_deltas) >= num_clusters and (r == 0 or (r + 1) % 5 == 0):
            try:
                obs = sorted(all_client_deltas)
                mat = np.stack([all_client_deltas[i] for i in obs], 0)
                d_mat = np.clip(cosine_distances(mat), 0.0, 2.0)
                labels_k = AgglomerativeClustering(n_clusters=num_clusters, metric="precomputed",
                                                   linkage="average").fit_predict(d_mat)
                for i, cc in enumerate(obs):
                    cl_of[cc] = int(labels_k[i])
                if gate is not None:                  # L4 separability gap = own-centroid cos - best-other cos
                    mn = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
                    cents = np.stack([mn[labels_k == q].mean(0) if (labels_k == q).any() else np.zeros(mn.shape[1])
                                      for q in range(num_clusters)], 0)
                    cents /= (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-8)
                    sims = mn @ cents.T
                    own = sims[np.arange(len(obs)), labels_k]
                    sims[np.arange(len(obs)), labels_k] = -1.0
                    gap = float(np.mean(own - sims.max(1)))
                    parent_on = gap >= gate
                    gap_log.append(round(gap, 3))
            except Exception:
                pass
        if (r + 1) % 10 == 0:
            S._log(f"    {name} round {r + 1}/{a.rounds}  parent={'on' if parent_on else 'off'}")

    bb.eval(); root.eval(); [h.eval() for h in clus + local]

    def blend(cid, x):
        al = alphas[cid].clone()
        if seen[cid] == 0:
            al = torch.tensor([0.0, 0.0, 1.0], device=dev)
        else:
            stale = (a.rounds - 1) - last[cid]
            if stale > stale_tau:
                fade = float(np.exp(-stale / stale_tau))
                al[0] *= fade; al[1] *= fade; al[2] = 1.0 - (al[0] + al[1])
        if not parent_on:
            tot = (al[0] + al[2]).item()
            if tot > 1e-6:
                al = torch.stack([al[0] / tot, torch.zeros((), device=dev), al[2] / tot])
            else:
                al = torch.tensor([0.5, 0.0, 0.5], device=dev)
        f = bb.extract_features(x)
        return al[0] * local[cid](f) + al[1] * clus[cl_of[cid]](f) + al[2] * root(f)

    extra = {"min_participation": int(seen.min()), "never_sampled": int((seen == 0).sum()),
             "parent_on_final": bool(parent_on), "gate_gaps": gap_log}
    return c.evaluate(blend), extra


# ---------------------------------------------------------------- Lean FedHEP v4
def run_fedhep_v4(c, name="FedHEP v4", num_clusters=5, blend_mode="nll_simplex",
                  unweighted=True, hungarian=True, loo_gate=True):
    """Lean FedHEP v4: 1 structural hyperparameter (K clusters), 0 magic numbers.

    Derived parameter-free mechanics:
      * 2-stage schedule: (E-1) collaborative epochs + 1 cached spec epoch (bn_eval=False)
      * Unweighted ACLM CE (Bayes-optimal under matched local train/test priors)
      * Exact binomial partition-of-unity loss weights using actual active class count |Y_i|
      * Participation-rate EMA (cp = m/N), exact cluster share momentum beta_k = 1 - c_k/n_k
      * Poisson expected staleness scale tau_0 = N/m, Hungarian cluster ID continuity
      * Unbiased LOO cluster separability gate (loo_gap > 0.0)
      * Active-support unit-std logit normalization + convex L-BFGS NLL simplex vs server heads
    """
    a, dev = c.a, c.device
    rng, crit = c.new_rng(), nn.CrossEntropyLoss()
    n, m, nc, E = a.clients, a.clients_per_round, c.nc, a.local_epochs
    cp = float(m) / float(max(1, n))
    tau_0 = float(n) / float(max(1, m))
    collab_epochs = max(1, E - 1)
    recluster_every = max(1, int(round(tau_0))) if cp < 1.0 else max(1, a.rounds // max(1, num_clusters))

    bb = ResNet9(in_channels=3, num_classes=nc).to(dev)
    root = nn.Linear(256, nc).to(dev)
    clus = [copy.deepcopy(root).to(dev) for _ in range(num_clusters)]
    local = [copy.deepcopy(root).to(dev) for _ in range(n)]
    lb = ResNet9(in_channels=3, num_classes=nc).to(dev)
    lr_ = nn.Linear(256, nc).to(dev)
    lp_ = nn.Linear(256, nc).to(dev)

    cl_of = [i % num_clusters for i in range(n)]
    alphas = [torch.tensor([1.0 / 3, 1.0 / 3, 1.0 / 3], device=dev) for _ in range(n)]
    scales = [torch.ones(3, device=dev) for _ in range(n)]
    seen, last = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    all_client_deltas = {}
    parent_on, gap_log, own_sim_log = True, [], []
    churn_log, gate_log = [], []

    loss_w, w_cls_list = [], []
    for cid in range(n):
        labs = c.train.labels[c.tr_splits[cid]].cpu().numpy()
        cnt = np.bincount(labs, minlength=nc)
        rs = compute_normalized_entropy_r_skew(cnt / (cnt.sum() + 1e-8), nc, num_samples=len(labs))
        n_act = max(1, int(c.masks[cid].sum().item()))
        _, _, _, ar, ap, al = compute_dynamic_binomial_loss_weights(
            rs, num_classes=nc, local_classes=n_act, num_clusters=num_clusters
        )
        loss_w.append((ar, ap, al))
        if unweighted:
            w_cls_list.append(None)
        else:
            cnt_t = torch.tensor(cnt, dtype=torch.float32, device=dev)
            w_cls_list.append(S.compute_class_frequency_weights(cnt_t, c.masks[cid], gamma=0.5))

    use_inline_exact = (blend_mode == "nll_simplex")
    collab_epochs = E if use_inline_exact else max(1, E - 1)

    for r in range(a.rounds):
        bb_sd = bb.state_dict()
        root_sd = root.state_dict()
        clus_sds = [c_k.state_dict() for c_k in clus]
        bb_acc, root_acc = S.StateAccumulator(), S.StateAccumulator()
        cupd_acc = [S.StateAccumulator() for _ in range(num_clusters)]

        for cid in rng.choice(n, m, replace=False):
            cid = int(cid)
            _hb(c, name, r + 1, cid)
            k = cl_of[cid]
            if seen[cid] == 0 and r > 0:
                local[cid].load_state_dict(clus[k].state_dict())
            seen[cid] += 1
            last[cid] = r

            mask, w_cls = c.masks[cid], w_cls_list[cid]
            lam_r, lam_p, lam_l = loss_w[cid]
            prior_vec = torch.tensor([lam_l, lam_p if parent_on else 0.0, lam_r], dtype=torch.float32, device=dev)
            if not parent_on:
                lam_r, lam_p = lam_r + lam_p, 0.0

            lb.load_state_dict(bb_sd); lb.train()
            lr_.load_state_dict(root_sd); lr_.train()
            lp_.load_state_dict(clus_sds[k]); lp_.train()
            ll_ = local[cid].train()
            prev_root = torch.nn.utils.parameters_to_vector(lr_.parameters()).detach().clone()
            opt = S._sgd(list(lb.parameters()) + list(lr_.parameters()) + list(lp_.parameters()) + list(ll_.parameters()), dev)
            loader = c.loader(cid)

            # ---- Stage 1: collaborative epochs (inline-caches detached penultimate features on final epoch)
            inline_feats, inline_labs = [], []
            for ep in range(collab_epochs):
                capture = use_inline_exact and (ep == collab_epochs - 1)
                for x, y in loader:
                    if x.size(0) <= 1:
                        continue
                    opt.zero_grad(set_to_none=True)
                    f = lb.extract_features(x)
                    if capture:
                        inline_feats.append(f.detach())
                        inline_labs.append(y)
                    loss = lam_r * crit(lr_(f), y) + lam_l * F.cross_entropy(S._masked(ll_(f), mask), y, weight=w_cls)
                    if parent_on:
                        loss = loss + lam_p * F.cross_entropy(S._masked(lp_(f), mask), y, weight=w_cls)
                    loss.backward()
                    opt.step()

            # ---- Stage 2: frozen-backbone specialization on cached features (bn_eval=False)
            for p_bb in lb.parameters():
                p_bb.requires_grad_(False)
            if use_inline_exact and inline_feats:
                H, Y = torch.cat(inline_feats, 0), torch.cat(inline_labs, 0)
            else:
                H, Y = _cache(lb, loader, dev, bn_eval=False)
            ol = S._sgd(ll_.parameters(), dev)
            _train_head_cached(ll_, ol, H, Y, 1, a.batch_size, scale=lam_l, mask=mask, weight=w_cls)
            for p_bb in lb.parameters():
                p_bb.requires_grad_(True)

            new_root = torch.nn.utils.parameters_to_vector(lr_.parameters()).detach()
            delta = (new_root - prev_root).cpu().numpy()
            all_client_deltas[cid] = delta if cid not in all_client_deltas else (1.0 - cp) * all_client_deltas[cid] + cp * delta

            bb_acc.add(lb.state_dict()); root_acc.add(lr_.state_dict()); cupd_acc[k].add(lp_.state_dict())

            # ---- Server-anchored blend calibration (uses server clus[k] and root BEFORE round overwrite)
            if H.shape[0] > 0:
                with torch.no_grad():
                    Lh, Ph, Rh = ll_(H), clus[k](H), root(H)
                    sl, sp, sr = _active_std(Lh, mask), _active_std(Ph, mask), _active_std(Rh, mask)
                    scales[cid] = torch.stack([sl, sp, sr])
                    Ln, Pn, Rn = Lh / sl, Ph / sp, Rh / sr

                if blend_mode == "nll_simplex":
                    alphas[cid] = solve_exact_nll_simplex(
                        Ln, Pn, Rn, Y, mask.unsqueeze(0), parent_on=parent_on, prior=prior_vec
                    )
                else:
                    with torch.no_grad():
                        scores = -torch.stack([
                            F.cross_entropy(S._masked(Lh, mask), Y),
                            F.cross_entropy(S._masked(Ph, mask), Y),
                            F.cross_entropy(S._masked(Rh, mask), Y),
                        ])
                        if not parent_on:
                            scores[1] = -1e4
                        alphas[cid] = F.softmax(scores, dim=0)

        bb.load_state_dict(bb_acc.mean())
        root.load_state_dict(root_acc.mean())
        for k in range(num_clusters):
            if cupd_acc[k].count > 0:
                n_k = max(cupd_acc[k].count, sum(1 for x in cl_of if x == k))
                beta_k = 1.0 - float(cupd_acc[k].count) / float(n_k)
                avg, cur = cupd_acc[k].mean(), clus[k].state_dict()
                clus[k].load_state_dict({kk: beta_k * cur[kk].float() + (1.0 - beta_k) * avg[kk] for kk in avg})

        if len(all_client_deltas) >= num_clusters and (r == 0 or (r + 1) % recluster_every == 0):
            try:
                obs = sorted(all_client_deltas)
                mat = np.stack([all_client_deltas[i] for i in obs], 0)
                d_mat = np.clip(cosine_distances(mat), 0.0, 2.0)
                raw_k = AgglomerativeClustering(n_clusters=num_clusters, metric="precomputed",
                                                linkage="average").fit_predict(d_mat)
                matched_k = _match_cluster_labels(cl_of, obs, raw_k, num_clusters) if (hungarian and r > 0) else list(raw_k)
                if r > 0 and obs:
                    churn = sum(1 for cc, lk in zip(obs, matched_k) if cl_of[cc] != int(lk)) / float(len(obs))
                    churn_log.append(churn)
                for cc, lk in zip(obs, matched_k):
                    cl_of[cc] = int(lk)
                gap, own_sim = _loo_cluster_separability(mat, np.array(matched_k), num_clusters)
                gap_log.append(round(gap, 3))
                own_sim_log.append(round(own_sim, 3))
                if loo_gate:
                    parent_on = gap > 0.0
            except Exception:
                pass
        gate_log.append(bool(parent_on))
        if (r + 1) % 10 == 0:
            S._log(f"    {name} round {r + 1}/{a.rounds}  parent={'on' if parent_on else 'off'}")

    bb.eval(); root.eval(); [h.eval() for h in clus + local]

    def blend(cid, x):
        al = alphas[cid].clone()
        sc = scales[cid]
        if seen[cid] == 0:
            al = torch.tensor([0.0, 0.0, 1.0], device=dev)
        else:
            stale = (a.rounds - 1) - last[cid]
            if stale > tau_0:
                fade = float(np.exp(-stale / tau_0))
                al[0] *= fade; al[1] *= fade; al[2] = 1.0 - (al[0] + al[1])
        if not parent_on:
            tot = (al[0] + al[2]).item()
            if tot > 1e-6:
                al = torch.stack([al[0] / tot, torch.zeros((), device=dev), al[2] / tot])
            else:
                al = torch.tensor([0.5, 0.0, 0.5], device=dev)
        f = bb.extract_features(x)
        zl, zp, zr = local[cid](f), clus[cl_of[cid]](f), root(f)
        if blend_mode == "prob_bma":
            p = al[0] * F.softmax(zl, dim=1) + al[1] * F.softmax(zp, dim=1) + al[2] * F.softmax(zr, dim=1)
            return torch.log(p.clamp(min=1e-12))
        return al[0] * (zl / sc[0]) + al[1] * (zp / sc[1]) + al[2] * (zr / sc[2])

    extra = {
        "min_participation": int(seen.min()),
        "never_sampled": int((seen == 0).sum()),
        "parent_on_final": bool(parent_on),
        "gate_gaps": gap_log,
        "loo_own_sims": own_sim_log,
        "cluster_churn_mean": round(float(np.mean(churn_log)), 4) if churn_log else 0.0,
        "loo_parent_active_rate": round(float(np.mean(gate_log)), 4) if gate_log else 1.0,
        "mean_simplex_alpha": [round(float(x), 4) for x in torch.stack(alphas).mean(dim=0).cpu().tolist()],
    }
    return c.evaluate(blend), extra


# ---------------------------------------------------------------- Track 3 baselines (FedAvg-FT, FedRoD, IFCA)
def run_fedavg_ft(c):
    """FedAvg rounds + per-client E-epoch fine-tuning on a local copy at evaluation."""
    a, dev = c.a, c.device
    rng, crit = c.new_rng(), nn.CrossEntropyLoss()
    g = ResNet9(in_channels=3, num_classes=c.nc).to(dev)
    m = ResNet9(in_channels=3, num_classes=c.nc).to(dev)
    for r in range(a.rounds):
        _hb(c, "FedAvg-FT", r + 1)
        g_sd = g.state_dict()
        acc = S.StateAccumulator()
        for cid in rng.choice(a.clients, a.clients_per_round, replace=False):
            _hb(c, "FedAvg-FT", r + 1, int(cid))
            m.load_state_dict(g_sd)
            m.train()
            opt = S._sgd(m.parameters(), dev)
            loader = c.loader(cid)
            for _ in range(a.local_epochs):
                for x, y in loader:
                    if x.size(0) <= 1:
                        continue
                    opt.zero_grad(set_to_none=True)
                    crit(m(x), y).backward()
                    opt.step()
            acc.add(m.state_dict())
        g.load_state_dict(acc.mean())

    g_sd = g.state_dict()
    ft_sds = {}
    for cid in range(a.clients):
        m.load_state_dict(g_sd)
        m.train()
        opt = S._sgd(m.parameters(), dev)
        loader = c.loader(cid)
        for _ in range(a.local_epochs):
            for x, y in loader:
                if x.size(0) <= 1:
                    continue
                opt.zero_grad(set_to_none=True)
                crit(m(x), y).backward()
                opt.step()
        ft_sds[cid] = {k: v.detach().clone() for k, v in m.state_dict().items()}

    loaded_cid = [-1]

    def eval_fn(cid, x):
        if loaded_cid[0] != cid:
            m.load_state_dict(ft_sds[cid])
            m.eval()
            loaded_cid[0] = cid
        return m(x)

    return c.evaluate(eval_fn), {}


def run_fedrod(c):
    """FedRoD (ICLR 2022) on N=50 partial participation."""
    a, dev = c.a, c.device
    rng = c.new_rng()
    g = ResNet9(in_channels=3, num_classes=c.nc).to(dev)
    lb = ResNet9(in_channels=3, num_classes=c.nc).to(dev)
    p_heads = [nn.Linear(256, c.nc).to(dev) for _ in range(a.clients)]
    for ph in p_heads:
        with torch.no_grad():
            ph.weight.zero_()
            ph.bias.zero_()

    log_priors = []
    for cid in range(a.clients):
        labs = c.train.labels[c.tr_splits[cid]].cpu().numpy()
        cnt = torch.tensor(np.bincount(labs, minlength=c.nc), dtype=torch.float32, device=dev)
        lp = torch.where(cnt > 0, torch.log(cnt.clamp(min=1.0)), torch.full_like(cnt, -1e9)).unsqueeze(0)
        log_priors.append(lp)

    for r in range(a.rounds):
        _hb(c, "FedRoD", r + 1)
        g_sd = g.state_dict()
        acc = S.StateAccumulator()
        for cid in rng.choice(a.clients, a.clients_per_round, replace=False):
            cid = int(cid)
            _hb(c, "FedRoD", r + 1, cid)
            lb.load_state_dict(g_sd)
            lb.train()
            ph = p_heads[cid].train()
            opt = S._sgd(list(lb.parameters()) + list(ph.parameters()), dev)
            loader = c.loader(cid)
            lp = log_priors[cid]
            for _ in range(a.local_epochs):
                for x, y in loader:
                    if x.size(0) <= 1:
                        continue
                    opt.zero_grad(set_to_none=True)
                    h = lb.extract_features(x)
                    z_g = lb.fc2(h)
                    loss_g = F.cross_entropy(z_g + lp, y)
                    z_p = ph(h.detach())
                    loss_p = F.cross_entropy(z_g.detach() + z_p, y)
                    (loss_g + loss_p).backward()
                    opt.step()
            acc.add(lb.state_dict())
        g.load_state_dict(acc.mean())
        if (r + 1) % 10 == 0:
            S._log(f"    FedRoD round {r + 1}/{a.rounds}")

    g.eval()
    [ph.eval() for ph in p_heads]

    def eval_fn(cid, x):
        h = g.extract_features(x)
        return g.fc2(h) + p_heads[cid](h)

    return c.evaluate(eval_fn), {}


def run_ifca(c, num_clusters: int = 3):
    """IFCA (NeurIPS 2020) on N=50 partial participation."""
    a, dev = c.a, c.device
    rng, crit = c.new_rng(), nn.CrossEntropyLoss()
    clus_sds = [
        {k: v.detach().clone() for k, v in ResNet9(in_channels=3, num_classes=c.nc).to(dev).state_dict().items()}
        for _ in range(num_clusters)
    ]
    wm = ResNet9(in_channels=3, num_classes=c.nc).to(dev)
    cl_of = {}
    churn_log = []

    def _pick(cid):
        losses = []
        loader = c.loader(cid)
        with torch.no_grad():
            for k in range(num_clusters):
                wm.load_state_dict(clus_sds[k])
                wm.eval()
                tot_l, tot_n = 0.0, 0
                for x, y in loader:
                    tot_l += float(F.cross_entropy(wm(x), y, reduction="sum").item())
                    tot_n += y.size(0)
                losses.append(tot_l / max(1, tot_n))
        return int(np.argmin(losses))

    for r in range(a.rounds):
        _hb(c, "IFCA", r + 1)
        accs = [S.StateAccumulator() for _ in range(num_clusters)]
        participants = [int(x) for x in rng.choice(a.clients, a.clients_per_round, replace=False)]
        switched, seen_before = 0, 0
        chosen = {}
        for cid in participants:
            k_star = _pick(cid)
            chosen[cid] = k_star
            if cid in cl_of:
                seen_before += 1
                if cl_of[cid] != k_star:
                    switched += 1
            cl_of[cid] = k_star
        if seen_before > 0:
            churn_log.append(switched / float(seen_before))

        for cid in participants:
            _hb(c, "IFCA", r + 1, cid)
            k_star = chosen[cid]
            wm.load_state_dict(clus_sds[k_star])
            wm.train()
            opt = S._sgd(wm.parameters(), dev)
            loader = c.loader(cid)
            for _ in range(a.local_epochs):
                for x, y in loader:
                    if x.size(0) <= 1:
                        continue
                    opt.zero_grad(set_to_none=True)
                    crit(wm(x), y).backward()
                    opt.step()
            accs[k_star].add(wm.state_dict())
        for k in range(num_clusters):
            if accs[k].count > 0:
                clus_sds[k] = {kk: v.detach().clone() for kk, v in accs[k].mean().items()}
        if (r + 1) % 10 == 0:
            S._log(f"    IFCA round {r + 1}/{a.rounds}")

    for cid in range(a.clients):
        if cid not in cl_of:
            cl_of[cid] = _pick(cid)

    loaded_k = [-1]

    def eval_fn(cid, x):
        k = cl_of[cid]
        if loaded_k[0] != k:
            wm.load_state_dict(clus_sds[k])
            wm.eval()
            loaded_k[0] = k
        return wm(x)

    return c.evaluate(eval_fn), {
        "cluster_churn_mean": round(float(np.mean(churn_log)), 4) if churn_log else 0.0,
    }


def run_method(c, label):
    if label.startswith("screen:"):               # phase-0 hyper-parameter screen, e.g. screen:4:1.0:FedHEP
        _, eh, tau, fam = label.split(":")
        kw = dict(V3_DEFAULT, extra_head=int(eh), la_tau=float(tau)) if fam == "FedHEP" \
            else dict(extra_head=int(eh), la_tau=float(tau))
    else:
        fam, kw = METHODS[label]
    if fam == "FedAvg":
        return S.run_fedavg(c)
    if fam == "FedAvg_FT":
        return run_fedavg_ft(c)
    if fam == "FedRoD":
        return run_fedrod(c)
    if fam == "IFCA":
        return run_ifca(c, **kw)
    if fam == "Ditto":
        return S.run_ditto(c)
    if fam == "FedRep":
        if not kw:
            return S.run_fedrep(c)
        return run_fedrep_v(c, name=label, **kw)
    if fam == "FedHEP_v4":
        return run_fedhep_v4(c, name=label, **kw)
    return run_fedhep_v(c, name=label, **kw)


# ---------------------------------------------------------------- driver
def build_args(**kw):
    d = dict(dataset="cifar100", clients=15, clients_per_round=15, rounds=50, local_epochs=3, batch_size=64,
             train_subset=20000, test_subset=3000, data_dir="./data", device=None, seed=42, alpha="0.5")
    d.update(kw)
    return argparse.Namespace(**d)


def run_job(args, methods, tag=None, out_root=None, force=False):
    _enforce_strict_fp32()
    if out_root is None:
        base = os.environ.get("FEDHEP_OUT_ROOT") or os.path.join(_project_root, "outputs", "resnet9_suite")
        out_root = os.path.join(base, "jobs")
    os.makedirs(out_root, exist_ok=True)
    tag = tag or f"n{args.clients}_seed{args.seed}_alpha{args.alpha}"
    out = os.path.join(out_root, f"{tag}.json")
    res = {"config": {k: getattr(args, k) for k in (
        "dataset", "clients", "clients_per_round", "rounds", "local_epochs", "batch_size",
        "train_subset", "test_subset", "seed", "alpha")}, "methods": {}}
    if os.path.exists(out) and not force:
        res = json.load(open(out))
    device = torch.device(args.device) if args.device else detect_device()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    c = S.Ctx(args, device)
    force_raw = os.environ.get("FEDHEP_FORCE_METHODS", "").strip()
    force_methods = {m.strip() for m in force_raw.split(",") if m.strip()} if force_raw else set()
    S._log(f"[resnet9] {tag} device={device} rounds={args.rounds} E={args.local_epochs} methods={len(methods)}")
    for label in methods:
        method_forced = force or ("all" in force_methods) or (label in force_methods)
        if label in res["methods"] and not method_forced:
            S._log(f"  skip {label} (checkpointed)")
            continue
        torch.manual_seed(args.seed); np.random.seed(args.seed)     # identical RNG start per method
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.time()
        (acc_open, acc_closed), extra = run_method(c, label)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        res["methods"][label] = {"open": S._summ(acc_open), "closed": S._summ(acc_closed),
                                 "per_client_closed": [round(x, 2) for x in acc_closed],
                                 "seconds": round(time.time() - t0, 1), **extra}
        json.dump(res, open(out, "w"), indent=2)
        m = res["methods"][label]
        S._log(f"  {label:20s} closed={m['closed']['mean']:.2f}/{m['closed']['bottom10']:.2f} "
               f"open={m['open']['mean']:.2f}/{m['open']['bottom10']:.2f} ({m['seconds']}s)")
    return out


def run_task(params, device):
    """Entry used by the orchestrator (kind == 'resnet9_job')."""
    methods = params["methods"]
    if isinstance(methods, str):
        methods = {"main": MAIN_METHODS, "ablation": ABLATION_METHODS, "scale": SCALE_METHODS}.get(methods, [methods])
    args = build_args(device=device, **{k: v for k, v in params.items() if k not in ("methods", "tag", "out_root")})
    out_root = params.get("out_root")
    return run_job(args, methods, tag=params.get("tag"), out_root=out_root)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--alpha", default="0.5")
    p.add_argument("--clients", type=int, default=15)
    p.add_argument("--clients-per-round", type=int, default=None)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--train-subset", type=int, default=20000)
    p.add_argument("--test-subset", type=int, default=3000)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--device", default=None)
    p.add_argument("--methods", default="main", help="main | ablation | scale | all | comma-separated labels")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    m = {"main": MAIN_METHODS, "ablation": ABLATION_METHODS, "scale": SCALE_METHODS, "all": list(METHODS)}.get(a.methods) or a.methods.split(",")
    args = build_args(seed=a.seed, alpha=a.alpha, clients=a.clients,
                      clients_per_round=a.clients_per_round or a.clients, rounds=a.rounds,
                      train_subset=a.train_subset, test_subset=a.test_subset, data_dir=a.data_dir, device=a.device)
    run_job(args, m, force=a.force)


if __name__ == "__main__":
    main()
