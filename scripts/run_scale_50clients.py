"""
50-Client Partial-Participation Scalability Benchmark (N=50, Cp=0.2) -- CIFAR-100.

Redesigned protocol (fixes the 0.00% tail-fairness artifact of the first version):
  * Equal local compute for ALL methods (--local-epochs, default 3 passes over local data).
  * Every method is scored under BOTH protocols on the same test split:
        open   : raw 100-way argmax (no knowledge of the client's label support)
        closed : logits masked to the classes observed in the client's TRAIN split
                 (the personalized-FL protocol used for FedHEP's ACLM inference mask)
    and the closed-set mask is applied to *every* method, not only FedHEP.
  * FedHEP trains parent/local heads with Active-Class Logit Masking (ACLM) and routes
    unsampled/stale clients through the Root head (S-AFR) -- as specified in the paper.
  * One (seed, regime) per process, checkpointed per method, so a crash/hang never loses
    finished work and never blocks other jobs.

Usage (one job):
    python scripts/run_scale_50clients.py --seed 42 --alpha 0.5 --rounds 40
Merge all finished jobs into outputs/scale_50clients_results.json (mean +- std over seeds):
    python scripts/run_scale_50clients.py --merge
"""
import argparse
import copy
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.core.model import ResNet9
from src.core.loss import (
    compute_normalized_entropy_r_skew,
    compute_dynamic_binomial_loss_weights,
)
from src.data.dataset import (get_cifar10, get_cifar100, partition_data, ClientDataset,
                              get_fast_dataloader, FastDataset)
from src.experiments.builder import detect_device


def compute_dynamic_loss_weights(r_skew: float, round_num: int = 1, max_rounds: int = 40):
    _, _, _, alpha_r, alpha_p, alpha_l = compute_dynamic_binomial_loss_weights(
        r_skew=r_skew, num_classes=100, local_classes=max(2, int(round(r_skew * 50))), num_clusters=5
    )
    return alpha_r, alpha_p, alpha_l


def compute_class_frequency_weights(class_counts: torch.Tensor, active_mask: torch.Tensor = None, gamma: float = 0.5) -> torch.Tensor:
    w = 1.0 / (class_counts.float().clamp(min=0.0) ** gamma + 1e-4)
    if active_mask is not None:
        w = w * active_mask.float().to(w.device)
    pos = w > 0
    if pos.any():
        w = w / (w[pos].mean() + 1e-8)
    else:
        w = torch.ones_like(w)
    return w


def compute_dynamic_temperature(r_skew: float) -> float:
    return float(max(0.15, min(1.0, 0.25 + 0.5 * float(r_skew))))

OUT_DIR = os.path.join(_project_root, "outputs", "scale50")
REGIMES = {"0.5": "Moderate (alpha=0.5)", "0.1": "Severe (alpha=0.1)"}
METHODS = ["FedAvg", "FedRep", "Ditto", "FedHEP (Legacy v1)", "FedHEP (Ours)"]
LR, MOM, WD = 0.05, 0.9, 1e-4


_LAST_HB_TS = 0.0
_LAST_HB_PHASE = ""


def _emit_hb(phase: str, round_num: int = 0, client_id: int = -1):
    global _LAST_HB_TS, _LAST_HB_PHASE
    hb_path = os.environ.get("FEDHEP_HEARTBEAT_FILE")
    if not hb_path:
        return
    now = time.time()
    if phase == _LAST_HB_PHASE and (now - _LAST_HB_TS) < 5.0:
        return
    _LAST_HB_TS = now
    _LAST_HB_PHASE = phase
    data = {
        "pid": os.getpid(),
        "phase": phase,
        "round": int(round_num),
        "client_id": int(client_id),
        "timestamp": now,
    }
    try:
        os.makedirs(os.path.dirname(hb_path), exist_ok=True)
        tmp_path = f"{hb_path}.tmp.{os.getpid()}"
        with open(tmp_path, "w") as f:
            json.dump(data, f)
        os.replace(tmp_path, hb_path)
    except OSError:
        # Direct write fallback for Google Drive FUSE mount where os.replace is unsupported
        try:
            with open(hb_path, "w") as f:
                json.dump(data, f)
        except Exception:
            pass
    except Exception:
        pass


def _sgd(params, dev=None):
    use_foreach = True if dev is None else (torch.device(dev).type in ("cuda", "cpu"))
    return torch.optim.SGD(params, lr=LR, momentum=MOM, weight_decay=WD, foreach=use_foreach)


def _avg_states(states):
    return {k: torch.stack([s[k].float() for s in states], dim=0).mean(dim=0) for k in states[0]}


class StateAccumulator:
    """Online mean accumulator for state_dicts (avoids storing N copies / deepcopy)."""

    def __init__(self):
        self.sums = None
        self.count = 0

    def add(self, state_dict):
        if self.sums is None:
            self.sums = {k: v.detach().float().clone() for k, v in state_dict.items()}
        else:
            for k, v in state_dict.items():
                self.sums[k].add_(v.detach().float())
        self.count += 1

    def mean(self):
        if self.sums is None or self.count == 0:
            return None
        inv = 1.0 / float(self.count)
        return {k: v * inv for k, v in self.sums.items()}


def _summ(accs):
    k = max(1, int(np.ceil(0.1 * len(accs))))
    return {"mean": round(float(np.mean(accs)), 2),
            "bottom10": round(float(np.mean(sorted(accs)[:k])), 2)}


def _masked(logits, mask):
    return logits.masked_fill(~mask, -1e9)


class Ctx:
    """Everything a method needs: data splits, class-support masks, sampling RNG."""

    def __init__(self, args, device):
        self.a, self.device = args, device
        self.nc = 100 if args.dataset == "cifar100" else 10
        loader = get_cifar100 if args.dataset == "cifar100" else get_cifar10
        tr, te = loader(data_dir=args.data_dir, train_subset=args.train_subset,
                        test_subset=args.test_subset, seed=42)
        self.train = FastDataset(tr, device=device)
        self.test = FastDataset(te, device=device)
        alpha = float(args.alpha)
        self.tr_splits = partition_data(self.train, num_clients=args.clients, non_iid=True, alpha=alpha, seed=args.seed)
        self.te_splits = partition_data(self.test, num_clients=args.clients, non_iid=True, alpha=alpha, seed=args.seed)
        # Closed-set support mask per client, derived from TRAIN labels only (no test leakage).
        self.masks = []
        for cid in range(args.clients):
            lab = self.train.labels[self.tr_splits[cid]].cpu().numpy()
            m = np.zeros(self.nc, dtype=bool)
            m[np.unique(lab)] = True
            self.masks.append(torch.tensor(m, device=device))
        self._tr_ds = [ClientDataset(self.train, self.tr_splits[cid]) for cid in range(args.clients)]
        self._te_ds = [ClientDataset(self.test, self.te_splits[cid]) for cid in range(args.clients)]

    def new_rng(self):
        return np.random.RandomState(self.a.seed)

    def loader(self, cid, train=True):
        ds = (self._tr_ds if train else self._te_ds)[cid]
        return get_fast_dataloader(ds, batch_size=self.a.batch_size, shuffle=train)

    def evaluate(self, logits_fn):
        """logits_fn(cid, x) -> logits. Returns per-client (open, closed) accuracies in %."""
        open_accs, closed_accs = [], []
        with torch.no_grad():
            for cid in range(self.a.clients):
                tot = co = cc = 0
                for x, y in self.loader(cid, train=False):
                    z = logits_fn(cid, x)
                    co += (z.argmax(1) == y).sum().item()
                    cc += (_masked(z, self.masks[cid]).argmax(1) == y).sum().item()
                    tot += y.size(0)
                open_accs.append(100.0 * co / tot if tot else 0.0)
                closed_accs.append(100.0 * cc / tot if tot else 0.0)
        return open_accs, closed_accs


def _log(msg):
    print(msg, flush=True)


# ----------------------------------------------------------------------------- methods
def run_fedavg(c):
    a, dev = c.a, c.device
    rng, crit = c.new_rng(), nn.CrossEntropyLoss()
    g = ResNet9(in_channels=3, num_classes=c.nc).to(dev)
    m = ResNet9(in_channels=3, num_classes=c.nc).to(dev)
    for r in range(a.rounds):
        _emit_hb("FedAvg", r + 1)
        g_sd = g.state_dict()
        acc = StateAccumulator()
        for cid in rng.choice(a.clients, a.clients_per_round, replace=False):
            _emit_hb("FedAvg", r + 1, int(cid))
            m.load_state_dict(g_sd)
            m.train()
            opt = _sgd(m.parameters(), dev)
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
        if (r + 1) % 10 == 0:
            _log(f"    FedAvg round {r + 1}/{a.rounds}")
    g.eval()
    return c.evaluate(lambda cid, x: g(x)), {}


def run_fedrep(c):
    a, dev = c.a, c.device
    rng, crit = c.new_rng(), nn.CrossEntropyLoss()
    g = ResNet9(in_channels=3, num_classes=c.nc).to(dev)
    bb = ResNet9(in_channels=3, num_classes=c.nc).to(dev)
    heads = [nn.Linear(256, c.nc).to(dev) for _ in range(a.clients)]
    for r in range(a.rounds):
        _emit_hb("FedRep", r + 1)
        g_sd = g.state_dict()
        acc = StateAccumulator()
        for cid in rng.choice(a.clients, a.clients_per_round, replace=False):
            _emit_hb("FedRep", r + 1, int(cid))
            bb.load_state_dict(g_sd)
            bb.train()
            head = heads[cid]
            oh, ob = _sgd(head.parameters(), dev), _sgd(bb.parameters(), dev)
            loader = c.loader(cid)
            for _ in range(a.local_epochs):       # same total passes as the others: head phase ...
                for x, y in loader:
                    if x.size(0) <= 1:
                        continue
                    oh.zero_grad(set_to_none=True)
                    crit(head(bb.extract_features(x).detach()), y).backward()
                    oh.step()
            for _ in range(a.local_epochs):       # ... then representation phase
                for x, y in loader:
                    if x.size(0) <= 1:
                        continue
                    ob.zero_grad(set_to_none=True)
                    crit(head(bb.extract_features(x)), y).backward()
                    ob.step()
            acc.add(bb.state_dict())
        g.load_state_dict(acc.mean())
        if (r + 1) % 10 == 0:
            _log(f"    FedRep round {r + 1}/{a.rounds}")
    g.eval()
    [h.eval() for h in heads]
    return c.evaluate(lambda cid, x: heads[cid](g.extract_features(x))), {}


def run_ditto(c, lam=0.1):
    a, dev = c.a, c.device
    rng, crit = c.new_rng(), nn.CrossEntropyLoss()
    g = ResNet9(in_channels=3, num_classes=c.nc).to(dev)
    lg = ResNet9(in_channels=3, num_classes=c.nc).to(dev)
    pers = [ResNet9(in_channels=3, num_classes=c.nc).to(dev) for _ in range(a.clients)]
    for r in range(a.rounds):
        _emit_hb("Ditto", r + 1)
        g_sd = g.state_dict()
        acc = StateAccumulator()
        for cid in rng.choice(a.clients, a.clients_per_round, replace=False):
            _emit_hb("Ditto", r + 1, int(cid))
            lg.load_state_dict(g_sd)
            lg.train()
            og = _sgd(lg.parameters(), dev)
            loader = c.loader(cid)
            for _ in range(a.local_epochs):
                for x, y in loader:
                    if x.size(0) <= 1:
                        continue
                    og.zero_grad(set_to_none=True)
                    crit(lg(x), y).backward()
                    og.step()
            acc.add(lg.state_dict())
            pm, op = pers[cid].train(), _sgd(pers[cid].parameters(), dev)
            g_params = [p.detach().clone() for p in lg.parameters()]
            for _ in range(a.local_epochs):
                for x, y in loader:
                    if x.size(0) <= 1:
                        continue
                    op.zero_grad(set_to_none=True)
                    crit(pm(x), y).backward()
                    with torch.no_grad():
                        for p, gp in zip(pm.parameters(), g_params):
                            if p.grad is not None:
                                p.grad.add_(p.data - gp, alpha=lam)
                    op.step()
        g.load_state_dict(acc.mean())
        if (r + 1) % 10 == 0:
            _log(f"    Ditto round {r + 1}/{a.rounds}")
    [p.eval() for p in pers]
    return c.evaluate(lambda cid, x: pers[cid](x)), {}


def run_fedhep(c, num_clusters=5, beta_c=0.70, stale_tau=4.0):
    a, dev = c.a, c.device
    rng, crit = c.new_rng(), nn.CrossEntropyLoss()
    n, nc, E = a.clients, c.nc, a.local_epochs
    collab_epochs = max(1, E - 1)  # 2-stage schedule: (E-1) collaborative epochs + 1 head specialization epoch
    bb = ResNet9(in_channels=3, num_classes=nc).to(dev)
    root = nn.Linear(256, nc).to(dev)
    clus = [copy.deepcopy(root).to(dev) for _ in range(num_clusters)]
    local = [copy.deepcopy(root).to(dev) for _ in range(n)]
    lb = ResNet9(in_channels=3, num_classes=nc).to(dev)
    lr_ = nn.Linear(256, nc).to(dev)
    lp_ = nn.Linear(256, nc).to(dev)
    cl_of = [i % num_clusters for i in range(n)]
    alphas = [torch.tensor([0.33, 0.33, 0.34], device=dev) for _ in range(n)]
    seen = np.zeros(n, dtype=int)
    last = np.zeros(n, dtype=int)
    all_client_deltas = {}  # Incremental EMA of head updates across partial participation rounds

    priors = []
    r_skews = []
    w_cls_list = []
    for cid in range(n):
        labs = c.train.labels[c.tr_splits[cid]].cpu().numpy()
        cnt = np.bincount(labs, minlength=nc)
        p = cnt / (cnt.sum() + 1e-8)
        rs = compute_normalized_entropy_r_skew(p, nc, num_samples=len(labs))
        r_skews.append(rs)
        pi_r = rs ** 2
        pi_l = (1.0 - pi_r) * (1.0 - rs)
        priors.append(torch.tensor([pi_l, max(0.0, 1.0 - pi_r - pi_l), pi_r], device=dev))
        w_cls = compute_class_frequency_weights(torch.tensor(cnt, dtype=torch.float32, device=dev), c.masks[cid], gamma=0.5)
        w_cls_list.append(w_cls)

    for r in range(a.rounds):
        _emit_hb("FedHEP (Ours)", r + 1)
        bb_sd = bb.state_dict()
        root_sd = root.state_dict()
        clus_sds = [c_k.state_dict() for c_k in clus]
        bb_acc, root_acc = StateAccumulator(), StateAccumulator()
        cupd_acc = [StateAccumulator() for _ in range(num_clusters)]
        sampled = rng.choice(n, a.clients_per_round, replace=False)
        for cid in sampled:
            cid = int(cid)
            _emit_hb("FedHEP (Ours)", r + 1, cid)
            k = cl_of[cid]
            # Cold-start initialization: if client has never been sampled yet, initialize local head from cluster/root
            if seen[cid] == 0 and r > 0:
                local[cid].load_state_dict(clus[k].state_dict())
            seen[cid] += 1
            last[cid] = r
            mask = c.masks[cid]
            w_cls = w_cls_list[cid]
            rs = r_skews[cid]
            lam_r, lam_p, lam_l = compute_dynamic_loss_weights(rs, round_num=r + 1, max_rounds=a.rounds)

            lb.load_state_dict(bb_sd); lb.train()
            lr_.load_state_dict(root_sd); lr_.train()
            lp_.load_state_dict(clus_sds[k]); lp_.train()
            ll_ = local[cid].train()
            prev_root_vec = torch.nn.utils.parameters_to_vector(lr_.parameters()).detach().clone()

            opt = _sgd(list(lb.parameters()) + list(lr_.parameters()) + list(lp_.parameters()) + list(ll_.parameters()), dev)
            loader = c.loader(cid)
            for ep in range(1, E + 1):
                freeze_bb = (ep > collab_epochs) and (nc >= 50)
                for p_bb in lb.parameters():
                    p_bb.requires_grad_(not freeze_bb)
                for x, y in loader:
                    if x.size(0) <= 1:
                        continue
                    opt.zero_grad(set_to_none=True)
                    if freeze_bb:
                        with torch.no_grad():
                            f = lb.extract_features(x)
                    else:
                        f = lb.extract_features(x)
                    logits_r = lr_(f)
                    logits_p = _masked(lp_(f), mask)
                    logits_l = _masked(ll_(f), mask)
                    loss = torch.tensor(0.0, device=dev)
                    if not freeze_bb:
                        loss = loss + lam_r * crit(logits_r, y)
                        loss = loss + lam_p * F.cross_entropy(logits_p, y, weight=w_cls)
                    loss = loss + lam_l * F.cross_entropy(logits_l, y, weight=w_cls)
                    # Root-Anchored Asymmetric Distillation for moderate/mild regimes
                    if rs >= 0.4:
                        tau_kd = 2.0
                        p_teacher = F.softmax(_masked(logits_r.detach(), mask) / tau_kd, dim=1)
                        kl_l = F.kl_div(F.log_softmax(logits_l / tau_kd, dim=1), p_teacher, reduction="batchmean") * (tau_kd ** 2)
                        loss = loss + 0.15 * rs * kl_l
                    loss.backward()
                    opt.step()
            for p_bb in lb.parameters():
                p_bb.requires_grad_(True)

            # Record head delta for incremental cosine update-similarity clustering
            new_root_vec = torch.nn.utils.parameters_to_vector(lr_.parameters()).detach()
            delta_vec = (new_root_vec - prev_root_vec).cpu().numpy()
            if cid in all_client_deltas:
                all_client_deltas[cid] = 0.7 * all_client_deltas[cid] + 0.3 * delta_vec
            else:
                all_client_deltas[cid] = delta_vec

            bb_acc.add(lb.state_dict()); root_acc.add(lr_.state_dict()); cupd_acc[k].add(lp_.state_dict())
            lb.eval()
            with torch.no_grad():
                x, y = next(iter(loader))
                f = lb.extract_features(x)
                acc = torch.stack([(_masked(ll_(f), mask).argmax(1) == y).float().mean(),
                                   (_masked(lp_(f), mask).argmax(1) == y).float().mean(),
                                   (lr_(f).argmax(1) == y).float().mean()])
                tau_c = compute_dynamic_temperature(rs)
                alphas[cid] = F.softmax((0.7 * acc + 0.3 * priors[cid]) / tau_c, dim=0)

        bb.load_state_dict(bb_acc.mean())
        root.load_state_dict(root_acc.mean())
        for k in range(num_clusters):                       # asynchronous cluster momentum
            if cupd_acc[k].count > 0:
                avg, cur = cupd_acc[k].mean(), clus[k].state_dict()
                clus[k].load_state_dict({kk: beta_c * cur[kk].float() + (1 - beta_c) * avg[kk] for kk in avg})

        # Incremental cosine update-similarity clustering over all observed clients
        if len(all_client_deltas) >= num_clusters and (r == 0 or (r + 1) % 5 == 0):
            try:
                from sklearn.cluster import AgglomerativeClustering
                from sklearn.metrics.pairwise import cosine_distances
                obs_cids = sorted(all_client_deltas.keys())
                mat = np.stack([all_client_deltas[i] for i in obs_cids], axis=0)
                dist_m = cosine_distances(mat)
                clustering = AgglomerativeClustering(n_clusters=num_clusters, metric="precomputed", linkage="average")
                labels_k = clustering.fit_predict(dist_m)
                for idx_c, cid_c in enumerate(obs_cids):
                    cl_of[cid_c] = int(labels_k[idx_c])
            except Exception:
                pass

        if (r + 1) % 10 == 0:
            _log(f"    FedHEP round {r + 1}/{a.rounds}")

    bb.eval(); root.eval(); [h.eval() for h in clus + local]

    def blend(cid, x):
        al = alphas[cid].clone()
        if seen[cid] == 0:                                   # S-AFR: never sampled -> Root only
            al = torch.tensor([0.0, 0.0, 1.0], device=dev)
        else:
            stale = (a.rounds - 1) - last[cid]
            if stale > stale_tau:                            # S-AFR: stale -> fade towards Root
                fade = float(np.exp(-stale / stale_tau))
                al[0] *= fade; al[1] *= fade; al[2] = 1.0 - (al[0] + al[1])
        f = bb.extract_features(x)
        # Raw (unmasked) blended logits; the open/closed protocols are applied by Ctx.evaluate.
        return al[0] * local[cid](f) + al[1] * clus[cl_of[cid]](f) + al[2] * root(f)

    extra = {"min_participation": int(seen.min()), "mean_participation": round(float(seen.mean()), 2),
             "never_sampled": int((seen == 0).sum())}
    return c.evaluate(blend), extra


def run_fedhep_legacy(c, num_clusters=5, beta_c=0.70, stale_tau=4.0):
    """Legacy FedHEP v1: heuristic piecewise head-epoch budget, static momentum, no CF-ACLM, no 2-stage freeze."""
    a, dev = c.a, c.device
    rng, crit = c.new_rng(), nn.CrossEntropyLoss()
    n, nc, E = a.clients, c.nc, a.local_epochs
    bb = ResNet9(in_channels=3, num_classes=nc).to(dev)
    root = nn.Linear(256, nc).to(dev)
    clus = [copy.deepcopy(root).to(dev) for _ in range(num_clusters)]
    local = [copy.deepcopy(root).to(dev) for _ in range(n)]
    lb = ResNet9(in_channels=3, num_classes=nc).to(dev)
    lr_ = nn.Linear(256, nc).to(dev)
    lp_ = nn.Linear(256, nc).to(dev)
    cl_of = [i % num_clusters for i in range(n)]
    alphas = [torch.tensor([0.33, 0.33, 0.34], device=dev) for _ in range(n)]
    seen = np.zeros(n, dtype=int)
    last = np.zeros(n, dtype=int)

    priors, budgets = [], []
    for cid in range(n):
        labs = c.train.labels[c.tr_splits[cid]].cpu().numpy()
        p = np.bincount(labs, minlength=nc) / len(labs)
        H = -np.sum(p[p > 0] * np.log(p[p > 0]))
        r = H / np.log(nc)
        pi_r = r ** 2
        pi_l = (1.0 - pi_r) * (1.0 - r)
        priors.append(torch.tensor([pi_l, max(0.0, 1.0 - pi_r - pi_l), pi_r], device=dev))
        rem = max(0, E - 3)
        if r >= 0.85:
            budgets.append((E, 0, 0))
        elif r > 0.70:
            budgets.append((1 + int(round(rem * 0.6)), 1 + int(round(rem * 0.3)), 1 + int(round(rem * 0.1))))
        elif r < 0.30:
            budgets.append((1 + int(round(rem * 0.1)), 1 + int(round(rem * 0.3)), 1 + int(round(rem * 0.6))))
        else:
            budgets.append((1 + int(round(rem * 0.34)), 1 + int(round(rem * 0.33)), 1 + int(round(rem * 0.33))))

    for r in range(a.rounds):
        _emit_hb("FedHEP (Legacy v1)", r + 1)
        bb_sd = bb.state_dict()
        root_sd = root.state_dict()
        clus_sds = [c_k.state_dict() for c_k in clus]
        bb_acc, root_acc = StateAccumulator(), StateAccumulator()
        cupd_acc = [StateAccumulator() for _ in range(num_clusters)]
        for cid in rng.choice(n, a.clients_per_round, replace=False):
            cid = int(cid)
            _emit_hb("FedHEP (Legacy v1)", r + 1, cid)
            k = cl_of[cid]
            seen[cid] += 1
            last[cid] = r
            mask = c.masks[cid]
            e_r, e_p, e_l = budgets[cid]
            lb.load_state_dict(bb_sd); lb.train()
            lr_.load_state_dict(root_sd); lr_.train()
            lp_.load_state_dict(clus_sds[k]); lp_.train()
            ll_ = local[cid].train()
            opt = _sgd(list(lb.parameters()) + list(lr_.parameters()) + list(lp_.parameters()) + list(ll_.parameters()), dev)
            loader = c.loader(cid)
            for ep in range(1, max(e_r, e_p, e_l) + 1):
                for x, y in loader:
                    if x.size(0) <= 1:
                        continue
                    opt.zero_grad(set_to_none=True)
                    f = lb.extract_features(x)
                    loss = torch.tensor(0.0, device=dev)
                    if ep <= e_r:
                        loss = loss + crit(lr_(f), y)
                    if ep <= e_p:
                        loss = loss + crit(_masked(lp_(f), mask), y)
                    if ep <= e_l:
                        loss = loss + crit(_masked(ll_(f), mask), y)
                    loss.backward()
                    opt.step()
            bb_acc.add(lb.state_dict())
            root_acc.add(lr_.state_dict())
            cupd_acc[k].add(lp_.state_dict())
            lb.eval()
            with torch.no_grad():
                x, y = next(iter(loader))
                f = lb.extract_features(x)
                acc = torch.stack([(_masked(ll_(f), mask).argmax(1) == y).float().mean(),
                                   (_masked(lp_(f), mask).argmax(1) == y).float().mean(),
                                   (lr_(f).argmax(1) == y).float().mean()])
                alphas[cid] = F.softmax(0.7 * acc + 0.3 * priors[cid], dim=0)

        bb.load_state_dict(bb_acc.mean())
        root.load_state_dict(root_acc.mean())
        for k in range(num_clusters):
            if cupd_acc[k].count > 0:
                avg, cur = cupd_acc[k].mean(), clus[k].state_dict()
                clus[k].load_state_dict({kk: beta_c * cur[kk].float() + (1 - beta_c) * avg[kk] for kk in avg})

        if (r + 1) % 10 == 0:
            _log(f"    FedHEP (Legacy v1) round {r + 1}/{a.rounds}")

    bb.eval(); root.eval(); [h.eval() for h in clus + local]

    def blend(cid, x):
        al = alphas[cid].clone()
        if seen[cid] == 0:
            al = torch.tensor([0.0, 0.0, 1.0], device=dev)
        else:
            stale = (a.rounds - 1) - last[cid]
            if stale > stale_tau:
                fade = float(np.exp(-stale / stale_tau))
                al[0] *= fade
                al[1] *= fade
                al[2] = 1.0 - (al[0] + al[1])
        f = bb.extract_features(x)
        return al[0] * local[cid](f) + al[1] * clus[cl_of[cid]](f) + al[2] * root(f)

    extra = {"min_participation": int(seen.min()), "mean_participation": round(float(seen.mean()), 2),
             "never_sampled": int((seen == 0).sum())}
    return c.evaluate(blend), extra


RUNNERS = {
    "FedAvg": run_fedavg,
    "FedRep": run_fedrep,
    "Ditto": run_ditto,
    "FedHEP (Legacy v1)": run_fedhep_legacy,
    "FedHEP (Ours)": run_fedhep,
}


# ----------------------------------------------------------------------------- driver
def run_job(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"seed{args.seed}_alpha{args.alpha}.json")
    res = {"config": {k: getattr(args, k) for k in (
        "dataset", "clients", "clients_per_round", "rounds", "local_epochs", "batch_size",
        "train_subset", "test_subset", "seed", "alpha")}, "methods": {}}
    if os.path.exists(out) and not args.force:
        res = json.load(open(out))
    device = torch.device(args.device) if args.device else detect_device()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    c = Ctx(args, device)
    _log(f"[scale50] seed={args.seed} alpha={args.alpha} device={device} rounds={args.rounds} E={args.local_epochs}")
    for name in METHODS:
        if name in res["methods"]:
            _log(f"  skip {name} (checkpointed)")
            continue
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.time()
        (acc_open, acc_closed), extra = RUNNERS[name](c)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        res["methods"][name] = {"open": _summ(acc_open), "closed": _summ(acc_closed),
                                "seconds": round(time.time() - t0, 1), **extra}
        json.dump(res, open(out, "w"), indent=2)            # checkpoint after every method
        m = res["methods"][name]
        _log(f"  {name:14s} closed={m['closed']['mean']:.2f}/{m['closed']['bottom10']:.2f}  "
             f"open={m['open']['mean']:.2f}/{m['open']['bottom10']:.2f}  ({m['seconds']}s)")
    _log(f"[scale50] DONE -> {out}")


def merge():
    """Aggregate every outputs/scale50/seed*_alpha*.json into scale_50clients_results.json."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(OUT_DIR, "seed*_alpha*.json"))):
        d = json.load(open(f))
        runs.setdefault(str(d["config"]["alpha"]), []).append(d)
    merged = {}
    for alpha, items in runs.items():
        regime = REGIMES.get(alpha, f"alpha={alpha}")
        merged[regime] = {}
        for name in METHODS:
            rows = [d["methods"][name] for d in items if name in d["methods"]]
            if not rows:
                continue
            entry = {"n_seeds": len(rows), "seeds": [d["config"]["seed"] for d in items if name in d["methods"]]}
            for proto in ("closed", "open"):
                for stat in ("mean", "bottom10"):
                    v = np.array([r[proto][stat] for r in rows])
                    entry[f"{proto}_{stat}"] = round(float(v.mean()), 2)
                    entry[f"{proto}_{stat}_std"] = round(float(v.std()), 2)
            entry["mean"], entry["bottom10"] = entry["closed_mean"], entry["closed_bottom10"]  # legacy keys
            merged[regime][name] = entry
    out = os.path.join(_project_root, "outputs", "scale_50clients_results.json")
    json.dump(merged, open(out, "w"), indent=2)
    _log(f"merged {sum(len(v) for v in runs.values())} job files -> {out}")
    return merged


def run_50clients_scaling(num_clients=50, clients_per_round=10, num_rounds=40, batch_size=64, device=None,
                          train_subset=None, data_dir="./data", dataset="cifar100", skip_if_exists=False,
                          seeds=(42, 123, 7), job_timeout_s=1800):
    """Back-compat API for run_aamas_suite / run_runpod_suite.

    Each (seed, regime) runs in its OWN subprocess with a hard timeout, so a hang in one job can
    never stall (or silently burn GPU credit for) the rest of a long pipeline.
    """
    import subprocess
    out_path = os.path.join(_project_root, "outputs", "scale_50clients_results.json")
    if skip_if_exists and os.path.exists(out_path):
        return json.load(open(out_path))
    for seed in seeds:
        for alpha in REGIMES:
            cmd = [sys.executable, os.path.abspath(__file__), "--seed", str(seed), "--alpha", alpha,
                   "--rounds", str(num_rounds), "--clients", str(num_clients),
                   "--clients-per-round", str(clients_per_round), "--batch-size", str(batch_size),
                   "--dataset", dataset, "--data-dir", data_dir]
            if train_subset:
                cmd += ["--train-subset", str(train_subset)]
            if device:
                cmd += ["--device", str(device)]
            try:
                subprocess.run(cmd, check=True, timeout=job_timeout_s)
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
                _log(f"[scale50] job seed={seed} alpha={alpha} failed: {e!r} -- continuing")
    return merge()


def parse():
    p = argparse.ArgumentParser(description="50-client partial-participation benchmark")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--alpha", type=str, default="0.5", choices=sorted(REGIMES))
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--local-epochs", type=int, default=3)
    p.add_argument("--clients", type=int, default=50)
    p.add_argument("--clients-per-round", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--dataset", default="cifar100", choices=["cifar10", "cifar100"])
    p.add_argument("--train-subset", type=int, default=15000)
    p.add_argument("--test-subset", type=int, default=3000)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--device", default=None)
    p.add_argument("--force", action="store_true", help="ignore existing checkpoint")
    p.add_argument("--merge", action="store_true", help="merge finished jobs and exit")
    return p.parse_args()


if __name__ == "__main__":
    args = parse()
    merge() if args.merge else run_job(args)
