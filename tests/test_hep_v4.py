"""Unit and regression tests for Lean FedHEP v4 (harness + core engine + orchestrator)."""
import types

import numpy as np
import pytest
import torch

from src.baselines.experiment_configs import create_personalization_config, get_method_meta
from src.config import ClientConfig
from src.core.aggregator import FedAvgAggregator
from src.core.hierarchical_ensemble_engine import HierarchicalEnsembleEngine
from src.core.interfaces import ClientState
from src.core.model import MultiHeadResNet9, model_to_vector
from src.core.updater import PyTorchLocalUpdater
from src.topologies.hierarchical import HierarchicalTopology

NC = 100


class SkewedMiniDS:
    def __init__(self, n=140, classes=(3, 7, 11), seed=0):
        g = torch.Generator().manual_seed(seed)
        labels = [classes[i % len(classes)] for i in range(n)]
        self.images = torch.randn(n, 3, 32, 32, generator=g)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.images[i], self.labels[i]


def _make_v4_ctx(clients=6, rounds=4, n_per_client=140, batch_size=32, classes_per_client=3, nc=100, seed=7):
    from scripts import run_resnet9_benchmark as B

    torch.manual_seed(seed)
    np.random.seed(seed)
    args = B.build_args(
        clients=clients, clients_per_round=clients, rounds=rounds,
        local_epochs=3, batch_size=batch_size, seed=seed, alpha="0.1", device="cpu",
    )
    c = types.SimpleNamespace()
    c.a = args
    c.device = torch.device("cpu")
    c.nc = nc

    total_tr = clients * n_per_client
    imgs = torch.randn(total_tr, 3, 32, 32)
    labs = torch.zeros(total_tr, dtype=torch.long)
    tr_splits = {}
    masks = []
    for cid in range(clients):
        s, e = cid * n_per_client, (cid + 1) * n_per_client
        cls_ids = [(cid * classes_per_client + j) % nc for j in range(classes_per_client)]
        for k in range(s, e):
            labs[k] = cls_ids[k % len(cls_ids)]
        tr_splits[cid] = list(range(s, e))
        m = torch.zeros(nc, dtype=torch.bool)
        m[cls_ids] = True
        masks.append(m)

    c.train = types.SimpleNamespace(images=imgs, labels=labs)
    c.tr_splits = tr_splits
    c.masks = masks
    c._ds = [SkewedMiniDS() for _ in range(clients)]
    for cid in range(clients):
        s, e = cid * n_per_client, (cid + 1) * n_per_client
        c._ds[cid].images = imgs[s:e]
        c._ds[cid].labels = labs[s:e]
    c.new_rng = lambda: np.random.RandomState(seed)

    from src.data.dataset import get_fast_dataloader
    c.loader = lambda cid, train=True: get_fast_dataloader(c._ds[cid], batch_size=batch_size, shuffle=train)

    def _eval(fn):
        accs = []
        with torch.no_grad():
            for cid in range(clients):
                z = fn(cid, c._ds[cid].images)
                assert torch.isfinite(z).all()
                pred = z.masked_fill(~masks[cid].unsqueeze(0), -1e9).argmax(dim=1)
                accs.append(float((pred == c._ds[cid].labels).float().mean().item() * 100.0))
        return accs, accs

    c.evaluate = _eval
    return c


def test_v4_bn_eval_false_stability_on_skewed_small_batches():
    from scripts import run_resnet9_benchmark as B

    c = _make_v4_ctx(clients=6, rounds=4, n_per_client=130, batch_size=32, classes_per_client=4)
    (acc_open, acc_closed), extra = B.run_fedhep_v4(c, num_clusters=2)
    assert len(acc_closed) == 6
    assert all(np.isfinite(x) for x in acc_closed)
    assert all(x > 0.0 for x in acc_closed)
    assert "gate_gaps" in extra and "loo_own_sims" in extra


def test_hungarian_cluster_alignment():
    from scripts import run_resnet9_benchmark as B

    obs = list(range(15))
    old_cl = {cid: cid // 3 for cid in obs}  # 5 clusters: {0..4}
    perm = {0: 3, 1: 4, 2: 0, 3: 1, 4: 2}
    raw_k = [perm[old_cl[cid]] for cid in obs]
    matched = B._match_cluster_labels(old_cl, obs, raw_k, num_clusters=5)
    assert matched == [old_cl[cid] for cid in obs]


def test_loo_cluster_separability_unbiased():
    from scripts import run_resnet9_benchmark as B

    rng = np.random.RandomState(0)
    # 1) Orthogonal / isotropic random vectors in high dim -> no true clusters
    mat_rand = rng.randn(15, 256)
    labels_rand = np.array([i % 5 for i in range(15)])
    gap_rand, own_rand = B._loo_cluster_separability(mat_rand, labels_rand, num_clusters=5)
    assert gap_rand < 0.05
    assert abs(own_rand) < 0.15

    # 2) Singleton cluster check -> own LOO similarity is 0.0 (never self-inflated to 1.0)
    mat_single = np.eye(3, 16)
    labels_single = np.array([0, 1, 2])
    gap_single, own_single = B._loo_cluster_separability(mat_single, labels_single, num_clusters=3)
    assert own_single == pytest.approx(0.0)
    assert gap_single <= 0.0

    # 3) Genuine well-separated clusters -> strong positive LOO margin
    centers = np.eye(3, 64)
    mat_clus = np.vstack([centers[k] + 0.02 * rng.randn(5, 64) for k in range(3)])
    labels_clus = np.repeat([0, 1, 2], 5)
    gap_clus, own_clus = B._loo_cluster_separability(mat_clus, labels_clus, num_clusters=3)
    assert own_clus > 0.9
    assert gap_clus > 0.5


def test_active_std_and_nll_simplex_edge_cases():
    from scripts import run_resnet9_benchmark as B

    torch.manual_seed(0)
    B_n, C = 32, 100
    mask = torch.zeros(C, dtype=torch.bool)
    mask[[2, 5, 9, 14]] = True
    Y = torch.tensor([[2, 5, 9, 14][i % 4] for i in range(B_n)], dtype=torch.long)

    # Zero-init / degenerate logits should stay finite and safe
    zero_z = torch.zeros(B_n, C)
    assert float(B._active_std(zero_z, mask)) == pytest.approx(1e-6)

    # Informative local head vs noisy parent/root
    L = torch.randn(B_n, C) * 0.1
    for i in range(B_n):
        L[i, Y[i]] += 4.0
    P = torch.randn(B_n, C)
    R = torch.randn(B_n, C)
    Ln = L / B._active_std(L, mask)
    Pn = P / B._active_std(P, mask)
    Rn = R / B._active_std(R, mask)

    w_on = B._solve_nll_simplex(Ln, Pn, Rn, Y, mask, parent_on=True)
    assert torch.isfinite(w_on).all() and (w_on >= 0).all()
    assert abs(float(w_on.sum().item()) - 1.0) < 1e-4
    assert w_on[0] > 0.7

    w_off = B._solve_nll_simplex(Ln, Pn, Rn, Y, mask, parent_on=False)
    assert torch.isfinite(w_off).all() and (w_off >= 0).all()
    assert float(w_off[1].item()) == pytest.approx(0.0)
    assert abs(float(w_off.sum().item()) - 1.0) < 1e-4

    # 1-active-class edge case
    one_mask = torch.zeros(C, dtype=torch.bool)
    one_mask[2] = True
    Y1 = torch.full((B_n,), 2, dtype=torch.long)
    w_one = B._solve_nll_simplex(Ln, Pn, Rn, Y1, one_mask, parent_on=True)
    assert torch.isfinite(w_one).all() and abs(float(w_one.sum().item()) - 1.0) < 1e-4


def test_v4_efficiency_and_engine_parity():
    from src.utils import efficiency as E

    t = E.full_table(n_clients=15, n_samples=1333, E=3, extra_head_epochs=4)
    assert "FedHEP v4" in t
    assert t["FedHEP v4"]["gflops_per_client_round"] <= t["FedAvg"]["gflops_per_client_round"]
    assert t["FedHEP v4"]["client_state_total_MB"] < t["Ditto"]["client_state_total_MB"] / 10.0

    # Verify topo_v4 config + PyTorchLocalUpdater + HierarchicalEnsembleEngine run cleanly
    meta = get_method_meta("v4")
    assert meta["id"] == "topo_v4"
    sim_cfg = create_personalization_config("topo_v4", "severe")
    assert sim_cfg.clients.hep_cache_bn_eval is False
    assert sim_cfg.clients.aclm_freq_gamma == 0.0
    assert sim_cfg.clients.hep_exact_simplex_alpha is True

    torch.manual_seed(0)
    upd = PyTorchLocalUpdater(device="cpu", in_channels=3, model_name="resnet9", num_classes=NC)
    w0 = model_to_vector(upd.multihead_model).clone()
    st = ClientState(0, w0.clone())
    ds = SkewedMiniDS(n=64, classes=(3, 7, 11, 19), seed=0)
    out = upd.update(st, ds, sim_cfg.clients, rng=None)
    assert torch.isfinite(out.weights).all()
    assert out.head_logit_scales is not None and len(out.head_logit_scales) == 3
    assert all(np.isfinite(x) and x > 0 for x in out.head_logit_scales)
    assert abs(sum(out.ensemble_alpha) - 1.0) < 1e-4

    # Exercise HierarchicalEnsembleEngine helpers directly (Hungarian + LOO + momentum)
    topo = HierarchicalTopology(num_clusters=3)
    topo.build(6, seed=0)
    sim_cfg.clients.num_clients = 6
    sim_cfg.clients.local_steps = 2
    sim_cfg.clients.total_local_steps = 2
    eng = object.__new__(HierarchicalEnsembleEngine)
    eng.topology = topo
    eng.config = sim_cfg
    eng.cluster_heads_state = {hid: ClientState(hid, torch.zeros(8)) for hid in topo.get_server_connected_clients()}
    deltas = {i: torch.randn(16) for i in range(6)}
    gap = eng._loo_cluster_separability(list(range(6)), deltas)
    assert np.isfinite(gap)
    eng._apply_cluster_momentum(-2, torch.ones(8), intra_cluster_deltas=[torch.ones(8)], cluster_size=3)
    assert torch.allclose(eng.cluster_heads_state[-2].weights, torch.full((8,), 1.0 / 3.0))


def test_orchestrator_workers_per_gpu_slots(monkeypatch):
    from scripts import run_parallel_suite as O

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    slots = O.detect_gpu_slots(requested_gpus=1, workers_per_gpu=4)
    assert slots == ["cuda:0", "cuda:0", "cuda:0", "cuda:0"]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cpu_slots = O.detect_gpu_slots(requested_gpus=1, workers_per_gpu=3)
    assert cpu_slots == ["cpu", "cpu", "cpu"]
