"""Unit and integration tests for the Paper-Matched FedHEP v4 Experiment Suite."""
import json
import os
import types

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from src.baselines.experiment_configs import (
    create_byzantine_config,
    create_personalization_config,
    get_method_meta,
    PAPER_V4_PERSONALIZATION_METHODS,
    PAPER_V4_BYZANTINE_METHODS,
    PAPER_V4_ABLATION_METHODS,
)
from src.baselines.factory import build_baseline_engine
from src.config import ClientConfig
from src.core.interfaces import ClientState
from src.core.model import model_to_vector
from src.core.updater import PyTorchLocalUpdater


class Skewed3x32DS:
    def __init__(self, n=48, classes=(0, 3, 7, 11), nc=100, channels=3, hw=32, seed=0):
        g = torch.Generator().manual_seed(seed)
        labels = [classes[i % len(classes)] for i in range(n)]
        self.images = torch.randn(n, channels, hw, hw, generator=g)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.images[i], self.labels[i]


def test_all_topo_v4_presets_and_aliases():
    assert get_method_meta("v4")["id"] == "topo_v4"
    assert get_method_meta("v4_defended")["id"] == "topo_v4_defended"
    assert get_method_meta("v4_no_aclm")["id"] == "topo_v4_no_aclm"
    assert get_method_meta("v4_no_parent")["id"] == "topo_v4_no_parent"
    assert get_method_meta("v4_k1")["id"] == "topo_v4_k1"
    assert get_method_meta("v4_oracle_k3")["id"] == "topo_v4_oracle_k3"

    cfg_def = create_byzantine_config("topo_v4_defended", "sign_flip", 0.2)
    assert cfg_def.topology.params["defense_mode"] == "soft_cosine"
    assert cfg_def.clients.hep_cache_bn_eval is False
    assert cfg_def.clients.hep_exact_simplex_alpha is True

    cfg_no_aclm = create_personalization_config("topo_v4_no_aclm", "severe")
    assert cfg_no_aclm.clients.active_class_loss_mask is False
    assert cfg_no_aclm.clients.active_class_inference_mask is False

    cfg_no_parent = create_personalization_config("topo_v4_no_parent", "severe")
    assert cfg_no_parent.clients.enable_parent_head is False

    cfg_k1 = create_personalization_config("topo_v4_k1", "severe")
    assert cfg_k1.topology.params["num_clusters"] == 1
    assert cfg_k1.clients.hep_loo_parent_gate is False
    assert cfg_k1.clients.parent_gate_min_gap is None

    cfg_oracle = create_personalization_config("topo_v4_oracle_k3", "severe")
    assert cfg_oracle.topology.params["cluster_method"] == "label_aware"


def test_mobilenetv3_local_head_upload_excluded_and_engine_runs():
    torch.manual_seed(0)
    cfg = create_personalization_config("topo_v4", "extreme", base_defaults={"model_name": "mobilenetv3"})
    upd = PyTorchLocalUpdater(device="cpu", in_channels=3, model_name="mobilenetv3", num_classes=100)
    w0 = model_to_vector(upd.multihead_model).clone()
    st = ClientState(0, w0.clone())
    ds = Skewed3x32DS(n=48, classes=(2, 5, 8, 12), nc=100, channels=3, hw=32, seed=1)
    out = upd.update(st, ds, cfg.clients, rng=None)

    assert torch.isfinite(out.weights).all()
    ranges = upd._param_ranges(upd.multihead_model, "classifier_local")
    assert ranges
    for s, e in ranges:
        assert torch.equal(out.weights[s:e], w0[s:e])

    # Run a 2-round HierarchicalEnsembleEngine with MobileNetV3-Small
    cfg.num_rounds = 2
    cfg.eval_interval = 1
    cfg.env.dataset = "synthetic"
    cfg.clients.num_clients = 4
    cfg.clients.model_name = "mobilenetv3"
    cfg.clients.local_steps = 1
    cfg.clients.total_local_steps = 1
    cfg.topology.params["num_clusters"] = 2
    _, _, eng = build_baseline_engine(cfg, method_id="topo_v4", device="cpu")
    # Replace 28x28x1 synthetic with 32x32x3 skew-partitioned data for MobileNetV3
    from src.data.dataset import FastDataset, ClientDataset
    fd_tr = FastDataset(Skewed3x32DS(n=64, classes=(0, 1, 2, 3), nc=10, channels=3, hw=32), device="cpu")
    fd_te = FastDataset(Skewed3x32DS(n=32, classes=(0, 1, 2, 3), nc=10, channels=3, hw=32, seed=9), device="cpu")
    eng.train_dataset = fd_tr
    eng.test_dataset = fd_te
    eng.client_train_datasets = {i: ClientDataset(fd_tr, list(range(i * 16, (i + 1) * 16))) for i in range(4)}
    eng.client_test_datasets = {i: ClientDataset(fd_te, list(range(i * 8, (i + 1) * 8))) for i in range(4)}
    eng.client_test_indices_t = {i: torch.arange(i * 8, (i + 1) * 8, dtype=torch.long) for i in range(4)}
    eng._init_client_active_masks()
    eng.run_round(1)
    eng.run_round(2)
    last = eng.metrics.history[-1]
    assert "open_test_accuracy" in last and "closed_test_accuracy" in last
    assert "open_bottom10_fairness" in last and "closed_bottom10_fairness" in last
    assert np.isfinite(last["closed_test_accuracy"])


@pytest.mark.parametrize("method_id", [
    "fedavg", "fedprox", "multikrum", "scaffold", "fedrep", "ditto",
    "topo_v4", "topo_v4_defended",
    "topo_v4_no_aclm", "topo_v4_no_parent", "topo_v4_k1", "topo_v4_oracle_k3",
])
def test_matched_open_closed_metrics_across_all_methods(method_id):
    is_byz = method_id == "topo_v4_defended"
    if is_byz:
        cfg = create_byzantine_config(method_id, "label_flip", 0.2, output_dir="/tmp/pytest_v4")
    else:
        cfg = create_personalization_config(method_id, "severe", output_dir="/tmp/pytest_v4")
    cfg.num_rounds = 1
    cfg.eval_interval = 1
    cfg.env.dataset = "synthetic"
    cfg.clients.num_clients = 4
    cfg.clients.model_name = "resnet9"
    cfg.clients.local_steps = 1
    cfg.clients.total_local_steps = 1
    cfg.topology.params["num_clusters"] = 2

    _, _, eng = build_baseline_engine(cfg, method_id=method_id, device="cpu")
    eng.run_round(1)
    last = eng.metrics.history[-1]
    assert "ensemble_test_accuracy" in last
    assert "open_test_accuracy" in last
    assert "closed_test_accuracy" in last
    assert "bottom10_fairness" in last
    assert "open_bottom10_fairness" in last
    assert "closed_bottom10_fairness" in last
    assert 0.0 <= last["open_test_accuracy"] <= 100.0
    assert 0.0 <= last["closed_test_accuracy"] <= 100.0


def test_femnist_shaped_resnet9_1ch_62cls_runs():
    from src.data.dataset import FastDataset, ClientDataset
    cfg = create_personalization_config("topo_v4", "severe", output_dir="/tmp/pytest_v4_fem")
    cfg.num_rounds = 1
    cfg.eval_interval = 1
    cfg.env.dataset = "synthetic"
    cfg.clients.num_clients = 4
    cfg.clients.model_name = "resnet9"
    cfg.clients.local_steps = 1
    cfg.clients.total_local_steps = 1
    cfg.topology.params["num_clusters"] = 2
    _, _, eng = build_baseline_engine(cfg, method_id="topo_v4", device="cpu")
    # Rebuild engine cleanly for 62-class 1x28x28 geometry (FEMNIST shape) without network access
    eng.num_classes = 62
    eng.in_channels = 1
    eng.updater = PyTorchLocalUpdater(device="cpu", in_channels=1, model_name="resnet9", num_classes=62)
    init_w = model_to_vector(eng.updater.multihead_model).detach()
    eng.server_weights = init_w.clone()
    for cid in eng.clients_state:
        eng.clients_state[cid] = ClientState(cid, init_w.clone())
    for hid in eng.cluster_heads_state:
        eng.cluster_heads_state[hid] = ClientState(hid, init_w.clone())
    fd_tr = FastDataset(Skewed3x32DS(n=48, classes=(0, 15, 31, 61), nc=62, channels=1, hw=28), device="cpu")
    fd_te = FastDataset(Skewed3x32DS(n=24, classes=(0, 15, 31, 61), nc=62, channels=1, hw=28, seed=5), device="cpu")
    eng.train_dataset = fd_tr
    eng.test_dataset = fd_te
    eng.client_train_datasets = {i: ClientDataset(fd_tr, list(range(i * 12, (i + 1) * 12))) for i in range(4)}
    eng.client_test_datasets = {i: ClientDataset(fd_te, list(range(i * 6, (i + 1) * 6))) for i in range(4)}
    eng.client_test_indices_t = {i: torch.arange(i * 6, (i + 1) * 6, dtype=torch.long) for i in range(4)}
    eng._init_client_active_masks()
    eng.run_round(1)
    assert np.isfinite(eng.metrics.history[-1]["closed_test_accuracy"])


@pytest.mark.parametrize("atk", ["label_flip", "sign_flip", "gradient_ascent", "random_noise"])
def test_topo_v4_defended_handles_all_four_attacks(atk):
    cfg = create_byzantine_config("topo_v4_defended", atk, 0.25, output_dir="/tmp/pytest_v4_byz")
    cfg.num_rounds = 1
    cfg.eval_interval = 1
    cfg.env.dataset = "synthetic"
    cfg.clients.num_clients = 6
    cfg.clients.model_name = "resnet9"
    cfg.clients.local_steps = 1
    cfg.clients.total_local_steps = 1
    cfg.topology.params["num_clusters"] = 2

    _, _, eng = build_baseline_engine(cfg, method_id="topo_v4_defended", device="cpu")
    eng.clients_state[0].is_byzantine = True
    eng.clients_state[0].byzantine_type = atk
    eng.run_round(1)
    assert torch.isfinite(eng.server_weights).all()
    last = eng.metrics.history[-1]
    assert np.isfinite(last["closed_test_accuracy"])


def test_paper_v4_catalog_counts_dedup_and_sharing(monkeypatch):
    from scripts.paper_v4_catalog import build_catalog

    monkeypatch.setenv("FEDHEP_PAPER_DATASETS", "femnist,cifar100")
    monkeypatch.delenv("FEDHEP_INCLUDE_V2", raising=False)
    full = build_catalog("./data", seeds=[42, 123, 7], tracks=[1, 2, 3, 4, 5], fast=False)
    ids = [t["task_id"] for t in full]
    assert len(ids) == len(set(ids))

    by_t = {tr: [t for t in full if t["tier"] == tr] for tr in (1, 2, 3, 4, 5)}
    assert len(by_t[1]) == 2 * 5 * 3              # 2 datasets x 5 regimes x 3 seeds = 30
    assert len(by_t[2]) == (1 + 4 * 4) * 3          # (1 shared q=0 + 16 non-zero) x 3 seeds = 51
    assert len(by_t[3]) == 2 * 3                    # 2 regimes x 3 seeds = 6
    assert len(by_t[4]) == 1 + 2 * 3                # 1 solo hw_profile + 2 regimes x 3 seeds = 7
    assert len(by_t[5]) == 5 * 3                    # 5 regimes x 3 seeds = 15

    # Track 5 shares Track 1B's topo_v4 when Track 1 + cifar100 are enabled
    assert "topo_v4" not in by_t[5][0]["params"]["methods"]

    # Track 5 run standalone includes topo_v4 so it is self-contained
    standalone_t5 = build_catalog("./data", seeds=[42], tracks=[5], fast=False)
    assert standalone_t5[0]["params"]["methods"][0] == "topo_v4"

    # Track 5 when only femnist in Track 1 also includes topo_v4
    monkeypatch.setenv("FEDHEP_PAPER_DATASETS", "femnist")
    t1_fem_plus_t5 = build_catalog("./data", seeds=[42], tracks=[1, 5], fast=False)
    t5_rows = [t for t in t1_fem_plus_t5 if t["tier"] == 5]
    assert t5_rows[0]["params"]["methods"][0] == "topo_v4"


def test_paper_v4_hw_profile_fast_cpu(tmp_path, monkeypatch):
    from scripts.paper_v4_hw_profile import main as hw_main

    out_root = tmp_path / "out_hw"
    monkeypatch.setenv("FEDHEP_OUT_ROOT", str(out_root))
    res = hw_main(device="cpu", fast=True)
    hw_file = out_root / "hw_profile.json"
    assert hw_file.exists()
    data = json.loads(hw_file.read_text())
    assert set(data["b32"].keys()) == {"resnet9", "mobilenetv3"}
    assert "FedHEP v4" in data["b32"]["resnet9"]
    assert "FedHEP v4" in data["b32"]["mobilenetv3"]
    # v4 excludes local head upload -> strictly smaller upload than v2
    assert data["b32"]["mobilenetv3"]["FedHEP v4"]["upload_mb"] < data["b32"]["mobilenetv3"]["FedHEP v2"]["upload_mb"]
    assert res["b32"]["mobilenetv3"]["FedHEP v4"]["latency_ms"] > 0


def test_newton_simplex_matches_lbfgs_pure_and_map():
    import torch.nn.functional as F

    torch.manual_seed(0)
    upd = PyTorchLocalUpdater(device="cpu", in_channels=3, model_name="resnet9", num_classes=100)
    N, C = 128, 100
    mask = torch.zeros(C, dtype=torch.bool)
    mask[:20] = True
    Y = torch.randint(0, 20, (N,))
    Ln = torch.randn(N, C) * 0.4
    Ln[torch.arange(N), Y] += 2.2
    Pn = torch.randn(N, C) * 0.4
    Pn[torch.arange(N), Y] += 1.4
    Rn = torch.randn(N, C) * 0.4
    Rn[torch.arange(N), Y] += 0.9
    Ln = Ln / Ln[:, mask].std()
    Pn = Pn / Pn[:, mask].std()
    Rn = Rn / Rn[:, mask].std()
    mask_row = mask.unsqueeze(0)

    def _lbfgs_ref(parent_on, prior):
        al = torch.zeros(3 if parent_on else 2, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([al], lr=1.0, max_iter=30, tolerance_grad=1e-7, line_search_fn="strong_wolfe")
        pi = None
        if prior is not None:
            pi = (prior if parent_on else torch.stack([prior[0], prior[2]])).clamp(min=1e-6)
            pi = pi / pi.sum()

        def closure():
            opt.zero_grad()
            w = F.softmax(al, dim=0)
            z = (w[0] * Ln + w[1] * Pn + w[2] * Rn) if parent_on else (w[0] * Ln + w[1] * Rn)
            loss = F.cross_entropy(z.masked_fill(~mask_row, -1e9), Y)
            if pi is not None:
                loss = loss + torch.sum(w * (torch.log(w.clamp(min=1e-12)) - torch.log(pi)))
            loss.backward()
            return loss

        opt.step(closure)
        w = F.softmax(al.detach(), dim=0)
        return w if parent_on else torch.stack([w[0], torch.zeros_like(w[0]), w[1]])

    for po, pr in [
        (True, None),
        (False, None),
        (True, torch.tensor([0.2, 0.35, 0.45])),
        (False, torch.tensor([0.2, 0.35, 0.45])),
        (True, torch.tensor([0.0, 0.0, 1.0])),
    ]:
        wn = upd._solve_exact_nll_simplex(Ln, Pn, Rn, Y, mask_row, parent_on=po, prior=pr)
        wl = _lbfgs_ref(po, pr)
        assert torch.isfinite(wn).all()
        assert abs(float(wn.sum().item()) - 1.0) < 1e-4
        assert (wn - wl).abs().max().item() < 1e-2

    # Label-flip Byzantine guard: flipped labels fall completely outside active_mask_row
    Y_flipped = 99 - Y
    w_byz = upd._solve_exact_nll_simplex(Ln, Pn, Rn, Y_flipped, mask_row, parent_on=True, prior=torch.tensor([0.2, 0.3, 0.5]))
    assert torch.isfinite(w_byz).all()
    assert abs(float(w_byz.sum().item()) - 1.0) < 1e-4


def test_root_head_clustering_loo_gate_turns_on_for_clusters():
    from src.data.dataset import FastDataset, ClientDataset

    torch.manual_seed(0)
    cfg = create_personalization_config("topo_v4", "severe", output_dir="/tmp/pytest_v4_loo")
    cfg.num_rounds = 2
    cfg.eval_interval = 2
    cfg.env.dataset = "synthetic"
    cfg.clients.num_clients = 6
    cfg.clients.model_name = "resnet9"
    cfg.clients.local_lr = 0.05
    cfg.clients.local_steps = 1
    cfg.clients.total_local_steps = 1
    cfg.topology.params["num_clusters"] = 3

    _, _, eng = build_baseline_engine(cfg, method_id="topo_v4", device="cpu")

    # Replace synthetic data with 3 clearly separated 2-client label clusters on 3x32x32
    n_per = 32
    imgs_list, labs_list = [], []
    cluster_classes = [(0, 1), (0, 1), (30, 31), (30, 31), (60, 61), (60, 61)]
    for cid, cls_pair in enumerate(cluster_classes):
        g = torch.Generator().manual_seed(100 + cid)
        imgs_list.append(torch.randn(n_per, 3, 32, 32, generator=g))
        labs_list.append(torch.tensor([cls_pair[k % 2] for k in range(n_per)], dtype=torch.long))
    imgs = torch.cat(imgs_list, dim=0)
    labs = torch.cat(labs_list, dim=0)
    fd_tr = FastDataset(TensorDataset(imgs, labs), device="cpu")
    eng.num_classes = 100
    eng.in_channels = 3
    eng.updater = PyTorchLocalUpdater(device="cpu", in_channels=3, model_name="resnet9", num_classes=100)
    w0 = model_to_vector(eng.updater.multihead_model).detach()
    eng.server_weights = w0.clone()
    for cid in range(6):
        eng.clients_state[cid] = ClientState(cid, w0.clone())
    for hid in eng.cluster_heads_state:
        eng.cluster_heads_state[hid] = ClientState(hid, w0.clone())
    eng.train_dataset = fd_tr
    eng.test_dataset = fd_tr
    eng.client_train_datasets = {i: ClientDataset(fd_tr, list(range(i * n_per, (i + 1) * n_per))) for i in range(6)}
    eng.client_test_datasets = eng.client_train_datasets
    eng.client_test_indices_t = {i: torch.arange(i * n_per, (i + 1) * n_per, dtype=torch.long) for i in range(6)}
    eng._init_client_active_masks()

    eng.run_round(1)
    assert hasattr(eng, "parent_gate_gap") and eng.parent_gate_gap > 0.0
    assert eng.config.clients.enable_parent_head is True
    assert len(eng.all_root_head_deltas) == 6
    # Verify root-head slices are small (~25.7K) rather than full 1.72M model
    assert next(iter(eng.all_root_head_deltas.values())).numel() < 30000


def test_mobilenetv3_drop_last_and_bn_momentum_stable():
    from src.core.model import MobileNetV3Small, MultiHeadMobileNetV3Small

    for cls in (MobileNetV3Small, MultiHeadMobileNetV3Small):
        m = cls(in_channels=3, num_classes=100)
        bns = [mod for mod in m.features.modules() if isinstance(mod, torch.nn.BatchNorm2d)]
        assert bns and all(bn.momentum == pytest.approx(0.1) for bn in bns)

    # n=66 has 66 % 32 == 2 trailing batch; drop_last must prevent BN running_var explosion
    ds = Skewed3x32DS(n=66, classes=(1, 4, 9, 17), nc=100, channels=3, hw=32, seed=3)

    cfg_fa = create_personalization_config("fedavg", "moderate", base_defaults={"model_name": "mobilenetv3"})
    upd_fa = PyTorchLocalUpdater(device="cpu", in_channels=3, model_name="mobilenetv3", num_classes=100)
    out_fa = upd_fa.update(ClientState(0, model_to_vector(upd_fa.global_model).clone()), ds, cfg_fa.clients, rng=None, current_lr=0.02)
    assert torch.isfinite(out_fa.weights).all()
    max_rv_fa = max(v.max().item() for k, v in upd_fa.global_model.state_dict().items() if "running_var" in k)
    assert max_rv_fa < 20.0

    cfg_v4 = create_personalization_config("topo_v4", "moderate", base_defaults={"model_name": "mobilenetv3"})
    upd_v4 = PyTorchLocalUpdater(device="cpu", in_channels=3, model_name="mobilenetv3", num_classes=100)
    out_v4 = upd_v4.update(ClientState(0, model_to_vector(upd_v4.multihead_model).clone()), ds, cfg_v4.clients, rng=None, current_lr=0.02)
    assert torch.isfinite(out_v4.weights).all()
    max_rv_v4 = max(v.max().item() for k, v in upd_v4.multihead_model.state_dict().items() if "running_var" in k)
    assert max_rv_v4 < 20.0


def test_inline_cache_collab_skips_cache_features_and_stays_finite(monkeypatch):
    cfg = create_personalization_config("topo_v4", "moderate")
    upd = PyTorchLocalUpdater(device="cpu", in_channels=3, model_name="resnet9", num_classes=100)

    def _forbid(*args, **kwargs):
        raise AssertionError("_cache_features must not be called when hep_inline_cache_collab=True")

    monkeypatch.setattr(upd, "_cache_features", _forbid)
    ds = Skewed3x32DS(n=64, classes=(0, 3, 7, 11), nc=100, channels=3, hw=32, seed=2)
    st = ClientState(0, model_to_vector(upd.multihead_model).clone())
    out = upd.update(st, ds, cfg.clients, rng=None)
    assert torch.isfinite(out.weights).all()
    assert out.head_logit_scales is not None and len(out.head_logit_scales) == 3
    assert abs(sum(out.ensemble_alpha) - 1.0) < 1e-4


def test_ditto_and_fedprox_foreach_proximal_matches_autograd():
    from src.baselines.fedprox_updater import FedProxUpdater
    from src.core.model import vector_to_model

    ds = Skewed3x32DS(n=32, classes=(0, 1, 2, 3), nc=10, channels=3, hw=32, seed=5)
    images, labels = ds.images, ds.labels

    # 1. Verify _apply_proximal_grad step matches exact autograd step on ResNet9
    torch.manual_seed(7)
    upd = PyTorchLocalUpdater(device="cpu", in_channels=3, model_name="resnet9", num_classes=10)
    w0 = model_to_vector(upd.local_model).clone()

    # Reference autograd step
    ref_m = upd.global_model
    vector_to_model(w0.clone(), ref_m)
    anchors = [p.detach().clone() + 0.05 * torch.randn_like(p) for p in ref_m.parameters()]
    ref_m.train()
    opt_ref = torch.optim.SGD(ref_m.parameters(), lr=0.05, momentum=0.9, nesterov=True, weight_decay=1e-4, foreach=True)
    opt_ref.zero_grad(set_to_none=True)
    loss_ce = upd.criterion(ref_m(images), labels)
    pv = torch.nn.utils.parameters_to_vector(ref_m.parameters())
    av = torch.cat([a.reshape(-1) for a in anchors])
    (loss_ce + 0.5 * 0.05 * torch.sum((pv - av) ** 2)).backward()
    opt_ref.step()

    # Foreach step via _apply_proximal_grad
    test_m = upd.local_model
    vector_to_model(w0.clone(), test_m)
    test_m.train()
    opt_t = torch.optim.SGD(test_m.parameters(), lr=0.05, momentum=0.9, nesterov=True, weight_decay=1e-4, foreach=True)
    opt_t.zero_grad(set_to_none=True)
    upd.criterion(test_m(images), labels).backward()
    upd._apply_proximal_grad(list(test_m.parameters()), anchors, 0.05)
    opt_t.step()

    assert torch.allclose(model_to_vector(ref_m), model_to_vector(test_m), atol=1e-5, rtol=1e-5)

    # 2. Smoke Ditto & FedProx updaters end-to-end
    cfg_d = create_personalization_config("ditto", "moderate", base_defaults={"local_steps": 1})
    cfg_d.clients.local_batch_size = 32
    st_d = upd.update(ClientState(0, model_to_vector(upd.global_model).clone()), ds, cfg_d.clients, rng=None)
    assert torch.isfinite(st_d.weights).all() and torch.isfinite(st_d.local_weights).all()

    f_upd = FedProxUpdater(device="cpu", in_channels=3, model_name="resnet9", num_classes=10)
    cfg_f = create_personalization_config("fedprox", "moderate", base_defaults={"local_steps": 1})
    cfg_f.clients.local_batch_size = 32
    st_f = f_upd.update(ClientState(0, model_to_vector(f_upd.global_model).clone()), ds, cfg_f.clients, rng=None)
    assert torch.isfinite(st_f.weights).all()


def test_base_engine_fast_dataset_cache_hits():
    from src.core import base_engine as BE

    BE._FAST_DATASET_CACHE.clear()
    cfg1 = create_personalization_config(
        "fedavg", "moderate",
        base_defaults={"dataset": "cifar100", "train_subset": 64, "test_subset": 32, "num_clients": 2},
        output_dir="/tmp/pytest_ds_cache_1",
    )
    cfg2 = create_personalization_config(
        "ditto", "moderate",
        base_defaults={"dataset": "cifar100", "train_subset": 64, "test_subset": 32, "num_clients": 2},
        output_dir="/tmp/pytest_ds_cache_2",
    )
    _, _, eng1 = build_baseline_engine(cfg1, method_id="fedavg", device="cpu")
    _, _, eng2 = build_baseline_engine(cfg2, method_id="ditto", device="cpu")
    assert eng1.train_dataset is eng2.train_dataset
    assert eng1.test_dataset is eng2.test_dataset
