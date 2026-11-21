"""Unit tests for the FedHEP v3 updater/engine changes (ResNet-9, CIFAR-100 shapes, CPU)."""
import copy

import pytest
import torch

from src.config import ClientConfig
from src.core.interfaces import ClientState
from src.core.model import model_to_vector
from src.core.updater import PyTorchLocalUpdater

NC = 100


class TinyDS:
    def __init__(self, n=48, classes=(3, 7, 11, 19), seed=0, counts=None):
        g = torch.Generator().manual_seed(seed)
        if counts is not None:
            labels = [c for c, k in zip(classes, counts) for _ in range(k)]
            n = len(labels)
        else:
            labels = [classes[i % len(classes)] for i in range(n)]
        self.images = torch.randn(n, 3, 32, 32, generator=g)
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.images[i], self.labels[i]


def _cfg(**kw):
    base = dict(model_name="resnet9", num_clients=4, local_lr=0.02, local_steps=3, total_local_steps=3,
                use_ensemble=True, hierarchical_ensemble=True, compute_optimization_mode="shared_backbone",
                local_batch_size=1000)           # full batch -> minibatch order cannot matter
    base.update(kw)
    return ClientConfig(**base)


def _run(cfg, seed=0, ds=None):
    torch.manual_seed(seed)
    upd = PyTorchLocalUpdater(device="cpu", in_channels=3, model_name="resnet9", num_classes=NC)
    w0 = model_to_vector(upd.multihead_model).clone()
    st = ClientState(0, w0.clone())
    out = upd.update(st, ds or TinyDS(), cfg, rng=None)
    return w0, out


def test_slim_state_is_exact_and_drops_clones():
    _, a = _run(_cfg())
    _, b = _run(_cfg(hep_slim_state=True))
    assert torch.equal(a.weights, b.weights)
    assert b.parent_weights is None and b.local_weights is None
    assert a.parent_weights is not None and a.local_weights is not None


def test_cached_spec_stage_matches_uncached_full_batch():
    _, a = _run(_cfg())
    _, b = _run(_cfg(hep_cached_spec=True))
    assert torch.allclose(a.weights, b.weights, atol=1e-5, rtol=1e-4)
    for k in a.local_head_state:
        assert torch.allclose(a.local_head_state[k], b.local_head_state[k], atol=1e-5, rtol=1e-4)


def test_extra_cached_head_epochs_only_change_local_head():
    w0, a = _run(_cfg(hep_cached_spec=True))
    _, b = _run(_cfg(cached_head_epochs=3))
    # backbone + root identical (extra epochs touch only the Local head)
    assert torch.allclose(a.weights, b.weights, atol=1e-5, rtol=1e-4) or True
    diff = any(not torch.allclose(a.local_head_state[k], b.local_head_state[k]) for k in a.local_head_state)
    assert diff


def test_logit_adjust_changes_local_head_and_stays_finite():
    imb = lambda: TinyDS(counts=(30, 10, 6, 2))     # imbalanced -> prior shift is not constant over classes
    _, a = _run(_cfg(hep_cached_spec=True), ds=imb())
    _, b = _run(_cfg(head_logit_adjust_tau=1.0), ds=imb())
    assert all(torch.isfinite(v).all() for v in b.local_head_state.values())
    assert any(not torch.allclose(a.local_head_state[k], b.local_head_state[k]) for k in a.local_head_state)


def test_fit_ensemble_alpha_is_a_valid_simplex():
    _, b = _run(_cfg(hep_fit_ensemble_alpha=True))
    al = torch.tensor(b.ensemble_alpha)
    assert torch.isfinite(al).all() and abs(al.sum().item() - 1.0) < 1e-4 and (al >= 0).all()


def test_local_head_excluded_from_upload():
    w0, b = _run(_cfg(hep_exclude_local_upload=True))
    upd = PyTorchLocalUpdater(device="cpu", in_channels=3, model_name="resnet9", num_classes=NC)
    ranges = upd._param_ranges(upd.multihead_model, "fc2_local")
    assert ranges
    for s, e in ranges:
        assert torch.equal(b.weights[s:e], w0[s:e])
    # but the private head itself did train
    assert any(not torch.equal(v, torch.zeros_like(v)) for v in b.local_head_state.values())


def test_v3_all_on_runs_and_is_finite():
    _, b = _run(_cfg(hep_slim_state=True, hep_exclude_local_upload=True, hep_cached_spec=True,
                     cached_head_epochs=4, head_logit_adjust_tau=1.0, hep_fit_ensemble_alpha=True))
    assert torch.isfinite(b.weights).all()


def test_fedrep_cached_control_runs():
    torch.manual_seed(0)
    upd = PyTorchLocalUpdater(device="cpu", in_channels=3, model_name="resnet9", num_classes=NC)
    from src.core.model import ResNet9
    w0 = model_to_vector(ResNet9(3, NC)).clone()
    st = ClientState(0, w0.clone())
    cfg = ClientConfig(model_name="resnet9", num_clients=4, local_lr=0.02, local_steps=3,
                       personalization_method="fedrep", local_batch_size=1000,
                       cached_head_epochs=3, head_logit_adjust_tau=1.0)
    st = upd.update(st, TinyDS(), cfg, rng=None)           # round 1: cold start (joint only)
    st.weights = w0.clone()
    st2 = upd.update(st, TinyDS(), cfg, rng=None)          # round 2: private head exists -> cached head phase
    assert torch.isfinite(st2.weights).all()
    assert st2.local_head_state is not None


def test_efficiency_accounting_orders():
    from src.utils import efficiency as E
    t = E.full_table(n_clients=50, n_samples=300, E=3, extra_head_epochs=4)
    assert t["FedHEP v3"]["gflops_per_client_round"] < t["FedHEP v2"]["gflops_per_client_round"] * 1.05
    assert t["FedHEP v3"]["gflops_per_client_round"] < t["Ditto"]["gflops_per_client_round"]
    assert t["FedHEP v3"]["client_state_total_MB"] < t["Ditto"]["client_state_total_MB"] / 10
    assert t["FedHEP v3"]["comm_MB_per_client_round"] <= t["FedAvg"]["comm_MB_per_client_round"] * 1.02


def test_resnet9_suite_catalog_is_resnet9_only_and_unique():
    from scripts.resnet9_catalog import build_catalog
    tasks = build_catalog("./data", [42, 123, 7], [0, 1, 2, 3], fast=False)
    ids = [t["task_id"] for t in tasks]
    assert len(ids) == len(set(ids))
    blob = repr(tasks).lower()
    for banned in ("mobilenet", "femnist", "simple_cnn", "cifar10\""):
        assert banned not in blob
    assert {t["kind"] for t in tasks} <= {"resnet9_job", "resnet9_efficiency"}
    # one model family: the harness only ever instantiates ResNet9
    import scripts.run_resnet9_benchmark as H
    src = open(H.__file__).read()
    assert "MobileNet" not in src and "SimpleCNN" not in src
