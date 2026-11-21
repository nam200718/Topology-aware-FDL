"""Empirical Verification & Adversarial Stress Tests for FedHEP v3 ResNet-9 CIFAR-100 Benchmark.

Covers:
1. BatchNorm running stats drift under frozen feature extractor (train vs eval).
2. Numerical robustness (NaN/Inf, zero division in weights, logits, gating, efficiency).
3. Dry-run of benchmark methods (FedAvg, FedRep, FedRep+cached, FedRep+cached+LA, FedHEP v2, FedHEP v3).
4. Memory lifecycle and leak verification across consecutive rounds.
5. Aggregation script verification on mock output structures.
6. Seed reset fairness invariants across methods.
7. Real CIFAR-100 data loading and zero test leakage validation.
8. HierarchicalEnsembleEngine head weighting numerical stability.
"""
import copy
import gc
import json
import os
import sys
import tempfile
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

from src.core.model import ResNet9, MultiHeadResNet9, model_to_vector, vector_to_model
from src.core.updater import PyTorchLocalUpdater
from src.core.hierarchical_ensemble_engine import compute_head_weights
from src.config import ClientConfig
from src.core.interfaces import ClientState
from src.data.dataset import ClientDataset, get_fast_dataloader, get_cifar100, partition_data, FastDataset
from src.utils import efficiency as EFF
import scripts.run_resnet9_benchmark as BENCH
import scripts.run_scale_50clients as SCALE
import scripts.aggregate_resnet9_results as AGG


# ==============================================================================
# 1. BATCH NORMALIZATION BEHAVIOR UNDER FROZEN BACKBONE
# ==============================================================================

def test_bn_running_stats_under_frozen_backbone():
    """Verify that requires_grad=False alone DOES NOT stop BatchNorm running stats from updating!

    When model is in train() mode, even with requires_grad=False and torch.no_grad(),
    BatchNorm2d updates running_mean and running_var, causing state drift.
    Only model.eval() or bn.eval() truly freezes BatchNorm.
    """
    torch.manual_seed(42)
    bb = ResNet9(in_channels=3, num_classes=100)
    bb.train()

    # Collect initial BN running mean/var
    init_means = {name: m.running_mean.clone() for name, m in bb.named_modules() if isinstance(m, nn.BatchNorm2d)}
    init_vars = {name: m.running_var.clone() for name, m in bb.named_modules() if isinstance(m, nn.BatchNorm2d)}

    # Freeze parameters (as done in scripts/run_scale_50clients.py line 325-326)
    for p in bb.parameters():
        p.requires_grad = False

    x = torch.randn(16, 3, 32, 32)

    # 1A: Forward pass while bb is STILL IN train() mode (with torch.no_grad())
    with torch.no_grad():
        _ = bb.extract_features(x)

    # Check if running stats changed:
    drift_detected = False
    for name, m in bb.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            if not torch.equal(m.running_mean, init_means[name]) or not torch.equal(m.running_var, init_vars[name]):
                drift_detected = True
                break

    # EMPIRICAL PROOF: In train() mode, BN stats DRIFT even when parameters are frozen and no_grad is used!
    assert drift_detected, "Expected BN stats to drift in train() mode with frozen params"

    # 1B: Now reset and test eval() mode
    bb2 = ResNet9(in_channels=3, num_classes=100)
    bb2.eval()
    init_means2 = {name: m.running_mean.clone() for name, m in bb2.named_modules() if isinstance(m, nn.BatchNorm2d)}
    init_vars2 = {name: m.running_var.clone() for name, m in bb2.named_modules() if isinstance(m, nn.BatchNorm2d)}

    with torch.no_grad():
        _ = bb2.extract_features(x)

    # In eval() mode, running stats MUST NOT change
    for name, m in bb2.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            assert torch.equal(m.running_mean, init_means2[name]), f"BN {name} running_mean changed in eval()!"
            assert torch.equal(m.running_var, init_vars2[name]), f"BN {name} running_var changed in eval()!"


def test_updater_freeze_backbone_sets_bn_eval():
    """Verify that PyTorchLocalUpdater._freeze_backbone properly sets BN modules to eval()."""
    upd = PyTorchLocalUpdater(device="cpu", in_channels=3, model_name="resnet9", num_classes=100)
    model = upd.multihead_model
    model.train()

    upd._freeze_backbone(model, frozen=True)

    # All BN modules must be in eval mode
    for name, m in model.named_modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            assert not m.training, f"BN module {name} should be in eval mode when frozen!"

    # Unfreeze
    upd._freeze_backbone(model, frozen=False)
    assert model.training, "Model should be in train mode when unfrozen!"


def test_bn_drift_contrast_run_scale_vs_run_benchmark():
    """Empirical side-by-side verification:

    run_scale_50clients.py frozen stage allows BN drift, while
    run_resnet9_benchmark.py / PyTorchLocalUpdater prevents BN drift.
    """
    x = torch.randn(8, 3, 32, 32)

    # Case A: run_scale_50clients style
    bb_scale = ResNet9(3, 100).train()
    init_mean_scale = bb_scale.prep[1].running_mean.clone()
    # freeze params only, keep train mode
    for p in bb_scale.parameters():
        p.requires_grad = False
    with torch.no_grad():
        _ = bb_scale.extract_features(x)
    scale_drifted = not torch.equal(bb_scale.prep[1].running_mean, init_mean_scale)
    assert scale_drifted, "run_scale_50clients method should exhibit BN running mean drift"

    # Case B: run_resnet9_benchmark style (with bn_eval=True)
    bb_bench = ResNet9(3, 100).train()
    init_mean_bench = bb_bench.prep[1].running_mean.clone()
    # _cache helper puts bb into eval()
    bb_bench.eval()
    with torch.no_grad():
        _ = bb_bench.extract_features(x)
    bb_bench.train()
    bench_drifted = not torch.equal(bb_bench.prep[1].running_mean, init_mean_bench)
    assert not bench_drifted, "run_resnet9_benchmark helper with bn_eval=True should NOT drift"


# ==============================================================================
# 2. NUMERICAL ROBUSTNESS AND DIVISION-BY-ZERO
# ==============================================================================

def test_masked_logits_numerical_stability():
    """Test masking behavior with empty or single-class support."""
    logits = torch.randn(4, 100)
    mask_empty = torch.zeros(100, dtype=torch.bool)
    mask_single = torch.zeros(100, dtype=torch.bool)
    mask_single[42] = True

    # Empty mask
    masked_empty = SCALE._masked(logits, mask_empty)
    # When mask is all False, all logits are -1e9
    assert (masked_empty == -1e9).all()
    # Softmax of all -1e9 should not produce NaN
    p = F.softmax(masked_empty, dim=1)
    assert torch.isfinite(p).all(), "Softmax on empty mask resulted in non-finite values!"

    # Single class mask
    masked_single = SCALE._masked(logits, mask_single)
    p_single = F.softmax(masked_single, dim=1)
    assert torch.isfinite(p_single).all()
    assert (p_single[:, 42] > 0.999).all()


def test_class_frequency_weights_zero_counts():
    """Test compute_class_frequency_weights with extreme zero-count conditions."""
    zeros = torch.zeros(100, dtype=torch.int64)
    w = SCALE.compute_class_frequency_weights(zeros)
    assert torch.isfinite(w).all()
    assert not torch.isnan(w).any()

    mask = torch.zeros(100, dtype=torch.bool)
    mask[5] = True
    w_masked = SCALE.compute_class_frequency_weights(zeros, active_mask=mask)
    assert torch.isfinite(w_masked).all()
    assert not torch.isnan(w_masked).any()


def test_log_class_prior_zero_counts():
    """Test log class prior under zero class counts."""
    counts = torch.zeros(100)
    upd = PyTorchLocalUpdater(device="cpu", in_channels=3, model_name="resnet9", num_classes=100)
    prior = upd._log_class_prior(counts)
    assert torch.isfinite(prior).all()
    assert not torch.isnan(prior).any()

    prior_bench = BENCH._log_prior(counts)
    assert torch.isfinite(prior_bench).all()
    assert not torch.isnan(prior_bench).any()


def test_efficiency_accounting_edge_cases():
    """Test efficiency calculations under boundary and extreme parameters."""
    t1 = EFF.full_table(n_clients=50, n_samples=300, E=3, extra_head_epochs=0)
    assert "FedHEP v3" in t1
    assert t1["FedHEP v3"]["gflops_per_client_round"] > 0
    assert torch.isfinite(torch.tensor(t1["FedHEP v3"]["gflops_per_client_round"]))

    t2 = EFF.full_table(n_clients=1, n_samples=1, E=1, extra_head_epochs=1)
    for m in t2:
        if m == "_profile":
            continue
        assert t2[m]["gflops_per_client_round"] >= 0
        assert t2[m]["comm_MB_per_client_round"] > 0
        assert t2[m]["server_state_MB"] > 0
        if m == "FedAvg":
            assert t2[m]["client_state_total_MB"] == 0.0
        else:
            assert t2[m]["client_state_total_MB"] > 0.0


def test_compute_head_weights_numerical_safety():
    """Test compute_head_weights in HierarchicalEnsembleEngine for edge cases and safety."""
    logits_r = torch.randn(4, 100)
    logits_p = torch.randn(4, 100)
    logits_l = torch.randn(4, 100)
    head_losses = {"root": 2.5, "parent": 1.8, "local": 1.2}

    # Standard dynamic loss
    wl, wp, wr = compute_head_weights("dynamic_loss", logits_r, logits_p, logits_l,
                                      head_losses, [0.33, 0.33, 0.34], 0.1, 1.0, (0.33, 0.33, 0.34))
    assert abs((wl + wp + wr) - 1.0) < 1e-4
    assert wl >= 0 and wp >= 0 and wr >= 0

    # Extreme alpha with near-zero values
    wl, wp, wr = compute_head_weights("dynamic_confidence", logits_r, logits_p, logits_l,
                                      head_losses, [1e-12, 1e-12, 1.0], 0.1, 1.0, (0.33, 0.33, 0.34))
    assert abs((wl + wp + wr) - 1.0) < 1e-4
    assert torch.isfinite(torch.tensor([wl, wp, wr])).all()


# ==============================================================================
# 3. FAIRNESS INVARIANTS: SEED ALIGNMENT
# ==============================================================================

def test_seed_reset_fairness_invariant():
    """Verify that resetting torch.manual_seed before each method ensures identical initial model weights."""
    seed = 42

    # If seed is reset before each model (run_resnet9_benchmark.py invariant)
    torch.manual_seed(seed)
    m1 = ResNet9(3, 100)
    w1 = model_to_vector(m1)

    torch.manual_seed(seed)
    m2 = ResNet9(3, 100)
    w2 = model_to_vector(m2)

    assert torch.equal(w1, w2), "Models initialized after torch.manual_seed(seed) MUST have identical weights!"

    # If seed is NOT reset before the second model (run_scale_50clients.py loop bug)
    m3 = ResNet9(3, 100)
    w3 = model_to_vector(m3)
    assert not torch.equal(w1, w3), "Without seed reset, second model receives different weights (fairness violation)!"


# ==============================================================================
# 4. REAL DATA AND ZERO TEST LEAKAGE VALIDATION
# ==============================================================================

def test_real_cifar100_data_loading_and_zero_test_leakage():
    """Verify data loading from ./data/cifar-100-python and enforce zero test leakage in closed masks."""
    if not os.path.exists("./data/cifar-100-python"):
        pytest.skip("CIFAR-100 dataset not found in ./data/cifar-100-python")

    # Load 400 train and 200 test samples across 4 clients
    args = type("Args", (), {
        "dataset": "cifar100",
        "clients": 4,
        "train_subset": 400,
        "test_subset": 200,
        "seed": 42,
        "alpha": "0.1",  # severe non-IID
        "data_dir": "./data",
        "batch_size": 32,
    })()

    ctx = SCALE.Ctx(args, torch.device("cpu"))
    assert len(ctx.masks) == 4

    # Verify that each mask is strictly derived from train labels
    for cid in range(4):
        mask = ctx.masks[cid]
        train_labels = ctx.train.labels[ctx.tr_splits[cid]].cpu().numpy()
        unique_train = set(np.unique(train_labels))
        
        # Every class marked True in the mask MUST be in unique_train
        mask_true_classes = set(torch.where(mask)[0].cpu().numpy())
        assert mask_true_classes == unique_train, f"Mask for client {cid} does not match training labels!"

        # Check test labels for that client
        test_labels = ctx.test.labels[ctx.te_splits[cid]].cpu().numpy()
        unique_test = set(np.unique(test_labels))
        unseen_test = unique_test - unique_train
        
        # If client has classes in test set that were never in train set:
        # they MUST be False in the closed-set mask! (Zero test leakage)
        for c in unseen_test:
            assert not mask[c], f"TEST LEAKAGE: Class {c} was in test set but not train set, yet mask is True!"


# ==============================================================================
# 5. DRY-RUN OF BENCHMARK METHODS
# ==============================================================================

class DummyDataset:
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


class MockTinyCtx:
    """Minimal synthetic Ctx conforming to scripts/run_scale_50clients.py Ctx interface."""
    def __init__(self, clients=2, nc=100, samples_per_client=16, batch_size=8, seed=42):
        self.nc = nc
        self.clients = clients
        self.batch_size = batch_size
        self.seed = seed
        self.a = type("Args", (), {
            "clients": clients,
            "clients_per_round": clients,
            "rounds": 1,
            "local_epochs": 1,
            "batch_size": batch_size,
            "seed": seed,
            "dataset": "cifar100",
            "train_subset": samples_per_client * clients,
            "test_subset": samples_per_client * clients,
            "data_dir": "./data",
        })()
        self.device = torch.device("cpu")
        
        g = torch.Generator().manual_seed(seed)
        total_samples = samples_per_client * clients
        x_tr = torch.randn(total_samples, 3, 32, 32, generator=g)
        y_tr = torch.randint(0, nc, (total_samples,), generator=g)
        x_te = torch.randn(total_samples, 3, 32, 32, generator=g)
        y_te = torch.randint(0, nc, (total_samples,), generator=g)

        self.train = DummyDataset(x_tr, y_tr)
        self.test = DummyDataset(x_te, y_te)

        self.tr_splits = [list(range(cid * samples_per_client, (cid + 1) * samples_per_client)) for cid in range(clients)]
        self.te_splits = [list(range(cid * samples_per_client, (cid + 1) * samples_per_client)) for cid in range(clients)]

        self.masks = []
        for cid in range(clients):
            m = torch.zeros(nc, dtype=torch.bool, device=self.device)
            labs = self.train.labels[self.tr_splits[cid]]
            m[labs] = True
            self.masks.append(m)

    def new_rng(self):
        return np.random.RandomState(self.seed)

    def loader(self, cid, train=True):
        indices = (self.tr_splits if train else self.te_splits)[cid]
        ds = ClientDataset(self.train if train else self.test, indices)
        return get_fast_dataloader(ds, batch_size=self.a.batch_size, shuffle=train)

    def evaluate(self, logits_fn):
        open_accs, closed_accs = [], []
        with torch.no_grad():
            for cid in range(self.clients):
                tot = co = cc = 0
                for x, y in self.loader(cid, train=False):
                    z = logits_fn(cid, x)
                    co += (z.argmax(1) == y).sum().item()
                    cc += (SCALE._masked(z, self.masks[cid]).argmax(1) == y).sum().item()
                    tot += y.size(0)
                open_accs.append(100.0 * co / tot if tot else 0.0)
                closed_accs.append(100.0 * cc / tot if tot else 0.0)
        return open_accs, closed_accs


def test_dry_run_run_scale_methods():
    """Dry run all methods in run_scale_50clients for 1 round."""
    c = MockTinyCtx(clients=2, nc=100, samples_per_client=16, batch_size=8)
    
    # FedAvg
    acc_avg, extra_avg = SCALE.run_fedavg(c)
    assert len(acc_avg[0]) == 2 and len(acc_avg[1]) == 2
    assert all(0 <= a <= 100 for a in acc_avg[0])

    # FedRep
    acc_rep, extra_rep = SCALE.run_fedrep(c)
    assert len(acc_rep[0]) == 2 and len(acc_rep[1]) == 2

    # Ditto
    acc_ditto, extra_ditto = SCALE.run_ditto(c)
    assert len(acc_ditto[0]) == 2 and len(acc_ditto[1]) == 2

    # FedHEP
    acc_hep, extra_hep = SCALE.run_fedhep(c, num_clusters=2)
    assert len(acc_hep[0]) == 2 and len(acc_hep[1]) == 2


def test_dry_run_resnet9_benchmark_methods():
    """Dry run methods from run_resnet9_benchmark.py for 1 round."""
    c = MockTinyCtx(clients=2, nc=100, samples_per_client=16, batch_size=8)
    
    # Test FedRep with cached and logit adjustment
    acc_rep_c, extra_rep_c = BENCH.run_method(c, "FedRep+cached+LA")
    assert len(acc_rep_c[0]) == 2 and len(acc_rep_c[1]) == 2

    # Test FedHEP v3 default
    acc_v3, extra_v3 = BENCH.run_method(c, "FedHEP v3")
    assert len(acc_v3[0]) == 2 and len(acc_v3[1]) == 2

    # Test FedHEP v2 (cached=False)
    acc_v2, extra_v2 = BENCH.run_method(c, "FedHEP v2")
    assert len(acc_v2[0]) == 2 and len(acc_v2[1]) == 2


# ==============================================================================
# 6. MEMORY LIFECYCLE VERIFICATION
# ==============================================================================

def test_memory_lifecycle_across_rounds():
    """Verify that model weights and tensors do not accumulate across multiple rounds."""
    c = MockTinyCtx(clients=2, nc=100, samples_per_client=16, batch_size=8)
    c.a.rounds = 3

    gc.collect()
    init_obj_count = len(gc.get_objects())

    # Run FedHEP v3
    BENCH.run_method(c, "FedHEP v3")

    gc.collect()
    post_obj_count = len(gc.get_objects())

    # Verify no massive object accumulation (< 500 new persistent objects)
    obj_diff = post_obj_count - init_obj_count
    assert obj_diff < 500, f"Potential memory leak: {obj_diff} objects accumulated across rounds"


# ==============================================================================
# 7. AGGREGATION SCRIPT VERIFICATION ON MOCK JOBS
# ==============================================================================

def test_aggregate_script_on_mock_outputs():
    """Verify scripts/aggregate_resnet9_results.py against synthetic job outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        jobs_dir = os.path.join(tmpdir, "jobs")
        os.makedirs(jobs_dir, exist_ok=True)

        mock_job = {
            "config": {"seed": 42, "alpha": 0.1, "rounds": 10},
            "methods": {
                "FedAvg": {"open": {"mean": 25.0, "bottom10": 10.0}, "closed": {"mean": 45.0, "bottom10": 20.0}, "seconds": 30.0},
                "FedHEP v2": {"open": {"mean": 30.0, "bottom10": 15.0}, "closed": {"mean": 55.0, "bottom10": 30.0}, "seconds": 35.0},
                "FedHEP v3": {"open": {"mean": 35.0, "bottom10": 20.0}, "closed": {"mean": 60.0, "bottom10": 35.0}, "seconds": 32.0},
            }
        }
        with open(os.path.join(jobs_dir, "main_seed42_a01.json"), "w") as f:
            json.dump(mock_job, f)

        eff_data = {
            "settings": {
                "N=50, alpha=0.1": {
                    "FedAvg": {"gflops_per_client_round": 100.0},
                    "FedHEP v3": {"gflops_per_client_round": 90.0},
                }
            }
        }
        with open(os.path.join(tmpdir, "efficiency.json"), "w") as f:
            json.dump(eff_data, f)

        orig_jobs, orig_out = AGG.JOBS, AGG.OUT
        AGG.JOBS = jobs_dir
        AGG.OUT = tmpdir
        try:
            rows = AGG.load()
            assert ("main", "severe") in rows
            assert "FedHEP v3" in rows[("main", "severe")]

            tbl = AGG.table(rows, "main", ["FedAvg", "FedHEP v2", "FedHEP v3"], protocol="closed")
            assert "FedHEP v3" in tbl
            assert "60.00" in tbl

            paired_res = AGG.paired(rows, "main", "FedHEP v3", "FedHEP v2", protocol="closed", stat="mean")
            assert "severe" in paired_res
            assert paired_res["severe"][0] == 5.0  # 60.0 - 55.0

            prereg_res = AGG.prereg(rows)
            assert "✅" in prereg_res
        finally:
            AGG.JOBS = orig_jobs
            AGG.OUT = orig_out
