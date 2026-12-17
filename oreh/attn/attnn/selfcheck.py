"""Fast CPU checks of the invariants in plan section 6. No MNIST, no training.

    python -m attnn.selfcheck
"""
import sys
import tempfile
import traceback
from pathlib import Path

# Packages live in oreh/<group>/<package>: oreh/duo_status_defense/fedhep_plus and
# oreh/attn/attnn. Both group folders go on sys.path so each imports the other top-level.
OREH = Path(__file__).resolve().parents[2]
ROOT = OREH.parent
PKG_DIRS = (OREH / "duo_status_defense", OREH / "attn")
for _p in (str(ROOT), *map(str, PKG_DIRS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from attnn import belief, config, metrics  # noqa: E402
from attnn.features import FEATURE_NAMES, median0, round_features  # noqa: E402
from attnn.fl import get_flat, layer_slices, local_update, make_model  # noqa: E402
from attnn.model import MLP, AttNN, DeepSet, count_params  # noqa: E402
from attnn.train import loss_fn  # noqa: E402

F = len(FEATURE_NAMES)


def check_permutation_equivariance():
    torch.manual_seed(0)
    x, pad, perm = torch.randn(3, 7, F), torch.zeros(3, 7, dtype=torch.bool), torch.randperm(7)
    for model in (AttNN().eval(), DeepSet().eval(), MLP().eval()):
        with torch.no_grad():
            z, tl = model(x, pad)
            zp, tlp = model(x[:, perm], pad)
        assert torch.allclose(z[:, perm], zp, atol=1e-5) and torch.allclose(tl[:, perm], tlp, atol=1e-5)


def check_padding_invariance():
    torch.manual_seed(1)
    x = torch.randn(1, 5, F)
    xp = torch.cat([x, 100 * torch.randn(1, 3, F)], 1)
    pad = torch.tensor([[False] * 5 + [True] * 3])
    other = torch.randn(1, 8, F)
    for model in (AttNN().eval(), DeepSet().eval(), MLP().eval()):
        for grad in (False, True):
            with torch.set_grad_enabled(grad):
                z, tl = model(x, torch.zeros(1, 5, dtype=torch.bool))
                zp, tlp = model(torch.cat([xp, other]), torch.cat([pad, torch.zeros(1, 8, dtype=torch.bool)]))
            assert torch.allclose(z, zp[:1, :5], atol=1e-5), (type(model).__name__, grad)
            assert torch.allclose(tl, tlp[:1, :5], atol=1e-5)


def check_param_count():
    k = count_params(AttNN())
    assert 15_000 <= k <= 25_000, k


def check_n_attackers():
    want = {(0.1, 15): 2, (0.3, 15): 5, (0.5, 15): 8, (0.1, 10): 1, (0.0, 10): 0, (0.9, 10): 8, (0.01, 10): 1}
    got = {key: config.n_attackers(*key) for key in want}
    assert got == want, got


def check_virtual_run_counts():
    from attnn.generate import virtual_runs
    cfg = config.full()
    assert len(virtual_runs(cfg, "train")) == 65 and len(virtual_runs(cfg, "test")) == 81


def check_features():
    layers = layer_slices(make_model())
    D = layers[-1][2]
    assert D == 80_202 and [s[0] for s in layers] == ["conv1", "conv2", "fc1", "fc2"], (D, layers)
    torch.manual_seed(2)
    for n in (2, 5, 8):
        U = torch.randn(n, D) * 1e-2
        U[0] = 0.0
        for g_prev in (None, torch.randn(D)):
            f = round_features(U, layers, g_prev)
            assert f.shape == (n, F) and f.dtype == torch.float32 and bool(torch.isfinite(f).all()), (n, f)
    f = round_features(torch.zeros(4, D), layers, None)
    assert bool(torch.isfinite(f).all())


def check_median0():
    x = torch.tensor([[1.0, 4.0], [2.0, 3.0], [3.0, 2.0], [10.0, 1.0]])
    assert torch.allclose(median0(x), torch.tensor([2.5, 2.5]))
    assert float(median0(torch.tensor([3.0, 1.0, 2.0]))) == 2.0


def check_masked_loss():
    torch.manual_seed(3)
    z, tl = torch.randn(2, 5), torch.randn(2, 5, 9)
    y, typ = torch.randint(0, 2, (2, 5)), torch.randint(0, 9, (2, 5))
    pad = torch.tensor([[False] * 5, [False] * 3 + [True] * 2])
    typ[pad] = -100
    wc = torch.rand(9) + 0.5
    a = loss_fn(z, tl, y, typ, pad, wc, 0.5)[0]
    z2, tl2, y2 = z.clone(), tl.clone(), y.clone()
    z2[pad], tl2[pad], y2[pad] = 1e3, float("nan"), 1
    b = loss_fn(z2, tl2, y2, typ, pad, wc, 0.5)[0]
    assert torch.isfinite(b) and torch.allclose(a, b)
    real = ~pad
    bce = torch.nn.functional.binary_cross_entropy_with_logits(z[real], y[real].float(), reduction="sum") / real.sum()
    assert torch.allclose(loss_fn(z, tl, y, typ, pad, wc, 0.0)[0], bce)


def check_belief():
    z = np.array([[1.0, -1.0], [2.0, 0.0], [3.0, 1.0]])
    l = belief.accumulate(z, 0.5)
    assert np.allclose(l, [[1, -1], [3, -1], [6, 0]])
    assert np.allclose(belief.accumulate(z, 0.25)[-1], np.cumsum(z, 0)[-1] + 3 * np.log(3))
    r = belief.rounds_to_detect(l, 2.5)
    assert r[0] == 2 and np.isinf(r[1])
    h = [np.arange(100.0)[:, None] * np.ones((1, 40)) + np.arange(40.0)[None], np.zeros((50, 3))]
    tau = belief.calibrate_tau(h, 0.05)
    assert tau.shape == (100,)
    for t in (0, 60):
        vals = np.concatenate([a[t] for a in h if a.shape[0] > t])
        assert (vals > tau[t]).mean() <= 0.05
    assert np.array_equal(belief.rounds_to_detect(np.array([[0.0], [5.0]]), np.array([1.0, 10.0])), [np.inf])


def check_metrics():
    assert np.isnan(metrics.auroc([1, 1, 1], [0.1, 0.2, 0.3]))
    assert np.isnan(metrics.auroc([0, 0], [0.1, 0.2]))
    assert metrics.auroc([0, 1], [0.1, 0.9]) == 1.0
    assert np.isnan(metrics.tpr_at_fpr([0, 0], [0.1, 0.2], 0.05))


def check_atomic_save():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.npz"
        a = np.arange(6, dtype=np.float32).reshape(2, 3)
        config.atomic_savez(p, tag="s0.", a=a, meta=np.array('{"k": 1}'))
        assert sorted(f.name for f in Path(d).iterdir()) == ["x.npz"]
        with np.load(p) as z:
            assert np.array_equal(z["a"], a) and str(z["meta"]) == '{"k": 1}'
        (Path(d) / "y.npz.s0.tmp").write_bytes(b"junk")
        assert config.clean_tmp(d, "s0.") == 1 and not (Path(d) / "y.npz.s0.tmp").exists()
        cfg = config.smoke()
        assert config.Config.from_json(cfg.to_json()).gen_key() == cfg.gen_key()


def check_local_update_does_not_alias():
    """local_update must leave w untouched and return a non-zero delta (set_flat copies, never views)."""
    torch.manual_seed(0)
    model = make_model()
    w = get_flat(model)
    w0 = w.clone()
    X, y = torch.randn(64, 1, 28, 28), torch.randint(0, 10, (64,))
    gc = config.smoke().gen
    for mode in ("honest", "label_flip", "gradient_ascent"):
        d = local_update(model, w, X, y, mode=mode, cfg=gc, rng=np.random.default_rng(0))
        assert torch.equal(w, w0), f"{mode}: w was modified in place"
        assert float(d.norm()) > 0, f"{mode}: zero delta"
    d1 = local_update(model, w, X, y, mode="honest", cfg=gc, rng=np.random.default_rng(0))
    d2 = local_update(model, w, X, y, mode="honest", cfg=gc, rng=np.random.default_rng(0))
    assert torch.allclose(d1, d2), "same rng and w must give the same delta"


def main():
    checks = [(k, v) for k, v in globals().items() if k.startswith("check_")]
    failed = 0
    for name, fn in checks:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}\n{traceback.format_exc()}")
    print(f"{len(checks) - failed}/{len(checks)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
