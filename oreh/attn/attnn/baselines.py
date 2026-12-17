"""Baselines, fit on train and selected on val: best single feature, logistic regression, BAE, formula.

    python -m attnn.baselines --config cfg.json --data gen --out ckpt
"""
import argparse
import json
import sys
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

from attnn.belief import logit  # noqa: E402
from attnn.config import atomic_write_text, load_config  # noqa: E402
from attnn.dataset import Standardizer, load_rounds, pi_from_weights, sampler_weights  # noqa: E402
from attnn.features import FEATURE_NAMES  # noqa: E402
from attnn.generate import code_version  # noqa: E402
from attnn.metrics import auroc  # noqa: E402

I_COS, I_LOGNORM, I_MAXCOS = (FEATURE_NAMES.index(f) for f in ("cos_med", "log_norm_ratio", "max_cos_other"))


def sample_tokens(R, w, max_tokens: int, rng):
    """Real tokens drawn with replacement, P(token) proportional to its round's sampler weight."""
    mi, ci = np.nonzero(~R.pad)
    tw = w[mi]
    sel = rng.choice(len(mi), min(max_tokens, len(mi)), replace=True, p=tw / tw.sum())
    return mi[sel], ci[sel]


def fit_best_feature(Xtr, ytr, Xva, yva) -> dict:
    """Sign from train AUROC, feature chosen by val AUROC."""
    rows = []
    for f, name in enumerate(FEATURE_NAMES):
        a_tr = auroc(ytr, Xtr[:, f])
        sign = -1.0 if a_tr < 0.5 else 1.0
        rows.append(dict(idx=f, feature=name, sign=sign, train_auroc=a_tr, val_auroc=auroc(yva, sign * Xva[:, f])))
    best = max(rows, key=lambda r: -1.0 if np.isnan(r["val_auroc"]) else r["val_auroc"])
    return dict(best, all=rows)


def fit_logreg(Xtr, ytr, Xva, yva, Cs) -> dict:
    from sklearn.linear_model import LogisticRegression
    rows, best = [], None
    for C in Cs:
        lr = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)
        a = auroc(yva, lr.decision_function(Xva))
        rows.append(dict(C=C, val_auroc=a))
        if best is None or (not np.isnan(a) and a > best["val_auroc"]):
            best = dict(C=C, val_auroc=a, coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))
    return dict(best, all=rows)


def bae_z(X, beta: float = 1.0) -> np.ndarray:
    return -beta * X[..., I_COS]


def formula_z(X, pad) -> np.ndarray:
    """logit of fedhep_plus.detector.probabilities on (1 - cos_med, |log_norm_ratio|, max_cos_other)."""
    from fedhep_plus.detector import probabilities
    z = np.full(pad.shape, np.nan, np.float32)
    E = np.stack([1.0 - X[..., I_COS], np.abs(X[..., I_LOGNORM]), X[..., I_MAXCOS]], -1)
    for m in range(len(pad)):
        n = int((~pad[m]).sum())
        z[m, :n] = logit(probabilities(torch.from_numpy(E[m, :n].astype(np.float32))).numpy()) if n >= 3 else 0.0
    return z


def score_all(spec: dict, X, pad) -> dict:
    """{method: (z [M, N] with NaN at pads, pi for belief or None)} from raw features X."""
    Xs = Standardizer.from_dict(spec["standardizer"]).transform(X, pad)
    bf, lr = spec["best_feature"], spec["logreg"]
    out = {"best_feature": (bf["sign"] * Xs[..., bf["idx"]], None),
           "logreg": (Xs @ np.asarray(lr["coef"], np.float32) + lr["intercept"], spec["pi_train"]),
           "bae": (bae_z(X, spec["bae_beta"]), None),
           "formula": (formula_z(X, pad), None)}
    for z, _ in out.values():
        z[pad] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    tc = cfg.train
    rng = np.random.default_rng(tc.seed)
    version = code_version()
    tr = load_rounds(a.data, ["train"], cfg, version)
    va = load_rounds(a.data, ["val"], cfg, version)
    std = Standardizer().fit(tr.X, tr.pad)
    Xtr, Xva = std.transform(tr.X, tr.pad), std.transform(va.X, va.pad)
    w = sampler_weights(tr.meta, tc.plain_mix)
    mi, ci = sample_tokens(tr, w, tc.logreg_tokens, rng)
    T, yT = Xtr[mi, ci], tr.y[mi, ci].astype(int)
    V, yV = Xva[~va.pad], va.y[~va.pad].astype(int)
    spec = dict(standardizer=std.to_dict(), pi_train=pi_from_weights(w, tr.y, tr.pad), bae_beta=1.0,
                best_feature=fit_best_feature(T, yT, V, yV), logreg=fit_logreg(T, yT, V, yV, tc.logreg_C),
                n_tokens=int(len(mi)), code_version=version)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out / "baselines.json", json.dumps(spec, indent=1))
    print(f"best feature {spec['best_feature']['feature']} (val AUROC {spec['best_feature']['val_auroc']:.4f}) | "
          f"logreg C={spec['logreg']['C']} (val AUROC {spec['logreg']['val_auroc']:.4f})", flush=True)


if __name__ == "__main__":
    main()
