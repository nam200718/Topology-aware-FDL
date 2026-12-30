"""Evaluate every method on test (thresholds, tau and calibration from val); write tables and plots.

    python -m attnn.evaluate --config cfg.json --data gen --ckpt ckpt --out eval --device cuda:0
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
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from attnn.baselines import score_all  # noqa: E402
from attnn.belief import accumulate, calibrate_tau, rounds_to_detect, tau_at  # noqa: E402
from attnn.config import ATTACKS, COLLUDING, atomic_write_text, load_config  # noqa: E402
from attnn.dataset import Standardizer, load_rounds  # noqa: E402
from attnn.features import FEATURE_NAMES  # noqa: E402
from attnn.fl import strict_fp32  # noqa: E402
from attnn.generate import code_version  # noqa: E402
from attnn.metrics import auroc, confusion, ece, threshold_at_fpr, tpr_at_fpr  # noqa: E402
from attnn.model import NEURAL  # noqa: E402
from attnn.train import load_checkpoint, predict  # noqa: E402

EP_COLS = ["episode", "kind", "n", "partition", "seed", "attack", "q", "k", "rho"]
GROUPS = ["attack", "q", "partition", "n", "kind", "rho_bin"]
RHO_BINS = [0.0, 0.1, 0.2, 0.35, 1.0]


def all_scores(ckpt_dir: Path, R_val, R_test, device, version: str = None, transfer: bool = False):
    """{method: dict(val, test, pi)} and AttNN type logits on test. Checkpoints written by other
    generation code are skipped: their standardizer and pi_train do not match this data.
    transfer=True scores frozen checkpoints from another dataset (e.g. MNIST -> CIFAR-10): only the
    feature definition must match; the model, standardizer and pi_train stay as trained."""
    methods, type_logits = {}, None
    for name in NEURAL:
        path = ckpt_dir / f"ckpt_{name}.pt"
        if not path.exists():
            continue
        model, ck = load_checkpoint(path, device)
        if transfer:
            if list(ck.get("feature_names", [])) != list(FEATURE_NAMES):
                print(f"skip {path.name}: feature set differs from this code", flush=True)
                continue
            print(f"transfer: {path.name} trained on {ck['config']['gen'].get('dataset', 'mnist')}", flush=True)
        elif version is not None and ck.get("code_version") != version:
            print(f"skip {path.name}: code_version {ck.get('code_version')} != {version}", flush=True)
            continue
        std = Standardizer.from_dict(ck["standardizer"])
        zv, _ = predict(model, std.transform(R_val.X, R_val.pad), R_val.pad, device)
        zt, tl = predict(model, std.transform(R_test.X, R_test.pad), R_test.pad, device)
        methods[name] = dict(val=zv, test=zt, pi=ck["pi_train"])
        if name == "attnn":
            type_logits = tl
    spec_path = ckpt_dir / "baselines.json"
    if spec_path.exists():
        spec = json.loads(spec_path.read_text())
        sv, st = score_all(spec, R_val.X, R_val.pad), score_all(spec, R_test.X, R_test.pad)
        for name in sv:
            methods[name] = dict(val=sv[name][0], test=st[name][0], pi=sv[name][1])
    return methods, type_logits


def token_table(R, methods, split):
    """One row per real token (episode, t, client), in round-major order."""
    mi, ci = np.nonzero(~R.pad)
    tok = R.meta.iloc[mi][EP_COLS + ["t"]].reset_index(drop=True)
    tok["client"], tok["y"], tok["type"] = ci, R.y[mi, ci].astype(int), R.typ[mi, ci]
    tok["rho_bin"] = pd.cut(tok["rho"], RHO_BINS).astype(str).where(tok["attack"].isin(COLLUDING))
    # q=0.5 first: an n=15 round at q=0.5 is a majority attack and must not pull down the "n15" (unseen n) row
    tok["stress"] = np.where(np.isclose(tok["q"], 0.5), "q0.5", np.where(tok["n"] == 15, "n15", "main"))
    for m, d in methods.items():
        tok[f"z_{m}"] = d[split][mi, ci]
    return tok, mi, ci


def round_auroc(tok, col):
    """AUROC inside each round (episode, t) via rank sums; NaN for one-class rounds."""
    key = ["episode", "t"]
    r = tok.groupby(key)[col].rank(method="average")
    g = pd.DataFrame({"episode": tok["episode"], "t": tok["t"], "pos": tok["y"], "rp": r * tok["y"]})
    a = g.groupby(key).agg(P=("pos", "sum"), cnt=("pos", "size"), rs=("rp", "sum"))
    Nn = a["cnt"] - a["P"]
    return ((a["rs"] - a["P"] * (a["P"] + 1) / 2) / (a["P"] * Nn)).where((a["P"] > 0) & (Nn > 0))


def disc_metrics(tok, methods, thr, fprs, thr_clean=None):
    rows = []
    for m in methods:
        col = f"z_{m}"
        ra = round_auroc(tok, col).rename("ra").reset_index()
        t2 = tok.merge(ra, on=["episode", "t"], how="left")
        subsets = [("stress", s, t2[t2["stress"] == s]) for s in ("main", "n15", "q0.5")]
        main = t2[t2["stress"] == "main"]
        subsets += [(gb, key, g) for gb in GROUPS for key, g in main.groupby(gb)]
        for gb, key, g in subsets:
            if not len(g):
                continue
            y, s = g["y"].values, g[col].values
            rnd = g.drop_duplicates(["episode", "t"])["ra"]
            row = dict(method=m, group_by=gb, group=str(key), n_tok=len(g), n_pos=int(y.sum()),
                       auroc=auroc(y, s), auroc_round_mean=float(rnd.mean()) if rnd.notna().any() else np.nan)
            for f in fprs:
                row[f"tpr{f * 100:g}_in"] = tpr_at_fpr(y, s, f)
                row[f"tpr{f * 100:g}_val"] = float(np.mean(s[y == 1] > thr[m][f])) if y.any() else np.nan
                if thr_clean is not None:
                    row[f"tpr{f * 100:g}_clean"] = float(np.mean(s[y == 1] > thr_clean[m][f])) if y.any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def belief_tables(R, tok, methods, split, taus):
    """Per (method, episode, client) final belief and rounds-to-detect; writes l_<method> into tok."""
    start = np.concatenate([[0], np.cumsum((~R.pad).sum(1))[:-1]])
    rows = []
    for m, d in methods.items():
        lcol = np.full(len(tok), np.nan)
        for ep, g in R.meta.groupby("episode"):
            idx = g.index.values
            n = int(g["n"].iloc[0])
            l = accumulate(d[split][idx, :n], d["pi"])
            lcol[start[idx][:, None] + np.arange(n)] = l
            rtd = rounds_to_detect(l, taus[m])
            y = R.y[idx[0], :n]
            e = g.iloc[0]
            for c in range(n):
                rows.append(dict(method=m, episode=ep, client=c, is_mal=int(y[c]), kind=e["kind"], n=n,
                                 partition=e["partition"], attack=e["attack"], q=e["q"], R_eff=len(idx),
                                 final_l=float(l[-1, c]), rtd=float(rtd[c])))
        tok[f"l_{m}"] = lcol
    bel = pd.DataFrame(rows)
    mal = bel[bel["is_mal"] == 1]
    summ = mal.groupby(["method", "attack", "q"]).agg(
        n_mal=("rtd", "size"), by5=("rtd", lambda x: float((x <= 5).mean())),
        by10=("rtd", lambda x: float((x <= 10).mean())),
        byR=("rtd", lambda x: float(np.isfinite(x).mean())),
        rtd_median=("rtd", lambda x: float(np.median(x)))).reset_index()
    fa = []
    for m in methods:
        h = tok[tok["y"] == 0]
        tau_t = tau_at(taus[m], int(h["t"].max()) + 1)[:, 0]
        fa.append(h.assign(alarm=h[f"l_{m}"].values > tau_t[h["t"].values]).groupby("t")["alarm"]
                  .mean().rename("honest_alarm").reset_index().assign(method=m))
    fa = pd.concat(fa)
    honest_ever = bel[bel["is_mal"] == 0].groupby("method")["rtd"].apply(lambda x: float(np.isfinite(x).mean()))
    summ = summ.merge(honest_ever.rename("honest_ever_alarm").reset_index(), on="method", how="left")
    curves = pd.concat([tok.groupby(["attack", "q", "y", "t"])[f"l_{m}"].mean().rename("mean_l").reset_index()
                        .assign(method=m) for m in methods])
    return bel, summ, fa, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--code-version", default=None, help="score data and checkpoints of this code version")
    ap.add_argument("--transfer", action="store_true",
                    help="--ckpt holds frozen models trained on another dataset; thresholds still come from this val")
    a = ap.parse_args()
    strict_fp32()
    cfg = load_config(a.config)
    ec = cfg.eval
    dev = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    version = a.code_version or code_version()
    va = load_rounds(a.data, ["val"], cfg, version)
    te = load_rounds(a.data, ["test"], cfg, version)
    methods, type_logits = all_scores(Path(a.ckpt), va, te, dev, version, a.transfer)
    if not methods:
        raise FileNotFoundError(f"no checkpoints or baselines.json in {a.ckpt}")

    vtok, _, _ = token_table(va, methods, "val")
    thr = {m: {f: threshold_at_fpr(vtok.loc[vtok["y"] == 0, f"z_{m}"], f) for f in ec.fprs} for m in methods}
    # case-1 fix: threshold from honest clients of CLEAN val rounds (q=0). Honest scores of a set model shift up
    # when nobody attacks, so a threshold from mostly-attacked rounds under-controls FPR on clean rounds.
    vclean = vtok[(vtok["y"] == 0) & (vtok["q"] == 0)]
    thr_clean = {m: {f: threshold_at_fpr(vclean[f"z_{m}"], f) for f in ec.fprs} for m in methods}
    taus = {}
    for m, d in methods.items():
        honest = []
        for _, g in va.meta.groupby("episode"):
            idx, n = g.index.values, int(g["n"].iloc[0])
            l = accumulate(d["val"][idx, :n], d["pi"])
            honest.append(l[:, va.y[idx[0], :n] == 0])
        taus[m] = calibrate_tau([h for h in honest if h.shape[1]], ec.belief_fpr)

    tok, mi, ci = token_table(te, methods, "test")
    disc_metrics(tok, methods, thr, ec.fprs, thr_clean).to_csv(out / "metrics.csv", index=False)

    rows = []
    for m in methods:
        main_ = tok[(tok["n"] != 15) & (tok["q"] > 0)]
        for (atk, q), g in main_.groupby(["attack", "q"]):
            rows.append(dict(method=m, attack=atk, q=q, auroc=auroc(g["y"], g[f"z_{m}"])))
    pd.DataFrame(rows).to_csv(out / "auroc_attack_q.csv", index=False)

    q0 = tok[tok["q"] == 0]
    rows = []
    for m in methods:
        for key, g in [(("all", "all"), q0)] + list(q0.groupby(["n", "partition"])):
            rows.append(dict(method=m, n=key[0], partition=key[1], n_honest=len(g),
                             **{f"fpr_at_val{f * 100:g}": float((g[f"z_{m}"] > thr[m][f]).mean()) for f in ec.fprs},
                             **{f"fpr_at_clean{f * 100:g}": float((g[f"z_{m}"] > thr_clean[m][f]).mean())
                                for f in ec.fprs}))
    pd.DataFrame(rows).to_csv(out / "fpr_q0.csv", index=False)

    if type_logits is not None:
        pred = np.nan_to_num(type_logits[mi, ci], nan=-np.inf).argmax(-1)
        cm = confusion(tok["type"].values, pred, len(ATTACKS))
        pd.DataFrame(cm, index=list(ATTACKS), columns=list(ATTACKS)).to_csv(out / "type_confusion_attnn.csv")

    rows = []
    for m, d in methods.items():
        if d["pi"] is None:
            continue
        p = 1.0 / (1.0 + np.exp(-tok[f"z_{m}"].values.astype(np.float64)))
        e, table = ece(tok["y"].values, p, ec.ece_bins)
        rows.append(table.assign(method=m, ece=e))
    if rows:
        pd.concat(rows).to_csv(out / "calibration.csv", index=False)

    Xraw = te.X[mi, ci]
    rows = []
    for (atk, q), g in tok[tok["q"] > 0].groupby(["attack", "q"]):
        for f, name in enumerate(FEATURE_NAMES):
            rows.append(dict(attack=atk, q=q, feature=name, auroc=auroc(g["y"], Xraw[g.index.values, f])))
    pd.DataFrame(rows).to_csv(out / "feature_auroc.csv", index=False)

    bel, summ, fa, curves = belief_tables(te, tok, methods, "test", taus)
    bel.to_csv(out / "belief.csv", index=False)
    summ.to_csv(out / "belief_summary.csv", index=False)
    fa.to_csv(out / "belief_fa.csv", index=False)
    curves.to_csv(out / "belief_curves.csv", index=False)

    ep = te.episodes
    acc_rows = []
    for _, e in pd.concat([ep[ep["kind"] == "oracle"].drop_duplicates("file"), ep[ep["kind"] == "plain"]]).iterrows():
        label = "oracle" if e["kind"] == "oracle" else e["attack"]
        acc_rows += [dict(kind=e["kind"], label=label, n=e["n"], partition=e["partition"], seed=e["seed"],
                          q=e["q"], t=t, acc=v) for t, v in enumerate(e["acc"]) if np.isfinite(v)]
    pd.DataFrame(acc_rows).to_csv(out / "accuracy.csv", index=False)

    tok.drop(columns=[c for c in tok.columns if c.startswith("l_")]).to_csv(
        out / "scores.csv.gz", index=False, float_format="%.5g")
    atomic_write_text(out / "thresholds.json", json.dumps(dict(val_threshold=thr, val_threshold_clean=thr_clean, tau={m: np.asarray(t).tolist() for m, t in taus.items()}), indent=1))

    from attnn.plots import make_all
    for p in make_all(out):
        print("plot", p)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
