"""PNG figures from the CSVs written by attnn.evaluate (matplotlib, Agg backend)."""
import json
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from attnn.config import ATTACKS, MALICIOUS  # noqa: E402


def _read(ev: Path, name: str):
    p = ev / name
    return pd.read_csv(p) if p.exists() else None


def _save(fig, path: Path, out: List[Path]):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    out.append(path)


def roc_per_attack(ev, tok, out, method="attnn"):
    from sklearn.metrics import roc_curve
    col = f"z_{method}"
    if tok is None or col not in tok:
        return
    fig, ax = plt.subplots(figsize=(5.5, 5))
    main = tok[(tok["stress"] == "main") & tok[col].notna()]
    for atk in MALICIOUS:
        g = main[main["attack"] == atk]
        if g["y"].nunique() == 2:
            fpr, tpr, _ = roc_curve(g["y"], g[col])
            ax.plot(fpr, tpr, label=atk, lw=1.2)
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set(xscale="log", xlim=(1e-3, 1), xlabel="FPR", ylabel="TPR", title=f"ROC per attack ({method})")
    ax.legend(fontsize=7)
    _save(fig, ev / f"roc_{method}.png", out)


def auroc_heatmap(ev, out, method="attnn"):
    df = _read(ev, "auroc_attack_q.csv")
    if df is None or not len(df[df["method"] == method]):
        return
    pv = df[df["method"] == method].pivot(index="attack", columns="q", values="auroc").reindex(
        [a for a in MALICIOUS if a in set(df["attack"])])
    fig, ax = plt.subplots(figsize=(1.2 * pv.shape[1] + 2.5, 4.5))
    im = ax.imshow(pv.values, vmin=0.5, vmax=1.0, cmap="viridis", aspect="auto")
    for (i, j), v in np.ndenumerate(pv.values):
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7, color="w" if v < 0.8 else "k")
    ax.set_xticks(range(pv.shape[1]), [f"{q:g}" for q in pv.columns])
    ax.set_yticks(range(pv.shape[0]), pv.index)
    ax.set(xlabel="q", title=f"AUROC, attack x q ({method}, n != 15)")
    fig.colorbar(im, ax=ax)
    _save(fig, ev / f"auroc_heatmap_{method}.png", out)


def bars_by_attack(ev, out, value, fname, methods=None, title=""):
    df = _read(ev, "metrics.csv")
    if df is None or value not in df:
        return
    df = df[df["group_by"] == "attack"]
    if methods:
        df = df[df["method"].isin(methods)]
    pv = df.pivot(index="group", columns="method", values=value).reindex([a for a in ATTACKS if a in set(df["group"])])
    if pv.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 4))
    pv.plot.bar(ax=ax, width=0.8)
    ax.set(ylabel=value, xlabel="", title=title)
    ax.legend(fontsize=7)
    _save(fig, ev / fname, out)


def belief_curves(ev, out, method="attnn"):
    df = _read(ev, "belief_curves.csv")
    if df is None:
        return
    df = df[df["method"] == method]
    tau = json.loads((ev / "thresholds.json").read_text())["tau"].get(method) if (ev / "thresholds.json").exists() else None
    atks = [a for a in MALICIOUS if a in set(df["attack"])]
    if not atks:
        return
    cols = 4
    fig, axes = plt.subplots(int(np.ceil(len(atks) / cols)), cols, figsize=(14, 3.2 * np.ceil(len(atks) / cols)),
                             squeeze=False)
    for ax, atk in zip(axes.flat, atks):
        g = df[df["attack"] == atk]
        for q, gq in g.groupby("q"):
            for y, ls in ((1, "-"), (0, "--")):
                gy = gq[gq["y"] == y]
                ax.plot(gy["t"] + 1, gy["mean_l"], ls, label=f"q={q:g} {'mal' if y else 'hon'}")
        if tau is not None:
            tt = np.atleast_1d(np.asarray(tau, float))
            if len(tt) == 1:
                ax.axhline(tt[0], color="k", lw=0.8)
            else:
                ax.plot(np.arange(1, len(tt) + 1), tt, color="k", lw=0.8, label="tau_t")
        ax.set(title=atk, xlabel="round")
        ax.legend(fontsize=6)
    for ax in list(axes.flat)[len(atks):]:
        ax.axis("off")
    _save(fig, ev / f"belief_{method}.png", out)


def type_confusion(ev, out):
    p = ev / "type_confusion_attnn.csv"
    if not p.exists():
        return
    cm = pd.read_csv(p, index_col=0)
    norm = cm.div(cm.sum(1).replace(0, np.nan), axis=0)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(norm.values, vmin=0, vmax=1, cmap="Blues")
    for (i, j), v in np.ndenumerate(norm.values):
        if np.isfinite(v) and v >= 0.01:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6)
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cm.index)), cm.index)
    ax.set(xlabel="predicted", ylabel="true", title="Type confusion (AttNN, row-normalised)")
    fig.colorbar(im, ax=ax)
    _save(fig, ev / "type_confusion_attnn.png", out)


def fpr_q0(ev, out):
    df = _read(ev, "fpr_q0.csv")
    if df is None:
        return
    df = df[df["n"].astype(str) == "all"].set_index("method")
    cols = [c for c in df.columns if c.startswith("fpr_at_val")]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    df[cols].plot.bar(ax=ax)
    for c in cols:
        ax.axhline(float(c.replace("fpr_at_val", "")) / 100, color="gray", lw=0.6, ls=":")
    ax.set(ylabel="honest flagged at q=0", title="FPR at q=0 (val thresholds)")
    _save(fig, ev / "fpr_q0.png", out)


def accuracy(ev, out):
    df = _read(ev, "accuracy.csv")
    if df is None or not len(df):
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, g in df.groupby("label"):
        m = g.groupby("t")["acc"].mean()
        ax.plot(m.index, m.values, "k-" if label == "oracle" else "-", lw=2 if label == "oracle" else 1, label=label)
    ax.set(xlabel="round", ylabel="test accuracy", title="Accuracy: oracle vs plain FedAvg under attack")
    ax.legend(fontsize=7)
    _save(fig, ev / "accuracy.png", out)


def make_all(ev) -> List[Path]:
    ev, out = Path(ev), []
    p = ev / "scores.csv.gz"
    tok = pd.read_csv(p) if p.exists() else None
    roc_per_attack(ev, tok, out)
    auroc_heatmap(ev, out)
    bars_by_attack(ev, out, "tpr1_in", "tpr1_by_attack.png", title="TPR at FPR 1% (within group)")
    bars_by_attack(ev, out, "auroc", "attnn_vs_deepset_vs_lr.png", methods=["attnn", "deepset", "mlp", "logreg"],
                   title="AUROC by attack")
    belief_curves(ev, out)
    type_confusion(ev, out)
    fpr_q0(ev, out)
    accuracy(ev, out)
    return out
