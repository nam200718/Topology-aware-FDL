"""Figures of the "does duo v2 help every FL model" study. Input: summarize.py's summary table."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = {"topo_v51_bal_dl": "FedHEP v5.1", "fedavg": "FedAvg", "fedbabu": "FedBABU", "fedrs": "FedRS",
          "ditto": "Ditto"}
ATTACKS = {"label_flip": "Label flip", "sign_flip": "Sign flip", "minsum": "Min-Sum",
           "minsum_jitter": "Min-Sum + jitter"}
ARMS = {"none": ("no defense", "#f47230", "s"), "duo_v2": ("duo v2", "#257de0", "o"),
        "oracle": ("oracle (drops the true attackers)", "#191919", "|")}


def _style(ax, grid):
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def _legend(fig, handles, labels):
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, labelcolor=INK)


def gain_by_model(summary, path):
    """Every model without defense, with duo v2 and with the oracle, at f = 3 and 6."""
    acc = summary.groupby(["model", "arm", "attack", "f"]).honest_acc.mean()
    models = [m for m in MODELS if m in set(summary.model)]
    rows = [(m, f) for m in models for f in (3, 6)]
    fig, axes = plt.subplots(1, 4, figsize=(14, 0.42 * len(rows) + 1.9), sharey=True, sharex=True)
    for ax, (attack, title) in zip(axes, ATTACKS.items()):
        for y, (m, f) in enumerate(rows):
            point = {a: acc.get((m, a, attack, f)) for a in ARMS}
            if point["none"] is not None and point["duo_v2"] is not None:
                ax.plot([point["none"], point["duo_v2"]], [y, y], color="#cccccc", linewidth=2, zorder=1)
            for arm, x in point.items():
                if x is not None:
                    label, color, marker = ARMS[arm]
                    ax.plot(x, y, marker, color=color, markersize=15 if arm == "oracle" else 8,
                            markeredgewidth=2 if arm == "oracle" else 0, zorder=2)
        ax.set_title(title, loc="left", color=INK, fontsize=11.5)
        ax.set_xlabel("accuracy on honest clients (%)", color=MUTED)
        _style(ax, "x")
    axes[0].set_yticks(range(len(rows)), [f"{MODELS[m]}, {f}/15" for m, f in rows], color=INK)
    axes[0].invert_yaxis()
    axes[0].set_xlim(left=0)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    _legend(fig, [plt.Line2D([], [], linestyle="", marker=mk, color=c, markersize=9, markeredgewidth=2 if mk == "|" else 0)
                  for _, c, mk in ARMS.values()], [v[0] for v in ARMS.values()])
    fig.savefig(path, dpi=170, facecolor="white")
    return fig


def accuracy_vs_f(summary, path):
    """One row per attack, one column per model."""
    models = [m for m in MODELS if m in set(summary.model)]
    fig, axes = plt.subplots(len(ATTACKS), len(models), figsize=(2.7 * len(models) + 0.8, 9.4), sharex=True,
                             sharey=True, squeeze=False)
    for i, (attack, title) in enumerate(ATTACKS.items()):
        for j, m in enumerate(models):
            ax = axes[i][j]
            for arm in ("none", "duo_v2"):
                label, color, marker = ARMS[arm]
                d = summary[(summary.model == m) & (summary.arm == arm) & summary.attack.isin(["clean", attack])]
                ax.plot(d.f, d.honest_acc, "o", color=color, alpha=0.3, markersize=4, markeredgewidth=0)
                mean = d.groupby("f").honest_acc.mean()
                ax.plot(mean.index, mean, color=color, marker=marker, markersize=7, linewidth=2,
                        markeredgecolor="white")
            _style(ax, "y")
            ax.set_xticks([0, 2, 3, 4, 6, 7])
            if i == 0:
                ax.set_title(MODELS[m], color=INK, fontsize=11.5)
            if j == 0:
                ax.set_ylabel(title, color=INK)
            if i == len(ATTACKS) - 1:
                ax.set_xlabel("attackers out of 15", color=MUTED)
    axes[0][0].set_ylim(bottom=0)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    _legend(fig, [plt.Line2D([], [], color=ARMS[a][1], marker=ARMS[a][2], markersize=7, linewidth=2)
                  for a in ("none", "duo_v2")], [ARMS[a][0] for a in ("none", "duo_v2")])
    fig.savefig(path, dpi=150, facecolor="white")
    return fig


def detection_errors(summary, path):
    """Share of attacker updates accepted and of honest updates ignored by duo v2, at f = 3 and 6."""
    d = summary[(summary.arm == "duo_v2") & summary.f.isin([3, 6])]
    models = [m for m in MODELS if m in set(d.model)]
    n = d.groupby(["model", "attack"])[["tp", "fn", "fp", "tn"]].sum()
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#257de0"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(models) + 1.5))
    for ax, title, bad, good in ((axes[0], "Attacker updates accepted (%)", "fn", "tp"),
                                 (axes[1], "Honest updates ignored (%)", "fp", "tn")):
        grid = [[100 * n.loc[(m, a), bad] / (n.loc[(m, a), bad] + n.loc[(m, a), good])
                 if (m, a) in n.index else float("nan") for a in ATTACKS] for m in models]
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for y, row in enumerate(grid):
            for x, v in enumerate(row):
                if v == v:
                    ax.text(x, y, f"{v:.1f}", ha="center", va="center", color="white" if v > 60 else INK)
        ax.set_xticks(range(len(ATTACKS)), ATTACKS.values(), color=INK)
        ax.set_yticks(range(len(models)), [MODELS[m] for m in models], color=INK)
        ax.set_title(title, loc="left", color=INK, fontsize=11.5)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=170, facecolor="white")
    return fig
