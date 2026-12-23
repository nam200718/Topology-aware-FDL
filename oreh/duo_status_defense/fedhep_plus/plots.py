"""Figures for the duo-status v2 runs, drawn from kaggle_tools.write_tables' summary."""
from . import kaggle_tools as kt

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# Colour and marker belong to the method, whichever methods a figure shows.
STYLE = {
    "topo_v51_bal_dl_duo_v2": ("FedHEP v5.1 + duo v2", "#257de0", "o"),
    "topo_v51_bal_dl": ("FedHEP v5.1, no defense", "#f47230", "s"),
    "fedbabu": ("FedBABU", "#00b894", "^"),
    "fedrs": ("FedRS", "#f2a600", "D"),
    "ditto": ("Ditto", "#ee7fac", "v"),
    "topo_v51_bal_dl_duo_v2_thr": ("detector v2, threshold only", "#008a17", "P"),
    "topo_v51_bal_dl_duo_v1": ("duo v1", "#6a4ce2", "X"),
    "topo_v51_bal_dl_duo_v1_momfix": ("duo v1 + cluster-size fix", "#ec4647", "p"),
    "topo_v51_bal_dl_oracle": ("oracle", "#666666", "*"),
}


def label(method: str) -> str:
    return STYLE.get(method, (method,))[0]


def accuracy_vs_attackers(summary, n_clients: int, path=None):
    """One panel per attack: honest_acc against the number of attackers, mean and std over seeds.
    The clean runs are the f = 0 point of every panel."""
    import matplotlib.pyplot as plt
    cells = kt.over_seeds(summary)
    attacks = [a for a in cells.attack.unique() if a != "clean"]
    methods = [m for m in STYLE if m in set(cells.method)]
    fig, axes = plt.subplots(1, len(attacks), figsize=(3.6 * len(attacks), 3.8), sharey=True,
                             squeeze=False, facecolor="white")
    ticks = sorted(cells.f.unique())
    for ax, attack in zip(axes[0], attacks):
        for m in methods:
            name, color, marker = STYLE[m]
            c = cells[(cells.method == m) & cells.attack.isin(["clean", attack])].sort_values("f")
            ax.errorbar(c.f, c["mean"], yerr=c["std"].fillna(0), label=name, color=color,
                        marker=marker, markersize=8, markeredgecolor="white", linewidth=2,
                        elinewidth=1, capsize=2)
        ax.set_title(attack, color=INK, fontsize=11, loc="left")
        ax.set_xticks(ticks, [f"{f}\n{100 * f / n_clients:.0f}%" for f in ticks])
        ax.set_xlabel("attackers", color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0][0].set_ylabel("accuracy on honest clients (%)", color=MUTED)
    axes[0][0].set_ylim(bottom=0)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, names, loc="lower center", ncol=min(5, len(names)), frameon=False,
               labelcolor=INK)
    if path:
        fig.savefig(path, dpi=160)
    return fig


def confusion_matrices(summary, path=None):
    """One 2x2 matrix per defended method, over every attacked (client, round). Shade and first
    line are the share of the row; the second line is the count."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    t = kt.confusion_table(summary[summary.attack != "clean"])
    methods = [m for m in STYLE if m in t.index]
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#257de0"])
    fig, axes = plt.subplots(1, len(methods), figsize=(3.2 * len(methods), 3.2), squeeze=False,
                             facecolor="white")
    for i, (ax, m) in enumerate(zip(axes[0], methods)):
        counts = [[t.tp[m], t.fn[m]], [t.fp[m], t.tn[m]]]
        share = [[c / max(1, sum(row)) for c in row] for row in counts]
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for r in range(2):
            for k in range(2):
                ax.text(k, r, f"{100 * share[r][k]:.1f}%\n{counts[r][k]:,}", ha="center",
                        va="center", color="white" if share[r][k] > 0.6 else INK)
        ax.set_title(label(m), color=INK, fontsize=10)
        ax.set_xticks([0, 1], ["ignored", "accepted"])
        ax.set_yticks([0, 1], ["malicious", "honest"] if i == 0 else ["", ""])
        ax.tick_params(colors=MUTED, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=160)
    return fig
