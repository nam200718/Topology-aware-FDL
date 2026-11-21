"""Aggregate outputs/resnet9_suite/jobs/*.json into tables, paired statistics, a pre-registration
check and reference-style charts (same palette/layout as the earlier figures).

    python scripts/aggregate_resnet9_results.py
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("FEDHEP_OUT_ROOT") or os.path.join(_root, "outputs", "resnet9_suite")
JOBS = os.path.join(OUT, "jobs")
TABLES = os.path.join(OUT, "tables")
PLOTS = os.path.join(OUT, "plots")
PALETTE = ["#4C4C4C", "#3E72D1", "#D46241", "#49AA7B", "#D69C31", "#8E6BBF", "#2B9AA0"]

REG = {"0.5": "moderate", "0.1": "severe", "0.05": "extreme"}


def load():
    rows = defaultdict(lambda: defaultdict(list))        # (phase, regime) -> method -> [result dict per seed]
    for f in sorted(glob.glob(os.path.join(JOBS, "*.json"))):
        name = os.path.basename(f)[:-5]
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if name.startswith("screen"):
            phase = "screen:" + name
        elif name.startswith("main"):
            phase = "main"
        elif name.startswith("ablation"):
            phase = "ablation"
        elif name.startswith("scale50"):
            phase = "scale50"
        else:
            continue
        reg = REG.get(str(d["config"]["alpha"]), str(d["config"]["alpha"]))
        for m, r in d["methods"].items():
            rows[(phase, reg)][m].append(dict(r, seed=d["config"]["seed"]))
    return rows


def ms(vals):
    v = np.array(vals, dtype=float)
    return f"{v.mean():.2f} ± {v.std():.2f}" if len(v) > 1 else f"{v.mean():.2f}"


def table(rows, phase, methods=None, protocol="closed"):
    lines = []
    regs = sorted({r for (p, r) in rows if p == phase}, key=["moderate", "severe", "extreme"].index)
    for reg in regs:
        data = rows[(phase, reg)]
        ms_list = [m for m in (methods or list(data)) if m in data]
        lines.append(f"\n**{phase} — {reg} ({protocol}-set)**\n")
        lines.append("| Method | n seeds | Mean acc (%) | Bottom-10% (%) | s / run |")
        lines.append("| :--- | :-: | :-: | :-: | :-: |")
        for m in ms_list:
            rs = data[m]
            lines.append(f"| {m} | {len(rs)} | {ms([r[protocol]['mean'] for r in rs])} | "
                         f"{ms([r[protocol]['bottom10'] for r in rs])} | {np.mean([r['seconds'] for r in rs]):.0f} |")
    return "\n".join(lines)


def paired(rows, phase, a, b, protocol="closed", stat="mean"):
    out = {}
    for (p, reg), data in rows.items():
        if p != phase or a not in data or b not in data:
            continue
        sa = {r["seed"]: r[protocol][stat] for r in data[a]}
        sb = {r["seed"]: r[protocol][stat] for r in data[b]}
        seeds = sorted(set(sa) & set(sb))
        if seeds:
            d = np.array([sa[s] - sb[s] for s in seeds])
            out[reg] = (float(d.mean()), float(d.std()), int((d > 0).sum()), len(d))
    return out


def prereg(rows):
    """Pre-registered criteria for v4 (or v3 if v4 is absent) on main & scale50 (closed-set)."""
    has_v4 = any(p == "main" and "FedHEP v4" in data for (p, _), data in rows.items())
    target = "FedHEP v4" if has_v4 else "FedHEP v3"
    lines = ["| Criterion | Regime | Result | Pass |", "| :--- | :--- | :--- | :-: |"]
    acc_v2 = paired(rows, "main", target, "FedHEP v2", stat="mean")
    tail_v2 = paired(rows, "main", target, "FedHEP v2", stat="bottom10")
    for reg, (m, s, w, n) in acc_v2.items():
        lines.append(f"| closed mean ≥ v2 − 0.5 pt ({target}) | {reg} | Δ = {m:+.2f} ± {s:.2f} (wins {w}/{n}) | "
                     f"{'✅' if m >= -0.5 else '❌'} |")
    if has_v4:
        acc_v3 = paired(rows, "main", "FedHEP v4", "FedHEP v3", stat="mean")
        for reg, (m, s, w, n) in acc_v3.items():
            lines.append(f"| closed mean ≥ v3 (v4) | {reg} | Δ = {m:+.2f} ± {s:.2f} (wins {w}/{n}) | "
                         f"{'✅' if m >= 0.0 else '❌'} |")
    for reg, (m, s, w, n) in tail_v2.items():
        if reg in ("severe", "extreme"):
            req = 0.0 if has_v4 else 1.0
            lbl = "≥ v2" if has_v4 else "≥ v2 + 1 pt"
            lines.append(f"| bottom-10% {lbl} ({target}) | {reg} | Δ = {m:+.2f} ± {s:.2f} (wins {w}/{n}) | "
                         f"{'✅' if m >= req else '❌'} |")
    if has_v4:
        for (p, reg), data in sorted(rows.items()):
            if p == "scale50" and "FedHEP v4" in data:
                zeros = sum(1 for r in data["FedHEP v4"] for x in r.get("per_client_closed", []) if x == 0.0)
                n_clients = sum(len(r.get("per_client_closed", [])) for r in data["FedHEP v4"])
                lines.append(f"| scale50 zero collapses == 0 (v4) | {reg} | {zeros} / {n_clients} client-runs == 0.00% | "
                             f"{'✅' if zeros == 0 else '❌'} |")
    eff = os.path.join(OUT, "efficiency.json")
    if os.path.exists(eff):
        e = json.load(open(eff))["settings"]
        for lab, t in e.items():
            key = target if target in t else "FedHEP v3"
            fl = t[key]["gflops_per_client_round"] <= t["FedAvg"]["gflops_per_client_round"]
            lines.append(f"| FLOPs/client-round ≤ FedAvg ({key}) | {lab} | {t[key]['gflops_per_client_round']:.1f} vs "
                         f"{t['FedAvg']['gflops_per_client_round']:.1f} GFLOPs | {'✅' if fl else '❌'} |")
            if has_v4 and "Ditto" in t:
                st_ok = t[key]["client_state_total_MB"] < (t["Ditto"]["client_state_total_MB"] / 10.0)
                lines.append(f"| Client state < Ditto / 10 ({key}) | {lab} | {t[key]['client_state_total_MB']:.3f} vs "
                             f"{t['Ditto']['client_state_total_MB']:.2f} MB | {'✅' if st_ok else '❌'} |")
    return "\n".join(lines)


def bar_chart(path, title, groups, series, ylabel, ymax=None):
    """groups: list of x labels; series: {name: [values]} - minimal reference-style grouped bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10.24, 5.2), dpi=150)
    n = len(series)
    w = 0.8 / max(n, 1)
    for i, (name, vals) in enumerate(series.items()):
        xs = np.arange(len(groups)) + (i - (n - 1) / 2) * w
        bars = ax.bar(xs, vals, w * 0.92, label=name, color=PALETTE[i % len(PALETTE)])
        for x, v in zip(xs, vals):
            if v == v and not np.isnan(v):
                ax.text(x, v + (ymax or 100.0) * 0.01, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=6.5, color="#444")
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left")
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ymax:
        ax.set_ylim(0, ymax)
    ax.legend(ncol=4, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def charts(rows):
    os.makedirs(PLOTS, exist_ok=True)
    for phase, methods in (("main", None), ("ablation", None), ("scale50", None)):
        regs = [r for r in ("moderate", "severe", "extreme") if (phase, r) in rows]
        if not regs:
            continue
        names = list(dict.fromkeys(m for r in regs for m in rows[(phase, r)]))
        for stat, lab in (("mean", "Mean per-client accuracy, closed-set (%)"),
                          ("bottom10", "Bottom-10% client accuracy, closed-set (%)")):
            series = {m: [float(np.mean([x["closed"][stat] for x in rows[(phase, r)].get(m, [])]))
                          if rows[(phase, r)].get(m) else float("nan") for r in regs] for m in names}
            bar_chart(os.path.join(PLOTS, f"{phase}_{stat}.png"), f"ResNet-9 · CIFAR-100 · {phase} ({stat})",
                      regs, series, lab)


def main():
    os.makedirs(TABLES, exist_ok=True)
    rows = load()
    if not rows:
        print("no job files found in", JOBS)
        return
    has_v4 = any("FedHEP v4" in data for data in rows.values())
    ab_title = "FedHEP v4 ablation" if any(p == "ablation" and "FedHEP v4" in data for (p, _), data in rows.items()) else "FedHEP v3 leave-one-out ablation"
    md = ["# ResNet-9 suite — aggregated results\n"]
    for phase, title, methods in (("main", "Main benchmark (15 clients)", None),
                                  ("ablation", ab_title, None),
                                  ("scale50", "Scale: 50 clients, C_p = 0.2", None)):
        if any(p == phase for (p, _) in rows):
            md.append(f"\n## {title}")
            md.append(table(rows, phase, methods, "closed"))
            md.append(table(rows, phase, methods, "open"))
    if has_v4:
        for base in ("FedHEP v2", "FedHEP v3", "Ditto", "FedRep", "FedRep+cached"):
            deltas = [paired(rows, "main", "FedHEP v4", base, stat=s) for s in ("mean", "bottom10")]
            if any(deltas):
                md.append(f"\n## Paired deltas, v4 − {base} (closed-set, per-seed)\n")
                for stat, d in zip(("mean", "bottom10"), deltas):
                    for reg, (m, s, w, n) in d.items():
                        md.append(f"- {stat} / {reg}: {m:+.2f} ± {s:.2f} (v4 better in {w}/{n} seeds)")
        md.append("\n## Pre-registered criteria (v4)\n")
    else:
        md.append("\n## Paired deltas, v3 − v2 (closed-set, per-seed)\n")
        for stat in ("mean", "bottom10"):
            for reg, (m, s, w, n) in paired(rows, "main", "FedHEP v3", "FedHEP v2", stat=stat).items():
                md.append(f"- {stat} / {reg}: {m:+.2f} ± {s:.2f} (v3 better in {w}/{n} seeds)")
        md.append("\n## Fairness control: v3 vs FedRep given the same upgrades\n")
        for ctrl in ("FedRep+cached", "FedRep+cached+LA"):
            for stat in ("mean", "bottom10"):
                for reg, (m, s, w, n) in paired(rows, "main", "FedHEP v3", ctrl, stat=stat).items():
                    md.append(f"- v3 − {ctrl} / {stat} / {reg}: {m:+.2f} ± {s:.2f} ({w}/{n} seeds)")
        md.append("\n## Pre-registered criteria (v3 vs v2)\n")
    md.append(prereg(rows))
    open(os.path.join(TABLES, "RESULTS.md"), "w").write("\n".join(md) + "\n")
    try:
        charts(rows)
    except Exception as e:                                         # plots are best-effort
        print("[warn] plotting skipped:", e)
    print("\n".join(md))


if __name__ == "__main__":
    main()
