"""Modular publication-quality visualization suite for FedHEP v5/v5.1 experiments.

Reads job checkpoints (`v5_screen_<dataset>_<regime>_s<seed>.json`) and optional
read-only baseline anchor checkpoints (`t1b_cifar100_*` / `t1a_femnist_*`), then
renders 5 complementary figures in both 300-DPI PNG and vector PDF formats:

1. `plot_regime_profile`      - Open-Set Accuracy & Bottom-10% Fairness across regimes.
2. `plot_lever_ablation_delta` - Diverging Delta (pp) vs. FedHEP v4 on Accuracy & B10.
3. `plot_pareto_acc_b10`      - Accuracy vs. Tail-Fairness Pareto frontier.
4. `plot_convergence_curves`  - Per-regime Open-Set accuracy over communication rounds.
5. `plot_hep_diagnostics`     - FedHEP simplex routing weights + Global Acc vs. Churn.
"""
import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

REGIME_ORDER = ("iid", "mild", "moderate", "severe", "extreme")
REGIME_LABELS = {
    "iid": "IID (∞)",
    "mild": "Mild (1.0)",
    "moderate": "Mod (0.5)",
    "severe": "Sev (0.1)",
    "extreme": "Ext (0.05)",
}
BASELINE_ANCHORS = ("fedbabu", "fedavg_ft", "fedrod", "ditto", "fedavg", "topo_v4")

# Okabe-Ito / Wong colorblind-safe palette
_FAMILY_COLORS = {
    "topo_v51_bal_dl_cal": "#0072B2",  # Blue (Primary v5.1 Calibrated Winner)
    "topo_v51_rs_dl_cal": "#009E73",   # Bluish Green
    "topo_v51_rs_dl": "#56B4E9",       # Sky Blue
    "topo_v51_bal_dl": "#E69F00",      # Orange
    "topo_v5_cal": "#CC79A7",          # Reddish Purple
    "topo_v5": "#D55E00",              # Vermillion
    "topo_v4": "#334155",              # Dark Slate
    "topo_v4_rs_root": "#0F766E",      # Deep Teal
    "topo_v4_bal_root": "#4F46E5",     # Indigo
    "fedbabu": "#D55E00",              # Strong Vermillion Anchor
    "fedavg_ft": "#6B7280",            # Medium Gray
    "fedrod": "#7C3AED",               # Violet
    "ditto": "#B45309",                # Amber Brown
    "fedavg": "#94A3B8",               # Light Slate
}
_FALLBACK_COLORS = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#7C3AED", "#334155",
]


def _resolve_baselines_jobs_dir(baselines_dir: Optional[str]) -> Optional[str]:
    if not baselines_dir or not os.path.isdir(baselines_dir):
        return None
    nested = os.path.join(baselines_dir, "jobs")
    return nested if os.path.isdir(nested) else baselines_dir


def _method_labels() -> Dict[str, str]:
    try:
        from src.baselines.experiment_configs import METHODS
        return {m["id"]: m["label"] for m in METHODS}
    except Exception:
        return {}


class V5ExperimentVisualizer:
    """Modular figure builder for single- or multi-seed FedHEP v5 experiments."""

    def __init__(
        self,
        out_root: str,
        dataset: str = "cifar100",
        seeds: Optional[Sequence[int]] = None,
        baselines_dir: Optional[str] = None,
        method_order: Optional[Sequence[str]] = None,
        formats: Sequence[str] = ("png", "pdf"),
    ):
        self.out_root = os.path.abspath(out_root)
        self.dataset = str(dataset).strip().lower()
        self.seeds = [int(s) for s in seeds] if seeds else [42]
        self.baselines_dir = baselines_dir
        self.method_order = list(method_order) if method_order else None
        self.formats = tuple(formats)
        self.plots_dir = os.path.join(self.out_root, "plots")
        os.makedirs(self.plots_dir, exist_ok=True)

        self.label_map = _method_labels()
        self.rows: Dict[Tuple[int, str, str], Dict[str, Any]] = {}
        self.present_regs: List[str] = []
        self.ordered_methods: List[str] = []
        self.detected_seeds: List[int] = []
        self.load_results()

    def _display_name(self, mid: str) -> str:
        return self.label_map.get(mid, mid)

    def _color_for(self, mid: str, idx: int = 0) -> str:
        if mid in _FAMILY_COLORS:
            return _FAMILY_COLORS[mid]
        return _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)]

    def _is_v5_family(self, mid: str) -> bool:
        return mid.startswith("topo_v5")

    def _apply_style(self):
        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.2,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        })

    def _save_fig(self, fig: plt.Figure, stem: str) -> List[str]:
        saved: List[str] = []
        prefix = f"{self.dataset}_{stem}"
        for ext in self.formats:
            out_path = os.path.join(self.plots_dir, f"{prefix}.{ext.lstrip('.')}")
            fig.savefig(out_path, dpi=300 if ext.lower() == "png" else None, bbox_inches="tight")
            saved.append(out_path)
        plt.close(fig)
        return saved

    def load_results(self) -> None:
        """Load screen job JSONs and optional baseline anchors across configured seeds."""
        self.rows.clear()
        self.present_regs.clear()
        jobs_dir = os.path.join(self.out_root, "jobs")

        for reg in REGIME_ORDER:
            reg_found = False
            for s in self.seeds:
                jpath = os.path.join(jobs_dir, f"v5_screen_{self.dataset}_{reg}_s{s}.json")
                if not os.path.isfile(jpath):
                    continue
                try:
                    data = json.load(open(jpath))
                except Exception:
                    continue
                methods = data.get("methods", {})
                if methods:
                    reg_found = True
                    for mid, entry in methods.items():
                        self.rows[(s, reg, mid)] = entry
            if reg_found:
                self.present_regs.append(reg)

        if not self.present_regs:
            return

        b_jobs = _resolve_baselines_jobs_dir(self.baselines_dir)
        prefix = "t1a_femnist" if self.dataset == "femnist" else "t1b_cifar100"
        if b_jobs:
            for s in self.seeds:
                for reg in self.present_regs:
                    bpath = os.path.join(b_jobs, f"{prefix}_{reg}_s{s}.json")
                    if not os.path.isfile(bpath):
                        continue
                    try:
                        bdata = json.load(open(bpath)).get("methods", {})
                    except Exception:
                        continue
                    for mid in BASELINE_ANCHORS:
                        if mid in bdata and (s, reg, mid) not in self.rows:
                            self.rows[(s, reg, mid)] = bdata[mid]

        self.detected_seeds = sorted({s for (s, _, _) in self.rows.keys()})
        ordered: List[str] = list(self.method_order or [])
        for mid in BASELINE_ANCHORS:
            if any((s, r, mid) in self.rows for s in self.detected_seeds for r in self.present_regs):
                if mid not in ordered:
                    ordered.append(mid)
        for (_, _, mid) in sorted(self.rows.keys()):
            if mid not in ordered:
                ordered.append(mid)
        self.ordered_methods = [
            m for m in ordered
            if any((s, r, m) in self.rows for s in self.detected_seeds for r in self.present_regs)
        ]

    def _aggregate_method(self, mid: str, proto: str = "open") -> Dict[str, Any]:
        """Compute per-regime and overall summary statistics for one method."""
        reg_acc_mean, reg_acc_std = [], []
        reg_b10_mean, reg_b10_std = [], []
        reg_glob_mean = []
        valid_regs = []

        for reg in self.present_regs:
            accs, b10s, globs = [], [], []
            for s in self.detected_seeds:
                entry = self.rows.get((s, reg, mid))
                if not entry or proto not in entry:
                    continue
                accs.append(float(entry[proto]["mean"]))
                b10s.append(float(entry[proto]["bottom10"]))
                if "global_acc" in entry:
                    globs.append(float(entry["global_acc"]))
            if accs:
                valid_regs.append(reg)
                reg_acc_mean.append(float(np.mean(accs)))
                reg_acc_std.append(float(np.std(accs, ddof=0)) if len(accs) > 1 else 0.0)
                reg_b10_mean.append(float(np.mean(b10s)))
                reg_b10_std.append(float(np.std(b10s, ddof=0)) if len(b10s) > 1 else 0.0)
                reg_glob_mean.append(float(np.mean(globs)) if globs else np.nan)

        seed_acc_means, seed_b10_means = [], []
        for s in self.detected_seeds:
            s_a = [
                float(self.rows[(s, r, mid)][proto]["mean"])
                for r in self.present_regs
                if (s, r, mid) in self.rows and proto in self.rows[(s, r, mid)]
            ]
            s_b = [
                float(self.rows[(s, r, mid)][proto]["bottom10"])
                for r in self.present_regs
                if (s, r, mid) in self.rows and proto in self.rows[(s, r, mid)]
            ]
            if s_a:
                seed_acc_means.append(float(np.mean(s_a)))
                seed_b10_means.append(float(np.mean(s_b)))

        secs = [
            float(self.rows[(s, r, mid)]["seconds"])
            for s in self.detected_seeds
            for r in self.present_regs
            if (s, r, mid) in self.rows and "seconds" in self.rows[(s, r, mid)]
        ]
        return {
            "mid": mid,
            "label": self._display_name(mid),
            "valid_regs": valid_regs,
            "reg_acc_mean": np.array(reg_acc_mean, dtype=float),
            "reg_acc_std": np.array(reg_acc_std, dtype=float),
            "reg_b10_mean": np.array(reg_b10_mean, dtype=float),
            "reg_b10_std": np.array(reg_b10_std, dtype=float),
            "reg_glob_mean": np.array(reg_glob_mean, dtype=float),
            "mean_acc": float(np.mean(seed_acc_means)) if seed_acc_means else np.nan,
            "std_acc": float(np.std(seed_acc_means, ddof=0)) if len(seed_acc_means) > 1 else 0.0,
            "mean_b10": float(np.mean(seed_b10_means)) if seed_b10_means else np.nan,
            "std_b10": float(np.std(seed_b10_means, ddof=0)) if len(seed_b10_means) > 1 else 0.0,
            "num_seeds": len(seed_acc_means),
            "mean_seconds": float(np.mean(secs)) if secs else np.nan,
        }

    def _select_focus_methods(self, max_methods: int = 8) -> List[str]:
        """Select a readable subset: top v5/v5.1 methods, topo_v4, and key anchors."""
        if len(self.ordered_methods) <= max_methods:
            return list(self.ordered_methods)

        stats = {m: self._aggregate_method(m) for m in self.ordered_methods}
        chosen: List[str] = []
        v5_sorted = sorted(
            [m for m in self.ordered_methods if self._is_v5_family(m)],
            key=lambda m: stats[m]["mean_acc"] if np.isfinite(stats[m]["mean_acc"]) else -1.0,
            reverse=True,
        )
        for m in v5_sorted[:4]:
            chosen.append(m)
        for m in ("topo_v4", "fedbabu", "fedavg_ft", "fedrod", "ditto"):
            if m in self.ordered_methods and m not in chosen and len(chosen) < max_methods:
                chosen.append(m)
        for m in self.ordered_methods:
            if m not in chosen and len(chosen) < max_methods:
                chosen.append(m)
        return chosen

    def plot_regime_profile(self, proto: str = "open") -> List[str]:
        """2-panel curve across regimes: Mean Accuracy (left) and Bottom-10% Fairness (right)."""
        if not self.present_regs or not self.ordered_methods:
            return []
        self._apply_style()

        focus = self._select_focus_methods(max_methods=8)
        x_idx = np.arange(len(self.present_regs))
        x_labels = [REGIME_LABELS.get(r, r) for r in self.present_regs]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), sharex=True)
        for i, mid in enumerate(focus):
            agg = self._aggregate_method(mid, proto=proto)
            if len(agg["valid_regs"]) == 0:
                continue
            pos = np.array([self.present_regs.index(r) for r in agg["valid_regs"]])
            color = self._color_for(mid, i)
            is_hero = mid.startswith("topo_v51") or mid == "topo_v5_cal"
            is_anchor = mid in BASELINE_ANCHORS and mid != "topo_v4"
            ls = "--" if is_anchor else ("-." if mid == "topo_v4" else "-")
            lw = 2.4 if is_hero else (1.9 if mid in ("topo_v4", "fedbabu") else 1.5)
            marker = "o" if not is_anchor else "s"

            lbl = f"{agg['label']} ({agg['mean_acc']:.1f}%)"
            ax1.plot(pos, agg["reg_acc_mean"], label=lbl, color=color, linestyle=ls, linewidth=lw, marker=marker, markersize=5)
            ax2.plot(pos, agg["reg_b10_mean"], label=lbl, color=color, linestyle=ls, linewidth=lw, marker=marker, markersize=5)
            if np.any(agg["reg_acc_std"] > 0):
                ax1.fill_between(pos, agg["reg_acc_mean"] - agg["reg_acc_std"], agg["reg_acc_mean"] + agg["reg_acc_std"], color=color, alpha=0.12)
                ax2.fill_between(pos, agg["reg_b10_mean"] - agg["reg_b10_std"], agg["reg_b10_mean"] + agg["reg_b10_std"], color=color, alpha=0.12)

        for ax, title, ylabel in (
            (ax1, "Matched Open-Set Accuracy by Regime", "Mean Accuracy (%)"),
            (ax2, "Worst-Decile (Bottom-10%) Tail Fairness", "Bottom-10% Accuracy (%)"),
        ):
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.set_xticks(x_idx)
            ax.set_xticklabels(x_labels)
            ax.grid(True, alpha=0.7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(
            handles, labels,
            loc="lower center", bbox_to_anchor=(0.5, -0.02),
            ncol=min(4, max(1, len(labels))), frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        )
        seed_note = ",".join(str(s) for s in self.detected_seeds)
        fig.suptitle(
            f"{self.dataset.upper()} Regime Scaling Profile (ResNet-9, seeds={seed_note})",
            fontsize=12.5, fontweight="bold", y=1.02,
        )
        fig.tight_layout(rect=[0, 0.12, 1, 0.98])
        return self._save_fig(fig, "regime_profile")

    def plot_lever_ablation_delta(self, proto: str = "open") -> List[str]:
        """Diverging bar chart of Open-Set Acc and B10 gains relative to FedHEP v4."""
        if not self.present_regs or not self.ordered_methods:
            return []
        self._apply_style()

        stats = [self._aggregate_method(m, proto=proto) for m in self.ordered_methods]
        stats = [s for s in stats if np.isfinite(s["mean_acc"])]
        if not stats:
            return []

        ref_acc = next((s["mean_acc"] for s in stats if s["mid"] == "topo_v4"), float(np.mean([s["mean_acc"] for s in stats])))
        ref_b10 = next((s["mean_b10"] for s in stats if s["mid"] == "topo_v4"), float(np.mean([s["mean_b10"] for s in stats])))
        ref_label = "FedHEP v4" if any(s["mid"] == "topo_v4" for s in stats) else "Mean"

        # Exclude very low anchors (like un-personalized FedAvg) only if everything else is compressed,
        # otherwise keep up to 16 methods sorted descending by delta accuracy.
        stats_sorted = sorted(stats, key=lambda s: s["mean_acc"] - ref_acc)
        if len(stats_sorted) > 18:
            stats_sorted = stats_sorted[-18:]

        labels = [s["label"] for s in stats_sorted]
        d_acc = np.array([s["mean_acc"] - ref_acc for s in stats_sorted])
        d_b10 = np.array([s["mean_b10"] - ref_b10 for s in stats_sorted])
        err_acc = np.array([s["std_acc"] for s in stats_sorted])
        err_b10 = np.array([s["std_b10"] for s in stats_sorted])
        y = np.arange(len(stats_sorted))

        height = max(4.2, 0.36 * len(stats_sorted) + 1.5)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, height), sharey=True)

        def _bar_colors(vals, mids):
            out = []
            for v, mid in zip(vals, mids):
                if mid == "topo_v4":
                    out.append("#475569")
                elif mid in BASELINE_ANCHORS:
                    out.append("#94A3B8" if v < 0 else "#F59E0B")
                else:
                    out.append("#0072B2" if v >= 0 else "#D55E00")
            return out

        mids = [s["mid"] for s in stats_sorted]
        for ax, vals, errs, title in (
            (ax1, d_acc, err_acc, f"Δ Mean Accuracy vs. {ref_label} (pp)"),
            (ax2, d_b10, err_b10, f"Δ Bottom-10% Fairness vs. {ref_label} (pp)"),
        ):
            xerr = errs if np.any(errs > 0) else None
            bars = ax.barh(y, vals, xerr=xerr, color=_bar_colors(vals, mids), height=0.65, edgecolor="#FFFFFF", linewidth=0.5, capsize=2.5)
            ax.axvline(0.0, color="#334155", linewidth=1.0)
            ax.set_title(title)
            ax.set_xlabel("Percentage Points (pp)")
            ax.grid(True, axis="x", alpha=0.7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            span = max(1.0, float(np.max(np.abs(vals))) if len(vals) else 1.0)
            ax.set_xlim(min(-0.6, float(np.min(vals)) - 0.22 * span), max(0.6, float(np.max(vals)) + 0.24 * span))
            for bar, v in zip(bars, vals):
                pad = 0.03 * span
                ha = "left" if v >= 0 else "right"
                xp = v + pad if v >= 0 else v - pad
                ax.text(xp, bar.get_y() + bar.get_height() / 2.0, f"{v:+.2f}", va="center", ha=ha, fontsize=8.0, color="#1E293B")

        ax1.set_yticks(y)
        ax1.set_yticklabels(labels)
        fig.suptitle(
            f"{self.dataset.upper()} Lever Gain Comparison vs. {ref_label} (Matched Open-Set)",
            fontsize=12.5, fontweight="bold", y=1.01,
        )
        fig.tight_layout()
        return self._save_fig(fig, "lever_delta")

    def plot_pareto_acc_b10(self, proto: str = "open") -> List[str]:
        """Scatter of Mean Open-Set Accuracy vs. Bottom-10% Fairness with Pareto frontier."""
        if not self.present_regs or not self.ordered_methods:
            return []
        self._apply_style()

        stats = [self._aggregate_method(m, proto=proto) for m in self.ordered_methods]
        stats = [s for s in stats if np.isfinite(s["mean_acc"]) and np.isfinite(s["mean_b10"])]
        if not stats:
            return []

        max_acc = max(s["mean_acc"] for s in stats)
        outliers = [s for s in stats if s["mean_acc"] < max_acc - 8.0]
        if len(stats) - len(outliers) >= 3:
            plot_stats = [s for s in stats if s not in outliers]
        else:
            plot_stats = stats
            outliers = []

        fig, ax = plt.subplots(figsize=(9.2, 6.0))

        # Compute non-dominated Pareto front (maximize both Acc and B10)
        pts = sorted(plot_stats, key=lambda s: s["mean_acc"], reverse=True)
        pareto = []
        best_b10 = -1e9
        for s in pts:
            if s["mean_b10"] >= best_b10 - 1e-9:
                pareto.append(s)
                best_b10 = max(best_b10, s["mean_b10"])
        pareto.sort(key=lambda s: s["mean_acc"])
        if len(pareto) >= 2:
            ax.plot(
                [s["mean_acc"] for s in pareto],
                [s["mean_b10"] for s in pareto],
                linestyle="--", color="#0F172A", linewidth=1.2, alpha=0.55, label="Pareto Frontier", zorder=2,
            )

        notable = []
        top_by_acc = {x["mid"] for x in pts[:4]}
        for idx, s in enumerate(plot_stats):
            mid = s["mid"]
            color = self._color_for(mid, idx)
            is_pareto = s in pareto
            is_anchor = mid in BASELINE_ANCHORS and mid != "topo_v4"
            marker = "^" if is_anchor else ("*" if is_pareto and self._is_v5_family(mid) else "o")
            ms = 170 if marker == "*" else (95 if is_pareto else 65)
            ax.scatter(
                s["mean_acc"], s["mean_b10"],
                s=ms, color=color, marker=marker, edgecolors="#0F172A" if is_pareto else "#FFFFFF",
                linewidths=1.0 if is_pareto else 0.6, alpha=0.92, zorder=4,
            )
            if s["std_acc"] > 0 or s["std_b10"] > 0:
                ax.errorbar(
                    s["mean_acc"], s["mean_b10"],
                    xerr=s["std_acc"] if s["std_acc"] > 0 else None,
                    yerr=s["std_b10"] if s["std_b10"] > 0 else None,
                    fmt="none", ecolor=color, alpha=0.45, elinewidth=1.0, capsize=2, zorder=3,
                )

            if (
                is_pareto
                or mid in top_by_acc
                or mid in ("topo_v4", "topo_v51_bal_dl", "topo_v51_bal_dl_cal", "fedbabu", "fedavg_ft", "fedrod", "ditto")
                or len(plot_stats) <= 8
            ):
                notable.append((idx, s, is_pareto))

        all_x = [p["mean_acc"] for p in plot_stats]
        all_y = [p["mean_b10"] for p in plot_stats]
        x_span = max(1.0, max(all_x) - min(all_x))
        y_span = max(0.8, max(all_y) - min(all_y))
        ax.set_xlim(min(all_x) - 0.14 * x_span, max(all_x) + 0.18 * x_span)
        ax.set_ylim(min(all_y) - 0.14 * y_span, max(all_y) + 0.18 * y_span)

        # Place notable labels cleanly using a non-overlapping radial/grid slot greedy search
        placed_boxes = []
        candidate_offsets = [
            (-12, 12, "right"), (12, 12, "left"), (-12, -14, "right"), (12, -14, "left"),
            (-16, 22, "right"), (16, 22, "left"), (-16, -24, "right"), (16, -24, "left"),
            (0, 24, "center"), (0, -26, "center"), (-24, 0, "right"), (24, 0, "left"),
        ]
        # Sort Pareto & key points first so they win the closest clean slots
        notable.sort(key=lambda item: (not item[2], -item[1]["mean_acc"]))
        for _, s, is_pareto in notable:
            sec_txt = f" ({s['mean_seconds']:.0f}s)" if np.isfinite(s["mean_seconds"]) else ""
            label_str = f"{s['label']}{sec_txt}"
            # Convert data coords roughly to unit space for spacing check
            nx = (s["mean_acc"] - min(all_x)) / x_span
            ny = (s["mean_b10"] - min(all_y)) / y_span
            chosen = candidate_offsets[0]
            for dx, dy, ha in candidate_offsets:
                tx = nx + dx * 0.008
                ty = ny + dy * 0.012
                w_est = 0.014 * len(label_str)
                x0 = tx - w_est if ha == "right" else (tx - w_est * 0.5 if ha == "center" else tx)
                x1 = x0 + w_est
                y0, y1 = ty - 0.035, ty + 0.035
                overlap = any(not (x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1) for (bx0, bx1, by0, by1) in placed_boxes)
                if not overlap and -0.10 <= x0 and x1 <= 1.16 and -0.12 <= y0 and y1 <= 1.15:
                    chosen = (dx, dy, ha)
                    placed_boxes.append((x0, x1, y0, y1))
                    break
            dx, dy, ha = chosen
            ax.annotate(
                label_str,
                xy=(s["mean_acc"], s["mean_b10"]),
                xytext=(dx, dy), textcoords="offset points",
                ha=ha,
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=0, shrinkB=3),
                fontsize=7.6, fontweight="bold" if is_pareto else "normal",
                color="#0F172A" if is_pareto else "#334155",
            )

        title = f"{self.dataset.upper()} Accuracy vs. Tail Fairness Pareto Frontier (Open-Set)"
        if outliers:
            out_txt = ", ".join(f"{o['label']} ({o['mean_acc']:.1f}%/{o['mean_b10']:.1f}%)" for o in outliers[:2])
            title += f"\nZoomed view; off-scale: {out_txt}"
        ax.set_title(title, fontsize=10.8 if outliers else 11.0)
        ax.set_xlabel("Mean Open-Set Accuracy (%)")
        ax.set_ylabel("Mean Bottom-10% Client Accuracy (%)")
        ax.grid(True, alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if len(pareto) >= 2:
            ax.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
        fig.tight_layout()
        return self._save_fig(fig, "pareto_acc_b10")

    def plot_convergence_curves(self, proto: str = "open") -> List[str]:
        """Per-regime Open-Set accuracy vs. round across seeds (mean ± std)."""
        if not self.present_regs or not self.ordered_methods:
            return []
        self._apply_style()

        focus = self._select_focus_methods(max_methods=6)
        n_regs = len(self.present_regs)
        ncols = min(3, n_regs)
        nrows = int(np.ceil(n_regs / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.8 * nrows), squeeze=False, sharey=False)

        has_any_history = False
        for idx_r, reg in enumerate(self.present_regs):
            ax = axes[idx_r // ncols][idx_r % ncols]
            for idx_m, mid in enumerate(focus):
                round_vals: Dict[int, List[float]] = {}
                for s in self.detected_seeds:
                    entry = self.rows.get((s, reg, mid))
                    if not entry:
                        continue
                    for h in entry.get("history", []):
                        r_num = int(h.get("round", 0))
                        val = h.get(proto, h.get("paper"))
                        if val is not None:
                            round_vals.setdefault(r_num, []).append(float(val))
                if not round_vals:
                    continue
                has_any_history = True
                rounds_sorted = sorted(round_vals.keys())
                means = np.array([float(np.mean(round_vals[r])) for r in rounds_sorted])
                stds = np.array([float(np.std(round_vals[r], ddof=0)) if len(round_vals[r]) > 1 else 0.0 for r in rounds_sorted])
                color = self._color_for(mid, idx_m)
                ls = "--" if (mid in BASELINE_ANCHORS and mid != "topo_v4") else "-"
                lw = 2.2 if mid.startswith("topo_v51") else 1.6
                ax.plot(rounds_sorted, means, label=self._display_name(mid), color=color, linestyle=ls, linewidth=lw, marker="o", markersize=3.5)
                if np.any(stds > 0):
                    ax.fill_between(rounds_sorted, means - stds, means + stds, color=color, alpha=0.12)

            ax.set_title(REGIME_LABELS.get(reg, reg))
            ax.set_xlabel("Communication Round")
            if idx_r % ncols == 0:
                ax.set_ylabel("Open-Set Accuracy (%)")
            ax.grid(True, alpha=0.7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        if not has_any_history:
            plt.close(fig)
            return []

        for idx_empty in range(n_regs, nrows * ncols):
            axes[idx_empty // ncols][idx_empty % ncols].axis("off")

        handles, labels = axes[0][0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles, labels,
                loc="lower center", bbox_to_anchor=(0.5, -0.02),
                ncol=min(3, len(labels)), frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
            )
        fig.suptitle(
            f"{self.dataset.upper()} Convergence Trajectories by Regime (Matched Open-Set)",
            fontsize=12.5, fontweight="bold", y=1.02,
        )
        fig.tight_layout(rect=[0, 0.10, 1, 0.98])
        return self._save_fig(fig, "convergence")

    def plot_hep_diagnostics(self) -> List[str]:
        """2-panel FedHEP diagnostics: Simplex weights (left) & Global Acc vs Churn (right)."""
        hep_methods = [
            m for m in self.ordered_methods
            if any(
                "diagnostics" in self.rows.get((s, r, m), {})
                for s in self.detected_seeds
                for r in self.present_regs
            )
        ]
        if not hep_methods or not self.present_regs:
            return []
        self._apply_style()

        stats = {m: self._aggregate_method(m, proto="open") for m in hep_methods}
        v5_best = max(
            hep_methods,
            key=lambda m: stats[m]["mean_acc"] if np.isfinite(stats[m]["mean_acc"]) else -1.0,
        )
        pair = ["topo_v4", v5_best] if ("topo_v4" in hep_methods and v5_best != "topo_v4") else [v5_best]

        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.15]}
        )

        # Left Panel: Stacked Simplex Alpha [Local, Parent, Root] per regime
        n_p = len(pair)
        bar_w = 0.34 if n_p == 2 else 0.50
        x_base = np.arange(len(self.present_regs))
        tier_colors = ("#0072B2", "#E69F00", "#009E73")
        tier_names = ("Local Head", "Parent Head", "Root Head")

        for p_idx, mid in enumerate(pair):
            offset = (p_idx - (n_p - 1) / 2.0) * (bar_w + 0.04)
            alphas = np.zeros((len(self.present_regs), 3), dtype=float)
            for r_idx, reg in enumerate(self.present_regs):
                vals = []
                for s in self.detected_seeds:
                    a = self.rows.get((s, reg, mid), {}).get("diagnostics", {}).get("mean_simplex_alpha")
                    if a and len(a) == 3:
                        vals.append(a)
                if vals:
                    alphas[r_idx] = np.mean(vals, axis=0)

            bottom = np.zeros(len(self.present_regs))
            for k in range(3):
                ax1.bar(
                    x_base + offset, alphas[:, k], width=bar_w, bottom=bottom,
                    color=tier_colors[k], alpha=0.92 if p_idx == 0 else 0.65,
                    edgecolor="#1E293B" if n_p == 2 and p_idx == 1 else "#FFFFFF",
                    linewidth=0.8,
                    hatch="//" if n_p == 2 and p_idx == 1 else None,
                    label=tier_names[k] if p_idx == 0 else None,
                )
                bottom += alphas[:, k]

        ax1.set_xticks(x_base)
        ax1.set_xticklabels([REGIME_LABELS.get(r, r) for r in self.present_regs])
        ax1.set_ylim(0.0, 1.06)
        ax1.set_ylabel("Mean Simplex Routing Weight")
        if len(pair) == 2:
            title_sub = f"Solid: {self._display_name(pair[0])} | Hatched: {self._display_name(pair[1])}"
        else:
            title_sub = self._display_name(pair[0])
        ax1.set_title(f"3-Tier Simplex Routing\n{title_sub}", fontsize=10.0, pad=24)
        ax1.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
            frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.0,
        )
        ax1.grid(True, axis="y", alpha=0.7)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Right Panel: Global Root Accuracy vs. Mean Cluster Churn across FedHEP configs
        hep_sorted = sorted(
            hep_methods,
            key=lambda m: float(np.nanmean(stats[m]["reg_glob_mean"])) if np.any(np.isfinite(stats[m]["reg_glob_mean"])) else -1.0,
        )
        shown_hep = hep_sorted[-10:] if len(hep_sorted) > 10 else hep_sorted
        if "topo_v4" in hep_methods and "topo_v4" not in shown_hep:
            shown_hep = ["topo_v4"] + shown_hep[1:]
        y_pos = np.arange(len(shown_hep))
        globs, churns, lbls = [], [], []
        for mid in shown_hep:
            g_vals, c_vals = [], []
            for s in self.detected_seeds:
                for reg in self.present_regs:
                    entry = self.rows.get((s, reg, mid), {})
                    if "global_acc" in entry:
                        g_vals.append(float(entry["global_acc"]))
                    c = entry.get("diagnostics", {}).get("cluster_churn_mean")
                    if c is not None:
                        c_vals.append(float(c))
            globs.append(float(np.mean(g_vals)) if g_vals else 0.0)
            churns.append(float(np.mean(c_vals)) if c_vals else 0.0)
            lbls.append(self._display_name(mid))

        bars_g = ax2.barh(y_pos - 0.17, globs, height=0.32, color="#0072B2", label="Mean Global Root Acc (%)")
        ax2_top = ax2.twiny()
        bars_c = ax2_top.barh(y_pos + 0.17, churns, height=0.32, color="#D55E00", alpha=0.82, label="Mean Cluster Churn")

        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(lbls)
        ax2.set_xlabel("Mean Global Root Accuracy (%)", color="#0072B2")
        ax2_top.set_xlabel("Mean Cluster Churn (Lower = More Stable)", color="#D55E00")
        ax2.set_title("Global Representation vs. Cluster Stability", pad=26)
        ax2.grid(True, axis="x", alpha=0.6)
        ax2.spines["right"].set_visible(False)
        ax2_top.spines["right"].set_visible(False)

        for b, v in zip(bars_g, globs):
            ax2.text(v + 0.4, b.get_y() + b.get_height() / 2.0, f"{v:.1f}%", va="center", ha="left", fontsize=7.8, color="#0072B2")
        for b, v in zip(bars_c, churns):
            ax2_top.text(v + 0.008, b.get_y() + b.get_height() / 2.0, f"{v:.2f}", va="center", ha="left", fontsize=7.8, color="#D55E00")
        if globs:
            ax2.set_xlim(0.0, max(globs) * 1.18)
        if churns and max(churns) > 0:
            ax2_top.set_xlim(0.0, max(churns) * 1.25)

        fig.suptitle(
            f"{self.dataset.upper()} FedHEP Internal Routing & Stability Diagnostics",
            fontsize=12.5, fontweight="bold", y=1.03,
        )
        fig.tight_layout(w_pad=3.2)
        return self._save_fig(fig, "hep_diagnostics")

    def generate_all(self) -> List[str]:
        """Generate all 5 figures cleanly and return saved file paths."""
        if not self.present_regs or not self.ordered_methods:
            return []
        saved: List[str] = []
        saved.extend(self.plot_regime_profile())
        saved.extend(self.plot_lever_ablation_delta())
        saved.extend(self.plot_pareto_acc_b10())
        saved.extend(self.plot_convergence_curves())
        saved.extend(self.plot_hep_diagnostics())
        return saved


def generate_v5_visualizations(
    out_root: str,
    dataset: str = "cifar100",
    seeds: Optional[Sequence[int]] = None,
    baselines_dir: Optional[str] = None,
    method_order: Optional[Sequence[str]] = None,
    formats: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    """Generate the complete FedHEP v5 visualization suite for a given `--out-root`."""
    vis = V5ExperimentVisualizer(
        out_root=out_root,
        dataset=dataset,
        seeds=seeds,
        baselines_dir=baselines_dir,
        method_order=method_order,
        formats=formats,
    )
    paths = vis.generate_all()
    print(f"[v5_visualizer] Generated {len(paths)} plot file(s) under {vis.plots_dir}", flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description="Generate FedHEP v5/v5.1 experiment charts.")
    parser.add_argument("--out-root", required=True, help="Experiment root containing jobs/ subdir")
    parser.add_argument("--dataset", default="cifar100", choices=["cifar100", "femnist"])
    parser.add_argument("--seeds", default="42", help="Comma-separated seeds")
    parser.add_argument("--baselines-dir", default=None, help="Optional read-only baselines jobs dir")
    parser.add_argument("--methods", default=None, help="Optional comma-separated method order")
    parser.add_argument("--formats", default="png,pdf", help="Output formats (e.g. png,pdf)")
    args = parser.parse_args()

    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    method_order = [m.strip() for m in args.methods.split(",") if m.strip()] if args.methods else None
    formats = tuple(f.strip() for f in args.formats.split(",") if f.strip())

    generate_v5_visualizations(
        out_root=args.out_root,
        dataset=args.dataset,
        seeds=seed_list,
        baselines_dir=args.baselines_dir,
        method_order=method_order,
        formats=formats,
    )


if __name__ == "__main__":
    main()
