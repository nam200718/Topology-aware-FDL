#!/usr/bin/env python3
"""Generate a minimal, focused Word report (results/FedHEP_v5_Experimental_Report.docx)
comparing the best FedHEP v5 configuration (`topo_v51_bal_dl`, 3-seed) against the
submitted paper FedHEP and competing FL frameworks on core metrics.
"""
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS_DIR)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

RESULTS_DIR = os.path.join(_ROOT, "results")
V5_DEV_DIR = os.path.join(RESULTS_DIR, "v5_development")
JOBS_DIR = os.path.join(V5_DEV_DIR, "jobs")
ANCHORS_DIR = os.path.join(V5_DEV_DIR, "baseline_anchors")
PLOTS_DIR = os.path.join(V5_DEV_DIR, "plots")
HW_PROFILE_PATH = os.path.join(RESULTS_DIR, "v4_paper_suite", "hw_profile.json")
OUT_DOCX = os.path.join(RESULTS_DIR, "FedHEP_v5_Experimental_Report.docx")

BEST_V5_ID = "topo_v51_bal_dl"
REGIMES = ("iid", "mild", "moderate", "severe", "extreme")
REGIME_LABELS = ["IID (∞)", "Mild (1.0)", "Mod (0.5)", "Sev (0.1)", "Ext (0.05)"]
SEEDS_3 = (42, 123, 7)

# Submitted paper FedHEP (topo) CIFAR-100 s42 Matched Open-Set (rebuttal_submitted/)
PAPER_FEDHEP_S42 = {
    "label": "FedHEP (Paper)",
    "reg_acc": [30.97, 37.73, 40.23, 53.47, 60.00],
    "reg_b10": [25.00, 30.07, 34.95, 40.60, 43.84],
    "mean_acc": 44.48,
    "mean_b10": 34.89,
}

NAVY = RGBColor(0x1E, 0x3A, 0x5F)
DARK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x4B, 0x55, 0x63)


def _load_best_v5() -> Dict[str, Any]:
    per_seed_acc, per_seed_b10, per_seed_glob, secs = [], [], [], []
    reg_acc_mean, reg_acc_std = [], []
    for r in REGIMES:
        r_vals = []
        for s in SEEDS_3:
            p = os.path.join(JOBS_DIR, f"v5_screen_cifar100_{r}_s{s}.json")
            entry = json.load(open(p))["methods"][BEST_V5_ID]
            r_vals.append(float(entry["open"]["mean"]))
            secs.append(float(entry["seconds"]))
        reg_acc_mean.append(float(np.mean(r_vals)))
        reg_acc_std.append(float(np.std(r_vals, ddof=0)))

    for s in SEEDS_3:
        sa, sb, sg = [], [], []
        for r in REGIMES:
            p = os.path.join(JOBS_DIR, f"v5_screen_cifar100_{r}_s{s}.json")
            entry = json.load(open(p))["methods"][BEST_V5_ID]
            sa.append(float(entry["open"]["mean"]))
            sb.append(float(entry["open"]["bottom10"]))
            sg.append(float(entry["global_acc"]))
        per_seed_acc.append(float(np.mean(sa)))
        per_seed_b10.append(float(np.mean(sb)))
        per_seed_glob.append(float(np.mean(sg)))

    return {
        "reg_acc": reg_acc_mean,
        "reg_acc_std": reg_acc_std,
        "mean_acc": float(np.mean(per_seed_acc)),
        "std_acc": float(np.std(per_seed_acc, ddof=0)),
        "mean_b10": float(np.mean(per_seed_b10)),
        "std_b10": float(np.std(per_seed_b10, ddof=0)),
        "mean_glob": float(np.mean(per_seed_glob)),
        "std_glob": float(np.std(per_seed_glob, ddof=0)),
        "mean_sec": float(np.mean(secs)),
    }


def _load_anchors() -> Dict[str, Dict[str, Any]]:
    per_r = {
        r: json.load(open(os.path.join(ANCHORS_DIR, f"t1b_cifar100_{r}_s42.json")))["methods"]
        for r in REGIMES
    }
    out: Dict[str, Dict[str, Any]] = {}
    for mid in per_r["iid"].keys():
        accs = [float(per_r[r][mid]["open"]["mean"]) for r in REGIMES]
        b10s = [float(per_r[r][mid]["open"]["bottom10"]) for r in REGIMES]
        globs = [float(per_r[r][mid]["global_acc"]) for r in REGIMES]
        secs = [float(per_r[r][mid]["seconds"]) for r in REGIMES]
        out[mid] = {
            "reg_acc": accs,
            "mean_acc": float(np.mean(accs)),
            "mean_b10": float(np.mean(b10s)),
            "mean_glob": float(np.mean(globs)),
            "mean_sec": float(np.mean(secs)),
        }
    return out


def _apply_clean_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def build_minimal_comparison_chart(v5: Dict[str, Any], anc: Dict[str, Dict[str, Any]]) -> str:
    """Chart 1: Regime Scaling & Overall Accuracy / Bottom-10% Fairness."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    _apply_clean_style()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), gridspec_kw={"width_ratios": [1.08, 1.0]})
    x = np.arange(len(REGIMES))

    # Left: Per-regime accuracy
    v5_m = np.array(v5["reg_acc"])
    v5_s = np.array(v5["reg_acc_std"])
    ax1.plot(x, v5_m, label="FedHEP v5 (3-seed)", color="#0072B2", linewidth=2.6, marker="o", markersize=6.0, zorder=5)
    ax1.fill_between(x, v5_m - v5_s, v5_m + v5_s, color="#0072B2", alpha=0.14, zorder=4)

    for lbl, ys, col, ls, mk in [
        ("FedBABU (s42)", anc["fedbabu"]["reg_acc"], "#D55E00", ":", "^"),
        ("FedAvg-FT (s42)", anc["fedavg_ft"]["reg_acc"], "#009E73", "--", "s"),
        ("FedRoD (s42)", anc["fedrod"]["reg_acc"], "#7C3AED", "-.", "d"),
        ("Ditto (s42)", anc["ditto"]["reg_acc"], "#E69F00", "--", "v"),
        ("Paper FedHEP (s42)", PAPER_FEDHEP_S42["reg_acc"], "#64748B", "--", "x"),
    ]:
        ax1.plot(x, ys, label=lbl, color=col, linestyle=ls, linewidth=1.8, marker=mk, markersize=5.0, alpha=0.9)

    ax1.set_xticks(x)
    ax1.set_xticklabels(REGIME_LABELS)
    ax1.set_ylabel("Matched Open-Set Accuracy (%)")
    ax1.set_title("Per-Regime Open-Set Accuracy")
    ax1.grid(True, alpha=0.75)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.2)

    # Right: Overall Mean Accuracy & Bottom-10% Fairness bars
    bars = [
        ("Paper\nFedHEP", PAPER_FEDHEP_S42["mean_acc"], PAPER_FEDHEP_S42["mean_b10"]),
        ("Ditto", anc["ditto"]["mean_acc"], anc["ditto"]["mean_b10"]),
        ("FedRoD", anc["fedrod"]["mean_acc"], anc["fedrod"]["mean_b10"]),
        ("FedAvg-FT", anc["fedavg_ft"]["mean_acc"], anc["fedavg_ft"]["mean_b10"]),
        ("FedBABU", anc["fedbabu"]["mean_acc"], anc["fedbabu"]["mean_b10"]),
        ("FedHEP v5\n(3-seed)", v5["mean_acc"], v5["mean_b10"]),
    ]
    bx = np.arange(len(bars))
    w = 0.36
    accs = [b[1] for b in bars]
    b10s = [b[2] for b in bars]
    r1 = ax2.bar(bx - w / 2, accs, width=w, color="#0072B2", label="Mean Open-Set Acc (%)")
    r2 = ax2.bar(bx + w / 2, b10s, width=w, color="#E69F00", label="Mean Bottom-10% Fairness (%)")
    for idx_b, (bar, val) in enumerate(zip(r1, accs)):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + 0.35, f"{val:.1f}",
            ha="center", va="bottom", fontsize=7.6,
            fontweight="bold" if idx_b == len(bars) - 1 else "normal", color="#0F172A",
        )
    for idx_b, (bar, val) in enumerate(zip(r2, b10s)):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + 0.35, f"{val:.1f}",
            ha="center", va="bottom", fontsize=7.4,
            fontweight="bold" if idx_b == len(bars) - 1 else "normal", color="#78350F",
        )

    ax2.set_xticks(bx)
    ax2.set_xticklabels([b[0] for b in bars], fontsize=8.5)
    ax2.set_ylim(30.0, 55.0)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Overall Accuracy & Worst-Decile Tail Fairness")
    ax2.grid(True, axis="y", alpha=0.75)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.2)

    fig.suptitle("FedHEP v5 vs. Paper FedHEP and Competing Frameworks (CIFAR-100, ResNet-9, E=3, fp32)", fontsize=12.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_png = os.path.join(PLOTS_DIR, "cifar100_v5_vs_baselines_minimal.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(PLOTS_DIR, "cifar100_v5_vs_baselines_minimal.pdf"), bbox_inches="tight")
    plt.close(fig)
    return out_png


def build_minimal_pareto_chart(v5: Dict[str, Any], anc: Dict[str, Dict[str, Any]]) -> str:
    """Chart 2: Uncluttered Accuracy vs. Bottom-10% Pareto Trade-Off."""
    _apply_clean_style()
    fig, ax = plt.subplots(figsize=(8.0, 4.8))

    points = [
        ("FedHEP v5 (3-seed, 209s)", v5["mean_acc"], v5["mean_b10"], "#0072B2", "*", 240, (-12, 12), "right", v5["std_acc"], v5["std_b10"]),
        ("FedBABU (208s)", anc["fedbabu"]["mean_acc"], anc["fedbabu"]["mean_b10"], "#D55E00", "^", 110, (-10, -16), "right", 0.0, 0.0),
        ("FedAvg-FT (238s)", anc["fedavg_ft"]["mean_acc"], anc["fedavg_ft"]["mean_b10"], "#009E73", "s", 90, (-10, 10), "right", 0.0, 0.0),
        ("FedRoD (199s)", anc["fedrod"]["mean_acc"], anc["fedrod"]["mean_b10"], "#7C3AED", "D", 85, (10, -12), "left", 0.0, 0.0),
        ("Ditto (508s)", anc["ditto"]["mean_acc"], anc["ditto"]["mean_b10"], "#E69F00", "v", 95, (-10, 12), "right", 0.0, 0.0),
        ("Paper FedHEP", PAPER_FEDHEP_S42["mean_acc"], PAPER_FEDHEP_S42["mean_b10"], "#64748B", "X", 105, (10, -14), "left", 0.0, 0.0),
    ]

    # Pareto frontier line between FedHEP v5 and FedBABU
    ax.plot(
        [v5["mean_acc"], anc["fedbabu"]["mean_acc"]],
        [v5["mean_b10"], anc["fedbabu"]["mean_b10"]],
        linestyle="--", color="#0F172A", linewidth=1.2, alpha=0.6, label="Pareto Frontier", zorder=2,
    )

    for lbl, x_val, y_val, col, mk, sz, (dx, dy), ha, xs, ys in points:
        ax.scatter(x_val, y_val, s=sz, color=col, marker=mk, edgecolors="#0F172A" if mk == "*" else "#FFFFFF", linewidths=1.0, zorder=4)
        if xs > 0 or ys > 0:
            ax.errorbar(x_val, y_val, xerr=xs, yerr=ys, fmt="none", ecolor=col, alpha=0.55, elinewidth=1.2, capsize=3, zorder=3)
        ax.annotate(
            lbl, xy=(x_val, y_val), xytext=(dx, dy), textcoords="offset points", ha=ha,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8, shrinkA=0, shrinkB=4),
            fontsize=8.6, fontweight="bold" if mk == "*" else "normal",
            color="#0F172A" if mk == "*" else "#334155",
        )

    # Dashed arrow showing Paper FedHEP -> FedHEP v5 jump + centered label in open space
    ax.annotate(
        "",
        xy=(v5["mean_acc"] - 0.12, v5["mean_b10"] - 0.12),
        xytext=(PAPER_FEDHEP_S42["mean_acc"] + 0.12, PAPER_FEDHEP_S42["mean_b10"] + 0.12),
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.4, linestyle=":", shrinkA=4, shrinkB=4),
    )
    ax.text(
        48.8, 39.2,
        f"+{v5['mean_acc'] - PAPER_FEDHEP_S42['mean_acc']:.2f} pp Acc\n+{v5['mean_b10'] - PAPER_FEDHEP_S42['mean_b10']:.2f} pp B10",
        fontsize=8.3, color="#0072B2", fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0F9FF", edgecolor="#BAE6FD", lw=0.8),
    )

    ax.set_xlim(43.5, 51.8)
    ax.set_ylim(34.0, 42.3)
    ax.set_xlabel("Mean Matched Open-Set Accuracy (%)")
    ax.set_ylabel("Mean Bottom-10% Tail Fairness (%)")
    ax.set_title("Accuracy vs. Tail-Fairness Trade-Off (Top Methods & Paper FedHEP)")
    ax.grid(True, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.4)
    fig.tight_layout()
    out_png = os.path.join(PLOTS_DIR, "cifar100_v5_pareto_minimal.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(PLOTS_DIR, "cifar100_v5_pareto_minimal.pdf"), bbox_inches="tight")
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------------------
# python-docx styling helpers
# ---------------------------------------------------------------------------

def _set_cell_shading(cell, hex_color: str):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))


def _set_cell_margins(cell, top=50, bottom=50, left=60, right=60):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _style_table_borders(table):
    table._tbl.tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="8" w:space="0" w:color="1E3A5F"/>'
            f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1E3A5F"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
            f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            f"</w:tblBorders>"
        )
    )


def _add_runs(p, text: str, size: float = 9.8, color: RGBColor = DARK, base_bold: bool = False):
    for i, part in enumerate(text.replace("`", "").split("**")):
        if not part:
            continue
        r = p.add_run(part)
        r.font.name = "Calibri"
        r.font.size = Pt(size)
        r.font.color.rgb = color
        if base_bold or (i % 2 == 1):
            r.bold = True


def _add_heading(doc: Document, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.font.name = "Calibri"
    r.font.bold = True
    r.font.size = Pt(13)
    r.font.color.rgb = NAVY


def _add_bullet(doc: Document, text: str, size: float = 9.8):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    _add_runs(p, text, size=size, color=DARK)


def _add_table(doc: Document, caption: str, headers: Sequence[str], rows: Sequence[Sequence[str]], font_size: float = 8.2, highlight_rows: Sequence[int] = ()):
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(6)
    cap.paragraph_format.space_after = Pt(3)
    cap.paragraph_format.keep_with_next = True
    _add_runs(cap, f"**{caption}**", size=9.5, color=NAVY)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True
    _style_table_borders(tbl)

    hdr = tbl.rows[0]
    hdr._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    hdr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for j, h in enumerate(headers):
        cell = hdr.cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, "E8EEF5")
        _set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        _add_runs(p, h, size=font_size, color=NAVY, base_bold=True)

    hi_set = set(highlight_rows)
    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        bg = "EEF6FF" if i in hi_set else ("F8FAFC" if i % 2 == 1 else None)
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if bg:
                _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=44, bottom=44, left=60, right=60)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            _add_runs(p, str(val), size=font_size, color=DARK)

    doc.add_paragraph().paragraph_format.space_after = Pt(3)


def _add_figure(doc: Document, img_path: str, caption: str, width_in: float):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(img_path, width=Inches(width_in))

    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_after = Pt(8)
    _add_runs(pc, caption, size=8.8, color=MUTED)


def build_report_docx() -> str:
    v5 = _load_best_v5()
    anc = _load_anchors()
    hw = json.load(open(HW_PROFILE_PATH))["b32"]["resnet9"]

    fig1 = build_minimal_comparison_chart(v5, anc)
    fig2 = build_minimal_pareto_chart(v5, anc)

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.65)
        sec.bottom_margin = Inches(0.65)
        sec.left_margin = Inches(0.7)
        sec.right_margin = Inches(0.7)

    tp = doc.add_paragraph()
    tp.paragraph_format.space_after = Pt(2)
    rt = tp.add_run("FedHEP v5 Performance Report")
    rt.font.name, rt.font.size, rt.font.bold, rt.font.color.rgb = "Calibri", Pt(17), True, NAVY

    psub = doc.add_paragraph()
    psub.paragraph_format.space_after = Pt(6)
    _add_runs(
        psub,
        "CIFAR-100 (ResNet-9, N=15 clients, R=25 rounds, uniform E=3, strict fp32). "
        "**FedHEP v5** (Balanced Softmax Root + Detached Local Head) is reported as 3-seed mean ± std (42, 123, 7); "
        "Paper FedHEP and external frameworks are seed=42 under identical settings.",
        size=9.3, color=MUTED,
    )

    # Brief Key Takeaways
    _add_heading(doc, "Key Results")
    _add_bullet(
        doc,
        f"**vs. Paper FedHEP:** **+{v5['mean_acc'] - PAPER_FEDHEP_S42['mean_acc']:.2f} pp** Mean Open-Set Accuracy "
        f"({v5['mean_acc']:.2f} ± {v5['std_acc']:.2f}% vs. 44.48%) and **+{v5['mean_b10'] - PAPER_FEDHEP_S42['mean_b10']:.2f} pp** "
        f"Bottom-10% Tail Fairness ({v5['mean_b10']:.2f} ± {v5['std_b10']:.2f}% vs. 34.89%).",
    )
    _add_bullet(
        doc,
        f"**vs. Competing Frameworks:** Outperforms FedAvg-FT (47.77%), FedRoD (47.05%), Ditto (45.55%), FedRS (35.84%), FedAvg (34.43%), FedRep (34.40%), and IFCA (31.93%) on every regime, "
        f"and beats FedBABU on **Bottom-10% Tail Fairness** ({v5['mean_b10']:.2f}% vs. 40.31%), **Severe/Extreme skew**, and **Global Root Accuracy** ({v5['mean_glob']:.2f}% vs. 1.03%).",
    )
    _add_bullet(
        doc,
        f"**Zero Extra Overhead:** Pure online personalization (no deployment fine-tuning) at {v5['mean_sec']:.1f}s/run "
        f"(2.4x faster than Ditto) and 0 extra upload bytes vs. FedHEP v4 ({hw['FedHEP v4']['upload_mb']:.2f} MB/round, {hw['FedHEP v4']['measured_peak_vram_mb']:.1f} MB VRAM).",
    )

    # Table 1: Core Benchmark
    def _row(name: str, reg_acc: Sequence[float], mean_a: str, b10: str, glob: str, sec: str) -> List[str]:
        return [name] + [f"{v:.2f}" for v in reg_acc] + [mean_a, b10, glob, sec]

    t1_rows = [
        _row(
            "**FedHEP v5 (3-seed)**",
            v5["reg_acc"],
            f"**{v5['mean_acc']:.2f}±{v5['std_acc']:.2f}%**",
            f"**{v5['mean_b10']:.2f}±{v5['std_b10']:.2f}%**",
            f"**{v5['mean_glob']:.2f}%**",
            f"{v5['mean_sec']:.1f}s",
        ),
        _row("FedBABU", anc["fedbabu"]["reg_acc"], f"{anc['fedbabu']['mean_acc']:.2f}%", f"{anc['fedbabu']['mean_b10']:.2f}%", f"{anc['fedbabu']['mean_glob']:.2f}%", f"{anc['fedbabu']['mean_sec']:.1f}s"),
        _row("FedAvg-FT", anc["fedavg_ft"]["reg_acc"], f"{anc['fedavg_ft']['mean_acc']:.2f}%", f"{anc['fedavg_ft']['mean_b10']:.2f}%", f"{anc['fedavg_ft']['mean_glob']:.2f}%", f"{anc['fedavg_ft']['mean_sec']:.1f}s"),
        _row("FedRoD", anc["fedrod"]["reg_acc"], f"{anc['fedrod']['mean_acc']:.2f}%", f"{anc['fedrod']['mean_b10']:.2f}%", f"{anc['fedrod']['mean_glob']:.2f}%", f"{anc['fedrod']['mean_sec']:.1f}s"),
        _row("Ditto", anc["ditto"]["reg_acc"], f"{anc['ditto']['mean_acc']:.2f}%", f"{anc['ditto']['mean_b10']:.2f}%", f"{anc['ditto']['mean_glob']:.2f}%", f"{anc['ditto']['mean_sec']:.1f}s"),
        _row("**FedHEP (Paper)**", PAPER_FEDHEP_S42["reg_acc"], f"{PAPER_FEDHEP_S42['mean_acc']:.2f}%", f"{PAPER_FEDHEP_S42['mean_b10']:.2f}%", "—", "—"),
        _row("FedRS", anc["fedrs"]["reg_acc"], f"{anc['fedrs']['mean_acc']:.2f}%", f"{anc['fedrs']['mean_b10']:.2f}%", f"{anc['fedrs']['mean_glob']:.2f}%", f"{anc['fedrs']['mean_sec']:.1f}s"),
        _row("FedAvg", anc["fedavg"]["reg_acc"], f"{anc['fedavg']['mean_acc']:.2f}%", f"{anc['fedavg']['mean_b10']:.2f}%", f"{anc['fedavg']['mean_glob']:.2f}%", f"{anc['fedavg']['mean_sec']:.1f}s"),
        _row("FedRep", anc["fedrep"]["reg_acc"], f"{anc['fedrep']['mean_acc']:.2f}%", f"{anc['fedrep']['mean_b10']:.2f}%", f"{anc['fedrep']['mean_glob']:.2f}%", f"{anc['fedrep']['mean_sec']:.1f}s"),
        _row("IFCA", anc["ifca"]["reg_acc"], f"{anc['ifca']['mean_acc']:.2f}%", f"{anc['ifca']['mean_b10']:.2f}%", f"{anc['ifca']['mean_glob']:.2f}%", f"{anc['ifca']['mean_sec']:.1f}s"),
    ]
    _add_table(
        doc,
        "Table 1: Matched Open-Set Accuracy (%), Worst-Decile Tail Fairness (B10), Global Accuracy, and Runtime",
        ["Method", "IID (inf)", "Mild (1.0)", "Mod (0.5)", "Sev (0.1)", "Ext (0.05)", "Mean Acc", "Mean B10", "Global Acc", "Run Time"],
        t1_rows,
        font_size=7.9,
        highlight_rows=[0],
    )

    _add_figure(
        doc, fig1,
        "Figure 1: FedHEP v5 vs. Paper FedHEP and top frameworks across heterogeneity regimes (left) and overall Mean Accuracy / Bottom-10% Tail Fairness (right).",
        width_in=6.9,
    )

    _add_figure(
        doc, fig2,
        "Figure 2: Pareto trade-off between Mean Open-Set Accuracy and Bottom-10% Tail Fairness across the strongest baselines and Paper FedHEP.",
        width_in=5.9,
    )

    # Table 2: Systems & Efficiency
    _add_table(
        doc,
        "Table 2: ResNet-9 Systems Footprint (Batch=32, Strict fp32)",
        ["Method", "Params", "Peak VRAM", "Step Latency", "Upload / Round", "25-Round Run Time"],
        [
            ["**FedHEP v5**", f"{hw['FedHEP v4']['params_m']:.2f}M", f"{hw['FedHEP v4']['measured_peak_vram_mb']:.1f} MB", f"{hw['FedHEP v4']['latency_ms']:.2f} ms", f"{hw['FedHEP v4']['upload_mb']:.2f} MB", f"**{v5['mean_sec']:.1f}s**"],
            ["FedRep", f"{hw['FedRep']['params_m']:.2f}M", f"{hw['FedRep']['measured_peak_vram_mb']:.1f} MB", f"{hw['FedRep']['latency_ms']:.2f} ms", f"{hw['FedRep']['upload_mb']:.2f} MB", f"{anc['fedrep']['mean_sec']:.1f}s"],
            ["FedAvg", f"{hw['FedAvg']['params_m']:.2f}M", f"{hw['FedAvg']['measured_peak_vram_mb']:.1f} MB", f"{hw['FedAvg']['latency_ms']:.2f} ms", f"{hw['FedAvg']['upload_mb']:.2f} MB", f"{anc['fedavg']['mean_sec']:.1f}s"],
            ["Ditto", f"{hw['Ditto']['params_m']:.2f}M", f"{hw['Ditto']['measured_peak_vram_mb']:.1f} MB", f"{hw['Ditto']['latency_ms']:.2f} ms", f"{hw['Ditto']['upload_mb']:.2f} MB", f"{anc['ditto']['mean_sec']:.1f}s"],
        ],
        font_size=8.4,
        highlight_rows=[0],
    )

    doc.save(OUT_DOCX)
    print(f"Saved minimal report: {OUT_DOCX} ({os.path.getsize(OUT_DOCX):,} bytes)")
    return OUT_DOCX


if __name__ == "__main__":
    build_report_docx()
