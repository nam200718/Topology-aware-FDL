#!/usr/bin/env python3
"""Read-only summarizer for the isolated submitted FedHEP (topo) AAMAS rebuttal suite.

Reads `<out_root>/jobs/rebuttal_cifar100_<regime>_s<seed>.json` and optionally
loads cached baseline checkpoints from `--baselines-dir` (strictly read-only)
to produce:
  - `<out_root>/tables/REBUTTAL_SUBMITTED_RESULTS.md`
  - `<out_root>/tables/rebuttal_summary.json`
"""
import argparse
import json
import os
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

REGIME_ORDER = ("iid", "mild", "moderate", "severe", "extreme")
REGIME_LABELS = {
    "iid": "IID (inf)",
    "mild": "Mild (1.0)",
    "moderate": "Mod (0.5)",
    "severe": "Sev (0.1)",
    "extreme": "Ext (0.05)",
}
BASELINE_ORDER = (
    "fedavg",
    "fedavg_ft",
    "fedrs",
    "fedrep",
    "fedbabu",
    "fedrod",
    "ifca",
    "ditto",
)
METHOD_LABELS = {
    "fedavg": "FedAvg",
    "fedavg_ft": "FedAvg-FT",
    "fedrs": "FedRS",
    "fedrep": "FedRep",
    "fedbabu": "FedBABU",
    "fedrod": "FedRoD",
    "ifca": "IFCA (K=3)",
    "ditto": "Ditto",
    "topo": "Submitted FedHEP (topo)",
    "topo_no_aclm": "Submitted w/o ACLM",
    "topo_no_parent": "Submitted w/o Parent",
}


def _atomic_write_text(path: str, text: str):
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=parent, delete=False, prefix=f".{os.path.basename(path)}.", suffix=".tmp"
        ) as f:
            tmp_path = f.name
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except OSError:
        with open(path, "w") as f:
            f.write(text)


def _atomic_write_json(path: str, payload: Dict[str, Any]):
    _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _load_json_readonly(path: str) -> Optional[Dict[str, Any]]:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _resolve_baselines_jobs_dir(baselines_dir: Optional[str]) -> Optional[str]:
    if not baselines_dir or not os.path.isdir(baselines_dir):
        return None
    nested = os.path.join(baselines_dir, "jobs")
    if os.path.isdir(nested):
        return nested
    return baselines_dir


def _load_rebuttal_and_baselines(
    out_root: str,
    baselines_dir: Optional[str],
    seed: int,
) -> Tuple[List[str], Dict[Tuple[str, str], Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]], int]:
    """Load rebuttal job files and optional read-only baselines for `seed`."""
    jobs_dir = os.path.join(out_root, "jobs")
    rebuttal_rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    present_regs: List[str] = []

    for reg in REGIME_ORDER:
        path = os.path.join(jobs_dir, f"rebuttal_cifar100_{reg}_s{seed}.json")
        data = _load_json_readonly(path)
        if not data:
            continue
        methods = data.get("methods", {})
        if isinstance(methods, dict) and methods:
            present_regs.append(reg)
            for mid, entry in methods.items():
                if isinstance(entry, dict):
                    rebuttal_rows[(reg, mid)] = entry

    if not present_regs:
        present_regs = list(REGIME_ORDER)

    baseline_jobs_dir = _resolve_baselines_jobs_dir(baselines_dir)
    baseline_rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    baseline_files_loaded = 0
    if baseline_jobs_dir:
        for reg in present_regs:
            bpath = os.path.join(baseline_jobs_dir, f"t1b_cifar100_{reg}_s{seed}.json")
            bdata = _load_json_readonly(bpath)
            if not bdata:
                continue
            baseline_files_loaded += 1
            for mid, entry in bdata.get("methods", {}).items():
                if mid in BASELINE_ORDER and isinstance(entry, dict):
                    baseline_rows[(reg, mid)] = entry

    return present_regs, rebuttal_rows, baseline_rows, baseline_files_loaded


def _extract_proto_metrics(entry: Optional[Dict[str, Any]], proto: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not entry:
        return None, None, None
    sec = float(entry["seconds"]) if "seconds" in entry else None
    block = entry.get(proto)
    if not isinstance(block, dict):
        return None, None, sec
    mean_v = float(block["mean"]) if "mean" in block else None
    b10_v = float(block["bottom10"]) if "bottom10" in block else None
    return mean_v, b10_v, sec


def _build_comparison_table(
    proto: str,
    title: str,
    regs: List[str],
    merged_rows: Dict[Tuple[str, str], Dict[str, Any]],
    method_order: List[str],
) -> Tuple[List[str], Dict[str, Any]]:
    """Build markdown lines and structured stats for one evaluation protocol."""
    lines = [f"### {title}\n"]
    mean_label = f"{len(regs)}-Reg Mean Acc"
    b10_label = f"{len(regs)}-Reg Mean B10"
    header = "| Method | " + " | ".join(REGIME_LABELS.get(r, r) for r in regs) + f" | {mean_label} | {b10_label} | s/run |"
    sep = "| :--- | " + " | ".join([":-:"] * (len(regs) + 3)) + " |"
    lines.extend([header, sep])

    summary: Dict[str, Any] = {}
    for mid in method_order:
        if not any((reg, mid) in merged_rows for reg in regs):
            continue
        label = METHOD_LABELS.get(mid, mid)
        row_cells: List[str] = []
        acc_vals: List[float] = []
        b10_vals: List[float] = []
        sec_vals: List[float] = []
        per_reg: Dict[str, Any] = {}

        for reg in regs:
            mean_v, b10_v, sec_v = _extract_proto_metrics(merged_rows.get((reg, mid)), proto)
            if mean_v is not None and b10_v is not None:
                row_cells.append(f"{mean_v:.2f} / {b10_v:.2f}")
                acc_vals.append(mean_v)
                b10_vals.append(b10_v)
                per_reg[reg] = {"mean": round(mean_v, 2), "bottom10": round(b10_v, 2)}
            elif mean_v is not None:
                row_cells.append(f"{mean_v:.2f} / n/a")
                acc_vals.append(mean_v)
                per_reg[reg] = {"mean": round(mean_v, 2), "bottom10": None}
            else:
                row_cells.append("n/a")
            if sec_v is not None:
                sec_vals.append(sec_v)

        mean_acc = round(float(np.mean(acc_vals)), 2) if acc_vals else None
        mean_b10 = round(float(np.mean(b10_vals)), 2) if b10_vals else None
        mean_sec = round(float(np.mean(sec_vals)), 1) if sec_vals else None

        bold = mid == "topo"
        fmt_cell = (lambda s: f"**{s}**" if bold else s)
        m_str = fmt_cell(f"{mean_acc:.2f}%") if mean_acc is not None else "n/a"
        b_str = fmt_cell(f"{mean_b10:.2f}%") if mean_b10 is not None else "n/a"
        s_str = f"{mean_sec:.1f}" if mean_sec is not None else "n/a"

        lines.append(f"| {fmt_cell(label)} | " + " | ".join(row_cells) + f" | {m_str} | {b_str} | {s_str} |")
        summary[mid] = {
            "label": label,
            "per_regime": per_reg,
            "mean_acc": mean_acc,
            "mean_bottom10": mean_b10,
            "mean_seconds": mean_sec,
        }
    lines.append("")
    return lines, summary


def _build_ablation_section(
    regs: List[str],
    rebuttal_rows: Dict[Tuple[str, str], Dict[str, Any]],
) -> Tuple[List[str], Dict[str, Any]]:
    """Build 2x2 Matched N=15 ablation table isolating training ACLM, inference masking, and Parent head."""
    lines = [
        "## Table 2 — Matched N=15 2x2 Ablation (Training ACLM vs. Inference Masking vs. Parent Head)\n",
        "| Variant (Eval Protocol) | Train ACLM | Infer Mask | "
        + " | ".join(REGIME_LABELS.get(r, r) for r in regs)
        + f" | {len(regs)}-Reg Mean Acc |",
        "| :--- | :-: | :-: | " + " | ".join([":-:"] * (len(regs) + 1)) + " |",
    ]

    variant_specs = [
        ("topo", "open", "Submitted FedHEP (Open-Set)", "ON", "OFF"),
        ("topo", "closed", "Submitted FedHEP (Closed-Set)", "ON", "ON"),
        ("topo_no_aclm", "open", "w/o ACLM (Open-Set)", "OFF", "OFF"),
        ("topo_no_aclm", "closed", "w/o ACLM (Closed-Set)", "OFF", "ON"),
        ("topo_no_parent", "open", "w/o Parent Head (Open-Set)", "ON", "OFF"),
        ("topo_no_parent", "closed", "w/o Parent Head (Closed-Set)", "ON", "ON"),
    ]

    variants_summary: Dict[str, Any] = {}
    for mid, proto, label, aclm_flag, infer_flag in variant_specs:
        if not any((reg, mid) in rebuttal_rows for reg in regs):
            continue
        cells: List[str] = []
        vals: List[float] = []
        per_reg: Dict[str, Optional[float]] = {}
        for reg in regs:
            mv, b10v, _ = _extract_proto_metrics(rebuttal_rows.get((reg, mid)), proto)
            if mv is not None and b10v is not None:
                cells.append(f"{mv:.2f} / {b10v:.2f}")
                vals.append(mv)
                per_reg[reg] = round(mv, 2)
            else:
                cells.append("n/a")
                per_reg[reg] = None
        m_acc = round(float(np.mean(vals)), 2) if vals else None
        m_str = f"{m_acc:.2f}%" if m_acc is not None else "n/a"
        lines.append(f"| {label} | {aclm_flag} | {infer_flag} | " + " | ".join(cells) + f" | {m_str} |")
        variants_summary[f"{mid}_{proto}"] = {"per_regime_acc": per_reg, "mean_acc": m_acc}

    delta_specs = [
        ("Pure Inference Masking (topo Closed - topo Open)", ("topo", "closed"), ("topo", "open")),
        ("Pure Training ACLM (topo Open - w/o ACLM Open)", ("topo", "open"), ("topo_no_aclm", "open")),
        ("Parent Coalition Head (topo Open - w/o Parent Open)", ("topo", "open"), ("topo_no_parent", "open")),
    ]
    deltas_summary: Dict[str, Any] = {}
    for dlabel, (m_a, p_a), (m_b, p_b) in delta_specs:
        if not (any((r, m_a) in rebuttal_rows for r in regs) and any((r, m_b) in rebuttal_rows for r in regs)):
            continue
        dcells: List[str] = []
        dvals: List[float] = []
        d_per_reg: Dict[str, Optional[float]] = {}
        for reg in regs:
            va, _, _ = _extract_proto_metrics(rebuttal_rows.get((reg, m_a)), p_a)
            vb, _, _ = _extract_proto_metrics(rebuttal_rows.get((reg, m_b)), p_b)
            if va is not None and vb is not None:
                diff = round(va - vb, 2)
                dcells.append(f"{diff:+.2f} pp")
                dvals.append(diff)
                d_per_reg[reg] = diff
            else:
                dcells.append("n/a")
                d_per_reg[reg] = None
        mean_d = round(float(np.mean(dvals)), 2) if dvals else None
        md_str = f"**{mean_d:+.2f} pp**" if mean_d is not None else "n/a"
        lines.append(f"| **{dlabel}** | -- | -- | " + " | ".join(dcells) + f" | {md_str} |")
        deltas_summary[dlabel] = {"per_regime_pp": d_per_reg, "mean_pp": mean_d}

    lines.append("")
    return lines, {"variants": variants_summary, "deltas": deltas_summary}


def _build_churn_section(
    regs: List[str],
    rebuttal_rows: Dict[Tuple[str, str], Dict[str, Any]],
) -> Tuple[List[str], Dict[str, Any]]:
    """Build Table 3 cluster-stability and churn telemetry across regimes."""
    lines = [
        "## Table 3 — Submitted FedHEP (topo) Cluster Stability & Churn Telemetry\n",
        "| Regime | Re-Cluster Events | Mean Churn / Event | Churn / Round | Mean Simplex Alpha [local, parent, root] |",
        "| :--- | :-: | :-: | :-: | :-: |",
    ]
    churn_summary: Dict[str, Any] = {}
    all_diags: Dict[str, Dict[str, Any]] = {}

    for reg in regs:
        for mid in ("topo", "topo_no_aclm", "topo_no_parent"):
            entry = rebuttal_rows.get((reg, mid))
            if entry and isinstance(entry.get("diagnostics"), dict):
                all_diags.setdefault(mid, {})[reg] = entry["diagnostics"]

        entry = rebuttal_rows.get((reg, "topo"))
        diag = entry.get("diagnostics", {}) if entry else {}
        events = diag.get("num_recluster_events")
        churn_ev = diag.get("cluster_churn_mean")
        churn_rd = diag.get("cluster_churn_per_round")
        alpha = diag.get("mean_simplex_alpha")

        ev_str = f"{int(events)}" if events is not None else "n/a"
        ce_str = f"{float(churn_ev):.4f} ({100.0 * float(churn_ev):.1f}%)" if churn_ev is not None else "n/a"
        cr_str = f"{float(churn_rd):.4f} ({100.0 * float(churn_rd):.2f}%)" if churn_rd is not None else "n/a"
        al_str = (
            "[" + ", ".join(f"{float(x):.3f}" for x in alpha) + "]"
            if isinstance(alpha, (list, tuple)) and len(alpha) == 3
            else "n/a"
        )
        lines.append(f"| {REGIME_LABELS.get(reg, reg)} | {ev_str} | {ce_str} | {cr_str} | {al_str} |")
        churn_summary[reg] = {
            "num_recluster_events": int(events) if events is not None else None,
            "cluster_churn_mean": round(float(churn_ev), 4) if churn_ev is not None else None,
            "cluster_churn_per_round": round(float(churn_rd), 4) if churn_rd is not None else None,
            "mean_simplex_alpha": [round(float(x), 4) for x in alpha] if isinstance(alpha, (list, tuple)) else None,
        }

    lines.append("")
    return lines, {"topo": churn_summary, "by_method": all_diags}


def summarize(
    out_root: str,
    baselines_dir: Optional[str] = None,
    seed: int = 42,
    md_filename: str = "REBUTTAL_SUBMITTED_RESULTS.md",
    json_filename: str = "rebuttal_summary.json",
) -> str:
    """Summarize isolated rebuttal jobs and optional read-only baselines into Markdown & JSON."""
    regs, rebuttal_rows, baseline_rows, b_count = _load_rebuttal_and_baselines(
        out_root=out_root,
        baselines_dir=baselines_dir,
        seed=seed,
    )

    merged_rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    merged_rows.update(baseline_rows)
    for key, val in rebuttal_rows.items():
        merged_rows[key] = val

    ablation_only = {"topo_no_aclm", "topo_no_parent"}
    table1_methods = list(BASELINE_ORDER) + ["topo"]
    extra_table1 = sorted({m for (_, m) in rebuttal_rows.keys()} - set(table1_methods) - ablation_only)
    table1_methods.extend(extra_table1)

    md_lines = [
        f"# Submitted FedHEP (`topo`) — Isolated AAMAS Rebuttal Results (CIFAR-100, ResNet-9, seed={seed})\n",
        f"- **Rebuttal Output Root:** `{out_root}`",
        f"- **Read-Only Baselines Source:** `{_resolve_baselines_jobs_dir(baselines_dir) or 'none provided'}` ({b_count} file(s) loaded)",
        "- **Protocol:** Strict IEEE `fp32` (`allow_tf32=False`), `N=15`, `E=3`, `B=32`, Matched Open-Set (Primary) & Matched Closed-Set (Secondary)\n",
        "## Table 1 — Submitted FedHEP (`topo`) vs. Baselines (Acc / Bottom-10%)\n",
    ]

    t1_open_lines, t1_open_sum = _build_comparison_table(
        proto="open",
        title="Table 1A — Matched Open-Set (Primary: Unmasked over All 100 Classes)",
        regs=regs,
        merged_rows=merged_rows,
        method_order=table1_methods,
    )
    t1_closed_lines, t1_closed_sum = _build_comparison_table(
        proto="closed",
        title="Table 1B — Matched Closed-Set (Secondary: Active-Class Mask Applied Uniformly)",
        regs=regs,
        merged_rows=merged_rows,
        method_order=table1_methods,
    )
    t2_lines, t2_sum = _build_ablation_section(regs=regs, rebuttal_rows=rebuttal_rows)
    t3_lines, t3_sum = _build_churn_section(regs=regs, rebuttal_rows=rebuttal_rows)

    md_lines.extend(t1_open_lines)
    md_lines.extend(t1_closed_lines)
    md_lines.extend(t2_lines)
    md_lines.extend(t3_lines)

    tables_dir = os.path.join(out_root, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    md_path = os.path.join(tables_dir, md_filename)
    json_path = os.path.join(tables_dir, json_filename)

    _atomic_write_text(md_path, "\n".join(md_lines) + "\n")
    _atomic_write_json(
        json_path,
        {
            "seed": int(seed),
            "regimes": regs,
            "baselines_dir_readonly": _resolve_baselines_jobs_dir(baselines_dir),
            "baselines_files_loaded": b_count,
            "table1_open": t1_open_sum,
            "table1_closed": t1_closed_sum,
            "table2_ablation": t2_sum,
            "table3_churn": t3_sum,
        },
    )
    print(f"[rebuttal_summary] Wrote {md_path} and {json_path}", flush=True)
    return md_path


def main():
    parser = argparse.ArgumentParser(description="Summarize isolated submitted-FedHEP rebuttal results.")
    parser.add_argument("--out-root", required=True, help="Rebuttal output root (contains jobs/)")
    parser.add_argument(
        "--baselines-dir",
        default=None,
        help="Optional read-only directory containing t1b_cifar100_<regime>_s<seed>.json baseline files",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed to summarize (default: 42)")
    args = parser.parse_args()
    summarize(out_root=args.out_root, baselines_dir=args.baselines_dir, seed=args.seed)


if __name__ == "__main__":
    main()
