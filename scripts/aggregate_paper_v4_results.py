"""Aggregator for the Paper-Matched FedHEP v4 Experiment Suite (Tracks 1..5).

Reads `<FEDHEP_OUT_ROOT>/jobs/*.json`, `<FEDHEP_OUT_ROOT>/hw_profile.json`, and
`outputs/master_experimental_data.json` (if present), and produces:
  - `<FEDHEP_OUT_ROOT>/tables/PAPER_V4_RESULTS.md`
  - `<FEDHEP_OUT_ROOT>/tables/paper_v4_master.json`
  - `<FEDHEP_OUT_ROOT>/tables/latex/table{1,3,4,5,6}_*_v4.tex`
  - `<FEDHEP_OUT_ROOT>/plots/fig{1..6}_*_v4.png`

Usage:
    python scripts/aggregate_paper_v4_results.py
"""
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

REGIME_ORDER = ("iid", "mild", "moderate", "severe", "extreme")
REGIME_LABELS = {
    "iid": "IID (inf)",
    "mild": "Mild (1.0)",
    "moderate": "Mod (0.5)",
    "severe": "Sev (0.1)",
    "extreme": "Ext (0.05)",
}
ATTACK_ORDER = ("label_flip", "sign_flip", "gradient_ascent", "random_noise")
ATTACK_LABELS = {
    "label_flip": "Label Flipping",
    "sign_flip": "Sign Flipping",
    "gradient_ascent": "Gradient Ascent",
    "random_noise": "Gaussian Noise",
}
METHOD_LABELS = {
    "fedavg": "FedAvg",
    "FedAvg": "FedAvg",
    "fedavg_ft": "FedAvg-FT",
    "FedAvg-FT": "FedAvg-FT",
    "fedrs": "FedRS",
    "fedprox": "FedProx",
    "multikrum": "Multi-Krum",
    "scaffold": "SCAFFOLD",
    "fedrep": "FedRep",
    "FedRep": "FedRep",
    "fedbabu": "FedBABU",
    "fedrod": "FedRoD",
    "FedRoD": "FedRoD",
    "ifca": "IFCA (K=3)",
    "IFCA": "IFCA (K=3)",
    "IFCA (K=3)": "IFCA (K=3)",
    "ditto": "Ditto",
    "Ditto": "Ditto",
    "topo": "FedHEP v2",
    "FedHEP v2": "FedHEP v2",
    "topo_v4": "FedHEP v4",
    "FedHEP v4": "FedHEP v4",
    "topo_defended": "Defended FedHEP v2",
    "topo_v4_defended": "Defended FedHEP v4",
    "topo_v4_no_aclm": "v4 w/o ACLM",
    "topo_v4_no_parent": "v4 w/o Parent",
    "topo_v4_no_hungarian": "v4 w/o Hungarian",
    "topo_v4_no_loo_gate": "v4 w/o LOO Gate",
    "topo_v4_k1": "v4 K=1 Coalition",
    "topo_v4_oracle_k3": "v4 K=3 Oracle",
}
PALETTE = [
    "#4C4C4C", "#1F77B4", "#17BECF", "#D62728", "#9467BD",
    "#E377C2", "#8C564B", "#D46241", "#2CA02C", "#BCBD22",
]


def _get_out_root() -> str:
    return os.environ.get("FEDHEP_OUT_ROOT") or os.path.join(_project_root, "outputs", "paper_v4_suite")


def _fmt_ms(vals: List[float]) -> str:
    if not vals:
        return "n/a"
    v = np.asarray(vals, dtype=float)
    if len(v) > 1:
        return f"{v.mean():.2f} +/- {v.std():.2f}"
    return f"{v.mean():.2f}"


def _fmt_tex_ms(vals: List[float]) -> str:
    if not vals:
        return "--"
    v = np.asarray(vals, dtype=float)
    if len(v) > 1:
        return f"{v.mean():.2f} $\\pm$ {v.std():.2f}"
    return f"{v.mean():.2f}"


def _mean_or_none(vals: List[float]) -> Optional[float]:
    return round(float(np.mean(vals)), 2) if vals else None


def _std_or_none(vals: List[float]) -> Optional[float]:
    return round(float(np.std(vals)), 2) if vals else None


def _load_published_paper() -> Dict[str, Any]:
    path = os.path.join(_project_root, "outputs", "master_experimental_data.json")
    if not os.path.exists(path):
        return {}
    try:
        return json.load(open(path)).get("benchmarks", {})
    except Exception:
        return {}


def _lookup_paper_pers(pub: Dict[str, Any], bench_key: str, method: str, regime: str) -> Optional[Dict[str, float]]:
    for r in pub.get(bench_key, []):
        if r.get("method") == method and r.get("regime") == regime:
            return r
    return None


def _lookup_paper_byz(pub: Dict[str, Any], method: str, attack: str, rate: float) -> Optional[Dict[str, float]]:
    for r in pub.get("cifar100_byzantine_robustness", []):
        if (
            r.get("method") == method
            and r.get("attack") == attack
            and abs(float(r.get("byzantine_rate", -1.0)) - float(rate)) < 1e-4
        ):
            return r
    return None


def _load_jobs(jobs_dir: str) -> Dict[str, Any]:
    t1a: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)       # (reg, m) -> rows
    t1b: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    t2_clean: Dict[str, List[Dict[str, Any]]] = defaultdict(list)             # m -> rows
    t2_raw: Dict[Tuple[str, float, str], List[Dict[str, Any]]] = defaultdict(list)  # (atk, q, m) -> rows
    t3: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)        # (reg, m) -> rows
    t4_mn: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)     # (reg, m) -> rows
    t5: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)        # (reg, m) -> rows

    alpha_to_reg = {"0.5": "moderate", "0.1": "severe", "0.05": "extreme"}

    for f in sorted(glob.glob(os.path.join(jobs_dir, "*.json"))):
        name = os.path.basename(f)[:-5]
        try:
            d = json.load(open(f))
        except Exception:
            continue
        cfg = d.get("config", {})
        methods = d.get("methods", {})
        seed = int(cfg.get("seed", 42))
        reg = str(cfg.get("regime", alpha_to_reg.get(str(cfg.get("alpha", "")), "")))

        if name.startswith("t1a_femnist_"):
            for m, r in methods.items():
                t1a[(reg, m)].append(dict(r, seed=seed))
        elif name.startswith("t1b_cifar100_"):
            for m, r in methods.items():
                t1b[(reg, m)].append(dict(r, seed=seed))
        elif name.startswith("t2_byz_clean_q0"):
            for m, r in methods.items():
                t2_clean[m].append(dict(r, seed=seed))
        elif name.startswith("t2_byz_"):
            atk = str(cfg.get("attack", ""))
            rate = round(float(cfg.get("byzantine_rate", 0.0)), 2)
            for m, r in methods.items():
                t2_raw[(atk, rate, m)].append(dict(r, seed=seed))
        elif name.startswith("t3_scale50_"):
            for m, r in methods.items():
                t3[(reg, m)].append(dict(r, seed=seed))
        elif name.startswith("t4_mobilenet_"):
            for m, r in methods.items():
                t4_mn[(reg, m)].append(dict(r, seed=seed))
        elif name.startswith("t5_ablation_"):
            for m, r in methods.items():
                t5[(reg, m)].append(dict(r, seed=seed))

    # Map clean q=0.0 into every observed attack (or all 4 canonical attacks when clean is present)
    t2 = dict(t2_raw)
    observed_atks = sorted({atk for (atk, _, _) in t2_raw.keys()}, key=lambda a: ATTACK_ORDER.index(a) if a in ATTACK_ORDER else 99)
    target_atks = observed_atks if observed_atks else list(ATTACK_ORDER)
    for atk in target_atks:
        for m, rows in t2_clean.items():
            if (atk, 0.0, m) not in t2:
                t2[(atk, 0.0, m)] = list(rows)

    # Share Track 1B topo_v4 with Track 5 for any (reg, "topo_v4") missing in t5
    t5_regs = {r for (r, _) in t5.keys()}
    for reg in t5_regs:
        if (reg, "topo_v4") not in t5 and (reg, "topo_v4") in t1b:
            t5[(reg, "topo_v4")] = list(t1b[(reg, "topo_v4")])

    return {
        "t1a": t1a,
        "t1b": t1b,
        "t2": t2,
        "t3": t3,
        "t4_mn": t4_mn,
        "t5": t5,
    }


def _stat_vals(rows: List[Dict[str, Any]], proto: str, metric: str) -> List[float]:
    out = []
    for r in rows:
        if proto in r and isinstance(r[proto], dict) and metric in r[proto]:
            out.append(float(r[proto][metric]))
    return out


def _build_pers_markdown(data: Dict[Tuple[str, str], List[Dict[str, Any]]], title: str,
                         pub: Dict[str, Any], pub_key: str,
                         is_baselines_mode: bool = False) -> Tuple[List[str], Dict[str, Any]]:
    lines = [f"## {title}\n"]
    regs = [r for r in REGIME_ORDER if any(reg == r for (reg, _) in data.keys())]
    pref_order = [
        "fedavg", "fedavg_ft", "fedrs", "fedprox", "multikrum", "scaffold",
        "fedrep", "fedbabu", "fedrod", "ifca", "ditto", "topo", "topo_v4",
    ]
    methods = [m for m in pref_order if any(meth == m for (_, meth) in data.keys())]
    extra_m = sorted({meth for (_, meth) in data.keys()} - set(methods))
    methods.extend(extra_m)

    protos = (
        (("open", "Matched Open-Set (Primary)"), ("closed", "Matched Closed-Set (Secondary)"))
        if is_baselines_mode
        else (("paper", "Paper Protocol"), ("closed", "Matched Closed-Set"), ("open", "Matched Open-Set"))
    )
    summary: Dict[str, Any] = {}
    for proto, plabel in protos:
        lines.append(f"### {plabel}\n")
        header = "| Method | " + " | ".join(f"{REGIME_LABELS.get(r, r)} Acc / B10" for r in regs) + " | s/run |"
        sep = "| :--- | " + " | ".join([":-:"] * len(regs)) + " | :-: |"
        lines.extend([header, sep])
        for m in methods:
            cells = []
            secs = []
            for r in regs:
                rs = data.get((r, m), [])
                if rs:
                    accs = _stat_vals(rs, proto, "mean")
                    b10s = _stat_vals(rs, proto, "bottom10")
                    secs.extend(float(x.get("seconds", 0.0)) for x in rs)
                    cells.append(f"{_fmt_ms(accs)} / {np.mean(b10s):.2f}")
                    summary.setdefault(proto, {}).setdefault(METHOD_LABELS.get(m, m), {})[r] = {
                        "mean": _mean_or_none(accs),
                        "std": _std_or_none(accs),
                        "bottom10": _mean_or_none(b10s),
                        "n_seeds": len(rs),
                    }
                else:
                    cells.append("n/a")
            s_str = f"{np.mean(secs):.1f}" if secs else "n/a"
            lines.append(f"| {METHOD_LABELS.get(m, m)} | " + " | ".join(cells) + f" | {s_str} |")
        lines.append("")

    # Delta vs Paper Published FedHEP
    if pub and any(meth == "topo_v4" for (_, meth) in data.keys()) and not is_baselines_mode:
        lines.append("### FedHEP v4 vs Published Paper FedHEP (Delta in pp)\n")
        lines.append("| Regime | Paper Published FedHEP (Acc / B10) | v4 Paper Proto | v4 Closed | v4 Open | Delta (v4 Paper - Pub) |")
        lines.append("| :--- | :-: | :-: | :-: | :-: | :-: |")
        for r in regs:
            rs = data.get((r, "topo_v4"), [])
            pr = _lookup_paper_pers(pub, pub_key, "FedHEP", r)
            if not rs or not pr:
                continue
            v4_p = float(np.mean(_stat_vals(rs, "paper", "mean")))
            v4_pb = float(np.mean(_stat_vals(rs, "paper", "bottom10")))
            v4_c = float(np.mean(_stat_vals(rs, "closed", "mean")))
            v4_o = float(np.mean(_stat_vals(rs, "open", "mean")))
            pub_a = float(pr["mean_acc"])
            pub_b = float(pr["mean_b10"])
            lines.append(
                f"| {REGIME_LABELS.get(r, r)} | {pub_a:.2f} / {pub_b:.2f} | "
                f"{v4_p:.2f} / {v4_pb:.2f} | {v4_c:.2f} | {v4_o:.2f} | "
                f"{v4_p - pub_a:+.2f} / {v4_pb - pub_b:+.2f} |"
            )
        lines.append("")
    return lines, summary


def _build_byz_markdown(t2: Dict[Tuple[str, float, str], List[Dict[str, Any]]],
                        pub: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    lines = ["## Track 2 — CIFAR-100 Byzantine Multi-Attack Matrix (Table 3, alpha=0.5)\n"]
    atks = [a for a in ATTACK_ORDER if any(k[0] == a for k in t2.keys())]
    rates = sorted({k[1] for k in t2.keys()})
    pref = ["fedavg", "multikrum", "ditto", "topo_defended", "topo_v4_defended"]
    methods = [m for m in pref if any(k[2] == m for k in t2.keys())]
    summary: Dict[str, Any] = {}

    for proto, plabel in (("paper", "Paper Protocol"), ("closed", "Matched Closed-Set"), ("open", "Matched Open-Set")):
        lines.append(f"### {plabel}\n")
        rate_cols = " | ".join(f"q={r:.1f}" for r in rates)
        lines.append(f"| Attack | Method | {rate_cols} | Delta (0->0.3) | vs Paper Pub (q=0.3) |")
        lines.append("| :--- | :--- | " + " | ".join([":-:"] * len(rates)) + " | :-: | :-: |")
        for atk in atks:
            for m in methods:
                cells = []
                by_rate: Dict[float, float] = {}
                for r in rates:
                    rs = t2.get((atk, r, m), [])
                    vals = _stat_vals(rs, proto, "mean")
                    if vals:
                        mean_v = float(np.mean(vals))
                        by_rate[r] = mean_v
                        cells.append(f"{_fmt_ms(vals)}")
                        summary.setdefault(proto, {}).setdefault(atk, {}).setdefault(METHOD_LABELS.get(m, m), {})[str(r)] = {
                            "mean": round(mean_v, 2),
                            "std": _std_or_none(vals),
                            "n_seeds": len(vals),
                        }
                    else:
                        cells.append("n/a")
                d03 = f"{by_rate[0.3] - by_rate[0.0]:+.2f}" if (0.0 in by_rate and 0.3 in by_rate) else "n/a"
                pub_cmp = "n/a"
                if "defended" in m and 0.3 in by_rate and pub:
                    pr = _lookup_paper_byz(pub, "Defended FedHEP", atk, 0.3)
                    if pr:
                        pub_cmp = f"{by_rate[0.3] - float(pr['mean_acc']):+.2f} (vs {pr['mean_acc']:.2f})"
                lines.append(f"| {ATTACK_LABELS.get(atk, atk)} | {METHOD_LABELS.get(m, m)} | " + " | ".join(cells) + f" | {d03} | {pub_cmp} |")
        lines.append("")
    return lines, summary


def _build_scale50_markdown(t3: Dict[Tuple[str, str], List[Dict[str, Any]]],
                            pub: Dict[str, Any],
                            is_baselines_mode: bool = False) -> Tuple[List[str], Dict[str, Any]]:
    lines = ["## Track 3 — 50-Client Partial-Participation Scalability (Table 4, Cp=0.20, R=40)\n"]
    regs = [r for r in ("moderate", "severe") if any(k[0] == r for k in t3.keys())]
    pref = ["FedAvg", "FedAvg-FT", "FedRep", "FedRoD", "IFCA", "Ditto", "FedHEP v2", "FedHEP v4"]
    methods = [m for m in pref if any(k[1] == m for k in t3.keys())]
    extra_m = sorted({k[1] for k in t3.keys()} - set(methods))
    methods.extend(extra_m)
    summary: Dict[str, Any] = {}
    reg_to_pub = {"moderate": "Moderate (alpha=0.5)", "severe": "Severe (alpha=0.1)"}

    protos = (
        (("open", "Open-Set (Primary)"), ("closed", "Closed-Set (Secondary)"))
        if is_baselines_mode
        else (("closed", "Closed-Set (Paper Protocol)"), ("open", "Open-Set"))
    )
    for proto, plabel in protos:
        lines.append(f"### {plabel}\n")
        if is_baselines_mode:
            lines.append("| Regime | Metric | " + " | ".join(METHOD_LABELS.get(m, m) for m in methods) + " |")
            lines.append("| :--- | :--- | " + " | ".join([":-:"] * len(methods)) + " |")
        else:
            lines.append("| Regime | Metric | " + " | ".join(METHOD_LABELS.get(m, m) for m in methods) + " | vs Paper Defended FedHEP |")
            lines.append("| :--- | :--- | " + " | ".join([":-:"] * len(methods)) + " | :-: |")
        for r in regs:
            acc_cells, b10_cells = [], []
            v4_acc = v4_b10 = None
            for m in methods:
                rs = t3.get((r, m), [])
                accs = _stat_vals(rs, proto, "mean")
                b10s = _stat_vals(rs, proto, "bottom10")
                acc_cells.append(_fmt_ms(accs))
                b10_cells.append(_fmt_ms(b10s))
                if accs:
                    summary.setdefault(proto, {}).setdefault(r, {})[METHOD_LABELS.get(m, m)] = {
                        "mean": _mean_or_none(accs), "std": _std_or_none(accs),
                        "bottom10": _mean_or_none(b10s), "b10_std": _std_or_none(b10s),
                        "n_seeds": len(accs),
                    }
                if m == "FedHEP v4" and accs:
                    v4_acc, v4_b10 = float(np.mean(accs)), float(np.mean(b10s))
            if is_baselines_mode:
                lines.append(f"| {REGIME_LABELS.get(r, r)} | Avg Acc (%) | " + " | ".join(acc_cells) + " |")
                lines.append(f"| {REGIME_LABELS.get(r, r)} | Bottom-10% (%) | " + " | ".join(b10_cells) + " |")
            else:
                pub_row = next((x for x in pub.get("scale_50clients", []) if x.get("method") == "Defended FedHEP" and x.get("regime") == reg_to_pub.get(r)), None)
                d_acc = f"{v4_acc - float(pub_row['mean_acc']):+.2f}" if (v4_acc is not None and pub_row and proto == "closed") else "n/a"
                d_b10 = f"{v4_b10 - float(pub_row['mean_b10']):+.2f}" if (v4_b10 is not None and pub_row and proto == "closed") else "n/a"
                lines.append(f"| {REGIME_LABELS.get(r, r)} | Avg Acc (%) | " + " | ".join(acc_cells) + f" | {d_acc} |")
                lines.append(f"| {REGIME_LABELS.get(r, r)} | Bottom-10% (%) | " + " | ".join(b10_cells) + f" | {d_b10} |")
        lines.append("")
    return lines, summary


def _build_edge_markdown(hw: Dict[str, Any], t4_mn: Dict[Tuple[str, str], List[Dict[str, Any]]],
                         pub: Dict[str, Any],
                         is_baselines_mode: bool = False) -> Tuple[List[str], Dict[str, Any]]:
    lines = ["## Track 4 — Client-Side Resource Profiling & MobileNetV3-Small Accuracy (Table 5)\n"]
    summary: Dict[str, Any] = {"hw_profile": hw, "mobilenet_accuracy": {}}

    if hw and "b32" in hw:
        prof_heading = (
            f"### Measured Client-Side GPU Profile (`{hw.get('device', 'cpu')}`, `{hw.get('gpu_name', 'CPU')}`, B=32, strict fp32)\n"
            if is_baselines_mode
            else f"### Measured On-Device Runtime Profile (`{hw.get('device', 'cpu')}`, `{hw.get('gpu_name', 'CPU')}`, B=32, strict fp32)\n"
        )
        lines.append(prof_heading)
        lines.append("| Backbone | Method | Params (M) | Peak VRAM (MB) | Latency (ms/batch) | Upload (MB) | Round-Trip (MB) |")
        lines.append("| :--- | :--- | :-: | :-: | :-: | :-: | :-: |")
        for bb, bb_lbl in (("resnet9", "ResNet-9"), ("mobilenetv3", "MobileNetV3-Small")):
            for m, d in hw.get("b32", {}).get(bb, {}).items():
                lines.append(
                    f"| {bb_lbl} | {m} | {d['params_m']:.2f} | {d['measured_peak_vram_mb']:.2f} | "
                    f"{d['latency_ms']:.2f} | {d['upload_mb']:.2f} | {d['payload_round_trip_mb']:.2f} |"
                )
        lines.append("")

    if hw and hw.get("cpu_proxy"):
        lines.append("### Measured 4-Thread CPU Edge-Proxy Profile (B=32, strict fp32)\n")
        lines.append("| Backbone | Method | Params (M) | Latency (ms/batch) | Upload (MB) | Round-Trip (MB) |")
        lines.append("| :--- | :--- | :-: | :-: | :-: | :-: |")
        for bb, bb_lbl in (("resnet9", "ResNet-9"), ("mobilenetv3", "MobileNetV3-Small")):
            for m, d in hw.get("cpu_proxy", {}).get(bb, {}).items():
                lines.append(
                    f"| {bb_lbl} | {m} | {d['params_m']:.2f} | "
                    f"{d['latency_ms']:.2f} | {d['upload_mb']:.2f} | {d['payload_round_trip_mb']:.2f} |"
                )
        lines.append("")

    if t4_mn:
        regs = [r for r in ("moderate", "extreme") if any(k[0] == r for k in t4_mn.keys())]
        pref = ["fedavg", "fedavg_ft", "fedrs", "fedrod", "ditto", "topo", "topo_v4"]
        methods = [m for m in pref if any(k[1] == m for k in t4_mn.keys())]
        extra_m = sorted({k[1] for k in t4_mn.keys()} - set(methods))
        methods.extend(extra_m)
        protos = (
            (("open", "Matched Open-Set (Primary)"), ("closed", "Matched Closed-Set (Secondary)"))
            if is_baselines_mode
            else (("paper", "Paper Protocol"), ("closed", "Matched Closed-Set"), ("open", "Matched Open-Set"))
        )
        for proto, plabel in protos:
            lines.append(f"### MobileNetV3-Small CIFAR-100 Accuracy ({plabel})\n")
            lines.append("| Regime | Metric | " + " | ".join(METHOD_LABELS.get(m, m) for m in methods) + " |")
            lines.append("| :--- | :--- | " + " | ".join([":-:"] * len(methods)) + " |")
            for r in regs:
                acc_c, b10_c = [], []
                for m in methods:
                    rs = t4_mn.get((r, m), [])
                    accs = _stat_vals(rs, proto, "mean")
                    b10s = _stat_vals(rs, proto, "bottom10")
                    acc_c.append(_fmt_ms(accs))
                    b10_c.append(_fmt_ms(b10s))
                    if accs:
                        summary["mobilenet_accuracy"].setdefault(proto, {}).setdefault(r, {})[METHOD_LABELS.get(m, m)] = {
                            "mean": _mean_or_none(accs), "std": _std_or_none(accs),
                            "bottom10": _mean_or_none(b10s), "n_seeds": len(accs),
                        }
                lines.append(f"| {REGIME_LABELS.get(r, r)} | Avg Acc (%) | " + " | ".join(acc_c) + " |")
                lines.append(f"| {REGIME_LABELS.get(r, r)} | Bottom-10% (%) | " + " | ".join(b10_c) + " |")
            lines.append("")
    return lines, summary


def _build_ablation_markdown(t5: Dict[Tuple[str, str], List[Dict[str, Any]]],
                             is_baselines_mode: bool = False) -> Tuple[List[str], Dict[str, Any]]:
    lines = ["## Track 5 — CIFAR-100 Ablation & Coalition Valuation (Table 6, Matched N=15)\n"]
    regs = [r for r in REGIME_ORDER if any(k[0] == r for k in t5.keys())]
    order = [
        "topo_v4", "topo_v4_no_aclm", "topo_v4_no_parent",
        "topo_v4_no_hungarian", "topo_v4_no_loo_gate", "topo_v4_k1", "topo_v4_oracle_k3",
    ]
    methods = [m for m in order if any(k[1] == m for k in t5.keys())]
    extra_m = sorted({k[1] for k in t5.keys()} - set(methods))
    methods.extend(extra_m)
    summary: Dict[str, Any] = {}

    protos = (
        (("open", "Matched Open-Set (Primary)"), ("closed", "Matched Closed-Set (Secondary)"))
        if is_baselines_mode
        else (("paper", "Paper Protocol"), ("closed", "Matched Closed-Set"), ("open", "Matched Open-Set"))
    )
    for proto, plabel in protos:
        lines.append(f"### {plabel}\n")
        lines.append("| Configuration | " + " | ".join(REGIME_LABELS.get(r, r) for r in regs) + " | B10 (Ext) |")
        lines.append("| :--- | " + " | ".join([":-:"] * len(regs)) + " | :-: |")
        for m in methods:
            cells = []
            for r in regs:
                vals = _stat_vals(t5.get((r, m), []), proto, "mean")
                cells.append(_fmt_ms(vals))
                if vals:
                    summary.setdefault(proto, {}).setdefault(METHOD_LABELS.get(m, m), {})[r] = {
                        "mean": _mean_or_none(vals), "std": _std_or_none(vals), "n_seeds": len(vals)
                    }
            ext_b10 = _stat_vals(t5.get(("extreme", m), []), proto, "bottom10")
            if ext_b10:
                summary.setdefault(proto, {}).setdefault(METHOD_LABELS.get(m, m), {})["b10_extreme"] = _mean_or_none(ext_b10)
            lines.append(f"| {METHOD_LABELS.get(m, m)} | " + " | ".join(cells) + f" | {_fmt_ms(ext_b10)} |")
        lines.append("")
    return lines, summary


def _extract_diag(row: Dict[str, Any]) -> Dict[str, Any]:
    d = row.get("diagnostics", {})
    if isinstance(d, dict) and d:
        return d
    out = {}
    for k in ("cluster_churn_mean", "loo_parent_active_rate", "mean_simplex_alpha"):
        if k in row:
            out[k] = row[k]
    return out


def _build_diagnostics_markdown(jobs: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    rows_out: List[Tuple[str, str, str, float, Optional[float], Optional[List[float]]]] = []
    sources = (
        ("Track 1B (CIFAR-100)", jobs["t1b"], ("topo_v4",)),
        ("Track 3 (Scale-50)", jobs["t3"], ("FedHEP v4", "IFCA")),
        ("Track 5 (Ablation)", jobs["t5"], ("topo_v4_no_hungarian", "topo_v4_no_loo_gate")),
    )
    diag_summary: Dict[str, Any] = {}
    for src_name, bucket, target_ms in sources:
        regs = [r for r in REGIME_ORDER if any(k[0] == r for k in bucket.keys())]
        for m in target_ms:
            for r in regs:
                rs = bucket.get((r, m), [])
                diags = [_extract_diag(x) for x in rs]
                diags = [d for d in diags if d]
                if not diags:
                    continue
                churns = [float(d["cluster_churn_mean"]) for d in diags if "cluster_churn_mean" in d]
                gates = [float(d["loo_parent_active_rate"]) for d in diags if "loo_parent_active_rate" in d]
                alphas = [d["mean_simplex_alpha"] for d in diags if isinstance(d.get("mean_simplex_alpha"), list) and len(d["mean_simplex_alpha"]) == 3]
                c_mean = float(np.mean(churns)) if churns else 0.0
                g_mean = float(np.mean(gates)) if gates else None
                a_mean = [round(float(x), 3) for x in np.mean(alphas, axis=0)] if alphas else None
                rows_out.append((src_name, METHOD_LABELS.get(m, m), REGIME_LABELS.get(r, r), c_mean, g_mean, a_mean))
                diag_summary.setdefault(src_name, {}).setdefault(METHOD_LABELS.get(m, m), {})[r] = {
                    "cluster_churn_mean": round(c_mean, 4),
                    "loo_parent_active_rate": round(g_mean, 4) if g_mean is not None else None,
                    "mean_simplex_alpha": a_mean,
                }
    if not rows_out:
        return [], {}
    lines = [
        "## Cluster Stability, LOO Gate & Simplex Diagnostics\n",
        "| Source | Method | Regime | Cluster Churn | LOO Parent Active Rate | Mean Simplex `[Local, Parent, Root]` |",
        "| :--- | :--- | :--- | :-: | :-: | :-: |",
    ]
    for src, ml, rl, c_m, g_m, a_m in rows_out:
        g_str = f"{100.0 * g_m:.1f}%" if g_m is not None else "n/a"
        a_str = f"`[{a_m[0]:.2f}, {a_m[1]:.2f}, {a_m[2]:.2f}]`" if a_m is not None else "n/a"
        lines.append(f"| {src} | {ml} | {rl} | {100.0 * c_m:.1f}% | {g_str} | {a_str} |")
    lines.append("")
    return lines, diag_summary


def _write_latex_tables(latex_dir: str, jobs: Dict[str, Any], hw: Dict[str, Any],
                        is_baselines_mode: bool = False):
    os.makedirs(latex_dir, exist_ok=True)
    proto = "open" if is_baselines_mode else "paper"
    proto_s50 = "open" if is_baselines_mode else "closed"

    # Table 1: FEMNIST + CIFAR-100 Personalization
    t1_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{FedHEP v4 Personalization across Heterogeneity Regimes on FEMNIST and CIFAR-100 (ResNet-9, strict fp32, " + ("Matched Open-Set" if is_baselines_mode else "Paper Protocol") + r").}",
        r"\label{tab:main_benchmark_v4}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{IID}} & \multicolumn{2}{c}{\textbf{Mild}} & \multicolumn{2}{c}{\textbf{Moderate}} & \multicolumn{2}{c}{\textbf{Severe}} & \multicolumn{2}{c}{\textbf{Extreme}} \\",
        r"\textbf{Method} & \textbf{Acc} & \textbf{B10} & \textbf{Acc} & \textbf{B10} & \textbf{Acc} & \textbf{B10} & \textbf{Acc} & \textbf{B10} & \textbf{Acc} & \textbf{B10} \\",
    ]
    t1_order = (
        "fedavg", "fedavg_ft", "fedrs", "fedprox", "multikrum", "scaffold",
        "fedrep", "fedbabu", "fedrod", "ifca", "ditto", "topo", "topo_v4",
    )
    for title, data in ((r"\textbf{A. FEMNIST ($C=62, N=15$)}", jobs["t1a"]), (r"\textbf{B. CIFAR-100 ($C=100, N=15$)}", jobs["t1b"])):
        t1_lines.append(r"\midrule")
        t1_lines.append(r"\multicolumn{11}{c}{" + title + r"} \\")
        t1_lines.append(r"\midrule")
        ms = [m for m in t1_order if any(k[1] == m for k in data.keys())]
        if not ms:
            t1_lines.append(r"\multicolumn{11}{c}{\textit{(No data recorded yet)}} \\")
        for m in ms:
            cols = []
            for r in REGIME_ORDER:
                rs = data.get((r, m), [])
                cols.append(_fmt_tex_ms(_stat_vals(rs, proto, "mean")))
                b10s = _stat_vals(rs, proto, "bottom10")
                cols.append(f"{np.mean(b10s):.2f}" if b10s else "--")
            t1_lines.append(f"{METHOD_LABELS.get(m, m)} & " + " & ".join(cols) + r" \\")
    t1_lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    open(os.path.join(latex_dir, "table1_personalization_v4.tex"), "w").write("\n".join(t1_lines) + "\n")

    # Table 3: Byzantine Matrix (only written when Track 2 jobs exist)
    t2 = jobs["t2"]
    if t2:
        t3_lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{CIFAR-100 Byzantine Multi-Attack Robustness Matrix ($q \in [0.0, 0.4]$, Defended FedHEP v4).}",
            r"\label{tab:cifar100_byzantine_v4}",
            r"\resizebox{\columnwidth}{!}{",
            r"\begin{tabular}{llcccccc}",
            r"\toprule",
            r"\textbf{Attack} & \textbf{Method} & \textbf{q=0.0} & \textbf{q=0.1} & \textbf{q=0.2} & \textbf{q=0.3} & \textbf{q=0.4} & \textbf{$\Delta(0\to 0.3)$} \\",
        ]
        for atk in ATTACK_ORDER:
            t3_lines.append(r"\midrule")
            for m in ("fedavg", "multikrum", "ditto", "topo_v4_defended"):
                vals = {}
                cols = []
                for q in (0.0, 0.1, 0.2, 0.3, 0.4):
                    v = _stat_vals(t2.get((atk, q, m), []), "paper", "mean")
                    if v:
                        mv = float(np.mean(v))
                        vals[q] = mv
                        cols.append(f"{mv:.2f}\\%")
                    else:
                        cols.append("--")
                d03 = f"{vals[0.3] - vals[0.0]:+.2f}pp" if (0.0 in vals and 0.3 in vals) else "--"
                t3_lines.append(f"{ATTACK_LABELS[atk]} & {METHOD_LABELS.get(m, m)} & " + " & ".join(cols) + f" & {d03}" + r" \\")
        t3_lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
        open(os.path.join(latex_dir, "table3_byzantine_v4.tex"), "w").write("\n".join(t3_lines) + "\n")

    # Table 4: Scale 50
    s50_pref = ("FedAvg", "FedAvg-FT", "FedRep", "FedRoD", "IFCA", "Ditto", "FedHEP v4")
    s50_ms = [m for m in s50_pref if any(k[1] == m for k in jobs["t3"].keys())] or ["FedAvg", "FedRep", "Ditto", "FedHEP v4"]
    col_spec = "l" + "c" * len(s50_ms)
    t4_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{50-Client Scalability with Partial Participation ($C_p=0.20, R=40$, " + ("Open-Set" if is_baselines_mode else "Closed-Set") + r").}",
        r"\label{tab:scale50_v4}",
        r"\resizebox{\columnwidth}{!}{",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        r"\textbf{Regime} & " + " & ".join(rf"\textbf{{{METHOD_LABELS.get(m, m)}}}" for m in s50_ms) + r" \\",
    ]
    for r, rlab in (("moderate", r"Moderate ($\alpha=0.5$)"), ("severe", r"Severe ($\alpha=0.1$)")):
        t4_lines.append(r"\midrule")
        ac, bc = [], []
        for m in s50_ms:
            rs = jobs["t3"].get((r, m), [])
            va = _stat_vals(rs, proto_s50, "mean")
            vb = _stat_vals(rs, proto_s50, "bottom10")
            ac.append(f"{np.mean(va):.2f}\\%" if va else "--")
            bc.append(f"{np.mean(vb):.2f}\\%" if vb else "--")
        t4_lines.append(f"{rlab} & " + " & ".join(ac) + r" \\")
        t4_lines.append(r"\quad \textit{Bottom 10\%} & " + " & ".join(bc) + r" \\")
    t4_lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    open(os.path.join(latex_dir, "table4_scale50_v4.tex"), "w").write("\n".join(t4_lines) + "\n")

    # Table 5: Edge Profiling & MobileNetV3
    mn_pref = ("fedavg", "fedavg_ft", "fedrs", "fedrod", "ditto", "topo_v4")
    mn_ms = [m for m in mn_pref if any(k[1] == m for k in jobs["t4_mn"].keys())] or ["fedavg", "ditto", "topo_v4"]
    t5_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Client-Side Resource Profiling ($B=32$) and MobileNetV3-Small CIFAR-100 Accuracy (FedHEP v4).}",
        r"\label{tab:mobilenet_edge_v4}",
        r"\resizebox{\columnwidth}{!}{",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Backbone} & \textbf{Method} & \textbf{Peak VRAM} & \textbf{Latency} & \textbf{Payload/Round} \\",
        r"\midrule",
    ]
    for bb, bbl in (("resnet9", "ResNet-9"), ("mobilenetv3", "MobileNetV3-Small")):
        for m in ("FedAvg", "FedRoD", "IFCA (K=3)", "Ditto", "FedHEP v4"):
            d = hw.get("b32", {}).get(bb, {}).get(m)
            if d:
                t5_lines.append(
                    f"{bbl} & {m} & {d['measured_peak_vram_mb']:.2f} MB & {d['latency_ms']:.2f} ms & {d['payload_round_trip_mb']:.2f} MB" + r" \\"
                )
    t5_lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    open(os.path.join(latex_dir, "table5_mobilenet_edge_v4.tex"), "w").write("\n".join(t5_lines) + "\n")

    mn_col_spec = "l" + "c" * len(mn_ms)
    t5b_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{MobileNetV3-Small CIFAR-100 Accuracy (" + ("Matched Open-Set" if is_baselines_mode else "Paper Protocol") + r").}",
        r"\label{tab:mobilenet_acc_v4}",
        r"\resizebox{\columnwidth}{!}{",
        rf"\begin{{tabular}}{{{mn_col_spec}}}",
        r"\toprule",
        r"\textbf{Skew Regime} & " + " & ".join(rf"\textbf{{{METHOD_LABELS.get(m, m)}}}" for m in mn_ms) + r" \\",
        r"\midrule",
    ]
    for r, rlab in (("moderate", r"Moderate ($\alpha=0.5$)"), ("extreme", r"Extreme ($\alpha=0.05$)")):
        cols = []
        for m in mn_ms:
            v = _stat_vals(jobs["t4_mn"].get((r, m), []), proto, "mean")
            cols.append(f"{np.mean(v):.2f}\\%" if v else "--")
        t5b_lines.append(f"{rlab} & " + " & ".join(cols) + r" \\")
    t5b_lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    open(os.path.join(latex_dir, "table5b_mobilenet_acc_v4.tex"), "w").write("\n".join(t5b_lines) + "\n")

    # Table 6: Ablation Study
    ab_order = (
        "topo_v4", "topo_v4_no_aclm", "topo_v4_no_parent",
        "topo_v4_no_hungarian", "topo_v4_no_loo_gate", "topo_v4_k1", "topo_v4_oracle_k3",
    )
    ab_ms = [m for m in ab_order if any(k[1] == m for k in jobs["t5"].keys())]
    t6_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{FedHEP v4 Ablation Study and Coalition Valuation on CIFAR-100 (Matched $N=15$, ResNet-9).}",
        r"\label{tab:ablation_study_v4}",
        r"\resizebox{\columnwidth}{!}{",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Configuration} & \textbf{IID} & \textbf{Mild} & \textbf{Mod} & \textbf{Sev} & \textbf{Ext} & \textbf{B10 (Ext)} \\",
        r"\midrule",
    ]
    for m in ab_ms:
        cols = []
        for r in REGIME_ORDER:
            v = _stat_vals(jobs["t5"].get((r, m), []), proto, "mean")
            cols.append(f"{np.mean(v):.2f}\\%" if v else "--")
        eb = _stat_vals(jobs["t5"].get(("extreme", m), []), proto, "bottom10")
        t6_lines.append(f"{METHOD_LABELS.get(m, m)} & " + " & ".join(cols) + f" & {f'{np.mean(eb):.2f}\\%' if eb else '--'}" + r" \\")
    t6_lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    open(os.path.join(latex_dir, "table6_ablation_v4.tex"), "w").write("\n".join(t6_lines) + "\n")


def _generate_plots(plots_dir: str, jobs: Dict[str, Any], hw: Dict[str, Any],
                    is_baselines_mode: bool = False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(plots_dir, exist_ok=True)
    proto = "open" if is_baselines_mode else "paper"
    proto_s50 = "open" if is_baselines_mode else "closed"

    # Fig 1 & 2: FEMNIST / CIFAR-100 Personalization (2-panel: Mean Acc & Bottom-10%)
    t1_order = (
        "fedavg", "fedavg_ft", "fedrs", "fedprox", "multikrum", "scaffold",
        "fedrep", "fedbabu", "fedrod", "ifca", "ditto", "topo", "topo_v4",
    )
    for fname, title, data in (
        ("fig1_femnist_personalization_v4.png", f"FEMNIST Personalization (ResNet-9, {'Matched Open-Set' if is_baselines_mode else 'v4 Suite'})", jobs["t1a"]),
        ("fig2_cifar100_personalization_v4.png", f"CIFAR-100 Personalization (ResNet-9, {'Matched Open-Set' if is_baselines_mode else 'v4 Suite'})", jobs["t1b"]),
    ):
        regs = [r for r in REGIME_ORDER if any(k[0] == r for k in data.keys())]
        ms = [m for m in t1_order if any(k[1] == m for k in data.keys())]
        if not regs or not ms:
            continue
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=150)
        xs = np.arange(len(regs))
        for idx, m in enumerate(ms):
            col = PALETTE[idx % len(PALETTE)]
            lw = 2.6 if m == "topo_v4" else 1.6
            means = [float(np.mean(_stat_vals(data.get((r, m), []), proto, "mean")))
                     if _stat_vals(data.get((r, m), []), proto, "mean") else np.nan for r in regs]
            b10s = [float(np.mean(_stat_vals(data.get((r, m), []), proto, "bottom10")))
                    if _stat_vals(data.get((r, m), []), proto, "bottom10") else np.nan for r in regs]
            ax1.plot(xs, means, marker="o", lw=lw, color=col, label=METHOD_LABELS.get(m, m))
            ax2.plot(xs, b10s, marker="s", lw=lw, color=col, label=METHOD_LABELS.get(m, m))
        for ax, yl in ((ax1, "Mean Test Accuracy (%)"), (ax2, "Bottom-10% Tail Fairness (%)")):
            ax.set_xticks(xs)
            ax.set_xticklabels([REGIME_LABELS[r] for r in regs], fontsize=8)
            ax.set_ylabel(yl, fontsize=9)
            ax.grid(True, alpha=0.3)
        ax1.set_title("Mean Accuracy", fontsize=10, fontweight="bold")
        ax2.set_title("Bottom-10% Fairness", fontsize=10, fontweight="bold")
        ax2.legend(ncol=min(5, len(ms)), fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(-0.1, -0.14))
        fig.suptitle(title, fontsize=11, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, fname), bbox_inches="tight")
        plt.close(fig)

    # Fig 3: Byzantine 2x2 Robustness (only if Track 2 exists)
    t2 = jobs["t2"]
    atks = [a for a in ATTACK_ORDER if any(k[0] == a for k in t2.keys())]
    rates = sorted({k[1] for k in t2.keys()})
    byz_m = [m for m in ("fedavg", "multikrum", "ditto", "topo_defended", "topo_v4_defended")
             if any(k[2] == m for k in t2.keys())]
    if atks and rates and byz_m:
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), dpi=150)
        for ax, atk in zip(axes.flat, ATTACK_ORDER):
            if atk not in atks:
                ax.set_visible(False)
                continue
            for idx, m in enumerate(byz_m):
                ys = [float(np.mean(_stat_vals(t2.get((atk, q, m), []), "paper", "mean")))
                      if _stat_vals(t2.get((atk, q, m), []), "paper", "mean") else np.nan for q in rates]
                ax.plot(rates, ys, marker="o", lw=2.4 if "v4" in m else 1.6,
                        color=PALETTE[idx % len(PALETTE)], label=METHOD_LABELS.get(m, m))
            ax.set_title(ATTACK_LABELS[atk], fontsize=10, fontweight="bold")
            ax.set_xlabel("Attacker Fraction q", fontsize=8.5)
            ax.set_ylabel("Accuracy (%)", fontsize=8.5)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7.5)
        fig.suptitle("CIFAR-100 Byzantine Multi-Attack Robustness (FedHEP v4)", fontsize=11, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, "fig3_byzantine_robustness_v4.png"), bbox_inches="tight")
        plt.close(fig)

    # Fig 4: 50-Client Scale
    t3 = jobs["t3"]
    s50_regs = [r for r in ("moderate", "severe") if any(k[0] == r for k in t3.keys())]
    s50_m = [m for m in ("FedAvg", "FedAvg-FT", "FedRep", "FedRoD", "IFCA", "Ditto", "FedHEP v2", "FedHEP v4")
             if any(k[1] == m for k in t3.keys())]
    if s50_regs and s50_m:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=150)
        xs = np.arange(len(s50_regs))
        w = 0.78 / max(1, len(s50_m))
        for idx, m in enumerate(s50_m):
            off = xs + (idx - (len(s50_m) - 1) / 2) * w
            means = [float(np.mean(_stat_vals(t3.get((r, m), []), proto_s50, "mean")))
                     if _stat_vals(t3.get((r, m), []), proto_s50, "mean") else 0.0 for r in s50_regs]
            b10s = [float(np.mean(_stat_vals(t3.get((r, m), []), proto_s50, "bottom10")))
                    if _stat_vals(t3.get((r, m), []), proto_s50, "bottom10") else 0.0 for r in s50_regs]
            ax1.bar(off, means, w * 0.92, label=METHOD_LABELS.get(m, m), color=PALETTE[idx % len(PALETTE)])
            ax2.bar(off, b10s, w * 0.92, label=METHOD_LABELS.get(m, m), color=PALETTE[idx % len(PALETTE)])
        lbl = "Open-Set" if is_baselines_mode else "Closed-Set"
        for ax, ttl in ((ax1, f"Mean Accuracy ({lbl} %)"), (ax2, f"Bottom-10% Fairness ({lbl} %)")):
            ax.set_xticks(xs)
            ax.set_xticklabels([REGIME_LABELS[r] for r in s50_regs], fontsize=9)
            ax.set_title(ttl, fontsize=10, fontweight="bold")
            ax.grid(True, axis="y", alpha=0.3)
        ax2.legend(ncol=4, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(-0.1, -0.14))
        fig.suptitle("50-Client Scalability (Cp=0.20, R=40)", fontsize=11, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, "fig4_scale50_v4.png"), bbox_inches="tight")
        plt.close(fig)

    # Fig 5: Edge Profile + MobileNetV3
    t4_mn = jobs["t4_mn"]
    if hw.get("b32", {}).get("mobilenetv3") or t4_mn:
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), dpi=150)
        mn_hw = hw.get("b32", {}).get("mobilenetv3", {})
        if mn_hw:
            ms_hw = [m for m in ("FedAvg", "FedBABU", "FedRep", "FedRoD", "IFCA (K=3)", "Ditto", "FedHEP v4") if m in mn_hw]
            axes[0].bar(ms_hw, [mn_hw[m]["measured_peak_vram_mb"] for m in ms_hw], color=PALETTE[:len(ms_hw)])
            axes[0].set_title("MobileNetV3 Peak VRAM (MB)", fontsize=9.5, fontweight="bold")
            axes[0].tick_params(axis="x", rotation=25, labelsize=7.5)
            axes[1].bar(ms_hw, [mn_hw[m]["latency_ms"] for m in ms_hw], color=PALETTE[:len(ms_hw)])
            axes[1].set_title("MobileNetV3 Latency (ms/batch)", fontsize=9.5, fontweight="bold")
            axes[1].tick_params(axis="x", rotation=25, labelsize=7.5)
        mn_regs = [r for r in ("moderate", "extreme") if any(k[0] == r for k in t4_mn.keys())]
        mn_m = [m for m in ("fedavg", "fedavg_ft", "fedrs", "fedrod", "ditto", "topo", "topo_v4") if any(k[1] == m for k in t4_mn.keys())]
        if mn_regs and mn_m:
            xs = np.arange(len(mn_regs))
            w = 0.78 / max(1, len(mn_m))
            for idx, m in enumerate(mn_m):
                ys = [float(np.mean(_stat_vals(t4_mn.get((r, m), []), proto, "mean")))
                      if _stat_vals(t4_mn.get((r, m), []), proto, "mean") else 0.0 for r in mn_regs]
                axes[2].bar(xs + (idx - (len(mn_m) - 1) / 2) * w, ys, w * 0.92,
                            label=METHOD_LABELS.get(m, m), color=PALETTE[idx % len(PALETTE)])
            axes[2].set_xticks(xs)
            axes[2].set_xticklabels([REGIME_LABELS[r] for r in mn_regs], fontsize=8.5)
            axes[2].set_title("MobileNetV3 CIFAR-100 Acc (%)", fontsize=9.5, fontweight="bold")
            axes[2].legend(fontsize=7)
        for ax in axes:
            ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, "fig5_edge_profile_v4.png"), bbox_inches="tight")
        plt.close(fig)

    # Fig 6: Ablation
    t5 = jobs["t5"]
    ab_regs = [r for r in REGIME_ORDER if any(k[0] == r for k in t5.keys())]
    ab_m = [
        m for m in (
            "topo_v4", "topo_v4_no_aclm", "topo_v4_no_parent",
            "topo_v4_no_hungarian", "topo_v4_no_loo_gate", "topo_v4_k1", "topo_v4_oracle_k3",
        )
        if any(k[1] == m for k in t5.keys())
    ]
    if ab_regs and ab_m:
        fig, ax = plt.subplots(figsize=(10.5, 4.5), dpi=150)
        xs = np.arange(len(ab_regs))
        w = 0.78 / max(1, len(ab_m))
        for idx, m in enumerate(ab_m):
            ys = [float(np.mean(_stat_vals(t5.get((r, m), []), proto, "mean")))
                  if _stat_vals(t5.get((r, m), []), proto, "mean") else 0.0 for r in ab_regs]
            ax.bar(xs + (idx - (len(ab_m) - 1) / 2) * w, ys, w * 0.92,
                   label=METHOD_LABELS.get(m, m), color=PALETTE[idx % len(PALETTE)])
        ax.set_xticks(xs)
        ax.set_xticklabels([REGIME_LABELS[r] for r in ab_regs], fontsize=8.5)
        ax.set_ylabel("Accuracy (%)", fontsize=9)
        ax.set_title("CIFAR-100 Ablation & Coalition Valuation (FedHEP v4)", fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(ncol=4, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, "fig6_ablation_v4.png"), bbox_inches="tight")
        plt.close(fig)


def main() -> Dict[str, Any]:
    out_root = _get_out_root()
    jobs_dir = os.path.join(out_root, "jobs")
    tables_dir = os.path.join(out_root, "tables")
    latex_dir = os.path.join(tables_dir, "latex")
    plots_dir = os.path.join(out_root, "plots")
    os.makedirs(tables_dir, exist_ok=True)

    jobs = _load_jobs(jobs_dir)
    hw_path = os.path.join(out_root, "hw_profile.json")
    hw = json.load(open(hw_path)) if os.path.exists(hw_path) else {}
    pub = _load_published_paper()

    observed_methods = {
        m for bucket in ("t1a", "t1b", "t3", "t4_mn", "t5")
        for (_, m) in jobs[bucket].keys()
    }
    new_markers = {
        "fedavg_ft", "fedrs", "fedbabu", "fedrod", "ifca",
        "FedAvg-FT", "FedRoD", "IFCA", "topo_v4_no_hungarian", "topo_v4_no_loo_gate",
    }
    is_baselines_mode = (
        os.environ.get("FEDHEP_SUITE") == "paper_v4_baselines"
        or (not jobs["t2"] and bool(observed_methods & new_markers))
    )

    title_hdr = (
        "# No-Defense Reviewer-Baselines FedHEP v4 Suite — Consolidated Results\n"
        if is_baselines_mode
        else "# Paper-Matched FedHEP v4 Experiment Suite — Consolidated Results\n"
    )
    md_lines = [
        title_hdr,
        f"- Output Root: `{out_root}`",
        "",
    ]
    master: Dict[str, Any] = {"out_root": out_root, "is_baselines_mode": is_baselines_mode}

    if jobs["t1a"]:
        lines, s1a = _build_pers_markdown(
            jobs["t1a"], "Track 1A — FEMNIST Personalization (Table 1A)", pub, "femnist_personalization",
            is_baselines_mode=is_baselines_mode,
        )
        md_lines.extend(lines)
        master["t1a_femnist"] = s1a
    if jobs["t1b"]:
        lines, s1b = _build_pers_markdown(
            jobs["t1b"], "Track 1B — CIFAR-100 Personalization (Table 1B)", pub, "cifar100_personalization",
            is_baselines_mode=is_baselines_mode,
        )
        md_lines.extend(lines)
        master["t1b_cifar100"] = s1b
    if jobs["t2"] and not is_baselines_mode:
        lines, s2 = _build_byz_markdown(jobs["t2"], pub)
        md_lines.extend(lines)
        master["t2_byzantine"] = s2
    if jobs["t3"]:
        lines, s3 = _build_scale50_markdown(jobs["t3"], pub, is_baselines_mode=is_baselines_mode)
        md_lines.extend(lines)
        master["t3_scale50"] = s3
    if hw or jobs["t4_mn"]:
        lines, s4 = _build_edge_markdown(hw, jobs["t4_mn"], pub, is_baselines_mode=is_baselines_mode)
        md_lines.extend(lines)
        master["t4_edge"] = s4
    if jobs["t5"]:
        lines, s5 = _build_ablation_markdown(jobs["t5"], is_baselines_mode=is_baselines_mode)
        md_lines.extend(lines)
        master["t5_ablation"] = s5

    diag_lines, diag_summary = _build_diagnostics_markdown(jobs)
    if diag_lines:
        md_lines.extend(diag_lines)
        master["diagnostics"] = diag_summary

    md_text = "\n".join(md_lines) + "\n"
    open(os.path.join(tables_dir, "PAPER_V4_RESULTS.md"), "w").write(md_text)
    open(os.path.join(tables_dir, "paper_v4_master.json"), "w").write(json.dumps(master, indent=2))
    _write_latex_tables(latex_dir, jobs, hw, is_baselines_mode=is_baselines_mode)
    try:
        _generate_plots(plots_dir, jobs, hw, is_baselines_mode=is_baselines_mode)
    except Exception as e:
        print(f"[warn] plotting skipped: {e}")

    print(md_text)
    return master


if __name__ == "__main__":
    main()
