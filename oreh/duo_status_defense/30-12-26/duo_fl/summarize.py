"""Tables and figures from finished runs, in one notebook or merged over all three.

    python -m duo_fl.summarize OUT_DIR RESULT_DIR [RESULT_DIR ...]     (folders may hold zips)
"""
import argparse
import sys
import traceback
from pathlib import Path

import pandas as pd

from . import run  # noqa: F401  (sets up sys.path for fedhep_plus)
from fedhep_plus import kaggle_tools as kt

KEYS = ["method", "attack", "f", "seed"]


def load(roots):
    """Results of this package only (they carry a BatchNorm log), without the tiny preflight runs."""
    found = [d for d in kt.find_results([Path(r) for r in roots]).values() if "batchnorm" in d]
    size = max((d["job"]["rounds"] * d["job"]["train"] for d in found), default=0)
    return [d for d in found if d["job"]["rounds"] * d["job"]["train"] == size]


def build_summary(raw, out: Path, prefix: str):
    s = kt.write_tables(raw, KEYS, out, prefix)
    split = [run.split_method(m) for m in s.method]
    s["model"], s["arm"] = [m for m, _ in split], [d or "none" for _, d in split]
    bn = {tuple(d["job"][k] for k in KEYS): d["batchnorm"] for d in raw}
    rows = [bn[tuple(r)] for r in s[KEYS].itertuples(index=False)]
    s["min_bn_var"] = [min(b["min_var"] for b in r) for r in rows]
    s["broken_rounds"] = [sum(b["min_var"] <= 0 or not b["finite"] for b in r) for r in rows]
    s.to_csv(out / f"{prefix}_summary.csv", index=False)
    return s


def gain_table(s, by=("model",)):
    """Duo v2 and the oracle against the same model without defense, paired by attack, f and seed, over
    the attacked f = 3 and 6 runs. `recovered` = duo gain / oracle gain; it is left empty when the
    oracle gains less than 1 point, because there is then nothing to recover."""
    by = list(by)
    hit = s[(s.attack != "clean") & s.f.isin(run.CORE_F) & s.arm.isin(["none", "duo_v2", "oracle"])]
    wide = hit.pivot_table(index=["model", "attack", "f", "seed"], columns="arm", values="honest_acc")
    wide = wide.reindex(columns=["none", "duo_v2", "oracle"]).dropna().reset_index()
    wide["gain"], wide["oracle_gain"] = wide.duo_v2 - wide.none, wide.oracle - wide.none
    t = wide.groupby(by)[["none", "duo_v2", "oracle", "gain", "oracle_gain"]].mean()
    per_seed = wide.groupby([*by, "seed"]).gain.mean().groupby(by)
    t["gain_worst_seed"], t["seeds"] = per_seed.min(), per_seed.size()
    t["recovered"] = (t.gain / t.oracle_gain).where(t.oracle_gain >= 1)
    c = hit[hit.arm == "duo_v2"].groupby(by)[["tp", "fn", "fp", "tn"]].sum()
    t["attackers_accepted_pct"] = 100 * c.fn / (c.fn + c.tp)
    t["honest_ignored_pct"] = 100 * c.fp / (c.fp + c.tn)
    if by == ["model"]:
        clean = s[s.attack == "clean"].pivot_table(index=["model", "seed"], columns="arm", values="honest_acc")
        if {"none", "duo_v2"} <= set(clean.columns):
            t["clean_change"] = (clean.duo_v2 - clean.none).groupby("model").mean()
    return t.round(2)


def report(raw, out, prefix="all", show=print):
    """Write everything; a figure that fails is printed and does not stop the rest."""
    import matplotlib.pyplot as plt
    from . import figures
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s = build_summary(raw, out, prefix)
    broken = s[s.broken_rounds > 0]
    print(f"{len(s)} runs. Runs with a non-positive BatchNorm variance or a non-finite model: {len(broken)}")
    if len(broken):
        show(broken[[*KEYS, "honest_acc", "min_bn_var", "broken_rounds"]])
    cells = kt.over_seeds(s)
    cells.to_csv(out / f"{prefix}_over_seeds.csv", index=False)
    for name, by in (("gain_by_model", ["model"]), ("gain_by_model_attack", ["model", "attack"])):
        table = gain_table(s, by)
        table.to_csv(out / f"{prefix}_{name}.csv")
        show(table)
    for name in ("gain_by_model", "accuracy_vs_f", "detection_errors"):
        try:
            getattr(figures, name)(s, out / f"{prefix}_{name}.png")
            if show is not print:  # in a notebook
                plt.show()
            plt.close("all")
        except Exception:
            traceback.print_exc()
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("results", nargs="+")
    a = ap.parse_args()
    raw = load(a.results)
    if not raw:
        sys.exit("No results of duo_fl found.")
    import matplotlib
    matplotlib.use("Agg")
    pd.set_option("display.width", 200, "display.max_columns", 30)
    report(raw, a.out)
