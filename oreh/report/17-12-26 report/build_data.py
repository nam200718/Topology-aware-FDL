"""Extract the numbers the report shows into data.js (window.REPORT_DATA), so index.html opens
offline from file:// with no server.

    python "oreh/report/17-12-26 report/build_data.py"

Sources (read only):
  oreh/duo_status_defense/results/run2_kaggle_fedhep/fedhep_plus_run/   153 runs, CIFAR-100
  oreh/attn/attnn/attnn_pilot/attnn_pilot/eval_fixed/                   AttNN MNIST pilot
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OREH = HERE.parents[1]
RUN = OREH / "duo_status_defense/results/run2_kaggle_fedhep/fedhep_plus_run"
ATT = OREH / "attn/attnn/attnn_pilot/attnn_pilot/eval_fixed"


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x, nd=3):
    if x in (None, "", "nan", "NaN"):
        return None
    v = float(x)
    return None if math.isnan(v) else round(v, nd)


def fedhep():
    summary = [dict(method=r["method"], attack=r["attack"], rate=float(r["rate"]),
                    acc=num(r["open_acc"], 2), honest=num(r["client_mean_open_honest"], 2),
                    drop=num(r["drop_vs_clean"], 2), n_att=int(r["n_attackers"]),
                    poison_acc=num(r.get("poison_accepted_pct"), 2),
                    benign_ign=num(r.get("benign_ignored_pct"), 2),
                    benign_end=num(r.get("benign_ignored_at_end"), 0),
                    auc=num(r.get("detector_auc"), 3))
               for r in rows(RUN / "exp_summary.csv")]
    curves = defaultdict(dict)
    for r in rows(RUN / "exp_curves.csv"):
        curves[f'{r["method"]}|{r["attack"]}|{float(r["rate"])}'][int(r["round"])] = num(r["open"], 2)
    curves = {k: [v[t] for t in sorted(v)] for k, v in curves.items()}

    # Per-round telemetry of the main method with the counter (all its runs) and, for the
    # detector playground, one clean round of the undefended run as the honest cohort.
    want = "topo_v51_bal_dl_counter_asym"
    tele = defaultdict(list)
    cohort = []
    for r in rows(RUN / "exp_telemetry.csv"):
        key = f'{r["method"]}|{r["attack"]}|{float(r["rate"])}'
        if r["method"] == want:
            tele[key].append([int(r["round"]), int(r["cid"]), r["attacker"] == "True",
                              r["attacking"] == "True", num(r["p"], 4), r["accepted"] == "True",
                              None if r["counter"] in ("", "nan") else int(float(r["counter"])),
                              num(r["e_dir"], 4), num(r["e_norm"], 4), num(r["e_dup"], 4)])
        if r["method"] == "topo_v51_bal_dl" and r["attack"] == "clean" and r["round"] == "12":
            cohort.append([num(r["e_dir"], 4), num(r["e_norm"], 4), num(r["e_dup"], 4)])
    return dict(summary=summary, curves=curves, telemetry=dict(tele), cohort=cohort,
                config=json.loads((RUN / "config_used.json").read_text()))


def attnn():
    metrics = [dict(method=r["method"], group=r["group"], auroc=num(r["auroc"], 4), tpr5=num(r["tpr5_val"]),
                    tpr1=num(r["tpr1_val"]))
               for r in rows(ATT / "metrics.csv") if r["group_by"] in ("stress", "attack", "q", "partition")]
    auroc_aq = [dict(method=r["method"], attack=r["attack"], q=float(r["q"]), auroc=num(r["auroc"], 4))
                for r in rows(ATT / "auroc_attack_q.csv")]
    curves = defaultdict(list)
    for r in rows(ATT / "belief_curves.csv"):
        curves[f'{r["method"]}|{r["attack"]}|{float(r["q"])}|{r["y"]}'].append(num(r["mean_l"], 2))
    fa = defaultdict(list)
    for r in rows(ATT / "belief_fa.csv"):
        fa[r["method"]].append(num(r["honest_alarm"]))
    bsum = [dict(method=r["method"], attack=r["attack"], q=float(r["q"]), by5=num(r["by5"]),
                 byR=num(r["byR"]), rtd=num(r["rtd_median"], 1), honest_ever=num(r["honest_ever_alarm"]))
            for r in rows(ATT / "belief_summary.csv")]
    fpr = [dict(method=r["method"], n=r["n"], partition=r["partition"], fpr5=num(r["fpr_at_val5"]),
                fpr5_clean=num(r["fpr_at_clean5"])) for r in rows(ATT / "fpr_q0.csv")]
    conf_rows = rows(ATT / "type_confusion_attnn.csv")
    labels = [k for k in conf_rows[0] if k]
    confusion = dict(labels=labels, matrix=[[int(r[k]) for k in labels] for r in conf_rows])
    cfg = json.loads((ATT.parent / "cfg.json").read_text())
    return dict(metrics=metrics, auroc_aq=auroc_aq, belief=dict(curves), false_alarm=dict(fa),
                belief_summary=bsum, fpr=fpr, confusion=confusion,
                config=dict(gen={k: cfg["gen"][k] for k in ("rounds", "n_train", "n_test", "q_train", "q_stress",
                                                             "partitions")},
                            train={k: cfg["train"][k] for k in ("d", "heads", "ffn", "layers", "lambda_type")}))


data = dict(fedhep=fedhep(), attnn=attnn())
out = HERE / "data.js"
out.write_text("window.REPORT_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB); fedhep runs {len(data['fedhep']['summary'])}, "
      f"telemetry runs {len(data['fedhep']['telemetry'])}, cohort {len(data['fedhep']['cohort'])}")


# Single self-contained file (CSS, data and JS inlined): opens anywhere, easy to send.
html = (HERE / "index.html").read_text(encoding="utf-8")
css = (HERE / "style.css").read_text(encoding="utf-8")
app = (HERE / "app.js").read_text(encoding="utf-8")
data_js = out.read_text(encoding="utf-8")
for tag, body in (('<link rel="stylesheet" href="style.css">', f"<style>\n{css}</style>"),
                  ('<script src="data.js"></script>', f"<script>\n{data_js}</script>"),
                  ('<script src="app.js"></script>', f"<script>\n{app}</script>")):
    assert html.count(tag) == 1, tag
    html = html.replace(tag, body)
standalone = HERE / "FedHEP_progress_17-12-26.html"
standalone.write_text(html, encoding="utf-8")
print(f"wrote {standalone} ({standalone.stat().st_size / 1024:.0f} KB)")
