"""Regenerate fedhep_plus_pilot.ipynb from oreh/fedhep_plus/*.py.

    python oreh/build_fedhep_plus_notebook.py

The notebook writes the package out with %%writefile because fedhep_plus is not on GitHub; this
script keeps those cells identical to the files on disk. Edit the .py files, never the cells.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE / "fedhep_plus"
OUT = HERE / "fedhep_plus_pilot.ipynb"
PKG_FILES = ("__init__.py", "attacks.py", "detector.py", "hooks.py", "engine.py", "runner.py",
             "baseline_engine.py", "compare_runner.py")
BASE_REV = "03ebf12bf0e14673e0332012132862935b29344b"


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


INTRO = """\
# FedHEP+ · Idea 3 (accept/ignore) on the v5 engine

Kaggle GPU T4 ×2. Plan, config sources and how to read the results: `oreh/final_plan_dev.md`.

One experiment: does the Accept/Ignore counter improve FedHEP v4 and v5 under attack, and how
do they compare with five baselines (FedBABU, FedRoD, IFCA, Ditto, Multi-Krum)? 9 methods
(v4, v4 + counter, v5, v5 + counter, 5 baselines) × 8 attack families × rates 0.2 / 0.3, plus
one clean run per method.

The counter is 2-bit, asymmetric (+1 on a clean round, −2 on a flagged one), Accept at ≥ 2,
never permanent: an Ignored client still receives the model, trains and is scored, so it can
return.

`p_i` comes from a formula-based placeholder detector (`fedhep_plus/detector.py`), not yet the
learned detector of idea 2. Config matches `fedhep_v5_master.json`: CIFAR-100, moderate
(α = 0.5), 15 clients, 25 rounds, 10000 / 3000 samples, lr 0.05, batch 32, strict fp32, seed 42.

Outputs (summary CSVs, long-format CSVs for plotting, per-job JSONs, `config_used.json`) are
described column by column in `README_outputs.md`, written by the last cell and included in the zip.
"""

CONFIG = """\
import time
T_START = time.time()

STAGE = "run"     # run | smoke  (smoke: tiny CPU check that the pipeline runs, nothing to read into)
# 153 jobs: ~6.3 h of training on T4 x2 if T4 matches the master JSON timings (unverified),
# plus the cost of evaluating every round (not measured).
# Kaggle kills a session at 12 h, before the final zip cell could run. After TIME_BUDGET_H hours
# (counted from this cell) the running shards are stopped, finished jobs are kept, and the
# notebook goes on to collect and zip. Attach this notebook's output as input to the next
# version and re-run: finished jobs are restored from it and only the missing ones run.
TIME_BUDGET_H = 11.0
# Rounds between evaluations = resolution of the accuracy-vs-round curves (the final round is
# always evaluated). 1 = every round; raise it to 5 if the run is too slow.
EVAL_EVERY = 1
"""

BOOT = f"""\
import os, sys, tempfile, subprocess
from pathlib import Path

# Pinned to the latest commit on origin/main with the v5 engine (HierarchicalEnsembleEngine,
# DefenseHook, experiment_configs, baselines factory).
BASE_REV = "{BASE_REV}"
KAGGLE = Path("/kaggle/working").is_dir()
roots = [Path(os.environ.get("FEDHEP_REPO", ".")).resolve(), *Path.cwd().parents]
if KAGGLE:
    roots += [Path("/kaggle/working/Topology-aware-FDL")]
    roots += [p.parent.parent for p in Path("/kaggle/input").rglob("src/core/hierarchical_ensemble_engine.py")]
ROOT = next((p for p in roots if (p / "src/core/hierarchical_ensemble_engine.py").is_file()), None)
if ROOT is None:
    if not KAGGLE:
        raise RuntimeError("Open this notebook from the FedHEP checkout, or set FEDHEP_REPO.")
    ROOT = Path(tempfile.gettempdir()) / f"fedhep-{{BASE_REV}}"
    ROOT.mkdir(exist_ok=True)

    def git(*args):
        subprocess.run(["git", "-C", str(ROOT), *args], check=True)

    if not (ROOT / ".git").is_dir():
        git("init", "--quiet")
    if not (ROOT / "src/core/hierarchical_ensemble_engine.py").is_file():
        git("config", "remote.origin.url", "https://github.com/nam200718/Topology-aware-FDL.git")
        git("fetch", "--depth=1", "origin", BASE_REV)
        git("checkout", "FETCH_HEAD", "--", "src", "scripts")

WORK = (Path("/kaggle/working") if KAGGLE else Path(tempfile.gettempdir())) / "fedhep_plus_pilot"
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WORK))
os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(WORK), os.environ.get("PYTHONPATH", "")])
os.environ["FEDHEP_DATA"] = str(ROOT / "data")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
print("Repository", ROOT, "| Working dir", WORK)

# CIFAR-100 is read from a Kaggle dataset attached as input: v5's get_cifar100 symlinks the first
# folder under /kaggle/input that holds the python-pickle files (train, test, meta) and never
# downloads then. Checked here so a missing input fails now instead of silently downloading.
if KAGGLE and STAGE == "run":
    found = [p.parent for p in Path("/kaggle/input").rglob("train")
             if (p.parent / "test").is_file() and (p.parent / "meta").is_file()]
    if not found:
        raise RuntimeError("CIFAR-100 (python version: folder with train, test, meta) not found under "
                           "/kaggle/input. Add the dataset as input to this notebook.")
    print("CIFAR-100 found at", found[0])
"""

LAUNCH = """\
import importlib
import json as _json
import shutil
import zipfile

import pandas as pd
import torch
from IPython.display import display

n_gpu = torch.cuda.device_count()
if STAGE == "run" and not n_gpu:
    raise RuntimeError("No GPU visible: set Accelerator to GPU T4 x2, or use STAGE = 'smoke'.")
devices = [f"cuda:{i}" for i in range(n_gpu)] if STAGE == "run" else ["cpu"]
print("Devices:", devices)

if STAGE == "run":
    BASE = dict(dataset="cifar100", regime="moderate", clients=15, rounds=25,
                train=10000, test=3000, lr=0.05, eval_every=EVAL_EVERY)
elif STAGE == "smoke":
    BASE = dict(dataset="cifar10", regime="moderate", clients=6, rounds=2,
                train=240, test=120, lr=0.05, eval_every=1)
else:
    raise ValueError(STAGE)
SEED = 42
DEADLINE = T_START + TIME_BUDGET_H * 3600
CONFIG_USED = dict(stage=STAGE, base_rev=BASE_REV, base=BASE, seed=SEED,
                   model="resnet9", local_steps=3, batch_size=32, precision="strict_fp32")

from fedhep_plus.detector import FEATURES


def summary_row(d, keys):
    \"\"\"One row per run: identifying job fields + final accuracies. `open_acc` is v5's own
    sample-weighted open-set accuracy over all clients' test data (attackers' included);
    the two client means below are unweighted, from the per-client file.\"\"\"
    atk = set(d["attackers"])
    pc = {int(c): a for c, a in d.get("per_client_open", {}).items()}
    honest = [a for c, a in pc.items() if c not in atk]
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
    return dict({k: d["job"][k] for k in keys}, n_attackers=len(atk),
                open_acc=d["accuracy"]["open"]["mean"], open_b10=d["accuracy"]["open"]["bottom10"],
                closed_acc=d["accuracy"]["closed"]["mean"],
                client_mean_open_all=mean(list(pc.values())), client_mean_open_honest=mean(honest),
                seconds=d["accuracy"]["seconds"])


def write_tables(raw, keys, tag):
    \"\"\"Long-format CSVs for plotting: one row per (run, eval round) / (run, client) /
    (run, round, client). Returns them as DataFrames.\"\"\"
    ident = lambda d: {k: d["job"][k] for k in keys}
    curves = pd.DataFrame([dict(ident(d), round=h["round"], open=h["open"], closed=h["closed"],
                                paper=h["paper"])
                           for d in raw for h in d["accuracy"]["history"]])
    per_client = pd.DataFrame([dict(ident(d), cid=int(c), is_attacker=int(c) in d["attackers"], open_acc=a)
                               for d in raw for c, a in d.get("per_client_open", {}).items()])
    telemetry = pd.DataFrame([dict(ident(d), round=r["round"], cid=r["cid"], attacker=r["attacker"],
                                   attacking=r["attacking"], p=r["p"], accepted=r["accepted"],
                                   counter=r["counter"],
                                   **dict(zip(FEATURES, r["features"] or [None] * len(FEATURES))))
                              for d in raw for r in d.get("telemetry", [])])
    for name, df in (("curves", curves), ("per_client", per_client), ("telemetry", telemetry)):
        if len(df):
            df.to_csv(WORK / f"{tag}_{name}_{STAGE}.csv", index=False)
    return curves, per_client, telemetry


def restore_previous(tag, out_dir):
    \"\"\"Copy finished results of an earlier run attached under /kaggle/input (its output folder or
    its zip). Files from a different code version have different names and are simply unused.\"\"\"
    src = Path("/kaggle/input")
    if not src.is_dir():
        return 0
    n = 0
    for p in src.rglob(f"{tag}_results/*.json"):
        if not (out_dir / p.name).exists():
            shutil.copy2(p, out_dir / p.name)
            n += 1
    for z in src.rglob("fedhep_plus_*_outputs.zip"):
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():
                parts = Path(member).parts
                if len(parts) >= 2 and parts[-2] == f"{tag}_results" and member.endswith(".json"):
                    if not (out_dir / parts[-1]).exists():
                        (out_dir / parts[-1]).write_bytes(zf.read(member))
                        n += 1
    return n


def launch(module, jobs, tag):
    \"\"\"Shard `jobs` over `devices`, one subprocess each; finished jobs are skipped on re-run.

    Returns only the result files of these jobs under the current code version, so results left
    in the folder by an older version of the package are never mixed in. Stops the shards once
    DEADLINE passes and returns whatever finished.\"\"\"
    mod = importlib.import_module(module)
    out_dir = WORK / f"{tag}_results"
    out_dir.mkdir(exist_ok=True)
    print(f"{tag}: restored {restore_previous(tag, out_dir)} result file(s) from /kaggle/input")
    version = mod.code_version()
    paths = [mod.job_path(out_dir, job, version) for job in jobs]
    missing = sum(not p.exists() for p in paths)
    if missing == 0:
        print(f"{tag}: all {len(jobs)} jobs already done")
        return [_json.loads(p.read_text()) for p in paths]
    if time.time() > DEADLINE:
        print(f"{tag}: time budget already used up, skipping {missing} job(s)")
        return [_json.loads(p.read_text()) for p in paths if p.exists()]
    jobs_path = WORK / f"{tag}_jobs.json"
    jobs_path.write_text(_json.dumps(jobs))
    procs, logs = [], []
    for i, dev in enumerate(devices):
        log_path = WORK / f"{tag}_{i}.log"
        logs.append(log_path)
        with open(log_path, "w") as f:
            procs.append(subprocess.Popen(
                [sys.executable, "-u", "-m", module, "--jobs", str(jobs_path), "--out", str(out_dir),
                 "--device", dev, "--shard", f"{i}/{len(devices)}"],
                cwd=str(WORK), stdout=f, stderr=subprocess.STDOUT))
    t0 = time.perf_counter()
    timed_out = False
    while any(p.poll() is None for p in procs):
        time.sleep(120)
        n_done = sum(p.exists() for p in paths)
        print(f"[{(time.perf_counter() - t0) / 60:6.1f} min] {n_done}/{len(jobs)} jobs done", flush=True)
        if time.time() > DEADLINE:
            timed_out = True
            print(f"Time budget of {TIME_BUDGET_H} h reached: stopping shards, finished jobs are kept.")
            for p in procs:
                if p.poll() is None:
                    p.terminate()  # results are written via tmp + os.replace, so none is left half-written
            for p in procs:
                try:
                    p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    p.kill()
            break
    codes = [p.wait() for p in procs]
    for dev, log_path, rc in zip(devices, logs, codes):
        print(f"--- {dev} (exit {rc}) tail of {log_path.name} ---")
        print("".join(log_path.read_text().splitlines(keepends=True)[-12:]))
    results = [_json.loads(p.read_text()) for p in paths if p.exists()]
    if len(results) < len(jobs):
        print(f"{tag}: {len(jobs) - len(results)} of {len(jobs)} jobs missing. Attach this version's "
              "output as input to a new version and re-run to finish them.")
    if any(codes) and not timed_out:
        raise RuntimeError(f"{sum(1 for c in codes if c)} shard(s) had failed jobs; see the logs above. "
                           "Re-running this cell retries only the missing jobs.")
    return results
"""

EXP_MD = """\
## Experiment · Accept/Ignore counter vs. FedHEP v4/v5 and five baselines

9 methods × (1 clean + 8 attacks × rates 0.2, 0.3) = 153 jobs. Rate 0.3 of 15 clients rounds to
4 attackers (26.7%). Multi-Krum is told the true attacker count (`krum_num_byzantine`), a
favourable assumption for it, to be stated when reporting.

The question is answered by `X_counter_asym` vs `X` (same model, defense on vs off). Across
methods, read each against its own `clean` row; do not rank by absolute `open_acc`, since the
methods differ in prediction rule and resource budget (Reviewers 2 and 3). Sanity check first:
`clean` rows should land within ~2 points of the master JSON anchors (`topo_v51_bal_dl` 47.12,
`topo_v4` 46.57, `fedbabu` 47.60, `fedrod` 44.67, `ditto` 42.10, `ifca` 31.27).
"""

EXP = """\
from fedhep_plus.compare_runner import ATTACKS, METHODS

if STAGE == "smoke":
    methods, attacks, rates = ["topo_v51_bal_dl", "topo_v51_bal_dl_counter_asym", "ifca", "fedbabu"], ["alie"], [0.3]
else:
    methods, attacks, rates = list(METHODS), [a for a in ATTACKS if a != "clean"], [0.2, 0.3]
jobs = [dict(BASE, method=m, attack="clean", rate=0.0, seed=SEED) for m in methods]
jobs += [dict(BASE, method=m, attack=a, rate=r, seed=SEED) for m in methods for a in attacks for r in rates]
print(f"{len(jobs)} jobs")
CONFIG_USED["experiment"] = dict(methods=methods, attacks=attacks, rates=[0.0, *rates],
                                 n_attackers={str(r): max(1, round(r * BASE["clients"])) for r in rates},
                                 counter=dict(bits=2, up=1, down=2, accept_at=2),
                                 multikrum_told_true_f=True, n_jobs=len(jobs))
raw = launch("fedhep_plus.compare_runner", jobs, "exp")

if raw:
    from fedhep_plus.runner import tracking_metrics
    summary = pd.DataFrame([dict(summary_row(d, ["method", "attack", "rate"]),
                                 **(tracking_metrics(d["telemetry"], d["job"]["rounds"]) if d.get("telemetry") else {}))
                            for d in raw]).sort_values(["method", "attack", "rate"])
    clean = summary[summary.attack == "clean"].set_index("method")["open_acc"]
    summary["drop_vs_clean"] = summary.open_acc - summary.method.map(clean)
    summary.to_csv(WORK / f"exp_summary_{STAGE}.csv", index=False)
    write_tables(raw, ["method", "attack", "rate"], "exp")
    display(summary.pivot_table(index="method", columns=["attack", "rate"], values="open_acc").round(2))
    display(summary[summary.attack != "clean"].pivot_table(
        index="method", columns="rate", values="drop_vs_clean", aggfunc="mean").round(2))
    counter = summary[summary.method.str.endswith("_counter_asym")]
    display(counter.set_index(["method", "attack", "rate"])[
        ["open_acc", "poison_accepted_pct", "benign_ignored_pct", "benign_ignored_at_end",
         "benign_recovery_rounds", "detector_auc"]].round(2))
"""

README_OUTPUTS = """\
# Outputs of fedhep_plus_pilot.ipynb

`config_used.json` is the configuration this run actually used. Raw per-job results are in
`exp_results/*.json`; every CSV below is derived from them. `<stage>` is `run` (or `smoke`).
Every run is keyed by `method`, `attack`, `rate` (rate 0.0 only with attack `clean`).
Methods `topo_v4_counter_asym` / `topo_v51_bal_dl_counter_asym` are `topo_v4` / `topo_v51_bal_dl`
with the Accept/Ignore counter on; everything else about them is identical.

## `exp_summary_<stage>.csv`: one row per run

| Column | Meaning |
|---|---|
| `n_attackers` | number of attacker clients |
| `open_acc`, `open_b10` | final open-set accuracy (%) and bottom-10% client accuracy, as v5 computes them: sample-weighted over all clients' local test data, attackers' included |
| `closed_acc` | final closed-set accuracy (%) |
| `client_mean_open_all`, `client_mean_open_honest` | unweighted mean of per-client open accuracy over all clients / over non-attackers only |
| `seconds` | wall-clock training time of the run |
| `drop_vs_clean` | `open_acc` minus the same method's `clean` `open_acc` (percentage points) |
| `benign_ignored_pct`, `poison_accepted_pct`, `detector_auc`, `benign_flagged_pct`, `benign_recovery_rounds`, `benign_ignored_at_end` | FedHEP runs only (empty for baselines); see `fedhep_plus/runner.py::tracking_metrics`. Meaningful for the `_counter_asym` methods; for plain `topo_v4` / `topo_v51_bal_dl` every update is accepted |

## Long tables for plotting

- `exp_curves_<stage>.csv`: one row per run x evaluated round. Columns `round`, `open`, `closed`,
  `paper` (%). Evaluated every `EVAL_EVERY` rounds (1 = every round), plus the final round.
- `exp_per_client_<stage>.csv`: one row per run x client. Columns `cid`, `is_attacker`,
  `open_acc` (%) at the final round.
- `exp_telemetry_<stage>.csv`: one row per run x round x client, FedHEP runs only (the baselines
  have no detector).

| Telemetry column | Meaning |
|---|---|
| `attacker` | the client is an attacker |
| `attacking` | it sent a poisoned update in this round |
| `p` | detector score. **Not a calibrated probability** |
| `e_dir`, `e_norm`, `e_dup`, `e_sign` | detector features (`e_sign` is logged, not scored) |
| `accepted` | the update entered aggregation (always true without the counter) |
| `counter` | saturating-counter value after this round (empty without the counter) |

## Plot ideas

| Plot | Source |
|---|---|
| Accuracy vs attack rate per method, one panel per attack | `exp_summary` |
| `drop_vs_clean` heatmap, method x attack | `exp_summary` |
| Gain of the counter: `X_counter_asym` minus `X`, per attack and rate | `exp_summary` |
| Accuracy vs round, with and without the counter | `exp_curves` |
| `p` over rounds, attackers vs benign; counter trajectories; ROC from `p` against `attacking` | `exp_telemetry` |
| Per-client accuracy, honest vs attacker | `exp_per_client` |
"""

PACK = 'README_OUTPUTS = """\\\n' + README_OUTPUTS + '"""\n' + """\
(WORK / "README_outputs.md").write_text(README_OUTPUTS, encoding="utf-8")
(WORK / "config_used.json").write_text(_json.dumps(CONFIG_USED, indent=1), encoding="utf-8")

# Everything a later analysis needs, in one download. Built outside WORK, then moved in, so the
# archive never tries to include itself.
name = f"fedhep_plus_{STAGE}_outputs"
archive = WORK / f"{name}.zip"
if archive.exists():
    archive.unlink()
tmp_zip = shutil.make_archive(str(Path(tempfile.gettempdir()) / name), "zip", root_dir=WORK)
shutil.move(tmp_zip, archive)
print(archive)
"""


def build():
    cells = [md(INTRO), code(CONFIG), md("### Bootstrap: pinned v5 checkout"), code(BOOT),
             md("### `fedhep_plus/` package\n"
                "Generated from `oreh/fedhep_plus/*.py` by `oreh/build_fedhep_plus_notebook.py`. "
                "Edit the `.py` files and regenerate; do not edit these cells."),
             code('os.makedirs("fedhep_plus", exist_ok=True)\n')]
    for name in PKG_FILES:
        cells.append(code(f"%%writefile fedhep_plus/{name}\n" + (PKG / name).read_text(encoding="utf-8")))
    cells += [md("### Shared setup"), code(LAUNCH),
              md(EXP_MD), code(EXP),
              md("### Package outputs"), code(PACK)]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.10"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
