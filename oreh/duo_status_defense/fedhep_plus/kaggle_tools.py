"""Helpers for running fedhep_plus experiments on Kaggle from a cloned repo.

The notebook only sets config and calls these: shard jobs over the GPUs with a time budget,
restore finished results from an earlier run attached under /kaggle/input, write the tables
used for plotting, and zip everything.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Callable, Iterable, List, Optional

from .detector import FEATURES
from .runner import tracking_metrics


def _is_result(d) -> bool:
    return isinstance(d, dict) and {"job", "accuracy", "attackers"} <= d.keys()


def find_results(roots: Iterable[Path]) -> dict:
    """{file name: result} for every per-job result JSON under `roots`, in folders or zip
    archives, recognised by content (keys job / accuracy / attackers), so it does not matter
    which folder Kaggle mounted them under. The first copy of a file name wins. Prints what
    each root contributed."""
    found = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            print(f"  {root}: not present")
            continue
        n0 = len(found)
        for p in root.rglob("*.json"):
            if p.name in found:
                continue
            try:
                d = json.loads(p.read_text())
            except (ValueError, OSError):
                continue
            if _is_result(d):
                found[p.name] = d
        for z in root.rglob("*.zip"):
            try:
                zf = zipfile.ZipFile(z)
            except zipfile.BadZipFile:
                continue
            with zf:
                for member in zf.namelist():
                    name = Path(member).name
                    if not member.endswith(".json") or name in found:
                        continue
                    try:
                        d = json.loads(zf.read(member))
                    except ValueError:
                        continue
                    if _is_result(d):
                        found[name] = d
        print(f"  {root}: {len(found) - n0} result file(s)")
    return found


def launch(module: str, jobs: List[dict], work: Path, tag: str, devices: List[str],
           deadline: float, job_path: Callable, version: str, poll_s: int = 120,
           strict: bool = True) -> List[dict]:
    """Run `python -m module` once per device on a shard of `jobs`; finished jobs are skipped.

    Returns the results of `jobs` under `version` that exist at the end. Once `deadline`
    (epoch seconds) passes the shards are stopped; finished results are kept (each is written
    via tmp + os.replace). FAILED jobs are printed at the next poll. If a shard failed for any
    other reason: raises when `strict`, otherwise prints it and returns what did finish."""
    out_dir = work / f"{tag}_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [job_path(out_dir, job, version) for job in jobs]
    missing = sum(not p.exists() for p in paths)
    print(f"{tag}: {len(jobs) - missing}/{len(jobs)} jobs already done")
    if missing and time.time() < deadline:
        jobs_path = work / f"{tag}_jobs.json"
        jobs_path.write_text(json.dumps(jobs))
        procs, logs = [], []
        for i, dev in enumerate(devices):
            log_path = work / f"{tag}_{i}.log"
            logs.append(log_path)
            with open(log_path, "a") as f:  # a retry keeps the first attempt's log
                procs.append(subprocess.Popen(
                    [sys.executable, "-u", "-m", module, "--jobs", str(jobs_path), "--out", str(out_dir),
                     "--device", dev, "--shard", f"{i}/{len(devices)}"],
                    cwd=str(work), stdout=f, stderr=subprocess.STDOUT))
        t0, timed_out = time.time(), False
        seen = set()

        def show_failures():
            for log_path in logs:
                for line in log_path.read_text(errors="replace").splitlines():
                    if ("] FAILED " in line or "Error: " in line) and (log_path, line) not in seen:
                        seen.add((log_path, line))
                        print(f"  !! {log_path.name}: {line[:300]}", flush=True)

        while any(p.poll() is None for p in procs):
            time.sleep(poll_s)
            done = sum(p.exists() for p in paths)
            print(f"[{(time.time() - t0) / 60:6.1f} min] {done}/{len(jobs)} jobs done", flush=True)
            show_failures()
            if time.time() > deadline:
                timed_out = True
                print("Time budget reached: stopping shards, finished jobs are kept.")
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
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
        show_failures()
        if any(codes) and not timed_out:
            n_done = sum(p.exists() for p in paths)
            message = (f"{sum(1 for c in codes if c)} shard(s) had failed jobs "
                       f"({n_done}/{len(jobs)} done); see {tag}_*.log. Re-running retries "
                       "only the missing jobs.")
            if strict:
                raise RuntimeError(message)
            print("!!", message)
    results = [json.loads(p.read_text()) for p in paths if p.exists()]
    if len(results) < len(jobs):
        print(f"{tag}: {len(jobs) - len(results)} jobs missing. Attach this version's output as input "
              "to a new version and re-run to finish them.")
    return results


TAIL_ROUNDS = 5  # honest_acc averages this many final evaluated rounds
NOT_CLEAN_KEYS = ("attack", "rate", "f")  # job keys that differ between a run and its clean twin


def honest_curve(d: dict, exclude=None) -> List[tuple]:
    """[(round, unweighted mean open accuracy over clients not in `exclude`)]; `exclude` defaults
    to the run's own attackers. Results saved before per_client_history existed give one point."""
    out = set(d["attackers"] if exclude is None else exclude)
    history = d.get("per_client_history") or [
        dict(round=d["job"]["rounds"], open=d.get("per_client_open", {}))]
    curve = []
    for h in history:
        accs = [a for c, a in h["open"].items() if int(c) not in out]
        if accs:
            curve.append((h["round"], sum(accs) / len(accs)))
    return curve


def honest_acc(d: dict, exclude=None) -> Optional[float]:
    tail = [a for _, a in honest_curve(d, exclude)[-TAIL_ROUNDS:]]
    return sum(tail) / len(tail) if tail else None


def honest_drop(d: dict, clean: Optional[dict]) -> Optional[float]:
    """Accuracy minus the clean twin's, both over this run's honest clients."""
    if clean is None:
        return None
    a, b = honest_acc(d), honest_acc(clean, exclude=d["attackers"])
    return None if a is None or b is None else round(a - b, 2)


def confusion_counts(telemetry: List[dict]) -> dict:
    """Counts over (client, round). Positive = the client poisoned that round, predicted positive =
    ignored. An attacker's resting round is a negative, because its update is honest."""
    n = lambda attacking, accepted: sum(
        r["attacking"] == attacking and r["accepted"] == accepted for r in telemetry)
    return dict(tp=n(True, False), fn=n(True, True), fp=n(False, False), tn=n(False, True))


def summary_row(d: dict, keys: Iterable[str]) -> dict:
    """One row per run. Compare methods on `honest_acc` / `drop_vs_clean`. `open_acc` is the engines'
    own pooled accuracy: it leaves attackers out for FedHEP but includes them for some baseline and
    attack pairs, so it is not comparable across methods."""
    atk = set(d["attackers"])
    pc = {int(c): a for c, a in d.get("per_client_open", {}).items()}
    honest = [a for c, a in pc.items() if c not in atk]
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
    acc = honest_acc(d)
    row = dict({k: d["job"][k] for k in keys}, n_attackers=len(atk),
               honest_acc=None if acc is None else round(acc, 2),
               open_acc=d["accuracy"]["open"]["mean"], open_b10=d["accuracy"]["open"]["bottom10"],
               closed_acc=d["accuracy"]["closed"]["mean"],
               client_mean_open_all=mean(list(pc.values())), client_mean_open_honest=mean(honest),
               seconds=d["accuracy"]["seconds"])
    if d.get("telemetry"):
        row.update(tracking_metrics(d["telemetry"], d["job"]["rounds"]))
        row.update(confusion_counts(d["telemetry"]))
    return row


def write_tables(raw: List[dict], keys: List[str], work: Path, prefix: str):
    """`<prefix>_summary.csv` plus long-format `<prefix>_curves/per_client/telemetry.csv`."""
    import pandas as pd
    ident = lambda d: {k: d["job"][k] for k in keys}
    twin = lambda d: tuple(d["job"][k] for k in keys if k not in NOT_CLEAN_KEYS)
    clean = {twin(d): d for d in raw if d["job"].get("attack") == "clean"}
    summary = pd.DataFrame([dict(summary_row(d, keys), drop_vs_clean=honest_drop(d, clean.get(twin(d))))
                            for d in raw]).sort_values(keys)
    curves = pd.DataFrame([dict(ident(d), round=h["round"], open=h["open"], closed=h["closed"],
                                paper=h["paper"], honest=honest.get(h["round"]))
                           for d in raw for honest in [dict(honest_curve(d))]
                           for h in d["accuracy"]["history"]])
    per_client = pd.DataFrame([dict(ident(d), cid=int(c), is_attacker=int(c) in d["attackers"], open_acc=a)
                               for d in raw for c, a in d.get("per_client_open", {}).items()])
    telemetry = pd.DataFrame([dict(ident(d), round=r["round"], cid=r["cid"], attacker=r["attacker"],
                                   attacking=r["attacking"], p=r["p"], accepted=r["accepted"],
                                   counter=r["counter"],
                                   **dict(zip(FEATURES, r["features"] or [None] * len(FEATURES))))
                              for d in raw for r in d.get("telemetry", [])])
    for name, df in (("summary", summary), ("curves", curves), ("per_client", per_client),
                     ("telemetry", telemetry)):
        if len(df):
            df.to_csv(work / f"{prefix}_{name}.csv", index=False)
    return summary


def over_seeds(summary, value: str = "honest_acc"):
    """mean / std / number of seeds of `value` per (method, attack, f). Check `n`: a run stopped by
    the time budget can leave cells with fewer seeds."""
    return (summary.groupby(["method", "attack", "f"])[value]
            .agg(["mean", "std", "count"]).rename(columns={"count": "n"}).reset_index())


def worst_attack(summary):
    """Per method: the attacked (attack, f) cell with the lowest seed-mean honest_acc, plus clean."""
    cells = over_seeds(summary)
    clean = cells[cells.attack == "clean"].set_index("method")["mean"].rename("clean")
    hit = cells[cells.attack != "clean"].dropna(subset=["mean"])
    worst = hit.loc[hit.groupby("method")["mean"].idxmin()].set_index("method")
    return worst.join(clean)


def confusion_table(summary, by=("method",)):
    """tp / fn / fp / tn summed over runs, with the two error rates in percent. Rates are pooled
    over (client, round), so cells with more attackers weigh more in poison_accepted_pct."""
    t = summary.dropna(subset=["tp"]).groupby(list(by))[["tp", "fn", "fp", "tn"]].sum().astype(int)
    t["poison_accepted_pct"] = 100.0 * t.fn / (t.tp + t.fn)
    t["benign_ignored_pct"] = 100.0 * t.fp / (t.fp + t.tn)
    return t


def pack(work: Path, name: str, include: Optional[List[str]] = None) -> Path:
    """Zip `work` (or only the `include` entries of it) to `work/<name>.zip`, built outside
    `work` so the archive never contains itself."""
    archive = work / f"{name}.zip"
    if archive.exists():
        archive.unlink()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_zip = Path(tmp) / f"{name}.zip"
        with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(work.rglob("*")):
                rel = p.relative_to(work)
                if p.is_file() and (include is None or rel.parts[0] in include):
                    zf.write(p, rel.as_posix())
        shutil.move(str(tmp_zip), archive)
    return archive
