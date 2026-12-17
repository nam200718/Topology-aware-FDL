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
           deadline: float, job_path: Callable, version: str, poll_s: int = 120) -> List[dict]:
    """Run `python -m module` once per device on a shard of `jobs`; finished jobs are skipped.

    Returns the results of `jobs` under `version` that exist at the end. Once `deadline`
    (epoch seconds) passes the shards are stopped; finished results are kept (each is written
    via tmp + os.replace). Raises if a shard failed for any other reason."""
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
            with open(log_path, "w") as f:
                procs.append(subprocess.Popen(
                    [sys.executable, "-u", "-m", module, "--jobs", str(jobs_path), "--out", str(out_dir),
                     "--device", dev, "--shard", f"{i}/{len(devices)}"],
                    cwd=str(work), stdout=f, stderr=subprocess.STDOUT))
        t0, timed_out = time.time(), False
        while any(p.poll() is None for p in procs):
            time.sleep(poll_s)
            done = sum(p.exists() for p in paths)
            print(f"[{(time.time() - t0) / 60:6.1f} min] {done}/{len(jobs)} jobs done", flush=True)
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
        if any(codes) and not timed_out:
            n_done = sum(p.exists() for p in paths)
            raise RuntimeError(f"{sum(1 for c in codes if c)} shard(s) had failed jobs "
                               f"({n_done}/{len(jobs)} done); see {tag}_*.log. Re-running retries "
                               "only the missing jobs.")
    results = [json.loads(p.read_text()) for p in paths if p.exists()]
    if len(results) < len(jobs):
        print(f"{tag}: {len(jobs) - len(results)} jobs missing. Attach this version's output as input "
              "to a new version and re-run to finish them.")
    return results


def summary_row(d: dict, keys: Iterable[str]) -> dict:
    """One row per run. `open_acc` is v5's sample-weighted open-set accuracy over all clients
    (attackers included); the client means are unweighted, from per_client_open."""
    atk = set(d["attackers"])
    pc = {int(c): a for c, a in d.get("per_client_open", {}).items()}
    honest = [a for c, a in pc.items() if c not in atk]
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
    row = dict({k: d["job"][k] for k in keys}, n_attackers=len(atk),
               open_acc=d["accuracy"]["open"]["mean"], open_b10=d["accuracy"]["open"]["bottom10"],
               closed_acc=d["accuracy"]["closed"]["mean"],
               client_mean_open_all=mean(list(pc.values())), client_mean_open_honest=mean(honest),
               seconds=d["accuracy"]["seconds"])
    if d.get("telemetry"):
        row.update(tracking_metrics(d["telemetry"], d["job"]["rounds"]))
    return row


def write_tables(raw: List[dict], keys: List[str], work: Path, prefix: str):
    """`<prefix>_summary.csv` plus long-format `<prefix>_curves/per_client/telemetry.csv`."""
    import pandas as pd
    ident = lambda d: {k: d["job"][k] for k in keys}
    summary = pd.DataFrame([summary_row(d, keys) for d in raw]).sort_values(keys)
    if "attack" in keys:
        clean = summary[summary.attack == "clean"].set_index("method")["open_acc"]
        summary["drop_vs_clean"] = summary.open_acc - summary.method.map(clean)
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
    for name, df in (("summary", summary), ("curves", curves), ("per_client", per_client),
                     ("telemetry", telemetry)):
        if len(df):
            df.to_csv(work / f"{prefix}_{name}.csv", index=False)
    return summary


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
