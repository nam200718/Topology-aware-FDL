"""Run accept/ignore jobs. One process handles one shard on one device; finished jobs resume.

    python -m fedhep_plus.runner --jobs jobs.json --out results --device cuda:0 --shard 0/2
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

# Packages live in oreh/<group>/<package>: oreh/duo_status_defense/fedhep_plus and
# oreh/attn/attnn. Both group folders go on sys.path so each imports the other top-level.
OREH = Path(__file__).resolve().parents[2]
ROOT = OREH.parent
PKG_DIRS = (OREH / "duo_status_defense", OREH / "attn")
for path in (str(ROOT), *map(str, PKG_DIRS)):
    if path not in sys.path:
        sys.path.insert(0, path)
os.environ["HEP_DISABLE_ROUND_CHECKPOINT"] = "1"

import torch  # noqa: E402

ARMS = ("none", "sccf_ttt", "soft", "counter_sym", "counter_asym", "counter_sym_cut")
SCENARIOS = {  # name -> (payload, schedule)
    "clean": ("none", "always"),
    "alie": ("alie", "always"),
    "ipm": ("ipm", "always"),
    "minmax": ("minmax", "always"),
    "minsum": ("minsum", "always"),
    "on_off": ("ipm", "on_off"),
    "delayed_onset": ("alie", "delayed_onset"),
    "sign_flip": ("sign_flip", "always"),
    "label_flip": ("label_flip", "always"),
}


NOT_VERSIONED = {"kaggle_tools.py", "plots.py"}  # only read finished results


def code_version() -> str:
    """Hash of everything that can change a result. Editing tables or plots keeps old results valid."""
    h = hashlib.sha256()
    own = [f for f in Path(__file__).parent.glob("*.py") if f.name not in NOT_VERSIONED]
    for f in sorted([*own, *(ROOT / "src").rglob("*.py")]):
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def job_path(out, job, version) -> Path:
    key = hashlib.sha256(json.dumps([job, version], sort_keys=True).encode()).hexdigest()[:10]
    return Path(out) / f"{job['scenario']}__{job['arm']}__s{job['seed']}__{key}.json"


def make_hook(arm, engine):
    from src.core.defense_hooks import NoOpDefenseHook
    from .hooks import SaturatingCounterHook, SoftWeightHook
    n = engine.config.clients.num_clients
    if arm == "none":
        return NoOpDefenseHook()
    if arm == "soft":
        return SoftWeightHook()
    if arm == "counter_sym":
        return SaturatingCounterHook(n, up=1, down=1)
    if arm == "counter_asym":
        return SaturatingCounterHook(n, up=1, down=2)
    if arm == "counter_sym_cut":  # report's fix for counter_sym's on_off blind spot
        return SaturatingCounterHook(n, up=1, down=1, hard_tau=0.9)
    if arm == "sccf_ttt":  # same defaults as src/core/unified_defended_engine.py
        from src.defense.config import DefenseConfig
        from src.defense.hooks import MultiTierDefenseHook
        cfg = DefenseConfig(defense_mode="soft_cosine", temperature=0.5, temperature_decay=0.95,
                            temperature_min=0.1, defense_scope="both", norm_threshold=2.0)
        return MultiTierDefenseHook(n, engine.updater.multihead_model, cfg)
    raise ValueError(f"unknown arm {arm!r}")


def auc(pos, neg):
    if not pos or not neg:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def tracking_metrics(rows, rounds):
    benign = [r for r in rows if not r["attacker"]]
    poison = [r for r in rows if r["attacking"]]
    rate = lambda xs: None if not xs else 100.0 * sum(xs) / len(xs)
    spells = []  # consecutive rejected rounds of benign clients that later came back
    stuck = 0
    for cid in {r["cid"] for r in benign}:
        run = 0
        for r in sorted((r for r in benign if r["cid"] == cid), key=lambda r: r["round"]):
            if not r["accepted"]:
                run += 1
            elif run:
                spells.append(run)
                run = 0
        stuck += run > 0
    return {
        "benign_ignored_pct": rate([not r["accepted"] for r in benign]),
        "poison_accepted_pct": rate([r["accepted"] for r in poison]),
        "detector_auc": auc([r["p"] for r in poison], [r["p"] for r in benign]),
        "benign_flagged_pct": rate([r["p"] > 0.5 for r in benign]),
        "benign_recovery_rounds": sum(spells) / len(spells) if spells else None,
        "benign_ignored_at_end": stuck,
    }


def run_job(job, device):
    from scripts.run_paper_v4_benchmark import _enforce_strict_fp32, _extract_method_result
    from src.baselines.experiment_configs import create_personalization_config
    from src.core.aggregator import FedAvgAggregator
    from src.topologies.checks import check_hierarchical_invariant
    from src.topologies.hierarchical import HierarchicalTopology
    from src.utils.random import set_seed
    from .engine import PlusEngine

    _enforce_strict_fp32()
    rounds = job["rounds"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg = create_personalization_config(job["method"], job["regime"], base_defaults=dict(
            dataset=job["dataset"], model_name="resnet9", num_clients=job["clients"],
            local_lr=job["lr"], local_steps=3, num_rounds=rounds,
            eval_interval=job.get("eval_every", max(1, rounds // 5)),
            train_subset=job["train"], test_subset=job["test"], data_dir=os.environ.get(
                "FEDHEP_DATA", str(ROOT / "data"))), output_dir=tmp)
        cfg.env.seed = job["seed"]
        cfg.clients.local_batch_size = 32
        cfg.experiment_name = f"{job['scenario']}_{job['arm']}_s{job['seed']}"
        payload, schedule = SCENARIOS[job["scenario"]]
        args = {"on_off": dict(on=1, period=4), "delayed_onset": dict(onset=rounds // 2 + 1)}
        clusters = cfg.topology.params.get("num_clusters", 3)
        # The first dataset load in a process consumes global RNG; later loads hit v5's cache.
        # Load first and seed afterwards, so a job gives the same result wherever it runs.
        PlusEngine(cfg, HierarchicalTopology(num_clusters=clusters), FedAvgAggregator(), device=device)
        set_seed(job["seed"])
        topo = HierarchicalTopology(num_clusters=clusters)
        engine = PlusEngine(cfg, topo, FedAvgAggregator(), device=device, payload=payload,
                            schedule=schedule, num_attackers=job["f"], schedule_args=args.get(schedule),
                            use_dup=job.get("use_dup", True))
        check_hierarchical_invariant(topo, job["clients"])
        engine.defense_hook = make_hook(job["arm"], engine)
        t0 = time.perf_counter()
        engine.run()
        out = _extract_method_result(engine, rounds, time.perf_counter() - t0)
    return dict(job=job, accuracy=out, tracking=tracking_metrics(engine.telemetry, rounds),
                attackers=engine.attackers, telemetry=engine.telemetry,
                per_client_open=per_client_open(engine), device=str(device))


def per_client_open(engine):
    """{client id: open-set accuracy} at the last (always the final) evaluation, attackers included."""
    accs = getattr(engine, "_last_per_client_open_accuracy", None) or {}
    return {str(c): round(float(a), 4) for c, a in sorted(accs.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    jobs = json.loads(Path(a.jobs).read_text())[i::n]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    version, failed = code_version(), 0
    for k, job in enumerate(jobs, 1):
        path = job_path(a.out, job, version)
        name = f"{job['scenario']}/{job['arm']}/s{job['seed']}"
        if path.exists():
            print(f"[{k}/{len(jobs)}] skip {name}", flush=True)
            continue
        try:
            res = run_job(job, a.device)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(res))
            os.replace(tmp, path)
            print(f"[{k}/{len(jobs)}] done {name} open={res['accuracy']['open']['mean']} "
                  f"({res['accuracy']['seconds']:.0f}s)", flush=True)
        except Exception:
            failed += 1
            print(f"[{k}/{len(jobs)}] FAILED {name}\n{traceback.format_exc()}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
