"""Compare FedHEP v4/v5 (+defense) against the baselines under the same attacks.

Two experiments share this runner. The duo-status v2 study (plan_duo_v2.md) is described by
STAGES / stage_jobs below. The first study (2026-12-17) used METHODS / ATTACKS / RATES and was
written for the AAMAS reviewers' shared point (rebuttal, "Byzantine defense"): SCCF/TTT was
never evaluated against an adaptive attack (ALIE, Min-Max), and the baselines were never run
under any attack at all. Baselines: the strongest personalized ones in fedhep_v5_master.json
(FedBABU, FedRoD), the closest in structure (IFCA: per-cluster models; FedRoD: shared + personal
head), Ditto (designed for robustness) and Multi-Krum (a robust aggregator). One seed, full attack coverage, 3 rates (0, 0.2, 0.3) —
breadth over depth, since this is meant to answer "does it hold up at all", not to replace the
single-attack-type, multi-seed robustness table already in the paper.

    python -m fedhep_plus.compare_runner --jobs jobs.json --out results --device cuda:0 --shard 0/2

Job: {dataset, regime, clients, rounds, train, test, lr, method, attack, f, seed}, f = number of
attackers. Old jobs carry `rate` instead of `f`; round(rate * clients) hides the true share (0.3 of
15 is 4, 0.5 is 8, a majority), so new jobs should not.
method: any id of src/baselines (topo_v51_bal_dl, fedbabu, fedrs, ditto, ...); topo ids may end in
    "_" + a key of DEFENSES
attack: clean | alie | ipm | minmax | minsum | minsum_jitter | label_flip | sign_flip |
    gradient_ascent | random_noise
"""
import argparse
import gc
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

from .runner import code_version, per_client_open  # noqa: E402

METHODS = ("topo_v4", "topo_v4_counter_asym", "topo_v51_bal_dl", "topo_v51_bal_dl_counter_asym",
           "fedbabu", "fedrod", "ifca", "ditto", "multikrum")
ATTACKS = ("clean", "alie", "ipm", "minmax", "minsum",
           "label_flip", "sign_flip", "gradient_ascent", "random_noise")
RATES = (0.0, 0.2, 0.3)

# detector: detector.VERSIONS. counter: SaturatingCounterHook arguments, None = OracleHook.
# count_ignored: keep v5's cluster size, which still counts ignored clients (engine.py).
_V1 = dict(detector="v1", counter=dict(bits=2, up=1, down=2), count_ignored=True)
_V2 = dict(detector="v2", counter=dict(bits=3, up=1, down=4), count_ignored=False)
DEFENSES = {
    "counter_asym": _V1,                                        # name used by the first study
    "duo_v1": _V1,
    "duo_v1_momfix": dict(_V1, count_ignored=False),            # v1 + the cluster-size fix alone
    "duo_v2_thr": dict(_V2, counter=dict(bits=1, up=1, down=1)),  # v2 without memory: p > 0.5
    "duo_v2": _V2,
    "oracle": dict(_V2, counter=None),
}

BASE = "topo_v51_bal_dl"
STAGES = {
    "A": dict(methods=tuple(f"{BASE}_{d}" for d in ("duo_v1", "duo_v1_momfix", "duo_v2_thr",
                                                    "duo_v2", "oracle")),
              f=(3, 6)),
    "B": dict(methods=(BASE, f"{BASE}_duo_v2", "fedbabu", "fedrs", "ditto"), f=(2, 3, 4, 6, 7)),
}
STAGE_ATTACKS = ("label_flip", "sign_flip", "minsum", "minsum_jitter")


def stage_jobs(stage, base, seeds, methods=None):
    """All jobs of a stage, one seed after the other, so a run cut short still has full seeds.
    A and B build identical dicts for the runs they share, so those are computed once."""
    spec = STAGES[stage]
    cells = [("clean", 0)] + [(a, f) for a in STAGE_ATTACKS for f in spec["f"]]
    return [dict(base, method=m, attack=a, f=f, seed=s)
            for s in seeds for m in (methods or spec["methods"]) for a, f in cells]


def part_jobs(part, base, seeds):
    """Stages A and B together, split for two parallel notebooks that share no job:
    "fedhep" (every FedHEP arm) and "baselines". One full seed after the other."""
    if part not in ("fedhep", "baselines"):
        raise ValueError(part)
    jobs = []
    for s in seeds:
        for job in stage_jobs("A", base, [s]) + stage_jobs("B", base, [s]):
            if job["method"].startswith("topo") == (part == "fedhep") and job not in jobs:
                jobs.append(job)
    return jobs


def preflight_jobs(jobs):
    """Tiny one-round copies, two per method, that touch every method and the crafted attacks."""
    methods = list(dict.fromkeys(j["method"] for j in jobs))
    return [dict(jobs[0], method=m, attack=a, f=3, rounds=1, train=600, test=300)
            for m in methods for a in ("minsum", "minsum_jitter")]


def split_method(method):
    """'topo_v51_bal_dl_duo_v2' -> ('topo_v51_bal_dl', 'duo_v2'); no defense -> (method, None)."""
    for name in DEFENSES:
        if method.endswith(f"_{name}"):
            return method[: -len(name) - 1], name
    return method, None


def num_attackers(job) -> int:
    if job["attack"] == "clean":
        return 0
    return int(job["f"]) if "f" in job else max(1, round(job["rate"] * job["clients"]))


def job_path(out, job, version) -> Path:
    import hashlib
    key = hashlib.sha256(json.dumps([job, version], sort_keys=True).encode()).hexdigest()[:10]
    level = f"f{job['f']}" if "f" in job else f"r{job['rate']}"
    return Path(out) / f"{job['method']}__{job['attack']}__{level}__s{job['seed']}__{key}.json"


def record_per_client(engine):
    """Keep every evaluated round's per-client open accuracy. The engines only expose the last one,
    and their pooled accuracy counts attackers in some method/attack pairs and not in others."""
    history, run_round = [], engine.run_round

    def wrapped(round_num):
        out = run_round(round_num)
        if engine.should_evaluate(round_num):
            history.append(dict(round=round_num, open=per_client_open(engine)))
        return out

    engine.run_round = wrapped
    return history


def run_compare_job(job, device):
    from scripts.run_paper_v4_benchmark import _enforce_strict_fp32, _extract_method_result
    from src.baselines.experiment_configs import create_personalization_config
    from src.baselines.factory import build_baseline_engine
    from src.core.aggregator import FedAvgAggregator
    from src.topologies.hierarchical import HierarchicalTopology
    from src.utils.random import set_seed
    from .baseline_engine import make_plus as make_baseline_plus
    from .engine import PlusEngine
    from .hooks import OracleHook, SaturatingCounterHook

    _enforce_strict_fp32()
    method, attack = job["method"], job["attack"]
    is_topo = method.startswith("topo")
    base_method, defense = split_method(method)
    if defense and not is_topo:
        raise ValueError(f"{method}: defenses are only wired into the FedHEP engine")
    spec = DEFENSES[defense] if defense else dict(detector="v2", count_ignored=False)
    payload = "none" if attack == "clean" else attack
    f = num_attackers(job)
    rounds = job["rounds"]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg = create_personalization_config(base_method, job["regime"], base_defaults=dict(
            dataset=job["dataset"], model_name="resnet9", num_clients=job["clients"],
            local_lr=job["lr"], local_steps=3, num_rounds=rounds,
            eval_interval=job.get("eval_every", max(1, rounds // 5)),
            train_subset=job["train"], test_subset=job["test"], data_dir=os.environ.get(
                "FEDHEP_DATA", str(ROOT / "data"))), output_dir=tmp)
        cfg.env.seed = job["seed"]
        cfg.clients.local_batch_size = 32
        cfg.experiment_name = f"{method}_{attack}_f{f}_s{job['seed']}"
        if base_method == "multikrum":
            # MultiKrumAggregator's own f (src/baselines/multi_krum_aggregator.py) controls how
            # many of its n-2 nearest neighbours it trusts; left at its 0 default it offers no
            # protection at all, so it has to be told the attacker count we are about to inject.
            cfg.clients.krum_num_byzantine = f

        def build():
            if is_topo:
                clusters = cfg.topology.params.get("num_clusters", 3)
                return PlusEngine(cfg, HierarchicalTopology(num_clusters=clusters),
                                   FedAvgAggregator(), device=device, payload=payload,
                                   schedule="always", num_attackers=f,
                                   detector_version=spec["detector"],
                                   count_ignored=spec["count_ignored"])
            _, _, engine = build_baseline_engine(cfg, method_id=base_method, device=device)
            return make_baseline_plus(engine, payload=payload, schedule="always",
                                       num_attackers=f, seed=job["seed"])

        # First dataset load in a process consumes global RNG; build once to warm the cache,
        # then seed and build the engine that actually runs (see fedhep_plus/runner.py).
        build()
        set_seed(job["seed"])
        engine = build()
        if defense:  # without one the detector still scores, for telemetry only
            engine.defense_hook = (OracleHook(engine.attackers) if spec["counter"] is None else
                                   SaturatingCounterHook(job["clients"], **spec["counter"]))
        history = record_per_client(engine)
        t0 = time.perf_counter()
        engine.run()
        out = _extract_method_result(engine, rounds, time.perf_counter() - t0)
    # Only the FedHEP engines (PlusEngine) score every round; baselines have no telemetry.
    return dict(job=job, accuracy=out, attackers=list(getattr(engine, "attackers", [])),
                telemetry=getattr(engine, "telemetry", []), per_client_open=per_client_open(engine),
                per_client_history=history, device=str(device))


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
        name = f"{job['method']}/{job['attack']}/f{num_attackers(job)}/s{job['seed']}"
        if path.exists():
            print(f"[{k}/{len(jobs)}] skip {name}", flush=True)
            continue
        try:
            res = run_compare_job(job, a.device)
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
