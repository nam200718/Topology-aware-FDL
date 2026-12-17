"""Compare FedHEP v4/v5 (+counter) against 5 baselines under the same attacks.

Written for the AAMAS reviewers' shared point (rebuttal, "Byzantine defense"): SCCF/TTT was
never evaluated against an adaptive attack (ALIE, Min-Max), and the baselines were never run
under any attack at all. Baselines: the strongest personalized ones in fedhep_v5_master.json
(FedBABU, FedRoD), the closest in structure (IFCA: per-cluster models; FedRoD: shared + personal
head), Ditto (designed for robustness) and Multi-Krum (a robust aggregator). One seed, full attack coverage, 3 rates (0, 0.2, 0.3) —
breadth over depth, since this is meant to answer "does it hold up at all", not to replace the
single-attack-type, multi-seed robustness table already in the paper.

    python -m fedhep_plus.compare_runner --jobs jobs.json --out results --device cuda:0 --shard 0/2

Job: {dataset, regime, clients, rounds, train, test, lr, method, attack, rate, seed}.
method: topo_v4 | topo_v51_bal_dl | either + "_counter_asym" | fedbabu | fedrod | ifca | ditto | multikrum
attack: clean | alie | ipm | minmax | minsum | label_flip | sign_flip | gradient_ascent | random_noise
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


def job_path(out, job, version) -> Path:
    import hashlib
    key = hashlib.sha256(json.dumps([job, version], sort_keys=True).encode()).hexdigest()[:10]
    return Path(out) / f"{job['method']}__{job['attack']}__r{job['rate']}__s{job['seed']}__{key}.json"


def run_compare_job(job, device):
    from scripts.run_paper_v4_benchmark import _enforce_strict_fp32, _extract_method_result
    from src.baselines.experiment_configs import create_personalization_config
    from src.baselines.factory import build_baseline_engine
    from src.core.aggregator import FedAvgAggregator
    from src.topologies.hierarchical import HierarchicalTopology
    from src.utils.random import set_seed
    from . import attacks
    from .baseline_engine import make_plus as make_baseline_plus
    from .engine import PlusEngine
    from .hooks import SaturatingCounterHook

    _enforce_strict_fp32()
    method, attack, rate = job["method"], job["attack"], job["rate"]
    is_topo = method.startswith("topo")
    base_method = method[: -len("_counter_asym")] if method.endswith("_counter_asym") else method
    payload = "none" if attack == "clean" else attack
    f = 0 if attack == "clean" else max(1, round(rate * job["clients"]))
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
        cfg.experiment_name = f"{method}_{attack}_r{rate}_s{job['seed']}"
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
                                   schedule="always", num_attackers=f)
            _, _, engine = build_baseline_engine(cfg, method_id=base_method, device=device)
            return make_baseline_plus(engine, payload=payload, schedule="always",
                                       num_attackers=f, seed=job["seed"])

        # First dataset load in a process consumes global RNG; build once to warm the cache,
        # then seed and build the engine that actually runs (see fedhep_plus/runner.py).
        build()
        set_seed(job["seed"])
        engine = build()
        if method.endswith("_counter_asym"):
            engine.defense_hook = SaturatingCounterHook(job["clients"], up=1, down=2)
        t0 = time.perf_counter()
        engine.run()
        out = _extract_method_result(engine, rounds, time.perf_counter() - t0)
    # Only the FedHEP engines (PlusEngine) score every round; baselines have no telemetry.
    return dict(job=job, accuracy=out, attackers=list(getattr(engine, "attackers", [])),
                telemetry=getattr(engine, "telemetry", []), per_client_open=per_client_open(engine),
                device=str(device))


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
        name = f"{job['method']}/{job['attack']}/r{job['rate']}/s{job['seed']}"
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
