"""Run duo-status jobs for FedHEP and for star-topology FL methods, with the fixed attacks.

    python -m duo_fl.run --jobs jobs.json --out results --device cuda:0 --shard 0/2

Job: {dataset, regime, clients, rounds, train, test, lr, eval_every, method, attack, f, seed}
method: a base model of MODELS, optionally followed by _duo_v1, _duo_v1_momfix, _duo_v2_thr, _duo_v2
    or _oracle (fedhep_plus.compare_runner.DEFENSES), e.g. fedavg, fedavg_duo_v2, fedbabu_oracle
attack: clean | label_flip | sign_flip | gradient_ascent | random_noise | alie | ipm | ipm_cos |
    minmax | minsum | minsum_jitter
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

HERE = Path(__file__).resolve().parent
OREH = HERE.parents[2]
ROOT = OREH.parent
for path in (str(ROOT), str(OREH / "attn"), str(OREH / "duo_status_defense"), str(HERE.parent)):
    if path not in sys.path:
        sys.path.insert(0, path)

import torch  # noqa: E402

from fedhep_plus import runner as base_runner  # noqa: E402  (also turns round checkpoints off)
from fedhep_plus.compare_runner import (DEFENSES, job_path, num_attackers,  # noqa: E402,F401
                                        record_per_client, split_method)

FEDHEP = "topo_v51_bal_dl"
STAR = ("fedavg", "fedbabu", "fedrs", "ditto")
ATTACKS = ("label_flip", "sign_flip", "minsum", "minsum_jitter")
SEEDS = (42, 43, 44)
CORE_F, EXTRA_F = (3, 6), (2, 4, 7)
# Core: every arm at f = 0, 3, 6. Extra: the f = 2, 4, 7 points of "no defense" and duo v2.
CORE_ARMS = {FEDHEP: ("", "_duo_v1", "_duo_v1_momfix", "_duo_v2_thr", "_duo_v2", "_oracle"),
             **{m: ("", "_duo_v2", "_oracle") for m in STAR}}
EXTRA_ARMS = ("", "_duo_v2")
PARTS = {"A": (FEDHEP, "fedavg"), "B": ("fedbabu", "fedrs"), "C": ("ditto",)}
# Fast grid: f = 0, 3, 6 only, and nothing that the 2026-12-24 runs already measured correctly.
FAST_PARTS = {"1": (FEDHEP, "fedavg", "fedbabu"), "2": ("fedrs", "ditto")}
NOT_VERSIONED = {"figures.py", "summarize.py"}  # only read finished results


def make_jobs(models, base, seeds=SEEDS, scope="all"):
    """All core jobs first, one full seed after the other, then the extra ones: a run that is cut
    short loses the least important points."""
    if scope not in ("core", "all"):
        raise ValueError(scope)
    job = lambda m, a, f, s: dict(base, method=m, attack=a, f=f, seed=s)
    jobs = [job(m + arm, a, f, s) for s in seeds for m in models for arm in CORE_ARMS[m]
            for a, f in [("clean", 0)] + [(a, f) for a in ATTACKS for f in CORE_F]]
    if scope == "all":
        jobs += [job(m + arm, a, f, s) for s in seeds for m in models for arm in EXTRA_ARMS
                 for a in ATTACKS for f in EXTRA_F]
    return jobs


def old_result_valid(method, attack) -> bool:
    """Can a 2026-12-24 result stand in for a new run? Not for the attacks that were broken, and not for
    FedBABU under minsum_jitter, whose noise was sized with the head that FedBABU never uploads. That
    study had every FedHEP arm but only the undefended star methods, and no FedAvg."""
    base, defense = split_method(method)
    if attack in ("sign_flip", "gradient_ascent", "random_noise"):
        return False
    if base == FEDHEP:
        return True
    return defense is None and (base in ("fedrs", "ditto") or (base == "fedbabu" and attack != "minsum_jitter"))


def make_fast_jobs(models, base, seeds=SEEDS):
    """None, duo v2 and oracle at f = 0, 3, 6, one full seed after the other. Merge with the old runs in
    summarize.py."""
    grid = [("clean", 0)] + [(a, f) for a in ATTACKS for f in CORE_F]
    todo = [(s, m + arm, a, f) for s in seeds for m in models for arm in ("", "_duo_v2", "_oracle")
            for a, f in grid if not (arm == "_oracle" and a == "clean")]  # no attackers: same as no defense
    return [dict(base, method=m, attack=a, f=f, seed=s) for s, m, a, f in todo
            if not old_result_valid(m, a)]


def preflight_jobs(jobs):
    """Two tiny jobs per method: one attack applied in the updater, one crafted from all updates."""
    return [dict(jobs[0], method=m, attack=a, f=3, rounds=2, train=600, test=300)
            for m in dict.fromkeys(j["method"] for j in jobs) for a in ("sign_flip", "minsum_jitter")]


def code_version() -> str:
    h = hashlib.sha256(base_runner.code_version().encode())
    for f in sorted(HERE.glob("*.py")):
        if f.name not in NOT_VERSIONED:
            h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def _weight_model(engine):
    """The model whose state_dict is laid out like engine.server_weights."""
    for name in ("global_model", "multihead_model"):
        model = getattr(engine.updater, name, None)
        if model is not None and sum(v.numel() for v in model.state_dict().values()) == len(engine.server_weights):
            return model
    raise ValueError("no model matches the server weights")


def _uploaded_index(engine):
    """Star methods: trainable coordinates that clients upload. FedBABU (like FedRep, FedPer) keeps its
    head private and uploads zeros there; those zeros would make all clients look alike."""
    index = engine.trainable_index  # set by make_plus, BatchNorm buffers already left out
    if engine.config.clients.personalization_method in ("fedbabu", "fedrep", "fedper"):
        head = engine.updater._head_param_mask(_weight_model(engine)).to(index.device)
        index = index[~head[index]]
    return index


def _watch_batchnorm(engine):
    """Smallest BatchNorm variance on the server after each round. At or below 0 evaluation gives NaN."""
    mask, offset = torch.zeros(len(engine.server_weights), dtype=torch.bool), 0
    for key, v in _weight_model(engine).state_dict().items():
        if key.endswith("running_var"):
            mask[offset:offset + v.numel()] = True
        offset += v.numel()
    index = mask.nonzero().squeeze(1).to(engine.server_weights.device)
    log, run_round = [], engine.run_round

    def wrapped(round_num):
        out = run_round(round_num)
        w = engine.server_weights
        log.append(dict(round=round_num, min_var=float(w[index].min()), finite=bool(torch.isfinite(w).all())))
        return out

    engine.run_round = wrapped
    return log


def build_engine(cfg, base_method, defense, attack, f, seed, device):
    from src.baselines.factory import build_baseline_engine
    from src.core.aggregator import FedAvgAggregator
    from src.core.centralized_engine import CentralizedEngine
    from src.topologies.hierarchical import HierarchicalTopology
    from fedhep_plus.baseline_engine import make_plus
    from fedhep_plus.engine import PlusEngine
    from fedhep_plus.hooks import OracleHook, SaturatingCounterHook
    from . import attack_fix
    from .defense import DuoAggregator

    payload = "none" if attack == "clean" else attack
    spec = DEFENSES[defense] if defense else dict(detector="v2", count_ignored=False)
    if base_method.startswith("topo"):
        engine = PlusEngine(cfg, HierarchicalTopology(num_clusters=cfg.topology.params.get("num_clusters", 3)),
                            FedAvgAggregator(), device=device, payload=payload, schedule="always",
                            num_attackers=f, detector_version=spec["detector"],
                            count_ignored=spec["count_ignored"])
        index = engine.shared_index
    else:
        _, _, engine = build_baseline_engine(cfg, method_id=base_method, device=device)
        if type(engine) is not CentralizedEngine:
            raise ValueError(f"{base_method}: DuoAggregator needs one server model per round")
        make_plus(engine, payload=payload, schedule="always", num_attackers=f, seed=seed)
        index = engine.trainable_index = _uploaded_index(engine)
        for cid, st in engine.clients_state.items():  # make_plus marks them for some attacks only
            st.is_byzantine, st.byzantine_type = cid in engine.attackers, payload
    attack_fix.install(engine.updater, index, seed)

    hook = None
    if defense:
        hook = (OracleHook(engine.attackers) if spec["counter"] is None else
                SaturatingCounterHook(cfg.clients.num_clients, **spec["counter"]))
    if base_method.startswith("topo"):
        if hook is not None:
            engine.defense_hook = hook
    else:
        engine.aggregator = DuoAggregator(engine.aggregator, engine, index, hook, spec["detector"])
        engine.telemetry = engine.aggregator.telemetry
    return engine


def run_job(job, device):
    from scripts.run_paper_v4_benchmark import _enforce_strict_fp32, _extract_method_result
    from src.baselines.experiment_configs import create_personalization_config
    from src.utils.random import set_seed

    _enforce_strict_fp32()
    base_method, defense = split_method(job["method"])
    f, rounds = num_attackers(job), job["rounds"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg = create_personalization_config(base_method, job["regime"], base_defaults=dict(
            dataset=job["dataset"], model_name="resnet9", num_clients=job["clients"],
            local_lr=job["lr"], local_steps=3, num_rounds=rounds, eval_interval=job["eval_every"],
            train_subset=job["train"], test_subset=job["test"],
            data_dir=os.environ.get("FEDHEP_DATA", str(ROOT / "data"))), output_dir=tmp)
        cfg.env.seed = job["seed"]
        cfg.clients.local_batch_size = 32
        cfg.experiment_name = f"{job['method']}_{job['attack']}_f{f}_s{job['seed']}"
        build = lambda: build_engine(cfg, base_method, defense, job["attack"], f, job["seed"], device)
        build()  # the first dataset load of a process uses the global RNG: do it before seeding
        set_seed(job["seed"])
        engine = build()
        batchnorm, history = _watch_batchnorm(engine), record_per_client(engine)
        t0 = time.perf_counter()
        engine.run()
        out = _extract_method_result(engine, rounds, time.perf_counter() - t0)
    return dict(job=job, accuracy=out, attackers=list(engine.attackers), telemetry=engine.telemetry,
                per_client_open=base_runner.per_client_open(engine), per_client_history=history,
                batchnorm=batchnorm, device=str(device))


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
        name = f"{job['method']}/{job['attack']}/f{job['f']}/s{job['seed']}"
        if path.exists():
            print(f"[{k}/{len(jobs)}] skip {name}", flush=True)
            continue
        try:
            res = run_job(job, a.device)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(res))
            os.replace(tmp, path)
            low = min(b["min_var"] for b in res["batchnorm"])
            print(f"[{k}/{len(jobs)}] done {name} open={res['accuracy']['open']['mean']} "
                  f"min_bn_var={low:.3g} ({res['accuracy']['seconds']:.0f}s)", flush=True)
        except Exception:
            failed += 1
            print(f"[{k}/{len(jobs)}] FAILED {name}\n{traceback.format_exc()}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
