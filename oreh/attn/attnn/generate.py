"""Generate AttNN data: oracle trajectories with virtual attack runs, and plain FedAvg runs.

    python -m attnn.generate --config cfg.json --jobs jobs.json --out gen --data data --device cuda:0 --shard 0/2

One .npz per job, written atomically; finished jobs are skipped on re-run.
"""
import argparse
import gc
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

# Packages live in oreh/<group>/<package>: oreh/duo_status_defense/fedhep_plus and
# oreh/attn/attnn. Both group folders go on sys.path so each imports the other top-level.
OREH = Path(__file__).resolve().parents[2]
ROOT = OREH.parent
PKG_DIRS = (OREH / "duo_status_defense", OREH / "attn")
for _p in (str(ROOT), *map(str, PKG_DIRS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from attnn.attacks import malicious_rows, submitted_stack  # noqa: E402
from attnn.config import (ATTACK_ID, MALICIOUS, PARTITIONS, SPLITS, atomic_savez, clean_tmp,  # noqa: E402
                          load_config, n_attackers, stable_seed)
from attnn.data import load_dataset, partition  # noqa: E402
from attnn.features import FEATURE_NAMES, FEATURE_VERSION, round_features  # noqa: E402
from attnn.fl import evaluate, get_flat, layer_slices, local_update, make_model, strict_fp32  # noqa: E402

CODE_FILES = ("data.py", "fl.py", "attacks.py", "features.py", "generate.py", "config.py")
_DATA = {}


def code_version() -> str:
    h = hashlib.sha256()
    for p in [OREH / "attn" / "attnn" / f for f in CODE_FILES] + [OREH / "duo_status_defense" / "fedhep_plus" / "attacks.py"]:
        h.update(p.relative_to(OREH).as_posix().encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def virtual_runs(cfg, split):
    """[(attack, q, v)]: one q=0 run, each attack x q_train\\{0} x virtual_per_aq, plus q_stress in test."""
    g = cfg.gen
    qs = [float(q) for q in g.q_train if q > 0] + ([float(q) for q in g.q_stress] if split == "test" else [])
    return [("honest", 0.0, 0)] + [(a, q, v) for a in MALICIOUS for q in qs for v in range(g.virtual_per_aq)]


def build_jobs(cfg):
    g, jobs = cfg.gen, []
    for split in SPLITS:
        spec = g.plain.get(split) or {}
        for n in g.n_values(split):
            for part in g.partitions:
                jobs += [dict(kind="oracle", split=split, n=n, part=part, seed=s) for s in g.seeds[split]]
                jobs += [dict(kind="plain", split=split, n=n, part=part, seed=s, attack=a, q=float(q))
                         for s in spec.get("seeds", []) for a in spec.get("attacks", MALICIOUS)
                         for q in spec.get("q", [])]
    return jobs


def shard_path(out, job, version, gen_key) -> Path:
    key = hashlib.sha256(json.dumps([job, gen_key, version], sort_keys=True).encode()).hexdigest()[:10]
    name = f"{job['kind']}__{job['split']}__n{job['n']}__{job['part']}__s{job['seed']}"
    if job["kind"] == "plain":
        name += f"__{job['attack']}__q{job['q']:g}"
    return Path(out) / f"{name}__{key}.npz"


def _data(dataset, root, device):
    key = (dataset, str(root), str(device))
    if key not in _DATA:
        _DATA.clear()
        Xtr, ytr, Xte, yte = load_dataset(dataset, root, device)
        _DATA[key] = (Xtr, ytr, Xte, yte, ytr.cpu().numpy())
    return _DATA[key]


def _setup(job, cfg, device, root):
    g, n = cfg.gen, job["n"]
    Xtr, ytr, Xte, yte, ytr_np = _data(g.dataset, root, device)
    rng = np.random.default_rng(stable_seed("part", n, job["part"], job["seed"]))
    parts = partition(ytr_np, n, PARTITIONS[job["part"]], g.samples_per_client, rng, g.batch)
    clients = []
    for ix in parts:
        t = torch.as_tensor(ix, device=device)
        clients.append((Xtr[t], ytr[t]))
    torch.manual_seed(stable_seed("init", n, job["seed"]))
    model = make_model(g.dataset).to(device)
    sizes = torch.tensor([float(len(ix)) for ix in parts], device=device)
    meta = dict(job, sizes=[len(ix) for ix in parts],
                label_hist=[np.bincount(ytr_np[ix], minlength=10).tolist() for ix in parts])
    return clients, model, sizes, Xte[:g.eval_test_size], yte[:g.eval_test_size], meta


def _attack_run(n, seed, attack, q, v, cfg, device):
    g = cfg.gen
    k = n_attackers(q, n)
    rng = np.random.default_rng(stable_seed("att", n, seed, attack, q, v))
    att = np.sort(rng.choice(n, k, replace=False)) if k else np.zeros(0, dtype=np.int64)
    lo, hi = g.jitter_rho
    rho = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    noise_scale = float(rng.uniform(*g.noise_scale))
    gen = torch.Generator(device=device)
    gen.manual_seed(stable_seed("gen", n, seed, attack, q, v))
    return dict(attack=attack, q=q, v=v, k=k, q_eff=k / n, att=att, rho=rho, noise_scale=noise_scale,
                att_t=torch.as_tensor(att, dtype=torch.long, device=device), gen=gen)


def _train(model, w, clients, ids, mode, traj, t, cfg):
    return {int(i): local_update(model, w, *clients[i], mode=mode, cfg=cfg.gen,
                                 rng=np.random.default_rng(stable_seed("sgd", traj, t, int(i), mode)))
            for i in ids}


def _stack(rows, n, D, device):
    out = torch.zeros(n, D, device=device)
    for i, d in rows.items():
        out[i] = d
    return out


def _arrays(runs, feats, R_eff, acc):
    V, n = len(runs), feats.shape[2]
    R = feats.shape[1]
    is_mal = np.zeros((V, R, n), np.uint8)
    typ = np.zeros((V, R, n), np.int8)
    att_mask = np.zeros((V, n), np.uint8)
    for v, r in enumerate(runs):
        att_mask[v, r["att"]] = 1
        is_mal[v][:, r["att"]] = 1
        typ[v][:, r["att"]] = ATTACK_ID[r["attack"]]
    return dict(features=feats, is_mal=is_mal, type=typ, att_mask=att_mask, acc=acc,
                attack_id=np.array([ATTACK_ID[r["attack"]] for r in runs], np.int8),
                q=np.array([r["q"] for r in runs], np.float32), k=np.array([r["k"] for r in runs], np.int16),
                rho=np.array([r["rho"] for r in runs], np.float32),
                noise_scale=np.array([r["noise_scale"] for r in runs], np.float32),
                R_eff=np.asarray(R_eff, np.int16))


def _run_meta(runs):
    return [dict(attack=r["attack"], q=r["q"], v=r["v"], k=r["k"], q_eff=r["q_eff"], rho=r["rho"],
                 noise_scale=r["noise_scale"], att=r["att"].tolist()) for r in runs]


def run_oracle(job, cfg, device, root):
    """Clean FedAvg trajectory over all n honest updates; every virtual run is scored on the same w_t."""
    g, n, R = cfg.gen, job["n"], cfg.gen.rounds
    clients, model, sizes, Xev, yev, meta = _setup(job, cfg, device, root)
    layers = layer_slices(model)
    traj = f"oracle/{job['split']}/n{n}/{job['part']}/s{job['seed']}"
    runs = [_attack_run(n, job["seed"], a, q, v, cfg, device) for a, q, v in virtual_runs(cfg, job["split"])]
    feats = np.zeros((len(runs), R, n, len(FEATURE_NAMES)), np.float32)
    acc = np.full(R + 1, np.nan, np.float32)
    w = get_flat(model)
    D = w.numel()
    acc[0] = evaluate(model, w, Xev, yev)
    need_lf = any(r["attack"] == "label_flip" for r in runs)
    need_ga = g.ga_mode == "train" and any(r["attack"] == "gradient_ascent" for r in runs)
    g_prev = None
    for t in range(R):
        HON = _stack(_train(model, w, clients, range(n), "honest", traj, t, cfg), n, D, device)
        LF = _stack(_train(model, w, clients, range(n), "label_flip", traj, t, cfg), n, D, device) if need_lf else None
        GA = _stack(_train(model, w, clients, range(n), "gradient_ascent", traj, t, cfg), n, D, device) if need_ga else None
        for v, r in enumerate(runs):
            U = HON
            if r["k"]:
                mal = malicious_rows(r["attack"], HON=HON, LF=LF, GA=GA, att_idx=r["att_t"], n=n, rho=r["rho"],
                                     noise_scale=r["noise_scale"], cfg=g, gen=r["gen"])
                U = submitted_stack(HON, mal, r["att_t"])
            feats[v, t] = round_features(U, layers, g_prev).cpu().numpy()
        gvec = (sizes[:, None] * HON).sum(0) / sizes.sum()
        w = w + gvec
        g_prev = gvec
        acc[t + 1] = evaluate(model, w, Xev, yev)
    meta["runs"] = _run_meta(runs)
    return _arrays(runs, feats, [R] * len(runs), acc), meta


def run_plain(job, cfg, device, root):
    """FedAvg over the submitted rows (attackers included); truncated on divergence or collapse."""
    g, n, R = cfg.gen, job["n"], cfg.gen.rounds
    attack = job["attack"]
    clients, model, sizes, Xev, yev, meta = _setup(job, cfg, device, root)
    layers = layer_slices(model)
    traj = f"plain/{job['split']}/n{n}/{job['part']}/s{job['seed']}/{attack}/q{job['q']:g}"
    r = _attack_run(n, job["seed"], attack, job["q"], 0, cfg, device)
    att = r["att"].tolist()
    honest = [i for i in range(n) if i not in att]
    trains_honestly = attack == "sign_flip" or (attack == "gradient_ascent" and g.ga_mode == "scaled")
    feats = np.zeros((1, R, n, len(FEATURE_NAMES)), np.float32)
    acc = np.full(R + 1, np.nan, np.float32)
    w = get_flat(model)
    D = w.numel()
    acc[0] = evaluate(model, w, Xev, yev)
    g_prev, R_eff, low, stop = None, 0, 0, ""
    for t in range(R):
        HON = _stack(_train(model, w, clients, honest + (att if trains_honestly else []), "honest", traj, t, cfg),
                     n, D, device)
        LF = _train(model, w, clients, att, "label_flip", traj, t, cfg) if attack == "label_flip" else None
        GA = (_train(model, w, clients, att, "gradient_ascent", traj, t, cfg)
              if attack == "gradient_ascent" and g.ga_mode == "train" else None)
        mal = malicious_rows(attack, HON=HON, LF=LF, GA=GA, att_idx=r["att_t"], n=n, rho=r["rho"],
                             noise_scale=r["noise_scale"], cfg=g, gen=r["gen"])
        U = submitted_stack(HON, mal, r["att_t"])
        if not bool(torch.isfinite(U).all()):
            stop = "nonfinite_update"
            break
        gvec = (sizes[:, None] * U).sum(0) / sizes.sum()
        w_new = w + gvec
        if not bool(torch.isfinite(w_new).all()):
            stop = "nonfinite_weights"
            break
        feats[0, t] = round_features(U, layers, g_prev).cpu().numpy()
        R_eff = t + 1
        w, g_prev = w_new, gvec
        acc[t + 1] = evaluate(model, w, Xev, yev)
        low = low + 1 if acc[t + 1] < g.collapse_acc else 0
        if low >= g.collapse_patience:
            stop = "collapse"
            break
    meta["runs"] = _run_meta([r])
    meta["stop"] = stop
    return _arrays([r], feats, [R_eff], acc), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data", help="dataset root: MNIST torchvision layout, or a folder above the CIFAR-10 python batches")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--deadline", type=float, default=0.0, help="unix time; no new job starts after it")
    a = ap.parse_args()
    strict_fp32()
    cfg = load_config(a.config)
    i, k = map(int, a.shard.split("/"))
    jobs = json.loads(Path(a.jobs).read_text())[i::k]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"s{i}."
    clean_tmp(out, tag)
    version, gen_key, failed = code_version(), cfg.gen_key(), 0
    for j, job in enumerate(jobs, 1):
        path = shard_path(out, job, version, gen_key)
        if path.exists():
            print(f"[{j}/{len(jobs)}] skip {path.name}", flush=True)
            continue
        if a.deadline and time.time() > a.deadline:
            print(f"deadline reached, {len(jobs) - j + 1} job(s) left", flush=True)
            break
        try:
            t0 = time.perf_counter()
            fn = run_oracle if job["kind"] == "oracle" else run_plain
            arrays, meta = fn(job, cfg, a.device, a.data)
            meta.update(code_version=version, gen_key=gen_key, feature_version=FEATURE_VERSION,
                        feature_names=list(FEATURE_NAMES), seconds=time.perf_counter() - t0)
            atomic_savez(path, tag=tag, meta=np.array(json.dumps(meta)), **arrays)
            print(f"[{j}/{len(jobs)}] done {path.name} acc={float(np.nanmax(arrays['acc'])):.3f} "
                  f"({meta['seconds']:.0f}s)", flush=True)
        except Exception:
            failed += 1
            print(f"[{j}/{len(jobs)}] FAILED {path.name}\n{traceback.format_exc()}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
