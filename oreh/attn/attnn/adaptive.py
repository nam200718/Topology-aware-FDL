"""Case 2: a frozen AttNN used as a filter inside real FedAvg runs (MNIST), against static and adaptive attackers.

    python -m attnn.adaptive --config cfg.json --ckpt ckpt --thresholds eval/thresholds.json --data data \
        --out adaptive --device cuda:0 --shard 0/2 --deadline <unix time>
    python -m attnn.adaptive --summarize --out adaptive

Modes (one FedAvg run each; attackers fixed for the run, as in generate):
    fedavg           no defence, attack at full strength
    attnn            drop clients with z > thr this round; attack at full strength
    attnn_adaptive   same filter; attackers submit u = (1 - a) * own_honest + a * malicious, with the largest a
                     (line search) that keeps every attacker's z below thr. White-box: they know AttNN and thr.
    belief           drop if z > thr OR cumulative belief l_t > tau_t; attack at full strength
    belief_adaptive  same filter; attackers keep both z < thr and l_t < tau_t (they know their own belief)
Clean reference runs (q = 0) use fedavg, attnn and belief, to show the accuracy cost of false positives.
"""
import argparse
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

from attnn.attacks import malicious_rows  # noqa: E402
from attnn.belief import logit, tau_at  # noqa: E402
from attnn.config import MALICIOUS, atomic_savez, clean_tmp, load_config  # noqa: E402
from attnn.features import round_features  # noqa: E402
from attnn.fl import evaluate, get_flat, layer_slices, strict_fp32  # noqa: E402
from attnn.generate import _attack_run, _setup, _stack, _train, code_version  # noqa: E402
from attnn.train import load_checkpoint  # noqa: E402

MODES = ("fedavg", "attnn", "attnn_adaptive", "belief", "belief_adaptive")
CLEAN_MODES = ("fedavg", "attnn", "belief")


def build_jobs(cfg, n: int, qs, attacks, seed: int):
    jobs = []
    for part in cfg.gen.partitions:
        jobs += [dict(n=n, part=part, seed=seed, attack="honest", q=0.0, mode=m) for m in CLEAN_MODES]
        jobs += [dict(n=n, part=part, seed=seed, attack=a, q=float(q), mode=m)
                 for a in attacks for q in qs for m in MODES]
    return jobs


def job_path(out, job, key: str) -> Path:
    h = hashlib.sha256(json.dumps([job, key], sort_keys=True).encode()).hexdigest()[:10]
    return Path(out) / (f"adv__n{job['n']}__{job['part']}__s{job['seed']}__{job['attack']}__q{job['q']:g}"
                        f"__{job['mode']}__{h}.npz")


class Detector:
    """Frozen AttNN + standardizer on the device; z [n] for one round of submitted deltas."""

    def __init__(self, ckpt_path, device):
        self.model, ck = load_checkpoint(ckpt_path, device)
        self.mean = torch.tensor(ck["standardizer"]["mean"], dtype=torch.float32, device=device)
        self.std = torch.tensor(ck["standardizer"]["std"], dtype=torch.float32, device=device)
        self.prior = float(logit(ck["pi_train"]))
        self.code_version = ck.get("code_version")

    @torch.no_grad()
    def __call__(self, U, layers, g_prev):
        f = round_features(U, layers, g_prev)
        x = ((f - self.mean) / self.std).clamp(-8.0, 8.0).unsqueeze(0)
        pad = torch.zeros(1, U.shape[0], dtype=torch.bool, device=U.device)
        z, _ = self.model(x, pad)
        return z[0]


def run_job(job, cfg, det: Detector, thr: float, tau, device, root, iters: int = 12):
    g, n, R = cfg.gen, job["n"], cfg.gen.rounds
    attack, mode = job["attack"], job["mode"]
    clients, model, sizes, Xev, yev, meta = _setup(job, cfg, device, root)
    layers = layer_slices(model)
    traj = f"adaptive/{job['part']}/n{n}/s{job['seed']}/{attack}/q{job['q']:g}"  # shared across modes: paired runs
    if attack == "honest":
        att = []
        r = None
    else:
        r = _attack_run(n, job["seed"], attack, job["q"], 0, cfg, device)
        att = r["att"].tolist()
    att_t = torch.as_tensor(att, dtype=torch.long, device=device)
    is_mal = torch.zeros(n, dtype=torch.bool, device=device)
    is_mal[att_t] = True
    use_filter = mode != "fedavg"
    use_belief = mode.startswith("belief")
    adaptive = mode.endswith("_adaptive")

    w = get_flat(model)
    D = w.numel()
    l = torch.zeros(n, dtype=torch.float64, device=device)
    rec = {k: np.full(R, np.nan, np.float32) for k in ("alpha", "flag_hon", "flag_mal", "push", "z_mal", "z_hon")}
    acc = np.full(R + 1, np.nan, np.float32)
    acc[0] = evaluate(model, w, Xev, yev)
    g_prev, stop = None, ""
    for t in range(R):
        HON = _stack(_train(model, w, clients, range(n), "honest", traj, t, cfg), n, D, device)
        U = HON
        alpha = np.nan
        if att:
            LF = _train(model, w, clients, att, "label_flip", traj, t, cfg) if attack == "label_flip" else None
            GA = (_train(model, w, clients, att, "gradient_ascent", traj, t, cfg)
                  if attack == "gradient_ascent" and g.ga_mode == "train" else None)
            V = malicious_rows(attack, HON=HON, LF=LF, GA=GA, att_idx=att_t, n=n, rho=r["rho"],
                               noise_scale=r["noise_scale"], cfg=g, gen=r["gen"])
            own = HON[att_t]

            def submit(a):
                Ua = HON.clone()
                Ua[att_t] = (1.0 - a) * own + a * V
                return Ua

            def passes(Ua):
                z = det(Ua, layers, g_prev)
                ok = bool((z[att_t] <= thr).all())
                if use_belief:
                    ok = ok and bool((l[att_t] + z[att_t].double() - det.prior <= float(tau_at(tau, t + 1)[t, 0])).all())
                return ok

            alpha = 1.0
            if adaptive and not passes(submit(1.0)):
                lo, hi = 0.0, 1.0
                for _ in range(iters):
                    mid = 0.5 * (lo + hi)
                    if passes(submit(mid)):
                        lo = mid
                    else:
                        hi = mid
                alpha = lo
            U = submit(alpha)
        if not bool(torch.isfinite(U).all()):
            stop = "nonfinite_update"
            break
        z = det(U, layers, g_prev)
        l = l + z.double() - det.prior
        flag = torch.zeros(n, dtype=torch.bool, device=device)
        if use_filter:
            flag = z > thr
            if use_belief:
                flag = flag | (l > float(tau_at(tau, t + 1)[t, 0]))
        keep = ~flag
        if bool(keep.any()):
            gvec = (sizes[keep][:, None] * U[keep]).sum(0) / sizes[keep].sum()
        else:
            gvec = torch.zeros_like(w)
        hon = ~is_mal
        g_hon = (sizes[hon][:, None] * HON[hon]).sum(0) / sizes[hon].sum()
        w_new = w + gvec
        if not bool(torch.isfinite(w_new).all()):
            stop = "nonfinite_weights"
            break
        rec["alpha"][t] = alpha
        rec["flag_hon"][t] = float(flag[hon].float().mean())
        rec["flag_mal"][t] = float(flag[is_mal].float().mean()) if att else np.nan
        rec["push"][t] = float((gvec - g_hon).norm() / g_hon.norm().clamp_min(1e-12))
        rec["z_mal"][t] = float(z[is_mal].mean()) if att else np.nan
        rec["z_hon"][t] = float(z[hon].mean())
        w, g_prev = w_new, gvec
        acc[t + 1] = evaluate(model, w, Xev, yev)
    meta.update(stop=stop, thr=thr, att=att, ckpt_code_version=det.code_version)
    return dict(acc=acc, **rec), meta


def summarize(out: Path):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, curves = [], []
    for p in sorted(out.glob("adv__*.npz")):
        with np.load(p) as z:
            m = json.loads(str(z["meta"]))
            acc = z["acc"]
            fin = acc[np.isfinite(acc)]
            base = dict(part=m["part"], n=m["n"], attack=m["attack"], q=m["q"], mode=m["mode"])
            rows.append(dict(base, acc_final=float(fin[-3:].mean()) if len(fin) else np.nan,
                             acc_min=float(fin.min()) if len(fin) else np.nan,
                             alpha_mean=float(np.nanmean(z["alpha"])) if np.isfinite(z["alpha"]).any() else np.nan,
                             flag_hon=float(np.nanmean(z["flag_hon"])),
                             flag_mal=float(np.nanmean(z["flag_mal"])) if np.isfinite(z["flag_mal"]).any() else np.nan,
                             push=float(np.nanmean(z["push"])), stop=m.get("stop", "")))
            for t in range(len(z["alpha"])):
                curves.append(dict(base, t=t, alpha=float(z["alpha"][t]), acc=float(acc[t + 1]),
                                   flag_hon=float(z["flag_hon"][t])))
    if not rows:
        print("no adaptive results in", out)
        return
    df, cv = pd.DataFrame(rows), pd.DataFrame(curves)
    df.to_csv(out / "adaptive_runs.csv", index=False)
    cv.to_csv(out / "adaptive_curves.csv", index=False)
    order = [m for m in MODES if m in set(df["mode"])]
    atk = df[df["attack"] != "honest"]
    tab = atk.groupby(["attack", "mode"])["acc_final"].mean().unstack().reindex(columns=order)
    clean = df[df["attack"] == "honest"].groupby("mode")["acc_final"].mean()
    tab.loc["(clean, q=0)"] = clean.reindex(order)
    tab.round(4).to_csv(out / "adaptive_acc_table.csv")
    rates = atk.groupby("mode")[["alpha_mean", "flag_mal", "flag_hon", "push"]].mean().reindex(order)
    rates["flag_hon_clean"] = df[df["attack"] == "honest"].groupby("mode")["flag_hon"].mean().reindex(order)
    rates.round(4).to_csv(out / "adaptive_rates.csv")

    fig, ax = plt.subplots(figsize=(13, 4))
    tab.plot.bar(ax=ax, width=0.85)
    ax.set(ylabel="final test accuracy (mean of last 3 rounds)", title="FedAvg with a frozen AttNN filter: static vs adaptive attackers")
    ax.legend(fontsize=8, ncol=len(order))
    fig.tight_layout()
    fig.savefig(out / "adaptive_acc.png", dpi=120)
    plt.close(fig)

    ad = cv[cv["mode"].str.endswith("_adaptive")]
    if len(ad):
        atks = [a for a in MALICIOUS if a in set(ad["attack"])]
        fig, axes = plt.subplots(2, 4, figsize=(14, 6), squeeze=False)
        for axx, a in zip(axes.flat, atks):
            for mode, gm in ad[ad["attack"] == a].groupby("mode"):
                s = gm.groupby("t")["alpha"].mean()
                axx.plot(s.index + 1, s.values, label=mode)
            axx.set(title=a, xlabel="round", ylabel="alpha", ylim=(-0.05, 1.05))
            axx.legend(fontsize=7)
        for axx in list(axes.flat)[len(atks):]:
            axx.axis("off")
        fig.suptitle("Largest undetected attack strength alpha per round (1 = full attack, 0 = honest update)")
        fig.tight_layout()
        fig.savefig(out / "adaptive_alpha.png", dpi=120)
        plt.close(fig)
    print(tab.round(4).to_string())
    print(rates.round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--config")
    ap.add_argument("--ckpt")
    ap.add_argument("--thresholds")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=0, help="clients per run; 0 = 15 if in n_test else n_test[0]")
    ap.add_argument("--q", type=float, nargs="+", default=[0.3])
    ap.add_argument("--fpr", default="0.05", help="key of the val threshold to use")
    ap.add_argument("--attacks", nargs="+", default=list(MALICIOUS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.summarize:
        summarize(out)
        return
    strict_fp32()
    cfg = load_config(a.config)
    dev = torch.device(a.device)
    det = Detector(Path(a.ckpt) / "ckpt_attnn.pt", dev)
    if det.code_version != code_version():
        raise RuntimeError(f"checkpoint code_version {det.code_version} != current {code_version()}")
    th = json.loads(Path(a.thresholds).read_text())
    src = th.get("val_threshold_clean") or th["val_threshold"]
    thr = float(src["attnn"][a.fpr])
    tau = th["tau"]["attnn"]
    n = a.n or (15 if 15 in cfg.gen.n_test else cfg.gen.n_test[0])
    seed = cfg.gen.seeds["test"][0]
    jobs = build_jobs(cfg, n, a.q, a.attacks, seed)
    i, k = (int(x) for x in a.shard.split("/"))
    key = json.dumps([cfg.gen_key(), code_version(), thr, tau, a.fpr], sort_keys=True)
    tag = f"s{i}."
    clean_tmp(out, tag)
    mine = jobs[i::k]
    print(f"shard {i}/{k}: {len(mine)} of {len(jobs)} jobs | n={n} thr={thr:.3f} (fpr {a.fpr}, "
          f"{'clean' if 'val_threshold_clean' in th else 'all'} val rounds)", flush=True)
    for j, job in enumerate(mine):
        path = job_path(out, job, key)
        if path.exists():
            continue
        if a.deadline and time.time() > a.deadline:
            print("deadline reached; stopping", flush=True)
            break
        t0 = time.perf_counter()
        try:
            arrays, meta = run_job(job, cfg, det, thr, tau, dev, a.data)
        except Exception:
            print(f"[{j + 1}/{len(mine)}] FAILED {path.name}\n{traceback.format_exc()}", flush=True)
            continue
        meta["seconds"] = time.perf_counter() - t0
        atomic_savez(path, tag=tag, meta=np.array(json.dumps(meta)), **arrays)
        fin = arrays["acc"][np.isfinite(arrays["acc"])]
        print(f"[{j + 1}/{len(mine)}] done {path.name} acc={fin[-1]:.3f} "
              f"alpha={np.nanmean(arrays['alpha']) if np.isfinite(arrays['alpha']).any() else float('nan'):.2f} "
              f"({meta['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
