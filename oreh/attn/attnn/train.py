"""Train AttNN or the DeepSet ablation on generated rounds; early stopping on val AUROC.

    python -m attnn.train --config cfg.json --data gen --model attnn --out ckpt --device cuda:0
"""
import argparse
import json
import sys
import time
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
import torch.nn.functional as F  # noqa: E402

from attnn.config import ATTACKS, atomic_torch_save, load_config  # noqa: E402
from attnn.dataset import Standardizer, load_rounds, pi_from_weights, sampler_weights  # noqa: E402
from attnn.features import FEATURE_NAMES  # noqa: E402
from attnn.fl import strict_fp32  # noqa: E402
from attnn.generate import code_version  # noqa: E402
from attnn.metrics import auroc  # noqa: E402
from attnn.model import build_model, count_params, model_kwargs  # noqa: E402


def loss_fn(z, tl, y, typ, pad, wc, lambda_type: float):
    """BCE averaged over real tokens + lambda * class-weighted CE on types. Pads never enter."""
    real = ~pad
    l_bin = F.binary_cross_entropy_with_logits(z[real], y[real].float())
    l_typ = F.cross_entropy(tl[real], typ[real], weight=wc, ignore_index=-100)
    return l_bin + lambda_type * l_typ, l_bin, l_typ


def type_class_weights(typ, pad, w, n_types: int) -> np.ndarray:
    """w_c proportional to 1 / (sampler-weighted frequency), token-weighted mean 1, clipped to [0.1, 10]."""
    real = ~pad
    freq = np.bincount(typ[real], weights=np.broadcast_to(w[:, None], typ.shape)[real], minlength=n_types)
    freq = freq / freq.sum()
    present = freq > 0
    wc = np.ones(n_types)
    wc[present] = 1.0 / (present.sum() * freq[present])
    return np.clip(wc, 0.1, 10.0)


def to_batch(Xs, R, idx, device):
    nb = int((~R.pad[idx]).sum(1).max())
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a[idx, :nb])).to(device)
    return t(Xs), t(R.pad), t(R.y), t(R.typ)


@torch.no_grad()
def predict(model, Xs, pad, device, bs: int = 2048):
    """(z [M, N] with NaN at pads, type_logits [M, N, n_types])."""
    model.eval()
    M, N = pad.shape
    z = np.full((M, N), np.nan, np.float32)
    tl = None
    for s in range(0, M, bs):
        p = pad[s:s + bs]
        nb = int((~p).sum(1).max())
        zb, tb = model(torch.from_numpy(np.ascontiguousarray(Xs[s:s + bs, :nb])).to(device),
                       torch.from_numpy(np.ascontiguousarray(p[:, :nb])).to(device))
        if tl is None:
            tl = np.full((M, N, tb.shape[-1]), np.nan, np.float32)
        z[s:s + bs, :nb] = zb.float().cpu().numpy()
        tl[s:s + bs, :nb] = tb.float().cpu().numpy()
    z[pad] = np.nan
    tl[pad] = np.nan
    return z, tl


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["model"], **ck["model_kwargs"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--model", default="attnn", choices=["attnn", "deepset"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--deadline", type=float, default=0.0)
    a = ap.parse_args()
    strict_fp32()
    cfg = load_config(a.config)
    tc = cfg.train
    torch.manual_seed(tc.seed)
    rng = np.random.default_rng(tc.seed)
    dev = torch.device(a.device)
    version = code_version()
    tr = load_rounds(a.data, ["train"], cfg, version)
    va = load_rounds(a.data, ["val"], cfg, version)
    std = Standardizer().fit(tr.X, tr.pad)
    Xtr, Xva = std.transform(tr.X, tr.pad), std.transform(va.X, va.pad)
    w = sampler_weights(tr.meta, tc.plain_mix)
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    pi = pi_from_weights(w, tr.y, tr.pad)
    wc = type_class_weights(tr.typ, tr.pad, w, len(ATTACKS))
    kw = model_kwargs(tc, len(FEATURE_NAMES))
    model = build_model(a.model, **kw).to(dev)
    print(f"{a.model}: {count_params(model)} params | train {len(w)} rounds, val {len(va.meta)} | "
          f"pi_train={pi:.4f}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, tc.warmup)))
    wc_t = torch.tensor(wc, dtype=torch.float32, device=dev)
    yv = va.y[~va.pad]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / f"ckpt_{a.model}.pt"

    def save(state, best, history):
        """Written on every improvement, so a kill at the deadline keeps the best model so far."""
        ckpt = dict(model=a.model, model_kwargs=kw, state_dict=state, standardizer=std.to_dict(), pi_train=pi,
                    feature_names=list(FEATURE_NAMES), attacks=list(ATTACKS), type_weights=wc.tolist(),
                    config=json.loads(cfg.to_json()), history=history, best=best, code_version=version)
        atomic_torch_save(ckpt, ckpt_path)

    past_deadline = lambda: bool(a.deadline) and time.time() > a.deadline
    best, best_state, history, bad = dict(epoch=-1, val_auroc=-1.0), None, [], 0
    for epoch in range(tc.max_epochs):
        model.train()
        t0, sums, steps = time.perf_counter(), np.zeros(3), 0
        for _ in range(tc.steps_per_epoch):
            if past_deadline():
                break
            steps += 1
            idx = np.minimum(np.searchsorted(cdf, rng.random(tc.batch_rounds)), len(cdf) - 1)
            x, pad, y, typ = to_batch(Xtr, tr, idx, dev)
            z, tl = model(x, pad)
            loss, lb, lt = loss_fn(z, tl, y, typ, pad, wc_t, tc.lambda_type)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.clip)
            opt.step()
            sched.step()
            sums += [loss.item(), lb.item(), lt.item()]
        zv, _ = predict(model, Xva, va.pad, dev)
        val_auc = auroc(yv, zv[~va.pad])
        ns = max(steps, 1)
        row = dict(epoch=epoch, steps=steps, loss=sums[0] / ns, loss_bin=sums[1] / ns, loss_type=sums[2] / ns,
                   val_auroc=val_auc, seconds=time.perf_counter() - t0)
        history.append(row)
        score = -1.0 if np.isnan(val_auc) else val_auc
        if score > best["val_auroc"]:
            best, bad = dict(epoch=epoch, val_auroc=score), 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save(best_state, best, history)
        else:
            bad += 1
        print(json.dumps(row), flush=True)
        if bad >= tc.patience or past_deadline():
            break
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    save(best_state, best, history)
    print(f"saved {ckpt_path} best={best}", flush=True)


if __name__ == "__main__":
    main()
