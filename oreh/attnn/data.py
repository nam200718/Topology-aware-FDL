"""MNIST on the device and per-client partitions (size ~ U{lo..hi}, classes ~ Dir(alpha))."""
from typing import List, Optional, Tuple

import numpy as np
import torch

MEAN, STD = 0.1307, 0.3081


def load_mnist(root, device, download: bool = True) -> Tuple[torch.Tensor, ...]:
    """(Xtr [60000,1,28,28], ytr, Xte, yte), normalised float32 / int64 tensors on `device`."""
    from torchvision.datasets import MNIST
    out = []
    for train in (True, False):
        ds = MNIST(str(root), train=train, download=download)
        x = ((ds.data.float() / 255.0 - MEAN) / STD).unsqueeze(1)
        out += [x.to(device), ds.targets.long().to(device)]
    return tuple(out)


def partition(labels, n: int, alpha: Optional[float], size_range, rng: np.random.Generator,
              batch: int = 32, n_classes: int = 10) -> List[np.ndarray]:
    """Disjoint client index sets. A class that runs out passes its leftover demand to the other
    classes still available, in proportion to that client's p_i."""
    labels = np.asarray(labels)
    pools = [rng.permutation(np.flatnonzero(labels == c)) for c in range(n_classes)]
    ptr = np.zeros(n_classes, dtype=np.int64)
    lo, hi = size_range
    clients = []
    for _ in range(n):
        m = int(rng.integers(lo, hi + 1))
        p = np.full(n_classes, 1.0 / n_classes) if alpha is None else rng.dirichlet(np.full(n_classes, alpha))
        need = rng.multinomial(m, p)
        take = np.zeros(n_classes, dtype=np.int64)
        while True:
            avail = np.array([len(pl) for pl in pools]) - ptr - take
            got = np.minimum(need, avail)
            take += got
            short = int((need - got).sum())
            if short == 0:
                break
            open_ = (avail - got) > 0
            if not open_.any():
                raise RuntimeError("MNIST exhausted: reduce clients or samples_per_client")
            w = p * open_
            w = w / w.sum() if w.sum() > 0 else open_ / open_.sum()
            need = rng.multinomial(short, w)
        idx = np.concatenate([pools[c][ptr[c]:ptr[c] + take[c]] for c in range(n_classes)])
        ptr += take
        assert len(idx) >= batch, f"client has {len(idx)} < batch={batch} samples"
        clients.append(idx)
    return clients
