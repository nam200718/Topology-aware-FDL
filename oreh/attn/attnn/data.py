"""MNIST / CIFAR-10 on the device and per-client partitions (size ~ U{lo..hi}, classes ~ Dir(alpha))."""
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

MEAN, STD = 0.1307, 0.3081
CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def load_mnist(root, device, download: bool = True) -> Tuple[torch.Tensor, ...]:
    """(Xtr [60000,1,28,28], ytr, Xte, yte), normalised float32 / int64 tensors on `device`."""
    from torchvision.datasets import MNIST
    out = []
    for train in (True, False):
        ds = MNIST(str(root), train=train, download=download)
        x = ((ds.data.float() / 255.0 - MEAN) / STD).unsqueeze(1)
        out += [x.to(device), ds.targets.long().to(device)]
    return tuple(out)


def find_cifar10(root) -> Path:
    """Folder holding the python pickles (data_batch_1..5, test_batch): under `root`, else /kaggle/input."""
    for base in [Path(root), Path("/kaggle/input")]:
        if not base.is_dir():
            continue
        if (base / "data_batch_1").is_file():
            return base
        hits = sorted(p.parent for p in base.rglob("data_batch_1") if (p.parent / "test_batch").is_file())
        if hits:
            return hits[0]
    raise FileNotFoundError(f"CIFAR-10 python batches (data_batch_1, test_batch) not found under {root} "
                            "or /kaggle/input: attach the 'CIFAR-10 Python' dataset")


def load_cifar10(root, device) -> Tuple[torch.Tensor, ...]:
    """(Xtr [50000,3,32,32], ytr, Xte [10000,3,32,32], yte), normalised per channel, on `device`. No download."""
    d = find_cifar10(root)

    def read(names):
        xs, ys = [], []
        for nm in names:
            with open(d / nm, "rb") as f:
                b = pickle.load(f, encoding="bytes")
            xs.append(np.asarray(b[b"data"], np.uint8).reshape(-1, 3, 32, 32))
            ys.append(np.asarray(b[b"labels"], np.int64))
        x = torch.from_numpy(np.concatenate(xs)).float() / 255.0
        m = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
        s = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)
        return ((x - m) / s).to(device), torch.from_numpy(np.concatenate(ys)).to(device)

    Xtr, ytr = read([f"data_batch_{i}" for i in range(1, 6)])
    Xte, yte = read(["test_batch"])
    return Xtr, ytr, Xte, yte


def load_dataset(name: str, root, device, download: bool = True) -> Tuple[torch.Tensor, ...]:
    if name == "mnist":
        return load_mnist(root, device, download)
    if name == "cifar10":
        return load_cifar10(root, device)
    raise ValueError(f"unknown dataset {name!r}")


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
                raise RuntimeError("dataset exhausted: reduce clients or samples_per_client")
            w = p * open_
            w = w / w.sum() if w.sum() > 0 else open_ / open_.sum()
            need = rng.multinomial(short, w)
        idx = np.concatenate([pools[c][ptr[c]:ptr[c] + take[c]] for c in range(n_classes)])
        ptr += take
        assert len(idx) >= batch, f"client has {len(idx)} < batch={batch} samples"
        clients.append(idx)
    return clients
