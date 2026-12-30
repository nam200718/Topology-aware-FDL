"""Single source of truth: attack list, partitions, attacker counts, seeds, profiles, atomic IO."""
import hashlib
import json
import math
import os
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ATTACKS = ("honest", "alie", "ipm", "minmax", "minsum", "sign_flip", "random_noise",
           "label_flip", "gradient_ascent")
ATTACK_ID = {a: i for i, a in enumerate(ATTACKS)}
MALICIOUS = ATTACKS[1:]
COLLUDING = ("alie", "ipm", "minmax", "minsum")
PARTITIONS = {"iid": None, "dir0.5": 0.5, "dir0.1": 0.1}
DATASETS = ("mnist", "cifar10")
SPLITS = ("train", "val", "test")


def n_attackers(q: float, n: int) -> int:
    """floor(q*n + 0.5), at least 1 when q > 0, at most n - 2. Never Python's round()."""
    if q <= 0:
        return 0
    k = int(math.floor(q * n + 0.5 + 1e-9))
    return max(1, min(k, n - 2))


def stable_seed(*parts) -> int:
    return zlib.crc32(json.dumps(parts).encode())


def _plain_default():
    return {"train": dict(seeds=[0], q=[0.2, 0.4], attacks=list(MALICIOUS)),
            "val": dict(seeds=[100], q=[0.3], attacks=list(MALICIOUS)),
            "test": dict(seeds=[200], q=[0.3, 0.5], attacks=list(MALICIOUS))}


@dataclass
class GenConfig:
    dataset: str = "mnist"            # mnist | cifar10 (SimpleCNN with 1 or 3 input channels)
    rounds: int = 20
    samples_per_client: tuple = (1000, 1500)
    local_epochs: int = 1
    batch: int = 32
    lr: float = 0.05
    momentum: float = 0.0
    ga_mode: str = "train"            # train | scaled
    ga_ce_cap: float = 20.0
    grad_clip: float = 10.0
    noise_mode: str = "matched"       # matched | src
    noise_scale: tuple = (0.5, 2.0)
    jitter_rho: tuple = (0.05, 0.5)   # log-uniform
    ipm_eps: float = 0.5
    partitions: tuple = tuple(PARTITIONS)
    n_train: tuple = (10, 20)
    n_test: tuple = (10, 15, 20)
    q_train: tuple = (0.0, 0.1, 0.2, 0.3, 0.4)
    q_stress: tuple = (0.5,)
    virtual_per_aq: int = 2
    seeds: dict = field(default_factory=lambda: {"train": list(range(6)), "val": [100, 101],
                                                 "test": [200, 201, 202]})
    plain: dict = field(default_factory=_plain_default)
    eval_test_size: int = 2000
    collapse_acc: float = 0.2
    collapse_patience: int = 2

    def n_values(self, split):
        return self.n_test if split == "test" else self.n_train


@dataclass
class TrainConfig:
    d: int = 32
    heads: int = 4
    ffn: int = 64
    layers: int = 2
    dropout: float = 0.1
    batch_rounds: int = 64
    steps_per_epoch: int = 500
    max_epochs: int = 40
    patience: int = 6
    lr: float = 1e-3
    wd: float = 1e-4
    warmup: int = 200
    clip: float = 1.0
    lambda_type: float = 0.5
    plain_mix: float = 0.3
    seed: int = 0
    logreg_tokens: int = 300_000
    logreg_C: tuple = (0.01, 0.1, 1.0, 10.0)


@dataclass
class EvalConfig:
    fprs: tuple = (0.01, 0.05)
    ece_bins: int = 15
    belief_fpr: float = 0.05


@dataclass
class Config:
    profile: str = "full"
    gen: GenConfig = field(default_factory=GenConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, s: str) -> "Config":
        d = json.loads(s)
        return cls(profile=d["profile"], gen=GenConfig(**d["gen"]), train=TrainConfig(**d["train"]),
                   eval=EvalConfig(**d["eval"]))

    def gen_key(self) -> str:
        d = asdict(self.gen)
        if d.get("dataset") == "mnist":
            d.pop("dataset")  # MNIST keys stay as they were before the dataset field existed
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]


def _with_dataset(cfg: Config, dataset: str) -> Config:
    assert dataset in DATASETS, dataset
    cfg.gen.dataset = dataset
    if dataset != "mnist":
        cfg.profile = f"{cfg.profile}_{dataset}"
        # SimpleCNN on CIFAR-10 sits near 10-25% in its first rounds (esp. Dir 0.1), so the MNIST rule
        # "acc < 0.2 for 2 rounds = collapse" would cut honest-looking runs; only near-chance counts here.
        cfg.gen.collapse_acc, cfg.gen.collapse_patience = 0.11, 3
    return cfg


def full(dataset: str = "mnist") -> Config:
    return _with_dataset(Config("full"), dataset)


def pilot(dataset: str = "mnist") -> Config:
    plain = {"train": dict(seeds=[0], q=[0.3], attacks=list(MALICIOUS)),
             "val": dict(seeds=[100], q=[0.3], attacks=list(MALICIOUS)),
             "test": dict(seeds=[200], q=[0.3, 0.5], attacks=list(MALICIOUS))}
    gen = GenConfig(seeds={"train": [0, 1, 2], "val": [100], "test": [200]}, plain=plain)
    return _with_dataset(Config("pilot", gen, TrainConfig(max_epochs=25)), dataset)


def smoke(dataset: str = "mnist") -> Config:
    plain = {s: dict(seeds=[seed], q=[0.25], attacks=["alie", "label_flip"])
             for s, seed in (("train", 0), ("val", 100), ("test", 200))}
    gen = GenConfig(rounds=3, samples_per_client=(128, 192), partitions=("iid", "dir0.1"),
                    n_train=(4, 6), n_test=(5,), q_train=(0.0, 0.25), q_stress=(0.5,), virtual_per_aq=1,
                    seeds={"train": [0], "val": [100], "test": [200]}, plain=plain, eval_test_size=500)
    train = TrainConfig(batch_rounds=8, steps_per_epoch=20, max_epochs=2, warmup=10, logreg_tokens=20_000)
    return _with_dataset(Config("smoke", gen, train), dataset)


def load_config(path) -> Config:
    return Config.from_json(Path(path).read_text(encoding="utf-8"))


def _tmp(path: Path, tag: str) -> Path:
    return path.with_name(f"{path.name}.{tag}tmp")


def atomic_savez(path, tag: str = "", **arrays) -> None:
    """np.savez through a file handle (no silent `.npz` suffix), then os.replace."""
    path = Path(path)
    tmp = _tmp(path, tag)
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def atomic_torch_save(obj, path, tag: str = "") -> None:
    import torch
    path = Path(path)
    tmp = _tmp(path, tag)
    with open(tmp, "wb") as f:
        torch.save(obj, f)
    os.replace(tmp, path)


def atomic_write_text(path, text: str, tag: str = "") -> None:
    path = Path(path)
    tmp = _tmp(path, tag)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def clean_tmp(directory, tag: str = "") -> int:
    """Remove stale `*.{tag}tmp` files left by a killed writer. Returns how many."""
    stale = list(Path(directory).glob(f"*.{tag}tmp"))
    for p in stale:
        p.unlink(missing_ok=True)
    return len(stale)
