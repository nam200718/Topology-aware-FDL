"""Fast checks without training. Run from the repository root:

    python oreh/duo_status_defense/30-12-26/test_duo_fl.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from duo_fl import attack_fix, run  # noqa: E402  (run also sets up sys.path)

import torch  # noqa: E402

from duo_fl.defense import DuoAggregator  # noqa: E402
from fedhep_plus.hooks import OracleHook, SaturatingCounterHook  # noqa: E402
from src.core.aggregator import FedAvgAggregator  # noqa: E402
from src.core.interfaces import ClientState  # noqa: E402
from src.core.updater import PyTorchLocalUpdater  # noqa: E402

D = 400
INDEX = torch.arange(300)  # the last 100 coordinates play the BatchNorm buffers


def clients(server, n=15, attackers=()):
    gen = torch.Generator().manual_seed(0)
    common, states = torch.randn(D, generator=gen), []
    for c in range(n):
        delta = common + torch.randn(D, generator=gen)
        s = ClientState(c, server + (-1.5 * delta if c in attackers else delta))
        s.data_samples = 10 + c
        states.append(s)
    return states


def test_attacks_leave_other_coordinates_alone():
    gen = torch.Generator().manual_seed(0)
    start, trained = torch.randn(D, generator=gen), torch.randn(D, generator=gen)
    for kind in (*attack_fix.FIXED, "label_flip", "minsum"):
        updater = NS()
        attack_fix.install(updater, INDEX, seed=1)
        s = ClientState(0, trained.clone())
        s.is_byzantine, s.byzantine_type = True, kind
        w = updater._apply_byzantine_attack(s, start).weights
        assert torch.equal(w[300:], trained[300:]), kind
        if kind in attack_fix.SCALE:
            assert torch.allclose(w[:300] - start[:300], attack_fix.SCALE[kind] * (trained - start)[:300],
                                  atol=1e-4)
        elif kind == "random_noise":
            assert 1.5 < float((w - start)[:300].std()) < 2.5
        else:
            assert torch.equal(w, trained), kind


def test_old_attack_makes_variances_negative_and_new_one_does_not():
    start = torch.ones(D)                    # variances start at 1
    trained = start + 1.0                    # and local training moves them to 2
    s = ClientState(0, trained.clone())
    s.is_byzantine, s.byzantine_type = True, "sign_flip"
    old = PyTorchLocalUpdater._apply_byzantine_attack(None, s.copy(), start).weights
    updater = NS()
    attack_fix.install(updater, INDEX, seed=1)
    new = updater._apply_byzantine_attack(s, start).weights
    assert float(old[300:].min()) < 0 < float(new[300:].min())


def test_wrapper_matches_plain_aggregation():
    server, atk = torch.randn(D), (1, 4, 7)
    engine = NS(server_weights=server, attackers=list(atk))
    states = clients(server, attackers=atk)
    plain = FedAvgAggregator().aggregate(states)
    honest = FedAvgAggregator().aggregate([s for s in states if s.client_id not in atk])
    wrap = lambda hook: DuoAggregator(FedAvgAggregator(), engine, INDEX, hook, "v2")
    assert torch.equal(wrap(None).aggregate(states), plain)
    assert torch.equal(wrap(OracleHook(atk)).aggregate(states), honest)
    duo = wrap(SaturatingCounterHook(15, bits=3, up=1, down=4))
    assert torch.equal(duo.aggregate(states), honest)
    assert {r["cid"] for r in duo.telemetry if not r["accepted"]} == set(atk)
    everyone = wrap(OracleHook(range(15)))
    assert torch.equal(everyone.aggregate(states), server)  # nobody accepted: keep the old model


def test_job_grid():
    base = dict(clients=15)
    for models in run.PARTS.values():
        core, every = (run.make_jobs(models, base, scope=s) for s in ("core", "all"))
        keys = [tuple(sorted(j.items())) for j in every]
        assert every[:len(core)] == core and len(set(keys)) == len(keys)
    assert sum(len(run.make_jobs(m, base)) for m in run.PARTS.values()) == 234 + 4 * 153


def test_fast_grid_plus_old_runs_covers_the_core():
    """Every (method, attack, f, seed) of the core comparison is either rerun or a valid old result."""
    base = dict(clients=15)
    for models in run.FAST_PARTS.values():
        fast = {(j["method"], j["attack"], j["f"], j["seed"]) for j in run.make_fast_jobs(models, base)}
        for j in run.make_jobs(models, base, scope="core"):
            if j["method"].endswith(("_duo_v1", "_momfix", "_thr")):
                continue  # not part of the fast comparison
            key = (j["method"], j["attack"], j["f"], j["seed"])
            same_as_undefended = j["method"].endswith("_oracle") and j["attack"] == "clean"
            assert key in fast or run.old_result_valid(*key[:2]) or same_as_undefended, key
            assert not (key in fast and run.old_result_valid(*key[:2])), key


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
