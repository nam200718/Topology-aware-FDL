"""Colluding attacks on top of v5's star-topology baselines (src/ untouched).

`CentralizedEnginePlus` is not instantiated directly: `build_baseline_engine` in
src/baselines/factory.py already knows how to wire FedAvg, Multi-Krum, Ditto, FedRoD, etc.
(aggregator choice, updater, personalization_method). `make_plus` below builds the engine the
normal way, then rebinds its class to this one and sets the attack fields on the live instance
— the simplest way to add one `run_round` override without re-deriving factory.py's per-method
wiring (robust-aggregation params, personalization updaters) for each baseline.
"""
from typing import Optional

import numpy as np
import torch

from src.core.centralized_engine import CentralizedEngine
from src.core.defense_hooks import compute_model_parameter_slices
from src.core.ifca_engine import IFCAEngine

from . import attacks, jitter


def make_plus(engine: CentralizedEngine, *, payload: str, schedule: str, num_attackers: int,
              schedule_args: Optional[dict] = None, seed: int) -> CentralizedEngine:
    known = ("none", *jitter.PAYLOADS, *attacks.UPDATER_NATIVE)
    if payload not in known:
        raise ValueError(f"payload must be one of {known}")
    n = engine.config.clients.num_clients
    f = 0 if payload == "none" else int(num_attackers)
    if f and not 0 < f < n:
        raise ValueError("num_attackers must be in (0, num_clients)")
    pick = np.random.RandomState(seed + 7919).choice(n, size=f, replace=False)
    engine.attackers = sorted(int(c) for c in pick)
    engine.payload, engine.schedule = payload, schedule
    engine.schedule_args = dict(schedule_args or {})
    engine.attack_seed = seed
    # Same threat model as PlusEngine: colluders craft trainable coordinates only, never the
    # BatchNorm buffers that model_to_vector also puts in the weight vector.
    model = engine.updater.global_model
    if sum(v.numel() for v in model.state_dict().values()) != len(engine.server_weights):
        raise ValueError("server weights do not match global_model, cannot locate its buffers")
    keep = torch.ones(len(engine.server_weights), dtype=torch.bool)
    for start, end in compute_model_parameter_slices(model).buffers:
        keep[start:end] = False
    engine.trainable_index = keep.nonzero().squeeze(1).to(engine.server_weights.device)
    if payload in attacks.UPDATER_NATIVE:
        # v5-native attacks are driven by ClientState.is_byzantine inside src/core/updater.py;
        # CentralizedEngine's own training loop already honours it, so no run_round override
        # is needed for this payload (unlike the ALIE/IPM/Min-Max/Min-Sum family below).
        for cid, st in engine.clients_state.items():
            st.is_byzantine = cid in engine.attackers
            st.byzantine_type = payload
        return engine
    if type(engine) is IFCAEngine:
        engine.__class__ = IFCAEnginePlus  # IFCA has its own run_round (per-cluster models)
    elif type(engine) is CentralizedEngine:
        engine.__class__ = CentralizedEnginePlus
    else:
        # Rebinding any other subclass would silently drop its own run_round.
        raise TypeError(f"no attack-injecting variant for {type(engine).__name__}")
    return engine


def _poison(engine, updated_states, round_num, start_of):
    """Overwrite the active attackers' weights in `updated_states` in place.

    `start_of(cid)` is the model that client started the round from: the server model for star
    baselines, its cluster's model for IFCA. Colluding attackers see every honest delta (the
    usual ALIE/IPM/Min-Max/Min-Sum threat model). Their deltas are identical except under
    minsum_jitter, and each is added to the attacker's own starting model."""
    active = [s.client_id for s in updated_states if s.client_id in engine.attackers]
    if not active or not attacks.is_attack_round(engine.schedule, round_num, **engine.schedule_args):
        return
    honest = [s for s in updated_states if s.client_id not in active]
    idx = engine.trainable_index
    H = torch.stack([(s.weights - start_of(s.client_id))[idx] for s in honest]).float()
    gen = jitter.round_generator(engine.attack_seed, round_num, H.device)
    bad = dict(zip(active, jitter.craft_rows(engine.payload, H, len(updated_states), len(active), gen)))
    for s in updated_states:
        if s.client_id in bad:
            w = s.weights.clone()  # buffers keep the values of the attacker's own local training
            w[idx] = start_of(s.client_id)[idx] + bad[s.client_id].to(w.dtype)
            s.weights = w


class CentralizedEnginePlus(CentralizedEngine):
    """Never constructed directly — see `make_plus`."""

    def run_round(self, round_num: int):
        target_clients = self.topology.get_server_connected_clients()
        for client_id in target_clients:
            self.clients_state[client_id].weights = self.server_weights.clone()
        before = self.server_weights.clone()

        current_lr = self.get_current_lr(round_num)
        updated_states = []
        for client_id in target_clients:
            self._emit_heartbeat(round_num=round_num, client_id=client_id)
            state = self.clients_state[client_id].copy()
            updated_state = self.updater.update(
                state=state, client_dataset=self.client_train_datasets[client_id],
                config=self.config.clients, rng=self.local_rng, current_lr=current_lr)
            self.clients_state[client_id] = updated_state
            updated_states.append(updated_state)

        _poison(self, updated_states, round_num, lambda cid: before)

        # --- unchanged tail of src/core/centralized_engine.py CentralizedEngine.run_round ---
        if updated_states:
            expected = len(self.server_weights)
            bad_ids = [s.client_id for s in updated_states if len(s.weights) != expected]
            if bad_ids:
                print(f"[warn] dropping client updates with unexpected sizes: {bad_ids}")
                updated_states = [s for s in updated_states if len(s.weights) == expected]
            if updated_states:
                self.server_weights = self.aggregator.aggregate(updated_states)

        if not self.should_evaluate(round_num):
            self.metrics.log_round({
                "round": round_num, "participating_clients": len(target_clients),
                "total_clients_targeted": len(target_clients), "evaluated": False,
            })
            return

        acc, test_loss = self.evaluate_model(self.server_weights)
        round_data = {
            "round": round_num, "test_accuracy": acc, "test_loss": test_loss,
            "participating_clients": len(target_clients),
            "total_clients_targeted": len(target_clients), "evaluated": True,
        }
        self._current_eval_round = round_num
        has_pers = getattr(self.config.clients, "use_ensemble", False) or (
            getattr(self.config.clients, "personalization_method", "none")
            in ("ditto", "apfl", "fedala", "fedrep", "fedper", "fedbabu", "fedavg_ft", "fedrod"))
        if has_pers:
            ens_acc, ens_loss = self.evaluate_ensemble()
        else:
            ens_acc, ens_loss = self._evaluate_global_on_client_partitions()
        round_data["ensemble_test_accuracy"] = ens_acc
        round_data["ensemble_test_loss"] = ens_loss
        round_data["open_test_accuracy"] = float(getattr(self, "_last_open_acc", ens_acc))
        round_data["closed_test_accuracy"] = float(getattr(self, "_last_closed_acc", ens_acc))
        if round_num == self.config.num_rounds and getattr(self, "_last_per_client_accuracy", None):
            accs = sorted(self._last_per_client_accuracy.values())
            k = max(1, int(np.ceil(0.1 * len(accs))))
            round_data["bottom10_fairness"] = float(np.mean(accs[:k]))
            round_data["open_bottom10_fairness"] = self._summarize_bottom10(
                getattr(self, "_last_per_client_open_accuracy", {}))
            round_data["closed_bottom10_fairness"] = self._summarize_bottom10(
                getattr(self, "_last_per_client_closed_accuracy", {}))
            round_data["per_client_accuracy"] = {
                str(cid): round(a, 4) for cid, a in sorted(self._last_per_client_accuracy.items())}
        self.metrics.log_round(round_data)


class IFCAEnginePlus(IFCAEngine):
    """IFCA with colluding attacks. Never constructed directly — see `make_plus`.

    `run_round` is src/core/ifca_engine.py IFCAEngine.run_round verbatim, plus one `_poison` call
    between local training and the per-cluster aggregation. Each attacker's crafted delta is added
    to the cluster model it started the round from."""

    def run_round(self, round_num: int):
        target_clients = self.topology.get_server_connected_clients()
        current_lr = self.get_current_lr(round_num)
        cluster_updates = {k: [] for k in range(self.num_clusters)}

        switched, seen_before = 0, 0
        for client_id in target_clients:
            k_star = self._select_cluster(client_id)
            if client_id in self.client_cluster_id:
                seen_before += 1
                if self.client_cluster_id[client_id] != k_star:
                    switched += 1
            self.client_cluster_id[client_id] = k_star
        if seen_before > 0:
            self._cluster_churn_history.append(switched / float(seen_before))

        updated_states = []
        for client_id in target_clients:
            self._emit_heartbeat(round_num=round_num, client_id=client_id)
            k_star = self.client_cluster_id[client_id]
            self.clients_state[client_id].weights = self.cluster_models[k_star].clone()
            state = self.clients_state[client_id].copy()
            updated_state = self.updater.update(
                state=state, client_dataset=self.client_train_datasets[client_id],
                config=self.config.clients, rng=self.local_rng, current_lr=current_lr)
            self.clients_state[client_id] = updated_state
            cluster_updates[k_star].append(updated_state)
            updated_states.append(updated_state)

        # cluster_models are not yet overwritten here, so they are each client's starting model.
        _poison(self, updated_states, round_num,
                lambda cid: self.cluster_models[self.client_cluster_id[cid]])

        # --- unchanged tail of IFCAEngine.run_round ---
        expected = len(self.server_weights)
        for k in range(self.num_clusters):
            states_k = [s for s in cluster_updates[k] if len(s.weights) == expected]
            if states_k:
                self.cluster_models[k] = self.aggregator.aggregate(states_k)
        self.server_weights = self.cluster_models[0].clone()

        if not self.should_evaluate(round_num):
            self.metrics.log_round({
                "round": round_num, "participating_clients": len(target_clients),
                "total_clients_targeted": len(target_clients), "evaluated": False,
            })
            return

        acc, test_loss = self.evaluate_model(self.server_weights)
        ens_acc, ens_loss = self._evaluate_ifca_on_client_partitions()
        round_data = {
            "round": round_num, "test_accuracy": acc, "test_loss": test_loss,
            "participating_clients": len(target_clients),
            "total_clients_targeted": len(target_clients), "evaluated": True,
            "ensemble_test_accuracy": ens_acc, "ensemble_test_loss": ens_loss,
            "open_test_accuracy": float(getattr(self, "_last_open_acc", ens_acc)),
            "closed_test_accuracy": float(getattr(self, "_last_closed_acc", ens_acc)),
            "cluster_churn_mean": (
                float(np.mean(self._cluster_churn_history)) if self._cluster_churn_history else 0.0),
        }
        if round_num == self.config.num_rounds and getattr(self, "_last_per_client_accuracy", None):
            accs = sorted(self._last_per_client_accuracy.values())
            k = max(1, int(np.ceil(0.1 * len(accs))))
            round_data["bottom10_fairness"] = float(np.mean(accs[:k]))
            round_data["open_bottom10_fairness"] = self._summarize_bottom10(
                getattr(self, "_last_per_client_open_accuracy", {}))
            round_data["closed_bottom10_fairness"] = self._summarize_bottom10(
                getattr(self, "_last_per_client_closed_accuracy", {}))
            round_data["per_client_accuracy"] = {
                str(cid): round(a, 4) for cid, a in sorted(self._last_per_client_accuracy.items())}
        self.metrics.log_round(round_data)
