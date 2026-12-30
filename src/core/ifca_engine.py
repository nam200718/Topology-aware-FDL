"""Iterative Federated Clustering Algorithm (IFCA, Ghosh et al., NeurIPS 2020)."""

from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from src.core.centralized_engine import CentralizedEngine
from src.core.model import MobileNetV3Small, ResNet9, SimpleCNN, model_to_vector, vector_to_model
from src.data.dataset import ClientDataset, get_fast_dataloader


class IFCAEngine(CentralizedEngine):
    """Canonical IFCA server-client engine maintaining K full cluster models."""

    def __init__(self, config, topology, aggregator, device="cpu"):
        super().__init__(config, topology, aggregator, device)
        params = getattr(config.topology, "params", {}) or {}
        self.num_clusters = max(
            1,
            int(params.get("num_clusters", getattr(config.clients, "num_clusters", 3))),
        )
        self.cluster_models: List[torch.Tensor] = [self.server_weights.clone()]
        for _ in range(1, self.num_clusters):
            m = self._build_single_model()
            self.cluster_models.append(model_to_vector(m).detach().to(self.device))

        self.client_train_indices_t = {
            cid: torch.tensor(idxs, dtype=torch.long, device=self.device)
            for cid, idxs in self.client_indices.items()
        }
        self.client_cluster_id: Dict[int, int] = {}
        self._cluster_churn_history: List[float] = []

    def _build_single_model(self) -> torch.nn.Module:
        model_name = getattr(self.config.clients, "model_name", "simple_cnn")
        if model_name == "mobilenetv3":
            return MobileNetV3Small(in_channels=self.in_channels, num_classes=self.num_classes)
        if model_name == "resnet9":
            return ResNet9(in_channels=self.in_channels, num_classes=self.num_classes)
        return SimpleCNN(in_channels=self.in_channels, num_classes=self.num_classes)

    def _select_cluster(self, client_id: int) -> int:
        """Select cluster index minimizing empirical training cross-entropy loss."""
        if self.num_clusters == 1:
            return 0
        model = self.updater.global_model
        model.eval()
        train_ds = self.client_train_datasets.get(client_id)
        if train_ds is None or len(train_ds) == 0:
            return client_id % self.num_clusters

        use_fast_slice = (
            hasattr(self.train_dataset, "images")
            and hasattr(self.train_dataset, "labels")
            and client_id in self.client_train_indices_t
            and self.client_train_indices_t[client_id].numel() > 0
        )
        losses = []
        with torch.no_grad():
            if use_fast_slice:
                idx_t = self.client_train_indices_t[client_id]
                imgs = self.train_dataset.images[idx_t]
                labs = self.train_dataset.labels[idx_t]
                for w_k in self.cluster_models:
                    vector_to_model(w_k.to(self.device), model)
                    model.eval()
                    total_l = 0.0
                    for start in range(0, len(imgs), 512):
                        logits = model(imgs[start:start + 512])
                        total_l += float(F.cross_entropy(logits, labs[start:start + 512], reduction="sum").item())
                    losses.append(total_l / float(len(labs)))
            else:
                loader = get_fast_dataloader(
                    train_ds, batch_size=min(256, len(train_ds)), shuffle=False
                )
                for w_k in self.cluster_models:
                    vector_to_model(w_k.to(self.device), model)
                    model.eval()
                    total_l, total_n = 0.0, 0
                    for images, labels in loader:
                        if images.device != self.device:
                            images, labels = images.to(self.device), labels.to(self.device)
                        logits = model(images)
                        total_l += float(F.cross_entropy(logits, labels, reduction="sum").item())
                        total_n += labels.size(0)
                    losses.append(total_l / max(1, total_n))
        return int(np.argmin(losses))

    def run_round(self, round_num: int):
        all_clients = self.topology.get_server_connected_clients()
        holdout = getattr(self, "holdout_clients", set())
        eligible = [c for c in all_clients if c not in holdout]
        if not eligible:
            eligible = list(all_clients)
        fraction = float(getattr(self.config.clients, "participation_fraction", 1.0))
        if fraction < 1.0 and len(eligible) > 1:
            k = max(1, int(round(fraction * len(eligible))))
            target_clients = sorted(self.rng.choice(eligible, size=k, replace=False).tolist())
        else:
            target_clients = eligible
        current_lr = self.get_current_lr(round_num)
        cluster_updates: Dict[int, List] = {k: [] for k in range(self.num_clusters)}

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

        for client_id in target_clients:
            self._emit_heartbeat(round_num=round_num, client_id=client_id)
            k_star = self.client_cluster_id[client_id]
            self.clients_state[client_id].weights = self.cluster_models[k_star].clone()
            state = self.clients_state[client_id].copy()
            client_ds = self.client_train_datasets[client_id]

            updated_state = self.updater.update(
                state=state,
                client_dataset=client_ds,
                config=self.config.clients,
                rng=self.local_rng,
                current_lr=current_lr,
            )
            updated_state.participation_count = (
                getattr(self.clients_state[client_id], "participation_count", 0) + 1
            )
            self.clients_state[client_id] = updated_state
            cluster_updates[k_star].append(updated_state)

        expected = len(self.server_weights)
        for k in range(self.num_clusters):
            states_k = [s for s in cluster_updates[k] if len(s.weights) == expected]
            if states_k:
                self.cluster_models[k] = self.aggregator.aggregate(states_k)
        self.server_weights = self.cluster_models[0].clone()

        if not self.should_evaluate(round_num):
            self.metrics.log_round({
                "round": round_num,
                "participating_clients": len(target_clients),
                "total_clients_targeted": len(all_clients),
                "evaluated": False,
            })
            return

        acc, test_loss = self.evaluate_model(self.server_weights)
        ens_acc, ens_loss = self._evaluate_ifca_on_client_partitions()

        round_data = {
            "round": round_num,
            "test_accuracy": acc,
            "test_loss": test_loss,
            "participating_clients": len(target_clients),
            "total_clients_targeted": len(all_clients),
            "evaluated": True,
            "ensemble_test_accuracy": ens_acc,
            "ensemble_test_loss": ens_loss,
            "open_test_accuracy": float(getattr(self, "_last_open_acc", ens_acc)),
            "closed_test_accuracy": float(getattr(self, "_last_closed_acc", ens_acc)),
            "cluster_churn_mean": (
                float(np.mean(self._cluster_churn_history)) if self._cluster_churn_history else 0.0
            ),
        }
        round_data.update(
            self._compute_holdout_metrics(getattr(self, "_last_per_client_open_accuracy", {}))
        )

        if round_num == self.config.num_rounds and getattr(self, "_last_per_client_accuracy", None):
            accs = sorted(self._last_per_client_accuracy.values())
            k = max(1, int(np.ceil(0.1 * len(accs))))
            round_data["bottom10_fairness"] = float(np.mean(accs[:k]))
            round_data["open_bottom10_fairness"] = self._summarize_bottom10(
                getattr(self, "_last_per_client_open_accuracy", {})
            )
            round_data["closed_bottom10_fairness"] = self._summarize_bottom10(
                getattr(self, "_last_per_client_closed_accuracy", {})
            )
            round_data["per_client_accuracy"] = {
                str(cid): round(a, 4) for cid, a in sorted(self._last_per_client_accuracy.items())
            }

        self.metrics.log_round(round_data)

    def _evaluate_ifca_on_client_partitions(self):
        model = self.updater.global_model
        model.eval()
        criterion = torch.nn.CrossEntropyLoss(reduction="sum")
        total_correct = 0
        total_closed_correct = 0
        total_samples = 0
        total_loss = 0.0
        per_client_stats = {}
        per_client_open = {}
        per_client_closed = {}
        self._last_per_client_accuracy = {}
        self._last_per_client_open_accuracy = {}
        self._last_per_client_closed_accuracy = {}
        self._last_open_acc = 0.0
        self._last_closed_acc = 0.0

        num_clients = self.config.clients.num_clients
        assigned = {
            cid: self.client_cluster_id.get(cid, self._select_cluster(cid))
            for cid in range(num_clients)
        }

        if hasattr(self.test_dataset, "images") and hasattr(self, "client_test_indices_t"):
            test_images = self.test_dataset.images.to(self.device)
            test_labels = self.test_dataset.labels.to(self.device)
            logits_by_k = {}
            needed_k = sorted(set(assigned.values()))
            with torch.no_grad():
                for k in needed_k:
                    vector_to_model(self.cluster_models[k].to(self.device), model)
                    model.eval()
                    chunks = []
                    for start in range(0, len(test_images), 2048):
                        chunks.append(model(test_images[start:start + 2048]))
                    logits_by_k[k] = torch.cat(chunks, dim=0)

                for client_id in range(num_clients):
                    idx_t = self.client_test_indices_t[client_id]
                    if idx_t.numel() == 0:
                        continue
                    c_logits = logits_by_k[assigned[client_id]][idx_t]
                    c_labels = test_labels[idx_t]
                    total_loss += criterion(c_logits, c_labels).item()
                    hits = (c_logits.argmax(dim=1) == c_labels).sum().item()
                    c_mask = self._get_client_active_mask(client_id).to(c_logits.device).unsqueeze(0)
                    hits_closed = (c_logits.masked_fill(~c_mask, -1e4).argmax(dim=1) == c_labels).sum().item()
                    c_total = c_labels.size(0)
                    total_samples += c_total
                    total_correct += hits
                    total_closed_correct += hits_closed
                    per_client_stats[client_id] = (hits / c_total) * 100.0
                    per_client_open[client_id] = per_client_stats[client_id]
                    per_client_closed[client_id] = (hits_closed / c_total) * 100.0
        else:
            for client_id in range(num_clients):
                client_test_ds = ClientDataset(self.test_dataset, self.client_test_indices[client_id])
                if len(client_test_ds) == 0:
                    continue
                k = assigned[client_id]
                vector_to_model(self.cluster_models[k].to(self.device), model)
                model.eval()
                c_correct, c_closed_correct, c_total = 0, 0, 0
                c_mask = self._get_client_active_mask(client_id).to(self.device).unsqueeze(0)
                test_loader = get_fast_dataloader(
                    client_test_ds, batch_size=min(len(client_test_ds), 1024), shuffle=False
                )
                with torch.no_grad():
                    for images, labels in test_loader:
                        images, labels = images.to(self.device), labels.to(self.device)
                        logits = model(images)
                        total_loss += criterion(logits, labels).item()
                        hits = (logits.argmax(dim=1) == labels).sum().item()
                        hits_closed = (logits.masked_fill(~c_mask, -1e4).argmax(dim=1) == labels).sum().item()
                        total_samples += labels.size(0)
                        total_correct += hits
                        total_closed_correct += hits_closed
                        c_correct += hits
                        c_closed_correct += hits_closed
                        c_total += labels.size(0)
                if c_total > 0:
                    per_client_stats[client_id] = (c_correct / c_total) * 100.0
                    per_client_open[client_id] = per_client_stats[client_id]
                    per_client_closed[client_id] = (c_closed_correct / c_total) * 100.0

        self._last_per_client_accuracy = per_client_stats
        self._last_per_client_open_accuracy = per_client_open
        self._last_per_client_closed_accuracy = per_client_closed
        if total_samples == 0:
            return 0.0, 0.0
        open_acc = 100.0 * total_correct / total_samples
        self._last_open_acc = float(open_acc)
        self._last_closed_acc = float(100.0 * total_closed_correct / total_samples)
        return open_acc, total_loss / total_samples
