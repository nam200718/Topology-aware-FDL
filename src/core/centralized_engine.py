import numpy as np
from src.core.base_engine import BaseEngine
from src.core.interfaces import ClientState

class CentralizedEngine(BaseEngine):
    def __init__(self, config, topology, aggregator, device="cpu"):
        super().__init__(config, topology, aggregator, device)
        # Server specific state - start from client 0's weights
        self.server_weights = self.clients_state[0].weights.clone()
        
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
        
        # Download
        for client_id in target_clients:
            self.clients_state[client_id].weights = self.server_weights.clone()
            
        # Update
        current_lr = self.get_current_lr(round_num)
        updated_states = []
        for client_id in target_clients:
            self._emit_heartbeat(round_num=round_num, client_id=client_id)
            state = self.clients_state[client_id].copy()
            client_ds = self.client_train_datasets[client_id]
            
            updated_state = self.updater.update(
                state=state, 
                client_dataset=client_ds, 
                config=self.config.clients, 
                rng=self.local_rng,
                current_lr=current_lr
            )
            updated_state.participation_count = (
                getattr(self.clients_state[client_id], "participation_count", 0) + 1
            )
            self.clients_state[client_id] = updated_state
            updated_states.append(updated_state)
            
        # Aggregate (defensive: drop wrong-length updates rather than kill
        # the block; empty-data clients can return the broadcast verbatim)
        if updated_states:
            expected = len(self.server_weights)
            bad = [s.client_id for s in updated_states if len(s.weights) != expected]
            if bad:
                print(f"[warn] dropping client updates with unexpected sizes: {bad}")
                updated_states = [s for s in updated_states if len(s.weights) == expected]
            if updated_states:
                self.server_weights = self.aggregator.aggregate(updated_states)
            
        # Metrics (skipped rounds log a lightweight row; final round always evaluated)
        if not self.should_evaluate(round_num):
            self.metrics.log_round({
                "round": round_num,
                "participating_clients": len(target_clients),
                "total_clients_targeted": len(all_clients),
                "evaluated": False,
            })
            return

        acc, test_loss = self.evaluate_model(self.server_weights)

        round_data = {
            "round": round_num,
            "test_accuracy": acc,
            "test_loss": test_loss,
            "participating_clients": len(target_clients),
            "total_clients_targeted": len(all_clients),
            "evaluated": True,
        }
        
        # Always log per-client personalized accuracy for fair comparison
        self._current_eval_round = round_num
        has_pers = getattr(self.config.clients, "use_ensemble", False) or (
            getattr(self.config.clients, "personalization_method", "none")
            in ("ditto", "apfl", "fedala", "fedrep", "fedper", "fedbabu", "fedavg_ft", "fedrod")
        )
        if has_pers:
            ens_acc, ens_loss = self.evaluate_ensemble()
        else:
            ens_acc, ens_loss = self._evaluate_global_on_client_partitions()

        round_data["ensemble_test_accuracy"] = ens_acc
        round_data["ensemble_test_loss"] = ens_loss
        round_data["open_test_accuracy"] = float(getattr(self, "_last_open_acc", ens_acc))
        round_data["closed_test_accuracy"] = float(getattr(self, "_last_closed_acc", ens_acc))
        round_data.update(
            self._compute_holdout_metrics(getattr(self, "_last_per_client_open_accuracy", {}))
        )

        # Final-round fairness artifact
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

    def _evaluate_global_on_client_partitions(self):
        """
        Evaluate the global server model on each client's local test partition.
        Reports mean per-client accuracy, matching the metric format of Ditto/APFL/Ensemble.
        """
        import torch
        from src.data.dataset import ClientDataset, get_fast_dataloader
        from src.core.model import vector_to_model

        model = self.updater.global_model
        vector_to_model(self.server_weights.to(self.device), model)
        model.eval()

        criterion = torch.nn.CrossEntropyLoss(reduction='sum')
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

        if hasattr(self.test_dataset, "images") and hasattr(self, "client_test_indices_t"):
            test_images = self.test_dataset.images.to(self.device)
            test_labels = self.test_dataset.labels.to(self.device)
            logits_all = []
            with torch.no_grad():
                for start in range(0, len(test_images), 2048):
                    logits_all.append(model(test_images[start:start + 2048]))
                logits_all_t = torch.cat(logits_all, dim=0)
                for client_id in range(self.config.clients.num_clients):
                    idx_t = self.client_test_indices_t[client_id]
                    if idx_t.numel() == 0:
                        continue
                    c_logits = logits_all_t[idx_t]
                    c_labels = test_labels[idx_t]
                    loss = criterion(c_logits, c_labels)
                    total_loss += loss.item()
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
            self._last_per_client_accuracy = per_client_stats
            self._last_per_client_open_accuracy = per_client_open
            self._last_per_client_closed_accuracy = per_client_closed
            if total_samples == 0:
                return 0.0, 0.0
            open_acc = 100.0 * total_correct / total_samples
            self._last_open_acc = float(open_acc)
            self._last_closed_acc = float(100.0 * total_closed_correct / total_samples)
            return open_acc, total_loss / total_samples

        for client_id in range(self.config.clients.num_clients):
            client_test_ds = ClientDataset(self.test_dataset, self.client_test_indices[client_id])
            if len(client_test_ds) == 0:
                continue
            c_correct, c_closed_correct, c_total = 0, 0, 0
            c_mask = self._get_client_active_mask(client_id).to(self.device).unsqueeze(0)
            test_loader = get_fast_dataloader(client_test_ds, batch_size=min(len(client_test_ds), 1024), shuffle=False)

            with torch.no_grad():
                for images, labels in test_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    logits = model(images)
                    loss = criterion(logits, labels)
                    total_loss += loss.item()

                    predicted = logits.argmax(dim=1)
                    closed_pred = logits.masked_fill(~c_mask, -1e4).argmax(dim=1)
                    hits = (predicted == labels).sum().item()
                    hits_closed = (closed_pred == labels).sum().item()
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

        acc = 100 * total_correct / total_samples
        self._last_open_acc = float(acc)
        self._last_closed_acc = float(100.0 * total_closed_correct / total_samples)
        avg_loss = total_loss / total_samples
        return acc, avg_loss

