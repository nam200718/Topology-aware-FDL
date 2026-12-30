import json
import os
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple

from src.config import SimulationConfig
from src.core.interfaces import Topology, Aggregator, ClientState, MetricsCollector

from src.utils.random import get_random_state
from src.data.dataset import get_mnist, partition_data_non_iid, ClientDataset, get_fast_dataloader
from src.core.model import SimpleCNN, model_to_vector, vector_to_model
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_FAST_DATASET_CACHE: Dict[tuple, Tuple[Any, Any, int, int]] = {}


class BaseEngine(ABC):
    def __init__(self, config: SimulationConfig, topology: Topology, aggregator: Aggregator, device="cpu"):
        self.config = config
        self.topology = topology
        self.aggregator = aggregator
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        
        # Build components
        self.rng = get_random_state()
        self.local_rng = get_random_state()
        
        self.topology.build(self.config.clients.num_clients, seed=self.config.env.seed)
        
        self.metrics = MetricsCollector()
        
        # Fetch datasets
        dataset_name = getattr(self.config.env, "dataset", "mnist").lower()
        if dataset_name == "synthetic":
            from torch.utils.data import TensorDataset
            x_tr = torch.randn(40, 1, 28, 28)
            y_tr = torch.randint(0, 10, (40,))
            x_te = torch.randn(20, 1, 28, 28)
            y_te = torch.randint(0, 10, (20,))
            train_ds = TensorDataset(x_tr, y_tr)
            test_ds = TensorDataset(x_te, y_te)
            self.in_channels = 1
            self.num_classes = 10

            from src.data.dataset import FastDataset
            self.train_dataset = FastDataset(train_ds, self.device)
            self.test_dataset = FastDataset(test_ds, self.device)
        else:
            data_dir = getattr(self.config.env, "data_dir", "./data")
            tr_sub = getattr(self.config.env, "train_subset", None)
            te_sub = getattr(self.config.env, "test_subset", None)
            ds_seed = getattr(self.config.env, "seed", 42)
            canon_name = "femnist" if dataset_name in ("femnist", "emnist") else dataset_name
            cache_key = (canon_name, os.path.abspath(data_dir), tr_sub, te_sub, ds_seed, str(self.device))
            cached_entry = _FAST_DATASET_CACHE.get(cache_key)
            if cached_entry is not None:
                self.train_dataset, self.test_dataset, self.in_channels, self.num_classes = cached_entry
            else:
                if canon_name == "femnist":
                    from src.data.dataset import get_femnist
                    print("Loading and preparing FEMNIST (62-class EMNIST) dataset...")
                    train_ds, test_ds = get_femnist(
                        data_dir=data_dir,
                        train_subset=tr_sub,
                        test_subset=te_sub,
                        seed=ds_seed,
                    )
                    self.in_channels = 1
                    self.num_classes = 62
                elif canon_name in ("cifar10", "cifar100"):
                    if canon_name == "cifar100":
                        from src.data.dataset import get_cifar100
                        print("Loading and preparing CIFAR-100 dataset...")
                        train_ds, test_ds = get_cifar100(
                            data_dir=data_dir,
                            train_subset=tr_sub,
                            test_subset=te_sub,
                            seed=ds_seed,
                        )
                    else:
                        print("Loading and preparing CIFAR-10 dataset...")
                        from src.data.dataset import get_cifar10
                        train_ds, test_ds = get_cifar10(
                            data_dir=data_dir,
                            train_subset=tr_sub,
                            test_subset=te_sub,
                            seed=ds_seed,
                        )
                    self.in_channels = 3
                    self.num_classes = 100 if canon_name == "cifar100" else 10
                else:
                    print("Loading and preparing MNIST dataset...")
                    train_ds, test_ds = get_mnist(
                        data_dir=data_dir,
                        train_subset=tr_sub,
                        test_subset=te_sub,
                        seed=ds_seed,
                    )
                    self.in_channels = 1
                    self.num_classes = 10

                from src.data.dataset import FastDataset
                self.train_dataset = FastDataset(train_ds, self.device)
                self.test_dataset = FastDataset(test_ds, self.device)
                if len(_FAST_DATASET_CACHE) >= 4:
                    _FAST_DATASET_CACHE.pop(next(iter(_FAST_DATASET_CACHE)))
                _FAST_DATASET_CACHE[cache_key] = (
                    self.train_dataset,
                    self.test_dataset,
                    self.in_channels,
                    self.num_classes,
                )
        
        non_iid_enabled = getattr(self.config.non_iid, "enabled", True)
        alpha = getattr(self.config.non_iid, "alpha", 0.5)
        partition_mode = getattr(self.config.non_iid, "partition_mode", "dirichlet")
        self.client_communities: Dict[int, int] | None = None

        from src.data.dataset import partition_data, partition_data_clustered
        if non_iid_enabled and partition_mode != "dirichlet":
            num_comm = int(getattr(self.config.non_iid, "num_communities", 5))
            intra_alpha = float(getattr(self.config.non_iid, "intra_alpha", 0.3))
            comm_overlap = float(getattr(self.config.non_iid, "community_overlap", 0.0))
            outlier_frac = float(getattr(self.config.non_iid, "outlier_fraction", 0.0))
            self.client_indices, self.client_communities = partition_data_clustered(
                self.train_dataset,
                self.config.clients.num_clients,
                num_communities=num_comm,
                intra_alpha=intra_alpha,
                mode=partition_mode,
                community_overlap=comm_overlap,
                outlier_fraction=outlier_frac,
                seed=self.config.env.seed,
            )
            self.client_test_indices, _ = partition_data_clustered(
                self.test_dataset,
                self.config.clients.num_clients,
                num_communities=num_comm,
                intra_alpha=intra_alpha,
                mode=partition_mode,
                community_overlap=comm_overlap,
                outlier_fraction=outlier_frac,
                seed=self.config.env.seed,
            )
        else:
            self.client_indices: Dict[int, List[int]] = partition_data(
                self.train_dataset, 
                self.config.clients.num_clients, 
                non_iid=non_iid_enabled, 
                alpha=alpha, 
                seed=self.config.env.seed
            )
            self.client_test_indices: Dict[int, List[int]] = partition_data(
                self.test_dataset, 
                self.config.clients.num_clients, 
                non_iid=non_iid_enabled, 
                alpha=alpha, 
                seed=self.config.env.seed
            )
        self.client_test_indices_t = {
            cid: torch.tensor(idxs, dtype=torch.long, device=self.device)
            for cid, idxs in self.client_test_indices.items()
        }

        # Check clustering method configuration
        cluster_method = self.config.topology.params.get("cluster_method", None)
        if cluster_method is None:
            cluster_method = "label_aware" if self.config.topology.params.get("cluster_by_label_dist", False) else "random"

        if cluster_method == "label_aware" and hasattr(self.topology, "build_distribution_aware"):
            if self.client_communities is not None:
                n_true_comm = len({g for g in self.client_communities.values() if g >= 0})
                if n_true_comm >= 1:
                    self.topology.num_clusters = n_true_comm
            from src.data.dataset import _get_labels
            all_train_labels = _get_labels(self.train_dataset)
            if all_train_labels is not None:
                if isinstance(all_train_labels, torch.Tensor):
                    all_train_labels = all_train_labels.cpu().numpy()
                client_label_counts = {}
                for cid, idxs in self.client_indices.items():
                    c_labels = all_train_labels[idxs]
                    unique, counts = np.unique(c_labels, return_counts=True)
                    client_label_counts[cid] = dict(zip(unique.tolist(), counts.tolist()))
                self.topology.build_distribution_aware(self.config.clients.num_clients, client_label_counts, seed=self.config.env.seed)
        
        # Fetch initial model vector
        is_ensemble = getattr(self.config.clients, "use_ensemble", False) or getattr(self.config.clients, "hierarchical_ensemble", False) or (getattr(self.config.clients, "compute_optimization_mode", "none") == "shared_backbone")
        compute_mode = getattr(self.config.clients, "compute_optimization_mode", "shared_backbone")
        model_name = getattr(self.config.clients, "model_name", "simple_cnn")
        
        if is_ensemble and compute_mode == "shared_backbone":
            from src.core.model import MultiHeadSimpleCNN, MultiHeadResNet9, MultiHeadMobileNetV3Small
            if model_name == "mobilenetv3":
                dummy_model = MultiHeadMobileNetV3Small(in_channels=self.in_channels, num_classes=self.num_classes)
            elif model_name == "resnet9":
                dummy_model = MultiHeadResNet9(in_channels=self.in_channels, num_classes=self.num_classes)
            else:
                dummy_model = MultiHeadSimpleCNN(in_channels=self.in_channels, num_classes=self.num_classes)
        else:
            from src.core.model import SimpleCNN, ResNet9, MobileNetV3Small
            if model_name == "mobilenetv3":
                dummy_model = MobileNetV3Small(in_channels=self.in_channels, num_classes=self.num_classes)
            elif model_name == "resnet9":
                dummy_model = ResNet9(in_channels=self.in_channels, num_classes=self.num_classes)
            else:
                dummy_model = SimpleCNN(in_channels=self.in_channels, num_classes=self.num_classes)

        initial_w = model_to_vector(dummy_model).detach().to(self.device)
        num_params = initial_w.numel()
        print(f"Model ({model_name}) instantiated with {num_params} parameters.")
        
        from src.core.updater import PyTorchLocalUpdater
        self.updater = PyTorchLocalUpdater(device=device, in_channels=self.in_channels, model_name=model_name, num_classes=self.num_classes)
        self.server_weights: torch.Tensor = initial_w.clone()
        
        # Track clients and pre-cache datasets
        from src.data.dataset import ClientDataset
        self.client_train_datasets = {
            cid: ClientDataset(self.train_dataset, idxs)
            for cid, idxs in self.client_indices.items()
        }
        self.client_test_datasets = {
            cid: ClientDataset(self.test_dataset, idxs)
            for cid, idxs in self.client_test_indices.items()
        }
        self.client_active_masks: Dict[int, torch.Tensor] = {}
        self._init_client_active_masks()

        self.clients_state = {}
        for client_id in range(self.config.clients.num_clients):
            state = ClientState(client_id, initial_w.clone())
            state.data_samples = len(self.client_indices[client_id])
            state.participation_count = 0
            if self.rng.rand() < getattr(self.config.robustness, "byzantine_rate", 0.0):
                state.is_byzantine = True
                state.byzantine_type = self.config.robustness.byzantine_type
            self.clients_state[client_id] = state

        holdout_frac = float(getattr(self.config.clients, "holdout_client_fraction", 0.0))
        num_c = int(self.config.clients.num_clients)
        if holdout_frac > 0.0 and num_c >= 2:
            n_holdout = max(1, min(num_c - 1, int(round(num_c * holdout_frac))))
            self.holdout_clients = set(range(num_c - n_holdout, num_c))
        else:
            self.holdout_clients = set()
            
    def get_current_lr(self, round_num: int) -> float:
        base_lr = self.config.clients.local_lr
        num_rounds = getattr(self.config, "num_rounds", 50)
        if num_rounds <= 1:
            return base_lr
        min_lr = self.config.clients.min_lr
        import math
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * (round_num - 1) / (num_rounds - 1)))
        return min_lr + (base_lr - min_lr) * cosine_decay

    def _compute_active_mask_for_client(self, client_id: int) -> torch.Tensor:
        """Compute boolean active-class mask over train partition for client_id (all-True fallback)."""
        num_cls = int(getattr(self, "num_classes", 10))
        mask = torch.zeros(num_cls, dtype=torch.bool, device=self.device)
        ds = getattr(self, "client_train_datasets", {}).get(client_id) if isinstance(getattr(self, "client_train_datasets", None), dict) else (
            self.client_train_datasets[client_id] if hasattr(self, "client_train_datasets") and client_id < len(self.client_train_datasets) else None
        )
        if ds is not None and len(ds) > 0:
            labels_t = getattr(ds, "labels", None)
            if labels_t is None:
                from src.data.dataset import _get_labels
                raw = _get_labels(ds)
                if raw is not None:
                    labels_t = torch.as_tensor(raw, dtype=torch.long)
                else:
                    try:
                        labels_t = torch.as_tensor([ds[i][1] for i in range(len(ds))], dtype=torch.long)
                    except Exception:
                        labels_t = None
            if labels_t is not None and len(labels_t) > 0:
                if not isinstance(labels_t, torch.Tensor):
                    labels_t = torch.as_tensor(labels_t, dtype=torch.long)
                labels_t = labels_t.to(self.device).long()
                valid = labels_t[(labels_t >= 0) & (labels_t < num_cls)]
                if valid.numel() > 0:
                    mask[valid] = True
        if not mask.any():
            mask.fill_(True)
        return mask

    def _init_client_active_masks(self):
        masks = {}
        for cid in range(self.config.clients.num_clients):
            masks[cid] = self._compute_active_mask_for_client(cid)
        self.client_active_masks = masks

    def _get_client_active_mask(self, client_id: int) -> torch.Tensor:
        cache = getattr(self, "client_active_masks", None)
        if cache is None:
            cache = self.client_active_masks = {}
        if client_id not in cache:
            cache[client_id] = self._compute_active_mask_for_client(client_id)
        return cache[client_id]

    @staticmethod
    def _summarize_bottom10(per_client_dict: Dict[int, float]) -> float:
        if not per_client_dict:
            return 0.0
        accs = sorted(per_client_dict.values())
        k = max(1, int(np.ceil(0.1 * len(accs))))
        return float(np.mean(accs[:k]))

    def _emit_heartbeat(self, round_num: int, client_id: int = -1, status: str = "running", phase: str = ""):
        hb_path = os.environ.get("FEDHEP_HEARTBEAT_FILE") or os.environ.get("HEP_HEARTBEAT_FILE")
        if not hb_path:
            return
        try:
            import time, tempfile
            now = time.time()
            force = status in ("starting", "round_completed", "finished")
            last_ts = getattr(self, "_last_hb_ts", 0.0)
            if not force and last_ts > 0.0 and (now - last_ts) < 5.0:
                return
            self._last_hb_ts = now
            os.makedirs(os.path.dirname(os.path.abspath(hb_path)), exist_ok=True)
            clients_cfg = getattr(self.config, "clients", None)
            payload = {
                "experiment_name": getattr(self.config, "experiment_name", "exp"),
                "round": int(round_num),
                "total_rounds": int(getattr(self.config, "num_rounds", 1)),
                "client_id": int(client_id),
                "num_clients": int(getattr(clients_cfg, "num_clients", 1)),
                "status": phase or status,
                "timestamp": now,
            }
            dir_name = os.path.dirname(os.path.abspath(hb_path))
            try:
                with tempfile.NamedTemporaryFile("w", dir=dir_name, delete=False, suffix=".tmp") as f:
                    tmp_p = f.name
                    json.dump(payload, f)
                os.replace(tmp_p, hb_path)
            except OSError:
                with open(hb_path, "w") as f:
                    json.dump(payload, f)
        except Exception:
            pass

    def _checkpoint_path(self) -> str:
        if hasattr(self.config, "ensure_output_dir"):
            out_dir = self.config.ensure_output_dir()
        else:
            out_dir = os.path.join(self.config.env.output_dir, self.config.experiment_name)
            os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, "round_checkpoint.pt")

    def save_round_checkpoint(self, completed_round: int):
        if os.environ.get("HEP_DISABLE_ROUND_CHECKPOINT", "0") == "1":
            return
        try:
            import tempfile
            ckpt_path = self._checkpoint_path()
            dir_name = os.path.dirname(ckpt_path)
            clients_dump = {}
            for cid, st in self.clients_state.items():
                clients_dump[cid] = {
                    "weights": st.weights.detach().cpu(),
                    "local_weights": st.local_weights.detach().cpu() if st.local_weights is not None else None,
                    "parent_weights": st.parent_weights.detach().cpu() if st.parent_weights is not None else None,
                    "parent_head_state": {k: v.detach().cpu() for k, v in st.parent_head_state.items()} if st.parent_head_state else None,
                    "local_head_state": {k: v.detach().cpu() for k, v in st.local_head_state.items()} if st.local_head_state else None,
                    "participation_count": getattr(st, "participation_count", 0),
                    "is_confirmed_malicious": getattr(st, "is_confirmed_malicious", False),
                    "ensemble_alpha": list(getattr(st, "ensemble_alpha", [0.333, 0.333, 0.334])),
                    "r_skew": float(getattr(st, "r_skew", 0.5)),
                    "head_losses": dict(getattr(st, "head_losses", {})),
                    "active_mask": st.active_mask.detach().cpu() if getattr(st, "active_mask", None) is not None else None,
                    "control_variate": st.control_variate.detach().cpu() if getattr(st, "control_variate", None) is not None else None,
                }
            hist = self.metrics.get_history() if hasattr(self.metrics, "get_history") else getattr(self.metrics, "history", [])
            topo_obj = getattr(self, "topology", None)
            state_dict = {
                "completed_round": int(completed_round),
                "num_rounds": int(self.config.num_rounds),
                "server_weights": self.server_weights.detach().cpu(),
                "clients_state": clients_dump,
                "metrics_history": list(hist),
                "client_to_head": dict(getattr(topo_obj, "client_to_head", {})),
            }
            if hasattr(self, "server_control_variate") and self.server_control_variate is not None:
                state_dict["server_control_variate"] = self.server_control_variate.detach().cpu()
            if hasattr(self, "cluster_heads_state"):
                state_dict["cluster_heads_state"] = {
                    hid: hs.weights.detach().cpu() for hid, hs in self.cluster_heads_state.items() if hs.weights is not None
                }
            if hasattr(self, "last_sampled_round"):
                state_dict["last_sampled_round"] = dict(self.last_sampled_round)
            if hasattr(self, "has_initial_clustered"):
                state_dict["has_initial_clustered"] = bool(self.has_initial_clustered)
            if hasattr(self, "all_client_deltas"):
                state_dict["all_client_deltas"] = {
                    cid: (d.detach().cpu() if isinstance(d, torch.Tensor) else torch.as_tensor(d).cpu())
                    for cid, d in self.all_client_deltas.items()
                }

            with tempfile.NamedTemporaryFile("wb", dir=dir_name, delete=False, suffix=".tmp") as f:
                tmp_p = f.name
                torch.save(state_dict, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_p, ckpt_path)
        except Exception as e:
            print(f"[warn] Could not save round checkpoint: {e}")

    def load_round_checkpoint(self) -> int:
        if os.environ.get("HEP_DISABLE_ROUND_CHECKPOINT", "0") == "1":
            return 0
        ckpt_path = self._checkpoint_path()
        if not os.path.exists(ckpt_path):
            return 0
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if ckpt.get("num_rounds") != self.config.num_rounds:
                return 0
            completed_round = int(ckpt.get("completed_round", 0))
            if completed_round <= 0 or completed_round >= self.config.num_rounds:
                return 0
            self.server_weights = ckpt["server_weights"].to(self.device)
            for cid, cd in ckpt.get("clients_state", {}).items():
                cid_int = int(cid)
                if cid_int in self.clients_state:
                    st = self.clients_state[cid_int]
                    st.weights = cd["weights"].to(self.device)
                    if cd.get("local_weights") is not None:
                        st.local_weights = cd["local_weights"].to(self.device)
                    if cd.get("parent_weights") is not None:
                        st.parent_weights = cd["parent_weights"].to(self.device)
                    if cd.get("parent_head_state") is not None:
                        st.parent_head_state = {k: v.to(self.device) for k, v in cd["parent_head_state"].items()}
                    if cd.get("local_head_state") is not None:
                        st.local_head_state = {k: v.to(self.device) for k, v in cd["local_head_state"].items()}
                    st.participation_count = cd.get("participation_count", 0)
                    st.is_confirmed_malicious = cd.get("is_confirmed_malicious", False)
                    st.ensemble_alpha = cd.get("ensemble_alpha", [0.333, 0.333, 0.334])
                    st.r_skew = cd.get("r_skew", 0.5)
                    st.head_losses = cd.get("head_losses", {})
                    if cd.get("active_mask") is not None:
                        st.active_mask = cd["active_mask"]
                    if cd.get("control_variate") is not None:
                        st.control_variate = cd["control_variate"].to(self.device)
            self.metrics.history = list(ckpt.get("metrics_history", []))
            if ckpt.get("client_to_head") and hasattr(self.topology, "client_to_head"):
                self.topology.client_to_head = {int(k): int(v) for k, v in ckpt["client_to_head"].items()}
            if "cluster_heads_state" in ckpt and hasattr(self, "cluster_heads_state"):
                for hid, w in ckpt["cluster_heads_state"].items():
                    hid_int = int(hid)
                    if hid_int in self.cluster_heads_state:
                        self.cluster_heads_state[hid_int].weights = w.to(self.device)
            if "last_sampled_round" in ckpt and hasattr(self, "last_sampled_round"):
                self.last_sampled_round = {int(k): int(v) for k, v in ckpt["last_sampled_round"].items()}
            if "has_initial_clustered" in ckpt and hasattr(self, "has_initial_clustered"):
                self.has_initial_clustered = bool(ckpt["has_initial_clustered"])
            if "all_client_deltas" in ckpt and hasattr(self, "all_client_deltas"):
                self.all_client_deltas = {int(k): v.to(self.device) for k, v in ckpt["all_client_deltas"].items()}
            print(f"⚡ [Resume] Restored mid-task checkpoint for '{self.config.experiment_name}' at Round {completed_round}/{self.config.num_rounds}")
            return completed_round
        except Exception as e:
            print(f"[warn] Failed to load round checkpoint ({e}); starting from Round 1.")
            return 0

    def run(self):
        print(f"Starting simulation: {self.config.experiment_name} | Topo: {self.config.topology.type}")
        start_round = self.load_round_checkpoint() + 1
        self._emit_heartbeat(round_num=start_round - 1, status="starting")
        for round_num in range(start_round, self.config.num_rounds + 1):
            self.run_round(round_num)
            self.save_round_checkpoint(round_num)
            self._emit_heartbeat(round_num=round_num, status="round_completed")
            print(f"Round {round_num}/{self.config.num_rounds} completed.")

        self.save_metrics()
        self._emit_heartbeat(round_num=self.config.num_rounds, status="finished")
        ckpt_path = self._checkpoint_path()
        if os.path.exists(ckpt_path):
            try:
                os.remove(ckpt_path)
            except OSError:
                pass

    def _select_participants(self) -> List[int]:
        num_total = self.config.clients.num_clients
        holdout = getattr(self, "holdout_clients", set())
        eligible = [c for c in range(num_total) if c not in holdout]
        if not eligible:
            eligible = list(range(num_total))
        fraction = float(getattr(self.config.clients, "participation_fraction", 1.0))
        if fraction < 1.0 and len(eligible) > 1:
            k = max(1, int(round(fraction * len(eligible))))
            return sorted(self.rng.choice(eligible, size=k, replace=False).tolist())
        return eligible

    def _compute_holdout_metrics(self, per_client_open: Dict[int, float]) -> Dict[str, float]:
        holdout = getattr(self, "holdout_clients", set())
        if not holdout or not per_client_open:
            return {}
        cold = [float(v) for cid, v in per_client_open.items() if cid in holdout]
        seen = [float(v) for cid, v in per_client_open.items() if cid not in holdout]
        out: Dict[str, float] = {}
        if cold:
            out["cold_start_open_acc"] = round(float(np.mean(cold)), 4)
        if seen:
            out["seen_clients_open_acc"] = round(float(np.mean(seen)), 4)
        return out

    def should_evaluate(self, round_num: int) -> bool:
        """True on every eval_interval-th round and always on the final round."""
        interval = max(1, getattr(self.config, "eval_interval", 1))
        return round_num == self.config.num_rounds or round_num % interval == 0
    @abstractmethod
    def run_round(self, round_num: int):
        pass
        
    def evaluate_model(self, weights: torch.Tensor):
        is_ensemble = getattr(self.config.clients, "use_ensemble", False) or getattr(self.config.clients, "hierarchical_ensemble", False)
        compute_mode = getattr(self.config.clients, "compute_optimization_mode", "shared_backbone")
        if is_ensemble and compute_mode == "shared_backbone":
            model = self.updater.multihead_model
        else:
            model = self.updater.global_model

        vector_to_model(weights.to(self.device), model)
        model.eval()
        
        criterion = torch.nn.CrossEntropyLoss(reduction='sum')
        total_correct = 0
        total_samples = 0
        total_loss = 0.0

        ds_len = len(self.test_dataset) if hasattr(self.test_dataset, "__len__") else 1024
        test_batch_size = min(max(ds_len, 1), 1024)
        test_loader = get_fast_dataloader(self.test_dataset, batch_size=test_batch_size, shuffle=False)
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                predicted = outputs.argmax(dim=1)
                total_samples += labels.size(0)
                total_correct += (predicted == labels).sum().item()

        acc = (100 * total_correct / total_samples) if total_samples > 0 else 0.0
        avg_loss = (total_loss / total_samples) if total_samples > 0 else 0.0
        return acc, avg_loss

    def _fedbabu_deployment_heads(self):
        """Canonical FedBABU deployment stage (Oh et al., ICLR 2022): the head
        is trained on each client's local data after federated training ends
        (body frozen). Returns {cid: head_state_dict} for evaluation."""
        pers_method = getattr(self.config.clients, "personalization_method", "none")
        if pers_method != "fedbabu":
            return {}
        local_model = self.updater.local_model
        head_module = local_model.fc2 if hasattr(local_model, "fc2") else local_model.classifier
        babu_epochs = int(getattr(self.config.clients, "babu_finetune_epochs", 0))
        steps = int(getattr(self.config.clients, "babu_finetune_steps", 100))
        eval_round = getattr(self, "_current_eval_round", None)
        lr = self.get_current_lr(eval_round) if eval_round is not None else self.config.clients.local_lr
        use_foreach = self.device.type in ("cuda", "cpu")
        heads = {}
        holdout = getattr(self, "holdout_clients", set())
        for client_id in range(self.config.clients.num_clients):
            if client_id in holdout:
                continue
            state = self.clients_state[client_id]
            base_w = self.server_weights
            if getattr(state, "is_byzantine", False) or base_w is None:
                continue
            vector_to_model(base_w.to(self.device), local_model)
            if getattr(state, "local_head_state", None) is not None:
                head_module.load_state_dict(state.local_head_state)
            for name, p in local_model.named_parameters():
                p.requires_grad_(name.startswith(("fc2", "classifier")))
            head_params = [p for n, p in local_model.named_parameters() if n.startswith(("fc2", "classifier"))]
            optimizer = torch.optim.SGD(
                head_params, lr=lr, momentum=0.9, nesterov=True, weight_decay=1e-4, foreach=use_foreach
            )
            train_ds = self.client_train_datasets.get(client_id)
            if train_ds is None or len(train_ds) == 0:
                continue
            bs = min(getattr(self.config.clients, "local_batch_size", 32), len(train_ds))
            loader = get_fast_dataloader(train_ds, batch_size=bs, shuffle=True, drop_last=(len(train_ds) > bs))
            local_model.train()
            for m in local_model.modules():
                if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                    m.eval()
            if babu_epochs > 0:
                for _ in range(babu_epochs):
                    for images, labels in loader:
                        if images.device != self.device:
                            images, labels = images.to(self.device), labels.to(self.device)
                        optimizer.zero_grad(set_to_none=True)
                        loss = torch.nn.CrossEntropyLoss()(local_model(images), labels)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(head_params, max_norm=1.0)
                        optimizer.step()
            else:
                done = 0
                while done < steps:
                    for images, labels in loader:
                        if images.device != self.device:
                            images, labels = images.to(self.device), labels.to(self.device)
                        optimizer.zero_grad(set_to_none=True)
                        loss = torch.nn.CrossEntropyLoss()(local_model(images), labels)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(head_params, max_norm=1.0)
                        optimizer.step()
                        done += 1
                        if done >= steps:
                            break
            heads[client_id] = {k: v.detach().clone() for k, v in head_module.state_dict().items()}
        local_model.train()
        for p in local_model.parameters():
            p.requires_grad_(True)
        return heads

    def _fedavg_ft_deployment_weights(self):
        """FedAvg-FT deployment stage: fine-tune a local copy of server_weights per client."""
        pers_method = getattr(self.config.clients, "personalization_method", "none")
        if pers_method != "fedavg_ft":
            return {}
        local_model = self.updater.local_model
        ft_epochs = int(getattr(self.config.clients, "ft_epochs", self.config.clients.local_steps))
        eval_round = getattr(self, "_current_eval_round", None)
        lr = self.get_current_lr(eval_round) if eval_round is not None else self.config.clients.local_lr
        use_foreach = self.device.type in ("cuda", "cpu")
        criterion = torch.nn.CrossEntropyLoss()
        ft_weights = {}
        holdout = getattr(self, "holdout_clients", set())
        for client_id in range(self.config.clients.num_clients):
            if client_id in holdout:
                continue
            state = self.clients_state[client_id]
            if getattr(state, "is_byzantine", False):
                continue
            vector_to_model(self.server_weights.to(self.device), local_model)
            for p in local_model.parameters():
                p.requires_grad_(True)
            train_ds = self.client_train_datasets.get(client_id)
            if train_ds is None or len(train_ds) == 0:
                ft_weights[client_id] = self.server_weights.detach().clone()
                continue
            bs = min(getattr(self.config.clients, "local_batch_size", 32), len(train_ds))
            loader = get_fast_dataloader(train_ds, batch_size=bs, shuffle=True, drop_last=(len(train_ds) > bs))
            local_model.train()
            optimizer = torch.optim.SGD(
                local_model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=1e-4, foreach=use_foreach
            )
            for _ in range(ft_epochs):
                for images, labels in loader:
                    if images.device != self.device:
                        images, labels = images.to(self.device), labels.to(self.device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(local_model(images), labels)
                    loss.backward()
                    self.updater._maybe_clip_grads(local_model)
                    optimizer.step()
            ft_weights[client_id] = model_to_vector(local_model).detach().clone()
        return ft_weights

    def evaluate_ensemble(self):
        use_ensemble = getattr(self.config.clients, "use_ensemble", False)
        pers_method = getattr(self.config.clients, "personalization_method", "none")
        if not use_ensemble and pers_method == "none":
            return 0.0, 0.0
        alpha = getattr(self.config.clients, "ensemble_alpha", 0.5)
        babu_heads = self._fedbabu_deployment_heads() if pers_method == "fedbabu" else {}
        ft_weights = self._fedavg_ft_deployment_weights() if pers_method == "fedavg_ft" else {}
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

        global_model = self.updater.global_model
        local_model = self.updater.local_model
        global_model.eval()
        local_model.eval()
        vector_to_model(self.server_weights.to(self.device), global_model)
        fedrod_g_head = None
        fedrod_p_head = None
        if pers_method == "fedrod":
            fedrod_g_head = global_model.fc2 if hasattr(global_model, "fc2") else global_model.classifier
            fedrod_p_head = self.updater.fedrod_p_head
            fedrod_p_head.eval()

        if hasattr(self.test_dataset, "images") and hasattr(self.test_dataset, "labels"):
            images_all = self.test_dataset.images
            labels_all = self.test_dataset.labels
            features_global_all = None
            with torch.no_grad():
                if pers_method == "fedrod":
                    feat_chunks = []
                    for chunk_start in range(0, len(images_all), 1024):
                        feat_chunks.append(global_model.extract_features(images_all[chunk_start:chunk_start + 1024]))
                    features_global_all = torch.cat(feat_chunks, dim=0)
                    logits_global_all = fedrod_g_head(features_global_all)
                elif len(images_all) > 1024:
                    logits_chunks = []
                    for chunk_start in range(0, len(images_all), 1024):
                        logits_chunks.append(global_model(images_all[chunk_start:chunk_start + 1024]))
                    logits_global_all = torch.cat(logits_chunks, dim=0)
                else:
                    logits_global_all = global_model(images_all)
                for client_id in range(self.config.clients.num_clients):
                    state = self.clients_state[client_id]
                    if getattr(state, "is_byzantine", False):
                        continue
                    if pers_method not in ("fedavg_ft", "fedbabu", "fedrod", "ditto", "fedrep", "fedper", "apfl", "fedala") and getattr(state, "local_weights", None) is None:
                        continue
                    idxs = self.client_test_indices_t.get(client_id, None)
                    if idxs is None or len(idxs) == 0:
                        continue

                    c_correct, c_closed_correct, c_total = 0, 0, 0
                    c_images = images_all[idxs]
                    c_labels = labels_all[idxs]
                    logits_global = logits_global_all[idxs]

                    if pers_method == "fedrod":
                        if getattr(state, "local_head_state", None) is not None:
                            fedrod_p_head.load_state_dict(state.local_head_state)
                            fedrod_p_head.eval()
                            logits_ensemble = logits_global + fedrod_p_head(features_global_all[idxs])
                        else:
                            logits_ensemble = logits_global
                    else:
                        if pers_method == "fedavg_ft":
                            w_eval = ft_weights.get(client_id, self.server_weights)
                        elif pers_method == "fedbabu" or getattr(state, "local_weights", None) is None:
                            w_eval = self.server_weights
                        else:
                            w_eval = state.local_weights
                        vector_to_model(w_eval.to(self.device), local_model)
                        if client_id in babu_heads:
                            head_module = local_model.fc2 if hasattr(local_model, "fc2") else local_model.classifier
                            head_module.load_state_dict(babu_heads[client_id])
                        local_model.eval()
                        logits_local = local_model(c_images)

                        if pers_method in ("ditto", "fedala", "fedrep", "fedper", "fedbabu", "fedavg_ft"):
                            logits_ensemble = logits_local
                        elif pers_method == "apfl":
                            apfl_a = getattr(state, "apfl_alpha", 0.5)
                            logits_ensemble = apfl_a * logits_local + (1.0 - apfl_a) * logits_global
                        else:
                            logits_ensemble = alpha * logits_local + (1.0 - alpha) * logits_global

                    loss = criterion(logits_ensemble, c_labels)
                    total_loss += loss.item()
                    predicted = logits_ensemble.argmax(dim=1)
                    c_mask = self._get_client_active_mask(client_id).to(logits_ensemble.device).unsqueeze(0)
                    closed_pred = logits_ensemble.masked_fill(~c_mask, -1e4).argmax(dim=1)
                    hits = (predicted == c_labels).sum().item()
                    hits_closed = (closed_pred == c_labels).sum().item()
                    total_samples += c_labels.size(0)
                    total_correct += hits
                    total_closed_correct += hits_closed
                    c_correct += hits
                    c_closed_correct += hits_closed
                    c_total += c_labels.size(0)
                    if c_total > 0:
                        per_client_stats[client_id] = (c_correct / c_total) * 100.0
                        per_client_open[client_id] = per_client_stats[client_id]
                        per_client_closed[client_id] = (c_closed_correct / c_total) * 100.0
        else:
            from src.data.dataset import get_fast_dataloader
            for client_id in range(self.config.clients.num_clients):
                state = self.clients_state[client_id]
                if getattr(state, "is_byzantine", False):
                    continue
                if pers_method not in ("fedavg_ft", "fedbabu", "fedrod", "ditto", "fedrep", "fedper", "apfl", "fedala") and getattr(state, "local_weights", None) is None:
                    continue
                client_test_ds = self.client_test_datasets[client_id]
                if len(client_test_ds) == 0:
                    continue
                c_correct, c_closed_correct, c_total = 0, 0, 0
                c_mask = self._get_client_active_mask(client_id).to(self.device).unsqueeze(0)
                test_loader = get_fast_dataloader(client_test_ds, batch_size=min(len(client_test_ds), 1024), shuffle=False)
                if pers_method == "fedrod" and getattr(state, "local_head_state", None) is not None:
                    fedrod_p_head.load_state_dict(state.local_head_state)
                    fedrod_p_head.eval()
                elif pers_method != "fedrod":
                    if pers_method == "fedavg_ft":
                        w_eval = ft_weights.get(client_id, self.server_weights)
                    elif pers_method == "fedbabu" or getattr(state, "local_weights", None) is None:
                        w_eval = self.server_weights
                    else:
                        w_eval = state.local_weights
                    vector_to_model(w_eval.to(self.device), local_model)
                    if client_id in babu_heads:
                        head_module = local_model.fc2 if hasattr(local_model, "fc2") else local_model.classifier
                        head_module.load_state_dict(babu_heads[client_id])
                    local_model.eval()
                with torch.no_grad():
                    for images, labels in test_loader:
                        images, labels = images.to(self.device), labels.to(self.device)
                        if pers_method == "fedrod":
                            feats = global_model.extract_features(images)
                            logits_global = fedrod_g_head(feats)
                            if getattr(state, "local_head_state", None) is not None:
                                logits_ensemble = logits_global + fedrod_p_head(feats)
                            else:
                                logits_ensemble = logits_global
                        else:
                            logits_global = global_model(images)
                            logits_local = local_model(images)

                            if pers_method in ("ditto", "fedala", "fedrep", "fedper", "fedbabu", "fedavg_ft"):
                                logits_ensemble = logits_local
                            elif pers_method == "apfl":
                                apfl_a = getattr(state, "apfl_alpha", 0.5)
                                logits_ensemble = apfl_a * logits_local + (1.0 - apfl_a) * logits_global
                            else:
                                logits_ensemble = alpha * logits_local + (1.0 - alpha) * logits_global

                        loss = criterion(logits_ensemble, labels)
                        total_loss += loss.item()
                        predicted = logits_ensemble.argmax(dim=1)
                        closed_pred = logits_ensemble.masked_fill(~c_mask, -1e4).argmax(dim=1)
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

        if total_samples == 0:
            return 0.0, 0.0

        self._last_per_client_accuracy = per_client_stats
        self._last_per_client_open_accuracy = per_client_open
        self._last_per_client_closed_accuracy = per_client_closed
        acc = 100 * total_correct / total_samples
        self._last_open_acc = float(acc)
        self._last_closed_acc = float(100.0 * total_closed_correct / total_samples)
        avg_loss = total_loss / total_samples
        return acc, avg_loss

    def save_metrics(self):
        out_dir = self.config.ensure_output_dir()
        
        # Save JSON
        json_path = os.path.join(out_dir, "metrics.json")
        with open(json_path, "w", encoding='utf-8') as f:
            json.dump(self.metrics.get_history(), f, indent=4)
            
        # Save CSV
        try:
            import pandas as pd
            csv_path = os.path.join(out_dir, "metrics.csv")
            df = pd.DataFrame(self.metrics.get_history())
            df.to_csv(csv_path, index=False)
            print(f"Metrics saved to {json_path} and {csv_path}")
        except ImportError:
            print(f"Metrics saved to {json_path} (Skipped CSV, pandas not installed)")
