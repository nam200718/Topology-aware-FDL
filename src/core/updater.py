import copy
import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ClientConfig
from src.core.interfaces import ClientState
from src.core.model import (
    SimpleCNN,
    MultiHeadSimpleCNN,
    ResNet9,
    MultiHeadResNet9,
    model_to_vector,
    vector_to_model,
)
from src.core.loss import (
    compute_binomial_loss_weights,
    compute_hill_number_r_skew,
    compute_dynamic_binomial_loss_weights,
)
from src.data.dataset import get_fast_dataloader


def _kl_div(log_p, target):
    """DirectML GPU native KL divergence distillation loss -(target * log_p).sum(dim=1).mean()."""
    return -(target * log_p).sum(dim=1).mean()


def solve_exact_nll_simplex(
    Ln: torch.Tensor,
    Pn: torch.Tensor,
    Rn: torch.Tensor,
    Y: torch.Tensor,
    active_mask_row=None,
    parent_on: bool = True,
    prior: torch.Tensor = None,
    steps: int = 8,
) -> torch.Tensor:
    """Parameter-free convex 2D/1D NLL (or MAP-KL) simplex solve on standardized logits."""
    dev = Ln.device
    if Y.numel() == 0:
        return torch.tensor([1.0 / 3, 1.0 / 3, 1.0 / 3], device=dev) if parent_on \
            else torch.tensor([0.5, 0.0, 0.5], device=dev)
    L_d, P_d, R_d = Ln.detach(), Pn.detach(), Rn.detach()
    Y_l = Y.long()

    def _mask_z(z):
        return z.masked_fill(~active_mask_row, -1e9) if active_mask_row is not None else z

    def _bma_fallback():
        with torch.no_grad():
            scores = -torch.stack([
                F.cross_entropy(_mask_z(L_d), Y_l),
                F.cross_entropy(_mask_z(P_d), Y_l),
                F.cross_entropy(_mask_z(R_d), Y_l),
            ])
            if not parent_on:
                scores[1] = -1e4
            w = F.softmax(scores, dim=0)
            if torch.isfinite(w).all():
                return w
            return torch.tensor([1.0 / 3, 1.0 / 3, 1.0 / 3], device=dev) if parent_on \
                else torch.tensor([0.5, 0.0, 0.5], device=dev)

    if active_mask_row is not None and int(active_mask_row.sum().item()) <= 1:
        return _bma_fallback()

    with torch.no_grad():
        if active_mask_row is not None:
            mask_1d = active_mask_row.reshape(-1).bool()
            act_idx = mask_1d.nonzero(as_tuple=True)[0]
            if act_idx.numel() <= 1:
                return _bma_fallback()
            remap = torch.full((L_d.shape[1],), -1, dtype=torch.long, device=dev)
            remap[act_idx] = torch.arange(act_idx.numel(), device=dev)
            y_sub = remap[Y_l]
            valid = y_sub >= 0
            if not valid.any():
                # Guard against label-flip Byzantine samples all landing outside active_mask_row
                y_sub = Y_l
                Z = torch.stack([L_d, P_d, R_d], dim=0) if parent_on else torch.stack([L_d, R_d], dim=0)
            else:
                if not valid.all():
                    L_v, P_v, R_v = L_d[valid], P_d[valid], R_d[valid]
                    y_sub = y_sub[valid]
                else:
                    L_v, P_v, R_v = L_d, P_d, R_d
                Z = torch.stack([L_v[:, act_idx], P_v[:, act_idx], R_v[:, act_idx]], dim=0) if parent_on \
                    else torch.stack([L_v[:, act_idx], R_v[:, act_idx]], dim=0)
        else:
            y_sub = Y_l
            Z = torch.stack([L_d, P_d, R_d], dim=0) if parent_on else torch.stack([L_d, R_d], dim=0)

        M, n_s, c_s = Z.shape
        if n_s == 0:
            return _bma_fallback()

        Z_flat = Z.reshape(M, n_s * c_s)
        idx_n = torch.arange(n_s, device=dev)
        zy = Z[:, idx_n, y_sub]
        eye = torch.eye(M, device=dev, dtype=torch.float32)
        inv_n = 1.0 / float(n_s)

        if prior is not None:
            pi = (prior.to(dev, dtype=torch.float32) if parent_on
                  else torch.stack([prior[0], prior[2]]).to(dev, dtype=torch.float32))
            pi = pi.clamp(min=1e-6)
            pi = pi / pi.sum()
            log_pi = torch.log(pi)
            a = log_pi.clone()
        else:
            log_pi = None
            a = torch.zeros(M, device=dev, dtype=torch.float32)

        for _ in range(steps):
            w = F.softmax(a, dim=0)
            z = (w @ Z_flat).view(n_s, c_s)
            p = F.softmax(z, dim=1)
            ez = (Z * p.unsqueeze(0)).sum(dim=2)
            g_w = (ez - zy).mean(dim=1)
            zc = (Z - ez.unsqueeze(2)).reshape(M, n_s * c_s)
            H_w = ((zc * p.reshape(1, n_s * c_s)) @ zc.T) * inv_n
            J = torch.diag(w) - torch.outer(w, w)
            if log_pi is not None:
                # Exact softmax-reparameterized Hessian: J diag(1/w) J == J, J(log w - log pi) == J(a - log pi)
                g_a = J @ (g_w + a - log_pi)
                H_a = J @ H_w @ J + J + 1e-3 * eye
            else:
                g_a = J @ g_w
                H_a = J @ H_w @ J + 1e-3 * eye
            da = torch.linalg.solve(H_a, -g_a)
            da = da * torch.clamp(2.0 / (da.norm() + 1e-8), max=1.0)
            a = a + da

        w_sol = F.softmax(a, dim=0)
        w = w_sol if parent_on else torch.stack([w_sol[0], torch.zeros_like(w_sol[0]), w_sol[1]])

    if torch.isfinite(w).all() and (w >= 0).all() and abs(float(w.sum().item()) - 1.0) < 1e-3:
        return w
    return _bma_fallback()


class PyTorchLocalUpdater:
    def __init__(self, device="cpu", in_channels=1, model_name="simple_cnn", num_classes=10):
        self.device = torch.device(device)
        self.criterion = nn.CrossEntropyLoss()
        self.zero_loss = torch.tensor(0.0, device=self.device)
        self.model_name = model_name
        self.in_channels = in_channels
        self.num_classes = num_classes

        self._init_models(model_name, in_channels)

    def _init_models(self, model_name, in_channels):
        self.model_name = model_name
        self.in_channels = in_channels
        c = self.num_classes
        if model_name == "resnet9":
            self.global_model = ResNet9(in_channels=in_channels, num_classes=c).to(self.device)
            self.local_model = ResNet9(in_channels=in_channels, num_classes=c).to(self.device)
            self.parent_model = ResNet9(in_channels=in_channels, num_classes=c).to(self.device)
            self.multihead_model = MultiHeadResNet9(in_channels=in_channels, num_classes=c).to(self.device)
        elif model_name == "mobilenetv3":
            from src.core.model import MobileNetV3Small, MultiHeadMobileNetV3Small
            self.global_model = MobileNetV3Small(in_channels=in_channels, num_classes=c).to(self.device)
            self.local_model = MobileNetV3Small(in_channels=in_channels, num_classes=c).to(self.device)
            self.parent_model = MobileNetV3Small(in_channels=in_channels, num_classes=c).to(self.device)
            self.multihead_model = MultiHeadMobileNetV3Small(in_channels=in_channels, num_classes=c).to(self.device)
        else:
            self.global_model = SimpleCNN(in_channels=in_channels, num_classes=c).to(self.device)
            self.local_model = SimpleCNN(in_channels=in_channels, num_classes=c).to(self.device)
            self.parent_model = SimpleCNN(in_channels=in_channels, num_classes=c).to(self.device)
            self.multihead_model = MultiHeadSimpleCNN(in_channels=in_channels, num_classes=c).to(self.device)
        base_head = self.global_model.fc2 if hasattr(self.global_model, "fc2") else self.global_model.classifier
        self.fedrod_p_head = copy.deepcopy(base_head).to(self.device)

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _apply_byzantine_attack(self, state: ClientState, initial_weights: torch.Tensor) -> ClientState:
        is_byz = getattr(state, "is_byzantine", False)
        if is_byz:
            byz_type = getattr(state, "byzantine_type", "label_flip")

            def attack_tensor(w: torch.Tensor, init_w: torch.Tensor) -> torch.Tensor:
                if init_w is None or len(w) != len(init_w):
                    ref = w
                else:
                    ref = init_w
                delta = w - ref
                if byz_type == "sign_flip":
                    return ref - delta * 1.5
                elif byz_type == "gradient_ascent":
                    return ref - delta * 5.0
                elif byz_type == "random_noise":
                    return ref + torch.randn_like(ref) * 2.0
                return w

            if byz_type in ("sign_flip", "gradient_ascent", "random_noise"):
                state.weights = attack_tensor(state.weights, initial_weights)
                if state.parent_weights is not None:
                    state.parent_weights = attack_tensor(state.parent_weights, initial_weights)
                if state.local_weights is not None:
                    state.local_weights = attack_tensor(state.local_weights, initial_weights)
        return state

    def _make_loader(self, client_dataset, config: ClientConfig):
        batch_size = min(config.local_batch_size, len(client_dataset))
        drop_last = len(client_dataset) > batch_size
        return get_fast_dataloader(client_dataset, batch_size=batch_size, shuffle=True, drop_last=drop_last)

    def _use_foreach(self) -> bool:
        """Enable fused multi-tensor SGD on CUDA/CPU; disable only on DirectML/privateuseone."""
        return self.device.type in ("cuda", "cpu")

    def _maybe_clip_grads(self, model: nn.Module):
        """Clip exploding gradients symmetrically on MobileNetV3-Small."""
        if self.model_name == "mobilenetv3":
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

    def _apply_proximal_grad(self, params, anchor_params, strength: float):
        """Accumulate proximal L2 gradient `strength * (p - p_anchor)` in-place without vector concat."""
        if strength <= 0.0:
            return
        with torch.no_grad():
            grads, ps, ans = [], [], []
            for p, ap in zip(params, anchor_params):
                if p.grad is not None:
                    grads.append(p.grad)
                    ps.append(p.data)
                    ans.append(ap)
            if not grads:
                return
            if self._use_foreach() and hasattr(torch, "_foreach_sub") and hasattr(torch, "_foreach_add_"):
                diffs = torch._foreach_sub(ps, ans)
                torch._foreach_add_(grads, diffs, alpha=strength)
            else:
                for g, p_d, ap_d in zip(grads, ps, ans):
                    g.add_(p_d - ap_d, alpha=strength)

    def _compute_label_stats(self, client_dataset, num_classes: int):
        """Shannon label-entropy ratio R_skew plus active-class mask / counts.

        Returns defaults (r_skew=0.5, all classes active) when label metadata
        is unavailable (e.g. plain TensorDataset).
        """
        r_skew = 0.5
        active_mask = torch.ones(num_classes, dtype=torch.bool, device=self.device)
        class_counts = torch.ones(num_classes, dtype=torch.float32, device=self.device)
        try:
            if hasattr(client_dataset, "labels") and len(client_dataset) > 0:
                l_tensor = client_dataset.labels
                if not isinstance(l_tensor, torch.Tensor):
                    l_tensor = torch.tensor(l_tensor)
                l_tensor = l_tensor.to(self.device)

                # Active-class statistics restricted to valid class indices
                active_mask = torch.zeros(num_classes, dtype=torch.bool, device=self.device)
                class_counts = torch.zeros(num_classes, dtype=torch.float32, device=self.device)
                valid_idx = l_tensor < num_classes
                u_cls, c_counts = torch.unique(l_tensor[valid_idx], return_counts=True)
                active_mask[u_cls.long()] = True
                class_counts[u_cls.long()] = c_counts.float()

                # Parameter-Free Hill-number Order-1 Perplexity Skew Ratio: R_skew = (exp(H) - 1) / (C_eff - 1)
                total = class_counts.sum()
                if total > 0:
                    probs = class_counts / total
                    r_skew = compute_hill_number_r_skew(probs, num_classes, num_samples=int(total.item()))
                else:
                    r_skew = 0.5
        except Exception:
            r_skew = 0.5
            active_mask = torch.ones(num_classes, dtype=torch.bool, device=self.device)
            class_counts = torch.ones(num_classes, dtype=torch.float32, device=self.device)
        return r_skew, active_mask, class_counts

    def _alloc_steps_piecewise(self, r_skew: float, total_budget: int):
        """Legacy piecewise head-epoch budgets on R_skew thresholds.

        Kept selectable via clients.head_training_schedule="piecewise" for the
        paper's ablation tables. Superseded by the binomial partition-of-unity.
        """
        rem = max(0, total_budget - 3)
        if r_skew >= 0.85:  # Uniform/IID regime: complete Root head routing (closes IID generalization gap)
            e_root, e_parent, e_local = total_budget, 0, 0
        elif r_skew > 0.7:  # Mild Non-IID: prioritize Root & Parent heads
            e_root = 1 + round(rem * 0.6)
            e_parent = 1 + round(rem * 0.3)
            e_local = 1 + round(rem * 0.1)
        elif r_skew < 0.3:  # Severe / Extreme Non-IID: prioritize Local & Parent heads
            e_local = 1 + round(rem * 0.6)
            e_parent = 1 + round(rem * 0.3)
            e_root = 1 + round(rem * 0.1)
        else:  # Moderate Non-IID: balanced budget
            e_root = 1 + round(rem * 0.34)
            e_parent = 1 + round(rem * 0.33)
            e_local = 1 + round(rem * 0.33)
        return e_root, e_parent, e_local

    def _alloc_steps_binomial(self, r_skew: float, total_budget: int, anchor_min: float = None, num_classes: int = 10, local_classes: int = 2, num_clusters: int = 3, enable_parent_head: bool = True):
        """Continuous dynamic binomial partition-of-unity loss weighting.

        lambda_r = a_i + (1-a_i)R^2, lambda_p = 2R(1-R), lambda_l = (1-R)^2,
        normalized so sum(lambda) == 1 for every R (constant total loss scale);
        a_i is dynamically computed from local class coverage and cluster count.
        """
        if anchor_min is not None and anchor_min > 0:
            _, _, _, alpha_r, alpha_p, alpha_l = compute_binomial_loss_weights(
                r_skew, anchor_min=anchor_min, enable_parent_head=enable_parent_head)
        else:
            _, _, _, alpha_r, alpha_p, alpha_l = compute_dynamic_binomial_loss_weights(
                r_skew, num_classes=num_classes, local_classes=local_classes, num_clusters=num_clusters, enable_parent_head=enable_parent_head)
        return alpha_r, alpha_p, alpha_l

    def _flip_labels(self, labels, num_classes: int):
        return (num_classes - 1) - labels

    _HEAD_PARAM_PREFIXES = (
        "fc2_root", "fc2_parent", "fc2_local",
        "classifier_root", "classifier_parent", "classifier_local",
    )

    # Single-head model head prefixes (FedRep/FedPer/FedBABU path)
    _SINGLE_HEAD_PREFIXES = ("fc2", "classifier")

    def _freeze_single_head_backbone(self, model: nn.Module, frozen: bool):
        """Freeze/unfreeze everything except the single classification head
        (used by the FedRep/FedBABU stage schedules)."""
        for name, p in model.named_parameters():
            is_head = name.startswith(self._SINGLE_HEAD_PREFIXES)
            p.requires_grad_(is_head or not frozen)

    def _head_param_mask(self, model: nn.Module) -> torch.Tensor:
        """Boolean mask over model_to_vector ordering marking head coordinates.

        Must walk state_dict (params + buffers) because that is what
        model_to_vector serializes; parameter-only iteration shifts every
        offset after the first BatchNorm layer.
        """
        param_keys = {k for k, _ in model.named_parameters() if any(k.startswith(p) for p in self._SINGLE_HEAD_PREFIXES)}
        total = sum(v.numel() for v in model.state_dict().values())
        mask = torch.zeros(total, dtype=torch.bool, device=self.device)
        offset = 0
        for key, v in model.state_dict().items():
            n = v.numel()
            if key in param_keys:
                mask[offset:offset + n] = True
            offset += n
        return mask

    def _freeze_head_only(self, model: nn.Module):
        """Freeze the classification head, leaving the body trainable
        (canonical FedBABU body phase)."""
        for name, p in model.named_parameters():
            p.requires_grad_(not name.startswith(self._SINGLE_HEAD_PREFIXES))

    def _update_split_head(self, state, config, loader, epochs, local_lr, initial_weights, method: str):
        """FedRep / FedPer / FedBABU via a single-head model with body-only upload.

        All three keep a persistent private classification head and aggregate
        only representation coordinates (head coords zeroed pre-aggregation).
        Schedules differ:
          fedrep : fedrep_head_epochs head-only epochs (frozen body), then joint
                   epochs (total passes == local_steps for compute parity)
          fedper : all-epoch joint training (private head, body-only upload)
          fedbabu: canonical Oh et al. (ICLR 2022) -- head stays frozen at its
                   random init during ALL federated rounds (body-only gradients);
                   the head is trained exclusively at deployment/eval time.
        """
        model = self.global_model
        vector_to_model(state.weights.to(self.device), model)

        # Head handling:
        #   FedRep/FedPer: restore the persistent private head from the
        #     previous round before training.
        #   FedBABU (canonical): the head remains at the client's original
        #     random initialization forever -- it is snapshotted once and
        #     re-restored every round so body-only broadcasts cannot clobber
        #     it; it is only trained at deployment time.
        if method == "fedbabu":
            head_module = model.fc2 if hasattr(model, "fc2") else model.classifier
            if getattr(state, "local_head_state", None) is None:
                state.local_head_state = {k: v.clone()
                                          for k, v in head_module.state_dict().items()}
            head_module.load_state_dict(state.local_head_state)
        elif getattr(state, "local_head_state", None) is not None:
            head_module = model.fc2 if hasattr(model, "fc2") else model.classifier
            head_module.load_state_dict(state.local_head_state)

        num_classes = c = self.num_classes
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=local_lr, momentum=0.9, nesterov=True, weight_decay=1e-4, foreach=self._use_foreach())

        head_module_name = "fc2" if hasattr(model, "fc2") else "classifier"
        is_byz = getattr(state, "is_byzantine", False)
        byz_type = getattr(state, "byzantine_type", "label_flip")

        if method == "fedrep":
            e_head = max(1, min(getattr(config, "fedrep_head_epochs", 1), epochs))
            # Cold-start guard: a head-only phase over a frozen, unadapted
            # backbone saturates the classifier before any signal arrives
            # (observed as weight explosion past 1e6 and dead gradients).
            # Warm up jointly until a private head exists, then alternate.
            has_private_head = getattr(state, "local_head_state", None) is not None
            if has_private_head:
                schedule = ["head"] * e_head + ["joint"] * (epochs - e_head)
            else:
                schedule = ["joint"] * epochs
        elif method == "fedbabu":
            schedule = ["body"] * epochs
        else:  # fedper
            schedule = ["joint"] * epochs

        head_params = [p for n, p in model.named_parameters()
                       if n.startswith(self._SINGLE_HEAD_PREFIXES)]

        # Fairness control for FedHEP v3: FedRep receives the identical extra
        # cached-feature head epochs (+ optional logit adjustment) so that any gain
        # from them is not attributed to HEP.
        extra_head = int(getattr(config, "cached_head_epochs", 0))
        la_tau = float(getattr(config, "head_logit_adjust_tau", 0.0))
        if method == "fedrep" and has_private_head and (extra_head > 0 or la_tau > 0.0) and hasattr(loader, "labels"):
            head = getattr(model, head_module_name)
            self._freeze_single_head_backbone(model, frozen=True)
            H, Y = self._cache_features(model, loader, is_byz and byz_type == "label_flip", num_classes)
            adj = None
            if la_tau > 0.0:
                counts = torch.bincount(Y, minlength=num_classes).float()
                adj = la_tau * self._log_class_prior(counts).unsqueeze(0)
            self._train_head_on_cache(
                head, H, Y, optimizer, epochs=e_head + extra_head,
                batch_size=max(1, min(config.local_batch_size, H.shape[0])),
                logit_adjust=adj, grad_clip=1.0,
            )
            schedule = [p for p in schedule if p != "head"]
            self._freeze_single_head_backbone(model, frozen=False)
            model.train()

        for phase in schedule:
            head_only = (phase == "head")
            if method != "fedper":
                if phase == "body":
                    self._freeze_head_only(model)
                    for m in model.modules():
                        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                            m.train()
                else:
                    self._freeze_single_head_backbone(model, frozen=head_only)
                    # While the body is frozen, pause BatchNorm statistics: a
                    # drifting feature distribution under a stationary head drives
                    # the classifier into softmax saturation (observed as weight
                    # explosion to O(1e6+) and dead gradients).
                    for m in model.modules():
                        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                            m.eval() if head_only else m.train()
            for images, labels in loader:
                if images.device != self.device:
                    images, labels = images.to(self.device), labels.to(self.device)
                if is_byz and byz_type == "label_flip":
                    labels = self._flip_labels(labels, num_classes)
                optimizer.zero_grad(set_to_none=True)
                loss = self.criterion(model(images), labels)
                loss.backward()
                if head_only:
                    # Bound the cold-start head update; unclipped steps on
                    # frozen random features saturate the softmax immediately.
                    torch.nn.utils.clip_grad_norm_(head_params, max_norm=1.0)
                else:
                    self._maybe_clip_grads(model)
                optimizer.step()
        model.train()
        # Restore full trainability so frozen phases never leak into the next
        # client or round sharing this persistent model instance.
        for p in model.parameters():
            p.requires_grad_(True)

        full_vec = model_to_vector(model).detach()
        head_mask = self._head_param_mask(model)

        # Persist private head; upload body-only coordinates.
        # FedBABU keeps its head at the random initialization across rounds,
        # so there is no trained private-head state to persist.
        head_module = getattr(model, head_module_name)
        if method != "fedbabu":
            state.local_head_state = {k: v.clone() for k, v in head_module.state_dict().items()}
        state.local_weights = full_vec.clone()          # personalized eval model
        upload = full_vec.clone()
        upload[head_mask.to(upload.device)] = 0.0       # server never sees the head
        state.weights = upload

        return self._apply_byzantine_attack(state, initial_weights)

    def _freeze_backbone(self, model: nn.Module, frozen: bool, bn_eval: bool = True):
        """Freeze/unfreeze everything outside the three classification heads.

        While frozen and bn_eval=True, BatchNorm running statistics are paused
        (module eval) so the shared feature extractor cannot drift through buffer updates.
        """
        for name, p in model.named_parameters():
            is_head = name.startswith(self._HEAD_PARAM_PREFIXES)
            p.requires_grad_(is_head or not frozen)
        if frozen:
            if bn_eval:
                for m in model.modules():
                    if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                        m.eval()
        else:
            model.train()

    # ------------------------------------------------------------------
    # Dispatcher
    # ------------------------------------------------------------------

    def update(self, state: ClientState, client_dataset, config: ClientConfig, rng, current_lr: float = None):
        """
        Loads weight tensors into models, trains on client_dataset, and returns updated state weights.
        Supports:
        1. Algorithm Personalization: Ditto (proximal L2), APFL (blended prediction with learnable alpha).
        2. Ensemble Optimization: Shared-backbone, adaptive step allocation, root-anchored asymmetric distillation.
        3. Byzantine Attacks: Label Flip, Sign Flip, Gradient Ascent, Random Noise.
        """
        initial_weights = state.weights.clone()
        cfg_model_name = getattr(config, "model_name", "simple_cnn")
        if cfg_model_name != self.model_name:
            self._init_models(cfg_model_name, self.in_channels)

        local_lr = current_lr if current_lr is not None else config.local_lr

        if len(client_dataset) == 0:
            return state

        loader = self._make_loader(client_dataset, config)
        epochs = config.local_steps

        method = config.personalization_method
        if method == "ditto":
            return self._update_ditto(state, config, loader, epochs, local_lr, initial_weights)
        if method == "apfl":
            return self._update_apfl(state, config, loader, epochs, local_lr, initial_weights)
        if method == "fedala":
            return self._update_fedala(state, config, client_dataset, loader, epochs, local_lr, initial_weights)
        if method == "fedrs":
            return self._update_fedrs(state, client_dataset, config, loader, epochs, local_lr, initial_weights)
        if method == "fedrod":
            return self._update_fedrod(state, client_dataset, config, loader, epochs, local_lr, initial_weights)
        if method in ("fedrep", "fedper", "fedbabu"):
            return self._update_split_head(state, config, loader, epochs, local_lr, initial_weights, method)

        use_shared_backbone = (
            config.compute_optimization_mode == "shared_backbone"
            and (config.use_ensemble or config.hierarchical_ensemble)
        )
        if use_shared_backbone:
            return self._update_hep(state, client_dataset, config, loader, local_lr, initial_weights)

        return self._update_standard(state, config, loader, epochs, local_lr, initial_weights)

    # ------------------------------------------------------------------
    # Baseline: Ditto (Proximal Personalization)
    # ------------------------------------------------------------------

    def _update_ditto(self, state, config, loader, epochs, local_lr, initial_weights):
        global_model = self.global_model
        global_model.train()
        global_optimizer = torch.optim.SGD(global_model.parameters(), lr=local_lr, momentum=0.9, nesterov=True, weight_decay=1e-4, foreach=self._use_foreach())
        num_classes = self.num_classes

        # Step 1: Load broadcast weights using state-dict based approach (includes BN buffers)
        vector_to_model(state.weights.to(self.device), global_model)

        # Canonical Ditto (Li et al., ICML 2021): the proximal anchor of the
        # personalization objective is the RECEIVED global model w^t, not the
        # post-update one. Snapshot per-parameter anchors to avoid inner-loop concats.
        w_anchor_params = [p.detach().clone() for p in global_model.parameters()]

        is_byz = getattr(state, "is_byzantine", False)
        byz_type = getattr(state, "byzantine_type", "label_flip")

        # Standard FedAvg global model local training
        for epoch in range(epochs):
            for images, labels in loader:
                if images.device != self.device:
                    images, labels = images.to(self.device), labels.to(self.device)
                if is_byz and byz_type == "label_flip":
                    labels = self._flip_labels(labels, num_classes)
                global_optimizer.zero_grad(set_to_none=True)
                logits = global_model(images)
                loss = self.criterion(logits, labels)
                loss.backward()
                self._maybe_clip_grads(global_model)
                global_optimizer.step()

        updated_global_w = model_to_vector(global_model).detach()
        state.weights = updated_global_w

        # Step 2: Personalized model local fine-tuning with Ditto L2 penalty
        local_model = self.local_model
        if state.local_weights is not None and len(state.local_weights) == len(updated_global_w):
            vector_to_model(state.local_weights.to(self.device), local_model)
        else:
            vector_to_model(updated_global_w, local_model)

        local_model.train()
        local_optimizer = torch.optim.SGD(local_model.parameters(), lr=local_lr, momentum=0.9, nesterov=True, weight_decay=1e-4, foreach=self._use_foreach())
        ditto_lambda = config.ditto_lambda
        local_params_list = list(local_model.parameters())

        for epoch in range(epochs):
            for images, labels in loader:
                if images.device != self.device:
                    images, labels = images.to(self.device), labels.to(self.device)
                if is_byz and byz_type == "label_flip":
                    labels = self._flip_labels(labels, num_classes)
                local_optimizer.zero_grad(set_to_none=True)
                logits_p = local_model(images)
                loss_ce = self.criterion(logits_p, labels)
                loss_ce.backward()
                self._apply_proximal_grad(local_params_list, w_anchor_params, ditto_lambda)
                self._maybe_clip_grads(local_model)
                local_optimizer.step()

        state.local_weights = model_to_vector(local_model).detach()
        return self._apply_byzantine_attack(state, initial_weights)

    # ------------------------------------------------------------------
    # Baseline: APFL (Adaptive Blended Personalization)
    # ------------------------------------------------------------------

    def _apfl_alpha_step(self, alpha, logits_l, logits_g, logits_blend, local_lr):
        grad_alpha = torch.sum((logits_l - logits_g) * F.softmax(logits_blend, dim=1)).item()
        return max(0.01, min(0.99, alpha - local_lr * grad_alpha * 0.1))

    def _update_apfl(self, state, config, loader, epochs, local_lr, initial_weights):
        is_byz = getattr(state, "is_byzantine", False)
        byz_type = getattr(state, "byzantine_type", "label_flip")

        if config.compute_optimization_mode == "shared_backbone" and len(state.weights) == len(model_to_vector(self.multihead_model)):
            multi_model = self.multihead_model
            vector_to_model(state.weights.to(self.device), multi_model)
            if state.local_head_state is not None:
                multi_model.fc2_local.load_state_dict(state.local_head_state)

            num_classes = self.num_classes
            multi_model.train()
            optimizer = torch.optim.SGD(multi_model.parameters(), lr=local_lr, momentum=0.9, nesterov=True, weight_decay=1e-4, foreach=self._use_foreach())
            alpha = getattr(state, "apfl_alpha", config.apfl_alpha)

            for epoch in range(epochs):
                for images, labels in loader:
                    if images.device != self.device:
                        images, labels = images.to(self.device), labels.to(self.device)
                    if is_byz and byz_type == "label_flip":
                        labels = self._flip_labels(labels, num_classes)

                    optimizer.zero_grad(set_to_none=True)
                    logits_g, _, logits_l = multi_model(images, head="all")
                    logits_blend = alpha * logits_l + (1.0 - alpha) * logits_g.detach()

                    loss_g = self.criterion(logits_g, labels)
                    loss_blend = self.criterion(logits_blend, labels)
                    total_loss = loss_g + loss_blend
                    total_loss.backward()
                    self._maybe_clip_grads(multi_model)
                    optimizer.step()

                    with torch.no_grad():
                        alpha = self._apfl_alpha_step(alpha, logits_l, logits_g, logits_blend, local_lr)

            state.apfl_alpha = alpha
            state.weights = model_to_vector(multi_model).detach()
            state.local_head_state = {k: v.clone() for k, v in multi_model.fc2_local.state_dict().items()}
            state.local_weights = state.weights.clone()
            return self._apply_byzantine_attack(state, initial_weights)

        global_model = self.global_model
        local_model = self.local_model

        vector_to_model(state.weights.to(self.device), global_model)
        if state.local_weights is not None and len(state.local_weights) == len(state.weights):
            vector_to_model(state.local_weights.to(self.device), local_model)
        else:
            vector_to_model(state.weights.to(self.device), local_model)

        num_classes = self.num_classes
        global_model.train()
        local_model.train()

        global_opt = torch.optim.SGD(global_model.parameters(), lr=local_lr, momentum=0.9, nesterov=True, weight_decay=1e-4, foreach=self._use_foreach())
        local_opt = torch.optim.SGD(local_model.parameters(), lr=local_lr, momentum=0.9, nesterov=True, weight_decay=1e-4, foreach=self._use_foreach())

        alpha = getattr(state, "apfl_alpha", config.apfl_alpha)

        for epoch in range(epochs):
            for images, labels in loader:
                if images.device != self.device:
                    images, labels = images.to(self.device), labels.to(self.device)
                if is_byz and byz_type == "label_flip":
                    labels = self._flip_labels(labels, num_classes)

                logits_g = global_model(images)
                logits_l = local_model(images)
                logits_blend = alpha * logits_l + (1.0 - alpha) * logits_g.detach()

                loss_g = self.criterion(logits_g, labels)
                loss_blend = self.criterion(logits_blend, labels)

                # Decoupled global and local updates per Deng et al. (2020) Algorithm 1
                global_opt.zero_grad(set_to_none=True)
                loss_g.backward()
                self._maybe_clip_grads(global_model)
                global_opt.step()

                local_opt.zero_grad(set_to_none=True)
                loss_blend.backward()
                self._maybe_clip_grads(local_model)
                local_opt.step()

                # Gradient update for alpha
                with torch.no_grad():
                    alpha = self._apfl_alpha_step(alpha, logits_l, logits_g, logits_blend, local_lr)

        state.apfl_alpha = alpha
        state.weights = model_to_vector(global_model).detach()
        state.local_weights = model_to_vector(local_model).detach()
        return self._apply_byzantine_attack(state, initial_weights)

    # ------------------------------------------------------------------
    # Baseline: FedALA (Adaptive Local Aggregation)
    # ------------------------------------------------------------------

    def _ala_adaptive_local_aggregation(self, state, global_model, local_model,
                                        client_dataset, config):
        """Faithful port of the FedALA ALA module (Zhang et al., TPDS 2023;
        reference implementation TsingZ0/FedALA, system/utils/ALA.py).

        Learns element-wise weights omega in [0,1] interpolating between the
        client's previous local model and the received global model on the top
        `ala_layer_idx` parameter tensors (all lower layers are taken from the
        global model), by gradient descent on locally sampled data.
        Defaults mirror the official configuration: rand_percent=80,
        layer_idx=2, eta=1.0, threshold=0.1, num_pre_loss=10.
        """
        from src.data.dataset import ClientDataset

        device = self.device
        params_g = list(global_model.parameters())
        params = list(local_model.parameters())
        layer_idx = min(max(1, int(getattr(config, "ala_layer_idx", 2))), len(params))

        # Official guard: deactivate ALA at the first communication iteration
        # (received global == local).
        if float(torch.sum(params_g[0] - params[0]).item()) == 0.0:
            return

        eta = float(getattr(config, "ala_eta", 1.0))
        rand_percent = int(getattr(config, "ala_rand_percent", 80))
        threshold = float(getattr(config, "ala_threshold", 0.1))
        num_pre_loss = int(getattr(config, "ala_num_pre_loss", 10))

        n_total = len(client_dataset)
        if n_total < 2:
            return
        rand_num = min(n_total, max(2, int(rand_percent * n_total / 100)))
        gen = torch.Generator().manual_seed(100000 + int(state.client_id) * 7919)
        start = int(torch.randint(0, max(1, n_total - rand_num + 1), (1,), generator=gen).item())
        ala_dataset = ClientDataset(client_dataset, list(range(start, start + rand_num)))
        ala_loader = self._make_loader(ala_dataset, config)

        # Preserve all lower layers from the global model; only the top
        # `layer_idx` parameter tensors are adaptively aggregated.
        for param, param_g in zip(params[:-layer_idx], params_g[:-layer_idx]):
            param.data = param_g.data.clone()

        # Temp copy of the local model used only for weight learning.
        try:
            model_t = copy.deepcopy(local_model)
        except Exception:
            # Some accelerator backends (e.g. DirectML) do not support
            # deepcopying device tensors; roundtrip through CPU instead.
            local_model.to("cpu")
            model_t = copy.deepcopy(local_model)
            local_model.to(device)
            model_t.to(device)
        params_t = list(model_t.parameters())
        params_p = params[-layer_idx:]
        params_gp = params_g[-layer_idx:]
        params_tp = params_t[-layer_idx:]

        for param in params_t[:-layer_idx]:
            param.requires_grad = False

        # lr=0 optimizer: gradients are read manually to update omega.
        optimizer_t = torch.optim.SGD(params_tp, lr=0)

        weights = getattr(state, "ala_weights", None)
        if weights is None or len(weights) != len(params_p):
            weights = [torch.ones_like(p.data).to(device) for p in params_p]

        def interpolate():
            for param_t, param, param_g, w in zip(params_tp, params_p, params_gp, weights):
                param_t.data = param.data + (param_g.data - param.data) * w

        interpolate()

        losses = []
        cnt = 0
        max_epochs = int(getattr(config, "ala_max_epochs", 50))
        while True:
            for x, y in ala_loader:
                if x.device != device:
                    x, y = x.to(device), y.to(device)
                optimizer_t.zero_grad(set_to_none=True)
                output = model_t(x)
                loss_value = self.criterion(output, y)
                loss_value.backward()

                with torch.no_grad():
                    for param_t, param, param_g, w in zip(params_tp, params_p, params_gp, weights):
                        w.data = torch.clamp(
                            w - eta * (param_t.grad * (param_g.data - param.data)), 0, 1)
                    interpolate()

            losses.append(float(loss_value.item()))
            cnt += 1

            if not getattr(state, "ala_start_phase", True):
                break
            if cnt >= max_epochs:
                break
            if len(losses) > num_pre_loss and \
                    float(np.std(losses[-num_pre_loss:])) < threshold:
                break

        state.ala_start_phase = False
        state.ala_weights = [w.detach().clone() for w in weights]

        # Write the interpolated higher layers back as this round's local init.
        for param, param_t in zip(params_p, params_tp):
            param.data = param_t.data.clone()

    def _update_fedala(self, state, config, client_dataset, loader, epochs, local_lr, initial_weights):
        """FedALA baseline: ALA local initialization followed by standard
        local training; uploads the full model (FedAvg aggregation)."""
        is_byz = getattr(state, "is_byzantine", False)
        byz_type = getattr(state, "byzantine_type", "label_flip")

        global_model = self.global_model
        local_model = self.local_model

        vector_to_model(state.weights.to(self.device), global_model)
        if state.local_weights is not None and len(state.local_weights) == len(state.weights):
            vector_to_model(state.local_weights.to(self.device), local_model)
        else:
            vector_to_model(state.weights.to(self.device), local_model)

        self._ala_adaptive_local_aggregation(state, global_model, local_model,
                                             client_dataset, config)

        local_model.train()
        optimizer = torch.optim.SGD(local_model.parameters(), lr=local_lr,
                                    momentum=0.9, nesterov=True, weight_decay=1e-4,
                                    foreach=self._use_foreach())
        for epoch in range(epochs):
            for images, labels in loader:
                if images.device != self.device:
                    images, labels = images.to(self.device), labels.to(self.device)
                if is_byz and byz_type == "label_flip":
                    labels = self._flip_labels(labels, self.num_classes)
                optimizer.zero_grad(set_to_none=True)
                loss = self.criterion(local_model(images), labels)
                loss.backward()
                self._maybe_clip_grads(local_model)
                optimizer.step()

        updated_w = model_to_vector(local_model).detach()
        state.weights = updated_w.clone()
        state.local_weights = updated_w
        return self._apply_byzantine_attack(state, initial_weights)

    def _get_cached_label_stats(self, state, client_dataset, num_classes: int):
        cached = getattr(state, "_cached_label_stats", None)
        if cached is not None and cached[1].numel() == num_classes:
            r_skew, active_mask, class_counts, w_cls_cached = cached
            if active_mask.device != self.device:
                active_mask = active_mask.to(self.device)
                class_counts = class_counts.to(self.device)
                if w_cls_cached is not None:
                    w_cls_cached = w_cls_cached.to(self.device)
            return r_skew, active_mask, class_counts, w_cls_cached
        r_skew, active_mask, class_counts = self._compute_label_stats(client_dataset, num_classes)
        w_cls_cached = None
        if class_counts.sum() > 0:
            w_cls = 1.0 / (class_counts ** 0.5 + 1e-4)
            w_cls = w_cls * active_mask.float()
            w_cls_cached = w_cls / (w_cls[w_cls > 0].mean() + 1e-8)
        state._cached_label_stats = (r_skew, active_mask, class_counts, w_cls_cached)
        return r_skew, active_mask, class_counts, w_cls_cached

    def _update_fedrs(self, state, client_dataset, config, loader, epochs, local_lr, initial_weights):
        """FedRS (Li & Zhan, KDD 2021): Restricted Softmax scaling on unobserved classes."""
        global_model = self.global_model
        vector_to_model(state.weights.to(self.device), global_model)
        num_classes = self.num_classes
        global_model.train()
        optimizer = torch.optim.SGD(
            global_model.parameters(),
            lr=local_lr,
            momentum=0.9,
            nesterov=True,
            weight_decay=1e-4,
            foreach=self._use_foreach(),
        )

        _, active_mask, _, _ = self._get_cached_label_stats(state, client_dataset, num_classes)
        alpha_rs = float(getattr(config, "fedrs_alpha", 0.5))
        alpha_vec = torch.where(
            active_mask,
            torch.ones(num_classes, device=self.device, dtype=torch.float32),
            torch.full((num_classes,), alpha_rs, device=self.device, dtype=torch.float32),
        ).unsqueeze(0)

        is_byz = getattr(state, "is_byzantine", False)
        byz_type = getattr(state, "byzantine_type", "label_flip")

        for _ in range(epochs):
            for images, labels in loader:
                if images.device != self.device:
                    images, labels = images.to(self.device), labels.to(self.device)
                if is_byz and byz_type == "label_flip":
                    labels = self._flip_labels(labels, num_classes)
                optimizer.zero_grad(set_to_none=True)
                logits = global_model(images) * alpha_vec
                loss = self.criterion(logits, labels)
                loss.backward()
                self._maybe_clip_grads(global_model)
                optimizer.step()

        state.weights = model_to_vector(global_model).detach()
        return self._apply_byzantine_attack(state, initial_weights)

    @staticmethod
    def _zero_init_final_linear(head_module: nn.Module):
        last_linear = None
        if isinstance(head_module, nn.Linear):
            last_linear = head_module
        else:
            for mod in head_module.modules():
                if isinstance(mod, nn.Linear):
                    last_linear = mod
        if last_linear is not None:
            with torch.no_grad():
                last_linear.weight.zero_()
                if last_linear.bias is not None:
                    last_linear.bias.zero_()

    def _update_fedrod(self, state, client_dataset, config, loader, epochs, local_lr, initial_weights):
        """FedRoD (Chen & Chao, ICLR 2022): Generic head (Balanced Softmax, uploaded)
        + Personalized residual head (CE on detached features, kept private)."""
        global_model = self.global_model
        vector_to_model(state.weights.to(self.device), global_model)
        g_head = global_model.fc2 if hasattr(global_model, "fc2") else global_model.classifier
        p_head = self.fedrod_p_head

        if getattr(state, "local_head_state", None) is not None:
            p_head.load_state_dict(state.local_head_state)
        else:
            p_head.load_state_dict(g_head.state_dict())
            self._zero_init_final_linear(p_head)

        num_classes = self.num_classes
        _, _, class_counts, _ = self._get_cached_label_stats(state, client_dataset, num_classes)
        if (class_counts > 0).any():
            log_prior = torch.where(
                class_counts > 0,
                torch.log(class_counts.clamp(min=1.0)),
                torch.full_like(class_counts, -1e9),
            ).unsqueeze(0)
        else:
            log_prior = torch.zeros((1, num_classes), device=self.device, dtype=torch.float32)

        global_model.train()
        p_head.train()
        optimizer = torch.optim.SGD(
            list(global_model.parameters()) + list(p_head.parameters()),
            lr=local_lr,
            momentum=0.9,
            nesterov=True,
            weight_decay=1e-4,
            foreach=self._use_foreach(),
        )

        is_byz = getattr(state, "is_byzantine", False)
        byz_type = getattr(state, "byzantine_type", "label_flip")

        for _ in range(epochs):
            for images, labels in loader:
                if images.device != self.device:
                    images, labels = images.to(self.device), labels.to(self.device)
                if is_byz and byz_type == "label_flip":
                    labels = self._flip_labels(labels, num_classes)
                optimizer.zero_grad(set_to_none=True)
                h = global_model.extract_features(images)
                z_g = g_head(h)
                loss_g = F.cross_entropy(z_g + log_prior, labels)
                z_p = p_head(h.detach())
                loss_p = F.cross_entropy(z_g.detach() + z_p, labels)
                (loss_g + loss_p).backward()
                self._maybe_clip_grads(global_model)
                optimizer.step()

        state.local_head_state = {k: v.detach().clone() for k, v in p_head.state_dict().items()}
        updated_w = model_to_vector(global_model).detach()
        state.weights = updated_w
        state.local_weights = updated_w.clone()
        return self._apply_byzantine_attack(state, initial_weights)

    # ------------------------------------------------------------------
    # HEP: Shared Backbone Multi-Head Optimization (Hierarchical Ensemble)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # FedHEP v3 helpers (cached-feature head training, logit adjustment,
    # private-head upload exclusion). All are hardware-agnostic: they change
    # what is computed, not how it is executed.
    # ------------------------------------------------------------------

    @staticmethod
    def _log_class_prior(class_counts: torch.Tensor) -> torch.Tensor:
        """Smoothed log class prior used for logit adjustment (Menon et al., 2021)."""
        c = class_counts.float()
        return torch.log((c + 1.0) / (c.sum() + c.numel()))

    def _cache_features(self, model, loader, flip_labels: bool, num_classes: int, bn_eval: bool = True):
        """One no-grad pass over local data -> (features, labels)."""
        was_training = model.training
        if bn_eval:
            model.eval()
        feats, labs = [], []
        with torch.no_grad():
            for images, labels in loader:
                if images.size(0) <= 1 and not bn_eval:
                    continue
                if images.device != self.device:
                    images, labels = images.to(self.device), labels.to(self.device)
                if flip_labels:
                    labels = self._flip_labels(labels, num_classes)
                feats.append(model.extract_features(images))
                labs.append(labels)
            if not feats:
                model.eval()
                for images, labels in loader:
                    if images.size(0) == 0:
                        continue
                    if images.device != self.device:
                        images, labels = images.to(self.device), labels.to(self.device)
                    if flip_labels:
                        labels = self._flip_labels(labels, num_classes)
                    feats.append(model.extract_features(images))
                    labs.append(labels)
        model.train(was_training)
        if not feats:
            feat_dim = getattr(getattr(model, "fc2_root", None), "in_features", 256)
            return torch.empty(0, feat_dim, device=self.device), torch.empty(0, dtype=torch.long, device=self.device)
        return torch.cat(feats, 0), torch.cat(labs, 0)

    def _train_head_on_cache(self, head, H, Y, optimizer, epochs, batch_size,
                             active_mask_row=None, class_weights=None, logit_adjust=None,
                             teacher_probs=None, distill_lambda=0.0, grad_clip=None, loss_scale: float = 1.0,
                             feature_adapter: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                             adapter_wd: float = 1e-2):
        """Train one linear head on cached features. Returns the last CE (detached tensor)."""
        n = H.shape[0]
        if n == 0:
            return self.zero_loss
        last = self.zero_loss
        for _ in range(epochs):
            perm = torch.randperm(n, device=H.device)
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                if idx.numel() <= 1 and n > 1:
                    continue
                h, y = H[idx], Y[idx]
                optimizer.zero_grad(set_to_none=True)
                h_in = h * feature_adapter[0] + feature_adapter[1] if feature_adapter is not None else h
                logits = head(h_in)
                z = logits if logit_adjust is None else logits + logit_adjust
                if active_mask_row is not None:
                    z = z.masked_fill(~active_mask_row, -1e9)
                if class_weights is not None:
                    ce = F.cross_entropy(z, y, weight=class_weights)
                else:
                    ce = self.criterion(z, y)
                loss = loss_scale * ce
                if feature_adapter is not None and adapter_wd > 0.0:
                    gamma, beta = feature_adapter
                    loss = loss + 0.5 * float(adapter_wd) * ((gamma - 1.0).pow(2).mean() + beta.pow(2).mean())
                if teacher_probs is not None and distill_lambda > 0.0:
                    loss = loss + distill_lambda * _kl_div(F.log_softmax(logits, dim=1), teacher_probs[idx])
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=grad_clip)
                optimizer.step()
                last = ce.detach()
        return last

    @staticmethod
    def _active_logit_std(logits: torch.Tensor, active_mask: torch.Tensor = None) -> torch.Tensor:
        """Standard deviation restricted to the client's active class support."""
        if logits.numel() == 0:
            return torch.tensor(1.0, device=logits.device, dtype=logits.dtype)
        sub = logits
        if active_mask is not None and int(active_mask.sum().item()) >= 2:
            sub = logits[:, active_mask]
        if sub.numel() < 2:
            return torch.tensor(1.0, device=logits.device, dtype=logits.dtype)
        return sub.std().clamp(min=1e-6)

    @staticmethod
    def _solve_exact_nll_simplex(
        Ln: torch.Tensor,
        Pn: torch.Tensor,
        Rn: torch.Tensor,
        Y: torch.Tensor,
        active_mask_row=None,
        parent_on: bool = True,
        prior: torch.Tensor = None,
        steps: int = 8,
    ) -> torch.Tensor:
        return solve_exact_nll_simplex(
            Ln, Pn, Rn, Y,
            active_mask_row=active_mask_row,
            parent_on=parent_on,
            prior=prior,
            steps=steps,
        )

    def _fit_blend_logits(self, init_logits, L, P, R, Y, active_mask_row, steps: int = 20, lr: float = 0.1):
        """Fit 3-tier blend logits [local, parent, root] by minimizing NLL on cached features."""
        a = init_logits.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([a], lr=lr)
        L, P, R = L.detach(), P.detach(), R.detach()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            w = F.softmax(a, dim=0)
            blend = w[0] * L + w[1] * P + w[2] * R
            if active_mask_row is not None:
                blend = blend.masked_fill(~active_mask_row, -1e9)
            F.cross_entropy(blend, Y).backward()
            opt.step()
        return a.detach()

    def _param_ranges(self, model: nn.Module, prefix: str):
        """(start, end) coordinate ranges of state_dict entries with `prefix` in model_to_vector order."""
        cache = getattr(self, "_range_cache", None)
        if cache is None:
            cache = self._range_cache = {}
        key = (id(model), prefix)
        if key not in cache:
            ranges, offset = [], 0
            for k, v in model.state_dict().items():
                n = v.numel()
                if k.startswith(prefix):
                    ranges.append((offset, offset + n))
                offset += n
            cache[key] = ranges
        return cache[key]

    def _update_hep(self, state, client_dataset, config, loader, local_lr, initial_weights):
        multi_model = self.multihead_model
        vector_to_model(state.weights.to(self.device), multi_model)

        # Restore specialized head weights saved from previous round
        if state.parent_head_state is not None:
            multi_model.fc2_parent.load_state_dict(state.parent_head_state)

        if state.local_head_state is not None:
            multi_model.fc2_local.load_state_dict(state.local_head_state)

        srv_anchor = bool(getattr(config, "hep_server_anchored_alpha", False))
        srv_root_sd = srv_parent_sd = None
        if srv_anchor:
            srv_root_sd = {k: v.detach().clone() for k, v in multi_model.fc2_root.state_dict().items()}
            srv_parent_sd = {k: v.detach().clone() for k, v in multi_model.fc2_parent.state_dict().items()}

        multi_model.train()
        optimizer = torch.optim.SGD(
            multi_model.parameters(),
            lr=local_lr,
            momentum=0.9,
            nesterov=True,
            weight_decay=1e-4,
            foreach=self._use_foreach(),
        )

        num_classes = self.num_classes
        freq_gamma = float(getattr(config, "aclm_freq_gamma", 0.5))
        cached_stats = getattr(state, "_cached_label_stats", None)
        if cached_stats is not None and cached_stats[1].numel() == num_classes:
            r_skew, active_mask, class_counts, w_cls_cached = cached_stats
            if active_mask.device != self.device:
                active_mask = active_mask.to(self.device)
                class_counts = class_counts.to(self.device)
                if w_cls_cached is not None:
                    w_cls_cached = w_cls_cached.to(self.device)
        else:
            r_skew, active_mask, class_counts = self._compute_label_stats(client_dataset, num_classes)
            w_cls_cached = None
            if class_counts.sum() > 0:
                w_cls = 1.0 / (class_counts ** 0.5 + 1e-4)
                w_cls = w_cls * active_mask.float()
                w_cls_cached = w_cls / (w_cls[w_cls > 0].mean() + 1e-8)
            state._cached_label_stats = (r_skew, active_mask, class_counts, w_cls_cached)
        if freq_gamma <= 0.0:
            w_cls_eff = None
        elif abs(freq_gamma - 0.5) < 1e-6:
            w_cls_eff = w_cls_cached
        elif class_counts.sum() > 0:
            w_tmp = (1.0 / (class_counts ** freq_gamma + 1e-4)) * active_mask.float()
            w_cls_eff = w_tmp / (w_tmp[w_tmp > 0].mean() + 1e-8)
        else:
            w_cls_eff = None
        state.r_skew = r_skew
        active_mask_row = active_mask.unsqueeze(0)

        # Heterogeneity-Calibrated Simplex Prior: [local, parent, root]
        if config.use_heterogeneity_prior:
            pi_root = min(1.0, max(0.0, r_skew ** config.heterogeneity_gamma))
            pi_local = (1.0 - pi_root) * (1.0 - r_skew)
            pi_parent = max(0.0, 1.0 - pi_root - pi_local)
            pi_prior = torch.tensor([pi_local, pi_parent, pi_root], dtype=torch.float32, device=self.device)
        else:
            pi_prior = torch.tensor([0.333, 0.333, 0.334], dtype=torch.float32, device=self.device)

        ensemble_alpha = getattr(state, "ensemble_alpha", [pi_prior[0].item(), pi_prior[1].item(), pi_prior[2].item()])
        if not isinstance(ensemble_alpha, torch.Tensor):
            ensemble_alpha_t = torch.tensor(ensemble_alpha, dtype=torch.float32, device=self.device)
        else:
            ensemble_alpha_t = ensemble_alpha.to(self.device)

        # Head-training schedule -> per-epoch loss multiplier per head.
        # piecewise: integer budgets, active while epoch < budget (legacy).
        # binomial: continuous partition-of-unity weights, constant across epochs.
        total_budget = config.total_local_steps
        enable_parent = getattr(config, "enable_parent_head", True)
        exact_simplex = bool(getattr(config, "hep_exact_simplex_alpha", False))
        inline_cache_cfg = bool(getattr(config, "hep_inline_cache_collab", False))
        if config.head_training_schedule == "binomial":
            num_active = int(active_mask.sum().item()) if active_mask is not None else num_classes
            if exact_simplex and inline_cache_cfg:
                lw_r, lw_p, lw_l = self._alloc_steps_binomial(
                    r_skew, total_budget, config.binomial_anchor_min,
                    num_classes=num_classes, local_classes=num_active,
                    num_clusters=getattr(config, "num_clusters", 3),
                    enable_parent_head=True,
                )
                if not enable_parent:
                    lw_r, lw_p = lw_r + lw_p, 0.0
            else:
                lw_r, lw_p, lw_l = self._alloc_steps_binomial(
                    r_skew, total_budget, config.binomial_anchor_min,
                    num_classes=num_classes, local_classes=num_active,
                    num_clusters=getattr(config, "num_clusters", 3),
                    enable_parent_head=enable_parent,
                )
            head_budgets = {"root": lw_r, "parent": lw_p, "local": lw_l}
            max_steps = max(1, total_budget)
        else:
            e_root, e_parent, e_local = self._alloc_steps_piecewise(r_skew, total_budget)
            if not enable_parent:
                e_parent = 0
            head_budgets = {"root": float(e_root), "parent": float(e_parent), "local": float(e_local)}
            max_steps = max(e_root, e_parent, e_local)

        state.head_steps = {k: int(round(v)) for k, v in head_budgets.items()}

        def _head_mult(key: str, epoch: int) -> float:
            if not enable_parent and key == "parent":
                return 0.0
            if config.head_training_schedule == "binomial":
                return head_budgets[key]
            return 1.0 if epoch < int(head_budgets[key]) else 0.0

        # Two-stage high-cardinality schedule:
        # - Collaborative Stage (first max(1, max_steps - 1) epochs when max_steps == 3, or max_steps - 2 when >= 4):
        #   Backbone + Root + Parent trained concurrently
        # - Specialization Stage (remaining epoch(s)):
        #   Backbone frozen, Local head (+ Parent refinement) trained on frozen features
        two_stage = (
            config.high_cardinality_two_stage
            and num_classes >= config.two_stage_min_classes
            and max_steps >= 3
        )
        spec_epochs = 1 if max_steps <= 3 else 2
        collab_epochs = max(1, max_steps - spec_epochs) if two_stage else max_steps
        backbone_frozen = False

        last_loss_root_t = self.zero_loss
        last_loss_parent_t = self.zero_loss
        last_loss_local_t = self.zero_loss

        # Continuous Dimensional Capacity Factor: anchors shared backbone when num_classes >= 100
        # rho(C) = 1.0 for C=10 (full backbone adaptation for peak PFL accuracy)
        # rho(C) = 0.1 for C=100 (90% StopGrad anchoring to protect 100-class feature extractor)
        dim_capacity = min(1.0, 10.0 / float(num_classes))

        do_distill = config.ensemble_distillation
        distill_lambda = config.distillation_lambda
        alpha_lr_scale = config.ensemble_alpha_lr_scale
        prior_mix = config.prior_mix

        # v3/v4/v5: cached-feature specialization stage & v5 levers
        root_loss_mode = str(getattr(config, "hep_root_loss_mode", "ce"))
        root_rs_alpha = float(getattr(config, "hep_root_rs_alpha", 0.5))
        detach_local_bb = bool(getattr(config, "hep_detach_local_backbone", False))
        detach_parent_bb = bool(getattr(config, "hep_detach_parent_backbone", False))
        root_full_weight = bool(getattr(config, "hep_root_full_weight", False))
        unscaled_spec = bool(getattr(config, "hep_unscaled_cached_spec", False))
        local_head_wd = float(getattr(config, "hep_local_head_wd", 1e-4))
        use_feat_adapter = bool(getattr(config, "hep_feature_adapter", False))
        feat_adapter_wd = float(getattr(config, "hep_feature_adapter_wd", 1e-2))

        root_log_prior = None
        root_rs_vec = None
        if root_loss_mode == "balanced_softmax" and (class_counts > 0).any():
            root_log_prior = torch.where(
                class_counts > 0,
                torch.log(class_counts.clamp(min=1.0)),
                torch.full_like(class_counts, -1e9),
            ).unsqueeze(0)
        elif root_loss_mode == "fedrs":
            root_rs_vec = torch.where(
                active_mask,
                torch.ones(num_classes, device=self.device, dtype=torch.float32),
                torch.full((num_classes,), root_rs_alpha, device=self.device, dtype=torch.float32),
            ).unsqueeze(0)

        norm_logits = bool(getattr(config, "hep_norm_blend_logits", False))
        cache_bn_eval = bool(getattr(config, "hep_cache_bn_eval", True))
        fit_alpha = bool(config.hep_fit_ensemble_alpha or exact_simplex) and two_stage
        la_tau = float(config.head_logit_adjust_tau) if two_stage else 0.0
        extra_head_epochs = int(config.cached_head_epochs) if two_stage else 0
        use_cache = two_stage and (
            config.hep_cached_spec or extra_head_epochs > 0 or la_tau > 0.0 or fit_alpha or norm_logits or inline_cache_cfg or use_feat_adapter
        )
        inline_cache = inline_cache_cfg and use_cache
        if inline_cache:
            collab_epochs = max_steps
        n_loop = collab_epochs if use_cache else max_steps
        inline_feats = [] if inline_cache else None
        inline_labs = [] if inline_cache else None
        flip_labels = (
            getattr(state, "is_byzantine", False)
            and getattr(state, "byzantine_type", "label_flip") == "label_flip"
        )

        for epoch in range(n_loop):
            capture_inline = inline_cache and (epoch == n_loop - 1) and hasattr(multi_model, "extract_features")
            # Two-stage freeze transitions (once per epoch boundary)
            if two_stage:
                is_collab = epoch < collab_epochs
                should_freeze = not is_collab
                if should_freeze != backbone_frozen:
                    self._freeze_backbone(multi_model, frozen=should_freeze, bn_eval=cache_bn_eval)
                    backbone_frozen = should_freeze

                if is_collab:
                    m_root = 1.0 if root_full_weight else _head_mult("root", epoch)
                    m_parent = _head_mult("parent", epoch) if enable_parent else 0.0
                    m_local = _head_mult("local", epoch) if exact_simplex else 0.0
                else:
                    m_root = 0.0
                    m_parent = 0.0
                    m_local = 1.0
            else:
                m_root = 1.0 if root_full_weight else _head_mult("root", epoch)
                m_parent = _head_mult("parent", epoch) if enable_parent else 0.0
                m_local = _head_mult("local", epoch)

            for images, labels in loader:
                if images.device != self.device:
                    images, labels = images.to(self.device), labels.to(self.device)
                if getattr(state, "is_byzantine", False) and getattr(state, "byzantine_type", "label_flip") == "label_flip":
                    labels = self._flip_labels(labels, num_classes)
                optimizer.zero_grad(set_to_none=True)

                if backbone_frozen and hasattr(multi_model, "extract_features"):
                    with torch.no_grad():
                        h = multi_model.extract_features(images)
                        logits_root = multi_model.fc2_root(h)
                    logits_parent = multi_model.fc2_parent(h) if (m_parent > 0 or True) else logits_root
                    logits_local = multi_model.fc2_local(h)
                elif capture_inline or detach_local_bb or detach_parent_bb or (dim_capacity < 1.0 and not exact_simplex and hasattr(multi_model, "extract_features")):
                    h = multi_model.extract_features(images)
                    logits_root = multi_model.fc2_root(h)
                    logits_parent = multi_model.fc2_parent(h.detach() if detach_parent_bb else h)
                    if capture_inline:
                        inline_feats.append(h.detach())
                        inline_labs.append(labels)
                    if detach_local_bb:
                        logits_local = multi_model.fc2_local(h.detach())
                    elif capture_inline:
                        logits_local = multi_model.fc2_local(h)
                    else:
                        h_anchored = dim_capacity * h + (1.0 - dim_capacity) * h.detach()
                        logits_local = multi_model.fc2_local(h_anchored)
                else:
                    logits_root, logits_parent, logits_local = multi_model(images, head="all")

                if m_root > 0:
                    z_root = logits_root
                    if root_log_prior is not None and not flip_labels:
                        z_root = z_root + root_log_prior
                    elif root_rs_vec is not None:
                        z_root = z_root * root_rs_vec
                    ce_root = self.criterion(z_root, labels)
                else:
                    ce_root = None
                
                ce_parent = None
                if m_parent > 0:
                    if config.active_class_loss_mask:
                        logits_parent_masked = logits_parent.masked_fill(~active_mask_row, -1e9)
                        ce_parent = self.criterion(logits_parent_masked, labels)
                    else:
                        ce_parent = self.criterion(logits_parent, labels)

                ce_local = None
                if m_local > 0:
                    if config.active_class_loss_mask:
                        logits_local_masked = logits_local.masked_fill(~active_mask_row, -1e9)
                    else:
                        logits_local_masked = logits_local
                    if w_cls_eff is not None:
                        ce_local = F.cross_entropy(logits_local_masked, labels, weight=w_cls_eff)
                    else:
                        ce_local = self.criterion(logits_local_masked, labels)

                loss_root = m_root * ce_root if ce_root is not None else self.zero_loss
                loss_parent = m_parent * ce_parent if ce_parent is not None else self.zero_loss
                loss_local = m_local * ce_local if ce_local is not None else self.zero_loss

                if ce_root is not None:
                    last_loss_root_t = ce_root.detach()
                if ce_parent is not None:
                    last_loss_parent_t = ce_parent.detach()
                if ce_local is not None:
                    last_loss_local_t = ce_local.detach()

                total_loss = loss_root + loss_parent + loss_local

                # Root-Anchored Asymmetric Distillation (Root is detached teacher)
                if do_distill and distill_lambda > 0.0:
                    teacher_target = F.softmax(logits_root.detach(), dim=1)
                    if m_parent > 0:
                        total_loss = total_loss + distill_lambda * _kl_div(F.log_softmax(logits_parent, dim=1), teacher_target)
                    if m_local > 0:
                        total_loss = total_loss + distill_lambda * _kl_div(F.log_softmax(logits_local, dim=1), teacher_target)

                total_loss.backward()
                self._maybe_clip_grads(multi_model)
                optimizer.step()

                if fit_alpha:
                    continue  # blend logits are fitted once on cached features after the loop

                # Calibrated 3-tier ensemble_alpha simplex vector blend (Zero CPU Stalls)
                with torch.no_grad():
                    w_alpha = F.softmax(ensemble_alpha_t, dim=0)
                    logits_blend = w_alpha[0] * logits_local + w_alpha[1] * logits_parent + w_alpha[2] * logits_root
                    p_blend = F.softmax(logits_blend, dim=1)

                    target_onehot = torch.zeros_like(p_blend)
                    target_onehot.scatter_(1, labels.unsqueeze(1), 1.0)
                    grad_logits = (p_blend - target_onehot) / labels.size(0)

                    # Scale gradients by prediction entropy to prevent overfitted logit magnitude explosion
                    norm_factor = torch.clamp(torch.abs(logits_local).mean(), min=1e-4)
                    g_local = torch.sum(grad_logits * (logits_local / norm_factor))
                    g_parent = torch.sum(grad_logits * (logits_parent / norm_factor))
                    g_root = torch.sum(grad_logits * (logits_root / norm_factor))

                    alpha_lr = local_lr * alpha_lr_scale
                    ensemble_alpha_t[0] -= alpha_lr * g_local
                    ensemble_alpha_t[1] -= alpha_lr * g_parent
                    ensemble_alpha_t[2] -= alpha_lr * g_root

                    # Smooth blend with Heterogeneity Prior pi_prior
                    w_updated = F.softmax(ensemble_alpha_t, dim=0)
                    w_final = prior_mix * w_updated + (1.0 - prior_mix) * pi_prior
                    ensemble_alpha_t = torch.log(w_final + 1e-8)

        feat_adapter_pair = None
        if use_cache:
            # Specialization stage on cached features: backbone frozen,
            # Local head trained for the base spec epoch(s) + extra cached epochs.
            self._freeze_backbone(multi_model, frozen=True, bn_eval=cache_bn_eval)
            backbone_frozen = True
            if inline_cache and inline_feats:
                H = torch.cat(inline_feats, 0)
                Y = torch.cat(inline_labs, 0)
            else:
                H, Y = self._cache_features(multi_model, loader, flip_labels, num_classes, bn_eval=cache_bn_eval)
            if H.shape[0] > 0:
                with torch.no_grad():
                    R = multi_model.fc2_root(H)
                    teacher = F.softmax(R, dim=1)
                bs = max(1, min(config.local_batch_size, H.shape[0]))
                mask_row = active_mask_row if config.active_class_loss_mask else None
                if la_tau > 0.0:
                    adj = la_tau * self._log_class_prior(class_counts).unsqueeze(0)
                    cls_w = None
                else:
                    adj, cls_w = None, w_cls_eff
                spec_scale = (
                    1.0 if unscaled_spec
                    else (_head_mult("local", n_loop) if exact_simplex else 1.0)
                )
                gamma = beta = None
                feat_adapter_pair = None
                if use_feat_adapter:
                    saved_adp = getattr(state, "local_feature_adapter", None)
                    feat_dim = int(H.shape[1])
                    if (
                        isinstance(saved_adp, dict)
                        and "gamma" in saved_adp
                        and "beta" in saved_adp
                        and saved_adp["gamma"].numel() == feat_dim
                    ):
                        gamma = saved_adp["gamma"].detach().to(self.device).clone().requires_grad_(True)
                        beta = saved_adp["beta"].detach().to(self.device).clone().requires_grad_(True)
                    else:
                        gamma = torch.ones(feat_dim, dtype=H.dtype, device=self.device, requires_grad=True)
                        beta = torch.zeros(feat_dim, dtype=H.dtype, device=self.device, requires_grad=True)
                    feat_adapter_pair = (gamma, beta)

                if not (inline_cache and spec_scale <= 1e-6):
                    if inline_cache or use_feat_adapter:
                        param_groups = [{"params": list(multi_model.fc2_local.parameters()), "weight_decay": local_head_wd}]
                        if feat_adapter_pair is not None:
                            param_groups.append({"params": [gamma, beta], "weight_decay": 0.0})
                        head_opt = torch.optim.SGD(
                            param_groups,
                            lr=local_lr,
                            momentum=0.9,
                            nesterov=True,
                            foreach=self._use_foreach(),
                        )
                    else:
                        head_opt = optimizer
                    last_loss_local_t = self._train_head_on_cache(
                        multi_model.fc2_local, H, Y, head_opt,
                        epochs=spec_epochs + extra_head_epochs, batch_size=bs,
                        active_mask_row=mask_row, class_weights=cls_w, logit_adjust=adj,
                        teacher_probs=teacher if (do_distill and distill_lambda > 0.0) else None,
                        distill_lambda=distill_lambda, loss_scale=spec_scale,
                        feature_adapter=feat_adapter_pair, adapter_wd=feat_adapter_wd,
                    )
                with torch.no_grad():
                    H_local = H * gamma.detach() + beta.detach() if feat_adapter_pair is not None else H
                    Lg = multi_model.fc2_local(H_local)
                    if srv_anchor and srv_root_sd is not None and srv_parent_sd is not None:
                        Pg = F.linear(H, srv_parent_sd["weight"], srv_parent_sd.get("bias"))
                        Rg = F.linear(H, srv_root_sd["weight"], srv_root_sd.get("bias"))
                    else:
                        Pg = multi_model.fc2_parent(H)
                        Rg = R
                    if norm_logits:
                        std_mask = active_mask if config.active_class_loss_mask else None
                        sl = self._active_logit_std(Lg, std_mask)
                        sp = self._active_logit_std(Pg, std_mask)
                        sr = self._active_logit_std(Rg, std_mask)
                        state.head_logit_scales = [float(sl.item()), float(sp.item()), float(sr.item())]
                        Ln, Pn, Rn = Lg / sl, Pg / sp, Rg / sr
                    else:
                        state.head_logit_scales = None
                        Ln, Pn, Rn = Lg, Pg, Rg

                if exact_simplex:
                    simplex_prior = None
                    if getattr(config, "hep_map_simplex_prior", False):
                        simplex_prior = torch.tensor(
                            [
                                head_budgets["local"],
                                head_budgets["parent"] if enable_parent else 0.0,
                                head_budgets["root"],
                            ],
                            dtype=torch.float32,
                            device=self.device,
                        )
                    w_exact = self._solve_exact_nll_simplex(
                        Ln, Pn, Rn, Y, mask_row, parent_on=enable_parent, prior=simplex_prior
                    )
                    ensemble_alpha_t = torch.log(w_exact.clamp(min=1e-8))
                elif fit_alpha:
                    a_fit = self._fit_blend_logits(
                        torch.log(pi_prior + 1e-8), Ln, Pn, Rn, Y, active_mask_row)
                    w_fit = F.softmax(a_fit, dim=0)
                    w_final = prior_mix * w_fit + (1.0 - prior_mix) * pi_prior
                    ensemble_alpha_t = torch.log(w_final + 1e-8)

        if not norm_logits:
            state.head_logit_scales = None

        if two_stage and backbone_frozen:
            self._freeze_backbone(multi_model, frozen=False)

        # Single end-of-update scalar extraction (zero per-batch CPU stalls)
        losses_cpu = torch.stack([last_loss_root_t, last_loss_parent_t, last_loss_local_t]).cpu().tolist()
        state.head_losses = {"root": float(losses_cpu[0]), "parent": float(losses_cpu[1]), "local": float(losses_cpu[2])}
        state.ensemble_alpha = F.softmax(ensemble_alpha_t, dim=0).detach().cpu().tolist()
        state.active_mask = active_mask.detach().cpu()

        # Save shared multihead weights for global aggregation & head states for local specialization
        full_vec = model_to_vector(multi_model).detach()
        if config.hep_exclude_local_upload:
            # L3: the private Local head is never uploaded -> its coordinates carry no update.
            for prefix in ("fc2_local", "classifier_local"):
                for s, e in self._param_ranges(multi_model, prefix):
                    full_vec[s:e] = initial_weights[s:e].to(full_vec.device)
        state.weights = full_vec
        state.parent_head_state = {k: v.clone() for k, v in multi_model.fc2_parent.state_dict().items()}
        state.local_head_state = {k: v.clone() for k, v in multi_model.fc2_local.state_dict().items()}
        if use_cache and H.shape[0] > 0 and feat_adapter_pair is not None:
            state.local_feature_adapter = {
                "gamma": feat_adapter_pair[0].detach().cpu().clone(),
                "beta": feat_adapter_pair[1].detach().cpu().clone(),
            }
        else:
            state.local_feature_adapter = None
        if config.hep_slim_state:
            # L2: shared-backbone evaluation/aggregation only need `weights` + head states.
            state.parent_weights = None
            state.local_weights = None
        else:
            state.parent_weights = state.weights.clone()
            state.local_weights = state.weights.clone()

        return self._apply_byzantine_attack(state, initial_weights)

    # ------------------------------------------------------------------
    # Standard / Unconstrained Baseline Training
    # ------------------------------------------------------------------

    def _update_standard(self, state, config, loader, epochs, local_lr, initial_weights):
        global_model = self.global_model
        vector_to_model(state.weights.to(self.device), global_model)
        num_classes = self.num_classes
        global_model.train()
        global_optimizer = torch.optim.SGD(global_model.parameters(), lr=local_lr, momentum=0.9, nesterov=True, weight_decay=1e-4, foreach=self._use_foreach())

        is_byz = getattr(state, "is_byzantine", False)
        byz_type = getattr(state, "byzantine_type", "label_flip")

        for epoch in range(epochs):
            for images, labels in loader:
                if images.device != self.device:
                    images, labels = images.to(self.device), labels.to(self.device)
                if is_byz and byz_type == "label_flip":
                    labels = self._flip_labels(labels, num_classes)
                global_optimizer.zero_grad(set_to_none=True)
                logits = global_model(images)
                loss = self.criterion(logits, labels)
                loss.backward()
                self._maybe_clip_grads(global_model)
                global_optimizer.step()

        state.weights = model_to_vector(global_model).detach()
        return self._apply_byzantine_attack(state, initial_weights)
