"""
Loss functions and regularizers for Hierarchical Residual Personalization (HEP / HRC).
Includes Active Class Logit Masking (ACLM) and Continuous Entropy-Gated Residual Regularization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActiveMaskedCrossEntropyLoss(nn.Module):
    """
    Active Class Logit Masking (ACLM) Cross-Entropy Loss.
    Masks out inactive/unobserved classes on the client during local updates,
    preventing irrelevant classes from injecting noisy negative gradients into the shared backbone.
    """
    def __init__(self, mask_value: float = -1e9):
        super(ActiveMaskedCrossEntropyLoss, self).__init__()
        self.mask_value = mask_value

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, active_mask: torch.Tensor = None) -> torch.Tensor:
        if active_mask is not None:
            if active_mask.dim() == 1:
                active_mask = active_mask.unsqueeze(0)
            logits = logits.masked_fill(~active_mask.to(logits.device), self.mask_value)
        return F.cross_entropy(logits, targets)


class ClassFrequencyBalancedMaskedLoss(nn.Module):
    """
    Class-Frequency-Balanced Active Class Logit Masking (CF-ACLM) Loss.
    Combines active class masking with inverse-frequency sample weighting,
    preventing local majority classes from dominating the local classification head.
    """
    def __init__(self, mask_value: float = -1e9, gamma: float = 0.5):
        super(ClassFrequencyBalancedMaskedLoss, self).__init__()
        self.mask_value = mask_value
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, active_mask: torch.Tensor = None, class_counts: torch.Tensor = None) -> torch.Tensor:
        if active_mask is not None:
            if active_mask.dim() == 1:
                active_mask = active_mask.unsqueeze(0)
            logits = logits.masked_fill(~active_mask.to(logits.device), self.mask_value)

        if class_counts is not None and len(class_counts) > 0:
            # Inverse frequency class weighting
            weights = 1.0 / (class_counts.float().to(logits.device) ** self.gamma + 1e-4)
            # Normalize active class weights
            if active_mask is not None:
                mask_1d = active_mask[0] if active_mask.dim() == 2 else active_mask
                weights = weights * mask_1d.float().to(logits.device)
            if (weights > 0).any():
                weights = weights / (weights[weights > 0].mean() + 1e-8)
            else:
                weights = torch.ones_like(weights)
            if weights[targets].sum() > 0:
                return F.cross_entropy(logits, targets, weight=weights)
            else:
                return F.cross_entropy(logits, targets)
        else:
            return F.cross_entropy(logits, targets)


def compute_normalized_entropy_r_skew(probs: torch.Tensor, num_classes: int, num_samples: int = None) -> float:
    """
    Normalized exponential Shannon entropy label skew metric:
        R_skew = (exp(H(p)) - 1) / (C_eff - 1)
    where exp(H(p)) is the effective number of classes observed, and C_eff is the
    expected finite-sample class support when num_samples is small relative to num_classes.
    Properties:
        - 1 class observed (Dirac skew): H = 0 -> R_skew = 0.0 (Pure Local Specialization)
        - Uniform k classes observed: H = ln(k) -> R_skew = (k - 1) / (C - 1)
        - Uniform C classes observed (IID): H = ln(C) -> R_skew = 1.0 (Pure Global Consensus)
    """
    import math
    if num_classes <= 1:
        return 1.0
    if not isinstance(probs, torch.Tensor):
        probs = torch.as_tensor(probs, dtype=torch.float32)
    probs = probs[probs > 0]
    if len(probs) == 0:
        return 1.0
    entropy = -(probs * torch.log(probs + 1e-8)).sum().item()
    eff_classes = math.exp(entropy)
    denom = float(num_classes - 1.0)
    if num_samples is not None and num_samples > 1 and num_classes >= 20:
        # Finite-sample occupancy calibration: expected exponential entropy of a uniform
        # multinomial sample of size N over C classes is approx C * exp(-C / (2*N))
        expected_iid_eff = float(num_classes) * math.exp(-float(num_classes) / (2.0 * float(num_samples)))
        denom = max(1.0, min(denom, expected_iid_eff - 1.0))
    r_skew = (eff_classes - 1.0) / denom
    return float(min(1.0, max(0.0, r_skew)))


# Backward compatibility alias
compute_hill_number_r_skew = compute_normalized_entropy_r_skew


def compute_dynamic_binomial_loss_weights(
    r_skew: float, num_classes: int = 10, local_classes: int = 2,
    num_clusters: int = 3, enable_parent_head: bool = True,
):
    """
    Dynamic partition-of-unity head weighting with data-support anchor floor:
        a_i = max(1 / (2*K), |Y_i| / C)
        lambda_r = a_i + (1 - a_i) * R_skew^2
        lambda_p = 2 * R_skew * (1 - R_skew) if enable_parent_head else 0.0
        lambda_l = (1 - R_skew)^2
    Guarantees:
        - Exact continuous partition of unity: sum(alpha_k) == 1.0 for all clients
        - Data-support scaled anchor: clients observing narrow label subsets retain sufficient root anchoring
        - Zero manual hyperparameters: a_i is computed dynamically per client from system invariants.
    """
    a_i = max(1.0 / (2.0 * max(1, num_clusters)), float(local_classes) / float(max(1, num_classes)))
    lr = a_i + (1.0 - a_i) * (r_skew ** 2)
    lp = 2.0 * r_skew * (1.0 - r_skew) if enable_parent_head else 0.0
    ll = (1.0 - r_skew) ** 2
    total = lr + lp + ll
    alpha_r = lr / total
    alpha_p = lp / total if enable_parent_head else 0.0
    alpha_l = ll / total
    return lr, lp, ll, alpha_r, alpha_p, alpha_l


def compute_binomial_loss_weights(
    r_skew: float, anchor_min: float = 0.15, enable_parent_head: bool = True,
):
    """
    Continuous differentiable binomial entropy loss weighting:
        lambda_r = anchor_min + (1 - anchor_min) * R_skew^2
        lambda_p = 2 * R_skew * (1 - R_skew) if enable_parent_head else 0.0
        lambda_l = (1 - R_skew)^2
    Guarantees:
        - When R_skew = 1.0 (IID): lambda_r = 1.0, lambda_p = 0.0, lambda_l = 0.0 (Pure FedAvg)
        - When R_skew = 0.5 (Moderate): lambda_p is maximum, clean cluster sharing
        - When R_skew = 0.0 (Extreme): lambda_l = 1.0 (Personalized), lambda_r = anchor_min (Anchors backbone)
    """
    lr = anchor_min + (1.0 - anchor_min) * (r_skew ** 2)
    lp = 2.0 * r_skew * (1.0 - r_skew) if enable_parent_head else 0.0
    ll = (1.0 - r_skew) ** 2
    total = lr + lp + ll
    alpha_r = lr / total
    alpha_p = lp / total if enable_parent_head else 0.0
    alpha_l = ll / total
    return lr, lp, ll, alpha_r, alpha_p, alpha_l


def compute_dynamic_loss_weights(
    r_skew: float, round_num: int = 1, max_rounds: int = 40,
    num_classes: int = 100, local_classes: int = 20, num_clusters: int = 5,
):
    """Return normalized (lambda_r, lambda_p, lambda_l) loss weights for 3-tier heads."""
    _, _, _, alpha_r, alpha_p, alpha_l = compute_dynamic_binomial_loss_weights(
        r_skew=r_skew,
        num_classes=num_classes,
        local_classes=local_classes,
        num_clusters=num_clusters,
        enable_parent_head=True,
    )
    return alpha_r, alpha_p, alpha_l


def compute_class_frequency_weights(
    class_counts: torch.Tensor, active_mask: torch.Tensor = None, gamma: float = 0.5,
) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights over active classes."""
    w = 1.0 / (class_counts.float().clamp(min=0.0) ** gamma + 1e-4)
    if active_mask is not None:
        w = w * active_mask.float().to(w.device)
    pos = w > 0
    if pos.any():
        w = w / (w[pos].mean() + 1e-8)
    else:
        w = torch.ones_like(w)
    return w


def compute_dynamic_temperature(r_skew: float) -> float:
    """Calibrate ensemble softmax temperature from client label entropy ratio."""
    return float(max(0.15, min(1.0, 0.25 + 0.5 * float(r_skew))))





def __getattr__(name: str):
    if name == "compute_hierarchical_residual_penalty":
        import warnings
        from archive.legacy_residual.loss import compute_hierarchical_residual_penalty
        warnings.warn(
            "compute_hierarchical_residual_penalty is deprecated and has been archived. "
            "FedHEP uses anchored binomial loss weighting with ActiveMaskedCrossEntropyLoss.",
            DeprecationWarning,
            stacklevel=2,
        )
        return compute_hierarchical_residual_penalty
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

