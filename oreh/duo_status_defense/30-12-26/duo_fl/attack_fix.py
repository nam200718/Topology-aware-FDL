"""Fixed sign_flip, gradient_ascent and random_noise.

The version in src/core/updater.py attacks the whole weight vector, including BatchNorm's running
variances. After aggregation some of those are negative, evaluation takes their square root, every
output is NaN and every prediction is class 0. Accuracy then says nothing about the attack.

Here the same formulas touch only the coordinates in `index`: trainable parameters that the client
really uploads. That is also what the crafted attacks (ALIE, IPM, Min-Max, Min-Sum) change, so all
attacks share one threat model. label_flip only changes labels and needs no fix.
"""
import torch

SCALE = {"sign_flip": -1.5, "gradient_ascent": -5.0}  # attacked delta = SCALE * honest delta
NOISE_STD = 2.0
FIXED = (*SCALE, "random_noise")


def install(updater, index: torch.Tensor, seed: int):
    """Replace the updater's own attack. Every training routine calls it once, after training."""
    gens = {}

    def attack(state, initial_weights):
        kind = getattr(state, "byzantine_type", None)
        if not getattr(state, "is_byzantine", False) or kind not in FIXED:
            return state
        w = state.weights.clone()
        idx = index.to(w.device)
        start = initial_weights.to(w.device)[idx]
        if kind == "random_noise":  # own stream, so the attack does not shift the training RNG
            gen = gens.setdefault(state.client_id, torch.Generator(device=w.device).manual_seed(
                int(seed) * 100003 + state.client_id))
            w[idx] = start + NOISE_STD * torch.randn(len(idx), generator=gen, device=w.device, dtype=w.dtype)
        else:
            w[idx] = start + SCALE[kind] * (w[idx] - start)
        state.weights = w
        if state.parent_weights is not None:
            state.parent_weights = w.clone()
        return state

    updater._apply_byzantine_attack = attack
