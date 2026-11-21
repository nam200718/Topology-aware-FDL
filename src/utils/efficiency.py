"""Hardware-agnostic efficiency accounting for the ResNet-9 benchmark.

All quantities are analytic (FLOPs, bytes) so that methods are compared on
what they compute/transmit/store, not on how well a given GPU executes them.
Wall-clock is measured separately and reported as a secondary number.

Conventions
-----------
* FLOPs follow torch.utils.flop_counter (2 * MACs). A training pass over a
  sample costs ~3x its forward FLOPs (forward + input-grad + weight-grad);
  a pass through a frozen/no-grad backbone costs 1x; a head-only pass on cached
  features costs 3x the head FLOPs.
* Bytes are float32 (4 B/value) and include BatchNorm buffers.
"""
from typing import Dict

import torch
import torch.nn as nn

from src.core.model import ResNet9

BYTES = 4


def forward_flops_per_sample(model: nn.Module, in_shape=(3, 32, 32)) -> int:
    """Forward FLOPs for ONE sample via the framework's analytic counter."""
    from torch.utils.flop_counter import FlopCounterMode

    was_training = model.training
    model.eval()
    x = torch.zeros(1, *in_shape)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model.cpu()(x)
    model.train(was_training)
    return int(fc.get_total_flops())


def numel(module: nn.Module) -> int:
    return sum(v.numel() for v in module.state_dict().values())


def resnet9_profile(num_classes: int = 100) -> Dict[str, int]:
    m = ResNet9(in_channels=3, num_classes=num_classes)
    total_fwd = forward_flops_per_sample(m)
    head_fwd = 2 * m.fc2.in_features * num_classes
    return {
        "params_total": numel(m),
        "params_head": numel(m.fc2),
        "params_backbone": numel(m) - numel(m.fc2),
        "fwd_flops_total": total_fwd,
        "fwd_flops_head": head_fwd,
        "fwd_flops_backbone": total_fwd - head_fwd,
    }


def per_client_round_flops(method: str, n_samples: int, E: int, prof: Dict[str, int],
                           extra_head_epochs: int = 0) -> int:
    """FLOPs one client spends in one round (local training only)."""
    fb, fh, ft = prof["fwd_flops_backbone"], prof["fwd_flops_head"], prof["fwd_flops_total"]
    train_pass = 3 * ft * n_samples
    if method == "FedAvg":
        return E * train_pass
    if method == "Ditto":                          # global-model pass + personal-model pass
        return 2 * E * train_pass
    if method.startswith("FedRep"):                # head phase (fwd+head bwd) + body phase
        head_pass = (fb + 3 * fh) * n_samples      # backbone forward only, head trained
        flops = E * head_pass + E * train_pass
        if "cached" in method:                     # head phase runs on cached features
            flops = (fb * n_samples                # one backbone forward to build the cache
                     + (E + extra_head_epochs) * 3 * fh * n_samples
                     + E * train_pass)
        return int(flops)
    if method.startswith("FedHEP"):
        # 3 heads trained jointly in collaborative epochs; backbone fwd+bwd + 3 head fwd/bwd.
        collab = max(1, E - 1)
        collab_flops = collab * (3 * fb + 3 * 3 * fh) * n_samples
        if "v3" in method or "v4" in method:
            spec = fb * n_samples + (1 + extra_head_epochs) * 3 * fh * n_samples
        else:                                      # v2: frozen epoch re-runs backbone forward
            spec = (fb + 3 * fh) * n_samples
        return int(collab_flops + spec)
    raise ValueError(method)


def comm_bytes_per_client_round(method: str, prof: Dict[str, int], num_clusters: int = 5) -> Dict[str, int]:
    """Bytes downloaded / uploaded by one participating client in one round."""
    P, H = prof["params_total"], prof["params_head"]
    B = prof["params_backbone"]
    if method in ("FedAvg", "Ditto"):
        up = down = P * BYTES
    elif method.startswith("FedRep"):              # body only; the private head never leaves
        up = down = B * BYTES
    elif method.startswith("FedHEP"):              # backbone + root head + cluster (parent) head
        down = (B + 2 * H) * BYTES
        up = (B + 2 * H) * BYTES                   # Local head is never uploaded
    else:
        raise ValueError(method)
    return {"down": down, "up": up, "total": up + down}


def persistent_state_bytes(method: str, n_clients: int, prof: Dict[str, int], num_clusters: int = 5) -> Dict[str, int]:
    """Long-lived state: server side and (summed over all clients) client side."""
    P, H = prof["params_total"], prof["params_head"]
    B = prof["params_backbone"]
    if method == "FedAvg":
        return {"server": P * BYTES, "clients_total": 0}
    if method == "Ditto":
        return {"server": P * BYTES, "clients_total": n_clients * P * BYTES}
    if method.startswith("FedRep"):
        return {"server": B * BYTES, "clients_total": n_clients * H * BYTES}
    if method.startswith("FedHEP"):
        return {"server": (B + H + num_clusters * H) * BYTES, "clients_total": n_clients * H * BYTES}
    raise ValueError(method)


def full_table(n_clients: int, n_samples: int, E: int, extra_head_epochs: int, num_classes: int = 100,
               num_clusters: int = 5) -> Dict[str, Dict[str, float]]:
    prof = resnet9_profile(num_classes)
    rows = {}
    for m in ("FedAvg", "Ditto", "FedRep", "FedRep+cached", "FedHEP v2", "FedHEP v3", "FedHEP v4"):
        extra = extra_head_epochs if m == "FedHEP v3" else 0
        c = comm_bytes_per_client_round(m, prof, num_clusters)
        s = persistent_state_bytes(m, n_clients, prof, num_clusters)
        rows[m] = {
            "gflops_per_client_round": per_client_round_flops(m, n_samples, E, prof, extra) / 1e9,
            "comm_MB_per_client_round": c["total"] / 1e6,
            "server_state_MB": s["server"] / 1e6,
            "client_state_total_MB": s["clients_total"] / 1e6,
        }
    rows["_profile"] = prof
    return rows


if __name__ == "__main__":
    import json
    print(json.dumps(full_table(n_clients=50, n_samples=300, E=3, extra_head_epochs=4), indent=2))
