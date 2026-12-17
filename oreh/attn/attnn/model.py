"""Models over the clients of one round, from most to least context:
AttNN (Transformer over clients, no positions), DeepSet (each client + mean-pooled round summary) and
MLP (each client alone). All three read the same 16 relational features, which already compare a client
with the round (median, other clients). MLP vs LR isolates non-linearity; DeepSet / AttNN vs MLP isolates
what learned cross-client context adds on top of those features."""
import torch
import torch.nn as nn


class AttNN(nn.Module):
    def __init__(self, n_features=16, d=32, heads=4, ffn=64, layers=2, dropout=0.1, n_types=9):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(n_features), nn.Linear(n_features, d))
        layer = nn.TransformerEncoderLayer(d, heads, ffn, dropout=dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head_bin = nn.Linear(d, 1)
        self.head_type = nn.Linear(d, n_types)

    def forward(self, x: torch.Tensor, pad: torch.Tensor):
        """x [B, N, F], pad [B, N] bool (True = pad) -> (z [B, N], type_logits [B, N, n_types])."""
        assert pad.dtype == torch.bool and not bool(pad.all(1).any()), "fully padded round"
        h = self.norm(self.enc(self.inp(x), src_key_padding_mask=pad))
        return self.head_bin(h).squeeze(-1), self.head_type(h)


class DeepSet(nn.Module):
    def __init__(self, n_features=16, d=32, dropout=0.1, n_types=9, **_):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(n_features, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(dropout))
        self.head_bin = nn.Linear(d, 1)
        self.head_type = nn.Linear(d, n_types)

    def forward(self, x: torch.Tensor, pad: torch.Tensor):
        h = self.phi(x)
        real = (~pad).unsqueeze(-1).to(h.dtype)
        pooled = (h * real).sum(1) / real.sum(1).clamp_min(1.0)
        h = self.rho(torch.cat([h, pooled.unsqueeze(1).expand_as(h)], -1))
        return self.head_bin(h).squeeze(-1), self.head_type(h)


class MLP(nn.Module):
    """Per-client MLP, shared weights, no cross-client mixing: z_i depends only on x_i."""

    def __init__(self, n_features=16, d=32, dropout=0.1, n_types=9, **_):
        super().__init__()
        self.body = nn.Sequential(nn.LayerNorm(n_features), nn.Linear(n_features, d), nn.ReLU(),
                                  nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout))
        self.head_bin = nn.Linear(d, 1)
        self.head_type = nn.Linear(d, n_types)

    def forward(self, x: torch.Tensor, pad: torch.Tensor):
        h = self.body(x)
        return self.head_bin(h).squeeze(-1), self.head_type(h)


MODELS = {"attnn": AttNN, "deepset": DeepSet, "mlp": MLP}
NEURAL = tuple(MODELS)


def model_kwargs(tc, n_features: int) -> dict:
    return dict(n_features=n_features, d=tc.d, heads=tc.heads, ffn=tc.ffn, layers=tc.layers, dropout=tc.dropout)


def build_model(name: str, **kwargs) -> nn.Module:
    return MODELS[name](**kwargs)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
