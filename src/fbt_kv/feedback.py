"""Projected sources and receiver-specific pre-normalization residual injection."""

import torch
from torch import nn


class Feedback(nn.Module):
    def __init__(self, mode, layers, sources, hidden, rank, seed, std, gate):
        super().__init__()
        self.mode = mode
        if mode not in {"none", "full", "far", "last_hidden"}:
            raise ValueError(f"Unknown feedback source {mode}")
        self.sources = (-1,) if mode == "last_hidden" else tuple(sources) if mode != "none" else ()
        self.receivers = {}
        if mode == "last_hidden":
            self.receivers[-1] = 0
        elif mode in {"full", "far"}:
            for layer in range(layers):
                if layer not in sources:
                    source = next((i for i, index in enumerate(sources) if index > layer), None)
                    if source is None:
                        raise ValueError("Every local receiver requires a deeper global source")
                    self.receivers[layer] = source
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.projections = nn.ModuleList(nn.Linear(hidden, rank, bias=False) for _ in self.sources)
            self.up = nn.ModuleDict({
                str(i): nn.Linear(rank, hidden, bias=False) for i in self.receivers
            })
            self.gates = nn.ParameterDict({
                str(i): nn.Parameter(torch.tensor(gate)) for i in self.receivers
            })
            for module in (*self.projections, *self.up.values()):
                nn.init.normal_(module.weight, std=std)

    def project(self, raw):
        if raw is None:
            return None
        return torch.stack([p(source) for p, source in zip(self.projections, raw)], dim=-2)

    def inject(self, layer, hidden, incoming):
        if incoming is None or layer not in self.receivers:
            return hidden
        slot = self.receivers[layer]
        key = str(layer)
        return hidden + self.gates[key] * self.up[key](incoming[..., slot, :])


def shift(carry):
    return torch.cat((torch.zeros_like(carry[:, :1]), carry[:, :-1]), dim=1)


def normalize_source(hidden, eps=1e-5):
    fp32 = hidden.float()
    return (fp32 * (fp32.square().mean(dim=-1, keepdim=True) + eps).rsqrt()).to(hidden.dtype)
