"""Dual residual streams with truncated inter-pass autograd and exact cached replay."""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .feedback import shift
from .model import HybridFBT, PassOutput, sequence_loss


def rms(x):
    return x.float().square().mean().sqrt()


class TemporalResidual(nn.Module):
    def __init__(self, variant, layers, width, gain):
        super().__init__()
        if layers % 3 or variant not in {"T1", "T2", "T4", "T6"}:
            raise ValueError("TR needs three groups of complete blocks and a valid variant")
        self.r_a = nn.Parameter(torch.ones(2 * layers))
        self.r_b = nn.Parameter(torch.zeros(2 * layers))
        self.s = nn.Parameter(torch.ones(2 * layers))
        self.gamma = nn.Parameter(torch.full((width,), float(gain)))
        self.matrix = nn.Parameter(torch.zeros(width, width)) if variant in {"T2", "T6"} else None
        self.delta = nn.Parameter(torch.zeros(3, width)) if variant in {"T4", "T6"} else None

    def read(self, j, a, b):
        return self.r_a[j] * a + self.r_b[j] * b

    def outgoing(self, b, correction):
        z = b.float()
        if correction is not None:
            z = z + correction
        if self.matrix is not None:
            z = z + F.linear(z.to(self.matrix.dtype), self.matrix).float()
        value = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5) * self.gamma.float()
        return value.to(b.dtype)


class TemporalModel(HybridFBT):
    def __init__(self, llama, variant, grad_passes, *, gain=None, **options):
        super().__init__(llama, global_layers_1based="all", **options)
        self.mode = variant
        self.grad_passes = grad_passes
        if gain is None:
            gain = float(rms(llama.model.embed_tokens.weight.detach()))
        self.initial_gain = gain
        self.tr = TemporalResidual(variant, self.config.num_hidden_layers, self.config.hidden_size, gain)
        self.intervention = "none"
        self.collect_diagnostics = False
        self.diagnostics = {}

    def _dual_block(self, layer, index, a, b, rope, **kwargs):
        j = index * 2
        y, _ = self._attention_output(layer, self.tr.read(j, a, b), rope, is_global=True,
                                      collect_raw=False, **kwargs)
        a, b = a + y, b + self.tr.s[j] * y
        y = layer.mlp(layer.post_attention_layernorm(self.tr.read(j + 1, a, b)))
        return a + y, b + self.tr.s[j + 1] * y

    def one_pass(self, ids, incoming, need_carry, *, state=None, prefill=None, diagnose=False):
        core = self.llama.model
        position = state.position if state else 0
        a = core.embed_tokens(ids)
        b = torch.zeros_like(a) if incoming is None or self.intervention == "carry_off" else incoming
        positions = torch.arange(position, position + ids.size(1), device=ids.device)[None]
        rope = core.rotary_emb(a, positions)
        group_size = len(core.layers) // 3
        previous = a
        correction = None
        ratios = []
        use_delta = need_carry and self.tr.delta is not None and self.intervention != "delta_off"
        for i, layer in enumerate(core.layers):
            if self.checkpoint_layers and torch.is_grad_enabled():
                a, b = checkpoint(self._dual_block, layer, i, a, b, rope, use_reentrant=False)
            else:
                a, b = self._dual_block(layer, i, a, b, rope, position=position,
                                        layer_cache=state.layers[i] if state else None,
                                        prefill_cache=prefill.layers[i] if prefill else None)
            if diagnose:
                ratios.append(rms(b.detach()) / rms(a.detach()).clamp_min(1e-12))
            if use_delta and (i + 1) % group_size == 0:
                part = self.tr.delta[i // group_size].float() * (a.float() - previous.float())
                correction = part if correction is None else correction + part
                previous = a
        carry = self.tr.outgoing(b, correction) if need_carry else None
        if diagnose:
            self.diagnostics = {"b_over_a_by_block": torch.stack(ratios), "carry_rms": rms(carry.detach())}
            if correction is not None:
                self.diagnostics["p_over_b"] = rms(correction.detach()) / rms(b.detach()).clamp_min(1e-12)
        return a, carry

    def _passes(self, ids, k, grad_passes=0, prefill=None, return_carry=False):
        if k < 1 or not 1 <= ids.size(1) <= self.config.max_position_embeddings:
            raise ValueError("Invalid K or temporal sequence length")
        incoming = None
        for index in range(k):
            final = index == k - 1
            track = torch.is_grad_enabled() and index >= k - grad_passes
            kind = ids.device.type
            amp = nullcontext() if track else torch.autocast(
                kind, enabled=torch.is_autocast_enabled(kind), dtype=torch.get_autocast_dtype(kind), cache_enabled=False
            )
            with torch.set_grad_enabled(track), amp:
                hidden, outgoing = self.one_pass(
                    ids, incoming, not final or return_carry or prefill is not None,
                    prefill=prefill if final else None,
                    diagnose=self.collect_diagnostics and index == k - 2,
                )
                if not final:
                    incoming = shift(outgoing)
        return hidden, outgoing

    def forward(self, input_ids, labels, loss_mask, K=4):
        if not 2 <= self.grad_passes <= K:
            raise ValueError("Temporal requires 2 <= G <= K")
        hidden, _ = self._passes(input_ids, K, self.grad_passes)
        nll = self.nll(hidden, labels)
        return sequence_loss(nll, loss_mask), nll.detach()

    @torch.no_grad()
    def parallel_forward(self, input_ids, K=1, *, collect_raw=False, collect_logits=True, prefill_state=None):
        hidden, outgoing = self._passes(input_ids, K, prefill=prefill_state, return_carry=collect_raw)
        raw = (outgoing,) if outgoing is not None else None
        return PassOutput(hidden, self.logits(hidden) if collect_logits else None, raw)

    @torch.no_grad()
    def decode_step(self, input_ids, state, return_logits=True):
        if input_ids.shape != (state.layers[0].key.size(0), 1) or state.position >= state.max_context:
            raise ValueError("Invalid temporal decode token or context capacity")
        incoming = state.carry[:, None] if state.carry is not None else None
        hidden, outgoing = self.one_pass(input_ids, incoming, True, state=state)
        state.carry = outgoing[:, 0]
        state.position += 1
        return self.logits(hidden[:, -1]) if return_logits else None, state

    @torch.no_grad()
    def prefill_parallel(self, prompt_ids, K, max_context):
        if not 1 <= prompt_ids.size(1) <= max_context:
            raise ValueError("Prompt must fit the decode context")
        state = self.init_decode_state(prompt_ids.size(0), max_context)
        hidden, outgoing = self._passes(prompt_ids, K, prefill=state)
        state.carry = outgoing[:, -1].clone()
        state.position = prompt_ids.size(1)
        return self.logits(hidden[:, -1]), state
