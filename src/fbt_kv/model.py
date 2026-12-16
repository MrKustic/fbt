"""Shared Llama backbone, explicit recurrence and DDP-facing objective."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from .attention import Attention
from .cache import DecodeState, LayerCache
from .feedback import Feedback, normalize_source, shift


@dataclass
class PassOutput:
    hidden: Tensor
    logits: Tensor | None
    raw: tuple[Tensor, ...] | None


def token_nll(logits, targets):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                           targets.reshape(-1), reduction="none").reshape_as(targets)


def sequence_loss(nll, loss_mask):
    return ((nll * loss_mask).sum(dim=1) / loss_mask.sum(dim=1)).mean()


class HybridFBT(nn.Module):
    def __init__(self, llama, *, global_layers_1based, local_window=256,
                 feedback_mode="none", feedback_rank=128, seed=42, gate_init=0.001,
                 projection_init_std=0.02, attention_backend="dense", far_backend="far_direct",
                 checkpoint_layers=False, loss_chunk_size=256):
        super().__init__()
        self.llama = llama
        self.config = llama.config
        num_layers = self.config.num_hidden_layers
        source_layers = (tuple(range(num_layers)) if global_layers_1based == "all"
                         else tuple(i - 1 for i in global_layers_1based))
        if sorted(set(source_layers)) != list(source_layers) or any(
            i < 0 or i >= num_layers for i in source_layers
        ):
            raise ValueError("Global layers must be ascending unique 1-based layer numbers")
        if not 1 <= local_window <= self.config.max_position_embeddings:
            raise ValueError("Window must lie inside the context limit")
        if feedback_rank < 1 or loss_chunk_size < 1:
            raise ValueError("Feedback rank and loss chunk size must be positive")
        if feedback_mode in {"full", "far"} and not 0 < len(source_layers) < num_layers:
            raise ValueError("Groupwise feedback requires global sources and local receivers")
        self.global_layers = frozenset(source_layers)
        self.window = local_window
        self.mode = feedback_mode
        self.feedback = Feedback(feedback_mode, num_layers, source_layers, self.config.hidden_size,
                                 feedback_rank, seed, projection_init_std, gate_init)
        self.attention = Attention(attention_backend, far_backend)
        self.checkpoint_layers = checkpoint_layers
        self.loss_chunk_size = loss_chunk_size
        self.head_dim = self.config.head_dim
        self.assert_tied()

    def assert_tied(self):
        if self.llama.model.embed_tokens.weight is not self.llama.lm_head.weight:
            raise ValueError("Llama embedding and LM head must share one Parameter")

    def _attention_output(self, layer, hidden, rope, *, is_global, collect_raw, layer_cache=None,
               position=0, prefill_cache=None):
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        shape = (*x.shape[:2], -1, self.head_dim)
        q, k, v = (projection(x).view(shape) for projection in (attn.q_proj, attn.k_proj, attn.v_proj))
        q, k = apply_rotary_pos_emb(q, k, *rope, unsqueeze_dim=2)
        q, k = q.to(v.dtype), k.to(v.dtype)
        if prefill_cache is not None:
            prefill_cache.from_parallel(k, v)
        if layer_cache is not None:
            k, v = layer_cache.write(k, v, position)
        parallel = layer_cache is None
        context, far = self.attention(
            q, k, v, causal=parallel,
            window=self.window if parallel and not is_global else None,
            far_window=self.window if collect_raw and self.mode == "far" else None,
        )
        output = attn.o_proj(context.flatten(2))
        source = None
        if collect_raw:
            source = output if self.mode == "full" else attn.o_proj(far.flatten(2))
        return output, source

    def _block(self, layer, hidden, rope, **kwargs):
        output, source = self._attention_output(layer, hidden, rope, **kwargs)
        residual = hidden + output
        return residual + layer.mlp(layer.post_attention_layernorm(residual)), source

    def _backbone(self, input_ids, incoming, collect_raw, layer_state=None, prefill_state=None):
        llama = self.llama.model
        position = 0 if layer_state is None else layer_state.position
        pos_ids = torch.arange(position, position + input_ids.size(1), device=input_ids.device)[None]
        hidden = self.feedback.inject(-1, llama.embed_tokens(input_ids), incoming)
        rope = llama.rotary_emb(hidden, pos_ids)
        raw = []
        for i, layer in enumerate(llama.layers):
            hidden = self.feedback.inject(i, hidden, incoming)
            kwargs = {
                "is_global": i in self.global_layers,
                "collect_raw": collect_raw and i in self.feedback.sources,
                "layer_cache": None if layer_state is None else layer_state.layers[i],
                "prefill_cache": None if prefill_state is None else prefill_state.layers[i],
                "position": position,
            }
            if self.checkpoint_layers and torch.is_grad_enabled():
                hidden, source = checkpoint(self._block, layer, hidden, rope, use_reentrant=False, **kwargs)
            else:
                hidden, source = self._block(layer, hidden, rope, **kwargs)
            if source is not None:
                raw.append(source)
        if collect_raw and self.mode == "last_hidden":
            raw.append(normalize_source(hidden))
        return hidden, tuple(raw) if raw else None

    def logits(self, hidden):
        return self.llama.lm_head(self.llama.model.norm(hidden))

    def backbone_forward(self, input_ids, incoming=None, collect_raw=False, collect_logits=True,
                         prefill_state=None):
        if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= self.config.max_position_embeddings:
            raise ValueError("Expected [batch, time] within the model context")
        hidden, raw = self._backbone(input_ids, incoming, collect_raw, prefill_state=prefill_state)
        return PassOutput(hidden, self.logits(hidden) if collect_logits else None, raw)

    def effective_k(self, k):
        if k < 1:
            raise ValueError("K must be positive")
        return 1 if self.mode == "none" else k

    @torch.no_grad()
    def _prepare(self, input_ids, k):
        raw = None
        device_type = input_ids.device.type
        # The outer AMP scope also covers the grad pass. Reusing its cached casts from
        # no_grad would silently drop gradients or break activation recomputation.
        with torch.autocast(device_type, enabled=torch.is_autocast_enabled(device_type),
                            cache_enabled=False):
            for _ in range(k - 1):
                incoming = None if raw is None else shift(self.feedback.project(raw))
                raw = self.backbone_forward(input_ids, incoming, collect_raw=True, collect_logits=False).raw
        return raw

    def nll(self, hidden, labels):
        def chunk_nll(values, targets):
            return token_nll(self.logits(values), targets)
        chunks = zip(hidden.split(self.loss_chunk_size, dim=1), labels.split(self.loss_chunk_size, dim=1))
        if torch.is_grad_enabled():
            parts = [checkpoint(chunk_nll, values, targets, use_reentrant=False)
                     for values, targets in chunks]
        else:
            parts = [chunk_nll(values, targets) for values, targets in chunks]
        return torch.cat(parts, dim=1)

    def forward(self, input_ids, labels, loss_mask, K=1):
        raw = self._prepare(input_ids, self.effective_k(K))
        # _prepare returns detached raw tensors. P executes here with autograd enabled.
        incoming = None if raw is None else shift(self.feedback.project(raw))
        result = self.backbone_forward(input_ids, incoming, collect_logits=False)
        nll = self.nll(result.hidden, labels)
        return sequence_loss(nll, loss_mask), nll.detach()

    @torch.no_grad()
    def parallel_forward(self, input_ids, K=1, *, collect_raw=False, collect_logits=True,
                         prefill_state=None):
        raw = self._prepare(input_ids, self.effective_k(K))
        incoming = None if raw is None else shift(self.feedback.project(raw))
        return self.backbone_forward(input_ids, incoming, collect_raw, collect_logits, prefill_state)

    def init_decode_state(self, batch_size, max_context, device=None, dtype=None):
        if batch_size < 1 or not 1 <= max_context <= self.config.max_position_embeddings:
            raise ValueError("Invalid decode batch size or context capacity")
        weight = self.llama.model.embed_tokens.weight
        device = weight.device if device is None else device
        dtype = weight.dtype if dtype is None else dtype
        layers = []
        for i in range(self.config.num_hidden_layers):
            local = i not in self.global_layers
            capacity = min(self.window, max_context) if local else max_context
            shape = (batch_size, capacity, self.config.num_key_value_heads, self.head_dim)
            key = torch.empty(shape, device=device, dtype=dtype)
            layers.append(LayerCache(key, torch.empty_like(key), local))
        return DecodeState(layers, max_context)

    @torch.no_grad()
    def decode_step(self, input_ids, state, return_logits=True):
        if input_ids.shape != (state.layers[0].key.size(0), 1):
            raise ValueError("Decode requires one token per batch row")
        if state.position >= state.max_context:
            raise ValueError("Decode context capacity exceeded")
        incoming = state.carry
        if incoming is not None:
            if self.mode == "last_hidden":
                incoming = incoming.unsqueeze(1)
            incoming = incoming.unsqueeze(1)
        hidden, raw = self._backbone(input_ids, incoming, self.mode != "none", layer_state=state)
        state.carry = self._decode_carry(raw)
        state.position += 1
        return self.logits(hidden[:, -1]) if return_logits else None, state

    def _decode_carry(self, raw):
        if raw is None:
            return None
        carry = self.feedback.project(raw).squeeze(1)
        return carry.squeeze(1) if self.mode == "last_hidden" else carry

    def prefill_exact(self, prompt_ids, max_context):
        if not 1 <= prompt_ids.size(1) <= max_context:
            raise ValueError("Prompt must fit in the requested context")
        state = self.init_decode_state(prompt_ids.size(0), max_context)
        for t in range(prompt_ids.size(1)):
            logits, state = self.decode_step(prompt_ids[:, t:t + 1], state, t + 1 == prompt_ids.size(1))
        return logits, state

    @torch.no_grad()
    def prefill_parallel(self, prompt_ids, K, max_context):
        if not 1 <= prompt_ids.size(1) <= max_context:
            raise ValueError("Prompt must fit in the requested context")
        state = self.init_decode_state(prompt_ids.size(0), max_context)
        result = self.parallel_forward(prompt_ids, K, collect_raw=self.mode != "none",
                                       collect_logits=False, prefill_state=state)
        newest = None if result.raw is None else tuple(source[:, -1:] for source in result.raw)
        state.carry = self._decode_carry(newest)
        state.position = prompt_ids.size(1)
        return self.logits(result.hidden[:, -1]), state
