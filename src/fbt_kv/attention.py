"""Attention operates on already rotated Q/K, with layout [B,T,H,D]."""

import math

import torch
from torch import Tensor

DENSE_LIMIT = 512


class Attention:
    def __init__(self, backend: str, far_method: str):
        if backend not in {"dense", "flash_attn2"}:
            raise ValueError(f"Unknown attention backend {backend}")
        if far_method not in {"far_direct", "near_subtract"}:
            raise ValueError(f"Unknown FAR method {far_method}")
        self.backend = backend
        self.far_method = far_method
        if backend == "flash_attn2":
            try:
                from flash_attn import flash_attn_func, flash_attn_with_kvcache
            except (ImportError, OSError) as exc:
                raise RuntimeError("Install FlashAttention 2 for the server's Torch/CUDA ABI") from exc
            self.flash = flash_attn_func
            self.flash_lse = flash_attn_with_kvcache

    def _run(self, q: Tensor, k: Tensor, v: Tensor, *, causal: bool,
             window: int | None = None, lse: bool = False):
        if self.backend == "dense":
            scores, _ = dense_scores(q, k, causal=causal, window=window)
            weights = scores.softmax(dim=-1)
            values = v.repeat_interleave(q.size(2) // k.size(2), dim=2).transpose(1, 2)
            result = (weights @ values.to(scores.dtype)).transpose(1, 2).to(q.dtype)
            return result, scores.logsumexp(dim=-1).transpose(1, 2).unsqueeze(-1) if lse else None

        if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("FlashAttention requires CUDA Q/K/V with BF16 or FP16 dtype")
        limits = (-1, -1) if window is None else (window - 1, 0)
        if lse:
            if torch.is_grad_enabled():
                raise RuntimeError("FlashAttention KV LSE is forward-only. Collect sources under no_grad.")
            out, logsumexp = self.flash_lse(
                q, k, v,
                causal=causal, window_size=limits, return_softmax_lse=True,
            )
            if logsumexp.shape != (q.size(0), q.size(2), q.size(1)):
                raise RuntimeError(f"Unexpected FlashAttention LSE layout {logsumexp.shape}")
            return out, logsumexp.transpose(1, 2).unsqueeze(-1)
        return self.flash(q, k, v, causal=causal, window_size=limits), None

    def __call__(self, q, k, v, *, causal, window=None, far_window=None):
        """Return ordinary attention and, when requested, full-normalized FAR."""
        # Keep the ordinary path identical for all variants and passes.
        full, _ = self._run(q, k, v, causal=causal, window=window)
        if far_window is None:
            return full, None
        if window is not None or far_window < 1:
            raise ValueError("FAR is a source from global attention with a positive receiver window")
        if far_window == 1:
            return full, full
        prefix = far_window - 1
        if k.size(1) <= prefix:
            return full, torch.zeros_like(full)
        if causal and q.size(1) != k.size(1):
            raise ValueError("FAR expects equal-length parallel Q/K or a single decode query")
        if not causal and q.size(1) != 1:
            raise ValueError("FAR decode expects a single query")

        full_lse_out, full_lse = self._run(q, k, v, causal=causal, lse=True)
        reduction_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        if self.far_method == "near_subtract":
            near_k = k if causal else k[:, -prefix:]
            near_v = v if causal else v[:, -prefix:]
            near, near_lse = self._run(
                q, near_k, near_v, causal=causal, window=prefix if causal else None, lse=True,
            )
            ratio = (near_lse - full_lse).clamp_max(0).exp()
            far = full_lse_out.to(reduction_dtype) - ratio * near.to(reduction_dtype)
            if causal:
                far = torch.cat((torch.zeros_like(far[:, :prefix]), far[:, prefix:]), dim=1)
        else:
            far_q = q[:, prefix:] if causal else q
            reduced, far_lse = self._run(
                far_q, k[:, :-prefix], v[:, :-prefix], causal=causal, lse=True,
            )
            denominator = full_lse[:, prefix:] if causal else full_lse
            far = (far_lse - denominator).clamp_max(0).exp() * reduced.to(reduction_dtype)
            if causal:
                far = torch.cat((torch.zeros_like(full[:, :prefix]), far), dim=1)
        return full, far.to(q.dtype)


def dense_scores(q, k, *, causal, window=None):
    if max(q.size(1), k.size(1)) > DENSE_LIMIT:
        raise ValueError(f"Dense debug attention is limited to {DENSE_LIMIT} tokens")
    reduction = torch.float64 if q.dtype == torch.float64 else torch.float32
    query = q.transpose(1, 2).to(reduction)
    keys = k.repeat_interleave(q.size(2) // k.size(2), dim=2).transpose(1, 2).to(reduction)
    with torch.autocast(device_type=q.device.type, enabled=False):
        scores = query @ keys.transpose(-2, -1) / math.sqrt(q.size(-1))
    row = torch.arange(k.size(1) - q.size(1), k.size(1), device=q.device)[:, None]
    col = torch.arange(k.size(1), device=q.device)
    mask = col <= row if causal else torch.ones_like(row + col, dtype=torch.bool)
    if window is not None:
        mask = mask & (col >= row - window + 1)
    return scores.masked_fill(~mask, -torch.inf), mask


def dense_far_reference(q, k, v, window):
    scores, _ = dense_scores(q, k, causal=True)
    i = torch.arange(q.size(1), device=q.device)[:, None]
    j = torch.arange(k.size(1), device=k.device)
    weights = scores.softmax(dim=-1) * (j <= i - window + 1)
    values = v.repeat_interleave(q.size(2) // k.size(2), dim=2).transpose(1, 2)
    return (weights @ values.to(weights.dtype)).transpose(1, 2)
