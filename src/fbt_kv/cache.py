"""A decode state owns fixed-size GQA stores, one pair per layer."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class LayerCache:
    key: Tensor
    value: Tensor
    local: bool

    @property
    def capacity(self):
        return self.key.size(1)

    def write(self, key, value, position):
        slot = position % self.capacity if self.local else position
        self.key[:, slot:slot + 1].copy_(key)
        self.value[:, slot:slot + 1].copy_(value)
        count = min(position + 1, self.capacity)
        return self.key[:, :count], self.value[:, :count]

    def from_parallel(self, key, value):
        """Place the last-pass suffix in the same slots as sequential decoding."""
        length = key.size(1)
        start = max(0, length - self.capacity)
        slots = torch.arange(start, length, device=key.device) % self.capacity
        self.key.index_copy_(1, slots, key[:, start:])
        self.value.index_copy_(1, slots, value[:, start:])


@dataclass
class DecodeState:
    layers: list[LayerCache]
    max_context: int
    position: int = 0
    carry: Tensor | None = None

    def reset(self):
        self.position = 0
        self.carry = None

    def stats(self):
        lengths = [min(self.position, layer.capacity) for layer in self.layers]
        used = sum(2 * length * layer.key.size(0) * layer.key.size(2) *
                   layer.key.size(3) * layer.key.element_size()
                   for layer, length in zip(self.layers, lengths))
        storages = {}
        for layer in self.layers:
            for tensor in (layer.key, layer.value):
                storage = tensor.untyped_storage()
                storages[(tensor.device, storage.data_ptr())] = storage.nbytes()
        return {
            "logical_used_kv_bytes": used,
            "allocated_kv_storage_bytes": sum(storages.values()),
            "carry_dtype": None if self.carry is None else str(self.carry.dtype),
            "carry_bytes": 0 if self.carry is None else self.carry.untyped_storage().nbytes(),
            "cache_length_by_layer": lengths,
        }
