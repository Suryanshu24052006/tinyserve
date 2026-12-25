"""Contiguous KV cache: one pre-allocated slab per layer, indexed by position.

Layout: k, v are [num_layers, B, nkv, max_seq_len, d]. For a fixed (layer,
batch, head) the keys of all positions sit next to each other, which is what
attention reads (one query against every past key of that head).

Its weakness, which milestone 2 fixes: every sequence reserves max_seq_len
slots up front, whether it ends after 5 tokens or 4000.
"""

from __future__ import annotations

import torch

from tinyserve.config import ModelConfig


class ContiguousKVCache:
    def __init__(
        self,
        cfg: ModelConfig,
        batch_size: int,
        max_seq_len: int,
        device: str | torch.device,
        dtype: torch.dtype,
    ):
        shape = (cfg.num_layers, batch_size, cfg.num_kv_heads, max_seq_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_seq_len = max_seq_len

    def update(
        self, layer: int, start_pos: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write k, v [B, nkv, T, d] at positions start_pos..start_pos+T-1.

        Returns views of every cached position so far, [B, nkv, start_pos+T, d].
        Views, not copies: no memory traffic beyond the write itself.
        """
        end = start_pos + k.shape[2]
        if end > self.max_seq_len:
            raise ValueError(f"KV cache full: need {end} positions, have {self.max_seq_len}")
        self.k[layer, :, :, start_pos:end] = k
        self.v[layer, :, :, start_pos:end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes
