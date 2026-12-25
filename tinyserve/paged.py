"""Paged KV cache (PagedAttention, Kwon et al., SOSP 2023).

Instead of one max_seq_len slab per sequence, the cache is a pool of fixed-size
*blocks* of `block_size` token slots. Each sequence owns a *block table*: the
list of physical block ids holding its tokens in order. Token at position p of a
sequence lives in physical slot

    slot = block_table[p // block_size] * block_size + p % block_size

so a sequence grows one block at a time and wastes at most block_size - 1 slots
(in its last, partly-filled block). Blocks of one sequence need not be adjacent.

Pool layout per layer: [num_blocks, block_size, nkv, d]. Viewed as
[num_blocks * block_size, nkv, d], a slot index addresses one token directly,
which makes the write a single scatter.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tinyserve.config import ModelConfig
from tinyserve.model import attention_reference


class OutOfBlocks(RuntimeError):
    pass


class BlockAllocator:
    """Free list of block ids.

    A Python list used as a stack: allocate and free are O(1), and the most
    recently freed block (likely still in L2) is reused first. The `allocated`
    set exists only to catch double frees and frees of foreign ids, bugs that
    would otherwise silently hand one block to two sequences.
    """

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self._free = list(range(num_blocks - 1, -1, -1))
        self._allocated: set[int] = set()

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_allocated(self) -> int:
        return len(self._allocated)

    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocks("no free KV blocks")
        b = self._free.pop()
        self._allocated.add(b)
        return b

    def free(self, block: int) -> None:
        if block not in self._allocated:
            raise ValueError(f"double free or unknown block {block}")
        self._allocated.remove(block)
        self._free.append(block)

    def free_all(self, blocks: list[int]) -> None:
        for b in blocks:
            self.free(b)


def blocks_needed(num_tokens: int, block_size: int) -> int:
    return -(-num_tokens // block_size)  # ceil division


class PagedKVCache:
    def __init__(
        self,
        cfg: ModelConfig,
        num_blocks: int,
        block_size: int,
        device: str | torch.device,
        dtype: torch.dtype,
        num_cpu_blocks: int = 0,
    ):
        if block_size & (block_size - 1):
            raise ValueError("block_size must be a power of two (the Triton kernel tiles by it)")
        self.cfg, self.block_size, self.device, self.dtype = cfg, block_size, device, dtype
        shape = (cfg.num_layers, num_blocks, block_size, cfg.num_kv_heads, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.allocator = BlockAllocator(num_blocks)
        # CPU swap space for preemption (milestone 5). Pinned memory lets the
        # GPU<->CPU copy run as DMA at full PCIe bandwidth.
        cpu_shape = (cfg.num_layers, num_cpu_blocks, block_size, cfg.num_kv_heads, cfg.head_dim)
        pin = torch.device(device).type == "cuda"
        self.k_cpu = torch.zeros(cpu_shape, dtype=dtype, pin_memory=pin)
        self.v_cpu = torch.zeros(cpu_shape, dtype=dtype, pin_memory=pin)
        self.cpu_allocator = BlockAllocator(num_cpu_blocks)

    @classmethod
    def num_blocks_for_bytes(
        cls, cfg: ModelConfig, nbytes: int, block_size: int, dtype: torch.dtype
    ) -> int:
        return nbytes // (cfg.kv_bytes_per_token(dtype) * block_size)

    @property
    def num_blocks(self) -> int:
        return self.allocator.num_blocks

    def slot(self, block_table: list[int], pos: int) -> int:
        return block_table[pos // self.block_size] * self.block_size + pos % self.block_size

    def write(self, layer: int, slots: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """Scatter k, v [N, nkv, d] into their slots [N]."""
        nkv, d = k.shape[1], k.shape[2]
        self.k[layer].view(-1, nkv, d)[slots] = k
        self.v[layer].view(-1, nkv, d)[slots] = v

    def gather(
        self, layer: int, block_table: torch.Tensor, length: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The first `length` cached tokens of one sequence, contiguous: [length, nkv, d].

        This copy is what the reference path pays and the Triton kernel avoids:
        the kernel reads blocks in place through the block table.
        """
        nkv, d = self.cfg.num_kv_heads, self.cfg.head_dim
        k = self.k[layer, block_table].reshape(-1, nkv, d)[:length]
        v = self.v[layer, block_table].reshape(-1, nkv, d)[:length]
        return k, v

    # ---- swap (milestone 5) -------------------------------------------------
    def can_swap_out(self, n_blocks: int) -> bool:
        return self.cpu_allocator.num_free >= n_blocks

    def swap_out(self, gpu_blocks: list[int]) -> list[int]:
        """Copy blocks to CPU, free them on the GPU, return the CPU block ids."""
        cpu_blocks = [self.cpu_allocator.allocate() for _ in gpu_blocks]
        g = torch.tensor(gpu_blocks, device=self.k.device)
        c = torch.tensor(cpu_blocks)
        self.k_cpu[:, c] = self.k[:, g].to("cpu", non_blocking=False)
        self.v_cpu[:, c] = self.v[:, g].to("cpu", non_blocking=False)
        self.allocator.free_all(gpu_blocks)
        return cpu_blocks

    def swap_in(self, cpu_blocks: list[int]) -> list[int]:
        """Allocate GPU blocks, copy the CPU blocks back, free the CPU copies."""
        gpu_blocks = [self.allocator.allocate() for _ in cpu_blocks]
        g = torch.tensor(gpu_blocks, device=self.k.device)
        c = torch.tensor(cpu_blocks)
        self.k[:, g] = self.k_cpu[:, c].to(self.k.device)
        self.v[:, g] = self.v_cpu[:, c].to(self.v.device)
        self.cpu_allocator.free_all(cpu_blocks)
        return gpu_blocks


@dataclass
class SeqSlice:
    """One sequence's share of a flat batch."""

    q_start: int  # first row of this sequence in the flat token batch
    q_len: int  # tokens processed for it this step
    ctx_len: int  # tokens in its cache after this step (past + new)
    block_table: torch.Tensor  # [num_blocks_used] physical block ids


class PagedContext:
    """Attention over a paged cache for an arbitrary mix of prefills and decodes."""

    def __init__(
        self,
        cache: PagedKVCache,
        seqs: list[SeqSlice],
        slots: torch.Tensor,  # [N] destination slot of each new token
        use_triton: bool = False,
        triton_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ):
        self.cache, self.seqs, self.slots = cache, seqs, slots
        self.use_triton = use_triton
        self.triton_meta = (
            triton_meta  # (block_tables [S, max_blocks], token_seq [N], token_pos [N])
        )

    def attend(self, layer, q, k, v):
        self.cache.write(layer, self.slots, k, v)
        if self.use_triton:
            from tinyserve.kernels.paged_attention import paged_attention

            bt, tok_seq, tok_pos = self.triton_meta
            return paged_attention(
                q, self.cache.k[layer], self.cache.v[layer], bt, tok_seq, tok_pos
            )
        out = torch.empty_like(q)
        for s in self.seqs:
            kk, vv = self.cache.gather(layer, s.block_table, s.ctx_len)  # [S, nkv, d]
            qs = q[s.q_start : s.q_start + s.q_len]  # [T, nh, d]
            o = attention_reference(
                qs.transpose(0, 1)[None],
                kk.transpose(0, 1)[None],
                vv.transpose(0, 1)[None],
                start_pos=s.ctx_len - s.q_len,
            )
            out[s.q_start : s.q_start + s.q_len] = o[0].transpose(0, 1)
        return out


def build_batch(
    cache: PagedKVCache,
    work: list[tuple[list[int], list[int], int, int]],
    device: torch.device,
    use_triton: bool = False,
):
    """Turn per-sequence work into flat model inputs.

    work: one (token_ids, block_table, num_computed, n_new) per sequence; this
    step processes token_ids[num_computed : num_computed + n_new].
    Returns input_ids [N], positions [N], PagedContext, last_rows (row of each
    sequence's last token in the flat batch).
    """
    ids, pos, slots, seqs, last_rows = [], [], [], [], []
    for token_ids, table, nc, n in work:
        q_start = len(ids)
        ids.extend(token_ids[nc : nc + n])
        pos.extend(range(nc, nc + n))
        slots.extend(cache.slot(table, p) for p in range(nc, nc + n))
        n_blocks = blocks_needed(nc + n, cache.block_size)
        bt = torch.tensor(table[:n_blocks], device=device, dtype=torch.long)
        seqs.append(SeqSlice(q_start, n, nc + n, bt))
        last_rows.append(q_start + n - 1)
    t = lambda x: torch.tensor(x, device=device, dtype=torch.long)  # noqa: E731
    meta = None
    if use_triton:
        max_b = max(len(table) for _, table, _, _ in work)
        bts = torch.zeros(len(work), max_b, dtype=torch.int32)
        for i, (_, table, _, _) in enumerate(work):
            bts[i, : len(table)] = torch.tensor(table, dtype=torch.int32)
        tok_seq = [i for i, s in enumerate(seqs) for _ in range(s.q_len)]
        meta = (bts.to(device), t(tok_seq).int(), t(pos).int())
    ctx = PagedContext(cache, seqs, t(slots), use_triton, meta)
    return t(ids), t(pos), ctx, t(last_rows)
