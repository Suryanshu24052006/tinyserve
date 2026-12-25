"""Milestone 2: block allocator invariants and paged == contiguous."""

from __future__ import annotations

import random

import pytest
import torch
from torch.testing import assert_close

from tinyserve import greedy_generate, load_model
from tinyserve.paged import BlockAllocator, OutOfBlocks, PagedKVCache, blocks_needed, build_batch


def test_allocator_10k_random_ops_no_leaks():
    rng = random.Random(0)
    alloc = BlockAllocator(64)
    owners: list[list[int]] = [[] for _ in range(8)]  # 8 fake sequences
    for _ in range(10_000):
        seq = rng.choice(owners)
        if rng.random() < 0.55:
            try:
                seq.append(alloc.allocate())
            except OutOfBlocks:
                assert alloc.num_free == 0
        elif seq:
            alloc.free(seq.pop(rng.randrange(len(seq))))
        held = [b for s in owners for b in s]
        assert len(held) == len(set(held)), "a block was handed out twice"
        assert alloc.num_allocated == len(held)
        assert alloc.num_free + alloc.num_allocated == alloc.num_blocks
    for s in owners:
        alloc.free_all(s)
    assert alloc.num_free == 64 and alloc.num_allocated == 0


def test_double_free_raises():
    alloc = BlockAllocator(4)
    b = alloc.allocate()
    alloc.free(b)
    with pytest.raises(ValueError):
        alloc.free(b)


@pytest.mark.parametrize("n,bs,expected", [(0, 16, 0), (1, 16, 1), (16, 16, 1), (17, 16, 2)])
def test_blocks_needed(n, bs, expected):
    assert blocks_needed(n, bs) == expected


@pytest.fixture(scope="module")
def ours(tiny_model_dir):
    return load_model(tiny_model_dir, device="cpu", dtype=torch.float32, max_seq_len=256)


@pytest.mark.parametrize("block_size", [8, 16, 32])
@torch.inference_mode()
def test_paged_logits_match_contiguous(ours, block_size):
    """Three sequences of different lengths in ONE flat batch, scattered blocks."""
    torch.manual_seed(0)
    cache = PagedKVCache(ours.cfg, 64, block_size, "cpu", torch.float32)
    # Shuffle the free list so each sequence's blocks are non-adjacent.
    random.Random(1).shuffle(cache.allocator._free)
    seqs = [torch.randint(0, ours.cfg.vocab_size, (L,)).tolist() for L in (5, 37, 20)]
    work = []
    for s in seqs:
        table = [cache.allocator.allocate() for _ in range(blocks_needed(len(s), block_size))]
        work.append((s, table, 0, len(s)))
    ids, pos, ctx, _ = build_batch(cache, work, torch.device("cpu"))
    flat = ours.forward_flat(ids, pos, ctx)
    start = 0
    for s in seqs:
        ref = ours(torch.tensor([s]))[0]
        assert_close(flat[start : start + len(s)], ref, rtol=1e-5, atol=1e-5)
        start += len(s)


@pytest.mark.parametrize("block_size", [8, 16, 32])
def test_paged_greedy_identical_to_milestone_1(ours, block_size):
    from tinyserve.generate import paged_greedy_generate

    prompt = [3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46]
    a = greedy_generate(ours, prompt, 40, eos_token_ids=())
    b = paged_greedy_generate(ours, prompt, 40, block_size=block_size, eos_token_ids=())
    assert a == b


def test_kv_bytes_sizing(ours):
    bpt = ours.cfg.kv_bytes_per_token(torch.float32)
    n = PagedKVCache.num_blocks_for_bytes(ours.cfg, bpt * 16 * 10 + 5, 16, torch.float32)
    assert n == 10
