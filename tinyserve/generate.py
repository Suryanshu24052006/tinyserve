"""Greedy decoding: one prefill over the prompt, then one token per step."""

from __future__ import annotations

from collections.abc import Iterable

import torch

from tinyserve.kv_cache import ContiguousKVCache
from tinyserve.model import QwenForCausalLM


@torch.inference_mode()
def greedy_generate(
    model: QwenForCausalLM,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_token_ids: Iterable[int] | None = None,
) -> list[int]:
    """Returns the generated ids (prompt excluded). Stops after an EOS, which is kept."""
    if not prompt_ids:
        raise ValueError("empty prompt")
    eos = set(model.cfg.eos_token_ids if eos_token_ids is None else eos_token_ids)
    cache = ContiguousKVCache(
        model.cfg, 1, len(prompt_ids) + max_new_tokens, model.device, model.dtype
    )

    # Prefill: the whole prompt in one forward pass (compute-bound, parallel over T).
    ids = torch.tensor([prompt_ids], device=model.device)
    logits = model(ids, start_pos=0, kv_cache=cache, last_only=True)
    pos = len(prompt_ids)

    out: list[int] = []
    while True:
        # int() copies to the host and waits for the GPU: one sync per token. Fine
        # for a baseline; batching (milestone 3) amortises it across sequences.
        next_id = int(logits[0, -1].argmax())
        out.append(next_id)
        if next_id in eos or len(out) == max_new_tokens:
            return out
        # Decode: one token, attending to every cached key (memory-bound).
        logits = model(
            torch.tensor([[next_id]], device=model.device),
            start_pos=pos,
            kv_cache=cache,
            last_only=True,
        )
        pos += 1


@torch.inference_mode()
def paged_greedy_generate(
    model: QwenForCausalLM,
    prompt_ids: list[int],
    max_new_tokens: int,
    block_size: int = 16,
    num_blocks: int | None = None,
    eos_token_ids: Iterable[int] | None = None,
) -> list[int]:
    """Same as greedy_generate, but through the paged cache. Must give identical output."""
    from tinyserve.paged import PagedKVCache, blocks_needed, build_batch

    eos = set(model.cfg.eos_token_ids if eos_token_ids is None else eos_token_ids)
    total = len(prompt_ids) + max_new_tokens
    num_blocks = num_blocks or blocks_needed(total, block_size)
    cache = PagedKVCache(model.cfg, num_blocks, block_size, model.device, model.dtype)
    tokens, table, nc = list(prompt_ids), [], 0
    out: list[int] = []
    while True:
        n = len(tokens) - nc  # whole prompt first, then 1 token per step
        while len(table) < blocks_needed(nc + n, block_size):
            table.append(cache.allocator.allocate())  # grow one block at a time
        ids, pos, ctx, last = build_batch(cache, [(tokens, table, nc, n)], model.device)
        logits = model.forward_flat(ids, pos, ctx, last)
        nc += n
        next_id = int(logits[0].argmax())
        tokens.append(next_id)
        out.append(next_id)
        if next_id in eos or len(out) == max_new_tokens:
            cache.allocator.free_all(table)
            return out
