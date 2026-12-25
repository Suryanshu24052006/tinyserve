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
