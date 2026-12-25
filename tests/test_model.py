"""Milestone 1: our forward pass and greedy decoding vs Hugging Face transformers."""

from __future__ import annotations

import pytest
import torch
from torch.testing import assert_close

from tinyserve import ContiguousKVCache, greedy_generate, load_model


@pytest.fixture(scope="module")
def ours(tiny_model_dir):
    return load_model(tiny_model_dir, device="cpu", dtype=torch.float32, max_seq_len=256)


@torch.inference_mode()
def test_logits_match_hf(ours, hf_tiny):
    torch.manual_seed(1)
    ids = torch.randint(0, ours.cfg.vocab_size, (2, 24))
    assert_close(ours(ids), hf_tiny(ids).logits, rtol=1e-5, atol=1e-5)


@torch.inference_mode()
def test_kv_cache_decode_matches_full_forward(ours):
    """Prefill 10 tokens, then feed the rest one at a time through the cache.

    Every step's logits must equal the no-cache forward over the full sequence:
    this is the property that makes caching legal at all.
    """
    torch.manual_seed(2)
    ids = torch.randint(0, ours.cfg.vocab_size, (1, 20))
    full = ours(ids)

    cache = ContiguousKVCache(ours.cfg, 1, 20, "cpu", torch.float32)
    steps = [ours(ids[:, :10], start_pos=0, kv_cache=cache)]
    for t in range(10, 20):
        steps.append(ours(ids[:, t : t + 1], start_pos=t, kv_cache=cache))
    assert_close(torch.cat(steps, dim=1), full, rtol=1e-5, atol=1e-5)


@torch.inference_mode()
def test_last_only_matches_last_position(ours):
    ids = torch.randint(0, ours.cfg.vocab_size, (1, 12))
    assert_close(ours(ids, last_only=True), ours(ids)[:, -1:])


def test_greedy_matches_hf_generate(ours, hf_tiny):
    prompt = [3, 14, 15, 92, 65, 35, 89, 79]
    mine = greedy_generate(ours, prompt, max_new_tokens=30)
    with torch.inference_mode():
        ref = hf_tiny.generate(
            torch.tensor([prompt]), max_new_tokens=30, do_sample=False, pad_token_id=7
        )
    assert mine == ref[0, len(prompt) :].tolist()


def test_cache_overflow_raises(ours):
    cache = ContiguousKVCache(ours.cfg, 1, 4, "cpu", torch.float32)
    with pytest.raises(ValueError, match="KV cache full"):
        ours(torch.zeros(1, 5, dtype=torch.long), kv_cache=cache)


def test_start_pos_without_cache_raises(ours):
    with pytest.raises(ValueError):
        ours(torch.zeros(1, 1, dtype=torch.long), start_pos=3)
