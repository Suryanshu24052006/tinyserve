"""Milestone 6: Triton kernels vs their PyTorch references.

Without a GPU these run in Triton's interpreter (TRITON_INTERPRET=1, set in
conftest.py), which executes the kernel body with NumPy on the CPU. Same code,
same indexing and masking logic, so CI checks correctness; speed needs a GPU.
"""

from __future__ import annotations

import random

import pytest
import torch
from torch.testing import assert_close

from tinyserve.config import ModelConfig
from tinyserve.model import rmsnorm_reference
from tinyserve.paged import PagedKVCache, blocks_needed, build_batch

triton = pytest.importorskip("triton")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("shape", [(3, 64), (7, 1024), (2, 5, 128), (4, 1536)])
def test_rmsnorm_matches_reference(shape):
    from tinyserve.kernels.rmsnorm import rmsnorm

    torch.manual_seed(0)
    x = torch.randn(shape, device=DEV)
    w = 1 + 0.1 * torch.randn(shape[-1], device=DEV)
    assert_close(rmsnorm(x, w, 1e-6), rmsnorm_reference(x, w, 1e-6), rtol=1e-5, atol=1e-5)


def _cfg(nh, nkv, d):
    return ModelConfig(
        model_type="qwen3", vocab_size=10, hidden_size=nh * d, intermediate_size=8,
        num_layers=1, num_heads=nh, num_kv_heads=nkv, head_dim=d, rms_norm_eps=1e-6,
        rope_theta=1e4, max_position_embeddings=4096, tie_word_embeddings=True,
        attention_bias=False, qk_norm=True,
    )  # fmt: skip


@pytest.mark.parametrize("block_size", [8, 16, 32])
@pytest.mark.parametrize("nh,nkv,d", [(4, 2, 32), (16, 8, 64)])
def test_paged_attention_matches_reference(block_size, nh, nkv, d):
    """Mixed batch: two decodes, one prefill chunk, one full prefill; shuffled blocks."""
    torch.manual_seed(0)
    cfg = _cfg(nh, nkv, d)
    cache = PagedKVCache(cfg, 64, block_size, DEV, torch.float32)
    random.Random(0).shuffle(cache.allocator._free)
    cache.k.normal_()
    cache.v.normal_()
    # (total tokens after this step, new tokens this step)
    shapes = [(41, 1), (9, 1), (30, 12), (17, 17)]
    work = []
    for total, new in shapes:
        table = [cache.allocator.allocate() for _ in range(blocks_needed(total, block_size))]
        work.append((list(range(total)), table, total - new, new))
    n_tok = sum(n for _, n in shapes)
    q = torch.randn(n_tok, nh, d, device=DEV)
    k = torch.randn(n_tok, nkv, d, device=DEV)
    v = torch.randn(n_tok, nkv, d, device=DEV)

    _, _, ref_ctx, _ = build_batch(cache, work, torch.device(DEV), use_triton=False)
    _, _, tri_ctx, _ = build_batch(cache, work, torch.device(DEV), use_triton=True)
    ref = ref_ctx.attend(0, q, k, v)
    out = tri_ctx.attend(0, q, k, v)
    assert_close(out, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_engine_with_triton_matches_reference_engine(tiny_model_dir):
    from tinyserve import load_model
    from tinyserve.engine import EngineConfig, LLMEngine
    from tinyserve.sequence import SamplingParams

    model = load_model(tiny_model_dir, device="cuda", dtype=torch.float32, max_seq_len=256)
    prompts = [[random.Random(i).randrange(200) for _ in range(5 + 3 * i)] for i in range(6)]
    params = SamplingParams(max_new_tokens=20, ignore_eos=True)
    ref = LLMEngine(model, EngineConfig(num_gpu_blocks=128)).generate(prompts, params)
    tri = LLMEngine(model, EngineConfig(num_gpu_blocks=128, use_triton=True)).generate(
        prompts, params
    )
    model.enable_triton(False)
    assert tri == ref
