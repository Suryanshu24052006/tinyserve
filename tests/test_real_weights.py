"""Same checks on the real checkpoint. Run locally:

TINYSERVE_MODEL_DIR=~/models/Qwen3-0.6B pytest -m weights
"""

from __future__ import annotations

import os

import pytest
import torch
from torch.testing import assert_close

from tinyserve import greedy_generate, load_model

transformers = pytest.importorskip("transformers")
MODEL_DIR = os.environ.get("TINYSERVE_MODEL_DIR", "")


@pytest.mark.weights
@torch.inference_mode()
def test_real_logits_match_hf_fp32_cpu():
    """fp32 on CPU: both models fit in RAM, and the comparison is not drowned by bf16 noise."""
    ours = load_model(MODEL_DIR, device="cpu", dtype=torch.float32, max_seq_len=128)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.float32, attn_implementation="eager"
    ).eval()
    torch.manual_seed(0)
    ids = torch.randint(0, ours.cfg.vocab_size, (1, 64))
    # 28 layers of fp32 with different op order: 1e-4 absolute on logits of size ~10-30.
    assert_close(ours(ids), hf(ids).logits, rtol=1e-4, atol=1e-4)


@pytest.mark.weights
@pytest.mark.gpu
def test_real_greedy_matches_hf_bf16_gpu():
    ours = load_model(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    prompt = list(range(1000, 1032))
    mine = greedy_generate(ours, prompt, max_new_tokens=32)
    del ours
    torch.cuda.empty_cache()
    hf = (
        transformers.AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, torch_dtype=torch.bfloat16, attn_implementation="eager"
        )
        .cuda()
        .eval()
    )
    with torch.inference_mode():
        ref = hf.generate(torch.tensor([prompt], device="cuda"), max_new_tokens=32, do_sample=False)
    assert mine == ref[0, len(prompt) :].tolist()
