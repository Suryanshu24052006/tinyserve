"""Shared fixtures.

CI has no GPU and no 1.2 GB download, so most tests use a *tiny random* Qwen
model built by transformers itself and saved as a real HF checkpoint. If our
forward pass matches HF on that, it matches on the real architecture; the
real-weight tests (marked `weights`) then confirm the numbers at full size.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

# No GPU: run Triton kernels in the interpreter. Must be set before triton is imported.
if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")


def pytest_collection_modifyitems(config, items):
    skip_gpu = pytest.mark.skip(reason="no CUDA device")
    skip_weights = pytest.mark.skip(reason="set TINYSERVE_MODEL_DIR to a downloaded checkpoint")
    for item in items:
        if "gpu" in item.keywords and not torch.cuda.is_available():
            item.add_marker(skip_gpu)
        if "weights" in item.keywords and not os.environ.get("TINYSERVE_MODEL_DIR"):
            item.add_marker(skip_weights)


def _tiny_hf_config(model_type: str):
    transformers = pytest.importorskip("transformers")
    common = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,  # GQA with group size 2
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        eos_token_id=7,
        pad_token_id=7,
    )
    if model_type == "qwen3":
        # head_dim 32 != hidden/heads (16): catches code that derives head_dim.
        return transformers.Qwen3Config(**common, head_dim=32, tie_word_embeddings=True)
    return transformers.Qwen2Config(**common, tie_word_embeddings=False)


@pytest.fixture(scope="session", params=["qwen3", "qwen2"])
def tiny_model_dir(request, tmp_path_factory) -> Path:
    """A saved random Qwen3 (tied, qk-norm, explicit head_dim) or Qwen2 (bias, untied)."""
    import transformers

    torch.manual_seed(0)
    cfg = _tiny_hf_config(request.param)
    hf = transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
    # HF initialises norms to 1 and biases to 0. Perturb everything so a bug that
    # forgets a bias or a norm weight cannot hide behind an identity value.
    with torch.no_grad():
        for p in hf.parameters():
            p.add_(0.02 * torch.randn_like(p))
    out = tmp_path_factory.mktemp(request.param)
    hf.save_pretrained(out, safe_serialization=True)
    return out


@pytest.fixture(scope="session")
def hf_tiny(tiny_model_dir):
    import transformers

    return transformers.AutoModelForCausalLM.from_pretrained(
        tiny_model_dir, torch_dtype=torch.float32, attn_implementation="eager"
    ).eval()
