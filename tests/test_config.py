from __future__ import annotations

import torch

from tinyserve import ModelConfig

# The fields of Qwen3-0.6B's config.json that we read (no download needed).
QWEN3_0_6B = {
    "model_type": "qwen3",
    "vocab_size": 151936,
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000,
    "max_position_embeddings": 40960,
    "tie_word_embeddings": True,
    "attention_bias": False,
    "rope_scaling": None,
    "eos_token_id": 151645,
}


def test_qwen3_fields():
    cfg = ModelConfig.from_dict(QWEN3_0_6B)
    assert cfg.head_dim == 128  # explicit, not 1024 / 16
    assert cfg.group_size == 2
    assert cfg.qk_norm and not cfg.attention_bias
    assert cfg.eos_token_ids == (151645,)


def test_kv_bytes_per_token():
    cfg = ModelConfig.from_dict(QWEN3_0_6B)
    # 2 (K,V) x 28 layers x 8 kv heads x 128 dims x 2 bytes
    assert cfg.kv_bytes_per_token(torch.bfloat16) == 2 * 28 * 8 * 128 * 2


def test_qwen2_defaults():
    d = {k: v for k, v in QWEN3_0_6B.items() if k not in ("head_dim", "attention_bias")}
    cfg = ModelConfig.from_dict({**d, "model_type": "qwen2"})
    assert cfg.head_dim == 1024 // 16
    assert cfg.attention_bias and not cfg.qk_norm
