"""Model hyper-parameters, read from the Hugging Face config.json.

Nothing about the architecture is hard-coded: layer count, KV-head count and
head_dim all come from the file, so the same code runs Qwen3-0.6B and
Qwen2.5-1.5B.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

_DTYPE_BYTES = {torch.float32: 4, torch.float16: 2, torch.bfloat16: 2}


@dataclass(frozen=True)
class ModelConfig:
    model_type: str  # "qwen3" or "qwen2"
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int  # query heads
    num_kv_heads: int  # key/value heads (GQA: num_heads % num_kv_heads == 0)
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    attention_bias: bool  # Qwen2.x has a bias on q/k/v projections, Qwen3 does not
    qk_norm: bool  # Qwen3 RMS-normalises q and k per head before RoPE
    eos_token_ids: tuple[int, ...] = ()

    @property
    def group_size(self) -> int:
        """How many query heads share one KV head."""
        return self.num_heads // self.num_kv_heads

    def kv_bytes_per_token(self, dtype: torch.dtype) -> int:
        """2 (K and V) x layers x kv_heads x head_dim x bytes per element."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * _DTYPE_BYTES[dtype]

    @classmethod
    def from_dict(cls, d: dict) -> ModelConfig:
        model_type = d["model_type"]
        if model_type not in ("qwen2", "qwen3"):
            raise ValueError(f"unsupported model_type {model_type!r}")
        if d.get("rope_scaling"):
            raise NotImplementedError("rope_scaling is not supported")
        num_heads = d["num_attention_heads"]
        # Qwen3 stores head_dim explicitly (128, which is NOT hidden/heads = 64
        # for the 0.6B model). Qwen2 derives it.
        head_dim = d.get("head_dim") or d["hidden_size"] // num_heads
        eos = d.get("eos_token_id")
        eos_ids = tuple(eos) if isinstance(eos, list) else ((eos,) if eos is not None else ())
        return cls(
            model_type=model_type,
            vocab_size=d["vocab_size"],
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_layers=d["num_hidden_layers"],
            num_heads=num_heads,
            num_kv_heads=d.get("num_key_value_heads", num_heads),
            head_dim=head_dim,
            rms_norm_eps=d["rms_norm_eps"],
            rope_theta=d.get("rope_theta", 10000.0),
            max_position_embeddings=d["max_position_embeddings"],
            tie_word_embeddings=d.get("tie_word_embeddings", False),
            attention_bias=d.get("attention_bias", model_type == "qwen2"),
            qk_norm=model_type == "qwen3",
            eos_token_ids=eos_ids,
        )

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> ModelConfig:
        with open(Path(model_dir) / "config.json") as f:
            return cls.from_dict(json.load(f))
