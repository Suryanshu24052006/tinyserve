"""Load Hugging Face safetensors into our own model, with no transformers import."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file

from tinyserve.config import ModelConfig
from tinyserve.model import QwenForCausalLM


def load_model(
    model_dir: str | Path,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    max_seq_len: int = 4096,
) -> QwenForCausalLM:
    model_dir = Path(model_dir)
    device = torch.device(device)
    cfg = ModelConfig.from_pretrained(model_dir)

    # Build the module tree on the "meta" device: shapes only, no memory and no
    # random init. load_state_dict(assign=True) then adopts the loaded tensors
    # as the parameters, so the weights exist exactly once, already on `device`.
    with torch.device("meta"):
        model = QwenForCausalLM(cfg)

    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {model_dir}")
    state: dict[str, torch.Tensor] = {}
    for f in files:  # handles both single-file and sharded checkpoints
        state.update(load_file(f, device=str(device)))
    state = {k: v.to(dtype) for k, v in state.items()}
    if cfg.tie_word_embeddings:
        state.pop("lm_head.weight", None)  # some tied checkpoints still store a copy

    model.load_state_dict(state, strict=True, assign=True)
    model.init_rope(max_seq_len, device)
    model.requires_grad_(False)
    return model.eval()
