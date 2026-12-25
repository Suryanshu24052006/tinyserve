"""Qwen2/Qwen3 decoder-only transformer, written out by hand.

Module and parameter names deliberately mirror the Hugging Face checkpoint
("model.layers.3.self_attn.q_proj.weight", ...), so loading is a single
strict load_state_dict: any missing or unexpected tensor is an error.

The model works on a *flat* list of N tokens that may belong to different
sequences (that is what continuous batching needs). Everything except attention
is per-token, so it does not care which sequence a token came from. Attention
is delegated to an "attention context" that knows the sequence boundaries and
where the KV cache lives:

  ContiguousContext  milestone 1: B equal-length sequences, contiguous cache
  PagedContext       milestone 2+: any mix of sequences, paged cache

Shape legend: N flat tokens, H hidden, nh query heads, nkv KV heads,
g = nh // nkv, d head_dim, V vocab, S cached tokens.
"""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn.functional as F
from torch import nn

from tinyserve.config import ModelConfig
from tinyserve.kv_cache import ContiguousKVCache


class RMSNorm(nn.Module):
    """y = w * x / sqrt(mean(x^2) + eps). Statistics in fp32, as HF does."""

    use_triton = False  # flipped by QwenForCausalLM.enable_triton()

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_triton and x.is_cuda:
            from tinyserve.kernels.rmsnorm import rmsnorm

            return rmsnorm(x, self.weight, self.eps)
        return rmsnorm_reference(x, self.weight, self.eps)


def rmsnorm_reference(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    in_dtype = x.dtype
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return w * x32.to(in_dtype)


class RopeCache:
    """Precomputed cos/sin tables for rotary position embeddings.

    Kept in fp32 and outside nn.Module on purpose: model.to(bfloat16) would
    otherwise round the angles, and position 30000 in bf16 is badly wrong.
    """

    def __init__(self, head_dim: int, theta: float, max_seq_len: int, device: torch.device):
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)  # [max_seq_len, d/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_seq_len, d] (HF "rotate_half" layout)
        self.cos = emb.cos().to(device)
        self.sin = emb.sin().to(device)
        self.max_seq_len = max_seq_len

    def get(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """positions [N] -> cos, sin [N, 1, d] (the 1 broadcasts over heads)."""
        # No bounds check here: it would force a GPU->CPU sync on every forward.
        # The engine checks sequence lengths against max_seq_len up front instead.
        cos = self.cos[positions].unsqueeze(1)
        sin = self.sin[positions].unsqueeze(1)
        return cos.to(dtype), sin.to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Rotates each pair (x[i], x[i + d/2]) by angle pos * inv_freq[i].
    return x * cos + rotate_half(x) * sin


def attention_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start_pos: int
) -> torch.Tensor:
    """Causal grouped-query attention, the plain PyTorch reference.

    q [B, nh, T, d]; k, v [B, nkv, S, d] with S = start_pos + T.
    Query i sits at absolute position start_pos + i and may see keys 0..start_pos+i.
    GQA is done with a reshape (no repeat_kv copy): head h uses KV head h // g.
    """
    B, nh, T, d = q.shape
    nkv, S = k.shape[1], k.shape[2]
    g = nh // nkv
    qg = q.reshape(B, nkv, g, T, d)
    scores = (qg @ k.unsqueeze(2).transpose(-1, -2)).float() * d**-0.5  # [B, nkv, g, T, S]
    q_pos = torch.arange(start_pos, start_pos + T, device=q.device)[:, None]
    k_pos = torch.arange(S, device=q.device)[None, :]
    scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
    probs = scores.softmax(dim=-1).to(v.dtype)
    out = probs @ v.unsqueeze(2)  # [B, nkv, g, T, d]
    return out.reshape(B, nh, T, d)


class AttentionContext(Protocol):
    def attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """q [N, nh, d], k/v [N, nkv, d] (RoPE applied) -> [N, nh, d]. Also stores k, v."""
        ...


class ContiguousContext:
    """Milestone-1 attention: B sequences of the same length T, all starting at start_pos."""

    def __init__(self, B: int, T: int, start_pos: int, cache: ContiguousKVCache | None):
        if cache is None and start_pos != 0:
            raise ValueError("start_pos > 0 needs a KV cache holding the earlier tokens")
        self.B, self.T, self.start_pos, self.cache = B, T, start_pos, cache

    def attend(self, layer, q, k, v):
        B, T = self.B, self.T
        q, k, v = (t.view(B, T, t.shape[1], t.shape[2]).transpose(1, 2) for t in (q, k, v))
        if self.cache is not None:
            # Cache K *after* RoPE: a past key's position never changes, so rotate it once.
            k, v = self.cache.update(layer, self.start_pos, k, v)  # -> [B, nkv, S, d]
        out = attention_reference(q, k, v, self.start_pos)  # [B, nh, T, d]
        return out.transpose(1, 2).reshape(B * T, out.shape[1], out.shape[3])


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.nh, self.nkv, self.d = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.nh * self.d, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.nkv * self.d, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.nkv * self.d, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.nh * self.d, cfg.hidden_size, bias=False)
        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.d, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(self.d, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos, sin, ctx: AttentionContext) -> torch.Tensor:
        N = x.shape[0]  # x [N, H]
        q = self.q_proj(x).view(N, self.nh, self.d)
        k = self.k_proj(x).view(N, self.nkv, self.d)
        v = self.v_proj(x).view(N, self.nkv, self.d)
        if self.qk_norm:  # Qwen3: per-head RMSNorm, before RoPE
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        out = ctx.attend(self.layer_idx, q, k, v)  # [N, nh, d]
        return self.o_proj(out.reshape(N, self.nh * self.d))


class MLP(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x))."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    """Pre-norm block: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, layer_idx)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, ctx):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, ctx)
        return x + self.mlp(self.post_attention_layernorm(x))


class Backbone(nn.Module):
    """Named to match the checkpoint's "model." prefix."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class QwenForCausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)
        if not cfg.tie_word_embeddings:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rope: RopeCache | None = None  # set by init_rope() once the device is known

    def init_rope(self, max_seq_len: int, device: torch.device) -> None:
        self.rope = RopeCache(self.cfg.head_dim, self.cfg.rope_theta, max_seq_len, device)

    def enable_triton(self, on: bool = True) -> None:
        """Route every RMSNorm through the fused Triton kernel (CUDA tensors only)."""
        for m in self.modules():
            if isinstance(m, RMSNorm):
                m.use_triton = on

    @property
    def device(self) -> torch.device:
        return self.model.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model.embed_tokens.weight.dtype

    def forward_flat(
        self,
        input_ids: torch.Tensor,  # [N]
        positions: torch.Tensor,  # [N], absolute position of each token in its sequence
        ctx: AttentionContext,
        logits_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns logits [N, V], or only for the rows in logits_idx.

        logits_idx matters: the vocab projection is H x V = 1024 x 151936 per
        token. During a prefill only the last token's logits are ever used.
        """
        assert self.rope is not None, "call init_rope() first"
        cos, sin = self.rope.get(positions, self.dtype)
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x, cos, sin, ctx)
        if logits_idx is not None:
            x = x[logits_idx]
        x = self.model.norm(x)
        if self.cfg.tie_word_embeddings:  # output projection reuses the embedding matrix
            return F.linear(x, self.model.embed_tokens.weight)
        return self.lm_head(x)

    def forward(
        self,
        input_ids: torch.Tensor,  # [B, T]
        start_pos: int = 0,
        kv_cache: ContiguousKVCache | None = None,
        last_only: bool = False,
    ) -> torch.Tensor:
        """Milestone-1 interface: logits [B, T, V] (or [B, 1, V] if last_only)."""
        B, T = input_ids.shape
        ctx = ContiguousContext(B, T, start_pos, kv_cache)
        positions = torch.arange(start_pos, start_pos + T, device=input_ids.device).repeat(B)
        idx = None
        if last_only:
            idx = torch.arange(B, device=input_ids.device) * T + (T - 1)
        logits = self.forward_flat(input_ids.reshape(-1), positions, ctx, idx)
        return logits.view(B, 1 if last_only else T, -1)
