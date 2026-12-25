"""Attention that reads K/V straight out of the paged cache, with online softmax.

Grid: one program per (query token, query head). Each program walks its
sequence's block table one KV block at a time and keeps a running softmax
(Milakov & Gimelshein 2018), the same rescaling trick FlashAttention uses:

    m_new = max(m, max_j s_j)                    running max of the scores
    l     = l * exp(m - m_new) + sum_j exp(s_j - m_new)
    acc   = acc * exp(m - m_new) + sum_j exp(s_j - m_new) * v_j
    out   = acc / l                              after the last block

So the full score row is never materialised and K/V are never gathered into a
contiguous copy (the reference path's cost). Scores and accumulators are fp32.

The causal mask is per token: a token at position p sees keys 0..p of its own
sequence. That one rule covers decode (1 token, sees everything) and prefill
chunks alike.

This kernel targets decode, which dominates serving time and is memory-bound:
each program streams K and V once. For long prefills a tiled kernel
(FlashAttention-2 style, many queries per program and tl.dot) would reuse each
K/V tile across queries; that is left as future work and noted in the README.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attn_kernel(
    Q, K, V, O, BlockTables, TokSeq, TokPos, scale,
    stride_qn, stride_qh,
    stride_kb, stride_kt, stride_kh,
    stride_on, stride_oh,
    stride_bt,
    GROUP: tl.constexpr, BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
):  # fmt: skip
    tok = tl.program_id(0)
    h = tl.program_id(1)
    kvh = h // GROUP  # GQA: query head h reads KV head h // GROUP
    seq = tl.load(TokSeq + tok)
    ctx = tl.load(TokPos + tok) + 1  # causal: keys 0..pos

    d = tl.arange(0, HEAD_DIM)
    offs = tl.arange(0, BLOCK_SIZE)
    q = tl.load(Q + tok * stride_qn + h * stride_qh + d).to(tl.float32) * scale

    neg_inf = tl.full([BLOCK_SIZE], float("-inf"), tl.float32)
    m_i = tl.max(neg_inf, axis=0)  # scalar -inf, typed so the loop-carried value is stable
    l_i = tl.sum(tl.zeros([BLOCK_SIZE], tl.float32), axis=0)
    acc = tl.zeros([HEAD_DIM], tl.float32)

    for b in range(0, tl.cdiv(ctx, BLOCK_SIZE)):
        blk = tl.load(BlockTables + seq * stride_bt + b).to(tl.int64)
        t = b * BLOCK_SIZE + offs
        valid = t < ctx
        kv_off = blk * stride_kb + offs[:, None] * stride_kt + kvh * stride_kh + d[None, :]
        k = tl.load(K + kv_off, mask=valid[:, None], other=0.0).to(tl.float32)
        s = tl.sum(k * q[None, :], axis=1)  # [BLOCK_SIZE] scores
        s = tl.where(valid, s, neg_inf)
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)  # rescales everything accumulated so far
        p = tl.exp(s - m_new)
        v = tl.load(V + kv_off, mask=valid[:, None], other=0.0).to(tl.float32)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    out = acc / l_i
    tl.store(O + tok * stride_on + h * stride_oh + d, out.to(O.dtype.element_ty))


def paged_attention(
    q: torch.Tensor,  # [N, nh, d]
    k_cache: torch.Tensor,  # [num_blocks, block_size, nkv, d] (one layer)
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,  # [num_seqs, max_blocks] int32
    tok_seq: torch.Tensor,  # [N] int32, which sequence each token belongs to
    tok_pos: torch.Tensor,  # [N] int32, its position in that sequence
) -> torch.Tensor:
    N, nh, d = q.shape
    _, bs, nkv, _ = k_cache.shape
    q = q.contiguous()
    o = torch.empty_like(q)
    _paged_attn_kernel[(N, nh)](
        q, k_cache, v_cache, o, block_tables, tok_seq, tok_pos, d**-0.5,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        o.stride(0), o.stride(1),
        block_tables.stride(0),
        GROUP=nh // nkv, BLOCK_SIZE=bs, HEAD_DIM=d,
    )  # fmt: skip
    return o
