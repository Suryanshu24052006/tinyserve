"""Fused RMSNorm: one kernel instead of PyTorch's chain of elementwise ops.

The PyTorch version (to fp32, square, mean, add eps, rsqrt, multiply, cast,
multiply by weight) launches several kernels and writes intermediates to
memory between them. RMSNorm does almost no math per byte, so it is purely
memory-bound: the fused kernel reads each row once and writes it once.

One program per row; the whole row (hidden_size <= a few thousand) fits in
registers, so no loop is needed.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(X, W, Y, stride_x, stride_y, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N  # padded lanes are 0, so they add nothing
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0)
    # Same rounding order as HF: normalise in fp32, cast to the input dtype, then scale.
    y = (x * rstd).to(w.dtype) * w
    tl.store(Y + row * stride_y + cols, y, mask=mask)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    y = torch.empty(x2.shape, dtype=x.dtype, device=x.device)
    n = x2.shape[1]
    block = triton.next_power_of_2(n)
    num_warps = min(max(block // 256, 1), 8)
    _rmsnorm_kernel[(x2.shape[0],)](
        x2, w, y, x2.stride(0), y.stride(0), n, eps, BLOCK=block, num_warps=num_warps
    )
    return y.view(shape)
