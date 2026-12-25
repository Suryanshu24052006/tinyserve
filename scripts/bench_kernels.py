"""Milestone 6 benchmark: Triton kernels vs PyTorch references, on the GPU.

    python scripts/bench_kernels.py      # writes results/kernels.json

Method: 10 warmup runs, then 100 timed runs with CUDA events; we report the
median (robust to the odd slow run from clock changes). GPU clocks and
temperature are logged before and after. Each kernel also records its bytes
moved and FLOPs so scripts/roofline.py can place it on the roofline.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from tinyserve.config import ModelConfig
from tinyserve.gpuinfo import gpu_state
from tinyserve.kernels.paged_attention import paged_attention
from tinyserve.kernels.rmsnorm import rmsnorm
from tinyserve.model import rmsnorm_reference
from tinyserve.paged import PagedKVCache, build_batch

WARMUP, RUNS = 10, 100


def bench(fn) -> float:
    """Median milliseconds over RUNS runs."""
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(RUNS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


def qwen3_0_6b() -> ModelConfig:
    return ModelConfig(
        model_type="qwen3", vocab_size=151936, hidden_size=1024, intermediate_size=3072,
        num_layers=1, num_heads=16, num_kv_heads=8, head_dim=128, rms_norm_eps=1e-6,
        rope_theta=1e6, max_position_embeddings=40960, tie_word_embeddings=True,
        attention_bias=False, qk_norm=True,
    )  # fmt: skip


def main() -> None:
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    torch.manual_seed(0)
    dt = torch.bfloat16
    results = {"gpu_before": gpu_state(), "warmup": WARMUP, "runs": RUNS, "kernels": []}

    # RMSNorm: 4096 rows x 1024 hidden. Bytes = read x + write y (+ weight once).
    rows, h = 4096, 1024
    x = torch.randn(rows, h, device="cuda", dtype=dt)
    w = torch.randn(h, device="cuda", dtype=dt)
    nbytes = 2 * x.numel() * x.element_size() + w.numel() * w.element_size()
    flops = 4 * x.numel()  # square, sum, scale, weight
    for name, fn in [
        ("rmsnorm_torch", lambda: rmsnorm_reference(x, w, 1e-6)),
        ("rmsnorm_triton", lambda: rmsnorm(x, w, 1e-6)),
    ]:
        ms = bench(fn)
        results["kernels"].append(
            {"name": name, "shape": [rows, h], "ms": ms, "bytes": nbytes, "flops": flops,
             "gbps": nbytes / ms / 1e6, "gflops": flops / ms / 1e6}
        )  # fmt: skip

    # Decode attention: B sequences, 1 query token each, context L, Qwen3-0.6B heads.
    cfg = qwen3_0_6b()
    for batch, ctx_len, bs in [(16, 1024, 16), (32, 2048, 16), (64, 512, 16), (32, 2048, 32)]:
        nblk = batch * (ctx_len // bs + 1)
        cache = PagedKVCache(cfg, nblk, bs, "cuda", dt)
        cache.k.normal_()
        cache.v.normal_()
        work = []
        for _ in range(batch):
            table = [cache.allocator.allocate() for _ in range(-(-ctx_len // bs))]
            work.append((list(range(ctx_len)), table, ctx_len - 1, 1))
        q = torch.randn(batch, cfg.num_heads, cfg.head_dim, device="cuda", dtype=dt)
        k = torch.randn(batch, cfg.num_kv_heads, cfg.head_dim, device="cuda", dtype=dt)
        v = torch.randn_like(k)
        _, _, ref_ctx, _ = build_batch(cache, work, torch.device("cuda"), use_triton=False)
        _, _, tri_ctx, _ = build_batch(cache, work, torch.device("cuda"), use_triton=True)
        bt, ts, tp = tri_ctx.triton_meta
        kv_bytes = 2 * batch * ctx_len * cfg.num_kv_heads * cfg.head_dim * 2
        flops = 4 * batch * cfg.num_heads * ctx_len * cfg.head_dim  # QK^T and PV
        shape = {"batch": batch, "ctx": ctx_len, "block_size": bs}
        for name, fn in [
            ("paged_attn_torch_gather", lambda c=ref_ctx: c.attend(0, q, k, v)),
            ("paged_attn_triton", lambda c=cache: paged_attention(q, c.k[0], c.v[0], bt, ts, tp)),
        ]:
            ms = bench(fn)
            results["kernels"].append(
                {"name": name, "shape": shape, "ms": ms, "bytes": kv_bytes, "flops": flops,
                 "gbps": kv_bytes / ms / 1e6, "gflops": flops / ms / 1e6}
            )  # fmt: skip
        del cache

    results["gpu_after"] = gpu_state()
    Path("results").mkdir(exist_ok=True)
    Path("results/kernels.json").write_text(json.dumps(results, indent=2) + "\n")
    for r in results["kernels"]:
        print(f"{r['name']:28s} {str(r['shape']):45s} {r['ms']:8.4f} ms {r['gbps']:8.1f} GB/s")


if __name__ == "__main__":
    main()
