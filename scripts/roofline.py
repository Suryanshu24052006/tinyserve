"""Roofline (Williams et al., CACM 2009): attainable = min(peak FLOP/s, BW x AI).

    python scripts/roofline.py --measure     # GPU: measure the two roofs
    python scripts/roofline.py               # plot results/kernels.json on them

The roofs are *measured* on this GPU, not copied from a spec sheet: a laptop
GPU's sustained clocks depend on its power limit and cooling.
  peak bandwidth: a large device-to-device copy (reads + writes)
  peak compute:   a large bf16 matmul
Output: results/roofline_peaks.json, docs/figures/roofline.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _bench_ms(fn, warmup=10, runs=50):
    import statistics

    import torch

    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def measure_peaks() -> dict:
    import torch

    from tinyserve.gpuinfo import gpu_state

    n = 256 * 1024 * 1024  # 512 MB of bf16
    src = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    dst = torch.empty_like(src)
    ms = _bench_ms(lambda: dst.copy_(src))
    bw = 2 * src.nbytes / ms / 1e6  # GB/s, read + write

    m = 8192
    a = torch.randn(m, m, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(m, m, dtype=torch.bfloat16, device="cuda")
    ms = _bench_ms(lambda: a @ b, runs=20)
    flops = 2 * m**3 / ms / 1e6  # GFLOP/s
    return {"peak_gbps": bw, "peak_gflops": flops, "gpu": gpu_state()}


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    peaks = json.loads(Path("results/roofline_peaks.json").read_text())
    kernels = json.loads(Path("results/kernels.json").read_text())["kernels"]
    bw, pk = peaks["peak_gbps"], peaks["peak_gflops"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ai = [2**i for i in range(-4, 11)]
    ax.plot(ai, [min(pk, bw * x) for x in ai], color="black", lw=1.5, label="roofline")
    ax.axvline(pk / bw, color="grey", ls=":", lw=1)
    colors = {"torch": "#888888", "triton": "#2a6fdb"}
    for k in kernels:
        x = k["flops"] / k["bytes"]
        impl = "triton" if "triton" in k["name"] else "torch"
        ax.scatter(x, k["gflops"], color=colors[impl], s=30, zorder=3)
        ax.annotate(k["name"].replace("_", " "), (x, k["gflops"]), fontsize=7,
                    xytext=(4, -3), textcoords="offset points")  # fmt: skip
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title(f"Roofline, measured: {bw:.0f} GB/s, {pk / 1000:.1f} TFLOP/s bf16")
    ax.grid(True, which="both", alpha=0.2)
    out = Path("docs/figures/roofline.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--measure", action="store_true")
    args = p.parse_args()
    if args.measure:
        Path("results").mkdir(exist_ok=True)
        peaks = measure_peaks()
        Path("results/roofline_peaks.json").write_text(json.dumps(peaks, indent=2) + "\n")
        print(peaks)
    plot()
