"""The research experiment: which scheduler settings maximise goodput when only
1-2 GB of VRAM is left for the KV cache?

    python scripts/sweep.py ~/models/Qwen3-0.6B              # full grid
    python scripts/sweep.py ~/models/Qwen3-0.6B --quick      # smoke run, ~5 min

Grid: kv_cache_gb x block_size x token budget x preemption mode x arrival rate,
each repeated over 5 seeds (different Poisson arrivals and lengths). One CSV row
per run is appended to results/sweep.csv; re-running skips rows already there,
so an interrupted sweep resumes where it stopped.
"""

from __future__ import annotations

import argparse
import csv
import gc
import itertools
from pathlib import Path

import torch

from tinyserve.bench.harness import WorkloadConfig, make_workload, run_workload, warmup
from tinyserve.bench.metrics import summarize
from tinyserve.engine import EngineConfig, LLMEngine
from tinyserve.gpuinfo import gpu_state
from tinyserve.scheduler import SchedulerConfig
from tinyserve.weights import load_model

KEYS = ["kv_gb", "block_size", "budget", "preemption", "rate", "seed"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("--out", default="results/sweep.csv")
    p.add_argument("--kv-gb", type=float, nargs="+", default=[1.0, 2.0])
    p.add_argument("--block-sizes", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--budgets", type=int, nargs="+", default=[256, 1024])
    p.add_argument("--preemption", nargs="+", default=["recompute", "swap"])
    p.add_argument("--rates", type=float, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--num-requests", type=int, default=100)
    p.add_argument("--triton", action="store_true")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if a.quick:
        a.kv_gb, a.block_sizes, a.budgets, a.preemption = [1.0], [16], [512], ["recompute"]
        a.rates, a.seeds, a.num_requests = [2, 8], 2, 30

    model = load_model(a.model_dir, device="cuda", dtype=torch.bfloat16)
    vocab = model.cfg.vocab_size
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open() as f:
            done = {tuple(r[k] for k in KEYS) for r in csv.DictReader(f)}

    grid = list(itertools.product(a.kv_gb, a.block_sizes, a.budgets, a.preemption, a.rates))
    writer, f = None, None
    for i, (kv_gb, bs, budget, mode, rate) in enumerate(grid):
        for seed in range(a.seeds):
            key = tuple(str(x) for x in (kv_gb, bs, budget, mode, rate, seed))
            if key in done:
                continue
            cfg = EngineConfig(
                block_size=bs,
                kv_cache_bytes=int(kv_gb * 2**30),
                num_cpu_blocks=int(4 * 2**30 // (model.cfg.kv_bytes_per_token(model.dtype) * bs))
                if mode == "swap"
                else 0,
                use_triton=a.triton,
                scheduler=SchedulerConfig(
                    max_num_seqs=256,
                    max_num_batched_tokens=budget,
                    chunked_prefill=True,
                    preemption=mode,
                ),
            )
            engine = LLMEngine(model, cfg)
            warmup(engine, vocab)
            wl = make_workload(
                WorkloadConfig(rate=rate, num_requests=a.num_requests, seed=seed), vocab
            )
            records, samples = run_workload(engine, wl)
            s = summarize(records, samples)
            gpu = gpu_state() or {}
            row = dict(zip(KEYS, key, strict=True)) | s | {
                "num_gpu_blocks": engine.cache.num_blocks,
                "gpu_sm_clock": gpu.get("clocks.sm"),
                "gpu_temp_c": gpu.get("temperature.gpu"),
            }  # fmt: skip
            if writer is None:
                new = not out.exists()
                f = out.open("a", newline="")
                writer = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(
                f"[{i + 1}/{len(grid)}] kv={kv_gb}GB bs={bs} budget={budget} {mode:9s} "
                f"rate={rate:5.1f} seed={seed}: goodput={s['goodput_frac']:.2f} "
                f"ttft_p99={s['ttft_p99_ms']:.0f}ms tpot_p50={s['tpot_p50_ms']:.1f}ms "
                f"preempt={s['preemptions']}"
            )
            del engine
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
