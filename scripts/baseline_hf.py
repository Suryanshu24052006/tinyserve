"""Baseline: Hugging Face generate(), one request at a time (no batching), on the
same seeded Poisson workloads as the sweep. Requests queue FCFS while the one
before them generates, exactly as a naive server would behave.

    python scripts/baseline_hf.py ~/models/Qwen3-0.6B   # -> results/baseline_hf.csv
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from transformers.generation.streamers import BaseStreamer

from tinyserve.bench.harness import WorkloadConfig, make_workload
from tinyserve.bench.metrics import RequestRecord, summarize


class TimingStreamer(BaseStreamer):
    """generate() calls put() with the prompt first, then once per new token."""

    def __init__(self):
        self.times: list[float] = []
        self._seen_prompt = False

    def put(self, value):
        if not self._seen_prompt:
            self._seen_prompt = True
            return
        torch.cuda.synchronize()
        self.times.append(time.perf_counter())

    def end(self):
        pass


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("--rates", type=float, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--num-requests", type=int, default=100)
    p.add_argument("--out", default="results/baseline_hf.csv")
    a = p.parse_args()

    model = AutoModelForCausalLM.from_pretrained(a.model_dir, torch_dtype=torch.bfloat16).cuda()
    model.eval()
    vocab = model.config.vocab_size
    rows = []
    for rate in a.rates:
        for seed in range(a.seeds):
            wl = make_workload(
                WorkloadConfig(rate=rate, num_requests=a.num_requests, seed=seed), vocab
            )
            model.generate(torch.tensor([wl[0].prompt_ids[:32]], device="cuda"), max_new_tokens=4)
            t0 = time.perf_counter()
            records = []
            for r in wl:
                arrival = t0 + r.arrival
                time.sleep(max(0.0, arrival - time.perf_counter()))  # idle until it arrives
                st = TimingStreamer()
                ids = torch.tensor([r.prompt_ids], device="cuda")
                with torch.inference_mode():
                    model.generate(ids, max_new_tokens=r.output_len, min_new_tokens=r.output_len,
                                   do_sample=False, streamer=st)  # fmt: skip
                records.append(RequestRecord(arrival, st.times[0], st.times[-1], st.times,
                                             len(r.prompt_ids), len(st.times)))  # fmt: skip
            s = summarize(records)
            rows.append({"rate": rate, "seed": seed, **s})
            print(f"HF rate={rate} seed={seed}: goodput={s['goodput_frac']:.2f} "
                  f"ttft_p99={s['ttft_p99_ms']:.0f}ms")  # fmt: skip
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
