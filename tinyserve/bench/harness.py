"""Open-loop load generator that drives the engine in-process.

Open loop: arrivals follow a Poisson process (exponential inter-arrival gaps)
fixed in advance by the seed, whatever the engine is doing. A closed-loop
client (send the next request when one finishes) would slow down exactly when
the server does and hide queueing delay, the thing we want to measure.

Each request's arrival_time is its *scheduled* time, not the moment the loop
got around to adding it, so time spent waiting behind a long engine step
counts towards TTFT.

In-process instead of over HTTP: the sweep runs hundreds of configurations,
and HTTP/JSON overhead would add noise unrelated to scheduling. The server
reuses the same engine, so the scheduling behaviour is identical.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from tinyserve.bench.metrics import RequestRecord
from tinyserve.engine import LLMEngine
from tinyserve.sequence import SamplingParams, Sequence


@dataclass(frozen=True)
class WorkloadConfig:
    rate: float  # mean arrivals per second
    num_requests: int = 100
    input_len: tuple[int, int] = (64, 512)  # uniform, inclusive
    output_len: tuple[int, int] = (32, 256)
    seed: int = 0


@dataclass(frozen=True)
class Request:
    arrival: float  # seconds after the start
    prompt_ids: list[int]
    output_len: int


def make_workload(cfg: WorkloadConfig, vocab_size: int) -> list[Request]:
    rng = np.random.default_rng(cfg.seed)
    arrivals = np.cumsum(rng.exponential(1.0 / cfg.rate, cfg.num_requests))
    reqs = []
    for t in arrivals:
        n_in = int(rng.integers(cfg.input_len[0], cfg.input_len[1] + 1))
        n_out = int(rng.integers(cfg.output_len[0], cfg.output_len[1] + 1))
        # Random token ids: attention cost depends on lengths, not on the text.
        prompt = rng.integers(1000, min(vocab_size, 100_000), n_in).tolist()
        reqs.append(Request(float(t), prompt, n_out))
    return reqs


def warmup(engine: LLMEngine, vocab_size: int) -> None:
    """CUDA context, allocator pools and kernel compilation, outside the timing."""
    wl = make_workload(WorkloadConfig(rate=1000, num_requests=4, seed=12345), vocab_size)
    engine.generate(
        [r.prompt_ids[:64] for r in wl], SamplingParams(max_new_tokens=8, ignore_eos=True)
    )


def run_workload(
    engine: LLMEngine, workload: list[Request]
) -> tuple[list[RequestRecord], list[tuple[float, int]]]:
    """Returns per-request records and (time, requests in system) samples."""
    sched = engine.scheduler
    seqs: list[Sequence] = []
    samples: list[tuple[float, int]] = []
    t0 = time.perf_counter()
    i = 0
    while i < len(workload) or engine.has_work():
        now = time.perf_counter()
        while i < len(workload) and t0 + workload[i].arrival <= now:
            r = workload[i]
            params = SamplingParams(max_new_tokens=r.output_len, ignore_eos=True)
            seqs.append(engine.add_request(Sequence(r.prompt_ids, params, t0 + r.arrival)))
            i += 1
        n_sys = len(sched.waiting) + len(sched.running) + len(sched.swapped)
        samples.append((now, n_sys))
        if not engine.has_work():
            time.sleep(max(0.0, t0 + workload[i].arrival - time.perf_counter()))
            continue
        engine.step()
    samples.append((time.perf_counter(), 0))
    records = [
        RequestRecord(s.arrival_time, s.first_token_time, s.finish_time, s.token_times,
                      s.prompt_len, len(s.output_ids), s.num_preemptions)
        for s in seqs
    ]  # fmt: skip
    return records, samples
