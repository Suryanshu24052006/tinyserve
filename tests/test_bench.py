"""Milestone 8: metric definitions on hand-checkable inputs, and a harness smoke run."""

from __future__ import annotations

import math

import pytest
import torch

from tinyserve.bench.metrics import RequestRecord, mean_ci95, summarize, time_average


def test_ttft_tpot_itl_goodput():
    a = RequestRecord(0.0, 0.2, 0.5, [0.2, 0.3, 0.4, 0.5], 10, 4)  # ttft 200 ms, tpot 100 ms
    b = RequestRecord(1.0, 1.1, 1.13, [1.1, 1.12, 1.13], 10, 3)  # ttft 100 ms, tpot 15 ms
    s = summarize([a, b])
    assert math.isclose(s["ttft_mean_ms"], 150, rel_tol=1e-9)
    assert math.isclose(s["tpot_p50_ms"], (100 + 15) / 2, rel_tol=1e-9)
    assert s["goodput_frac"] == 0.5  # a misses the TPOT SLO
    assert math.isclose(s["itl_p50_ms"], 100, rel_tol=1e-6)  # gaps 100,100,100,20,10 ms
    assert math.isclose(s["duration_s"], 1.13)
    assert math.isclose(s["throughput_tok_s"], 7 / 1.13)


def test_time_average_step_function():
    samples = [(0.0, 2), (1.0, 4), (3.0, 0), (4.0, 0)]
    assert time_average(samples, 0.0, 4.0) == (2 * 1 + 4 * 2) / 4


def test_littles_law_on_a_deterministic_queue():
    """One request every second, each in the system for exactly 2.5 s: L must be 2.5."""
    recs = [RequestRecord(t, t + 0.5, t + 2.5, [t + 0.5, t + 2.5], 1, 2) for t in range(100)]
    events = sorted([(r.arrival, +1) for r in recs] + [(r.finish, -1) for r in recs])
    n, samples = 0, []
    for t, d in events:
        n += d
        samples.append((t, n))
    s = summarize(recs, samples)
    assert math.isclose(s["little_lambdaW"], 2.5, rel_tol=0.02)
    assert s["little_rel_err"] < 0.02


def test_mean_ci95():
    m, h = mean_ci95([1.0, 2.0, 3.0, 4.0, 5.0])
    assert m == 3.0
    assert math.isclose(h, 2.776 * math.sqrt(2.5) / math.sqrt(5), rel_tol=1e-6)


def test_harness_smoke(tiny_model_dir):
    from tinyserve import load_model
    from tinyserve.bench.harness import WorkloadConfig, make_workload, run_workload
    from tinyserve.engine import EngineConfig, LLMEngine
    from tinyserve.scheduler import SchedulerConfig

    model = load_model(tiny_model_dir, device="cpu", dtype=torch.float32, max_seq_len=256)
    sched = SchedulerConfig(max_num_batched_tokens=64, chunked_prefill=True)
    eng = LLMEngine(model, EngineConfig(block_size=8, num_gpu_blocks=40, scheduler=sched))
    wl_cfg = WorkloadConfig(rate=50, num_requests=12, input_len=(5, 40), output_len=(3, 20))
    wl = make_workload(wl_cfg, vocab_size=10**9)
    wl = [type(r)(r.arrival, [t % 256 for t in r.prompt_ids], r.output_len) for r in wl]
    records, samples = run_workload(eng, wl)
    assert len(records) == 12
    assert all(r.n_out == w.output_len for r, w in zip(records, wl, strict=True))
    assert all(r.ttft >= 0 and r.finish >= r.first_token for r in records)
    s = summarize(records, samples)
    assert 0 <= s["goodput_frac"] <= 1
    assert eng.cache.allocator.num_allocated == 0


def test_workload_is_seeded():
    from tinyserve.bench.harness import WorkloadConfig, make_workload

    a = make_workload(WorkloadConfig(rate=4, seed=3), 151936)
    b = make_workload(WorkloadConfig(rate=4, seed=3), 151936)
    c = make_workload(WorkloadConfig(rate=4, seed=4), 151936)
    assert a == b and a != c
    gaps = [y.arrival - x.arrival for x, y in zip(a, a[1:], strict=False)]
    assert pytest.approx(sum(gaps) / len(gaps), rel=0.35) == 1 / 4


def test_analyze_and_report_on_synthetic_sweep(tmp_path):
    """The analysis pipeline end to end on fake rows (values here are test data only)."""
    import csv
    import random

    from tinyserve.bench.analyze import run
    from tinyserve.bench.report import END, START, update_readme

    rng = random.Random(0)
    rows = []
    for kv in (1.0, 2.0):
        for bs in (8, 16):
            for mode in ("recompute", "swap"):
                for rate in (2.0, 8.0):
                    for seed in range(5):
                        g = max(0.0, min(1.0, 1 - rate / 10 + kv / 10 + rng.gauss(0, 0.05)))
                        rows.append({
                            "kv_gb": kv, "block_size": bs, "budget": 512, "preemption": mode,
                            "rate": rate, "seed": seed, "goodput_frac": g, "goodput_req_s": g,
                            "throughput_tok_s": 100.0, "ttft_p99_ms": 300.0, "tpot_p50_ms": 20.0,
                            "itl_p99_ms": 40.0, "preemptions": 0.0, "little_rel_err": 0.01,
                            "little_L": rate, "little_lambdaW": rate * 1.01,
                        })  # fmt: skip
    with open(tmp_path / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = run(tmp_path, tmp_path / "fig")
    assert s["num_runs"] == 80
    assert len(s["best_per_rate"]) == 4
    assert (tmp_path / "fig" / "goodput_vs_rate.png").exists()

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{START}\nold\n{END}\noutro\n", encoding="utf-8")
    update_readme(readme, tmp_path)
    text = readme.read_text(encoding="utf-8")
    assert "old" not in text and "Best configuration per arrival rate" in text
    assert "Grid run: KV GB 1, 2; block size 8, 16" in text and "seeds 0, 1, 2, 3, 4" in text
    assert text.startswith("intro") and text.endswith("outro\n")
