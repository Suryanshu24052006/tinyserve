"""Milestones 3-5: the batched engine must produce exactly what single-sequence
greedy decoding produces, whatever the scheduler does in between."""

from __future__ import annotations

import random

import pytest
import torch

from tinyserve import greedy_generate, load_model
from tinyserve.engine import EngineConfig, LLMEngine
from tinyserve.scheduler import SchedulerConfig
from tinyserve.sequence import SamplingParams, Sequence


@pytest.fixture(scope="module")
def ours(tiny_model_dir):
    return load_model(tiny_model_dir, device="cpu", dtype=torch.float32, max_seq_len=256)


def _prompts(n, vocab, seed=0):
    rng = random.Random(seed)
    return [[rng.randrange(vocab) for _ in range(rng.randint(3, 40))] for _ in range(n)]


@pytest.fixture(scope="module")
def expected(ours):
    prompts = _prompts(12, ours.cfg.vocab_size)
    lens = [random.Random(i).randint(4, 30) for i in range(len(prompts))]
    refs = [
        greedy_generate(ours, p, n, eos_token_ids=()) for p, n in zip(prompts, lens, strict=True)
    ]
    return prompts, lens, refs


def _run(ours, expected, cfg: EngineConfig, stagger: bool = True):
    prompts, lens, refs = expected
    eng = LLMEngine(ours, cfg)
    seqs, pending = [], list(zip(prompts, lens, strict=True))
    # Requests join mid-flight: one new request every other step.
    while pending or eng.has_work():
        if pending and (not stagger or eng.num_steps % 2 == 0):
            p, n = pending.pop(0)
            seqs.append(
                eng.add_request(Sequence(p, SamplingParams(max_new_tokens=n, ignore_eos=True)))
            )
        eng.step()
    assert [s.output_ids for s in seqs] == refs
    assert eng.cache.allocator.num_allocated == 0, "blocks leaked"
    return eng, seqs


def test_continuous_batching_matches_single_sequence(ours, expected):
    _run(ours, expected, EngineConfig(block_size=8, num_gpu_blocks=256))


def test_all_at_once(ours, expected):
    _run(ours, expected, EngineConfig(block_size=16, num_gpu_blocks=256), stagger=False)


def test_small_pool_and_seq_cap_still_correct(ours, expected):
    sched = SchedulerConfig(max_num_seqs=3, max_num_batched_tokens=64)
    _run(ours, expected, EngineConfig(block_size=8, num_gpu_blocks=24, scheduler=sched))


def test_batch_mixes_prefill_and_decode(ours):
    eng = LLMEngine(ours, EngineConfig(block_size=8, num_gpu_blocks=64))
    eng.add_request(Sequence([1, 2, 3], SamplingParams(max_new_tokens=10, ignore_eos=True)))
    eng.step()
    eng.add_request(Sequence(list(range(20)), SamplingParams(max_new_tokens=5, ignore_eos=True)))
    sizes = sorted(n for _, n in eng.scheduler.schedule())
    assert sizes == [1, 20]  # one decode token + one full prefill in the same step


def test_oversized_request_rejected(ours):
    eng = LLMEngine(ours, EngineConfig(block_size=8, num_gpu_blocks=2))
    with pytest.raises(ValueError):
        eng.add_request(Sequence([1] * 10, SamplingParams(max_new_tokens=10)))


# ---- milestone 4: chunked prefill -------------------------------------------


@pytest.mark.parametrize("budget", [5, 16, 33])
def test_chunked_prefill_matches(ours, expected, budget):
    sched = SchedulerConfig(max_num_batched_tokens=budget, chunked_prefill=True)
    _run(ours, expected, EngineConfig(block_size=8, num_gpu_blocks=256, scheduler=sched))


def test_chunked_prefill_respects_budget_and_puts_decodes_first(ours):
    sched = SchedulerConfig(max_num_batched_tokens=8, chunked_prefill=True)
    eng = LLMEngine(ours, EngineConfig(block_size=8, num_gpu_blocks=64, scheduler=sched))
    a = eng.add_request(Sequence([1, 2, 3], SamplingParams(max_new_tokens=20, ignore_eos=True)))
    eng.step()  # a: prefill done, now decoding
    b = eng.add_request(Sequence(list(range(30)), SamplingParams(max_new_tokens=2)))
    batch = eng.scheduler.schedule()
    assert batch[0] == (a, 1)  # decode goes first ...
    assert batch[1] == (b, 7)  # ... and the 30-token prompt gets the 7 tokens left
    assert sum(n for _, n in batch) <= 8


# ---- milestone 5: preemption ------------------------------------------------


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("mode", ["recompute", "swap", "none"])
def test_preemption_keeps_output_identical(ours, expected, mode, chunked):
    """A pool of 12 blocks x 8 slots cannot hold 12 requests of up to 70 tokens,
    so with preemption on, sequences get evicted and resumed many times."""
    sched = SchedulerConfig(max_num_batched_tokens=128, chunked_prefill=chunked, preemption=mode)
    cfg = EngineConfig(block_size=8, num_gpu_blocks=12, num_cpu_blocks=64, scheduler=sched)
    eng, seqs = _run(ours, expected, cfg, stagger=False)
    s = eng.scheduler
    if mode == "none":
        assert s.num_preemptions == 0
    else:
        assert s.num_preemptions > 0
    if mode == "swap":
        assert s.num_swaps > 0
        assert eng.cache.cpu_allocator.num_allocated == 0, "CPU blocks leaked"


def test_swap_falls_back_to_recompute_without_cpu_space(ours, expected):
    sched = SchedulerConfig(max_num_batched_tokens=128, preemption="swap")
    cfg = EngineConfig(block_size=8, num_gpu_blocks=12, num_cpu_blocks=0, scheduler=sched)
    eng, _ = _run(ours, expected, cfg, stagger=False)
    assert eng.scheduler.num_preemptions > 0 and eng.scheduler.num_swaps == 0
