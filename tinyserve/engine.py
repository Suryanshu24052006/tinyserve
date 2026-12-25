"""The engine loop: schedule -> build flat batch -> one forward -> sample -> update."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from tinyserve.model import QwenForCausalLM
from tinyserve.paged import PagedKVCache, build_batch
from tinyserve.scheduler import Scheduler, SchedulerConfig
from tinyserve.sequence import SamplingParams, Sequence


@dataclass(frozen=True)
class EngineConfig:
    block_size: int = 16
    num_gpu_blocks: int | None = None  # set this, or kv_cache_bytes
    kv_cache_bytes: int | None = None
    num_cpu_blocks: int = 0  # swap space for preemption="swap"
    use_triton: bool = False
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)


@dataclass
class StepOutput:
    seq: Sequence
    new_token: int | None  # None for a prefill chunk that did not reach the end
    finished: bool


class LLMEngine:
    def __init__(self, model: QwenForCausalLM, cfg: EngineConfig = EngineConfig(), seed: int = 0):
        self.model, self.cfg = model, cfg
        n = cfg.num_gpu_blocks
        if n is None:
            if cfg.kv_cache_bytes is None:
                raise ValueError("set num_gpu_blocks or kv_cache_bytes")
            n = PagedKVCache.num_blocks_for_bytes(
                model.cfg, cfg.kv_cache_bytes, cfg.block_size, model.dtype
            )
        self.cache = PagedKVCache(
            model.cfg, n, cfg.block_size, model.device, model.dtype, cfg.num_cpu_blocks
        )
        self.scheduler = Scheduler(cfg.scheduler, self.cache)
        self.gen = torch.Generator(device=model.device).manual_seed(seed)
        self.num_steps = 0
        if cfg.use_triton:
            model.enable_triton(True)

    def add_request(self, seq: Sequence) -> Sequence:
        if seq.max_len > self.model.rope.max_seq_len:
            raise ValueError(
                f"prompt + max_new_tokens exceeds max_seq_len {self.model.rope.max_seq_len}"
            )
        self.scheduler.add(seq)
        return seq

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    def _sample(self, logits: torch.Tensor, params: list[SamplingParams]) -> list[int]:
        greedy = logits.argmax(-1)
        temps = [p.temperature for p in params]
        if all(t == 0 for t in temps):
            return greedy.tolist()  # one host sync for the whole batch
        t = torch.tensor([max(x, 1e-5) for x in temps], device=logits.device)[:, None]
        probs = torch.softmax(logits.float() / t, dim=-1)
        sampled = torch.multinomial(probs, 1, generator=self.gen)[:, 0]
        is_greedy = torch.tensor([x == 0 for x in temps], device=logits.device)
        return torch.where(is_greedy, greedy, sampled).tolist()

    @torch.inference_mode()
    def step(self) -> list[StepOutput]:
        batch = self.scheduler.schedule()
        if not batch:
            return []
        work = [(s.token_ids, s.block_table, s.num_computed, n) for s, n in batch]
        ids, pos, ctx, last_rows = build_batch(
            self.cache, work, self.model.device, self.cfg.use_triton
        )
        # Only sequences whose step reaches the end of their tokens sample.
        sampling = [i for i, (s, n) in enumerate(batch) if s.num_computed + n == len(s.token_ids)]
        logits = self.model.forward_flat(ids, pos, ctx, last_rows[sampling])
        new_tokens = (
            self._sample(logits, [batch[i][0].params for i in sampling]) if sampling else []
        )
        now = time.perf_counter()
        self.num_steps += 1

        outputs, tok_of = [], dict(zip(sampling, new_tokens, strict=True))
        for i, (seq, n) in enumerate(batch):
            seq.num_computed += n
            tok = tok_of.get(i)
            finished = False
            if tok is not None:
                seq.token_ids.append(tok)
                seq.token_times.append(now)
                if seq.first_token_time is None:
                    seq.first_token_time = now
                eos = seq.params.eos_token_ids
                eos = self.model.cfg.eos_token_ids if eos is None else eos
                finished = len(seq.output_ids) >= seq.params.max_new_tokens or (
                    not seq.params.ignore_eos and tok in eos
                )
                if finished:
                    seq.finish_time = now
                    self.scheduler.finish(seq)
            outputs.append(StepOutput(seq, tok, finished))
        return outputs

    def generate(self, prompts: list[list[int]], params: SamplingParams) -> list[list[int]]:
        """Offline convenience: run everything to completion, outputs in input order."""
        seqs = [self.add_request(Sequence(p, params)) for p in prompts]
        while self.has_work():
            self.step()
        return [s.output_ids for s in seqs]
