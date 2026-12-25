"""Iteration-level scheduler (Orca, Yu et al., OSDI 2022).

Static batching waits for every sequence in a batch to finish before starting
new ones, so short requests sit idle behind long ones. Orca's idea: schedule
per *iteration* (one forward pass). After every step, finished sequences leave
and waiting ones join, so the batch is always as full as memory allows.

Policy, each step:
  1. every RUNNING sequence gets its next token(s), oldest first;
  2. then WAITING sequences are admitted FCFS while the token budget,
     max_num_seqs and free KV blocks allow.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from tinyserve.paged import PagedKVCache, blocks_needed
from tinyserve.sequence import SeqStatus, Sequence


@dataclass(frozen=True)
class SchedulerConfig:
    max_num_seqs: int = 64  # cap on concurrently running sequences
    max_num_batched_tokens: int = 2048  # token budget of one forward pass
    # Sarathi-Serve (Agrawal et al., OSDI 2024): split long prompts into chunks
    # that fill whatever budget the decodes leave. A 2000-token prefill then no
    # longer stalls every running decode for a whole long step.
    chunked_prefill: bool = False


class Scheduler:
    def __init__(self, cfg: SchedulerConfig, cache: PagedKVCache):
        self.cfg = cfg
        self.cache = cache
        self.alloc = cache.allocator
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []

    def add(self, seq: Sequence) -> None:
        if blocks_needed(seq.max_len, self.cache.block_size) > self.alloc.num_blocks:
            raise ValueError(f"request needs more KV blocks than the whole pool ({seq})")
        if not self.cfg.chunked_prefill and seq.prompt_len > self.cfg.max_num_batched_tokens:
            raise ValueError("prompt longer than max_num_batched_tokens")
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def _grow(self, seq: Sequence, n_new: int) -> None:
        for _ in range(
            blocks_needed(seq.num_computed + n_new, self.cache.block_size) - len(seq.block_table)
        ):
            seq.block_table.append(self.alloc.allocate())

    def _reserved_free(self) -> int:
        """Free blocks not already promised to running sequences' future tokens.

        Without preemption (added in milestone 5) a running sequence must never
        find the pool empty when it needs its next block, or the engine
        deadlocks. So admission reserves each sequence's *worst case*
        (prompt + max_new_tokens) up front. Safe, but wasteful: most requests
        stop early, and the reserved blocks sit empty meanwhile.
        """
        promised = sum(
            blocks_needed(s.max_len, self.cache.block_size) - len(s.block_table)
            for s in self.running
        )
        return self.alloc.num_free - promised

    def _chunk(self, seq: Sequence, budget: int) -> int:
        """Tokens of `seq` to run this step: all remaining, a budget-sized chunk, or 0."""
        if self.cfg.chunked_prefill:
            return min(seq.num_remaining, budget)
        return seq.num_remaining if seq.num_remaining <= budget else 0

    def schedule(self) -> list[tuple[Sequence, int]]:
        """Returns (sequence, number of tokens to run) for this step."""
        budget = self.cfg.max_num_batched_tokens
        batch: list[tuple[Sequence, int]] = []
        # Decodes first (Sarathi's "stall-free" order): they are 1 token each and
        # every step they wait adds directly to inter-token latency. Unfinished
        # chunked prefills come second.
        order = sorted(self.running, key=lambda s: s.num_remaining > 1)
        for seq in order:
            n = self._chunk(seq, budget)
            if n == 0:
                break
            self._grow(seq, n)
            batch.append((seq, n))
            budget -= n
        while self.waiting and len(self.running) < self.cfg.max_num_seqs:
            seq = self.waiting[0]
            n = self._chunk(seq, budget)
            if n == 0 or blocks_needed(seq.max_len, self.cache.block_size) > self._reserved_free():
                break  # FCFS: do not let later, smaller requests jump the queue
            self.waiting.popleft()
            seq.status = SeqStatus.RUNNING
            self.running.append(seq)
            self._grow(seq, n)
            batch.append((seq, n))
            budget -= n
        return batch

    def finish(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self.alloc.free_all(seq.block_table)
        seq.block_table = []
        seq.status = SeqStatus.FINISHED
