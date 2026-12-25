"""Iteration-level scheduler (Orca, Yu et al., OSDI 2022).

Static batching waits for every sequence in a batch to finish before starting
new ones, so short requests sit idle behind long ones. Orca's idea: schedule
per *iteration* (one forward pass). After every step, finished sequences leave
and waiting ones join, so the batch is always as full as memory allows.

Policy, each step:
  1. RUNNING sequences get their next token(s), decodes before unfinished
     chunked prefills. If one needs a block and the pool is empty, the newest
     running sequence is preempted (milestone 5).
  2. If nothing was preempted this step, SWAPPED sequences come back first,
  3. then WAITING sequences are admitted FCFS while the token budget,
     max_num_seqs and free KV blocks allow.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

from tinyserve.paged import PagedKVCache, blocks_needed
from tinyserve.sequence import SeqStatus, Sequence

Preemption = Literal["none", "recompute", "swap"]


@dataclass(frozen=True)
class SchedulerConfig:
    max_num_seqs: int = 64  # cap on concurrently running sequences
    max_num_batched_tokens: int = 2048  # token budget of one forward pass
    # Sarathi-Serve (Agrawal et al., OSDI 2024): split long prompts into chunks
    # that fill whatever budget the decodes leave. A 2000-token prefill then no
    # longer stalls every running decode for a whole long step.
    chunked_prefill: bool = False
    # "none": reserve each request's worst-case blocks at admission (safe, wasteful).
    # "recompute": on a full pool, drop the newest sequence's KV and re-prefill it later.
    # "swap": on a full pool, copy its KV to CPU memory and copy it back later.
    preemption: Preemption = "recompute"


class Scheduler:
    def __init__(self, cfg: SchedulerConfig, cache: PagedKVCache):
        self.cfg = cfg
        self.cache = cache
        self.alloc = cache.allocator
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.swapped: deque[Sequence] = deque()
        self.num_preemptions = 0
        self.num_swaps = 0

    def add(self, seq: Sequence) -> None:
        if blocks_needed(seq.max_len, self.cache.block_size) > self.alloc.num_blocks:
            raise ValueError(f"request needs more KV blocks than the whole pool ({seq})")
        if not self.cfg.chunked_prefill:
            # Without chunking a prefill must fit one step. A recompute-preempted
            # sequence re-prefills prompt + output, so then the worst case counts.
            longest = seq.max_len if self.cfg.preemption == "recompute" else seq.prompt_len
            if longest > self.cfg.max_num_batched_tokens:
                raise ValueError("sequence cannot fit in max_num_batched_tokens without chunking")
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running or self.swapped)

    # ---- helpers ---------------------------------------------------------------
    def _new_blocks(self, seq: Sequence, n_new: int) -> int:
        return blocks_needed(seq.num_computed + n_new, self.cache.block_size) - len(seq.block_table)

    def _grow(self, seq: Sequence, n_new: int) -> None:
        for _ in range(self._new_blocks(seq, n_new)):
            seq.block_table.append(self.alloc.allocate())

    def _chunk(self, seq: Sequence, budget: int) -> int:
        """Tokens of `seq` to run this step: all remaining, a budget-sized chunk, or 0."""
        if self.cfg.chunked_prefill:
            return min(seq.num_remaining, budget)
        return seq.num_remaining if seq.num_remaining <= budget else 0

    def _admissible_free(self) -> int:
        """Free blocks a new sequence may claim.

        With preemption="none" a running sequence must never find the pool
        empty, or the engine deadlocks, so each running sequence's worst case
        (prompt + max_new_tokens) stays reserved. Most requests stop early, so
        those reserved blocks sit empty: that waste is what preemption removes.
        """
        if self.cfg.preemption != "none":
            return self.alloc.num_free
        promised = sum(
            blocks_needed(s.max_len, self.cache.block_size) - len(s.block_table)
            for s in self.running
        )
        return self.alloc.num_free - promised

    def _need_for_admission(self, seq: Sequence, n: int) -> int:
        if self.cfg.preemption == "none":
            return blocks_needed(seq.max_len, self.cache.block_size)
        return self._new_blocks(seq, n)

    def _preempt(self, seq: Sequence) -> None:
        """Evict a running sequence to free its blocks."""
        self.running.remove(seq)
        seq.num_preemptions += 1
        self.num_preemptions += 1
        if self.cfg.preemption == "swap" and self.cache.can_swap_out(len(seq.block_table)):
            # Keeps the work done so far; costs 2 PCIe copies of its KV.
            seq.cpu_blocks = self.cache.swap_out(seq.block_table)
            seq.block_table = []
            seq.status = SeqStatus.SWAPPED
            self.swapped.append(seq)
            self.num_swaps += 1
        else:
            # Throw the KV away. Later, prompt + generated tokens are prefilled
            # again: compute instead of memory traffic. Front of the queue, so it
            # is not starved by newer arrivals.
            self.alloc.free_all(seq.block_table)
            seq.block_table = []
            seq.num_computed = 0
            seq.status = SeqStatus.WAITING
            self.waiting.appendleft(seq)

    # ---- the policy ------------------------------------------------------------
    def schedule(self) -> list[tuple[Sequence, int]]:
        """Returns (sequence, number of tokens to run) for this step."""
        budget = self.cfg.max_num_batched_tokens
        batch: list[tuple[Sequence, int]] = []
        preempted = False

        # 1. Running: decodes first (Sarathi's "stall-free" order), every step a
        # decode waits adds straight to inter-token latency.
        for seq in sorted(self.running, key=lambda s: s.num_remaining > 1):
            if seq.status is not SeqStatus.RUNNING:
                continue  # preempted as a victim earlier in this loop
            n = self._chunk(seq, budget)
            if n == 0:
                break
            while self._new_blocks(seq, n) > self.alloc.num_free:
                # LIFO victim: the most recently admitted sequence has done the
                # least work, so evicting it wastes the least.
                victim = next(
                    (s for s in reversed(self.running) if all(s is not b for b, _ in batch)),
                    None,
                )
                if victim is None:
                    break
                self._preempt(victim)
                preempted = True
                if victim is seq:
                    break
            if seq.status is not SeqStatus.RUNNING:
                continue
            self._grow(seq, n)
            batch.append((seq, n))
            budget -= n

        # A preemption means memory is tight: admitting anyone now would just
        # cause the next preemption.
        if preempted:
            return batch

        # 2. Swapped-out sequences return before new ones, oldest first.
        while self.swapped and budget > 0 and len(self.running) < self.cfg.max_num_seqs:
            seq = self.swapped[0]
            n = self._chunk(seq, budget)
            extra = blocks_needed(seq.num_computed + n, self.cache.block_size) - len(seq.cpu_blocks)
            if n == 0 or len(seq.cpu_blocks) + extra > self.alloc.num_free:
                break
            self.swapped.popleft()
            seq.block_table = self.cache.swap_in(seq.cpu_blocks)
            seq.cpu_blocks = []
            seq.status = SeqStatus.RUNNING
            self.running.append(seq)
            self._grow(seq, n)
            batch.append((seq, n))
            budget -= n

        # 3. New (or recompute-preempted) sequences, FCFS.
        while self.waiting and not self.swapped and len(self.running) < self.cfg.max_num_seqs:
            seq = self.waiting[0]
            n = self._chunk(seq, budget)
            if n == 0 or self._need_for_admission(seq, n) > self._admissible_free():
                break  # FCFS: later, smaller requests may not jump the queue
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
