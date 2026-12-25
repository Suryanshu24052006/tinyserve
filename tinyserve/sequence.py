"""A request's state as it moves through the engine."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from enum import Enum, auto


class SeqStatus(Enum):
    WAITING = auto()  # queued, holds no KV blocks
    RUNNING = auto()  # holds GPU blocks, scheduled every step
    SWAPPED = auto()  # preempted, its KV blocks live in CPU memory
    FINISHED = auto()


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 128
    temperature: float = 0.0  # 0 = greedy
    eos_token_ids: tuple[int, ...] | None = None  # None = the model's own EOS ids
    ignore_eos: bool = False  # benchmarks force a fixed output length


_ids = itertools.count()


class Sequence:
    """token_ids holds prompt + generated tokens. num_computed counts the prefix
    whose K/V are already in the cache.

    That one invariant drives everything: a step runs
    token_ids[num_computed : num_computed + n]. When the step reaches the end
    of token_ids, the logits of the last token give the next token. A prefill
    is a step with large n, a decode is n = 1, a chunked prefill is several
    steps, and a recompute-preemption is simply num_computed = 0.
    """

    def __init__(
        self, prompt_ids: list[int], params: SamplingParams, arrival_time: float | None = None
    ):
        if not prompt_ids:
            raise ValueError("empty prompt")
        self.seq_id = next(_ids)
        self.params = params
        self.prompt_len = len(prompt_ids)
        self.token_ids = list(prompt_ids)
        self.num_computed = 0
        self.block_table: list[int] = []
        self.cpu_blocks: list[int] = []
        self.status = SeqStatus.WAITING
        self.arrival_time = time.perf_counter() if arrival_time is None else arrival_time
        self.first_token_time: float | None = None
        self.token_times: list[float] = []
        self.finish_time: float | None = None
        self.num_preemptions = 0

    @property
    def output_ids(self) -> list[int]:
        return self.token_ids[self.prompt_len :]

    @property
    def num_remaining(self) -> int:
        """Tokens not yet in the cache (1 for a sequence in steady decode)."""
        return len(self.token_ids) - self.num_computed

    @property
    def max_len(self) -> int:
        return self.prompt_len + self.params.max_new_tokens

    def __repr__(self) -> str:
        return (
            f"Seq({self.seq_id}, {self.status.name}, len={len(self.token_ids)}, "
            f"computed={self.num_computed}, blocks={len(self.block_table)})"
        )
