# The math behind TinyServe

## 1. KV-cache size

For every token, every layer stores one key vector and one value vector per KV head:

```
KV bytes per token = 2 × L × n_kv × d × b
```

- `2`: one K and one V
- `L`: layers, `n_kv`: KV heads, `d`: head_dim (all read from `config.json`)
- `b`: bytes per element (2 for bf16/fp16)

Qwen3-0.6B: L = 28, n_kv = 8, d = 128, b = 2, so 2 × 28 × 8 × 128 × 2 = 114,688 B = 112 KiB per token.

The model has 16 query heads but only 8 KV heads (grouped-query attention). With one KV head per
query head the cache would be twice as large. GQA exists mainly to shrink this number, since the
cache, not the weights, limits how many sequences fit.

### Maximum concurrent sequences

With `M` bytes for the cache and sequences of up to `N` tokens:

```
max tokens in cache = floor(M / KV bytes per token)
max concurrent seqs = floor(M / (KV bytes per token × N))
```

Example: M = 1.5 GiB, N = 2048 → floor(1,610,612,736 / 114,688) = 14,043 tokens → 6 sequences.

`PagedKVCache.num_blocks_for_bytes` computes the pool size from exactly this formula.

## 2. Paged-cache waste

A contiguous cache reserves `N_max` slots per sequence up front. A sequence that ends at length
`n` wastes `N_max − n` slots, which can be most of the reservation.

A paged cache gives a sequence `ceil(n / B)` blocks of `B` slots. Only the last block can be
partly empty, so

```
internal waste = ceil(n / B) · B − n  ≤  B − 1   tokens per sequence
```

Across `S` running sequences the waste is at most `S (B − 1)` slots, independent of `N_max`. There
is no external fragmentation: any free block can serve any sequence, because the block table
handles the indirection.

The trade-off with block size `B`:

- **Small B:** less waste, but longer block tables, more indirection per token in the attention
  kernel, and smaller memory transactions.
- **Large B:** less overhead per token, but up to `B − 1` wasted slots per sequence. With 1 GB of
  KV and short requests, that waste competes directly with admitting another sequence.

The sweep measures where this balance falls on this GPU.

## 3. Online softmax (Milakov & Gimelshein, 2018)

Softmax over scores `s_1..s_n` is `p_j = exp(s_j − m) / Σ_k exp(s_k − m)`, where `m = max s`
(subtracting `m` prevents overflow). The naive algorithm makes three passes: find `m`, sum the
exponentials, then normalise. Online softmax keeps a running max `m` and a running denominator
`l`, and fixes `l` whenever the max changes:

```
m_new = max(m, s_j)
l     = l · exp(m − m_new) + exp(s_j − m_new)
m     = m_new
```

**Invariant:** after processing `j` scores, `l = Σ_{k≤j} exp(s_k − m)`.

**Proof by induction:** multiplying by `exp(m − m_new)` rescales every earlier term from `m` to
`m_new`, and the new term is added already relative to `m_new`.

## 4. FlashAttention rescaling

Attention output is `o = Σ_j p_j v_j`. The same trick applies to the weighted sum: keep an
unnormalised accumulator and rescale it whenever the max changes. Processing keys in tiles of `B`
(one KV block in `kernels/paged_attention.py`):

```
m_new = max(m, max_j s_j)
α     = exp(m − m_new)
l     = α · l   + Σ_j exp(s_j − m_new)
acc   = α · acc + Σ_j exp(s_j − m_new) · v_j
o     = acc / l          (once, after the last tile)
```

So attention needs one pass over K and V and `O(d)` state per query. The `n`-length score row is
never materialised and never written to memory. FlashAttention (Dao et al., 2022) and
FlashAttention-2 (Dao, 2023) apply this to tiles of queries in on-chip SRAM. Our decode kernel
applies it to one query against blocks found through the block table.

## 5. Roofline (Williams, Waterman & Patterson, CACM 2009)

```
attainable FLOP/s = min(peak FLOP/s,  bandwidth × arithmetic intensity)
arithmetic intensity (AI) = FLOPs / bytes moved to and from DRAM
```

The ridge point `AI* = peak / bandwidth` separates the two regimes. A kernel with `AI < AI*` is
memory-bound: making it faster means moving fewer bytes, not doing less math.

- **Decode attention**, one query per sequence: each K/V element (2 bytes) is used in about 2
  FLOPs per query head that reads it. With GQA group size `g = 2`, `AI ≈ 2g / 2 = 2` FLOP/byte,
  which is far left of the ridge. Decode is memory-bound, so the kernel's goal is to stream K/V at
  full bandwidth.
- **RMSNorm:** about 4 FLOPs per element against 4 bytes (read + write bf16), so `AI ≈ 1`. It is
  memory-bound, which is why fusing all its steps into one read and one write is the whole
  optimisation.
- **Prefill GEMMs:** `T` tokens reuse each weight, so `AI` grows with `T`. Prefill is
  compute-bound, which is why chunked prefill can share a step with decodes almost for free until
  the chunk saturates compute.

`scripts/roofline.py` measures both roofs on this GPU and plots the kernels from
`results/kernels.json` on them.

## 6. Little's law

For a stable queueing system in steady state, `L = λ W`: average requests in the system equals
arrival rate times average time in the system. It holds regardless of arrival distribution or
service order.

The harness measures `L` independently, as the time-average of `waiting + running + swapped`
sampled every engine step. It then compares `L` with `λW` from arrival times and latencies over
the middle 80% of the arrival window. Agreement confirms the instrumentation. Disagreement at high
rates means the system was not in steady state (the queue kept growing), which is a definition of
saturation.

## 7. Confidence intervals

Each configuration runs with 5 seeds. We report `mean ± t_{0.975, n−1} · s / √n` with the sample
standard deviation `s`. With `n = 5`, `t = 2.776`, which gives intervals about 40% wider than the
normal approximation's. Two configurations whose intervals overlap are reported as tied, not
ranked.
