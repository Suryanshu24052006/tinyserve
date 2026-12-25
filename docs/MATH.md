# The math behind TinyServe

Each section is added in the milestone that first needs it.

## 1. KV-cache size (milestone 1)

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

With `M` bytes left for the cache and sequences of up to `N` tokens:

```
max tokens in cache = floor(M / KV bytes per token)
max concurrent seqs = floor(M / (KV bytes per token × N))
```

Example: M = 1.5 GiB, N = 2048 → floor(1,610,612,736 / 114,688) = 14,043 tokens → 6 sequences.

The contiguous cache in milestone 1 must reserve all `N` slots per sequence up front, even if the
sequence ends after 20 tokens. That over-reservation is the problem paged attention solves
(milestone 2).

## 2. Paged-cache waste (milestone 2)

TODO

## 3. Online softmax and FlashAttention rescaling (milestone 6)

TODO

## 4. Roofline (milestone 6)

TODO
