# TinyServe

A minimal LLM inference engine written from scratch in PyTorch and Triton, serving Qwen3-0.6B
on a 6 GB laptop GPU.

**Status:** milestone 1: hand-written forward pass, contiguous KV cache, greedy decoding.

## Quick start

```bash
pip install torch            # CUDA build for your machine
pip install -e ".[dev]"
python scripts/download_weights.py Qwen/Qwen3-0.6B ~/models/Qwen3-0.6B

pytest -m "not gpu and not weights"                          # what CI runs
TINYSERVE_MODEL_DIR=~/models/Qwen3-0.6B pytest -m weights    # real checkpoint
python scripts/bench_m1.py ~/models/Qwen3-0.6B               # writes results/m1_baseline.json
```

## Layout

```
tinyserve/config.py     ModelConfig, read from config.json
tinyserve/model.py      RMSNorm, RoPE, GQA attention, SwiGLU MLP, decoder
tinyserve/weights.py    safetensors -> our modules (meta device + assign)
tinyserve/kv_cache.py   contiguous KV cache
tinyserve/generate.py   greedy decoding loop
tests/                  checks against Hugging Face transformers
docs/MATH.md            derivations
```
