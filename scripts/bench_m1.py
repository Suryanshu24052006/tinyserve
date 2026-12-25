"""Milestone 1 measurement: prefill latency and single-sequence decode speed.

    python scripts/bench_m1.py ~/models/Qwen3-0.6B

Writes results/m1_baseline.json. The README and commit message quote this file,
never hand-typed numbers.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from tinyserve import ContiguousKVCache, greedy_generate, load_model


def timed(fn, device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - t0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--prompt", default="Explain why the sky is blue in one paragraph.")
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--out", default="results/m1_baseline.json")
    args = p.parse_args()

    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = load_model(args.model_dir, device=device, dtype=dtype)
    tok = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    prompt_ids = tok.encode(args.prompt).ids

    def prefill():
        cache = ContiguousKVCache(model.cfg, 1, len(prompt_ids), device, dtype)
        with torch.inference_mode():
            model(torch.tensor([prompt_ids], device=device), kv_cache=cache, last_only=True)

    # eos_token_ids=() forces exactly --new-tokens steps so runs are comparable.
    def generate():
        return greedy_generate(model, prompt_ids, args.new_tokens, eos_token_ids=())

    generate()  # warmup: CUDA context, allocator, kernel selection
    prefill_s = [timed(prefill, device) for _ in range(args.runs)]
    total_s = [timed(generate, device) for _ in range(args.runs)]
    pre, tot = statistics.median(prefill_s), statistics.median(total_s)
    decode_tok_s = (args.new_tokens - 1) / (tot - pre)  # first token comes from the prefill

    text = tok.decode(greedy_generate(model, prompt_ids, 48))
    result = {
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "torch": torch.__version__,
        "prompt_tokens": len(prompt_ids),
        "new_tokens": args.new_tokens,
        "runs": args.runs,
        "prefill_ms_median": round(pre * 1e3, 2),
        "decode_tokens_per_s": round(decode_tok_s, 1),
        "kv_bytes_per_token": model.cfg.kv_bytes_per_token(dtype),
        "sample_output": text,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
