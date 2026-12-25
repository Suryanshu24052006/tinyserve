"""Download a checkpoint's config, tokenizer and safetensors (no PyTorch .bin files).

python scripts/download_weights.py Qwen/Qwen3-0.6B ~/models/Qwen3-0.6B
"""

import argparse

from huggingface_hub import snapshot_download

p = argparse.ArgumentParser()
p.add_argument("repo_id")
p.add_argument("local_dir")
args = p.parse_args()
path = snapshot_download(
    args.repo_id,
    local_dir=args.local_dir,
    allow_patterns=["*.json", "*.safetensors", "tokenizer*", "merges.txt", "vocab.json"],
)
print(path)
