#!/usr/bin/env bash
# Every number in the README, from scratch. Run in WSL/Linux on the GPU machine.
# Full sweep takes hours; add --quick to sweep.py for a smoke run.
set -euo pipefail
MODEL=${1:-$HOME/models/Qwen3-0.6B}

[ -f "$MODEL/config.json" ] || python scripts/download_weights.py Qwen/Qwen3-0.6B "$MODEL"
TINYSERVE_MODEL_DIR=$MODEL pytest -q            # incl. real-weight + GPU tests
python scripts/bench_m1.py "$MODEL"             # results/m1_baseline.json
python scripts/bench_kernels.py                 # results/kernels.json
python scripts/roofline.py --measure            # results/roofline_peaks.json + figure
python scripts/sweep.py "$MODEL"                # results/sweep.csv (resumable)
python scripts/baseline_hf.py "$MODEL"          # results/baseline_hf.csv
python scripts/analyze.py                       # summary.json, figures, README section
