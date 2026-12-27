"""Write the README's results section from results/*.json.

The README holds no hand-typed measurements: everything between the
`<!-- results:start -->` and `<!-- results:end -->` markers is regenerated
here. Missing result files produce an explicit "not run yet" line rather than
stale or invented numbers.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

START, END = "<!-- results:start -->", "<!-- results:end -->"


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _f(x, nd=1):
    return "–" if x is None or x != x else f"{x:.{nd}f}"


def _grid(grid: dict) -> str:
    names = {"kv_gb": "KV GB", "block_size": "block size", "budget": "token budget",
             "preemption": "preemption", "rate": "arrival rate (req/s)", "seed": "seeds",
             "num_requests": "requests per run"}  # fmt: skip
    return "; ".join(
        f"{names[k]} {', '.join(v if isinstance(v, str) else f'{v:g}' for v in vals)}"
        for k, vals in grid.items()
        if vals
    )


def render(results: Path) -> str:
    out: list[str] = []
    m1 = _load(results / "m1_baseline.json")
    out.append("### Single-sequence baseline (milestone 1)\n")
    if m1:
        out.append(
            f"{m1['device']}, {m1['dtype']}, {m1['prompt_tokens']}-token prompt: "
            f"prefill {_f(m1['prefill_ms_median'])} ms, decode "
            f"**{_f(m1['decode_tokens_per_s'])} tok/s** (median of {m1['runs']} runs). "
            f"KV cache: {m1['kv_bytes_per_token']:,} bytes/token.\n"
        )
    else:
        out.append("_Not run yet: `python scripts/bench_m1.py <model_dir>`._\n")

    k = _load(results / "kernels.json")
    peaks = _load(results / "roofline_peaks.json")
    out.append("### Triton kernels (milestone 6)\n")
    if k:
        g = k.get("gpu_before") or {}
        out.append(
            f"Median of {k['runs']} runs after {k['warmup']} warmup. GPU: {g.get('name', '?')}, "
            f"SM clock {g.get('clocks.sm', '?')} MHz, {g.get('temperature.gpu', '?')} °C "
            f"before; {(k.get('gpu_after') or {}).get('temperature.gpu', '?')} °C after.\n"
        )
        out.append("| kernel | shape | time (ms) | GB/s |")
        out.append("|---|---|---:|---:|")
        for r in k["kernels"]:
            out.append(f"| {r['name']} | {r['shape']} | {_f(r['ms'], 4)} | {_f(r['gbps'])} |")
        if peaks:
            out.append(
                f"\nMeasured roofs: {_f(peaks['peak_gbps'], 0)} GB/s copy bandwidth, "
                f"{_f(peaks['peak_gflops'] / 1000)} TFLOP/s bf16 matmul.\n"
            )
            out.append("![roofline](docs/figures/roofline.png)\n")
    else:
        out.append("_Not run yet: `python scripts/bench_kernels.py`._\n")

    s = _load(results / "summary.json")
    out.append("### Research sweep: goodput with 1–2 GB of KV cache (milestone 8)\n")
    if not s:
        out.append("_Not run yet: `python scripts/sweep.py <model_dir>` then "
                   "`python scripts/analyze.py`._\n")  # fmt: skip
        return "\n".join(out)
    out.append(f"{s['num_runs']} runs. Mean ± 95% CI over seeds.\n")
    if s.get("grid"):
        out.append(f"Grid run: {_grid(s['grid'])}.\n")
    out.append("**Best configuration per arrival rate**\n")
    out.append(
        "| KV GB | rate (req/s) | block | budget | preemption | goodput | worst config | tied* |"
    )
    out.append("|---:|---:|---:|---:|---|---:|---:|---:|")
    for b in s["best_per_rate"]:
        c = b["best"]
        out.append(
            f"| {b['kv_gb']:g} | {b['rate']:g} | {int(c['block_size'])} | {int(c['budget'])} | "
            f"{c['preemption']} | {_f(b['goodput_frac'], 2)} ± {_f(b['goodput_frac_ci95'], 2)} | "
            f"{_f(b['worst_goodput_frac'], 2)} | {b['n_statistically_tied']} |"
        )
    out.append("\n\\* configurations whose 95% CI overlaps the best one: "
               "a high count means the setting barely matters at that load.\n")  # fmt: skip
    out.append("**Main effects** (mean goodput per level, averaged over the other factors)\n")
    for factor, per_kv in s["main_effects"].items():
        cells = "; ".join(
            f"{kv} GB: " + ", ".join(f"{lv}={_f(v, 2)}" for lv, v in lv_map.items())
            for kv, lv_map in per_kv.items()
        )
        out.append(f"- `{factor}`: {cells}")
    out.append("\n![goodput vs rate](docs/figures/goodput_vs_rate.png)\n")
    out.append(
        "**Little's law** (L measured from queue samples vs λW from arrivals and latencies)\n"
    )
    out.append("| rate | L | λW | relative error |")
    out.append("|---:|---:|---:|---:|")
    for r in s["littles_law"]:
        out.append(f"| {r['rate']:g} | {_f(r['mean_L'], 2)} | {_f(r['mean_lambdaW'], 2)} | "
                   f"{_f(100 * r['mean_rel_err'])}% |")  # fmt: skip
    out.append("\n![Little's law](docs/figures/littles_law.png)\n")
    if s.get("baseline_hf"):
        out.append("**Baseline: HF `generate()`, one request at a time**\n")
        out.append("| rate | goodput | TTFT p99 (ms) | throughput (tok/s) |")
        out.append("|---:|---:|---:|---:|")
        for b in s["baseline_hf"]:
            out.append(f"| {b['rate']:g} | {_f(b['goodput_frac'], 2)} | "
                       f"{_f(b['ttft_p99_ms'], 0)} | {_f(b['throughput_tok_s'], 0)} |")  # fmt: skip
    check = results / "attention_path_check.csv"
    if check.exists():
        out.append("\n**Reference attention vs Triton attention inside the engine** "
                   "(single runs)\n")  # fmt: skip
        out.append("| attention | KV GB | rate | goodput | TTFT p99 (ms) | TPOT p50 (ms) |")
        out.append("|---|---:|---:|---:|---:|---:|")
        with check.open() as f:
            for r in csv.DictReader(f):
                out.append(f"| {r['attention']} | {float(r['kv_gb']):g} | {float(r['rate']):g} | "
                           f"{_f(float(r['goodput_frac']), 2)} | "
                           f"{_f(float(r['ttft_p99_ms']), 0)} | "
                           f"{_f(float(r['tpot_p50_ms']))} |")  # fmt: skip
    return "\n".join(out)


def update_readme(readme: Path, results: Path) -> None:
    text = readme.read_text(encoding="utf-8")
    a, b = text.index(START) + len(START), text.index(END)
    readme.write_text(text[:a] + "\n" + render(results) + "\n" + text[b:], encoding="utf-8")
