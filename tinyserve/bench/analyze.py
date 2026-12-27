"""Aggregate results/sweep.csv into results/summary.json and figures.

Every mean comes with a 95% t confidence interval over seeds. When the best
configuration's interval overlaps the runner-up's, the summary says so instead
of declaring a winner: with 5 seeds, small differences are often noise.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from tinyserve.bench.metrics import mean_ci95

CONFIG = ("kv_gb", "block_size", "budget", "preemption")
METRICS = ("goodput_frac", "goodput_req_s", "throughput_tok_s", "ttft_p99_ms",
           "tpot_p50_ms", "itl_p99_ms", "preemptions", "little_rel_err")  # fmt: skip


def _num(v: str):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def load_rows(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def aggregate(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        agg = dict(zip(keys, key, strict=True)) | {"n_seeds": len(rs)}
        for m in METRICS:
            vals = [r[m] for r in rs if isinstance(r.get(m), float) and r[m] == r[m]]
            if vals:
                agg[m], agg[m + "_ci95"] = mean_ci95(vals)
        out.append(agg)
    return out


def best_per_rate(agg: list[dict]) -> list[dict]:
    by: dict[tuple, list[dict]] = defaultdict(list)
    for a in agg:
        by[(a["kv_gb"], a["rate"])].append(a)
    res = []
    for (kv, rate), cands in sorted(by.items()):
        cands = sorted(cands, key=lambda a: -a["goodput_frac"])
        best = cands[0]
        tied = [
            c for c in cands[1:]
            if c["goodput_frac"] + c.get("goodput_frac_ci95", 0)
            >= best["goodput_frac"] - best.get("goodput_frac_ci95", 0)
        ]  # fmt: skip
        res.append({"kv_gb": kv, "rate": rate, "best": {k: best[k] for k in CONFIG},
                    "goodput_frac": best["goodput_frac"],
                    "goodput_frac_ci95": best.get("goodput_frac_ci95"),
                    "worst_goodput_frac": cands[-1]["goodput_frac"],
                    "n_statistically_tied": len(tied)})  # fmt: skip
    return res


def main_effects(agg: list[dict]) -> dict:
    """Mean goodput for each level of each factor, averaged over everything else."""
    eff: dict = {}
    for factor in ("block_size", "budget", "preemption"):
        for kv in sorted({a["kv_gb"] for a in agg}):
            levels: dict = defaultdict(list)
            for a in agg:
                if a["kv_gb"] == kv:
                    levels[a[factor]].append(a["goodput_frac"])
            eff.setdefault(factor, {})[str(kv)] = {
                f"{lv:g}" if isinstance(lv, float) else str(lv): sum(v) / len(v)
                for lv, v in sorted(levels.items())
            }
    return eff


def littles_law(rows: list[dict]) -> list[dict]:
    by: dict = defaultdict(list)
    for r in rows:
        if isinstance(r.get("little_rel_err"), float):
            by[r["rate"]].append(r)
    return [{"rate": rate, "mean_rel_err": sum(r["little_rel_err"] for r in rs) / len(rs),
             "mean_L": sum(r["little_L"] for r in rs) / len(rs),
             "mean_lambdaW": sum(r["little_lambdaW"] for r in rs) / len(rs)}
            for rate, rs in sorted(by.items())]  # fmt: skip


def plot(rows: list[dict], agg: list[dict], baseline: list[dict] | None, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    kvs = sorted({a["kv_gb"] for a in agg})
    fig, axes = plt.subplots(1, len(kvs), figsize=(5.5 * len(kvs), 4), squeeze=False)
    for ax, kv in zip(axes[0], kvs, strict=True):
        cfgs = sorted(
            {(a["block_size"], a["budget"], a["preemption"]) for a in agg if a["kv_gb"] == kv}
        )
        for bs, bud, mode in cfgs:
            pts = sorted((a["rate"], a["goodput_frac"], a.get("goodput_frac_ci95", 0))
                         for a in agg if (a["kv_gb"], a["block_size"], a["budget"],
                                          a["preemption"]) == (kv, bs, bud, mode))  # fmt: skip
            xs, ys, es = zip(*pts, strict=True)
            ax.errorbar(xs, ys, yerr=es, marker="o", ms=3, capsize=2, lw=1,
                        ls="-" if mode == "recompute" else "--",
                        label=f"bs={int(bs)} budget={int(bud)} {mode}")  # fmt: skip
        if baseline:
            b = aggregate(baseline, ("rate",))
            ax.plot([x["rate"] for x in b], [x["goodput_frac"] for x in b], "k:", lw=2,
                    label="HF generate (no batching)")  # fmt: skip
        ax.set_title(f"KV cache = {kv:g} GB")
        ax.set_xlabel("arrival rate (req/s)")
        ax.set_ylabel("goodput (share meeting both SLOs)")
        ax.set_xscale("log", base=2)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.2)
    axes[0][-1].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "goodput_vs_rate.png", dpi=150)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    pts = [(r["little_lambdaW"], r["little_L"], r["rate"]) for r in rows
           if isinstance(r.get("little_L"), float)]  # fmt: skip
    if pts:
        x, y, c = zip(*pts, strict=True)
        sc = ax.scatter(x, y, c=c, cmap="viridis", s=10, norm=matplotlib.colors.LogNorm())
        lim = max(max(x), max(y)) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=1, label="L = λW")
        fig.colorbar(sc, label="arrival rate (req/s)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            axis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 4)))
    ax.set_xlabel("λ·W (from arrivals and latencies)")
    ax.set_ylabel("L (time-averaged requests in system)")
    ax.set_title("Little's law check")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "littles_law.png", dpi=150)


def run(results_dir: str | Path = "results", fig_dir: str | Path = "docs/figures") -> dict:
    results_dir = Path(results_dir)
    rows = load_rows(results_dir / "sweep.csv")
    agg = aggregate(rows, CONFIG + ("rate",))
    base_path = results_dir / "baseline_hf.csv"
    baseline = load_rows(base_path) if base_path.exists() else None
    summary = {
        "num_runs": len(rows),
        "grid": {
            k: sorted({r[k] for r in rows if k in r})
            for k in CONFIG + ("rate", "seed", "num_requests")
        },
        "configs": agg,
        "best_per_rate": best_per_rate(agg),
        "main_effects": main_effects(agg),
        "littles_law": littles_law(rows),
        "baseline_hf": aggregate(baseline, ("rate",)) if baseline else None,
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(rows, agg, baseline, Path(fig_dir))
    return summary
