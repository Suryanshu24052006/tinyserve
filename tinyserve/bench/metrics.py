"""Serving metrics.

  TTFT  time to first token = first_token_time - arrival_time (includes queueing)
  TPOT  time per output token = (finish - first_token) / (n_out - 1), per request
  ITL   inter-token latency = every gap between consecutive tokens, all requests
  goodput = share of requests meeting BOTH SLOs (TTFT < 500 ms and TPOT < 50 ms),
            as in DistServe (Zhong et al., OSDI 2024). Throughput counts every
            token; goodput only counts requests a user would call fast enough.

Little's law, L = lambda * W (requests in system = arrival rate x time in system),
holds for any stable queue. We measure L independently, by sampling the engine's
queue lengths every step, and compare it with lambda * W over a steady-state
window. Past saturation the queue grows without bound, the system is no longer
stationary, and the two sides drift apart: that divergence is a cheap saturation
detector and a sanity check of the instrumentation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

SLO_TTFT_S = 0.5
SLO_TPOT_S = 0.05

# Two-sided 95% Student-t critical values, by degrees of freedom.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}  # fmt: skip


def mean_ci95(xs: list[float]) -> tuple[float, float]:
    """Mean and half-width of the 95% t confidence interval (seeds are few, so t, not z)."""
    n = len(xs)
    m = float(np.mean(xs))
    if n < 2:
        return m, float("nan")
    df = n - 1
    t = _T95.get(df) or _T95[max(k for k in _T95 if k <= df)]
    return m, t * float(np.std(xs, ddof=1)) / math.sqrt(n)


@dataclass
class RequestRecord:
    arrival: float
    first_token: float
    finish: float
    token_times: list[float]
    n_in: int
    n_out: int
    preemptions: int = 0

    @property
    def ttft(self) -> float:
        return self.first_token - self.arrival

    @property
    def tpot(self) -> float:
        return (self.finish - self.first_token) / (self.n_out - 1) if self.n_out > 1 else 0.0

    @property
    def latency(self) -> float:
        return self.finish - self.arrival


def _pct(xs, p) -> float:
    return float(np.percentile(xs, p)) if len(xs) else float("nan")


def time_average(samples: list[tuple[float, int]], t0: float, t1: float) -> float:
    """Time-weighted mean of a step function given as (time, value) samples,
    each value holding until the next sample."""
    total = 0.0
    for (ta, n), (tb, _) in zip(samples, samples[1:], strict=False):
        a, b = max(ta, t0), min(tb, t1)
        if b > a:
            total += n * (b - a)
    return total / (t1 - t0)


def summarize(
    records: list[RequestRecord],
    in_system: list[tuple[float, int]] | None = None,
    slo_ttft: float = SLO_TTFT_S,
    slo_tpot: float = SLO_TPOT_S,
) -> dict:
    ttft = [r.ttft for r in records]
    tpot = [r.tpot for r in records if r.n_out > 1]
    itl = [b - a for r in records for a, b in zip(r.token_times, r.token_times[1:], strict=False)]
    start = min(r.arrival for r in records)
    duration = max(r.finish for r in records) - start
    good = [r.ttft < slo_ttft and r.tpot < slo_tpot for r in records]
    out = {
        "num_requests": len(records),
        "duration_s": duration,
        "throughput_tok_s": sum(r.n_out for r in records) / duration,
        "throughput_req_s": len(records) / duration,
        "goodput_frac": float(np.mean(good)),
        "goodput_req_s": sum(good) / duration,
        "preemptions": sum(r.preemptions for r in records),
        "mean_latency_s": float(np.mean([r.latency for r in records])),
    }
    for name, xs in (("ttft", ttft), ("tpot", tpot), ("itl", itl)):
        out[f"{name}_mean_ms"] = float(np.mean(xs)) * 1e3 if xs else float("nan")
        for p in (50, 95, 99):
            out[f"{name}_p{p}_ms"] = _pct(xs, p) * 1e3

    if in_system:
        # Steady-state window: drop the first and last 10% of the arrival period
        # (warm-up while the queue fills, drain after the last arrival).
        arrivals = sorted(r.arrival for r in records)
        span = arrivals[-1] - arrivals[0]
        t0, t1 = arrivals[0] + 0.1 * span, arrivals[0] + 0.9 * span
        inside = [r for r in records if t0 <= r.arrival < t1]
        if inside and t1 > t0:
            lam = len(inside) / (t1 - t0)
            w = float(np.mean([r.latency for r in inside]))
            L = time_average(in_system, t0, t1)
            out.update(
                little_L=L, little_lambda=lam, little_W=w, little_lambdaW=lam * w,
                little_rel_err=abs(L - lam * w) / max(L, 1e-9),
            )  # fmt: skip
    return out


def records_to_dicts(records: list[RequestRecord]) -> list[dict]:
    return [asdict(r) for r in records]
