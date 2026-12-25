"""GPU state for benchmark logs. Laptop GPUs throttle with temperature, so every
number we publish carries the clocks and temperature it was measured at."""

from __future__ import annotations

import shutil
import subprocess

FIELDS = ["name", "clocks.sm", "clocks.mem", "clocks.max.sm", "temperature.gpu", "power.draw"]


def gpu_state() -> dict | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip().splitlines()[0]  # fmt: skip
    except (subprocess.SubprocessError, IndexError):
        return None
    return dict(zip(FIELDS, (v.strip() for v in out.split(",")), strict=False))
