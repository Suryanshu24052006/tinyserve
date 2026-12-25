"""Aggregate results/sweep.csv -> results/summary.json + docs/figures, then refresh the README.

python scripts/analyze.py
"""

from pathlib import Path

from tinyserve.bench.analyze import run
from tinyserve.bench.report import update_readme

if __name__ == "__main__":
    if Path("results/sweep.csv").exists():
        run()
    update_readme(Path("README.md"), Path("results"))
    print("README results section regenerated")
