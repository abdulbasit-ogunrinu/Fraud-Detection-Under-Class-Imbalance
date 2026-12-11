"""Run the complete reproducible pipeline in order."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "scripts/01_prepare_data.py",
    "scripts/02_eda.py",
    "scripts/03_experiments.py",
    "scripts/03b_select_operating_model.py",
    "scripts/04_evaluation_figures.py",
    "scripts/05_cost_threshold.py",
    "scripts/06_topk.py",
    "scripts/07_interpretation.py",
    "scripts/08_temporal.py",
    "scripts/09_build_report.py",
]


def main() -> None:
    t0 = time.perf_counter()
    for script in SCRIPTS:
        path = ROOT / script
        if not path.exists():
            print(f"[skip] {script} (not found)")
            continue
        print(f"\n{'='*70}\nRunning {script}\n{'='*70}", flush=True)
        subprocess.run([sys.executable, str(path)], cwd=ROOT, check=True)
    print(f"\nPipeline finished in {(time.perf_counter()-t0)/60:.1f} minutes")


if __name__ == "__main__":
    main()
