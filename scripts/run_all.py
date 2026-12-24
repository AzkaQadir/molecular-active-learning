"""Run the whole study end to end: prepare data, baselines, active learning.

    python scripts/run_all.py [--quick]

``--quick`` reduces the seed count and round count so the full pipeline
finishes in a couple of minutes -- useful for checking that nothing is broken
before committing to the real run. Results from a quick run are not reportable.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_step(name: str, command: list[str]) -> float:
    print(f"\n{'=' * 72}\n  {name}\n{'=' * 72}", flush=True)
    started = time.perf_counter()
    result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    elapsed = time.perf_counter() - started
    if result.returncode != 0:
        print(f"\n{name} failed with exit code {result.returncode}.", file=sys.stderr)
        raise SystemExit(result.returncode)
    print(f"\n  {name}: {elapsed:.1f}s", flush=True)
    return elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="Fewer seeds and rounds; not reportable.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    python = sys.executable
    scripts = PROJECT_ROOT / "scripts"
    timings: dict[str, float] = {}

    timings["prepare_data"] = run_step(
        "1/3  Prepare data",
        [python, str(scripts / "prepare_data.py"), "--config", args.config],
    )
    timings["train_baselines"] = run_step(
        "2/3  Train baselines",
        [python, str(scripts / "train_baselines.py"), "--config", args.config],
    )

    al_command = [python, str(scripts / "run_active_learning.py"), "--config", args.config]
    if args.quick:
        al_command += ["--model", "random_forest", "--seeds", "0", "1", "--n-rounds", "4",
                       "--batch-size", "50", "--tag", "quick"]
    timings["active_learning"] = run_step("3/3  Active learning", al_command)

    print(f"\n{'=' * 72}")
    print("  Done. Timings:")
    for name, seconds in timings.items():
        print(f"    {name:<20} {seconds:7.1f}s")
    print(f"    {'total':<20} {sum(timings.values()):7.1f}s")
    print(f"\n  Figures:  reports/figures/")
    print(f"  Metrics:  reports/")
    print(f"{'=' * 72}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
