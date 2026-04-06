"""
Generates all visualisations from benchmark results.
Run run_benchmarks.py first to generate the results.

python make_viz.py

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import os
import logging

from storage.load import load_run
from viz.plots import plot_convergencia, plot_boxplots, plot_speedup

#logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


RESULTS_V0 = "results/benchmarks_v0"
RESULTS_V1 = "results/benchmarks_v1"
RESULTS_V2 = "results/benchmarks_v2"
OUTPUT_DIR = "results/plots"


def load_all_runs(results_dir: str) -> list:
    """
    Loads all PSO runs from a results directory.
    Returns a list of dicts with config, summary and metrics.
    """
    runs = []
    if not os.path.exists(results_dir):
        logger.warning("Directory not found: %s", results_dir)
        return runs

    for folder in sorted(os.listdir(results_dir)):
        run_path = os.path.join(results_dir, folder)
        if os.path.isdir(run_path):
            try:
                run = load_run(run_path)
                runs.append(run)
            except Exception as e:
                logger.warning("Could not load %s: %s", run_path, e)

    logger.info("Loaded %d runs from %s", len(runs), results_dir)
    return runs


def main() -> None:
    logger.info("=== Generating visualisations ===")

    #load results for all variants
    runs_v0 = load_all_runs(RESULTS_V0)
    runs_v1 = load_all_runs(RESULTS_V1)
    runs_v2 = load_all_runs(RESULTS_V2)

    if not runs_v0:
        logger.error("No V0 results found. Run run_benchmarks.py first.")
        return

    #convergence curves V0, V1, V2 on the same plot per function
    plot_convergencia(runs_v0, runs_v1, runs_v2, OUTPUT_DIR)
    logger.info("Convergence curves saved")

    #boxplots V0, V1, V2 side by side per function
    plot_boxplots(runs_v0, runs_v1, runs_v2, OUTPUT_DIR)
    logger.info("Boxplots saved")

    #speedup chart V1 and V2 vs V0 baseline
    if runs_v1 and runs_v2:
        plot_speedup(runs_v0, runs_v1, runs_v2, OUTPUT_DIR)
        logger.info("Speedup chart saved")
    else:
        logger.warning("Missing V1 or V2 results. speedup chart skipped")

    logger.info("=== All visualisations saved to %s ===", OUTPUT_DIR)


if __name__ == "__main__":
    main()