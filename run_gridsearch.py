"""
Runs the PSO hyperparameter grid search and saves the results.
Explores combinations of w, c1, c2 on the Sphere function in dim=10.

python run_gridsearch.py

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np
import json
import logging
import os
from prettytable import PrettyTable

from experiments.grid_search import run_grid_search
from objectives.benchmarks import sphere

#logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


SEEDS = [0, 1, 2, 3, 4]
RESULTS_DIR = "results/grid_search"

#grid parameters (3x3x3 = 27 combinations)
GRID_PARAMS = {
    "w": [0.4, 0.7, 0.9],
    "c1": [1.0, 1.5, 2.0],
    "c2": [1.0, 1.5, 2.0],
}

#fixed parameters. Same for all combinations
FIXED_PARAMS = {
    "n_particles": 50,
    "max_iters": 300,
    "tol": None,
    "stagnation_iters": None,
    "v_init_scale": 0.1,
}

# function and dimension to search over
FUNC_NAME = "sphere"
DIM = 10
LOWER = np.full(DIM, -5.12)
UPPER = np.full(DIM,  5.12)


def main() -> None:
    logger.info("=== PSO Grid Search ===")
    logger.info("Function : %s | dim=%d", FUNC_NAME, DIM)
    logger.info("Grid     : %s", GRID_PARAMS)
    logger.info("Seeds    : %s", SEEDS)

    results = run_grid_search(
        objective = sphere,
        func_name = FUNC_NAME,
        dim = DIM,
        lower = LOWER,
        upper = UPPER,
        grid_params = GRID_PARAMS,
        fixed_params = FIXED_PARAMS,
        seeds = SEEDS,
    )

    #show top 5 combinations sorted by mean best fitness
    print("\n=== Top 5 combinations (by mean best fitness) ===")
    table = PrettyTable()
    table.field_names = ["#", "w", "c1", "c2", "mean fitness", "best", "worst"]

    for i, r in enumerate(results[:5]):
        table.add_row([
            i + 1,
            r["w"],
            r["c1"],
            r["c2"],
            f"{r['best_fitness_mean']:.4e}",
            f"{r['best_fitness_min']:.4e}",
            f"{r['best_fitness_max']:.4e}",
        ])
    print(table)

    #save results to a JSON file
    os.makedirs(RESULTS_DIR, exist_ok=True)
    output_path = os.path.join(RESULTS_DIR, f"grid_search_{FUNC_NAME}_d{DIM}.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("Results saved to: %s", output_path)
    logger.info("=== Grid Search completed ===")


if __name__ == "__main__":
    main()