"""
Runs the PSO hyperparameter grid search and saves the results.
The user selects the parallel variant and the benchmark function via a menu.
Explores combinations of w, c1, c2 in dim=10.

V3 (Asyncio) uses a reduced grid (2x2x2, 3 seeds) to keep runtime manageable
due to the simulated I/O latency in its objective functions.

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
from core.evaluator import Evaluator
from parallel.v1_threading import ThreadEvaluator
from parallel.v2_multiprocessing import ProcessEvaluator
from parallel.v3_asyncio import AsyncEvaluator, sphere_async, rosenbrock_async, rastrigin_async, ackley_async
from parallel.v4_numpy import NumpyEvaluator
from objectives.benchmarks import sphere, rosenbrock, rastrigin, ackley

#logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = "results/grid_search"
DIM         = 10

#available variants — (label, evaluator_class, evaluator_kwargs, is_async)
#is_async=True means the variant needs async objective functions and uses the reduced grid
VARIANTS = {
    1: ("V0 Sequential", Evaluator,        {},                                False),
    2: ("V1 Threading",  ThreadEvaluator,  {"n_workers": 4},                 False),
    3: ("V2 Processes",  ProcessEvaluator, {"n_workers": 4, "chunksize": 10},False),
    4: ("V3 Asyncio",    AsyncEvaluator,   {"n_workers": 4},                 True),
    5: ("V4 NumPy",      NumpyEvaluator,   {},                               False),
}

#available benchmark functions — (label, sync_func, async_func, lower_val, upper_val)
FUNCTIONS = {
    1: ("sphere",     sphere,     sphere_async,     -5.12,  5.12),
    2: ("rosenbrock", rosenbrock, rosenbrock_async, -2.048, 2.048),
    3: ("rastrigin",  rastrigin,  rastrigin_async,  -5.12,  5.12),
    4: ("ackley",     ackley,     ackley_async,     -32.0,  32.0),
}

#standard grid (3x3x3 = 27 combinations, 5 seeds = 135 runs)
GRID_PARAMS_FULL = {
    "w":  [0.4, 0.7, 0.9],
    "c1": [1.0, 1.5, 2.0],
    "c2": [1.0, 1.5, 2.0],
}
SEEDS_FULL = [0, 1, 2, 3, 4]

#reduced grid for V3 asyncio (2x2x2 = 8 combinations, 3 seeds = 24 runs)
GRID_PARAMS_REDUCED = {
    "w":  [0.4, 0.9],
    "c1": [1.0, 2.0],
    "c2": [1.0, 2.0],
}
SEEDS_REDUCED = [0, 1, 2]

#fixed PSO parameters (max_iters=100 for speed in grid search)
FIXED_PARAMS = {
    "n_particles": 50,
    "max_iters":   100,
    "tol":         None,
    "stagnation_iters": None,
    "v_init_scale": 0.1,
}


def _show_menu(title: str, options: dict) -> int:
    """Displays a numbered menu and returns the user's valid choice."""
    print(f"\n=== {title} ===")
    for key, values in options.items():
        print(f"  {key}. {values[0]}")
    while True:
        try:
            choice = int(input(f"\nEnter number (1-{len(options)}): "))
            if choice in options:
                return choice
            print(f"  Invalid choice. Enter a number between 1 and {len(options)}.")
        except ValueError:
            print("  Invalid input. Enter a number.")


def main() -> None:

    #variant menu
    variant_choice = _show_menu("Select parallel variant", VARIANTS)
    variant_name, evaluator_class, evaluator_kwargs, is_async = VARIANTS[variant_choice]

    #function menu
    func_choice = _show_menu("Select benchmark function", FUNCTIONS)
    func_name, func_sync, func_async, lower_val, upper_val = FUNCTIONS[func_choice]

    #select objective and grid based on variant
    if is_async:
        objective   = func_async
        grid_params = GRID_PARAMS_REDUCED
        seeds       = SEEDS_REDUCED
        print(f"\n  [!] V3 Asyncio selected — using reduced grid "
              f"({len(list(grid_params.values())[0])}x{len(list(grid_params.values())[1])}x{len(list(grid_params.values())[2])} = "
              f"{2**3} combinations, {len(seeds)} seeds) to keep runtime manageable.")
    else:
        objective   = func_sync
        grid_params = GRID_PARAMS_FULL
        seeds       = SEEDS_FULL

    lower = np.full(DIM, lower_val)
    upper = np.full(DIM, upper_val)

    #show summary before running
    n_combos = len(list(grid_params.values())[0]) ** 3
    summary_table = PrettyTable()
    summary_table.field_names = ["Parameter", "Value"]
    summary_table.align = "l"
    summary_table.add_rows([
        ["Variant",      variant_name],
        ["Function",     func_name],
        ["Dimension",    DIM],
        ["Combinations", n_combos],
        ["Seeds",        len(seeds)],
        ["Total runs",   n_combos * len(seeds)],
        ["Max iters",    FIXED_PARAMS["max_iters"]],
        ["N particles",  FIXED_PARAMS["n_particles"]],
    ])
    print("\n=== Grid search configuration ===")
    print(summary_table)

    logger.info("=== PSO Grid Search ===")
    logger.info("Variant  : %s", variant_name)
    logger.info("Function : %s | dim=%d", func_name, DIM)
    logger.info("Grid     : %s", grid_params)
    logger.info("Seeds    : %s", seeds)

    results = run_grid_search(
        objective        = objective,
        func_name        = func_name,
        dim              = DIM,
        lower            = lower,
        upper            = upper,
        grid_params      = grid_params,
        fixed_params     = FIXED_PARAMS,
        seeds            = seeds,
        evaluator_class  = evaluator_class,
        evaluator_kwargs = evaluator_kwargs,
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

    #save results to a JSON file named after variant and function
    variant_tag = variant_name.split()[0].lower()   # e.g. "v0", "v1", ...
    os.makedirs(RESULTS_DIR, exist_ok=True)
    output_path = os.path.join(
        RESULTS_DIR,
        f"grid_search_{variant_tag}_{func_name}_d{DIM}.json",
    )
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("Results saved to: %s", output_path)
    logger.info("=== Grid Search completed ===")


if __name__ == "__main__":
    main()