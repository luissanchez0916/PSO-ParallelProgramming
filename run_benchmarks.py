"""
Runs the full benchmark suite with V0, V1, V2 and saves results.

Functions : Sphere, Rosenbrock, Rastrigin, Ackley
Dimensions : 2, 10, 30
Seeds : 5 seeds for reproducibility

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np
import logging
import time

from core.pso import PSO
from core.evaluator import Evaluator
from parallel.v1_threading import ThreadEvaluator
from parallel.v2_multiprocessing import ProcessEvaluator
from objectives.benchmarks import sphere, rosenbrock, rastrigin, ackley
from storage.save import save_run

#logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


SEEDS = [0, 1, 2, 3, 4]

#fixed PSO hyperparameters for all benchmarks
PSO_PARAMS = {
    "n_particles": 50,
    "w": 0.7298,
    "c1": 1.49618,
    "c2": 1.49618,
    "max_iters": 300,
    "tol": None,
    "stagnation_iters": None,
    "v_init_scale": 0.1,
}

#benchmark functions with their standard search bounds
BENCHMARKS = {
    "sphere": (sphere, -5.12,  5.12),
    "rosenbrock": (rosenbrock, -2.048, 2.048),
    "rastrigin": (rastrigin, -5.12, 5.12),
    "ackley": (ackley, -32.0,  32.0),
}

DIMENSIONS = [2, 10, 30]

#variants to run
VARIANTS = [
    ("V0_sequential", Evaluator, {}, "results/benchmarks_v0"),
    ("V1_threading", ThreadEvaluator, {"n_workers": 4}, "results/benchmarks_v1"),
    ("V2_processes", ProcessEvaluator, {"n_workers": 4, "chunksize": 10}, "results/benchmarks_v2"),
]


def run_variant(variant_name: str, evaluator_class, evaluator_kwargs: dict, results_dir: str) -> None:
    """
    Runs all benchmarks for a single variant and saves results to disk.

    variant_name: name of the variant
    evaluator_class: evaluator class to use (Evaluator, ThreadEvaluator, ProcessEvaluator)
    evaluator_kwargs: keyword arguments passed to the evaluator constructor
    results_dir: directory where run results will be saved
    """
    logger.info("=== %s ===", variant_name)
    t_variant_start = time.perf_counter()

    total_runs = len(BENCHMARKS) * len(DIMENSIONS) * len(SEEDS)
    run_count = 0

    for func_name, (func, lower_val, upper_val) in BENCHMARKS.items():
        for dim in DIMENSIONS:
            best_fitnesses = []
            times = []

            for seed in SEEDS:
                run_count += 1
                logger.info(
                    "[%d/%d] %s | dim=%d | seed=%d",
                    run_count, total_runs, func_name, dim, seed,
                )

                lower = np.full(dim, lower_val)
                upper = np.full(dim, upper_val)
                evaluator = evaluator_class(func, **evaluator_kwargs)

                t_start = time.perf_counter()
                pso = PSO(
                    objective = func,
                    dim = dim,
                    lower = lower,
                    upper = upper,
                    seed = seed,
                    evaluator = evaluator,
                    **PSO_PARAMS,
                )
                result = pso.run()
                t_total = time.perf_counter() - t_start

                best_fitnesses.append(result["best_fitness"])
                times.append(t_total)

                config = {
                    "variant": variant_name,
                    "objective": func_name,
                    "dim": dim,
                    "lower": lower_val,
                    "upper": upper_val,
                    "seed": seed,
                    "t_total": t_total,
                    **PSO_PARAMS,
                }

                save_run(config=config, result=result, base_dir=results_dir)

            logger.info(
                "  >> %s d=%d | best=%.4e | mean=%.4e | worst=%.4e | avg_time=%.3fs",
                func_name, dim,
                float(np.min(best_fitnesses)),
                float(np.mean(best_fitnesses)),
                float(np.max(best_fitnesses)),
                float(np.mean(times)),
            )

    t_variant = time.perf_counter() - t_variant_start
    logger.info("=== %s completed in %.2fs ===", variant_name, t_variant)


def main() -> None:
    logger.info("Functions: %s", list(BENCHMARKS.keys()))
    logger.info("Dimensions: %s", DIMENSIONS)
    logger.info("Seeds: %s", SEEDS)

    for variant_name, evaluator_class, evaluator_kwargs, results_dir in VARIANTS:
        run_variant(variant_name, evaluator_class, evaluator_kwargs, results_dir)

    logger.info("=== All benchmarks completed ===")


if __name__ == "__main__":
    main()