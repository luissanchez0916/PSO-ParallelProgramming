"""
Grid search logic for PSO hyperparameter tuning.
Uses itertools to generate all combinations of the given
hyperparameters and runs the PSO for each combination with multiple seeds.
Results are sorted by mean best fitness (best combination first).

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import logging
import numpy as np
import itertools

from core.pso import PSO

logger = logging.getLogger(__name__)


def run_grid_search(
    objective,
    func_name: str,
    dim: int,
    lower,
    upper,
    grid_params: dict,
    fixed_params: dict,
    seeds: list,
    evaluator_class=None,
    evaluator_kwargs: dict = None,
) -> list:
    """
    Runs a grid search over the hyperparameters specified in grid_params.
    Uses itertools.product to generate all possible combinations.

    Parameters
    ----------
    objective : objective function to minimise
    func_name : name of the function (used for logging)
    dim : problem dimension
    lower/upper : search space bounds
    grid_params : dict with lists of values to explore
    fixed_params : dict with fixed parameters
    seeds : list of seeds — each combination is run once per seed
    evaluator_class : evaluator class to use (None = sequential V0)
    evaluator_kwargs : keyword arguments passed to the evaluator constructor

    """
    if evaluator_kwargs is None:
        evaluator_kwargs = {}

    #extract parameter names and their value lists from the grid
    param_names = list(grid_params.keys())
    param_values = list(grid_params.values())

    #generate all possible combinations using itertools.product
    combinations = list(itertools.product(*param_values))
    total = len(combinations) * len(seeds)

    logger.info(
        "Grid search | %s d=%d | %d combinations x %d seeds = %d runs",
        func_name, dim, len(combinations), len(seeds), total,
    )

    results   = []
    run_count = 0

    for combo in combinations:
        #build the hyperparameter dict for this combination
        hyperparams = dict(zip(param_names, combo))

        best_fitnesses = []

        for seed in seeds:
            run_count += 1

            #build evaluator for this run (None = PSO uses its default sequential evaluator)
            evaluator = evaluator_class(objective, **evaluator_kwargs) if evaluator_class is not None else None

            pso = PSO(
                objective = objective,
                dim = dim,
                lower = lower,
                upper = upper,
                w = hyperparams["w"],
                c1 = hyperparams["c1"],
                c2 = hyperparams["c2"],
                n_particles = fixed_params["n_particles"],
                max_iters = fixed_params["max_iters"],
                tol = fixed_params.get("tol", None),
                stagnation_iters = fixed_params.get("stagnation_iters", None),
                v_init_scale = fixed_params.get("v_init_scale", 0.1),
                seed = seed,
                evaluator = evaluator,
            )

            result = pso.run()
            best_fitnesses.append(result["best_fitness"])

            #shut down the worker pool if the evaluator supports it (V2)
            if evaluator is not None and hasattr(evaluator, "shutdown"):
                evaluator.shutdown()

        #metric: mean best fitness across all seeds for this combination
        results.append({
            "w": hyperparams["w"],
            "c1": hyperparams["c1"],
            "c2": hyperparams["c2"],
            "n_particles": fixed_params["n_particles"],
            "max_iters": fixed_params["max_iters"],
            "best_fitness_mean": float(np.mean(best_fitnesses)),
            "best_fitness_min": float(np.min(best_fitnesses)),
            "best_fitness_max": float(np.max(best_fitnesses)),
        })

        logger.info(
            "w=%.2f c1=%.2f c2=%.2f | mean=%.4e | best=%.4e | worst=%.4e",
            hyperparams["w"], hyperparams["c1"], hyperparams["c2"],
            float(np.mean(best_fitnesses)),
            float(np.min(best_fitnesses)),
            float(np.max(best_fitnesses)),
        )

    #sort by mean best fitness so the best combination comes first
    results.sort(key=lambda r: r["best_fitness_mean"])

    return results