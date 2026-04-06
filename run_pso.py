"""
Runs a single PSO instance (V0 sequential | V1 threading) and saves the results.

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np
import logging
from prettytable import PrettyTable

from core.pso import PSO
from objectives.benchmarks import sphere
from storage.save import save_run

#logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:

    SEED        = 42
    DIM         = 10
    N_PARTICLES = 50
    W           = 0.7298
    C1          = 1.49618
    C2          = 1.49618
    MAX_ITERS   = 200
    TOL         = 1e-10
    STAGNATION  = 30

    lower = np.full(DIM, -5.12)
    upper = np.full(DIM,  5.12)

    #Show parameters before running
    params_table = PrettyTable()
    params_table.field_names = ["Parameter", "Value"]
    params_table.align = "l"
    params_table.add_rows([
        ["Function",    "sphere"],
        ["Dimension",   DIM],
        ["Particles",   N_PARTICLES],
        ["w",           W],
        ["c1",          C1],
        ["c2",          C2],
        ["Max iters",   MAX_ITERS],
        ["Tolerance",   TOL],
        ["Stagnation",  STAGNATION],
        ["Seed",        SEED],
    ])
    print("\n=== Parameters ===")
    print(params_table)

    config = {
        "objective":        "sphere",
        "dim":              DIM,
        "lower":            lower.tolist(),
        "upper":            upper.tolist(),
        "n_particles":      N_PARTICLES,
        "w":                W,
        "c1":               C1,
        "c2":               C2,
        "max_iters":        MAX_ITERS,
        "tol":              TOL,
        "stagnation_iters": STAGNATION,
        "v_init_scale":     0.1,
        "seed":             SEED,
        "evaluator":        "sequential",
        "bounds_policy":    "clamp",
    }

    pso = PSO(
        objective        = sphere,
        dim              = DIM,
        lower            = lower,
        upper            = upper,
        n_particles      = N_PARTICLES,
        w                = W,
        c1               = C1,
        c2               = C2,
        max_iters        = MAX_ITERS,
        tol              = TOL,
        stagnation_iters = STAGNATION,
        v_init_scale     = 0.1,
        seed             = SEED,
    )

    result = pso.run()

    #show results
    results_table = PrettyTable()
    results_table.field_names = ["Metric", "Value"]
    results_table.align = "l"
    results_table.add_rows([
        ["Best fitness",  f"{result['best_fitness']:.6e}"],
        ["Iterations",    result["iterations"]],
        ["Best position", [f"{x:.4f}" for x in result["best_position"]]],
    ])
    print("\n=== Results ===")
    print(results_table)

    run_dir = save_run(config=config, result=result, base_dir="results")
    logger.info("Results saved in: %s", run_dir)


if __name__ == "__main__":
    main()