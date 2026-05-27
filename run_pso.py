"""
Runs a single PSO instance on a user-selected function using V0–V5,
then compares results against pyswarm and scipy differential_evolution.

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import time
import numpy as np
import logging
from prettytable import PrettyTable
from pyswarm import pso as pyswarm_pso
from scipy.optimize import differential_evolution

from core.pso import PSO
from core.evaluator import Evaluator
from parallel.v1_threading import ThreadEvaluator
from parallel.v2_multiprocessing import ProcessEvaluator
from parallel.v3_asyncio import AsyncEvaluator, sphere_async, rosenbrock_async, rastrigin_async, ackley_async
from parallel.v4_numpy import NumpyEvaluator
from parallel.v5_joblib import JoblibEvaluator
from objectives.benchmarks import sphere, ackley, rastrigin, rosenbrock
from storage.save import save_run

#logging configuration
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

#available functions with their bounds
FUNCTIONS = {
    1: ("sphere",     sphere,     sphere_async,     -5.12,  5.12),
    2: ("rosenbrock", rosenbrock, rosenbrock_async, -2.048, 2.048),
    3: ("rastrigin",  rastrigin,  rastrigin_async,  -5.12,  5.12),
    4: ("ackley",     ackley,     ackley_async,     -32.0,  32.0),
}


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

    #show menu and ask user to select a function
    print("\n=== Select benchmark function ===")
    for key, (name, _, _, _, _) in FUNCTIONS.items():
        print(f"  {key}. {name}")

    while True:
        try:
            choice = int(input("\nEnter number (1-4): "))
            if choice in FUNCTIONS:
                func_name, func, func_async, lower_val, upper_val = FUNCTIONS[choice]
                break
            print("  Invalid choice. Enter a number between 1 and 4.")
        except ValueError:
            print("  Invalid input. Enter a number.")

    lower = np.full(DIM, lower_val)
    upper = np.full(DIM, upper_val)

    #show parameters before running
    params_table = PrettyTable()
    params_table.field_names = ["Parameter", "Value"]
    params_table.align = "l"
    params_table.add_rows([
        ["Function",   func_name],
        ["Dimension",  DIM],
        ["Particles",  N_PARTICLES],
        ["w",          W],
        ["c1",         C1],
        ["c2",         C2],
        ["Max iters",  MAX_ITERS],
        ["Tolerance",  TOL],
        ["Stagnation", STAGNATION],
        ["Seed",       SEED],
    ])
    print("\n=== Parameters ===")
    print(params_table)

    #run V0 sequential
    print("\nRunning V0 (Sequential)...")
    t_start = time.perf_counter()
    pso_v0 = PSO(
        objective        = func,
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
        evaluator        = Evaluator(func),
    )
    result_v0 = pso_v0.run()
    t_v0      = time.perf_counter() - t_start

    save_run(
        config = {"objective": func_name, "dim": DIM, "lower": lower.tolist(),
                  "upper": upper.tolist(), "n_particles": N_PARTICLES, "w": W,
                  "c1": C1, "c2": C2, "max_iters": MAX_ITERS, "tol": TOL,
                  "stagnation_iters": STAGNATION, "v_init_scale": 0.1,
                  "seed": SEED, "evaluator": "sequential", "bounds_policy": "clamp"},
        result   = result_v0,
        base_dir = "results",
    )

    #run V1 threading
    print("Running V1 (Threading)...")
    t_start = time.perf_counter()
    pso_v1 = PSO(
        objective        = func,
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
        evaluator        = ThreadEvaluator(func, n_workers=4),
    )
    result_v1 = pso_v1.run()
    t_v1      = time.perf_counter() - t_start

    save_run(
        config = {"objective": func_name, "dim": DIM, "lower": lower.tolist(),
                  "upper": upper.tolist(), "n_particles": N_PARTICLES, "w": W,
                  "c1": C1, "c2": C2, "max_iters": MAX_ITERS, "tol": TOL,
                  "stagnation_iters": STAGNATION, "v_init_scale": 0.1,
                  "seed": SEED, "evaluator": "threading", "bounds_policy": "clamp"},
        result   = result_v1,
        base_dir = "results",
    )

    #run V2 multiprocessing
    print("Running V2 (Processes)...")
    evaluator_v2 = ProcessEvaluator(func, n_workers=4, chunksize=10)
    t_start = time.perf_counter()
    pso_v2 = PSO(
        objective        = func,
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
        evaluator        = evaluator_v2,
    )
    result_v2 = pso_v2.run()
    t_v2      = time.perf_counter() - t_start
    evaluator_v2.shutdown()

    save_run(
        config = {"objective": func_name, "dim": DIM, "lower": lower.tolist(),
                  "upper": upper.tolist(), "n_particles": N_PARTICLES, "w": W,
                  "c1": C1, "c2": C2, "max_iters": MAX_ITERS, "tol": TOL,
                  "stagnation_iters": STAGNATION, "v_init_scale": 0.1,
                  "seed": SEED, "evaluator": "multiprocessing", "bounds_policy": "clamp"},
        result   = result_v2,
        base_dir = "results",
    )

    #run V3 asyncio — uses async version of the objective function
    print("Running V3 (Asyncio)...")
    t_start = time.perf_counter()
    pso_v3 = PSO(
        objective        = func_async,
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
        evaluator        = AsyncEvaluator(func_async, n_workers=4),
    )
    result_v3 = pso_v3.run()
    t_v3      = time.perf_counter() - t_start

    save_run(
        config = {"objective": func_name, "dim": DIM, "lower": lower.tolist(),
                  "upper": upper.tolist(), "n_particles": N_PARTICLES, "w": W,
                  "c1": C1, "c2": C2, "max_iters": MAX_ITERS, "tol": TOL,
                  "stagnation_iters": STAGNATION, "v_init_scale": 0.1,
                  "seed": SEED, "evaluator": "asyncio", "bounds_policy": "clamp"},
        result   = result_v3,
        base_dir = "results",
    )

    #run V4 numpy — vectorised evaluation using np.apply_along_axis
    print("Running V4 (NumPy)...")
    t_start = time.perf_counter()
    pso_v4 = PSO(
        objective        = func,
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
        evaluator        = NumpyEvaluator(func),
    )
    result_v4 = pso_v4.run()
    t_v4      = time.perf_counter() - t_start

    save_run(
        config = {"objective": func_name, "dim": DIM, "lower": lower.tolist(),
                  "upper": upper.tolist(), "n_particles": N_PARTICLES, "w": W,
                  "c1": C1, "c2": C2, "max_iters": MAX_ITERS, "tol": TOL,
                  "stagnation_iters": STAGNATION, "v_init_scale": 0.1,
                  "seed": SEED, "evaluator": "numpy", "bounds_policy": "clamp"},
        result   = result_v4,
        base_dir = "results",
    )

    #run V5 joblib — high-level process parallelism via loky backend
    print("Running V5 (Joblib)...")
    t_start = time.perf_counter()
    pso_v5 = PSO(
        objective        = func,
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
        evaluator        = JoblibEvaluator(func, n_jobs=4, batch_size=10),
    )
    result_v5 = pso_v5.run()
    t_v5      = time.perf_counter() - t_start

    save_run(
        config = {"objective": func_name, "dim": DIM, "lower": lower.tolist(),
                  "upper": upper.tolist(), "n_particles": N_PARTICLES, "w": W,
                  "c1": C1, "c2": C2, "max_iters": MAX_ITERS, "tol": TOL,
                  "stagnation_iters": STAGNATION, "v_init_scale": 0.1,
                  "seed": SEED, "evaluator": "joblib", "bounds_policy": "clamp"},
        result   = result_v5,
        base_dir = "results",
    )

    #run pyswarm — same parameters for a fair comparison
    print("Running pyswarm...")
    t_start = time.perf_counter()
    _, fit_pyswarm = pyswarm_pso(
        func,
        lower.tolist(), upper.tolist(),
        swarmsize = N_PARTICLES,
        omega     = W,
        phip      = C1,
        phig      = C2,
        maxiter   = MAX_ITERS,
        minstep   = TOL,
        minfunc   = TOL,
        debug     = False,
    )
    t_pyswarm = time.perf_counter() - t_start

    #run scipy differential_evolution — reference global optimiser, no gradient needed
    #popsize scales population to N_PARTICLES total (popsize * dim = total individuals)
    print("Running scipy differential_evolution...")
    bounds_scipy = [(lower[i], upper[i]) for i in range(DIM)]
    t_start = time.perf_counter()
    scipy_result = differential_evolution(
        func,
        bounds    = bounds_scipy,
        maxiter   = MAX_ITERS,
        popsize   = max(1, N_PARTICLES // DIM),
        tol       = TOL,
        seed      = SEED,
        workers   = 1,
    )
    t_scipy = time.perf_counter() - t_start
    fit_scipy = float(scipy_result.fun)

    #comparison table
    comparison_table = PrettyTable()
    comparison_table.field_names = ["Variant", "Best fitness", "Iterations", "Time (s)"]
    comparison_table.align = "l"
    comparison_table.add_rows([
        ["V0 Sequential",                f"{result_v0['best_fitness']:.6e}", result_v0["iterations"], f"{t_v0:.3f}s"],
        ["V1 Threading",                 f"{result_v1['best_fitness']:.6e}", result_v1["iterations"], f"{t_v1:.3f}s"],
        ["V2 Processes",                 f"{result_v2['best_fitness']:.6e}", result_v2["iterations"], f"{t_v2:.3f}s"],
        ["V3 Asyncio",                   f"{result_v3['best_fitness']:.6e}", result_v3["iterations"], f"{t_v3:.3f}s"],
        ["V4 NumPy",                     f"{result_v4['best_fitness']:.6e}", result_v4["iterations"], f"{t_v4:.3f}s"],
        ["V5 Joblib",                    f"{result_v5['best_fitness']:.6e}", result_v5["iterations"], f"{t_v5:.3f}s"],
        ["pyswarm",                      f"{fit_pyswarm:.6e}",               "—",                     f"{t_pyswarm:.3f}s"],
        ["scipy differential_evolution", f"{fit_scipy:.6e}",                 scipy_result.nit,        f"{t_scipy:.3f}s"],
    ])
    print(f"\n=== Results — {func_name} (dim={DIM}) ===")
    print(comparison_table)

    logger.info("Results saved in: results/")


if __name__ == "__main__":
    main()