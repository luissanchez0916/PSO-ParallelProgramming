"""
Applies PSO to a real-world use case: minimising the daily HVAC energy
consumption of an office building by optimising six control parameters.

Runs all parallel variants (V0-V5) and compares them against the default
naive configuration, reporting energy savings and execution times.

python run_energy.py

@Author: Luis Sanchez
@Date: May 2026
Parallel Programming
"""

import time
import numpy as np
import logging
from prettytable import PrettyTable

from core.pso import PSO
from core.evaluator import Evaluator
from parallel.v1_threading import ThreadEvaluator
from parallel.v2_multiprocessing import ProcessEvaluator
from parallel.v3_asyncio import AsyncEvaluator
from parallel.v4_numpy import NumpyEvaluator
from parallel.v5_joblib import JoblibEvaluator
from storage.save import save_run
from use_case.energy import (
    energy_consumption,
    energy_consumption_async,
    LOWER, UPPER, DIM,
    DEFAULT_CONFIG,
    PARAM_NAMES,
    describe_config,
    plot_energy_results,
)

#logging 
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

#PSO hyperparameters 
SEED        = 42
N_PARTICLES = 50
W           = 0.7298
C1          = 1.49618
C2          = 1.49618
MAX_ITERS   = 200
TOL         = 1e-8
STAGNATION  = 40

RESULTS_DIR = "results/energy"


def _run_pso(evaluator, objective=energy_consumption) -> tuple:
    """Runs PSO with the given evaluator and returns (result, elapsed_time)."""
    t_start = time.perf_counter()
    pso = PSO(
        objective        = objective,
        dim              = DIM,
        lower            = LOWER,
        upper            = UPPER,
        n_particles      = N_PARTICLES,
        w                = W,
        c1               = C1,
        c2               = C2,
        max_iters        = MAX_ITERS,
        tol              = TOL,
        stagnation_iters = STAGNATION,
        v_init_scale     = 0.1,
        seed             = SEED,
        evaluator        = evaluator,
    )
    result  = pso.run()
    elapsed = time.perf_counter() - t_start
    return result, elapsed


def main() -> None:

    #baseline: default naive configuration 
    energy_default = energy_consumption(DEFAULT_CONFIG)

    print("\n" + "=" * 60)
    print("  PSO — Building HVAC Energy Optimisation")
    print("=" * 60)
    print(f"\n  Default configuration energy: {energy_default:.2f} kWh/day")
    print(describe_config(DEFAULT_CONFIG, "Default config"))

    #parameters table 
    params_table = PrettyTable()
    params_table.field_names = ["Parameter", "Value"]
    params_table.align = "l"
    params_table.add_rows([
        ["Dimension",    DIM],
        ["Particles",    N_PARTICLES],
        ["w",            W],
        ["c1",           C1],
        ["c2",           C2],
        ["Max iters",    MAX_ITERS],
        ["Tolerance",    TOL],
        ["Stagnation",   STAGNATION],
        ["Seed",         SEED],
    ])
    print("\n=== PSO Parameters ===")
    print(params_table)

    #run all variants 
    print("\n=== Running all variants ===")

    print("  V0 Sequential...")
    evaluator_v0     = Evaluator(energy_consumption)
    result_v0, t_v0  = _run_pso(evaluator_v0)

    print("  V1 Threading...")
    evaluator_v1     = ThreadEvaluator(energy_consumption, n_workers=4)
    result_v1, t_v1  = _run_pso(evaluator_v1)

    print("  V2 Processes...")
    evaluator_v2     = ProcessEvaluator(energy_consumption, n_workers=4, chunksize=10)
    result_v2, t_v2  = _run_pso(evaluator_v2)
    evaluator_v2.shutdown()

    print("  V3 Asyncio...")
    evaluator_v3     = AsyncEvaluator(energy_consumption_async, n_workers=4)
    result_v3, t_v3  = _run_pso(evaluator_v3, objective=energy_consumption_async)

    print("  V4 NumPy...")
    evaluator_v4     = NumpyEvaluator(energy_consumption)
    result_v4, t_v4  = _run_pso(evaluator_v4)

    print("  V5 Joblib...")
    evaluator_v5     = JoblibEvaluator(energy_consumption, n_jobs=4, batch_size=10)
    result_v5, t_v5  = _run_pso(evaluator_v5)

    # all variants should agree on the same optimal configuration 
    # use V0 result as the reference optimal (all variants optimise the same function)
    best_result = min(
        [result_v0, result_v1, result_v2, result_v3, result_v4, result_v5],
        key=lambda r: r["best_fitness"],
    )
    x_optimal      = best_result["best_position"]
    energy_optimal = best_result["best_fitness"]
    saving_kwh     = energy_default - energy_optimal
    saving_pct     = 100 * saving_kwh / energy_default if energy_default > 0 else 0.0

    #results table: variant comparison
    comparison_table = PrettyTable()
    comparison_table.field_names = [
        "Variant", "Energy (kWh)", "Saving (kWh)", "Saving (%)", "Iters", "Time (s)"
    ]
    comparison_table.align = "l"

    for label, result, t in [
        ("V0 Sequential", result_v0, t_v0),
        ("V1 Threading",  result_v1, t_v1),
        ("V2 Processes",  result_v2, t_v2),
        ("V3 Asyncio",    result_v3, t_v3),
        ("V4 NumPy",      result_v4, t_v4),
        ("V5 Joblib",     result_v5, t_v5),
    ]:
        fit      = result["best_fitness"]
        sav_kwh  = energy_default - fit
        sav_pct  = 100 * sav_kwh / energy_default if energy_default > 0 else 0.0
        comparison_table.add_row([
            label,
            f"{fit:.2f}",
            f"{sav_kwh:.2f}",
            f"{sav_pct:.1f}%",
            result["iterations"],
            f"{t:.3f}s",
        ])

    print("\n=== Results — all variants ===")
    print(comparison_table)

    #optimal configuration in real terms
    print(f"\n  Default energy  : {energy_default:.2f} kWh/day")
    print(f"  Optimal energy  : {energy_optimal:.2f} kWh/day")
    print(f"  Total saving    : {saving_kwh:.2f} kWh  ({saving_pct:.1f}%)")
    print(describe_config(x_optimal, "Optimal configuration found by PSO"))

    #parameter comparison table
    param_table = PrettyTable()
    param_table.field_names = ["Parameter", "Default", "PSO Optimal", "Change"]
    param_table.align = "l"

    for name, v_def, v_opt in zip(PARAM_NAMES, DEFAULT_CONFIG, x_optimal):
        change = v_opt - v_def
        sign   = "+" if change >= 0 else ""
        param_table.add_row([name, f"{v_def:.2f}", f"{v_opt:.2f}", f"{sign}{change:.2f}"])

    print("\n=== Parameter comparison: default vs PSO optimal ===")
    print(param_table)

    #save results
    config_base = {
        "use_case":     "building_energy",
        "dim":          DIM,
        "lower":        LOWER.tolist(),
        "upper":        UPPER.tolist(),
        "n_particles":  N_PARTICLES,
        "w":            W,
        "c1":           C1,
        "c2":           C2,
        "max_iters":    MAX_ITERS,
        "tol":          TOL,
        "stagnation_iters": STAGNATION,
        "v_init_scale": 0.1,
        "seed":         SEED,
        "bounds_policy": "clamp",
        "energy_default_kwh": energy_default,
    }

    for evaluator_name, result in [
        ("sequential",    result_v0),
        ("threading",     result_v1),
        ("multiprocessing", result_v2),
        ("asyncio",       result_v3),
        ("numpy",         result_v4),
        ("joblib",        result_v5),
    ]:
        save_run(
            config   = {**config_base, "evaluator": evaluator_name},
            result   = result,
            base_dir = RESULTS_DIR,
        )

    logger.info("Results saved to: %s", RESULTS_DIR)

    #plot
    plot_energy_results(
        x_optimal  = x_optimal,
        x_default  = DEFAULT_CONFIG,
        output_dir = RESULTS_DIR,
    )

    print("\n" + "=" * 60)
    print("  Done. Results saved to results/energy/")
    print("=" * 60)


if __name__ == "__main__":
    main()