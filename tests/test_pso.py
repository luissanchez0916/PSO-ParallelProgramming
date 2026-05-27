"""
Tests for the PSO core.
Covers these 4 cases:
    1. Reproducibility by seed
    2. Boundary handling
    3. Monotonicity of gbest (never gets worse)
    4. Basic convergence on Sphere

pytest tests/ -v

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np
import pytest

from core.pso import PSO
from objectives.benchmarks import sphere, rastrigin



#function to create a quick PSO for testing
def make_pso(dim=5, seed=0, n_particles=20, max_iters=50, objective=sphere):
    lower = np.full(dim, -5.12)
    upper = np.full(dim,  5.12)
    return PSO(
        objective = objective,
        dim = dim,
        lower = lower,
        upper = upper,
        n_particles = n_particles,
        w = 0.7298,
        c1 = 1.49618,
        c2 = 1.49618,
        max_iters = max_iters,
        tol = None,
        stagnation_iters = None,
        v_init_scale = 0.1,
        seed = seed,
    )



# Test 1: Reproducibility by seed

def test_same_seed_same_result():
    #two runs with the same seed must produce exactly the same result
    result1 = make_pso(seed=42).run()
    result2 = make_pso(seed=42).run()

    assert result1["best_fitness"] == result2["best_fitness"]
    assert result1["history"]["best_fitness"] == result2["history"]["best_fitness"]


def test_different_seed_different_result():
    #two runs with different seeds must produce different results
    result1 = make_pso(seed=0).run()
    result2 = make_pso(seed=1).run()

    assert result1["history"]["best_fitness"] != result2["history"]["best_fitness"]


# Test 2: Boundary handling

def test_positions_within_bounds():
    #all evaluated positions must stay within [lower, upper]
    dim   = 3
    lower = np.full(dim, -2.0)
    upper = np.full(dim,  2.0)

    positions_seen = []

    def objective_capture(x):
        positions_seen.append(x.copy())
        return float(np.sum(x ** 2))

    pso = PSO(
        objective = objective_capture,
        dim = dim,
        lower = lower,
        upper = upper,
        n_particles = 10,
        w = 0.7298,
        c1 = 1.49618,
        c2 = 1.49618,
        max_iters = 30,
        tol = None,
        stagnation_iters = None,
        v_init_scale = 0.1,
        seed = 0,
    )
    pso.run()

    for pos in positions_seen:
        assert np.all(pos >= lower - 1e-10)
        assert np.all(pos <= upper + 1e-10)


# Test 3: Monotonicity of gbest

def test_gbest_never_gets_worse_sphere():
    #best fitness must never increase between iterations on Sphere
    result = make_pso(seed=0, max_iters=100).run()
    hist   = result["history"]["best_fitness"]

    for i in range(1, len(hist)):
        assert hist[i] <= hist[i - 1] + 1e-12


def test_gbest_never_gets_worse_rastrigin():
    #best fitness must never increase between iterations on Rastrigin
    result = make_pso(seed=0, max_iters=100, objective=rastrigin).run()
    hist   = result["history"]["best_fitness"]

    for i in range(1, len(hist)):
        assert hist[i] <= hist[i - 1] + 1e-12


# Test 4: Basic convergence on Sphere

def test_convergence_sphere_dim2():
    #PSO must converge close to 0 on d=2
    pso = PSO(
        objective = sphere,
        dim = 2,
        lower = np.full(2, -5.12),
        upper = np.full(2,  5.12),
        n_particles = 30,
        w = 0.7298,
        c1 = 1.49618,
        c2 = 1.49618,
        max_iters = 300,
        tol = None,
        stagnation_iters = None,
        v_init_scale = 0.1,
        seed = 0,
    )
    result = pso.run()
    assert result["best_fitness"] < 1e-4


def test_convergence_sphere_dim10():
    #PSO must converge reasonably well on Sphere d=10
    pso = PSO(
        objective = sphere,
        dim = 10,
        lower = np.full(10, -5.12),
        upper = np.full(10,  5.12),
        n_particles = 50,
        w = 0.7298,
        c1 = 1.49618,
        c2 = 1.49618,
        max_iters = 500,
        tol = None,
        stagnation_iters = None,
        v_init_scale = 0.1,
        seed = 0,
    )
    result = pso.run()
    assert result["best_fitness"] < 1e-3


# Parameter validation tests

def test_error_lower_greater_than_upper():
    #must raise ValueError if lower >= upper in any dimension
    with pytest.raises(ValueError):
        PSO(
            objective = sphere,
            dim = 2,
            lower = np.array([5.0, -1.0]),
            upper = np.array([1.0,  1.0]),
            n_particles = 10,
            w = 0.7,
            c1 = 1.5,
            c2 = 1.5,
            max_iters = 10,
            tol = None,
            stagnation_iters = None,
            v_init_scale = 0.1,
            seed = 0,
        )


def test_error_n_particles_zero():
    #must raise ValueError if n_particles <= 0
    with pytest.raises(ValueError):
        make_pso(n_particles=0)


# ══════════════════════════════════════════════════════════════════════════════
# Test 5: save_trajectory flag
# ══════════════════════════════════════════════════════════════════════════════

def test_save_trajectory_false_by_default():
    # when save_trajectory=False (default), history must NOT contain positions or gbest_x
    result = make_pso(seed=0, max_iters=10).run()
    assert "positions" not in result["history"]
    assert "gbest_x"   not in result["history"]


def test_save_trajectory_true_keys_exist():
    # when save_trajectory=True, history must contain positions and gbest_x
    pso = PSO(
        objective        = sphere,
        dim              = 3,
        lower            = np.full(3, -5.12),
        upper            = np.full(3,  5.12),
        n_particles      = 10,
        w                = 0.7298,
        c1               = 1.49618,
        c2               = 1.49618,
        max_iters        = 20,
        tol              = None,
        stagnation_iters = None,
        v_init_scale     = 0.1,
        seed             = 0,
        save_trajectory  = True,
    )
    result = pso.run()
    assert "positions" in result["history"]
    assert "gbest_x"   in result["history"]


def test_save_trajectory_shapes():
    # positions must have shape (n_iters, n_particles, dim)
    # gbest_x must have shape (n_iters, dim)
    dim         = 3
    n_particles = 10
    max_iters   = 20

    pso = PSO(
        objective        = sphere,
        dim              = dim,
        lower            = np.full(dim, -5.12),
        upper            = np.full(dim,  5.12),
        n_particles      = n_particles,
        w                = 0.7298,
        c1               = 1.49618,
        c2               = 1.49618,
        max_iters        = max_iters,
        tol              = None,
        stagnation_iters = None,
        v_init_scale     = 0.1,
        seed             = 0,
        save_trajectory  = True,
    )
    result    = pso.run()
    n_iters   = result["iterations"]
    positions = result["history"]["positions"]
    gbest_x   = result["history"]["gbest_x"]

    assert len(positions) == n_iters
    assert len(gbest_x)   == n_iters

    for frame in positions:
        assert frame.shape == (n_particles, dim)

    for gbest in gbest_x:
        assert gbest.shape == (dim,)


def test_save_trajectory_gbest_monotonic():
    # gbest_x positions must correspond to monotonically improving fitness
    pso = PSO(
        objective        = sphere,
        dim              = 3,
        lower            = np.full(3, -5.12),
        upper            = np.full(3,  5.12),
        n_particles      = 15,
        w                = 0.7298,
        c1               = 1.49618,
        c2               = 1.49618,
        max_iters        = 50,
        tol              = None,
        stagnation_iters = None,
        v_init_scale     = 0.1,
        seed             = 0,
        save_trajectory  = True,
    )
    result  = pso.run()
    gbest_x = result["history"]["gbest_x"]
    fitness = [sphere(g) for g in gbest_x]

    for i in range(1, len(fitness)):
        assert fitness[i] <= fitness[i - 1] + 1e-12


# ══════════════════════════════════════════════════════════════════════════════
# Test 6: Parallel evaluators produce same result as V0
# ══════════════════════════════════════════════════════════════════════════════

from core.evaluator import Evaluator
from parallel.v1_threading import ThreadEvaluator
from parallel.v2_multiprocessing import ProcessEvaluator
from parallel.v4_numpy import NumpyEvaluator
from parallel.v5_joblib import JoblibEvaluator


def _make_pso_with_evaluator(evaluator, seed=0):
    """Helper: builds a small PSO with a given evaluator."""
    dim   = 5
    lower = np.full(dim, -5.12)
    upper = np.full(dim,  5.12)
    return PSO(
        objective        = sphere,
        dim              = dim,
        lower            = lower,
        upper            = upper,
        n_particles      = 20,
        w                = 0.7298,
        c1               = 1.49618,
        c2               = 1.49618,
        max_iters        = 50,
        tol              = None,
        stagnation_iters = None,
        v_init_scale     = 0.1,
        seed             = seed,
        evaluator        = evaluator,
    )


def test_v1_threading_same_result_as_v0():
    # V1 must produce the same best_fitness as V0 with the same seed
    result_v0 = _make_pso_with_evaluator(Evaluator(sphere),           seed=7).run()
    result_v1 = _make_pso_with_evaluator(ThreadEvaluator(sphere, n_workers=2), seed=7).run()
    assert abs(result_v0["best_fitness"] - result_v1["best_fitness"]) < 1e-10


def test_v2_processes_same_result_as_v0():
    # V2 must produce the same best_fitness as V0 with the same seed
    evaluator_v2 = ProcessEvaluator(sphere, n_workers=2, chunksize=5)
    result_v0    = _make_pso_with_evaluator(Evaluator(sphere), seed=7).run()
    result_v2    = _make_pso_with_evaluator(evaluator_v2,      seed=7).run()
    evaluator_v2.shutdown()
    assert abs(result_v0["best_fitness"] - result_v2["best_fitness"]) < 1e-10


def test_v4_numpy_same_result_as_v0():
    # V4 must produce the same best_fitness as V0 with the same seed
    result_v0 = _make_pso_with_evaluator(Evaluator(sphere),     seed=7).run()
    result_v4 = _make_pso_with_evaluator(NumpyEvaluator(sphere), seed=7).run()
    assert abs(result_v0["best_fitness"] - result_v4["best_fitness"]) < 1e-10


def test_v5_joblib_same_result_as_v0():
    # V5 must produce the same best_fitness as V0 with the same seed
    result_v0 = _make_pso_with_evaluator(Evaluator(sphere),                          seed=7).run()
    result_v5 = _make_pso_with_evaluator(JoblibEvaluator(sphere, n_jobs=2, batch_size=5), seed=7).run()
    assert abs(result_v0["best_fitness"] - result_v5["best_fitness"]) < 1e-10


# ══════════════════════════════════════════════════════════════════════════════
# Test 7: Energy use case
# ══════════════════════════════════════════════════════════════════════════════

from use_case.energy import (
    energy_consumption,
    DEFAULT_CONFIG,
    LOWER, UPPER,
)


def test_energy_default_config_positive():
    # default configuration must return a positive energy value
    result = energy_consumption(DEFAULT_CONFIG)
    assert result > 0.0


def test_energy_consumption_within_bounds():
    # any config within bounds must return a finite positive value
    rng     = np.random.default_rng(seed=0)
    configs = [LOWER + rng.random(6) * (UPPER - LOWER) for _ in range(20)]
    for cfg in configs:
        val = energy_consumption(cfg)
        assert np.isfinite(val)
        assert val >= 0.0


def test_energy_pso_improves_over_default():
    # PSO must find a configuration with lower energy than the default
    result = PSO(
        objective        = energy_consumption,
        dim              = 6,
        lower            = LOWER,
        upper            = UPPER,
        n_particles      = 30,
        w                = 0.7298,
        c1               = 1.49618,
        c2               = 1.49618,
        max_iters        = 100,
        tol              = None,
        stagnation_iters = None,
        v_init_scale     = 0.1,
        seed             = 0,
    ).run()
    assert result["best_fitness"] < energy_consumption(DEFAULT_CONFIG)