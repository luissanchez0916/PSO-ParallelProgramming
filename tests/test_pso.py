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