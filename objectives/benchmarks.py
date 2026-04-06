"""
Standard benchmark functions for testing the PSO optimiser.
All functions are to be minimised. Global minimum is 0 for all except
Rosenbrock

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""
import numpy as np


def sphere(x: np.ndarray) -> float:
    """
    f(x) = sum(x_i^2)
    """
    return float(np.sum(x * x))


def rosenbrock(x: np.ndarray) -> float:
    """
    f(x) = sum(100(x_{i+1} - x_i^2)^2 + (1 - x_i)^2)
    """
    xi = x[:-1]
    x_next = x[1:]

    return float(np.sum(100.0 * (x_next - xi * xi) ** 2 + (1.0 - xi) ** 2))


def rastrigin(x: np.ndarray) -> float:
    """
    f(x) = 10d + sum(x_i^2 - 10 cos(2π x_i))
    """
    d = x.shape[0]

    return float(
        10.0 * d + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x))
    )


def ackley(x: np.ndarray) -> float:
    a = 20.0
    b = 0.2
    c = 2.0 * np.pi

    d = x.shape[0]

    sum_sq  = float(np.sum(x * x))
    sum_cos = float(np.sum(np.cos(c * x)))

    term1 = -a * np.exp(-b * np.sqrt(sum_sq / d))
    term2 = -np.exp(sum_cos / d)

    return float(term1 + term2 + a + np.e)