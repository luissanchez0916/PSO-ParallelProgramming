"""
v4_numpy.py
Vectorised fitness evaluator using NumPy (V4).

Instead of evaluating particles one by one with a Python loop (V0) or
distributing them across threads/processes (V1/V2), this evaluator passes
the entire position matrix to the objective function at once using
np.apply_along_axis.

How it works:
    np.apply_along_axis(func, axis=1, arr=positions)
    applies func to each row of positions (i.e. each particle),
    returning a (n_particles,) array of fitness values.

    This avoids the Python loop overhead entirely — the iteration happens
    inside NumPy's C layer, which is significantly faster than a Python for loop.

Advantage over V0:
    No Python-level loop. NumPy handles the iteration internally.

Advantage over V1/V2:
    No thread/process creation overhead. No GIL issues. No IPC serialisation.
    Works with any objective function without modification.

Limitation:
    apply_along_axis is not true parallelism — it still evaluates particles
    sequentially under the hood. For true vectorisation, the objective function
    would need to accept the full (n_particles, dim) matrix directly.
    That would require rewriting benchmarks.py, which we intentionally avoid here.

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np
from typing import Callable


class NumpyEvaluator:
    """
    NumPy-based vectorised evaluator (V4).
    Uses np.apply_along_axis to evaluate all particles without a Python loop.

    Same interface as Evaluator (V0), ThreadEvaluator (V1),
    ProcessEvaluator (V2) and AsyncEvaluator (V3).
    """

    def __init__(self, objective: Callable[[np.ndarray], float]) -> None:
        # stores the objective function — no workers or pools needed
        self.objective = objective

    def evaluate(self, positions: np.ndarray) -> np.ndarray:
        """
        Evaluates the fitness of all particles using np.apply_along_axis.

        Parameters
        ----------
        positions : (n_particles, dim) array of particle positions

        Returns
        -------
        fitness : (n_particles,) array of fitness values
        """
        # apply objective function to each row (each particle) of the matrix
        # axis=1 means: apply along rows, i.e. one call per particle
        return np.apply_along_axis(self.objective, 1, positions)