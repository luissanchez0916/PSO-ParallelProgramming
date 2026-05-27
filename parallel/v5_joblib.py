"""
Parallel fitness evaluator using Joblib (V5).

Joblib is a high-level parallelism library that abstracts over the backend
(processes, threads, or loky) and handles batching and serialisation automatically.
It is the same library scikit-learn uses internally to parallelise cross-validation
and grid searches.

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np
from typing import Callable
from joblib import Parallel, delayed


def _evaluate_one(objective: Callable, position: np.ndarray) -> float:
    """Evaluates a single particle. Top-level function so joblib can pickle it."""
    return float(objective(position))


class JoblibEvaluator:
    """
    Joblib-based evaluator (V5).
    Evaluates particle fitness in parallel using joblib's Parallel + delayed pattern.
    Uses the 'loky' backend by default (persistent process pool, no GIL).
    """

    def __init__(
        self,
        objective: Callable[[np.ndarray], float],
        n_jobs: int    = 4,
        backend: str   = "loky",
        batch_size: int = 10,
    ) -> None:
        """
        Initialises the Joblib evaluator.

        Parameters
        ----------
        objective   : objective function to minimise
        n_jobs      : number of parallel workers (-1 = all available cores)
        backend     : joblib backend — 'loky' (processes, default), 'threading', or 'multiprocessing'
        batch_size  : number of tasks dispatched to each worker per batch.
                      Higher values reduce dispatch overhead, same role as chunksize in V2.
        """
        self.objective  = objective
        self.n_jobs     = n_jobs
        self.backend    = backend
        self.batch_size = batch_size

    def evaluate(self, positions: np.ndarray) -> np.ndarray:
        """
        Evaluates the fitness of all particles in parallel using joblib.

        positions : (n_particles, dim) array
        returns   : (n_particles,) array of fitness values
        """
        fitness = Parallel(n_jobs=self.n_jobs, backend=self.backend, batch_size=self.batch_size)(
            delayed(_evaluate_one)(self.objective, positions[i])
            for i in range(positions.shape[0])
        )
        return np.array(fitness)