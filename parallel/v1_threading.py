"""
Parallel fitness evaluator using threads (V1).

Uses ThreadPoolExecutor from concurrent.futures to evaluate each
particle's fitness in a separate thread.

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np
from typing import Callable
from concurrent.futures import ThreadPoolExecutor


class ThreadEvaluator:
    """
    Thread-based evaluator (V1): evaluates each particle's fitness
    in a separate thread using ThreadPoolExecutor.

    Same interface as Evaluator (V0), only the implementation changes.
    """

    def __init__(self, objective: Callable[[np.ndarray], float], n_workers: int = 4) -> None:
        #stores the objective function and the number of workers
        self.objective = objective
        self.n_workers = n_workers

    def evaluate(self, positions: np.ndarray) -> np.ndarray:
        """
        Evaluates the fitness of all particles using threads.

        positions : (n_particles, dim)
        returns   : fitness (n_particles,)
        """
        n = positions.shape[0]

        #launch one thread per particle using ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            results = list(executor.map(
                lambda x: float(self.objective(x)),
                [positions[i] for i in range(n)]
            ))

        return np.array(results)