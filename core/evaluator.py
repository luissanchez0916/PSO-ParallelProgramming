"""
Sequential fitness evaluator for the PSO (V0).
Evaluates each particle one by one using a simple loop.

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np
from typing import Callable


class Evaluator:
    """
    Sequential evaluator (V0).
    Computes the fitness of each particle one at a time.
    """

    def __init__(self, objective: Callable[[np.ndarray], float]) -> None:
        self.objective = objective

    def evaluate(self, positions: np.ndarray) -> np.ndarray:
        """
        Evaluates the fitness of all particles sequentially.
        """
        n = positions.shape[0]
        fitness = np.empty(n, dtype=float)

        for i in range(n):
            fitness[i] = float(self.objective(positions[i]))

        return fitness