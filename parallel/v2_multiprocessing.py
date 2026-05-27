"""
Parallel fitness evaluator using multiple processes (V2).

Uses ProcessPoolExecutor from concurrent.futures to evaluate particle
fitness across separate processes. Unlike threads (V1), processes bypass
the GIL and can run truly in parallel on multiple CPU cores.

Batching (chunksize): Instead of sending one particle per task, we group particles into
batches (chunks) and send each batch to a worker process. This reduces
the number of IPC calls and lowers serialisation overhead, which is
especially useful when n_particles is large.

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np
from typing import Callable
from concurrent.futures import ProcessPoolExecutor


def _evaluate_batch(args: tuple) -> list:
    """
    Evaluates a batch of particle positions sequentially within a worker process.
    """
    objective, positions = args
    return [float(objective(pos)) for pos in positions]


class ProcessEvaluator:
    """
    Process-based evaluator (V2).
    Evaluates particle fitness in parallel using separate OS processes,
    bypassing the GIL for true parallelism.
    """

    def __init__(self, objective: Callable[[np.ndarray], float],
                 n_workers: int = 4,
                 chunksize: int = 10) -> None:
        """
        Initialises the process evaluator.

        Parameters:
        objective  : objective function to minimise
        n_workers  : number of worker processes (default: 4)
        chunksize  : number of particles per batch sent to each process.
                     Higher values reduce IPC overhead but may unbalance load.
        """
        self.objective = objective
        self.n_workers = n_workers
        self.chunksize = chunksize

        # create the pool once here and reuse it across all PSO iterations
        # avoids creating/destroying processes 300 times per run (very slow on Windows)
        self._executor = ProcessPoolExecutor(max_workers=self.n_workers)

    def evaluate(self, positions: np.ndarray) -> np.ndarray:
        """
        Evaluates the fitness of all particles in parallel using processes.
        """
        n = positions.shape[0]

        batches = []
        for start in range(0, n, self.chunksize):
            end = min(start + self.chunksize, n)
            batch = [positions[i] for i in range(start, end)]
            batches.append((self.objective, batch))

        # reuse the persistent pool — no process creation overhead here
        # map() keeps results in order and blocks until all are done
        batch_results = list(self._executor.map(_evaluate_batch, batches))

        fitness_list = []
        for batch in batch_results:
            fitness_list.extend(batch)

        return np.array(fitness_list)

    def shutdown(self) -> None:
        """Shuts down the worker pool. Call after the PSO run finishes."""
        self._executor.shutdown(wait=True)