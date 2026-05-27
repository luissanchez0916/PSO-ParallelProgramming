"""
Asynchronous evaluator for PSO using asyncio coroutines.
Concurrency is cooperative (single thread, no GIL), ideal for
I/O-bound or latency-simulated objective functions.

Async wrappers delegate to the existing sync benchmarks in
objectives/benchmarks.py and add an asyncio.sleep() to simulate
I/O latency — the await point that allows the event loop to
interleave particle evaluations concurrently.

@Author: Luis Sanchez
@Date: April 2026
Parallel Programming
"""

import asyncio
from typing import Callable, Awaitable
import numpy as np
from objectives.benchmarks import sphere, rosenbrock, rastrigin, ackley


async def sphere_async(x: np.ndarray) -> float:
    """Async wrapper for sphere — simulates I/O latency via asyncio.sleep."""
    await asyncio.sleep(0.001)  # yield control to event loop (simulates I/O wait)
    return sphere(x)


async def rosenbrock_async(x: np.ndarray) -> float:
    """Async wrapper for rosenbrock — simulates I/O latency via asyncio.sleep."""
    await asyncio.sleep(0.001)
    return rosenbrock(x)


async def rastrigin_async(x: np.ndarray) -> float:
    """Async wrapper for rastrigin — simulates I/O latency via asyncio.sleep."""
    await asyncio.sleep(0.001)
    return rastrigin(x)


async def ackley_async(x: np.ndarray) -> float:
    """Async wrapper for ackley — simulates I/O latency via asyncio.sleep."""
    await asyncio.sleep(0.001)
    return ackley(x)

class AsyncEvaluator:
    """
    Evaluates PSO particle fitness using asyncio coroutines.

    All particles are launched as concurrent tasks via asyncio.gather(),
    so the event loop interleaves their execution during I/O waits.
    The public evaluate() method is synchronous (called by the PSO core)
    and drives the async event loop internally with asyncio.run().

    The objective must be an async coroutine — use the async wrappers
    defined in this module (sphere_async, rosenbrock_async, etc.).

    Best suited for objective functions that simulate or involve real
    I/O latency. For CPU-bound functions without await points,
    concurrency gains are minimal since asyncio runs on a single thread.
    """

    def __init__(
        self,
        objective: Callable[[np.ndarray], Awaitable[float]],
        n_workers: int = 4,  # kept for interface parity with V1/V2; unused internally
    ) -> None:
        """
        Parameters
        ----------
        objective : async coroutine accepting a 1-D position array and
                    returning a float fitness value
        n_workers : unused — asyncio is single-threaded; parameter kept
                    for interface compatibility with V1 and V2
        """
        self.objective = objective
        self.n_workers = n_workers  # interface parity only

    # ── internal async runner ──────────────────

    async def _evaluate_all(self, positions: np.ndarray) -> list[float]:
        """
        Launch one coroutine task per particle and gather results concurrently.

        Parameters
        ----------
        positions : (n_particles, dim) array of particle positions

        Returns
        -------
        list of n_particles fitness values, order preserved
        """
        n = positions.shape[0]
        # one Task per particle — all scheduled concurrently on the event loop
        tasks = [
            asyncio.create_task(self.objective(positions[i]))
            for i in range(n)
        ]
        # gather suspends here until all tasks complete; order is preserved
        results: list[float] = await asyncio.gather(*tasks)
        return results

    # ── public synchronous interface ──────────

    def evaluate(self, positions: np.ndarray) -> np.ndarray:
        """
        Synchronous entry point called by the PSO core on every iteration.
        Internally drives an asyncio event loop to evaluate all particles
        concurrently via coroutine tasks.

        Parameters
        ----------
        positions : (n_particles, dim) array of particle positions

        Returns
        -------
        fitness : (n_particles,) array of fitness values
        """
        # asyncio.run() creates a fresh event loop, executes the coroutine,
        # then closes the loop — correct and safe for repeated synchronous calls
        results: list[float] = asyncio.run(self._evaluate_all(positions))
        return np.array(results, dtype=float)