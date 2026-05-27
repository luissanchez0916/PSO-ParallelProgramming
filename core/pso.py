"""
Core PSO engine: canonical global-best PSO for minimising continuous functions
with box constraints. The evaluator and boundary policy are injected at runtime,
so the core never changes between variant.

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np
from typing import Any, Callable, Optional
import logging
import time

from core.swarm import Swarm
from core.bounds import ClampBounds
from core.evaluator import Evaluator

logger = logging.getLogger(__name__)


class PSO:
    """
    Canonical PSO (gbest) for minimizing continuous functions with box-type bounds.
    The core remains unchanged across variants: only the evaluator and bounds_policy are swapped.
    """

    def __init__(
        self,
        objective,
        dim,
        lower,
        upper,
        n_particles,
        w,
        c1,
        c2,
        max_iters,
        tol=None,
        stagnation_iters=None,
        v_init_scale=0.1,
        seed=None,
        evaluator=None,
        bounds_policy=None,
        save_trajectory: bool = False,
    ) -> None:

        self.objective = objective
        self.dim = int(dim)

        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)

        #Check that “lower” is the correct size
        if self.lower.shape != (self.dim,) or self.upper.shape != (self.dim,):
            raise ValueError("lower and upper must have shape (dim,)")
        #Check that lower < upper in each dimension
        if not np.all(self.lower < self.upper):
            raise ValueError("each lower[i] must be < than upper[i]")

        self.n_particles = int(n_particles)
        if self.n_particles <= 0:
            raise ValueError("n_particles must be > 0")

        self.w = float(w)
        self.c1 = float(c1)
        self.c2 = float(c2)

        self.max_iters = int(max_iters)
        if self.max_iters <= 0:
            raise ValueError("max_iters must be > 0")
#####
        self.tol = tol
        self.stagnation_iters = stagnation_iters

        self.v_init_scale = float(v_init_scale)
        if self.v_init_scale <= 0:
            raise ValueError("v_init_scale must be > 0")

        self.range = self.upper - self.lower
        self.rng = np.random.default_rng(seed)
#####
        self.evaluator = evaluator if evaluator is not None else Evaluator(self.objective)
        self.bounds_policy = bounds_policy if bounds_policy is not None else ClampBounds()
        self.save_trajectory = save_trajectory

        logger.info(
            "PSO completed | dim=%d | n_particles=%d | w=%.4f | c1=%.4f | c2=%.4f"
            " | max_iters=%d | seed=%s | evaluator=%s",
            self.dim, self.n_particles, self.w, self.c1, self.c2,
            self.max_iters, seed, type(self.evaluator).__name__,
        )

    def _init_swarm(self) -> Swarm:
        n = self.n_particles
        d = self.dim

        x = self.lower + self.rng.random((n, d)) * self.range
        v = (self.rng.random((n, d)) * 2.0 - 1.0) * (self.v_init_scale * self.range)
        f = self.evaluator.evaluate(x)
        
        #evaluates the initial fitness and uses it as the initial best value for each particle.
        pbest_x = x.copy()
        pbest_f = f.copy()

        best_idx = int(np.argmin(pbest_f))
        gbest_x  = pbest_x[best_idx].copy()
        gbest_f  = float(pbest_f[best_idx])

        return Swarm(x, v, pbest_x, pbest_f, gbest_x, gbest_f, n, d)

    def run(self) -> dict[str, Any]:
        logger.info("Starting run PSO")

        #total run time
        t_total_start = time.perf_counter()

        swarm = self._init_swarm()

        history: dict[str, list] = {
            "iter":         [],
            "best_fitness": [],
            "mean_fitness": [],
        }

        #trajectory fields only allocated when requested (avoid memory cost on normal runs)
        if self.save_trajectory:
            history["positions"] = []
            history["gbest_x"]   = []

        best_so_far = float(swarm.gbest_f)
        no_improve  = 0

        #time acumulators
        t_eval_total   = 0.0
        t_update_total = 0.0

        for it in range(self.max_iters):

            #velocity and position actualization 
            t_update_start = time.perf_counter()

            r1 = self.rng.random((swarm.n_particles, swarm.dim))
            r2 = self.rng.random((swarm.n_particles, swarm.dim))

            cognitive = self.c1 * r1 * (swarm.pbest_x - swarm.x)
            social    = self.c2 * r2 * (swarm.gbest_x - swarm.x)
            swarm.v   = self.w * swarm.v + cognitive + social
            swarm.x   = swarm.x + swarm.v

            swarm.x, swarm.v = self.bounds_policy.apply(
                swarm.x, swarm.v, self.lower, self.upper
            )

            t_update_total += time.perf_counter() - t_update_start

            #fitness evaluation
            t_eval_start = time.perf_counter()
            fitness = self.evaluator.evaluate(swarm.x)
            t_eval_total += time.perf_counter() - t_eval_start

            #new best personal
            improved = fitness < swarm.pbest_f
            if np.any(improved):
                swarm.pbest_f[improved] = fitness[improved]
                swarm.pbest_x[improved] = swarm.x[improved]

            #new best global
            best_idx = int(np.argmin(swarm.pbest_f))
            current_best = float(swarm.pbest_f[best_idx])
            if current_best < swarm.gbest_f:
                swarm.gbest_f = current_best
                swarm.gbest_x = swarm.pbest_x[best_idx].copy()

            #save results
            history["iter"].append(float(it))
            history["best_fitness"].append(float(swarm.gbest_f))
            history["mean_fitness"].append(float(np.mean(fitness)))

            #save particle positions and global best for animation (only when requested)
            if self.save_trajectory:
                history["positions"].append(swarm.x.copy())
                history["gbest_x"].append(swarm.gbest_x.copy())

            if it % 10 == 0 or it == self.max_iters - 1:
                logger.debug(
                    "iter=%d | best_fitness=%.6e | mean_fitness=%.6e",
                    it, swarm.gbest_f, float(np.mean(fitness)),
                )

            #stagnation-based stop criterion
            if self.tol is not None:
                if best_so_far - float(swarm.gbest_f) >= self.tol:
                    best_so_far = float(swarm.gbest_f)
                    no_improve  = 0
                else:
                    no_improve += 1
            else:
                if float(swarm.gbest_f) < best_so_far:
                    best_so_far = float(swarm.gbest_f)
                    no_improve  = 0
                else:
                    no_improve += 1

            if self.stagnation_iters is not None and no_improve >= self.stagnation_iters:
                logger.info("Stopped due to iteration stagnation %d", it)
                break

        t_total = time.perf_counter() - t_total_start

        logger.info(
            "Run completed | iters=%d | best_fitness=%.6e"
            " | t_total=%.4fs | t_eval=%.4fs | t_update=%.4fs",
            len(history["iter"]), float(swarm.gbest_f),
            t_total, t_eval_total, t_update_total,
        )

        return {
            "best_position": swarm.gbest_x,
            "best_fitness":  float(swarm.gbest_f),
            "iterations":    len(history["iter"]),
            "history":       history,
            "timings": {
                "t_total":   t_total,
                "t_eval":    t_eval_total,
                "t_update":  t_update_total,
            },
        }