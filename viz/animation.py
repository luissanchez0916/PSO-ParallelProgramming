"""
Generates GIF animations of the PSO swarm evolving over iterations for d=2.

For each benchmark function, runs a fresh PSO with trajectory saving enabled
and produces a GIF showing:
    - Filled contour of the objective function landscape
    - Particle positions per iteration (blue dots)
    - Global best position per iteration (red star)
    - Iteration counter and best fitness value

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from typing import Callable

from core.pso import PSO
from core.evaluator import Evaluator


# resolution of the contour background grid (higher = sharper but slower to compute)
CONTOUR_RESOLUTION = 200
# number of contour levels drawn on the background
CONTOUR_LEVELS     = 40
# frames per second of the saved GIF
GIF_FPS            = 12


def _build_contour_grid(func: Callable, lower: float, upper: float) -> tuple:
    """
    Evaluates the objective function on a 2D meshgrid to build the contour background.

    Returns x_grid, y_grid (1D arrays) and Z (2D array of function values).
    """
    x_grid = np.linspace(lower, upper, CONTOUR_RESOLUTION)
    y_grid = np.linspace(lower, upper, CONTOUR_RESOLUTION)
    XX, YY = np.meshgrid(x_grid, y_grid)

    Z = np.empty_like(XX)
    for i in range(XX.shape[0]):
        for j in range(XX.shape[1]):
            Z[i, j] = func(np.array([XX[i, j], YY[i, j]]))

    return x_grid, y_grid, Z


def make_animation(
    func: Callable,
    func_name: str,
    lower_val: float,
    upper_val: float,
    output_dir: str,
    n_particles: int = 30,
    max_iters: int   = 80,
    seed: int        = 42,
) -> None:
    """
    Runs PSO on func (d=2) with trajectory saving and saves a GIF animation.

    Parameters
    ----------
    func        : sync objective function accepting a 1-D array of length 2
    func_name   : name used in the plot title and output filename
    lower_val   : lower bound (same for both dimensions)
    upper_val   : upper bound (same for both dimensions)
    output_dir  : folder where the GIF is saved
    n_particles : number of particles (default 30 — enough to show movement clearly)
    max_iters   : number of iterations to animate (default 80)
    seed        : RNG seed for reproducibility
    """
    os.makedirs(output_dir, exist_ok=True)

    lower = np.full(2, lower_val)
    upper = np.full(2, upper_val)

    # run PSO with trajectory saving enabled
    pso = PSO(
        objective        = func,
        dim              = 2,
        lower            = lower,
        upper            = upper,
        n_particles      = n_particles,
        w                = 0.7298,
        c1               = 1.49618,
        c2               = 1.49618,
        max_iters        = max_iters,
        tol              = None,
        stagnation_iters = None,
        v_init_scale     = 0.1,
        seed             = seed,
        evaluator        = Evaluator(func),
        save_trajectory  = True,
    )
    result = pso.run()

    positions_history = result["history"]["positions"]   # list of (n_particles, 2) arrays
    gbest_history     = result["history"]["gbest_x"]     # list of (2,) arrays
    fitness_history   = result["history"]["best_fitness"]

    # build contour background once (reused across all frames)
    x_grid, y_grid, Z = _build_contour_grid(func, lower_val, upper_val)

    # ── figure setup ──────────────────────────────────────────────────────────
    fig, (ax_main, ax_curve) = plt.subplots(
        1, 2, figsize=(11, 4.5),
        gridspec_kw={"width_ratios": [1.3, 1]},
    )
    fig.suptitle(f"PSO swarm — {func_name} (d=2)", fontsize=12)

    # left panel: contour + particles
    cf = ax_main.contourf(x_grid, y_grid, Z, levels=CONTOUR_LEVELS, cmap="viridis", alpha=0.85)
    fig.colorbar(cf, ax=ax_main, shrink=0.85)
    ax_main.set_xlim(lower_val, upper_val)
    ax_main.set_ylim(lower_val, upper_val)
    ax_main.set_xlabel("x₁")
    ax_main.set_ylabel("x₂")

    # particle scatter (updated each frame)
    scat = ax_main.scatter([], [], s=18, color="white", edgecolors="black", linewidths=0.4, zorder=3)
    # global best marker
    gbest_dot, = ax_main.plot([], [], "*", color="red", markersize=12, zorder=4, label="gbest")
    iter_text  = ax_main.text(
        0.02, 0.97, "", transform=ax_main.transAxes,
        fontsize=8, va="top", color="white",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.5),
    )
    ax_main.legend(loc="lower right", fontsize=8)

    # right panel: convergence curve (grows each frame)
    ax_curve.set_xlim(0, len(fitness_history))
    ax_curve.set_ylim(max(min(fitness_history) * 1e-1, 1e-15), max(fitness_history) * 1.5)
    ax_curve.set_yscale("log")
    ax_curve.set_xlabel("Iteration")
    ax_curve.set_ylabel("Best fitness")
    ax_curve.set_title("Convergence")
    ax_curve.grid(True, alpha=0.3)
    curve_line, = ax_curve.plot([], [], color="steelblue", linewidth=1.5)
    curve_dot,  = ax_curve.plot([], [], "o", color="red", markersize=5)

    plt.tight_layout()

    # ── animation update function ─────────────────────────────────────────────

    def _update(frame: int):
        pos    = positions_history[frame]       # (n_particles, 2)
        gbest  = gbest_history[frame]           # (2,)
        fit    = fitness_history[frame]

        # update particle positions
        scat.set_offsets(pos)

        # update global best marker
        gbest_dot.set_data([gbest[0]], [gbest[1]])

        # update iteration / fitness label
        iter_text.set_text(f"iter={frame + 1}  fit={fit:.3e}")

        # update convergence curve up to current frame
        iters = list(range(frame + 1))
        curve_line.set_data(iters, fitness_history[:frame + 1])
        curve_dot.set_data([frame], [fit])

        return scat, gbest_dot, iter_text, curve_line, curve_dot

    # ── build and save GIF ────────────────────────────────────────────────────

    n_frames = len(positions_history)
    anim = animation.FuncAnimation(
        fig, _update, frames=n_frames, interval=1000 // GIF_FPS, blit=True,
    )

    output_path = os.path.join(output_dir, f"animation_{func_name}_d2.gif")
    writer = animation.PillowWriter(fps=GIF_FPS)
    anim.save(output_path, writer=writer)
    plt.close(fig)

    print(f"  Saved: {output_path}  ({n_frames} frames)")