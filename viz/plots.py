"""
Generates:
    - Convergence curves per function (V0, V1, V2)
    - Boxplots of final fitness per function (V0, V1, V2)
    - Speedup chart comparing V1 and V2 against V0 

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np
import matplotlib.pyplot as plt
import os


FUNCTIONS  = ["sphere", "rosenbrock", "rastrigin", "ackley"]
DIMENSIONS = [2, 10, 30]


def _filter_runs(runs: list, func_name: str, dim: int) -> list:
    """
    Returns runs matching the given function name and dimension.
    """
    return [
        r for r in runs
        if r["config"]["config"].get("objective") == func_name
        and r["config"]["config"].get("dim") == dim
    ]


def _mean_history(runs: list) -> list:
    """
    Computes the mean best_fitness history across all runs.
    """
    historiales = [r["metrics"]["best_fitness"] for r in runs]
    min_len     = min(len(h) for h in historiales)
    historiales = [h[:min_len] for h in historiales]
    return list(np.mean(historiales, axis=0))


def plot_convergencia(runs_v0: list, runs_v1: list, runs_v2: list, output_dir: str) -> None:
    """
    Generates one convergence curve per function.
    Each plot shows V0, V1 and V2 on the same axes for a fixed dimension.
    """
    os.makedirs(output_dir, exist_ok=True)

    for func_name in FUNCTIONS:
        # one plot per function, one line per variant per dimension
        fig, axes = plt.subplots(1, len(DIMENSIONS), figsize=(14, 4), sharey=True)
        fig.suptitle(f"Convergence — {func_name}", fontsize=13)

        for ax, dim in zip(axes, DIMENSIONS):
            for runs, label, color in [
                (runs_v0, "V0 Sequential", "blue"),
                (runs_v1, "V1 Threading",  "green"),
                (runs_v2, "V2 Processes",  "red"),
            ]:
                filtered = _filter_runs(runs, func_name, dim)
                if not filtered:
                    continue

                media = _mean_history(filtered)
                ax.plot(range(len(media)), media, label=label, color=color, linewidth=1.5)

            ax.set_title(f"d={dim}")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Best fitness")
            ax.set_yscale("log")
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

        path = os.path.join(output_dir, f"convergence_{func_name}.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()


def plot_boxplots(runs_v0: list, runs_v1: list, runs_v2: list, output_dir: str) -> None:
    """
    Generates one boxplot figure per function.
    Each figure shows V0, V1 and V2 side by side for each dimension.
    """
    os.makedirs(output_dir, exist_ok=True)

    for func_name in FUNCTIONS:
        fig, axes = plt.subplots(1, len(DIMENSIONS), figsize=(14, 4), sharey=True)
        fig.suptitle(f"Final fitness — {func_name} (5 seeds)", fontsize=13)

        for ax, dim in zip(axes, DIMENSIONS):
            data   = []
            labels = []

            for runs, label in [
                (runs_v0, "V0"),
                (runs_v1, "V1"),
                (runs_v2, "V2"),
            ]:
                filtered = _filter_runs(runs, func_name, dim)
                if not filtered:
                    continue

                fitnesses = [r["summary"]["best_fitness"] for r in filtered]
                data.append(fitnesses)
                labels.append(label)

            ax.boxplot(data, labels=labels)
            ax.set_title(f"d={dim}")
            ax.set_ylabel("Best fitness")
            ax.set_yscale("log")
            ax.grid(True, alpha=0.3)

        path = os.path.join(output_dir, f"boxplot_{func_name}.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()


def plot_speedup(runs_v0: list, runs_v1: list, runs_v2: list, output_dir: str) -> None:
    """
    Generates a speedup bar chart comparing V1 and V2 against V0 (baseline).
    Speedup = t_total_V0 / t_total_Vx

    Green bars mean the variant is faster than V0.
    Red bars mean the variant is slower (thread/process overhead too high).
    """
    os.makedirs(output_dir, exist_ok=True)

    labels   = []
    sp_v1    = []
    sp_v2    = []

    for func_name in FUNCTIONS:
        for dim in DIMENSIONS:
            #mean total time for V0
            v0 = _filter_runs(runs_v0, func_name, dim)
            t_v0 = np.mean([r["summary"]["t_total"] for r in v0 if r["summary"].get("t_total")])

            #mean total time for V1
            v1 = _filter_runs(runs_v1, func_name, dim)
            t_v1 = np.mean([r["summary"]["t_total"] for r in v1 if r["summary"].get("t_total")])

            #mean total time for V2
            v2 = _filter_runs(runs_v2, func_name, dim)
            t_v2 = np.mean([r["summary"]["t_total"] for r in v2 if r["summary"].get("t_total")])

            if not (v0 and v1 and v2):
                continue

            labels.append(f"{func_name}\nd={dim}")
            sp_v1.append(t_v0 / t_v1 if t_v1 > 0 else 0.0)
            sp_v2.append(t_v0 / t_v2 if t_v2 > 0 else 0.0)

    if not labels:
        return

    x     = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 5))

    bars_v1 = ax.bar(x - width / 2, sp_v1, width, label="V1 Threading",
                     color=["green" if s >= 1 else "red" for s in sp_v1], alpha=0.7)
    bars_v2 = ax.bar(x + width / 2, sp_v2, width, label="V2 Processes",
                     color=["green" if s >= 1 else "orange" for s in sp_v2], alpha=0.7)

    ax.axhline(y=1.0, color="black", linestyle="--", linewidth=1.2, label="Baseline V0 (1x)")

    for bar, s in zip(bars_v1, sp_v1):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{s:.2f}x", ha="center", va="bottom", fontsize=7)
    for bar, s in zip(bars_v2, sp_v2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{s:.2f}x", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Speedup vs V0")
    ax.set_title("Speedup : V1 (Threading) and V2 (Processes) vs V0 (Sequential)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    path = os.path.join(output_dir, "speedup_v1_v2_vs_v0.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()