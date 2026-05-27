"""
Generates:
    - Convergence curves per function (V0, V1, V2, V3, V4)
    - Boxplots of final fitness per function (V0, V1, V2, V3, V4)
    - Speedup chart comparing V1, V2, V3 and V4 against V0 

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


def plot_convergencia(runs_v0: list, runs_v1: list, runs_v2: list, runs_v3: list, runs_v4: list, runs_v5: list, output_dir: str) -> None:
    """
    Generates one convergence curve per function.
    Each plot shows V0, V1, V2, V3 and V4 on the same axes for a fixed dimension.
    """
    os.makedirs(output_dir, exist_ok=True)

    for func_name in FUNCTIONS:
        fig, axes = plt.subplots(1, len(DIMENSIONS), figsize=(14, 4), sharey=False)
        fig.suptitle(f"Convergence — {func_name}", fontsize=13)

        for ax, dim in zip(axes, DIMENSIONS):
            for runs, label, color in [
                (runs_v0, "V0 Sequential", "blue"),
                (runs_v1, "V1 Threading",  "green"),
                (runs_v2, "V2 Processes",  "red"),
                (runs_v3, "V3 Asyncio",    "purple"),
                (runs_v4, "V4 NumPy",      "orange"),
                (runs_v5, "V5 Joblib",     "brown"),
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



def plot_boxplots(runs_v0: list, runs_v1: list, runs_v2: list, runs_v3: list, runs_v4: list, runs_v5: list, output_dir: str) -> None:
    """
    Generates one boxplot figure per function.
    Each figure has one subplot per dimension showing the distribution of final
    best_fitness values across all seeds for each variant (V0–V4) side by side.
    """
    os.makedirs(output_dir, exist_ok=True)

    variants = [
        (runs_v0, "V0\nSeq",      "blue"),
        (runs_v1, "V1\nThread",   "green"),
        (runs_v2, "V2\nProc",     "red"),
        (runs_v3, "V3\nAsync",    "purple"),
        (runs_v4, "V4\nNumPy",    "orange"),
        (runs_v5, "V5\nJoblib",   "brown"),
    ]

    for func_name in FUNCTIONS:
        fig, axes = plt.subplots(1, len(DIMENSIONS), figsize=(14, 4), sharey=False)
        fig.suptitle(f"Final fitness distribution — {func_name}", fontsize=13)

        for ax, dim in zip(axes, DIMENSIONS):
            data   = []
            labels = []
            colors = []

            for runs, label, color in variants:
                filtered = _filter_runs(runs, func_name, dim)
                if not filtered:
                    continue
                # collect the final best_fitness of each seed run
                values = [r["summary"]["best_fitness"] for r in filtered]
                data.append(values)
                labels.append(label)
                colors.append(color)

            if not data:
                continue

            bp = ax.boxplot(data, patch_artist=True, labels=labels)

            # apply the variant colour to each box
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.6)

            ax.set_title(f"d={dim}")
            ax.set_xlabel("Variant")
            ax.set_ylabel("Best fitness")
            ax.set_yscale("log")
            ax.grid(True, axis="y", alpha=0.3)

        path = os.path.join(output_dir, f"boxplot_{func_name}.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()


def plot_speedup(runs_v0: list, runs_v1: list, runs_v2: list, runs_v3: list, runs_v4: list, runs_v5: list, output_dir: str) -> None:
    """
    Generates a speedup bar chart comparing V1, V2, V3 and V4 against V0 (baseline).
    Speedup = t_total_V0 / t_total_Vx

    Green bars mean the variant is faster than V0.
    Red/orange bars mean the variant is slower (overhead too high).
    """
    os.makedirs(output_dir, exist_ok=True)

    labels = []
    sp_v1  = []
    sp_v2  = []
    sp_v3  = []
    sp_v4  = []
    sp_v5  = []

    for func_name in FUNCTIONS:
        for dim in DIMENSIONS:
            v0 = _filter_runs(runs_v0, func_name, dim)
            v1 = _filter_runs(runs_v1, func_name, dim)
            v2 = _filter_runs(runs_v2, func_name, dim)
            v3 = _filter_runs(runs_v3, func_name, dim)
            v4 = _filter_runs(runs_v4, func_name, dim)
            v5 = _filter_runs(runs_v5, func_name, dim)

            if not (v0 and v1 and v2 and v3 and v4 and v5):
                continue

            t_v0 = np.mean([r["summary"]["t_total"] for r in v0 if r["summary"].get("t_total")])
            t_v1 = np.mean([r["summary"]["t_total"] for r in v1 if r["summary"].get("t_total")])
            t_v2 = np.mean([r["summary"]["t_total"] for r in v2 if r["summary"].get("t_total")])
            t_v3 = np.mean([r["summary"]["t_total"] for r in v3 if r["summary"].get("t_total")])
            t_v4 = np.mean([r["summary"]["t_total"] for r in v4 if r["summary"].get("t_total")])
            t_v5 = np.mean([r["summary"]["t_total"] for r in v5 if r["summary"].get("t_total")])

            labels.append(f"{func_name}\nd={dim}")
            sp_v1.append(t_v0 / t_v1 if t_v1 > 0 else 0.0)
            sp_v2.append(t_v0 / t_v2 if t_v2 > 0 else 0.0)
            sp_v3.append(t_v0 / t_v3 if t_v3 > 0 else 0.0)
            sp_v4.append(t_v0 / t_v4 if t_v4 > 0 else 0.0)
            sp_v5.append(t_v0 / t_v5 if t_v5 > 0 else 0.0)

    if not labels:
        return

    x     = np.arange(len(labels))
    width = 0.15   # narrower bars to fit 5 variants

    fig, ax = plt.subplots(figsize=(18, 5))

    bars_v1 = ax.bar(x - 2 * width, sp_v1, width, label="V1 Threading",
                     color=["green" if s >= 1 else "red"    for s in sp_v1], alpha=0.7)
    bars_v2 = ax.bar(x - 1 * width, sp_v2, width, label="V2 Processes",
                     color=["green" if s >= 1 else "orange" for s in sp_v2], alpha=0.7)
    bars_v3 = ax.bar(x + 0 * width, sp_v3, width, label="V3 Asyncio",
                     color=["green" if s >= 1 else "purple" for s in sp_v3], alpha=0.7)
    bars_v4 = ax.bar(x + 1 * width, sp_v4, width, label="V4 NumPy",
                     color=["green" if s >= 1 else "orange" for s in sp_v4], alpha=0.7)
    bars_v5 = ax.bar(x + 2 * width, sp_v5, width, label="V5 Joblib",
                     color=["green" if s >= 1 else "brown"  for s in sp_v5], alpha=0.7)

    ax.axhline(y=1.0, color="black", linestyle="--", linewidth=1.2, label="Baseline V0 (1x)")

    for bars, speedups in [(bars_v1, sp_v1), (bars_v2, sp_v2), (bars_v3, sp_v3), (bars_v4, sp_v4), (bars_v5, sp_v5)]:
        for bar, s in zip(bars, speedups):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{s:.2f}x", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Speedup vs V0")
    ax.set_title("Speedup : V1–V5 vs V0 (Sequential baseline)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    path = os.path.join(output_dir, "speedup_all_variants_vs_v0.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()