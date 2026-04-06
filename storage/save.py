"""
Saves PSO run results.
Creates a timestamped folder for each run containing:
    config.json: experiment parameters and system info
    summary.json: best fitness, best position and timings
    metrics.csv: history (iter, best_fitness, mean_fitness)

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np
import os
import json
import csv
import platform
from datetime import datetime


def _get_system_info() -> dict:
    """
    Returns basic system information to store alongside results.
    """
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }

def save_run(config: dict, result: dict, base_dir: str = "results") -> str:
    """
    Saves a complete PSO run to disk.
    Creates a folder with a unique timestamp and writes three files inside.
    """
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    run_dir = os.path.join(base_dir, f"run_{ts}")
    os.makedirs(run_dir, exist_ok=True)

    #config.json
    config_data = {
        "config": config,
        "system": _get_system_info(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config_data, f, indent=2)

    #summary.json
    best_position = result["best_position"]
    if isinstance(best_position, np.ndarray):
        best_position = best_position.tolist()

    #extract timings from result if they exist
    timings = result.get("timings", {})

    summary = {
        "best_fitness": float(result["best_fitness"]),
        "best_position": best_position,
        "iterations": int(result["iterations"]),
        "t_total": timings.get("t_total"),
        "t_eval": timings.get("t_eval"),
        "t_update": timings.get("t_update"),
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    #metrics.csv
    history = result["history"]
    keys = list(history.keys())

    with open(os.path.join(run_dir, "metrics.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for row in zip(*[history[k] for k in keys]):
            writer.writerow(row)

    return run_dir