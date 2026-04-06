"""
Loads PSO run results
Reads the three files saved by save.py for each run:
    config.json: experiment parameters and system info
    summary.json: best fitness, best position and timings
    metrics.csv: history (iter, best_fitness, mean_fitness)

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import os
import json
import csv

def load_run(run_dir: str) -> dict:
    """
    Loads a complete PSO run from its folder.
    Returns a dictionary with config, summary and metrics.
    """
    #load config.json
    with open(os.path.join(run_dir, "config.json"), "r") as f:
        config = json.load(f)

    #load summary.json
    with open(os.path.join(run_dir, "summary.json"), "r") as f:
        summary = json.load(f)

    #load metrics.csv
    metrics = {}
    with open(os.path.join(run_dir, "metrics.csv"), "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key, value in row.items():
                if key not in metrics:
                    metrics[key] = []
                metrics[key].append(float(value))

    return {
        "config": config,
        "summary": summary,
        "metrics": metrics,
    }