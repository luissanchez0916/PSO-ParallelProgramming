# PSO Parallel Programming

Implementation of **Particle Swarm Optimization (PSO)** in Python, comparing different parallel and concurrent evaluation strategies.


---

## Project Structure

```
PSO_PP/
├── core/                        # PSO engine (never changes between variants)
│   ├── pso.py                   # Main PSO class (canonical gbest)
│   ├── swarm.py                 # Swarm state: positions, velocities, pbest, gbest
│   ├── bounds.py                # Boundary policy (ClampBounds)
│   └── evaluator.py             # Sequential fitness evaluator (V0)
│
├── objectives/                  # Benchmark functions
│   └── benchmarks.py            # Sphere, Rosenbrock, Rastrigin, Ackley
│
├── parallel/                    # Parallel evaluation variants
│   ├── v1_threading.py          # V1: ThreadPoolExecutor (threading)
│   └── v2_multiprocessing.py    # V2: ProcessPoolExecutor (multiprocessing)
│
├── experiments/                 # Grid search
│   └── grid_search.py           # Hyperparameter search using itertools.product
│
├── storage/                     # Results persistence
│   ├── save.py                  # Save runs to disk (JSON + CSV)
│   └── load.py                  # Load runs from disk
│
├── viz/                         # Visualisation
│   └── plots.py                 # Convergence curves, boxplots, speedup chart
│
├── tests/                       # Unit tests
│   └── test_pso.py              # Reproducibility, bounds, monotonicity, convergence
│
├── run_pso.py                   # Run a single PSO instance
├── run_benchmarks.py            # Run the full benchmark suite (V0, V1, V2)
├── run_gridsearch.py            # Run hyperparameter grid search
└── make_viz.py                  # Generate all plots from saved results
```

---

## Installation

```bash
pip install numpy matplotlib prettytable pytest pillow
```

---

## Usage

### 1. Run a single PSO instance
```bash
python run_pso.py
```
Runs PSO on Sphere (dim=10) using V0 sequential evaluator. Shows a parameter table and results, and saves to `results/`.

### 2. Run the full benchmark suite
```bash
python run_benchmarks.py
```
Runs all 3 variants (V0, V1, V2) on all 4 benchmark functions and 3 dimensions with 5 seeds. Saves results to `results/benchmarks_v0/`, `results/benchmarks_v1/`, `results/benchmarks_v2/`.

### 3. Run the hyperparameter grid search
```bash
python run_grid_search.py
```
Explores combinations of `w`, `c1`, `c2` on Sphere (dim=10) with 5 seeds. Shows the top 5 combinations and saves results to `results/grid_search/`.

### 4. Generate visualisations
```bash
python make_viz.py
```
Reads results and generates plots in `results/plots/`:
- Convergence curves (V0, V1, V2 on the same plot)
- Boxplots of final fitness (V0, V1, V2 side by side)
- Speedup chart (V1 and V2 vs V0 baseline)

### 5. Run unit tests
```bash
pytest tests/ -v
```

---

## Benchmark Functions

| Function | Global minimum | Difficulty |
|---|---|---|
| Sphere | 0 at x=(0,...,0) | Low — convex and unimodal |
| Rosenbrock | 0 at x=(1,...,1) | Medium — narrow curved valley |
| Rastrigin | 0 at x=(0,...,0) | High — highly multimodal |
| Ackley | 0 at x=(0,...,0) | High — multimodal with flat borders |

Tested on dimensions: **d=2, d=10, d=30**

---

## Parallel Variants

The PSO core never changes. Only the evaluator is swapped at runtime:

| Variant | File | Description |
|---|---|---|
| V0 | `core/evaluator.py` | Sequential — one particle at a time |
| V1 | `parallel/v1_thread_evaluator.py` | ThreadPoolExecutor — concurrent threads |
| V2 | `parallel/v2_process_evaluator.py` | ProcessPoolExecutor — true parallelism with batching |

---

## Reproducibility

All runs use fixed seeds `[0, 1, 2, 3, 4]`. Every result folder contains a `config.json` with the exact parameters used, including seed and system info, so any run can be reproduced exactly.

---

## Results Structure

Each run is saved in a timestamped folder:

```
results/benchmarks_v0/run_YYYY-MM-DD_HH-MM-SS-ffffff/
    config.json     # parameters, seed, system info
    summary.json    # best fitness, best position, iterations, timings
    metrics.csv     # per-iteration history (iter, best_fitness, mean_fitness)
```

---

## Hardware

Results were obtained on:
- **OS**: Windows 11
- **Processor**: Intel Core (12 logical cores)
- **Python**: 3.13