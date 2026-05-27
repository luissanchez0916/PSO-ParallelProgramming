# PSO Parallel Programming

Implementation of **Particle Swarm Optimization (PSO)** in Python, comparing different parallel and concurrent evaluation strategies — from sequential to asyncio, multiprocessing, NumPy vectorisation and Joblib.

---

## Project Structure

```
PSO_PP/
├── core/                        # PSO engine (never changes between variants)
│   ├── pso.py                   # Main PSO class (canonical gbest, save_trajectory)
│   ├── swarm.py                 # Swarm state: positions, velocities, pbest, gbest
│   ├── bounds.py                # Boundary policy (ClampBounds)
│   └── evaluator.py             # Sequential fitness evaluator (V0)
│
├── objectives/                  # Benchmark functions
│   └── benchmarks.py            # Sphere, Rosenbrock, Rastrigin, Ackley
│
├── parallel/                    # Parallel evaluation variants
│   ├── v1_threading.py          # V1: ThreadPoolExecutor
│   ├── v2_multiprocessing.py    # V2: ProcessPoolExecutor with batching
│   ├── v3_asyncio.py            # V3: asyncio coroutines + async benchmark wrappers
│   ├── v4_numpy.py              # V4: np.apply_along_axis vectorisation
│   └── v5_joblib.py             # V5: Joblib Parallel + loky backend
│
├── experiments/                 # Grid search
│   └── grid_search.py           # Hyperparameter search using itertools.product
│
├── storage/                     # Results persistence
│   ├── save.py                  # Save runs to disk (JSON + CSV)
│   └── load.py                  # Load runs from disk
│
├── viz/                         # Visualisation
│   ├── plots.py                 # Convergence curves, boxplots, speedup chart
│   └── animation.py             # GIF swarm animations for d=2
│
├── use_case/                    # Real-world application
│   ├── __init__.py
│   └── energy.py                # Building HVAC energy consumption model
│
├── tests/                       # Unit tests
│   └── test_pso.py              # 20 tests: reproducibility, bounds, trajectory, variants, energy
│
├── docs/                        # Documentation
│   └── informe_PSO.tex          # Full LaTeX report
│
├── run_pso.py                   # Run a single PSO on a selected function (V0–V5 + scipy + pyswarm)
├── run_benchmarks.py            # Run the full benchmark suite (V0–V5)
├── run_gridsearch.py            # Run hyperparameter grid search (variant + function menu)
├── run_energy.py                # Run PSO on the building energy use case
└── make_viz.py                  # Generate all plots, boxplots, speedup chart and GIF animations
```

---

## Installation

```bash
pip install numpy matplotlib prettytable pytest joblib scipy pyswarm pillow
```

---

## Usage

### 1. Run a single PSO instance

```bash
python run_pso.py
```

Interactive menu to select a benchmark function. Runs all 6 variants (V0–V5) plus pyswarm and scipy `differential_evolution` on the selected function (dim=10). Shows a comparison table and saves results to `results/`.

### 2. Run the full benchmark suite

```bash
python run_benchmarks.py
```

Runs all 6 variants (V0–V5) on all 4 benchmark functions and 3 dimensions (d=2, 10, 30) with 3 seeds each. Saves results to:
```
results/benchmarks_v0/
results/benchmarks_v1/
results/benchmarks_v2/
results/benchmarks_v3/
results/benchmarks_v4/
results/benchmarks_v5/
```

### 3. Run the hyperparameter grid search

```bash
python run_gridsearch.py
```

Interactive menus to select a parallel variant and a benchmark function. Explores 27 combinations of `w`, `c1`, `c2` (3 seeds each) and shows the top 5. V3 Asyncio uses a reduced 8-combination grid automatically to keep runtime manageable. Saves results to `results/grid_search/`.

### 4. Run the energy use case

```bash
python run_energy.py
```

Applies PSO to a real-world problem: minimising the daily HVAC energy consumption of an office building by optimising 6 control parameters (temperatures, operating hours, system capacity, water temperature). Runs all variants, shows energy savings vs the default configuration, and saves a comparison plot to `results/energy/`.

### 5. Generate all visualisations

```bash
python make_viz.py
```

Reads benchmark results from disk and generates the following in `results/plots/`:

| File | Description |
|---|---|
| `convergence_sphere.png` | Convergence curves V0–V5, all dimensions |
| `convergence_rosenbrock.png` | — |
| `convergence_rastrigin.png` | — |
| `convergence_ackley.png` | — |
| `boxplot_sphere.png` | Final fitness distribution per variant |
| `boxplot_rosenbrock.png` | — |
| `boxplot_rastrigin.png` | — |
| `boxplot_ackley.png` | — |
| `speedup_all_variants_vs_v0.png` | Speedup chart V1–V5 vs V0 baseline |
| `animation_sphere_d2.gif` | PSO swarm animation d=2 |
| `animation_rosenbrock_d2.gif` | — |
| `animation_rastrigin_d2.gif` | — |
| `animation_ackley_d2.gif` | — |

> `run_benchmarks.py` must be run before `make_viz.py`.

### 6. Run unit tests

```bash
pytest tests/ -v
```

20 tests covering: reproducibility by seed, boundary handling, gbest monotonicity, convergence on Sphere, save_trajectory shapes, all parallel variants produce identical results to V0, and energy use case sanity checks.

---

## Benchmark Functions

| Function | Formula | Global minimum | Difficulty |
|---|---|---|---|
| Sphere | $\sum x_i^2$ | 0 at **0** | Low — convex, unimodal |
| Rosenbrock | $\sum [100(x_{i+1}-x_i^2)^2 + (1-x_i)^2]$ | 0 at **1** | Medium — narrow curved valley |
| Rastrigin | $10d + \sum[x_i^2 - 10\cos(2\pi x_i)]$ | 0 at **0** | High — highly multimodal |
| Ackley | $-20e^{-0.2\sqrt{\frac{1}{d}\sum x_i^2}} - e^{\frac{1}{d}\sum\cos(2\pi x_i)} + 20 + e$ | 0 at **0** | High — multimodal, flat borders |

Tested on dimensions: **d=2, d=10, d=30**

---

## Parallel Variants

The PSO core never changes between variants. Only the evaluator is swapped at runtime (Strategy pattern). All variants produce identical fitness results for the same seed — only execution time differs.

| Variant | File | Mechanism | When it helps |
|---|---|---|---|
| V0 | `core/evaluator.py` | Python loop — baseline | Always the reference |
| V1 | `parallel/v1_threading.py` | ThreadPoolExecutor | I/O-bound or heavy NumPy (GIL released) |
| V2 | `parallel/v2_multiprocessing.py` | ProcessPoolExecutor, persistent pool, batching | CPU-bound with costly evaluation |
| V3 | `parallel/v3_asyncio.py` | asyncio.gather, cooperative concurrency | I/O-bound with real or simulated latency |
| V4 | `parallel/v4_numpy.py` | np.apply\_along\_axis | Always faster than V0, no overhead |
| V5 | `parallel/v5_joblib.py` | Joblib Parallel + loky backend | CPU-bound, simpler than V2 |

### GIL note

V1 (threading) is limited by CPython's GIL for pure CPU-bound functions — threads cannot execute Python bytecode truly in parallel. V2 and V5 bypass the GIL by using separate OS processes. V3 is single-threaded and only helps when evaluations have I/O wait points (`await`).

---

## Use Case — Building HVAC Energy Optimisation

PSO is applied to minimise the daily energy consumption of an office building HVAC system. The optimiser controls 6 parameters:

| Parameter | Range | Effect |
|---|---|---|
| Winter target temperature | 18–24 °C | Heating demand |
| Summer target temperature | 20–26 °C | Cooling demand |
| System start hour | 06–10 h | Operating window |
| System stop hour | 17–23 h | Operating window |
| Max system power | 3–10 kW | Part-load efficiency |
| Water temperature | 35–55 °C | COP of heating and cooling |

Default (unmanaged) configuration: **~92 kWh/day**.
PSO optimal configuration: **~12–14 kWh/day** (~85% saving).

The function includes comfort penalties to prevent trivial solutions (e.g. turning off the system or setting extreme temperatures).

---

## Grid Search

Explores combinations of `w ∈ {0.4, 0.7, 0.9}`, `c1 ∈ {1.0, 1.5, 2.0}`, `c2 ∈ {1.0, 1.5, 2.0}` (27 total) with 3 seeds each on Sphere d=10. Best combination found: **w=0.4, c1=2.0, c2=1.5** (mean fitness `2.56e-13`). High inertia (w=0.9) consistently performs worst — particles overshoot and fail to converge in 100 iterations.

---

## Reproducibility

All runs accept a fixed seed. Every result folder contains a `config.json` with the exact parameters used, the seed, and system metadata, so any run can be reproduced exactly:

```
results/benchmarks_v0/run_YYYY-MM-DD_HH-MM-SS-ffffff/
    config.json     # parameters, seed, hardware info
    summary.json    # best fitness, best position, iterations, timings
    metrics.csv     # per-iteration history (iter, best_fitness, mean_fitness)
```

---

## Report

A full technical report covering the system design decisions, implementation details of each parallel variant, experimental results, and discussion is available in [`docs/report.pdf`](docs/report.pdf).

The report includes:
- Architecture decisions and design trade-offs
- Analysis of all 6 parallel variants (GIL, IPC, vectorisation)
- Convergence curves, boxplots and speedup charts for all benchmark functions
- Hyperparameter grid search results
- Building energy optimisation use case with full results

## Hardware

Results were obtained on:

| Component | Specification |
|---|---|
| OS | Windows 11 |
| Processor | Intel Core i7 (12 logical cores) |
| Python | 3.13.1 |
| Workers (V1/V2/V3/V5) | 4 |
| Time measurement | `time.perf_counter()` |