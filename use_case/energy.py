"""
Building energy consumption model for PSO optimisation.

Models the daily HVAC energy consumption of an office building as a function
of six controllable parameters. The model represents an annual average across
heating season (winter) and cooling season (summer).

Problem dimensions
------------------
x[0] : winter target temperature  (18 – 24 °C)
x[1] : summer target temperature  (20 – 26 °C)
x[2] : system start hour          ( 6 – 10 h)
x[3] : system stop hour           (17 – 23 h)
x[4] : maximum system power       ( 3 – 10 kW)
x[5] : heating/cooling water temp (35 – 55 °C)

Search bounds
-------------
LOWER = [18, 20,  6, 17,  3, 35]
UPPER = [24, 26, 10, 23, 10, 55]

Physical model
--------------
Outdoor temperature follows sinusoidal profiles representing Madrid averages.
For each active hour, heating and cooling demands are computed from the
temperature differential divided by the system COP (which depends on x[5]).

Three penalty terms ensure realistic constraints:
  1. Comfort hours: penalises fewer than MIN_OP_HOURS operating hours/day.
  2. Winter comfort: penalises winter setpoint below 20 °C (too cold for occupants).
  3. Summer comfort: penalises summer setpoint above 25 °C (too warm for occupants).

These penalties create genuine trade-offs:
  - Lowering T_winter saves heating energy but risks comfort violation.
  - Raising T_summer saves cooling energy but risks comfort violation.
  - PSO must balance energy efficiency against occupant comfort.

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import asyncio
import numpy as np
import matplotlib.pyplot as plt
import os


# ── Search space bounds ────────────────────────────────────────────────────────
LOWER = np.array([18.0, 20.0,  6.0, 17.0,  3.0, 35.0])
UPPER = np.array([24.0, 26.0, 10.0, 23.0, 10.0, 55.0])
DIM   = 6

# ── Physical constants ─────────────────────────────────────────────────────────
# thermal conductance — calibrated for a medium office building (~300 m²)
# 0.5 kWh per °C differential per operating hour
K_THERMAL = 0.5

# minimum comfort operating hours per day (building occupied at least 8h)
MIN_OP_HOURS = 8.0

# penalty weights — calibrated so penalties are comparable to energy savings
# comfort hours: 100 kWh per h² below minimum
COMFORT_PENALTY_HOURS = 100.0
# temperature comfort: 3 kWh per °C² outside the comfort zone
# this creates a real trade-off: lowering T_winter by 1°C saves ~1 kWh
# but costs 3 kWh in penalty below the 20°C comfort threshold
TEMP_COMFORT_WEIGHT = 3.0

# ── Outdoor temperature profiles (Madrid averages, hourly) ─────────────────────
_HOURS = np.arange(24)

# winter: min 4 °C at 06:00, max 13 °C at 12:00
T_OUT_WINTER: np.ndarray = 8.5 + 4.5 * np.sin(2 * np.pi * (_HOURS - 6) / 24)

# summer: min 21 °C at 06:00, max 34 °C at 12:00
T_OUT_SUMMER: np.ndarray = 27.5 + 6.5 * np.sin(2 * np.pi * (_HOURS - 6) / 24)

# ── Default (naive) configuration — used as comparison baseline ────────────────
# Represents a poorly managed building:
#   - High winter setpoint (wastes heating energy)
#   - Aggressive summer cooling (wastes cooling energy)
#   - Long operating hours including unoccupied periods
#   - Oversized system at poor water temperature (low COP)
DEFAULT_CONFIG = np.array([
    23.0,   # high winter setpoint — comfortable but wastes heating energy
    21.0,   # low summer setpoint  — aggressive cooling, high energy cost
     7.0,   # early start — system on before occupants arrive
    22.0,   # late stop   — system on after occupants leave
    10.0,   # oversized system — inefficient at part load
    55.0,   # high water temperature — poor COP for heat pump
])

PARAM_NAMES = [
    "Winter target temp (°C)",
    "Summer target temp (°C)",
    "System start hour   (h)",
    "System stop  hour   (h)",
    "Max power           (kW)",
    "Water temperature  (°C)",
]


# ── COP models ─────────────────────────────────────────────────────────────────

def _cop_heating(T_water: float) -> float:
    """
    Heating COP as a function of water temperature.
    Lower water temperature → higher COP (better for heat pumps).
    Calibrated range: 2.5 (T_water=55) to 4.5 (T_water=35).
    """
    return max(4.5 - 0.10 * (T_water - 35.0), 1.5)


def _cop_cooling(T_water: float) -> float:
    """
    Cooling COP as a function of water temperature.
    Peaks at T_water = 42 °C (optimal chiller operating point, COP=3.5).
    Decreases symmetrically on both sides: COP=3.1 at 35°C, COP=2.1 at 55°C.
    Minimum capped at 2.0 for physical realism.
    """
    return max(3.5 - 0.008 * (T_water - 42.0) ** 2, 2.0)


def _pmax_efficiency(P_max: float) -> float:
    """
    System efficiency as a function of installed capacity.
    Oversized systems run at part load and are less efficient.
    Optimal at P_max = 6 kW (efficiency = 1.0).
    Below 4 kW: system struggles to meet demand (efficiency drops).
    Above 6 kW: part-load inefficiency (efficiency drops).
    """
    if P_max < 4.0:
        return max(0.65, 0.65 + 0.175 * (P_max - 3.0))   # ramps up from 0.65 to ~0.84
    elif P_max <= 6.0:
        return 0.65 + 0.175 * (P_max - 3.0)               # continues to 1.0 at P_max=6
    else:
        return max(0.70, 1.0 - 0.06 * (P_max - 6.0))      # drops from 1.0 above 6 kW


# ── Hourly energy profile ──────────────────────────────────────────────────────

def _hourly_energy(x: np.ndarray) -> np.ndarray:
    """
    Computes raw energy consumed each hour (kWh/h) before efficiency correction.
    Hours outside the operating window are zero.
    Returns a (24,) array.
    """
    T_winter = x[0]
    T_summer = x[1]
    h_start  = x[2]
    h_stop   = x[3]
    T_water  = x[5]

    cop_h = _cop_heating(T_water)
    cop_c = _cop_cooling(T_water)

    consumption = np.zeros(24)
    for h in range(24):
        if h_start <= h < h_stop:
            dT_heat = max(0.0, T_winter - T_OUT_WINTER[h])
            dT_cool = max(0.0, T_OUT_SUMMER[h] - T_summer)
            consumption[h] = (K_THERMAL * dT_heat / cop_h
                            + K_THERMAL * dT_cool / cop_c)
    return consumption


# ── Core objective function ────────────────────────────────────────────────────

def energy_consumption(x: np.ndarray) -> float:
    """
    Objective function: total daily HVAC energy consumption (kWh).

    Parameters
    ----------
    x : (6,) array — [T_winter, T_summer, h_start, h_stop, P_max, T_water]

    Returns
    -------
    Total energy (kWh/day) including penalty terms. Lower is better.

    Trade-offs enforced by penalties
    ---------------------------------
    - Reducing T_winter saves heating energy but incurs comfort penalty below 20 °C.
    - Raising T_summer saves cooling energy but incurs comfort penalty above 25 °C.
    - Reducing operating hours saves energy but incurs penalty below 8 h/day.
    - P_max has an efficiency optimum at 6 kW (oversizing wastes energy).
    - Lower T_water improves heating COP but worsens cooling COP.
    """
    h_start = x[2]
    h_stop  = x[3]
    P_max   = x[4]
    T_water = x[5]

    op_hours = h_stop - h_start

    # ── penalty 1: comfort hours ───────────────────────────────────────────────
    penalty = 0.0
    if op_hours < MIN_OP_HOURS:
        penalty += COMFORT_PENALTY_HOURS * (MIN_OP_HOURS - op_hours) ** 2

    # ── penalty 2: winter temperature comfort ─────────────────────────────────
    # occupants need at least 20 °C — going below wastes comfort without saving much
    T_comfort_winter = 20.0
    if x[0] < T_comfort_winter:
        penalty += TEMP_COMFORT_WEIGHT * (T_comfort_winter - x[0]) ** 2

    # ── penalty 3: summer temperature comfort ─────────────────────────────────
    # occupants need at most 25 °C — going above saves energy but hurts comfort
    T_comfort_summer = 25.0
    if x[1] > T_comfort_summer:
        penalty += TEMP_COMFORT_WEIGHT * (x[1] - T_comfort_summer) ** 2

    # ── raw energy + system efficiency correction ──────────────────────────────
    raw_energy = float(np.sum(_hourly_energy(x)))
    eff        = _pmax_efficiency(P_max)
    total      = raw_energy / eff + penalty

    return total


async def energy_consumption_async(x: np.ndarray) -> float:
    """
    Async wrapper for energy_consumption.
    The sleep simulates the latency of querying an external building
    simulation service (e.g. EnergyPlus API, digital twin endpoint).
    Makes V3 (asyncio) meaningful: with 50 particles × 5 ms latency,
    asyncio.gather evaluates all particles in ~5 ms instead of 250 ms.
    """
    await asyncio.sleep(0.005)
    return energy_consumption(x)


# ── Analysis helpers ───────────────────────────────────────────────────────────

def describe_config(x: np.ndarray, label: str = "Configuration") -> str:
    """Returns a human-readable description of a configuration vector."""
    lines = [f"\n  {label}:"]
    for name, val in zip(PARAM_NAMES, x):
        lines.append(f"    {name:<30} {val:.2f}")
    return "\n".join(lines)


def plot_energy_results(
    x_optimal: np.ndarray,
    x_default: np.ndarray,
    output_dir: str,
) -> None:
    """
    Two-panel plot comparing default and optimal configurations:
      Left  — hourly energy consumption (kWh/h) over 24 hours
      Right — parameter comparison bar chart
    """
    os.makedirs(output_dir, exist_ok=True)

    energy_default = _hourly_energy(x_default)
    energy_optimal = _hourly_energy(x_optimal)

    saving_kwh = energy_default.sum() - energy_optimal.sum()
    saving_pct = 100 * saving_kwh / energy_default.sum() if energy_default.sum() > 0 else 0

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("PSO Energy Optimisation — Building HVAC", fontsize=13)

    # ── left: hourly consumption ───────────────────────────────────────────────
    hours = np.arange(24)
    ax_left.bar(hours - 0.2, energy_default, width=0.4,
                label=f"Default  ({energy_default.sum():.1f} kWh/day)",
                color="tomato", alpha=0.8)
    ax_left.bar(hours + 0.2, energy_optimal, width=0.4,
                label=f"PSO opt. ({energy_optimal.sum():.1f} kWh/day)",
                color="steelblue", alpha=0.8)

    ax_left.set_xlabel("Hour of day")
    ax_left.set_ylabel("Energy (kWh/h)")
    ax_left.set_title(f"Hourly consumption  |  Saving: {saving_kwh:.1f} kWh ({saving_pct:.1f}%)")
    ax_left.set_xticks(hours)
    ax_left.legend()
    ax_left.grid(True, axis="y", alpha=0.3)

    # ── right: parameter comparison ────────────────────────────────────────────
    short_names = ["T_win (°C)", "T_sum (°C)", "Start (h)",
                   "Stop  (h)",  "P_max (kW)", "T_water (°C)"]
    x_idx = np.arange(len(short_names))
    width = 0.35

    ax_right.bar(x_idx - width / 2, x_default, width,
                 label="Default", color="tomato", alpha=0.8)
    ax_right.bar(x_idx + width / 2, x_optimal, width,
                 label="PSO optimal", color="steelblue", alpha=0.8)

    ax_right.set_xticks(x_idx)
    ax_right.set_xticklabels(short_names, rotation=20, ha="right", fontsize=9)
    ax_right.set_ylabel("Value")
    ax_right.set_title("Parameter comparison")
    ax_right.legend()
    ax_right.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "energy_optimisation_results.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Plot saved: {path}")