# EV Fleet Routing and Charging Optimization (GA & MA)

An optimization system for routing and charging a fleet of electric delivery vehicles (EVRP-TW) using deterministic baseline heuristics (**Nearest Neighbour**, **Greedy EV Routing**) and stochastic metaheuristics (**Genetic Algorithm**, **Memetic Algorithm** with intra-route 2-opt local search).

All algorithms share the exact same problem instances, route simulator, constraint checker, and normalized objective evaluator to guarantee a fair, controlled, and reproducible comparison.

---

## Project Structure

```text
ev_routing/
├── config.py           # Vehicle, battery, charging, penalty, GA/MA, and experiment parameters
├── problem.py          # CSV loader and seeded 25-customer instance generator
├── evaluator.py        # Two-part chromosome decoder, route simulator, constraints, and cost/fitness
├── baselines.py        # Deterministic Nearest Neighbour and Greedy EV Routing heuristics
├── ga.py               # Genetic Algorithm (Tournament selection, OX crossover, 4 mutation operators, elitism)
├── local_search.py     # First-improvement intra-route 2-opt local search and Memetic Algorithm (MA)
├── experiments.py      # Full benchmark runner (5 seeds × 30 runs), Wilcoxon test, CSVs, and plots
├── tests.py            # Automated unit tests for data, physics calculations, constraints, and operators
├── main.py             # Unified CLI entry point (test, demo, experiments modes)
├── requirements.txt    # Required Python packages
├── README.md           # Setup and execution guide
├── data/
│   ├── customers.csv   # Solomon R104 dataset (depot ID 1 + 100 delivery customers)
│   └── stations.csv    # 7 synthetic charging stations (3 slow, 2 medium, 2 fast)
└── results/
    ├── csv/            # Generated benchmark tables, raw runs, convergence logs, and Wilcoxon tests
    └── figures/        # Generated comparison bar charts, convergence curves, and route maps
```

---

## Key Simulation Parameters (`config.py`)

- **Problem Instances:** 5 seeded customer subsets (`seeds = 1, 2, 3, 4, 5`), 25 customers per instance, depot at `(35, 35)`.
- **Fleet & Capacity:** Up to `8` electric vehicles, capacity `200` units each, speed `1.0` distance unit/time unit (Euclidean distance).
- **Battery & Reserve:** Capacity `90.0` energy units, initial charge `90.0`, minimum reserve `10%` (`9.0` units), full recharge policy (`CHARGE_TO_FULL = True`).
- **Load-Dependent Energy Consumption:**
  $$E_{ij} = d_{ij} \times \left(1.0 + \frac{\text{Current Load}}{200}\right)$$
- **Charging Stations & Battery Degradation:**
  - **Slow** (`rate = 1.0`): `0.5%` capacity loss per charge
  - **Medium** (`rate = 2.0`): `1.0%` capacity loss per charge
  - **Fast** (`rate = 3.0`): `2.0%` capacity loss per charge
- **Objective Function (Normalized against Nearest Neighbour):**
  $$\text{Cost} = \frac{1}{3}\left(\frac{T}{T_{\text{ref}}} + \frac{E}{E_{\text{ref}}} + \frac{C}{C_{\text{ref}}}\right) + \text{Penalties}, \qquad \text{Fitness} = \frac{1}{1 + \text{Cost}}$$

---

## Requirements & Installation

- **Python:** Python 3.10 or higher
- **Dependencies:** `matplotlib`, `pandas`, `scipy`

Install the required packages using:

```bash
pip install -r requirements.txt
```

---

## How to Run

### 1. Run Verification Tests
Validates configuration settings, dataset loading, hand-calculated route physics, constraint calibration, and GA/MA operators:

```bash
python main.py --mode test
```

### 2. Run a Single-Instance Demo
Runs and prints detailed vehicle routes, charging stops, energy levels, and costs on a specific instance seed (`1` to `5`):

```bash
# Run all four algorithms on Seed 1
python main.py --mode demo --seed 1 --algo all

# Run only the Memetic Algorithm on Seed 3
python main.py --mode demo --seed 3 --algo ma
```

### 3. Run the Full Experimental Benchmark
Runs unit tests first, then executes the complete benchmark across all 5 seeded instances (`30` stochastic runs per instance for GA and MA), performs equal-budget comparisons and Wilcoxon signed-rank tests, and exports all CSV files and figures:

```bash
# Run with a fresh system-generated base random seed (printed & logged for transparency)
python main.py --mode experiments --runs 30

# Reproduce an exact benchmark run using a specific base random seed
python main.py --mode experiments --runs 30 --base-seed 522767
```

*(Running `python main.py` with no flags defaults to `--mode experiments --runs 30`.)*

---

## Generated Outputs

All outputs are automatically saved to `results/`:

- **`results/csv/`**
  - `comparison_table.csv`: Aggregated mean, std, median, best cost, feasible rate, and runtime per algorithm.
  - `raw_runs.csv`: Detailed metrics and exact `run_seed` for every individual run across all instances.
  - `wilcoxon_results.csv`: Paired Wilcoxon signed-rank test statistics and $p$-values comparing GA vs. MA.
  - `convergence_history.csv`: Generation-by-generation best, average, and worst fitness logs.
  - `equal_budget_comparison.csv`: Fair comparison between GA and MA under an identical fitness evaluation budget.
- **`results/figures/`**
  - `travel_distance_comparison.png`
  - `energy_consumption_comparison.png`
  - `charging_time_comparison.png`
  - `execution_time_comparison.png`
  - `convergence_curves.png`
  - `route_map_seed_1.png` ... `route_map_seed_5.png`