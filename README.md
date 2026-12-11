# Electric Vehicle Fleet Routing and Charging Optimization (EVRP-TW)

A modular optimization framework for solving the **Electric Vehicle Routing Problem with Time Windows, Load-Dependent Energy Consumption, and Non-Linear Battery Degradation (EVRP-TW)**. The project benchmarks three deterministic constructive heuristics against a two-part **Genetic Algorithm (GA)** and a **Memetic Algorithm (MA)** enhanced with first-improvement 2-opt local search.

## 1. Problem Overview & Key Features

* **Fleet & Capacity Constraints:** Up to $8$ homogeneous electric vehicles departing from and returning to a central depot at `(35, 35)`, each with a maximum payload capacity of $200$ units and constant travel speed $v = 1.0$.

* **Time Windows:** Each customer has a `[ready_time, due_date]` service window and a service duration. Early arrivals wait at zero energy cost; late arrivals or late depot returns (`depot.due_date`) trigger hard constraint violations.

* **Load-Dependent Energy Model:** Energy consumption along an edge of distance $d$ depends on the vehicle's current cargo load $L$:

  $$
  E = d \times \left(r_{\text{base}} + \frac{L}{C_{\text{vehicle}}}\right), \quad r_{\text{base}} = 1.0, \; C_{\text{vehicle}} = 200
  $$

* **Battery Dynamics & Degradation:** Vehicles start with a $90.0$ unit battery and must maintain a $10\%$ safety reserve ($9.0$ units) at all times. Charging stations operate under a full-recharge policy at three speeds (`slow`: $1.0$, `medium`: $2.0$, `fast`: $3.0$), permanently reducing usable battery capacity by $0.5\%$, $1.0\%$, and $2.0\%$ of the original capacity per charge, respectively.

* **Two-Part Chromosome & Automatic Repair Decoder:**

  * **Part A (Routing):** Permutation of customer IDs separated by `MAX_VEHICLES - 1` route delimiters (`-1`).

  * **Part B (Charging Plan):** Two dictionaries (`charge_before` and `charge_return`) mapping customers to charging station genes (`0` = no planned stop, `1..N` = station ID). If a route runs low on battery despite planned genes, the simulator dynamically inserts the minimum-detour feasible repair stop and writes it back into the chromosome.

## 2. Mathematical Formulation & Objective Function

To balance travel time ($T$), energy consumption ($E$), charging time ($C$), and fleet size ($V$, number of active vehicles) without arbitrary scaling constants, every candidate solution is normalized against the actual performance metrics $(T_{\text{ref}}, E_{\text{ref}}, C_{\text{ref}}, V_{\text{ref}})$ of the **Nearest Neighbour (`NN`)** baseline on the same problem instance.

### Case 1: Reference Solution Uses Charging ($C_{\text{ref}} > 0$)

When the `NN` baseline requires at least one charging stop, all four objectives are normalized equally:

$$
\text{Objective} = \frac{1}{4}\left(\frac{T}{T_{\text{ref}}} + \frac{E}{E_{\text{ref}}} + \frac{C}{C_{\text{ref}}} + \frac{V}{V_{\text{ref}}}\right)
$$

### Case 2: Reference Solution Requires Zero Charging ($C_{\text{ref}} = 0$)

When `NN` completes all routes without charging, driving time $T$ and charging time $C$ share identical time units and are combined under $T_{\text{ref}}$, avoiding division by zero or artificial reference constants:

$$
\text{Objective} = \frac{1}{3}\left(\frac{T + C}{T_{\text{ref}}} + \frac{E}{E_{\text{ref}}} + \frac{V}{V_{\text{ref}}}\right)
$$

### Total Cost & Fitness

Infeasible solutions receive a base surcharge (`INFEASIBLE_BASE_PENALTY = 10.0`) plus proportional penalties for lateness, capacity excess, battery reserve deficit, unreachable stops, or extra vehicles:

$$
\text{Cost} = \text{Objective} + \text{Penalty}, \qquad \text{Fitness} = \frac{1}{1 + \text{Cost}}
$$

## 3. Implemented Algorithms

### Deterministic Constructive Heuristics (Baselines)

1. **Nearest Neighbour (`NN`) — Baseline 1:**
   Greedily constructs routes sequentially by starting at the depot and repeatedly visiting the closest feasible unvisited customer. When no customer can be feasibly appended without violating capacity, time windows, or battery reserve (even with charging stops), a new vehicle is dispatched. Serves as the normalization reference ($T_{\text{ref}}, E_{\text{ref}}, C_{\text{ref}}, V_{\text{ref}}$).

2. **Greedy EV Routing (`Greedy`) — Baseline 2:**
   Sorts all customers globally by earliest `due_date` (breaking ties by depot distance) and inserts each customer into the feasible position across existing active routes that minimizes incremental travel distance, opening a new route only when necessary.

3. **Clarke-Wright Savings (`CW`) — Baseline 3:**
   A classical, globally-aware **deterministic constructive heuristic** (non-evolutionary, zero randomness) adapted for directed EVRP-TW routes:

   * **Step 1 (Dedicated Route Initialization):** Starts by assigning every customer $i \in \{1, \dots, N\}$ to its own dedicated round-trip route $[\text{Depot} \rightarrow i \rightarrow \text{Depot}]$.

   * **Step 2 (Directed Savings Calculation):** Computes the travel distance saved by linking customer $i$ directly to customer $j$ instead of returning to the depot between them:

     $$
     S(i, j) = d(0, i) + d(0, j) - d(i, j) \quad \forall i \neq j
     $$

     All pairs $(i, j)$ are sorted in descending order of $S(i, j)$ (with deterministic customer ID tie-breaking).

   * **Step 3 (Feasibility-Checked Route Merging):** Iterates through the sorted savings list. Whenever customer $i$ is the **last** customer of route $R_a$ and customer $j$ is the **first** customer of a different route $R_b$, the heuristic tests the merged route $R_a \oplus R_b$ using the full EV simulator (`check_route`). The merge is accepted if and only if capacity, customer and depot time windows, and battery reserve constraints (with automatic charging station insertion) are all satisfied.

   * **Step 4 (Fleet Limit Enforcement):** If tight time windows prevent merging down to `MAX_VEHICLES` ($8$), the $8$ largest routes are retained and any remaining customers are assigned via minimum-violation insertion so total vehicle count never exceeds the fleet limit.

### Population-Based Metaheuristics & Heuristic Seeding (Warm Start)

To combine the strong initial geographical clustering of constructive heuristics with global search and local refinement without sacrificing population diversity, the benchmark experiments seed the initial population (`initial_chromosomes`) with encoded chromosomes converted via `baselines.to_chromosome` from **`NN`**, **`Greedy`**, and **`CW`** ($3$ seeded individuals out of a population of $50$), while the remaining individuals are generated via randomized constructive heuristics and random chromosomes:

* **Why Heuristic Seeding Helps:** Constructive heuristics such as `CW` make irrevocable merge decisions early on and can become trapped in local optima or sub-optimal charging station choices. Seeding `GA` and `MA` with baseline chromosomes gives evolutionary search a high-quality starting point and lets crossover, mutation, and `2-opt` escape local optima and further reduce travel, energy, and charging costs across all instances.
* **Fairness Between `GA` and `MA`:** Both metaheuristics receive the exact same `initial_chromosomes` and paired per-run random seeds (`base + inst_seed * 100 + run_idx`), ensuring a controlled, apples-to-apples comparison on every instance and under equal evaluation budgets.

4. **Genetic Algorithm (`GA`):**
   Evolves a population of $50$ two-part chromosomes over up to $100$ generations using hybrid initialization (seeded baseline chromosomes + randomized constructive & random individuals), tournament selection ($k = 3$), Order Crossover (`OX`) with separator tagging, four mutation operators (`swap`, `inversion`, `route_boundary`, `charging`), elitism ($2$ individuals), and early stopping after $30$ stagnant generations.

5. **Memetic Algorithm (`MA`):**
   Extends the `GA` evolutionary loop by applying first-improvement **intra-route 2-opt local search** to the top $20\%$ of offspring each generation. After every 2-opt segment reversal, charging genes for the modified route are cleared and rebuilt by the decoder, and moves are strictly rejected if they violate battery feasibility or degrade total cost.

## 4. Project Structure

```
ev_routing/
├── data/
│   ├── customers.csv        # Depot (ID=1) and 100 customer nodes with demand & time windows
│   └── stations.csv         # 7 charging stations with coordinates and charging speeds
├── results/
│   ├── csv/                 # Generated raw runs, summary tables, Wilcoxon tests, convergence logs
│   └── figures/             # Comparison bar charts, convergence curves, and best MA route maps
├── config.py                # Centralized parameters, weights, penalties, and validation rules
├── problem.py               # CSV loaders, Euclidean/Manhattan metrics, and seeded instance generator
├── evaluator.py             # Two-part chromosome codec, route simulator, repair decoder, and cost model
├── baselines.py             # Nearest Neighbour, Greedy EV Routing, and Clarke-Wright Savings
├── ga.py                    # Genetic Algorithm operators, population initialization, and main loop
├── local_search.py          # Intra-route 2-opt local search and Memetic Algorithm wrapper
├── experiments.py           # Benchmark runner, Wilcoxon signed-rank tests, and Matplotlib plots
├── tests.py                 # Unit & integration tests (data integrity, hand-calculated physics, operators)
└── main.py                  # Unified CLI entry point (test, demo, experiments)
```

## 5. Installation & Usage

### Requirements

* Python 3.9+

* `pandas`, `matplotlib`, `scipy` *(optional; falls back to built-in normal approximation for Wilcoxon tests if unavailable)*

```bash
pip install -r requirements.txt
```

### Command-Line Execution

1. **Run the Verification Test Suite:**
   Validates configuration consistency, dataset integrity, exact hand-calculated physics/degradation math, baseline feasibility (`NN`, `Greedy`, `CW`), and `GA`/`MA` operators:

   ```bash
   python main.py --mode test
   ```

2. **Run a Single-Instance Demo:**
   Prints detailed vehicle-by-vehicle schedules, arrival/departure times, battery states, and charging events on a specific instance seed (`1` to `5`):

   ```bash
   python main.py --mode demo --seed 1
   ```

   *(Optional flags: `--algo {nn,greedy,cw,ga,ma,all}` and `--base-seed 1000` for deterministic reproduction).*

3. **Run Full Benchmark Experiments:**
   Executes the test suite followed by `30` independent runs across all `5` seeded instances (`25` customers each), prints per-instance winners (`--> BEST`) and overall summaries across all five algorithms plus equal-budget `GA` vs. `MA` comparisons, runs paired Wilcoxon tests, and generates all figures:

   ```bash
   python main.py --mode experiments --runs 30
   ```

### Optional Studies

Additional experimental analyses can be enabled in `config.py` before running `--mode experiments`:

* `RUN_PARAMETER_STUDY = True` — Evaluates sensitivity to population size, mutation probability, and local search fraction.

* `RUN_ABLATION_STUDY = True` — Measures the contribution of elitism, charging gene mutation, and 2-opt local search.

* `RUN_50_CUSTOMER_SCALABILITY_TEST = True` — Benchmarks all five algorithms (`NN`, `Greedy`, `CW`, `GA`, `MA`) on a larger 50-customer instance.

## 6. Generated Outputs

After running `--mode experiments`, results are saved automatically to `results/`:

* **`results/csv/comparison_table.csv`:** Mean, standard deviation, median, best cost, feasibility rate, distance, energy, charging time, degradation, and runtime across `NN`, `Greedy`, `CW`, `GA`, and `MA`.

* **`results/csv/wilcoxon_results.csv`:** Paired Wilcoxon signed-rank test statistics and $p$-values comparing `GA` vs. `MA`.

* **`results/csv/equal_budget_comparison.csv`:** Fair comparison under an identical $3,000$-evaluation budget.

* **`results/figures/`:** `cost_comparison.png`, `travel_distance_comparison.png`, `energy_consumption_comparison.png`, `charging_time_comparison.png`, `execution_time_comparison.png`, `convergence_curves.png`, and `route_map_seed_1.png` through `route_map_seed_5.png`.