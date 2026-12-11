from pathlib import Path


# Paths
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_CSV_DIR = RESULTS_DIR / "csv"
RESULTS_FIGURES_DIR = RESULTS_DIR / "figures"

CUSTOMERS_FILE = DATA_DIR / "customers.csv"
STATIONS_FILE = DATA_DIR / "stations.csv"


# Dataset 
DEPOT_CUSTOMER_ID = 1

EXPECTED_TOTAL_CUSTOMERS_IN_SOURCE = 100
CUSTOMERS_PER_INSTANCE = 25

INSTANCE_RANDOM_SEEDS = (1, 2, 3, 4, 5)
NUMBER_OF_SEEDED_INSTANCES = len(INSTANCE_RANDOM_SEEDS)

EXPECTED_NUMBER_OF_CHARGING_STATIONS = 7


VEHICLE_CAPACITY = 200
MAX_VEHICLES = 8
VEHICLE_SPEED = 1.0  # Distance units per time unit


BATTERY_CAPACITY = 90.0
INITIAL_BATTERY = 90.0
BATTERY_RESERVE_FRACTION = 0.10

# Degradation is calculated using the original battery capacity.
DEGRADATION_BASE_CAPACITY = BATTERY_CAPACITY


CHARGING_RATES = {
    "slow": 1.0,
    "medium": 2.0,
    "fast": 3.0,
}

DEGRADATION_FRACTIONS = {
    "slow": 0.005,   # 0.5% of original capacity per charge
    "medium": 0.01,  # 1% of original capacity per charge
    "fast": 0.02,    # 2% of original capacity per charge
}

CHARGE_TO_FULL = True


DISTANCE_METRIC = "euclidean"

BASE_ENERGY_RATE = 1.0

# Energy = distance * (BASE_ENERGY_RATE + current_load / VEHICLE_CAPACITY)
# With capacity 200: Energy = distance * (1 + 0.005 * current_load).

SERVICE_TIME_MODE = "dataset"  # Alternatives: "dataset" or "fixed"
FIXED_SERVICE_TIME = 10.0

ALLOW_EARLY_ARRIVAL_WAITING = True


# Objective weights and penalties
OBJECTIVE_WEIGHTS = {
    "travel_time": 1.0 / 3.0,
    "energy": 1.0 / 3.0,
    "charging_time": 1.0 / 3.0,
}

# Initial penalty values. Calibrate before final experiments.
INFEASIBLE_BASE_PENALTY = 10.0

PENALTIES = {
    "late_time_unit": 0.5,
    "capacity_unit": 0.5,
    "battery_reserve_energy_unit": 2.0,
    "missing_customer": 50.0,
    "unreachable_charging_stop": 50.0,
    "invalid_charging_station": 50.0,
    "extra_vehicle": 50.0,
}


# GA
GA_POPULATION_SIZE = 50
GA_MAX_GENERATIONS = 100

GA_CROSSOVER_PROBABILITY = 0.8
GA_MUTATION_PROBABILITY = 0.1

GA_TOURNAMENT_SIZE = 3
GA_ELITISM_COUNT = 2
GA_EARLY_STOP_GENERATIONS = 30


# MA
MA_LOCAL_SEARCH_FRACTION = 0.20
LOCAL_SEARCH_METHOD = "2-opt"


# Experiments
EXPERIMENT_RUNS_PER_INSTANCE = 30
ALGORITHM_RUN_BASE_SEED = 1000

RUN_PARAMETER_STUDY = False
RUN_ABLATION_STUDY = False
RUN_SMALL_INSTANCE_EXACT_CHECK = False
RUN_50_CUSTOMER_SCALABILITY_TEST = False


# Configuration validation
def validate_config():
    """Raise ValueError if a configuration setting is inconsistent."""

    # Dataset and instances
    if CUSTOMERS_PER_INSTANCE <= 0:
        raise ValueError("CUSTOMERS_PER_INSTANCE must be positive.")

    if NUMBER_OF_SEEDED_INSTANCES != len(INSTANCE_RANDOM_SEEDS):
        raise ValueError("Instance count must match the number of seeds.")

    if len(set(INSTANCE_RANDOM_SEEDS)) != len(INSTANCE_RANDOM_SEEDS):
        raise ValueError("Instance random seeds must be unique.")

    if EXPECTED_TOTAL_CUSTOMERS_IN_SOURCE < CUSTOMERS_PER_INSTANCE:
        raise ValueError("Source dataset contains too few customers.")

    if EXPECTED_NUMBER_OF_CHARGING_STATIONS <= 0:
        raise ValueError("At least one charging station is required.")

    # Vehicle and fleet
    if VEHICLE_CAPACITY <= 0 or MAX_VEHICLES <= 0:
        raise ValueError("Vehicle capacity and fleet size must be positive.")

    if VEHICLE_SPEED <= 0:
        raise ValueError("VEHICLE_SPEED must be positive.")

    # Battery
    if BATTERY_CAPACITY <= 0:
        raise ValueError("BATTERY_CAPACITY must be positive.")

    if not 0 <= BATTERY_RESERVE_FRACTION < 1:
        raise ValueError("Battery reserve fraction must be in [0, 1).")

    if not 0 < INITIAL_BATTERY <= BATTERY_CAPACITY:
        raise ValueError("Initial battery must be positive and <= capacity.")

    if DEGRADATION_BASE_CAPACITY <= 0:
        raise ValueError("Degradation base capacity must be positive.")

    # Charging stations
    if set(CHARGING_RATES) != set(DEGRADATION_FRACTIONS):
        raise ValueError("Each charging speed needs a degradation fraction.")

    if any(rate <= 0 for rate in CHARGING_RATES.values()):
        raise ValueError("Charging rates must be positive.")

    if any(not 0 <= value < 1 for value in DEGRADATION_FRACTIONS.values()):
        raise ValueError("Degradation fractions must be in [0, 1).")

    # Distance and service time
    if DISTANCE_METRIC not in {"euclidean", "manhattan"}:
        raise ValueError("Unsupported distance metric.")

    if BASE_ENERGY_RATE < 0:
        raise ValueError("BASE_ENERGY_RATE cannot be negative.")

    if SERVICE_TIME_MODE not in {"dataset", "fixed"}:
        raise ValueError("SERVICE_TIME_MODE must be 'dataset' or 'fixed'.")

    if FIXED_SERVICE_TIME < 0:
        raise ValueError("FIXED_SERVICE_TIME cannot be negative.")

    # Objective function
    if not OBJECTIVE_WEIGHTS:
        raise ValueError("At least one objective weight is required.")

    if any(weight < 0 for weight in OBJECTIVE_WEIGHTS.values()):
        raise ValueError("Objective weights cannot be negative.")

    if abs(sum(OBJECTIVE_WEIGHTS.values()) - 1.0) > 1e-9:
        raise ValueError("Objective weights must sum to 1.")

    if any(value < 0 for value in PENALTIES.values()):
        raise ValueError("Penalty values cannot be negative.")

    # Genetic Algorithm
    if GA_POPULATION_SIZE < 2:
        raise ValueError("GA population must contain at least two individuals.")

    if GA_MAX_GENERATIONS <= 0:
        raise ValueError("GA_MAX_GENERATIONS must be positive.")

    if not 0 <= GA_CROSSOVER_PROBABILITY <= 1:
        raise ValueError("Crossover probability must be between 0 and 1.")

    if not 0 <= GA_MUTATION_PROBABILITY <= 1:
        raise ValueError("Mutation probability must be between 0 and 1.")

    if not 1 <= GA_TOURNAMENT_SIZE <= GA_POPULATION_SIZE:
        raise ValueError("Tournament size must be between 1 and population size.")

    if not 0 <= GA_ELITISM_COUNT < GA_POPULATION_SIZE:
        raise ValueError("Invalid elitism count.")

    if GA_EARLY_STOP_GENERATIONS < 0:
        raise ValueError("Early stopping generations cannot be negative.")

    # Memetic Algorithm
    if not 0 < MA_LOCAL_SEARCH_FRACTION <= 1:
        raise ValueError("MA local-search fraction must be in (0, 1].")

    if LOCAL_SEARCH_METHOD not in {"2-opt"}:
        raise ValueError("Unsupported local search method.")

    # Experiments
    if EXPERIMENT_RUNS_PER_INSTANCE <= 0:
        raise ValueError("Experiment runs per instance must be positive.")

    if ALGORITHM_RUN_BASE_SEED < 0:
        raise ValueError("Algorithm run base seed cannot be negative.")

    return True


if __name__ == "__main__":
    validate_config()