import csv
import math
import random

from dataclasses import dataclass
from pathlib import Path

import config


# 1. Data structures

@dataclass(frozen=True)
class Customer:
    customer_id: int
    x: float
    y: float
    demand: float
    ready_time: float
    due_date: float
    service_time: float


@dataclass(frozen=True)
class ChargingStation:
    station_id: str
    x: float
    y: float
    charging_rate: float
    charging_speed: str


@dataclass(frozen=True)
class ProblemInstance:
    customers: tuple
    depot: Customer
    stations: tuple
    seed: int

    @property
    def customer_by_id(self):
        return {customer.customer_id: customer for customer in self.customers}

    @property
    def station_by_id(self):
        return {station.station_id: station for station in self.stations}

    def distance(self, node_a, node_b):
        dx = node_a.x - node_b.x
        dy = node_a.y - node_b.y

        if config.DISTANCE_METRIC == "euclidean":
            return math.sqrt(dx ** 2 + dy ** 2)

        if config.DISTANCE_METRIC == "manhattan":
            return abs(dx) + abs(dy)

        raise ValueError(
            f"Unsupported distance metric: {config.DISTANCE_METRIC}"
        )



# 2. CSV Column handling 

def normalize_column_name(column_name):
    return "".join(
        character.lower()
        for character in column_name
        if character.isalnum()
    )


def get_column_value(row, possible_names, file_description):
    normalized_row = {
        normalize_column_name(key): value
        for key, value in row.items()
        if key is not None
    }

    for name in possible_names:
        normalized_name = normalize_column_name(name)

        if normalized_name in normalized_row:
            return normalized_row[normalized_name]

    raise ValueError(
        f"Missing required column in {file_description}. "
        f"Expected one of: {possible_names}"
    )


def read_csv_file(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"CSV file not found: {file_path}")

    with file_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)

        if not reader.fieldnames:
            raise ValueError(f"The CSV file is empty: {file_path}")

        return list(reader)


def convert_to_float(value, field_name, row_description):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid numeric value for {field_name} "
            f"in {row_description}: {value}"
        )

    if not math.isfinite(number):
        raise ValueError(
            f"{field_name} must be a finite number in {row_description}"
        )

    return number


def convert_to_int(value, field_name, row_description):
    number = convert_to_float(value, field_name, row_description)

    if not number.is_integer():
        raise ValueError(
            f"{field_name} must be an integer in {row_description}: {value}"
        )

    return int(number)


# 3. Load and validate customers

def load_customers(file_path=config.CUSTOMERS_FILE):
    rows = read_csv_file(file_path)

    customers = []
    depot = None
    seen_ids = set()

    for row_number, row in enumerate(rows, start=2):
        description = f"customers.csv row {row_number}"

        customer_id = convert_to_int(
            get_column_value(
                row,
                ["CUST NO.", "customer_id", "customer id", "id"],
                description
            ),
            "customer ID",
            description
        )

        if customer_id in seen_ids:
            raise ValueError(f"Duplicate customer ID: {customer_id}")

        seen_ids.add(customer_id)

        x = convert_to_float(
            get_column_value(
                row,
                ["XCOORD.", "x", "xcoord", "x_coordinate"],
                description
            ),
            "x coordinate",
            description
        )

        y = convert_to_float(
            get_column_value(
                row,
                ["YCOORD.", "y", "ycoord", "y_coordinate"],
                description
            ),
            "y coordinate",
            description
        )

        demand = convert_to_float(
            get_column_value(
                row,
                ["DEMAND", "demand"],
                description
            ),
            "demand",
            description
        )

        ready_time = convert_to_float(
            get_column_value(
                row,
                ["READY TIME", "ready_time", "ready"],
                description
            ),
            "ready time",
            description
        )

        due_date = convert_to_float(
            get_column_value(
                row,
                ["DUE DATE", "due_date", "due"],
                description
            ),
            "due date",
            description
        )

        service_time = convert_to_float(
            get_column_value(
                row,
                ["SERVICE TIME", "service_time", "service"],
                description
            ),
            "service time",
            description
        )

        if demand < 0:
            raise ValueError(
                f"Demand cannot be negative for customer {customer_id}"
            )

        if ready_time < 0 or due_date < ready_time:
            raise ValueError(
                f"Invalid time window for customer {customer_id}"
            )

        if service_time < 0:
            raise ValueError(
                f"Service time cannot be negative for customer {customer_id}"
            )

        customer = Customer(
            customer_id=customer_id,
            x=x,
            y=y,
            demand=demand,
            ready_time=ready_time,
            due_date=due_date,
            service_time=service_time
        )

        if customer_id == config.DEPOT_CUSTOMER_ID:
            if depot is not None:
                raise ValueError("The dataset contains more than one depot")

            depot = customer
        else:
            customers.append(customer)

    if depot is None:
        raise ValueError(
            f"Depot ID {config.DEPOT_CUSTOMER_ID} was not found"
        )

    if len(customers) != config.EXPECTED_TOTAL_CUSTOMERS_IN_SOURCE:
        raise ValueError(
            "Unexpected number of delivery customers. "
            f"Expected {config.EXPECTED_TOTAL_CUSTOMERS_IN_SOURCE}, "
            f"but found {len(customers)}."
        )

    if not (
        math.isclose(depot.x, 35.0)
        and math.isclose(depot.y, 35.0)
    ):
        raise ValueError(
            "The depot coordinates should be (35, 35), "
            f"but found ({depot.x}, {depot.y})."
        )

    return depot, customers


# 4. Load and validate charging stations

def identify_charging_speed(rate_value):
    normalized_value = str(rate_value).strip().lower()

    for speed, rate in config.CHARGING_RATES.items():
        if normalized_value == speed.lower():
            return speed

        try:
            if math.isclose(float(normalized_value), rate):
                return speed
        except ValueError:
            continue

    raise ValueError(
        f"Unsupported charging rate or speed: {rate_value}"
    )


def load_charging_stations(file_path=config.STATIONS_FILE):
    rows = read_csv_file(file_path)

    stations = []
    seen_ids = set()

    for row_number, row in enumerate(rows, start=2):
        description = f"stations.csv row {row_number}"

        station_id = str(
            get_column_value(
                row,
                ["station_id", "station id", "id"],
                description
            )
        ).strip()

        if not station_id:
            raise ValueError(
                f"Charging station ID cannot be empty in {description}"
            )

        if station_id in seen_ids:
            raise ValueError(
                f"Duplicate charging station ID: {station_id}"
            )

        seen_ids.add(station_id)

        x = convert_to_float(
            get_column_value(
                row,
                ["x", "xcoord", "x_coordinate"],
                description
            ),
            "x coordinate",
            description
        )

        y = convert_to_float(
            get_column_value(
                row,
                ["y", "ycoord", "y_coordinate"],
                description
            ),
            "y coordinate",
            description
        )

        rate_value = get_column_value(
            row,
            ["charging_rate", "charging rate", "rate", "charging_speed",
             "charging speed", "speed"],
            description
        )

        charging_speed = identify_charging_speed(rate_value)
        charging_rate = config.CHARGING_RATES[charging_speed]

        station = ChargingStation(
            station_id=station_id,
            x=x,
            y=y,
            charging_rate=charging_rate,
            charging_speed=charging_speed
        )

        stations.append(station)

    if len(stations) != config.EXPECTED_NUMBER_OF_CHARGING_STATIONS:
        raise ValueError(
            "Unexpected number of charging stations. "
            f"Expected {config.EXPECTED_NUMBER_OF_CHARGING_STATIONS}, "
            f"but found {len(stations)}."
        )

    return stations



# 5. Create a problem instance

def create_problem_instance(seed):
    if seed not in config.INSTANCE_RANDOM_SEEDS:
        raise ValueError(
            f"Seed {seed} is not configured in config.py"
        )

    depot, all_customers = load_customers()
    all_stations = load_charging_stations()

    number_to_select = config.CUSTOMERS_PER_INSTANCE

    if number_to_select > len(all_customers):
        raise ValueError(
            "The requested instance contains more customers "
            "than the source dataset."
        )

    generator = random.Random(seed)

    selected_customers = generator.sample(
        all_customers,
        number_to_select
    )

    selected_customers.sort(
        key=lambda customer: customer.customer_id
    )

    return ProblemInstance(
        customers=tuple(selected_customers),
        depot=depot,
        stations=tuple(all_stations),
        seed=seed
    )


# 6. Create all 5 seeded problem instances

def create_all_instances():
    instances = {}

    for seed in config.INSTANCE_RANDOM_SEEDS:
        instances[seed] = create_problem_instance(seed)

    return instances



# 7. Execution check

if __name__ == "__main__":
    config.validate_config()

    all_instances = create_all_instances()

    for seed, instance in all_instances.items():
        print(f"\nInstance seed: {seed}")
        print(f"Number of delivery customers: {len(instance.customers)}")
        print(f"Depot ID: {instance.depot.customer_id}")
        print(f"Number of charging stations: {len(instance.stations)}")
        print(
            "Selected customer IDs:",
            [customer.customer_id for customer in instance.customers]
        )

    print("\nAll problem instances were loaded successfully.")
