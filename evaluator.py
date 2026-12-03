"""
evaluator.py  -  shared route decoder, simulator, constraint checker and cost
function for the EV fleet routing project (Baselines, GA and MA all use this).

Pipeline
    chromosome  --split-->  routes (lists of customer IDs)
                --simulate each vehicle (planned charging stops, repair
                  stops, battery, time windows, capacity, degradation)-->
                RouteResult per vehicle
                --aggregate + penalties + normalised cost-->  EvalResult

Chromosome
    Part A  sequence      : customer IDs + (MAX_VEHICLES - 1) SEPARATOR markers
    Part B  charge_before : {customer_id: gene}
                            gene 0     -> no planned stop before this customer
                            gene 1..N  -> visit station number `gene` right
                                          before this customer
                            (gene k is instance.stations[k-1], so 1..7 here)
            charge_return : {customer_id: gene}, same values, but the stop
                            happens on the way back to the depot and is ONLY
                            used when that customer is the LAST one of its
                            route (otherwise the gene is dormant). Needed
                            because the depot is not a customer and has no
                            charge_before gene of its own.

Decoder rule
    1. Execute the planned stop (if the gene is 1..N and the station is
       reachable with the reserve; otherwise skip it and count the skip).
    2. If the battery still cannot make the next leg (plus the lookahead), add
       a REPAIR stop (smallest-detour usable station) and count it.
    3. If even that is impossible -> unreachable_stop violation.

Public API
    Chromosome, SEPARATOR
    random_chromosome(instance, rng, stop_probability)
    chromosome_from_routes(routes, instance, charge_before=None, charge_return=None, encode_stops=True)
    validate_chromosome(chromosome, instance)         -> list[str] of problems
    mutate_charge_gene(chromosome, instance, rng, customer_id=None)
    station_id_from_gene / gene_from_station_id / nearest_station_gene
    decode(chromosome, instance)                      -> list[RouteResult]
    evaluate(chromosome, instance, refs=None, ...)    -> EvalResult
    evaluate_routes(routes, instance, charge_before=None, charge_return=None, refs=None, ...) -> EvalResult
    check_route(route, instance, charge_before=None, charge_return=None, ...) -> RouteResult (.feasible)
    RefValues, make_references(result), set_references(instance, refs)
    get_evaluation_count(), reset_evaluation_count()
"""

import random
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional

import config

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------

SEPARATOR = -1          # route separator inside Part A of the chromosome
NO_STOP = 0             # charge_before gene value meaning "no planned stop"
EPS = 1e-9              # floating point tolerance for all comparisons


# ----------------------------------------------------------------------------
# 1. Chromosome (two parts)
# ----------------------------------------------------------------------------

@dataclass
class Chromosome:
    """
    Part A  sequence      : customer IDs + (MAX_VEHICLES - 1) SEPARATOR markers.
    Part B  charge_before : {customer_id: gene}. 0 = no stop, k in 1..N = go to
                            station k right before serving this customer.
            charge_return : {customer_id: gene}. Same values; the stop is made on
                            the way back to the depot and only when this
                            customer is the last one of its route.
            Both genes are keyed by customer so they travel with their
            customer during crossover / mutation.
    """
    sequence: List[int]
    charge_before: Dict[int, int]
    charge_return: Dict[int, int] = field(default_factory=dict)

    def copy(self):
        return Chromosome(list(self.sequence), dict(self.charge_before),
                          dict(self.charge_return))

    def routes(self):
        return split_routes(self.sequence)


def split_routes(sequence):
    """Split Part A at the separators. Always returns len(separators)+1 lists
    (empty lists are allowed = unused vehicles)."""
    routes = [[]]
    for gene in sequence:
        if gene == SEPARATOR:
            routes.append([])
        else:
            routes[-1].append(gene)
    return routes


# ---- gene <-> station helpers ------------------------------------------------

def station_id_from_gene(instance, gene):
    """Gene 1..N -> station ID (e.g. 3 -> 'CS3'); 0 or invalid -> None."""
    order = _get_context(instance).station_order
    if isinstance(gene, int) and 1 <= gene <= len(order):
        return order[gene - 1]
    return None


def gene_from_station_id(instance, station_id):
    """Station ID -> gene value 1..N."""
    return _get_context(instance).gene_of[station_id]


def nearest_station_gene(instance, customer_id):
    """Gene of the station closest to this customer."""
    ctx = _get_context(instance)
    sid = min(ctx.station_order, key=lambda s: (ctx.dist[(customer_id, s)], s))
    return ctx.gene_of[sid]


def random_chromosome(instance, rng=None, stop_probability=0.3):
    """
    Random valid chromosome (helper for GA initialisation and tests).
    Each customer gets a planned stop with probability `stop_probability`
    (random station), otherwise gene 0 (no planned stop).
    """
    rng = rng or random
    ctx = _get_context(instance)
    ids = [c.customer_id for c in instance.customers]
    sequence = ids + [SEPARATOR] * (config.MAX_VEHICLES - 1)
    rng.shuffle(sequence)
    n = len(ctx.station_order)
    def gene():
        return rng.randint(1, n) if rng.random() < stop_probability else NO_STOP
    return Chromosome(sequence, {cid: gene() for cid in ids},
                      {cid: gene() for cid in ids})


def mutate_charge_gene(chromosome, instance, rng=None, customer_id=None, which=None):
    """
    Charging mutation (ready to be called from ga.py). Picks one customer
    (random if not given) and one of its two genes (`which` = "before" or
    "return", random if not given) and sets it to one of:
      0 (remove the planned stop) | nearest station | random station.
    Modifies the chromosome in place and returns it.
    """
    rng = rng or random
    ids = [c.customer_id for c in instance.customers]
    cid = customer_id if customer_id is not None else rng.choice(ids)
    which = which or rng.choice(("before", "return"))
    genes = chromosome.charge_before if which == "before" else chromosome.charge_return
    n = len(_get_context(instance).station_order)
    choice = rng.choice(("none", "nearest", "random"))
    if choice == "none":
        genes[cid] = NO_STOP
    elif choice == "nearest":
        genes[cid] = nearest_station_gene(instance, cid)
    else:
        genes[cid] = rng.randint(1, n)
    return chromosome


def chromosome_from_routes(routes, instance, charge_before=None, charge_return=None,
                           encode_stops=True):
    """
    Build a chromosome from explicit routes (e.g. baseline solutions, to seed
    the GA). Pads with empty routes up to MAX_VEHICLES.

    encode_stops=True: the decoder is run once and every stop it had to add is
    written into the genes, so the chromosome itself *contains* the charging
    plan and decodes to the same solution without repairs.
    """
    sequence = []
    for i, route in enumerate(routes):
        if i > 0:
            sequence.append(SEPARATOR)
        sequence.extend(route)
    missing_separators = (config.MAX_VEHICLES - 1) - (len(routes) - 1)
    sequence.extend([SEPARATOR] * max(0, missing_separators))

    ctx = _get_context(instance)
    before = {cid: NO_STOP for cid in ctx.customers}
    before.update(charge_before or {})
    ret = {cid: NO_STOP for cid in ctx.customers}
    ret.update(charge_return or {})
    chrom = Chromosome(sequence, before, ret)
    if encode_stops:
        chrom = evaluate(chrom, instance, count_evaluation=False,
                         record_visits=False).repaired_chromosome
    return chrom


def validate_chromosome(chromosome, instance):
    """Structural check. Returns a list of problem descriptions ([] = valid)."""
    ctx = _get_context(instance)
    problems = []
    seps = sum(1 for g in chromosome.sequence if g == SEPARATOR)
    if seps != config.MAX_VEHICLES - 1:
        problems.append(f"expected {config.MAX_VEHICLES - 1} separators, found {seps}")
    customers_in = [g for g in chromosome.sequence if g != SEPARATOR]
    if len(customers_in) != len(set(customers_in)):
        problems.append("duplicate customers in sequence")
    missing = set(ctx.customers) - set(customers_in)
    if missing:
        problems.append(f"missing customers: {sorted(missing)}")
    unknown = set(customers_in) - set(ctx.customers)
    if unknown:
        problems.append(f"unknown customer IDs: {sorted(unknown)}")
    n = len(ctx.station_order)
    for name, genes in (("charge_before", chromosome.charge_before),
                        ("charge_return", chromosome.charge_return)):
        for cid in ctx.customers:
            g = genes.get(cid, NO_STOP)
            if not _valid_gene(g, n):
                problems.append(f"customer {cid}: invalid {name} gene {g!r} "
                                f"(must be an integer 0..{n})")
    return problems


def _valid_gene(gene, n_stations):
    return isinstance(gene, int) and not isinstance(gene, bool) and 0 <= gene <= n_stations


# ----------------------------------------------------------------------------
# 2. Result containers
# ----------------------------------------------------------------------------

class RefValues(NamedTuple):
    """Normalisation references (from the Nearest Neighbour baseline)."""
    travel_time: float
    energy: float
    charging_time: float


@dataclass
class Visit:
    """One stop in a vehicle's decoded route (depot, customer or station)."""
    node_id: object
    node_type: str                 # "depot" | "customer" | "station"
    arrival_time: float
    wait_time: float
    service_start: float
    departure_time: float
    battery_on_arrival: float
    battery_on_departure: float
    load_after: float
    usable_capacity: float
    energy_charged: float = 0.0
    charge_time: float = 0.0
    late_by: float = 0.0
    stop_kind: str = ""            # stations only: "planned" | "repair"


@dataclass
class RouteResult:
    """Simulation outcome for ONE vehicle."""
    vehicle_index: int
    customers: List[int]
    stops: List[object]            # depot, [stations/customers...], depot
    visits: List[Visit]
    total_demand: float = 0.0
    distance: float = 0.0
    travel_time: float = 0.0
    energy: float = 0.0
    charging_time: float = 0.0
    waiting_time: float = 0.0
    service_time: float = 0.0
    finish_time: float = 0.0       # time the vehicle is back at the depot
    num_charges: int = 0           # planned + repair
    planned_stops: int = 0         # stops that came from the chromosome genes
    repair_stops: int = 0          # stops the decoder had to add
    skipped_planned_stops: int = 0 # planned stops ignored (station unreachable)
    final_capacity: float = 0.0    # usable battery capacity at the end
    capacity_lost: float = 0.0     # total degradation (energy units)
    # repair stops not preceded by a planned stop: {customer_or_depot: station_id}
    repair_before: Dict[object, str] = field(default_factory=dict)
    # violations
    late_customers: int = 0
    total_lateness: float = 0.0
    capacity_excess: float = 0.0
    reserve_events: int = 0
    reserve_deficit: float = 0.0
    unreachable_stops: int = 0

    @property
    def feasible(self):
        """True if this single vehicle route breaks no hard constraint."""
        return (self.late_customers == 0 and self.capacity_excess <= EPS
                and self.reserve_events == 0 and self.unreachable_stops == 0)


@dataclass
class Violations:
    late_customers: int = 0
    total_lateness: float = 0.0
    overloaded_vehicles: int = 0
    capacity_excess: float = 0.0
    reserve_events: int = 0
    reserve_deficit: float = 0.0
    missing_customers: int = 0
    duplicate_customers: int = 0
    unreachable_stops: int = 0
    invalid_stations: int = 0
    extra_vehicles: int = 0

    @property
    def total(self):
        """Number of hard-constraint violations (0 == feasible)."""
        return (self.late_customers + self.overloaded_vehicles
                + self.reserve_events + self.missing_customers
                + self.duplicate_customers + self.unreachable_stops
                + self.invalid_stations + self.extra_vehicles)


@dataclass
class EvalResult:
    routes: List[RouteResult]
    # raw objectives / metrics
    distance: float
    travel_time: float             # T: pure driving time (waiting/service excluded)
    energy: float                  # E
    charging_time: float           # C
    waiting_time: float
    service_time: float
    makespan: float                # latest vehicle return time
    num_charges: int               # planned + repair
    planned_stops: int             # executed stops encoded in the chromosome
    repair_stops: int              # stops added by the decoder (repairs)
    skipped_planned_stops: int     # planned stops that could not be executed
    num_vehicles_used: int
    battery_degradation: float     # total usable capacity lost, all vehicles
    violations: Violations
    feasible: bool
    # cost
    normalized_objective: float    # weighted T/E/C part of the cost
    penalty: float
    cost: float
    fitness: float
    references_set: bool           # False => cost used placeholder refs (1,1,1)
    # chromosome with every repair stop written back into its genes
    repaired_chromosome: Optional[Chromosome] = None

    def to_dict(self):
        """Flat dict for CSV logging in experiments.py."""
        v = self.violations
        return {
            "distance": self.distance, "travel_time": self.travel_time,
            "energy": self.energy, "charging_time": self.charging_time,
            "waiting_time": self.waiting_time, "service_time": self.service_time,
            "makespan": self.makespan, "num_charges": self.num_charges,
            "planned_stops": self.planned_stops,
            "repair_stops": self.repair_stops,
            "skipped_planned_stops": self.skipped_planned_stops,
            "vehicles_used": self.num_vehicles_used,
            "battery_degradation": self.battery_degradation,
            "violations_total": v.total, "late_customers": v.late_customers,
            "total_lateness": v.total_lateness,
            "overloaded_vehicles": v.overloaded_vehicles,
            "capacity_excess": v.capacity_excess,
            "reserve_events": v.reserve_events,
            "reserve_deficit": v.reserve_deficit,
            "missing_customers": v.missing_customers,
            "duplicate_customers": v.duplicate_customers,
            "unreachable_stops": v.unreachable_stops,
            "invalid_stations": v.invalid_stations,
            "extra_vehicles": v.extra_vehicles,
            "feasible": int(self.feasible), "penalty": self.penalty,
            "cost": self.cost, "fitness": self.fitness,
        }


# ----------------------------------------------------------------------------
# 3. Per-instance cache (distances are computed once, not millions of times)
# ----------------------------------------------------------------------------

class _Context:
    def __init__(self, instance):
        self.depot = instance.depot
        self.depot_id = instance.depot.customer_id
        self.customers = {c.customer_id: c for c in instance.customers}
        self.stations = {s.station_id: s for s in instance.stations}
        self.station_order = [s.station_id for s in instance.stations]  # gene k -> [k-1]
        self.gene_of = {sid: i + 1 for i, sid in enumerate(self.station_order)}
        self.station_ids = sorted(self.stations)       # deterministic tie-breaks

        nodes = {self.depot_id: self.depot}
        nodes.update(self.customers)
        nodes.update(self.stations)
        self.dist = {}
        for a, na in nodes.items():
            for b, nb in nodes.items():
                self.dist[(a, b)] = instance.distance(na, nb)

        # nearest "charging point" (any station or the depot) per customer
        charge_points = list(self.station_ids) + [self.depot_id]
        self.nearest_charge = {
            cid: min(self.dist[(cid, p)] for p in charge_points)
            for cid in self.customers
        }
        if config.SERVICE_TIME_MODE == "fixed":
            self.service = {cid: config.FIXED_SERVICE_TIME for cid in self.customers}
        else:
            self.service = {cid: c.service_time for cid, c in self.customers.items()}


_CTX_CACHE = {}
_REFERENCES = {}
_EVAL_COUNT = 0


def _get_context(instance):
    entry = _CTX_CACHE.get(id(instance))
    if entry is None or entry[0] is not instance:
        entry = (instance, _Context(instance))   # keep instance alive so id() is stable
        _CTX_CACHE[id(instance)] = entry
    return entry[1]


def clear_cache():
    """Call after changing config values that affect distances/service times."""
    _CTX_CACHE.clear()


class _Params:
    """Snapshot of config values used during one evaluation."""

    def __init__(self):
        if not config.CHARGE_TO_FULL:
            raise NotImplementedError("Only the full-recharge policy is implemented.")
        self.speed = config.VEHICLE_SPEED
        self.battery_capacity = config.BATTERY_CAPACITY
        self.initial_battery = config.INITIAL_BATTERY
        self.reserve_fraction = config.BATTERY_RESERVE_FRACTION
        # "original": reserve = 10% of the full 90 (constant 9 units)
        # "current" : reserve = 10% of the current degraded capacity
        self.reserve_basis = getattr(config, "RESERVE_BASIS", "original")
        self.base_rate = config.BASE_ENERGY_RATE
        self.vehicle_capacity = config.VEHICLE_CAPACITY
        self.deg_base = config.DEGRADATION_BASE_CAPACITY
        self.deg_fractions = config.DEGRADATION_FRACTIONS
        self.enforce_depot_due = getattr(config, "ENFORCE_DEPOT_DUE_DATE", True)

    def reserve(self, cap):
        base = self.battery_capacity if self.reserve_basis == "original" else cap
        return self.reserve_fraction * base

    def factor(self, load):
        # Energy = distance * (r + load / C)
        return self.base_rate + load / self.vehicle_capacity


# ----------------------------------------------------------------------------
# 4. Vehicle simulation (decoder core)
# ----------------------------------------------------------------------------

def _can_proceed(P, battery, cap, leg_energy, lookahead_dist, load_after):
    """
    Battery rule from the brief: the vehicle may start a leg only if
      (1) it reaches the destination with >= reserve left, and
      (2) from the destination it can still reach the nearest charging
          point (station or depot) while keeping the reserve.
    lookahead_dist is None when the destination is the depot (nothing after).
    """
    reserve = P.reserve(cap)
    after = battery - leg_energy
    if after < reserve - EPS:
        return False
    if lookahead_dist is None:
        return True
    return after - lookahead_dist * P.factor(load_after) >= reserve - EPS


def _choose_repair_station(ctx, P, cur, dest, battery, cap, load, load_after, lookahead):
    """Usable station with the smallest detour (None if no station works)."""
    d_direct = ctx.dist[(cur, dest)]
    usable = []
    for sid in ctx.station_ids:
        if sid == cur:
            continue
        st = ctx.stations[sid]
        d1 = ctx.dist[(cur, sid)]
        # reachable from the current position while keeping the reserve
        if battery - d1 * P.factor(load) < P.reserve(cap) - EPS:
            continue
        new_cap = cap - P.deg_fractions[st.charging_speed] * P.deg_base
        if new_cap <= 0:
            continue
        d2 = ctx.dist[(sid, dest)]
        # after charging (and degrading) can we continue to dest and beyond?
        if not _can_proceed(P, new_cap, new_cap, d2 * P.factor(load),
                            lookahead, load_after):
            continue
        usable.append((d1 + d2 - d_direct, sid))
    return min(usable)[1] if usable else None


def _simulate_route(ctx, P, route, charge_before, charge_return, allow_charging,
                    record_visits, vehicle_index):
    depot_id = ctx.depot_id
    n_stations = len(ctx.station_order)
    total_demand = sum(ctx.customers[c].demand for c in route)
    r = RouteResult(vehicle_index=vehicle_index, customers=list(route),
                    stops=[depot_id], visits=[], total_demand=total_demand)

    cap = P.battery_capacity
    battery = min(P.initial_battery, cap)
    load = total_demand
    t = 0.0
    cur = depot_id
    r.capacity_excess = max(0.0, total_demand - P.vehicle_capacity)

    if record_visits:
        r.visits.append(Visit(depot_id, "depot", 0.0, 0.0, 0.0, 0.0,
                              battery, battery, load, cap))

    def charge_at(sid, kind):
        """Drive to station `sid`, charge to full, apply degradation."""
        nonlocal t, battery, cap, cur
        st = ctx.stations[sid]
        d1 = ctx.dist[(cur, sid)]
        e1 = d1 * P.factor(load)
        t += d1 / P.speed
        battery -= e1
        r.distance += d1
        r.energy += e1
        arr_t, arr_b = t, battery

        missing = max(0.0, cap - battery)            # charge to full
        charge_t = missing / st.charging_rate
        t += charge_t
        loss = P.deg_fractions[st.charging_speed] * P.deg_base
        cap -= loss                                  # degradation
        battery = cap                                # full, clamped to new cap
        r.charging_time += charge_t
        r.num_charges += 1
        r.capacity_lost += loss
        r.stops.append(sid)
        if record_visits:
            r.visits.append(Visit(sid, "station", arr_t, 0.0, arr_t, t, arr_b,
                                  battery, load, cap, energy_charged=missing,
                                  charge_time=charge_t, stop_kind=kind))
        cur = sid

    for dest in route + [depot_id]:
        is_depot = dest == depot_id
        if is_depot:
            load_after = load
            lookahead = None
        else:
            load_after = load - ctx.customers[dest].demand
            lookahead = ctx.nearest_charge[dest]

        # ---- 1. planned stop from the chromosome: charge_before of the next
        #         customer, or charge_return of the last customer when heading home
        planned_done = False
        if is_depot:
            gene = charge_return.get(route[-1], NO_STOP) if route else NO_STOP
        else:
            gene = charge_before.get(dest, NO_STOP)
        if allow_charging and _valid_gene(gene, n_stations) and gene != NO_STOP:
            sid = ctx.station_order[gene - 1]
            st = ctx.stations[sid]
            reachable = (battery - ctx.dist[(cur, sid)] * P.factor(load)
                         >= P.reserve(cap) - EPS)
            still_usable = cap - P.deg_fractions[st.charging_speed] * P.deg_base > 0
            if reachable and still_usable:
                charge_at(sid, "planned")
                r.planned_stops += 1
                planned_done = True
            else:
                r.skipped_planned_stops += 1     # plan could not be executed

        # ---- 2. repair stop if the battery still cannot make the next leg
        direct_energy = ctx.dist[(cur, dest)] * P.factor(load)
        if not _can_proceed(P, battery, cap, direct_energy, lookahead, load_after):
            sid = None
            if allow_charging:
                sid = _choose_repair_station(ctx, P, cur, dest, battery, cap,
                                             load, load_after, lookahead)
            if sid is None:
                # no feasible charging option: route is infeasible, keep
                # simulating so the GA still gets a (heavily penalised) value
                r.unreachable_stops += 1
            else:
                charge_at(sid, "repair")
                r.repair_stops += 1
                if not planned_done:
                    r.repair_before[dest] = sid

        # ---- 3. travel to destination
        d = ctx.dist[(cur, dest)]
        e = d * P.factor(load)
        t += d / P.speed
        battery -= e
        r.distance += d
        r.energy += e
        reserve = P.reserve(cap)
        if battery < reserve - EPS:
            r.reserve_events += 1
            r.reserve_deficit += reserve - battery
        arrival, arrival_battery = t, battery

        # ---- 4. service / time window
        if is_depot:
            late = 0.0
            if P.enforce_depot_due and arrival > ctx.depot.due_date + EPS:
                late = arrival - ctx.depot.due_date
            wait, start, depart = 0.0, arrival, arrival
            r.finish_time = arrival
            node_type = "depot"
        else:
            c = ctx.customers[dest]
            wait = max(0.0, c.ready_time - arrival)
            start = arrival + wait
            late = max(0.0, arrival - c.due_date)
            depart = start + ctx.service[dest]
            r.waiting_time += wait
            r.service_time += ctx.service[dest]
            t = depart
            node_type = "customer"
        if late > EPS:
            r.late_customers += 1
            r.total_lateness += late

        load = load_after
        r.stops.append(dest)
        if record_visits:
            r.visits.append(Visit(dest, node_type, arrival, wait, start, depart,
                                  arrival_battery, battery, load, cap, late_by=late))
        cur = dest

    r.travel_time = r.distance / P.speed
    r.final_capacity = cap
    return r


# ----------------------------------------------------------------------------
# 5. Penalties, cost and fitness
# ----------------------------------------------------------------------------

def compute_penalty(v):
    """
    Proportional penalties (from config.PENALTIES) plus a large fixed
    surcharge for ANY violation, so a feasible solution always beats an
    infeasible one even when the violation is tiny.
    """
    p = config.PENALTIES
    penalty = (
        p["late_time_unit"] * v.total_lateness
        + p["capacity_unit"] * v.capacity_excess
        + p["battery_reserve_energy_unit"] * v.reserve_deficit
        + p["missing_customer"] * (v.missing_customers + v.duplicate_customers)
        + p["unreachable_charging_stop"] * v.unreachable_stops
        + p["invalid_charging_station"] * v.invalid_stations
        + p.get("extra_vehicle", p["missing_customer"]) * v.extra_vehicles
    )
    if v.total > 0:
        penalty += getattr(config, "INFEASIBLE_BASE_PENALTY", 1000.0)
    return penalty


def _safe_ref(x):
    return x if x > EPS else 1.0    # avoids division by zero (e.g. NN never charged)


def compute_cost(travel_time, energy, charging_time, refs, penalty):
    """Cost = weighted sum of T/T_ref, E/E_ref, C/C_ref + penalties."""
    w = config.OBJECTIVE_WEIGHTS
    objective = (w["travel_time"] * travel_time / _safe_ref(refs.travel_time)
                 + w["energy"] * energy / _safe_ref(refs.energy)
                 + w["charging_time"] * charging_time / _safe_ref(refs.charging_time))
    return objective, objective + penalty


def make_references(result):
    """Turn the Nearest Neighbour result into T_ref, E_ref, C_ref."""
    return RefValues(result.travel_time, result.energy, result.charging_time)


def set_references(instance, refs):
    """Store refs for this instance; evaluate() uses them when refs=None."""
    _REFERENCES[(instance.seed, len(instance.customers))] = refs


def get_references(instance):
    return _REFERENCES.get((instance.seed, len(instance.customers)))


# ----------------------------------------------------------------------------
# 6. Evaluation entry points
# ----------------------------------------------------------------------------

def get_evaluation_count():
    return _EVAL_COUNT


def reset_evaluation_count():
    global _EVAL_COUNT
    _EVAL_COUNT = 0


def evaluate_routes(routes, instance, charge_before=None, charge_return=None,
                    refs=None, allow_charging=True, record_visits=True,
                    count_evaluation=True, invalid_genes=0):
    """
    Evaluate explicit routes (list of customer-ID lists). Baselines call this
    directly (no genes -> every stop is a repair stop); evaluate() calls it
    after splitting the chromosome.

      charge_before    {customer_id: gene} planned stop before that customer
                       (0 = none, 1..N = station)
      charge_return    {customer_id: gene} planned stop on the way back to the
                       depot; used only for the last customer of a route
      refs             RefValues; None -> registry (set_references) -> (1,1,1)
      allow_charging   False -> neither planned nor repair stops (calibration:
                       "NN without charging should run out of battery")
      record_visits    False -> skip the per-stop log (faster inside the GA)
      count_evaluation False -> don't increment the fitness-evaluation counter
    """
    global _EVAL_COUNT
    if count_evaluation:
        _EVAL_COUNT += 1

    ctx = _get_context(instance)
    P = _Params()
    charge_before = charge_before or {}
    charge_return = charge_return or {}

    # keep first occurrence of every known customer; count the rest as duplicates
    seen, cleaned, duplicates = set(), [], 0
    for route in routes:
        new = []
        for cid in route:
            if cid in ctx.customers and cid not in seen:
                seen.add(cid)
                new.append(cid)
            else:
                duplicates += 1
        cleaned.append(new)
    missing = len(ctx.customers) - len(seen)

    results = []
    for idx, route in enumerate(cleaned):
        if route:
            results.append(_simulate_route(ctx, P, route, charge_before, charge_return,
                                           allow_charging, record_visits, idx))

    v = Violations(missing_customers=missing, duplicate_customers=duplicates,
                   invalid_stations=invalid_genes,
                   extra_vehicles=max(0, len(results) - config.MAX_VEHICLES))
    for r in results:
        v.late_customers += r.late_customers
        v.total_lateness += r.total_lateness
        v.reserve_events += r.reserve_events
        v.reserve_deficit += r.reserve_deficit
        v.unreachable_stops += r.unreachable_stops
        if r.capacity_excess > EPS:
            v.overloaded_vehicles += 1
            v.capacity_excess += r.capacity_excess

    T = sum(r.travel_time for r in results)
    E = sum(r.energy for r in results)
    C = sum(r.charging_time for r in results)
    planned = sum(r.planned_stops for r in results)
    repairs = sum(r.repair_stops for r in results)

    refs_set = True
    if refs is None:
        refs = get_references(instance)
    if refs is None:
        refs, refs_set = RefValues(1.0, 1.0, 1.0), False

    penalty = compute_penalty(v)
    # optional: discourage relying on repairs so the GA learns to plan stops
    # itself (default 0 -> cost stays pure T/E/C + violation penalties)
    penalty += getattr(config, "REPAIR_STOP_PENALTY", 0.0) * repairs
    objective, cost = compute_cost(T, E, C, refs, penalty)

    return EvalResult(
        routes=results,
        distance=sum(r.distance for r in results),
        travel_time=T, energy=E, charging_time=C,
        waiting_time=sum(r.waiting_time for r in results),
        service_time=sum(r.service_time for r in results),
        makespan=max((r.finish_time for r in results), default=0.0),
        num_charges=planned + repairs, planned_stops=planned,
        repair_stops=repairs,
        skipped_planned_stops=sum(r.skipped_planned_stops for r in results),
        num_vehicles_used=len(results),
        battery_degradation=sum(r.capacity_lost for r in results),
        violations=v, feasible=(v.total == 0),
        normalized_objective=objective, penalty=penalty, cost=cost,
        fitness=1.0 / (1.0 + cost), references_set=refs_set,
    )


def check_route(route, instance, charge_before=None, charge_return=None,
                allow_charging=True, record_visits=False):
    """
    Simulate ONE vehicle route (list of customer IDs) and return its
    RouteResult; use `.feasible` to test it. Meant for constructive heuristics
    (Nearest Neighbour / Greedy) and local search that grow or modify one
    route at a time. Does NOT count as a fitness evaluation and ignores
    missing customers (the route is only part of a solution).
    """
    return _simulate_route(_get_context(instance), _Params(), list(route),
                           charge_before or {}, charge_return or {}, allow_charging,
                           record_visits, 0)


def evaluate(chromosome, instance, refs=None, allow_charging=True,
             record_visits=True, count_evaluation=True):
    """Decode + simulate + cost for a Chromosome. Main call used by GA/MA."""
    ctx = _get_context(instance)
    n = len(ctx.station_order)
    invalid = sum(1 for genes in (chromosome.charge_before, chromosome.charge_return)
                  for cid, g in genes.items()
                  if cid in ctx.customers and not _valid_gene(g, n))
    result = evaluate_routes(chromosome.routes(), instance,
                             charge_before=chromosome.charge_before,
                             charge_return=chromosome.charge_return, refs=refs,
                             allow_charging=allow_charging,
                             record_visits=record_visits,
                             count_evaluation=count_evaluation,
                             invalid_genes=invalid)
    # write repair stops back into the genes (only where no planned stop
    # already occupies that gene's slot)
    repaired = chromosome.copy()
    for r in result.routes:
        for dest, sid in r.repair_before.items():
            if dest == ctx.depot_id:
                repaired.charge_return[r.customers[-1]] = ctx.gene_of[sid]
            else:
                repaired.charge_before[dest] = ctx.gene_of[sid]
    result.repaired_chromosome = repaired
    return result


def decode(chromosome, instance):
    """Decoded routes with charging stops inserted (does not count as an evaluation)."""
    return evaluate(chromosome, instance, count_evaluation=False).routes


# ----------------------------------------------------------------------------
# 7. Printing helper (for the worked example in the report)
# ----------------------------------------------------------------------------

def format_solution(result):
    lines = []
    for r in result.routes:
        path = " -> ".join(str(s) for s in r.stops)
        lines.append(f"Vehicle {r.vehicle_index}: {path}")
        lines.append(f"   demand={r.total_demand:.0f}  dist={r.distance:.2f}  "
                     f"energy={r.energy:.2f}  charge_time={r.charging_time:.2f}  "
                     f"stops: planned={r.planned_stops} repair={r.repair_stops} "
                     f"skipped={r.skipped_planned_stops}  final_cap={r.final_capacity:.2f}")
        for v in r.visits:
            extra = (f"  CHARGE[{v.stop_kind}] +{v.energy_charged:.1f} ({v.charge_time:.1f}t)"
                     if v.node_type == "station" else "")
            late = f"  LATE by {v.late_by:.1f}" if v.late_by > EPS else ""
            lines.append(f"   {str(v.node_id):>5} arr={v.arrival_time:7.2f} "
                         f"wait={v.wait_time:5.2f} dep={v.departure_time:7.2f} "
                         f"batt={v.battery_on_arrival:6.2f}->{v.battery_on_departure:6.2f}"
                         f"{extra}{late}")
    v = result.violations
    lines.append(f"TOTAL  T={result.travel_time:.2f} E={result.energy:.2f} "
                 f"C={result.charging_time:.2f} | stops planned={result.planned_stops} "
                 f"repair={result.repair_stops} skipped={result.skipped_planned_stops} | "
                 f"feasible={result.feasible} violations={v.total} | "
                 f"cost={result.cost:.4f} fitness={result.fitness:.6f}")
    return "\n".join(lines)


if __name__ == "__main__":
    from problem import create_problem_instance

    config.validate_config()
    inst = create_problem_instance(config.INSTANCE_RANDOM_SEEDS[0])
    rng = random.Random(0)
    chrom = random_chromosome(inst, rng)
    print("Chromosome valid:", validate_chromosome(chrom, inst) == [])
    print("Part A:", chrom.sequence)
    print("Part B charge_before:", chrom.charge_before)
    print("Part B charge_return:", chrom.charge_return)
    res = evaluate(chrom, inst)
    print(format_solution(res))
    print("Evaluations so far:", get_evaluation_count())