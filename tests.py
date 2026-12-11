import math
import random
import config
import evaluator as ev
import baselines
import ga
import local_search
from problem import Customer, ChargingStation, ProblemInstance, create_problem_instance


def _check(condition, error_message):
    """
        throws error if condition is false
    """
    if not condition:
        raise ValueError(error_message)


def test_config_and_data():
    """
    testing data and seeds where same seed give same customers to check in different algorithm with same conditions and data
    also checking that depot in seed take real id's in the data
    checking number of station comparing to giving data
    """
    res = config.validate_config()
    _check(res is None or res is True, "Config validation failed.")

    inst1 = create_problem_instance(config.INSTANCE_RANDOM_SEEDS[0])
    inst1_again = create_problem_instance(config.INSTANCE_RANDOM_SEEDS[0])
    inst2 = create_problem_instance(config.INSTANCE_RANDOM_SEEDS[1])
    ids_1 = [c.customer_id for c in inst1.customers]
    ids_1_again = [c.customer_id for c in inst1_again.customers]
    ids_2 = [c.customer_id for c in inst2.customers]
    _check(ids_1 == ids_1_again, "Same seed did not produce identical customers.")
    _check(ids_1 != ids_2, "Different seeds produced identical customers.")
    _check(len(ids_1) == config.CUSTOMERS_PER_INSTANCE, "Wrong number of customers.")
    _check(len(set(ids_1)) == len(ids_1), "Duplicate customer IDs found.")
    _check(inst1.depot.customer_id == config.DEPOT_CUSTOMER_ID, "Invalid depot ID.")
    _check(math.isclose(inst1.depot.x, 35.0), "Depot X coordinate is not 35.0.")
    _check(math.isclose(inst1.depot.y, 35.0), "Depot Y coordinate is not 35.0.")
    station_ids = [s.station_id for s in inst1.stations]
    _check(
        len(station_ids) == config.EXPECTED_NUMBER_OF_CHARGING_STATIONS,
        "Wrong number of charging stations.",
    )
    _check(len(set(station_ids)) == len(station_ids), "Duplicate station IDs found.")
    for st in inst1.stations:
        _check(
            st.charging_rate in config.CHARGING_RATES.values(),
            f"Invalid charging rate on station {st.station_id}.",
        )


def test_hand_calculated_route():
    """
    testing route and make calculation to make sure it's true and reference if there is an unexpected problem
    """
    depot = Customer(1, 0.0, 0.0, 0.0, 0.0, 1000.0, 0.0)
    cust = Customer(2, 30.0, 0.0, 160.0, 0.0, 1000.0, 10.0)
    station = ChargingStation("CS1", 15.0, 20.0, 2.0, "medium")

    mini_instance = ProblemInstance(
        customers=(cust,),
        depot=depot,
        stations=(station,),
        seed=999,
    )
    refs = ev.RefValues(80.0, 104.0, 39.5)
    res = ev.evaluate_routes(
        [[2]],
        mini_instance,
        refs=refs,
        allow_charging=True,
        record_visits=True,
        count_evaluation=False,
    )
    _check(res.feasible is True, "Hand-calculated route should be feasible.")
    _check(res.num_charges == 1, f"Expected 1 charge, got {res.num_charges}.")
    _check(math.isclose(res.distance, 80.0, rel_tol=1e-6), "Distance mismatch.")
    _check(math.isclose(res.travel_time, 80.0, rel_tol=1e-6), "Travel time mismatch.")
    _check(math.isclose(res.energy, 104.0, rel_tol=1e-6), "Energy mismatch.")
    _check(math.isclose(res.charging_time, 39.5, rel_tol=1e-6), "Charging time mismatch.")
    _check(
        math.isclose(res.battery_degradation, 0.9, rel_tol=1e-6),
        "Battery degradation mismatch.",
    )
    _check(math.isclose(res.cost, 1.0, rel_tol=1e-6), "Normalized cost mismatch.")
    _check(math.isclose(res.fitness, 0.5, rel_tol=1e-6), "Fitness mismatch.")


def test_constraints_and_calibration():
    """
    TESTING GREEDY METHOD, CW AND NN
    """
    any_no_charge_failure = False  # HERE TO CHECK THAT vehicles NEED REALLY THE STATION AND CHARGES END
    for seed in config.INSTANCE_RANDOM_SEEDS:
        inst = create_problem_instance(seed)
        nn_no_charge = baselines.nearest_neighbour(inst, allow_charging=False)  # NO CHARGING TEST
        if not nn_no_charge.feasible:
            any_no_charge_failure = True
        nn_res, greedy_res, refs = baselines.run_baselines(inst)
        cw_res = baselines.clarke_wright_savings(inst, refs=refs, allow_charging=True)
        expected_ids = {c.customer_id for c in inst.customers}
        for res in (nn_res, greedy_res, cw_res):
            """
            RUNNING GREEDY, CW AND NN AND CHECK DEPOT AND CUSTOMERS
            """
            visited = []
            for r in res.routes:
                _check(
                    r.total_demand <= config.VEHICLE_CAPACITY + 1e-9,
                    f"Vehicle exceeded capacity on seed {seed}.",
                )
                visited.extend(r.customers)
            _check(
                len(visited) == len(expected_ids) and set(visited) == expected_ids,
                f"Missing or duplicate customers on seed {seed}.",
            )
        _check(greedy_res.feasible is True, f"Greedy EV infeasible on seed {seed}.")
    _check(
        any_no_charge_failure is True,
        "Calibration error: disabling charging never caused battery failure.",
    )


def test_ga_and_ma_operators():
    """
    TESTING GA AND MA OPERATORS AND COMPARE IT WITH NN REFERENCE (refs)
    """
    inst = create_problem_instance(config.INSTANCE_RANDOM_SEEDS[0])
    _, _, refs = baselines.run_baselines(inst)
    rng = random.Random(42)
    p1 = ev.random_chromosome(inst, rng)
    p2 = ev.random_chromosome(inst, rng)
    _check(ev.validate_chromosome(p1, inst) == [], "Random chromosome p1 invalid.")
    _check(ev.validate_chromosome(p2, inst) == [], "Random chromosome p2 invalid.")
    child = ga.order_crossover(p1, p2, rng)
    _check(ev.validate_chromosome(child, inst) == [], "Crossover child invalid.")
    mutated = ga.mutate(child.copy(), inst, rng)
    _check(ev.validate_chromosome(mutated, inst) == [], "Mutated chromosome invalid.")
    ga_out = ga.run_ga(
        inst,
        seed=100,
        refs=refs,
        params={"population_size": 10, "max_generations": 5},
    )
    _check(
        ev.validate_chromosome(ga_out.best.chromosome, inst) == [],
        "GA best chromosome invalid.",
    )
    improved_ind, stats = local_search.two_opt(
        ga_out.best, inst, refs=refs, rng=rng, max_evals=15
    )
    _check(
        improved_ind.cost <= ga_out.best.cost + 1e-12,
        "2-opt worsened the solution cost.",
    )
    _check(
        improved_ind.result.violations.reserve_events == 0
        and improved_ind.result.violations.unreachable_stops == 0,
        "2-opt accepted a battery-infeasible move.",
    )
    ma_out = local_search.run_ma(
        inst,
        seed=100,
        refs=refs,
        params={"population_size": 10, "max_generations": 3},
        ls_params={"fraction": 0.2, "max_evals_per_individual": 10},
    )
    _check(ma_out.best.result.feasible is True, "MA best solution is not feasible.")


def run_all_tests():
    """
        TESTING ALL OPERATIONS AND CATCHING THE ERROR TO RAISE IT BY LOOPING AND COUNTING ERRORS
        AND PUSH THEM IF >0
    """
    tests = [
        ("Config and Data", test_config_and_data),
        ("Hand-Calculated Route", test_hand_calculated_route),
        ("Constraints and Calibration", test_constraints_and_calibration),
        ("GA and MA Operators", test_ga_and_ma_operators),
    ]
    passed = 0
    failed = 0
    for name, test_func in tests:
        try:
            test_func()
            print(f"[PASS] {name}")
            passed += 1
        except Exception as err:
            print(f"[FAIL] {name} -> {err}")
            failed += 1
    print(f"\nSummary: {passed} passed, {failed} failed.")
    if failed > 0:
        raise RuntimeError(f"{failed} test(s) failed.")


if __name__ == "__main__":
    run_all_tests()