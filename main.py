import argparse

import config
import evaluator as ev
import baselines
import ga
import local_search
import tests
import experiments
from problem import create_problem_instance


def run_single_demo(seed=1, algo="all", base_seed=None):
    base = experiments._resolve_base_seed(base_seed)
    print(f"Demo Base Seed: {base}")
    inst = create_problem_instance(seed)
    nn_res, greedy_res, refs = baselines.run_baselines(inst)
    cw_res = baselines.clarke_wright_savings(inst, refs=refs, allow_charging=True)
    seed_chromosomes = [
        baselines.to_chromosome(nn_res, inst),
        baselines.to_chromosome(greedy_res, inst),
        baselines.to_chromosome(cw_res, inst),
    ]

    if algo in ("nn", "all"):
        print("\n--- Nearest Neighbour ---")
        print(ev.format_solution(nn_res))

    if algo in ("greedy", "all"):
        print("\n--- Greedy EV Routing ---")
        print(ev.format_solution(greedy_res))

    if algo in ("cw", "all"):
        print("\n--- Clarke-Wright Savings (CW) ---")
        print(ev.format_solution(cw_res))

    if algo in ("ga", "all"):
        print("\n--- Genetic Algorithm (GA) ---")
        ga_out = ga.run_ga(
            inst, seed=base, refs=refs, initial_chromosomes=seed_chromosomes
        )
        ga_eval = ev.evaluate(
            ga_out.best.chromosome,
            inst,
            refs=refs,
            record_visits=True,
            count_evaluation=False,
        )
        print(ev.format_solution(ga_eval))

    if algo in ("ma", "all"):
        print("\n--- Memetic Algorithm (MA) ---")
        ma_out = local_search.run_ma(
            inst, seed=base, refs=refs, initial_chromosomes=seed_chromosomes
        )
        ma_eval = ev.evaluate(
            ma_out.best.chromosome,
            inst,
            refs=refs,
            record_visits=True,
            count_evaluation=False,
        )
        print(ev.format_solution(ma_eval))


def main():
    parser = argparse.ArgumentParser(
        description="EV Fleet Routing and Charging Optimization (Baselines, GA, MA)"
    )
    parser.add_argument(
        "--mode",
        choices=["test", "demo", "experiments"],
        default="experiments",
        help="Execution mode: test, demo, or experiments.",
    )
    parser.add_argument(
        "--algo",
        choices=["nn", "greedy", "cw", "ga", "ma", "all"],
        default="all",
        help="Algorithm to run in demo mode.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.INSTANCE_RANDOM_SEEDS[0],
        choices=list(config.INSTANCE_RANDOM_SEEDS),
        help="Problem instance seed (1..5) for demo mode.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=config.EXPERIMENT_RUNS_PER_INSTANCE,
        help="Number of runs per instance in experiments mode.",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=None,
        help="Optional fixed base random seed for exact reproduction.",
    )
    args = parser.parse_args()

    config.validate_config()

    if args.mode == "test":
        tests.run_all_tests()
    elif args.mode == "demo":
        run_single_demo(seed=args.seed, algo=args.algo, base_seed=args.base_seed)
    elif args.mode == "experiments":
        tests.run_all_tests()
        experiments.run_all_experiments(num_runs=args.runs, base_seed=args.base_seed)


if __name__ == "__main__":
    main()