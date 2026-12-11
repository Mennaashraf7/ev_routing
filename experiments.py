import math
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

try:
    from scipy.stats import wilcoxon as scipy_wilcoxon
except ImportError:
    scipy_wilcoxon = None

import config
import evaluator as ev
import baselines
import ga
import local_search
from problem import ProblemInstance, create_problem_instance, load_customers, load_charging_stations


def _ensure_output_dirs():
    config.RESULTS_CSV_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _save_csv(file_path, rows):
    if rows:
        pd.DataFrame(rows).to_csv(file_path, index=False)


def _resolve_base_seed(base_seed=None):
    if base_seed is not None:
        return int(base_seed)
    return random.SystemRandom().randint(1000, 999999)


def _build_run_row(instance_seed, algorithm, run_id, run_seed, eval_result,
                   generations=0, evaluations=0, runtime=0.0):
    row = {
        "instance_seed": instance_seed,
        "algorithm": algorithm,
        "run_id": run_id,
        "run_seed": run_seed,
        "generations": generations,
        "evaluations": evaluations,
        "runtime": runtime,
    }
    row.update(eval_result.to_dict())
    return row


def run_main_experiments(seeds=None, num_runs=None, base_seed=None, ga_params=None,
                         ma_params=None, ls_params=None, eval_budget=6000):
    seeds = seeds or config.INSTANCE_RANDOM_SEEDS
    num_runs = num_runs if num_runs is not None else config.EXPERIMENT_RUNS_PER_INSTANCE
    base = _resolve_base_seed(base_seed)

    g_params = {"max_evaluations": eval_budget}
    if ga_params:
        g_params.update(ga_params)

    m_params = {"max_evaluations": eval_budget}
    if ma_params:
        m_params.update(ma_params)

    raw_rows = []
    convergence_rows = []
    best_solutions = {}

    for inst_seed in seeds:
        inst = create_problem_instance(inst_seed)

        t0 = time.perf_counter()
        nn_res = baselines.nearest_neighbour(inst, allow_charging=True)
        nn_time = time.perf_counter() - t0
        refs = ev.make_references(nn_res)
        ev.set_references(inst, refs)
        nn_res = ev.evaluate_routes(
            [r.customers for r in nn_res.routes],
            inst,
            refs=refs,
            allow_charging=True,
            record_visits=True,
            count_evaluation=False,
        )

        t0 = time.perf_counter()
        greedy_res = baselines.greedy_ev_routing(inst, refs=refs, allow_charging=True)
        greedy_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        cw_res = baselines.clarke_wright_savings(inst, refs=refs, allow_charging=True)
        cw_time = time.perf_counter() - t0

        raw_rows.append(
            _build_run_row(inst_seed, "NN", 0, inst_seed, nn_res, runtime=nn_time)
        )
        raw_rows.append(
            _build_run_row(inst_seed, "Greedy", 0, inst_seed, greedy_res, runtime=greedy_time)
        )
        raw_rows.append(
            _build_run_row(inst_seed, "CW", 0, inst_seed, cw_res, runtime=cw_time)
        )

        seed_chromosomes = [
            baselines.to_chromosome(nn_res, inst),
            baselines.to_chromosome(greedy_res, inst),
            baselines.to_chromosome(cw_res, inst),
        ]

        best_ga_ind = None
        best_ma_ind = None

        for run_idx in range(num_runs):
            run_seed = base + inst_seed * 100 + run_idx

            ga_out = ga.run_ga(
                inst,
                seed=run_seed,
                refs=refs,
                params=g_params,
                initial_chromosomes=seed_chromosomes,
            )
            raw_rows.append(
                _build_run_row(
                    inst_seed,
                    "GA",
                    run_idx + 1,
                    run_seed,
                    ga_out.best.result,
                    generations=ga_out.generations,
                    evaluations=ga_out.evaluations,
                    runtime=ga_out.runtime,
                )
            )
            for h in ga_out.history:
                conv = {
                    "instance_seed": inst_seed,
                    "algorithm": "GA",
                    "run_id": run_idx + 1,
                }
                conv.update(h)
                convergence_rows.append(conv)

            if best_ga_ind is None or (
                not ga_out.best.result.feasible, ga_out.best.cost
            ) < (not best_ga_ind.result.feasible, best_ga_ind.cost):
                best_ga_ind = ga_out.best

            ma_out = local_search.run_ma(
                inst,
                seed=run_seed,
                refs=refs,
                params=m_params,
                initial_chromosomes=seed_chromosomes,
                ls_params=ls_params,
            )
            raw_rows.append(
                _build_run_row(
                    inst_seed,
                    "MA",
                    run_idx + 1,
                    run_seed,
                    ma_out.best.result,
                    generations=ma_out.generations,
                    evaluations=ma_out.evaluations,
                    runtime=ma_out.runtime,
                )
            )
            for h in ma_out.history:
                conv = {
                    "instance_seed": inst_seed,
                    "algorithm": "MA",
                    "run_id": run_idx + 1,
                }
                conv.update(h)
                convergence_rows.append(conv)

            if best_ma_ind is None or (
                not ma_out.best.result.feasible, ma_out.best.cost
            ) < (not best_ma_ind.result.feasible, best_ma_ind.cost):
                best_ma_ind = ma_out.best

        best_ga_res = ev.evaluate(
            best_ga_ind.chromosome,
            inst,
            refs=refs,
            record_visits=True,
            count_evaluation=False,
        )
        best_ma_res = ev.evaluate(
            best_ma_ind.chromosome,
            inst,
            refs=refs,
            record_visits=True,
            count_evaluation=False,
        )

        candidates = [
            ("NN", nn_res),
            ("Greedy", greedy_res),
            ("CW", cw_res),
            ("GA", best_ga_res),
            ("MA", best_ma_res),
        ]
        winner_name, winner_res = min(
            candidates, key=lambda item: (not item[1].feasible, item[1].cost)
        )
        best_solutions[inst_seed] = (inst, winner_res, winner_name)

        print(
            f"[Instance seed={inst_seed}] Done ({num_runs} runs) | "
            f"NN={nn_res.cost:.4f} (feasible={nn_res.feasible}), "
            f"Greedy={greedy_res.cost:.4f} (feasible={greedy_res.feasible}), "
            f"CW={cw_res.cost:.4f} (feasible={cw_res.feasible}), "
            f"GA={best_ga_res.cost:.4f} (feasible={best_ga_res.feasible}), "
            f"MA={best_ma_res.cost:.4f} (feasible={best_ma_res.feasible}) "
            f"--> BEST: {winner_name} ({winner_res.cost:.4f})"
        )

    return raw_rows, convergence_rows, best_solutions


def summarize_results(raw_rows):
    if not raw_rows:
        return []

    df = pd.DataFrame(raw_rows)
    algorithms = ["NN", "Greedy", "CW", "GA", "MA"]
    summary_rows = []

    for algo in algorithms:
        sub = df[df["algorithm"] == algo]
        if sub.empty:
            continue

        n = len(sub)
        summary_rows.append({
            "algorithm": algo,
            "num_runs": n,
            "feasible_rate": float(sub["feasible"].mean()),
            "cost_mean": float(sub["cost"].mean()),
            "cost_std": float(sub["cost"].std()) if n > 1 else 0.0,
            "cost_median": float(sub["cost"].median()),
            "cost_best": float(sub["cost"].min()),
            "distance_mean": float(sub["distance"].mean()),
            "distance_std": float(sub["distance"].std()) if n > 1 else 0.0,
            "travel_time_mean": float(sub["travel_time"].mean()),
            "energy_mean": float(sub["energy"].mean()),
            "energy_std": float(sub["energy"].std()) if n > 1 else 0.0,
            "charging_time_mean": float(sub["charging_time"].mean()),
            "charging_time_std": float(sub["charging_time"].std()) if n > 1 else 0.0,
            "degradation_mean": float(sub["battery_degradation"].mean()),
            "runtime_mean": float(sub["runtime"].mean()),
            "evaluations_mean": float(sub["evaluations"].mean()),
        })

    return summary_rows


def _wilcoxon_test(ga_vals, ma_vals):
    diffs = [m - g for g, m in zip(ga_vals, ma_vals)]
    non_zero = [d for d in diffs if abs(d) > 1e-12]
    if not non_zero:
        return 0.0, 1.0

    if scipy_wilcoxon is not None:
        stat, p_val = scipy_wilcoxon(ga_vals, ma_vals)
        return float(stat), float(p_val)

    ranked = sorted((abs(d), 1 if d > 0 else -1) for d in non_zero)
    n = len(ranked)
    w_pos = 0.0
    w_neg = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and math.isclose(ranked[j][0], ranked[i][0], rel_tol=1e-12):
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if ranked[k][1] > 0:
                w_pos += avg_rank
            else:
                w_neg += avg_rank
        i = j

    w_stat = min(w_pos, w_neg)
    mean_w = n * (n + 1) / 4.0
    std_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if std_w == 0:
        return w_stat, 1.0
    z = (w_stat - mean_w) / std_w
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return w_stat, p_val


def compute_wilcoxon_comparison(raw_rows):
    if not raw_rows:
        return []

    df = pd.DataFrame(raw_rows)
    ga_df = df[df["algorithm"] == "GA"].set_index(["instance_seed", "run_id"])
    ma_df = df[df["algorithm"] == "MA"].set_index(["instance_seed", "run_id"])
    common_idx = ga_df.index.intersection(ma_df.index)

    if common_idx.empty:
        return []

    ga_paired = ga_df.loc[common_idx]
    ma_paired = ma_df.loc[common_idx]

    metrics = ["cost", "fitness", "distance", "energy", "charging_time"]
    wilcoxon_rows = []

    for metric in metrics:
        ga_vals = ga_paired[metric].tolist()
        ma_vals = ma_paired[metric].tolist()
        stat, p_val = _wilcoxon_test(ga_vals, ma_vals)
        wilcoxon_rows.append({
            "metric": metric,
            "paired_runs": len(common_idx),
            "ga_mean": float(ga_paired[metric].mean()),
            "ma_mean": float(ma_paired[metric].mean()),
            "wilcoxon_statistic": stat,
            "p_value": p_val,
            "significant_at_0_05": int(p_val < 0.05),
        })

    return wilcoxon_rows


def run_equal_budget_experiment(seeds=None, num_runs=5, eval_budget=3000, base_seed=None):
    seeds = seeds or config.INSTANCE_RANDOM_SEEDS
    base = _resolve_base_seed(base_seed)
    rows = []

    for inst_seed in seeds:
        inst = create_problem_instance(inst_seed)
        nn_res, greedy_res, refs = baselines.run_baselines(inst)
        cw_res = baselines.clarke_wright_savings(inst, refs=refs, allow_charging=True)
        seed_chromosomes = [
            baselines.to_chromosome(nn_res, inst),
            baselines.to_chromosome(greedy_res, inst),
            baselines.to_chromosome(cw_res, inst),
        ]

        for run_idx in range(num_runs):
            run_seed = base + 5000 + inst_seed * 100 + run_idx

            ga_out = ga.run_ga(
                inst,
                seed=run_seed,
                refs=refs,
                params = {
    "max_generations": 500,
    "max_evaluations": eval_budget,
    "early_stop_generations": 0,
},
                initial_chromosomes=seed_chromosomes,
            )
            rows.append(
                _build_run_row(
                    inst_seed,
                    "GA_EqualBudget",
                    run_idx + 1,
                    run_seed,
                    ga_out.best.result,
                    generations=ga_out.generations,
                    evaluations=ga_out.evaluations,
                    runtime=ga_out.runtime,
                )
            )

            ma_out = local_search.run_ma(
                inst,
                seed=run_seed,
                refs=refs,
                params = {
    "max_generations": 500,
    "max_evaluations": eval_budget,
    "early_stop_generations": 0,
},
                initial_chromosomes=seed_chromosomes,
            )
            rows.append(
                _build_run_row(
                    inst_seed,
                    "MA_EqualBudget",
                    run_idx + 1,
                    run_seed,
                    ma_out.best.result,
                    generations=ma_out.generations,
                    evaluations=ma_out.evaluations,
                    runtime=ma_out.runtime,
                )
            )

    return rows


def run_parameter_study(seed=None, num_runs=5, base_seed=None):
    seed = seed or config.INSTANCE_RANDOM_SEEDS[0]
    base = _resolve_base_seed(base_seed)
    inst = create_problem_instance(seed)
    _, _, refs = baselines.run_baselines(inst)
    rows = []

    configs_to_test = [
        ("pop_size=30", {"population_size": 30}, {}),
        ("pop_size=50", {"population_size": 50}, {}),
        ("pop_size=80", {"population_size": 80}, {}),
        ("mut_prob=0.05", {"mutation_prob": 0.05}, {}),
        ("mut_prob=0.10", {"mutation_prob": 0.10}, {}),
        ("mut_prob=0.25", {"mutation_prob": 0.25}, {}),
        ("ls_frac=0.10", {}, {"fraction": 0.10}),
        ("ls_frac=0.20", {}, {"fraction": 0.20}),
        ("ls_frac=0.40", {}, {"fraction": 0.40}),
    ]

    for label, g_params, l_params in configs_to_test:
        for run_idx in range(num_runs):
            run_seed = base + 7000 + run_idx
            ma_out = local_search.run_ma(
                inst, seed=run_seed, refs=refs, params=g_params, ls_params=l_params
            )
            row = _build_run_row(
                seed,
                f"MA_{label}",
                run_idx + 1,
                run_seed,
                ma_out.best.result,
                generations=ma_out.generations,
                evaluations=ma_out.evaluations,
                runtime=ma_out.runtime,
            )
            rows.append(row)

    return rows


def run_ablation_study(seed=None, num_runs=5, base_seed=None):
    seed = seed or config.INSTANCE_RANDOM_SEEDS[0]
    base = _resolve_base_seed(base_seed)
    inst = create_problem_instance(seed)
    _, _, refs = baselines.run_baselines(inst)
    rows = []

    variants = [
        ("Full_MA", {}, True, True),
        ("No_Elitism", {"elitism_count": 0}, True, True),
        ("No_Charging_Mutation", {}, False, True),
        ("No_Local_Search_GA", {}, True, False),
    ]

    original_mutations = ga.MUTATIONS
    try:
        for name, g_params, use_charge_mut, use_ls in variants:
            if use_charge_mut:
                ga.MUTATIONS = original_mutations
            else:
                ga.MUTATIONS = (
                    ga.mutate_swap,
                    ga.mutate_inversion,
                    ga.mutate_route_boundary,
                )

            for run_idx in range(num_runs):
                run_seed = base + 8000 + run_idx
                if use_ls:
                    out = local_search.run_ma(
                        inst, seed=run_seed, refs=refs, params=g_params
                    )
                else:
                    out = ga.run_ga(inst, seed=run_seed, refs=refs, params=g_params)

                rows.append(
                    _build_run_row(
                        seed,
                        name,
                        run_idx + 1,
                        run_seed,
                        out.best.result,
                        generations=out.generations,
                        evaluations=out.evaluations,
                        runtime=out.runtime,
                    )
                )
    finally:
        ga.MUTATIONS = original_mutations

    return rows


def run_scalability_50_customers(num_runs=5, base_seed=None):
    base = _resolve_base_seed(base_seed)
    depot, all_customers = load_customers()
    all_stations = load_charging_stations()
    rng = random.Random(50)
    selected = sorted(rng.sample(all_customers, 50), key=lambda c: c.customer_id)
    inst_50 = ProblemInstance(
        customers=tuple(selected),
        depot=depot,
        stations=tuple(all_stations),
        seed=50,
    )

    nn_res, greedy_res, refs = baselines.run_baselines(inst_50)
    cw_res = baselines.clarke_wright_savings(inst_50, refs=refs, allow_charging=True)
    seed_chromosomes = [
        baselines.to_chromosome(nn_res, inst_50),
        baselines.to_chromosome(greedy_res, inst_50),
        baselines.to_chromosome(cw_res, inst_50),
    ]
    rows = [
        _build_run_row(50, "NN_50", 0, 50, nn_res),
        _build_run_row(50, "Greedy_50", 0, 50, greedy_res),
        _build_run_row(50, "CW_50", 0, 50, cw_res),
    ]

    for run_idx in range(num_runs):
        run_seed = base + 9000 + run_idx
        ga_out = ga.run_ga(inst_50, seed=run_seed, refs=refs, initial_chromosomes=seed_chromosomes)
        ma_out = local_search.run_ma(inst_50, seed=run_seed, refs=refs, initial_chromosomes=seed_chromosomes)
        rows.append(
            _build_run_row(
                50, "GA_50", run_idx + 1, run_seed, ga_out.best.result,
                generations=ga_out.generations, evaluations=ga_out.evaluations,
                runtime=ga_out.runtime,
            )
        )
        rows.append(
            _build_run_row(
                50, "MA_50", run_idx + 1, run_seed, ma_out.best.result,
                generations=ma_out.generations, evaluations=ma_out.evaluations,
                runtime=ma_out.runtime,
            )
        )

    return rows


def _plot_metric_bar(summary_rows, mean_key, std_key, ylabel, title, filename):
    algos = [r["algorithm"] for r in summary_rows]
    means = [r[mean_key] for r in summary_rows]
    stds = [r[std_key] if std_key else 0.0 for r in summary_rows]
    colors = ["#7f8c8d", "#2980b9", "#8e44ad", "#e67e22", "#27ae60"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(algos, means, yerr=stds, capsize=5, color=colors[:len(algos)], alpha=0.9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, val in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(config.RESULTS_FIGURES_DIR / filename, dpi=200)
    plt.close(fig)


def plot_convergence_curves(convergence_rows):
    if not convergence_rows:
        return

    df = pd.DataFrame(convergence_rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    styles = {
        ("GA", "best_fitness"): ("#e67e22", "-", "GA Best Fitness"),
        ("GA", "avg_fitness"): ("#e67e22", "--", "GA Average Fitness"),
        ("MA", "best_fitness"): ("#27ae60", "-", "MA Best Fitness"),
        ("MA", "avg_fitness"): ("#27ae60", "--", "MA Average Fitness"),
    }

    for (algo, field_name), (color, linestyle, label) in styles.items():
        sub = df[df["algorithm"] == algo]
        if sub.empty:
            continue
        grouped = sub.groupby("generation")[field_name].mean().sort_index()
        ax.plot(grouped.index, grouped.values, color=color, linestyle=linestyle, linewidth=2, label=label)

    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness  1 / (1 + Cost)")
    ax.set_title("GA vs MA Convergence Curves (Mean Across All Runs)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(config.RESULTS_FIGURES_DIR / "convergence_curves.png", dpi=200)
    plt.close(fig)


def plot_route_map(instance, eval_result, filename, algo_name="Best"):
    fig, ax = plt.subplots(figsize=(8, 8))

    coords = {instance.depot.customer_id: (instance.depot.x, instance.depot.y)}
    for c in instance.customers:
        coords[c.customer_id] = (c.x, c.y)
    for s in instance.stations:
        coords[s.station_id] = (s.x, s.y)

    route_colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#17becf",
    ]

    for idx, r in enumerate(eval_result.routes):
        xs = [coords[node][0] for node in r.stops]
        ys = [coords[node][1] for node in r.stops]
        color = route_colors[idx % len(route_colors)]
        ax.plot(
            xs, ys, "-o", color=color, linewidth=1.8, markersize=5,
            label=f"Vehicle {r.vehicle_index + 1} (d={r.distance:.1f})",
        )

    cust_x = [c.x for c in instance.customers]
    cust_y = [c.y for c in instance.customers]
    ax.scatter(cust_x, cust_y, c="#2c3e50", s=45, zorder=4, label="Customers")
    for c in instance.customers:
        ax.annotate(str(c.customer_id), (c.x + 0.6, c.y + 0.6), fontsize=8)

    st_x = [s.x for s in instance.stations]
    st_y = [s.y for s in instance.stations]
    ax.scatter(
        st_x, st_y, c="#27ae60", marker="^", s=120, edgecolors="black",
        zorder=5, label="Charging Stations",
    )
    for s in instance.stations:
        ax.annotate(
            f"{s.station_id}({s.charging_speed[0].upper()})",
            (s.x + 0.6, s.y - 1.4),
            fontsize=8,
            color="#1e8449",
            fontweight="bold",
        )

    ax.scatter(
        [instance.depot.x], [instance.depot.y], c="#c0392b", marker="s",
        s=150, edgecolors="black", zorder=6, label="Depot",
    )

    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.set_title(
        f"Best {algo_name} Routes (Seed {instance.seed}) | "
        f"Cost={eval_result.cost:.4f}, Feasible={eval_result.feasible}"
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(config.RESULTS_FIGURES_DIR / filename, dpi=200)
    plt.close(fig)


def generate_all_plots(summary_rows, convergence_rows, best_solutions):
    _plot_metric_bar(
        summary_rows, "cost_mean", "cost_std",
        "Normalized Total Cost", "Total Cost Comparison",
        "cost_comparison.png",
    )
    _plot_metric_bar(
        summary_rows, "distance_mean", "distance_std",
        "Total Travel Distance", "Travel Distance Comparison",
        "travel_distance_comparison.png",
    )
    _plot_metric_bar(
        summary_rows, "energy_mean", "energy_std",
        "Total Energy Consumed", "Energy Consumption Comparison",
        "energy_consumption_comparison.png",
    )
    _plot_metric_bar(
        summary_rows, "charging_time_mean", "charging_time_std",
        "Total Charging Time", "Charging Time Comparison",
        "charging_time_comparison.png",
    )
    _plot_metric_bar(
        summary_rows, "runtime_mean", None,
        "Execution Time (seconds)", "Execution Time Comparison",
        "execution_time_comparison.png",
    )
    plot_convergence_curves(convergence_rows)

    for inst_seed, (inst, best_eval, winner_name) in best_solutions.items():
        plot_route_map(
            inst, best_eval, f"route_map_seed_{inst_seed}.png", algo_name=winner_name
        )


def run_all_experiments(num_runs=None, base_seed=None, run_equal_budget=True,
                        run_param_study=None, run_ablation=None,
                        run_scalability=None):
    _ensure_output_dirs()
    base = _resolve_base_seed(base_seed)
    print(f"Base Random Seed: {base}")
    num_runs = num_runs if num_runs is not None else config.EXPERIMENT_RUNS_PER_INSTANCE
    run_param_study = (
        config.RUN_PARAMETER_STUDY if run_param_study is None else run_param_study
    )
    run_ablation = (
        config.RUN_ABLATION_STUDY if run_ablation is None else run_ablation
    )
    run_scalability = (
        config.RUN_50_CUSTOMER_SCALABILITY_TEST
        if run_scalability is None
        else run_scalability
    )

    print("=== 1. Running Main Experiments (NN, Greedy, CW, GA, MA) ===")
    raw_rows, convergence_rows, best_solutions = run_main_experiments(
        num_runs=num_runs, base_seed=base
    )
    summary_rows = summarize_results(raw_rows)
    wilcoxon_rows = compute_wilcoxon_comparison(raw_rows)

    if summary_rows:
        print("\n--- Overall Summary Across All 5 Algorithms ---")
        for row in summary_rows:
            print(
                f"{row['algorithm']:<7} | feasible={row['feasible_rate']*100:5.1f}% | "
                f"mean_cost={row['cost_mean']:.4f} | best_cost={row['cost_best']:.4f}"
            )
        overall_best = min(
            summary_rows, key=lambda r: (-r["feasible_rate"], r["cost_mean"])
        )
        print(
            f"--> OVERALL BEST: {overall_best['algorithm']} "
            f"(mean_cost={overall_best['cost_mean']:.4f}, best_cost={overall_best['cost_best']:.4f})\n"
        )

    _save_csv(config.RESULTS_CSV_DIR / "raw_runs.csv", raw_rows)
    _save_csv(config.RESULTS_CSV_DIR / "comparison_table.csv", summary_rows)
    _save_csv(config.RESULTS_CSV_DIR / "wilcoxon_results.csv", wilcoxon_rows)
    _save_csv(config.RESULTS_CSV_DIR / "convergence_history.csv", convergence_rows)

    if run_equal_budget:
        print("=== 2. Running Equal-Budget Comparison (GA vs MA) ===")
        eb_rows = run_equal_budget_experiment(num_runs=min(num_runs, 10), base_seed=base)
        _save_csv(config.RESULTS_CSV_DIR / "equal_budget_comparison.csv", eb_rows)
        if eb_rows:
            eb_df = pd.DataFrame(eb_rows)
            for algo in ("GA_EqualBudget", "MA_EqualBudget"):
                sub = eb_df[eb_df["algorithm"] == algo]
                if not sub.empty:
                    print(
                        f"{algo:<15} | feasible={sub['feasible'].mean()*100:5.1f}% | "
                        f"mean_cost={sub['cost'].mean():.4f} | mean_evals={sub['evaluations'].mean():.1f}"
                    )

    if run_param_study:
        print("=== 3. Running Parameter Study ===")
        param_rows = run_parameter_study(num_runs=min(num_runs, 10), base_seed=base)
        _save_csv(config.RESULTS_CSV_DIR / "parameter_study.csv", param_rows)

    if run_ablation:
        print("=== 4. Running Ablation Study ===")
        ablation_rows = run_ablation_study(num_runs=min(num_runs, 10), base_seed=base)
        _save_csv(config.RESULTS_CSV_DIR / "ablation_study.csv", ablation_rows)

    if run_scalability:
        print("=== 5. Running 50-Customer Scalability Test ===")
        scale_rows = run_scalability_50_customers(num_runs=min(num_runs, 5), base_seed=base)
        _save_csv(config.RESULTS_CSV_DIR / "scalability_50.csv", scale_rows)

    print("=== Generating Figures & Route Maps ===")
    generate_all_plots(summary_rows, convergence_rows, best_solutions)
    print(f"All CSVs saved to: {config.RESULTS_CSV_DIR}")
    print(f"All figures saved to: {config.RESULTS_FIGURES_DIR}")


if __name__ == "__main__":
    run_all_experiments(num_runs=2, run_equal_budget=True)