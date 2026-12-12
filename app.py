"""
Simple Streamlit interface for the EVRP-TW project.
The user only chooses the instance seed. Everything else comes from config.py.

Place this file in the ev_routing/ folder (next to main.py) and run:
    streamlit run app.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import config
import evaluator as ev
import baselines
import ga
import local_search
from problem import create_problem_instance

st.set_page_config(page_title="EV Fleet Routing", layout="wide")

ALGOS = ["NN", "Greedy", "CW", "GA", "MA"]


# ---------------------------------------------------------------
# 1. Running everything for one seed (cached, so each seed runs once)
# ---------------------------------------------------------------
def run_search(algo, inst, refs, seed_chromosomes, run_seed):
    """Run GA or MA with the settings from config.py."""
    if algo == "GA":
        out = ga.run_ga(inst, seed=run_seed, refs=refs,
                        initial_chromosomes=seed_chromosomes)
    else:
        out = local_search.run_ma(inst, seed=run_seed, refs=refs,
                                  initial_chromosomes=seed_chromosomes)
    result = ev.evaluate(out.best.chromosome, inst, refs=refs,
                         record_visits=True, count_evaluation=False)
    return result, out


@st.cache_resource(show_spinner=False)
def run_everything(seed):
    inst = create_problem_instance(seed)
    nn_res, greedy_res, refs = baselines.run_baselines(inst)
    cw_res = baselines.clarke_wright_savings(inst, refs=refs, allow_charging=True)
    seed_chromosomes = [
        baselines.to_chromosome(r, inst) for r in (nn_res, greedy_res, cw_res)
    ]

    results = {"NN": nn_res, "Greedy": greedy_res, "CW": cw_res}
    histories = {}
    run_seed = config.ALGORITHM_RUN_BASE_SEED
    for algo in ("GA", "MA"):
        res, out = run_search(algo, inst, refs, seed_chromosomes, run_seed)
        results[algo] = res
        histories[algo] = pd.Series(
            [h["best_cost"] for h in out.history],
            index=[h["generation"] for h in out.history],
        )
    return inst, results, histories


# ---------------------------------------------------------------
# 2. Tables and plots
# ---------------------------------------------------------------
def summary_table(results):
    rows = []
    for name in ALGOS:
        r = results[name]
        rows.append({
            "Algorithm": name,
            "Feasible": "Yes" if r.feasible else "No",
            "Cost": round(r.cost, 4),
            "vs NN (%)": round((r.cost - 1.0) * 100, 1),
            "Vehicles": r.num_vehicles_used,
            "Distance": round(r.distance, 1),
            "Energy": round(r.energy, 1),
            "Charging time": round(r.charging_time, 1),
            "Charges": r.num_charges,
            "Battery loss": round(r.battery_degradation, 2),
        })
    return pd.DataFrame(rows)


def schedule_table(result):
    rows = []
    for r in result.routes:
        for v in r.visits:
            rows.append({
                "Vehicle": r.vehicle_index + 1,
                "Stop": str(v.node_id),
                "Type": v.node_type,
                "Arrival": round(v.arrival_time, 1),
                "Wait": round(v.wait_time, 1),
                "Departure": round(v.departure_time, 1),
                "Battery in": round(v.battery_on_arrival, 1),
                "Battery out": round(v.battery_on_departure, 1),
                "Charge time": round(v.charge_time, 1),
                "Late by": round(v.late_by, 1),
            })
    return pd.DataFrame(rows)


def route_map(inst, result, title):
    coords = {inst.depot.customer_id: (inst.depot.x, inst.depot.y)}
    for c in inst.customers:
        coords[c.customer_id] = (c.x, c.y)
    for s in inst.stations:
        coords[s.station_id] = (s.x, s.y)

    fig, ax = plt.subplots(figsize=(7, 7))
    for r in result.routes:
        xs = [coords[n][0] for n in r.stops]
        ys = [coords[n][1] for n in r.stops]
        ax.plot(xs, ys, "-", linewidth=1.5, label=f"Vehicle {r.vehicle_index + 1}")

    ax.scatter([c.x for c in inst.customers], [c.y for c in inst.customers],
               c="black", s=25, zorder=3, label="Customer")
    for c in inst.customers:
        ax.annotate(str(c.customer_id), (c.x + 0.6, c.y + 0.6), fontsize=7)
    ax.scatter([s.x for s in inst.stations], [s.y for s in inst.stations],
               marker="^", c="green", s=80, zorder=4, label="Charging station")
    ax.scatter([inst.depot.x], [inst.depot.y], marker="s", c="red", s=90,
               zorder=5, label="Depot")
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------
# 3. Tab 1: results for the chosen seed
# ---------------------------------------------------------------
def tab_run():
    st.subheader("Results for one instance")
    seed = st.selectbox("Instance seed", list(config.INSTANCE_RANDOM_SEEDS))

    st.caption(
        f"Fixed settings (from config.py): population {config.GA_POPULATION_SIZE}, "
        f"up to {config.GA_MAX_GENERATIONS} generations, "
        f"mutation {config.GA_MUTATION_PROBABILITY}, "
        f"crossover {config.GA_CROSSOVER_PROBABILITY}, "
        f"2-opt on {int(config.MA_LOCAL_SEARCH_FRACTION * 100)}% of MA offspring."
    )

    with st.spinner("Running all five algorithms (first time for each seed only)..."):
        inst, results, histories = run_everything(seed)

    st.markdown("**Comparison of the five algorithms**")
    st.dataframe(summary_table(results), hide_index=True)

    best_name, best_res = min(
        results.items(), key=lambda kv: (not kv[1].feasible, kv[1].cost)
    )
    st.write(f"Best solution: **{best_name}** (cost {best_res.cost:.4f}). "
             "Cost is relative to NN, so 1.0 = same as NN and lower is better.")

    st.markdown("**Convergence (best cost per generation)**")
    st.line_chart(pd.DataFrame(histories))

    st.markdown("---")
    st.subheader(f"Best solution in detail: {best_name}")
    left, right = st.columns(2)
    with left:
        st.pyplot(route_map(inst, best_res,
                            f"{best_name} routes | cost {best_res.cost:.4f}"))
    with right:
        st.markdown("**Vehicle schedule**")
        st.dataframe(schedule_table(best_res), hide_index=True, height=520)


# ---------------------------------------------------------------
# 4. Tab 2: saved benchmark results
# ---------------------------------------------------------------
def tab_saved():
    st.subheader("Saved benchmark results")
    st.caption("These files are created by:  python main.py --mode experiments")

    csv_dir = config.RESULTS_CSV_DIR
    table_path = csv_dir / "comparison_table.csv"
    if not table_path.exists():
        st.info("No saved results found yet. Run the experiments first.")
        return

    st.markdown("**Comparison table (all instances and runs)**")
    df = pd.read_csv(table_path)
    cols = ["algorithm", "num_runs", "feasible_rate", "cost_mean", "cost_std",
            "cost_best", "distance_mean", "energy_mean", "charging_time_mean",
            "degradation_mean", "runtime_mean", "evaluations_mean"]
    st.dataframe(df[[c for c in cols if c in df.columns]].round(3), hide_index=True)

    wil_path = csv_dir / "wilcoxon_results.csv"
    if wil_path.exists():
        st.markdown("**GA vs MA: Wilcoxon signed-rank test**")
        st.dataframe(pd.read_csv(wil_path).round(4), hide_index=True)
        st.caption("A p-value below 0.05 means the difference is statistically "
                   "significant. It does not say the difference is large.")

    eb_path = csv_dir / "equal_budget_comparison.csv"
    if eb_path.exists():
        st.markdown("**Equal-budget comparison (GA vs MA)**")
        eb = pd.read_csv(eb_path)
        eb_summary = eb.groupby("algorithm").agg(
            mean_cost=("cost", "mean"),
            mean_evaluations=("evaluations", "mean"),
            feasible_rate=("feasible", "mean"),
        ).reset_index()
        st.dataframe(eb_summary.round(4), hide_index=True)

    fig_dir = config.RESULTS_FIGURES_DIR
    main_figs = [
        ("cost_comparison.png", "Total cost"),
        ("convergence_curves.png", "Convergence (GA vs MA)"),
        ("travel_distance_comparison.png", "Travel distance"),
        ("energy_consumption_comparison.png", "Energy consumption"),
        ("charging_time_comparison.png", "Charging time"),
        ("execution_time_comparison.png", "Execution time"),
    ]
    available = [(f, cap) for f, cap in main_figs if (fig_dir / f).exists()]
    if available:
        st.markdown("**Figures**")
        col_a, col_b = st.columns(2)
        for i, (fname, caption) in enumerate(available):
            with (col_a if i % 2 == 0 else col_b):
                st.image(str(fig_dir / fname), caption=caption)


# ---------------------------------------------------------------
# 5. Page layout
# ---------------------------------------------------------------
st.title("Electric Vehicle Fleet Routing")
st.caption("EVRP-TW with load-dependent energy use and battery degradation. "
           "Compares NN, Greedy, Clarke-Wright, GA and MA.")

tab1, tab2, tab3 = st.tabs(["Results by instance", "Saved results", "About"])

with tab1:
    tab_run()

with tab2:
    tab_saved()

with tab3:
    st.markdown(
        f"""
**Problem:** up to {config.MAX_VEHICLES} electric vehicles (capacity
{config.VEHICLE_CAPACITY}, battery {config.BATTERY_CAPACITY:.0f}) serve
{config.CUSTOMERS_PER_INSTANCE} customers with time windows. Energy use grows
with the cargo carried. Every charge permanently reduces battery capacity.

**Cost:** average of travel time, energy, charging time and vehicles used,
each divided by the Nearest Neighbour (NN) value. NN therefore has cost 1.0
and lower is better. Infeasible solutions get a large penalty.

**Algorithms:**
- **NN:** go to the closest feasible customer, open a new vehicle when stuck.
- **Greedy:** insert customers (by due date) where they add the least distance.
- **CW:** Clarke-Wright savings, merge routes with the biggest savings first.
- **GA:** genetic algorithm starting from the three solutions above.
- **MA:** GA plus 2-opt local search on the best 20% of offspring.
"""
    )