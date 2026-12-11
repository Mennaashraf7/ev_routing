import math
import random
import time
from dataclasses import dataclass, field

import config
import evaluator as ev
from baselines import _sort_by_distance
from evaluator import Chromosome, SEPARATOR, NO_STOP


# 1. Individual = chromosome + its cached evaluation

@dataclass
class Individual:
    chromosome: Chromosome
    result: ev.EvalResult

    @property
    def cost(self):
        return self.result.cost

    @property
    def fitness(self):
        return self.result.fitness


def evaluate_individual(chromosome, instance, refs=None):
    result = ev.evaluate(chromosome, instance, refs=refs, record_visits=False)
    # store the chromosome WITH the decoder's repair stops written into its genes,
    # so good charging plans are inherited by the offspring
    return Individual(result.repaired_chromosome, result)


def default_params():
    """GA settings from config.py (override any of them via run_ga(params=...))."""
    return {
        "population_size": config.GA_POPULATION_SIZE,
        "max_generations": config.GA_MAX_GENERATIONS,
        "crossover_prob": config.GA_CROSSOVER_PROBABILITY,
        "mutation_prob": config.GA_MUTATION_PROBABILITY,
        "tournament_size": config.GA_TOURNAMENT_SIZE,
        "elitism_count": config.GA_ELITISM_COUNT,
        "early_stop_generations": config.GA_EARLY_STOP_GENERATIONS,
        # implementation choices (not in config.py). NOTE: the default
        # constructive fraction of 1.0 deviates from the brief ("random
        # chromosomes"); see the module docstring.
        "init_stop_probability": getattr(config, "GA_INIT_STOP_PROBABILITY", 0.1),
        "init_random_fraction": getattr(config, "GA_INIT_RANDOM_FRACTION", 0.5),  # minimum share of random individuals
        "init_nn_share": getattr(config, "GA_INIT_NN_SHARE", 0.5),
        "init_random_mode": getattr(config, "GA_INIT_RANDOM_MODE", "semi"),  # "semi" | "pure"   # share of heuristic part built by randomized NN
        "init_noise": getattr(config, "GA_INIT_NOISE", 60.0),
        "max_evaluations": None,   # optional budget (equal-budget comparison)
    }


# 2. Selection

def tournament_select(population, k, rng):
    """Pick k random individuals, return the one with the best fitness."""
    return max(rng.sample(population, k), key=lambda ind: ind.fitness)


# 3. Order Crossover (OX)

def _tag_separators(sequence):
    """Separators are identical (-1), so give each a unique tag (-1, -2, ...)
    in order of appearance. Then the sequence is a true permutation."""
    tagged, count = [], 0
    for gene in sequence:
        if gene == SEPARATOR:
            count += 1
            tagged.append(-count)
        else:
            tagged.append(gene)
    return tagged


def order_crossover(parent1, parent2, rng):
    """
    OX producing ONE child (call twice with swapped parents for two children).
      1. copy a random slice of parent1 into the child,
      2. fill the remaining slots with parent2's genes in parent2's order,
         starting after the slice (skipping genes already used).
    Customers + separators are both permuted, so the child always has every
    customer once and exactly MAX_VEHICLES-1 separators.
    Charging genes travel with their customer: customers in parent1's slice
    keep parent1's genes, all others take parent2's genes.
    """
    a = _tag_separators(parent1.sequence)
    b = _tag_separators(parent2.sequence)
    n = len(a)
    i, j = sorted(rng.sample(range(n + 1), 2))      # slice a[i:j], non-empty

    child = [None] * n
    child[i:j] = a[i:j]
    used = set(a[i:j])
    free_positions = [(j + k) % n for k in range(n - (j - i))]
    fill = (g for g in (b[(j + k) % n] for k in range(n)) if g not in used)
    for pos, gene in zip(free_positions, fill):
        child[pos] = gene

    sequence = [SEPARATOR if g < 0 else g for g in child]
    from_p1 = {g for g in a[i:j] if g > 0}
    before, ret = {}, {}
    for cid in parent1.charge_before:
        src = parent1 if cid in from_p1 else parent2
        before[cid] = src.charge_before.get(cid, NO_STOP)
        ret[cid] = src.charge_return.get(cid, NO_STOP)
    return Chromosome(sequence, before, ret)


def clear_genes_of_changed_routes(child, *parents):
    """Charging genes belong to a specific route order. If a route of the child
    is not identical (same customers, same order) to a route of one of the
    parents, its planned stops are stale, so they are cleared and the decoder
    rebuilds the charging plan. This avoids carrying useless (costly) stops."""
    kept = {tuple(r) for p in parents for r in p.routes()}
    for route in child.routes():
        if tuple(route) not in kept:
            for cid in route:
                child.charge_before[cid] = NO_STOP
                child.charge_return[cid] = NO_STOP
    return child


# 4. Mutation operators (each keeps the chromosome valid)

def mutate_swap(chrom, instance, rng):
    i, j = rng.sample(range(len(chrom.sequence)), 2)
    chrom.sequence[i], chrom.sequence[j] = chrom.sequence[j], chrom.sequence[i]


def mutate_inversion(chrom, instance, rng):
    i, j = sorted(rng.sample(range(len(chrom.sequence)), 2))
    chrom.sequence[i:j + 1] = reversed(chrom.sequence[i:j + 1])


def mutate_route_boundary(chrom, instance, rng):
    """Move one separator to another position (changes route lengths only)."""
    seq = chrom.sequence
    idx = rng.choice([k for k, g in enumerate(seq) if g == SEPARATOR])
    seq.pop(idx)
    seq.insert(rng.randint(0, len(seq)), SEPARATOR)


def mutate_charging(chrom, instance, rng):
    ev.mutate_charge_gene(chrom, instance, rng)    # evaluator's own operator


def mutate_relocate_near(chrom, instance, rng, k_near=5):
    """Move one customer right before/after one of its k nearest customers
    (usually lands in another, geographically sensible route)."""
    ctx = ev._get_context(instance)
    seq = chrom.sequence
    cid = rng.choice([g for g in seq if g != SEPARATOR])
    near = sorted((c for c in ctx.customers if c != cid),
                  key=lambda c: ctx.dist[(cid, c)])[:k_near]
    target = rng.choice(near)
    seq.remove(cid)
    pos = seq.index(target)
    seq.insert(pos + rng.randint(0, 1), cid)


MUTATIONS = (mutate_swap, mutate_inversion, mutate_charging, mutate_route_boundary,
             mutate_relocate_near)


def mutate(chromosome, instance, rng):
    """Apply ONE randomly chosen mutation operator in place; returns it."""
    rng.choice(MUTATIONS)(chromosome, instance, rng)
    return chromosome


# 5. Population helpers and logging

def _finish_routes(routes, instance):
    """Turn routes into a chromosome (decoder's charging stops are written
    into the genes, so the chromosome contains its own charging plan)."""
    return ev.chromosome_from_routes(routes, instance, encode_stops=True)


def _put_somewhere(routes, cid):
    """No feasible place left: open a new vehicle if allowed, else use the
    shortest route (the GA has to repair it later)."""
    if len(routes) < config.MAX_VEHICLES:
        routes.append([cid])
    else:
        min(routes, key=len).append(cid)


def constructive_first_fit(instance, rng, noise=60.0):
    """Customers sorted by due date + random noise, each goes into the FIRST
    route that stays feasible (capacity, time windows, battery)."""
    cust = {c.customer_id: c for c in instance.customers}
    order = sorted(cust, key=lambda cid: cust[cid].due_date + rng.uniform(0, noise))
    routes = []
    for cid in order:
        for route in routes:
            if ev.check_route(route + [cid], instance).feasible:
                route.append(cid)
                break
        else:
            _put_somewhere(routes, cid)
    return _finish_routes(routes, instance)


def constructive_insertion(instance, rng, noise=60.0):
    """Randomised cheapest insertion: same noisy due-date order, but each
    customer goes to the feasible position (any route) that adds the least
    distance. Gives geographically compact routes."""
    cust = {c.customer_id: c for c in instance.customers}
    order = sorted(cust, key=lambda cid: cust[cid].due_date + rng.uniform(0, noise))
    routes, dists = [], []
    for cid in order:
        best = None                                   # (extra distance, route, pos, new dist)
        for ri, route in enumerate(routes):
            for pos in range(len(route) + 1):
                res = ev.check_route(route[:pos] + [cid] + route[pos:], instance)
                if res.feasible:
                    extra = res.distance - dists[ri]
                    if best is None or extra < best[0]:
                        best = (extra, ri, pos, res.distance)
        if best is not None:
            _, ri, pos, d = best
            routes[ri].insert(pos, cid)
            dists[ri] = d
        else:
            _put_somewhere(routes, cid)
            dists = [ev.check_route(r, instance).distance for r in routes]
    return _finish_routes(routes, instance)


CONSTRUCTIVE = (constructive_first_fit, constructive_insertion)


def constructive_chromosome(instance, rng, noise=60.0):
    """One constructive individual; the method is picked at random so the
    constructive part of the population is diverse."""
    # insertion gives much shorter routes, so it is used 70% of the time
    method = constructive_insertion if rng.random() < 0.7 else constructive_first_fit
    return method(instance, rng, noise)


def randomized_nn(instance, rng, noise=None):
    """Nearest Neighbour with a restricted candidate list: at every step pick
    randomly among the `rcl` nearest FEASIBLE customers (rcl random in 2..5)."""
    rcl = rng.randint(2, 5)
    cust = instance.customer_by_id
    unvisited, routes = set(cust), []
    while unvisited and len(routes) < config.MAX_VEHICLES:
        route, node = [], instance.depot
        while unvisited:
            ranked = _sort_by_distance(node, unvisited, cust, instance)
            feasible = []
            for cid in ranked[:20]:                  # cap the number of checks
                if ev.check_route(route + [cid], instance).feasible:
                    feasible.append(cid)
                    if len(feasible) == rcl:
                        break
            if feasible:
                cid = rng.choice(feasible)
            elif not route:
                cid = ranked[0]                      # same rule as baseline NN
            else:
                break                                # route is full: close it
            route.append(cid)
            node = cust[cid]
            unvisited.remove(cid)
        routes.append(route)
    for cid in sorted(unvisited):                    # leftovers (rare)
        _put_somewhere(routes, cid)
    return _finish_routes(routes, instance)


def semi_random_chromosome(instance, rng):
    """Random but not hopeless: customers are dealt at random into k routes
    (respecting capacity), each route is then sorted by due date, so time
    windows are mostly respected. Pure random chromosomes are almost always
    infeasible and die in generation 1."""
    cust = instance.customer_by_id
    ids = list(cust)
    rng.shuffle(ids)
    cap = config.VEHICLE_CAPACITY
    k_min = max(1, math.ceil(sum(c.demand for c in cust.values()) / cap))
    k = rng.randint(min(k_min, config.MAX_VEHICLES), min(config.MAX_VEHICLES, k_min + 3))
    routes, loads = [[] for _ in range(k)], [0.0] * k
    for cid in ids:
        fits = [i for i in range(k) if loads[i] + cust[cid].demand <= cap]
        i = rng.choice(fits) if fits else min(range(k), key=loads.__getitem__)
        routes[i].append(cid)
        loads[i] += cust[cid].demand
    for r in routes:
        r.sort(key=lambda c: cust[c].due_date)
    return ev.chromosome_from_routes(routes, instance, encode_stops=True)


def init_population(instance, size, rng, refs, stop_probability, initial=None,
                    random_fraction=0.5, nn_share=0.5, noise=60.0,
                    random_mode="semi"):
    """Mix: >= random_fraction random chromosomes; the remaining slots are
    split between randomized-NN and constructive individuals."""
    chromosomes = []
    for chrom in (initial or [])[:size]:
        problems = ev.validate_chromosome(chrom, instance)
        if problems:
            raise ValueError(f"Invalid initial chromosome: {problems}")
        chromosomes.append(chrom.copy())
    n_random = math.ceil(size * random_fraction)
    n_heur = max(0, size - n_random - len(chromosomes))
    n_nn = round(n_heur * nn_share)
    for _ in range(n_nn):
        chromosomes.append(randomized_nn(instance, rng))
    for _ in range(n_heur - n_nn):
        chromosomes.append(constructive_chromosome(instance, rng, noise))
    while len(chromosomes) < size:
        if random_mode == "semi":
            chromosomes.append(semi_random_chromosome(instance, rng))
        else:                                  # "pure" = brief's random chromosome
            chromosomes.append(ev.random_chromosome(instance, rng, stop_probability))
    return [evaluate_individual(c, instance, refs) for c in chromosomes]


def _log(history, generation, population, evals):
    fits = [ind.fitness for ind in population]
    best = max(population, key=lambda ind: ind.fitness)
    history.append({
        "generation": generation,
        "best_fitness": max(fits),
        "avg_fitness": sum(fits) / len(fits),
        "worst_fitness": min(fits),
        "best_cost": best.cost,
        "feasible_count": sum(ind.result.feasible for ind in population),
        "evaluations": evals,
    })


@dataclass
class GAResult:
    best: Individual
    history: list
    generations: int
    evaluations: int
    runtime: float
    seed: int
    params: dict = field(default_factory=dict)


# 6. Main GA loop

def run_ga(instance, seed, refs=None, params=None, initial_chromosomes=None,
           offspring_hook=None):
    """
    Run one GA run. Same seed -> same result.
      refs              RefValues from Nearest Neighbour (None -> evaluator
                        registry -> placeholder (1,1,1))
      params            dict overriding default_params()
      initial_chromosomes  optional seeds for the population
      offspring_hook    optional function(offspring, instance, rng, refs)
                        called on the evaluated offspring list before the next
                        generation is formed (unused by plain GA; reserved so
                        the memetic variant can reuse this loop)
    """
    p = default_params()
    p.update(params or {})
    rng = random.Random(seed)
    start = time.perf_counter()
    evals_start = ev.get_evaluation_count()

    def evals():
        return ev.get_evaluation_count() - evals_start

    population = init_population(instance, p["population_size"], rng, refs,
                                 p["init_stop_probability"], initial_chromosomes,
                                 p["init_random_fraction"], p["init_nn_share"],
                                 p["init_noise"], p["init_random_mode"])
    history = []
    _log(history, 0, population, evals())

    best_cost = min(ind.cost for ind in population)
    stagnant = 0
    generation = 0

    while generation < p["max_generations"]:
        if p["max_evaluations"] is not None and evals() >= p["max_evaluations"]:
            break
        generation += 1

        # elitism: best individuals pass unchanged (already evaluated)
        ranked = sorted(population, key=lambda ind: ind.fitness, reverse=True)
        next_pop = ranked[:p["elitism_count"]]
        offspring = []
        n_offspring = p["population_size"] - len(next_pop)
        if p["max_evaluations"] is not None:
            # never create more offspring than the remaining budget allows
            n_offspring = min(n_offspring, p["max_evaluations"] - evals())

        while len(offspring) < n_offspring:
            p1 = tournament_select(population, p["tournament_size"], rng).chromosome
            p2 = tournament_select(population, p["tournament_size"], rng).chromosome
            if rng.random() < p["crossover_prob"]:
                children = [clear_genes_of_changed_routes(order_crossover(p1, p2, rng), p1, p2),
                            clear_genes_of_changed_routes(order_crossover(p2, p1, rng), p1, p2)]
            else:
                children = [p1.copy(), p2.copy()]
            for child in children:
                if len(offspring) >= n_offspring:
                    break
                if rng.random() < p["mutation_prob"]:
                    before = child.copy()
                    mutate(child, instance, rng)
                    clear_genes_of_changed_routes(child, before)
                offspring.append(evaluate_individual(child, instance, refs))

        if offspring_hook is not None:
            offspring_hook(offspring, instance, rng, refs)

        population = next_pop + offspring
        if len(population) < p["population_size"]:
            # budget-truncated last generation: keep the population size by
            # re-using the best already-evaluated individuals (no evaluations)
            population += ranked[len(next_pop):][:p["population_size"] - len(population)]
        _log(history, generation, population, evals())

        gen_best = min(ind.cost for ind in population)
        if gen_best < best_cost - 1e-12:
            best_cost, stagnant = gen_best, 0
        else:
            stagnant += 1
            # Early stop is a wall-clock saver for unbounded runs. In
            # equal-budget mode (max_evaluations set) it would let GA stop
            # before spending its full budget while MA always spends it all,
            # making the comparison unfair. Disable it when a budget is set.
            if (p["early_stop_generations"]
                    and p["max_evaluations"] is None
                    and stagnant >= p["early_stop_generations"]):
                break

    best = min(population, key=lambda ind: ind.cost)
    return GAResult(best=best, history=history, generations=generation,
                    evaluations=evals(), runtime=time.perf_counter() - start,
                    seed=seed, params=p)


if __name__ == "__main__":
    from problem import create_problem_instance

    config.validate_config()
    inst = create_problem_instance(config.INSTANCE_RANDOM_SEEDS[0])
    run_seed = random.SystemRandom().randint(1000, 999999)
    res = run_ga(inst, seed=run_seed)
    r = res.best.result
<<<<<<< HEAD
    print(f"seed={run_seed} gens={res.generations} evals={res.evaluations} time={res.runtime:.1f}s")
=======
    h0, h1 = res.history[0], res.history[-1]
    print(f"init best cost={h0['best_cost']:.4f} feasible={h0['feasible_count']} | "
          f"final best cost={h1['best_cost']:.4f} feasible={h1['feasible_count']}")
    print(f"gens={res.generations} evals={res.evaluations} time={res.runtime:.1f}s")
>>>>>>> 294c0697dde28d54df8fa0c75367be7e202f9a48
    print(f"best cost={r.cost:.4f} feasible={r.feasible} "
          f"T={r.travel_time:.1f} E={r.energy:.1f} C={r.charging_time:.1f} "
          f"violations={r.violations.total}")