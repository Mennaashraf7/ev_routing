from dataclasses import dataclass
import config
import evaluator as ev
import ga
from evaluator import SEPARATOR, NO_STOP

COST_EPS = 1e-12   # a move must improve cost by more than this
DEFAULT_MAX_EVALS_PER_INDIVIDUAL = 60   # implementation choice, see module docstring


# 1. Settings (implementation choices; read from config.py when present)

def default_ls_params():
    return {
        # brief + config.py: 20% of the offspring get local search
        "fraction": config.MA_LOCAL_SEARCH_FRACTION,
        # implementation choice (NOT in the brief): cap on evaluations spent on
        # ONE individual per generation (None = no cap). Overridable via
        # config.MA_LS_MAX_EVALS_PER_INDIVIDUAL or run_ma(ls_params=...).
        "max_evals_per_individual": getattr(config, "MA_LS_MAX_EVALS_PER_INDIVIDUAL",
                                            DEFAULT_MAX_EVALS_PER_INDIVIDUAL),
    }


# 2. 2-opt move generation (intra-route, on Part A of the chromosome)

def route_segments(sequence):
    """(start, end_exclusive) index ranges of every non-empty route in Part A."""
    segments, start = [], None
    for k, gene in enumerate(sequence):
        if gene == SEPARATOR:
            if start is not None:
                segments.append((start, k))
                start = None
        elif start is None:
            start = k
    if start is not None:
        segments.append((start, len(sequence)))
    return segments


def two_opt_moves(sequence):
    """All (a, b), a < b, positions inside the SAME route. The move reverses
    sequence[a..b]. Separators are never moved or crossed, so routes keep
    their members and every customer stays exactly once."""
    return [(a, b)
            for s, e in route_segments(sequence)
            for a in range(s, e - 1)
            for b in range(a + 1, e)]


def apply_two_opt(chromosome, a, b):
    """Return a NEW chromosome with sequence[a..b] reversed.
    Charging genes of every customer in the changed route are cleared
    (NO_STOP) so the decoder rebuilds the charging stops for the new order
    (brief: 'charging stops are rebuilt after the route change')."""
    new = chromosome.copy()
    seq = new.sequence
    s = a
    while s > 0 and seq[s - 1] != SEPARATOR:
        s -= 1
    e = b
    while e < len(seq) and seq[e] != SEPARATOR:
        e += 1
    seq[a:b + 1] = seq[a:b + 1][::-1]
    for cid in seq[s:e]:
        new.charge_before[cid] = NO_STOP
        new.charge_return[cid] = NO_STOP
    return new

# 2.5. Relocate move generation (intra-route and inter-route)

def split_routes(sequence):
    """Return all routes, including empty routes, preserving their order."""
    routes = [[]]
    for gene in sequence:
        if gene == SEPARATOR:
            routes.append([])
        else:
            routes[-1].append(gene)
    return routes


def relocate_moves(sequence):
    """Generate (source_route, source_pos, target_route, insertion_pos).
    The customer is removed first, then inserted at insertion_pos.
    """
    routes = split_routes(sequence)
    moves = []

    for sr, source_route in enumerate(routes):
        for sp in range(len(source_route)):
            for tr, target_route in enumerate(routes):
                target_length = len(target_route) - (1 if sr == tr else 0)

                for tp in range(target_length + 1):
                    if sr == tr and tp == sp:
                        continue
                    moves.append((sr, sp, tr, tp))

    return moves


def apply_relocate(chromosome, sr, sp, tr, tp):
    """Return a NEW chromosome with one customer relocated.
    Charging genes in the affected routes are cleared so they are rebuilt.
    """
    new = chromosome.copy()
    routes = split_routes(new.sequence)

    customer = routes[sr].pop(sp)
    routes[tr].insert(tp, customer)

    affected_customers = set(routes[sr]) | set(routes[tr]) | {customer}
    for cid in affected_customers:
        new.charge_before[cid] = NO_STOP
        new.charge_return[cid] = NO_STOP

    new.sequence = []
    for i, route in enumerate(routes):
        if i > 0:
            new.sequence.append(SEPARATOR)
        new.sequence.extend(route)

    return new


# 3. Acceptance rule

def accept_move(current, candidate):
    """
    current / candidate are evaluator.EvalResult objects.
    Keep a move only if ALL hold (brief section 9):
      1. battery feasibility is checked explicitly: no reserve violation and no
         unreachable charging stop (not just 'a high penalty');
      2. a feasible solution never becomes infeasible;
      3. the full-solution cost strictly improves.
    """
    v = candidate.violations
    if v.reserve_events > 0 or v.unreachable_stops > 0:
        return False
    if current.feasible and not candidate.feasible:
        return False
    return candidate.cost < current.cost - COST_EPS


# 4. 2-opt on one individual (first improvement)

@dataclass
class LSStats:
    evaluations: int = 0
    improvements: int = 0
    cost_before: float = 0.0
    cost_after: float = 0.0


def two_opt(individual, instance, refs=None, rng=None, max_evals=None):
    """
    First-improvement 2-opt. Every candidate is decoded and fully
    re-evaluated with the shared evaluator (charging stops rebuilt, battery /
    time windows / capacity checked). The loop stops when no move improves
    or `max_evals` evaluations were spent. Each candidate counts as one
    fitness evaluation (evaluator counter).
    Returns (new Individual, LSStats); the input individual is not modified.
    """
    best = individual
    stats = LSStats(cost_before=individual.cost)
    improved = True
    while improved:
        improved = False
        moves = two_opt_moves(best.chromosome.sequence)
        if rng is not None:
            rng.shuffle(moves)
        for a, b in moves:
            if max_evals is not None and stats.evaluations >= max_evals:
                stats.cost_after = best.cost
                return best, stats
            candidate = apply_two_opt(best.chromosome, a, b)
            result = ev.evaluate(candidate, instance, refs=refs, record_visits=False)
            stats.evaluations += 1
            if accept_move(best.result, result):
                # store the chromosome with the rebuilt stops written into its genes
                best = ga.Individual(result.repaired_chromosome, result)
                stats.improvements += 1
                improved = True
                break
    stats.cost_after = best.cost
    return best, stats
def relocate(individual, instance, refs=None, rng=None, max_evals=None):
    """First-improvement relocate. Returns (new Individual, LSStats)."""
    best = individual
    stats = LSStats(cost_before=individual.cost)

    improved = True
    while improved:
        improved = False
        moves = relocate_moves(best.chromosome.sequence)
        if rng is not None:
            rng.shuffle(moves)

        for sr, sp, tr, tp in moves:
            if max_evals is not None and stats.evaluations >= max_evals:
                stats.cost_after = best.cost
                return best, stats

            candidate = apply_relocate(best.chromosome, sr, sp, tr, tp)
            result = ev.evaluate(candidate, instance, refs=refs,
                                 record_visits=False)
            stats.evaluations += 1

            if accept_move(best.result, result):
                best = ga.Individual(result.repaired_chromosome, result)
                stats.improvements += 1
                improved = True
                break

    stats.cost_after = best.cost
    return best, stats


def local_search(individual, instance, refs=None, rng=None, max_evals=None):
    """Apply 2-opt followed by relocate using one shared evaluation budget."""
    best, two_opt_stats = two_opt(
        individual, instance, refs, rng, max_evals
    )

    remaining = None
    if max_evals is not None:
        remaining = max(0, max_evals - two_opt_stats.evaluations)

    if remaining == 0:
        return best, two_opt_stats

    best, relocate_stats = relocate(
        best, instance, refs, rng, remaining
    )

    stats = LSStats(
        evaluations=two_opt_stats.evaluations + relocate_stats.evaluations,
        improvements=two_opt_stats.improvements + relocate_stats.improvements,
        cost_before=individual.cost,
        cost_after=best.cost
    )

    return best, stats

# 5. MA local-search phase (offspring_hook for ga.run_ga)

class MemeticPhase:
    """
    Callable with run_ga's hook signature (offspring, instance, rng, refs).
    Picks the best `fraction` of the offspring (lowest cost), applies 2-opt to
    each, and replaces them in the list (in place).
    `max_total_evals` (optional) is the run's total evaluation budget counted
    from the moment this object is created, so local search never overshoots
    an equal-budget comparison.
    """

    def __init__(self, fraction, max_evals_per_individual, max_total_evals=None):
        self.fraction = fraction
        self.per_individual = max_evals_per_individual
        self.max_total = max_total_evals
        self.start = ev.get_evaluation_count()
        self.log = []          # one dict per generation

    def remaining(self):
        if self.max_total is None:
            return None
        return self.max_total - (ev.get_evaluation_count() - self.start)

    def __call__(self, offspring, instance, rng, refs):
        k = max(1, round(self.fraction * len(offspring)))
        chosen = sorted(range(len(offspring)), key=lambda i: offspring[i].cost)[:k]
        evals = improvements = processed = 0
        gain = 0.0
        for i in chosen:
            cap = self.per_individual          # None = uncapped
            rem = self.remaining()
            if rem is not None:
                if rem <= 0:
                    break
                cap = rem if cap is None else min(cap, rem)
            new, st = local_search(offspring[i], instance, refs, rng, cap)
            offspring[i] = new
            processed += 1
            evals += st.evaluations
            improvements += st.improvements
            gain += st.cost_before - st.cost_after
        self.log.append({"ls_individuals": processed, "ls_evaluations": evals,
                         "ls_improvements": improvements, "ls_cost_gain": gain})


# 6. Memetic Algorithm = GA loop + MemeticPhase

def run_ma(instance, seed, refs=None, params=None, initial_chromosomes=None,
           ls_params=None):
    """
    Same signature/return type as ga.run_ga (GAResult), so GA and MA share
    population settings, operators and stopping rules. Same seed -> same
    initial population as run_ga. Extra attributes on the result:
      result.ls_log      per-generation local-search statistics
      result.ls_params   the local-search settings used
    """
    p = ga.default_params()
    p.update(params or {})
    lp = default_ls_params()
    lp.update(ls_params or {})
    phase = MemeticPhase(lp["fraction"], lp["max_evals_per_individual"],
                         p["max_evaluations"])
    result = ga.run_ga(instance, seed, refs=refs, params=p,
                       initial_chromosomes=initial_chromosomes,
                       offspring_hook=phase)
    result.ls_log = phase.log
    result.ls_params = lp
    return result


if __name__ == "__main__":
    import random
    from problem import create_problem_instance

    config.validate_config()
    inst = create_problem_instance(config.INSTANCE_RANDOM_SEEDS[0])
    run_seed = random.SystemRandom().randint(1000, 999999)
    res = run_ma(inst, seed=run_seed)
    r = res.best.result
    print(f"seed={run_seed} gens={res.generations} evals={res.evaluations} time={res.runtime:.1f}s")
    print(f"best cost={r.cost:.4f} feasible={r.feasible} "
          f"T={r.travel_time:.1f} E={r.energy:.1f} C={r.charging_time:.1f} "
          f"violations={r.violations.total}")