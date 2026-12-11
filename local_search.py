from dataclasses import dataclass

import config
import evaluator as ev
import ga
from evaluator import SEPARATOR, NO_STOP

COST_EPS = 1e-12   # a move must improve cost by more than this
DEFAULT_LS_FRACTION = 0.10
DEFAULT_MAX_EVALS_PER_INDIVIDUAL = 30


# 1. Settings (empirically tuned for fair comparison with GA)

def default_ls_params():
    # Original values (fraction=0.25, max_evals=60) burned ~720 LS evals per
    # generation, limiting the MA to 3-5 generations per 3000-eval budget vs
    # GA's 60+. The GA loop was effectively starved. The tuned values below
    # keep MA as "GA + light polish" (classical MA), leaving ~20 generations
    # per 3000 evals — enough evolution to compete fairly with GA.
    # Override per-run: run_ma(ls_params={"fraction": ..., "max_evals_per_individual": ...})
    return {
        "fraction": DEFAULT_LS_FRACTION,
        "max_evals_per_individual": DEFAULT_MAX_EVALS_PER_INDIVIDUAL,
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


def _intra_route_pairs(sequence):
    """2-opt moves: (a, b) both inside the SAME route."""
    return [(a, b)
            for s, e in route_segments(sequence)
            for a in range(s, e - 1)
            for b in range(a + 1, e)]


def _relocate_moves(sequence):
    """Inter-route relocate: (i, cidx, j, pos) = move routes[i][cidx] to routes[j][pos]."""
    routes = ev.split_routes(sequence)
    moves = []
    for i, r_i in enumerate(routes):
        if not r_i:
            continue
        for j, r_j in enumerate(routes):
            if i == j:
                continue
            for cidx in range(len(r_i)):
                for pos in range(len(r_j) + 1):
                    moves.append((i, cidx, j, pos))
    return moves


def _swap_moves(sequence):
    """Inter-route swap: (i, cidx_a, j, cidx_b) = swap two customers between routes."""
    routes = ev.split_routes(sequence)
    moves = []
    for i in range(len(routes)):
        for j in range(i + 1, len(routes)):
            for a in range(len(routes[i])):
                for b in range(len(routes[j])):
                    moves.append((i, a, j, b))
    return moves


def _rebuild_sequence(routes, target_len):
    seq = []
    for k, r in enumerate(routes):
        if k > 0:
            seq.append(SEPARATOR)
        seq.extend(r)
    while len(seq) < target_len:
        seq.append(SEPARATOR)
    return seq[:target_len]


def _clear_route_genes(chromosome, *routes):
    for r in routes:
        for cid in r:
            chromosome.charge_before[cid] = NO_STOP
            chromosome.charge_return[cid] = NO_STOP


def apply_two_opt(chromosome, a, b):
    """Reverse sequence[a..b] inside one route."""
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


def apply_relocate(chromosome, i, cidx, j, pos):
    """Move routes[i][cidx] into routes[j] at position pos."""
    new = chromosome.copy()
    routes = ev.split_routes(new.sequence)
    cid = routes[i].pop(cidx)
    routes[j].insert(pos, cid)
    new.sequence = _rebuild_sequence(routes, len(chromosome.sequence))
    _clear_route_genes(new, routes[i], routes[j])
    return new


def apply_swap(chromosome, i, cidx_a, j, cidx_b):
    """Swap routes[i][cidx_a] with routes[j][cidx_b]."""
    new = chromosome.copy()
    routes = ev.split_routes(new.sequence)
    routes[i][cidx_a], routes[j][cidx_b] = routes[j][cidx_b], routes[i][cidx_a]
    new.sequence = _rebuild_sequence(routes, len(chromosome.sequence))
    _clear_route_genes(new, routes[i], routes[j])
    return new


def _apply_move(chromosome, move):
    kind = move[0]
    if kind == "2opt":
        return apply_two_opt(chromosome, move[1], move[2])
    if kind == "relocate":
        return apply_relocate(chromosome, move[1], move[2], move[3], move[4])
    if kind == "swap":
        return apply_swap(chromosome, move[1], move[2], move[3], move[4])
    raise ValueError(f"Unknown move kind: {kind}")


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
    Variable-neighborhood descent. Tries cheap moves first, escalates:
      1. 2-opt (intra-route reverse)
      2. inter-route relocate (move one customer to another route)
      3. inter-route swap (swap two customers between routes)
    If any phase finds an improvement, restart from phase 1.
    Stops on no improvement or max_evals.
    """
    best = individual
    stats = LSStats(cost_before=individual.cost)

    def try_phase(moves):
        nonlocal best
        if rng is not None:
            rng.shuffle(moves)
        for move in moves:
            if max_evals is not None and stats.evaluations >= max_evals:
                return "budget"
            candidate = _apply_move(best.chromosome, move)
            result = ev.evaluate(candidate, instance, refs=refs, record_visits=False)
            stats.evaluations += 1
            if accept_move(best.result, result):
                best = ga.Individual(result.repaired_chromosome, result)
                stats.improvements += 1
                return "improved"
        return "no_improvement"

    while True:
        # Phase 1: 2-opt
        outcome = try_phase([("2opt", a, b)
                             for a, b in _intra_route_pairs(best.chromosome.sequence)])
        if outcome == "budget":
            stats.cost_after = best.cost
            return best, stats
        if outcome == "improved":
            continue

        # Phase 2: relocate
        outcome = try_phase([("relocate", i, cidx, j, pos)
                             for i, cidx, j, pos in _relocate_moves(best.chromosome.sequence)])
        if outcome == "budget":
            stats.cost_after = best.cost
            return best, stats
        if outcome == "improved":
            continue

        # Phase 3: swap
        outcome = try_phase([("swap", i, a, j, b)
                             for i, a, j, b in _swap_moves(best.chromosome.sequence)])
        if outcome == "budget":
            stats.cost_after = best.cost
            return best, stats
        if outcome == "improved":
            continue

        # No phase found any improvement
        stats.cost_after = best.cost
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
        evals = improvements = 0
        gain = 0.0
        for i in chosen:
            cap = self.per_individual          # None = uncapped
            rem = self.remaining()
            if rem is not None:
                if rem <= 0:
                    break
                cap = rem if cap is None else min(cap, rem)
            new, st = two_opt(offspring[i], instance, refs, rng, cap)
            offspring[i] = new
            evals += st.evaluations
            improvements += st.improvements
            gain += st.cost_before - st.cost_after
        self.log.append({"ls_individuals": len(chosen), "ls_evaluations": evals,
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