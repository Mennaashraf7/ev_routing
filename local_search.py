
from dataclasses import dataclass
import config
import evaluator as ev
import ga
from evaluator import SEPARATOR, NO_STOP

COST_EPS = 1e-12
DEFAULT_MAX_EVALS_PER_INDIVIDUAL = 60


# 1. Settings (implementation choices; read from config.py when present)

def default_ls_params():
    return {
        "fraction": config.MA_LOCAL_SEARCH_FRACTION,
        "max_evals_per_individual": getattr(
            config,
            "MA_LS_MAX_EVALS_PER_INDIVIDUAL",
            DEFAULT_MAX_EVALS_PER_INDIVIDUAL
        ),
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
    """Generate all 2-opt moves within the same route."""
    return [
        (a, b)
        for s, e in route_segments(sequence)
        for a in range(s, e - 1)
        for b in range(a + 1, e)
    ]


def apply_two_opt(chromosome, a, b):
    """Return a NEW chromosome with sequence[a:b+1] reversed."""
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


# 2.1 Relocate move generation

def relocate_moves(sequence):
    """
    Generate customer relocation moves within and between
    non-empty routes.

    Each move is (source_index, insertion_index).
    The insertion index refers to the original sequence.
    """
    segments = route_segments(sequence)
    moves = []

    for source_route, (s, e) in enumerate(segments):
        for source in range(s, e):

            for target_route, (ts, te) in enumerate(segments):
                for insertion in range(ts, te + 1):

                    # Skip moves that leave the customer
                    # in its original position.
                    if source_route == target_route:
                        if insertion in (source, source + 1):
                            continue

                    moves.append((source, insertion))

    return moves


# 2.2 Helpers for modifying routes

def _route_index_for_gap(segments, gap):
    """Find the non-empty route containing an insertion gap."""
    for route_id, (s, e) in enumerate(segments):
        if s <= gap <= e:
            return route_id

    return None


def _clear_route_charging_genes(chromosome, segments, route_ids):
    """Clear planned charging genes for affected routes."""
    affected_customers = set()

    for route_id in route_ids:
        s, e = segments[route_id]
        affected_customers.update(chromosome.sequence[s:e])

    for cid in affected_customers:
        chromosome.charge_before[cid] = NO_STOP
        chromosome.charge_return[cid] = NO_STOP


# 2.3 Apply relocate moves

def apply_relocate(chromosome, source, insertion):
    """
    Return a NEW chromosome after relocating one customer.

    Separators are preserved. The insertion index is adjusted
    after removing the source customer.
    """
    new = chromosome.copy()
    seq = new.sequence

    segments = route_segments(seq)

    source_route = next(
        (
            i for i, (s, e) in enumerate(segments)
            if s <= source < e
        ),
        None
    )

    target_route = _route_index_for_gap(segments, insertion)

    if source_route is None or target_route is None:
        return new

    # Clear planned charging genes for affected routes.
    _clear_route_charging_genes(
        new,
        segments,
        {source_route, target_route}
    )

    # Remove the customer.
    customer = seq.pop(source)

    # Adjust insertion index after removal.
    adjusted_insertion = insertion

    if source < insertion:
        adjusted_insertion -= 1

    # Insert the customer at the adjusted position.
    seq.insert(adjusted_insertion, customer)

    return new


# 3. Acceptance rule

def accept_move(current, candidate):
    """
    Keep a move only if:
      1. No battery reserve violations.
      2. No unreachable charging stops.
      3. A feasible solution does not become infeasible.
      4. The full-solution cost strictly improves.
    """
    v = candidate.violations

    if v.reserve_events > 0 or v.unreachable_stops > 0:
        return False

    if current.feasible and not candidate.feasible:
        return False

    return candidate.cost < current.cost - COST_EPS


# 4. Local-search statistics

@dataclass
class LSStats:
    evaluations: int = 0
    improvements: int = 0
    cost_before: float = 0.0
    cost_after: float = 0.0


# 4.1 Standalone first-improvement 2-opt

def two_opt(individual, instance, refs=None, rng=None, max_evals=None):
    """
    First-improvement 2-opt.

    Returns (new Individual, LSStats).
    The input individual is not modified.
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

            result = ev.evaluate(
                candidate,
                instance,
                refs=refs,
                record_visits=False
            )

            stats.evaluations += 1

            if accept_move(best.result, result):
                best = ga.Individual(
                    result.repaired_chromosome,
                    result
                )

                stats.improvements += 1
                improved = True
                break

    stats.cost_after = best.cost
    return best, stats


# 4.2 Combined local search: 2-opt + relocate

def local_search(individual, instance, refs=None, rng=None, max_evals=None):
    """
    First-improvement local search using:
      1. 2-opt
      2. Relocate

    The two neighborhoods are interleaved.
    After an accepted improvement, moves are regenerated.

    Returns (new Individual, LSStats).
    The input individual is not modified.
    """
    best = individual
    stats = LSStats(cost_before=individual.cost)

    improved = True

    while improved:
        improved = False
        sequence = best.chromosome.sequence

        # Generate both neighborhoods.
        move_groups = [
            [("2opt", move) for move in two_opt_moves(sequence)],
            [("relocate", move) for move in relocate_moves(sequence)],
        ]

        # Randomize each neighborhood independently.
        if rng is not None:
            for group in move_groups:
                rng.shuffle(group)

        # Interleave the two neighborhoods.
        moves = []

        max_group_size = max(
            (len(group) for group in move_groups),
            default=0
        )

        for i in range(max_group_size):
            for group in move_groups:
                if i < len(group):
                    moves.append(group[i])

        # Evaluate candidates until an improvement is found.
        for move_type, move in moves:

            if max_evals is not None and stats.evaluations >= max_evals:
                stats.cost_after = best.cost
                return best, stats

            if move_type == "2opt":
                candidate = apply_two_opt(best.chromosome, *move)
            else:
                candidate = apply_relocate(best.chromosome, *move)

            result = ev.evaluate(
                candidate,
                instance,
                refs=refs,
                record_visits=False
            )

            stats.evaluations += 1

            if accept_move(best.result, result):

                best = ga.Individual(
                    result.repaired_chromosome,
                    result
                )

                stats.improvements += 1
                improved = True
                break

    stats.cost_after = best.cost
    return best, stats


# 5. MA local-search phase (offspring_hook for ga.run_ga)

class MemeticPhase:
    """
    Callable with run_ga's hook signature:
    (offspring, instance, rng, refs).

    Picks the best fraction of offspring and applies local search
    (2-opt + relocate) to each.

    max_total_evals prevents local search from exceeding the
    run's total evaluation budget.
    """

    def __init__(self, fraction, max_evals_per_individual, max_total_evals=None):
        self.fraction = fraction
        self.per_individual = max_evals_per_individual
        self.max_total = max_total_evals
        self.start = ev.get_evaluation_count()
        self.log = []

    def remaining(self):
        if self.max_total is None:
            return None

        return self.max_total - (
            ev.get_evaluation_count() - self.start
        )

    def __call__(self, offspring, instance, rng, refs):

        k = max(1, round(self.fraction * len(offspring)))

        chosen = sorted(
            range(len(offspring)),
            key=lambda i: offspring[i].cost
        )[:k]

        evals = improvements = 0
        gain = 0.0
        processed = 0

        for i in chosen:

            cap = self.per_individual
            rem = self.remaining()

            if rem is not None:
                if rem <= 0:
                    break

                cap = rem if cap is None else min(cap, rem)

            new, st = local_search(
                offspring[i],
                instance,
                refs,
                rng,
                cap
            )

            offspring[i] = new

            processed += 1
            evals += st.evaluations
            improvements += st.improvements
            gain += st.cost_before - st.cost_after

        self.log.append({
            "ls_individuals": processed,
            "ls_evaluations": evals,
            "ls_improvements": improvements,
            "ls_cost_gain": gain
        })


# 6. Memetic Algorithm = GA loop + MemeticPhase

def run_ma(
    instance,
    seed,
    refs=None,
    params=None,
    initial_chromosomes=None,
    ls_params=None
):
    """
    Same signature/return type as ga.run_ga.

    GA and MA share population settings, operators and stopping rules.

    Extra attributes:
      result.ls_log
      result.ls_params
    """
    p = ga.default_params()
    p.update(params or {})

    lp = default_ls_params()
    lp.update(ls_params or {})

    phase = MemeticPhase(
        lp["fraction"],
        lp["max_evals_per_individual"],
        p["max_evaluations"]
    )

    result = ga.run_ga(
        instance,
        seed,
        refs=refs,
        params=p,
        initial_chromosomes=initial_chromosomes,
        offspring_hook=phase
    )

    result.ls_log = phase.log
    result.ls_params = lp

    return result


if __name__ == "__main__":
    from problem import create_problem_instance

    config.validate_config()

    inst = create_problem_instance(
        config.INSTANCE_RANDOM_SEEDS[0]
    )

    run_seed = config.ALGORITHM_RUN_BASE_SEED

    res = run_ma(
        inst,
        seed=run_seed
    )

    r = res.best.result

    print(
        f"seed={run_seed} "
        f"gens={res.generations} "
        f"evals={res.evaluations} "
        f"time={res.runtime:.1f}s"
    )

    print(
        f"best cost={r.cost:.4f} "
        f"feasible={r.feasible} "
        f"T={r.travel_time:.1f} "
        f"E={r.energy:.1f} "
        f"C={r.charging_time:.1f} "
        f"violations={r.violations.total}"
    )
