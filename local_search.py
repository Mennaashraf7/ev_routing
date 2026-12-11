
from dataclasses import dataclass
import config
import evaluator as ev
import ga
from evaluator import SEPARATOR, NO_STOP

COST_EPS = 1e-12
DEFAULT_MAX_EVALS_PER_INDIVIDUAL = 60


# 1. Settings

def default_ls_params():
    return {
        "fraction": config.MA_LOCAL_SEARCH_FRACTION,
        "max_evals_per_individual": getattr(
            config,
            "MA_LS_MAX_EVALS_PER_INDIVIDUAL",
            DEFAULT_MAX_EVALS_PER_INDIVIDUAL
        ),
    }


# 2. Route and 2-opt move generation

def route_segments(sequence):
    """
    Return (start, end_exclusive) ranges of non-empty routes.

    Empty routes are intentionally ignored because there are no
    customers to optimize within them.
    """
    segments = []
    start = None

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
    """
    Generate all 2-opt moves within individual non-empty routes.
    A move reverses sequence[a:b+1].
    """
    return [
        (a, b)
        for s, e in route_segments(sequence)
        for a in range(s, e - 1)
        for b in range(a + 1, e)
    ]


def apply_two_opt(chromosome, a, b):
    """
    Return a NEW chromosome with sequence[a:b+1] reversed.

    Clear planned charging genes for the affected route so the
    evaluator can rebuild charging stops for the new customer order.
    """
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
    Generate moves that relocate one customer to another position.

    Supports:
      - Relocation within the same non-empty route.
      - Relocation between two non-empty routes.

    A move is (source_index, insertion_index).

    The insertion index represents a gap in the ORIGINAL sequence.
    Inserting at the end of a route means inserting immediately
    before its separator, or at the end of the sequence.
    """
    segments = route_segments(sequence)
    moves = []

    for source_route, (s, e) in enumerate(segments):
        for source in range(s, e):

            for target_route, (ts, te) in enumerate(segments):
                for insertion in range(ts, te + 1):

                    # Skip moves that leave the customer in its
                    # original position.
                    if source_route == target_route:
                        if insertion == source or insertion == source + 1:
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
    """
    Clear planned charging genes for customers in affected routes.
    The evaluator will rebuild charging stops after the route change.
    """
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

    Separators are preserved. The insertion index is adjusted after
    removing the source customer.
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

    # Clear planned charging genes for the affected routes.
    _clear_route_charging_genes(
        new,
        segments,
        {source_route, target_route}
    )

    # Remove the customer.
    customer = seq.pop(source)

    # Removing an earlier position shifts the insertion index left.
    adjusted_insertion = insertion

    if source < insertion:
        adjusted_insertion -= 1

    # Insert the customer at the adjusted position.
    seq.insert(adjusted_insertion, customer)

    return new


# 3. Acceptance rule

def accept_move(current, candidate):
    """
    Accept a move only if:
      1. It introduces no battery reserve violations.
      2. It introduces no unreachable charging stops.
      3. A feasible solution does not become infeasible.
      4. The total solution cost strictly improves.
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

    Every candidate is fully evaluated using the shared evaluator.
    The search stops when no move improves the solution or when
    max_evals is reached.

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
    First-improvement local search using two neighborhoods:
      1. 2-opt
      2. Relocate

    Moves from both neighborhoods are interleaved so neither
    operator consumes the entire evaluation budget first.

    After accepting an improvement, the neighborhoods are regenerated
    using the updated solution.

    Returns (new Individual, LSStats).
    The input individual is not modified.
    """
    best = individual
    stats = LSStats(cost_before=individual.cost)

    improved = True

    while improved:
        improved = False
        sequence = best.chromosome.sequence

        # Generate the two neighborhoods.
        move_groups = [
            [("2opt", move) for move in two_opt_moves(sequence)],
            [("relocate", move) for move in relocate_moves(sequence)],
        ]

        # Randomize move order within each neighborhood.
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

        # Evaluate moves until an improvement is found.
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

                # Keep the evaluator's repaired chromosome.
                best = ga.Individual(
                    result.repaired_chromosome,
                    result
                )

                stats.improvements += 1
                improved = True
                break

    stats.cost_after = best.cost
    return best, stats


# 5. MA local-search phase

class MemeticPhase:
    """
    Callable with run_ga's hook signature:
    (offspring, instance, rng, refs).

    Selects the best fraction of offspring and applies local search
    to each selected individual.

    max_total_evals prevents local search from exceeding the
    run's total evaluation budget.
    """

    def __init__(
        self,
        fraction,
        max_evals_per_individual,
        max_total_evals=None
    ):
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

        if not offspring:
            self.log.append({
                "ls_individuals": 0,
                "ls_evaluations": 0,
                "ls_improvements": 0,
                "ls_cost_gain": 0.0
            })
            return

        k = max(1, round(self.fraction * len(offspring)))

        chosen = sorted(
            range(len(offspring)),
            key=lambda i: offspring[i].cost
        )[:k]

        evals = 0
        improvements = 0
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

            evals += st.evaluations
            improvements += st.improvements
            gain += st.cost_before - st.cost_after
            processed += 1

        self.log.append({
            "ls_individuals": processed,
            "ls_evaluations": evals,
            "ls_improvements": improvements,
            "ls_cost_gain": gain
        })


# 6. Memetic Algorithm

def run_ma(
    instance,
    seed,
    refs=None,
    params=None,
    initial_chromosomes=None,
    ls_params=None
):
    """
    Same signature and return type as ga.run_ga.

    GA and MA share population settings, genetic operators,
    and stopping rules.

    Additional result attributes:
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
    import config
    from problem import create_problem_instance

    config.validate_config()

    inst = create_problem_instance(
        config.INSTANCE_RANDOM_SEEDS[0]
    )

    res = run_ma(
        inst,
        seed=config.ALGORITHM_RUN_BASE_SEED
    )

    r = res.best.result

    print(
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
