import config
import evaluator as ev
def _nearest_node(current_node, candidate_ids, customer_map, instance):
    best_cid = None
    best_score = None
    for cid in candidate_ids:
        dist = instance.distance(current_node, customer_map[cid])
        score = (dist, cid)
        if best_score is None or score < best_score:
            best_score = score
            best_cid = cid
    return best_cid
def _sort_by_distance(current_node, candidate_ids, customer_map, instance):
    # did not use _nearest_node function to avoid big oh(n^2)
    scored = []
    for cid in candidate_ids:
        dist = instance.distance(current_node, customer_map[cid])
        scored.append((dist, cid))
    scored.sort()
    sorted_cids = []
    for dist, cid in scored:
        sorted_cids.append(cid)
    return sorted_cids
def _best_feasible_insertion(route, cid, instance, allow_charging=True):
    best_route = None
    best_dist = None
    for pos in range(len(route) + 1):
        candidate = route[:pos] + [cid] + route[pos:]
        res = ev.check_route(candidate, instance, allow_charging=allow_charging)
        if res.feasible:
            if best_dist is None or res.distance < best_dist:
                best_dist = res.distance
                best_route = candidate
    return best_route, best_dist


def _assign_remaining_customers(routes, unvisited, customer_map, instance):
    if not routes:
        routes.append([])
    while unvisited:
        if routes[-1]:
            cur_node = customer_map[routes[-1][-1]]
        else:
            cur_node = instance.depot
        cid = _nearest_node(cur_node, unvisited, customer_map, instance)
        best_idx = 0
        best_pos = len(routes[0])
        best_score = None
        for idx, route in enumerate(routes):
            for pos in range(len(route) + 1):
                candidate = route[:pos] + [cid] + route[pos:]
                res = ev.check_route(candidate, instance)
                score = (
                    res.late_customers + res.reserve_events + res.unreachable_stops,
                    res.capacity_excess,
                    res.distance,
                )
                if best_score is None or score < best_score:
                    best_score = score
                    best_idx = idx
                    best_pos = pos
        routes[best_idx].insert(best_pos, cid)
        unvisited.remove(cid)

def nearest_neighbour(instance, allow_charging=True, refs=None):
    if refs is None:
        refs = ev.get_references(instance)
    customer_map = instance.customer_by_id
    unvisited = set(customer_map.keys())
    routes = []
    while unvisited and len(routes) < config.MAX_VEHICLES:
        current_route = []
        current_node = instance.depot
        while unvisited:
            nearest_cid = _nearest_node(
                current_node, unvisited, customer_map, instance
            )
            candidate_route = current_route + [nearest_cid]
            if ev.check_route(
                candidate_route, instance, allow_charging=allow_charging
            ).feasible:
                current_route.append(nearest_cid)
                current_node = customer_map[nearest_cid]
                unvisited.remove(nearest_cid)
            else:
                if not current_route:
                    current_route.append(nearest_cid)
                    unvisited.remove(nearest_cid)
                break
        if current_route:
            routes.append(current_route)
    if unvisited:
        _assign_remaining_customers(routes, unvisited, customer_map, instance)
    return ev.evaluate_routes(
        routes,
        instance,
        refs=refs,
        allow_charging=allow_charging,
        record_visits=True,
        count_evaluation=False,
    )
def greedy_ev_routing(instance, refs=None, allow_charging=True):
    if refs is None:
        refs = ev.get_references(instance)
    customer_map = instance.customer_by_id
    ordered_cids = sorted(
        customer_map.keys(),
        key=lambda cid: (
            customer_map[cid].due_date,
            instance.distance(instance.depot, customer_map[cid]),
            cid,
        ),
    )
    unvisited = set(ordered_cids)
    routes = []

    for cid in ordered_cids:
        if cid not in unvisited:
            continue
        best_idx = None
        best_route = None
        best_increase = None

        for idx, route in enumerate(routes):
            old_dist = ev.check_route(
                route, instance, allow_charging=allow_charging
            ).distance
            candidate, new_dist = _best_feasible_insertion(
                route, cid, instance, allow_charging=allow_charging
            )
            if candidate is not None:
                increase = new_dist - old_dist
                if best_increase is None or increase < best_increase:
                    best_increase = increase
                    best_idx = idx
                    best_route = candidate

        if best_idx is not None:
            routes[best_idx] = best_route
            unvisited.remove(cid)
        elif len(routes) < config.MAX_VEHICLES:
            routes.append([cid])
            unvisited.remove(cid)

    if unvisited:
        _assign_remaining_customers(routes, unvisited, customer_map, instance)

    return ev.evaluate_routes(
        routes,
        instance,
        refs=refs,
        allow_charging=allow_charging,
        record_visits=True,
        count_evaluation=False,
    )
def run_baselines(instance):
    nn_raw = nearest_neighbour(instance, allow_charging=True)
    refs = ev.make_references(nn_raw)
    ev.set_references(instance, refs)
    nn_routes = []
    for r in nn_raw.routes:
        nn_routes.append(r.customers)
    nn_res = ev.evaluate_routes(
        nn_routes,
        instance,
        refs=refs,
        allow_charging=True,
        record_visits=True,
        count_evaluation=False,
    )
    greedy_res = greedy_ev_routing(instance, refs=refs, allow_charging=True)
    return nn_res, greedy_res, refs
def to_chromosome(eval_result, instance):
    routes = []
    for r in eval_result.routes:
        routes.append(r.customers)
    return ev.chromosome_from_routes(routes, instance, encode_stops=True)
