"""
OEL Part B, Task 3: heuristics = quick guesses of "how much cost is left?". Greedy and A* use them.

A heuristic must be ADMISSIBLE for A* to give the cheapest plan: it may never guess MORE than the true remaining cost.
Why the two baselines below are admissible:
  - Every parcel is delivered by ENTERING its stop cell, so the rider must travel at least the straight-grid distance
    (Manhattan distance = |row difference| + |column difference|) to each undelivered stop.
  - Every single step costs at least problem.cheapest_step (cheapest terrain minus the wind bonus).
  So  cheapest_step * (number of steps needed at least)  can never be more than the real cost.

Each function below is a FACTORY: give it the problem, it returns a function  h(state) -> number.
"""


def _manhattan(a, b):
    """Grid distance between two cells (rows + columns), ignoring walls and prices."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def h_zero(problem):
    """Always guess 0. Admissible but useless: A* with this behaves exactly like UCS."""
    return lambda state: 0


def h_nearest(problem):
    """Baseline 1: cheapest step x Manhattan distance to the NEAREST undelivered stop.
    Admissible: at least one more stop must still be reached."""
    def h(state):
        r, c, mask = state                                              # unpack the state
        left = [s for i, s in enumerate(problem.stops) if not (mask >> i) & 1]   # stops not yet delivered
        if not left:                                                    # nothing left: we are at the goal
            return 0
        return problem.cheapest_step * min(_manhattan((r, c), s) for s in left)  # distance to the closest one
    return h


def h_farthest(problem):
    """Baseline 2: cheapest step x Manhattan distance to the FARTHEST undelivered stop.
    Admissible: ALL undelivered stops must be reached, including the farthest one."""
    def h(state):
        r, c, mask = state
        left = [s for i, s in enumerate(problem.stops) if not (mask >> i) & 1]
        if not left:
            return 0
        return problem.cheapest_step * max(_manhattan((r, c), s) for s in left)  # distance to the farthest one
    return h


# =============================================================================
# OUR OWN HEURISTIC: "priority-aware tour bound"
# =============================================================================
import heapq                                  # priority queue for the Dijkstra runs below
from b2_problem import ACTIONS                   # the four moves


def _distances_to(P, target):
    """Exact cheapest cost from EVERY cell to the cell 'target', obeying walls, one-way streets, terrain and wind.
    This is Dijkstra run BACKWARDS from the target (we look for the cells that can reach it)."""
    n = P.n
    INF = float("inf")
    dist = [[INF] * n for _ in range(n)]           # cost to reach the target from each cell (unknown = infinity)
    dist[target[0]][target[1]] = 0                 # standing on the target costs nothing
    heap = [(0, target[0], target[1])]
    wr, wc = P.wind_vec
    while heap:
        d, r, c = heapq.heappop(heap)              # cell with the smallest known distance
        if d > dist[r][c]:                         # outdated entry
            continue
        for dr, dc in ACTIONS.values():            # a move (dr, dc) that ARRIVES at (r, c) starts at (r - dr, c - dc)
            pr, pc = r - dr, c - dc
            if not (0 <= pr < n and 0 <= pc < n) or P.blocked[pr][pc]:
                continue                           # start cell outside the city or a wall
            if ((pr, pc), (r, c)) in P.forbidden:
                continue                           # that move is against a one-way arrow
            step = P.cost[r][c] - P.wind_strength * (dr * wr + dc * wc)   # same price rule as problem.step_cost
            if d + step < dist[pr][pc]:            # a cheaper way for (pr, pc) to reach the target
                dist[pr][pc] = d + step
                heapq.heappush(heap, (d + step, pr, pc))
    return dist


def _mst_cost(nodes, w):
    """Cost of the cheapest set of links that joins all 'nodes' (Prim's algorithm). w[i][j] = link price."""
    if len(nodes) <= 1:
        return 0
    joined = {nodes[0]}                            # start the tree with one stop
    total = 0
    while len(joined) < len(nodes):
        best = min((w[a][b], b) for a in joined for b in nodes if b not in joined)   # cheapest link to a new stop
        total += best[0]
        joined.add(best[1])
    return total


def h_own(problem, use_priority=True, use_mst=True):
    """Our heuristic.  h(state) = (exact cost from here to the FIRST group of stops)
                                  + (cheapest links joining each group)  + (cheapest jump from urgent group to normal group)
    use_priority=False : treat all stops as one group (ablation: drop the priority idea)
    use_mst=False      : drop the 'join the stops' term (ablation)"""
    P = problem
    k = P.n_stops
    dist_to = [_distances_to(P, s) for s in P.stops]                       # dist_to[j][r][c] = exact cost from (r,c) to stop j
    D = [[dist_to[j][P.stops[i][0]][P.stops[i][1]] for j in range(k)] for i in range(k)]   # D[i][j] = stop i -> stop j
    w = [[min(D[i][j], D[j][i]) for j in range(k)] for i in range(k)]      # link price must work in both directions (undirected)

    first_group, static = {}, {}                    # both depend only on WHICH stops are still undelivered (the mask)
    for mask in range(1 << k):
        left = [i for i in range(k) if not (mask >> i) & 1]                # undelivered stops
        urgent = [i for i in left if (P.urgent_mask >> i) & 1]
        normal = [i for i in left if not (P.urgent_mask >> i) & 1]
        groups = [g for g in ([urgent, normal] if use_priority else [left]) if g]   # urgent first, then normal
        extra = sum(_mst_cost(g, w) for g in groups) if use_mst else 0     # cheapest links inside each group
        for g1, g2 in zip(groups, groups[1:]):                             # cheapest jump from one group to the next
            extra += min(D[a][b] for a in g1 for b in g2)
        first_group[mask] = groups[0] if groups else []
        static[mask] = extra

    def h(state):
        r, c, mask = state
        first = first_group[mask]
        if not first:                                                      # everything delivered
            return 0
        return min(dist_to[i][r][c] for i in first) + static[mask]         # reach the first group + the fixed extra
    return h


# Names used by the experiment scripts.
HEURISTICS = {
    "zero": h_zero, "nearest": h_nearest, "farthest": h_farthest, "own": h_own,
    "own_no_priority": lambda P: h_own(P, use_priority=False),
    "own_no_mst": lambda P: h_own(P, use_mst=False),
}
