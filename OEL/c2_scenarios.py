"""
OEL Part C, Task 2 (part 1): the random scenarios.

make_scenario(cms_ids, k) builds the k-th random scenario: a SMALL random city with the same three twists
(one-way streets, wind drift, parcel priority). It is seeded from the CMS IDs and k, so it is always the same.

Why small cities? On the full 30x30 city IDS and DLS never finish (the plan has 114 moves). In scenarios of about
8x8 to 11x11 cells with 3 stops, all six algorithms can run, so they can be compared fairly with confidence intervals.
Scenarios whose best plan is longer than MAX_MOVES (or shorter than MIN_MOVES) are rejected and a new one is drawn.
"""
import hashlib
import numpy as np
from b2_problem import DeliveryProblem
from b3_heuristics import h_own
from b1_algorithms import solve
from build_instance import reach, WIND_VECTORS, MOVES   # reuse the reachability check from the setup script
from oel_instance import TERRAINS

MIN_MOVES, MAX_MOVES = 10, 20          # accepted length of the best plan
ONE_WAY_FRACTION = 0.15                # same share of one-way streets as in our main city
N_STOPS = 3                            # delivery stops per scenario (1 of them urgent)


def make_scenario(cms_ids, k):
    """Return the instance dictionary of scenario number k (same format as instance.json)."""
    key = "|".join(sorted(c.strip().upper() for c in cms_ids)) + f"|scenario|{k}"
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))
    while True:                                                           # retry until we get a valid scenario
        n = int(rng.integers(8, 12))                                      # city side: 8..11
        costs = sorted(int(x) for x in rng.choice(np.arange(2, 10), 4, replace=False))   # terrain prices (min 2: wind lowers by 1)
        density = float(rng.uniform(0.12, 0.25))                          # share of blocked cells
        grid = rng.choice(4, size=(n, n), p=[0.4, 0.3, 0.2, 0.1])         # terrain types
        grid[rng.random((n, n)) < density] = -1                           # walls
        free = np.argwhere(grid >= 0)
        if len(free) < 1 + N_STOPS:
            continue
        pick = free[rng.choice(len(free), 1 + N_STOPS, replace=False)]
        start, stops = tuple(map(int, pick[0])), [tuple(map(int, p)) for p in pick[1:]]

        edges = []                                                        # street connections between open neighbours
        for r in range(n):
            for c in range(n):
                if grid[r, c] < 0:
                    continue
                if c + 1 < n and grid[r, c + 1] >= 0:
                    edges.append(((r, c), (r, c + 1)))
                if r + 1 < n and grid[r + 1, c] >= 0:
                    edges.append(((r, c), (r + 1, c)))
        make_one_way = rng.random(len(edges)) < ONE_WAY_FRACTION
        flip = rng.random(len(edges)) < 0.5
        one_way, forbidden = [], set()
        for (a, b), mk, fl in zip(edges, make_one_way, flip):
            if mk:
                src, dst = (b, a) if fl else (a, b)
                one_way.append((src, dst))
                forbidden.add((dst, src))
        nodes = [start] + stops
        glist = grid.tolist()
        if not all(all(t in reach(glist, forbidden, s) for t in nodes) for s in nodes):
            continue                                                      # some stop could not reach another: draw again

        wind = str(rng.choice(list(WIND_VECTORS)))                        # random wind direction
        inst = {
            "instance_id": f"scn{k:02d}", "grid_size": n, "terrain_names": TERRAINS,
            "terrain_cost": dict(zip(TERRAINS, costs)), "grid": glist, "start": list(start),
            "delivery_stops": [list(s) for s in stops], "twists": ["one_way_streets", "wind_drift", "parcel_priority"],
            "one_way": [[list(s), list(d)] for s, d in one_way],
            "wind": {"direction": wind, "vector": list(WIND_VECTORS[wind]), "strength": 1},
            "urgent_stops": [int(rng.integers(0, N_STOPS))],              # one random stop is urgent
        }
        P = DeliveryProblem(inst)
        r = solve("A*", P, heuristic=h_own(P), measure_memory=False)      # the best plan, to check the length
        if r.status == "solved" and MIN_MOVES <= r.moves <= MAX_MOVES:
            return inst


def make_scenarios(cms_ids, count=20):
    """The list of the first 'count' scenarios."""
    return [make_scenario(cms_ids, k) for k in range(count)]
