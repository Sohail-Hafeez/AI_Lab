"""
Tests for Step 1: plan() and cost() must reproduce the OEL results and handle changed costs.
Run from the Project folder with:   venv\\Scripts\\python -m backend.test_planner
"""
import time
from .identity import STAMP
from .planner import Planner, load_instance

print(STAMP)
inst = load_instance()
start = tuple(inst["start"])
stops = [tuple(s) for s in inst["delivery_stops"]]
urgent = [stops[i] for i in inst["urgent_stops"]]
pl = Planner(inst)

# 1. plan() reproduces the OEL result: the whole city costs 533 with 114 moves
t0 = time.perf_counter()
r = pl.plan(start, stops, urgent)
dt = time.perf_counter() - t0
assert r.feasible and r.cost == 533 and len(r.actions) == 114, (r.cost, len(r.actions))
assert set(r.order[:2]) == set(urgent), "urgent stops must be delivered first"
print(f"1. plan(depot, 6 stops): cost {r.cost:.0f}, {len(r.actions)} moves, order "
      f"{['S%d' % (stops.index(g) + 1) for g in r.order]}, {r.expanded} nodes, {dt * 1000:.0f} ms: matches the OEL (533): OK")

# 2. cost(a, b)
assert pl.cost(start, start) == 0
single = pl.plan(start, [stops[0]])
assert pl.cost(start, stops[0]) == single.cost, "cost() must equal the cost of plan() for one goal"
print(f"2. cost(depot, S1) = {pl.cost(start, stops[0]):.0f} equals plan(depot, [S1]).cost: OK")
asym = (pl.cost(start, stops[0]), pl.cost(stops[0], start))
print(f"   cost is not symmetric because of one-way streets and wind: depot->S1 {asym[0]:.0f}, S1->depot {asym[1]:.0f}")
assert pl.cost(start, (0, 3)) == float("inf")              # (0, 3) is a wall in our city: must be infinite
print("   cost to a wall cell = infinity: OK")

# 3. triangle inequality: going through a stop is never cheaper than going straight
for a in stops:
    for b in stops:
        assert pl.cost(start, b) <= pl.cost(start, a) + pl.cost(a, b) + 1e-9
print("3. triangle inequality holds for all stop pairs: OK")

# 4. risk-aware costs: a multiplier of 2 on every cell makes the route dearer and cost() follows
n = inst["grid_size"]
doubled = Planner(inst, multiplier=[[2.0] * n for _ in range(n)])
assert doubled.plan(start, [stops[0]]).cost > single.cost
print(f"4. multiplier 2 everywhere: depot->S1 costs {doubled.plan(start, [stops[0]]).cost:.0f} instead of {single.cost:.0f}: OK")

# 5. closed road: closing a cell on the best route changes (or blocks) the route
mid = single.cells[len(single.cells) // 2]
blocked = Planner(inst, closed=[mid])
rb = blocked.plan(start, [stops[0]])
assert (not rb.feasible) or (mid not in rb.cells and rb.cost >= single.cost)
print(f"5. closing cell {mid} on the best route: new cost {rb.cost:.0f} (was {single.cost:.0f}), route avoids the cell: OK")

# 6. route_in_order follows the given order
ro = pl.route_in_order(start, [stops[3], stops[2]])
assert ro.feasible and ro.order == [stops[3], stops[2]]
print(f"6. route_in_order(depot, [S4, S3]): cost {ro.cost:.0f}: OK")

print("All Step 1 checks passed.")
print(STAMP)
