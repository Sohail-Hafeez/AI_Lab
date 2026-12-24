"""
Task 1: evaluation functions (our own work).

Both functions score a position that is not finished yet. Won / lost / drawn positions get their fixed values in game.py.

VEHICLE (maximiser "V") uses six features:
  cost_to_go     OEL travel cost to deliver all remaining stops in order (smaller is better)
  delivered      parcels already delivered (more is better)
  rival_distance grid distance to the rival, capped at 5 (farther is safer)
  rival_blocks   1 if the rival stands on a cheapest path to the next stop (a blocked road is bad)
  time_slack     rounds left minus moves still needed, clamped to [-6, 6] (negative = cannot finish in time)
  mobility       number of moves the vehicle can still make (0 = cornered)
The score is a weighted sum. The weights are tuned in run_task1.py.

RIVAL "blocker" (maximiser "R") wants the vehicle to stay far from its goal. Its function is fixed (given by the rival type):
  + vehicle cost_to_go           the farther the vehicle is from finishing, the better
  - own cost to the vehicle's next stop   (go and sit on the target / on the road to it)
  - own distance to the vehicle  (stay close, ready to catch)
  - parcels delivered by the vehicle
  + rival_blocks                 standing on the vehicle's cheapest path
"""
CAP = 250.0                                           # cost used when a stop cannot be reached
FEATURES = ["cost_to_go", "delivered", "rival_distance", "rival_blocks", "time_slack", "mobility"]
DEFAULT_WEIGHTS = {"cost_to_go": -1.0, "delivered": 60.0, "rival_distance": 6.0,
                   "rival_blocks": -30.0, "time_slack": 3.0, "mobility": 2.0}
RIVAL_WEIGHTS = {"cost_to_go": 1.0, "rival_target": -1.5, "rival_vehicle": -3.0, "delivered": -60.0, "rival_blocks": 30.0}


def _basics(g, s):
    """Numbers both evaluation functions need."""
    vr, vc, rr, rc, mask, left = s
    v, r = (vr, vc), (rr, rc)
    targets = g.targets(mask)
    tour, steps, here = 0.0, 0, v
    for t in targets:                                  # travel v -> first stop -> next stop ...
        stop = g.stops[t]
        tour += g.cost(here, stop)
        steps += g.steps_from(here).get(stop, 99)
        here = stop
    cost_to_go = min(tour, CAP)
    blocks = 0
    if targets and r != v:                             # is the rival on a cheapest path from v to the next stop?
        t0 = g.stops[targets[0]]
        blocks = int(g.cost(v, r) + g.cost(r, t0) <= g.cost(v, t0) + 1e-9)
    return v, r, targets, cost_to_go, steps, blocks, bin(mask).count("1"), left


def vehicle_features(g, s):
    v, r, targets, cost_to_go, steps, blocks, delivered, left = _basics(g, s)
    rival_distance = min(abs(v[0] - r[0]) + abs(v[1] - r[1]), 5)
    slack = max(-6, min(6, left - steps))
    mobility = len(g.legal(s, "V")) - 1                # without 'stay'
    return [cost_to_go, delivered, rival_distance, blocks, slack, mobility]


def make_vehicle_eval(g, weights=None):
    w = [(weights or DEFAULT_WEIGHTS)[f] for f in FEATURES]
    return lambda s: sum(wi * fi for wi, fi in zip(w, vehicle_features(g, s)))


def make_rival_eval(g):
    w = RIVAL_WEIGHTS

    def rival_eval(s):
        v, r, targets, cost_to_go, steps, blocks, delivered, left = _basics(g, s)
        to_target = min(g.cost(r, g.stops[targets[0]]), CAP) if targets else 0.0
        to_vehicle = min(abs(v[0] - r[0]) + abs(v[1] - r[1]), 8)
        return (w["cost_to_go"] * cost_to_go + w["rival_target"] * to_target + w["rival_vehicle"] * to_vehicle
                + w["delivered"] * delivered + w["rival_blocks"] * blocks)
    return rival_eval
