"""
Task 2, part 1: the fleet scheduling problem as a CSP (constraint satisfaction problem).

VARIABLES   one per parcel: the pair (vehicle, time slot) that delivers it.
DOMAIN      all (vehicle, slot) pairs that pass the single-parcel rules (a) and (b) below.
CONSTRAINTS (the table of the report)
  (a) time window : the slot is inside the parcel's window (3 slots wide), and the vehicle can reach it from the depot in time
  (b) special     : cold-chain and fragile parcels only go to vehicles that can carry them
  (c) capacity    : a vehicle delivers at most `capacity` (5) parcels in one slot
  (d) driving time: two parcels of the SAME vehicle must be reachable one after the other. We ask the OEL planner for the exact
                    travel cost between the two places. One slot is SLOT_COST cost units long:
                      - in different slots, the gap (in slots) must be big enough: gap x SLOT_COST >= cost(earlier -> later)
                      - in the same slot the two places must be close: cost(one way or the other) <= CLUSTER_COST
                    (If every pair on a vehicle passes, every chain of its parcels passes too, because exact costs obey the
                    triangle inequality. We tested that in the planner tests.)
  (e) depot       : at most `depot_limit` vehicles may START a trip from the depot in the same slot (instance: charging_bays = 1).
                    A vehicle starts a trip in slot s when it delivers in s but not in s-1 (it must load at the depot first).
  (f) our twist   : PARCEL PRIORITY (twist 3 of the OEL). On one vehicle an urgent parcel is never delivered later than a normal one.
Real-life picture: a school timetable. Parcels = lessons, vehicles = rooms, slots = periods, and the rules are the school's rules.
"""
import hashlib
import math
import random
from dataclasses import dataclass

from ..planner import Planner

SLOT_COST = 150.0          # length of one time slot in OEL cost units (a trip from the depot to a stop costs about 115-180)
CLUSTER_COST = 75.0        # parcels delivered in the same slot by one vehicle must be this close (half a slot: two hops fit in one slot)
URGENT_SHARE, COLD_SHARE, FRAGILE_SHARE = 0.25, 0.15, 0.15


@dataclass
class Parcel:
    pid: int
    cell: tuple
    first_slot: int        # time window = slots first_slot .. first_slot + width - 1
    last_slot: int
    kind: str              # "standard", "cold_chain" or "fragile"
    urgent: bool


def seed_from(cms_ids, salt):
    key = "|".join(sorted(c.strip().upper() for c in cms_ids)) + "|" + salt
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)


class FleetCSP:
    def __init__(self, inst, settings, parcels, planner=None, depot_limit=None):
        self.inst, self.settings, self.parcels = inst, settings, parcels
        self.n = len(parcels)
        self.vehicles = settings["fleet_size"]
        self.capacity = settings["vehicle_capacity"]
        self.slots = settings["horizon_slots"]
        self.caps = settings["vehicle_capabilities"]                      # what every vehicle can carry
        self.depot_limit = depot_limit if depot_limit is not None else settings["charging_bays"]
        planner = planner or Planner(inst)
        self.depot = tuple(inst["start"])
        # exact driving costs from the OEL planner (one-way streets, wind and terrain are inside)
        cells = [p.cell for p in parcels]
        self.C = [[0.0 if a == b else planner.cost(a, b) for b in cells] for a in cells]
        self.D = [planner.cost(self.depot, c) for c in cells]              # depot -> parcel
        # need[i][j] = how many slots later than parcel i must parcel j be (same vehicle) so the vehicle can drive i -> j
        self.need = [[0 if self.C[i][j] <= CLUSTER_COST else max(1, math.ceil(self.C[i][j] / SLOT_COST)) if self.C[i][j] < math.inf else 99
                      for j in range(self.n)] for i in range(self.n)]
        self.domains = [self._domain(p, i) for i, p in enumerate(parcels)]

    # ---------------------------------------------------------------- rules about ONE parcel: (a) and (b)
    def _domain(self, p, i):
        values = []
        for v in range(self.vehicles):
            if p.kind != "standard" and p.kind not in self.caps[v]:        # (b) the vehicle cannot carry this kind of parcel
                continue
            for s in range(p.first_slot, p.last_slot + 1):                 # (a) inside the time window ...
                if self.D[i] <= (s + 1) * SLOT_COST:                       # ... and reachable from the depot by the end of the slot
                    values.append((v, s))
        return values

    # ---------------------------------------------------------------- rules about TWO parcels: (d) and (f)
    def pair_ok(self, i, a, j, b):
        """Can parcel i take value a=(vehicle, slot) while parcel j takes b? (only matters if the vehicle is the same)"""
        if a[0] != b[0]:
            return True
        si, sj = a[1], b[1]
        pi, pj = self.parcels[i], self.parcels[j]
        if pi.urgent != pj.urgent:                                         # (f) urgent parcel never later than a normal one
            urgent_slot, normal_slot = (si, sj) if pi.urgent else (sj, si)
            if urgent_slot > normal_slot:
                return False
        if si == sj:                                                       # (d) same slot: the places must be close together
            return self.need[i][j] == 0 or self.need[j][i] == 0
        if si < sj:                                                        # (d) different slots: enough slots to drive i -> j
            return sj - si >= self.need[i][j]
        return si - sj >= self.need[j][i]

    # ---------------------------------------------------------------- rules about GROUPS: (c) and (e)
    def starts_per_slot(self, assignment):
        """Number of trips starting from the depot in every slot, for the parcels assigned so far."""
        used = set(assignment.values())                                    # the (vehicle, slot) pairs that have a delivery
        starts = [0] * self.slots
        for (v, s) in used:
            if (v, s - 1) not in used:
                starts[s] += 1
        return starts

    def load(self, assignment):
        """How many parcels every (vehicle, slot) carries."""
        count = {}
        for val in assignment.values():
            count[val] = count.get(val, 0) + 1
        return count

    # ---------------------------------------------------------------- the checker (independent of the solvers)
    def violations(self, assignment):
        """Every broken rule of a COMPLETE assignment, as a list of (rule letter, text). Empty list = a valid schedule.
        Written directly from the rules, with no pruning tricks, so it can check the solvers."""
        bad = []
        for i, p in enumerate(self.parcels):
            v, s = assignment[i]
            if not p.first_slot <= s <= p.last_slot or self.D[i] > (s + 1) * SLOT_COST:
                bad.append(("a", f"parcel {i} in slot {s} is outside its window or not reachable in time"))
            if p.kind != "standard" and p.kind not in self.caps[v]:
                bad.append(("b", f"parcel {i} ({p.kind}) on vehicle {v} which cannot carry it"))
        for key, k in self.load(assignment).items():
            if k > self.capacity:
                bad.append(("c", f"vehicle {key[0]} carries {k} parcels in slot {key[1]}"))
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if assignment[i][0] == assignment[j][0] and not self.pair_ok(i, assignment[i], j, assignment[j]):
                    pi, pj = self.parcels[i], self.parcels[j]
                    letter = "f" if (pi.urgent != pj.urgent and
                                     ((assignment[i][1] > assignment[j][1]) if pi.urgent else (assignment[j][1] > assignment[i][1]))) else "d"
                    bad.append((letter, f"parcels {i},{j} on vehicle {assignment[i][0]}, slots {assignment[i][1]},{assignment[j][1]}"))
        for s, k in enumerate(self.starts_per_slot(assignment)):
            if k > self.depot_limit:
                bad.append(("e", f"{k} trips start from the depot in slot {s} (limit {self.depot_limit})"))
        return bad


def make_parcels(inst, settings, cms_ids, n, salt):
    """Random parcels for one day. Places are open cells the vehicles can reach; everything is seeded from the CMS IDs."""
    rng = random.Random(seed_from(cms_ids, salt))
    planner = Planner(inst)
    depot = tuple(inst["start"])
    n_cells = inst["grid_size"]
    free = [(r, c) for r in range(n_cells) for c in range(n_cells)
            if inst["grid"][r][c] >= 0 and planner.cost(depot, (r, c)) < math.inf and (r, c) != depot]
    width, horizon = settings["time_window_width_slots"], settings["horizon_slots"]
    parcels = []
    for i in range(n):
        first = rng.randint(0, horizon - width)
        u = rng.random()
        kind = "cold_chain" if u < COLD_SHARE else ("fragile" if u < COLD_SHARE + FRAGILE_SHARE else "standard")
        parcels.append(Parcel(i, rng.choice(free), first, first + width - 1, kind, rng.random() < URGENT_SHARE))
    return parcels


def make_planted_parcels(inst, settings, cms_ids, n, salt, planner=None, max_tries=30):
    """A STRESS-TEST day that is guaranteed to have at least one valid schedule (a "planted" solution).

    Why: a purely random day with 131 parcels turned out to be IMPOSSIBLE under our rules (backtracking proves it in 0.1 s).
    So we first invent a valid timetable and then create the parcels that fit it, like a teacher who first writes the
    timetable and then hands out the lesson sheets. The solvers do not see the timetable; they must find a valid one themselves.
      * vehicle v starts its day in slot v (so only one trip starts per slot, rule e) and works until the last slot
        (or stops earlier when there are few parcels)
      * every active (vehicle, slot) carries 1 to `capacity` parcels, all near one "hub" place (rule d inside a slot)
      * the hub of the next slot is not far from the hub of this one (rule d between slots)
      * the first two active slots of a vehicle carry the urgent parcels, later slots normal ones (rule f)
      * special parcels only on vehicles that can carry them (rule b); windows are 3 slots wide and contain the planted slot (rule a)
    Returns (parcels, planted_assignment). The planted timetable is checked with the same checker as the solvers' answers.
    """
    planner = planner or Planner(inst)
    depot = tuple(inst["start"])
    size = inst["grid_size"]
    width, horizon = settings["time_window_width_slots"], settings["horizon_slots"]
    vehicles, capacity, caps = settings["fleet_size"], settings["vehicle_capacity"], settings["vehicle_capabilities"]
    free = {(r, c) for r in range(size) for c in range(size) if inst["grid"][r][c] >= 0 and planner.cost(depot, (r, c)) < math.inf}
    for attempt in range(max_tries):
        rng = random.Random(seed_from(cms_ids, f"{salt}|planted|{attempt}"))
        runs = {v: list(range(v, horizon)) for v in range(vehicles)}                         # slots in which vehicle v works
        while sum(len(r) for r in runs.values()) > n:                                         # few parcels: vehicles stop working earlier
            v = rng.choice([w for w in runs if len(runs[w]) > 2])
            runs[v].pop()
        cells_of = {(v, s): None for v in runs for s in runs[v]}                              # active (vehicle, slot) cells
        count = {k: 1 for k in cells_of}                                                      # every active cell gets one parcel ...
        extra = n - sum(count.values())
        while extra > 0:                                                                      # ... and the rest is spread out randomly
            k = rng.choice(list(cells_of))
            if count[k] < capacity:
                count[k] += 1
                extra -= 1
        if extra < 0:
            raise ValueError("too few parcels for the planted timetable")
        parcels, planted, ok = [], {}, True
        for v in range(vehicles):
            hub = None
            for s in runs[v]:
                # ---- choose the hub of this slot: near the depot at the start, then not far from the previous hub
                for _ in range(200):
                    cand = rng.choice(sorted(free))
                    if hub is None:
                        good = planner.cost(depot, cand) <= 120
                    else:
                        good = abs(cand[0] - hub[0]) + abs(cand[1] - hub[1]) <= 8 and planner.cost(hub, cand) <= 85 and planner.cost(cand, hub) <= 85
                    if good:
                        break
                else:
                    ok = False
                    break
                hub = cand
                # ---- the parcels of this slot: places close to the hub (both ways)
                near = [c for c in sorted(free) if abs(c[0] - hub[0]) + abs(c[1] - hub[1]) <= 3]
                rng.shuffle(near)
                chosen = []
                for c in near:
                    if len(chosen) == count[(v, s)]:
                        break
                    if c == depot or c in chosen:
                        continue
                    if planner.cost(c, hub) <= 30 and planner.cost(hub, c) <= 30:
                        chosen.append(c)
                if len(chosen) < count[(v, s)]:
                    ok = False
                    break
                for c in chosen:
                    allowed = ["standard"] + [k for k in ("cold_chain", "fragile") if k in caps[v]]
                    kind = rng.choices(allowed, weights=[1.0 if k == "standard" else 0.3 for k in allowed])[0]
                    first = min(max(s - rng.randint(0, width - 1), 0), horizon - width)
                    pid = len(parcels)
                    parcels.append(Parcel(pid, c, first, first + width - 1, kind, s < v + 2))
                    planted[pid] = (v, s)
            if not ok:
                break
        if not ok:
            continue
        rng.shuffle(order := list(range(len(parcels))))                                      # shuffle so parcel numbers hide the structure
        parcels = [Parcel(new, parcels[old].cell, parcels[old].first_slot, parcels[old].last_slot, parcels[old].kind, parcels[old].urgent)
                   for new, old in enumerate(order)]
        planted = {new: planted[old] for new, old in enumerate(order)}
        csp = FleetCSP(inst, settings, parcels, planner)
        if not csp.violations(planted):
            return parcels, planted
    raise RuntimeError("could not plant a valid timetable")
