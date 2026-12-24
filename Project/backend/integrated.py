"""
Task 4, part 1: the INTEGRATED daily simulation (the "control tower") and the comparison of C0 / C1 / C2.

One simulated day:
  1. today's weather / rush hour are drawn; every zone has its own news (roadworks, congestion); the Task 3 network gives P(delay) per zone
  2. parcels of the day (33) are created (same parcels for all three configurations)
  3. C0  OEL planner only : parcels are shared out by simple round-robin (respecting what each vehicle can carry),
                            every vehicle visits its parcels nearest-first with the OEL planner. No time windows, no CSP.
     C1  C0 + CSP         : the Task 2 CSP (min-conflicts) decides vehicle and slot of every parcel, routes follow the schedule.
     C2  C1 + risk costs  : like C1, but routes use the Task 3 risk-aware costs  c * (1 + lambda * P(delay)).
  4. vehicles drive. A leg is DELAYED (takes 1.5x longer) with the true P(delay) of the zone it ends in (same dice for all configurations).
     A rival has ambush cells (more of them in congested zones). A leg that passes an ambush cell is INTERCEPTED (+60 cost units, counted).
  5. three disruptions of the instance happen: slot 4 road closure (vehicle 2's next road is blocked, it re-plans), slot 6 rush parcel
     (vehicle 4 gets an extra urgent parcel), slot 8 rival swarm (vehicle 4 gets extra ambush cells around it).
Measured: on-time delivery rate, total route cost, rival interceptions.
SIMPLIFICATIONS (we say them openly in the report): the disruptions re-plan the routes but the CSP is not solved again; the rival is a set of
ambush cells (the Task 1 game is a separate experiment); delays and ambushes are drawn from the same random numbers for every configuration.
"""
import math
import random

import numpy as np

from .identity import CMS_IDS
from .planner import Planner
from .fleet.model import FleetCSP, make_planted_parcels, Parcel, SLOT_COST, seed_from
from .fleet.solvers import min_conflicts
from .risk.simulator import simulate
from .risk.network import count_tables, build_pgmpy, make_infer
from .risk.zones import zone_news, zone_risks, multiplier_table, zone_of, route_costs

INTERCEPT_PENALTY, DELAY_FACTOR = 60.0, 1.5


def make_world(inst, settings):
    """Things shared by all days: the Bayesian network (Task 3) and the base planner."""
    trips = simulate(5000, seed_from(CMS_IDS, "task3_trips"))
    probs, _ = count_tables(trips)
    return {"infer": make_infer(build_pgmpy(probs)), "inst": inst, "st": settings, "planner": Planner(inst)}


def day_setup(world, day):
    rng = random.Random(seed_from(CMS_IDS, f"day_env{day}"))
    weather = "rain" if rng.random() < 0.3 else "clear"
    rush = "yes" if rng.random() < 0.35 else "no"
    news = zone_news(CMS_IDS + [f"d{day}"])
    risks = zone_risks(world["infer"], news, weather, rush)
    n = world["inst"]["grid_size"]
    parcels, _ = make_planted_parcels(world["inst"], world["st"], CMS_IDS, world["st"]["parcels_per_day"], f"day{day}", world["planner"])
    risky = Planner(world["inst"], multiplier=multiplier_table(risks, n, world["st"]["risk_lambda"]))
    # ambush cells of the rival: more in congested zones (chokepoints)
    free = [(r, c) for r in range(n) for c in range(n) if world["inst"]["grid"][r][c] >= 0]
    amb = set()
    for cell in free:
        p = 0.03 if news[zone_of(cell, n)]["congestion"] == "high" else 0.008
        if rng.random() < p:
            amb.add(cell)
    return {"weather": weather, "rush": rush, "news": news, "risks": risks, "parcels": parcels, "risky": risky, "ambush": amb, "day": day}


def assign_c0(world, parcels):
    """C0: round-robin over the vehicles that can carry the parcel (no time windows)."""
    caps, V = world["st"]["vehicle_capabilities"], world["st"]["fleet_size"]
    plan = {v: [] for v in range(V)}
    nxt = 0
    for p in parcels:
        ok = [v for v in range(V) if p.kind == "standard" or p.kind in caps[v]]
        v = ok[nxt % len(ok)]
        nxt += 1
        plan[v].append(p)
    return plan


def assign_csp(world, parcels, seed):
    csp = FleetCSP(world["inst"], world["st"], parcels, world["planner"])
    status, sol, _ = min_conflicts(csp, seed=seed, max_steps=20000, restarts=5, time_limit=30)
    assert status == "solved", "the CSP found no schedule"
    plan = {v: [] for v in range(world["st"]["fleet_size"])}
    for i, (v, s) in sol.items():
        plan[v].append((s, not parcels[i].urgent, i))
    return {v: [parcels[i] for _, _, i in sorted(items)] for v, items in plan.items()}


def run_day(world, env, config, seed):
    """Play one day for one configuration. Returns on-time rate, total route cost, interceptions."""
    st, inst = world["st"], world["inst"]
    n = inst["grid_size"]
    base = world["planner"]
    router = env["risky"] if config == "C2" else base                # C2 plans with risk-aware prices
    plan = assign_c0(world, env["parcels"]) if config == "C0" else assign_csp(world, env["parcels"], seed)
    dice = random.Random(seed_from(CMS_IDS, f"dice{env['day']}"))      # the same luck for every configuration
    depot = tuple(inst["start"])
    ambush = set(env["ambush"])
    delivered = on_time = hits = 0
    total_cost = 0.0
    closed_done = False
    for v, plist in plan.items():
        here, clock = depot, 0.0
        todo = list(plist)
        if config == "C0":                                           # nearest-first, no schedule
            ordered, cur = [], depot
            while todo:
                nxt = min(todo, key=lambda p: base.cost(cur, p.cell))
                ordered.append(nxt); todo.remove(nxt); cur = nxt.cell
            todo = ordered
        if v == 4:                                                   # disruption: rush parcel for vehicle 4 at slot 6
            rush_cell = dice.choice([c for c in env["ambush"] | {(5, 5)} if inst["grid"][c[0]][c[1]] >= 0] or [(5, 5)])
            rush_p = Parcel(999, rush_cell, 6, 8, "standard", True)
        else:
            rush_p = None
        k = 0
        while k < len(todo) or rush_p is not None:
            if rush_p is not None and clock >= 6 * SLOT_COST:        # the rush parcel is served next, as an urgent parcel
                p, rush_p = rush_p, None
                todo.insert(k, p)
            if k >= len(todo):
                break
            p = todo[k]
            planner_now = router
            if v == 2 and not closed_done and clock >= 4 * SLOT_COST:  # disruption: road closure at slot 4 on vehicle 2's next road
                leg = router.plan(here, [p.cell])
                if leg.feasible and len(leg.cells) > 8:
                    planner_now = Planner(inst, multiplier=None if config != "C2" else np.array(router.inst["cost_multiplier"]),
                                          closed=leg.cells[2:8])
                    closed_done = True
            if v == 4 and clock >= 8 * SLOT_COST and len(ambush) == len(env["ambush"]):   # disruption: rival swarm near vehicle 4
                ambush |= {(min(n - 1, max(0, here[0] + dr)), min(n - 1, max(0, here[1] + dc))) for dr in range(-2, 3) for dc in range(-2, 3)
                           if inst["grid"][min(n - 1, max(0, here[0] + dr))][min(n - 1, max(0, here[1] + dc))] >= 0 and dice.random() < 0.3}
            leg = planner_now.plan(here, [p.cell])
            if not leg.feasible:
                k += 1
                continue
            cost = route_costs(base, leg.cells, leg.actions)           # true price of driving this leg (terrain + wind)
            if dice.random() < env["risks"][zone_of(p.cell, n)]:       # a delay happens with the zone's true probability
                cost *= DELAY_FACTOR
            if any(c in ambush for c in leg.cells[1:]):                # the rival intercepts the vehicle on this leg
                cost += INTERCEPT_PENALTY
                hits += 1
            clock = max(clock + cost, p.first_slot * SLOT_COST)        # arriving early means waiting for the window to open
            total_cost += cost
            delivered += 1
            on_time += clock <= (p.last_slot + 1) * SLOT_COST
            here = p.cell
            k += 1
    return {"on_time": on_time / max(1, delivered), "cost": total_cost, "interceptions": hits, "delivered": delivered}


def mean_ci(xs):
    xs = np.asarray(xs, float)
    return xs.mean(), (1.96 * xs.std(ddof=1) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0)
