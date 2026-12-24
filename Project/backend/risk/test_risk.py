"""
Task 3 tests. Run from the Project folder:   venv\Scripts\python.exe -m backend.risk.test_risk
"""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np

from ..identity import CMS_IDS, STAMP
from ..planner import Planner, load_instance, load_project_settings
from .simulator import simulate, seed_from, STATES, ORDER
from .network import count_tables, build_pgmpy, make_infer, exact, joint_by_enumeration, PARENTS
from .sampling import sample_days, rejection_answer
from .zones import zone_news, zone_risks, multiplier_table, route_costs


def check(name, ok):
    print(("OK   " if ok else "FAIL ") + name)
    assert ok, name


trips = simulate(5000, seed_from(CMS_IDS, "test_trips"))
check("simulator is repeatable (same seed, same trips)", trips == simulate(5000, seed_from(CMS_IDS, "test_trips")))
check("at least 6 nodes in the network", len(PARENTS) >= 6)
check("both extra causes of the instance are in the network", {"vehicle_condition", "roadworks"} <= set(PARENTS))

probs, counts = count_tables(trips)
check("every table row adds up to 1", all(abs(sum(r) - 1) < 1e-12 for n in ORDER for r in probs[n].values()))
check("counts add up to the number of trips for every node", all(sum(sum(r) for r in counts[n].values()) == len(trips) for n in ORDER))
manual = sum(t["delay"] == "yes" and t["weather"] == "rain" and t["congestion"] == "high" and t["vehicle_condition"] == "good"
             and t["roadworks"] == "no" for t in trips) / sum(t["weather"] == "rain" and t["congestion"] == "high" and
             t["vehicle_condition"] == "good" and t["roadworks"] == "no" for t in trips)
check("a counted table entry equals a hand count", abs(probs["delay"][("rain", "high", "good", "no")][1] - manual) < 1e-12)

model = build_pgmpy(probs)
infer = make_infer(model)
for ev in ({"weather": "rain", "rush_hour": "yes"}, {"delay": "yes"}, {"delay": "yes", "roadworks": "yes"}, {}):
    for target, state in (("delay", "yes"), ("vehicle_condition", "poor"), ("congestion", "high")):
        if target in ev:
            continue
        check(f"pgmpy = brute force for P({target}={state} | {ev})",
              abs(exact(infer, target, state, ev) - joint_by_enumeration(probs, target, state, ev)) < 1e-9)

p0, p1, p2 = (exact(infer, "vehicle_condition", "poor", e) for e in ({}, {"delay": "yes"}, {"delay": "yes", "roadworks": "yes"}))
check("explaining away: poor vehicle  prior < after delay, and falls again after roadworks (but stays above the prior)", p0 < p2 < p1)

days = sample_days(probs, 100000, 1)
est, kept = rejection_answer(days, "delay", "yes", {"weather": "rain", "rush_hour": "yes"})
check("rejection sampling is close to exact with 100,000 samples", abs(est - exact(infer, "delay", "yes", {"weather": "rain", "rush_hour": "yes"})) < 0.02)
check("rejection sampling drops days that disagree with the evidence", 0 < kept < 100000)

inst, settings = load_instance(), load_project_settings()
news = zone_news(CMS_IDS)
risks = zone_risks(infer, news)
mult = multiplier_table(risks, inst["grid_size"], settings["risk_lambda"])
check("all risk multipliers are >= 1 and <= 1 + lambda", mult.min() >= 1 and mult.max() <= 1 + settings["risk_lambda"])
base, risky = Planner(inst), Planner(inst, multiplier=mult)
depot, goal = tuple(inst["start"]), tuple(inst["delivery_stops"][5])
r0, r1 = base.plan(depot, [goal]), risky.plan(depot, [goal])
check("route cost reported by the planner equals our own re-computation (base prices)", abs(route_costs(base, r0.cells, r0.actions) - r0.cost) < 1e-6)
check("route cost reported by the planner equals our own re-computation (risk prices)", abs(route_costs(risky, r1.cells, r1.actions) - r1.cost) < 1e-6)
check("the risk-aware route is never dearer under risk prices than the old route", r1.cost <= route_costs(risky, r0.cells, r0.actions) + 1e-6)
print("\nAll Task 3 checks passed.   " + STAMP)
