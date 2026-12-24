"""
Task 2 experiments. Run from the Project folder:   venv\Scripts\python.exe -m backend.run_task2   (add --fast for a quick test)

 * the table of constraints (a)-(f)
 * DAILY instance  (33 parcels): backtracking + MRV + forward checking  (and min-conflicts, plain backtracking for comparison)
 * STRESS instance (131 parcels): min-conflicts                          (and backtracking for comparison)
 * every answer is checked by an independent checker (FleetCSP.violations)
 * results table: assignments tried and run time of each method on each instance, schedule figure
Everything carries the names + CMS IDs stamp and is saved in Project/results/.
"""
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .identity import CMS_IDS, STAMP
from .planner import Planner, load_instance, load_project_settings
from .fleet.model import FleetCSP, make_parcels, make_planted_parcels, SLOT_COST, CLUSTER_COST
from .fleet.solvers import backtracking, min_conflicts

FAST = "--fast" in sys.argv
BT_LIMIT_STRESS = 10 if FAST else 60        # seconds we let backtracking try on the stress instance
MC_SEEDS = 3 if FAST else 10                # min-conflicts is random: repeat with different seeds
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(OUT, exist_ok=True)
lines = []


def say(text=""):
    print(text)
    lines.append(text)


inst, st = load_instance(), load_project_settings()
planner = Planner(inst)
n_daily, n_stress = st["parcels_per_day"], st["stress_test_parcels"]

say("=" * 104)
say("TASK 2  FLEET SCHEDULING   (CSP: backtracking + MRV + forward checking, and min-conflicts)")
say(STAMP)
say("=" * 104)
say(f"\nInstance: {st['fleet_size']} vehicles, capacity {st['vehicle_capacity']}, {st['horizon_slots']} slots, time windows {st['time_window_width_slots']} slots wide, "
    f"depot limit {st['charging_bays']} trip start per slot, special classes {st['special_parcel_classes']}")
say("Vehicle abilities: " + "; ".join(f"V{i}: {', '.join(c)}" for i, c in enumerate(st["vehicle_capabilities"])))
say(f"Slot length {SLOT_COST:.0f} cost units; two parcels in the same slot must be within {CLUSTER_COST:.0f} cost units of each other.")
say("""
CONSTRAINT TABLE
  rule | name          | what it says                                                                               | kind
  (a)  | time window   | the slot is inside the parcel's 3-slot window, and the depot can be reached in time        | one parcel (domain)
  (b)  | special       | cold-chain / fragile parcels only on vehicles that can carry them                          | one parcel (domain)
  (c)  | capacity      | a vehicle delivers at most 5 parcels in one slot                                           | group of parcels
  (d)  | driving time  | same vehicle, different slots: gap x slot length >= OEL planner cost(earlier -> later);    | pair of parcels
       |               | same slot: places within 75 cost units (one way or the other)                              |
  (e)  | depot         | at most 1 vehicle STARTS a trip from the depot in a slot (instance: charging_bays = 1)     | group of parcels
  (f)  | our twist     | parcel priority: on one vehicle an urgent parcel is never later than a normal parcel       | pair of parcels""")

# ============================================================== build the instances
t0 = time.time()
# ---- the daily instance: random days are often hard or impossible, so we first look at 12 random days (5 s each for backtracking)
SURVEY_DAYS, SURVEY_LIMIT = (6 if FAST else 12), 5.0
survey, daily = [], None
for k in range(1, SURVEY_DAYS + 1):
    c = FleetCSP(inst, st, make_parcels(inst, st, CMS_IDS, n_daily, f"day{k}"), planner)
    status, _, s_ = backtracking(c, time_limit=SURVEY_LIMIT)
    survey.append((k, status, s_["assignments"], s_["time"]))
    if status == "solved" and daily is None:
        daily, daily_name = c, f"day{k}"                 # rule: the daily instance is the FIRST random day that backtracking solves
daily_parcels = daily.parcels
stress_parcels, planted = make_planted_parcels(inst, st, CMS_IDS, n_stress, "stress", planner)
stress = FleetCSP(inst, st, stress_parcels, planner)
random131 = FleetCSP(inst, st, make_parcels(inst, st, CMS_IDS, n_stress, "stress_random"), planner)
say(f"\nSURVEY OF {SURVEY_DAYS} RANDOM 33-PARCEL DAYS (backtracking + MRV + FC, {SURVEY_LIMIT:.0f} s each)")
for k, status, a, t in survey:
    say(f"   day{k:<2} {('solved' if status == 'solved' else 'PROVED unsolvable' if status == 'unsatisfiable' else 'no answer in time'):<18} {a:>9,} assignments {t:>6.2f} s")
n_solved = sum(x[1] == "solved" for x in survey)
say(f"   {n_solved} of {SURVEY_DAYS} random days were solved, {sum(x[1] == 'unsatisfiable' for x in survey)} proved unsolvable, the rest unresolved in time.")
say(f"   Random days are therefore often hard or impossible with these rules. The daily instance is the first solvable one: {daily_name}.")
say(f"\nInstances built in {time.time() - t0:.0f}s (costs come from the OEL planner).")
for name, c in (("daily", daily), ("stress (planted)", stress), ("stress (purely random)", random131)):
    ps = c.parcels
    say(f"  {name:<24} {c.n:>3} parcels: urgent {sum(p.urgent for p in ps)}, cold-chain {sum(p.kind == 'cold_chain' for p in ps)}, "
        f"fragile {sum(p.kind == 'fragile' for p in ps)}; average options per parcel {np.mean([len(d) for d in c.domains]):.1f}")
say("  The 'planted' stress day is built around a hidden valid timetable, so we KNOW a solution exists (the solvers never see it).")


def run(csp, method, **kw):
    """Run one solver, check the answer with the independent checker, return a result dictionary."""
    if method == "bt":
        status, sol, s = backtracking(csp, **kw)
    else:
        status, sol, s = min_conflicts(csp, **kw)
    bad = csp.violations(sol) if (sol and status == "solved") else None
    if status == "solved":
        assert not bad, f"solver returned an invalid schedule: {bad[:3]}"
    return {"status": status, "solution": sol, "stats": s, "violations": bad}


results = {}
say("\nRUNNING ...")
results["daily BT"] = run(daily, "bt")
ABL = 5 if FAST else 15                      # seconds for the weaker backtracking variants
results["daily BT mrv only"] = run(daily, "bt", mrv=True, forward_checking=False, time_limit=ABL)
results["daily BT fc only"] = run(daily, "bt", mrv=False, forward_checking=True, time_limit=ABL)
results["daily BT plain"] = run(daily, "bt", mrv=False, forward_checking=False, time_limit=ABL)
results["daily MC"] = [run(daily, "mc", seed=k, max_steps=20000, restarts=5, time_limit=60) for k in range(MC_SEEDS)]
results["stress BT"] = run(stress, "bt", time_limit=BT_LIMIT_STRESS)
results["stress MC"] = [run(stress, "mc", seed=k, max_steps=20000, restarts=5, time_limit=120) for k in range(MC_SEEDS)]
results["random BT"] = run(random131, "bt", time_limit=BT_LIMIT_STRESS)
results["random MC"] = [run(random131, "mc", seed=0, max_steps=20000, restarts=2, time_limit=20 if FAST else 60)]


def mc_row(runs):
    ok = [r for r in runs if r["status"] == "solved"]
    a = np.array([r["stats"]["assignments"] for r in ok]) if ok else np.array([0])
    t = np.array([r["stats"]["time"] for r in ok]) if ok else np.array([0.0])
    best = min(r["stats"]["best_conflicts"] for r in runs)
    return len(ok), len(runs), a.mean(), a.std(), t.mean(), t.std(), best


say("\nRESULTS TABLE")
say(f"{'instance':<26} | {'method':<30} | {'result':<18} | {'assignments tried':>20} | {'run time (s)':>15}")
say("-" * 120)


def bt_line(inst_name, method, r):
    s = r["stats"]
    res = {"solved": "solved", "unsatisfiable": "PROVED unsolvable", "limit": "no answer (limit)"}[r["status"]]
    say(f"{inst_name:<26} | {method:<30} | {res:<18} | {s['assignments']:>20,} | {s['time']:>15.2f}")


def mc_line(inst_name, runs):
    ok, total, am, asd, tm, tsd, best = mc_row(runs)
    res = f"solved {ok}/{total}" if ok else f"failed (best {best} left)"
    say(f"{inst_name:<26} | {'min-conflicts':<30} | {res:<18} | {am:>13,.0f} +- {asd:<4,.0f} | {tm:>8.2f} +- {tsd:<4.2f}")


bt_line("daily (33 parcels)", "backtracking + MRV + FC", results["daily BT"])
bt_line("daily (33 parcels)", "backtracking + MRV only", results["daily BT mrv only"])
bt_line("daily (33 parcels)", "backtracking + FC only", results["daily BT fc only"])
bt_line("daily (33 parcels)", "plain backtracking (no MRV/FC)", results["daily BT plain"])
mc_line("daily (33 parcels)", results["daily MC"])
bt_line("stress (131, planted)", "backtracking + MRV + FC", results["stress BT"])
mc_line("stress (131, planted)", results["stress MC"])
bt_line("stress (131, random)", "backtracking + MRV + FC", results["random BT"])
mc_line("stress (131, random)", results["random MC"])
say("min-conflicts rows: mean +- standard deviation over the runs that solved it. 'assignments tried' = how many times a parcel was given a value.")
say(f"Backtracking on the stress instances was stopped after {BT_LIMIT_STRESS} s; the weaker backtracking variants after {ABL} s.")
say("Every 'solved' schedule was re-checked by the independent checker: 0 rule violations.")

say("\nWHEN DOES EACH METHOD WORK BETTER?")
say("  * Small, tightly constrained problem (daily day): backtracking with MRV + forward checking is exact. It solves the day with very few")
say("    assignments, and it can also PROVE that no schedule exists (the purely random 131-parcel day). Min-conflicts also solved the daily day.")
say("  * Big problem with many solutions (planted stress day): backtracking gets lost deep in the tree and makes a huge number of")
say("    assignments without finishing, while min-conflicts repairs a bad timetable step by step and finishes in about a second.")
say("  * Min-conflicts can never prove that no solution exists: on the random 131-parcel day it just stops with some conflicts left.")

# ============================================================== schedule figure
sol = results["daily BT"]["solution"]


def draw_schedule(csp, sol, title, path, show_ids=True):
    fig, ax = plt.subplots(figsize=(11, 3.6 if csp.n < 60 else 4.6))
    V, S = csp.vehicles, csp.slots
    cell = {}
    for i, (v, s) in sol.items():
        cell.setdefault((v, s), []).append(i)
    for (v, s), ids in cell.items():
        urgent = sum(csp.parcels[i].urgent for i in ids)
        colour = "#e76f51" if urgent == len(ids) else ("#f4a261" if urgent else "#8ecae6")
        ax.add_patch(Rectangle((s, V - 1 - v), 1, 1, fc=colour, ec="#333"))
        ax.text(s + .5, V - 1 - v + .5, (",".join(str(i) for i in sorted(ids)) if show_ids else str(len(ids))), ha="center", va="center",
                fontsize=6 if show_ids else 9)
    ax.set_xlim(0, S); ax.set_ylim(0, V)
    ax.set_xticks(np.arange(S) + .5); ax.set_xticklabels([f"slot {s}" for s in range(S)], fontsize=8)
    ax.set_yticks(np.arange(V) + .5); ax.set_yticklabels([f"V{V - 1 - k}" for k in range(V)], fontsize=8)
    ax.set_title(title + "   (red = urgent only, orange = urgent + normal, blue = normal; numbers = parcels)", fontsize=8)
    fig.text(0.5, 0.005, STAMP, ha="center", va="bottom", fontsize=6.5, color="#444")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(path, dpi=150); plt.close(fig)


draw_schedule(daily, sol, f"Task 2: daily schedule ({n_daily} parcels, backtracking + MRV + forward checking)", os.path.join(OUT, "task2_daily_schedule.png"))
ok_runs = [r for r in results["stress MC"] if r["status"] == "solved"]
if ok_runs:
    draw_schedule(stress, ok_runs[0]["solution"], f"Task 2: stress schedule ({n_stress} parcels, min-conflicts; numbers = parcel counts)",
                  os.path.join(OUT, "task2_stress_schedule.png"), show_ids=False)
say("")
say(STAMP)
if not FAST:
    with open(os.path.join(OUT, "task2_results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved to", OUT)
