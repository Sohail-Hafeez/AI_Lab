"""
Task 3 experiments. Run from the Project folder:   venv\Scripts\python.exe -m backend.run_task3   (add --fast for a quick test)

 1. run the simulator (5,000 trips) and estimate every probability table by COUNTING; draw the graph
 2. exact inference with pgmpy (7 questions, one shows EXPLAINING AWAY) + our own brute-force check
    rejection sampling (written by us) with 1,000 and 100,000 samples against the exact answers
 3. risk-aware planning: cost * (1 + lambda * P(delay)) with lambda from the instance; one route that changes
All outputs carry the names + CMS IDs stamp and are saved in Project/results/.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)      # pgmpy prints a harmless "deprecated" notice on import

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from .identity import CMS_IDS, STAMP
from .planner import Planner, load_instance, load_project_settings
from .risk.simulator import simulate, seed_from, STATES, ORDER
from .risk.network import PARENTS, count_tables, build_pgmpy, make_infer, exact, joint_by_enumeration
from .risk.sampling import sample_days, rejection_answer
from .risk.zones import (zone_news, zone_risks, multiplier_table, route_costs, exposure, zone_of, ZONES)

FAST = "--fast" in sys.argv
N_RUNS = 2000 if FAST else 5000                    # simulator runs (the project asks for at least 2,000)
REPS = 4 if FAST else 20                           # repeats of every sampling experiment (to see the spread)
SIZES = [1000, 100000]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(OUT, exist_ok=True)
lines = []


def say(text=""):
    print(text)
    lines.append(text)


def stamped(fig):
    fig.text(0.5, 0.005, STAMP, ha="center", va="bottom", fontsize=6.5, color="#444")


inst = load_instance()
settings = load_project_settings()
LAMBDA = settings["risk_lambda"]
assert settings["bn_extra_causes"] == ["vehicle_condition", "roadworks"]
n = inst["grid_size"]

say("=" * 100)
say("TASK 3  DELIVERY RISK   (Bayesian network, exact inference, rejection sampling, risk-aware planning)")
say(STAMP)
say("=" * 100)

# ============================================================== 1. simulator + counted tables
trips = simulate(N_RUNS, seed_from(CMS_IDS, "task3_trips"))
late = sum(t["delay"] == "yes" for t in trips)
say(f"\n1. SIMULATOR: {N_RUNS} delivery trips simulated, {late} were late ({100 * late / N_RUNS:.1f}%).")
probs, counts = count_tables(trips)
model = build_pgmpy(probs)
infer = make_infer(model)
min_row = min(sum(row) for node in ORDER for row in counts[node].values())
say(f"   Every probability table is estimated by counting. Smallest number of trips behind any table row: {min_row}.")
say("   Edges: " + ", ".join(f"{p}->{c}" for c, ps in PARENTS.items() for p in ps))
say("\n   PROBABILITY TABLES  (P(node | parents), estimated by counting; last column: number of trips behind the row)")
for node in ORDER:
    ps = PARENTS[node]
    say(f"\n   {node}   (parents: {', '.join(ps) if ps else 'none'})")
    say("     " + " | ".join(f"{p:<18}" for p in ps) + (" | " if ps else "") + " | ".join(f"P({node}={s})" for s in STATES[node]) + " | trips")
    for combo, row in probs[node].items():
        say("     " + " | ".join(f"{c:<18}" for c in combo) + (" | " if ps else "") +
            " | ".join(f"{p:>{len(node) + len(s) + 4}.3f}" for p, s in zip(row, STATES[node])) + f" | {sum(counts[node][combo])}")

# ---- picture of the graph (drawn by hand with matplotlib)
pos = {"weather": (0.0, 2.0), "rush_hour": (3.4, 2.0), "congestion": (2.4, 1.0), "vehicle_condition": (4.5, 1.0),
       "roadworks": (5.9, 1.0), "delay": (2.6, 0.0)}
fig, ax = plt.subplots(figsize=(8, 4.4))
for child, ps in PARENTS.items():
    for p in ps:
        ax.add_patch(FancyArrowPatch(pos[p], pos[child], arrowstyle="-|>", mutation_scale=16, shrinkA=26, shrinkB=26,
                                     color="#555", lw=1.5, connectionstyle="arc3,rad=0.0"))
for node, (x, y) in pos.items():
    extra = node in ("vehicle_condition", "roadworks")
    ax.text(x, y, node.replace("_", "\n"), ha="center", va="center", fontsize=9, weight="bold",
            bbox=dict(boxstyle="round,pad=0.5", fc="#ffd166" if node == "delay" else ("#a8dadc" if extra else "#e9ecef"), ec="#333"))
ax.set_xlim(-0.9, 6.9); ax.set_ylim(-0.6, 2.5); ax.axis("off")
ax.set_title("Task 3: Bayesian network (blue = the two extra causes of our instance, yellow = what we want to know)", fontsize=8)
stamped(fig); fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OUT, "task3_network.png"), dpi=150); plt.close(fig)

# ============================================================== 2. exact inference + rejection sampling
QUERIES = [
    ("Q1  P(delay | rain, rush hour)", "delay", "yes", {"weather": "rain", "rush_hour": "yes"}),
    ("Q2  P(delay | clear, no rush hour)", "delay", "yes", {"weather": "clear", "rush_hour": "no"}),
    ("Q3  P(delay | rush hour)   [weather missing]", "delay", "yes", {"rush_hour": "yes"}),
    ("Q4  P(congestion high | delay)", "congestion", "high", {"delay": "yes"}),
    ("E1  P(poor vehicle)  [no evidence]", "vehicle_condition", "poor", {}),
    ("E2  P(poor vehicle | delay)", "vehicle_condition", "poor", {"delay": "yes"}),
    ("E3  P(poor vehicle | delay, roadworks)", "vehicle_condition", "poor", {"delay": "yes", "roadworks": "yes"}),
    ("E4  P(poor vehicle | delay, no roadworks)", "vehicle_condition", "poor", {"delay": "yes", "roadworks": "no"}),
]
say("\n2. EXACT INFERENCE (pgmpy, variable elimination)  and our own brute-force check")
say(f"   {'question':<48} | {'pgmpy exact':>11} | {'own enumeration':>15}")
exact_vals = {}
for name, target, state, ev in QUERIES:
    e = exact(infer, target, state, ev)
    b = joint_by_enumeration(probs, target, state, ev)
    assert abs(e - b) < 1e-9, "pgmpy and brute force must agree"
    exact_vals[name] = e
    say(f"   {name:<48} | {e:>11.4f} | {b:>15.4f}")
v = lambda k: exact_vals[[q[0] for q in QUERIES if q[0].startswith(k)][0]]
say("\n   EXPLAINING AWAY: a late delivery makes a poor vehicle more likely "
    f"({v('E1'):.3f} -> {v('E2'):.3f}). If we also learn that there were roadworks (another explanation for the delay), "
    f"the poor vehicle becomes less likely again ({v('E3'):.3f}); with no roadworks it is even more likely ({v('E4'):.3f}).")
say("   Real-life picture: your friend is late. You suspect his old car. Then you hear there was a big accident on his road,")
say("   so the accident explains the delay and you stop blaming the car.")

say(f"\n   REJECTION SAMPLING (our own code) against exact answers, {REPS} repeats of each size")
say(f"   {'question':<48} | {'N':>7} | {'mean estimate':>13} | {'mean |error|':>12} | {'worst |error|':>13} | {'kept samples':>12}")
errors = {s: {q[0]: [] for q in QUERIES} for s in SIZES}
kept_n = {s: {q[0]: [] for q in QUERIES} for s in SIZES}
estimates = {s: {q[0]: [] for q in QUERIES} for s in SIZES}
for size in SIZES:
    for rep in range(REPS):
        days = sample_days(probs, size, seed_from(CMS_IDS, f"rs{size}_{rep}"))
        for name, target, state, ev in QUERIES:
            est, kept = rejection_answer(days, target, state, ev)
            kept_n[size][name].append(kept)
            if kept:
                estimates[size][name].append(est)
                errors[size][name].append(abs(est - exact_vals[name]))
for name, *_ in QUERIES:
    for size in SIZES:
        e, est = errors[size][name], estimates[size][name]
        say(f"   {name:<48} | {size:>7,} | {np.mean(est):>13.4f} | {np.mean(e):>12.4f} | {np.max(e):>13.4f} | {np.mean(kept_n[size][name]):>12,.0f}")
say("   With 100 times more samples the error is about 10 times smaller (error ~ 1/sqrt(samples)). Questions with rare evidence")
say("   keep few samples, so they are the least accurate.")

fig, ax = plt.subplots(figsize=(8, 4.4))
xs = np.arange(len(QUERIES))
for j, size in enumerate(SIZES):
    ax.bar(xs + (j - 0.5) * 0.38, [np.mean(errors[size][q[0]]) for q in QUERIES], 0.38, label=f"{size:,} samples")
ax.set_xticks(xs); ax.set_xticklabels([q[0][:2] for q in QUERIES]); ax.set_yscale("log")
ax.set_ylabel("mean |sampling - exact|  (log scale)"); ax.legend(); ax.grid(axis="y", alpha=.3)
ax.set_title(f"Task 3: rejection sampling error ({REPS} repeats). Q = delay questions, E = explaining away", fontsize=8)
stamped(fig); fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OUT, "task3_sampling_error.png"), dpi=150); plt.close(fig)

# ============================================================== 3. risk-aware planning
WEATHER, RUSH = "rain", "yes"
news = zone_news(CMS_IDS)
risks = zone_risks(infer, news, WEATHER, RUSH)
mult = multiplier_table(risks, n, LAMBDA)
say(f"\n3. RISK-AWARE PLANNING   (today: {WEATHER}, rush hour = {RUSH}; lambda = {LAMBDA} from the instance)")
say("   cost of a road is multiplied by (1 + lambda * P(delay)); P(delay) comes from exact inference per zone")
say(f"   {'zone':<6} | {'roadworks':<9} | {'congestion':<10} | {'P(delay)':>8} | {'multiplier':>10}")
for z in sorted(news):
    say(f"   {str(z):<6} | {news[z]['roadworks']:<9} | {news[z]['congestion']:<10} | {risks[z]:>8.3f} | {1 + LAMBDA * risks[z]:>10.3f}")

base, risky = Planner(inst), Planner(inst, multiplier=mult)
depot = tuple(inst["start"])
stops = [tuple(s) for s in inst["delivery_stops"]]
urgent = [stops[i] for i in inst["urgent_stops"]]
say("\n   Does the route change?  (route cost under today's risky prices; A* with our own heuristic)")
say(f"   {'trip':<26} | {'same route?':<11} | {'old route: base cost':>20} | {'old route: risk cost':>20} | {'new route: risk cost':>20} | {'avg P(delay) old -> new':>24}")
cases = [("depot -> all 6 stops", depot, stops, urgent)]
cases += [(f"depot -> S{i + 1}", depot, [s], []) for i, s in enumerate(stops)]
cases += [(f"S{i + 1} -> S{j + 1}", stops[i], [stops[j]], []) for i in range(len(stops)) for j in range(len(stops)) if i != j]
rows = []
for name, start, goals, urg in cases:
    r0, r1 = base.plan(start, goals, urg), risky.plan(start, goals, urg)
    if not (r0.feasible and r1.feasible):
        continue
    same = r0.cells == r1.cells
    old_base = route_costs(base, r0.cells, r0.actions)
    old_risk = route_costs(risky, r0.cells, r0.actions)
    new_risk = route_costs(risky, r1.cells, r1.actions)
    assert new_risk <= old_risk + 1e-6, "the risk-aware plan can never be worse under risk prices"
    rows.append((name, same, old_base, old_risk, new_risk, exposure(r0.cells, risks, n), exposure(r1.cells, risks, n), r0, r1,
                 route_costs(base, r1.cells, r1.actions)))
changed = [r for r in rows if not r[1]]
say_rows = [rows[0]] + sorted(changed[1:] if changed and changed[0] is rows[0] else changed, key=lambda r: r[3] - r[4], reverse=True)[:5]
for r in say_rows:
    say(f"   {r[0]:<26} | {'yes' if r[1] else 'NO':<11} | {r[2]:>20,.0f} | {r[3]:>20,.0f} | {r[4]:>20,.0f} | {r[5]:>10.3f} -> {r[6]:.3f}")
say(f"   {len(changed)} of {len(rows)} trips get a different route when risk is included.")

if changed:
    ex = max(changed, key=lambda r: (r[3] - r[4]) / r[3])                  # the example: biggest relative saving under risk
    name, _, old_base, old_risk, new_risk, ex_old, ex_new, r0, r1, new_base = ex
    say(f"\n   EXAMPLE ROUTE THAT CHANGES: {name}")
    say(f"   old route (ignores risk):   base cost {old_base:,.0f},  cost with risk {old_risk:,.0f},  average P(delay) on the way {ex_old:.3f}")
    say(f"   new route (risk-aware):     base cost {new_base:,.0f},  cost with risk {new_risk:,.0f},  average P(delay) on the way {ex_new:.3f}")
    say(f"   The new route is {new_base - old_base:+,.0f} dearer in plain cost, but {old_risk - new_risk:,.0f} ({100 * (old_risk - new_risk) / old_risk:.1f}%) cheaper "
        "once the risk of delay is counted.")
    # ---- picture: risk zones + both routes
    fig, ax = plt.subplots(figsize=(7, 6.4))
    heat = np.array([[risks[zone_of((r, c), n)] for c in range(n)] for r in range(n)])
    walls = np.array([[inst["grid"][r][c] < 0 for c in range(n)] for r in range(n)])
    im = ax.imshow(np.where(walls, np.nan, heat), cmap="Reds", vmin=0, vmax=1, alpha=.55)
    ax.imshow(np.where(walls, 1.0, np.nan), cmap="gray_r", vmin=0, vmax=1.5)
    for k in range(1, ZONES):
        ax.axhline(k * n / ZONES - .5, color="#888", lw=.8, ls=":"); ax.axvline(k * n / ZONES - .5, color="#888", lw=.8, ls=":")
    for (zr, zc), nw in news.items():
        ax.text((zc + .5) * n / ZONES - .5, (zr + .5) * n / ZONES - .5, f"{risks[(zr, zc)]:.2f}\n{'roadworks' if nw['roadworks'] == 'yes' else ''}",
                ha="center", va="center", fontsize=7, color="#400")
    ax.plot([c[1] for c in r0.cells], [c[0] for c in r0.cells], "b-", lw=2.2, label="old route (ignores risk)")
    ax.plot([c[1] for c in r1.cells], [c[0] for c in r1.cells], "g-", lw=2.2, label="new route (risk-aware)")
    ax.plot(r0.cells[0][1], r0.cells[0][0], "ks", ms=9, label="start")
    ax.plot(r0.cells[-1][1], r0.cells[-1][0], "k*", ms=13, label="end")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=4); fig.colorbar(im, ax=ax, fraction=.04, label="P(delay) of the zone")
    ax.set_title(f"Task 3: {name}: the route changes because of risk (rain, rush hour, lambda={LAMBDA})", fontsize=8)
    stamped(fig); fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OUT, "task3_risk_route.png"), dpi=150); plt.close(fig)
else:
    say("   (no route changes today)")
say("")
say(STAMP)

if not FAST:
    with open(os.path.join(OUT, "task3_results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved to", OUT)
