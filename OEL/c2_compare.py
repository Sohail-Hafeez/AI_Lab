"""
OEL Part C, Task 2 (part 2): compare ALL algorithms on
  (a) our own instance, and
  (b) 20 random scenarios seeded from the CMS IDs.
Reported: path cost, nodes expanded, runtime, peak memory as  mean +- 95% confidence interval.

95% confidence interval of a mean (n results, sample standard deviation s):  mean +- t * s / sqrt(n),
where t is the Student-t value for n-1 degrees of freedom (scipy.stats.t.ppf(0.975, n-1)).
Algorithms that fail on some scenarios are averaged over the scenarios they solved, and the number solved is shown.

Run with:  python c2_compare.py
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from oel_instance import stamp
from b2_problem import DeliveryProblem, load_instance
from b3_heuristics import h_own, h_farthest
from b1_algorithms import solve
from c2_scenarios import make_scenarios

os.makedirs("results", exist_ok=True)
inst = load_instance()
MEMBERS = [tuple(m) for m in inst["members"]]
CMS_IDS = [c for _, c in MEMBERS]
print(stamp(MEMBERS))

DLS_LIMIT = 25                       # deepest path DLS may follow (plans in the scenarios have at most 20 moves)
BRAKE = 1_000_000                    # safety brake for DLS / IDS: stop after this many expansions

# name -> (algorithm, function that builds its options for a given problem)
CONFIGS = {
    "BFS": ("BFS", lambda P: {}),
    "UCS": ("UCS", lambda P: {}),
    "DLS": ("DLS", lambda P: {"limit": DLS_LIMIT, "node_limit": BRAKE}),
    "IDS": ("IDS", lambda P: {"node_limit": BRAKE}),
    "Greedy (own h)": ("Greedy", lambda P: {"heuristic": h_own(P)}),
    "A* (farthest-stop h)": ("A*", lambda P: {"heuristic": h_farthest(P)}),
    "A* (own h)": ("A*", lambda P: {"heuristic": h_own(P)}),
}


def ci95(values):
    """Mean and half-width of the 95% confidence interval."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return (float(v[0]) if len(v) else float("nan")), float("nan")
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(half)


# ============================================================ (a) our own instance
CSV = "results/c2_raw_results.csv"
reuse = "--reuse" in sys.argv and os.path.exists(CSV)       # --reuse: reprint the tables from the saved results (fast)
if reuse:
    print(f"\n(--reuse) part (a) skipped and scenarios not re-run: reading {CSV}")
else:
    print("\n(a) OUR INSTANCE (30x30, best plan 114 moves): one run per algorithm, so no confidence interval")
    print("    DLS and IDS use a 300,000-expansion brake here.")
    P = DeliveryProblem(inst)
    print(f"{'algorithm':24}{'result':14}{'cost':>7}{'nodes':>10}{'time ms':>10}{'mem KB':>9}")
    for name, (algo, opts) in CONFIGS.items():
        o = opts(P)
        if "node_limit" in o:
            o["node_limit"] = 300_000
        r = solve(algo, P, **o)
        cost = f"{r.cost:.0f}" if r.cost is not None else "-"
        print(f"{name:24}{r.status:14}{cost:>7}{r.expanded:>10}{r.runtime * 1000:>10.1f}{r.peak_memory_kb:>9.0f}")

# ============================================================ (b) 20 random scenarios
print("\n(b) 20 RANDOM SCENARIOS (8x8 to 11x11 cities, 3 stops, best plan 10-20 moves), mean +- 95% CI")
if reuse:
    df = pd.read_csv(CSV)
else:
    scenarios = make_scenarios(CMS_IDS, 20)
    rows = []
    for k, s in enumerate(scenarios):
        Ps = DeliveryProblem(s)
        for name, (algo, opts) in CONFIGS.items():
            r = solve(algo, Ps, **opts(Ps))
            rows.append({"scenario": k, "algorithm": name, "status": r.status, "cost": r.cost, "moves": r.moves,
                         "nodes": r.expanded, "time_ms": r.runtime * 1000, "memory_kb": r.peak_memory_kb})
        print(f"  scenario {k:2d} done", end="\r")
    df = pd.DataFrame(rows)
    df.to_csv(CSV, index=False)

best = df[df.algorithm == "A* (own h)"].set_index("scenario")["cost"]          # optimal cost of each scenario
print(f"\n{'algorithm':22}{'solved':>8}{'optimal':>9}{'path cost':>15}{'nodes expanded':>24}{'time ms':>22}{'memory KB':>15}")
summary = {}
for name in CONFIGS:
    d = df[(df.algorithm == name) & (df.status == "solved")]
    opt = int(sum(abs(row.cost - best[row.scenario]) < 1e-9 for row in d.itertuples()))
    cells = {m: ci95(d[m]) for m in ("cost", "nodes", "time_ms", "memory_kb")}
    summary[name] = cells
    f = lambda m, p=1: f"{cells[m][0]:.{p}f} +- {cells[m][1]:.{p}f}"
    print(f"{name:22}{len(d):>5}/20{opt:>6}/20{f('cost'):>15}{f('nodes', 0):>24}{f('time_ms'):>22}{f('memory_kb', 0):>15}")
print("('optimal' = number of scenarios where the plan cost equals the cheapest cost)")

# ---- figure: mean with 95% CI error bars ----
fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
titles = {"cost": "Path cost", "nodes": "Nodes expanded (log)", "time_ms": "Runtime ms (log)", "memory_kb": "Peak memory KB (log)"}
names = [n for n in CONFIGS if not np.isnan(summary[n]["cost"][0])]
colors = plt.cm.tab10(np.arange(len(names)))
for ax, m in zip(axes, titles):
    means = [summary[n][m][0] for n in names]
    errs = [0 if np.isnan(summary[n][m][1]) else summary[n][m][1] for n in names]
    ax.bar(range(len(names)), means, yerr=errs, capsize=3, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(" (", "\n(") for n in names], rotation=60, ha="right", fontsize=7)
    ax.set_title(titles[m], fontsize=10)
    if m != "cost":
        ax.set_yscale("log")
fig.suptitle("20 random scenarios: mean with 95% confidence interval", fontsize=11)
fig.text(0.5, 0.005, stamp(MEMBERS), ha="center", fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig("results/c2_comparison.png", dpi=130)
print("\nSaved results/c2_raw_results.csv and results/c2_comparison.png")
print(stamp(MEMBERS))
