"""
OEL Part C, Task 4: ABLATION STUDY of our heuristic.

Ablation = take the heuristic apart: remove ONE component at a time and see how much worse A* becomes.
Our heuristic has three components:
  1. exact distances (real shortest costs instead of straight-line guesses)  -> used by every variant except the baseline
  2. MST term       (cheapest links joining all remaining stops)
  3. priority split (urgent group first, then normal group, plus the jump between them)

Variants:
  full                 : all three components (our heuristic)
  - priority split     : all stops treated as one group
  - MST term           : only the first leg + the group jump
  - priority and MST   : only the exact distance to the nearest remaining stop
  baseline (farthest)  : Manhattan distance to the farthest stop (no exact distances at all)

All variants are admissible, so every one must still find the cheapest plan: only the work changes.
Measured on our instance and on the 20 random scenarios (mean +- 95% confidence interval of nodes expanded and time).

Run with:  python c4_ablation.py
"""
import os
import numpy as np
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
print(stamp(MEMBERS))

VARIANTS = {
    "full (ours)": lambda P: h_own(P),
    "- priority split": lambda P: h_own(P, use_priority=False),
    "- MST term": lambda P: h_own(P, use_mst=False),
    "- priority and MST": lambda P: h_own(P, use_priority=False, use_mst=False),
    "baseline (farthest)": lambda P: h_farthest(P),
}


def ci95(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


# ---------------------------------------------------------------- our instance
P = DeliveryProblem(inst)
print("\n(a) OUR INSTANCE (single run)")
print(f"{'heuristic':22}{'cost':>6}{'nodes':>8}{'vs full':>10}{'time ms':>10}")
base_nodes = None
for name, make in VARIANTS.items():
    r = solve("A*", P, heuristic=make(P), measure_memory=False)
    base_nodes = base_nodes or r.expanded
    print(f"{name:22}{r.cost:>6.0f}{r.expanded:>8}{r.expanded / base_nodes:>9.2f}x{r.runtime * 1000:>10.1f}")

# ---------------------------------------------------------------- 20 scenarios
print("\n(b) 20 RANDOM SCENARIOS: A* nodes expanded and runtime, mean +- 95% CI")
scenarios = make_scenarios([c for _, c in MEMBERS], 20)
data = {n: {"nodes": [], "time": []} for n in VARIANTS}
for s in scenarios:
    Ps = DeliveryProblem(s)
    costs = set()
    for name, make in VARIANTS.items():
        r = solve("A*", Ps, heuristic=make(Ps), measure_memory=False)
        data[name]["nodes"].append(r.expanded)
        data[name]["time"].append(r.runtime * 1000)
        costs.add(round(r.cost, 6))
    assert len(costs) == 1, "all admissible variants must find the same optimal cost"
print(f"{'heuristic':22}{'nodes expanded':>22}{'vs full':>10}{'time ms':>20}")
full_mean = np.mean(data["full (ours)"]["nodes"])
summary = {}
for name in VARIANTS:
    mn, mh = ci95(data[name]["nodes"])
    tm, th = ci95(data[name]["time"])
    summary[name] = (mn, mh)
    print(f"{name:22}{mn:>12.1f} +- {mh:<6.1f}{mn / full_mean:>9.2f}x{tm:>12.2f} +- {th:<5.2f}")
print("All variants found the same optimal cost on every scenario (checked).")

fig, ax = plt.subplots(figsize=(8.5, 4.6))
names = list(VARIANTS)
ax.bar(range(len(names)), [summary[n][0] for n in names], yerr=[summary[n][1] for n in names], capsize=4,
       color=["#2a9d8f", "#8ab17d", "#e9c46a", "#f4a261", "#e76f51"])
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
ax.set_ylabel("A* nodes expanded (mean, 95% CI)")
ax.set_title("Ablation: what each part of our heuristic is worth (20 scenarios)")
fig.text(0.5, 0.005, stamp(MEMBERS), ha="center", fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("results/c4_ablation.png", dpi=130)
print("\nSaved results/c4_ablation.png")
print(stamp(MEMBERS))
