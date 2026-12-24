"""
Task 4 comparison. Run from the Project folder:   venv\Scripts\python.exe -m backend.run_task4   (add --fast for 3 days)
Compares C0 (OEL planner only), C1 (C0 + CSP scheduling), C2 (C1 + risk-aware costs) over simulated days.
"""
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .identity import STAMP
from .planner import load_instance, load_project_settings
from .integrated import make_world, day_setup, run_day, mean_ci

DAYS = 3 if "--fast" in sys.argv else 10
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(OUT, exist_ok=True)
lines = []


def say(t=""):
    print(t, flush=True)
    lines.append(t)


say("=" * 100)
say("TASK 4  INTEGRATED SYSTEM: C0 (OEL planner only) vs C1 (+ CSP scheduling) vs C2 (+ risk-aware costs)")
say(STAMP)
say("=" * 100)
t0 = time.time()
world = make_world(load_instance(), load_project_settings())
res = {c: [] for c in ("C0", "C1", "C2")}
for day in range(1, DAYS + 1):
    env = day_setup(world, day)
    say(f"day {day:>2}: weather {env['weather']:<5} rush hour {env['rush']:<3} ambush cells {len(env['ambush']):>3}  (elapsed {time.time() - t0:.0f}s)")
    for c in res:
        r = run_day(world, env, c, seed=day)
        res[c].append(r)
        say(f"    {c}: on-time {100 * r['on_time']:5.1f}%   route cost {r['cost']:8.0f}   interceptions {r['interceptions']:>2}   delivered {r['delivered']}")
say(f"\nRESULTS over {DAYS} simulated days (mean +- 95% confidence interval, 1.96 x standard error)")
say(f"{'config':<30} | {'on-time rate (%)':>18} | {'total route cost':>20} | {'rival interceptions':>20}")
names = {"C0": "C0  OEL planner only", "C1": "C1  C0 + CSP scheduling", "C2": "C2  C1 + risk-aware costs"}
for c in res:
    a, b, d = (mean_ci([r[k] * (100 if k == "on_time" else 1) for r in res[c]]) for k in ("on_time", "cost", "interceptions"))
    say(f"{names[c]:<30} | {a[0]:>11.1f} +- {a[1]:<4.1f} | {b[0]:>12,.0f} +- {b[1]:<6,.0f} | {d[0]:>13.2f} +- {d[1]:<4.2f}")
say("Same parcels, same delay dice and same ambush cells for the three configurations on every day.")
say("")
say(STAMP)

fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, (key, title, mult) in zip(axs, (("on_time", "on-time rate (%)", 100), ("cost", "total route cost", 1), ("interceptions", "rival interceptions", 1))):
    m = [mean_ci([r[key] * mult for r in res[c]]) for c in res]
    ax.bar(list(res), [x[0] for x in m], yerr=[x[1] for x in m], capsize=4, color=["#8ecae6", "#f4a261", "#2a9d8f"])
    ax.set_title(title, fontsize=9); ax.grid(axis="y", alpha=.3)
fig.suptitle(f"Task 4: C0 / C1 / C2 over {DAYS} days (mean, 95% CI)", fontsize=10)
fig.text(0.5, 0.005, STAMP, ha="center", va="bottom", fontsize=6.5, color="#444")
fig.tight_layout(rect=(0, 0.04, 1, 0.95)); fig.savefig(os.path.join(OUT, "task4_comparison.png"), dpi=150); plt.close(fig)
if DAYS >= 10:
    with open(os.path.join(OUT, "task4_results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
