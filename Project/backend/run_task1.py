"""
Task 1 experiments. Run from the Project folder:   venv\Scripts\python.exe -m backend.run_task1   (add --fast for a quick test)

A. Nodes per depth      Minimax vs Alpha-Beta vs ordered Alpha-Beta (same values, fewer nodes), averaged over 30 start states.
B. Weight tuning        tune the 6 evaluation weights on SEPARATE tuning games (different seeds from the test games).
C. Evaluation           40 test games, vehicle (tuned weights) against the blocker rival, slip 0.27.
                        Win / Draw / Loss with 95% Wilson confidence intervals, replanning frequency.
                        Also: default weights vs tuned weights, and vehicle depth 1 / 2 / 3 / 4 / 5.
D. Figures + text files in Project/results/ (every file carries the names + CMS IDs stamp).
"""
import json
import math
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .planner import load_instance
from .identity import CMS_IDS, STAMP
from .rival.arena import make_game, play_game, SLACK
from .rival.search import minimax, alphabeta, Counter
from .rival.evaluation import make_vehicle_eval, FEATURES, DEFAULT_WEIGHTS

FAST = "--fast" in sys.argv
N_TEST = 8 if FAST else 40          # evaluation games (the project asks for at least 30)
N_TUNE = 6 if FAST else 20          # tuning games
N_STATES = 6 if FAST else 30        # start states for the node count table
DEPTHS = range(1, 5 if FAST else 7)
VEHICLE_DEPTH = 4                   # chosen after measuring speed (see the node table)
SLIP = 0.27                         # from the instance (adversary slip_probability)
RIVAL_DEPTH = 5                     # from the instance (adversary_search_depth)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(OUT, exist_ok=True)
inst = load_instance()
lines = []                          # everything printed is also saved to results/task1_results.txt


def say(text=""):
    print(text)
    lines.append(text)


def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion k/n (better than the normal formula for small n)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def mean_ci(xs):
    """Mean and 95% half-width (normal approx. with sample std; n >= 30 here)."""
    xs = np.asarray(xs, float)
    if len(xs) < 2:
        return float(xs.mean()), 0.0
    return float(xs.mean()), float(1.96 * xs.std(ddof=1) / math.sqrt(len(xs)))


def run_games(games, depth, weights, seed0=0, slip=SLIP):
    return [play_game(g, depth, weights, slip=slip, rival_depth=RIVAL_DEPTH, seed=seed0 + i) for i, g in enumerate(games)]


def score(results):
    return sum(r["outcome"] == "win" for r in results) + 0.5 * sum(r["outcome"] == "draw" for r in results)


def wdl(results):
    return [sum(r["outcome"] == o for r in results) for o in ("win", "draw", "loss")]


say("=" * 100)
say("TASK 1  RIVAL AGENT   (Minimax and Alpha-Beta, own evaluation function, slip and replanning)")
say(STAMP)
say(f"Rival = blocker, alpha-beta depth {RIVAL_DEPTH}; slip probability {SLIP}; windows 7x7 of the real city; "
    f"time limit = best tour + {SLACK} rounds")
say("=" * 100)

test_games = [make_game(inst, CMS_IDS, k, salt="task1") for k in range(N_TEST)]
tune_games = [make_game(inst, CMS_IDS, k, salt="tune") for k in range(N_TUNE)]

# ============================================================== A. nodes per depth
say("\nA. NODES PER DEPTH  (average over %d start states; depth counted in plies; values are checked to be equal)" % N_STATES)
say(f"{'depth':>5} | {'Minimax':>12} | {'Alpha-Beta':>12} | {'Alpha-Beta + ordering':>22} | {'saving (plain)':>14} | {'saving (ordered)':>16}")
starts = [make_game(inst, CMS_IDS, k, salt="nodes") for k in range(N_STATES)]
node_rows = []
for d in DEPTHS:
    tot = [0, 0, 0]
    for g in starts:
        ev, s = make_vehicle_eval(g), g.initial_state()
        c = [Counter(), Counter(), Counter()]
        v1, _ = minimax(g, s, d, "V", "V", ev, c[0])
        v2, _ = alphabeta(g, s, d, "V", "V", ev, c[1])
        v3, _ = alphabeta(g, s, d, "V", "V", ev, c[2], order=True)
        assert abs(v1 - v2) < 1e-9 and abs(v1 - v3) < 1e-9, "alpha-beta must give the minimax value"
        for i in range(3):
            tot[i] += c[i].nodes
    m, a, o = (t / N_STATES for t in tot)
    node_rows.append((d, m, a, o))
    say(f"{d:>5} | {m:>12,.0f} | {a:>12,.0f} | {o:>22,.0f} | {100 * (1 - a / m):>13.1f}% | {100 * (1 - o / m):>15.1f}%")
say("Alpha-Beta never changes the answer, it only skips branches that cannot matter. Ordering also counts the evaluations it spends.")

# ============================================================== B. tuning
say("\nB. TUNING THE EVALUATION WEIGHTS  (%d tuning games, different seeds from the test games; vehicle depth %d)" % (N_TUNE, VEHICLE_DEPTH))
say("Method: coordinate search. For each feature try weight x0.5 and x2 (sign kept); keep a change only if the score gets strictly better.")
say("Score = wins + 0.5 * draws.")
t0 = time.time()
weights = dict(DEFAULT_WEIGHTS)
best = score(run_games(tune_games, VEHICLE_DEPTH, weights, seed0=1000))
say(f"  start (default weights): score {best:.1f} / {N_TUNE}")
for f in FEATURES:
    for factor in (0.5, 2.0):
        trial = dict(weights)
        trial[f] = weights[f] * factor
        sc = score(run_games(tune_games, VEHICLE_DEPTH, trial, seed0=1000))
        if sc > best:
            say(f"  {f:<15} x{factor:<3} -> score {sc:.1f}  (better, keep)  weight {weights[f]:g} -> {trial[f]:g}")
            best, weights = sc, trial
        else:
            say(f"  {f:<15} x{factor:<3} -> score {sc:.1f}  (not better)")
say(f"  tuning took {time.time() - t0:.0f}s. tuned score on tuning games: {best:.1f} / {N_TUNE}")
say("  weights:   " + "   ".join(f"{f}: {DEFAULT_WEIGHTS[f]:g} -> {weights[f]:g}" for f in FEATURES))

# ============================================================== C. evaluation
say("\nC. EVALUATION  (%d test games, vehicle depth %d, slip %.2f, rival blocker depth %d)" % (N_TEST, VEHICLE_DEPTH, SLIP, RIVAL_DEPTH))
tuned = run_games(test_games, VEHICLE_DEPTH, weights, seed0=5000)
default = run_games(test_games, VEHICLE_DEPTH, DEFAULT_WEIGHTS, seed0=5000)
no_slip = run_games(test_games, VEHICLE_DEPTH, weights, seed0=5000, slip=0.0)


def wdl_line(name, res):
    w, d, l = wdl(res)
    n = len(res)
    cells = []
    for k in (w, d, l):
        lo, hi = wilson(k, n)
        cells.append(f"{k:>3} ({100 * k / n:4.1f}%, CI {100 * lo:4.1f}-{100 * hi:4.1f}%)")
    return f"{name:<34} | " + " | ".join(cells)


say(f"{'setting':<34} | {'Win':<28} | {'Draw':<28} | {'Loss':<28}")
say(wdl_line("tuned weights, slip 0.27", tuned))
say(wdl_line("default weights, slip 0.27", default))
say(wdl_line("tuned weights, no slip (0.00)", no_slip))
say("")
depth_rows = {}
for d in (1, 2, 3, 4, 5):
    depth_rows[d] = tuned if d == VEHICLE_DEPTH else run_games(test_games, d, weights, seed0=5000)
    say(wdl_line(f"vehicle depth {d} (tuned, slip 0.27)", depth_rows[d]))

say("\nREPLANNING (tuned weights, slip 0.27)  per game, mean +- 95% CI")
for key, name in (("rounds", "rounds played"), ("slips", "slips"), ("searches", "searches in total"),
                  ("replan_slip", "replans caused by a slip"), ("replan_rival", "replans caused by an unexpected rival move"),
                  ("replan_horizon", "replans because the plan ran out")):
    m, h = mean_ci([r[key] for r in tuned])
    say(f"  {name:<44} {m:6.2f} +- {h:4.2f}")
total_rounds = sum(r["rounds"] for r in tuned)
need = sum(r["replan_slip"] + r["replan_rival"] for r in tuned)
say(f"  replanning forced by events (slip or rival): {need} times in {total_rounds} vehicle moves = {100 * need / total_rounds:.1f}% of moves")
say(f"  of {sum(r['slips'] for r in tuned)} slips, {sum(r['replan_slip'] for r in tuned)} forced a new search "
    "(a slip that happens to leave the plan valid needs no search, and the next move also counts if the rival then deviates)")
m, h = mean_ci([r["v_nodes"] / max(1, r["searches"]) for r in tuned])
say(f"  nodes per vehicle search (depth {VEHICLE_DEPTH}, ordered alpha-beta): {m:,.0f} +- {h:,.0f}")
m, h = mean_ci([r["r_nodes"] / max(1, r["rounds"]) for r in tuned])
say(f"  nodes per rival search (depth {RIVAL_DEPTH}, ordered alpha-beta): {m:,.0f} +- {h:,.0f}")

# the same games without the plan-reuse trick, to show how much searching replanning saves
nopl = [play_game(g, VEHICLE_DEPTH, weights, slip=SLIP, rival_depth=RIVAL_DEPTH, seed=5000 + i, use_plan=False)
        for i, g in enumerate(test_games)]
say(f"  searching EVERY move instead of reusing the plan: {sum(r['searches'] for r in nopl)} searches vs "
    f"{sum(r['searches'] for r in tuned)} with plan reuse (same games and slips)")
say("")
say(STAMP)

# ============================================================== D. figures
def stamped(fig):
    fig.text(0.5, 0.005, STAMP, ha="center", va="bottom", fontsize=6.5, color="#444")


# 1. nodes per depth
fig, ax = plt.subplots(figsize=(7, 4.4))
ds = [r[0] for r in node_rows]
ax.plot(ds, [r[1] for r in node_rows], "o-", label="Minimax")
ax.plot(ds, [r[2] for r in node_rows], "s-", label="Alpha-Beta")
ax.plot(ds, [r[3] for r in node_rows], "^-", label="Alpha-Beta + move ordering")
ax.set_yscale("log"); ax.set_xlabel("search depth (plies)"); ax.set_ylabel("nodes per search (log scale)")
ax.set_title("Task 1: nodes visited per depth (mean of %d start states)" % N_STATES)
ax.grid(alpha=.3); ax.legend()
stamped(fig); fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OUT, "task1_nodes_per_depth.png"), dpi=150); plt.close(fig)

# 2. outcomes with confidence intervals
fig, ax = plt.subplots(figsize=(8, 4.4))
setups = [("default\nweights", default), ("tuned\nweights", tuned), ("tuned,\nno slip", no_slip)] + \
         [(f"tuned depth {d}", depth_rows[d]) for d in (1, 2, 3, 5)]
width = 0.26
for j, (lab, col) in enumerate((("Win", "#2a9d8f"), ("Draw", "#e9c46a"), ("Loss", "#e76f51"))):
    ys, errs = [], [[], []]
    for _, res in setups:
        k, n = wdl(res)[j], len(res)
        lo, hi = wilson(k, n)
        ys.append(100 * k / n); errs[0].append(100 * k / n - 100 * lo); errs[1].append(100 * hi - 100 * k / n)
    ax.bar(np.arange(len(setups)) + (j - 1) * width, ys, width, yerr=errs, capsize=2, label=lab, color=col)
ax.set_xticks(np.arange(len(setups))); ax.set_xticklabels([s[0] for s in setups], fontsize=7)
ax.set_ylabel("%% of %d games" % N_TEST); ax.set_title("Task 1: results against the blocker rival (bars: 95% Wilson CI)")
ax.legend(); ax.grid(axis="y", alpha=.3)
stamped(fig); fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OUT, "task1_outcomes.png"), dpi=150); plt.close(fig)

# 3. one example game drawn on the window
ex_i = next((i for i, r in enumerate(tuned) if r["outcome"] == "win"), 0)
ex = play_game(test_games[ex_i], VEHICLE_DEPTH, weights, slip=SLIP, rival_depth=RIVAL_DEPTH, seed=5000 + ex_i, record=True)
g = test_games[ex_i]
fig, ax = plt.subplots(figsize=(5.4, 5.6))
img = np.array([[inst["grid"][g.row0 + r][g.col0 + c] for c in range(g.size)] for r in range(g.size)], float)
ax.imshow(np.where(img < 0, np.nan, img), cmap="YlGn_r", vmin=0, vmax=3)
for r in range(g.size):
    for c in range(g.size):
        if img[r, c] < 0:
            ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, color="#333"))
pv, pr = ex["path_v"], ex["path_r"]
ax.plot([p[1] for p in pv], [p[0] for p in pv], "b.-", lw=2, label="vehicle")
ax.plot([p[1] for p in pr], [p[0] for p in pr], "r.--", lw=1.5, label="rival")
ax.plot(*g.vehicle0[::-1], "bs", ms=11, label="vehicle start"); ax.plot(*g.rival0[::-1], "rs", ms=11, label="rival start")
for i, s in enumerate(g.stops):
    ax.text(s[1], s[0], "U" if i == 0 else "N", ha="center", va="center", fontsize=13, weight="bold",
            bbox=dict(boxstyle="circle", fc="gold"))
ax.set_title(f"Example game {ex_i}: {ex['outcome']} in {ex['rounds']} rounds   (U = urgent stop, N = normal stop)", fontsize=8)
ax.legend(fontsize=7, loc="upper right"); ax.set_xticks(range(g.size)); ax.set_yticks(range(g.size))
stamped(fig); fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OUT, "task1_example_game.png"), dpi=150); plt.close(fig)

if not FAST:
    with open(os.path.join(OUT, "task1_results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "task1_weights.json"), "w") as f:
        json.dump({"default": DEFAULT_WEIGHTS, "tuned": weights, "vehicle_depth": VEHICLE_DEPTH, "stamp": STAMP}, f, indent=2)
    print("Saved to", OUT)
