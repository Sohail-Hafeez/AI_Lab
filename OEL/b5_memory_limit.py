"""
OEL Part B, Task 5: how does IDS behave under a MEMORY LIMIT compared with A*?

Memory unit: number of states an algorithm must keep in memory at the same time.
  A* / UCS : every state found so far (the frontier and the visited states)
  IDS      : only the current path (start -> current state)

Two experiments:
  1. Our real city (optimal plan = 114 moves).  Sweep the memory limit and see who still runs.
  2. A small "mini delivery" in the same city (short plan), where IDS is able to finish, so we can see its price.

Run with:  python b5_memory_limit.py
"""
import os, copy                                        # to copy the instance dictionary
import hashlib                                     # for a seed made from the CMS IDs
import json
from collections import deque
import numpy as np
import matplotlib
matplotlib.use("Agg")                              # draw to a file
import matplotlib.pyplot as plt
from oel_instance import stamp
from b2_problem import DeliveryProblem, load_instance, ACTIONS
from b3_heuristics import h_own
from b1_algorithms import solve

inst = load_instance()
MEMBERS = [tuple(m) for m in inst["members"]]
P = DeliveryProblem(inst)
print(stamp(MEMBERS))


def show(label, r):
    """One table row."""
    cost = f"{r.cost:.0f}" if r.cost is not None else "-"
    print(f"  {label:22}{r.status:14}{cost:>6}{r.expanded:>12}{r.peak_stored:>9}{r.runtime:>10.2f} s")


HEADER = f"  {'algorithm':22}{'result':14}{'cost':>6}{'expanded':>12}{'stored':>9}{'time':>12}"

# =============================================================== experiment 1: the real city
print("\nEXPERIMENT 1: our real city (the best plan has 114 moves)")
print("IDS gets a work budget of 300,000 expansions (a safety brake, as before).")
h = h_own(P)
for limit in (500, 1000, 1700, 8000):
    print(f"\nmemory limit = {limit} states\n{HEADER}")
    show("A* (our heuristic)", solve("A*", P, heuristic=h, memory_limit=limit, measure_memory=False))
    show("UCS", solve("UCS", P, memory_limit=limit, measure_memory=False))
    show("IDS", solve("IDS", P, memory_limit=limit, node_limit=300_000, measure_memory=False))

# =============================================================== experiment 2: a mini delivery
def make_mini(seed_text):
    """Build a SHORT delivery inside the same city: a start and two stops a few moves apart (first stop urgent).
    Seeded from the CMS IDs, so it is always the same. We keep the first candidate whose best plan has 9-11 moves."""
    seed = int(hashlib.sha256((seed_text + "|b5").encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    open_cells = [(r, c) for r in range(P.n) for c in range(P.n) if not P.blocked[r][c]]
    for _ in range(2000):
        start = open_cells[int(rng.integers(len(open_cells)))]
        dist, queue = {start: 0}, deque([start])           # moves needed from the start to each cell (obeying one-way streets)
        while queue:
            cell = queue.popleft()
            for a in P.actions((cell[0], cell[1], 0)):
                dr, dc = ACTIONS[a]
                nxt = (cell[0] + dr, cell[1] + dc)
                if nxt not in dist:
                    dist[nxt] = dist[cell] + 1
                    queue.append(nxt)
        near = [c for c, d in dist.items() if 3 <= d <= 5]
        if len(near) < 2:
            continue
        pick = rng.choice(len(near), 2, replace=False)
        small = copy.deepcopy(inst)
        small["start"] = list(start)
        small["delivery_stops"] = [list(near[int(i)]) for i in pick]
        small["urgent_stops"] = [0]                        # the first stop is urgent
        P2 = DeliveryProblem(small)
        r = solve("A*", P2, heuristic=h_own(P2), measure_memory=False)
        if r.status == "solved" and 9 <= r.moves <= 11:
            return small, P2
    raise RuntimeError("no mini delivery found")


mini, P2 = make_mini("".join(m[1] for m in MEMBERS))
h2 = h_own(P2)
opt = solve("A*", P2, heuristic=h2, measure_memory=False)
print(f"\n\nEXPERIMENT 2: mini delivery  start {tuple(mini['start'])}, stops {[tuple(s) for s in mini['delivery_stops']]} "
      f"(first urgent), best plan: {opt.moves} moves, cost {opt.cost:.0f}")
free = solve("IDS", P2, node_limit=5_000_000, measure_memory=False)
free_a = solve("A*", P2, heuristic=h2, measure_memory=False)
free_u = solve("UCS", P2, measure_memory=False)
print(f"\nNo memory limit:\n{HEADER}")
show("A* (our heuristic)", free_a)
show("UCS", free_u)
show("IDS", free)

limits = sorted({max(5, free.peak_stored + 3), max(10, free_a.peak_stored // 4), max(20, free_a.peak_stored // 2), free_a.peak_stored + 5})
rows = {}
for limit in limits:
    print(f"\nmemory limit = {limit} states\n{HEADER}")
    ra = solve("A*", P2, heuristic=h2, memory_limit=limit, measure_memory=False)
    ru = solve("UCS", P2, memory_limit=limit, measure_memory=False)
    ri = solve("IDS", P2, memory_limit=limit, node_limit=5_000_000, measure_memory=False)
    show("A* (our heuristic)", ra); show("UCS", ru); show("IDS", ri)
    rows[limit] = (ra, ru, ri)

# ---- figure: memory needed and work done, mini delivery ----
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
names = ["A*", "UCS", "IDS"]
res = [free_a, free_u, free]
axes[0].bar(names, [r.peak_stored for r in res], color=["#2a9d8f", "#e9c46a", "#e76f51"])
axes[0].set_title("Memory needed (states kept at once)")
axes[1].bar(names, [r.expanded for r in res], color=["#2a9d8f", "#e9c46a", "#e76f51"])
axes[1].set_yscale("log")
axes[1].set_title("Work done (nodes expanded, log scale)")
for ax, vals in zip(axes, ([r.peak_stored for r in res], [r.expanded for r in res])):
    for i, v in enumerate(vals):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
fig.suptitle(f"Mini delivery ({opt.moves} moves): IDS trades time for memory")
fig.text(0.5, 0.01, stamp(MEMBERS), ha="center", fontsize=7)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
os.makedirs("results", exist_ok=True)
fig.savefig("results/b5_memory.png", dpi=130)
print("\nSaved results/b5_memory.png")
print(stamp(MEMBERS))
