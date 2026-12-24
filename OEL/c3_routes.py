"""
OEL Part C, Task 3: draw the routes found by different algorithms on our real city.
Three algorithms side by side: A* (own heuristic), BFS, Greedy (own heuristic).
The numbers 1..6 show the ORDER in which the parcels are delivered (urgent stops are red stars).

Run with:  python c3_routes.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from oel_instance import stamp
from b2_problem import DeliveryProblem, load_instance
from b3_heuristics import h_own
from b1_algorithms import solve

os.makedirs("results", exist_ok=True)
inst = load_instance()
MEMBERS = [tuple(m) for m in inst["members"]]
P = DeliveryProblem(inst)
grid = np.array(inst["grid"])
print(stamp(MEMBERS))

runs = [("A* (own heuristic)", solve("A*", P, heuristic=h_own(P), measure_memory=False)),
        ("BFS (fewest moves)", solve("BFS", P, measure_memory=False)),
        ("Greedy (own heuristic)", solve("Greedy", P, heuristic=h_own(P), measure_memory=False))]


def replay(plan):
    """Replay a plan: return the list of cells visited and the (cell, stop number) of each delivery in order."""
    state = P.initial_state()
    cells = [(state[0], state[1])]
    deliveries = []
    for a in plan:
        new = P.result(state, a)
        if new[2] != state[2]:                                  # the delivered mask changed: a parcel was delivered here
            stop = (new[2] ^ state[2]).bit_length() - 1         # which switch turned on
            deliveries.append(((new[0], new[1]), stop))
        cells.append((new[0], new[1]))
        state = new
    return cells, deliveries


colors = ["#222222", "#d9d9d9", "#b9e3a0", "#c9a27a", "#9ccbea"]       # light terrain colours so the route is easy to see
fig, axes = plt.subplots(1, 3, figsize=(19, 6.6))
print(f"\n{'algorithm':24}{'cost':>6}{'moves':>7}{'road':>6}{'grass':>7}{'mud':>5}{'ford':>6}   delivery order")
for ax, (title, r) in zip(axes, runs):
    cells, deliveries = replay(r.plan)
    ax.imshow(grid + 1, cmap=ListedColormap(colors), vmin=0, vmax=4)
    ys, xs = zip(*cells)
    ax.plot(xs, ys, color="#d62828", lw=2.2, zorder=2)                  # the route
    ax.scatter(P.start[1], P.start[0], marker="s", s=120, c="white", edgecolors="black", linewidths=2, zorder=4)
    for i, (sr, sc) in enumerate(P.stops):
        urgent = (P.urgent_mask >> i) & 1
        ax.scatter(sc, sr, marker="*", s=260, c="red" if urgent else "gold", edgecolors="black", zorder=4)
    for order, (cell, stop) in enumerate(deliveries, 1):                # number the deliveries in the order they happened
        dx = 0.7 if order % 2 else -1.9                                 # odd labels to the right, even to the left (adjacent stops)
        ax.text(cell[1] + dx, cell[0] - 0.7, f"{order}", fontsize=9, fontweight="bold", zorder=5,
                bbox=dict(facecolor="white", edgecolor="black", pad=1, boxstyle="round"))
    ax.set_title(f"{title}\ncost {r.cost:.0f}, {r.moves} moves", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    kinds = [int(grid[c]) for c in cells[1:]]                           # terrain of every cell entered
    order_txt = " -> ".join(f"S{s + 1}" for _, s in deliveries)
    print(f"{title:24}{r.cost:>6.0f}{r.moves:>7}{kinds.count(0):>6}{kinds.count(1):>7}{kinds.count(2):>5}{kinds.count(3):>6}   {order_txt}")
fig.suptitle(f"Routes on city {inst['instance_id']}: white square = depot, red stars = urgent stops, gold stars = normal stops",
             fontsize=11)
fig.text(0.5, 0.01, stamp(MEMBERS), ha="center", fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 0.94))
fig.savefig("results/c3_routes.png", dpi=130)
print("\nSaved results/c3_routes.png")
print(stamp(MEMBERS))
