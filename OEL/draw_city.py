"""
SETUP (used for Part C route pictures later): draw the OEL city with all three twists. Reads instance.json (made by build_instance.py).
Run with:  python draw_city.py
"""
import os, json                                   # to read instance.json
import numpy as np                            # tables
import matplotlib                             # plotting library
matplotlib.use("Agg")                         # draw into a file, no window needed
import matplotlib.pyplot as plt               # the plotting functions
from matplotlib.colors import ListedColormap  # to colour terrain types
from matplotlib.patches import Patch          # legend boxes
from oel_instance import stamp                # the identification line

with open("instance.json") as f:              # open the instance file
    inst = json.load(f)                       # read it into a dictionary
MEMBERS = [tuple(m) for m in inst["members"]] # (name, CMS ID) pairs for the stamp
grid = np.array(inst["grid"])                 # the city table: -1 blocked, 0 road, 1 grass, 2 mud, 3 ford
costs = inst["terrain_cost"]                  # price of each terrain
n = inst["grid_size"]                         # side length

colors = ["#222222", "#b0b0b0", "#8fd16f", "#8b5a2b", "#4aa3df"]   # blocked, road, grass, mud, ford
fig, ax = plt.subplots(figsize=(11, 10))      # create the picture
ax.imshow(grid + 1, cmap=ListedColormap(colors), vmin=0, vmax=4)    # +1 so blocked (-1) becomes colour 0

ax.set_xticks(np.arange(-0.5, n, 1), minor=True)    # thin grid lines between cells
ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
ax.grid(which="minor", color="white", linewidth=0.3)
ax.set_xticks(range(0, n, 5))                       # labelled ticks every 5 cells
ax.set_yticks(range(0, n, 5))

# ---- one-way streets: a small arrow from the allowed "from" cell towards the "to" cell ----
for (r1, c1), (r2, c2) in inst["one_way"]:
    ax.annotate("", xy=(c1 + 0.42 * (c2 - c1) + 0.0, r1 + 0.42 * (r2 - r1)),    # arrow head: partway to the next cell
                xytext=(c1 - 0.3 * (c2 - c1), r1 - 0.3 * (r2 - r1)),            # arrow tail: slightly behind the first cell
                arrowprops=dict(arrowstyle="->", color="#ff00ff", lw=1.1), zorder=2)

# ---- depot and stops (urgent stops are red stars, normal stops are gold stars) ----
sr, sc = inst["start"]
ax.scatter(sc, sr, marker="s", s=220, c="white", edgecolors="red", linewidths=2.5, zorder=3)
ax.text(sc, sr - 1.1, "DEPOT", color="red", ha="center", fontsize=8, fontweight="bold")
for i, (r, c) in enumerate(inst["delivery_stops"]):
    urgent = i in inst["urgent_stops"]
    ax.scatter(c, r, marker="*", s=380, c="red" if urgent else "gold", edgecolors="black", linewidths=1, zorder=3)
    ax.text(c, r - 1.0, f"S{i + 1}" + ("!" if urgent else ""), ha="center", fontsize=9, fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.8, pad=0.5, edgecolor="none"))

# ---- wind arrow, drawn in the top-right outside area of the legend ----
wr, wc = inst["wind"]["vector"]               # wind direction as (row change, column change)
ax.annotate("", xy=(n + 3.5 + 1.5 * wc, 12 + 1.5 * wr), xytext=(n + 3.5 - 1.5 * wc, 12 - 1.5 * wr),
            arrowprops=dict(arrowstyle="-|>", lw=3, color="navy"), annotation_clip=False)
ax.text(n + 3.5, 14, f"Wind: {inst['wind']['direction']}\n(strength {inst['wind']['strength']})",
        ha="center", fontsize=9, color="navy", clip_on=False)

legend = [Patch(color=colors[0], label="Blocked"),
          Patch(color=colors[1], label=f"Road (cost {costs['road']})"),
          Patch(color=colors[2], label=f"Grass (cost {costs['grass']})"),
          Patch(color=colors[3], label=f"Mud (cost {costs['mud']})"),
          Patch(color=colors[4], label=f"Ford (cost {costs['ford']})"),
          plt.Line2D([0], [0], color="#ff00ff", lw=1.5, marker=">", label="One-way street"),
          plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="red", markeredgecolor="black", markersize=14, label="Urgent stop (!)"),
          plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="gold", markeredgecolor="black", markersize=14, label="Normal stop")]
ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)

ax.set_title(f"City {inst['instance_id']} ({n}x{n}) - twists: {', '.join(inst['twists'])}", fontsize=11)
ax.set_xlabel("column")
ax.set_ylabel("row")
fig.text(0.5, 0.01, stamp(MEMBERS), ha="center", fontsize=8)         # names + CMS IDs on the picture
fig.tight_layout(rect=(0, 0.03, 1, 1))
os.makedirs("results", exist_ok=True)
fig.savefig("results/city_map.png", dpi=130)
print("Saved results/city_map.png")
print(stamp(MEMBERS))
