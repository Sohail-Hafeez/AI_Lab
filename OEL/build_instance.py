"""
SETUP (not a graded task): build the full OEL instance (base city + our three twists) and save it as instance.json.

Twists created here (the teacher's script only NAMES the first two, it does not create them):
  1. one_way_streets  - some street connections can only be used in one direction
  2. wind_drift       - wind makes moves cheaper with the wind and dearer against it
  3. parcel_priority  - our own twist: some stops are urgent and must be delivered first

Everything is seeded from the CMS IDs, so the same IDs always give the same file.

Run with:  python build_instance.py
"""

# ---------------------------------------------------------------------------
# 1. IMPORTS
# ---------------------------------------------------------------------------
import hashlib                       # to turn the CMS IDs into one fixed code (a "hash") for our random seed
import json                          # to write the instance to a .json text file
from collections import deque        # a queue, needed for the reachability check (BFS)
import numpy as np                   # NumPy: tables and random numbers
from oel_instance import make_instance, stamp, TERRAINS   # the teacher's generator, the stamp line, and terrain names

# ---------------------------------------------------------------------------
# 2. GROUP INFORMATION AND SETTINGS WE CAN CHANGE
# ---------------------------------------------------------------------------
MEMBERS = [                          # (full name, CMS ID) for every group member
    ("Muhammad Ahmad", "0000479502"),
    ("Kamran Iqbal", "0000486690"),
    ("Muhammad Sohail Hafeez", "0000486687"),
    ("Muhammad Ali", "0000455268"),
]
CMS_IDS = [cms for _, cms in MEMBERS]          # only the IDs, for the generator

ONE_WAY_FRACTION = 0.15              # about 15% of the open street connections become one-way
WIND_DIRECTION = "east"              # the wind blows towards the east
WIND_STRENGTH = 1                    # how much the wind changes the cost of a move
N_URGENT = 2                         # how many of the stops are urgent parcels

WIND_VECTORS = {                     # a direction as (row change, column change). Rows grow downwards.
    "north": (-1, 0), "south": (1, 0), "east": (0, 1), "west": (0, -1),
}
MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]     # the four moves: down, up, right, left

# ---------------------------------------------------------------------------
# 3. HELPER: CAN THE AGENT STILL REACH EVERYTHING?
# ---------------------------------------------------------------------------
def reach(grid, forbidden, source):
    """Return the set of cells reachable from 'source', obeying walls AND one-way rules (a BFS)."""
    n = len(grid)                                  # grid side length (30)
    seen = {source}                                # cells already visited; we start with the source itself
    queue = deque([source])                        # cells waiting to be explored
    while queue:                                   # keep going until nothing is left to explore
        r, c = queue.popleft()                     # take the oldest waiting cell
        for dr, dc in MOVES:                       # try all four directions
            nr, nc = r + dr, c + dc                # the neighbouring cell in that direction
            inside = 0 <= nr < n and 0 <= nc < n   # is it inside the city?
            if inside and grid[nr][nc] >= 0 and (nr, nc) not in seen and ((r, c), (nr, nc)) not in forbidden:
                # open cell (not blocked), not yet visited, and this move is not forbidden by a one-way rule
                seen.add((nr, nc))                 # remember we have been there
                queue.append((nr, nc))             # and explore from there later
    return seen                                    # every cell we could reach


# ---------------------------------------------------------------------------
# 4. BUILD THE INSTANCE
# ---------------------------------------------------------------------------
def build(cms_ids):
    base, grid = make_instance(cms_ids)            # the teacher's city (terrain, start, stops, the names of 2 twists)
    n = base["grid_size"]                          # grid side length
    start = tuple(base["start"])                   # depot cell
    stops = [tuple(s) for s in base["delivery_stops"]]   # delivery stop cells

    key = "|".join(sorted(c.strip().upper() for c in cms_ids)) + "|twists"
    # A text made from the sorted IDs. The extra word "twists" makes our seed DIFFERENT from the teacher's seed,
    # so our random choices do not accidentally copy the teacher's random numbers.
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)   # turn the text into one big number
    rng = np.random.default_rng(seed)              # a repeatable random number generator

    # ---- all street connections between two neighbouring OPEN cells ----
    edges = []                                     # each edge is a pair of neighbouring open cells
    for r in range(n):                             # go through every row
        for c in range(n):                         # and every column
            if grid[r, c] < 0:                     # skip blocked cells
                continue
            if c + 1 < n and grid[r, c + 1] >= 0:  # the cell to the right is open: that is a connection
                edges.append(((r, c), (r, c + 1)))
            if r + 1 < n and grid[r + 1, c] >= 0:  # the cell below is open: that is a connection
                edges.append(((r, c), (r + 1, c)))

    # ---- twist 1: choose one-way streets, retry until every stop can reach every other stop ----
    attempts = 0                                   # count tries, just for information
    while True:
        attempts += 1                              # one more try
        make_one_way = rng.random(len(edges)) < ONE_WAY_FRACTION   # True for about 15% of the connections
        flip = rng.random(len(edges)) < 0.5        # random direction: keep the order or reverse it
        one_way = []                               # list of allowed directions: (from_cell, to_cell)
        forbidden = set()                          # set of moves that are NOT allowed (the reverse direction)
        for (a, b), mk, fl in zip(edges, make_one_way, flip):   # look at each connection with its two random choices
            if not mk:                             # this connection stays two-way
                continue
            src, dst = (b, a) if fl else (a, b)    # decide which cell is the "from" side
            one_way.append((src, dst))             # moving src -> dst is allowed
            forbidden.add((dst, src))              # moving dst -> src is forbidden
        nodes = [start] + stops                    # the depot and all stops
        ok = all(all(t in reach(grid.tolist(), forbidden, s) for t in nodes) for s in nodes)
        # Solvability check: from the depot and from every stop, ALL other stops must be reachable.
        # Then any delivery order is possible, so parcel priority can never make the task unsolvable.
        if ok:                                     # good layout found
            break                                  # stop retrying

    # ---- twist 3: parcel priority ----
    urgent = sorted(int(i) for i in rng.choice(len(stops), N_URGENT, replace=False))
    # pick N_URGENT stop numbers at random (0..5). These stops are urgent and must be delivered first.

    return {
        "instance_id": base["instance_id"],                          # name tag of the city
        "members": [list(m) for m in MEMBERS],                       # names + CMS IDs, so every output can print the stamp
        "grid_size": n,
        "terrain_names": TERRAINS,                                   # meaning of terrain numbers 0..3
        "terrain_cost": base["terrain_cost"],                        # price of each terrain
        "grid": grid.tolist(),                                       # the whole city table (-1 blocked, 0..3 terrain)
        "start": list(start),
        "delivery_stops": [list(s) for s in stops],
        "twists": base["twists"] + ["parcel_priority"],              # the 2 assigned twists + our own third twist
        "one_way": [[list(s), list(d)] for s, d in one_way],         # allowed direction of every one-way connection
        "wind": {"direction": WIND_DIRECTION, "vector": list(WIND_VECTORS[WIND_DIRECTION]), "strength": WIND_STRENGTH},
        "urgent_stops": urgent,                                      # indexes (into delivery_stops) of the urgent parcels
        "generation_info": {"one_way_fraction": ONE_WAY_FRACTION, "layout_attempts": attempts, "connections": len(edges)},
        "project_reserved": {                                        # settings the generator made for the SEMESTER PROJECT
            "adversary": base["adversary"], "slip_probability": base["slip_probability"],
            "adversary_search_depth": base["adversary_search_depth"]},
    }


# ---------------------------------------------------------------------------
# 5. MAIN PROGRAM
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    inst = build(CMS_IDS)                                            # build everything
    with open("instance.json", "w") as f:                            # open (create) the output file for writing
        json.dump(inst, f)                                           # write the instance as JSON text
    print(stamp(MEMBERS))                                            # identification line
    print(f"Saved instance.json for city {inst['instance_id']}")
    print(f"Twists: {inst['twists']}")
    print(f"One-way connections: {len(inst['one_way'])} of {inst['generation_info']['connections']} "
          f"(layout attempts needed: {inst['generation_info']['layout_attempts']})")
    print(f"Wind: blows {inst['wind']['direction']}, strength {inst['wind']['strength']}")
    print("Stops:")
    for i, s in enumerate(inst["delivery_stops"], 1):                # number the stops from 1
        tag = "URGENT" if (i - 1) in inst["urgent_stops"] else "normal"
        print(f"  S{i} at {tuple(s)}  {tag}")
    print(stamp(MEMBERS))
