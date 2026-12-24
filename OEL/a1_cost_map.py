"""
OEL - Part A, Task 1
--------------------
Goal: load the city into a NumPy grid, build the COST MAP with vectorised operations,
and compare its speed with a plain Python loop.

Run with:  python a1_cost_map.py
"""

# ---------------------------------------------------------------------------
# 1. IMPORTS (the tools we need)
# ---------------------------------------------------------------------------
import time                      # 'time' lets us read a clock, so we can measure how long code takes
import numpy as np               # 'numpy' is the library for fast table (array) maths; we call it 'np' for short
from oel_instance import make_instance, stamp, TERRAINS
# From the teacher's script we take:
#   make_instance -> builds our city from the CMS IDs
#   stamp         -> makes the "names + CMS IDs" line that must be on every output
#   TERRAINS      -> the list of terrain names in order: ["road", "grass", "mud", "ford"]

# ---------------------------------------------------------------------------
# 2. GROUP INFORMATION (required on every output)
# ---------------------------------------------------------------------------
MEMBERS = [                                  # a list of (full name, CMS ID) pairs, one per student
    ("Muhammad Ahmad", "0000479502"),
    ("Kamran Iqbal", "0000486690"),
    ("Muhammad Sohail Hafeez", "0000486687"),
    ("Muhammad Ali", "0000455268"),
]
CMS_IDS = [cms for _, cms in MEMBERS]        # keep only the IDs (the second item of each pair) for the generator

# ---------------------------------------------------------------------------
# 3. LOAD THE INSTANCE INTO A NUMPY GRID
# ---------------------------------------------------------------------------
instance, grid = make_instance(CMS_IDS)
# 'instance' is a dictionary of settings (grid size, start, stops, terrain prices ...).
# 'grid' is a 30x30 NumPy table. Each cell holds a TERRAIN TYPE, not a price:
#     -1 = blocked,  0 = road,  1 = grass,  2 = mud,  3 = ford

saved = np.load(f"grid_{instance['instance_id']}.npy")
# The script also saved the same table on disk. Here we load that file back,
# which is the "load the instance" part of the task.

assert np.array_equal(grid, saved)
# 'assert' is a safety check: it stops the program with an error if the two tables differ.
# They must be identical, which proves the file really holds our city.

# ---------------------------------------------------------------------------
# 4. THE PRICE LIST
# ---------------------------------------------------------------------------
prices = [instance["terrain_cost"][name] for name in TERRAINS]
# Go through the terrain names in order (road, grass, mud, ford) and read each price from
# the instance. Result for our city: [3, 6, 8, 9].
# The position in this list matches the terrain number: position 0 = road, 1 = grass, ...

price_table = np.array(prices, dtype=float)
# Turn the list into a NumPy array. We use 'float' (decimal numbers) because
# blocked cells will get 'infinity', and infinity only exists as a float.


# ---------------------------------------------------------------------------
# 5. METHOD A: PLAIN PYTHON LOOP (the slow way)
# ---------------------------------------------------------------------------
def build_cost_map_loop(grid, price_table):
    """Visit every cell one by one and write its price. Python does every step itself."""
    n_rows, n_cols = grid.shape                      # read how many rows and columns the grid has (30 and 30)
    cost = np.empty((n_rows, n_cols))                # make an empty 30x30 table to fill in (values not set yet)
    for r in range(n_rows):                          # go through the rows, from top to bottom
        for c in range(n_cols):                      # in each row, go through the columns, left to right
            terrain = grid[r, c]                     # read the terrain type of this one cell
            if terrain < 0:                          # a negative number means the cell is blocked
                cost[r, c] = np.inf                  # nobody may enter it, so give it an infinite price
            else:                                    # otherwise the cell is a normal terrain
                cost[r, c] = price_table[terrain]    # look up the price for this terrain type in the price list
    return cost                                      # hand back the finished cost map


# ---------------------------------------------------------------------------
# 6. METHOD B: VECTORISED NUMPY (the fast way)
# ---------------------------------------------------------------------------
def build_cost_map_vectorised(grid, price_table):
    """Convert the WHOLE table at once. There is no Python loop; the looping happens inside fast C code."""
    safe_grid = np.clip(grid, 0, None)               # replace every -1 by 0 so it is a valid position in the price list
                                                     # (clip = cut values below 0 up to 0). We fix blocked cells in a moment.
    cost = price_table[safe_grid]                    # "fancy indexing": for EVERY cell, pick the price at that position.
                                                     # One line converts all 900 cells (or 1,000,000) together.
    cost = np.where(grid < 0, np.inf, cost)          # np.where is a whole-table if/else:
                                                     # where the grid is blocked (<0) put infinity, otherwise keep the price
    return cost                                      # hand back the finished cost map


# ---------------------------------------------------------------------------
# 7. A SMALL TIMER HELPER
# ---------------------------------------------------------------------------
def time_it(function, grid, price_table, repeats):
    """Run 'function' many times and return the average time of ONE run, in seconds."""
    start = time.perf_counter()                      # read the clock before we begin (perf_counter is a precise stopwatch)
    for _ in range(repeats):                         # repeat the job many times ('_' means we don't need the loop counter)
        function(grid, price_table)                  # run the function that builds the cost map
    end = time.perf_counter()                        # read the clock again after all repeats
    return (end - start) / repeats                   # total time divided by repeats = average time per run


# ---------------------------------------------------------------------------
# 8. MAIN PROGRAM
# ---------------------------------------------------------------------------
if __name__ == "__main__":                           # run this part only when we start this file directly
    print(stamp(MEMBERS))                            # identification line (required on every output)
    print()                                          # an empty line to make the output easier to read

    # ---- check that both methods give the SAME answer ----
    cost_loop = build_cost_map_loop(grid, price_table)           # build the cost map the slow way
    cost_vec = build_cost_map_vectorised(grid, price_table)      # build the cost map the fast way
    same = np.array_equal(cost_loop, cost_vec)                   # True only if every single cell matches
    print(f"Instance {instance['instance_id']}  grid {grid.shape[0]}x{grid.shape[1]}  prices {prices}")
    print(f"Both methods give identical cost maps: {same}")      # speed is meaningless if the answers differ
    print(f"Blocked cells (infinite cost): {int(np.isinf(cost_vec).sum())} of {grid.size}")
    # np.isinf marks the infinite cells, .sum() counts them, and grid.size is the total number of cells (900)
    print()

    # ---- speed test on OUR city (30x30 = 900 cells) ----
    repeats = 2000                                               # how many times to repeat, to get a stable average
    t_loop = time_it(build_cost_map_loop, grid, price_table, repeats)        # average time of the slow way
    t_vec = time_it(build_cost_map_vectorised, grid, price_table, repeats)   # average time of the fast way
    print(f"Speed test on our city ({grid.size} cells), average of {repeats} runs:")
    print(f"  Python loop : {t_loop * 1e3:.4f} ms")                # multiply by 1000 to show milliseconds (ms)
    print(f"  NumPy       : {t_vec * 1e3:.4f} ms")
    print(f"  NumPy is {t_loop / t_vec:.1f}x faster")              # speed-up = slow time divided by fast time
    print()

    # ---- speed test on a BIG city to show the gap grows with size ----
    rng = np.random.default_rng(int("".join(CMS_IDS)) % (2**32))
    # A random number generator, seeded from the CMS IDs, so the result is repeatable.
    big_grid = rng.integers(-1, 4, size=(500, 500))              # a 500x500 table of random terrain types from -1 to 3
    big_loop = time_it(build_cost_map_loop, big_grid, price_table, 3)        # only 3 repeats: the slow way is really slow here
    big_vec = time_it(build_cost_map_vectorised, big_grid, price_table, 50)  # more repeats for the fast way
    print(f"Speed test on a big grid ({big_grid.size} cells):")
    print(f"  Python loop : {big_loop * 1e3:.2f} ms")
    print(f"  NumPy       : {big_vec * 1e3:.2f} ms")
    print(f"  NumPy is {big_loop / big_vec:.1f}x faster")
    print()
    print(stamp(MEMBERS))                            # repeat the identification line at the bottom as well
