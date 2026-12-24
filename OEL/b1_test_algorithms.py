"""
OEL Part B, Task 1 (test): runs all six algorithms on our city and checks their answers.
Run with:  python b1_test_algorithms.py
"""
from oel_instance import stamp
from b2_problem import DeliveryProblem, load_instance
from b3_heuristics import h_zero, h_nearest, h_farthest
from b1_algorithms import solve

inst = load_instance()
MEMBERS = [tuple(m) for m in inst["members"]]
P = DeliveryProblem(inst)
print(stamp(MEMBERS))

runs = [
    ("BFS", dict()),
    ("UCS", dict()),
    ("Greedy", dict(heuristic=h_farthest(P))),
    ("A*", dict(heuristic=h_zero(P))),
    ("A*", dict(heuristic=h_nearest(P))),
    ("A*", dict(heuristic=h_farthest(P))),
    ("DLS", dict(limit=150, node_limit=300_000)),
    ("IDS", dict(node_limit=300_000)),
]
labels = ["BFS", "UCS", "Greedy(farthest)", "A*(zero)", "A*(nearest)", "A*(farthest)", "DLS(limit 150)", "IDS"]

results = []
print(f"\n{'algorithm':18}{'status':13}{'cost':>8}{'moves':>7}{'expanded':>10}{'stored':>9}{'time ms':>10}{'mem KB':>10}")
for label, (name, opts) in zip(labels, runs):
    r = solve(name, P, **opts)
    results.append(r)
    cost = f"{r.cost:.0f}" if r.cost is not None else "-"
    moves = r.moves if r.moves is not None else "-"
    print(f"{label:18}{r.status:13}{cost:>8}{str(moves):>7}{r.expanded:>10}{r.peak_stored:>9}{r.runtime * 1000:>10.1f}{r.peak_memory_kb:>10.0f}")

# ---- sanity checks ----
by = dict(zip(labels, results))
for lab in ("BFS", "UCS", "Greedy(farthest)", "A*(zero)", "A*(nearest)", "A*(farthest)"):
    assert by[lab].status == "solved", lab + " did not solve"
assert by["UCS"].cost == by["A*(zero)"].cost == by["A*(nearest)"].cost == by["A*(farthest)"].cost, "UCS and admissible A* must agree"
assert by["BFS"].moves <= by["UCS"].moves, "BFS must use the fewest moves"
assert by["BFS"].cost >= by["UCS"].cost, "UCS must be cheapest"
assert by["Greedy(farthest)"].cost >= by["UCS"].cost
print("\nChecks passed: UCS = A* (all admissible heuristics) = cheapest; BFS has the fewest moves; Greedy >= cheapest.")
print(stamp(MEMBERS))
