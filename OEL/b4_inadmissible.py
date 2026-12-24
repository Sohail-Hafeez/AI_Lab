"""
OEL Part B, Task 4: a FASTER but INADMISSIBLE heuristic returns a WORSE plan.

Idea (called "weighted A*"): take our admissible heuristic h and inflate it:  h_fast(s) = w * h(s)  with w > 1.
The inflated guess is too optimistic about being close, so A* rushes towards the goal and explores fewer states,
but it can lose the cheapest plan. We measure the gap.

Run with:  python b4_inadmissible.py
"""
from oel_instance import stamp                      # identification line
from b2_problem import DeliveryProblem, load_instance
from b3_heuristics import h_own                     # our admissible heuristic
from b1_algorithms import solve

inst = load_instance()
MEMBERS = [tuple(m) for m in inst["members"]]
P = DeliveryProblem(inst)
print(stamp(MEMBERS))

states, edges, hstar = P.true_costs()               # true cost-to-go of every state (to measure over-guessing)
best = hstar[P.initial_state()]                     # the cheapest possible plan cost
base_h = h_own(P)                                   # our admissible heuristic

print(f"\nOptimal plan cost (A* with our admissible heuristic): {best:.0f}")
print(f"\n{'weight w':>9}{'admissible':>12}{'over-guessed':>14}{'plan cost':>11}{'gap':>9}{'gap %':>8}{'moves':>7}{'expanded':>10}{'time ms':>9}{'mem KB':>8}")
rows = []
for w in (1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0):
    h = lambda s, w=w: w * base_h(s)                # inflated heuristic (w=1 is our normal one)
    over = sum(1 for s in states if hstar[s] < float("inf") and h(s) > hstar[s] + 1e-9)   # states where the guess is too high
    finite = sum(1 for s in states if hstar[s] < float("inf"))
    r = solve("A*", P, heuristic=h)
    rows.append((w, over, finite, r))
    gap = r.cost - best
    print(f"{w:>9.2f}{str(over == 0):>12}{f'{over}/{finite}':>14}{r.cost:>11.0f}{gap:>9.0f}{100 * gap / best:>7.1f}%{r.moves:>7}{r.expanded:>10}{r.runtime * 1000:>9.1f}{r.peak_memory_kb:>8.0f}")

# ---- the headline case: the first weight that loses the cheapest plan ----
worse = [row for row in rows if row[3].cost > best]
assert rows[0][3].cost == best, "w = 1 must be optimal"
if worse:
    w, over, finite, r = worse[0]
    fast = rows[0][3]
    print(f"\nHEADLINE CASE: w = {w}. A* with the inflated heuristic expands {r.expanded} states instead of {fast.expanded} "
          f"({100 * (1 - r.expanded / fast.expanded):.0f}% fewer) and is {fast.runtime / r.runtime:.1f}x faster,")
    print(f"but its plan costs {r.cost:.0f} instead of {best:.0f}: a gap of {r.cost - best:.0f} ({100 * (r.cost - best) / best:.1f}% worse).")
else:
    print("\nNo weight in the list lost the optimal plan on this instance.")
print(stamp(MEMBERS))
