"""
OEL Part A, Task 4: why a SIMPLE REFLEX agent fails in our city.

A simple reflex agent has no memory and no plan. It only looks at the cells around it and applies a fixed rule.
Our rule (it knows the legal moves, so it respects walls and one-way streets):
    1. target = the nearest undelivered URGENT stop (or the nearest normal stop if no urgent one is left)
    2. among the legal moves, take the one that brings it closest to the target (straight-line grid distance)
    3. if NO legal move brings it closer, it stops (it cannot see that going back would help)

Run with:  python a4_reflex_agent.py
"""
from oel_instance import stamp
from b2_problem import DeliveryProblem, load_instance, ACTIONS

inst = load_instance()
MEMBERS = [tuple(m) for m in inst["members"]]
P = DeliveryProblem(inst)
print(stamp(MEMBERS))


def distance(a, b):
    """Grid distance (rows + columns), ignoring walls."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


state = P.initial_state()
cost, steps = 0, 0
print(f"\nStart {P.start}. Stops: " + ", ".join(f"S{i + 1}{P.stops[i]}{'!' if (P.urgent_mask >> i) & 1 else ''}" for i in range(P.n_stops)) + "   (! = urgent)")
while not P.is_goal(state) and steps < 1000:
    r, c, mask = state
    left = [i for i in range(P.n_stops) if not (mask >> i) & 1]            # undelivered stops
    urgent_left = [i for i in left if (P.urgent_mask >> i) & 1]
    target = min(urgent_left or left, key=lambda i: distance((r, c), P.stops[i]))   # nearest urgent, else nearest normal
    here = distance((r, c), P.stops[target])
    options = []                                                           # legal moves that bring us closer
    for a in P.actions(state):
        nxt = P.result(state, a)
        d = distance((nxt[0], nxt[1]), P.stops[target])
        if d < here:
            options.append((d, P.step_cost(state, a), a))
    if not options:                                                        # no move improves: the reflex rule has nothing to do
        print(f"\nSTUCK at {(r, c)} after {steps} moves (cost {cost:.0f}) while heading to S{target + 1}{P.stops[target]}, "
              f"{here} cells away.")
        print("Legal moves from here: " + ", ".join(f"{a} -> {(r + ACTIONS[a][0], c + ACTIONS[a][1])}" for a in P.actions(state)))
        print("Every legal move increases the distance to the target, so the reflex agent refuses all of them.")
        print(f"Parcels delivered: {len(P.delivered_list(mask))} of {P.n_stops} {P.delivered_list(mask)}")
        break
    _, step, best = min(options)                                           # closest to the target, cheaper step breaks ties
    cost += P.step_cost(state, best)
    state = P.result(state, best)
    steps += 1
else:
    print(f"\nThe reflex agent finished: {steps} moves, cost {cost:.0f}")
r, c, mask = state
if not P.is_goal(state):
    print("\nA search agent (A*) solves the same city with cost 533 in 114 moves.")
print(stamp(MEMBERS))
