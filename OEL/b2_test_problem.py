"""
OEL Part B, Task 2 (test): checks that the three twists really change the rules of the search problem.
Run with:  python b2_test_problem.py
"""
import random                                           # for the random-walk check
from collections import deque                           # queue for counting reachable states
from oel_instance import stamp                          # identification line
from b2_problem import DeliveryProblem, load_instance, ACTIONS

inst = load_instance()                                  # read instance.json
MEMBERS = [tuple(m) for m in inst["members"]]           # names + CMS IDs
P = DeliveryProblem(inst)                               # build the problem
print(stamp(MEMBERS))

# ---- 1. start state and goal ----
s0 = P.initial_state()
assert s0 == (P.start[0], P.start[1], 0) and not P.is_goal(s0)
assert P.is_goal((0, 0, P.full_mask))
print("1. start state and goal test: OK")

# ---- 2. twist 1: one-way streets ----
name_of = {v: k for k, v in ACTIONS.items()}            # (dr, dc) -> action name
(src, dst) = tuple(map(tuple, inst["one_way"][0]))      # take the first one-way street: allowed src -> dst
forward = name_of[(dst[0] - src[0], dst[1] - src[1])]   # the allowed direction
backward = name_of[(src[0] - dst[0], src[1] - dst[1])]  # the opposite direction
assert forward in P.actions((src[0], src[1], 0))        # going with the arrow is offered
assert backward not in P.actions((dst[0], dst[1], 0))   # going against the arrow is NOT offered
print(f"2. one-way street {src}->{dst}: '{forward}' allowed, '{backward}' blocked: OK")

# ---- 3. twist 2: wind drift ----
cell = (10, 10)                                         # any cell; step_cost only needs the cell we ENTER
east_cost = P.step_cost((cell[0], cell[1] - 1, 0), "right")      # entering `cell` moving east (with the wind)
west_cost = P.step_cost((cell[0], cell[1] + 1, 0), "left")       # entering `cell` moving west (against the wind)
north_cost = P.step_cost((cell[0] + 1, cell[1], 0), "up")        # entering `cell` moving north (sideways to the wind)
base = P.cost[cell[0]][cell[1]]                                  # plain terrain price of the cell
assert (east_cost, west_cost, north_cost) == (base - 1, base + 1, base)
print(f"3. wind: terrain {base} -> east {east_cost}, west {west_cost}, north {north_cost}: OK")

# ---- 4. twist 3: parcel priority ----
urgent = inst["urgent_stops"][0]                        # an urgent stop number
normal = next(i for i in range(P.n_stops) if i not in inst["urgent_stops"])   # a normal stop number
ur, uc = P.stops[urgent]
nr, nc = P.stops[normal]
after_urgent = P.result((ur, uc - 1, 0), "right")       # step onto the urgent stop with nothing delivered
assert after_urgent[2] == 1 << urgent                   # urgent parcel IS delivered
after_normal_early = P.result((nr, nc - 1, 0), "right") # step onto a normal stop while urgent ones wait
assert after_normal_early[2] == 0                       # NOT delivered (priority rule)
after_normal_late = P.result((nr, nc - 1, P.urgent_mask), "right")    # same, but all urgent already delivered
assert after_normal_late[2] == P.urgent_mask | (1 << normal)          # now it IS delivered
print(f"4. priority: urgent S{urgent + 1} delivered at once, normal S{normal + 1} only after the urgent ones: OK")

# ---- 5. random walk: legal moves never break the rules ----
random.seed(1)                                          # repeatable
state = s0
for _ in range(5000):
    acts = P.actions(state)
    if not acts:
        state = s0
        continue
    a = random.choice(acts)
    nxt = P.result(state, a)
    assert not P.blocked[nxt[0]][nxt[1]]                                  # never inside a wall
    assert ((state[0], state[1]), (nxt[0], nxt[1])) not in P.forbidden    # never against an arrow
    assert P.step_cost(state, a) >= P.cheapest_step                       # no step cheaper than the claimed minimum
    state = nxt
print("5. 5000 random legal moves: never a wall, never against an arrow, never below cheapest_step: OK")

# ---- 6. how big is the state space, and can the goal be reached at all? ----
seen = {s0}
queue = deque([s0])
goal_found = False
while queue:
    s = queue.popleft()
    goal_found = goal_found or P.is_goal(s)
    for a in P.actions(s):
        t = P.result(s, a)
        if t not in seen:
            seen.add(t)
            queue.append(t)
print(f"6. reachable states: {len(seen)}  (upper limit {P.n * P.n} cells x {2 ** P.n_stops} masks = {P.n * P.n * 2 ** P.n_stops}); goal reachable: {goal_found}")
assert goal_found

print("All checks passed.")
print(stamp(MEMBERS))
