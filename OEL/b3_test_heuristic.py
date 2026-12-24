"""
OEL Part B, Task 3 (test): checks our heuristic on EVERY reachable state of our city, then compares it with the baselines.
  admissible : h(s) <= true cost-to-go h*(s) for every state
  consistent : h(s) <= step cost + h(next state) for every move
Run with:  python b3_test_heuristic.py
"""
import heapq
from collections import deque
from oel_instance import stamp
from b2_problem import DeliveryProblem, load_instance
from b3_heuristics import HEURISTICS
from b1_algorithms import solve

inst = load_instance()
MEMBERS = [tuple(m) for m in inst["members"]]
P = DeliveryProblem(inst)
print(stamp(MEMBERS))

# ---- 1. the whole state graph (every reachable state and every move between them) ----
s0 = P.initial_state()
states, edges = {s0}, []                         # edges: (from_state, to_state, step_cost)
queue = deque([s0])
while queue:
    s = queue.popleft()
    for a in P.actions(s):
        t = P.result(s, a)
        edges.append((s, t, P.step_cost(s, a)))
        if t not in states:
            states.add(t)
            queue.append(t)

# ---- 2. TRUE cost-to-go h*(s) for every state: Dijkstra backwards from all goal states ----
reverse = {}
for s, t, c in edges:
    reverse.setdefault(t, []).append((s, c))
hstar = {s: float("inf") for s in states}
heap = []
for s in states:
    if P.is_goal(s):
        hstar[s] = 0
        heap.append((0, s))
heapq.heapify(heap)
while heap:
    d, t = heapq.heappop(heap)
    if d > hstar[t]:
        continue
    for s, c in reverse.get(t, []):
        if d + c < hstar[s]:
            hstar[s] = d + c
            heapq.heappush(heap, (d + c, s))
dead = [s for s in states if hstar[s] == float("inf")]                      # states from which the goal can never be reached
print(f"\nStates: {len(states)}, moves: {len(edges)}, true cost from start h*(start) = {hstar[s0]}")
print(f"Trap states (the goal can no longer be reached, caused by one-way streets): {len(dead)}")

# ---- 3. admissibility and consistency of every heuristic on every state ----
print(f"\n{'heuristic':18}{'h(start)':>9}{'admissible':>12}{'consistent':>12}{'violations':>12}{'avg h/h*':>10}")
for name, make in HEURISTICS.items():
    h = make(P)
    adm_bad = sum(1 for s in states if h(s) > hstar[s] + 1e-9)             # states where h over-guesses
    con_bad = sum(1 for s, t, c in edges if h(s) > c + h(t) + 1e-9)        # moves that break consistency
    ratios = [h(s) / hstar[s] for s in states if 0 < hstar[s] < float("inf")]   # how close is the guess to the truth?
    print(f"{name:18}{h(s0):>9.0f}{str(adm_bad == 0):>12}{str(con_bad == 0):>12}{con_bad:>12}{sum(ratios) / len(ratios):>10.2f}")

# ---- 4. A* with each heuristic on the real problem ----
print(f"\n{'A* heuristic':18}{'cost':>7}{'expanded':>10}{'stored':>9}{'time ms':>10}{'mem KB':>9}")
for name, make in HEURISTICS.items():
    r = solve("A*", P, heuristic=make(P))
    print(f"{name:18}{r.cost:>7.0f}{r.expanded:>10}{r.peak_stored:>9}{r.runtime * 1000:>10.1f}{r.peak_memory_kb:>9.0f}")
    assert r.cost == hstar[s0], "A* with an admissible heuristic must find the cheapest plan"
print(stamp(MEMBERS))
