"""
OEL Part B, Task 1: the six search algorithms, written from scratch (no search libraries).

    BFS, UCS, DLS, IDS, Greedy best-first, A*

All of them talk to the problem only through  initial_state / is_goal / actions / result / step_cost  (b2_problem.py).

Every algorithm returns the same 4 things:  (status, plan, nodes_expanded, peak_stored)
  status        "solved", "failure" (searched everything, no answer), "cutoff" (DLS depth limit hit),
                "node_limit" (gave up after too many expansions), "memory_limit" (needed too many stored nodes)
  plan          list of actions from the start to the goal (or None)
  nodes_expanded  how many states we looked at (generated their moves)
  peak_stored   most states we had to keep in memory at the same time (our "memory" measure)

solve() wraps any algorithm, checks the plan with problem.check_plan, and measures time and real memory.
"""

import heapq                                   # a priority queue: always hands out the smallest item first
import time                                    # stopwatch
import tracemalloc                             # measures the peak memory Python uses
from collections import deque                  # a queue that is fast at both ends
from dataclasses import dataclass              # a tidy way to define a result record
from typing import Optional


def _build_plan(parent, state):
    """Walk back from the goal to the start through the 'parent' notes and return the actions in order."""
    plan = []                                  # actions, collected from the end to the start
    while parent[state] is not None:           # the start state has parent None
        previous, action = parent[state]       # who we came from, and by which action
        plan.append(action)
        state = previous
    plan.reverse()                             # we collected them backwards
    return plan


# ======================================================================== 1. BFS
def bfs(P, node_limit=None, memory_limit=None, **_):
    """Breadth-first: explore in rings of equal number of moves. Finds the plan with the FEWEST MOVES (not cheapest)."""
    start = P.initial_state()
    parent = {start: None}                     # every state we have found, and how we got there (also = visited set)
    if P.is_goal(start):
        return "solved", [], 0, 1
    queue = deque([start])                     # FIRST in, FIRST out = ring after ring
    expanded = 0
    while queue:
        s = queue.popleft()                    # oldest waiting state
        expanded += 1
        if node_limit and expanded > node_limit:
            return "node_limit", None, expanded, len(parent)
        for a in P.actions(s):                 # every legal move
            t = P.result(s, a)                 # the state it leads to
            if t in parent:                    # already found: skip
                continue
            parent[t] = (s, a)
            if P.is_goal(t):                   # goal test when FOUND is enough for BFS
                return "solved", _build_plan(parent, t), expanded, len(parent)
            if memory_limit and len(parent) > memory_limit:
                return "memory_limit", None, expanded, len(parent)
            queue.append(t)
    return "failure", None, expanded, len(parent)


# ======================================================================== 2. UCS
def ucs(P, node_limit=None, memory_limit=None, **_):
    """Uniform-cost: always expand the state with the smallest cost so far (g). Finds the CHEAPEST plan."""
    start = P.initial_state()
    g = {start: 0}                             # cheapest cost found so far to reach each state
    parent = {start: None}
    heap = [(0, 0, start)]                     # (cost so far, tie-breaker number, state); smallest cost comes out first
    counter = 1                                # tie-breaker so two equal costs never compare states
    expanded = 0
    while heap:
        cost, _, s = heapq.heappop(heap)       # cheapest waiting state
        if cost > g[s]:                        # an older, more expensive entry for a state we later reached cheaper
            continue                           # ignore it
        if P.is_goal(s):                       # goal test when EXPANDED (needed to be sure it is the cheapest)
            return "solved", _build_plan(parent, s), expanded, len(parent)
        expanded += 1
        if node_limit and expanded > node_limit:
            return "node_limit", None, expanded, len(parent)
        for a in P.actions(s):
            t = P.result(s, a)
            new_cost = cost + P.step_cost(s, a)            # cost so far + price of this move
            if t not in g or new_cost < g[t]:              # new state, or a cheaper way to a known state
                g[t] = new_cost
                parent[t] = (s, a)
                heapq.heappush(heap, (new_cost, counter, t))
                counter += 1
                if memory_limit and len(parent) > memory_limit:
                    return "memory_limit", None, expanded, len(parent)
    return "failure", None, expanded, len(parent)


# ======================================================================== 3. DLS
def dls(P, limit, node_limit=None, memory_limit=None, **_):
    """Depth-limited: go deep along one path, but never deeper than 'limit' moves. Remembers ONLY the current path.
    Returns the usual 4 things; status 'cutoff' means: no answer found, but the limit cut some paths off."""
    start = P.initial_state()
    if P.is_goal(start):
        return "solved", [], 0, 1
    frames = [[start, iter(P.actions(start))]]  # the current path: each frame = (state, the moves still to try from it)
    on_path = {start}                           # states on the current path (stops us from walking in circles)
    actions_taken = []                          # the moves along the current path
    expanded, peak, cutoff = 1, 1, False
    while frames:
        state, moves = frames[-1]               # the deepest state on the path
        a = next(moves, None)                   # its next untried move (None when all are tried)
        if a is None:                           # dead end: step back one level
            frames.pop()
            on_path.discard(state)
            if actions_taken:
                actions_taken.pop()
            continue
        child = P.result(state, a)
        if child in on_path:                    # would walk in a circle
            continue
        if P.is_goal(child):
            return "solved", actions_taken + [a], expanded, peak
        if len(frames) >= limit:                # the child would be deeper than we are allowed to go
            cutoff = True
            continue
        if memory_limit and len(frames) + 1 > memory_limit:   # keeping one more state on the path would break the memory limit
            cutoff = True
            continue
        actions_taken.append(a)                 # go one level deeper
        on_path.add(child)
        frames.append([child, iter(P.actions(child))])
        expanded += 1
        peak = max(peak, len(frames))           # memory = length of the current path
        if node_limit and expanded > node_limit:
            return "node_limit", None, expanded, peak
    return ("cutoff" if cutoff else "failure"), None, expanded, peak


# ======================================================================== 4. IDS
def ids(P, max_limit=500, node_limit=None, memory_limit=None, **_):
    """Iterative deepening: run DLS with limit 0, 1, 2, ... until it finds a plan. Little memory, repeated work.
    Memory is the length of the current path, so a memory limit L means: no path longer than L states."""
    total_expanded, peak = 0, 0
    for limit in range(max_limit + 1):
        if memory_limit and limit > memory_limit:          # a path of this depth would not fit in memory any more
            return "memory_limit", None, total_expanded, peak
        budget = None if not node_limit else node_limit - total_expanded      # expansions we may still use
        if budget is not None and budget <= 0:
            return "node_limit", None, total_expanded, peak
        status, plan, expanded, p = dls(P, limit, node_limit=budget, memory_limit=memory_limit)
        total_expanded += expanded
        peak = max(peak, p)
        if status == "solved":
            return "solved", plan, total_expanded, peak
        if status == "node_limit":
            return "node_limit", None, total_expanded, peak
        if status == "failure":                 # searched everything without any cut-off: no solution exists
            return "failure", None, total_expanded, peak
    return "cutoff", None, total_expanded, peak


# ======================================================================== 5. Greedy
def greedy(P, heuristic, node_limit=None, memory_limit=None, **_):
    """Greedy best-first: always expand the state that LOOKS closest to the goal (smallest h). Fast, not always cheapest."""
    start = P.initial_state()
    parent = {start: None}                      # found states (never revisited)
    heap = [(heuristic(start), 0, start)]       # sorted by h only
    counter = 1
    expanded = 0
    while heap:
        _, _, s = heapq.heappop(heap)
        if P.is_goal(s):
            return "solved", _build_plan(parent, s), expanded, len(parent)
        expanded += 1
        if node_limit and expanded > node_limit:
            return "node_limit", None, expanded, len(parent)
        for a in P.actions(s):
            t = P.result(s, a)
            if t in parent:
                continue
            parent[t] = (s, a)
            heapq.heappush(heap, (heuristic(t), counter, t))
            counter += 1
            if memory_limit and len(parent) > memory_limit:
                return "memory_limit", None, expanded, len(parent)
    return "failure", None, expanded, len(parent)


# ======================================================================== 6. A*
def astar(P, heuristic, node_limit=None, memory_limit=None, **_):
    """A*: always expand the state with the smallest f = g + h  (cost so far + guess of cost left).
    With an admissible heuristic it returns the CHEAPEST plan, exploring far fewer states than UCS."""
    start = P.initial_state()
    g = {start: 0}
    parent = {start: None}
    h0 = heuristic(start)
    heap = [(h0, h0, 0, start)]                 # (f, h, tie-breaker, state): ties are broken by smaller h
    counter = 1
    expanded = 0
    while heap:
        _, _, _, s = heapq.heappop(heap)
        cost = g[s]
        if P.is_goal(s):
            return "solved", _build_plan(parent, s), expanded, len(parent)
        expanded += 1
        if node_limit and expanded > node_limit:
            return "node_limit", None, expanded, len(parent)
        for a in P.actions(s):
            t = P.result(s, a)
            new_cost = cost + P.step_cost(s, a)
            if t not in g or new_cost < g[t]:   # new state or cheaper route: (re)open it
                g[t] = new_cost
                parent[t] = (s, a)
                h = heuristic(t)
                heapq.heappush(heap, (new_cost + h, h, counter, t))
                counter += 1
                if memory_limit and len(parent) > memory_limit:
                    return "memory_limit", None, expanded, len(parent)
    return "failure", None, expanded, len(parent)


# ======================================================================== runner
@dataclass
class Result:
    algorithm: str
    status: str                                 # solved / failure / cutoff / node_limit / memory_limit
    plan: Optional[list]
    cost: Optional[float]                       # true cost, re-computed by problem.check_plan
    moves: Optional[int]                        # number of moves in the plan
    expanded: int                               # nodes expanded
    peak_stored: int                            # most states kept at once
    runtime: float                              # seconds
    peak_memory_kb: Optional[float]             # real peak Python memory in KB


ALGORITHMS = {"BFS": bfs, "UCS": ucs, "DLS": dls, "IDS": ids, "Greedy": greedy, "A*": astar}


def solve(name, P, heuristic=None, measure_memory=True, **options):
    """Run one algorithm by name. Time is measured in one run, memory in a second run (tracemalloc slows code down)."""
    fn = ALGORITHMS[name]
    start = time.perf_counter()
    status, plan, expanded, stored = fn(P, heuristic=heuristic, **options)   # the real run, timed
    runtime = time.perf_counter() - start
    peak_kb = None
    if measure_memory:
        tracemalloc.start()                      # start counting memory
        fn(P, heuristic=heuristic, **options)    # second run, only for the memory number
        peak_kb = tracemalloc.get_traced_memory()[1] / 1024
        tracemalloc.stop()
    cost = moves = None
    if status == "solved":
        cost, final = P.check_plan(plan)         # replay the plan: raises an error if a move is illegal
        assert P.is_goal(final), "plan does not finish the delivery"
        moves = len(plan)
    return Result(name, status, plan, cost, moves, expanded, stored, runtime, peak_kb)
