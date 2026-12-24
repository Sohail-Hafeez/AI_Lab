"""
OEL Part B, Task 2: the delivery task written as ONE search problem.

A search problem needs five things:
  state        - a snapshot of the situation
  actions      - what the agent may do from a state
  result       - the new state after an action
  step_cost    - the price of an action
  is_goal      - is the job finished?

Our three twists live inside these functions:
  one-way streets  -> actions()    (a move against an arrow is not offered)
  wind drift       -> step_cost()  (moving with the wind is cheaper, against it is dearer)
  parcel priority  -> result()     (a normal parcel is NOT delivered while an urgent one is waiting)

STATE = (row, column, delivered_mask)
  delivered_mask is a whole number used as a row of on/off switches (bits).
  Bit i is 1 when stop S(i+1) is delivered.
  Example: 0b000101 = 5 means S1 and S3 are delivered, the others are not.
"""

import json                                   # to read instance.json
import numpy as np                            # for the vectorised cost map (same idea as Task 1)

# The four moves: name -> (row change, column change). Rows grow downwards.
ACTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def load_instance(path="instance.json"):
    """Read the instance file (made by build_instance.py) into a dictionary."""
    with open(path) as f:                     # open the file
        return json.load(f)                   # turn the JSON text into a Python dictionary


class DeliveryProblem:
    """The delivery task as a search problem. Every search algorithm only talks to this class."""

    def __init__(self, inst):
        self.inst = inst                                              # keep the whole instance for later use
        self.n = inst["grid_size"]                                    # city side length (30)
        grid = np.array(inst["grid"])                                 # terrain table: -1 blocked, 0..3 terrain type

        # ---- cost map: price to ENTER each cell (same vectorised idea as Task 1) ----
        prices = np.array([inst["terrain_cost"][t] for t in inst["terrain_names"]], dtype=float)
        cost_map = np.where(grid < 0, np.inf, prices[np.clip(grid, 0, None)])
        # PROJECT EXTENSION (not in the OEL version): an optional table that multiplies the price of every cell.
        # Task 3 uses it for risk-aware costs: price * (1 + lambda * P(delay)). Every multiplier must be >= 1, so the
        # cheapest step can only get dearer and our heuristic stays admissible.
        multiplier = inst.get("cost_multiplier")
        if multiplier is not None:
            multiplier = np.array(multiplier, dtype=float)
            assert multiplier.min() >= 1.0, "cost multipliers must be at least 1"
            cost_map = cost_map * multiplier
        self.blocked = (grid < 0).tolist()                            # True where a cell is blocked (list of lists = fast lookup)
        self.cost = cost_map.tolist()                                 # price of every cell (inf for blocked)

        # ---- start, stops and priorities ----
        self.start = tuple(inst["start"])                             # depot cell (row, column)
        self.stops = [tuple(s) for s in inst["delivery_stops"]]       # the six stop cells
        self.stop_at = {cell: i for i, cell in enumerate(self.stops)} # quick lookup: cell -> stop number
        self.n_stops = len(self.stops)                                # 6
        self.full_mask = (1 << self.n_stops) - 1                      # all switches on = everything delivered (0b111111)
        self.urgent_mask = 0                                          # switches of the urgent stops only
        for i in inst["urgent_stops"]:                                # for each urgent stop number
            self.urgent_mask |= 1 << i                                # turn its switch on

        # ---- twist 1: one-way streets ----
        # For a one-way street src -> dst, the opposite move dst -> src is forbidden.
        self.forbidden = {(tuple(d), tuple(s)) for s, d in inst["one_way"]}

        # ---- twist 2: wind drift ----
        self.wind_vec = tuple(inst["wind"]["vector"])                 # direction the wind blows, as (row change, column change)
        self.wind_strength = inst["wind"]["strength"]                 # how strong it is (1)
        # Cheapest possible single step: cheapest terrain, with the wind helping. Needed later for heuristics.
        self.cheapest_step = min(prices) - self.wind_strength
        assert self.cheapest_step > 0, "wind too strong: a step would cost zero or less"   # costs must stay positive

    # ------------------------------------------------------------------ the five parts
    def initial_state(self):
        """The starting state: at the depot, nothing delivered."""
        return (self.start[0], self.start[1], 0)

    def is_goal(self, state):
        """Goal test: every parcel delivered."""
        return state[2] == self.full_mask                             # all switches on?

    def actions(self, state):
        """Legal moves from this state. Walls, city edges and one-way streets remove moves (twist 1)."""
        r, c, _ = state                                               # current position (we do not need the mask here)
        legal = []                                                    # list we will fill with legal action names
        for name, (dr, dc) in ACTIONS.items():                        # try each of the four moves
            nr, nc = r + dr, c + dc                                   # the cell we would enter
            if not (0 <= nr < self.n and 0 <= nc < self.n):           # outside the city?
                continue                                              # then this move is illegal
            if self.blocked[nr][nc]:                                  # a wall?
                continue                                              # illegal
            if ((r, c), (nr, nc)) in self.forbidden:                  # against a one-way arrow?
                continue                                              # illegal
            legal.append(name)                                        # all checks passed: the move is legal
        return legal

    def result(self, state, action):
        """New state after the action. Delivery happens automatically, but obeys parcel priority (twist 3)."""
        r, c, mask = state                                            # unpack the state
        dr, dc = ACTIONS[action]                                      # the move as a row/column change
        nr, nc = r + dr, c + dc                                       # the new position
        i = self.stop_at.get((nr, nc))                                # is there a stop in the new cell? (None if not)
        if i is not None and not (mask >> i) & 1:                     # a stop that is NOT yet delivered
            urgent_waiting = self.urgent_mask & ~mask                 # urgent stops still undelivered (0 = none waiting)
            is_urgent = (self.urgent_mask >> i) & 1                   # is THIS stop urgent?
            if is_urgent or urgent_waiting == 0:                      # urgent: always deliver. normal: only if no urgent waits
                mask |= 1 << i                                        # switch this stop's bit on = delivered
        return (nr, nc, mask)                                         # a normal stop met too early is just driven over

    def step_cost(self, state, action):
        """Price of one move = terrain price of the entered cell, adjusted by the wind (twist 2)."""
        r, c, _ = state
        dr, dc = ACTIONS[action]
        nr, nc = r + dr, c + dc
        with_wind = dr * self.wind_vec[0] + dc * self.wind_vec[1]     # +1 moving with the wind, -1 against it, 0 sideways
        return self.cost[nr][nc] - self.wind_strength * with_wind     # with the wind cheaper, against it dearer

    # ------------------------------------------------------------------ helpers
    def delivered_list(self, mask):
        """Readable list of delivered stop names, e.g. [S1, S3]."""
        return [f"S{i + 1}" for i in range(self.n_stops) if (mask >> i) & 1]

    def true_costs(self):
        """TEST TOOL (not a search algorithm used for solving). Explore EVERY reachable state and compute the TRUE
        cheapest cost to finish from each of them (Dijkstra run backwards from the goal states).
        Returns (states, edges, hstar). Used to check heuristics: a heuristic is admissible if h(s) <= hstar[s] everywhere."""
        import heapq                                              # priority queue for the backwards Dijkstra
        from collections import deque                             # queue for the exploration
        s0 = self.initial_state()
        states, edges, queue = {s0}, [], deque([s0])              # all states found, all moves (from, to, cost), waiting states
        while queue:
            s = queue.popleft()
            for a in self.actions(s):
                t = self.result(s, a)
                edges.append((s, t, self.step_cost(s, a)))
                if t not in states:
                    states.add(t)
                    queue.append(t)
        reverse = {}                                              # for each state: who can reach it, and at what cost
        for s, t, c in edges:
            reverse.setdefault(t, []).append((s, c))
        hstar = {s: float("inf") for s in states}                 # true cost-to-go (infinity = goal unreachable)
        heap = [(0, s) for s in states if self.is_goal(s)]        # start from every goal state
        for _, s in heap:
            hstar[s] = 0
        heapq.heapify(heap)
        while heap:
            d, t = heapq.heappop(heap)
            if d > hstar[t]:
                continue
            for s, c in reverse.get(t, []):
                if d + c < hstar[s]:
                    hstar[s] = d + c
                    heapq.heappush(heap, (d + c, s))
        return states, edges, hstar

    def check_plan(self, plan):
        """Replay a list of actions from the start. Return (total cost, final state). Raise an error if a move is illegal.
        We will use this to double-check every algorithm's answer."""
        state, total = self.initial_state(), 0                        # begin at the start with zero cost
        for a in plan:                                                # replay each action
            if a not in self.actions(state):                          # not allowed here?
                raise ValueError(f"illegal action {a} at {state}")
            total += self.step_cost(state, a)                         # add its price
            state = self.result(state, a)                             # move on
        return total, state
