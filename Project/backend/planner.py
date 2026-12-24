"""
Step 1 of the project: the OEL code wrapped as two simple plugs that every other part calls.

    planner.cost(a, b)                 cheapest travel cost from cell a to cell b
    planner.plan(start, goals, urgent) the cheapest route that visits all goals (A* with our own heuristic)

Both use the real OEL city with its twists (one-way streets, wind drift, parcel priority).
The planner can also work with CHANGED costs, which later tasks need:
    multiplier : table (n x n, every value >= 1) that multiplies the price of each cell   -> Task 3 risk-aware costs
    closed     : cells that are blocked (for example a road closure)                       -> Task 4 disruptions
"""
import copy
import json
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .oel.problem import DeliveryProblem, ACTIONS
from .oel.heuristics import h_own, _distances_to
from .oel.algorithms import astar

Cell = Tuple[int, int]
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_instance(path: Optional[str] = None) -> dict:
    """The OEL instance (city, twists, stops). Same file as in the OEL submission."""
    with open(path or os.path.join(DATA, "instance.json")) as f:
        return json.load(f)


def load_project_settings(path: Optional[str] = None) -> dict:
    """The project settings made by  oel_instance.py --project  (fleet, capacity, risk lambda, disruptions ...)."""
    with open(path or os.path.join(DATA, "project_settings.json")) as f:
        return json.load(f)


@dataclass
class Route:
    """The answer of plan()."""
    feasible: bool                          # False if some goal cannot be reached
    cost: float                             # total travel cost (inf if not feasible)
    cells: List[Cell] = field(default_factory=list)      # every cell visited, from start to the last delivery
    actions: List[str] = field(default_factory=list)     # the moves (up/down/left/right)
    order: List[Cell] = field(default_factory=list)      # goals in the order they are delivered
    expanded: int = 0                       # nodes A* expanded (for reports)


class Planner:
    """The OEL planner with an optional cost table and closed cells."""

    def __init__(self, instance: Optional[dict] = None, multiplier=None, closed=()):
        inst = copy.deepcopy(instance if instance is not None else load_instance())
        for r, c in closed:                                  # a closed road = the cell becomes a wall
            inst["grid"][r][c] = -1
        if multiplier is not None:
            inst["cost_multiplier"] = [list(map(float, row)) for row in multiplier]
        self.inst = inst
        self.size = inst["grid_size"]
        self.P = DeliveryProblem(inst)                       # the OEL search problem on the (possibly changed) city
        self._dist = {}                                      # cache: target cell -> table of exact costs to reach it

    # ------------------------------------------------------------------ plug 1
    def cost(self, a: Cell, b: Cell) -> float:
        """Cheapest cost to travel from cell a to cell b (infinity if b cannot be reached).
        Uses exact backwards Dijkstra from b (walls, prices, one-way streets, wind and risk included); cached per target."""
        a, b = tuple(a), tuple(b)
        if self.P.blocked[b[0]][b[1]] or self.P.blocked[a[0]][a[1]]:
            return float("inf")
        if b not in self._dist:
            self._dist[b] = _distances_to(self.P, b)
        return self._dist[b][a[0]][a[1]]

    # ------------------------------------------------------------------ plug 2
    def plan(self, start: Cell, goals: List[Cell], urgent=()) -> Route:
        """Cheapest route from start that delivers every goal (any order, urgent goals first).
        Uses A* with our own heuristic on the OEL problem, so all twists apply."""
        start = tuple(start)
        goals = list(dict.fromkeys(tuple(g) for g in goals if tuple(g) != start))    # drop repeats and the start cell
        if not goals:
            return Route(True, 0.0, [start])
        if any(self.P.blocked[g[0]][g[1]] for g in goals) or self.P.blocked[start[0]][start[1]]:
            return Route(False, float("inf"))
        sub = copy.deepcopy(self.inst)                       # same city, but our start and our goals
        sub["start"] = list(start)
        sub["delivery_stops"] = [list(g) for g in goals]
        urgent = {tuple(u) for u in urgent}
        sub["urgent_stops"] = [i for i, g in enumerate(goals) if g in urgent]
        P = DeliveryProblem(sub)
        status, actions, expanded, _ = astar(P, heuristic=h_own(P))
        if status != "solved":
            return Route(False, float("inf"), expanded=expanded)
        state, cells, order = P.initial_state(), [start], []
        for a in actions:                                    # replay the plan to list cells and the delivery order
            new = P.result(state, a)
            if new[2] != state[2]:                           # a parcel was delivered in this step
                order.append(goals[(new[2] ^ state[2]).bit_length() - 1])
            cells.append((new[0], new[1]))
            state = new
        total, _ = P.check_plan(actions)                     # the checker recomputes the true cost and rejects illegal moves
        return Route(True, total, cells, actions, order, expanded)

    def route_in_order(self, start: Cell, goals: List[Cell]) -> Route:
        """Visit the goals in the GIVEN order (used when the schedule fixes the order): one plan() per leg."""
        cells, actions, total, here, expanded = [tuple(start)], [], 0.0, tuple(start), 0
        for g in goals:
            leg = self.plan(here, [g])
            if not leg.feasible:
                return Route(False, float("inf"))
            cells += leg.cells[1:]
            actions += leg.actions
            total += leg.cost
            expanded += leg.expanded
            here = tuple(g)
        return Route(True, total, cells, actions, [tuple(g) for g in goals], expanded)
