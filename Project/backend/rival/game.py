"""
Task 1: the small two-player game.

A 7 x 7 window of our real city. Two players move in turns, the VEHICLE first, then the RIVAL (one "round" = both moved).
  vehicle : must deliver two parcels, the first stop is URGENT (our OEL priority twist), before the rounds run out
  rival   : tries to stop it (type and search depth come from the instance: a "blocker" searching 5 plies)

City rules are the OEL rules, because the window is a cropped OEL instance handled by the OEL planner:
  walls, one-way streets, terrain prices, wind drift, parcel priority.

STATE = (vr, vc, rr, rc, mask, rounds_left)   (positions are inside the window, 0..6)
SIDE  = "V" (vehicle) or "R" (rival), the player whose turn it is.

Game end:   LOSS  the rival stands on the vehicle's cell (it caught the vehicle)
            WIN   both parcels delivered
            DRAW  rounds ran out with a parcel still undelivered
"""
from collections import deque

from ..planner import Planner
from ..oel.problem import ACTIONS

WIN, LOSS, DRAW = 10_000, -10_000, -2_000      # values from the VEHICLE's point of view (the rival uses the negative)


class WindowGame:
    def __init__(self, inst, row0, col0, vehicle, stops, rival, size=7, rounds=20):
        n = size
        self.row0, self.col0, self.size, self.rounds = row0, col0, n, rounds
        inside = lambda c: row0 <= c[0] < row0 + n and col0 <= c[1] < col0 + n
        local = lambda c: (c[0] - row0, c[1] - col0)
        self.vehicle0, self.rival0 = local(vehicle), local(rival)
        self.stops = [local(s) for s in stops]
        small = {                                                           # the window as a (cropped) OEL instance
            "grid_size": n,
            "grid": [list(row[col0:col0 + n]) for row in inst["grid"][row0:row0 + n]],
            "terrain_names": inst["terrain_names"], "terrain_cost": inst["terrain_cost"],
            "start": list(self.vehicle0), "delivery_stops": [list(s) for s in self.stops],
            "urgent_stops": [0],                                            # the first stop is urgent
            "wind": inst["wind"],
            "one_way": [[list(local(tuple(s))), list(local(tuple(d)))]
                        for s, d in inst["one_way"] if inside(tuple(s)) and inside(tuple(d))],
        }
        self.planner = Planner(small)                                       # the OEL planner on the window: cost(a, b)
        self.P = self.planner.P                                             # the OEL problem: legal moves, delivery, priority
        self.n_stops = len(self.stops)
        self.full = (1 << self.n_stops) - 1
        self.urgent_mask = 1                                                # stop 0 is urgent
        self.stop_at = {c: i for i, c in enumerate(self.stops)}
        self._steps = {}

    # ---------------------------------------------------------------- basic facts
    def initial_state(self):
        return (self.vehicle0[0], self.vehicle0[1], self.rival0[0], self.rival0[1], 0, self.rounds)

    def cost(self, a, b):
        """Cheapest travel cost a -> b inside the window (OEL cost function)."""
        return self.planner.cost(a, b)

    def steps_from(self, src):
        """Number of MOVES (not cost) from src to every reachable cell inside the window (BFS)."""
        if src not in self._steps:
            dist, queue = {src: 0}, deque([src])
            while queue:
                cell = queue.popleft()
                for a in self.P.actions((cell[0], cell[1], 0)):
                    nxt = (cell[0] + ACTIONS[a][0], cell[1] + ACTIONS[a][1])
                    if nxt not in dist:
                        dist[nxt] = dist[cell] + 1
                        queue.append(nxt)
            self._steps[src] = dist
        return self._steps[src]

    def targets(self, mask):
        """Undelivered stops in the order they must be delivered (urgent first)."""
        left = [i for i in range(self.n_stops) if not (mask >> i) & 1]
        left.sort(key=lambda i: (not (self.urgent_mask >> i) & 1, i))
        return left

    # ---------------------------------------------------------------- rules
    def status(self, state):
        """None while the game goes on, otherwise 'win', 'loss' or 'draw' (for the vehicle)."""
        vr, vc, rr, rc, mask, left = state
        if (vr, vc) == (rr, rc):
            return "loss"
        if mask == self.full:
            return "win"
        if left <= 0:
            return "draw"
        return None

    def terminal_value(self, status, maximizer):
        v = {"win": WIN, "loss": LOSS, "draw": DRAW}[status]
        return v if maximizer == "V" else -v

    def legal(self, state, side):
        """Legal moves of the player to move: the four moves that respect walls and one-way streets, plus 'stay'.
        The vehicle may not step onto the rival's cell (it is occupied); the rival may step onto the vehicle (a catch)."""
        vr, vc, rr, rc, mask, _ = state
        if side == "V":
            acts = [a for a in self.P.actions((vr, vc, mask))
                    if (vr + ACTIONS[a][0], vc + ACTIONS[a][1]) != (rr, rc)]
        else:
            acts = list(self.P.actions((rr, rc, 0)))
        return acts + ["stay"]

    def apply(self, state, side, action):
        """The state after 'side' plays 'action'. Delivery and parcel priority are done by the OEL result()."""
        vr, vc, rr, rc, mask, left = state
        if side == "V":
            if action != "stay":
                vr, vc, mask = self.P.result((vr, vc, mask), action)
            return (vr, vc, rr, rc, mask, left)
        if action != "stay":
            rr, rc = rr + ACTIONS[action][0], rc + ACTIONS[action][1]
        return (vr, vc, rr, rc, mask, left - 1)                             # one round is over after the rival moved

    def step_cost(self, state, action):
        """OEL price of a vehicle move (terrain and wind); 'stay' costs nothing."""
        return 0.0 if action == "stay" else self.P.step_cost((state[0], state[1], state[4]), action)
