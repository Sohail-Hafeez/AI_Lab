"""
Task 1: the arena. Builds random games, plays a game, counts replanning.

Game set-up (make_game): a random 7 x 7 window of our real city, with a vehicle, two stops (first one urgent) and a rival
at random open cells. Everything is seeded from the CMS IDs, so game k is always the same.
We keep a game only if the vehicle can reach both stops inside the window and the best tour (without any rival)
needs 6 to 12 moves. The time limit is that tour plus SLACK extra rounds.

play_game: each round the vehicle moves (it may SLIP), then the rival moves.
  Vehicle: searches with alpha-beta to a given depth and then follows the best line of play it found (the principal
           variation). It searches again ("replans") only when that plan stopped being valid:
              slip      the vehicle did not move where it wanted
              rival     the rival answered differently than the vehicle expected
              horizon   the plan simply ran out (this is normal planning, not a problem)
  Rival:   alpha-beta with its own evaluation, depth from the instance (5), searching every move.
  Slip:    with probability p the chosen move is replaced by a random other legal move.
"""
import hashlib
import random

import numpy as np

from .game import WindowGame
from .search import alphabeta, Counter
from .evaluation import make_vehicle_eval, make_rival_eval

SLACK = 8            # extra rounds on top of the best tour
SIZE = 7


def make_game(inst, cms_ids, k, salt="task1", slack=SLACK):
    key = "|".join(sorted(c.strip().upper() for c in cms_ids)) + f"|{salt}|{k}"
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))
    n = inst["grid_size"]
    grid = inst["grid"]
    while True:
        row0, col0 = (int(x) for x in rng.integers(0, n - SIZE + 1, size=2))
        free = [(r, c) for r in range(row0, row0 + SIZE) for c in range(col0, col0 + SIZE) if grid[r][c] >= 0]
        if len(free) < 12:
            continue
        pick = [free[int(i)] for i in rng.choice(len(free), 4, replace=False)]
        vehicle, s1, s2, rival = pick
        g = WindowGame(inst, row0, col0, vehicle, [s1, s2], rival, SIZE)
        v0, a, b = g.vehicle0, g.stops[0], g.stops[1]
        d1, d2 = g.steps_from(v0).get(a), g.steps_from(a).get(b)
        if d1 is None or d2 is None or not 6 <= d1 + d2 <= 12:
            continue
        if abs(g.rival0[0] - v0[0]) + abs(g.rival0[1] - v0[1]) < 3:
            continue
        g.rounds = d1 + d2 + slack
        return g


def _plan_steps(game, state, line):
    """From a principal variation make a list of (vehicle action, the state we expect to be in when we play it)."""
    steps, cur = [], state
    for side, action in line:
        if side == "V":
            steps.append((action, cur))
        cur = game.apply(cur, side, action)
    return steps


def play_game(game, vehicle_depth, weights=None, slip=0.27, rival_depth=5, seed=0, use_plan=True, record=False):
    """Play one game. Returns a dict with the outcome and the statistics."""
    rng = random.Random(seed)
    v_eval, r_eval = make_vehicle_eval(game, weights), make_rival_eval(game)
    state = game.initial_state()
    plan, slipped = [], False
    stats = {"searches": 0, "replan_slip": 0, "replan_rival": 0, "replan_horizon": 0, "slips": 0, "v_nodes": 0,
             "r_nodes": 0, "rounds": 0}
    path_v, path_r = [game.vehicle0], [game.rival0]
    while not game.status(state):
        # ---- vehicle turn: follow the plan if it is still valid, otherwise search again
        if use_plan and plan and plan[0][1] == state:
            action = plan.pop(0)[0]
        else:
            if stats["searches"] > 0:
                cause = "slip" if slipped else ("rival" if plan else "horizon")
                stats["replan_" + cause] += 1
            counter = Counter()
            _, line = alphabeta(game, state, vehicle_depth, "V", "V", v_eval, counter, order=True)
            stats["searches"] += 1
            stats["v_nodes"] += counter.nodes
            steps = _plan_steps(game, state, line)
            action = steps[0][0]
            plan = steps[1:]
        slipped = False
        if rng.random() < slip:                                      # the vehicle slips: another legal move happens
            others = [a for a in game.legal(state, "V") if a != action]
            if others:
                action, slipped = rng.choice(others), True
                stats["slips"] += 1
        state = game.apply(state, "V", action)
        path_v.append((state[0], state[1]))
        if game.status(state):
            break
        # ---- rival turn
        counter = Counter()
        _, line = alphabeta(game, state, rival_depth, "R", "R", r_eval, counter, order=True)
        stats["r_nodes"] += counter.nodes
        state = game.apply(state, "R", line[0][1])
        path_r.append((state[2], state[3]))
        stats["rounds"] += 1
    stats["outcome"] = game.status(state)
    stats["delivered"] = bin(state[4]).count("1")
    if record:
        stats["path_v"], stats["path_r"] = path_v, path_r
    return stats
