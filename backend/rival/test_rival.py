"""
Task 1 tests. Run from the Project folder:   venv\Scripts\python.exe -m backend.rival.test_rival
Each check prints OK or stops with an error.
"""
import random

from ..planner import load_instance
from ..identity import CMS_IDS, STAMP
from ..oel.problem import ACTIONS
from .arena import make_game, play_game
from .game import WIN, LOSS, DRAW
from .search import minimax, alphabeta, Counter
from .evaluation import make_vehicle_eval, make_rival_eval

inst = load_instance()
games = [make_game(inst, CMS_IDS, k, salt="test") for k in range(5)]     # five test games (not the evaluation ones)


def check(name, ok):
    print(("OK   " if ok else "FAIL ") + name)
    assert ok, name


# 1. the status rules: catch = loss, all delivered = win, time over = draw
g = games[0]
s = g.initial_state()
check("start state is not finished", g.status(s) is None)
check("same cell = loss", g.status((1, 1, 1, 1, 0, 5)) == "loss")
check("all delivered = win", g.status((1, 1, 3, 3, g.full, 5)) == "win")
check("no rounds left = draw", g.status((1, 1, 3, 3, 0, 0)) == "draw")
check("catch is checked before win", g.status((1, 1, 1, 1, g.full, 5)) == "loss")
check("terminal values flip for the rival",
      g.terminal_value("win", "R") == -WIN and g.terminal_value("loss", "R") == -LOSS and g.terminal_value("draw", "V") == DRAW)

# 2. legal moves respect walls, one-way streets and occupied cells
ok = True
for g in games:
    st = g.initial_state()
    for side in ("V", "R"):
        pos = (st[0], st[1]) if side == "V" else (st[2], st[3])
        for a in g.legal(st, side):
            if a == "stay":
                continue
            nr, nc = pos[0] + ACTIONS[a][0], pos[1] + ACTIONS[a][1]
            if not (0 <= nr < g.size and 0 <= nc < g.size) or inst["grid"][g.row0 + nr][g.col0 + nc] < 0:
                ok = False
check("legal moves never enter a wall or leave the window", ok)
st = g.initial_state()
vr, vc = st[0], st[1]
adj = [(vr + ACTIONS[a][0], vc + ACTIONS[a][1], a) for a in ACTIONS]
for (r, c, a) in adj:                                                    # put the rival next to the vehicle
    if (r, c) != (vr, vc) and a in g.P.actions((vr, vc, 0)):
        st2 = (vr, vc, r, c, 0, 10)
        check("vehicle cannot step onto the rival", a not in g.legal(st2, "V"))
        break

# 3. delivery and priority: the normal stop (index 1) does not count while the urgent stop (index 0) is open
g = games[0]
s1 = (g.stops[1][0], g.stops[1][1], 0, 0, 0, 5)
check("normal stop is not delivered before the urgent one", g.apply(s1, "V", "stay")[4] == 0 and
      all(g.apply(s1, "V", a)[4] == 0 for a in g.legal(s1, "V")))

# 4. Alpha-Beta gives the SAME value as Minimax (plain version also the same best move), on many random states
rng = random.Random(7)
n_checked, same_move = 0, 0
for g in games:
    ev, rev = make_vehicle_eval(g), make_rival_eval(g)
    s = g.initial_state()
    for _ in range(6):                                                   # walk a few random steps to get varied states
        for depth in (1, 2, 3, 4):
            for side, who, fn in (("V", "V", ev), ("R", "R", rev)):
                c1, c2, c3 = Counter(), Counter(), Counter()
                v1, l1 = minimax(g, s, depth, side, who, fn, c1)
                v2, l2 = alphabeta(g, s, depth, side, who, fn, c2)
                v3, l3 = alphabeta(g, s, depth, side, who, fn, c3, order=True)
                assert abs(v1 - v2) < 1e-9 and abs(v1 - v3) < 1e-9, (v1, v2, v3)
                assert l1 == l2, "plain alpha-beta must pick the same line as minimax"
                assert c2.nodes <= c1.nodes
                n_checked += 1
        a = rng.choice(g.legal(s, "V"))
        s = g.apply(s, "V", a)
        if g.status(s):
            break
        s = g.apply(s, "R", rng.choice(g.legal(s, "R")))
        if g.status(s):
            break
check(f"alpha-beta value = minimax value on {n_checked} searches (and the same best line without ordering)", True)

# 5. a game always ends and the replan counts add up
for i, g in enumerate(games):
    r = play_game(g, 3, seed=i)
    check(f"game {i} ends ({r['outcome']}, {r['rounds']} rounds)", r["outcome"] in ("win", "loss", "draw") and r["rounds"] <= g.rounds)
    check(f"game {i} replans add up: searches = 1 + slip + rival + horizon",
          r["searches"] == 1 + r["replan_slip"] + r["replan_rival"] + r["replan_horizon"])
r0 = play_game(games[0], 3, slip=0.0, seed=1)
check("with no slip there is no slip-replanning", r0["replan_slip"] == 0 and r0["slips"] == 0)
check("same seed gives the same game", play_game(games[1], 3, seed=5) == play_game(games[1], 3, seed=5))
print("\nAll Task 1 checks passed.   " + STAMP)
