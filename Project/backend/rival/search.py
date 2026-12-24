"""
Task 1: Minimax and Alpha-Beta pruning, written from scratch.

Both search the game tree of game.py to a fixed DEPTH counted in plies (one ply = one move of one player).
The player the search works for is the MAXIMIZER ("V" or "R"). The other player is assumed to play the move
that is worst for the maximizer (minimizer). At depth 0 a static evaluation function gives the value.

Every call counts as one NODE, so we can compare how much work each method does.

    minimax(...)      : looks at every move.
    alphabeta(...)    : same answer, but skips moves that cannot change the result (alpha >= beta).
                        order=True tries the most promising moves first (cut-offs come sooner). The static
                        evaluations that this ordering needs are counted as nodes too, so the comparison is fair.
Each function returns (value, principal variation) where the principal variation is the best line of play:
a list of (side, action).
"""


class Counter:
    def __init__(self):
        self.nodes = 0


def minimax(game, state, depth, side, maximizer, eval_fn, counter):
    counter.nodes += 1
    status = game.status(state)
    if status:                                              # the game is over here
        return game.terminal_value(status, maximizer), []
    if depth == 0:                                          # horizon: use the evaluation function
        return eval_fn(state), []
    other = "R" if side == "V" else "V"
    maximizing = side == maximizer
    best_value, best_line = None, []
    for action in game.legal(state, side):
        value, line = minimax(game, game.apply(state, side, action), depth - 1, other, maximizer, eval_fn, counter)
        if best_value is None or (value > best_value if maximizing else value < best_value):
            best_value, best_line = value, [(side, action)] + line
    return best_value, best_line


def alphabeta(game, state, depth, side, maximizer, eval_fn, counter, alpha=-float("inf"), beta=float("inf"), order=False):
    counter.nodes += 1
    status = game.status(state)
    if status:
        return game.terminal_value(status, maximizer), []
    if depth == 0:
        return eval_fn(state), []
    other = "R" if side == "V" else "V"
    maximizing = side == maximizer
    actions = game.legal(state, side)
    if order and depth > 1:                                  # try the most promising moves first
        scored = []
        for a in actions:
            child = game.apply(state, side, a)
            counter.nodes += 1                               # the static evaluation used for ordering counts as work
            status = game.status(child)
            v = game.terminal_value(status, maximizer) if status else eval_fn(child)
            scored.append((v, a))
        scored.sort(key=lambda x: x[0], reverse=maximizing)  # stable sort keeps the original order for equal values
        actions = [a for _, a in scored]
    best_value, best_line = None, []
    for action in actions:
        value, line = alphabeta(game, game.apply(state, side, action), depth - 1, other, maximizer, eval_fn,
                                counter, alpha, beta, order)
        if best_value is None or (value > best_value if maximizing else value < best_value):
            best_value, best_line = value, [(side, action)] + line
        if maximizing:
            alpha = max(alpha, best_value)
        else:
            beta = min(beta, best_value)
        if alpha >= beta:                                    # the other player will never allow this branch: cut it off
            break
    return best_value, best_line
