"""
Task 2, part 2: the two CSP solvers, written from scratch (no CSP library).

1. backtracking(...)  : depth-first search that gives one parcel a (vehicle, slot) at a time.
       MRV (minimum remaining values): always pick next the parcel with the FEWEST options left (the most stuck one first).
       Forward checking: after every assignment, delete the options of the other parcels that now break a rule;
                         if some parcel has no option left, undo at once (don't wait to find out later).
   Real-life picture: filling a Sudoku. Start with the square that has only 2 possible digits, cross out digits in its row,
   and if some square has no digit left, you know you made a mistake earlier.
2. min_conflicts(...) : local search. Start with a complete but bad timetable (random), then repeat: take a parcel that is part of a
   broken rule and move it to the (vehicle, slot) that breaks the fewest rules.  A little randomness avoids getting stuck.
   Real-life picture: shuffling lessons in a timetable that has clashes, always fixing the worst clash first.

"Assignments tried" in the report = how many times the solver gave a parcel a value.
"""
import random
import time


# ====================================================================================================== backtracking
class Stop(Exception):
    """Raised when the time or assignment limit is reached."""


def backtracking(csp, mrv=True, forward_checking=True, time_limit=60.0, max_assignments=10**9, seed=0):
    rng = random.Random(seed)
    n = csp.n
    assignment = {}                                           # parcel -> (vehicle, slot)
    domains = [list(d) for d in csp.domains]                  # remaining options of every parcel
    load, used = {}, {}                                       # load[(v, s)] = parcels there; used = same keys with counts
    stats = {"assignments": 0, "backtracks": 0, "nodes": 0}
    t0 = time.time()

    def certain_starts_ok():
        """Cheap but SAFE test of rule (e): count the depot starts that can no longer disappear. If even these are too many, fail now.
        A start (v, s) is certain when v delivers in s, not in s-1, and no unassigned parcel can still deliver in (v, s-1)."""
        possible = set()                                      # (v, s) cells that some unassigned parcel could still fill
        for j in range(n):
            if j not in assignment:
                possible.update(domains[j])
        starts = [0] * csp.slots
        for (v, s) in used:
            if (v, s - 1) not in used and (v, s - 1) not in possible:
                starts[s] += 1
        return all(k <= csp.depot_limit for k in starts)

    def consistent_with_assigned(i, a):
        """Plain check (used when forward checking is off): does value a clash with parcels that already have a value?"""
        if load.get(a, 0) >= csp.capacity:
            return False
        return all(csp.pair_ok(i, a, j, b) for j, b in assignment.items())

    def choose_variable():
        free = [j for j in range(n) if j not in assignment]
        if not mrv:
            return free[0]                                    # fixed order: parcel 0, 1, 2 ...
        return min(free, key=lambda j: (len(domains[j]), j))  # MRV: fewest options left; ties by number

    def search():
        if len(assignment) == n:
            return True
        if time.time() - t0 > time_limit or stats["assignments"] >= max_assignments:
            raise Stop
        stats["nodes"] += 1
        i = choose_variable()
        options = list(domains[i])
        for a in options:
            if not forward_checking and not consistent_with_assigned(i, a):
                continue
            # ---- assign
            stats["assignments"] += 1
            assignment[i] = a
            load[a] = load.get(a, 0) + 1
            used[a] = used.get(a, 0) + 1
            removed = []                                      # what forward checking deletes, so we can put it back
            ok = True
            if forward_checking:
                for j in range(n):
                    if j in assignment:
                        continue
                    keep = []
                    for b in domains[j]:
                        full = b == a and load[a] >= csp.capacity          # rule (c): this slot of this vehicle is now full
                        if not full and csp.pair_ok(i, a, j, b):
                            keep.append(b)
                    if len(keep) != len(domains[j]):
                        removed.append((j, domains[j]))
                        domains[j] = keep
                        if not keep:                                       # a parcel has no option left: dead end
                            ok = False
                            break
            if ok and not certain_starts_ok():                             # rule (e)
                ok = False
            if ok and search():
                return True
            # ---- undo
            stats["backtracks"] += 1
            for j, old in removed:
                domains[j] = old
            load[a] -= 1
            used[a] -= 1
            if used[a] == 0:
                del used[a]
            del assignment[i]
        return False

    try:
        found = search()
        status = "solved" if found else "unsatisfiable"
    except Stop:
        status = "limit"
    stats["time"] = time.time() - t0
    return status, (dict(assignment) if status == "solved" else None), stats


# ====================================================================================================== min-conflicts
def min_conflicts(csp, max_steps=20000, restarts=20, noise=0.05, time_limit=120.0, seed=0):
    rng = random.Random(seed)
    n = csp.n
    stats = {"assignments": 0, "evaluations": 0, "restarts": 0, "steps": 0, "best_conflicts": None}
    t0 = time.time()

    def depot_excess(cnt):
        """Total number of depot starts above the limit (rule e). cnt[(v, s)] = parcels there."""
        total = 0
        for s in range(csp.slots):
            k = sum(1 for v in range(csp.vehicles) if cnt.get((v, s), 0) > 0 and cnt.get((v, s - 1), 0) == 0)
            total += max(0, k - csp.depot_limit)
        return total

    def pair_conflicts(i, a, cur):
        return sum(1 for j in range(n) if j != i and cur[j][0] == a[0] and not csp.pair_ok(i, a, j, cur[j]))

    best_overall = None
    for attempt in range(restarts):
        stats["restarts"] = attempt + 1
        cur = [rng.choice(d) for d in csp.domains]                          # a random, probably bad, timetable
        stats["assignments"] += n
        cnt = {}
        for a in cur:
            cnt[a] = cnt.get(a, 0) + 1
        pconf = [pair_conflicts(i, cur[i], cur) for i in range(n)]          # pair conflicts of every parcel (kept up to date)
        for step in range(max_steps):
            if time.time() - t0 > time_limit:
                break
            # ---- which parcels are in trouble?  pair conflict, overloaded vehicle-slot, or part of an over-limit depot slot
            over_slots = set()
            for s in range(csp.slots):
                k = [v for v in range(csp.vehicles) if cnt.get((v, s), 0) > 0 and cnt.get((v, s - 1), 0) == 0]
                if len(k) > csp.depot_limit:
                    over_slots.add(s)
            bad = [i for i in range(n) if pconf[i] > 0 or cnt[cur[i]] > csp.capacity or cur[i][1] in over_slots]
            total = sum(pconf) // 2 + sum(max(0, c - csp.capacity) for c in cnt.values()) + depot_excess(cnt)
            if stats["best_conflicts"] is None or total < stats["best_conflicts"]:
                stats["best_conflicts"] = total
                best_overall = list(cur)
            if total == 0:
                stats["steps"] += step
                stats["time"] = time.time() - t0
                return "solved", dict(enumerate(cur)), stats
            i = rng.choice(bad)                                              # take a random troubled parcel
            old = cur[i]
            if rng.random() < noise:                                         # sometimes a random move, to escape traps
                new = rng.choice(csp.domains[i])
            else:                                                            # otherwise the value with the fewest conflicts
                best_val, best_score = [], None
                cnt[old] -= 1                                                # take the parcel out while we compare
                for a in csp.domains[i]:
                    stats["evaluations"] += 1
                    cnt[a] = cnt.get(a, 0) + 1
                    score = pair_conflicts(i, a, cur) + max(0, cnt[a] - csp.capacity) + depot_excess(cnt)
                    cnt[a] -= 1
                    if best_score is None or score < best_score:
                        best_val, best_score = [a], score
                    elif score == best_score:
                        best_val.append(a)
                cnt[old] += 1
                new = rng.choice(best_val)
            if new != old:
                stats["assignments"] += 1
                for j in range(n):                                           # update the pair-conflict counters of the others
                    if j != i and cur[j][0] == old[0] and not csp.pair_ok(i, old, j, cur[j]):
                        pconf[j] -= 1
                    if j != i and cur[j][0] == new[0] and not csp.pair_ok(i, new, j, cur[j]):
                        pconf[j] += 1
                cnt[old] -= 1
                cnt[new] = cnt.get(new, 0) + 1
                cur[i] = new
                pconf[i] = pair_conflicts(i, new, cur)
        stats["steps"] += max_steps
        if time.time() - t0 > time_limit:
            break
    stats["time"] = time.time() - t0
    return "failed", dict(enumerate(best_overall)) if best_overall else None, stats
