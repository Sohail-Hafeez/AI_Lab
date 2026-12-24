# OEL Part B, Task 3: Our heuristic (draft)

## Name: priority-aware tour bound

h(state) = d(position, first group) + MST(urgent stops left) + J + MST(normal stops left)

- d(x, S) = exact cheapest cost from cell x to the nearest stop in S (walls, terrain, one-way streets and wind included).
  Computed once before the search by running Dijkstra backwards from each stop.
- Groups: the urgent stops that are still undelivered come first, then the normal ones.
  If no urgent stop is left, the first group is the normal stops.
- D(i, j) = exact cheapest cost from stop i to stop j. Link price w(i, j) = min(D(i, j), D(j, i)).
- MST(S) = cost of the cheapest set of links joining all stops in S (minimum spanning tree with the prices w).
- J = min over urgent a and normal b of D(a, b): the cheapest jump from the urgent group to the normal group.
  (J is 0 if one of the two groups is empty.)
- If everything is delivered, h = 0.

It differs from the textbook baselines (Manhattan distance, distance to the farthest stop) because it uses
exact shortest-path costs under our twists, a tour bound over all remaining stops, and the priority rule.

## Proof that it is admissible (never above the true remaining cost)

Take any state and any plan that finishes the delivery. Write the stops in the order in which the plan delivers them.
Because of parcel priority, all urgent stops come first: u1, ..., uk, then the normal stops n1, ..., nm.

1. A parcel is delivered only by entering its stop, so between two deliveries the plan travels from one stop to the next.
   That part of the plan costs at least the exact cheapest cost D between those two stops.
   The same holds for the first leg from the current position to the first stop: at least d(position, u1).
2. Total cost of the plan >= d(position, u1) + sum D(u_i, u_{i+1}) + D(u_k, n1) + sum D(n_i, n_{i+1}).
3. The chain u1 ... uk touches every remaining urgent stop, so it is a spanning tree of them. Since each link of the chain costs
   at least w (the minimum of the two directions), sum D(u_i, u_{i+1}) >= MST(urgent). The same holds for the normal stops.
4. d(position, u1) >= d(position, urgent group), and D(u_k, n1) >= J by definition of J as a minimum.
5. Therefore total cost >= h(state). If no urgent stop is left the same argument works with the normal group only.
   Dropping a term (ablation variants) only lowers h, so those variants stay admissible too.

Hence h never over-guesses, and A* returns the cheapest plan. Wind is already inside D and d, because the step price of
each move is the same function used by the search problem.

## Consistency (tested on our instance)
Consistent means h(s) <= step cost + h(next state) for every move. We checked all 37,531 moves between all 13,104 reachable
states: 0 violations. We also compared h with the true cost-to-go h* of every state: h never exceeds h* (admissible on all states).

## Measured results (instance 41bb3ef8, optimal cost 533)

| A* heuristic | h(start) | avg h/h* | nodes expanded | time ms | memory KB |
|---|---|---|---|---|---|
| zero | 0 | 0.00 | 6572 | 112 | 1311 |
| nearest stop | 32 | 0.17 | 5811 | 177 | 1289 |
| farthest stop | 74 | 0.25 | 4986 | 143 | 764 |
| ours (full) | 418 | 0.88 | 1675 | 32 | 223 |
| ours without priority split | 352 | 0.85 | 2142 | 47 | 218 |
| ours without MST term | 81 | 0.51 | 3808 | 128 | 596 |

Notes: ours is the closest guess to the truth (88% of the real remaining cost on average), so A* expands about 3x fewer
states than with the best baseline. The priority split and the MST term each help (ablation).
18 of the 13,104 states are traps (one-way pockets from which the goal is unreachable); our heuristic returns infinity there.
