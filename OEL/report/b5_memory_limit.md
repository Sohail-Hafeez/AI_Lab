# OEL Part B, Task 5: IDS under a memory limit compared with A* (draft)

Memory unit: number of states kept at the same time. A* and UCS keep every state they have found; IDS keeps only the
current path. A memory limit L means the algorithm must stop if it needs more than L states. (script: b5_memory_limit.py)

## Experiment 1: our real city (best plan = 114 moves, cost 533)

| memory limit | A* (our heuristic) | UCS | IDS (300,000-expansion brake) |
|---|---|---|---|
| 500 | out of memory | out of memory | fits (17 states) but not finished |
| 1000 | out of memory | out of memory | fits (17 states) but not finished |
| 1700 | **solved**, needs 1622 | out of memory | fits but not finished |
| 8000 | solved | solved, needs 6731 | fits but not finished |

A* needs 1622 states, UCS 6731. IDS needs only 17 states at the point where it stopped, but the plan is 114 moves deep,
so IDS cannot finish: it repeats the shallow levels again and again and keeps no record of visited states.

## Experiment 2: a short delivery in the same city (start (15,21), stops (11,21) urgent and (14,24); best plan = 10 moves, cost 63)

| memory limit | A* | UCS | IDS |
|---|---|---|---|
| none | solved: 10 expanded, 23 states | solved: 144 expanded, 176 states | solved: 1208 expanded, 10 states |
| 10 | out of memory | out of memory | **solved** |
| 13 | out of memory | out of memory | **solved** |
| 20 | out of memory | out of memory | **solved** |
| 28 | solved | out of memory | solved |

Findings:
- IDS memory grows with the plan length only (10 states for a 10-move plan). A* memory grows with the number of states it explores (23 here, 1622 on the full city).
- Under a tight memory limit (10 to 20 states) A* and UCS fail, IDS still returns the optimal plan (same cost 63).
- The price of IDS is time: 1208 node expansions against 10 for A*, about 120 times more work, because it repeats the shallow levels.
- With enough memory, A* with a good heuristic is both the fastest and optimal. IDS only wins when memory is the scarce resource,
  and only when the plan is short.
