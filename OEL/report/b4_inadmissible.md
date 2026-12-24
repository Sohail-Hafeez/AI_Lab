# OEL Part B, Task 4: a faster but inadmissible heuristic returns a worse plan (draft)

Method: weighted A*. We multiply our admissible heuristic by a weight w > 1: h_fast(s) = w * h(s).
For w > 1 the heuristic over-guesses on many states, so it is inadmissible and A* is no longer guaranteed to be optimal.
"Over-guessed" = number of states where h_fast(s) is larger than the true cost-to-go h*(s) (computed for all 13,086 states
from which the goal is reachable).

Instance 41bb3ef8, optimal cost 533 (script: b4_inadmissible.py).

| weight w | admissible | states over-guessed | plan cost | gap | gap % | moves | nodes expanded | time ms |
|---|---|---|---|---|---|---|---|---|
| 1.00 | yes | 0 / 13086 | 533 | 0 | 0.0% | 114 | 1675 | 44 |
| 1.10 | no | 6992 / 13086 | 533 | 0 | 0.0% | 114 | 1355 | 41 |
| 1.25 | no | 8535 / 13086 | 533 | 0 | 0.0% | 114 | 1245 | 70 |
| 1.50 | no | 10762 / 13086 | 533 | 0 | 0.0% | 114 | 877 | 37 |
| 2.00 | no | 12218 / 13086 | 533 | 0 | 0.0% | 114 | 639 | 22 |
| **3.00** | no | 12394 / 13086 | **588** | **55** | **10.3%** | 123 | 800 | 26 |
| 5.00 | no | 12394 / 13086 | 596 | 63 | 11.8% | 123 | 812 | 21 |

Headline case (w = 3): A* expands 52% fewer states (800 instead of 1675) and is about 1.7x faster, but its plan costs 588
instead of 533: 55 more (10.3% worse), and it also uses 9 more moves (123 instead of 114).

Observations:
- Being inadmissible does not always give a worse plan: for w up to 2 the plan stayed optimal even though the heuristic
  over-guessed on most states. The guarantee is lost, not the answer every time.
- Beyond w = 3 the gap grows only a little (588 -> 596), while time and nodes stop improving much.
- Inflation trades plan quality for speed: this is the same trade-off that makes Greedy search fast but not optimal.
