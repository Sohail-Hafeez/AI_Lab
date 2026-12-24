# Smart City Delivery Control Tower (CS-370 AI semester project)

Group: Muhammad Ahmad (0000479502), Kamran Iqbal (0000486690), Muhammad Sohail Hafeez (0000486687), Muhammad Ali (0000455268)

## Setup
```
venv\Scripts\python.exe -m pip install -r requirements.txt
```
Put your Groq key in `.env` after `GROQ_API_KEY=` (the file is in `.gitignore`; never share the key).

## One command for everything
```
venv\Scripts\python.exe run_all.py          (add --fast for a quick version)
```
Runs the tests, Task 1 to Task 4 and the dispatcher test. Results (tables + figures, all stamped with names and CMS IDs) go to `results/`.

## What is where
| Part | Code | Results |
|---|---|---|
| Step 1 OEL planner wrapped as `plan` and `cost` | `backend/planner.py`, `backend/oel/` | |
| Task 1 Rival agent (Minimax, Alpha-Beta, own evaluation, slip + replanning) | `backend/rival/`, `backend/run_task1.py` | `results/task1_*` |
| Task 2 Fleet scheduling CSP (backtracking + MRV + forward checking, min-conflicts) | `backend/fleet/`, `backend/run_task2.py` | `results/task2_*` |
| Task 3 Delivery risk (Bayesian network, pgmpy exact inference, own rejection sampling, risk-aware costs) | `backend/risk/`, `backend/run_task3.py` | `results/task3_*` |
| Task 4 Integrated daily simulation, C0/C1/C2 comparison | `backend/integrated.py`, `backend/run_task4.py` | `results/task4_*` |
| Task 4 Groq dispatcher with 4 tools and argument checks | `backend/dispatcher.py` | `results/task4_dispatcher.json` |

Tests: `python -m backend.test_planner`, `backend.rival.test_rival`, `backend.fleet.test_fleet`, `backend.risk.test_risk`.

## Honest notes / limitations
- Task 2: random days are often hard or impossible with our rules (survey in `results/task2_results.txt`). The stress day is built around a hidden valid timetable ("planted"); the purely random 131-parcel day is proved unsolvable by backtracking.
- Task 3: the "real world" is our own simulator, so the network shows the method works, not that real delays follow these numbers.
- Task 4: disruptions re-plan routes but the CSP is not solved again; the rival is a set of ambush cells there (the Task 1 game is a separate experiment). Risk-aware costs (C2) did not improve on-time rate over C1 in our runs.
- Not finished: Streamlit dashboard (`frontend/` is empty) and the IEEE report.
