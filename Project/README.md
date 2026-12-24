# Smart City Delivery Control Tower (CS-370 AI Semester Project)

One system that schedules delivery vehicles, plans safe routes, plays against a rival, and answers a dispatcher in plain language.
It is built on top of our OEL work (`../OEL`): the same 30 x 30 city, the same A* planner with our own heuristic.

## Group members

| Name | CMS ID |
|---|---|
| Muhammad Ahmad | 0000479502 |
| Kamran Iqbal | 0000486690 |
| Muhammad Sohail Hafeez | 0000486687 |
| Muhammad Ali | 0000455268 |

Every table, figure, console output and dashboard screen shows these names and CMS IDs.

## IMPORTANT: the Groq API key

**The Groq API key has been removed from this repository by us (the group), on purpose.** The file `.env` (where the key lives) is
never uploaded, it is listed in `.gitignore`. To use the LLM dispatcher you must create your own free key at https://console.groq.com
(spelled with a Q, this is Groq, not xAI Grok) and paste it in `.env` after `GROQ_API_KEY=`.
Copy `.env.example` to `.env` first. Everything else (Tasks 1 to 3, the Task 4 comparison, the dashboard) works without a key; only the
dispatcher (`backend/dispatcher.py` and the chat box of the dashboard) needs it.
The model we used is `openai/gpt-oss-120b` (`LLM_MODEL` in `.env`). Our first choice `llama-3.3-70b-versatile` is no longer offered by Groq.

## The idea in simple words

| Part | Everyday picture | What we built |
|---|---|---|
| Base planner (OEL) | a GPS that finds the cheapest delivery route | A* with our own heuristic on a city with one-way streets, wind and urgent parcels, wrapped as `plan()` and `cost()` |
| Task 1 Rival agent | chess on a small map | Minimax and Alpha-Beta, own evaluation function, slips and replanning |
| Task 2 Fleet scheduling | a school timetable | CSP with backtracking + MRV + forward checking and min-conflicts |
| Task 3 Delivery risk | a weather forecast for delays | Bayesian network, exact inference, own rejection sampling, risk-aware road costs |
| Task 4 Control tower | the company running a day | Daily simulation C0 / C1 / C2 and a Groq LLM dispatcher with 4 tools |
| Dashboard | the control room screen | Streamlit app, one tab per task |

## Folder map (frontend and backend)

```
Project/
  frontend/app.py          the screen (Streamlit). It only shows things and has buttons.
  backend/                 the thinking part
    oel/                   OEL search problem, algorithms (BFS, UCS, DLS, IDS, Greedy, A*), our heuristic (copied from ../OEL)
    planner.py             Step 1: plan(start, goals, urgent) and cost(a, b); accepts risk multipliers and closed cells
    identity.py            names and CMS IDs (the stamp)
    oel_instance.py        the instructor's script that generates the instance
    data/                  instance.json (city) and project_settings.json (fleet, capacity, lambda, disruptions)
    rival/                 Task 1: game.py, search.py (Minimax, Alpha-Beta), evaluation.py, arena.py, test_rival.py
    fleet/                 Task 2: model.py (CSP), solvers.py (backtracking, min-conflicts), test_fleet.py
    risk/                  Task 3: simulator.py, network.py, sampling.py, zones.py, test_risk.py
    integrated.py          Task 4: the daily simulation (C0, C1, C2)
    dispatcher.py          Task 4: Groq LLM with 4 tools and argument checks
    run_task1.py .. run_task4.py   one experiment script per task
    test_planner.py        tests of the planner
  results/                 all tables (txt) and figures (png) produced by the experiments
  run_all.py               runs the tests and all tasks
  Project_Report.docx      the 8-page IEEE report
  requirements.txt  .env.example  .gitignore
```

## Setup (Windows, Python 3.10)

```
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env        (then paste your own Groq key after GROQ_API_KEY=)
```
Libraries: numpy, scipy, pandas, matplotlib, pgmpy (only to hold the network and for exact inference), streamlit, python-dotenv, groq.

## How to run

All commands are run from this `Project` folder.

| What | Command |
|---|---|
| Dashboard (for the demo) | `venv\Scripts\python.exe -m streamlit run frontend/app.py` then open http://localhost:8501 |
| Everything in one command | `venv\Scripts\python.exe run_all.py` |
| Task 1 | `venv\Scripts\python.exe -m backend.run_task1` |
| Task 2 | `venv\Scripts\python.exe -m backend.run_task2` |
| Task 3 | `venv\Scripts\python.exe -m backend.run_task3` |
| Task 4 comparison | `venv\Scripts\python.exe -m backend.run_task4` |
| Dispatcher test (needs the key) | `venv\Scripts\python.exe -m backend.dispatcher` |
| Tests | `-m backend.test_planner`, `-m backend.rival.test_rival`, `-m backend.fleet.test_fleet`, `-m backend.risk.test_risk` |

Rough run times on our laptop: Task 1 about 3 min, Task 2 about 5 min, Task 3 about 2 min, Task 4 about 40 s, dispatcher about 20 s.
**Note:** every `run_task*.py` accepts `--fast` (fewer games, days or samples) for a quick test, but `--fast` **overwrites the figures in `results/`
with small-sample versions**. Run without `--fast` to restore the real results. `run_all.py` passes `--fast` on if you give it.
We ran every script and every test file separately; we did not run `run_all.py` as one single command from start to finish.

## Instance settings (from `oel_instance.py --project`, kept in `backend/data/project_settings.json`)

5 vehicles, capacity 5, abilities [standard, cold_chain, fragile], [standard], [standard, cold_chain], [standard, fragile], [standard];
33 parcels per day, 131 in the stress test; 10 time slots, time windows 3 slots wide; 1 charging bay (depot limit);
extra causes for the network: vehicle_condition and roadworks; risk weight lambda 1.33; rival "blocker" with slip probability 0.27 and search depth 5;
disruptions: slot 4 road closure (vehicle 2), slot 6 rush parcel (vehicle 4), slot 8 rival swarm (vehicle 4).
Twists (kept the same as the OEL): one-way streets, wind drift (assigned), parcel priority (our own).

## Results in short (details in `results/*.txt` and in `Project_Report.docx`)

**Task 1.** Alpha-Beta gives the same value as Minimax and visits 81% fewer nodes at depth 6 (611 against 3,240). In 40 games with slip 0.27
(7x7 windows of the real city, blocker rival at depth 5): 3 wins, 27 draws, 10 losses (95% Wilson intervals in the report). Tuning the weights and searching deeper
did not give a provable gain. About 75% of the vehicle's moves needed a new search (slip or unexpected rival move).

**Task 2.** Constraints: (a) time window, (b) special parcels, (c) capacity, (d) driving time from the OEL planner cost, (e) depot limit, (f) our twist parcel priority
(urgent never later than normal on one vehicle). Daily instance: backtracking + MRV + forward checking solves it in 36 assignments;
without MRV and forward checking nothing is found in 15 s. Stress instance (131 parcels): min-conflicts solves it in about 6 s, backtracking does not finish in 60 s.
A purely random 131-parcel day is provably unsolvable (backtracking proves it in 1,740 assignments), so the stress day is built around a hidden valid timetable ("planted").
The daily instance is the first of 12 random 33-parcel days that backtracking can solve (the survey is in `results/task2_results.txt`).

**Task 3.** 5,000 simulated trips (40.2% late); six-node network estimated by counting; exact answers with pgmpy, for example P(delay | rain, rush hour) = 0.78 and
P(delay | clear, no rush hour) = 0.24; explaining away: P(poor vehicle) 0.201, after a delay 0.295, after a delay and roadworks 0.255.
Our rejection sampling has an error of about 0.02 at 1,000 samples and about 0.003 at 100,000 samples. Road costs times (1 + 1.33 x P(delay)) change 14 of 37 test routes.

**Task 4.** Ten simulated days (mean and 95% confidence interval): on-time rate C0 59.2 +- 6.4, C1 98.2 +- 1.8, C2 97.6 +- 1.7 (percent);
route cost 2,786 / 3,385 / 3,480; rival interceptions 5.3 / 5.3 / 5.8. CSP scheduling helps a lot; risk-aware costs gave no measurable extra gain in our runs.
Dispatcher: 9 of 10 test requests correct (`results/task4_dispatcher.json`).

## Modelling choices we made (say these in the viva)

- **Capacity** is read per vehicle and slot (5 vehicles x 5 parcels would be too small for 33 parcels a day).
- **Slot length** is 150 cost units; two parcels delivered in the same slot by one vehicle must be within 75 cost units. Rule (d) is checked pairwise.
- **Depot rule (e):** a vehicle starts a trip in slot s if it delivers in s but not in s-1; at most 1 trip start per slot (instance: charging_bays = 1).
- **Task 1** uses small 7x7 windows of the real city so that search is fast; the time limit is the best tour plus 8 rounds (fixed before the experiments).
- **Task 3** zones: the city is cut in 3 x 3 zones; each zone has today's roadworks and congestion news drawn with a seed made from the CMS IDs.
- **Task 4:** the three disruptions re-plan the routes (the CSP is not solved again); the rival is a set of ambush cells (more in congested zones).

## Limitations (we state them openly)

- The risk network learns from **our own simulator**, so it shows that the method works, not that real delays follow these numbers.
- Task 1: the search treats moves as certain (slips are handled by replanning, not by expectimax); the rival's score is not the exact opposite of ours;
  many games end in a draw and we did not study why.
- Task 2: driving time is checked pairwise, a chain of five parcels in one slot is only approximately checked; time limits stopped the weaker backtracking
  variants and the stress test, so their assignment counts are lower bounds.
- Task 4: risk-aware costs (C2) did not improve on-time rate in our simulation; the dispatcher can pick an interpretation it was not given (for example
  "the east corridor" became the zone "east"), `plan_route` does not enforce the order the user asked for (it only enforces urgent-first), and `reschedule` only records the change.
- Not tested: the dashboard layout on other browsers (a headless test opens all tabs and presses both live buttons without errors).

## Rules of the project

We wrote ourselves: A*, BFS, UCS, DLS, IDS, Greedy, Minimax, Alpha-Beta, backtracking, MRV, forward checking, min-conflicts, rejection sampling, counting of probability tables.
Libraries are used only as allowed: numpy, scipy, pandas, matplotlib, Streamlit, pgmpy (building the network and exact inference only) and Groq (the language model).
No networkx paths, simpleai, AIMA code, python-constraint, OR-Tools or ready-made Minimax packages.
