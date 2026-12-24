# OEL Part A, Task 4: Agent type (draft)

## Chosen type: utility-based agent (a goal-based agent that also compares costs)

- **Goal-based:** the agent has a clear goal (all 6 parcels delivered) and plans a sequence of
  actions to reach it, instead of reacting to what it sees.
- **Utility-based:** many plans reach the goal, but they differ in cost (terrain prices, wind).
  The agent must prefer the cheapest plan, so it needs a numeric measure of how good a plan is
  (utility = minus total cost).
- It also keeps an internal model (map, position, delivered set, priority rules), so it is
  model-based too. Utility-based is the most complete label for this task.

## Why a simple reflex agent fails (example from our city, instance 41bb3ef8)

A simple reflex agent has no memory and no plan. It looks at the cells around it and applies a fixed rule.
Rule tested (script a4_reflex_agent.py): "among the legal moves (walls and one-way streets respected), take the move
closest to the nearest undelivered urgent stop (the nearest normal stop if no urgent one is left); if no move gets closer, stop."

Result on our city:
- The agent starts at the depot (7, 10) and heads for the urgent stop S4 at (17, 4).
- After 12 moves (cost 62) it stands on cell (15, 6), only 4 cells from S4. Its only legal moves are up and right,
  and both increase the straight-line distance, so the rule refuses them.
- It is stuck for ever with **0 of 6** parcels delivered.

A planning agent avoids this because it sees the whole map and finds a path that first moves away from the stop
(a detour) before getting closer. A* solves the same city with cost 533 in 114 moves.

A reflex agent also cannot remember that a one-way street blocks the way back, and it cannot know that an urgent
parcel has to be delivered first.
