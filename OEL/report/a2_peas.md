# OEL Part A, Task 2: PEAS description (draft)

Items marked (TO CONFIRM) depend on choices not yet finalised.

## Agent
An autonomous delivery agent that starts at a depot on a 30x30 grid city and must deliver 6 parcels.
The city is generated from the group's CMS IDs (instance `41bb3ef8`).

## P: Performance measure
- **Completeness:** all 6 parcels are delivered. Plans that leave a parcel undelivered score zero.
- **Cost:** minimise the total travel cost: the sum of the terrain cost of every cell entered
  (road 3, grass 6, mud 8, ford 9), plus the wind cost adjustment.
- **Legality:** the plan obeys all rules: no blocked cells, no moves against one-way streets,
  and all urgent parcels are delivered before any normal parcel.

## E: Environment
- A 30x30 grid of 900 cells. About 22% of the cells are blocked and cannot be entered.
- Open cells have one of four terrains with different entry costs.
- One depot (start) at (7, 10) and six delivery stops.
- **Twist 1, one-way streets:** 167 of the 1085 street connections (about 15%) can only be travelled in one direction.
- **Twist 2, wind drift:** a wind acts on the city, so a move's cost depends on its direction
  relative to the wind. The wind blows east with strength 1: moving east costs 1 less than the terrain
  price, moving west costs 1 more, moving north or south costs the plain terrain price.
- **Twist 3, parcel priority:** 2 of the 6 stops carry urgent parcels, 4 are normal.
  Stops S3 (27, 27) and S4 (17, 4) are urgent, chosen from a seed built from the CMS IDs.

## A: Actuators
- **Move** one cell up, down, left or right (only if the target cell is not blocked and the move
  respects one-way directions).
- **Deliver** the parcel when standing on an undelivered stop (a normal stop is only allowed once
  all urgent parcels are delivered).

## S: Sensors
- Its own current position.
- The set of delivered parcels.
- The map: blocked cells, terrain costs, one-way directions, the wind, and the priority of each stop.
- The accumulated cost so far.

## How each twist appears in PEAS

| Twist | P | E | A | S |
|---|---|---|---|---|
| One-way streets | | Directed street rules | Some moves not allowed | Knows each street's direction |
| Wind drift | Changes the total cost | The wind direction | | Knows the wind |
| Parcel priority | Plan must follow the order | Urgent and normal stops | Delivery sometimes illegal | Knows each stop's priority |

## Assumptions
- The agent knows the full map, so it can plan ahead.
- Wind is modelled as a cost change, not random movement, so every action has a predictable result.
