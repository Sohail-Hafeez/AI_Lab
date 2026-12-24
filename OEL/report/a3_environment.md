# OEL Part A, Task 3: Environment classification (draft)

| Property | Answer | Justification |
|---|---|---|
| Observable | Fully observable | The agent is given the complete map (blocked cells, terrain costs, one-way directions, wind, stop priorities) and always knows its position and which parcels are delivered. |
| Deterministic | Deterministic | An action always has the same result and cost. Wind drift is modelled as a direction-dependent cost change, not as a random push. |
| Episodic | Sequential | Each move changes the position, the delivered set and the cost so far, so current choices constrain later ones. One-way streets and parcel priority make the order matter even more. |
| Static | Static | The city, costs, one-way directions, wind and priorities do not change while the agent plans or moves. No rival and no time-varying costs. |
| Discrete | Discrete | The city is a grid of cells, there are four move directions plus a deliver action, and the state space is finite (position x delivered set). |
| Agents | Single-agent | Only the delivery agent acts. The adversary / slip settings produced by the generator belong to the semester project and are not part of the OEL twists. |

## Notes for the viva
- If wind pushed the agent randomly, the environment would be stochastic (A* alone would not be enough).
- If one-way streets or costs changed over time, the environment would be dynamic.
- The semester project adds an adversary and slip probability, so it becomes multi-agent and stochastic.
