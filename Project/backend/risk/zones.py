"""
Task 3, part 4: RISK-AWARE PLANNING.

The city (30 x 30) is cut into 3 x 3 = 9 zones. Today's weather and rush hour are the same everywhere, but every zone has its own
news: roadworks (yes / no) and a congestion sensor (high / low). For each zone we ask the network (exact inference):
        risk(zone) = P(delay = yes | weather, rush hour, roadworks of the zone, congestion of the zone)
The vehicle condition is unknown, so the network averages over it automatically.
Then every road cell gets the multiplier  (1 + lambda * risk)  and the OEL planner simply uses the bigger prices.
Real-life picture: a navigation app that adds "penalty minutes" to streets with accidents, so you drive around them.
"""
import random

import numpy as np

from ..oel.problem import ACTIONS
from .network import exact
from .simulator import seed_from

ZONES = 3


def zone_of(cell, n):
    """Zone (row, col) of a cell, for a city of n x n cells."""
    return (cell[0] * ZONES // n, cell[1] * ZONES // n)


def zone_news(cms_ids, p_roadworks=0.35, p_congested=0.40):
    """Today's news for each zone, drawn with a seed made from the CMS IDs (always the same day for the same group)."""
    rng = random.Random(seed_from(cms_ids, "zone_news"))
    return {(zr, zc): {"roadworks": "yes" if rng.random() < p_roadworks else "no",
                       "congestion": "high" if rng.random() < p_congested else "low"}
            for zr in range(ZONES) for zc in range(ZONES)}


def zone_risks(infer, news, weather="rain", rush_hour="yes"):
    """P(delay) for every zone (exact inference, one query per zone)."""
    return {z: exact(infer, "delay", "yes", {"weather": weather, "rush_hour": rush_hour, **n}) for z, n in news.items()}


def multiplier_table(risks, n, lam):
    """The n x n table of  1 + lambda * P(delay)  (every value >= 1, as the planner requires)."""
    return np.array([[1.0 + lam * risks[zone_of((r, c), n)] for c in range(n)] for r in range(n)])


def route_costs(planner, cells, actions):
    """Price of a route under the prices of the given planner (sum of the step prices, terrain + wind + risk)."""
    total, pos = 0.0, cells[0]
    for a in actions:
        total += planner.P.step_cost((pos[0], pos[1], 0), a)      # price of this move (the parcel mask does not change prices)
        dr, dc = ACTIONS[a]
        pos = (pos[0] + dr, pos[1] + dc)                          # move to the next cell
    return total


def exposure(cells, risks, n):
    """Average P(delay) of the cells a route drives through (how risky the road is on average)."""
    return float(np.mean([risks[zone_of(c, n)] for c in cells]))
