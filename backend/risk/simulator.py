"""
Task 3, part 1: the delivery SIMULATOR.

It plays one delivery trip at a time, like a tiny "world". For every trip it decides the situation (weather, rush hour,
congestion, vehicle condition, roadworks), then it computes how long the trip really took, and compares that with the
promised time. If the trip took longer than promised, the parcel is LATE (delay = yes).

IMPORTANT: the Bayesian network does NOT get the numbers that are hidden inside this file. It only sees the table of
trips that comes out (like a data scientist who only sees a log file). The network learns its probability tables by COUNTING.

Real-life picture: you note down 5,000 trips of a courier in a notebook (it rained? rush hour? late?) and later you
count "how often was the courier late when it rained and it was rush hour".
"""
import hashlib
import math
import random

# ------------------------------------------------------------------ the states of every variable (same names used everywhere)
STATES = {
    "weather": ["clear", "rain"],
    "rush_hour": ["no", "yes"],
    "congestion": ["low", "high"],
    "vehicle_condition": ["good", "poor"],      # first extra cause of our instance
    "roadworks": ["no", "yes"],                 # second extra cause of our instance
    "delay": ["no", "yes"],
}
ORDER = ["weather", "rush_hour", "congestion", "vehicle_condition", "roadworks", "delay"]   # causes first, effect last

# ------------------------------------------------------------------ hidden "laws of the world" (the network never sees these)
P_RAIN, P_RUSH, P_POOR_VEHICLE, P_ROADWORKS = 0.30, 0.35, 0.20, 0.25
BASE_MINUTES = 30.0                             # a trip with no trouble takes about 30 minutes
PROMISED_MINUTES = 37.5                         # we promise the customer 25 % extra time
NOISE_SIGMA = 0.12                              # random variation of every trip (traffic lights, parking ...)


def seed_from(cms_ids, salt):
    """A number made from the CMS IDs, so every run of the project gives the same simulated data."""
    key = "|".join(sorted(c.strip().upper() for c in cms_ids)) + "|" + salt
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)


def one_trip(rng):
    """Simulate ONE delivery trip and return a dictionary with the six variables."""
    rain = rng.random() < P_RAIN                                              # is it raining?
    rush = rng.random() < P_RUSH                                              # is it rush hour?
    p_cong = 0.10 + 0.40 * rush + 0.20 * rain + 0.10 * (rush and rain)        # rain and rush hour both make congestion more likely
    cong = rng.random() < p_cong                                              # is the road congested?
    poor = rng.random() < P_POOR_VEHICLE                                      # is the vehicle in poor condition?
    works = rng.random() < P_ROADWORKS                                        # are there roadworks on the way?
    slow_factor = 1 + 0.10 * rain + 0.30 * cong + 0.15 * poor + 0.25 * works  # every trouble adds some extra time
    minutes = BASE_MINUTES * slow_factor * math.exp(rng.gauss(0, NOISE_SIGMA))  # real time of this trip (with random noise)
    late = minutes > PROMISED_MINUTES                                         # late = took longer than promised
    pick = lambda name, flag: STATES[name][1 if flag else 0]                  # True -> second state, False -> first state
    return {"weather": pick("weather", rain), "rush_hour": pick("rush_hour", rush), "congestion": pick("congestion", cong),
            "vehicle_condition": pick("vehicle_condition", poor), "roadworks": pick("roadworks", works),
            "delay": pick("delay", late)}


def simulate(n_runs, seed):
    """Run the simulator n_runs times (the project asks for at least 2,000) and return the list of trips."""
    rng = random.Random(seed)
    return [one_trip(rng) for _ in range(n_runs)]
