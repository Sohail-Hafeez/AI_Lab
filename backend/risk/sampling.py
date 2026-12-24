"""
Task 3, part 3: REJECTION SAMPLING written by us (no library).

Idea in everyday words: to answer "how likely is a delay on a rainy rush-hour day?" we let the network "dream up" many
random days (forward sampling: first the causes, then the effects, using the counted tables). Then we THROW AWAY every
dreamed day that does not match what we observed (not rainy or not rush hour). Among the days we kept, we count how many
had a delay. That fraction is the answer. More dreamed days = better answer, but rare evidence wastes many days.
"""
import random

from .simulator import STATES, ORDER
from .network import PARENTS


def forward_sample(probs, rng):
    """Dream up ONE complete day: draw each node from its table, after its parents were drawn."""
    world = {}
    for node in ORDER:                                                       # ORDER has the causes before the effects
        row = probs[node][tuple(world[p] for p in PARENTS[node])]            # table row that matches the parents we just drew
        u, acc = rng.random(), 0.0
        for state, p in zip(STATES[node], row):                              # pick a state: walk along the row until the random number is used up
            acc += p
            if u < acc:
                world[node] = state
                break
        else:
            world[node] = STATES[node][-1]                                   # (guards against tiny rounding errors)
    return world


def sample_days(probs, n, seed):
    rng = random.Random(seed)
    return [forward_sample(probs, rng) for _ in range(n)]


def rejection_answer(days, target, state, evidence):
    """From a list of dreamed days: keep only days matching the evidence, return (estimate, how many days were kept)."""
    kept = [d for d in days if all(d[k] == v for k, v in evidence.items())]  # throw away the days that disagree with the evidence
    if not kept:
        return float("nan"), 0                                               # no day was kept: no answer at all
    return sum(d[target] == state for d in kept) / len(kept), len(kept)
