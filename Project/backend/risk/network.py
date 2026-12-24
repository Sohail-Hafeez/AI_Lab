"""
Task 3, part 2: the BAYESIAN NETWORK.

Graph (an arrow means "is a cause of"):
        weather ----> congestion <---- rush_hour
           |              |
           |              v
           +---------> delay <---- vehicle_condition
                          ^
                          +------- roadworks
Six nodes: weather, rush_hour, congestion, vehicle_condition, roadworks (the two extra causes of our instance), delay.

Every node has a probability table (CPT): P(node | its parents). We ESTIMATE every table by COUNTING in the trips of the simulator:
        P(delay = yes | rain, high congestion, ...) = (trips with those causes that were late) / (trips with those causes)
Then pgmpy is used only to hold the network and to do EXACT inference (as the project rules allow).
"""
import itertools

from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork

from .simulator import STATES, ORDER

# the arrows of the graph: node -> its parents
PARENTS = {
    "weather": [],
    "rush_hour": [],
    "congestion": ["weather", "rush_hour"],
    "vehicle_condition": [],
    "roadworks": [],
    "delay": ["weather", "congestion", "vehicle_condition", "roadworks"],
}


def count_tables(trips):
    """Estimate every CPT by counting. Returns {node: {parent_states_tuple: [P(state0), P(state1)]}} and the raw counts."""
    probs, counts = {}, {}
    for node in ORDER:
        parents = PARENTS[node]
        table = {combo: [0] * len(STATES[node]) for combo in itertools.product(*[STATES[p] for p in parents])}   # every parent combination, counts start at 0
        for t in trips:                                                      # go through the notebook of trips
            table[tuple(t[p] for p in parents)][STATES[node].index(t[node])] += 1   # add 1 to the box that matches this trip
        counts[node] = table
        probs[node] = {}
        for combo, row in table.items():
            total = sum(row)
            # divide each count by the row total; if a parent combination never happened (total = 0) we say "50/50, no idea"
            probs[node][combo] = [c / total for c in row] if total else [1 / len(row)] * len(row)
    return probs, counts


def build_pgmpy(probs):
    """Put the counted tables into a pgmpy network (used for exact inference)."""
    model = DiscreteBayesianNetwork([(p, n) for n, ps in PARENTS.items() for p in ps])
    for node in ORDER:
        parents = PARENTS[node]
        combos = list(itertools.product(*[STATES[p] for p in parents]))    # columns of the pgmpy table: last parent changes fastest
        values = [[probs[node][c][k] for c in combos] for k in range(len(STATES[node]))]    # one row per state of this node
        model.add_cpds(TabularCPD(node, len(STATES[node]), values,
                                  evidence=parents or None, evidence_card=[len(STATES[p]) for p in parents] or None,
                                  state_names={n: STATES[n] for n in [node] + parents}))
    assert model.check_model()                                              # pgmpy checks that every column sums to 1
    return model


def exact(infer, target, state, evidence):
    """Exact answer P(target = state | evidence) by variable elimination in pgmpy."""
    factor = infer.query([target], evidence=evidence, show_progress=False)
    return float(factor.get_value(**{target: state}))


def make_infer(model):
    return VariableElimination(model)


def joint_by_enumeration(probs, target, state, evidence):
    """An independent check written by us: add up the whole joint table by brute force (no pgmpy).
    P(target=state | evidence) = (sum of joint over worlds that match target and evidence) / (sum over worlds that match evidence)."""
    num = den = 0.0
    for world in itertools.product(*[STATES[n] for n in ORDER]):
        w = dict(zip(ORDER, world))
        if any(w[k] != v for k, v in evidence.items()):
            continue                                                         # this world contradicts what we observed
        p = 1.0
        for node in ORDER:                                                   # joint probability = product of the table entries
            p *= probs[node][tuple(w[q] for q in PARENTS[node])][STATES[node].index(w[node])]
        den += p
        if w[target] == state:
            num += p
    return num / den
