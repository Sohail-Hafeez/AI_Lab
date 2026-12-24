"""
Task 2 tests. Run from the Project folder:   venv\Scripts\python.exe -m backend.fleet.test_fleet
We test the CHECKER first (it must catch every kind of broken rule), then the solvers against the checker.
"""
from ..identity import CMS_IDS, STAMP
from ..planner import Planner, load_instance, load_project_settings
from .model import FleetCSP, make_parcels, make_planted_parcels, SLOT_COST
from .solvers import backtracking, min_conflicts


def check(name, ok):
    print(("OK   " if ok else "FAIL ") + name)
    assert ok, name


inst, st = load_instance(), load_project_settings()
planner = Planner(inst)
parcels = make_parcels(inst, st, CMS_IDS, 33, "day2")
csp = FleetCSP(inst, st, parcels, planner)

check("no parcel has an empty domain", all(csp.domains))
check("domains respect rule (b): special parcels only on capable vehicles",
      all(p.kind == "standard" or p.kind in csp.caps[v] for p, d in zip(parcels, csp.domains) for v, s in d))
check("domains respect rule (a): slots inside the window", all(p.first_slot <= s <= p.last_slot for p, d in zip(parcels, csp.domains) for v, s in d))

status, sol, stats = backtracking(csp)
check("backtracking + MRV + FC solves the daily instance", status == "solved")
check("the independent checker accepts that schedule", csp.violations(sol) == [])
check("every parcel got a value", len(sol) == csp.n)

# ---- the checker must catch each kind of broken rule (we damage a good schedule on purpose)
def broken(change):
    s = dict(sol)
    change(s)
    return {letter for letter, _ in csp.violations(s)}


i_special = next(i for i, p in enumerate(parcels) if p.kind == "cold_chain")
check("checker catches rule (b)", "b" in broken(lambda s: s.__setitem__(i_special, (1, s[i_special][1]))))
i0 = 0
check("checker catches rule (a)", "a" in broken(lambda s: s.__setitem__(i0, (s[i0][0], (parcels[i0].last_slot + 1) % csp.slots))))
check("checker catches rule (c)", "c" in broken(lambda s: [s.__setitem__(k, (0, 0)) for k in range(csp.capacity + 1)]))
check("checker catches rule (e)", "e" in broken(lambda s: [s.__setitem__(k, (k % csp.vehicles, 5)) for k in range(csp.vehicles)]))
# rule (f): put a normal parcel before an urgent one on the same vehicle
u = next(i for i, p in enumerate(parcels) if p.urgent)
n_ = next(i for i, p in enumerate(parcels) if not p.urgent)
def make_f(s):
    s[u] = (0, 8)
    s[n_] = (0, 1)
check("checker catches rule (f)", "f" in broken(make_f))
# rule (d): two far-apart parcels in the same vehicle and slot
far = max(((i, j) for i in range(csp.n) for j in range(csp.n) if i != j), key=lambda ij: min(csp.C[ij[0]][ij[1]], csp.C[ij[1]][ij[0]]))
check("checker catches rule (d)", "d" in broken(lambda s: [s.__setitem__(far[0], (0, 4)), s.__setitem__(far[1], (0, 4))]))

# ---- forward checking / MRV must not change what is solvable
status2, sol2, st2 = backtracking(csp, mrv=False, forward_checking=False, time_limit=5)
check("plain backtracking never returns a wrong answer (solved+valid, or it runs out of time)",
      (status2 == "solved" and csp.violations(sol2) == []) or status2 == "limit")
check("MRV + forward checking needs far fewer assignments than plain backtracking in the same time", stats["assignments"] < st2["assignments"])
for seed in range(3):
    st3, sol3, _ = min_conflicts(csp, seed=seed)
    check(f"min-conflicts (seed {seed}) solves the daily instance with a valid schedule", st3 == "solved" and csp.violations(sol3) == [])
check("backtracking is repeatable", backtracking(csp)[2]["assignments"] == stats["assignments"])

# ---- stress instance: the planted timetable is valid, min-conflicts finds a (different) valid schedule
sp, planted = make_planted_parcels(inst, st, CMS_IDS, 131, "test_stress", planner)
scsp = FleetCSP(inst, st, sp, planner)
check("planted stress timetable is valid under the checker", scsp.violations(planted) == [])
status4, sol4, st4 = min_conflicts(scsp, seed=1, max_steps=20000, restarts=5)
check("min-conflicts solves the 131-parcel planted instance", status4 == "solved" and scsp.violations(sol4) == [])

# ---- a day that is impossible: backtracking must say so
rcsp = FleetCSP(inst, st, make_parcels(inst, st, CMS_IDS, 131, "stress_random"), planner)
status5, _, _ = backtracking(rcsp, time_limit=30)
check("backtracking proves the purely random 131-parcel day unsolvable", status5 == "unsatisfiable")
print("\nAll Task 2 checks passed.   " + STAMP)
