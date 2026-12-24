"""
FRONTEND of the Smart City Delivery Control Tower (Streamlit).
Start it from the Project folder:   venv\\Scripts\\python.exe -m streamlit run frontend/app.py

The frontend only shows things and takes clicks. All thinking happens in the BACKEND (the backend/ folder):
   frontend/app.py  --calls-->  backend/planner.py, rival/, fleet/, risk/, integrated.py, dispatcher.py
Every screen shows the names and CMS IDs.
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                                           # so that "import backend" works when streamlit starts this file

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.identity import STAMP, CMS_IDS
from backend.planner import Planner, load_instance, load_project_settings
from backend.risk.simulator import simulate, seed_from, STATES, ORDER
from backend.risk.network import PARENTS, count_tables, build_pgmpy, make_infer, exact
from backend.risk.sampling import sample_days, rejection_answer
from backend.risk.zones import zone_news, zone_risks, multiplier_table, zone_of, ZONES, exposure

RES = os.path.join(ROOT, "results")
st.set_page_config(page_title="Smart City Delivery Control Tower", layout="wide")
st.title("Smart City Delivery Control Tower")
st.caption(STAMP)


def show_image(name, caption=None):
    path = os.path.join(RES, name)
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.warning(f"{name} not found. Run run_all.py first.")


def show_text(name, height=420):
    path = os.path.join(RES, name)
    if os.path.exists(path):
        st.code(open(path, encoding="utf-8").read(), language=None, height=height)
    else:
        st.warning(f"{name} not found. Run run_all.py first.")


@st.cache_resource
def world():
    inst, settings = load_instance(), load_project_settings()
    probs, counts = count_tables(simulate(5000, seed_from(CMS_IDS, "task3_trips")))
    model = build_pgmpy(probs)
    return {"inst": inst, "st": settings, "planner": Planner(inst), "probs": probs, "counts": counts, "infer": make_infer(model)}


W = world()
tabs = st.tabs(["How it fits together", "Task 1  Rival agent", "Task 2  Fleet schedule", "Task 3  Delivery risk", "Task 4  Control tower + dispatcher"])

# ============================================================================ overview
with tabs[0]:
    st.subheader("Frontend and backend")
    st.markdown("""
**Frontend** = this screen (`frontend/app.py`). It only shows results and has buttons.
**Backend** = the thinking part (`backend/` folder). Every tab below calls one part of it.

| Tab | Backend folder / file | What it does |
|---|---|---|
| Base | `backend/oel/`, `backend/planner.py` | The OEL planner (A*, our heuristic, one-way streets, wind, parcel priority) wrapped as `plan()` and `cost()` |
| Task 1 | `backend/rival/` | Game vs a blocker rival: Minimax, Alpha-Beta, own evaluation, slip + replanning |
| Task 2 | `backend/fleet/` | Fleet scheduling as a CSP: backtracking + MRV + forward checking, and min-conflicts |
| Task 3 | `backend/risk/` | Simulator, Bayesian network (counted tables, pgmpy), rejection sampling, risk-aware road costs |
| Task 4 | `backend/integrated.py`, `backend/dispatcher.py` | Daily simulation C0 / C1 / C2, and the Groq LLM dispatcher with 4 tools |

`run_all.py` reproduces all results into `results/`. Tests: `backend/*/test_*.py`. Keys live in `.env` (never shown).
""")
    s = W["st"]
    st.markdown(f"**Instance:** {s['fleet_size']} vehicles, capacity {s['vehicle_capacity']}, {s['parcels_per_day']} parcels/day, stress test {s['stress_test_parcels']} parcels, "
                f"{s['horizon_slots']} slots, risk lambda {s['risk_lambda']}. **Twists:** one-way streets, wind drift, parcel priority.")
    show_image("task1_example_game.png", None) if False else None

# ============================================================================ task 1
with tabs[1]:
    st.subheader("Task 1: the vehicle plays against a blocker rival")
    st.write("The vehicle must deliver 2 parcels (U = urgent first, N = normal) in a 7x7 piece of the city. The rival tries to catch it. "
             "Blue = vehicle, red = rival. 27% of the vehicle's moves slip.")
    c1, c2, c3, c4 = st.columns(4)
    game_no = c1.number_input("game number", 0, 39, 0)
    depth = c2.slider("vehicle search depth", 1, 5, 4)
    slip = c3.slider("slip probability", 0.0, 0.5, 0.27, 0.01)
    seed = c4.number_input("random seed", 0, 9999, 1)
    if st.button("Play this game"):
        from backend.rival.arena import make_game, play_game
        weights = None
        wp = os.path.join(RES, "task1_weights.json")
        if os.path.exists(wp):
            weights = json.load(open(wp))["tuned"]
        g = make_game(W["inst"], CMS_IDS, int(game_no), salt="task1")
        r = play_game(g, depth, weights, slip=slip, seed=int(seed), record=True)
        st.session_state["t1"] = (g, r)
    if "t1" in st.session_state:
        g, r = st.session_state["t1"]
        st.markdown(f"**Result: {r['outcome'].upper()}** in {r['rounds']} rounds | slips {r['slips']} | searches {r['searches']} | replans: slip {r['replan_slip']}, "
                    f"rival {r['replan_rival']}, horizon {r['replan_horizon']}")
        step = st.slider("replay: round", 0, len(r["path_v"]) - 1, len(r["path_v"]) - 1)
        fig, ax = plt.subplots(figsize=(4.6, 4.6))
        img = np.array([[W["inst"]["grid"][g.row0 + a][g.col0 + b] for b in range(g.size)] for a in range(g.size)], float)
        ax.imshow(np.where(img < 0, np.nan, img), cmap="YlGn_r", vmin=0, vmax=3)
        for a in range(g.size):
            for b in range(g.size):
                if img[a, b] < 0:
                    ax.add_patch(plt.Rectangle((b - .5, a - .5), 1, 1, color="#333"))
        pv, pr = r["path_v"][:step + 1], r["path_r"][:step + 1]
        ax.plot([p[1] for p in pv], [p[0] for p in pv], "b.-", lw=2)
        ax.plot([p[1] for p in pr], [p[0] for p in pr], "r.--", lw=1.5)
        ax.plot(pv[-1][1], pv[-1][0], "bo", ms=13); ax.plot(pr[-1][1], pr[-1][0], "ro", ms=13)
        for i, s_ in enumerate(g.stops):
            ax.text(s_[1], s_[0], "U" if i == 0 else "N", ha="center", va="center", fontsize=12, weight="bold", bbox=dict(boxstyle="circle", fc="gold"))
        ax.set_xticks(range(g.size)); ax.set_yticks(range(g.size))
        fig.text(0.5, 0.005, STAMP, ha="center", va="bottom", fontsize=4.5)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)
    st.markdown("#### Results of the 40-game experiment")
    a, b = st.columns(2)
    with a:
        show_image("task1_nodes_per_depth.png")
    with b:
        show_image("task1_outcomes.png")
    show_text("task1_results.txt", 360)

# ============================================================================ task 2
with tabs[2]:
    st.subheader("Task 2: fleet scheduling (CSP)")
    st.markdown("""
| rule | meaning |
|---|---|
| (a) time window | slot inside the parcel's 3-slot window and reachable from the depot |
| (b) special parcels | cold-chain / fragile only on capable vehicles |
| (c) capacity | at most 5 parcels per vehicle per slot |
| (d) driving time | enough time between two parcels of one vehicle (OEL planner cost) |
| (e) depot | at most 1 vehicle starts a trip from the depot per slot |
| (f) our twist: parcel priority | on one vehicle an urgent parcel is never later than a normal one |
""")
    c1, c2, c3 = st.columns(3)
    n_par = c1.slider("number of parcels", 20, 131, 33)
    method = c2.selectbox("method", ["min-conflicts", "backtracking + MRV + forward checking"])
    day_seed = c3.number_input("day number", 1, 99, 1)
    if st.button("Make a day and solve it"):
        from backend.fleet.model import FleetCSP, make_planted_parcels
        from backend.fleet.solvers import backtracking, min_conflicts
        with st.spinner("building the day and solving it ..."):
            parcels, _ = make_planted_parcels(W["inst"], W["st"], CMS_IDS, int(n_par), f"ui{day_seed}", W["planner"])
            csp = FleetCSP(W["inst"], W["st"], parcels, W["planner"])
            status, sol, stats = (min_conflicts(csp, time_limit=60) if method == "min-conflicts" else backtracking(csp, time_limit=30))
        st.session_state["t2"] = (csp, status, sol, stats)
    if "t2" in st.session_state:
        csp, status, sol, stats = st.session_state["t2"]
        bad = csp.violations(sol) if (sol and status == "solved") else None
        st.markdown(f"**{status.upper()}**: {csp.n} parcels | assignments tried {stats['assignments']:,} | time {stats['time']:.2f} s | "
                    + ("independent checker: 0 rule violations" if status == "solved" and not bad else "no valid schedule"))
        if status == "solved":
            grid = pd.DataFrame("", index=[f"V{v}" for v in range(csp.vehicles)], columns=[f"slot {s}" for s in range(csp.slots)])
            for i, (v, s_) in sol.items():
                tag = ("*" if csp.parcels[i].urgent else "") + str(i)
                cur = grid.iat[v, s_]
                grid.iat[v, s_] = (cur + ", " if cur else "") + tag
            st.dataframe(grid, use_container_width=True)
            st.caption("numbers = parcel ids, * = urgent parcel")
    a, b = st.columns(2)
    with a:
        show_image("task2_daily_schedule.png")
    with b:
        show_image("task2_stress_schedule.png")
    show_text("task2_results.txt", 420)

# ============================================================================ task 3
with tabs[3]:
    st.subheader("Task 3: delivery risk")
    left, right = st.columns([1, 1])
    with left:
        show_image("task3_network.png")
    with right:
        node = st.selectbox("probability table of", ORDER, index=5)
        rows = [{**dict(zip(PARENTS[node], combo)), **{f"P({node}={s_})": round(p, 3) for s_, p in zip(STATES[node], row)},
                 "trips": sum(W["counts"][node][combo])} for combo, row in W["probs"][node].items()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("Tables are estimated by counting 5,000 simulated trips.")
    st.markdown("#### Ask the network (exact inference with pgmpy)")
    cols = st.columns(5)
    ev = {}
    for col, name in zip(cols, ["weather", "rush_hour", "congestion", "vehicle_condition", "roadworks"]):
        pick = col.selectbox(name, ["unknown"] + STATES[name])
        if pick != "unknown":
            ev[name] = pick
    delay_obs = st.selectbox("delay (observed)", ["unknown"] + STATES["delay"])
    if delay_obs != "unknown":
        ev["delay"] = delay_obs
    targets = [n for n in ORDER if n not in ev]
    target = st.selectbox("what do you want to know?", targets, index=targets.index("delay") if "delay" in targets else 0)
    state = STATES[target][1]
    p_exact = exact(W["infer"], target, state, ev)
    st.markdown(f"### P({target} = {state} | {ev if ev else 'nothing'}) = **{p_exact:.3f}**  (exact)")
    n_samp = st.select_slider("rejection sampling: number of samples", [1000, 10000, 100000], 1000)
    est, kept = rejection_answer(sample_days(W["probs"], n_samp, 1), target, state, ev)
    st.write(f"Our own rejection sampling with {n_samp:,} samples: **{est:.3f}** (kept {kept:,} samples), error {abs(est - p_exact):.4f}")
    st.markdown("#### Risk-aware routes")
    c1, c2, c3 = st.columns(3)
    weather = c1.selectbox("weather today", STATES["weather"], index=1)
    rush = c2.selectbox("rush hour today", STATES["rush_hour"], index=1)
    stop_no = c3.selectbox("deliver to stop", list(range(1, 7)), index=5)
    news = zone_news(CMS_IDS)
    risks = zone_risks(W["infer"], news, weather, rush)
    n = W["inst"]["grid_size"]
    risky = Planner(W["inst"], multiplier=multiplier_table(risks, n, W["st"]["risk_lambda"]))
    depot, goal = tuple(W["inst"]["start"]), tuple(W["inst"]["delivery_stops"][stop_no - 1])
    r0, r1 = W["planner"].plan(depot, [goal]), risky.plan(depot, [goal])
    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    heat = np.array([[risks[zone_of((a, b), n)] for b in range(n)] for a in range(n)])
    walls = np.array([[W["inst"]["grid"][a][b] < 0 for b in range(n)] for a in range(n)])
    im = ax.imshow(np.where(walls, np.nan, heat), cmap="Reds", vmin=0, vmax=1, alpha=.55)
    ax.imshow(np.where(walls, 1.0, np.nan), cmap="gray_r", vmin=0, vmax=1.5)
    ax.plot([c[1] for c in r0.cells], [c[0] for c in r0.cells], "b-", lw=2.2, label="plain route")
    ax.plot([c[1] for c in r1.cells], [c[0] for c in r1.cells], "g-", lw=2.2, label="risk-aware route")
    ax.plot(depot[1], depot[0], "ks", ms=9, label="depot"); ax.plot(goal[1], goal[0], "k*", ms=13, label=f"stop {stop_no}")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=4)
    fig.colorbar(im, ax=ax, fraction=.04, label="P(delay) of the zone")
    fig.text(0.5, 0.005, STAMP, ha="center", va="bottom", fontsize=5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)
    from backend.risk.zones import route_costs
    st.write(f"Plain route: base cost {route_costs(W['planner'], r0.cells, r0.actions):.0f}, average P(delay) {exposure(r0.cells, risks, n):.2f}.   "
             f"Risk-aware route: base cost {route_costs(W['planner'], r1.cells, r1.actions):.0f}, average P(delay) {exposure(r1.cells, risks, n):.2f}.   "
             f"{'Same route.' if r0.cells == r1.cells else 'The route changed because of the risk.'}")
    a, b = st.columns(2)
    with a:
        show_image("task3_sampling_error.png")
    with b:
        show_image("task3_risk_route.png")
    show_text("task3_results.txt", 360)

# ============================================================================ task 4
with tabs[4]:
    st.subheader("Task 4: control tower, C0 / C1 / C2 and the LLM dispatcher")
    st.markdown("**C0** = OEL planner only, **C1** = C0 + CSP scheduling, **C2** = C1 + risk-aware costs. 10 simulated days with the three disruptions "
                "(slot 4 road closure, slot 6 rush parcel, slot 8 rival swarm).")
    show_image("task4_comparison.png")
    show_text("task4_results.txt", 260)
    st.markdown("#### Talk to the dispatcher (Groq LLM with 4 tools)")
    st.caption("Tools: plan_route, simulate, reschedule, query_risk. Every argument is checked before a tool runs. Try: "
               "'plan a route to stops 3 and 4', 'is the south-west risky?', 'deliver stop 9 first'.")
    text = st.text_input("your request")
    if st.button("Send") and text:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
        key = os.environ.get("GROQ_API_KEY", "").strip()
        if not key:
            st.error("No Groq key in .env")
        else:
            from groq import Groq
            from backend.dispatcher import Tower, TOOLS
            if "tower" not in st.session_state:
                st.session_state["tower"] = Tower()
            tower = st.session_state["tower"]
            try:
                msg = Groq(api_key=key).chat.completions.create(
                    model=os.environ.get("LLM_MODEL", "openai/gpt-oss-120b"), tools=TOOLS, tool_choice="auto", temperature=0,
                    messages=[{"role": "system", "content": "You are a delivery dispatcher. Use exactly one tool. Never invent values."},
                              {"role": "user", "content": text}]).choices[0].message
                if not msg.tool_calls:
                    st.warning("The LLM chose no tool (nothing was executed): " + (msg.content or ""))
                else:
                    call = msg.tool_calls[0]
                    args = json.loads(call.function.arguments or "{}")
                    err = tower.check(call.function.name, args)
                    st.write(f"LLM chose tool **{call.function.name}** with arguments `{args}`")
                    if err:
                        st.error("Argument check FAILED, tool not executed: " + err)
                    else:
                        st.success("Argument check passed")
                        st.json(tower.run(call.function.name, args))
            except Exception as e:                                  # never show the key
                st.error(f"LLM call failed: {type(e).__name__}")
    p = os.path.join(RES, "task4_dispatcher.json")
    if os.path.exists(p):
        with st.expander("Result of the 10-request dispatcher test"):
            log = json.load(open(p, encoding="utf-8"))["log"]
            st.dataframe(pd.DataFrame([{"request": r["request"], "expected tool": r["expected"], "tool chosen": r.get("tool"),
                                        "arguments": str(r.get("args")), "flag": r.get("flag") or "ok"} for r in log]), use_container_width=True, hide_index=True)

st.divider()
st.caption(STAMP)
