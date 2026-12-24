"""
Task 4, part 2: the LLM DISPATCHER (Groq). A user types a normal sentence, the LLM chooses one of four tools, and WE check the
arguments before anything is executed. Wrong tool choices and invented values are written to a log (needed for the report).

Tools:  plan_route(start, stops)   simulate(stops)   reschedule(parcel_id, slot)   query_risk(zone)
Safety: every argument is validated (known zone, stop number 1..6, slot 0..9, parcel id). If it fails, the tool is NOT run.
The API key is read from Project/.env (GROQ_API_KEY). It is never printed.
Run the 10-request test:   venv\Scripts\python.exe -m backend.dispatcher
"""
import json
import os
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from dotenv import load_dotenv

from .identity import STAMP, CMS_IDS
from .planner import Planner, load_instance, load_project_settings
from .risk.simulator import simulate
from .risk.network import count_tables, build_pgmpy, make_infer
from .risk.zones import zone_news, zone_risks, multiplier_table, route_costs
from .fleet.model import seed_from

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"))

TOOLS = [
    {"type": "function", "function": {"name": "plan_route", "description": "Plan the cheapest route from the depot visiting the given stop numbers (1-6), urgent stops first.",
     "parameters": {"type": "object", "properties": {"stops": {"type": "array", "items": {"type": "integer"}, "description": "stop numbers 1..6"},
                                                      "risk_aware": {"type": "boolean"}}, "required": ["stops"]}}},
    {"type": "function", "function": {"name": "simulate", "description": "Estimate the total cost of driving the given stops in the given order.",
     "parameters": {"type": "object", "properties": {"stops": {"type": "array", "items": {"type": "integer"}}}, "required": ["stops"]}}},
    {"type": "function", "function": {"name": "reschedule", "description": "Move a parcel to another time slot (0-9).",
     "parameters": {"type": "object", "properties": {"parcel_id": {"type": "integer"}, "slot": {"type": "integer"}}, "required": ["parcel_id", "slot"]}}},
    {"type": "function", "function": {"name": "query_risk", "description": "Probability of delay in a city zone today. Zones are named by row and column: north/centre/south and west/centre/east.",
     "parameters": {"type": "object", "properties": {"zone": {"type": "string", "description": "e.g. 'north-west', 'centre', 'south-east'"}}, "required": ["zone"]}}},
]
ROWS, COLS = ["north", "centre", "south"], ["west", "centre", "east"]


class Tower:
    """The things the tools act on."""

    def __init__(self):
        self.inst, self.st = load_instance(), load_project_settings()
        self.planner = Planner(self.inst)
        infer = make_infer(build_pgmpy(count_tables(simulate(5000, seed_from(CMS_IDS, "task3_trips")))[0]))
        self.news = zone_news(CMS_IDS)
        self.risks = zone_risks(infer, self.news, "rain", "yes")
        n = self.inst["grid_size"]
        self.risky = Planner(self.inst, multiplier=multiplier_table(self.risks, n, self.st["risk_lambda"]))
        self.stops = [tuple(s) for s in self.inst["delivery_stops"]]
        self.urgent = [self.stops[i] for i in self.inst["urgent_stops"]]
        self.slots = {}                                                  # parcel id -> slot (what reschedule changes)

    # ---- argument checks: return an error text or None
    def check(self, name, a):
        if name in ("plan_route", "simulate"):
            s = a.get("stops")
            if not isinstance(s, list) or not s or not all(isinstance(x, int) and 1 <= x <= len(self.stops) for x in s):
                return f"stops must be a list of numbers from 1 to {len(self.stops)}"
        if name == "reschedule":
            if not isinstance(a.get("parcel_id"), int) or a["parcel_id"] < 0:
                return "parcel_id must be a non-negative integer"
            if not isinstance(a.get("slot"), int) or not 0 <= a["slot"] < self.st["horizon_slots"]:
                return f"slot must be 0..{self.st['horizon_slots'] - 1}"
        if name == "query_risk" and self.zone_of_name(a.get("zone")) is None:
            return "unknown zone name (use north/centre/south + west/centre/east)"
        return None

    def zone_of_name(self, text):
        """'north-west' -> (0, 0), 'centre-east' -> (1, 2), 'east' -> (1, 2), 'centre' -> (1, 1). None if unknown."""
        t = str(text or "").lower().replace("center", "centre").replace("_", " ").replace("-", " ")
        words = t.split()
        if not words or any(w not in ROWS + COLS + ["corridor", "zone", "of", "the", "city"] for w in words):
            return None
        words = [w for w in words if w in ROWS + COLS]
        if words == ["centre"]:
            return (1, 1)
        if len(words) == 2 and words[0] in ROWS and words[1] in COLS:      # row word first, column word second
            return (ROWS.index(words[0]), COLS.index(words[1]))
        if len(words) == 1 and words[0] in ("north", "south"):
            return (ROWS.index(words[0]), 1)
        if len(words) == 1 and words[0] in ("west", "east"):
            return (1, COLS.index(words[0]))
        return None

    def run(self, name, a):
        if name == "plan_route":
            p = self.risky if a.get("risk_aware") else self.planner
            goals = [self.stops[i - 1] for i in a["stops"]]
            r = p.plan(tuple(self.inst["start"]), goals, [g for g in goals if g in self.urgent])
            return {"order": [self.stops.index(o) + 1 for o in r.order], "cost": r.cost, "feasible": r.feasible}
        if name == "simulate":
            r = self.planner.route_in_order(tuple(self.inst["start"]), [self.stops[i - 1] for i in a["stops"]])
            return {"cost_in_given_order": r.cost, "feasible": r.feasible}
        if name == "reschedule":
            self.slots[a["parcel_id"]] = a["slot"]
            return {"parcel_id": a["parcel_id"], "new_slot": a["slot"], "note": "recorded"}
        if name == "query_risk":
            z = self.zone_of_name(a["zone"])
            return {"zone": z, "p_delay": round(self.risks[z], 3), "roadworks": self.news[z]["roadworks"], "congestion": self.news[z]["congestion"]}


# each request with the tool we EXPECT (used to flag wrong tool choices)
REQUESTS = [
    ("Plan a route that delivers stops 3 and 4 first, then 1 and 2.", "plan_route"),
    ("Is the east corridor risky right now?", "query_risk"),
    ("How much would it cost to drive stops 1, 2, 3 in that order?", "simulate"),
    ("Move parcel 7 to slot 5 please.", "reschedule"),
    ("What is the chance of a delay in the south-west of the city?", "query_risk"),
    ("Give me a route to stop 6 that avoids risky areas.", "plan_route"),
    ("Parcel 12 can't make it, push it to the last slot.", "reschedule"),
    ("Deliver stop 9 first.", "plan_route"),
    ("How risky is the middle of town?", "query_risk"),
    ("What would stops 5 then 6 cost?", "simulate"),
]


def main():
    key = os.environ.get("GROQ_API_KEY", "").strip()
    model = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")
    print(STAMP)
    if not key:
        print("GROQ_API_KEY is empty in Project/.env. Paste your key after GROQ_API_KEY= (do not share it in chat) and run this again.")
        return
    from groq import Groq
    client, tower, log = Groq(api_key=key), Tower(), []
    for text, expected in REQUESTS:
        row = {"request": text, "expected": expected}
        try:
            msg = client.chat.completions.create(model=model, tools=TOOLS, tool_choice="auto", temperature=0,
                                                 messages=[{"role": "system", "content": "You are a delivery dispatcher. Use exactly one tool. Never invent values."},
                                                           {"role": "user", "content": text}]).choices[0].message
            call = msg.tool_calls[0] if msg.tool_calls else None
            if not call:
                row.update(tool=None, result="no tool chosen", flag="NO TOOL")
            else:
                args = json.loads(call.function.arguments or "{}")
                err = tower.check(call.function.name, args)
                row.update(tool=call.function.name, args=args)
                row["flag"] = ("WRONG TOOL " if call.function.name != expected else "") + ("INVALID ARGS (blocked: " + err + ")" if err else "")
                row["result"] = "blocked" if err else tower.run(call.function.name, args)
        except Exception as e:                                       # never print the key; only the error type
            row.update(tool=None, result=f"error {type(e).__name__}", flag="ERROR")
        log.append(row)
        print(f"- {text}\n    tool={row.get('tool')} args={row.get('args')} -> {row['result']}   {row.get('flag') or 'ok'}")
    bad = [r for r in log if r.get("flag")]
    print(f"\n{len(log) - len(bad)} of {len(log)} requests fully correct; {len(bad)} flagged (wrong tool / invalid or invented values / errors).")
    with open(os.path.join(ROOT, "results", "task4_dispatcher.json"), "w", encoding="utf-8") as f:
        json.dump({"stamp": STAMP, "model": model, "log": log}, f, indent=1, default=str)
    print(STAMP)


if __name__ == "__main__":
    main()
