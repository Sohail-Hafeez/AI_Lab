"""
ONE COMMAND that reproduces all project results:      venv\\Scripts\\python.exe run_all.py          (add --fast for a quick version)
Steps: tests, Task 1 (rival), Task 2 (fleet CSP), Task 3 (risk), Task 4 (C0/C1/C2 comparison), dispatcher test (needs GROQ_API_KEY in .env).
Every output file in results/ carries the names + CMS IDs stamp.
"""
import subprocess
import sys
import time

FAST = ["--fast"] if "--fast" in sys.argv else []
STEPS = [
    ("tests: planner", ["-m", "backend.test_planner"]),
    ("tests: rival", ["-m", "backend.rival.test_rival"]),
    ("tests: fleet CSP", ["-m", "backend.fleet.test_fleet"]),
    ("tests: risk", ["-m", "backend.risk.test_risk"]),
    ("Task 1 rival agent", ["-m", "backend.run_task1"] + FAST),
    ("Task 2 fleet scheduling", ["-m", "backend.run_task2"] + FAST),
    ("Task 3 delivery risk", ["-m", "backend.run_task3"] + FAST),
    ("Task 4 C0/C1/C2 comparison", ["-m", "backend.run_task4"] + FAST),
    ("Task 4 dispatcher (Groq)", ["-m", "backend.dispatcher"]),
]
for name, args in STEPS:
    t = time.time()
    code = subprocess.call([sys.executable] + args)
    print(f"=== {name}: {'OK' if code == 0 else 'FAILED'} ({time.time() - t:.0f}s)\n", flush=True)
