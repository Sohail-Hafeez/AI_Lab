"""
OEL Part C, Task 1: ONE command that reproduces every table and figure of the report.

    python run_all.py            full run (about 8 minutes: the 20-scenario comparison is the slow part)
    python run_all.py --fast     reuse the saved scenario results of the last full run (about 2 minutes)

Every script is run in order. The console output of each one is saved in results/<script>.txt and every figure
in results/*.png, so the report can be rebuilt from the results folder alone.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                                              # all scripts expect to run from this folder
os.makedirs("results", exist_ok=True)
FAST = "--fast" in sys.argv

MEMBERS = "Muhammad Ahmad (0000479502) | Kamran Iqbal (0000486690) | Muhammad Sohail Hafeez (0000486687) | Muhammad Ali (0000455268)"

# (script, which task of the OEL it answers)
STEPS = [
    ("build_instance.py", "Setup: city + one-way streets + wind + parcel priority -> instance.json"),
    ("draw_city.py", "Setup: map of the city with all twists -> results/city_map.png"),
    ("a1_cost_map.py", "A1: cost map, NumPy versus Python loop"),
    ("a4_reflex_agent.py", "A4: a simple reflex agent gets stuck (why it fails)"),
    ("b2_test_problem.py", "B2: the search problem and its twists (proof tests)"),
    ("b1_test_algorithms.py", "B1: the six algorithms on our instance"),
    ("b3_test_heuristic.py", "B3: heuristic admissibility, consistency, baseline comparison"),
    ("b4_inadmissible.py", "B4: faster but inadmissible heuristic gives a worse plan"),
    ("b5_memory_limit.py", "B5: IDS under a memory limit versus A* -> results/b5_memory.png"),
    ("c2_compare.py", "C2: all algorithms, our instance + 20 scenarios, 95% CI -> results/c2_comparison.png"),
    ("c3_routes.py", "C3: route pictures -> results/c3_routes.png"),
    ("c4_ablation.py", "C4: ablation study -> results/c4_ablation.png"),
]

print(MEMBERS)
print(f"Running {len(STEPS)} steps{' (fast mode)' if FAST else ''}. Output of each step is saved in results/.\n")
summary = []
t_all = time.time()
for script, what in STEPS:
    args = [sys.executable, script] + (["--reuse"] if FAST and script == "c2_compare.py" else [])
    print(f"=== {script}: {what}", flush=True)
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", env=env)
    out = proc.stdout + (("\n[errors]\n" + proc.stderr) if proc.stderr.strip() else "")
    with open(f"results/{script[:-3]}.txt", "w", encoding="utf-8") as f:
        f.write(out)
    ok = proc.returncode == 0
    summary.append((script, ok, time.time() - t0))
    print(f"    {'OK' if ok else 'FAILED'} in {time.time() - t0:.1f} s", flush=True)
    if not ok:
        print(proc.stderr[-1500:])

print("\nSummary")
for script, ok, secs in summary:
    print(f"  {script:24}{'OK' if ok else 'FAILED':8}{secs:7.1f} s")
print(f"Total: {time.time() - t_all:.0f} s.  Results are in the 'results' folder.")
print(MEMBERS)
sys.exit(0 if all(ok for _, ok, _ in summary) else 1)
