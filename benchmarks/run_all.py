"""Run all four benchmarks one after the other and save their tables in benchmarks/results/.

    python benchmarks/run_all.py            # everything (the speed benchmark is the long one)
    python benchmarks/run_all.py --quick    # a shorter speed run (sizes 16, 32, 64) and fewer random cases

Each benchmark also runs on its own, for example:  python benchmarks/bench_stability.py
"""
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
quick = "--quick" in sys.argv
steps = [
    ("bench_speed.py", ["--quick"] if quick else []),
    ("bench_memory.py", []),
    ("bench_stability.py", []),
    ("bench_robustness.py", ["--cases", "50"] if quick else []),
]
for script, extra in steps:
    print(f"\n{'=' * 78}\n{script}\n{'=' * 78}", flush=True)
    result = subprocess.run([sys.executable, os.path.join(here, script)] + extra)
    if result.returncode != 0:
        print(f"{script} stopped with an error. The other benchmarks still run.", flush=True)
print("\nDone. The tables are in benchmarks/results/")
