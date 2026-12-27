"""Speed benchmark: NumPy  vs  Julia's LinearAlgebra  vs  NLA, at several matrix sizes.

    python benchmarks/bench_speed.py                  # the full run (a few minutes, SVD and eigen are the slow ones)
    python benchmarks/bench_speed.py --quick          # sizes 16, 32, 64 only
    python benchmarks/bench_speed.py --sizes 16 64    # your own sizes
    python benchmarks/bench_speed.py --only SVD QR    # only the operations whose name contains one of these words

Writes benchmarks/results/speed.md. Every time is the best of up to 3 runs, after one warm-up call, so Julia's
one-off compile time is not in the tables (section 1 shows it separately).
"""
import argparse
import time

import numpy as np

from common import (OPS, NOTES, Report, best_time, fmt_ratio, fmt_time, julia_matrix, julia_time, jl, make_inputs, op_args,
                    M, mat, to_mat)

parser = argparse.ArgumentParser()
parser.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 64, 128, 256])
parser.add_argument("--quick", action="store_true", help="sizes 16, 32, 64")
parser.add_argument("--budget", type=float, default=30.0, help="seconds: bigger sizes of an operation are skipped once NLA takes longer")
parser.add_argument("--only", nargs="+", default=None)
args = parser.parse_args()
SIZES = [16, 32, 64] if args.quick else args.sizes
ops = [o for o in OPS if not args.only or any(w.lower() in o[0].lower() for w in args.only)]
rng = np.random.default_rng(0)

report = Report("speed", "Speed: NumPy vs Julia LinearAlgebra vs NLA",
                "Times are the best of up to 3 runs after a warm-up call. 'NLA (Julia)' calls the package's Julia function "
                "directly inside Julia. 'NLA (Python)' is what a user of the package gets: the same call through the Python "
                "wrapper. Their difference is the cost of the Python <-> Julia bridge.\n\n"
                "How to read the ratios: 'NLA / Julia LA' compares two Julia programs, so it measures the algorithm and the "
                "`Matrix{Number}` storage. 'NLA (Python) / NumPy' is what a user sees. Both LAPACK libraries are heavily "
                "optimised, compiled code, so a from-scratch library is expected to be much slower. The growth exponent "
                "(section 4) says more about the algorithm than the ratio does.")


def safe(fn):
    """(value, None) or (None, 'error text'): one failing operation must not stop the benchmark."""
    try:
        return fn(), None
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:60]}"


# ============================================================================== 1. the first call
report.section("1. First call (includes Julia's one-off compile time)",
               "The first call of every Julia function compiles it. After that the timings below are steady-state. "
               "Each package function is called once on an 8 x 8 problem.")
d = make_inputs(rng, 8)
rows = []
for name, keys, np_fn, la_code, nla_code, py_fn in ops:
    t0 = time.perf_counter()
    _, err = safe(lambda: py_fn(*op_args(d, keys, "")))
    rows.append((name, err or fmt_time(time.perf_counter() - t0)))
report.table(["operation", "first call, NLA from Python"], rows)
report.save()

# ============================================================================== 2. the bridge
report.section("2. NumPy <-> mat conversion",
               "`mat(*a.tolist())` goes through Python lists and boxes every entry. `to_mat` copies the array in one go. "
               "`to_numpy(copy=False)` shares the memory, so it copies nothing.")
rows = []
for n in SIZES:
    a = rng.normal(size=(n, n))
    t_list = best_time(lambda: mat(*a.tolist()))
    t_to = best_time(lambda: to_mat(a))
    A = to_mat(a)
    t_slow = best_time(lambda: [[A.iter()[i, j] for j in range(n)] for i in range(n)]) if n <= 128 else None
    t_np = best_time(lambda: A.to_numpy())
    t_view = best_time(lambda: A.to_numpy(copy=False))
    rows.append((n, fmt_time(t_list), fmt_time(t_to), fmt_ratio(t_list, t_to),
                 fmt_time(t_slow), fmt_time(t_np), fmt_ratio(t_slow, t_np), fmt_time(t_view)))
report.table(["n", "mat(*a.tolist())", "to_mat", "speed-up", "mat -> list, entry by entry", "to_numpy()", "speed-up", "to_numpy(copy=False)"], rows)
report.save()

# ============================================================================== 3. the timings
report.section("3. Timings, one table per size",
               "Empty cells (-) mean the library has no such function, or the call failed (the error is shown). "
               "Operations that took longer than the budget at a smaller size are skipped at bigger sizes.")
times = {}          # (operation name, n) -> dict
skip = set()
for n in SIZES:
    d = make_inputs(rng, n)
    rows = []
    for name, keys, np_fn, la_code, nla_code, py_fn in ops:
        if name in skip:
            continue
        print(f"  timing {name}, n = {n} ...", flush=True)
        t = {}
        t["np"], _ = safe(lambda: best_time(lambda: np_fn(*op_args(d, keys, "n")))) if np_fn else (None, None)
        t["la"], _ = safe(lambda: julia_time(jl.seval(la_code), *op_args(d, keys, "j")))
        t["nj"], e1 = safe(lambda: julia_time(jl.seval(nla_code), *op_args(d, keys, "w")))
        t["py"], e2 = safe(lambda: best_time(lambda: py_fn(*op_args(d, keys, ""))))
        times[(name, n)] = t
        rows.append((name, fmt_time(t["np"]), fmt_time(t["la"]), e1 or fmt_time(t["nj"]), e2 or fmt_time(t["py"]),
                     fmt_ratio(t["nj"], t["la"]), fmt_ratio(t["py"], t["np"])))
        if (t["nj"] or 0) > args.budget or (t["py"] or 0) > args.budget or e1 or e2:
            skip.add(name)
    report.text(f"### n = {n}")
    report.table(["operation", "NumPy", "Julia LA", "NLA (Julia)", "NLA (Python)", "NLA / Julia LA", "NLA (Python) / NumPy"], rows)
    report.save()
for name, note in NOTES.items():
    report.text(f"*{name}:* {note}")

# ============================================================================== 4. growth with n
report.section("4. How the time grows with n",
               "time ~ n^p. Dense algorithms such as LU, QR, SVD and the solvers should have p close to 3 (larger sizes are "
               "better, because small sizes are dominated by fixed overhead). A p near 4 means an extra loop of length n.")
rows = []
big = [n for n in SIZES if n >= 32]
if len(big) >= 2:
    n1, n2 = big[-2], big[-1]
    for name, *_ in ops:
        a, b = times.get((name, n1)), times.get((name, n2))
        if not a or not b:
            continue
        def power(x, y):
            return "-" if not x or not y or x < 1e-4 else f"{np.log(y / x) / np.log(n2 / n1):.2f}"
        rows.append((name, power(a["np"], b["np"]), power(a["la"], b["la"]), power(a["nj"], b["nj"])))
    report.text(f"Exponent between n = {n1} and n = {n2}.")
    report.table(["operation", "NumPy", "Julia LA", "NLA (Julia)"], rows)
else:
    report.text("(needs at least two sizes of 32 or more)")
report.save()

# ============================================================================== 5. storage
n_store = max([n for n in SIZES if n <= 64] or [SIZES[0]])
report.section(f"5. Does the storage matter? Matrix{{Number}} vs Matrix{{Float64}}  (n = {n_store})",
               "A normal `mat(row, row, ...)` holds `Matrix{Number}`: every entry is a boxed number. `to_mat` holds a plain "
               "`Matrix{Float64}`. The package functions accept both, so the same Julia function is timed on both kinds of input.")
d = make_inputs(rng, n_store)
rows = []
for name, keys, np_fn, la_code, nla_code, py_fn in ops:
    if name not in ("A * B", "det", "inverse", "solve LU", "LU", "QR", "SVD"):
        continue
    f = jl.seval(nla_code)
    t_num, e1 = safe(lambda: julia_time(f, *op_args(d, keys, "w")))
    t_f64, e2 = safe(lambda: julia_time(f, *op_args(d, keys, "j")))
    rows.append((name, e1 or fmt_time(t_num), e2 or fmt_time(t_f64), fmt_ratio(t_num, t_f64)))
report.table(["operation", "Matrix{Number}", "Matrix{Float64}", "Number / Float64"], rows)
report.save()
