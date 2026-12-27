"""Memory benchmark: how much memory does NLA use, compared with NumPy and Julia's LinearAlgebra?

    python benchmarks/bench_memory.py [--n 64] [--sizes 32 64 128 256]

Writes benchmarks/results/memory.md.

Three different questions, three tables:
  1. Storage: how many bytes does an n x n matrix take? (Matrix{Number} boxes every entry.)
  2. Allocation: how many bytes does one operation allocate? Julia counts everything it allocates, also temporaries.
     NumPy is measured with tracemalloc, which sees NumPy's own arrays but NOT the workspace that LAPACK allocates
     inside its C code. So the NumPy column is a lower bound, and the two kinds of numbers are not exactly comparable.
  3. The bridge: how much Python memory do the conversions use?
"""
import argparse
import tracemalloc

import numpy as np

from common import (OPS, Report, fmt_bytes, fmt_ratio, jl, julia_bytes, make_inputs, op_args, M, mat, to_mat)

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=64, help="matrix size for table 2")
parser.add_argument("--sizes", type=int, nargs="+", default=[32, 64, 128, 256], help="matrix sizes for table 1")
args = parser.parse_args()
rng = np.random.default_rng(0)

report = Report("memory", "Memory: NumPy vs Julia LinearAlgebra vs NLA")
summarysize = jl.seval("Base.summarysize")


def numpy_peak(fn):
    """Peak bytes that NumPy and Python allocate during fn(), seen by tracemalloc."""
    fn()                                   # warm-up, so one-off imports are not counted
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def safe(fn):
    try:
        return fn(), None
    except Exception as e:
        return None, f"{type(e).__name__}"


# ============================================================================== 1. storage
report.section("1. Storage of one n x n matrix",
               "`Matrix{Number}` is what `mat(row, row, ...)` creates: an array of pointers, and every entry is a separate boxed "
               "number. `Matrix{Float64}` (what `to_mat` creates) and NumPy store the numbers side by side, 8 bytes each.")
rows = []
for n in args.sizes:
    a = rng.normal(size=(n, n))
    boxed = M(a).iter()
    flat = to_mat(a).iter()
    b_num, b_f64 = int(summarysize(boxed)), int(summarysize(flat))
    rows.append((n, fmt_bytes(a.nbytes), fmt_bytes(b_f64), fmt_bytes(b_num), fmt_ratio(b_num, b_f64)))
report.table(["n", "NumPy float64", "Julia Matrix{Float64}", "Julia Matrix{Number}", "Number / Float64"], rows)
report.save()

# ============================================================================== 2. allocation per operation
n = args.n
report.section(f"2. Bytes allocated by one call (n = {n})",
               "NumPy: peak allocation seen by tracemalloc (a lower bound, see the top of this file). Julia LA and NLA: total "
               "bytes allocated by the call, measured by Julia's `@allocated` (temporary arrays included). "
               "For reference, one n x n float64 matrix is " + fmt_bytes(n * n * 8) + ".")
d = make_inputs(rng, n)
rows = []
for name, keys, np_fn, la_code, nla_code, py_fn in OPS:
    m_np, _ = safe(lambda: numpy_peak(lambda: np_fn(*op_args(d, keys, "n")))) if np_fn else (None, None)
    m_la, _ = safe(lambda: julia_bytes(jl.seval(la_code), *op_args(d, keys, "j")))
    m_nj, err = safe(lambda: julia_bytes(jl.seval(nla_code), *op_args(d, keys, "w")))
    rows.append((name, fmt_bytes(m_np), fmt_bytes(m_la), err or fmt_bytes(m_nj), fmt_ratio(m_nj, m_la)))
report.table(["operation", "NumPy (peak)", "Julia LA (allocated)", "NLA (allocated)", "NLA / Julia LA"], rows)
report.save()

# ============================================================================== 3. the bridge
report.section(f"3. Python memory used by the conversions (n = {n})",
               "tracemalloc sees only memory that Python and NumPy allocate. The Julia side (the matrix itself) is not in these numbers.")
a = rng.normal(size=(n, n))
A = to_mat(a)
rows = [
    ("mat(*a.tolist())", fmt_bytes(numpy_peak(lambda: mat(*a.tolist())))),
    ("to_mat(a)", fmt_bytes(numpy_peak(lambda: to_mat(a)))),
    ("A.to_numpy()  (a copy)", fmt_bytes(numpy_peak(lambda: A.to_numpy()))),
    ("A.to_numpy(copy=False)  (a view)", fmt_bytes(numpy_peak(lambda: A.to_numpy(copy=False)))),
]
report.table(["conversion", "peak Python-side allocation"], rows)
report.save()
