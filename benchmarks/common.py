"""Shared tools for the benchmark scripts: Julia helpers, test inputs, timing, and the report writer.

The three things that are compared everywhere:
    NumPy                 np.linalg.*                         (compiled LAPACK, called from Python)
    Julia LinearAlgebra   LinearAlgebra.* inside Julia        (compiled LAPACK, the Julia reference)
    NLA                   this package, called from Python    (what a user of the package gets)
and, for speed and memory, also NLA's own Julia function called inside Julia (no Python in between),
which separates the cost of the algorithm from the cost of the Python <-> Julia bridge.
"""
import datetime
import os
import platform
import sys
import time

import numpy as np
from juliacall import Main as jl
from NLA_athsh import mat, to_mat

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
jl.include(os.path.join(HERE, "bench_helpers.jl"))


# ============================================================================== small conversions
def M(a):
    """2-D NumPy array -> mat with Number entries (the normal way: mat(row, row, ...))."""
    return mat(*np.asarray(a, float).tolist())


def col(v):
    return mat(*np.asarray(v, float).tolist())


def julia_matrix(a):
    """NumPy array -> Julia Matrix{Float64} (a 1-D array becomes an n x 1 column)."""
    return to_mat(a).iter()


def rel(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)


def rand_orth(rng, m):
    return np.linalg.qr(rng.normal(size=(m, m)))[0]


def with_cond(rng, m, n, cond):
    """A random m x n matrix whose condition number is exactly cond."""
    k = min(m, n)
    S = np.zeros((m, n))
    S[:k, :k] = np.diag(np.geomspace(1, 1 / cond, k))
    return rand_orth(rng, m) @ S @ rand_orth(rng, n).T


# ============================================================================== timing
def best_time(fn, reps=3, fast=0.5):
    """Best time in seconds of fn(). A call that takes under `fast` seconds is repeated, and the best run is kept."""
    t0 = time.perf_counter()
    fn()
    t = time.perf_counter() - t0
    if t < fast:
        for _ in range(reps - 1):
            t0 = time.perf_counter()
            fn()
            t = min(t, time.perf_counter() - t0)
    return t


def julia_time(f, *args):
    """Best time of f(*args) measured inside Julia."""
    return float(jl.bench_best_time(f, *args))


def julia_bytes(f, *args):
    return int(jl.bench_allocated_bytes(f, *args))


# ============================================================================== text formats
def fmt_time(t):
    if t is None:
        return "-"
    if t < 1e-3:
        return f"{t * 1e6:.1f} µs"
    if t < 1:
        return f"{t * 1e3:.2f} ms"
    return f"{t:.2f} s"


def fmt_bytes(b):
    if b is None:
        return "-"
    for unit, size in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if b >= size:
            return f"{b / size:.2f} {unit}"
    return f"{b:.0f} B"


def fmt_ratio(a, b):
    return "-" if (a is None or b is None or b <= 0) else f"{a / b:.1f}x"


def fmt_err(e):
    if e is None:
        return "-"
    if isinstance(e, str):
        return e
    return f"{e:.1e}"


# ============================================================================== the report
def environment_text():
    try:
        julia_version = str(jl.seval("string(VERSION)"))
        julia_threads = int(jl.seval("Threads.nthreads()"))
    except Exception:
        julia_version, julia_threads = "?", "?"
    try:
        blas_threads = int(jl.seval("LinearAlgebra.BLAS.get_num_threads()"))
    except Exception:
        blas_threads = "?"
    return (f"- date: {datetime.date.today()}\n"
            f"- machine: {platform.platform()}, {os.cpu_count()} logical CPUs\n"
            f"- Python {platform.python_version()}, NumPy {np.__version__}\n"
            f"- Julia {julia_version} ({julia_threads} Julia threads, {blas_threads} BLAS threads)")


class Report:
    """Collects text and tables, prints them while the benchmark runs, and saves results/<name>.md."""

    def __init__(self, name, title, intro=""):
        self.name = name
        self.lines = [f"# {title}", "", intro, "", "## Environment", "", environment_text(), ""]
        print("\n".join(self.lines))

    def text(self, s=""):
        self.lines += [s, ""]
        print(s + "\n")

    def section(self, title, note=""):
        self.text(f"## {title}")
        if note:
            self.text(note)

    def table(self, headers, rows):
        out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
        out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]    # a | inside a cell must be escaped
        self.text("\n".join(out))

    def save(self):
        os.makedirs(RESULTS, exist_ok=True)
        path = os.path.join(RESULTS, self.name + ".md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines))
        print(f"(saved {path})")


# ============================================================================== the operations compared in speed and memory
def lstsq_numpy(X, y):
    return np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)


# (name, inputs, NumPy, Julia LinearAlgebra (Julia code), NLA inside Julia (Julia code), NLA from Python)
# inputs: A, B = n x n matrices, b = right-hand side, S = symmetric matrix, X, y = regression data
OPS = [
    ("A * B",                    "AB", lambda A, B: A @ B,                     r"(A, B) -> A * B",                  "matmult",      lambda A, B: A * B),
    ("transpose",                "A",  lambda A: A.T.copy(),                   r"A -> copy(transpose(A))",          "transpose_",   lambda A: A.transpose()),
    ("det",                      "A",  np.linalg.det,                          r"A -> LinearAlgebra.det(A)",                      "det",          lambda A: A.det()),
    ("inverse",                  "A",  np.linalg.inv,                          r"A -> LinearAlgebra.inv(A)",                      "inverse",      lambda A: A.inverse()),
    ("solve GE",                 "Ab", np.linalg.solve,                        r"(A, b) -> A \ b",                  r'(A, b) -> solveLSE(augment(A, b), "GE")', lambda A, b: A.solve(b, "GE")),
    ("solve LU",                 "Ab", np.linalg.solve,                        r"(A, b) -> A \ b",                  r'(A, b) -> solveLSE(augment(A, b), "LU")', lambda A, b: A.solve(b, "LU")),
    ("solve QR",                 "Ab", np.linalg.solve,                        r"(A, b) -> A \ b",                  r'(A, b) -> solveLSE(augment(A, b), "QR")', lambda A, b: A.solve(b, "QR")),
    ("ref",                      "A",  None,                                   r"A -> LinearAlgebra.lu(A)",                       "ref",          lambda A: A.ref()),
    ("LU",                       "A",  None,                                   r"A -> LinearAlgebra.lu(A)",                       "LU",           lambda A: A.LU()),
    ("QR",                       "A",  lambda A: np.linalg.qr(A, mode="complete"), r"A -> LinearAlgebra.qr(A)",                   "QR",           lambda A: A.QR()),
    ("SVD",                      "A",  np.linalg.svd,                          r"A -> LinearAlgebra.svd(A)",                      "SVD",          lambda A: A.SVD()),
    ("eigenvalues (symmetric)",  "S",  np.linalg.eigvalsh,                     r"S -> LinearAlgebra.eigvals(LinearAlgebra.Symmetric(S))",       "eigenvalues",  lambda S: S.eigenvalues()),
    ("eigenvalues (general)",    "A",  np.linalg.eigvals,                      r"A -> LinearAlgebra.eigvals(A)",                  "eigenvalues",  lambda A: A.eigenvalues()),
    ("eigenvectors (symmetric)", "S",  np.linalg.eigh,                         r"S -> LinearAlgebra.eigen(LinearAlgebra.Symmetric(S))",         "eigenvectors", lambda S: S.eigenvectors()),
    ("regression normal",        "Xy", lstsq_numpy,                            "la_lstsq",                          r'(X, y) -> linear_regression(X, y; mode="normal")', lambda X, y: X.linear_regression(y, mode="normal")),
    ("regression QR",            "Xy", lstsq_numpy,                            "la_lstsq",                          r'(X, y) -> linear_regression(X, y; mode="QR")',     lambda X, y: X.linear_regression(y, mode="QR")),
    ("regression SVD",           "Xy", lstsq_numpy,                            "la_lstsq",                          r'(X, y) -> linear_regression(X, y; mode="SVD")',    lambda X, y: X.linear_regression(y, mode="SVD")),
]
NOTES = {
    "ref": "NumPy has no ref. Julia's lu is the closest job (about the same work).",
    "LU": "NumPy has no LU without SciPy.",
    "regression normal": "NumPy and Julia use their own least-squares solvers (QR / SVD based), not the normal equations.",
}


def make_inputs(rng, n):
    """The inputs of every operation for size n, in four forms:
        d["An"]    NumPy
        d["A"]     mat with Number entries (mat(*a.tolist()))   <- what a normal user has
        d["Aj"]    Julia Matrix{Float64}
        d["Aw"]    the Julia matrix inside d["A"]               <- what NLA's Julia functions get"""
    k = max(2, n // 8)
    raw = {"A": rng.normal(size=(n, n)), "B": rng.normal(size=(n, n)), "b": rng.normal(size=n),
           "X": rng.normal(size=(3 * n, k)), "y": rng.normal(size=3 * n)}
    raw["S"] = raw["A"] + raw["A"].T
    d = {}
    for key, a in raw.items():
        d[key + "n"] = a
        d[key] = col(a) if a.ndim == 1 else M(a)
        d[key + "j"] = julia_matrix(a)
        d[key + "w"] = d[key].iter()
    return d


def op_args(d, keys, form):
    return [d[k + form] if form != "" else d[k] for k in keys]
