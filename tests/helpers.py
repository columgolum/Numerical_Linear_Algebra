"""Small helpers shared by the test files.

mat and vec objects live in Julia, so the tests read their entries one by one with get() and getv().
That is slow for big matrices but it does not depend on the NumPy bridge (to_numpy), which has its own tests.
"""
import numpy as np
from NLA_athsh import mat


def M(a):
    """2-D NumPy array -> mat (every row of the array is one row of the mat)."""
    return mat(*np.asarray(a, float).tolist())


def col(v):
    """1-D NumPy array -> n x 1 mat."""
    return mat(*np.asarray(v, float).tolist())


def get(m, dtype=float):
    """mat -> 2-D NumPy array, entry by entry."""
    r, c = m.dim()[0], m.dim()[1]
    return np.array([[m.iter()[i, j] for j in range(c)] for i in range(r)], dtype=dtype)


def getv(v):
    """vec -> 1-D NumPy array."""
    return np.array([v.get_vec()[i] for i in range(v.len())], dtype=float)


def cplx(values):
    """A list of Julia numbers (real or complex) -> NumPy complex array."""
    return np.array([complex(z) for z in values])


def status_of(result):
    """solve() gives either a text or a tuple whose first item is the status text."""
    return result if isinstance(result, str) else result[0]


def rel(a, b):
    """Relative error |a - b| / |b|."""
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)


def rand_orth(rng, m):
    return np.linalg.qr(rng.normal(size=(m, m)))[0]


def well_conditioned(rng, n, limit=1e6):
    """A random n x n matrix whose condition number is below limit."""
    while True:
        A = rng.normal(size=(n, n))
        if np.linalg.cond(A) < limit:
            return A


def with_cond(rng, m, n, cond):
    """A random m x n matrix whose condition number is exactly cond."""
    k = min(m, n)
    S = np.zeros((m, n))
    S[:k, :k] = np.diag(np.geomspace(1, 1 / cond, k))
    return rand_orth(rng, m) @ S @ rand_orth(rng, n).T


def fuzz(n_cases, make_case, check):
    """Run check(case) on n_cases random cases. Returns the indices of the cases that failed
    (a check that raises an error counts as a failure)."""
    bad = []
    for i in range(n_cases):
        try:
            ok = bool(check(make_case()))
        except Exception:
            ok = False
        if not ok:
            bad.append(i)
    return bad
