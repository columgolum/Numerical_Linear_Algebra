"""Stability benchmark: how does the error grow when the problem gets harder (a larger condition number)?

    python benchmarks/bench_stability.py [--n 20]

Writes benchmarks/results/stability.md. Compared: NumPy, Julia's LinearAlgebra, NLA.

A stable algorithm loses about  cond(A) * eps  digits (eps = 2.2e-16) and no more. So at cond = 1e8 an error near 1e-8
is normal for every library; an error far above that points at the algorithm. 'infinite soln' or 'No solution exists'
in a cell means the library's zero tolerance treated a tiny pivot as zero (by design) and gave no numbers.
"""
import argparse

import numpy as np

from common import (Report, col, fmt_err, jl, julia_matrix, M, rel, with_cond)

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=20)
args = parser.parse_args()
n = args.n
rng = np.random.default_rng(2)
EPS = np.finfo(float).eps

report = Report("stability", "Numerical stability: NumPy vs Julia LinearAlgebra vs NLA",
                "Errors are relative (|computed - true| / |true|) or scaled by |A|. Smaller is better. "
                f"All matrices are {n} x {n} unless stated.")

la_solve, la_lu, la_qr, la_svd, la_lstsq = (jl.seval(f) for f in ("la_solve", "la_lu", "la_qr", "la_svd", "la_lstsq"))


def np_of(x):
    return np.array(x, dtype=float)               # Julia array -> a NumPy copy


# ---- one function per library: they all return the solution x as a 1-D array, or a text (a status / an error)
def solve_numpy(A, b):
    return np.linalg.solve(A, b)


def solve_julia(A, b):
    return np_of(la_solve(julia_matrix(A), julia_matrix(b))).ravel()


def solve_nla(mode):
    def f(A, b):
        r = M(A).solve(col(b), mode)
        status = r if isinstance(r, str) else r[0]
        return r[1].to_numpy().ravel() if status == "Unique solution" else f"'{status}'"
    return f


def attempt(fn, *a):
    """The error value, or a text when the library gave no numbers."""
    try:
        return fn(*a)
    except Exception as e:
        return f"raises {type(e).__name__}"


def solve_error(solver, A, b, x_true):
    got = attempt(solver, A, b)
    return got if isinstance(got, str) else rel(got, x_true)


SOLVERS = [("NumPy", solve_numpy), ("Julia LA", solve_julia),
           ("NLA GE", solve_nla("GE")), ("NLA LU", solve_nla("LU")), ("NLA QR", solve_nla("QR"))]

# ============================================================================== 1. solve, growing condition number
report.section("1. Solving A x = b while the condition number grows",
               "The true solution is a random x; b = A x. Error = |x_computed - x| / |x|.")
rows = []
for cond in [1, 1e2, 1e4, 1e6, 1e8, 1e10, 1e12, 1e14, 1e16]:
    A = with_cond(rng, n, n, cond)
    x_true = rng.normal(size=n)
    b = A @ x_true
    rows.append((f"{cond:.0e}", f"{cond * EPS:.0e}") + tuple(fmt_err(solve_error(s, A, b, x_true)) for _, s in SOLVERS))
report.table(["cond(A)", "cond * eps"] + [name for name, _ in SOLVERS], rows)
report.save()

# ============================================================================== 2. Hilbert matrices
report.section("2. Hilbert matrices (a classic ill-conditioned family)",
               "H[i, j] = 1 / (i + j + 1). The true solution is x = (1, ..., 1).")
rows = []
for k in [4, 6, 8, 10, 12]:
    H = 1.0 / (np.arange(k)[:, None] + np.arange(k)[None, :] + 1)
    x_true = np.ones(k)
    b = H @ x_true
    rows.append((k, f"{np.linalg.cond(H):.0e}") + tuple(fmt_err(solve_error(s, H, b, x_true)) for _, s in SOLVERS))
report.table(["n", "cond(H)"] + [name for name, _ in SOLVERS], rows)
report.save()

# ============================================================================== 3. factorisations
report.section("3. Factorisations: backward error and orthogonality",
               "Backward error = |A - factors| / |A|. A good algorithm keeps it near 1e-16 whatever the condition number. "
               "NumPy has no LU. For SVD the singular values are compared with NumPy's (so NumPy shows 'ref').")


def lu_error(A, lib):
    if lib == "numpy":
        return None
    if lib == "julia":
        L, U, p = la_lu(julia_matrix(A))
        L, U, p = np_of(L), np_of(U), np.array(p, dtype=int) - 1        # Julia counts from 1
        return np.linalg.norm(A[p, :] - L @ U) / np.linalg.norm(A)
    P, L, U, _ = M(A).LU()
    return np.linalg.norm(P.to_numpy() @ A - L.to_numpy() @ U.to_numpy()) / np.linalg.norm(A)


def qr_factors(A, lib):
    if lib == "numpy":
        return np.linalg.qr(A)
    if lib == "julia":
        Q, R = la_qr(julia_matrix(A))
        return np_of(Q), np_of(R)
    Q, R = M(A).QR()
    return Q.to_numpy(), R.to_numpy()


def svd_factors(A, lib):
    if lib == "numpy":
        U, s, Vt = np.linalg.svd(A)
        return U, s, Vt.T
    if lib == "julia":
        U, s, V = la_svd(julia_matrix(A))
        return np_of(U), np_of(s), np_of(V)
    U, S, V, _ = M(A).SVD()
    return U.to_numpy(), np.diag(S.to_numpy()), V.to_numpy()


rows = []
for cond in [1, 1e4, 1e8, 1e12]:
    A = with_cond(rng, n, n, cond)
    nA = np.linalg.norm(A)
    s_ref = np.linalg.svd(A)[1]
    cells = {"lu": [], "qr": [], "orth": [], "svd": [], "sv": []}
    for lib in ("numpy", "julia", "nla"):
        cells["lu"].append(fmt_err(attempt(lu_error, A, lib)))
        q = attempt(qr_factors, A, lib)
        if isinstance(q, str):
            cells["qr"].append(q)
            cells["orth"].append(q)
        else:
            Q, R = q
            k = min(Q.shape[1], R.shape[0])
            cells["qr"].append(fmt_err(np.linalg.norm(A - Q[:, :k] @ R[:k, :]) / nA))
            cells["orth"].append(fmt_err(np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]))))
        s = attempt(svd_factors, A, lib)
        if isinstance(s, str):
            cells["svd"].append(s)
            cells["sv"].append(s)
        else:
            U, sv, V = s
            S = np.diag(sv) if sv.ndim == 1 else sv
            cells["svd"].append(fmt_err(np.linalg.norm(A - U @ S @ V.T) / nA))
            cells["sv"].append("ref" if lib == "numpy" else fmt_err(np.max(abs(np.diag(S) - s_ref))))
    for label, key in (("LU  |PA - LU| / |A|", "lu"), ("QR  |A - QR| / |A|", "qr"), ("QR  |Q'Q - I|", "orth"),
                       ("SVD |A - U S V'| / |A|", "svd"), ("SVD singular values, max abs error", "sv")):
        rows.append((f"{cond:.0e}", label) + tuple(cells[key]))
report.table(["cond(A)", "measure", "NumPy", "Julia LA", "NLA"], rows)
report.save()

# ============================================================================== 4. polynomial regression
report.section("4. Polynomial fit of exact data (Vandermonde matrix, 50 points)",
               "y = Phi w with w = (1, ..., 1), so the true coefficients are known. Normal equations square the condition number "
               "(error about cond^2 * eps); QR and SVD do not (about cond * eps). 'refused' = the package raised an error because "
               "the columns look dependent at this condition number.")
rows = []
x = np.linspace(0, 1, 50)
for deg in [3, 6, 9, 12]:
    Phi = np.vander(x, deg + 1, increasing=True)
    w = np.ones(deg + 1)
    y = Phi @ w

    def numpy_fit():
        return np.linalg.lstsq(Phi, y, rcond=None)[0]

    def julia_fit():
        return np_of(la_solve(julia_matrix(Phi), julia_matrix(y))).ravel()      # least squares for a tall matrix

    def nla_fit(mode):
        return lambda: M(Phi).linear_regression(col(y), mode=mode, intercept=False).to_numpy().ravel()

    cells = []
    for fit in (numpy_fit, julia_fit, nla_fit("normal"), nla_fit("QR"), nla_fit("SVD")):
        got = attempt(fit)
        cells.append(fmt_err(got if isinstance(got, str) else rel(got, w)))
    c = np.linalg.cond(Phi)
    rows.append((deg, f"{c:.0e}", f"{c * EPS:.0e}", f"{c ** 2 * EPS:.0e}") + tuple(cells))
report.table(["degree", "cond(Phi)", "cond * eps", "cond^2 * eps", "NumPy", "Julia LA", "NLA normal", "NLA QR", "NLA SVD"], rows)
report.save()
