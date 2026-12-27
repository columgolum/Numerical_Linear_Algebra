"""Robustness benchmark: what do the libraries do when the input is hard, broken or unusual?

    python benchmarks/bench_robustness.py [--cases 200]

Writes benchmarks/results/robustness.md. Two parts:

  1. A behaviour table: the same awkward input is given to NumPy, Julia's LinearAlgebra and NLA, and the outcome is
     classified:   ok              the answer is correct (checked against the equations or a known value)
                   raises ...      the library stopped with an error  (an honest outcome)
                   says: ...       the library returned a status text instead of numbers  (also honest)
                   returns NaN/Inf, or WRONG ...   a silent bad answer  (the outcome to worry about)
  2. Random cases: many small random problems checked against NumPy. This shows rare failures, and how often.
"""
import argparse

import numpy as np

from NLA_athsh import vec
from common import Report, col, jl, julia_matrix, M, rel

parser = argparse.ArgumentParser()
parser.add_argument("--cases", type=int, default=200)
args = parser.parse_args()
rng = np.random.default_rng(7)

report = Report("robustness", "Robustness: NumPy vs Julia LinearAlgebra vs NLA")
la_solve, la_lstsq = jl.seval("la_solve"), jl.seval("la_lstsq")
# full names: NLA has its own `det` and `dot` in Julia's Main, so the plain names could mean NLA's functions
jl_inv, jl_det, jl_rank, jl_eigvals, jl_norm = (jl.seval("LinearAlgebra." + f) for f in ("inv", "det", "rank", "eigvals", "norm"))


def np_of(x):
    return np.array(x, dtype=float)


def short(e):
    first = (str(e).strip().splitlines() or [""])[0]
    return f"{type(e).__name__}: {first[:40]}"


def outcome(fn, judge):
    """Run fn(). An error, a status text, or a value that judge() classifies."""
    try:
        v = fn()
    except Exception as e:
        return "raises " + short(e)
    if isinstance(v, str):
        return "says: " + v[:40]
    return judge(v)


# ============================================================================== 1. behaviour table
report.section("1. Behaviour on awkward input",
               "NLA's `solve` is called with its default mode (QR). `raises` and `says` are honest outcomes. "
               "`returns NaN/Inf` and `WRONG` are silent bad answers.")


def judge_solution(A, b, x_true=None):
    def judge(x):
        x = np.asarray(x, dtype=float).ravel()
        if not np.all(np.isfinite(x)):
            return "returns NaN/Inf"
        residual = np.abs(A @ x - b).max() / (np.abs(A).max() * np.abs(x).max() + np.abs(b).max())
        if residual > 1e-8:
            return f"WRONG (residual {residual:.0e})"
        return "ok" if x_true is None else f"ok (error {rel(x, x_true):.0e})"
    return judge


def solve_cases():
    S = np.array([[1., 1.], [2., 2.]])
    G = np.array([[2., 1.], [1., 3.]])
    Q1 = np.linalg.qr(rng.normal(size=(10, 10)))[0]
    Q2 = np.linalg.qr(rng.normal(size=(10, 10)))[0]
    A17 = Q1 @ np.diag(np.geomspace(1, 1e-17, 10)) @ Q2.T
    x17 = rng.normal(size=10)
    H = 1.0 / (np.arange(13)[:, None] + np.arange(13)[None, :] + 1)
    nan_A = np.array([[1., np.nan], [3., 4.]])
    inf_A = np.array([[1., np.inf], [3., 4.]])
    # name, A, b, true x or None, should the call refuse?
    return [
        ("solve: singular system, many solutions", S, np.array([2., 4.]), None, False),
        ("solve: singular system, no solution", S, np.array([1., 3.]), None, False),
        ("solve: NaN in the matrix", nan_A, np.array([1., 2.]), None, False),
        ("solve: Inf in the matrix", inf_A, np.array([1., 2.]), None, False),
        ("solve: cond(A) = 1e17", A17, A17 @ x17, x17, False),
        ("solve: Hilbert 13 x 13 (cond 1e18)", H, H @ np.ones(13), np.ones(13), False),
        ("solve: every entry times 1e200", G * 1e200, np.array([5., 10.]) * 1e200, np.array([1., 3.]), False),
        ("solve: every entry times 1e-200", G * 1e-200, np.array([5., 10.]) * 1e-200, np.array([1., 3.]), False),
        ("solve: b has the wrong height", G, np.array([1., 2., 3.]), None, True),
    ]


rows = []
for name, A, b, x_true, must_refuse in solve_cases():
    runs = {
        "NumPy": lambda: np.linalg.solve(A, b),
        "Julia LA": lambda: np_of(la_solve(julia_matrix(A), julia_matrix(b))),
        "NLA": lambda: (lambda r: r if isinstance(r, str) else (r[0] if r[0] != "Unique solution" else r[1].to_numpy().ravel()))(M(A).solve(col(b))),
    }
    row = [name]
    for lib, fn in runs.items():
        if must_refuse:
            row.append(outcome(fn, lambda v: "WRONG: returned an answer"))
        else:
            row.append(outcome(fn, judge_solution(A, b, x_true)))
    rows.append(row)

# ---- other operations: each entry is (name, NumPy, Julia LA, NLA, judge)
SING = np.array([[1., 2.], [2., 4.]])
RD = rng.normal(size=(6, 2)) @ rng.normal(size=(2, 5))                          # a 6 x 5 matrix of rank 2
Xd = np.column_stack([np.linspace(0, 1, 10), 2 * np.linspace(0, 1, 10)])        # the second feature is twice the first
yd = 3 * np.linspace(0, 1, 10) + 5
DEF = np.array([[2., 1.], [0., 2.]])                                            # defective: eigenvalue 2 twice, one eigenvector
CYC = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])                      # cyclic permutation: eigenvalues are the cube roots of 1


def near(want, tol=1e-6):
    return lambda v: "ok" if np.allclose(np.asarray(v, dtype=float), want, atol=tol) else f"WRONG ({np.asarray(v).ravel()[:3]})"


def eig_near(want):
    def judge(v):
        got = np.sort_complex(np.array([complex(z) for z in v]))
        return "ok" if np.allclose(got, np.sort_complex(np.array(want, dtype=complex)), atol=1e-6) else f"WRONG ({np.round(got, 3)})"
    return judge


def fit_ok(v):
    pred = np.column_stack([np.ones(10), Xd]) @ np.asarray(v, dtype=float).ravel()
    return "ok" if np.allclose(pred, yd, atol=1e-8) else "WRONG fit"


def mag_ok(want):
    return lambda v: "ok" if np.isfinite(v) and want > 0 and abs(v / want - 1) < 1e-10 else f"WRONG ({v})"


other = [
    ("inverse of a singular matrix", lambda: np.linalg.inv(SING), lambda: np_of(jl_inv(julia_matrix(SING))), lambda: M(SING).inverse(), lambda v: "returns an array"),
    ("det of a singular matrix (true value 0)", lambda: np.linalg.det(SING), lambda: float(jl_det(julia_matrix(SING))), lambda: M(SING).det(), near(0.0, 1e-12)),
    ("rank of a 6 x 5 matrix of rank 2", lambda: np.linalg.matrix_rank(RD), lambda: int(jl_rank(julia_matrix(RD))), lambda: M(RD).rank(), near(2)),
    ("regression with a duplicated feature", lambda: np.linalg.lstsq(np.column_stack([np.ones(10), Xd]), yd, rcond=None)[0],
     lambda: np_of(la_lstsq(julia_matrix(Xd), julia_matrix(yd))), lambda: M(Xd).linear_regression(col(yd)).to_numpy(), fit_ok),
    ("eigenvalues of a defective matrix (2, 2)", lambda: np.linalg.eigvals(DEF), lambda: jl_eigvals(julia_matrix(DEF)), lambda: M(DEF).eigenvalues(), eig_near([2, 2])),
    ("eigenvalues of a cyclic permutation (cube roots of 1)", lambda: np.linalg.eigvals(CYC), lambda: jl_eigvals(julia_matrix(CYC)), lambda: M(CYC).eigenvalues(),
     eig_near(np.exp(2j * np.pi * np.arange(3) / 3))),
    ("length of the vector (1e200, 1e200)", lambda: np.linalg.norm(np.array([1e200, 1e200])), lambda: float(jl_norm(julia_matrix(np.array([1e200, 1e200])))),
     lambda: vec(1e200, 1e200).mag(), mag_ok(1e200 * np.sqrt(2))),
    ("length of the vector (1e-200, 1e-200)", lambda: np.linalg.norm(np.array([1e-200, 1e-200])), lambda: float(jl_norm(julia_matrix(np.array([1e-200, 1e-200])))),
     lambda: vec(1e-200, 1e-200).mag(), mag_ok(1e-200 * np.sqrt(2))),
]
for name, f_np, f_jl, f_nla, judge in other:
    rows.append([name] + [outcome(f, judge) for f in (f_np, f_jl, f_nla)])
report.table(["input", "NumPy", "Julia LA", "NLA"], rows)
report.save()

# ============================================================================== 2. random cases
N = args.cases
report.section(f"2. Random cases against NumPy ({N} per row)",
               "Each row is many small random problems (sizes 1 to 8). A case counts as OK when NLA's answer agrees with NumPy's "
               "(or satisfies the defining equations) and no error is raised. NumPy and Julia are the referees here, so "
               "only NLA's column is shown. Fixed seed: the cases are the same on every run.")


def dims():
    return int(rng.integers(1, 9)), int(rng.integers(1, 9))


def well_conditioned(k):
    while True:
        A = rng.normal(size=(k, k))
        if np.linalg.cond(A) < 1e6:
            return A


def rank_deficient():
    m, k = int(rng.integers(2, 9)), int(rng.integers(2, 9))
    r = int(rng.integers(1, min(m, k)))
    return rng.normal(size=(m, r)) @ rng.normal(size=(r, k)), r


def tall():
    k = int(rng.integers(1, 5))
    X = rng.normal(size=(int(rng.integers(k + 2, 14)), k))
    return X, rng.normal(size=len(X))


def sym():
    k = int(rng.integers(2, 7))
    A = rng.normal(size=(k, k))
    return A + A.T


def eig_sorted(A):
    return np.sort_complex(np.array([complex(z) for z in M(A).eigenvalues()]))


def solve_ok(mode):
    def ok(c):
        r = M(c[0]).solve(col(c[1]), mode)
        return r[0] == "Unique solution" and np.allclose(r[1].to_numpy().ravel(), np.linalg.solve(*c), atol=1e-7)
    return ok


def regression_ok(mode):
    def ok(c):
        X, y = c
        want = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0]
        return np.allclose(M(X).linear_regression(col(y), mode=mode).to_numpy().ravel(), want, atol=1e-6)
    return ok


def lu_ok(A):
    P, L, U, r = M(A).LU()
    return np.allclose(P.to_numpy() @ A, L.to_numpy() @ U.to_numpy(), atol=1e-10) and r == min(A.shape)


def qr_ok(A):
    Q, R = (x.to_numpy() for x in M(A).QR())
    return np.allclose(Q @ R, A, atol=1e-10) and np.allclose(Q.T @ Q, np.eye(A.shape[0]), atol=1e-10)


def svd_ok(A):
    U, S, V, r = M(A).SVD()
    U, S, V = U.to_numpy(), S.to_numpy(), V.to_numpy()
    k = min(A.shape)
    return np.allclose(U @ S @ V.T, A, atol=1e-9) and np.allclose(np.diag(S[:k, :k]), np.linalg.svd(A)[1], atol=1e-9) and r == k


CATEGORIES = [
    ("solve GE, well-conditioned square", lambda: (lambda k: (well_conditioned(k), rng.normal(size=k)))(int(rng.integers(1, 9))), solve_ok("GE")),
    ("solve LU, well-conditioned square", lambda: (lambda k: (well_conditioned(k), rng.normal(size=k)))(int(rng.integers(1, 9))), solve_ok("LU")),
    ("solve QR, well-conditioned square", lambda: (lambda k: (well_conditioned(k), rng.normal(size=k)))(int(rng.integers(1, 9))), solve_ok("QR")),
    ("inverse, well-conditioned", lambda: well_conditioned(int(rng.integers(1, 9))), lambda A: np.linalg.norm(A @ M(A).inverse().to_numpy() - np.eye(len(A))) < 1e-8),
    ("LU: PA = LU and rank", lambda: rng.normal(size=dims()), lu_ok),
    ("QR: A = QR, Q orthogonal", lambda: rng.normal(size=dims()), qr_ok),
    ("SVD: A = U S V', singular values, rank", lambda: rng.normal(size=dims()), svd_ok),
    ("rank of a rank-deficient matrix, by SVD", rank_deficient, lambda c: M(c[0]).SVD()[3] == c[1]),
    ("rank of a rank-deficient matrix, by ref", rank_deficient, lambda c: M(c[0]).ref()[1] == c[1]),
    ("rank of a rank-deficient matrix, by LU", rank_deficient, lambda c: M(c[0]).LU()[3] == c[1]),
    ("regression normal", tall, regression_ok("normal")),
    ("regression QR", tall, regression_ok("QR")),
    ("regression SVD", tall, regression_ok("SVD")),
    ("eigenvalues, symmetric", sym, lambda A: np.allclose(eig_sorted(A).real, np.linalg.eigvalsh(A), atol=1e-7 * (1 + np.linalg.norm(A)))),
    ("eigenvalues, general (non-symmetric)", lambda: rng.normal(size=(lambda k: (k, k))(int(rng.integers(2, 7)))),
     lambda A: np.allclose(eig_sorted(A), np.sort_complex(np.linalg.eigvals(A)), atol=1e-6 * (1 + np.linalg.norm(A)))),
]
rows = []
for name, make_case, check in CATEGORIES:
    print(f"  {name} ...", flush=True)
    good, first_bad = 0, []
    for i in range(N):
        case = make_case()
        try:
            ok = bool(check(case))
        except Exception:
            ok = False
        good += ok
        if not ok and len(first_bad) < 5:
            first_bad.append(i)
    rows.append((name, f"{good}/{N}", f"{100 * good / N:.1f}%", ", ".join(map(str, first_bad)) or "-"))
report.table(["category", "OK", "rate", "first failing case numbers"], rows)
report.text("The case numbers are repeatable: with the same seed, case k is the same problem on every run.")
report.save()
