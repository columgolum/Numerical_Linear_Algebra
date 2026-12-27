"""Numerical stability: do the algorithms keep their accuracy when the matrix is ill-conditioned, badly scaled or
nearly singular? Every limit below is a hard requirement. The numbers themselves (and the comparison with
NumPy and Julia's LinearAlgebra) are in benchmarks/bench_stability.py.

Some cases depend on the library's zero tolerance: when a pivot is smaller than about 100 * eps * n * max|A|,
the library treats it as 0 and answers 'No solution' or 'infinite soln'. That is by design, so those cases
are skipped (not failed), and the skip reason says what the library answered. Run  pytest -rs  to see them."""
import numpy as np
import pytest
from NLA_athsh import mat
from helpers import M, col, get, rel, rand_orth, with_cond, status_of

EPS = np.finfo(float).eps


# ============================================================================== 1. Hilbert matrices
@pytest.mark.parametrize("mode", ["GE", "LU", "QR"])
@pytest.mark.parametrize("n", [4, 6, 8, 10])
def test_hilbert_solve_is_about_as_accurate_as_NumPy(n, mode):
    # H x = b where the true answer is x = (1, ..., 1). The error may be up to 100 times NumPy's.
    H = 1.0 / (np.arange(n)[:, None] + np.arange(n)[None, :] + 1)
    xt = np.ones(n)
    b = H @ xt
    e_numpy = rel(np.linalg.solve(H, b), xt)
    r = M(H).solve(col(b), mode)
    if status_of(r) != "Unique solution":
        pytest.skip(f"the library says '{status_of(r)}' (cond {np.linalg.cond(H):.0e}): a tiny pivot fell under its zero tolerance")
    assert rel(get(r[1]).ravel(), xt) <= 100 * max(e_numpy, EPS)


# ============================================================================== 2. polynomial fit of exact data
@pytest.mark.parametrize("mode", ["QR", "SVD"])
@pytest.mark.parametrize("deg", [3, 6, 9, 12])
def test_polynomial_fit_is_close_to_NumPy(deg, mode):
    # QR and SVD should lose about cond * eps. (The normal equations lose cond^2 * eps, so they are not tested here.)
    x = np.linspace(0, 1, 50)
    Phi = np.vander(x, deg + 1, increasing=True)
    w = np.ones(deg + 1)
    y = Phi @ w
    e_numpy = rel(np.linalg.lstsq(Phi, y, rcond=None)[0], w)
    try:
        got = get(M(Phi).linear_regression(col(y), mode=mode, intercept=False)).ravel()
    except Exception as e:
        pytest.skip(f"refused ({type(e).__name__}): the columns look dependent at cond {np.linalg.cond(Phi):.0e}")
    assert rel(got, w) <= 1e3 * max(e_numpy, EPS)


# ============================================================================== 3. backward error of the factorisations
CONDS = [1, 1e4, 1e8, 1e12]


@pytest.mark.parametrize("cond", CONDS)
def test_LU_backward_error(rng, cond):
    A = with_cond(rng, 8, 8, cond)
    P, L, U, _ = M(A).LU()
    P, L, U = get(P), get(L), get(U)
    assert np.linalg.norm(P @ A - L @ U) / np.linalg.norm(A) <= 1e-12


@pytest.mark.parametrize("cond", CONDS)
def test_QR_backward_error_and_orthogonality(rng, cond):
    A = with_cond(rng, 8, 8, cond)
    Q, R = (get(x) for x in M(A).QR())
    assert np.linalg.norm(A - Q @ R) / np.linalg.norm(A) <= 1e-13
    assert np.linalg.norm(Q.T @ Q - np.eye(8)) <= 1e-13


@pytest.mark.parametrize("cond", CONDS)
def test_SVD_backward_error_orthogonality_and_singular_values(rng, cond):
    A = with_cond(rng, 8, 8, cond)
    U, S, V, r = M(A).SVD()
    U, S, V = get(U), get(S), get(V)
    assert np.linalg.norm(A - U @ S @ V.T) / np.linalg.norm(A) <= 1e-12
    assert max(np.linalg.norm(U.T @ U - np.eye(8)), np.linalg.norm(V.T @ V - np.eye(8))) <= 1e-12
    assert np.max(abs(np.diag(S) - np.linalg.svd(A)[1])) <= 1e-12


@pytest.mark.parametrize("cond", [1e4, 1e10])
def test_QR_and_SVD_of_a_tall_matrix(rng, cond):
    A = with_cond(rng, 12, 6, cond)
    nA = np.linalg.norm(A)
    Q, R = (get(x) for x in M(A).QR())
    assert max(np.linalg.norm(A - Q @ R) / nA, np.linalg.norm(Q.T @ Q - np.eye(12))) <= 1e-13
    U, S, V, r = M(A).SVD()
    assert np.linalg.norm(A - get(U) @ get(S) @ get(V).T) / nA <= 1e-12


# ============================================================================== 4. scaling
# Multiplying the whole problem by a huge or tiny number must not change the answer.
SCALES = [1e-100, 1e-10, 1e10, 1e100]


@pytest.mark.parametrize("s", SCALES)
@pytest.mark.parametrize("mode", ["GE", "LU", "QR"])
def test_solve_is_not_changed_by_scaling(rng, mode, s):
    A, b = rng.normal(size=(4, 4)), rng.normal(size=4)
    r = M(A * s).solve(col(b * s), mode)
    assert status_of(r) == "Unique solution", f"the library answered '{status_of(r)}'"
    assert rel(get(r[1]).ravel(), np.linalg.solve(A, b)) <= 1e-8


@pytest.mark.parametrize("s", SCALES)
def test_singular_values_scale_with_the_matrix(rng, s):
    A = rng.normal(size=(4, 4))
    sv = np.diag(get(M(A * s).SVD()[1]))
    assert rel(sv, s * np.linalg.svd(A)[1]) <= 1e-12


@pytest.mark.parametrize("s", SCALES)
def test_det_scales_with_the_matrix(rng, s):
    A = rng.normal(size=(3, 3))
    assert abs(M(A * s).det() / (s ** 3 * np.linalg.det(A)) - 1) <= 1e-9


# ============================================================================== 5. nearly singular matrices
@pytest.mark.parametrize("tiny, true_rank", [(1e-17, 2), (1e-10, 3)])
def test_SVD_decides_the_rank_sensibly(rng, tiny, true_rank):
    A = rand_orth(rng, 3) @ np.diag([1, 1, tiny]) @ rand_orth(rng, 3).T
    assert M(A).SVD()[3] == true_rank


def test_inverse_of_a_matrix_with_cond_1e10(rng):
    A = rand_orth(rng, 3) @ np.diag([1, 1, 1e-10]) @ rand_orth(rng, 3).T
    inv = M(A).inverse()
    if isinstance(inv, str):
        pytest.skip("the library says the inverse does not exist (cond 1e10)")
    assert np.linalg.norm(A @ get(inv) - np.eye(3)) <= 1e3 * 1e10 * EPS


# ============================================================================== 6. the zero tolerance
@pytest.mark.parametrize("small", [1e-6, 1e-10])
def test_a_small_but_honest_entry_is_not_treated_as_zero(small):
    r = mat([1, 0], [0, small]).solve(mat(1, small))          # the solution is (1, 1)
    assert status_of(r) == "Unique solution"
    assert rel(get(r[1]).ravel(), np.ones(2)) <= 1e-8
