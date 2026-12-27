"""Robustness: random cases, edge cases (1x1, zero matrix, identity, zero pivot, wide, tall, ...),
cross-checks between the functions, no side effects, same answer twice, wrong input raises an error."""
import numpy as np
import pytest
from NLA_athsh import mat
from helpers import M, col, get, cplx, well_conditioned, fuzz


def dims(rng):
    return int(rng.integers(1, 9)), int(rng.integers(1, 9))


def check_fuzz(n, make_case, check, what):
    bad = fuzz(n, make_case, check)
    assert not bad, f"{what}: {len(bad)} of {n} random cases failed, first cases {bad[:6]}"


# ============================================================================== 1. random cases against NumPy
@pytest.mark.parametrize("mode", ["GE", "LU", "QR"])
def test_random_square_solves(rng, mode):
    def case():
        n = int(rng.integers(1, 9))
        return well_conditioned(rng, n), rng.normal(size=n)
    def ok(c):
        r = M(c[0]).solve(col(c[1]), mode)
        return r[0] == "Unique solution" and np.allclose(get(r[1]).ravel(), np.linalg.solve(*c), atol=1e-7)
    check_fuzz(100, case, ok, f"solve {mode}")


def test_random_inverses(rng):
    check_fuzz(100, lambda: well_conditioned(rng, int(rng.integers(1, 9))),
               lambda A: np.linalg.norm(A @ get(M(A).inverse()) - np.eye(len(A))) < 1e-8, "inverse")


def test_random_determinants(rng):
    check_fuzz(100, lambda: well_conditioned(rng, int(rng.integers(1, 9))),
               lambda A: abs(M(A).det() - np.linalg.det(A)) <= 1e-8 * max(abs(np.linalg.det(A)), 1e-3), "det")


def test_random_LU(rng):
    def ok(A):
        P, L, U, r = M(A).LU()
        return np.allclose(get(P) @ A, get(L) @ get(U), atol=1e-10) and r == min(A.shape)
    check_fuzz(100, lambda: rng.normal(size=dims(rng)), ok, "LU")


def test_random_QR(rng):
    def ok(A):
        Q, R = (get(x) for x in M(A).QR())
        return (np.allclose(Q @ R, A, atol=1e-10) and np.allclose(Q.T @ Q, np.eye(A.shape[0]), atol=1e-10)
                and np.allclose(np.tril(R, -1), 0, atol=1e-12))
    check_fuzz(100, lambda: rng.normal(size=dims(rng)), ok, "QR")


def test_random_SVD(rng):
    def ok(A):
        U, S, V, r = M(A).SVD()
        U, S, V = get(U), get(S), get(V)
        k = min(A.shape)
        return (np.allclose(U @ S @ V.T, A, atol=1e-9) and np.allclose(np.diag(S[:k, :k]), np.linalg.svd(A)[1], atol=1e-9)
                and r == k)
    check_fuzz(100, lambda: rng.normal(size=dims(rng)), ok, "SVD")


def rank_deficient(rng):
    m, n = int(rng.integers(2, 9)), int(rng.integers(2, 9))
    r = int(rng.integers(1, min(m, n)))
    return rng.normal(size=(m, r)) @ rng.normal(size=(r, n)), r


@pytest.mark.parametrize("name, rank_of", [
    ("ref", lambda A: M(A).ref()[1]),
    ("rref", lambda A: M(A).rref()[1]),
    ("LU", lambda A: M(A).LU()[3]),
    ("SVD", lambda A: M(A).SVD()[3]),
])
def test_rank_of_random_rank_deficient_matrices(rng, name, rank_of):
    check_fuzz(100, lambda: rank_deficient(rng), lambda c: rank_of(c[0]) == c[1], f"rank by {name}")


def test_nullity_is_columns_minus_rank(rng):
    check_fuzz(100, lambda: rank_deficient(rng), lambda c: M(c[0]).ref()[2] == c[0].shape[1] - c[1], "nullity")


# ============================================================================== 2. edge cases
def test_1x1_solve():
    r = mat([5]).solve(mat(10))
    assert r[0] == "Unique solution" and np.isclose(get(r[1])[0, 0], 2)


def test_1x1_det_inverse_trace():
    assert np.isclose(mat([4]).det(), 4)
    assert np.isclose(get(mat([4]).inverse())[0, 0], 0.25)
    assert mat([4]).trace() == 4


def test_zero_matrix():
    Z = np.zeros((3, 3))
    R, rank, nullity = M(Z).ref()
    assert rank == 0 and nullity == 3
    assert M(Z).LU()[3] == 0
    U, S, V, r = M(Z).SVD()
    assert r == 0 and np.allclose(get(S), 0)
    assert isinstance(M(Z).inverse(), str) and abs(M(Z).det()) < 1e-12


def test_identity_matrix():
    I3 = np.eye(3)
    assert np.isclose(M(I3).det(), 1) and np.allclose(get(M(I3).inverse()), I3) and M(I3).trace() == 3
    Q, R = M(I3).QR()
    assert np.allclose(get(Q) @ get(R), I3)
    assert np.allclose(np.diag(get(M(I3).SVD()[1])), 1)


def test_zero_in_the_first_pivot():
    P = np.array([[0., 1.], [1., 0.]])
    r = M(P).solve(col([3, 4]), "LU")
    assert r[0] == "Unique solution" and np.allclose(get(r[1]).ravel(), [4, 3])
    assert np.isclose(M(P).det(), -1) and M(P).LU()[3] == 2


def test_wide_matrix(rng):
    W = rng.normal(size=(2, 5))
    R, rank, nullity = M(W).ref()
    assert rank == 2 and nullity == 3
    Q, Rq = M(W).QR()
    U, S, V, _ = M(W).SVD()
    assert np.allclose(get(Q) @ get(Rq), W) and np.allclose(get(U) @ get(S) @ get(V).T, W)


def test_column_matrix(rng):
    T = rng.normal(size=(5, 1))
    Q, R = M(T).QR()
    U, S, V, r = M(T).SVD()
    assert np.allclose(get(Q) @ get(R), T) and np.allclose(get(U) @ get(S) @ get(V).T, T) and r == 1


def test_row_matrix_singular_value_is_its_norm(rng):
    Rw = rng.normal(size=(1, 5))
    assert np.isclose(get(M(Rw).SVD()[1])[0, 0], np.linalg.norm(Rw))


def test_integer_input():
    r = mat([2, 1], [1, 3]).solve(mat(5, 10))
    assert np.allclose(get(r[1]).ravel(), [1, 3])


def test_huge_entries(rng):
    A, b = well_conditioned(rng, 4), rng.normal(size=4)
    got = get(M(A * 1e8).solve(col(b * 1e8))[1]).ravel()
    assert np.allclose(got, np.linalg.solve(A, b), atol=1e-7)


# ============================================================================== 3. cross-checks between the functions
@pytest.fixture
def pair(rng):
    return well_conditioned(rng, 5), rng.normal(size=(5, 5)), rng.normal(size=5)


def test_det_from_LU(pair):
    A, _, _ = pair
    P, L, U, r = M(A).LU()
    d = np.linalg.det(get(P)) * np.prod(np.diag(get(U)))
    assert np.isclose(M(A).det(), d, rtol=1e-8)


def test_abs_det_is_the_product_of_the_singular_values(pair):
    A, _, _ = pair
    assert np.isclose(abs(M(A).det()), np.prod(np.diag(get(M(A).SVD()[1]))), rtol=1e-8)


def test_sum_of_squared_singular_values_is_the_squared_frobenius_norm(pair):
    A, _, _ = pair
    assert np.isclose(np.sum(np.diag(get(M(A).SVD()[1])) ** 2), np.sum(A ** 2))


def test_A_times_inverse_is_the_identity(pair):
    A, _, _ = pair
    assert np.allclose(get(M(A) * M(A).inverse()), np.eye(5), atol=1e-9)


def test_LU_plus_the_two_substitutions_solve_the_system(pair):
    A, _, b = pair
    P, L, U, r = M(A).LU()
    y = get(M(get(L)).forward_substitution(M(get(P) @ b.reshape(-1, 1))))
    x = get(M(get(U)).back_substitution(M(y)))
    assert np.allclose(A @ x.ravel(), b, atol=1e-8)


# ============================================================================== 4. a function must never change its input
OPS_ON_ONE_MATRIX = {
    "ref": lambda m, b: m.ref(), "rref": lambda m, b: m.rref(), "LU": lambda m, b: m.LU(), "QR": lambda m, b: m.QR(),
    "SVD": lambda m, b: m.SVD(), "inverse": lambda m, b: m.inverse(), "det": lambda m, b: m.det(),
    "trace": lambda m, b: m.trace(), "transpose": lambda m, b: m.transpose(), "scale": lambda m, b: m.scale(3),
    "solve GE": lambda m, b: m.solve(b, "GE"), "solve LU": lambda m, b: m.solve(b, "LU"),
    "solve QR": lambda m, b: m.solve(b, "QR"), "augment": lambda m, b: m.augment(b),
    "eigenvalues": lambda m, b: m.eigenvalues(), "eigenvectors": lambda m, b: m.eigenvectors(),
    "A * A": lambda m, b: m * m, "A + A": lambda m, b: m + m,
}


@pytest.mark.parametrize("name", list(OPS_ON_ONE_MATRIX))
def test_function_leaves_its_input_unchanged(rng, name):
    A = rng.normal(size=(4, 4))
    S, b = A + A.T, rng.normal(size=4)
    m, bb = M(S), col(b)
    before, b_before = get(m).copy(), get(bb).copy()
    OPS_ON_ONE_MATRIX[name](m, bb)
    assert np.array_equal(before, get(m)), f"{name} changed the matrix"
    assert np.array_equal(b_before, get(bb)), f"{name} changed b"


def test_regression_and_predict_leave_their_input_unchanged(rng):
    X, y = rng.normal(size=(12, 3)), rng.normal(size=12)      # a tall X, as regression needs
    mx, my = M(X), col(y)
    before, y_before = get(mx).copy(), get(my).copy()
    w = mx.linear_regression(my)
    mx.predict(w)
    assert np.array_equal(before, get(mx)) and np.array_equal(y_before, get(my))


# ============================================================================== 5. the same call twice gives the same answer
TWICE = {
    "ref": lambda m, b: get(m.ref()[0]), "LU": lambda m, b: get(m.LU()[2]), "QR": lambda m, b: get(m.QR()[1]),
    "SVD": lambda m, b: get(m.SVD()[1]), "solve": lambda m, b: get(m.solve(col(b))[1]),
    "inverse": lambda m, b: get(m.inverse()), "eigenvalues": lambda m, b: cplx(m.eigenvalues()),
}


@pytest.mark.parametrize("name", list(TWICE))
def test_function_is_repeatable(rng, name):
    A = rng.normal(size=(4, 4))
    S, b = A + A.T, rng.normal(size=4)
    assert np.array_equal(TWICE[name](M(S), b), TWICE[name](M(S), b))


# ============================================================================== 6. wrong input raises an error
# (wrong input for eigen, regression, vec and the substitutions is tested in their own files)
BAD_CALLS = {
    "det of a non-square matrix": lambda: mat([1, 2, 3], [4, 5, 6]).det(),
    "inverse of a non-square matrix": lambda: mat([1, 2, 3], [4, 5, 6]).inverse(),
    "trace of a non-square matrix": lambda: mat([1, 2, 3], [4, 5, 6]).trace(),
    "augment with b of the wrong height": lambda: mat([1, 2], [3, 4]).augment(mat(1, 2, 3)),
    "solve with b of the wrong height": lambda: mat([1, 2], [3, 4]).solve(mat(1, 2, 3)),
    "solve with a misspelt mode": lambda: mat([1, 2], [3, 4]).solve(mat(1, 2), "qr"),
    "A * B with sizes that do not match": lambda: mat([1, 2, 3], [4, 5, 6]) * mat([1, 2, 3], [4, 5, 6]),
    "A + B with different shapes": lambda: mat([1, 2, 3], [4, 5, 6]) + mat([1, 2], [3, 4], [5, 6]),
}


@pytest.mark.parametrize("name", list(BAD_CALLS))
def test_wrong_input_raises(name):
    with pytest.raises(Exception):
        BAD_CALLS[name]()
