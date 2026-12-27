"""Phase 4: LU, QR, SVD, and what is built on SVD (rank, pseudo_inv)."""
import numpy as np
import pytest
from NLA_athsh import mat, identity, zeros
from helpers import M, get


# ------------------------------------------------------------------ LU
def test_LU_factors(rng):
    B = rng.normal(size=(4, 4))
    P, L, U, rank = M(B).LU()
    P, L, U = get(P), get(L), get(U)
    assert np.allclose(P @ B, L @ U)              # P A = L U
    assert np.allclose(np.triu(U), U)             # U is upper triangular
    assert np.allclose(np.tril(L), L)             # L is lower triangular ...
    assert np.allclose(np.diag(L), 1)             # ... with ones on the diagonal
    assert rank == 4


# ------------------------------------------------------------------ QR
@pytest.mark.parametrize("shape", [(5, 3), (4, 4), (3, 5)])
def test_QR_factors(rng, shape):
    B = rng.normal(size=shape)
    Q, R = M(B).QR()
    Q, R = get(Q), get(R)
    assert np.allclose(Q @ R, B)                          # A = Q R
    assert np.allclose(Q.T @ Q, np.eye(shape[0]))         # Q is orthogonal
    assert np.allclose(np.tril(R, -1), 0)                 # R is upper triangular


# ------------------------------------------------------------------ SVD
@pytest.mark.parametrize("shape", [(5, 3), (4, 4), (3, 5)])
def test_SVD_factors(rng, shape):
    B = rng.normal(size=shape)
    U, S, V, rank = M(B).SVD()
    U, S, V = get(U), get(S), get(V)
    k = min(shape)
    sv = np.diag(S[:k, :k])
    assert np.allclose(U @ S @ V.T, B, atol=1e-10)                       # A = U S V'
    assert np.allclose(sv, np.linalg.svd(B)[1], atol=1e-10)              # singular values match NumPy
    assert np.all(np.diff(sv) <= 1e-12)                                  # and are sorted, biggest first
    assert rank == k
    assert np.allclose(U.T @ U, np.eye(shape[0]), atol=1e-10)            # U and V are orthogonal
    assert np.allclose(V.T @ V, np.eye(shape[1]), atol=1e-10)


def test_SVD_of_a_diagonal_matrix():
    U, S, V, rank = mat([3, 0, 0], [0, 2, 0], [0, 0, 1]).SVD()
    assert np.allclose(np.diag(get(S)), [3, 2, 1]) and rank == 3


def test_SVD_rank_of_a_rank_one_matrix():
    assert mat([1, 2], [2, 4]).SVD()[3] == 1


# ------------------------------------------------------------------ rank
@pytest.mark.parametrize("shape", [(5, 3), (3, 5)])
def test_rank_of_a_random_matrix(rng, shape):
    assert M(rng.normal(size=shape)).rank() == 3


def test_rank_of_special_matrices():
    assert identity(4).rank() == 4
    assert zeros(3, 3).rank() == 0
    assert mat([1, 2], [2, 4]).rank() == 1


def test_rank_of_a_matrix_built_with_rank_2(rng):
    assert M(rng.normal(size=(6, 2)) @ rng.normal(size=(2, 5))).rank() == 2


# ------------------------------------------------------------------ pseudo_inverse
def penrose_ok(A, P):
    """The four Penrose conditions that define the pseudo-inverse."""
    return (np.allclose(A @ P @ A, A, atol=1e-9) and np.allclose(P @ A @ P, P, atol=1e-9)
            and np.allclose((A @ P).T, A @ P, atol=1e-9) and np.allclose((P @ A).T, P @ A, atol=1e-9))


@pytest.mark.parametrize("shape", [(5, 3), (3, 5), (4, 4), (6, 1)])
def test_pseudo_inv_matches_NumPy_and_satisfies_the_Penrose_conditions(rng, shape):
    B = rng.normal(size=shape)
    P = get(M(B).pseudo_inv())
    assert P.shape == (shape[1], shape[0])
    assert np.allclose(P, np.linalg.pinv(B), atol=1e-9)
    assert penrose_ok(B, P)


def test_pseudo_inv_of_a_rank_deficient_matrix(rng):
    B = rng.normal(size=(6, 2)) @ rng.normal(size=(2, 5))
    assert np.allclose(get(M(B).pseudo_inv()), np.linalg.pinv(B, rcond=1e-10), atol=1e-8)


def test_pseudo_inv_of_an_invertible_matrix_is_its_inverse(rng):
    A = rng.normal(size=(4, 4))
    assert np.allclose(get(M(A).pseudo_inv()), np.linalg.inv(A), atol=1e-8)


def test_pseudo_inv_of_zeros_is_zeros():
    P = zeros(3, 2).pseudo_inv()
    assert tuple(P.dim()) == (2, 3) and not get(P).any()


def test_pseudo_inv_times_y_is_the_least_squares_solution(rng):
    X, y = rng.normal(size=(8, 3)), rng.normal(size=(8, 1))
    assert np.allclose(get(M(X).pseudo_inv() * M(y)), np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-9)


def test_pseudo_inv_works_with_dependent_columns(rng):
    X, y = rng.normal(size=(8, 2)), rng.normal(size=(8, 1))
    Xd = np.column_stack([X[:, 0], X[:, 1], X[:, 0] + X[:, 1]])      # third column = first + second
    assert np.allclose(get(M(Xd).pseudo_inv() * M(y)), np.linalg.pinv(Xd, rcond=1e-10) @ y, atol=1e-8)
