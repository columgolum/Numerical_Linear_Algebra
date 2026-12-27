"""Phase 3: ref, rref, det, inverse, augment, solve / solveLSE (modes GE, LU, QR),
back and forward substitution."""
import numpy as np
import pytest
from NLA_athsh import mat
from helpers import M, col, get, status_of


# ------------------------------------------------------------------ ref and rref
def test_rref_matrix_rank_and_nullity():
    R, rank, nullity = mat([1, 2, 3], [2, 4, 6], [1, 0, 1]).rref()
    assert np.allclose(get(R), [[1, 0, 1], [0, 1, 1], [0, 0, 0]])
    assert rank == 2 and nullity == 1


def test_ref_rank_and_nullity():
    R, rank, nullity = mat([1, 2, 3], [2, 4, 6], [1, 0, 1]).ref()
    assert rank == 2 and nullity == 1
    assert np.allclose(get(R)[2], 0)          # the dependent row became a row of zeros


# ------------------------------------------------------------------ det and inverse
def test_det():
    assert np.isclose(M([[2, 1], [1, 3]]).det(), 5)


def test_inverse():
    A = np.array([[2., 1.], [1., 3.]])
    assert np.allclose(get(M(A).inverse()), np.linalg.inv(A))


def test_inverse_of_a_singular_matrix_is_a_text():
    assert isinstance(mat([1, 2], [2, 4]).inverse(), str)


# ------------------------------------------------------------------ augment
def test_augment(rng):
    A, b = rng.normal(size=(5, 3)), rng.normal(size=5)
    aug = get(M(A).augment(col(b)))
    assert aug.shape == (5, 4)
    assert np.allclose(aug[:, :3], A) and np.allclose(aug[:, 3], b)


# ------------------------------------------------------------------ solve and solveLSE
def test_solve_2x2():
    st, x = mat([2, 1], [1, 3]).solve(mat(5, 10))
    assert st == "Unique solution" and np.allclose(get(x).ravel(), [1, 3])


@pytest.mark.parametrize("mode", ["GE", "LU", "QR"])
def test_solve_square_system(rng, mode):
    S, xs = rng.normal(size=(4, 4)), rng.normal(size=4)
    st, x = M(S).solve(col(S @ xs), mode)
    assert st == "Unique solution"
    assert np.allclose(get(x).ravel(), xs, atol=1e-8)


def test_solveLSE_on_an_augmented_matrix(rng):
    S, xs = rng.normal(size=(4, 4)), rng.normal(size=4)
    st, x = M(S).augment(col(S @ xs)).solveLSE("LU")
    assert st == "Unique solution" and np.allclose(get(x).ravel(), xs, atol=1e-8)


def test_solve_tall_consistent_system_with_QR(rng):
    T, xt = rng.normal(size=(6, 3)), rng.normal(size=3)
    st, x = M(T).solve(col(T @ xt), "QR")
    assert st == "Unique solution" and np.allclose(get(x).ravel(), xt, atol=1e-8)


def test_solve_tall_inconsistent_system_with_QR(rng):
    T, xt = rng.normal(size=(6, 3)), rng.normal(size=3)
    assert M(T).solve(col(T @ xt + rng.normal(size=6)), "QR") == "No solution exists"


def test_solve_inconsistent_system():
    assert mat([1, 1], [1, 1]).solve(mat(1, 2)) == "No solution exists"


def test_solve_underdetermined_system_gives_a_particular_solution_and_a_null_space_basis():
    A = np.array([[1., 1.], [2., 2.]])
    res = mat([1, 1], [2, 2]).solve(mat(2, 4))
    x0, basis = get(res[1]).ravel(), get(res[2][0]).ravel()
    assert res[0] == "infinite soln"
    assert np.allclose(A @ x0, [2, 4])            # x0 solves the system
    assert np.allclose(A @ basis, 0)              # the basis vector is in the null space
    assert np.linalg.norm(basis) > 1e-8           # ... and is not the zero vector


def test_solve_with_a_misspelt_mode_raises():
    with pytest.raises(Exception):
        mat([2, 1], [1, 3]).solve(mat(5, 10), "qr")


def test_solve_with_b_of_the_wrong_height_raises(rng):
    with pytest.raises(Exception):
        M(rng.normal(size=(4, 4))).solve(col(np.ones(3)))


def test_solve_GE_LU_and_QR_agree(rng):
    A, b = rng.normal(size=(5, 5)), rng.normal(size=5)
    x = {m: get(M(A).solve(col(b), m)[1]) for m in ["GE", "LU", "QR"]}
    assert np.allclose(x["GE"], x["LU"], atol=1e-8) and np.allclose(x["GE"], x["QR"], atol=1e-8)


def test_solve_equals_inverse_times_b(rng):
    A, b = rng.normal(size=(5, 5)), rng.normal(size=5)
    assert np.allclose(get(M(A).solve(col(b))[1]), get(M(A).inverse() * col(b)), atol=1e-8)


def test_solution_has_a_small_residual(rng):
    A, b = rng.normal(size=(5, 5)), rng.normal(size=5)
    assert np.linalg.norm(A @ get(M(A).solve(col(b))[1]).ravel() - b) < 1e-9


# ------------------------------------------------------------------ back and forward substitution
def test_back_substitution(rng):
    U, c = np.triu(rng.normal(size=(4, 4))) + 3 * np.eye(4), rng.normal(size=4)
    assert np.allclose(get(M(U).back_substitution(col(c))).ravel(), np.linalg.solve(U, c))


def test_forward_substitution(rng):
    L, c = np.tril(rng.normal(size=(4, 4))) + 3 * np.eye(4), rng.normal(size=4)
    assert np.allclose(get(M(L).forward_substitution(col(c))).ravel(), np.linalg.solve(L, c))


def test_back_substitution_with_a_zero_on_the_diagonal_raises(rng):
    U = np.triu(rng.normal(size=(4, 4))) + 3 * np.eye(4)
    U[2, 2] = 0.0
    with pytest.raises(Exception):
        M(U).back_substitution(col(rng.normal(size=4)))


def test_forward_substitution_with_a_non_square_L_raises(rng):
    with pytest.raises(Exception):
        M(rng.normal(size=(2, 3))).forward_substitution(col(np.ones(2)))
