"""mat basics: shape, +, -, *, transpose, scale, trace, indexing, col/row, len, negation, division,
identity(), zeros(). The operators @ and == are not in the package yet (marked xfail)."""
import numpy as np
import pytest
from NLA_athsh import mat, identity, zeros
from helpers import M, get


def A23():
    """A fresh 2 x 3 matrix [[1, 2, 3], [4, 5, 6]] every time (so no test can spoil another)."""
    return mat([1, 2, 3], [4, 5, 6])


# ------------------------------------------------------------------ shape and arithmetic
def test_dim():
    assert tuple(M([[2, 1], [1, 3]]).dim()) == (2, 2)
    assert tuple(A23().dim()) == (2, 3)


def test_transpose_shape(rng):
    assert get(M(rng.normal(size=(3, 2))).transpose()).shape == (2, 3)


def test_double_transpose_is_the_original(rng):
    A = rng.normal(size=(3, 4))
    assert np.array_equal(get(M(A).transpose().transpose()), A)


def test_matrix_product():
    A, B = np.array([[2., 1.], [1., 3.]]), np.array([[0., 1.], [4., -2.]])
    assert np.allclose(get(M(A) * M(B)), A @ B)


def test_product_of_transposes(rng):
    A, B = rng.normal(size=(5, 5)), rng.normal(size=(5, 5))
    assert np.allclose(get((M(A) * M(B)).transpose()), get(M(B).transpose() * M(A).transpose()))


def test_add_and_sub():
    A, B = np.array([[2., 1.], [1., 3.]]), np.array([[0., 1.], [4., -2.]])
    assert np.allclose(get(M(A) + M(B)), A + B)
    assert np.allclose(get(M(A) - M(B)), A - B)


def test_scale():
    A = np.array([[2., 1.], [1., 3.]])
    assert np.allclose(get(M(A).scale(2)), 2 * A)


def test_trace():
    assert np.isclose(M([[2, 1], [1, 3]]).trace(), 5)


def test_product_with_wrong_shapes_raises(rng):
    with pytest.raises(Exception):
        M(rng.normal(size=(2, 3))) * M(rng.normal(size=(2, 3)))


def test_add_with_different_shapes_raises():
    with pytest.raises(Exception):
        A23() + A23().transpose()


def test_sub_with_different_shapes_raises():
    with pytest.raises(Exception):
        A23() - A23().transpose()


# ------------------------------------------------------------------ A[i, j]
def test_getitem():
    A = A23()
    assert A[0, 0] == 1 and A[1, 2] == 6


def test_every_entry():
    A = A23()
    assert all(A[i, j] == 3 * i + j + 1 for i in range(2) for j in range(3))


@pytest.mark.parametrize("idx", [(2, 0), (0, 3), (-1, 0)])
def test_getitem_out_of_range_raises_indexerror(idx):
    with pytest.raises(IndexError):
        A23()[idx]


def test_setitem_changes_only_that_entry():
    A = A23()
    A[0, 1] = 99
    assert A[0, 1] == 99 and A[0, 0] == 1 and A[1, 2] == 6


def test_setitem_accepts_a_float():
    A = A23()
    A[1, 1] = 2.5
    assert A[1, 1] == 2.5


def test_setitem_out_of_range_raises_indexerror():
    A = A23()
    with pytest.raises(IndexError):
        A[2, 0] = 1


# ------------------------------------------------------------------ col and row
def test_col():
    A = A23()
    assert tuple(A.col(1).dim()) == (2, 1)
    assert np.array_equal(get(A.col(1)), [[2], [5]])
    assert np.array_equal(get(A.col(2)), [[3], [6]])


def test_row():
    A = A23()
    assert tuple(A.row(1).dim()) == (1, 3)
    assert np.array_equal(get(A.row(1)), [[4, 5, 6]])
    assert np.array_equal(get(A.row(0)), [[1, 2, 3]])


@pytest.mark.parametrize("j", [3, -1])
def test_col_out_of_range_raises_indexerror(j):
    with pytest.raises(IndexError):
        A23().col(j)


@pytest.mark.parametrize("i", [2, -1])
def test_row_out_of_range_raises_indexerror(i):
    with pytest.raises(IndexError):
        A23().row(i)


def test_col_and_row_of_a_1x1_matrix():
    assert tuple(mat([7]).col(0).dim()) == (1, 1)
    assert tuple(mat([7]).row(0).dim()) == (1, 1)


def test_a_transposed_row_is_a_valid_right_hand_side():
    assert mat([2, 0], [0, 4]).solve(mat([2, 8]).transpose())[0] == "Unique solution"


# ------------------------------------------------------------------ A * 3, 3 * A, -A, A / 3, len
def test_times_a_number_on_the_right_and_left():
    A = A23()
    assert np.array_equal(get(A * 3), 3 * get(A))
    assert np.array_equal(get(3 * A), 3 * get(A))


def test_times_a_float_is_the_same_on_both_sides():
    A = A23()
    assert np.array_equal(get(A * 0.5), get(0.5 * A))


def test_times_a_number_equals_scale():
    A = A23()
    assert np.array_equal(get(A * 3), get(A.scale(3)))


def test_times_a_number_does_not_change_the_matrix():
    A = A23()
    A * 3
    assert np.array_equal(get(A), [[1, 2, 3], [4, 5, 6]])


def test_product_of_two_matrices_still_works():
    A = A23()
    assert np.array_equal(get(A * A.transpose()), get(A) @ get(A).T)


def test_negation():
    assert np.array_equal(get(-A23()), -get(A23()))
    assert np.array_equal(get(-(-A23())), get(A23()))


def test_division_by_a_number():
    assert np.allclose(get(A23() / 2), get(A23()) / 2, rtol=1e-15)
    assert np.allclose(get(A23() / 3), get(A23()) / 3, rtol=1e-14)


def test_division_by_zero_raises_zerodivisionerror():
    with pytest.raises(ZeroDivisionError):
        A23() / 0


def test_division_by_a_matrix_raises_typeerror():
    with pytest.raises(TypeError):
        A23() / A23()


def test_len_is_the_number_of_rows():
    assert len(A23()) == 2
    assert len(mat(1, 2, 3, 4)) == 4      # a column of 4 numbers
    assert len(mat([1, 2, 3, 4])) == 1    # a row of 4 numbers


# ------------------------------------------------------------------ identity and zeros
def test_identity():
    assert np.array_equal(get(identity(3)), np.eye(3))
    assert np.array_equal(get(identity(1)), [[1.0]])


def test_zeros():
    Z = zeros(2, 3)
    assert tuple(Z.dim()) == (2, 3) and not get(Z).any()


def test_identity_and_zeros_act_as_expected(rng):
    A = rng.normal(size=(4, 4))
    assert np.allclose(get(M(A) * identity(4)), A)
    assert np.allclose(get(M(A) + zeros(4, 4)), A)


# ------------------------------------------------------------------ operators that are not written yet
@pytest.mark.xfail(reason="__matmul__ (A @ B) is not in the package yet", strict=False)
def test_matmul_operator():
    assert np.array_equal(get(A23() @ A23().transpose()), get(A23() * A23().transpose()))


@pytest.mark.xfail(reason="__eq__ (A == B) is not in the package yet", strict=False)
def test_equality_of_two_matrices():
    assert A23() == A23()
    assert not (A23() == mat([1, 2, 3], [4, 5, 7]))
    assert not (A23() == A23().transpose())


@pytest.mark.xfail(reason="__eq__ (A == B) is not in the package yet", strict=False)
def test_not_equal_is_the_opposite_of_equal():
    assert (A23() != mat([1, 2, 3], [4, 5, 7])) and not (A23() != A23())
