"""The NumPy bridge: to_mat (NumPy -> mat), to_numpy (mat -> NumPy), __array__ (NumPy functions accept a mat),
copy or share memory (copy=False, as_it_is=True)."""
import numpy as np
import pytest
from juliacall import Main as jl
from NLA_athsh import mat, to_mat
from helpers import get

A_NP = np.array([[1., 2., 3.], [4., 5., 6.]])        # 2 x 3, C order


def A():
    return mat([1, 2, 3], [4, 5, 6])                 # holds Number entries


# ------------------------------------------------------------------ to_mat : NumPy -> mat
def test_to_mat_result_is_a_mat_with_the_right_shape_and_entries():
    B = to_mat(A_NP)
    assert isinstance(B, mat)
    assert tuple(B.dim()) == (2, 3)
    assert np.array_equal(get(B), A_NP)


def test_to_mat_fortran_order_array():
    assert np.array_equal(get(to_mat(np.asfortranarray(A_NP))), A_NP)


def test_to_mat_non_contiguous_slice():
    a = np.arange(12.).reshape(3, 4)[:, ::2]
    assert np.array_equal(get(to_mat(a)), a)


def test_to_mat_integer_array_and_list_of_lists():
    assert np.array_equal(get(to_mat(np.array([[1, 2], [3, 4]]))), [[1, 2], [3, 4]])
    assert np.array_equal(get(to_mat([[1, 2], [3, 4]])), [[1, 2], [3, 4]])


def test_to_mat_1d_array_becomes_a_column():
    B = to_mat(np.arange(4.))
    assert tuple(B.dim()) == (4, 1)
    assert np.array_equal(get(B), [[0], [1], [2], [3]])


@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (5, 1)])
def test_to_mat_keeps_extreme_shapes(shape):
    assert tuple(to_mat(np.ones(shape)).dim()) == shape


def test_to_mat_3d_array_raises_valueerror():
    with pytest.raises(ValueError):
        to_mat(np.ones((2, 2, 2)))


def test_to_mat_single_number_raises_valueerror():
    with pytest.raises(ValueError):
        to_mat(5.0)


def test_to_mat_makes_a_copy_so_later_changes_do_not_leak_either_way():
    b = A_NP.copy()
    C = to_mat(b)
    b[0, 0] = 99
    assert C[0, 0] == 1                      # changing the NumPy array does not change the mat
    D = to_mat(A_NP)
    D[0, 0] = 99
    assert A_NP[0, 0] == 1                   # changing the mat does not change the NumPy array


def test_to_mat_random_60x40_all_entries_equal():
    r = np.random.default_rng(0).standard_normal((60, 40))
    assert np.array_equal(get(to_mat(r)), r)


def test_to_mat_result_works_in_a_solver():
    assert to_mat(np.array([[2., 0.], [0., 4.]])).solve(to_mat(np.array([2., 8.])))[0] == "Unique solution"


def test_to_mat_result_works_in_the_basic_operators():
    H = to_mat(np.array([[2., 0.], [0., 4.]]))
    assert np.array_equal(get(H * H), [[4, 0], [0, 16]])
    assert np.array_equal(get(H * 3), [[6, 0], [0, 12]])
    assert np.array_equal(get(H.transpose()), [[2, 0], [0, 4]])


# ------------------------------------------------------------------ to_numpy : mat -> NumPy
def test_to_numpy_is_a_float64_ndarray_with_the_right_entries():
    x = A().to_numpy()
    assert isinstance(x, np.ndarray) and x.dtype == np.float64
    assert x.shape == (2, 3) and np.array_equal(x, A_NP)


def test_to_numpy_uses_julias_own_layout():
    assert A().to_numpy().flags["F_CONTIGUOUS"]


def test_to_numpy_result_is_a_copy():
    M_ = A()
    x = M_.to_numpy()
    x[0, 0] = 99
    assert M_[0, 0] == 1


def test_to_numpy_of_a_transposed_mat():
    assert np.array_equal(A().transpose().to_numpy(), A_NP.T)


def test_round_trips():
    assert np.array_equal(get(to_mat(A().to_numpy())), A_NP)
    r = np.random.default_rng(0).standard_normal((60, 40))
    assert np.array_equal(to_mat(r).to_numpy(), r)


def test_to_numpy_of_a_1x1_matrix():
    assert mat([7]).to_numpy().shape == (1, 1)


# ------------------------------------------------------------------ __array__ : NumPy functions accept a mat
def test_np_asarray_gives_a_float_ndarray():
    x = np.asarray(A())
    assert type(x) is np.ndarray and x.dtype == np.float64 and np.array_equal(x, A_NP)


def test_np_functions_accept_a_mat():
    assert np.isclose(np.linalg.norm(A()), np.linalg.norm(A_NP))
    assert type(np.sqrt(A())) is np.ndarray and np.allclose(np.sqrt(A()), np.sqrt(A_NP))


def test_np_array_with_a_dtype_changes_the_dtype():
    assert np.array(A(), dtype=np.float32).dtype == np.float32


def test_np_array_copy_true_works_and_copy_false_needs_Float64_storage():
    assert np.array_equal(np.array(A(), copy=True), A_NP)
    with pytest.raises(ValueError):
        np.array(A(), copy=False)            # A() holds Number entries, so a view is impossible


def test_np_linalg_solve_and_inv_accept_a_mat():
    S = mat([2, 0], [1, 3])
    S_np = np.array([[2., 0.], [1., 3.]])
    assert np.allclose(np.linalg.solve(S, np.array([2., 7.])), [1, 2])
    assert np.allclose(np.linalg.inv(S), np.linalg.inv(S_np))


def test_scipy_accepts_a_mat():
    sl = pytest.importorskip("scipy.linalg")
    assert len(sl.lu(mat([2, 0], [1, 3]))) == 3


def test_matplotlib_accepts_a_mat():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(A().col(0))
    plt.plot(A().transpose())
    plt.close("all")


# ------------------------------------------------------------------ copy or share the memory
def test_to_numpy_copy_false_is_a_view_that_follows_the_mat_both_ways():
    F = to_mat(A_NP)                         # holds Float64 entries, so a view is possible
    v = F.to_numpy(copy=False)
    assert v.dtype == np.float64 and np.array_equal(v, A_NP)
    F[0, 0] = 99
    assert v[0, 0] == 99                     # changing the mat shows up in the view
    v[1, 2] = -5
    assert F[1, 2] == -5                     # changing the view changes the mat


def test_to_numpy_copy_true_and_default_are_copies():
    F = to_mat(A_NP)
    c = F.to_numpy(copy=True)
    c[0, 1] = 1234
    assert F[0, 1] != 1234
    d = F.to_numpy()
    d[0, 0] = -77
    assert F[0, 0] != -77


def test_to_numpy_copy_false_on_Number_storage_raises_valueerror():
    with pytest.raises(ValueError):
        mat([1, 2], [3, 4]).to_numpy(copy=False)


def test_to_numpy_copy_false_on_a_result_raises_valueerror():
    with pytest.raises(ValueError):
        (to_mat(A_NP) * 3).to_numpy(copy=False)      # results hold Number entries


def test_np_array_copy_false_is_a_view():
    G = to_mat(A_NP)
    w = np.array(G, copy=False)
    G[0, 0] = 42
    assert w[0, 0] == 42


def test_np_asarray_without_copy_argument_is_a_copy():
    G = to_mat(A_NP)
    w = np.asarray(G)
    G[0, 0] = 42
    assert w[0, 0] == 1


def test_np_array_changing_dtype_without_a_copy_raises_valueerror():
    G = to_mat(A_NP)
    with pytest.raises(ValueError):
        np.array(G, dtype=np.float32, copy=False)
    assert np.array(G, dtype=np.float64, copy=False).dtype == np.float64      # the same dtype is fine


# ------------------------------------------------------------------ mat(julia_array, as_it_is=True)
def test_as_it_is_true_shares_memory_with_the_julia_array():
    J = jl.zeros(2, 2)
    P = mat(J, as_it_is=True)
    P[0, 1] = 7
    assert J[0, 1] == 7                      # changing the mat changes J
    J[1, 0] = 5
    assert P[1, 0] == 5                      # changing J changes the mat


def test_as_it_is_false_makes_its_own_copy():
    J = jl.zeros(2, 2)
    Q = mat(J)
    J[0, 0] = 11
    assert Q[0, 0] == 0


def test_as_it_is_true_with_a_list_raises_valueerror():
    with pytest.raises(ValueError):
        mat([1, 2], as_it_is=True)


def test_as_it_is_true_with_two_arguments_raises_valueerror():
    J = jl.zeros(2, 2)
    with pytest.raises(ValueError):
        mat(J, J, as_it_is=True)
