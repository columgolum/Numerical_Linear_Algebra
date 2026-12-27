"""Phase 5: eigenvalues, eigenvectors, eigen().
Symmetric matrices are the reliable case. Awkward cases (non-symmetric, defective, cyclic) are measured in
benchmarks/bench_robustness.py, because they are known weak spots and not pass / fail requirements."""
import numpy as np
import pytest
from helpers import M, get, cplx, rand_orth, fuzz


def sym(rng, n):
    A = rng.normal(size=(n, n))
    return A + A.T


def test_eigenvalues_of_a_symmetric_matrix_match_NumPy(rng):
    S = sym(rng, 4)
    vals = cplx(M(S).eigenvalues())
    assert np.allclose(np.sort(vals.real), np.linalg.eigvalsh(S), atol=1e-8)
    assert np.allclose(vals.imag, 0, atol=1e-8)


def test_eigenvalues_of_a_random_symmetric_8x8(rng):
    S = sym(rng, 8)
    vals = np.sort(cplx(M(S).eigenvalues()).real)
    assert np.max(abs(vals - np.linalg.eigvalsh(S))) <= 1e-8 * np.linalg.norm(S)


def test_eigen_gives_vectors_and_values_with_A_v_equal_lambda_v(rng):
    S = sym(rng, 4)
    vecs, vals = M(S).eigen()                       # the order is (vectors, values)
    assert len(vecs) == 4 and len(vals) == 4
    for v, lam in zip(vecs, vals):
        v_, lam = get(v, complex).ravel(), complex(lam)
        assert np.linalg.norm(S @ v_ - lam * v_) <= 1e-6 * max(1, np.linalg.norm(v_))


def test_eigenvectors_returns_one_vector_per_distinct_eigenvalue(rng):
    assert len(M(sym(rng, 4)).eigenvectors()) == 4


def test_eigenvalues_of_a_non_square_matrix_raises(rng):
    with pytest.raises(Exception):
        M(rng.normal(size=(3, 4))).eigenvalues()


def test_eigenvectors_of_a_non_square_matrix_raises(rng):
    with pytest.raises(Exception):
        M(rng.normal(size=(3, 4))).eigenvectors()


def test_random_symmetric_matrices_60_cases(rng):
    def case():
        return sym(rng, int(rng.integers(2, 7)))
    def ok(A):
        got = np.sort(cplx(M(A).eigenvalues()).real)
        return np.allclose(got, np.linalg.eigvalsh(A), atol=1e-7 * (1 + np.linalg.norm(A)))
    bad = fuzz(60, case, ok)
    assert not bad, f"{len(bad)} of 60 random symmetric matrices failed, first cases {bad[:6]}"


def test_trace_is_the_sum_and_det_is_the_product_of_the_eigenvalues(rng):
    S = sym(rng, 5)
    vals = cplx(M(S).eigenvalues())
    assert np.isclose(vals.sum().real, M(S).trace())
    assert np.isclose(np.prod(vals).real, M(S).det(), rtol=1e-6)


def test_eigenvalues_of_AtA_are_the_squared_singular_values(rng):
    A = rng.normal(size=(5, 5))
    sv2 = np.sort(np.diag(get(M(A).SVD()[1])) ** 2)
    ev = np.sort(cplx((M(A).transpose() * M(A)).eigenvalues()).real)
    assert np.allclose(sv2, ev, atol=1e-8)


def test_repeated_eigenvalues(rng):
    D = np.diag([2., 2., 2., 5., 5., 7.])
    Q = rand_orth(rng, 6)
    R = Q @ D @ Q.T
    R = (R + R.T) / 2
    vals = np.sort(cplx(M(R).eigenvalues()).real)
    assert np.max(abs(vals - np.diag(D))) <= 1e-6
    vecs = M(R).eigenvectors()
    V = np.column_stack([get(v, complex).ravel() for v in vecs])
    assert len(vecs) == 6 and np.linalg.matrix_rank(V, tol=1e-6) == 6      # six independent eigenvectors
    for v in vecs:
        v_ = get(v, complex).ravel()
        lam = (v_.conj() @ R @ v_) / (v_.conj() @ v_)
        assert np.linalg.norm(R @ v_ - lam * v_) / np.linalg.norm(v_) <= 1e-6


def test_graded_eigenvalues(rng):
    G = rand_orth(rng, 3)
    Gr = G @ np.diag([1, 1e-4, 1e-8]) @ G.T
    Gr = (Gr + Gr.T) / 2
    vals = np.sort(cplx(M(Gr).eigenvalues()).real)
    assert np.max(abs(vals - np.array([1e-8, 1e-4, 1]))) <= 1e-10
