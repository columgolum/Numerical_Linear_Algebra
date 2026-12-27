"""Phase 6: linear_regression (modes normal, QR, SVD) and predict."""
import numpy as np
import pytest
from NLA_athsh import mat
from helpers import M, col, get, fuzz


def lstsq_with_intercept(X, y):
    return np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0]


@pytest.fixture
def data(rng):
    X = rng.normal(size=(30, 2))
    y = 1 + 2 * X[:, 0] - 3 * X[:, 1] + 0.1 * rng.normal(size=30)
    return X, y


@pytest.mark.parametrize("mode", ["normal", "QR", "SVD"])
def test_linear_regression_matches_NumPy(data, mode):
    X, y = data
    w = get(M(X).linear_regression(col(y), mode=mode)).ravel()
    assert np.allclose(w, lstsq_with_intercept(X, y), atol=1e-6)


def test_predict(data):
    X, y = data
    w = M(X).linear_regression(col(y))
    want = np.column_stack([np.ones(30), X]) @ lstsq_with_intercept(X, y)
    assert np.allclose(get(M(X).predict(w)).ravel(), want, atol=1e-6)


def test_exact_line_through_three_points():
    # points (1, 2), (2, 4), (3, 6): intercept 0 and slope 2, so x = 4 and 5 give 8 and 10
    w = mat(1, 2, 3).linear_regression(mat(2, 4, 6))
    assert np.allclose(get(w).ravel(), [0, 2], atol=1e-8)
    assert np.allclose(get(mat(4, 5).predict(w)).ravel(), [8, 10], atol=1e-8)


def test_polynomial_fit_without_intercept():
    x = np.linspace(0, 1, 10)
    phi = np.column_stack([x**0, x, x**2, x**3])           # the design matrix already has a ones column
    target = np.sin(2 * np.pi * x)
    w = get(M(phi).linear_regression(col(target), intercept=False)).ravel()
    assert np.allclose(w, np.linalg.lstsq(phi, target, rcond=None)[0], atol=1e-6)


# ------------------------------------------------------------------ dependent features
@pytest.fixture
def dependent():
    x = np.linspace(0, 1, 10)
    return np.column_stack([x, 2 * x]), 3 * x + 5          # the second feature is twice the first


@pytest.mark.parametrize("mode", ["QR", "normal"])
def test_dependent_features_are_refused_by_QR_and_normal(dependent, mode):
    X, y = dependent
    with pytest.raises(Exception):
        M(X).linear_regression(col(y), mode=mode)


def test_dependent_features_are_still_fitted_by_SVD(dependent):
    X, y = dependent
    w = M(X).linear_regression(col(y), mode="SVD")
    assert np.allclose(get(M(X).predict(w)).ravel(), y, atol=1e-8)


# ------------------------------------------------------------------ wrong input
def test_misspelt_mode_raises(data):
    X, y = data
    with pytest.raises(Exception):
        M(X).linear_regression(col(y), mode="svd")


def test_y_of_the_wrong_length_raises(rng):
    with pytest.raises(Exception):
        M(rng.normal(size=(6, 2))).linear_regression(col(np.ones(5)))


def test_predict_with_the_wrong_number_of_coefficients_raises(rng):
    with pytest.raises(Exception):
        M(rng.normal(size=(6, 2))).predict(col(np.ones(5)))


# ------------------------------------------------------------------ cross-checks and random cases
def test_the_three_modes_agree(rng):
    X, y = rng.normal(size=(20, 3)), rng.normal(size=20)
    w = {m: get(M(X).linear_regression(col(y), mode=m)) for m in ["normal", "QR", "SVD"]}
    assert np.allclose(w["normal"], w["QR"], atol=1e-7) and np.allclose(w["normal"], w["SVD"], atol=1e-7)


def test_the_residual_is_perpendicular_to_every_column(rng):
    # the normal equations say: X' (y - X w) = 0
    X, y = rng.normal(size=(20, 3)), rng.normal(size=20)
    w = M(X).linear_regression(col(y))
    residual = get(col(y) - M(X).predict(w)).ravel()
    assert np.allclose(np.column_stack([np.ones(20), X]).T @ residual, 0, atol=1e-8)


@pytest.mark.parametrize("mode", ["normal", "QR", "SVD"])
def test_random_regressions_60_cases(rng, mode):
    def case():
        k = int(rng.integers(1, 5))
        X = rng.normal(size=(int(rng.integers(k + 2, 14)), k))
        return X, rng.normal(size=len(X))
    def ok(c):
        X, y = c
        return np.allclose(get(M(X).linear_regression(col(y), mode=mode)).ravel(), lstsq_with_intercept(X, y), atol=1e-6)
    bad = fuzz(60, case, ok)
    assert not bad, f"{len(bad)} of 60 random problems failed in mode {mode}, first cases {bad[:6]}"
