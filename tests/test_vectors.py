"""vec: length, magnitude, dot, cosine, normalise, +, -, scale."""
import numpy as np
import pytest
from NLA_athsh import vec
from helpers import getv


def test_mag():
    assert np.isclose(vec(3, 4).mag(), 5.0)


def test_dot():
    assert np.isclose(vec(3, 4).dot(vec(4, 3)), 24)


def test_cosine():
    assert np.isclose(vec(3, 4).cosine(vec(4, 3)), 0.96)


def test_normalise():
    assert np.allclose(getv(vec(3, 4).normalise()), [0.6, 0.8])


def test_add_and_sub():
    u, v = vec(3, 4), vec(4, 3)
    assert np.allclose(getv(u + v), [7, 7])
    assert np.allclose(getv(u - v), [-1, 1])


def test_scale():
    assert np.allclose(getv(vec(3, 4).scale(2)), [6, 8])


def test_len():
    assert vec(3, 4).len() == 2


def test_add_with_different_lengths_raises():
    with pytest.raises(Exception):
        vec(1, 2) + vec(1, 2, 3)


def test_dot_with_different_lengths_raises():
    with pytest.raises(Exception):
        vec(1, 2).dot(vec(1, 2, 3))


# Known weak spot: mag() squares every entry first, so a huge entry overflows (and a tiny one underflows).
# xfail = "expected to fail". If you fix mag(), pytest reports XPASS, and you can remove the marker.
@pytest.mark.xfail(reason="mag() squares the entries first: 1e200 overflows, 1e-200 underflows", strict=False)
@pytest.mark.parametrize("big", [1e200, 1e-200])
def test_mag_of_huge_and_tiny_entries(big):
    got = vec(big, big).mag()
    assert np.isfinite(got) and got > 0 and abs(got / (big * np.sqrt(2)) - 1) < 1e-12


@pytest.mark.xfail(reason="normalise() uses mag(), so it has the same overflow problem", strict=False)
@pytest.mark.parametrize("big", [1e200, 1e-200])
def test_normalise_of_huge_and_tiny_entries(big):
    w = getv(vec(big, big).normalise())
    assert np.all(np.isfinite(w)) and abs(np.linalg.norm(w) - 1) < 1e-12
