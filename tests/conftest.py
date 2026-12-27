"""pytest loads this file by itself. It gives every test its own random generator with a fixed seed,
so a failing random case can be repeated exactly."""
import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
