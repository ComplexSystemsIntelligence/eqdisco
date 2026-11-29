import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["figure.max_open_warning"] = 0

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="session")
def quad():
    """y = x0^2 + 0.5 x1 on 150 samples (exactly representable)."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(150, 2))
    return X, X[:, 0] ** 2 + 0.5 * X[:, 1]


@pytest.fixture(scope="session")
def lip():
    """Linear-in-parameters target with three variables and small noise."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = 1.5 * X[:, 0] * X[:, 1] - 0.8 * X[:, 2] ** 2 + 0.01 * rng.normal(size=200)
    return X, y


@pytest.fixture(scope="session")
def fitted_sr(quad):
    from eqdisco import SymbolicRegressor

    X, y = quad
    return SymbolicRegressor(population_size=150, generations=12, functions=("add", "sub", "mul"), random_state=1).fit(X, y)
