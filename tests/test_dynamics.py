import numpy as np
import pytest

import eqdisco as eq
from eqdisco.datasets import lorenz, narendra_parthasarathy, van_der_pol
from eqdisco.dynamics import derivative, lagged_regressors, narx_order_scan


def test_lagged_regressors():
    u = np.arange(10.0)
    y = np.arange(10.0) * 10
    Phi, t, names, t0 = lagged_regressors(u, y, na=2, nb=2, nk=1)
    assert t0 == 2 and Phi.shape == (8, 4)
    assert names == ["y(k-1)", "y(k-2)", "u(k-1)", "u(k-2)"]
    assert Phi[0].tolist() == [10, 0, 1, 0] and t[0] == 20


def test_narx_identification():
    u, y = narendra_parthasarathy(400)
    m = eq.NARXRegressor(eq.GPOLSRegressor(population_size=150, generations=15, functions=("add", "mul", "div"), random_state=0), na=1, nb=1).fit(
        u[:250], y[:250]
    )
    assert m.score(u[250:], y[250:], "prediction") > 0.95
    sim = m.simulate(u[250:], y[250:])
    assert sim.shape == (150,) and np.isfinite(sim).all()
    scan = narx_order_scan(u[:200], y[:200], 2, 2)
    assert {"na", "nb", "bic"} <= set(scan.columns)


@pytest.mark.parametrize("method", ["finite_difference", "savgol", "spline"])
def test_derivative(method):
    t = np.linspace(0, 6, 600)
    d = derivative(np.sin(t), t, method)
    assert np.max(np.abs(d[20:-20] - np.cos(t[20:-20]))) < 2e-2


def test_sindy_lorenz():
    t, Z = lorenz(T=8)
    s = eq.SINDy(threshold=0.05, feature_names=["x", "y", "z"]).fit(Z, t)
    assert s.score(Z, t) > 0.999
    c = s.coef_
    names = [str(term) for term in s.terms_]
    assert c[0, names.index("x")] == pytest.approx(-10, rel=1e-2)
    assert c[2, names.index("x * y")] == pytest.approx(1, rel=1e-2)
    Zs = s.simulate(Z[0], t[:500])
    assert np.max(np.abs(Zs - Z[:500])) < 0.5
    assert "dx/dt" in str(s.model_)


def test_symbolic_ode():
    t, Z = van_der_pol(T=10)
    m = eq.SymbolicODE(
        eq.SymbolicRegressor(population_size=150, generations=12, functions=("add", "sub", "mul"), random_state=0), feature_names=["x", "v"]
    ).fit(Z, t)
    P = m.predict(Z)
    assert P.shape == Z.shape
    assert np.corrcoef(P[:, 0], derivative(Z[:, 0], t, "finite_difference"))[0, 1] > 0.99
