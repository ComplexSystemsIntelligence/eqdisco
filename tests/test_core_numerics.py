import numpy as np
import pytest

from eqdisco.expr import Expression
from eqdisco.fitness import aic, bic, complexity, description_length, mse, nmse, r2
from eqdisco.ols import forward_ols, ols_err
from eqdisco.optimize import fit_parameters, jacobian_rank, linear_scaling, lstsq, redundant_parameters
from eqdisco.selection import crowding_distance, double_tournament, epsilon_lexicase, nondominated_sort, nsga2_survivors, tournament


def test_losses():
    y = np.array([1.0, 2.0, 3.0])
    assert mse(y, y) == 0 and r2(y, y) == 1
    assert nmse(y, np.full(3, 2.0)) == pytest.approx(1.0)
    assert mse(y, np.array([np.inf, 1, 1])) == np.inf
    assert bic(1.0, 100, 3) > aic(1.0, 100, 3)


def test_complexity_kinds():
    e = Expression.from_string("7*x0^2 + 3*x0 + 5")
    assert complexity(e, "recursive") == 17.0  # worked example of Kommenda et al. (2015)
    assert complexity(e, "n_params") == 3
    assert complexity(e, "weighted") > complexity(e, "size") - 1
    with pytest.raises(ValueError):
        complexity(e, "bogus")
    assert np.isfinite(description_length(e, np.ones(5), np.ones(5) * 1.1))


def test_linear_scaling_and_lstsq():
    rng = np.random.default_rng(0)
    f = rng.normal(size=50)
    a, b = linear_scaling(f, 3 + 2 * f)
    assert a == pytest.approx(3) and b == pytest.approx(2)
    a, b = linear_scaling(np.ones(10), np.arange(10.0))
    assert b == 0 and a == pytest.approx(4.5)
    Phi = rng.normal(size=(60, 3))
    w0, w = lstsq(Phi, 1 + Phi @ [1, -2, 0.5])
    assert w0 == pytest.approx(1) and np.allclose(w, [1, -2, 0.5])


def test_fit_parameters_and_rank():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 3, (80, 1))
    y = 2 * np.exp(-0.6 * X[:, 0]) + 0.5
    e = Expression.from_string("1.0*exp(-1.0*x0) + 1.0")
    res = fit_parameters(e, X, y)
    assert np.allclose(sorted(res.theta), [-0.6, 0.5, 2], atol=1e-6)
    e2 = Expression.apply("mul", Expression.const(2.0), Expression.apply("mul", Expression.const(3.0), Expression.var(0)))
    assert e2.n_params == 2 and jacobian_rank(e2, X) == 1
    assert len(redundant_parameters(e2, X)) == 1


def test_ols_err_and_forward():
    rng = np.random.default_rng(2)
    Phi = rng.normal(size=(300, 5))
    y = 2 * Phi[:, 1] - Phi[:, 3] + 0.01 * rng.normal(size=300)
    res = ols_err(Phi, y)
    yhat = res.intercept + Phi @ res.coef
    assert res.err.sum() == pytest.approx(r2(y, yhat), abs=1e-9)
    fw = forward_ols(Phi, y, err_tol=1e-3)
    assert sorted(fw.order) == [1, 3]
    fb = forward_ols(Phi, y, criterion="bic")
    assert set(fb.order) >= {1, 3}
    # linearly dependent column gets ERR 0
    Phi2 = np.column_stack([Phi, Phi[:, 1] * 2])
    assert ols_err(Phi2, y).err[-1] == pytest.approx(0, abs=1e-8)


def test_selection_schemes():
    rng = np.random.default_rng(0)
    f = np.arange(20.0)
    w = tournament(f, 1000, 5, rng)
    assert np.mean(w) < 5
    s = double_tournament(f, np.arange(20)[::-1], 200, 3, rng, d=2.0)
    assert len(s) == 200
    E = np.abs(rng.normal(size=(10, 30)))
    E[3] = 0.0
    assert np.all(epsilon_lexicase(E, 20, rng, epsilon=0.0) == 3)
    F = rng.random((30, 2))
    fronts = nondominated_sort(F)
    assert sum(len(fr) for fr in fronts) == 30
    keep, ranks, cd = nsga2_survivors(F, 10)
    assert len(keep) == 10 and np.all(np.diff(ranks) >= 0)
    assert np.isinf(crowding_distance(F[fronts[0]])).sum() >= min(2, len(fronts[0]))
