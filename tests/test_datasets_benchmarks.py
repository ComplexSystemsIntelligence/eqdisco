import numpy as np
import pytest

import eqdisco as eq
from eqdisco.benchmarks import is_symbolic_solution, run_benchmark, summarize
from eqdisco.datasets import PROBLEMS, get_problem, list_problems, load_kepler, make_regression_problem


@pytest.mark.parametrize("name", PROBLEMS)
def test_problems_load(name):
    p = get_problem(name)
    assert np.all(np.isfinite(p.y_train)) and np.all(np.isfinite(p.y_test))
    assert p.X_train.shape[1] == len(p.feature_names)
    if not name.startswith("friedman"):
        f = eq.Equation.from_sympy(p.truth_sympy(), feature_names=p.feature_names)
        assert np.allclose(f.predict(p.X_test), p.y_test, rtol=1e-6, atol=1e-8)


def test_problem_utilities():
    assert all(n.startswith("nguyen") for n in list_problems("nguyen"))
    p = get_problem("nguyen-1", noise=0.1)
    clean = get_problem("nguyen-1")
    assert not np.allclose(p.y_train, clean.y_train)
    k = load_kepler()
    assert np.allclose(k["T"], k["a"] ** 1.5, rtol=0.01)
    c = make_regression_problem("a*b", ["a", "b"], ranges=[(0, 1), (1, 2)], n_train=20)
    assert c.X_train.shape == (20, 2)


def test_symbolic_solution_check():
    assert is_symbolic_solution("3.0001*x*x", "x^2", ["x"])
    assert is_symbolic_solution("x*x + 2", "x^2", ["x"])
    assert is_symbolic_solution("x + 7", "x", ["x"])
    assert not is_symbolic_solution("x^3", "x^2", ["x"])
    e = eq.Equation.from_string("0.5*x0 + 0.5*x0")
    assert is_symbolic_solution(e, "x0", X=np.random.default_rng(0).normal(size=(10, 1)))


def test_run_benchmark():
    est = {"gp": eq.SymbolicRegressor(population_size=60, generations=4, functions=("add", "sub", "mul")), "sparse": eq.SparseRegressor(degree=4)}
    res = run_benchmark(est, ["koza-1", "nguyen-1"], n_runs=1)
    assert len(res) == 4 and {"solved", "r2_test"} <= set(res.columns)
    s = summarize(res)
    assert s.loc["sparse", "solution_rate"] == 1.0
