import numpy as np
import pytest

import eqdisco as eq
from eqdisco.analysis import (
    building_block_network,
    confidence_intervals,
    cross_validate_search,
    extrapolation_split,
    family_map,
    frequent_building_blocks,
    front_table,
    hypervolume_2d,
    knee_index,
    learning_curve,
    local_sensitivity,
    mine_library,
    model_families,
    pareto_front_indices,
    partial_derivatives,
    permutation_importance,
    prediction_intervals,
    residual_diagnostics,
    select_model,
    sobol_indices,
    structure_agreement,
    term_table,
    variable_interaction_network,
)


def test_pareto_tools(fitted_sr, quad):
    X, y = quad
    err = np.array([3.0, 1.0, 0.5, 0.49, 2.0])
    cpx = np.array([1, 3, 5, 9, 4])
    assert pareto_front_indices(err, cpx).tolist() == [0, 1, 2, 3]
    assert knee_index(err[:4], cpx[:4]) == 2
    assert hypervolume_2d(err, cpx) > 0
    front = fitted_sr.pareto_front_
    for rule in ("best", "bic", "aic", "knee", "tolerance", "score"):
        assert select_model(front, rule, X, y) in front
    assert select_model(front, "validation", X, y, X[:50], y[:50]) in front
    t = front_table(front, X, y)
    assert len(t) == len(front) and "equation" in t


def test_validation(quad):
    X, y = quad
    est = eq.SymbolicRegressor(population_size=60, generations=5, functions=("add", "sub", "mul"), random_state=0)
    df, summ = cross_validate_search(est, X, y, cv=3)
    assert len(df) == 3 and 0 <= summ["structure_agreement"] <= 1
    Xtr, Xte, ytr, yte = extrapolation_split(X, y, 0, 0.8)
    assert Xte[:, 0].min() > Xtr[:, 0].max() - 1e-12
    rng = np.random.default_rng(0)
    d = residual_diagnostics(y, y + rng.normal(size=len(y)) * 0.1)
    assert 1.5 < d["durbin_watson"] < 2.5 and d["shapiro_p"] > 0.01
    lc = learning_curve(est, X, y, sizes=(0.3, 1.0))
    assert len(lc) == 2
    e1 = eq.Equation.from_string("x0*x1 + x1")
    assert structure_agreement([e1, e1]) == 1.0


def test_term_table():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = 3 * X[:, 0] + 0.1 * np.sin(X[:, 1])
    e = eq.Equation.from_string("2*x0 + 1*sin(x1) + 0.5*x1")
    t = term_table(e, X, y)
    assert t.iloc[0]["term"] == "x0" and t["err"].sum() == pytest.approx(1.0, abs=1e-6)


def test_uncertainty():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 3, (100, 1))
    y = 2 * np.exp(-0.5 * X[:, 0]) + 0.05 * rng.normal(size=100)
    e = eq.Equation.from_string("1.0*exp(-1.0*x0)").refit(X, y)
    for m in ("wald", "profile", "bootstrap"):
        ci = confidence_intervals(e, X, y, method=m, n_boot=40)
        assert np.all(ci.lower < ci.value) and np.all(ci.value < ci.upper)
        assert ci.lower.min() < 2 < ci.upper.max()
    yhat, lo, hi = prediction_intervals(e, X, y, X)
    cover = np.mean((y >= lo) & (y <= hi))
    assert 0.85 < cover <= 1.0


def test_sensitivity():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (300, 3))
    e = eq.Equation.from_string("4*x0 + x1^2", feature_names=["x0", "x1", "x2"])
    d = partial_derivatives(e)
    assert str(d["x0"]) == "4"
    ls = local_sensitivity(e, X)
    assert ls.iloc[0]["variable"] == "x0"
    s = sobol_indices(e, X=X, n=4096)
    assert s.set_index("variable").loc["x2", "ST"] == pytest.approx(0, abs=1e-12)
    assert s.S1.sum() == pytest.approx(1.0, abs=0.05)
    pi = permutation_importance(e, X, e.predict(X))
    assert pi.iloc[-1]["variable"] == "x2"


def test_building_blocks_and_families(fitted_sr, quad):
    X, y = quad
    pop = fitted_sr.population_
    fb = frequent_building_blocks(pop, min_support=0.1)
    assert {"block", "support"} <= set(fb.columns)
    G = building_block_network(pop, min_support=0.1)
    assert all("support" in G.nodes[v] for v in G)
    V = variable_interaction_network(pop)
    assert set(V.nodes) <= {"x0", "x1"}
    lib = mine_library(pop, min_support=0.05)
    assert all(len(b.variables) >= 1 for b in lib)
    lab, table, Z = model_families(pop[:30], X, y, threshold=0.05)
    assert len(lab) == 30 and table["size"].sum() == 30
    P = family_map(pop[:20], X)
    assert P.shape == (20, 2)
