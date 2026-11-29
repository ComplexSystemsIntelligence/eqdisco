import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

import eqdisco as eq


@pytest.mark.parametrize("selection", ["tournament", "double_tournament", "lexicase", "nsga2", "afp"])
def test_symbolic_regressor_selection_schemes(quad, selection):
    X, y = quad
    sr = eq.SymbolicRegressor(population_size=120, generations=10, functions=("add", "sub", "mul"), selection=selection, random_state=0).fit(X, y)
    assert sr.score(X, y) > 0.95
    assert len(sr.pareto_front_) >= 1
    assert list(sr.history_.columns)[:2] == ["generation", "best_loss"]
    cpx = [e.complexity for e in sr.pareto_front_]
    assert cpx == sorted(cpx)


def test_reproducibility_and_sklearn_api(quad):
    X, y = quad
    kw = dict(population_size=80, generations=5, random_state=3)
    a = eq.SymbolicRegressor(**kw).fit(X, y)
    b = clone(eq.SymbolicRegressor(**kw)).fit(X, y)
    assert str(a.equation_) == str(b.equation_)
    assert a.get_params()["population_size"] == 80
    pipe = make_pipeline(FunctionTransformer(), eq.SymbolicRegressor(population_size=60, generations=3, random_state=0))
    assert pipe.fit(X, y).score(X, y) > 0
    gs = GridSearchCV(eq.SymbolicRegressor(population_size=40, generations=2, random_state=0), {"parsimony": [0.0, 0.01]}, cv=2).fit(X, y)
    assert gs.best_estimator_.equation_ is not None


def test_symbolic_regressor_options(quad):
    import pandas as pd

    X, y = quad
    df = pd.DataFrame(X, columns=["u", "v"])
    sr = eq.SymbolicRegressor(
        population_size=100,
        generations=10,
        functions=("add", "sub", "mul"),
        optimize="lm",
        optimize_fraction=0.2,
        n_islands=2,
        migration_interval=2,
        crossover="semantic",
        validation_fraction=0.2,
        model_selection="validation",
        seed_equations=["u*u"],
        library=["u*v"],
        library_learning=True,
        library_interval=2,
        patience=6,
        random_state=0,
    ).fit(df, y)
    assert set(sr.equation_.variables) <= {"u", "v"}
    assert sr.score(df, y) > 0.8  # at least as good as the seed equation
    assert eq.SymbolicRegressor(population_size=40, generations=100000, time_limit=0.3, random_state=0).fit(X, y).history_.generation.max() < 100000


def test_symbolic_classifier():
    X, yl = eq.datasets.make_runaway(400)
    c = eq.SymbolicClassifier(population_size=120, generations=10, random_state=0).fit(X, yl)
    assert c.score(X, yl) > 0.85
    p = c.predict_proba(X)
    assert p.shape == (400, 2) and np.allclose(p.sum(1), 1)
    s = eq.SymbolicClassifier(population_size=100, generations=8, decision="sign", random_state=0).fit(X, yl)
    assert s.score(X, yl) > 0.75
    from sklearn.datasets import load_iris

    Xi, yi = load_iris(return_X_y=True)
    m = eq.SymbolicClassifier(population_size=60, generations=5, random_state=0).fit(Xi, yi)
    assert m.predict(Xi).shape == (150,) and len(m.equations_) == 3 and m.score(Xi, yi) > 0.6


def test_multigene_and_gpols(lip):
    X, y = lip
    mg = eq.MultiGeneRegressor(population_size=150, generations=15, functions=("add", "sub", "mul"), err_guided=True, random_state=0).fit(X, y)
    assert mg.score(X, y) > 0.99
    gp = eq.GPOLSRegressor(population_size=150, generations=15, random_state=0).fit(X, y)
    assert gp.score(X, y) > 0.99
    t = gp.gene_table()
    assert {"gene", "weight", "err"} <= set(t.columns)
    assert t["err"].sum() == pytest.approx(gp.score(X, y), abs=0.02)


def test_split_terms():
    e = eq.Expression.from_string("2*x0 - 3*sin(x1) + 4")
    terms = eq.models.split_terms(e)
    assert sorted(t.to_string() for _, t in terms) == ["sin(x1)", "x0"]


def test_cooperative_and_transformer(lip):
    X, y = lip
    c = eq.CooperativeOLSRegressor(population_size=80, generations=15, random_state=0).fit(X, y)
    assert c.score(X, y) > 0.95 and len(c.pareto_front_) >= 2
    from sklearn.datasets import load_wine

    Xw, yw = load_wine(return_X_y=True)
    for goal in ("fisher", "knn", "target", "sammon"):
        st = eq.SymbolicTransformer(goal=goal, population_size=40, generations=4, random_state=0)
        Z = st.fit_transform(Xw, yw if goal != "sammon" else None) if goal != "target" else st.fit_transform(Xw, Xw[:, 0] + Xw[:, 6])
        assert Z.shape == (178, 2) and np.isfinite(st.cost_)


def test_sparse_methods():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.5, 3, (120, 2))
    y = 2 * X[:, 0] ** 2 - 1.5 * X[:, 0] * X[:, 1] + 0.7
    for m in ("stlsq", "lasso", "frols", "best_subset"):
        s = eq.SparseRegressor(method=m, degree=2, max_terms=3).fit(X, y)
        assert s.score(X, y) > 0.999
        assert s.support_.sum() <= 5
    f = eq.FFXRegressor().fit(X, np.log(X[:, 0]) + np.abs(X[:, 1] - 1.5))
    assert f.score(X, np.log(X[:, 0]) + np.abs(X[:, 1] - 1.5)) > 0.97 and len(f.pareto_front_) > 2


def test_search_methods():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.5, 3, (80, 2))
    y = 2.0 * X[:, 1] / X[:, 0]
    ex = eq.ExhaustiveRegressor(functions=("add", "mul", "div"), max_size=5, max_params=2).fit(X, y)
    assert ex.score(X, y) > 0.999 and ex.n_candidates_ > 10
    assert {"equation", "mdl", "bic"} <= set(ex.results_.columns)
    b = eq.BayesianSymbolicRegressor(functions=("add", "mul", "div"), n_steps=300, random_state=0).fit(X, y)
    assert np.isclose(b.posterior_["share"].sum(), 1.0) and b.score(X, y) > 0.8
    g = eq.GrammarCERegressor(functions=("add", "mul", "div"), n_iterations=8, batch_size=150, random_state=0).fit(X, y)
    assert g.score(X, y) > 0.8 and len(g.history_) == 8


def test_llm_guided_and_ensemble():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.3, 30, (40, 1))
    y = X[:, 0] ** 1.5
    tp = eq.TemplateProposer(["c0*x0", "c0*x0^c1", "c0*exp(c1*x0)"], n=3, random_state=0)
    m = eq.LLMGuidedRegressor(tp, n_iterations=2, feature_names=["a"]).fit(X, y)
    assert m.score(X, y) > 0.999 and len(m.prompts_) == 2 and "a" in m.prompts_[0]
    bad = eq.LLMGuidedRegressor(lambda p: "y = import os; os.system('x')\ny = __import__('os')", n_iterations=1, seed_equations=["c0*x0"]).fit(X, y)
    assert bad.equation_ is not None  # malicious text is rejected, not executed
    with pytest.raises(ValueError):
        eq.Expression.from_string("__import__('os').getcwd()")
    ens = eq.SymbolicEnsemble(eq.SymbolicRegressor(population_size=50, generations=4), n_estimators=3, random_state=0).fit(X, y)
    lo, hi = ens.predict_interval(X)
    assert np.all(lo <= hi) and len(ens.equations_) == 3
    assert ens.variable_frequency().index[0] == "x0"


def test_parse_proposals():
    from eqdisco.llm import parse_proposals

    out = parse_proposals("1. y = c0*sin(c1*t) + c2\n- y = t^2\nnot an equation ((\ny = q*t", ["t"])
    assert len(out) == 2 and out[0].n_params == 3
