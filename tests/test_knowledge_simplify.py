import numpy as np
import pytest

import eqdisco as eq
from eqdisco.expr import Expression as E
from eqdisco.knowledge import (
    ShapeConstraint,
    buckingham_pi,
    check_constraints,
    check_units,
    dimensionless_features,
    interaction_matrix,
    parse_unit,
    separability,
    suggest_structure,
    symmetry_tests,
)
from eqdisco.simplify import apply_rules, canonical_form, fold_constants, merge_parameters, round_coefficients, simplify, simplify_sympy


def test_units():
    assert str(parse_unit("N")) == "kg*m/s^2"
    assert parse_unit("J/s") == parse_unit("W")
    e = eq.Equation.from_string("0.5*m*v^2 + m*g*h", feature_names=["m", "v", "g", "h"])
    u = {"m": "kg", "v": "m/s", "g": "m/s^2", "h": "m", "__target__": "J"}
    assert check_units(e, u)["consistent"]
    bad = eq.Equation.from_string("m*v + h", feature_names=["m", "v", "h"])
    assert not check_units(bad, u)["consistent"]
    assert not check_units(eq.Equation.from_string("sin(v)", feature_names=["v"]), u)["consistent"]
    strict = check_units(eq.Equation.from_string("2*v", feature_names=["v"]), {"v": "m/s", "__target__": "m"}, constants="dimensionless")
    assert not strict["consistent"]


def test_buckingham_pi():
    units = {"T": "s", "l": "m", "g": "m/s^2", "m": "kg"}
    groups = buckingham_pi(units, target="T")
    assert len(groups) == 1 and groups[0] == {"T": 1.0, "l": -0.5, "g": 0.5}
    X = np.array([[2.0, 9.81, 1.0]])
    P, names = dimensionless_features(X, ["l", "g", "m"], [{"l": 1.0, "g": -1.0}])
    assert P.shape == (1, 1) and names == ["l*g^-1"]


def test_shape_constraints():
    e = eq.Equation.from_string("x0^2 - x0", feature_names=["x0"])
    c = ShapeConstraint("increasing", "x0", domain=([0.0], [2.0]))
    iv = check_constraints(e, [c])
    assert iv["x0 increasing"] == pytest.approx(0.25, abs=0.05)
    smp = check_constraints(e, [c], method="sampling")
    assert smp["x0 increasing"] == pytest.approx(0.25, abs=0.06)
    good = eq.Equation.from_string("exp(x0) + x0^3", feature_names=["x0"])
    cons = [c, ShapeConstraint("convex", "x0", domain=([0.0], [2.0])), ShapeConstraint("bounded", lower=0, upper=20, domain=([0.0], [2.0]))]
    assert all(v == 0 for v in check_constraints(good, cons).values())
    with pytest.raises(ValueError):
        ShapeConstraint("increasing")


def test_symmetry_tests():
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 3, (300, 3))

    def f(Z):
        return np.sin(Z[:, 0]) + Z[:, 1] * Z[:, 2]

    assert separability(f, X, [0]) < 1e-10
    assert separability(f, X, [1]) > 0.05
    M = interaction_matrix(f, X)
    assert M[1, 2] > 0.1 and M[0, 1] < 1e-10
    g = lambda Z: (Z[:, 0] - Z[:, 1]) ** 2 * Z[:, 2]  # noqa: E731
    st = symmetry_tests(g, X, ["a", "b", "c"])
    assert st.loc[st.pair == "a, b", "translation"].iloc[0] < 1e-10
    assert any("a - b" in s for s in suggest_structure(g, X, ["a", "b", "c"]))


def test_simplification_preserves_function():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.2, 2, (50, 2))
    exprs = [
        E.apply("add", E.apply("mul", E.const(2.0), E.apply("mul", E.const(3.0), E.var(0))), E.apply("sub", E.var(1), E.var(1))),
        E.apply("div", E.apply("add", E.var(0), E.const(1.0)), E.apply("add", E.var(0), E.const(1.0))),
        E.apply("log", E.apply("exp", E.var(1))),
        E.apply("sub", E.apply("add", E.var(0), E.const(1.2)), E.const(0.7)),
        E.apply("neg", E.apply("neg", E.apply("sin", E.const(0.5)))),
        E.apply("div", E.apply("mul", E.const(4.0), E.var(0)), E.const(2.0)),
    ]
    for e in exprs:
        s = apply_rules(e)
        assert s.size <= e.size
        assert np.allclose(s.evaluate(X), e.evaluate(X)), str(e)
    assert apply_rules(exprs[0]).to_string() == "6 * x0"
    assert apply_rules(exprs[1]).to_string() == "1"
    assert fold_constants(exprs[4]).size == 1
    assert merge_parameters(exprs[3]).n_params == 1


def test_simplify_pipeline():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.5, 2, (60, 1))
    y = 3.0002 * X[:, 0] ** 2 + 0.4999
    e = eq.Equation.from_string("3.0002*x0^2 + 0.4999")
    r = round_coefficients(e, X, y + 1e-2 * rng.normal(size=60), tolerance=0.05)
    assert sorted(r.theta.tolist()) == [0.5, 3.0]
    s = simplify(e, X, y, sympy=True, refit=True, round_digits=True)
    assert s.metrics["r2"] > 0.9999
    assert simplify_sympy(eq.Equation.from_string("x0*x0/x0")).size <= 3
    assert canonical_form(eq.Equation.from_string("x0 + x0")) == canonical_form(eq.Equation.from_string("2*x0"))


def test_simplification_random_trees():
    """Property test: rules never change the function value away from singular points."""
    from eqdisco.expr import PrimitiveSet
    from eqdisco.generate import ramped_half_and_half

    rng = np.random.default_rng(1)
    pset = PrimitiveSet(n_features=2, functions=("add", "sub", "mul", "div", "sin", "exp", "sqrt", "square"))
    X = rng.uniform(0.3, 2.0, (80, 2))
    trees = ramped_half_and_half(pset, 300, rng, min_depth=2, max_depth=6)
    checked = 0
    for e in trees:
        with np.errstate(all="ignore"):
            before = e.evaluate(X)
        if not np.all(np.isfinite(before)) or np.max(np.abs(before)) > 1e6:
            continue
        s = apply_rules(e)
        with np.errstate(all="ignore"):
            after = s.evaluate(X)
        assert s.size <= e.size
        assert np.allclose(after, before, rtol=1e-7, atol=1e-9 * (1 + np.abs(before).max())), f"{e} -> {s}"
        checked += 1
    assert checked > 100
