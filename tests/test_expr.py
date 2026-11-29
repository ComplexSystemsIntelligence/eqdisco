import numpy as np
import pytest

from eqdisco.expr import CONST, PRIMITIVES, Expression, PrimitiveSet, subtree_end
from eqdisco.generate import full, grow, ptc2, ramped_half_and_half

RNG = np.random.default_rng(0)


def test_parse_evaluate_roundtrip():
    pset = PrimitiveSet(2)
    e = Expression.from_string("3.2*x0*exp(-0.5*x1) + sqrt(x0)", pset)
    X = RNG.uniform(0.1, 2, (20, 2))
    ref = 3.2 * X[:, 0] * np.exp(-0.5 * X[:, 1]) + np.sqrt(X[:, 0])
    assert np.allclose(e.evaluate(X), ref)
    e2 = Expression.from_sympy(e.to_sympy(), pset)
    assert np.allclose(e2.evaluate(X), ref)
    e3 = Expression.from_list(e.to_list(), pset.feature_names)
    assert e3 == e


@pytest.mark.parametrize("name", sorted(n for n, p in PRIMITIVES.items()))
def test_jacobian_matches_finite_differences(name):
    p = PRIMITIVES[name]
    X = RNG.uniform(0.3, 1.7, (25, 2))
    if p.arity == 1:
        e = Expression.apply(name, Expression.apply("mul", Expression.const(0.8), Expression.var(0)))
    else:
        e = Expression.apply(
            name, Expression.apply("mul", Expression.const(0.8), Expression.var(0)), Expression.apply("add", Expression.const(0.3), Expression.var(1))
        )
    th = e.theta
    v, J = e.jacobian(X)
    assert np.allclose(v, e.evaluate(X))
    h = 1e-6
    for k in range(len(th)):
        t2 = th.copy()
        t2[k] += h
        fd = (e.evaluate(X, t2) - e.evaluate(X, th)) / h
        assert np.allclose(fd, J[:, k], rtol=1e-3, atol=1e-4), name


@pytest.mark.parametrize("name", sorted(n for n, p in PRIMITIVES.items()))
def test_interval_bounds_contain_samples(name):
    p = PRIMITIVES[name]
    lo, hi = np.array([-1.5, 0.2]), np.array([2.0, 1.3])
    args = [Expression.var(0), Expression.var(1)][: p.arity]
    e = Expression.apply(name, *args)
    blo, bhi = e.interval(lo, hi)
    P = lo + (hi - lo) * RNG.random((2000, 2))
    v = e.evaluate(P)
    if name in ("div", "inv"):  # protected value 1 at the singularity is not covered
        v = v[np.abs(P[:, 1 if name == "div" else 0]) > 1e-6]
    assert np.all(v >= blo[0] - 1e-9) and np.all(v <= bhi[0] + 1e-9), name


def test_protected_operators_are_finite():
    X = np.array([[0.0, 0.0], [-1.0, 1e-300], [1e5, -1e5]])
    for name, p in PRIMITIVES.items():
        args = [Expression.var(0), Expression.var(1)][: p.arity]
        if name == "tan":
            continue
        v = Expression.apply(name, *args).evaluate(X)
        assert np.all(np.isfinite(v)), name


def test_structure_operations():
    e = Expression.from_string("x0*(x1 + 2) - sin(x0)")
    assert e.is_valid()
    assert subtree_end(e.nodes, 0) == e.size
    assert e.depth == max(e.depths())
    par = e.parents()
    assert par[0] == -1 and all(par[i] < i for i in range(1, e.size))
    i = e.children(0)[1]
    r = e.replace(i, Expression.var(1))
    assert r.is_valid() and r.size < e.size
    assert set(e.variables) == {0, 1}
    th = e.theta
    assert np.allclose(e.with_theta(th + 1).theta, th + 1)


def test_printing_and_latex():
    e = Expression.from_string("x0 - (x1 - x0)/2")
    s = e.to_string()
    e2 = Expression.from_string(s.replace("^", "**"))
    X = RNG.normal(size=(10, 2))
    assert np.allclose(e.evaluate(X), e2.evaluate(X))
    assert "frac" in Expression.from_string("x0/(1+x1^2)").latex()


def test_generation_methods():
    pset = PrimitiveSet(3, functions=("add", "mul", "sin"))
    rng = np.random.default_rng(1)
    assert full(pset, 3, rng).depth == 3
    assert grow(pset, 3, rng).depth <= 3
    pop = ramped_half_and_half(pset, 30, rng, 1, 4)
    assert len(pop) == 30 and all(p.is_valid() for p in pop)
    t = ptc2(pset, 15, rng)
    assert t.is_valid() and 10 <= t.size <= 25


def test_param_positions_and_fixed():
    e = Expression.from_string("x0^1.7 + x0^4")
    fixed = [nd for nd in e.nodes if nd.kind == CONST and nd.fixed]
    assert len(fixed) == 1  # the integer exponent
    assert e.n_params == 1
