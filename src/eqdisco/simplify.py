"""Simplification of symbolic models.

Genetic programming produces correct but cluttered expressions: introns
(``x - x``), constant subtrees (``sin(2.1)``), and redundant parameters
(``2.0*(3.1*x)``) that make the model hard to read and the parameter estimation
ill-conditioned (de França and Kronberger, 2023; Kronberger and de França, 2025).
This module removes them in stages:

* :func:`fold_constants` -- every subtree without variables becomes one parameter;
* :func:`apply_rules` -- algebraic rewriting to a fixed point (identities,
  inverse pairs, cancellation) and the **merging of parameters** in chains of
  additions and multiplications, a rule-based form of the parameter reduction of
  de França and Kronberger (2023);
* :func:`simplify_sympy` -- algebraic simplification by SymPy, accepted only if the
  result is not larger and evaluates to the same values;
* :func:`round_coefficients` -- the shortest decimal representation of the
  parameters that keeps the error within a tolerance;
* :func:`simplify` -- the whole pipeline, with optional re-estimation of the
  parameters.

Protected operators are respected: a rewrite is applied only if it holds for the
protected semantics as well (for example ``x/x -> 1`` holds for protected
division, ``exp(log(x)) -> abs(x)`` for the protected logarithm).

Examples
--------
>>> from eqdisco import Equation
>>> from eqdisco.expr import Expression as E
>>> from eqdisco.simplify import simplify
>>> e = E.apply("add", E.apply("mul", E.const(2.0), E.apply("mul", E.const(3.0), E.var(0))),
...             E.apply("add", E.apply("sub", E.var(1), E.var(1)), E.apply("sin", E.const(0.5))))
>>> print(Equation(e, ["x0", "x1"]))
2 * 3 * x0 + x1 - x1 + sin(0.5)
>>> print(simplify(Equation(e, ["x0", "x1"])))
6 * x0 + 0.4794
"""

from __future__ import annotations

import math

import numpy as np

from .equation import Equation
from .expr import CONST, FUNC, PRIMITIVES, VAR, Expression, Node

__all__ = ["fold_constants", "apply_rules", "merge_parameters", "simplify_sympy", "round_coefficients", "simplify", "canonical_form"]


def _as_expr(m):
    return m.expr if isinstance(m, Equation) else m


def _wrap(m, e):
    if isinstance(m, Equation):
        return Equation(e, m.feature_names, dict(m.metrics), dict(m.meta))
    return e


def fold_constants(model):
    """Replace every subtree without variables by its value (a parameter if it contained one)."""
    expr = _as_expr(model)
    nodes = expr.nodes
    out: list[Node] = []

    def rec(i):
        j = expr.subtree_end(i)
        if nodes[i].arity and not any(nodes[k].kind == VAR for k in range(i, j)):
            val = Expression(nodes[i:j]).evaluate(np.zeros((1, 1)))[0]
            fixed = all(nodes[k].fixed for k in range(i, j) if nodes[k].kind == CONST)
            if np.isfinite(val):
                out.append(Node(CONST, float(val), fixed))
                return j
        out.append(nodes[i])
        k = i + 1
        for _ in range(nodes[i].arity):
            k = rec(k)
        return j

    rec(0)
    return _wrap(model, Expression(out, expr.feature_names))


# ---------------------------------------------------------------------------
# rewriting
# ---------------------------------------------------------------------------
def _is_const(e: Expression, value=None):
    if e.size != 1 or e.nodes[0].kind != CONST:
        return False
    return value is None or abs(e.nodes[0].value - value) < 1e-12


def _c(v, fixed=False):
    return Expression([Node(CONST, float(v), fixed)])


def _f(name, *args):
    nodes = [Node(FUNC, PRIMITIVES[name])]
    for a in args:
        nodes += a.nodes
    return Expression(nodes)


def _rewrite(e: Expression) -> Expression:
    """One bottom-up pass of the rewriting rules."""
    root = e.nodes[0]
    if root.arity == 0:
        return e
    kids = [_rewrite(e.subtree(k)) for k in e.children(0)]
    name = root.value.name
    if name in ("add", "sub"):
        a, b = kids
        if _is_const(b, 0):
            return a
        if _is_const(a, 0):
            return b if name == "add" else _f("neg", b)
        if name == "sub" and a == b:
            return _c(0, True)
        if name == "add" and a == b:
            return _f("mul", _c(2, True), a)
        if name == "add" and b.nodes[0].kind == FUNC and b.nodes[0].value.name == "neg":
            return _f("sub", a, b.subtree(1))
        if name == "sub" and b.nodes[0].kind == FUNC and b.nodes[0].value.name == "neg":
            return _f("add", a, b.subtree(1))
    elif name == "mul":
        a, b = kids
        if _is_const(a, 0) or _is_const(b, 0):
            return _c(0, True)
        if _is_const(a, 1) and a.nodes[0].fixed:
            return b
        if _is_const(b, 1) and b.nodes[0].fixed:
            return a
        if _is_const(a, -1):
            return _f("neg", b)
        if _is_const(b, -1):
            return _f("neg", a)
        if a == b:
            return _f("square", a)
    elif name == "div":
        a, b = kids
        if _is_const(b) and abs(b.nodes[0].value) <= 1e-10:
            return _c(1, True)  # protected division by (numerically) zero gives 1
        if _is_const(b, 1) and b.nodes[0].fixed:
            return a
        if a == b:
            return _c(1, True)  # also true for protected division
        if b.nodes[0].kind == FUNC and b.nodes[0].value.name == "add" and b.subtree(b.children(0)[0]) == a == b.subtree(b.children(0)[1]):
            return _c(0.5, True)  # x / (x + x); differs only at x = 0 (protected value 1)
        if a.nodes[0].kind == FUNC and a.nodes[0].value.name == "add" and a.subtree(a.children(0)[0]) == b == a.subtree(a.children(0)[1]):
            return _c(2, True)
        if _is_const(a, 0):
            return _c(0, True)
    elif name == "neg":
        (a,) = kids
        if a.nodes[0].kind == FUNC and a.nodes[0].value.name == "neg":
            return a.subtree(1)
        if _is_const(a):
            return _c(-a.nodes[0].value, a.nodes[0].fixed)
    elif name == "sqrt":
        (a,) = kids
        if a.nodes[0].kind == FUNC and a.nodes[0].value.name == "square":
            return _f("abs", a.subtree(1))
    elif name == "square":
        (a,) = kids
        if a.nodes[0].kind == FUNC and a.nodes[0].value.name == "sqrt":
            return _f("abs", a.subtree(1))
        if a.nodes[0].kind == FUNC and a.nodes[0].value.name in ("neg", "abs"):
            return _f("square", a.subtree(1))
    elif name == "log":
        (a,) = kids
        if a.nodes[0].kind == FUNC and a.nodes[0].value.name == "exp":
            inner = a.subtree(1)
            return inner  # log|exp(x)| = x below the clipping limit of exp
    elif name == "exp":
        (a,) = kids
        if a.nodes[0].kind == FUNC and a.nodes[0].value.name == "log":
            return _f("abs", a.subtree(1))
    elif name == "abs":
        (a,) = kids
        if a.nodes[0].kind == FUNC and a.nodes[0].value.name in ("abs", "square", "exp", "sqrt"):
            return a
    return Expression([root] + [n for k in kids for n in k.nodes])


def _flatten(e: Expression, op: str):
    """Operands of a chain of add/sub (op="add") or mul/div (op="mul") with signs/exponents."""
    pos_name, neg_name = ("add", "sub") if op == "add" else ("mul", "div")
    out = []

    def rec(x: Expression, s: int):
        r = x.nodes[0]
        if r.kind == FUNC and r.value.name in (pos_name, neg_name):
            k = x.children(0)
            rec(x.subtree(k[0]), s)
            rec(x.subtree(k[1]), s if r.value.name == pos_name else -s)
        elif op == "add" and r.kind == FUNC and r.value.name == "neg":
            rec(x.subtree(1), -s)
        else:
            out.append((s, x))

    rec(e, 1)
    return out


def _zero_constant(x: Expression) -> bool:
    """True if ``x`` contains no variable and evaluates to (numerically) zero."""
    if any(n.kind == VAR for n in x.nodes):
        return False
    with np.errstate(all="ignore"):
        v = np.asarray(x.evaluate(np.zeros((1, 1))), float).ravel()
    return bool(v.size and abs(v[0]) <= 1e-10)


def _split_coef(x: Expression):
    """``c * g`` or ``g * c`` -> (c, fixed, g); otherwise (1, True, x)."""
    r = x.nodes[0]
    if r.kind == FUNC and r.value.name == "mul":
        k = x.children(0)
        a, b = x.subtree(k[0]), x.subtree(k[1])
        for c, g in ((a, b), (b, a)):
            if c.size == 1 and c.nodes[0].kind == CONST and g.size > 1 or (c.size == 1 and c.nodes[0].kind == CONST and g.nodes[0].kind != CONST):
                return c.nodes[0].value, c.nodes[0].fixed, g
    return 1.0, True, x


def _combine_like_terms(parts):
    """2*g + 3*g -> 5*g in a flattened addition chain (the function is unchanged)."""
    groups: dict = {}
    order = []
    for sgn, x in parts:
        if x.size == 1 and x.nodes[0].kind == CONST:
            order.append(("c", id(x)))
            groups[("c", id(x))] = [(sgn, 1.0, True, x)]
            continue
        c, fixed, g = _split_coef(x)
        key = (g.key(), tuple(np.round(g.theta, 12)))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append((sgn, c, fixed, g))
    out = []
    for key in order:
        items = groups[key]
        if len(items) == 1:
            sgn, c, fixed, g = items[0]
            out.append((sgn, g if (c == 1.0 and fixed and key[0] != "c") else _rebuild(c, fixed, g)))
            continue
        total = sum(sgn * c for sgn, c, _, _ in items)
        fixed = all(f for _, _, f, _ in items)
        g = items[0][3]
        if total == 0:
            continue
        out.append((1, g if (total == 1.0 and fixed) else _f("mul", _c(total, fixed), g)))
    return out or [(1, _c(0, True))]


def _rebuild(c, fixed, g):
    if g.size == 1 and g.nodes[0].kind == CONST:
        return g
    return _f("mul", _c(c, fixed), g)


def merge_parameters(model):
    """Merge the parameters of every addition chain and multiplication chain into one.

    ``2*(3.5*x)`` becomes ``7*x`` and ``(x + 1.2) - 0.7`` becomes ``x + 0.5``.
    Fixed constants (e.g. exponents) are kept. The model's function is unchanged.
    """
    expr = _as_expr(model)

    def rec(e: Expression) -> Expression:
        r = e.nodes[0]
        if r.arity == 0:
            return e
        name = r.value.name
        if name in ("add", "sub", "neg", "mul", "div"):
            op = "add" if name in ("add", "sub", "neg") else "mul"
            parts = [(s, rec(x)) for s, x in _flatten(e, op)]
            if op == "mul" and any(s < 0 and _zero_constant(x) for s, x in parts):
                # a protected division by zero yields 1 for its own sub-chain only:
                # flattening across it would change the function, so keep the structure
                kids = [rec(e.subtree(k)) for k in e.children(0)]
                return Expression([r] + [n for k in kids for n in k.nodes])
            if True:
                # identical operands with opposite signs (exponents) cancel; exact for
                # sums, and for products except where the cancelled factor vanishes
                kept: list = []
                for sgn, x in parts:
                    k = (x.key(), tuple(np.round(x.theta, 12)))
                    for m, (s2, y) in enumerate(kept):
                        if s2 == -sgn and (y.key(), tuple(np.round(y.theta, 12))) == k:
                            kept.pop(m)
                            break
                    else:
                        kept.append((sgn, x))
                parts = kept or [(1, _c(0 if op == "add" else 1, True))]
            if op == "add":
                parts = _combine_like_terms(parts)
            is_c = [x.size == 1 and x.nodes[0].kind == CONST for s, x in parts]
            has_param = any(c and not x.nodes[0].fixed for c, (s, x) in zip(is_c, parts))
            consts = [(s, x) for c, (s, x) in zip(is_c, parts) if c]
            others = [(s, x) for c, (s, x) in zip(is_c, parts) if not c]
            if op == "mul":
                # a protected division by a parameter cannot be merged safely when it is ~0
                consts_ok = [(s, x) for s, x in consts if s > 0 or abs(x.nodes[0].value) > 1e-10]
                consts_bad = [(s, x) for s, x in consts if not (s > 0 or abs(x.nodes[0].value) > 1e-10)]
                others = others + consts_bad
                consts = consts_ok
            v = None
            if consts:
                if op == "add":
                    v = sum(s * x.nodes[0].value for s, x in consts)
                else:
                    v = math.prod(x.nodes[0].value ** s for s, x in consts)
            if not others:
                return _c(v, not has_param)
            # rebuild: positive operands first, then the negative ones
            posi = [x for s, x in others if s > 0]
            nega = [x for s, x in others if s < 0]
            pos_name, neg_name = ("add", "sub") if op == "add" else ("mul", "div")
            if not posi and consts and (op == "add" or v != 0):
                # c - a - b  /  c / a / b: start from the constant instead of neg / 1
                body = _c(v, not has_param)
                for x in nega:
                    body = _f(neg_name, body, x)
                return body
            if posi:
                body = posi[0]
                for x in posi[1:]:
                    body = _f(pos_name, body, x)
                for x in nega:
                    body = _f(neg_name, body, x)
            else:
                body = None
                if op == "add":
                    body = _f("neg", nega[0])
                    for x in nega[1:]:
                        body = _f("sub", body, x)
                else:
                    body = _f("div", _c(1, True), nega[0])
                    for x in nega[1:]:
                        body = _f("div", body, x)
            if consts:
                if op == "add":
                    if abs(v) > 0 or has_param:
                        body = _f("add", body, _c(v, not has_param))
                else:
                    if v == 0:
                        return _c(0.0, not has_param)
                    if v != 1 or has_param:
                        body = _f("mul", _c(v, not has_param), body)
            return body
        kids = [rec(e.subtree(k)) for k in e.children(0)]
        return Expression([r] + [n for k in kids for n in k.nodes])

    out = rec(expr)
    out.feature_names = expr.feature_names
    return _wrap(model, out)


def apply_rules(model, max_passes: int = 10):
    """Rewrite to a fixed point: constant folding, identities, cancellation and parameter merging."""
    expr = _as_expr(model)
    e = fold_constants(expr)
    for _ in range(max_passes):
        new = _rewrite(e)
        new = merge_parameters(new)
        new = fold_constants(new)
        same = new.key() == e.key() and new.n_params == e.n_params and np.allclose(new.theta, e.theta)
        e = new
        if same:
            break
    e.feature_names = expr.feature_names
    return _wrap(model, e)


def simplify_sympy(model, X=None, rtol: float = 1e-6):
    """SymPy simplification, kept only if it is not larger and (on ``X``) evaluates to the same values."""
    import sympy as sp

    expr = _as_expr(model)
    names = model.feature_names if isinstance(model, Equation) else expr.feature_names
    try:
        s = sp.simplify(expr.to_sympy(names))
        new = Expression.from_sympy(s, feature_names=names)
    except Exception:
        return model
    if new.size > expr.size:
        return model
    if X is not None:
        a, b = expr.evaluate(X), new.evaluate(X)
        if not np.allclose(a, b, rtol=rtol, atol=rtol * (np.abs(a).max() + 1e-300)):
            return model
    return _wrap(model, new)


def round_coefficients(model, X, y, tolerance: float = 0.01, digits=(1, 2, 3, 4, 5, 6)):
    """Round all parameters to the fewest significant digits that keep the MSE within ``(1+tolerance)``.

    Integers and simple fractions (denominator at most 10) are tried first for each
    parameter that is close to one.
    """
    from fractions import Fraction

    eq = model if isinstance(model, Equation) else Equation(model)
    base = float(np.mean((np.asarray(y, float) - eq.predict(X)) ** 2))
    limit = base * (1 + tolerance) + 1e-12 * float(np.var(y))
    theta = eq.theta
    if theta.size == 0:
        return model
    # snap to simple rationals one parameter at a time
    t = theta.copy()
    for k in range(len(t)):
        fr = Fraction(t[k]).limit_denominator(10)
        if abs(float(fr) - t[k]) <= 1e-3 * max(1.0, abs(t[k])):
            trial = t.copy()
            trial[k] = float(fr)
            if float(np.mean((y - eq.expr.evaluate(X, trial)) ** 2)) <= limit:
                t = trial
    for d in digits:
        trial = np.array([float(f"{v:.{d}g}") if v != 0 else 0.0 for v in t])
        if float(np.mean((y - eq.expr.evaluate(X, trial)) ** 2)) <= limit:
            t = trial
            break
    out = eq.with_theta(t)
    return out if isinstance(model, Equation) else out.expr


def simplify(model, X=None, y=None, sympy: bool = False, refit: bool = False, round_digits: bool = False, tolerance: float = 0.01):
    """Simplification pipeline: rules, optional SymPy, optional refit and rounding.

    Parameters
    ----------
    model : Equation or Expression
    X, y : array-like, optional
        Data for the checks of SymPy simplification, refitting and rounding.
    sympy : bool
        Also try :func:`simplify_sympy`.
    refit : bool
        Re-estimate the parameters by Levenberg--Marquardt (needs ``X, y``).
    round_digits : bool
        Round the parameters with :func:`round_coefficients` (needs ``X, y``).
    """
    out = apply_rules(model)
    if sympy:
        out = simplify_sympy(out, X)
        out = apply_rules(out)
    if isinstance(out, Equation) and X is not None and y is not None:
        if refit and out.n_params:
            out = out.refit(X, y)
        if round_digits:
            out = apply_rules(round_coefficients(out, X, y, tolerance))
        out.metrics = out.evaluate_metrics(X, y)
    return out


def canonical_form(model, digits: int = 4) -> str:
    """Canonical string (SymPy simplified, rounded coefficients) for comparing models."""
    import sympy as sp

    expr = _as_expr(model)
    names = model.feature_names if isinstance(model, Equation) else expr.feature_names
    try:
        s = sp.simplify(expr.to_sympy(names))
    except Exception:
        s = expr.to_sympy(names)
    s = s.xreplace({n: sp.Float(n, digits) for n in s.atoms(sp.Float)})
    return sp.sstr(s)
