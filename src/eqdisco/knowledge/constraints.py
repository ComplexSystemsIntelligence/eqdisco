"""Shape constraints: prior knowledge on the form of a model.

Experts often know how a model must behave even when they do not know its
formula: a reaction rate increases with temperature, a cost function is convex,
a concentration is never negative. Shape-constrained symbolic regression
(Kronberger et al., 2022) enforces such knowledge on the model and its partial
derivatives over a domain, which improves extrapolation.

A :class:`ShapeConstraint` is checked either

* by **interval arithmetic** on the symbolic derivative over a grid of boxes
  covering the domain (a guaranteed but conservative check: a reported violation
  may be an artefact of loose bounds, a passed check is a proof); or
* by **sampling**: finite-difference derivatives at random points of the domain
  (fast, used inside the search).

Examples
--------
>>> from eqdisco import Equation
>>> from eqdisco.knowledge import ShapeConstraint, check_constraints
>>> eq = Equation.from_string("x0^2 - x0", feature_names=["x0"])
>>> c = ShapeConstraint("increasing", "x0", domain=([0.0], [2.0]))
>>> check_constraints(eq, [c], method="sampling")["x0 increasing"] > 0
True
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from ..equation import Equation
from ..expr import Expression

__all__ = ["ShapeConstraint", "constraint_violation", "check_constraints", "derivative_expression"]

KINDS = ("increasing", "decreasing", "convex", "concave", "nonnegative", "nonpositive", "bounded")


@dataclass
class ShapeConstraint:
    """A constraint on the model or on one of its partial derivatives.

    Parameters
    ----------
    kind : {"increasing", "decreasing", "convex", "concave", "nonnegative", "nonpositive", "bounded"}
        ``increasing``: :math:`\\partial f/\\partial x_j\\ge 0`; ``convex``:
        :math:`\\partial^2 f/\\partial x_j^2\\ge0`; ``nonnegative``: :math:`f\\ge 0`;
        ``bounded``: ``lower`` :math:`\\le f\\le` ``upper``.
    variable : str or int, optional
        The variable of the derivative (not needed for value constraints).
    lower, upper : float, optional
        Bounds of ``bounded``.
    domain : tuple of arrays, optional
        ``(lower_corner, upper_corner)`` of the box on which the constraint must
        hold; default: the range of the training data.
    """

    kind: str
    variable: str | int | None = None
    lower: float | None = None
    upper: float | None = None
    domain: tuple | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown constraint {self.kind!r}; available: {KINDS}")
        if self.kind in ("increasing", "decreasing", "convex", "concave") and self.variable is None:
            raise ValueError(f"{self.kind} needs a variable")

    def label(self) -> str:
        if self.variable is None:
            return self.kind if self.kind != "bounded" else f"bounded [{self.lower}, {self.upper}]"
        return f"{self.variable} {self.kind}"

    def index(self, feature_names) -> int | None:
        if self.variable is None:
            return None
        if isinstance(self.variable, (int, np.integer)):
            return int(self.variable)
        return list(feature_names).index(self.variable)


def _domain(c: ShapeConstraint, default):
    if c.domain is not None:
        return np.asarray(c.domain[0], float), np.asarray(c.domain[1], float)
    return np.asarray(default[0], float), np.asarray(default[1], float)


def _sample_violation(expr: Expression, c: ShapeConstraint, lo, hi, n: int = 128, rng=None, names=None) -> float:
    rng = np.random.default_rng(0) if rng is None else rng
    P = lo + (hi - lo) * rng.random((n, len(lo)))
    j = c.index(names or expr.feature_names)
    with np.errstate(all="ignore"):
        if c.kind in ("nonnegative", "nonpositive", "bounded"):
            v = expr.evaluate(P)
            if c.kind == "nonnegative":
                bad = v < -1e-12
            elif c.kind == "nonpositive":
                bad = v > 1e-12
            else:
                bad = np.zeros(n, bool)
                if c.lower is not None:
                    bad |= v < c.lower
                if c.upper is not None:
                    bad |= v > c.upper
            bad |= ~np.isfinite(v)
            return float(np.mean(bad))
        h = 1e-4 * max(hi[j] - lo[j], 1e-12)
        Pp, Pm = P.copy(), P.copy()
        Pp[:, j] += h
        Pm[:, j] -= h
        fp, fm = expr.evaluate(Pp), expr.evaluate(Pm)
        if c.kind in ("increasing", "decreasing"):
            d = (fp - fm) / (2 * h)
            scale = np.median(np.abs(d)) + 1e-12
            bad = d < -1e-6 * scale if c.kind == "increasing" else d > 1e-6 * scale
        else:
            f0 = expr.evaluate(P)
            d2 = (fp - 2 * f0 + fm) / (h * h)
            scale = np.median(np.abs(d2)) + 1e-12
            bad = d2 < -1e-3 * scale if c.kind == "convex" else d2 > 1e-3 * scale
        bad |= ~np.isfinite(fp) | ~np.isfinite(fm)
        return float(np.mean(bad))


def derivative_expression(expr: Expression, j: int, order: int = 1, feature_names=None) -> Expression:
    """Symbolic partial derivative :math:`\\partial^k f/\\partial x_j^k` as an expression (via SymPy)."""
    import sympy as sp

    names = feature_names or expr.feature_names or [f"x{i}" for i in range(max(expr.variables + [j]) + 1)]
    from ..simplify import apply_rules

    e = apply_rules(expr).to_sympy(names)
    d = sp.diff(e, sp.Symbol(names[j], real=True), order)
    if d.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        raise ValueError("the derivative has a singularity (protected operator); use sampling")
    return Expression.from_sympy(d, feature_names=names)


def _boxes(lo, hi, splits: int):
    n = len(lo)
    s = max(1, int(round(splits ** (1.0 / max(1, n)))) if n > 2 else splits)
    grids = [np.linspace(lo[i], hi[i], s + 1) for i in range(n)]
    L, U = [], []
    for idx in itertools.product(range(s), repeat=n):
        L.append([grids[i][k] for i, k in enumerate(idx)])
        U.append([grids[i][k + 1] for i, k in enumerate(idx)])
    return np.array(L), np.array(U)


def _interval_violation(expr: Expression, c: ShapeConstraint, lo, hi, splits: int = 64, names=None) -> float:
    names = names or expr.feature_names
    if c.kind in ("increasing", "decreasing", "convex", "concave"):
        j = c.index(names)
        target = derivative_expression(expr, j, 1 if c.kind in ("increasing", "decreasing") else 2, names)
    else:
        from ..simplify import apply_rules

        target = apply_rules(expr)
    L, U = _boxes(lo, hi, splits)
    blo, bhi = target.interval(L, U)
    if c.kind in ("increasing", "convex", "nonnegative"):
        bad = blo < -1e-12
    elif c.kind in ("decreasing", "concave", "nonpositive"):
        bad = bhi > 1e-12
    else:
        bad = np.zeros(len(L), bool)
        if c.lower is not None:
            bad |= blo < c.lower
        if c.upper is not None:
            bad |= bhi > c.upper
    return float(np.mean(bad))


def constraint_violation(expr: Expression, constraints, domain, method: str = "sampling", names=None) -> float:
    """Mean share of the domain where the constraints fail (0 = all satisfied)."""
    if not constraints:
        return 0.0
    vals = []
    for c in constraints:
        lo, hi = _domain(c, domain)
        if method == "interval":
            try:
                vals.append(_interval_violation(expr, c, lo, hi, names=names))
                continue
            except Exception:
                pass
        vals.append(_sample_violation(expr, c, lo, hi, names=names))
    return float(np.mean(vals))


def check_constraints(equation, constraints, X=None, method: str = "interval", splits: int = 64) -> dict:
    """Share of the domain where each constraint is violated.

    ``method="interval"`` uses interval arithmetic on the symbolic derivative over
    ``splits`` boxes (falls back to sampling when the derivative cannot be
    expressed); ``"sampling"`` uses finite differences at random points. The
    default domain is the range of ``X``.
    """
    expr = equation.expr if isinstance(equation, Equation) else equation
    names = equation.feature_names if isinstance(equation, Equation) else expr.feature_names
    default = (np.min(X, 0), np.max(X, 0)) if X is not None else None
    out = {}
    for c in constraints:
        if c.domain is None and default is None:
            raise ValueError("give the domain of the constraint or the data X")
        lo, hi = _domain(c, default)
        if method == "interval":
            try:
                out[c.label()] = _interval_violation(expr, c, lo, hi, splits, names)
                continue
            except Exception:
                pass
        out[c.label()] = _sample_violation(expr, c, lo, hi, 512, names=names)
    return out
