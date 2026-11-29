"""The fitted model: an expression with parameters, variable names and metadata.

Every estimator of :mod:`eqdisco.models` returns :class:`Equation` objects, so that
simplification, analysis, visualization, export and deployment work the same way
whatever the search method.

Examples
--------
>>> import numpy as np
>>> from eqdisco import Equation
>>> eq = Equation.from_string("1.5*T + 0.2*T^2", feature_names=["T"])
>>> eq.predict(np.array([[1.0], [2.0]]))
array([1.7, 3.8])
>>> print(eq)
0.2 * T^2 + 1.5 * T
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np

from .expr import CONST, Expression, Node
from .fitness import complexity as _complexity
from .fitness import information_criterion, mae, mse, r2

__all__ = ["Equation", "scaled_expression", "regression_metrics"]


def _as_2d(X, n_features=None):
    if hasattr(X, "to_numpy"):
        X = X.to_numpy()
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1) if (n_features in (None, 1)) else X.reshape(1, -1)
    return X


def scaled_expression(expr: Expression, a: float, b: float, tol: float = 1e-12) -> Expression:
    """Build :math:`a + b f` as one expression; trivial terms are omitted.

    The new constants are parameters, so that :meth:`Equation.refit` can tune them.
    """
    out = expr
    if abs(b - 1.0) > tol:
        out = Expression.apply("mul", Expression.const(b), out)
    if abs(a) > tol:
        out = Expression.apply("add", Expression.const(a), out)
    out.feature_names = expr.feature_names
    return out


def regression_metrics(y, yhat, k: int = 0) -> dict[str, float]:
    """MSE, RMSE, MAE, :math:`R^2`, AIC and BIC of a prediction with ``k`` parameters."""
    m = mse(y, yhat)
    out = {"mse": m, "rmse": float(np.sqrt(m)), "mae": mae(y, yhat), "r2": r2(y, yhat)}
    out["aic"] = information_criterion("aic", y, yhat, k)
    out["bic"] = information_criterion("bic", y, yhat, k)
    return out


class Equation:
    """A symbolic model :math:`\\hat y = f(\\mathbf{x};\\boldsymbol\\theta)`.

    Parameters
    ----------
    expr : Expression
        The model, with fitted parameters.
    feature_names : sequence of str, optional
        Names of the input variables (column order of ``X``).
    metrics : dict, optional
        Training (or validation) metrics, e.g. ``{"mse": ..., "r2": ...}``.
    meta : dict, optional
        Free-form metadata (method, generation found, seed, ...).
    """

    def __init__(self, expr: Expression, feature_names: Sequence[str] | None = None, metrics: dict | None = None, meta: dict | None = None):
        if not isinstance(expr, Expression):
            raise TypeError("expr must be an Expression")
        self.expr = expr
        if feature_names is None:
            feature_names = expr.feature_names
        if feature_names is None:
            nv = max(expr.variables) + 1 if expr.variables else 0
            feature_names = [f"x{j}" for j in range(nv)]
        self.feature_names = list(feature_names)
        self.expr.feature_names = self.feature_names
        self.metrics = dict(metrics or {})
        self.meta = dict(meta or {})

    # -- construction ----------------------------------------------------------
    @classmethod
    def from_string(cls, text: str, feature_names: Sequence[str] | None = None, **kw) -> Equation:
        """Parse an equation such as ``"3.2*x0*exp(-0.5*x1)"``."""
        e = Expression.from_string(text, feature_names=feature_names)
        return cls(e, feature_names, **kw)

    @classmethod
    def from_sympy(cls, expr, feature_names: Sequence[str] | None = None, **kw) -> Equation:
        return cls(Expression.from_sympy(expr, feature_names=feature_names), feature_names, **kw)

    # -- prediction ------------------------------------------------------------
    def predict(self, X) -> np.ndarray:
        """Model output for every row of ``X`` (array or DataFrame)."""
        return self.expr.evaluate(_as_2d(X, len(self.feature_names)))

    __call__ = predict

    def score(self, X, y) -> float:
        """:math:`R^2` on ``(X, y)``."""
        return r2(y, self.predict(X))

    def evaluate_metrics(self, X, y) -> dict[str, float]:
        """All regression metrics of :func:`regression_metrics` on ``(X, y)``."""
        return regression_metrics(np.asarray(y, float), self.predict(X), self.n_params)

    # -- structure -------------------------------------------------------------
    @property
    def size(self) -> int:
        return self.expr.size

    @property
    def complexity(self) -> int:
        """Number of nodes (use :meth:`complexity_of` for other measures)."""
        return self.expr.size

    def complexity_of(self, kind: str = "size") -> float:
        return _complexity(self.expr, kind)

    @property
    def theta(self) -> np.ndarray:
        return self.expr.theta

    @property
    def n_params(self) -> int:
        return self.expr.n_params

    @property
    def variables(self) -> list[str]:
        """Names of the variables that occur in the equation."""
        return [self.feature_names[j] for j in self.expr.variables]

    def with_theta(self, theta) -> Equation:
        return Equation(self.expr.with_theta(theta), self.feature_names, dict(self.metrics), dict(self.meta))

    def refit(self, X, y, method: str = "lm", restarts: int = 0, random_state=None, sample_weight=None) -> Equation:
        """Re-estimate the parameters by nonlinear least squares (structure unchanged)."""
        from .optimize import fit_parameters

        X = _as_2d(X, len(self.feature_names))
        res = fit_parameters(self.expr, X, y, method=method, restarts=restarts, random_state=random_state, sample_weight=sample_weight)
        eq = Equation(res.expression, self.feature_names, meta=dict(self.meta))
        eq.metrics = eq.evaluate_metrics(X, y)
        return eq

    # -- symbolic forms ----------------------------------------------------------
    def sympy(self, simplify: bool = False, digits: int | None = None):
        """SymPy form (optionally simplified with :func:`sympy.simplify`)."""
        e = self.expr.to_sympy(self.feature_names, digits=digits)
        if simplify:
            import sympy

            e = sympy.simplify(e)
        return e

    def latex(self, digits: int = 4, lhs: str | None = None) -> str:
        """LaTeX string, e.g. ``eq.latex(lhs="y")`` gives ``y = ...``."""
        s = self.expr.latex(self.feature_names, digits)
        return f"{lhs} = {s}" if lhs else s

    def to_string(self, digits: int = 4) -> str:
        return self.expr.to_string(self.feature_names, digits)

    def __str__(self) -> str:
        return self.to_string()

    def __repr__(self) -> str:
        m = self.metrics
        extra = f", r2={m['r2']:.4g}" if "r2" in m else ""
        return f"Equation({self.to_string()!r}, size={self.size}{extra})"

    def _repr_latex_(self) -> str:  # Jupyter
        return f"$${self.latex()}$$"

    # -- copies and (de)serialization ------------------------------------------
    def copy(self) -> Equation:
        return Equation(self.expr.copy(), list(self.feature_names), dict(self.metrics), dict(self.meta))

    def to_dict(self) -> dict[str, Any]:
        """Lossless JSON-friendly dictionary (``Equation.from_dict`` restores it)."""

        def clean(v):
            if isinstance(v, (np.floating, np.integer)):
                return v.item()
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, dict):
                return {str(k): clean(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [clean(x) for x in v]
            return v

        return {
            "format": "eqdisco.Equation",
            "version": 1,
            "expression": self.expr.to_list(),
            "string": self.to_string(digits=17),
            "feature_names": list(self.feature_names),
            "metrics": clean(self.metrics),
            "meta": clean(self.meta),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Equation:
        if d.get("format") != "eqdisco.Equation":
            raise ValueError("not an eqdisco equation dictionary")
        e = Expression.from_list(d["expression"], d["feature_names"])
        return cls(e, d["feature_names"], d.get("metrics"), d.get("meta"))

    def to_json(self, path=None, indent: int = 2) -> str:
        s = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(s)
        return s

    @classmethod
    def from_json(cls, text_or_path: str) -> Equation:
        s = text_or_path
        if not s.lstrip().startswith("{"):
            with open(s, encoding="utf-8") as fh:
                s = fh.read()
        return cls.from_dict(json.loads(s))

    # -- arithmetic helpers -------------------------------------------------------
    def rounded(self, digits: int = 4) -> Equation:
        """A copy with every parameter rounded to ``digits`` significant digits."""
        nodes = []
        for nd in self.expr.nodes:
            if nd.kind == CONST and not nd.fixed and nd.value != 0:
                v = float(f"{nd.value:.{digits}g}")
                nodes.append(Node(CONST, v))
            else:
                nodes.append(nd)
        return Equation(Expression(nodes, self.feature_names), self.feature_names, dict(self.metrics), dict(self.meta))
