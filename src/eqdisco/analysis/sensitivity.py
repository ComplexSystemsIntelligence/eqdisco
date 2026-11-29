"""Sensitivity analysis of symbolic models.

An explicit formula can be differentiated and probed exactly:

* :func:`partial_derivatives` -- symbolic :math:`\\partial f/\\partial x_j`;
* :func:`local_sensitivity` -- mean absolute derivative scaled by the standard
  deviation of the variable, and the mean elasticity
  :math:`\\frac{\\partial f}{\\partial x_j}\\frac{x_j}{f}`;
* :func:`sobol_indices` -- variance-based global sensitivity: first-order and total
  Sobol indices by the estimators of Saltelli et al. (2010) (first order) and
  Jansen (1999) (total), on independent uniform inputs over a box;
* :func:`permutation_importance` -- increase of the error when a variable is
  permuted (Breiman, 2001).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..equation import Equation
from ..fitness import mse

__all__ = ["partial_derivatives", "local_sensitivity", "sobol_indices", "permutation_importance"]


def partial_derivatives(equation: Equation, simplify: bool = True) -> dict:
    """SymPy expressions of :math:`\\partial f/\\partial x_j` for the variables of the equation."""
    import sympy as sp

    e = equation.sympy()
    out = {}
    for name in equation.variables:
        d = sp.diff(e, sp.Symbol(name, real=True))
        out[name] = sp.simplify(d) if simplify else d
    return out


def local_sensitivity(equation: Equation, X) -> pd.DataFrame:
    """Derivative-based sensitivities averaged over the samples ``X``.

    Columns: ``mean_abs_derivative``, ``scaled`` (times the standard deviation of
    the variable, comparable across variables), ``mean_elasticity``.
    """
    X = np.asarray(X, float)
    f0 = equation.predict(X)
    rows = []
    for j, name in enumerate(equation.feature_names):
        h = 1e-6 * max(np.std(X[:, j]), 1e-12)
        Xp, Xm = X.copy(), X.copy()
        Xp[:, j] += h
        Xm[:, j] -= h
        d = (equation.predict(Xp) - equation.predict(Xm)) / (2 * h)
        with np.errstate(divide="ignore", invalid="ignore"):
            el = d * X[:, j] / f0
        el = el[np.isfinite(el)]
        rows.append(
            {
                "variable": name,
                "mean_abs_derivative": float(np.mean(np.abs(d))),
                "scaled": float(np.mean(np.abs(d)) * np.std(X[:, j])),
                "mean_elasticity": float(np.mean(el)) if el.size else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values("scaled", ascending=False).reset_index(drop=True)


def sobol_indices(model, bounds=None, X=None, n: int = 4096, random_state=0, feature_names=None) -> pd.DataFrame:
    """First-order and total Sobol indices on independent uniform inputs.

    Parameters
    ----------
    model : Equation or callable
        ``model(X) -> y`` (an :class:`Equation` or any function of a matrix).
    bounds : array-like of shape (n, 2), optional
        Ranges of the inputs; default: the ranges of ``X``.
    n : int
        Base sample size; the cost is :math:`n(d+2)` evaluations.

    Returns
    -------
    pandas.DataFrame
        ``S1`` (first order: share of variance explained by the variable alone) and
        ``ST`` (total: including all its interactions). :math:`\\sum S_1\\le 1`, and
        :math:`S_T-S_1` measures interactions.
    """
    if bounds is None:
        if X is None:
            raise ValueError("give bounds or X")
        X = np.asarray(X, float)
        bounds = np.column_stack([X.min(0), X.max(0)])
    bounds = np.asarray(bounds, float)
    d = len(bounds)
    rng = np.random.default_rng(random_state)
    lo, hi = bounds[:, 0], bounds[:, 1]
    A = lo + (hi - lo) * rng.random((n, d))
    B = lo + (hi - lo) * rng.random((n, d))
    f = model.predict if isinstance(model, Equation) else model
    fA, fB = np.asarray(f(A), float), np.asarray(f(B), float)
    V = np.var(np.concatenate([fA, fB]))
    names = list(feature_names or (model.feature_names if isinstance(model, Equation) else []))
    names += [f"x{j}" for j in range(len(names), d)]
    rows = []
    for j in range(d):
        ABj = A.copy()
        ABj[:, j] = B[:, j]
        fABj = np.asarray(f(ABj), float)
        S1 = float(np.mean(fB * (fABj - fA)) / V) if V > 0 else 0.0
        ST = float(0.5 * np.mean((fA - fABj) ** 2) / V) if V > 0 else 0.0
        rows.append({"variable": names[j], "S1": S1, "ST": ST})
    return pd.DataFrame(rows)


def permutation_importance(equation: Equation, X, y, n_repeats: int = 10, random_state=0) -> pd.DataFrame:
    """Mean and standard deviation of the MSE increase when each variable is permuted."""
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    base = mse(y, equation.predict(X))
    rows = []
    for j, name in enumerate(equation.feature_names):
        inc = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            inc.append(mse(y, equation.predict(Xp)) - base)
        rows.append({"variable": name, "importance": float(np.mean(inc)), "std": float(np.std(inc))})
    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
