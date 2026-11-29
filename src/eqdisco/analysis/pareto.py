"""Pareto fronts of accuracy and complexity, and the choice of one model.

Symbolic regression returns a family of models of increasing complexity rather
than a single one. This module extracts the non-dominated set, finds its knee,
measures it by the hypervolume, and selects a model by an explicit rule:
the lowest error, an information criterion, the knee, a tolerance on the error,
or the error on validation data.

Examples
--------
>>> import numpy as np
>>> from eqdisco.analysis.pareto import pareto_front_indices, knee_index
>>> err = np.array([1.0, 0.5, 0.2, 0.19, 0.4, 0.18])
>>> cpx = np.array([1, 3, 5, 9, 7, 15])
>>> pareto_front_indices(err, cpx).tolist()
[0, 1, 2, 3, 5]
>>> int(knee_index(err[[0, 1, 2, 3, 5]], cpx[[0, 1, 2, 3, 5]]))
2
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..equation import Equation

__all__ = [
    "pareto_front_indices",
    "pareto_front",
    "knee_index",
    "hypervolume_2d",
    "select_model",
    "SELECTION_RULES",
    "front_table",
]

SELECTION_RULES = ("best", "bic", "aic", "knee", "tolerance", "score", "validation")
"""Names of the model selection rules of :func:`select_model`."""


def pareto_front_indices(error, complexity) -> np.ndarray:
    """Indices of the non-dominated points (both objectives minimized), by increasing complexity."""
    error = np.asarray(error, float)
    complexity = np.asarray(complexity, float)
    order = np.lexsort((error, complexity))
    keep = []
    best = math.inf
    for i in order:
        if error[i] < best - 1e-15:
            keep.append(i)
            best = error[i]
    return np.array(keep, int)


def pareto_front(equations: Sequence[Equation], X=None, y=None, metric: str = "mse") -> list[Equation]:
    """Non-dominated equations by (error, size); the error is recomputed on ``(X, y)`` if given."""
    errs = []
    for eq in equations:
        if X is not None:
            from ..fitness import get_loss

            errs.append(get_loss(metric)(y, eq.predict(X)))
        else:
            errs.append(eq.metrics.get(metric, math.inf))
    idx = pareto_front_indices(errs, [eq.complexity for eq in equations])
    return [equations[i] for i in idx]


def knee_index(error, complexity, log_error: bool = True) -> int:
    """Knee of a front: the point farthest below the line joining its two extremes.

    Error (on a log scale by default) and complexity are scaled to :math:`[0,1]`
    first. For two or fewer points the most accurate one is returned.
    """
    e = np.asarray(error, float)
    c = np.asarray(complexity, float)
    if len(e) <= 2:
        return int(np.argmin(e))
    if log_error:
        e = np.log10(np.maximum(e, 1e-300))
    en = (e - e.min()) / (np.ptp(e) or 1.0)
    cn = (c - c.min()) / (np.ptp(c) or 1.0)
    a = np.array([cn[0], en[0]])
    b = np.array([cn[-1], en[-1]])
    d = b - a
    nrm = np.hypot(*d) or 1.0
    # signed distance (positive below the chord)
    dist = ((cn - a[0]) * d[1] - (en - a[1]) * d[0]) / nrm
    return int(np.argmax(dist))


def hypervolume_2d(error, complexity, ref: tuple[float, float] | None = None) -> float:
    """Area dominated by the front and bounded by the reference point ``ref``.

    Default reference: 1.1 times the largest error and complexity.
    """
    e = np.asarray(error, float)
    c = np.asarray(complexity, float)
    idx = pareto_front_indices(e, c)
    e, c = e[idx], c[idx]
    if ref is None:
        ref = (1.1 * np.max(e), 1.1 * np.max(c))
    area = 0.0
    prev_c = ref[1]
    for ei, ci in sorted(zip(e, c, strict=True), key=lambda t: -t[1]):
        if ci >= prev_c or ei >= ref[0]:
            continue
        area += (prev_c - ci) * (ref[0] - ei)
        prev_c = ci
    return float(area)


def select_model(
    equations: Sequence[Equation],
    rule: str = "best",
    X=None,
    y=None,
    X_val=None,
    y_val=None,
    tolerance: float = 0.05,
) -> Equation:
    """Choose one equation from a list (typically a Pareto front).

    Parameters
    ----------
    rule : {"best", "bic", "aic", "knee", "tolerance", "score", "validation"}
        * ``best`` -- lowest error on ``(X, y)`` (or stored MSE);
        * ``bic``/``aic`` -- lowest information criterion on ``(X, y)`` (the
          residual sum of squares is floored at :math:`10^{-10}` of the total sum
          of squares, so that exact fits tie; ties go to the simplest model);
        * ``knee`` -- knee of the error--complexity front;
        * ``tolerance`` -- simplest equation whose error is at most
          ``(1 + tolerance)`` times the lowest error (plus :math:`10^{-10}`
          times the variance of ``y``, so that exact fits tie);
        * ``score`` -- the rule of PySR (Cranmer, 2023): among the models
          whose error is at most 1.5 times the lowest, the one with the largest
          decrease of the log-error per unit of complexity;
        * ``validation`` -- lowest error on ``(X_val, y_val)``.
    """
    from ..fitness import mse

    eqs = list(equations)
    if not eqs:
        raise ValueError("no equations to choose from")

    def err_on(eq, XX, yy):
        if XX is None:
            return eq.metrics.get("mse", math.inf)
        return mse(yy, eq.predict(XX))

    if rule == "validation":
        if X_val is None:
            rule = "best"
        else:
            errs = [err_on(eq, X_val, y_val) for eq in eqs]
            return eqs[int(np.nanargmin(errs))]
    errs = np.array([err_on(eq, X, y) for eq in eqs])
    if rule == "best":
        return eqs[int(np.nanargmin(errs))]
    if rule in ("bic", "aic"):
        if X is None:
            vals = np.array([eq.metrics.get(rule, math.inf) for eq in eqs])
        else:
            from ..fitness import aic as _aic
            from ..fitness import bic as _bic

            n = len(y)
            # residual sum of squares floored at 1e-10 of the total, so that exact fits tie
            floor = 1e-10 * float(np.sum((np.asarray(y, float) - np.mean(y)) ** 2)) + 1e-300
            rss = [max(float(np.sum((np.asarray(y, float) - eq.predict(X)) ** 2)), floor) for eq in eqs]
            crit = _bic if rule == "bic" else _aic
            vals = np.array([crit(r, n, eq.n_params) if math.isfinite(r) else math.inf for r, eq in zip(rss, eqs, strict=True)])
        best = np.nanmin(vals)
        ok = [i for i in range(len(eqs)) if vals[i] <= best + 1e-9 * max(1.0, abs(best))]
        return eqs[min(ok, key=lambda i: eqs[i].complexity)]
    cpx = np.array([eq.complexity for eq in eqs])
    if rule == "knee":
        idx = pareto_front_indices(errs, cpx)
        return eqs[idx[knee_index(errs[idx], cpx[idx])]]
    if rule == "tolerance":
        best = np.nanmin(errs)
        floor = 1e-10 * float(np.var(y)) if y is not None else 0.0
        ok = [i for i in range(len(eqs)) if errs[i] <= (1 + tolerance) * best + floor + 1e-300]
        return eqs[min(ok, key=lambda i: (cpx[i], errs[i]))]
    if rule == "score":
        # PySR-style: steepest drop of log-error per unit of complexity among the
        # models whose error is within 1.5 times the lowest (Cranmer, 2023)
        idx = pareto_front_indices(errs, cpx)
        e, c = errs[idx], cpx[idx]
        floor = 1e-12 * (float(np.var(y)) if y is not None else 1.0)
        le = np.log(np.maximum(e, floor))
        score = np.zeros(len(idx))
        score[1:] = -np.diff(le) / np.maximum(np.diff(c), 1e-12)
        ok = e <= 1.5 * e.min() + floor
        cand = np.flatnonzero(ok)
        return eqs[idx[cand[np.argmax(score[cand])]]]
    raise ValueError(f"unknown rule {rule!r}; available: {SELECTION_RULES}")


def front_table(equations: Sequence[Equation], X=None, y=None, digits: int = 4) -> pd.DataFrame:
    """Table of a list of equations: complexity, parameters, MSE, :math:`R^2`, BIC and the formula."""
    from ..fitness import information_criterion, mse, r2

    rows = []
    for eq in equations:
        row = {"complexity": eq.complexity, "n_params": eq.n_params}
        if X is not None:
            yhat = eq.predict(X)
            row.update(mse=mse(y, yhat), r2=r2(y, yhat), bic=information_criterion("bic", y, yhat, eq.n_params))
        else:
            row.update({k: eq.metrics.get(k) for k in ("mse", "r2", "bic")})
        row["equation"] = eq.to_string(digits)
        rows.append(row)
    return pd.DataFrame(rows)
