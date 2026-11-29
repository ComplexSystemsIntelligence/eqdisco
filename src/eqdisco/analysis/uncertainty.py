"""Uncertainty of the parameters and predictions of a symbolic model.

Once the structure is fixed, a symbolic model is a nonlinear regression model and
the classical inference applies (Bates and Watts, 1988; Seber and Wild, 2003):

* :func:`parameter_covariance` -- the asymptotic covariance
  :math:`\\hat\\sigma^2(\\mathbf J^{\\mathsf T}\\mathbf J)^{-1}` from the Jacobian
  :math:`\\mathbf J=\\partial f/\\partial\\boldsymbol\\theta`;
* :func:`confidence_intervals` -- Wald (linearized), profile-likelihood and
  bootstrap intervals; profile intervals follow the curvature of the model and are
  preferred for strongly nonlinear parameters;
* :func:`prediction_intervals` -- confidence and prediction bands by the delta method.

Structural uncertainty -- which formula -- is addressed by ensembles
(:class:`~eqdisco.SymbolicEnsemble`), Bayesian sampling
(:class:`~eqdisco.BayesianSymbolicRegressor`) and cross-validation
(:func:`eqdisco.analysis.validation.cross_validate_search`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..equation import Equation
from ..expr import CONST, Expression, Node
from ..optimize import fit_parameters

__all__ = ["parameter_covariance", "confidence_intervals", "prediction_intervals"]


def parameter_covariance(equation: Equation, X, y) -> tuple[np.ndarray, float]:
    """Asymptotic covariance of the parameters and the residual variance :math:`\\hat\\sigma^2`."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    v, J = equation.expr.jacobian(X)
    r = y - v
    n, p = J.shape
    s2 = float(r @ r) / max(n - p, 1)
    JtJ = J.T @ J
    cov = s2 * np.linalg.pinv(JtJ)
    return cov, s2


def _fixed_copy(expr: Expression, j: int, value: float) -> Expression:
    nodes = list(expr.nodes)
    pos = expr.param_positions()[j]
    nodes[pos] = Node(CONST, float(value), True)
    return Expression(nodes, expr.feature_names)


def confidence_intervals(equation: Equation, X, y, alpha: float = 0.05, method: str = "wald", n_boot: int = 200, random_state=0) -> pd.DataFrame:
    """Confidence intervals of the parameters.

    Parameters
    ----------
    method : {"wald", "profile", "bootstrap"}
        * ``wald`` -- :math:`\\hat\\theta_j\\pm t_{1-\\alpha/2,N-p}\\,\\mathrm{se}_j`;
        * ``profile`` -- the set of values of :math:`\\theta_j` for which the
          residual sum of squares, re-minimized over the other parameters, stays
          below :math:`S(\\hat{\\boldsymbol\\theta})\\,(1+F_{1,N-p;1-\\alpha}/(N-p))`;
        * ``bootstrap`` -- percentile intervals of the parameters refitted on
          ``n_boot`` residual-bootstrap samples.

    Returns
    -------
    pandas.DataFrame
        One row per parameter: value, standard error, lower and upper bound.
    """
    from scipy import stats

    X = np.asarray(X, float)
    y = np.asarray(y, float)
    expr = equation.expr
    theta = expr.theta
    p = len(theta)
    if p == 0:
        return pd.DataFrame(columns=["parameter", "value", "se", "lower", "upper"])
    cov, s2 = parameter_covariance(equation, X, y)
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    n = len(y)
    rows = []
    if method == "wald":
        t = stats.t.ppf(1 - alpha / 2, max(n - p, 1))
        lo, hi = theta - t * se, theta + t * se
    elif method == "profile":
        rss0 = float(np.sum((y - expr.evaluate(X)) ** 2))
        thr = rss0 * (1 + stats.f.ppf(1 - alpha, 1, max(n - p, 1)) / max(n - p, 1))
        lo, hi = np.empty(p), np.empty(p)

        def prof(j, val):
            e = _fixed_copy(expr, j, val)
            if e.n_params:
                e = fit_parameters(e, X, y, max_iter=30).expression
            return float(np.sum((y - e.evaluate(X)) ** 2))

        for j in range(p):
            step = se[j] if se[j] > 0 and np.isfinite(se[j]) else 0.1 * max(abs(theta[j]), 1e-3)
            for side, store in ((-1, lo), (1, hi)):
                inside = theta[j]
                outside = None
                d = step
                for _ in range(30):
                    cand = theta[j] + side * d
                    if prof(j, cand) > thr:
                        outside = cand
                        break
                    inside = cand
                    d *= 2
                if outside is None:
                    store[j] = side * np.inf
                    continue
                for _ in range(25):  # bisection on the boundary
                    mid = 0.5 * (inside + outside)
                    if prof(j, mid) > thr:
                        outside = mid
                    else:
                        inside = mid
                store[j] = 0.5 * (inside + outside)
    elif method == "bootstrap":
        rng = np.random.default_rng(random_state)
        yhat = expr.evaluate(X)
        res = y - yhat
        res = res - res.mean()
        samples = []
        for _ in range(n_boot):
            yb = yhat + rng.choice(res, size=n, replace=True)
            samples.append(fit_parameters(expr, X, yb, max_iter=50).theta)
        S = np.array(samples)
        lo = np.quantile(S, alpha / 2, axis=0)
        hi = np.quantile(S, 1 - alpha / 2, axis=0)
        se = S.std(0, ddof=1)
    else:
        raise ValueError(f"unknown method {method!r}")
    for j in range(p):
        rows.append({"parameter": f"theta_{j}", "value": theta[j], "se": se[j], "lower": lo[j], "upper": hi[j]})
    return pd.DataFrame(rows)


def prediction_intervals(
    equation: Equation, X_train, y_train, X_new, alpha: float = 0.05, kind: str = "prediction"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Delta-method intervals of the model output at ``X_new``.

    ``kind="confidence"`` gives the band of the mean response
    (:math:`\\mathbf g^{\\mathsf T}\\mathrm{Cov}\\,\\mathbf g`), ``"prediction"`` adds the
    residual variance for a new observation. Returns ``(yhat, lower, upper)``.
    """
    from scipy import stats

    cov, s2 = parameter_covariance(equation, X_train, y_train)
    yhat, G = equation.expr.jacobian(np.asarray(X_new, float))
    var = np.einsum("ij,jk,ik->i", G, cov, G)
    if kind == "prediction":
        var = var + s2
    n, p = len(y_train), equation.n_params
    t = stats.t.ppf(1 - alpha / 2, max(n - p, 1))
    half = t * np.sqrt(np.maximum(var, 0))
    return yhat, yhat - half, yhat + half
