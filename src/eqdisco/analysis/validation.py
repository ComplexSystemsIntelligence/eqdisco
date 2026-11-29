"""Validation of discovered equations.

A symbolic model is validated like any regression model -- on data not used for
fitting -- but two questions matter more than for black-box models: whether the
*structure* is stable across data splits, and whether the model *extrapolates*.

* :func:`cross_validate_search` -- k-fold cross-validation of a search method,
  reporting the equation of every fold and the agreement of their structures;
* :func:`extrapolation_split` -- train on the inner part of the range of a
  variable, test beyond it;
* :func:`residual_diagnostics` -- normality (Shapiro--Wilk), autocorrelation
  (Durbin--Watson, Ljung--Box) and heteroscedasticity (Breusch--Pagan) of the
  residuals;
* :func:`term_table` -- the additive terms of any equation with their error
  reduction ratios and unique contributions (the GP-OLS reading of a model);
* :func:`learning_curve` -- test error as a function of the number of samples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone

from ..equation import Equation
from ..fitness import mse, r2

__all__ = ["cross_validate_search", "extrapolation_split", "residual_diagnostics", "term_table", "learning_curve", "structure_agreement"]


def structure_agreement(equations, max_size: int = 7) -> float:
    """Mean pairwise Jaccard similarity of the building-block sets of the equations (1 = same structure)."""
    from .building_blocks import _blocks

    sets = [_blocks(eq.expr, 2, max_size) | {f"var:{v}" for v in eq.variables} for eq in equations]
    sims = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = sets[i] | sets[j]
            sims.append(len(sets[i] & sets[j]) / len(u) if u else 1.0)
    return float(np.mean(sims)) if sims else 1.0


def cross_validate_search(estimator, X, y, cv: int = 5, random_state=0, simplify_equations: bool = True) -> tuple[pd.DataFrame, dict]:
    """k-fold cross-validation of an equation search.

    Returns a table with one row per fold (equation, size, train and test
    :math:`R^2` and MSE) and a summary dictionary: mean and standard deviation of
    the test :math:`R^2`, the structural agreement of the fold equations
    (:func:`structure_agreement`) and the share of folds that use each variable.
    """
    from sklearn.model_selection import KFold

    X = np.asarray(X, float)
    y = np.asarray(y, float)
    rows, eqs = [], []
    for k, (tr, te) in enumerate(KFold(cv, shuffle=True, random_state=random_state).split(X)):
        est = clone(estimator)
        est.fit(X[tr], y[tr])
        eq = est.equation_
        if simplify_equations:
            from ..simplify import apply_rules

            eq = apply_rules(eq)
        eqs.append(eq)
        rows.append(
            {
                "fold": k,
                "equation": str(eq),
                "size": eq.complexity,
                "r2_train": r2(y[tr], eq.predict(X[tr])),
                "r2_test": r2(y[te], eq.predict(X[te])),
                "mse_test": mse(y[te], eq.predict(X[te])),
            }
        )
    df = pd.DataFrame(rows)
    names = eqs[0].feature_names
    usage = {n: float(np.mean([n in e.variables for e in eqs])) for n in names}
    summary = {
        "r2_test_mean": float(df.r2_test.mean()),
        "r2_test_std": float(df.r2_test.std(ddof=1)) if cv > 1 else 0.0,
        "structure_agreement": structure_agreement(eqs),
        "variable_usage": usage,
    }
    return df, summary


def extrapolation_split(X, y, variable: int = 0, quantile: float = 0.8):
    """Split by the value of one variable: samples above the ``quantile`` are the test set.

    Returns ``X_train, X_test, y_train, y_test``.
    """
    X = np.asarray(X, float)
    y = np.asarray(y)
    thr = np.quantile(X[:, variable], quantile)
    te = X[:, variable] > thr
    return X[~te], X[te], y[~te], y[te]


def residual_diagnostics(y, yhat, lags: int = 10, order=None) -> dict:
    """Statistical tests of the residuals :math:`e=y-\\hat y`.

    Parameters
    ----------
    lags : int
        Number of autocorrelation lags of the Ljung--Box test.
    order : array-like, optional
        Order of the samples for the autocorrelation tests (time, position);
        default: the given order.

    Returns
    -------
    dict
        ``mean``, ``std``, ``skewness``, ``kurtosis``; ``shapiro_p`` (normality,
        Shapiro and Wilk, 1965); ``durbin_watson`` (about 2 without first-order
        autocorrelation; Durbin and Watson, 1950); ``ljung_box_q`` and
        ``ljung_box_p`` (Ljung and Box, 1978); ``breusch_pagan_lm`` and
        ``breusch_pagan_p`` (variance against :math:`\\hat y`; Breusch and Pagan, 1979).
    """
    from scipy import stats

    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    e = y - yhat
    if order is not None:
        o = np.argsort(np.asarray(order))
        e_t = e[o]
    else:
        e_t = e
    n = len(e)
    out = {"mean": float(e.mean()), "std": float(e.std(ddof=1)), "skewness": float(stats.skew(e)), "kurtosis": float(stats.kurtosis(e))}
    if 3 <= n <= 5000:
        out["shapiro_p"] = float(stats.shapiro(e).pvalue)
    else:
        out["shapiro_p"] = float("nan")
    out["durbin_watson"] = float(np.sum(np.diff(e_t) ** 2) / np.sum(e_t**2)) if np.sum(e_t**2) > 0 else float("nan")
    ec = e_t - e_t.mean()
    den = float(ec @ ec)
    h = min(lags, n - 2)
    if den > 0 and h >= 1:
        rho = np.array([float(ec[k:] @ ec[:-k]) / den for k in range(1, h + 1)])
        q = n * (n + 2) * np.sum(rho**2 / (n - np.arange(1, h + 1)))
        out["ljung_box_q"] = float(q)
        out["ljung_box_p"] = float(stats.chi2.sf(q, h))
    else:
        out["ljung_box_q"] = out["ljung_box_p"] = float("nan")
    # Breusch-Pagan: regress e^2 on [1, yhat]; LM = n R^2 ~ chi2(1)
    e2 = e**2
    A = np.column_stack([np.ones(n), yhat])
    coef, *_ = np.linalg.lstsq(A, e2, rcond=None)
    fit = A @ coef
    sst = np.sum((e2 - e2.mean()) ** 2)
    r2bp = 1 - np.sum((e2 - fit) ** 2) / sst if sst > 0 else 0.0
    out["breusch_pagan_lm"] = float(n * r2bp)
    out["breusch_pagan_p"] = float(stats.chi2.sf(n * r2bp, 1))
    return out


def term_table(equation: Equation, X, y) -> pd.DataFrame:
    """Additive terms of an equation with their weights, ERR and unique contributions.

    The equation is split at its top-level sums (:func:`eqdisco.models.mggp.split_terms`);
    the terms are refitted by least squares with an intercept, ordered by forward
    orthogonal least squares, and each term gets its error reduction ratio (in
    that order) and its unique contribution (the share of the output variance lost
    when it alone is removed). This is the GP-OLS view of any model.
    """
    from ..models.mggp import _unique_contributions, split_terms
    from ..ols import forward_ols
    from ..optimize import lstsq

    X = np.asarray(X, float)
    y = np.asarray(y, float)
    terms = [t for _, t in split_terms(equation.expr)]
    if not terms:
        return pd.DataFrame(columns=["term", "weight", "err", "unique"])
    Phi = np.column_stack([t.evaluate(X) for t in terms])
    res = forward_ols(Phi, y, max_terms=len(terms), err_tol=0.0)
    w0, w = lstsq(Phi, y)
    uniq = _unique_contributions(Phi, y, list(range(len(terms))))
    names = equation.feature_names
    rows = [
        {"term": t.to_string(names), "weight": float(w[i]), "err": float(res.err[i]), "unique": float(uniq[i]), "size": t.size} for i, t in enumerate(terms)
    ]
    df = pd.DataFrame(rows).sort_values("err", ascending=False).reset_index(drop=True)
    df.attrs["intercept"] = w0
    return df


def learning_curve(estimator, X, y, sizes=(0.1, 0.25, 0.5, 0.75, 1.0), test_size: float = 0.3, random_state=0) -> pd.DataFrame:
    """Train and test :math:`R^2` and equation size for growing training sets."""
    from sklearn.model_selection import train_test_split

    X = np.asarray(X, float)
    y = np.asarray(y, float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=random_state)
    rows = []
    for s in sizes:
        n = max(5, int(round(s * len(Xtr))))
        est = clone(estimator).fit(Xtr[:n], ytr[:n])
        eq = est.equation_
        rows.append(
            {"n_train": n, "r2_train": r2(ytr[:n], eq.predict(Xtr[:n])), "r2_test": r2(yte, eq.predict(Xte)), "size": eq.complexity, "equation": str(eq)}
        )
    return pd.DataFrame(rows)
