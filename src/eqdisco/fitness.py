"""Losses, scores, complexity measures and information criteria.

All losses are to be minimized. Non-finite predictions give an infinite loss, so
that invalid expressions are never selected.

Examples
--------
>>> import numpy as np
>>> from eqdisco.fitness import mse, r2, complexity
>>> from eqdisco.expr import Expression
>>> y = np.array([1.0, 2.0, 3.0]); yhat = np.array([1.1, 1.9, 3.2])
>>> round(mse(y, yhat), 4), round(r2(y, yhat), 4)
(0.02, 0.97)
>>> e = Expression.from_string("7*x0^2 + 3*x0 + 5")
>>> complexity(e, "size"), complexity(e, "recursive")
(10, 17.0)
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .expr import CONST, FUNC, VAR, Expression

__all__ = [
    "mse",
    "rmse",
    "nmse",
    "mae",
    "r2",
    "max_error",
    "huber",
    "log_loss",
    "misclassification",
    "balanced_error",
    "LOSSES",
    "get_loss",
    "complexity",
    "COMPLEXITY_KINDS",
    "gaussian_loglik",
    "aic",
    "aicc",
    "bic",
    "information_criterion",
    "description_length",
    "per_case_errors",
]


def _finite(yhat) -> bool:
    return bool(np.all(np.isfinite(yhat)))


def mse(y, yhat, sample_weight=None) -> float:
    """Mean squared error :math:`\\frac1N\\sum_k (y_k-\\hat y_k)^2`."""
    yhat = np.asarray(yhat, float)
    if not _finite(yhat):
        return math.inf
    r = np.asarray(y, float) - yhat
    if sample_weight is None:
        return float(np.mean(r * r))
    w = np.asarray(sample_weight, float)
    return float(np.sum(w * r * r) / np.sum(w))


def rmse(y, yhat, sample_weight=None) -> float:
    """Root mean squared error."""
    return math.sqrt(mse(y, yhat, sample_weight))


def nmse(y, yhat, sample_weight=None) -> float:
    """MSE normalized by the variance of ``y`` (1 for the constant mean model)."""
    v = float(np.var(np.asarray(y, float)))
    return mse(y, yhat, sample_weight) / v if v > 0 else mse(y, yhat, sample_weight)


def mae(y, yhat, sample_weight=None) -> float:
    """Mean absolute error."""
    yhat = np.asarray(yhat, float)
    if not _finite(yhat):
        return math.inf
    r = np.abs(np.asarray(y, float) - yhat)
    if sample_weight is None:
        return float(np.mean(r))
    w = np.asarray(sample_weight, float)
    return float(np.sum(w * r) / np.sum(w))


def huber(y, yhat, sample_weight=None, delta: float | None = None) -> float:
    """Huber loss; ``delta`` defaults to 1.345 times the MAD of ``y`` (robust regression)."""
    yhat = np.asarray(yhat, float)
    if not _finite(yhat):
        return math.inf
    y = np.asarray(y, float)
    if delta is None:
        mad = np.median(np.abs(y - np.median(y))) * 1.4826
        delta = 1.345 * (mad if mad > 0 else (np.std(y) or 1.0))
    r = np.abs(y - yhat)
    q = np.where(r <= delta, 0.5 * r * r, delta * (r - 0.5 * delta))
    if sample_weight is None:
        return float(np.mean(q))
    w = np.asarray(sample_weight, float)
    return float(np.sum(w * q) / np.sum(w))


def r2(y, yhat, sample_weight=None) -> float:
    """Coefficient of determination :math:`R^2 = 1 - \\mathrm{SSE}/\\mathrm{SST}`."""
    yhat = np.asarray(yhat, float)
    if not _finite(yhat):
        return -math.inf
    y = np.asarray(y, float)
    if sample_weight is None:
        sse = np.sum((y - yhat) ** 2)
        sst = np.sum((y - y.mean()) ** 2)
    else:
        w = np.asarray(sample_weight, float)
        m = np.sum(w * y) / np.sum(w)
        sse = np.sum(w * (y - yhat) ** 2)
        sst = np.sum(w * (y - m) ** 2)
    return float(1.0 - sse / sst) if sst > 0 else (1.0 if sse == 0 else 0.0)


def max_error(y, yhat, sample_weight=None) -> float:
    """Largest absolute residual."""
    yhat = np.asarray(yhat, float)
    if not _finite(yhat):
        return math.inf
    return float(np.max(np.abs(np.asarray(y, float) - yhat)))


def log_loss(y, p, sample_weight=None, eps: float = 1e-12) -> float:
    """Binary cross-entropy of probabilities ``p`` for labels ``y`` in {0, 1}."""
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    if not _finite(p):
        return math.inf
    y = np.asarray(y, float)
    q = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    if sample_weight is None:
        return float(np.mean(q))
    w = np.asarray(sample_weight, float)
    return float(np.sum(w * q) / np.sum(w))


def misclassification(y, yhat, sample_weight=None) -> float:
    """Share of wrongly classified samples (labels compared directly)."""
    y = np.asarray(y)
    yhat = np.asarray(yhat)
    wrong = (y != yhat).astype(float)
    if sample_weight is None:
        return float(wrong.mean())
    w = np.asarray(sample_weight, float)
    return float(np.sum(w * wrong) / np.sum(w))


def balanced_error(y, yhat, sample_weight=None) -> float:
    """One minus the balanced accuracy (mean recall over the classes)."""
    y = np.asarray(y)
    yhat = np.asarray(yhat)
    recalls = [np.mean(yhat[y == c] == c) for c in np.unique(y)]
    return float(1.0 - np.mean(recalls))


LOSSES: dict[str, Callable] = {"mse": mse, "rmse": rmse, "nmse": nmse, "mae": mae, "huber": huber, "max_error": max_error}
"""Regression losses available by name."""


def get_loss(loss) -> Callable:
    """Resolve a loss given by name or as a callable ``loss(y, yhat, sample_weight)``."""
    if callable(loss):
        return loss
    try:
        return LOSSES[loss]
    except KeyError:
        raise ValueError(f"unknown loss {loss!r}; available: {sorted(LOSSES)}") from None


def per_case_errors(y, yhat) -> np.ndarray:
    """Absolute errors per sample (the cases of lexicase selection); inf if invalid."""
    yhat = np.asarray(yhat, float)
    e = np.abs(np.asarray(y, float) - yhat)
    e[~np.isfinite(e)] = np.inf
    return e


# ---------------------------------------------------------------------------
# complexity
# ---------------------------------------------------------------------------
_EXPLIKE = {"exp", "log", "sin", "cos", "tan", "tanh", "atan", "logistic", "gauss", "pow"}


def _recursive(expr: Expression) -> float:
    stack: list[float] = []
    for nd in reversed(expr.nodes):
        if nd.kind == CONST:
            stack.append(1.0)
        elif nd.kind == VAR:
            stack.append(2.0)
        else:
            name = nd.value.name
            args = [stack.pop() for _ in range(nd.value.arity)]
            if name in ("add", "sub", "max", "min"):
                c = sum(args)
            elif name in ("mul", "div", "aq"):
                c = math.prod(a + 1.0 for a in args)
            elif name == "square":
                c = args[0] ** 2
            elif name in ("sqrt", "cube"):
                c = args[0] ** 3
            elif name in _EXPLIKE:
                c = 2.0 ** min(args[0] if len(args) == 1 else sum(args), 1000.0)
            elif name in ("neg", "abs"):
                c = args[0]
            elif name == "inv":
                c = args[0] + 1.0
            else:
                c = sum(args) + 1.0
            stack.append(min(c, 1e300))
    return stack[-1]


COMPLEXITY_KINDS = ("size", "depth", "weighted", "recursive", "n_params", "n_variables")
"""Names accepted by :func:`complexity`."""


def complexity(expr: Expression, kind: str = "size") -> float:
    """Complexity :math:`C(f)` of an expression.

    Parameters
    ----------
    expr : Expression
    kind : {"size", "depth", "weighted", "recursive", "n_params", "n_variables"}
        * ``size`` -- number of nodes :math:`|f|`;
        * ``depth`` -- tree depth;
        * ``weighted`` -- sum of the node weights (``Primitive.complexity``,
          1 for leaves): nonlinear functions cost more;
        * ``recursive`` -- the measure of Kommenda et al. (2015): constant 1,
          variable 2, :math:`+,-` sum, :math:`\\times,\\div` product of
          :math:`(c_i+1)`, square :math:`c^2`, square root :math:`c^3`,
          :math:`\\sin,\\cos,\\tan,\\exp,\\log` :math:`2^{c}`;
        * ``n_params`` -- number of parameters; ``n_variables`` -- distinct inputs.
    """
    if kind == "size":
        return expr.size
    if kind == "depth":
        return expr.depth
    if kind == "weighted":
        return float(sum(nd.value.complexity if nd.kind == FUNC else 1.0 for nd in expr.nodes))
    if kind == "recursive":
        return float(_recursive(expr))
    if kind == "n_params":
        return expr.n_params
    if kind == "n_variables":
        return len(expr.variables)
    raise ValueError(f"unknown complexity kind {kind!r}; available: {COMPLEXITY_KINDS}")


# ---------------------------------------------------------------------------
# information criteria
# ---------------------------------------------------------------------------
def gaussian_loglik(rss: float, n: int) -> float:
    """Maximized Gaussian log-likelihood for residual sum of squares ``rss``."""
    if rss <= 0:
        rss = 1e-300
    return -0.5 * n * (math.log(2 * math.pi * rss / n) + 1.0)


def aic(rss: float, n: int, k: int) -> float:
    """Akaike information criterion :math:`2k - 2\\ln\\hat L` (Gaussian errors)."""
    return 2 * (k + 1) - 2 * gaussian_loglik(rss, n)


def aicc(rss: float, n: int, k: int) -> float:
    """AIC with the small-sample correction of Hurvich and Tsai."""
    kk = k + 1
    corr = 2 * kk * (kk + 1) / (n - kk - 1) if n - kk - 1 > 0 else math.inf
    return aic(rss, n, k) + corr


def bic(rss: float, n: int, k: int) -> float:
    """Bayesian information criterion :math:`k\\ln N - 2\\ln\\hat L` (Gaussian errors)."""
    return (k + 1) * math.log(n) - 2 * gaussian_loglik(rss, n)


def information_criterion(name: str, y, yhat, k: int) -> float:
    """``"aic"``, ``"aicc"`` or ``"bic"`` of a prediction with ``k`` parameters."""
    yhat = np.asarray(yhat, float)
    if not _finite(yhat):
        return math.inf
    rss = float(np.sum((np.asarray(y, float) - yhat) ** 2))
    n = len(yhat)
    return {"aic": aic, "aicc": aicc, "bic": bic}[name](rss, n, k)


def description_length(expr: Expression, y, yhat, n_symbols: int | None = None, precision: float | None = None) -> float:
    """Two-part description length (in nats) of data and model.

    :math:`L = -\\ln\\hat L + |f|\\ln n_s + \\tfrac{p}{2}\\ln N`: the negative
    Gaussian log-likelihood, the code of the tree structure over an alphabet of
    :math:`n_s` symbols, and the code of :math:`p` parameters at the precision
    allowed by :math:`N` samples. This is a simplified form of the minimum
    description length criterion that Bartlett, Desmond and Ferreira (2024) use
    to rank the functions of exhaustive symbolic regression; their criterion
    codes each parameter with its Fisher information.
    """
    yhat = np.asarray(yhat, float)
    if not _finite(yhat):
        return math.inf
    n = len(yhat)
    rss = float(np.sum((np.asarray(y, float) - yhat) ** 2))
    if n_symbols is None:
        n_symbols = max(2, len({nd.key()[:2] for nd in expr.nodes}))
    struct = expr.size * math.log(n_symbols)
    params = 0.5 * expr.n_params * math.log(n)
    return -gaussian_loglik(rss, n) + struct + params
