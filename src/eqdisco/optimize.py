"""Parameter estimation for symbolic models.

* :func:`linear_scaling` -- the closed-form intercept and slope of Keijzer (2003),
  which make the search insensitive to the scale and offset of the target;
* :func:`lstsq` -- (ridge-)regularized linear least squares for
  linear-in-parameters models;
* :func:`fit_parameters` -- nonlinear least squares (Levenberg--Marquardt or
  trust-region reflective) with the exact forward-mode Jacobian of the expression;
* :func:`jacobian_rank` and :func:`redundant_parameters` -- numerical rank of the
  Jacobian, which reveals over-parameterized expressions (Kronberger and de
  França, 2025).

Examples
--------
>>> import numpy as np
>>> from eqdisco.expr import Expression
>>> from eqdisco.optimize import fit_parameters
>>> rng = np.random.default_rng(0)
>>> X = rng.uniform(0, 2, size=(50, 1))
>>> y = 3.0 * np.exp(-0.7 * X[:, 0])
>>> e = Expression.from_string("1.0*exp(-1.0*x0)")
>>> res = fit_parameters(e, X, y)
>>> np.round(res.theta, 3)
array([ 3. , -0.7])
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .expr import Expression

__all__ = ["linear_scaling", "lstsq", "FitResult", "fit_parameters", "jacobian_rank", "redundant_parameters"]


def linear_scaling(f, y, sample_weight=None) -> tuple[float, float]:
    """Optimal intercept :math:`a` and slope :math:`b` of :math:`a + b f` in least squares.

    Returns ``(a, b)``; if :math:`f` is constant, :math:`b=0` and :math:`a=\\bar y`.
    Non-finite ``f`` gives ``(nan, nan)``.
    """
    f = np.asarray(f, float)
    y = np.asarray(y, float)
    if not np.all(np.isfinite(f)):
        return float("nan"), float("nan")
    if sample_weight is None:
        with np.errstate(over="ignore", invalid="ignore"):
            fm, ym = f.mean(), y.mean()
            df = f - fm
            var = float(np.dot(df, df))
            if not np.isfinite(var):
                return float("nan"), float("nan")
            if var <= 1e-12 * max(1.0, abs(fm)) ** 2 * len(f):
                return float(ym), 0.0
            b = float(np.dot(df, y - ym) / var)
        return float(ym - b * fm), b
    w = np.asarray(sample_weight, float)
    sw = w.sum()
    fm, ym = np.dot(w, f) / sw, np.dot(w, y) / sw
    df = f - fm
    var = float(np.dot(w * df, df))
    if var <= 1e-12:
        return float(ym), 0.0
    b = float(np.dot(w * df, y - ym) / var)
    return float(ym - b * fm), b


def lstsq(Phi, y, ridge: float = 0.0, intercept: bool = True, sample_weight=None) -> tuple[float, np.ndarray]:
    """Least-squares weights of a linear-in-parameters model.

    Solves :math:`\\min_{w_0,\\mathbf{w}}\\lVert \\mathbf{y}-w_0-\\boldsymbol\\Phi\\mathbf{w}\\rVert^2
    + \\lambda\\lVert\\mathbf{w}\\rVert^2` with ``ridge`` :math:`=\\lambda` (the intercept
    is not penalized). Returns ``(w0, w)``.
    """
    Phi = np.asarray(Phi, float)
    y = np.asarray(y, float)
    if Phi.ndim == 1:
        Phi = Phi[:, None]
    m = Phi.shape[1]
    if sample_weight is not None:
        sw = np.sqrt(np.asarray(sample_weight, float))
    else:
        sw = None
    if intercept:
        if sw is None:
            pm, ym = Phi.mean(0), y.mean()
        else:
            w = sw**2
            pm, ym = (w @ Phi) / w.sum(), (w @ y) / w.sum()
        A, b = Phi - pm, y - ym
    else:
        A, b = Phi, y
        pm, ym = np.zeros(m), 0.0
    if sw is not None:
        A, b = A * sw[:, None], b * sw
    if m == 0:
        return float(ym), np.zeros(0)
    if ridge > 0:
        A = np.vstack([A, np.sqrt(ridge) * np.eye(m)])
        b = np.concatenate([b, np.zeros(m)])
    w, *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(ym - pm @ w), w


@dataclass
class FitResult:
    """Result of :func:`fit_parameters`."""

    theta: np.ndarray
    cost: float
    success: bool
    n_iter: int
    expression: Expression


def fit_parameters(
    expr: Expression,
    X,
    y,
    theta0=None,
    method: str = "lm",
    max_iter: int = 100,
    sample_weight=None,
    restarts: int = 0,
    random_state=None,
    bounds=None,
) -> FitResult:
    """Nonlinear least-squares estimate of the parameters :math:`\\boldsymbol\\theta`.

    Minimizes :math:`\\sum_k (y_k - f(\\mathbf{x}_k;\\boldsymbol\\theta))^2` with
    :func:`scipy.optimize.least_squares` using the analytic Jacobian of
    :meth:`Expression.jacobian`.

    Parameters
    ----------
    expr : Expression
    X, y : array-like
    theta0 : array-like, optional
        Start values (default: the stored parameters).
    method : {"lm", "trf"}
        Levenberg--Marquardt (default) or trust-region reflective (needed with bounds).
    max_iter : int
        Maximum number of function evaluations per start, as a multiple of the
        number of parameters (``max_nfev = max_iter * (p + 1)``).
    restarts : int
        Additional random starts around ``theta0``; the best solution is kept.
    bounds : tuple of arrays, optional
        Box constraints on the parameters (requires ``method="trf"``).

    Returns
    -------
    FitResult
        The parameters, the final cost (half the residual sum of squares), a
        success flag, the number of evaluations and the updated expression.
        If the optimizer fails, the start values are returned with
        ``success=False``.
    """
    from scipy.optimize import least_squares

    X = np.asarray(X, float)
    y = np.asarray(y, float)
    p = expr.n_params
    t0 = expr.theta if theta0 is None else np.asarray(theta0, float)
    if p == 0:
        yhat = expr.evaluate(X)
        c = 0.5 * float(np.sum((y - yhat) ** 2)) if np.all(np.isfinite(yhat)) else np.inf
        return FitResult(t0, c, True, 0, expr)
    sw = None if sample_weight is None else np.sqrt(np.asarray(sample_weight, float))

    def resid(t):
        r = expr.evaluate(X, t) - y
        r = np.where(np.isfinite(r), r, 1e100)
        return r if sw is None else r * sw

    def jac(t):
        _, J = expr.jacobian(X, t)
        J = np.where(np.isfinite(J), J, 0.0)
        return J if sw is None else J * sw[:, None]

    def run(start):
        try:
            if method == "lm" and len(y) < p:
                m = "trf"
            else:
                m = method
            kw = {"method": m, "jac": jac, "max_nfev": max_iter * (p + 1)}
            if bounds is not None:
                kw["bounds"] = bounds
                kw["method"] = "trf"
            r = least_squares(resid, start, **kw)
            return r.x, float(r.cost), bool(r.success), int(r.nfev)
        except Exception:
            rr = resid(start)
            return start, 0.5 * float(np.dot(rr, rr)), False, 0

    r0 = resid(t0)
    best = (t0, 0.5 * float(np.dot(r0, r0)), False, 0)
    cand = run(t0)
    if np.isfinite(cand[1]) and cand[1] <= best[1]:
        best = cand
    if restarts:
        rng = np.random.default_rng(random_state)
        for _ in range(restarts):
            start = t0 * rng.lognormal(0, 0.7, size=p) * rng.choice([-1, 1], size=p, p=[0.2, 0.8]) + rng.normal(0, 0.1, size=p)
            cand = run(start)
            if np.isfinite(cand[1]) and cand[1] < best[1]:
                best = cand
    theta, cost, ok, nfev = best
    return FitResult(np.asarray(theta, float), cost, ok, nfev, expr.with_theta(theta))


def jacobian_rank(expr: Expression, X, theta=None, rtol: float = 1e-8) -> int:
    """Numerical rank of the Jacobian :math:`\\partial f/\\partial\\boldsymbol\\theta` on ``X``.

    A rank smaller than :math:`p` means that some parameters cannot be identified
    from the data (for example :math:`\\theta_1\\theta_2 x`).
    """
    if expr.n_params == 0:
        return 0
    _, J = expr.jacobian(X, theta)
    J = np.where(np.isfinite(J), J, 0.0)
    s = np.linalg.svd(J, compute_uv=False)
    if s.size == 0 or s[0] == 0:
        return 0
    return int(np.sum(s > rtol * s[0]))


def redundant_parameters(expr: Expression, X, theta=None, rtol: float = 1e-8) -> list[int]:
    """Indices of parameters that can be removed without reducing the Jacobian rank.

    Greedy elimination: a parameter is redundant if the remaining columns span the
    same space. The result is one possible set of redundant parameters.
    """
    if expr.n_params == 0:
        return []
    _, J = expr.jacobian(X, theta)
    J = np.where(np.isfinite(J), J, 0.0)
    full = np.linalg.matrix_rank(J, tol=None)
    keep = list(range(J.shape[1]))
    red = []
    for j in reversed(range(J.shape[1])):
        trial = [k for k in keep if k != j]
        if trial and np.linalg.matrix_rank(J[:, trial]) == full:
            keep = trial
            red.append(j)
        elif not trial and full == 0:
            red.append(j)
            keep = trial
    return sorted(red)
