"""Orthogonal least squares and error reduction ratios.

For a linear-in-parameters model :math:`y = w_0 + \\sum_{i=1}^m w_i F_i(\\mathbf{x}) + e`,
orthogonal least squares (OLS) orthogonalizes the regressor columns
:math:`\\boldsymbol\\Phi=[\\boldsymbol\\phi_1,\\dots,\\boldsymbol\\phi_m]` into
:math:`\\mathbf{q}_1,\\dots,\\mathbf{q}_m` and measures how much of the output energy
each orthogonal direction explains, the *error reduction ratio*

.. math:: \\mathrm{ERR}_i = \\frac{g_i^2\\,\\mathbf{q}_i^{\\mathsf T}\\mathbf{q}_i}{\\mathbf{y}^{\\mathsf T}\\mathbf{y}},
   \\qquad g_i = \\frac{\\mathbf{q}_i^{\\mathsf T}\\mathbf{y}}{\\mathbf{q}_i^{\\mathsf T}\\mathbf{q}_i}

(Chen, Billings and Luo, 1989). With an intercept, :math:`\\mathbf{y}` and the
regressors are centered first, so that :math:`\\sum_i\\mathrm{ERR}_i=R^2`.
Madár, Abonyi and Szeifert (2005) use the ERR values to prune the terms of
genetic-programming models (GP-OLS); the forward selection :func:`forward_ols`
is the FROLS algorithm of the NARMAX literature (Billings, 2013).

Examples
--------
>>> import numpy as np
>>> from eqdisco.ols import ols_err
>>> rng = np.random.default_rng(1)
>>> Phi = rng.normal(size=(200, 3))
>>> y = 2 * Phi[:, 0] + 0.1 * Phi[:, 2] + 0.01 * rng.normal(size=200)
>>> res = ols_err(Phi, y)
>>> np.round(res.err, 3)
array([0.998, 0.   , 0.002])
>>> np.round(res.coef, 2) + 0.0
array([2. , 0. , 0.1])
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["OLSResult", "ols_err", "forward_ols"]


@dataclass
class OLSResult:
    """Result of :func:`ols_err` and :func:`forward_ols`.

    Attributes
    ----------
    err : ndarray of shape (m,)
        ERR of every regressor in the original column order (0 if not selected).
    coef : ndarray of shape (m,)
        Least-squares weights :math:`\\mathbf{w}` (0 if not selected).
    intercept : float
        :math:`w_0` (0 without intercept).
    order : list of int
        Columns in the order in which they were orthogonalized (selected).
    r2 : float
        Sum of the ERR values (the :math:`R^2` of the model when an intercept is used).
    history : list of float
        Cumulative ERR after each step (forward selection only).
    """

    err: np.ndarray
    coef: np.ndarray
    intercept: float
    order: list[int]
    r2: float
    history: list[float] = field(default_factory=list)
    criterion: list[float] = field(default_factory=list)

    @property
    def selected(self) -> list[int]:
        return sorted(self.order)


def _prep(Phi, y, intercept):
    Phi = np.asarray(Phi, float)
    if Phi.ndim == 1:
        Phi = Phi[:, None]
    y = np.asarray(y, float)
    if intercept:
        pm, ym = Phi.mean(0), y.mean()
        return Phi - pm, y - ym, pm, ym
    return Phi, y, np.zeros(Phi.shape[1]), 0.0


def _backsolve(A, g):
    k = len(g)
    w = np.zeros(k)
    for i in reversed(range(k)):
        w[i] = g[i] - A[i, i + 1 :] @ w[i + 1 :]
    return w


def ols_err(Phi, y, order=None, intercept: bool = True, tol: float = 1e-10) -> OLSResult:
    """ERR of every regressor, orthogonalized in a given order (modified Gram--Schmidt).

    Parameters
    ----------
    Phi : array-like of shape (N, m)
        Regressor matrix.
    y : array-like of shape (N,)
    order : sequence of int, optional
        Order of orthogonalization (default: column order). The ERR of a term
        depends on the order: it measures what the term adds to the terms before it.
    intercept : bool
        Center ``y`` and the regressors (the ERR values then sum to :math:`R^2`).
    tol : float
        Columns whose orthogonal part has relative energy below ``tol`` are
        treated as linearly dependent (ERR and weight 0).
    """
    P, yc, pm, ym = _prep(Phi, y, intercept)
    N, m = P.shape
    order = list(range(m)) if order is None else list(order)
    yy = float(yc @ yc)
    err = np.zeros(m)
    coef = np.zeros(m)
    Q: list[np.ndarray] = []
    used: list[int] = []
    A = np.zeros((m, m))
    g: list[float] = []
    for col in order:
        q = P[:, col].copy()
        norm0 = float(q @ q)
        for r, qr in enumerate(Q):
            a = float(qr @ q) / float(qr @ qr)
            A[r, len(Q)] = a
            q -= a * qr
        qq = float(q @ q)
        if norm0 == 0 or qq <= tol * norm0:
            continue
        A[len(Q), len(Q)] = 1.0
        gi = float(q @ yc) / qq
        Q.append(q)
        used.append(col)
        g.append(gi)
        err[col] = gi * gi * qq / yy if yy > 0 else 0.0
    k = len(used)
    if k:
        w = _backsolve(A[:k, :k], np.array(g))
        coef[used] = w
    w0 = float(ym - pm @ coef) if intercept else 0.0
    return OLSResult(err, coef, w0, used, float(err.sum()))


def forward_ols(
    Phi,
    y,
    max_terms: int | None = None,
    err_tol: float = 1e-4,
    criterion: str = "err",
    intercept: bool = True,
    forced: list[int] | None = None,
    tol: float = 1e-10,
) -> OLSResult:
    """Forward regression with orthogonal least squares (FROLS).

    At every step the candidate whose orthogonal part explains the largest share of
    the remaining output energy (largest ERR) is added.

    Parameters
    ----------
    Phi, y : array-like
    max_terms : int, optional
        Upper limit of the number of selected terms.
    err_tol : float
        ``criterion="err"``: stop when the best remaining candidate adds less than
        ``err_tol`` (ERR is a share of the output energy).
    criterion : {"err", "bic", "aic"}
        Stopping rule: the ERR threshold, or the minimum of the Bayesian/Akaike
        information criterion along the selection path.
    forced : list of int, optional
        Columns that enter first, in this order.
    """
    from .fitness import aic, bic

    P, yc, pm, ym = _prep(Phi, y, intercept)
    N, m = P.shape
    max_terms = m if max_terms is None else min(max_terms, m)
    yy = float(yc @ yc)
    energy = np.einsum("ij,ij->j", P, P)
    W = P.copy()  # orthogonalized remaining candidates
    err = np.zeros(m)
    selected: list[int] = []
    Qs: list[np.ndarray] = []
    g: list[float] = []
    history: list[float] = []
    crit: list[float] = []
    cum = 0.0
    forced = list(forced or [])
    available = np.ones(m, bool)
    while len(selected) < max_terms:
        ww = np.einsum("ij,ij->j", W, W)
        valid = available & (ww > tol * np.maximum(energy, 1e-300))
        if not valid.any():
            break
        num = (W.T @ yc) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            cand_err = np.where(valid, num / (ww * yy) if yy > 0 else 0.0, -1.0)
        if forced:
            j = forced.pop(0)
            if not valid[j]:
                continue
        else:
            j = int(np.argmax(cand_err))
            if criterion == "err" and cand_err[j] < err_tol:
                break
        q = W[:, j].copy()
        qq = float(q @ q)
        gi = float(q @ yc) / qq
        err[j] = max(cand_err[j], 0.0)
        cum += err[j]
        selected.append(j)
        Qs.append(q)
        g.append(gi)
        history.append(cum)
        rss = max(yy * (1.0 - cum), 1e-300)
        k = len(selected)
        crit.append({"bic": bic, "aic": aic}.get(criterion, bic)(rss, N, k))
        available[j] = False
        # orthogonalize the remaining candidates against q
        proj = (q @ W) / qq
        W -= np.outer(q, proj)
    if criterion in ("bic", "aic") and crit:
        best = int(np.argmin(crit)) + 1
        for j in selected[best:]:
            err[j] = 0.0
        selected = selected[:best]
        history = history[:best]
    coef = np.zeros(m)
    if selected:
        sol = ols_err(np.asarray(Phi, float)[:, selected], y, intercept=intercept, tol=tol)
        coef[selected] = sol.coef
        w0 = sol.intercept
    else:
        w0 = float(ym)
    return OLSResult(err, coef, w0 if intercept else 0.0, selected, float(err.sum()), history, crit)
