"""Deterministic equation discovery by sparse regression over a library of terms.

When the unknown model is (close to) a sparse linear combination of candidate
terms, the search can be replaced by regression:

* :func:`polynomial_library`, :func:`function_library`, :func:`hinge_library` and
  :func:`make_library` build candidate terms as expressions;
* :func:`stlsq` -- sequentially thresholded least squares, the sparse solver of
  SINDy (Brunton, Proctor and Kutz, 2016);
* :class:`SparseRegressor` -- STLSQ, the Lasso, orthogonal-least-squares forward
  regression (FROLS; Billings, 2013) or exhaustive best-subset search over a
  library;
* :class:`FFXRegressor` -- Fast Function Extraction (McConaghy, 2011): a large set
  of univariate, hinge and interaction bases, the pathwise elastic net, and the
  non-dominated set of models over the number of bases.

The sparse identification of dynamics (SINDy) uses the same machinery in
:mod:`eqdisco.dynamics`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from ..equation import Equation, regression_metrics
from ..expr import Expression
from ..ols import forward_ols
from ..optimize import lstsq
from ._engine import check_Xy, feature_names_of

__all__ = [
    "polynomial_library",
    "function_library",
    "hinge_library",
    "make_library",
    "library_matrix",
    "stlsq",
    "SparseRegressor",
    "FFXRegressor",
]


# ---------------------------------------------------------------------------
# libraries
# ---------------------------------------------------------------------------
def _mono(powers: Sequence[int], names) -> Expression:
    factors = []
    for j, p in enumerate(powers):
        if p == 0:
            continue
        v = Expression.var(j)
        if p == 1:
            factors.append(v)
        elif p == 2:
            factors.append(Expression.apply("square", v))
        elif p == 3:
            factors.append(Expression.apply("cube", v))
        else:
            factors.append(Expression.apply("pow", v, Expression.const(p, fixed=True)))
    out = factors[0]
    for f in factors[1:]:
        out = Expression.apply("mul", out, f)
    out.feature_names = names
    return out


def polynomial_library(n_features: int, degree: int = 2, interactions: bool = True, feature_names=None) -> list[Expression]:
    """All monomials of total degree 1..``degree`` (without the constant)."""
    terms = []
    for d in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(n_features), d):
            powers = [combo.count(j) for j in range(n_features)]
            if not interactions and sum(1 for p in powers if p) > 1:
                continue
            terms.append(_mono(powers, feature_names))
    return terms


def function_library(n_features: int, functions: Sequence[str] = ("sin", "cos", "exp", "log"), feature_names=None) -> list[Expression]:
    """Unary functions applied to every variable: :math:`g(x_j)`."""
    out = []
    for f in functions:
        for j in range(n_features):
            e = Expression.apply(f, Expression.var(j))
            e.feature_names = feature_names
            out.append(e)
    return out


def hinge_library(X, n_knots: int = 3, feature_names=None) -> list[Expression]:
    """Hinge functions :math:`\\max(0, x_j-t)` and :math:`\\max(0, t-x_j)` at quantile knots."""
    X = np.asarray(X, float)
    out = []
    qs = np.linspace(0, 1, n_knots + 2)[1:-1]
    for j in range(X.shape[1]):
        for t in np.unique(np.quantile(X[:, j], qs)):
            zero = Expression.const(0.0, fixed=True)
            k = Expression.const(float(t), fixed=True)
            a = Expression.apply("max", zero, Expression.apply("sub", Expression.var(j), k))
            b = Expression.apply("max", Expression.const(0.0, fixed=True), Expression.apply("sub", Expression.const(float(t), fixed=True), Expression.var(j)))
            a.feature_names = b.feature_names = feature_names
            out += [a, b]
    return out


def make_library(
    n_features: int, degree: int = 2, functions: Sequence[str] = (), interactions: bool = True, X=None, n_knots: int = 0, feature_names=None
) -> list[Expression]:
    """Polynomial terms, unary functions of the variables and (optionally) hinges."""
    lib = polynomial_library(n_features, degree, interactions, feature_names)
    if functions:
        lib += function_library(n_features, functions, feature_names)
    if n_knots and X is not None:
        lib += hinge_library(X, n_knots, feature_names)
    return lib


def library_matrix(terms: Sequence[Expression], X) -> np.ndarray:
    """Regressor matrix :math:`\\Theta(\\mathbf{X})`: one column per term."""
    X = np.asarray(X, float)
    return np.column_stack([t.evaluate(X) for t in terms]) if terms else np.zeros((len(X), 0))


# ---------------------------------------------------------------------------
# solvers
# ---------------------------------------------------------------------------
def stlsq(Theta, y, threshold: float = 0.1, ridge: float = 0.0, max_iter: int = 20, normalize: bool = True, intercept: bool = True) -> tuple[float, np.ndarray]:
    """Sequentially thresholded least squares (Brunton, Proctor and Kutz, 2016).

    Least squares, then repeatedly: set the coefficients with
    :math:`|\\xi_i|<\\lambda` to zero and refit on the remaining terms, until the
    support does not change. With ``normalize=True`` the threshold applies to the
    coefficients of the columns scaled to unit standard deviation (i.e. it is
    relative to the scale of each term). Returns ``(intercept, coef)``.
    """
    Theta = np.asarray(Theta, float)
    y = np.asarray(y, float)
    m = Theta.shape[1]
    scale = Theta.std(0) if normalize else np.ones(m)
    scale = np.where(scale > 1e-12, scale, 1.0)
    T = Theta / scale
    ysd = y.std() if normalize and y.std() > 0 else 1.0
    active = np.ones(m, bool)
    w0, w = lstsq(T, y, ridge, intercept)
    for _ in range(max_iter):
        small = np.abs(w) / ysd < threshold
        new_active = active & ~small
        if new_active.sum() == active.sum():
            break
        active = new_active
        w = np.zeros(m)
        if active.any():
            w0a, wa = lstsq(T[:, active], y, ridge, intercept)
            w[active] = wa
            w0 = w0a
        else:
            w0 = float(y.mean()) if intercept else 0.0
            break
    w[~active] = 0.0
    return float(w0), w / scale


def _best_subset(Theta, y, max_terms):
    m = Theta.shape[1]
    best = (math.inf, ())
    from ..fitness import bic

    n = len(y)
    for k in range(1, max_terms + 1):
        for S in itertools.combinations(range(m), k):
            w0, w = lstsq(Theta[:, S], y)
            rss = float(np.sum((y - w0 - Theta[:, S] @ w) ** 2))
            b = bic(rss, n, k)
            if b < best[0]:
                best = (b, S)
    return best[1]


class SparseRegressor(BaseEstimator, RegressorMixin):
    """Sparse regression over a library of candidate terms.

    Parameters
    ----------
    library : list of Expression or str, optional
        Candidate terms; by default :func:`make_library` with ``degree`` and
        ``functions``.
    degree : int, default=2
    functions : sequence of str, default=()
    interactions : bool, default=True
    method : {"stlsq", "lasso", "frols", "best_subset"}
        * ``stlsq`` -- thresholded least squares with ``threshold``;
        * ``lasso`` -- :class:`sklearn.linear_model.LassoCV` and refit of the support;
        * ``frols`` -- forward orthogonal least squares, stopped by ``criterion``;
        * ``best_subset`` -- all subsets of up to ``max_terms`` terms, minimum BIC.
    threshold : float, default=0.05
    ridge : float, default=0.0
    max_terms : int, optional
    criterion : {"bic", "aic", "err"}, default="bic"
        Stopping rule of ``frols``.

    Attributes
    ----------
    equation_ : Equation
    terms_ : list of Expression
        The library.
    coef_, intercept_ : ndarray, float
    support_ : ndarray of bool
    """

    def __init__(
        self,
        library=None,
        degree=2,
        functions=(),
        interactions=True,
        method="stlsq",
        threshold=0.05,
        ridge=0.0,
        max_terms=None,
        criterion="bic",
        err_tol=1e-4,
        feature_names=None,
    ):
        self.library = library
        self.degree = degree
        self.functions = functions
        self.interactions = interactions
        self.method = method
        self.threshold = threshold
        self.ridge = ridge
        self.max_terms = max_terms
        self.criterion = criterion
        self.err_tol = err_tol
        self.feature_names = feature_names

    def _terms(self, X, names):
        if self.library is None:
            return make_library(X.shape[1], self.degree, self.functions, self.interactions, feature_names=names)
        out = []
        for t in self.library:
            e = t.expr if isinstance(t, Equation) else (t if isinstance(t, Expression) else Expression.from_string(str(t), feature_names=names, params=False))
            out.append(Expression(e.nodes, names))
        return out

    def fit(self, X, y):
        names = feature_names_of(X, self.feature_names)
        X, y = check_Xy(X, y)
        y = y.astype(float)
        self.feature_names_in_ = np.array(names)
        self.n_features_in_ = X.shape[1]
        self.terms_ = self._terms(X, names)
        Theta = library_matrix(self.terms_, X)
        ok = np.all(np.isfinite(Theta), axis=0) & (Theta.std(0) > 1e-12)
        m = Theta.shape[1]
        coef = np.zeros(m)
        if self.method == "stlsq":
            w0, w = stlsq(Theta[:, ok], y, self.threshold, self.ridge)
            coef[ok] = w
        elif self.method == "lasso":
            from sklearn.linear_model import LassoCV

            T = Theta[:, ok]
            sc = T.std(0)
            las = LassoCV(cv=5, max_iter=20000).fit(T / sc, y)
            sup = np.abs(las.coef_) > 1e-10
            w = np.zeros(T.shape[1])
            if sup.any():
                w0, ws = lstsq(T[:, sup], y)
                w[sup] = ws
            else:
                w0 = float(y.mean())
            coef[ok] = w
        elif self.method == "frols":
            res = forward_ols(Theta[:, ok], y, max_terms=self.max_terms, criterion=self.criterion, err_tol=self.err_tol)
            coef[ok] = res.coef
            w0 = res.intercept
        elif self.method == "best_subset":
            idx = np.flatnonzero(ok)
            S = _best_subset(Theta[:, idx], y, self.max_terms or min(3, len(idx)))
            S = idx[list(S)]
            w0, ws = lstsq(Theta[:, S], y)
            coef[S] = ws
        else:
            raise ValueError(f"unknown method {self.method!r}")
        self.coef_ = coef
        self.intercept_ = float(w0)
        self.support_ = coef != 0
        self.equation_ = self._equation(X, y)
        return self

    def _equation(self, X, y):
        S = np.flatnonzero(self.support_)
        e = Expression.linear_combination([self.terms_[i] for i in S], list(self.coef_[S]), self.intercept_)
        eq = Equation(e, list(self.feature_names_in_), meta={"method": f"SparseRegressor({self.method})"})
        eq.metrics = regression_metrics(y, eq.predict(X), eq.n_params)
        return eq

    def predict(self, X):
        return self.equation_.predict(check_Xy(X))


class FFXRegressor(BaseEstimator, RegressorMixin):
    """Fast Function Extraction (FFX; McConaghy, 2011).

    Bases: :math:`x_j`, :math:`x_j^2`, :math:`\\sqrt{|x_j|}`, :math:`|x_j|`,
    :math:`\\ln|x_j|`, hinge functions at quantile knots and (optionally) the
    pairwise products of the univariate bases. The elastic-net regularization path
    (:func:`sklearn.linear_model.enet_path`, ``l1_ratio`` 0.95 as in FFX) produces
    models of growing size; the support of every point of the path is refitted by
    least squares and the non-dominated models (number of bases vs NMSE) form
    :attr:`pareto_front_`.

    Parameters
    ----------
    interactions : bool, default=True
    n_knots : int, default=3
        Knots per variable for the hinge bases (0: none).
    operators : sequence of str, default=("abs", "log", "sqrt")
    l1_ratio : float, default=0.95
    n_alphas : int, default=100
    max_bases : int, default=12
        Path points with more bases are ignored.
    model_selection : str, default="bic"
        Rule of :func:`eqdisco.analysis.pareto.select_model`.

    Attributes
    ----------
    equation_ : Equation
    pareto_front_ : list of Equation
    bases_ : list of Expression
    """

    def __init__(
        self,
        interactions=True,
        n_knots=3,
        operators=("abs", "log", "sqrt"),
        l1_ratio=0.95,
        n_alphas=100,
        max_bases=12,
        model_selection="bic",
        selection_tolerance=0.01,
        feature_names=None,
    ):
        self.interactions = interactions
        self.n_knots = n_knots
        self.operators = operators
        self.l1_ratio = l1_ratio
        self.n_alphas = n_alphas
        self.max_bases = max_bases
        self.model_selection = model_selection
        self.selection_tolerance = selection_tolerance
        self.feature_names = feature_names

    def _bases(self, X, names):
        n = X.shape[1]
        uni = []
        for j in range(n):
            v = Expression.var(j)
            uni.append(v)
            uni.append(Expression.apply("square", v))
            for op in self.operators:
                uni.append(Expression.apply(op, v))
        for e in uni:
            e.feature_names = names
        bases = list(uni)
        if self.n_knots:
            bases += hinge_library(X, self.n_knots, names)
        if self.interactions:
            simple = [e for e in uni if e.size <= 2]
            for a, b in itertools.combinations(simple, 2):
                if a.variables == b.variables:
                    continue
                e = Expression.apply("mul", a, b)
                e.feature_names = names
                bases.append(e)
        return bases

    def fit(self, X, y):
        from sklearn.linear_model import enet_path

        names = feature_names_of(X, self.feature_names)
        X, y = check_Xy(X, y)
        y = y.astype(float)
        self.feature_names_in_ = np.array(names)
        self.n_features_in_ = X.shape[1]
        bases = self._bases(X, names)
        B = library_matrix(bases, X)
        ok = np.all(np.isfinite(B), axis=0) & (B.std(0) > 1e-12)
        # drop numerically identical columns
        B, bases = B[:, ok], [b for b, k in zip(bases, ok, strict=True) if k]
        _, uniq = np.unique(np.round(B, 10), axis=1, return_index=True)
        uniq = np.sort(uniq)
        B, bases = B[:, uniq], [bases[i] for i in uniq]
        self.bases_ = bases
        mu, sd = B.mean(0), B.std(0)
        Bs = (B - mu) / sd
        yc = y - y.mean()
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                _, coefs, _ = enet_path(Bs, yc, l1_ratio=self.l1_ratio, alphas=self.n_alphas, eps=1e-4, max_iter=5000)
            except (TypeError, ValueError):  # scikit-learn < 1.9
                _, coefs, _ = enet_path(Bs, yc, l1_ratio=self.l1_ratio, n_alphas=self.n_alphas, eps=1e-4, max_iter=5000)
        seen = set()
        cands = []
        for k in range(coefs.shape[1]):
            S = tuple(np.flatnonzero(np.abs(coefs[:, k]) > 1e-12))
            if not S or S in seen or len(S) > self.max_bases:
                continue
            seen.add(S)
            w0, w = lstsq(B[:, S], y)
            e = Expression.linear_combination([bases[i] for i in S], list(w), w0)
            eq = Equation(e, names, meta={"method": "FFX", "n_bases": len(S)})
            eq.metrics = regression_metrics(y, eq.predict(X), eq.n_params)
            cands.append(eq)
        w0 = float(y.mean())
        const = Equation(Expression.const(w0), names, meta={"method": "FFX", "n_bases": 0})
        const.metrics = regression_metrics(y, const.predict(X), 1)
        cands.insert(0, const)
        from ..analysis.pareto import pareto_front_indices, select_model

        idx = pareto_front_indices([e.metrics["mse"] for e in cands], [e.meta["n_bases"] for e in cands])
        self.pareto_front_ = [cands[i] for i in idx]
        self.equation_ = select_model(self.pareto_front_, self.model_selection, X, y, tolerance=self.selection_tolerance)
        return self

    def predict(self, X):
        return self.equation_.predict(check_Xy(X))
