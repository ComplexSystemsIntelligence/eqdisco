"""Identification of dynamic systems: input--output (NARX) and state-space (ODE) models.

Input--output models predict the output from its own past and from past inputs,

.. math:: y(t) = f\\bigl(y(t-1),\\dots,y(t-n_a),\\,u(t-n_k),\\dots,u(t-n_k-n_b+1)\\bigr),

the nonlinear autoregressive model with exogenous input (NARX; Leontaritis and
Billings, 1985). Any eqdisco regressor identifies :math:`f` from the lagged
regressors (:class:`NARXRegressor`); GP-OLS finds the order and the structure of
linear-in-parameters NARX models (Madár, Abonyi and Szeifert, 2005). A model must
be judged by its *free-run simulation*, in which its own predictions are fed
back, not only by its one-step-ahead prediction (Ljung, 1999).

State-space models are ordinary differential equations :math:`\\dot{\\mathbf{z}} =
\\mathbf{g}(\\mathbf{z})`. Their right-hand sides are found by regressing estimated
derivatives on the states: by sparse regression over a library (:class:`SINDy`;
Brunton, Proctor and Kutz, 2016) or by any symbolic regressor (:class:`SymbolicODE`).
:class:`ODEModel` holds the identified equations and simulates them.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from .equation import Equation, regression_metrics
from .expr import Expression
from .fitness import r2

__all__ = [
    "lagged_regressors",
    "NARXRegressor",
    "narx_order_scan",
    "derivative",
    "ODEModel",
    "SINDy",
    "SymbolicODE",
    "simulate_ode",
]


def _as2(a):
    a = np.asarray(a, float)
    return a.reshape(-1, 1) if a.ndim == 1 else a


def lagged_regressors(u, y, na: int = 2, nb: int = 2, nk: int = 1, input_names: Sequence[str] | None = None, output_name: str = "y"):
    """Regressor matrix of a NARX model.

    Parameters
    ----------
    u : array of shape (T,) or (T, m)
        Input sequence(s); ``None`` for an autonomous (NAR) model.
    y : array of shape (T,)
        Output sequence.
    na, nb, nk : int
        Output order, input order and input delay (:math:`n_k\\ge 0`).

    Returns
    -------
    Phi : ndarray of shape (T - t0, na + m * nb)
        Rows :math:`[y(t-1),\\dots,y(t-n_a),u(t-n_k),\\dots]` for :math:`t=t_0,\\dots,T-1`.
    target : ndarray of shape (T - t0,)
    names : list of str
        Column names such as ``"y(k-1)"`` and ``"u(k-2)"``.
    t0 : int
        Index of the first predicted sample.
    """
    y = np.asarray(y, float).ravel()
    T = len(y)
    U = None if u is None else _as2(u)
    m = 0 if U is None else U.shape[1]
    if input_names is None:
        input_names = ["u"] if m == 1 else [f"u{i + 1}" for i in range(m)]
    t0 = max(na, (nk + nb - 1) if m else 0, 1 if na == 0 and m == 0 else 0)
    cols, names = [], []
    for i in range(1, na + 1):
        cols.append(y[t0 - i : T - i])
        names.append(f"{output_name}(k-{i})")
    for j in range(m):
        for i in range(nk, nk + nb):
            cols.append(U[t0 - i : T - i, j] if i > 0 else U[t0:T, j])
            names.append(f"{input_names[j]}(k-{i})" if i > 0 else f"{input_names[j]}(k)")
    Phi = np.column_stack(cols) if cols else np.zeros((T - t0, 0))
    return Phi, y[t0:], names, t0


class NARXRegressor(BaseEstimator):
    """NARX model identified by any eqdisco regressor.

    Parameters
    ----------
    estimator : estimator, optional
        Regressor fitted on the lagged regressors (default
        :class:`~eqdisco.GPOLSRegressor`).
    na, nb, nk : int
        Output order, input order, input delay.
    input_names : list of str, optional
    output_name : str, default="y"

    Attributes
    ----------
    estimator_ : the fitted regressor
    equation_ : Equation
        :math:`y(k)` as a function of the lagged variables.
    regressor_names_ : list of str
    """

    def __init__(self, estimator=None, na=2, nb=2, nk=1, input_names=None, output_name="y"):
        self.estimator = estimator
        self.na = na
        self.nb = nb
        self.nk = nk
        self.input_names = input_names
        self.output_name = output_name

    def fit(self, u, y):
        from .models.mggp import GPOLSRegressor

        Phi, target, names, t0 = lagged_regressors(u, y, self.na, self.nb, self.nk, self.input_names, self.output_name)
        est = clone(self.estimator) if self.estimator is not None else GPOLSRegressor(generations=30, random_state=0)
        if "feature_names" in est.get_params():
            est.set_params(feature_names=names)
        est.fit(Phi, target)
        self.estimator_ = est
        self.equation_ = est.equation_
        self.regressor_names_ = names
        self.t0_ = t0
        return self

    def predict(self, u, y):
        """One-step-ahead prediction from measured outputs (first ``t0_`` samples are copied)."""
        Phi, _, _, t0 = lagged_regressors(u, y, self.na, self.nb, self.nk, self.input_names, self.output_name)
        out = np.asarray(y, float).copy()
        out[t0:] = self.equation_.predict(Phi)
        return out

    def simulate(self, u, y_init) -> np.ndarray:
        """Free-run simulation: predictions are fed back as past outputs.

        Parameters
        ----------
        u : array of shape (T,) or (T, m)
            Input sequence (``None`` for NAR models; then ``y_init`` sets the length
            via its own length and the simulation horizon equals ``len(y_init)``).
        y_init : array
            Initial outputs; its first ``t0_`` values are used.
        """
        y_init = np.asarray(y_init, float).ravel()
        U = None if u is None else _as2(u)
        T = len(y_init) if U is None else len(U)
        ys = np.zeros(T)
        t0 = self.t0_
        ys[:t0] = y_init[:t0]
        expr = self.equation_.expr
        for t in range(t0, T):
            row = [ys[t - i] for i in range(1, self.na + 1)]
            if U is not None:
                for j in range(U.shape[1]):
                    for i in range(self.nk, self.nk + self.nb):
                        row.append(U[t - i, j])
            v = expr.evaluate(np.array([row]))[0]
            ys[t] = v if np.isfinite(v) else np.nan
            if not np.isfinite(v):
                ys[t:] = np.nan
                break
        return ys

    def score(self, u, y, mode: str = "simulation") -> float:
        """:math:`R^2` of the free-run simulation (``mode="simulation"``) or of the one-step prediction."""
        y = np.asarray(y, float)
        yh = self.simulate(u, y) if mode == "simulation" else self.predict(u, y)
        t0 = self.t0_
        if not np.all(np.isfinite(yh[t0:])):
            return -np.inf
        return r2(y[t0:], yh[t0:])


def narx_order_scan(u, y, max_na: int = 4, max_nb: int = 4, nk: int = 1, degree: int = 2, criterion: str = "bic") -> pd.DataFrame:
    """Model order selection: FROLS on a polynomial NARX library for every :math:`(n_a, n_b)`.

    Returns a table with the orders, the number of selected terms, the
    one-step :math:`R^2` and the information criterion, sorted by the criterion.
    """
    from .fitness import bic as _bic
    from .models.sparse import library_matrix, polynomial_library
    from .ols import forward_ols

    rows = []
    for na in range(0, max_na + 1):
        for nb in range(0, max_nb + 1):
            if na + nb == 0:
                continue
            Phi, target, names, _ = lagged_regressors(u if nb else None, y, na, nb, nk)
            lib = polynomial_library(Phi.shape[1], degree, True, names)
            T = library_matrix(lib, Phi)
            res = forward_ols(T, target, criterion=criterion)
            k = len(res.order)
            yhat = res.intercept + T @ res.coef
            rss = float(np.sum((target - yhat) ** 2))
            rows.append(
                {
                    "na": na,
                    "nb": nb,
                    "n_terms": k,
                    "r2": r2(target, yhat),
                    "bic": _bic(rss, len(target), k),
                    "terms": ", ".join(lib[i].to_string(names) for i in res.order),
                }
            )
    df = pd.DataFrame(rows)
    df["order"] = df["na"] + df["nb"]
    return df.sort_values(["bic", "order"]).drop(columns="order").reset_index(drop=True)


# ---------------------------------------------------------------------------
# derivatives and ODE models
# ---------------------------------------------------------------------------
def derivative(x, t, method: str = "savgol", window: int | None = None, order: int = 3) -> np.ndarray:
    """Time derivative of sampled signals.

    Parameters
    ----------
    x : array of shape (T,) or (T, d)
    t : array of shape (T,) or float
        Sample times or the (constant) sampling period.
    method : {"savgol", "finite_difference", "spline"}
        Savitzky--Golay local polynomial fit (uniform sampling; robust to noise),
        second-order central differences, or the derivative of a smoothing spline
        (:func:`scipy.interpolate.make_smoothing_spline`, smoothing chosen by
        generalized cross-validation).
    window : int, optional
        Savitzky--Golay window (odd); default :math:`2\\max(\\text{order}, \\lfloor T/400\\rfloor)+1`.
    """
    X = _as2(x)
    T = len(X)
    tt = np.arange(T) * float(t) if np.isscalar(t) else np.asarray(t, float)
    out = np.empty_like(X)
    if method == "finite_difference":
        for j in range(X.shape[1]):
            out[:, j] = np.gradient(X[:, j], tt, edge_order=2)
    elif method == "savgol":
        from scipy.signal import savgol_filter

        dt = float(np.mean(np.diff(tt)))
        w = window or 2 * max(order, T // 400) + 1
        w = w + 1 if w % 2 == 0 else w
        w = min(w, T - (1 - T % 2))
        for j in range(X.shape[1]):
            out[:, j] = savgol_filter(X[:, j], w, order, deriv=1, delta=dt, mode="interp")
    elif method == "spline":
        from scipy.interpolate import make_smoothing_spline

        for j in range(X.shape[1]):
            s = make_smoothing_spline(tt, X[:, j])
            out[:, j] = s.derivative()(tt)
    else:
        raise ValueError(f"unknown method {method!r}")
    return out.ravel() if np.ndim(x) == 1 else out


def simulate_ode(rhs, z0, t, u=None, method: str = "LSODA", rtol: float = 1e-8, atol: float = 1e-10):
    """Integrate :math:`\\dot{\\mathbf z}=\\mathbf g(\\mathbf z[, u])` with :func:`scipy.integrate.solve_ivp`.

    ``rhs(z, u) -> dz`` (``u`` is ``None`` without input; with an input sequence
    sampled at ``t`` it is interpolated linearly). Returns an array (len(t), d);
    rows after a failure are NaN.
    """
    from scipy.integrate import solve_ivp

    t = np.asarray(t, float)
    U = None if u is None else _as2(u)

    def f(tau, z):
        uu = None if U is None else np.array([np.interp(tau, t, U[:, j]) for j in range(U.shape[1])])
        return rhs(z, uu)

    sol = solve_ivp(f, (t[0], t[-1]), np.asarray(z0, float), t_eval=t, method=method, rtol=rtol, atol=atol)
    out = np.full((len(t), len(z0)), np.nan)
    out[: sol.y.shape[1]] = sol.y.T
    return out


class ODEModel:
    """A system of identified ODEs :math:`\\dot z_i = g_i(\\mathbf z, \\mathbf u)`.

    Parameters
    ----------
    equations : list of Equation
        Right-hand side of each state equation; their variables are the states
        followed by the inputs.
    state_names, input_names : list of str
    """

    def __init__(self, equations: Sequence[Equation], state_names: Sequence[str], input_names: Sequence[str] = ()):
        self.equations = list(equations)
        self.state_names = list(state_names)
        self.input_names = list(input_names)

    def rhs(self, z, u=None):
        row = list(z) + ([] if u is None else list(u))
        X = np.array([row])
        return np.array([eq.expr.evaluate(X)[0] for eq in self.equations])

    def derivatives(self, Z, U=None) -> np.ndarray:
        Z = _as2(Z)
        X = Z if U is None else np.column_stack([Z, _as2(U)])
        return np.column_stack([eq.predict(X) for eq in self.equations])

    def simulate(self, z0, t, u=None, **kw) -> np.ndarray:
        """Trajectory from the initial state ``z0`` at times ``t``."""
        return simulate_ode(self.rhs, z0, t, u, **kw)

    def __str__(self):
        return "\n".join(f"d{s}/dt = {eq}" for s, eq in zip(self.state_names, self.equations, strict=True))

    def latex(self, digits: int = 3) -> list[str]:
        return [f"\\dot{{{s}}} = {eq.latex(digits)}" for s, eq in zip(self.state_names, self.equations, strict=True)]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"state": self.state_names, "equation": [str(e) for e in self.equations], "size": [e.complexity for e in self.equations]})


class SINDy(BaseEstimator):
    """Sparse identification of nonlinear dynamics (Brunton, Proctor and Kutz, 2016).

    Each derivative :math:`\\dot z_i` is regressed on a library
    :math:`\\Theta(\\mathbf Z)` of candidate terms by a sparse solver.

    Parameters
    ----------
    degree : int, default=2
        Degree of the polynomial library.
    functions : sequence of str, default=()
        Unary functions of the states added to the library.
    library : list, optional
        Explicit library (expressions or strings over the state and input names).
    method : {"stlsq", "frols", "lasso"}
    threshold : float, default=0.1
        STLSQ threshold (on coefficients scaled by the standard deviations of the
        term and of the derivative when ``normalize``; on raw coefficients otherwise).
    ridge : float, default=0.0
    normalize : bool, default=True
    derivative_method : {"finite_difference", "savgol", "spline"}
        Derivative estimate when ``t`` is given (finite differences, as in PySINDy;
        use ``"savgol"`` or ``"spline"`` for noisy data).
    window : int, optional
    feature_names : list of str, optional
        Names of the states (then of the inputs).

    Attributes
    ----------
    model_ : ODEModel
    equations_ : list of Equation
    coef_ : ndarray of shape (d, m)
    terms_ : list of Expression
    """

    def __init__(
        self,
        degree=2,
        functions=(),
        library=None,
        method="stlsq",
        threshold=0.1,
        ridge=0.0,
        normalize=True,
        derivative_method="finite_difference",
        window=None,
        feature_names=None,
    ):
        self.degree = degree
        self.functions = functions
        self.library = library
        self.method = method
        self.threshold = threshold
        self.ridge = ridge
        self.normalize = normalize
        self.derivative_method = derivative_method
        self.window = window
        self.feature_names = feature_names

    def fit(self, Z, t=None, dZ=None, U=None):
        """Fit from states ``Z`` (T, d) and times ``t`` or derivatives ``dZ``; ``U`` optional inputs."""
        from .models.sparse import library_matrix, make_library, stlsq
        from .ols import forward_ols
        from .optimize import lstsq

        Z = _as2(Z)
        d = Z.shape[1]
        if dZ is None:
            if t is None:
                raise ValueError("give the sample times t or the derivatives dZ")
            dZ = derivative(Z, t, self.derivative_method, self.window)
        dZ = _as2(dZ)
        X = Z if U is None else np.column_stack([Z, _as2(U)])
        n_in = X.shape[1] - d
        names = list(self.feature_names) if self.feature_names is not None else [f"z{i}" for i in range(d)] + [f"u{i}" for i in range(n_in)]
        if self.library is None:
            terms = make_library(X.shape[1], self.degree, self.functions, True, feature_names=names)
        else:
            terms = [t_ if isinstance(t_, Expression) else Expression.from_string(str(t_), feature_names=names, params=False) for t_ in self.library]
            for t_ in terms:
                t_.feature_names = names
        self.terms_ = terms
        Theta = library_matrix(terms, X)
        coef = np.zeros((d, len(terms)))
        inter = np.zeros(d)
        eqs = []
        for i in range(d):
            if self.method == "stlsq":
                w0, w = stlsq(Theta, dZ[:, i], self.threshold, self.ridge, normalize=self.normalize)
            elif self.method == "frols":
                res = forward_ols(Theta, dZ[:, i], criterion="bic")
                w0, w = res.intercept, res.coef
            elif self.method == "lasso":
                from sklearn.linear_model import LassoCV

                sc = Theta.std(0)
                sc = np.where(sc > 0, sc, 1.0)
                las = LassoCV(cv=5, max_iter=20000).fit(Theta / sc, dZ[:, i])
                sup = np.abs(las.coef_) > 1e-10
                w = np.zeros(len(terms))
                w0 = float(dZ[:, i].mean())
                if sup.any():
                    w0, w[sup] = lstsq(Theta[:, sup], dZ[:, i])
            else:
                raise ValueError(f"unknown method {self.method!r}")
            coef[i], inter[i] = w, w0
            S = np.flatnonzero(w)
            e = Expression.linear_combination([terms[k] for k in S], list(w[S]), w0 if abs(w0) > 1e-12 else None)
            eq = Equation(e, names, meta={"method": f"SINDy({self.method})", "state": names[i]})
            eq.metrics = regression_metrics(dZ[:, i], eq.predict(X), eq.n_params)
            eqs.append(eq)
        self.coef_, self.intercept_ = coef, inter
        self.equations_ = eqs
        self.model_ = ODEModel(eqs, names[:d], names[d:])
        self.n_states_ = d
        return self

    def predict(self, Z, U=None):
        """Derivatives predicted by the model."""
        return self.model_.derivatives(Z, U)

    def simulate(self, z0, t, u=None, **kw):
        return self.model_.simulate(z0, t, u, **kw)

    def score(self, Z, t=None, dZ=None, U=None):
        """Mean :math:`R^2` of the derivatives."""
        Z = _as2(Z)
        if dZ is None:
            dZ = derivative(Z, t, self.derivative_method, self.window)
        P = self.predict(Z, U)
        dZ = _as2(dZ)
        return float(np.mean([r2(dZ[:, i], P[:, i]) for i in range(dZ.shape[1])]))

    def __str__(self):  # pragma: no cover - cosmetic
        return str(self.model_) if hasattr(self, "model_") else super().__repr__()


class SymbolicODE(BaseEstimator):
    """ODE identification with any symbolic regressor, one state equation at a time.

    Parameters
    ----------
    estimator : estimator, optional
        Default :class:`~eqdisco.SymbolicRegressor` with a moderate budget.
    derivative_method, window : see :func:`derivative`
    feature_names : list of str, optional

    Attributes
    ----------
    model_ : ODEModel
    estimators_ : list
    """

    def __init__(self, estimator=None, derivative_method="finite_difference", window=None, feature_names=None):
        self.estimator = estimator
        self.derivative_method = derivative_method
        self.window = window
        self.feature_names = feature_names

    def fit(self, Z, t=None, dZ=None, U=None):
        from .models.gp import SymbolicRegressor

        Z = _as2(Z)
        d = Z.shape[1]
        if dZ is None:
            dZ = derivative(Z, t, self.derivative_method, self.window)
        dZ = _as2(dZ)
        X = Z if U is None else np.column_stack([Z, _as2(U)])
        names = list(self.feature_names) if self.feature_names is not None else [f"z{i}" for i in range(d)] + [f"u{i}" for i in range(X.shape[1] - d)]
        base = (
            self.estimator
            if self.estimator is not None
            else SymbolicRegressor(population_size=300, generations=30, optimize="lm", functions=("add", "sub", "mul", "div"))
        )
        self.estimators_ = []
        eqs = []
        for i in range(d):
            est = clone(base)
            if "feature_names" in est.get_params():
                est.set_params(feature_names=names)
            est.fit(X, dZ[:, i])
            self.estimators_.append(est)
            eqs.append(est.equation_)
        self.model_ = ODEModel(eqs, names[:d], names[d:])
        return self

    def predict(self, Z, U=None):
        return self.model_.derivatives(Z, U)

    def simulate(self, z0, t, u=None, **kw):
        return self.model_.simulate(z0, t, u, **kw)
