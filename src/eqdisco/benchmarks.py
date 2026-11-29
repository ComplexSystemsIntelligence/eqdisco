"""Benchmarking of equation discovery methods.

:func:`run_benchmark` runs several estimators on several problems of
:mod:`eqdisco.datasets` over repeated seeds and records accuracy (train and test
:math:`R^2`), complexity, run time, and whether the ground truth was recovered.
Recovery follows the criterion of SRBench (La Cava et al., 2021): the found model
is a *symbolic solution* if its difference from the true model is a constant or
their ratio is a nonzero constant (:func:`is_symbolic_solution`).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone

from .datasets import get_problem
from .fitness import r2

__all__ = ["is_symbolic_solution", "run_benchmark", "summarize"]


def is_symbolic_solution(found, truth, feature_names=None, digits: int = 3, X=None, tol: float = 1e-6, affine: bool = False) -> bool:
    """True if ``found - truth`` is constant or ``found / truth`` is a nonzero constant.

    Parameters
    ----------
    found : Equation, SymPy expression or str
    truth : SymPy expression or str
    digits : int
        Floating constants of ``found`` are rounded to this many significant digits
        (and snapped to nearby simple rationals) before the symbolic test.
    X : array-like, optional
        If given, a numerical test on ``X`` is used when the symbolic one is
        inconclusive: the standard deviation of the difference (or of the ratio)
        relative to that of the true values must be below ``tol``.
    affine : bool, default=False
        Also accept ``found = a + b * truth`` (equivalence up to the linear
        scaling that eqdisco applies to every candidate), tested numerically on
        ``X`` (or on random points of [0.5, 2] when ``X`` is not given). This is
        a relaxation of the SRBench criterion and is reported as such.
    """
    import sympy as sp

    from .equation import Equation

    if isinstance(found, Equation):
        names = found.feature_names
        f = found.sympy()
        loc = {n: sp.Symbol(n, real=True) for n in (names or [])}
    else:
        names = feature_names
        loc = {n: sp.Symbol(n, real=True) for n in (names or [])}
        f = sp.sympify(found.replace("^", "**"), locals=loc) if isinstance(found, str) else found
    t = sp.sympify(truth.replace("^", "**"), locals=loc) if isinstance(truth, str) else truth
    f_orig = f
    f = f.xreplace({n: sp.nsimplify(float(f"{float(n):.{digits}g}"), rational=True, tolerance=10 ** (-digits)) for n in f.atoms(sp.Float)})
    if names and not _numerically_plausible(f, t, [sp.Symbol(n, real=True) for n in names], X):
        # sp.simplify can take minutes on large expressions; skip it when a cheap
        # numerical screen already shows that neither f - t nor f / t is constant
        return affine and _affine_match(found, f_orig, t, names, X, tol)
    try:
        d = sp.simplify(f - t)
        if d.free_symbols == set() and d.is_finite is not False:
            return True
        q = sp.simplify(f / t)
        if q.free_symbols == set() and q != 0 and q.is_finite is not False:
            return True
    except Exception:
        pass
    if affine and names and _affine_match(found, f_orig, t, names, X, tol):
        return True
    if X is not None and names:
        syms = [sp.Symbol(n, real=True) for n in names]
        try:
            ff = sp.lambdify(syms, f_orig, "numpy")
            tf = sp.lambdify(syms, t, "numpy")
        except Exception:
            return False
        X = np.asarray(X, float)
        try:
            with np.errstate(all="ignore"):
                a = found.predict(X) if isinstance(found, Equation) else np.asarray(ff(*X.T), float) * np.ones(len(X))
                b = np.asarray(tf(*X.T), float) * np.ones(len(X))
        except Exception:
            return False
        s = np.std(b) or 1.0
        if np.all(np.isfinite(a)) and np.std(a - b) / s < tol:
            return True
        with np.errstate(all="ignore"):
            r = a / b
        if np.all(np.isfinite(r)) and np.std(r) / (abs(np.mean(r)) or 1.0) < tol:
            return True
    return False


def _points(names, X, n: int = 200):
    if X is not None:
        X = np.asarray(X, float)
        return X[: max(n, 1)] if len(X) > n else X
    return np.random.default_rng(0).uniform(0.5, 2.0, (n, len(names)))


def _numerically_plausible(f, t, syms, X, loose: float = 1e-2) -> bool:
    """Cheap screen: is f - t or f / t nearly constant on sample points?"""
    import warnings

    import sympy as sp

    P = _points([s.name for s in syms], X)
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = np.asarray(sp.lambdify(syms, f, "numpy")(*P.T), float) * np.ones(len(P))
            b = np.asarray(sp.lambdify(syms, t, "numpy")(*P.T), float) * np.ones(len(P))
    except Exception:
        return True  # cannot screen: fall back to the symbolic test
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return True
    a, b = a[ok], b[ok]
    scale = np.std(b) or (abs(np.mean(b)) or 1.0)
    if np.std(a - b) / scale < loose:
        return True
    with np.errstate(all="ignore"):
        r = a / b
    r = r[np.isfinite(r)]
    return len(r) > 4 and np.std(r) / (abs(np.mean(r)) or 1.0) < loose


def _affine_match(found, f_orig, t, names, X, tol) -> bool:
    """found = a + b * truth on sample points (relaxed SRBench criterion)."""
    import sympy as sp

    from .equation import Equation

    syms = [sp.Symbol(n, real=True) for n in names]
    Xa = np.asarray(X, float) if X is not None else np.random.default_rng(0).uniform(0.5, 2.0, (200, len(names)))
    try:
        with np.errstate(all="ignore"):
            if isinstance(found, Equation):
                a = found.predict(Xa)
            else:
                a = np.asarray(sp.lambdify(syms, f_orig, "numpy")(*Xa.T), float) * np.ones(len(Xa))
            b = np.asarray(sp.lambdify(syms, t, "numpy")(*Xa.T), float) * np.ones(len(Xa))
    except Exception:
        return False
    if np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.std(b) > 0:
        A = np.column_stack([np.ones(len(b)), b])
        coef, *_ = np.linalg.lstsq(A, a, rcond=None)
        if abs(coef[1]) > 1e-12 and np.std(a - A @ coef) <= tol * np.std(a):
            return True
    return False


def run_benchmark(estimators: dict, problems, n_runs: int = 3, noise: float = 0.0, random_state: int = 0, verbose: bool = False) -> pd.DataFrame:
    """Run ``{name: estimator}`` on the named problems with ``n_runs`` seeds each.

    Returns one row per (method, problem, run) with ``r2_train``, ``r2_test``,
    ``size``, ``time``, ``solved`` and the equation.
    """
    rows = []
    for pname in problems:
        for run in range(n_runs):
            prob = get_problem(pname, noise=noise, random_state=random_state + run)
            for mname, est in estimators.items():
                e = clone(est)
                params = e.get_params()
                if "random_state" in params:
                    e.set_params(random_state=random_state + run)
                if "feature_names" in params:
                    e.set_params(feature_names=prob.feature_names)
                t0 = time.perf_counter()
                try:
                    e.fit(prob.X_train, prob.y_train)
                    eq = e.equation_
                    dt = time.perf_counter() - t0
                    row = {
                        "method": mname,
                        "problem": pname,
                        "run": run,
                        "r2_train": r2(prob.y_train, eq.predict(prob.X_train)),
                        "r2_test": r2(prob.y_test, eq.predict(prob.X_test)),
                        "size": eq.complexity,
                        "time": dt,
                        "solved": is_symbolic_solution(eq, prob.truth, X=prob.X_test),
                        "equation": str(eq),
                    }
                except Exception as exc:  # a failing method must not stop the benchmark
                    row = {
                        "method": mname,
                        "problem": pname,
                        "run": run,
                        "r2_train": np.nan,
                        "r2_test": np.nan,
                        "size": np.nan,
                        "time": time.perf_counter() - t0,
                        "solved": False,
                        "equation": f"error: {exc!r}",
                    }
                rows.append(row)
                if verbose:
                    print(f"{pname:18s} {mname:14s} run {run}  R2 test {row['r2_test']:.4f}  solved {row['solved']}")
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Per method: median test :math:`R^2`, median size, solution rate and median time."""
    g = results.groupby("method")
    return pd.DataFrame(
        {
            "median_r2_test": g["r2_test"].median(),
            "median_size": g["size"].median(),
            "solution_rate": g["solved"].mean(),
            "median_time": g["time"].median(),
        }
    ).sort_values("median_r2_test", ascending=False)
