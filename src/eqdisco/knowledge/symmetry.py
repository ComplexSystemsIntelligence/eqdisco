"""Separability and symmetry tests on data and black-box models.

Physical laws are often separable or symmetric: :math:`f(x_1,x_2,x_3)=g(x_1)+h(x_2,x_3)`,
:math:`f` depends on :math:`x_1-x_2` only, or on :math:`x_1/x_2` only. Detecting
such properties first splits a hard discovery problem into easier ones; AI
Feynman (Udrescu and Tegmark, 2020) tests them on a neural-network surrogate of
the data. This module provides the tests for any callable ``f(X)`` -- a fitted
equation, any scikit-learn model, or the smooth surrogate of :func:`fit_surrogate`.

* :func:`separability` -- additive or multiplicative separability of two groups
  of variables, by the mixed-difference test
  :math:`f(a,b)+f(a',b')-f(a,b')-f(a',b)=0` (additive) or
  :math:`f(a,b)f(a',b')-f(a,b')f(a',b)=0` (multiplicative);
* :func:`interaction_matrix` -- the additive interaction of every pair of
  variables (0: no interaction);
* :func:`symmetry_tests` -- translational (:math:`x_i-x_j`) and scaling
  (:math:`x_i/x_j`) symmetries of every pair;
* :func:`suggest_structure` -- a short report of the properties found.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

__all__ = ["fit_surrogate", "separability", "interaction_matrix", "symmetry_tests", "suggest_structure"]


def fit_surrogate(X, y, hidden: tuple[int, ...] = (64, 64), random_state=0, max_iter: int = 3000):
    """Smooth neural-network surrogate of the data (standardized inputs and output).

    Returns a callable ``f(X)``. Smoothness matters: the tests compare function
    values at nearby points, which piecewise-constant models (trees) cannot support.
    """
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu, sd = y.mean(), y.std() or 1.0
    net = make_pipeline(
        StandardScaler(), MLPRegressor(hidden_layer_sizes=hidden, activation="tanh", solver="lbfgs", max_iter=max_iter, random_state=random_state, alpha=1e-5)
    )
    net.fit(X, (y - mu) / sd)

    def f(Z):
        return net.predict(np.asarray(Z, float)) * sd + mu

    f.model = net
    return f


def _call(f, X):
    if hasattr(f, "predict") and not callable(f):
        return f.predict(X)
    return np.asarray(f(X), float)


def separability(f: Callable, X, group_a: Sequence[int], kind: str = "additive", n_pairs: int = 500, random_state=0) -> float:
    """Relative violation of separability between ``group_a`` and the other variables.

    Pairs of samples :math:`(\\mathbf a,\\mathbf b)`, :math:`(\\mathbf a',\\mathbf b')`
    are drawn from ``X``; the mixed difference is compared with the spread of
    :math:`f`. Values near 0 indicate separability.
    """
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, float)
    A = list(group_a)
    i = rng.integers(len(X), size=n_pairs)
    k = rng.integers(len(X), size=n_pairs)
    P, Q = X[i], X[k]
    PQ, QP = P.copy(), Q.copy()
    PQ[:, A] = Q[:, A]  # a' with b
    QP[:, A] = P[:, A]  # a with b'
    f1, f2, f3, f4 = (_call(f, Z) for Z in (P, Q, PQ, QP))
    if kind == "additive":
        d = f1 + f2 - f3 - f4
        scale = np.std(np.concatenate([f1, f2])) or 1.0
    elif kind == "multiplicative":
        d = f1 * f2 - f3 * f4
        scale = np.std(np.concatenate([f1 * f2, f3 * f4])) or 1.0
    else:
        raise ValueError("kind must be 'additive' or 'multiplicative'")
    return float(np.sqrt(np.mean(d * d)) / scale)


def interaction_matrix(f: Callable, X, kind: str = "additive", n_pairs: int = 300, random_state=0) -> np.ndarray:
    """Pairwise interaction strength: separability of variable ``i`` from ``j`` with the others fixed.

    For each pair, samples differ only in :math:`x_i` and :math:`x_j`; the mixed
    difference of :math:`f` measures their interaction (the idea of Friedman's
    H-statistic, here as a finite mixed difference).
    """
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, float)
    n = X.shape[1]
    M = np.zeros((n, n))
    base = X[rng.integers(len(X), size=n_pairs)]
    scale = np.std(_call(f, base)) or 1.0
    for i in range(n):
        for j in range(i + 1, n):
            a1 = X[rng.integers(len(X), size=n_pairs), i]
            a2 = X[rng.integers(len(X), size=n_pairs), i]
            b1 = X[rng.integers(len(X), size=n_pairs), j]
            b2 = X[rng.integers(len(X), size=n_pairs), j]
            Z = [base.copy() for _ in range(4)]
            for Zk, (a, b) in zip(Z, [(a1, b1), (a2, b2), (a1, b2), (a2, b1)], strict=True):
                Zk[:, i] = a
                Zk[:, j] = b
            F = [_call(f, Zk) for Zk in Z]
            if kind == "additive":
                d = F[0] + F[1] - F[2] - F[3]
            else:
                d = F[0] * F[1] - F[2] * F[3]
                scale = np.std(F[0] * F[1]) or 1.0
            M[i, j] = M[j, i] = float(np.sqrt(np.mean(d * d)) / scale)
    return M


def symmetry_tests(f: Callable, X, feature_names: Sequence[str] | None = None, n: int = 500, random_state=0) -> pd.DataFrame:
    """Translational and scaling symmetries of every pair of variables.

    Translation: :math:`f(x_i+a, x_j+a)=f` (depends on :math:`x_i-x_j`); scaling:
    :math:`f(\\lambda x_i,\\lambda x_j)=f` (depends on :math:`x_i/x_j`). The shift
    :math:`a` is 10 % of the larger standard deviation of the two variables and
    :math:`\\lambda=1.1`. Returns the relative errors (small = symmetric).
    """
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, float)
    names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(X.shape[1])]
    P = X[rng.integers(len(X), size=n)]
    f0 = _call(f, P)
    scale = np.std(f0) or 1.0
    rows = []
    for i in range(X.shape[1]):
        for j in range(i + 1, X.shape[1]):
            a = 0.1 * max(X[:, i].std(), X[:, j].std())
            T = P.copy()
            T[:, i] += a
            T[:, j] += a
            S = P.copy()
            S[:, i] *= 1.1
            S[:, j] *= 1.1
            # reference change: shifting one variable only
            R = P.copy()
            R[:, i] += a
            ref = np.sqrt(np.mean((_call(f, R) - f0) ** 2)) / scale
            et = np.sqrt(np.mean((_call(f, T) - f0) ** 2)) / scale
            es = np.sqrt(np.mean((_call(f, S) - f0) ** 2)) / scale
            rows.append({"pair": f"{names[i]}, {names[j]}", "translation": et, "scaling": es, "reference": ref})
    return pd.DataFrame(rows)


def suggest_structure(f: Callable, X, feature_names: Sequence[str] | None = None, tol: float = 0.02) -> list[str]:
    """Plain-language list of the separabilities and symmetries detected (threshold ``tol``)."""
    X = np.asarray(X, float)
    names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(X.shape[1])]
    out = []
    n = X.shape[1]
    for j in range(n):
        if n < 2:
            break
        e_add = separability(f, X, [j], "additive")
        e_mul = separability(f, X, [j], "multiplicative")
        rest = ", ".join(nm for k, nm in enumerate(names) if k != j)
        if e_add < tol:
            out.append(f"additively separable: f = g({names[j]}) + h({rest})  [violation {e_add:.3g}]")
        elif e_mul < tol:
            out.append(f"multiplicatively separable: f = g({names[j]}) * h({rest})  [violation {e_mul:.3g}]")
    st = symmetry_tests(f, X, names)
    for _, r in st.iterrows():
        if r["translation"] < tol * max(1.0, 10 * r["reference"]) and r["translation"] < 0.5 * r["reference"]:
            a, b = r["pair"].split(", ")
            out.append(f"translational symmetry: f depends on {a} - {b}  [error {r['translation']:.3g}]")
        if r["scaling"] < tol and r["scaling"] < 0.5 * r["reference"]:
            a, b = r["pair"].split(", ")
            out.append(f"scaling symmetry: f depends on {a} / {b}  [error {r['scaling']:.3g}]")
    return out
