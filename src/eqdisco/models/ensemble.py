"""Ensembles of symbolic models.

Bagging (Breiman, 1996) of a symbolic regressor gives a set of equations fitted
on bootstrap samples. Their mean is a more stable predictor, their spread an
estimate of model uncertainty, and the frequency of their building blocks tells
which parts of the structure the data support (:meth:`SymbolicEnsemble.structure_frequency`).
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone

from ._engine import check_Xy, feature_names_of

__all__ = ["SymbolicEnsemble"]


class SymbolicEnsemble(BaseEstimator, RegressorMixin):
    """Bootstrap ensemble of any eqdisco regressor.

    Parameters
    ----------
    estimator : estimator, optional
        A regressor with an ``equation_`` attribute after fitting (default
        :class:`~eqdisco.SymbolicRegressor` with a small budget).
    n_estimators : int, default=10
    max_samples : float, default=1.0
        Size of each bootstrap sample as a share of the data.
    aggregate : {"mean", "median"}
    random_state : int, optional

    Attributes
    ----------
    estimators_ : list
    equations_ : list of Equation
    """

    def __init__(self, estimator=None, n_estimators=10, max_samples=1.0, aggregate="median", random_state=None, feature_names=None):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.aggregate = aggregate
        self.random_state = random_state
        self.feature_names = feature_names

    def fit(self, X, y):
        from .gp import SymbolicRegressor

        names = feature_names_of(X, self.feature_names)
        X, y = check_Xy(X, y)
        self.feature_names_in_ = np.array(names)
        self.n_features_in_ = X.shape[1]
        base = self.estimator if self.estimator is not None else SymbolicRegressor(population_size=200, generations=20)
        rng = np.random.default_rng(self.random_state)
        n = len(X)
        m = max(2, int(round(self.max_samples * n)))
        self.estimators_ = []
        self.equations_ = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=m)
            est = clone(base)
            params = est.get_params()
            if "random_state" in params:
                est.set_params(random_state=int(rng.integers(2**31 - 1)))
            if "feature_names" in params:
                est.set_params(feature_names=names)
            est.fit(X[idx], y[idx])
            self.estimators_.append(est)
            self.equations_.append(est.equation_)
        return self

    def predict_all(self, X):
        """Predictions of every member, shape (n_estimators, N)."""
        X = check_Xy(X)
        return np.vstack([eq.predict(X) for eq in self.equations_])

    def predict(self, X):
        P = self.predict_all(X)
        return np.median(P, axis=0) if self.aggregate == "median" else P.mean(0)

    def predict_interval(self, X, coverage: float = 0.9):
        """Lower and upper quantiles of the member predictions (model uncertainty only)."""
        P = self.predict_all(X)
        a = (1 - coverage) / 2
        return np.quantile(P, a, axis=0), np.quantile(P, 1 - a, axis=0)

    def structure_frequency(self, min_support: float = 0.3, max_size: int = 9):
        """Building blocks shared by the members (:func:`eqdisco.analysis.building_blocks.frequent_building_blocks`)."""
        from ..analysis.building_blocks import frequent_building_blocks

        return frequent_building_blocks(self.equations_, min_support=min_support, max_size=max_size)

    def variable_frequency(self):
        """Share of members that use each variable."""
        import pandas as pd

        names = list(self.feature_names_in_)
        counts = {v: 0 for v in names}
        for eq in self.equations_:
            for v in eq.variables:
                counts[v] += 1
        return pd.Series({k: c / len(self.equations_) for k, c in counts.items()}, name="frequency").sort_values(ascending=False)
