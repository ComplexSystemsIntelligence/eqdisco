"""Input validation helpers shared by the estimators."""

from __future__ import annotations

import numpy as np

__all__ = ["check_Xy", "feature_names_of"]


def feature_names_of(X, given=None, n=None):
    if given is not None:
        return [str(s) for s in given]
    if hasattr(X, "columns"):
        return [str(c) for c in X.columns]
    n = n if n is not None else np.asarray(X).shape[1]
    return [f"x{j}" for j in range(n)]


def check_Xy(X, y=None, ensure_min_samples: int = 2):
    """Convert ``X`` (array or DataFrame) and ``y`` to float arrays; check shapes and values."""
    if hasattr(X, "to_numpy"):
        X = X.to_numpy()
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite values")
    if y is None:
        return X
    if hasattr(y, "to_numpy"):
        y = y.to_numpy()
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1:
        raise ValueError("y must be 1-dimensional")
    if len(y) != len(X):
        raise ValueError(f"X and y have different numbers of samples ({len(X)} and {len(y)})")
    if len(y) < ensure_min_samples:
        raise ValueError(f"at least {ensure_min_samples} samples are needed")
    return X, y
