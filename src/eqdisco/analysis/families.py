"""Model families: grouping candidate equations by what they compute.

**New in eqdisco.** A search returns many equations that differ in form but
predict almost the same values -- rewritings of one model with extra terms, or
competing explanations of the data. Grouping them by their *predictions*
(semantics) rather than by their syntax reveals how many genuinely different
models the data support:

* :func:`semantic_distance_matrix` -- distances between the prediction vectors
  of the models (correlation distance or normalized RMS difference);
* :func:`model_families` -- average-linkage hierarchical clustering of the models,
  a representative (the simplest) per family, and a table of the families;
* :func:`family_map` -- two-dimensional embedding of the models by
  multidimensional scaling of the semantic distances, for plotting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..fitness import mse

__all__ = ["semantic_distance_matrix", "model_families", "family_map"]


def semantic_distance_matrix(equations, X, metric: str = "nrmse") -> np.ndarray:
    """Pairwise distances of the models' predictions on ``X``.

    ``metric="nrmse"``: RMS difference divided by the mean standard deviation of the
    two prediction vectors; ``"correlation"``: :math:`1-|\\rho|` (insensitive to
    scale and offset).
    """
    X = np.asarray(X, float)
    P = np.vstack([eq.predict(X) for eq in equations])
    P = np.where(np.isfinite(P), P, 0.0)
    m = len(P)
    D = np.zeros((m, m))
    sd = P.std(1)
    for i in range(m):
        for j in range(i + 1, m):
            if metric == "correlation":
                if sd[i] == 0 or sd[j] == 0:
                    d = 1.0
                else:
                    d = 1.0 - abs(float(np.corrcoef(P[i], P[j])[0, 1]))
            else:
                s = 0.5 * (sd[i] + sd[j]) or 1.0
                d = float(np.sqrt(np.mean((P[i] - P[j]) ** 2)) / s)
            D[i, j] = D[j, i] = d
    return D


def model_families(equations, X, y=None, threshold: float = 0.05, n_families: int | None = None, metric: str = "nrmse"):
    """Cluster equations into families of (nearly) equivalent models.

    Parameters
    ----------
    threshold : float
        Distance at which the dendrogram is cut (ignored if ``n_families``).
    n_families : int, optional

    Returns
    -------
    labels : ndarray of int
        Family of every equation (0 = family of the most accurate model... ordered
        by the error of their best member when ``y`` is given).
    table : pandas.DataFrame
        One row per family: size, representative (simplest member), its complexity,
        the best error in the family.
    linkage : ndarray
        The SciPy linkage matrix (for :func:`scipy.cluster.hierarchy.dendrogram`).
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    eqs = list(equations)
    D = semantic_distance_matrix(eqs, X, metric)
    if len(eqs) == 1:
        lab = np.array([0])
        Z = np.zeros((0, 4))
    else:
        Z = linkage(squareform(D, checks=False), method="average")
        lab = fcluster(Z, n_families, "maxclust") if n_families else fcluster(Z, threshold, "distance")
        lab = lab - 1
    err = np.array([mse(y, eq.predict(X)) for eq in eqs]) if y is not None else np.array([eq.metrics.get("mse", np.nan) for eq in eqs])
    fams = sorted(set(lab), key=lambda f: np.nanmin(np.where(lab == f, err, np.inf)))
    remap = {f: k for k, f in enumerate(fams)}
    lab = np.array([remap[f] for f in lab])
    rows = []
    for k in range(len(fams)):
        idx = np.flatnonzero(lab == k)
        rep = min(idx, key=lambda i: (eqs[i].complexity, err[i]))
        rows.append(
            {
                "family": k,
                "size": len(idx),
                "representative": str(eqs[rep]),
                "complexity": eqs[rep].complexity,
                "best_mse": float(np.nanmin(err[idx])),
                "rep_index": int(rep),
            }
        )
    return lab, pd.DataFrame(rows), Z


def family_map(equations, X, metric: str = "nrmse", random_state=0, max_iter: int = 300) -> np.ndarray:
    """2-D coordinates of the models: metric MDS (SMACOF) of the semantic distances.

    The iteration starts from classical scaling, so the map is deterministic;
    ``random_state`` is kept for backward compatibility and is not used.
    """
    D = semantic_distance_matrix(equations, X, metric)
    n = len(D)
    if n < 3:
        return np.column_stack([np.arange(n), np.zeros(n)]).astype(float)
    D = 0.5 * (D + D.T)
    # classical scaling (Torgerson) as the starting configuration
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (D**2) @ J
    vals, vecs = np.linalg.eigh(B)
    idx = np.argsort(vals)[::-1][:2]
    Z = vecs[:, idx] * np.sqrt(np.clip(vals[idx], 1e-12, None))
    # SMACOF iterations (Guttman transform) on the raw stress
    prev = np.inf
    for _ in range(max_iter):
        dist = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
        with np.errstate(divide="ignore", invalid="ignore"):
            R = np.where(dist > 1e-12, D / dist, 0.0)
        Bz = -R
        Bz[np.diag_indices(n)] = R.sum(1)
        Z = Bz @ Z / n
        stress = float(((dist - D)[np.triu_indices(n, 1)] ** 2).sum())
        if prev - stress < 1e-9 * max(prev, 1e-12):
            break
        prev = stress
    return Z
