"""Parent and survivor selection.

* :func:`tournament` -- the best of ``k`` random individuals;
* :func:`double_tournament` -- a fitness tournament followed by a size tournament,
  the nonparametric parsimony pressure of Luke and Panait (2002);
* :func:`epsilon_lexicase` -- ε-lexicase selection with the median absolute
  deviation of each case as threshold (La Cava, Spector and Danai, 2016);
* :func:`nondominated_sort`, :func:`crowding_distance`, :func:`nsga2_survivors`
  -- the elitist multi-objective selection of NSGA-II (Deb et al., 2002), used with
  error and complexity (and age, for age–fitness Pareto optimization, Schmidt and
  Lipson, 2011).

Examples
--------
>>> import numpy as np
>>> from eqdisco.selection import nondominated_sort
>>> F = np.array([[1, 5], [2, 3], [3, 1], [3, 4], [4, 4]])
>>> [f.tolist() for f in nondominated_sort(F)]
[[0, 1, 2], [3], [4]]
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "tournament",
    "double_tournament",
    "epsilon_lexicase",
    "nondominated_sort",
    "crowding_distance",
    "nsga2_survivors",
    "crowded_tournament",
    "pareto_mask",
]


def tournament(fitness, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of ``n`` winners of tournaments of size ``k`` (smaller fitness wins)."""
    f = np.asarray(fitness, float)
    cand = rng.integers(0, len(f), size=(n, k))
    return cand[np.arange(n), np.argmin(f[cand], axis=1)]


def double_tournament(fitness, sizes, n: int, k: int, rng: np.random.Generator, d: float = 1.4) -> np.ndarray:
    """Double tournament: the smaller of two fitness-tournament winners wins with probability ``d/2``.

    ``d`` in :math:`[1, 2]`; ``d=1`` gives no parsimony pressure, ``d=2`` always
    prefers the smaller individual (Luke and Panait, 2002).
    """
    a = tournament(fitness, n, k, rng)
    b = tournament(fitness, n, k, rng)
    s = np.asarray(sizes)
    smaller = np.where(s[a] <= s[b], a, b)
    larger = np.where(s[a] <= s[b], b, a)
    return np.where(rng.random(n) < d / 2.0, smaller, larger)


def epsilon_lexicase(errors, n: int, rng: np.random.Generator, epsilon="mad") -> np.ndarray:
    """ε-lexicase selection.

    Parameters
    ----------
    errors : array of shape (P, N)
        Absolute error of every individual on every training case.
    n : int
        Number of selections.
    epsilon : "mad", float or array of shape (N,)
        Threshold per case; ``"mad"`` uses the median absolute deviation of the
        errors of the population on that case (semi-dynamic ε-lexicase).

    Each selection shuffles the cases and keeps, case by case, the individuals
    whose error is within ε of the best remaining error.
    """
    E = np.asarray(errors, float)
    P, N = E.shape
    E = np.where(np.isfinite(E), E, np.inf)
    if isinstance(epsilon, str):
        finite = np.where(np.isfinite(E), E, np.nan)
        med = np.nanmedian(finite, axis=0)
        eps = np.nanmedian(np.abs(finite - med), axis=0)
        eps = np.where(np.isfinite(eps), eps, 0.0)
    else:
        eps = np.broadcast_to(np.asarray(epsilon, float), (N,))
    out = np.empty(n, dtype=int)
    for s in range(n):
        pool = np.arange(P)
        for c in rng.permutation(N):
            col = E[pool, c]
            best = col.min()
            if not np.isfinite(best):
                continue
            pool = pool[col <= best + eps[c]]
            if len(pool) == 1:
                break
        out[s] = pool[rng.integers(len(pool))]
    return out


def pareto_mask(F) -> np.ndarray:
    """Boolean mask of the non-dominated rows of ``F`` (all objectives minimized)."""
    F = np.asarray(F, float)
    n = len(F)
    mask = np.ones(n, bool)
    for i in range(n):
        if not mask[i]:
            continue
        dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        if dom.any():
            mask[i] = False
    return mask


def nondominated_sort(F) -> list[np.ndarray]:
    """Fast non-dominated sorting: list of fronts (index arrays), best front first."""
    F = np.asarray(F, float)
    n = len(F)
    if n == 0:
        return []
    le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
    dominates = le & lt  # dominates[i, j]: i dominates j
    count = dominates.sum(axis=0)
    fronts = []
    current = np.flatnonzero(count == 0)
    while len(current):
        fronts.append(current)
        count = count - dominates[current].sum(axis=0)
        count[current] = -1
        current = np.flatnonzero(count == 0)
    return fronts


def crowding_distance(F) -> np.ndarray:
    """Crowding distance of the members of one front (boundary points get infinity)."""
    F = np.asarray(F, float)
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for j in range(m):
        o = np.argsort(F[:, j], kind="stable")
        rng_ = F[o[-1], j] - F[o[0], j]
        d[o[0]] = d[o[-1]] = np.inf
        if rng_ <= 0 or not np.isfinite(rng_):
            continue
        d[o[1:-1]] += (F[o[2:], j] - F[o[:-2], j]) / rng_
    return d


def nsga2_survivors(F, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Elitist NSGA-II environmental selection of ``n`` rows of ``F``.

    Returns the selected indices, their front ranks and crowding distances.
    """
    fronts = nondominated_sort(F)
    chosen, ranks, crowd = [], [], []
    F = np.asarray(F, float)
    for r, fr in enumerate(fronts):
        cd = crowding_distance(F[fr])
        if len(chosen) + len(fr) <= n:
            chosen += list(fr)
            ranks += [r] * len(fr)
            crowd += list(cd)
        else:
            k = n - len(chosen)
            o = np.argsort(-cd, kind="stable")[:k]
            chosen += list(fr[o])
            ranks += [r] * k
            crowd += list(cd[o])
            break
    return np.array(chosen, int), np.array(ranks, int), np.array(crowd, float)


def crowded_tournament(ranks, crowd, n: int, rng: np.random.Generator, k: int = 2) -> np.ndarray:
    """Binary (or ``k``-ary) tournament on (rank, -crowding) as in NSGA-II."""
    ranks = np.asarray(ranks, float)
    crowd = np.asarray(crowd, float)
    # rank transform of the crowding distance to (0, 1]: larger distance, larger value
    order = np.argsort(np.argsort(crowd, kind="stable"), kind="stable")
    cnorm = (order + 1) / max(len(crowd), 1)
    key = ranks + 0.5 * (1.0 - cnorm)  # the rank dominates, crowding breaks ties
    cand = rng.integers(0, len(ranks), size=(n, k))
    return cand[np.arange(n), np.argmin(key[cand], axis=1)]
