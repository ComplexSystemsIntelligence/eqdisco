"""Variation operators on expressions.

Classical operators (Koza, 1992; Poli, Langdon and McPhee, 2008):

* :func:`subtree_crossover` -- swap random subtrees of two parents; internal nodes
  are chosen with probability 0.9 (Koza's bias against leaf crossover);
* :func:`subtree_mutation` -- replace a random subtree by a new random tree;
* :func:`point_mutation` -- replace nodes by others of the same arity;
* :func:`hoist_mutation` -- replace the tree by one of its subtrees (Kinnear, 1994),
  a strong bloat-reducing move; :func:`shrink_mutation` replaces a subtree by a
  terminal;
* :func:`insert_mutation` -- insert a new function above a subtree;
* :func:`constant_mutation` -- Gaussian perturbation of the parameters.

Semantic operator: :func:`semantic_crossover` is the semantic similarity-based
crossover of Uy et al. (2011): the swapped subtrees must behave similarly, but
not identically, on the training samples.

Every operator returns a new expression and leaves its parents unchanged; size
and depth limits are checked by the caller (:func:`within_limits`).
"""

from __future__ import annotations

import numpy as np

from .expr import CONST, FUNC, Expression, Node, PrimitiveSet
from .generate import grow

__all__ = [
    "choose_node",
    "within_limits",
    "subtree_crossover",
    "subtree_mutation",
    "point_mutation",
    "hoist_mutation",
    "shrink_mutation",
    "insert_mutation",
    "constant_mutation",
    "semantic_crossover",
]


def choose_node(expr: Expression, rng: np.random.Generator, p_internal: float = 0.9) -> int:
    """Index of a random node; an internal node with probability ``p_internal``."""
    n = expr.size
    if n == 1:
        return 0
    internal = [i for i, nd in enumerate(expr.nodes) if nd.arity > 0]
    if internal and rng.random() < p_internal:
        return int(internal[rng.integers(len(internal))])
    leaves = [i for i, nd in enumerate(expr.nodes) if nd.arity == 0]
    return int(leaves[rng.integers(len(leaves))])


def within_limits(expr: Expression, max_depth: int | None = None, max_size: int | None = None) -> bool:
    """True if the expression respects the depth and size limits."""
    if max_size is not None and expr.size > max_size:
        return False
    if max_depth is not None and expr.depth > max_depth:
        return False
    return True


def subtree_crossover(p1: Expression, p2: Expression, rng: np.random.Generator, p_internal: float = 0.9) -> Expression:
    """Child of ``p1`` with a random subtree replaced by a random subtree of ``p2``."""
    i = choose_node(p1, rng, p_internal)
    j = choose_node(p2, rng, p_internal)
    return p1.replace(i, p2.subtree(j))


def subtree_mutation(p: Expression, pset: PrimitiveSet, rng: np.random.Generator, max_depth: int = 4) -> Expression:
    """Replace a random subtree by a grown tree of depth at most ``max_depth``."""
    i = choose_node(p, rng, 0.5)
    return p.replace(i, grow(pset, int(rng.integers(0, max_depth + 1)), rng))


def point_mutation(p: Expression, pset: PrimitiveSet, rng: np.random.Generator, rate: float | None = None) -> Expression:
    """Replace every node with probability ``rate`` (default ``1/size``, at least one node)."""
    n = p.size
    rate = 1.0 / n if rate is None else rate
    mask = rng.random(n) < rate
    if not mask.any():
        mask[rng.integers(n)] = True
    nodes = list(p.nodes)
    for i in np.flatnonzero(mask):
        nd = nodes[i]
        if nd.kind == FUNC:
            try:
                nodes[i] = pset.random_function(rng, nd.arity)
            except ValueError:
                pass
        else:
            nodes[i] = pset.random_terminal(rng)
    return Expression(nodes, p.feature_names)


def hoist_mutation(p: Expression, rng: np.random.Generator) -> Expression:
    """Replace a random subtree by one of its own subtrees (Kinnear's hoist)."""
    i = choose_node(p, rng, 1.0)
    sub = p.subtree(i)
    j = choose_node(sub, rng, 0.5)
    return p.replace(i, sub.subtree(j))


def shrink_mutation(p: Expression, pset: PrimitiveSet, rng: np.random.Generator) -> Expression:
    """Replace a random internal subtree by a terminal."""
    internal = [i for i, nd in enumerate(p.nodes) if nd.arity > 0]
    if not internal:
        return p.copy()
    i = int(internal[rng.integers(len(internal))])
    return p.replace(i, [pset.random_terminal(rng)])


def insert_mutation(p: Expression, pset: PrimitiveSet, rng: np.random.Generator) -> Expression:
    """Insert a random function above a random subtree (the subtree becomes one argument)."""
    i = int(rng.integers(p.size))
    f = pset.random_function(rng)
    sub = p.subtree(i)
    args = [sub.nodes]
    for _ in range(f.arity - 1):
        args.append([pset.random_terminal(rng)])
    pos = int(rng.integers(f.arity))
    args[0], args[pos] = args[pos], args[0]
    new = [f]
    for a in args:
        new += a
    return p.replace(i, new)


def constant_mutation(p: Expression, rng: np.random.Generator, sigma: float = 0.1, rate: float = 1.0) -> Expression:
    """Multiply parameters by :math:`1+\\sigma\\epsilon` and add :math:`\\sigma\\epsilon'`, :math:`\\epsilon,\\epsilon'\\sim N(0,1)`."""
    nodes = list(p.nodes)
    changed = False
    for i, nd in enumerate(nodes):
        if nd.kind == CONST and not nd.fixed and rng.random() < rate:
            v = nd.value * (1.0 + sigma * rng.normal()) + sigma * rng.normal()
            nodes[i] = Node(CONST, float(v))
            changed = True
    if not changed:
        return p.copy()
    return Expression(nodes, p.feature_names)


def semantic_crossover(
    p1: Expression,
    p2: Expression,
    X,
    rng: np.random.Generator,
    lower: float = 1e-4,
    upper: float = 0.4,
    trials: int = 12,
    p_internal: float = 0.9,
) -> Expression:
    """Semantic similarity-based crossover (SSC) of Uy et al. (2011).

    Up to ``trials`` subtree pairs are drawn; the first pair whose semantic
    distance (mean absolute difference of their outputs on ``X``) lies in
    ``[lower, upper]`` is swapped. If none qualifies, the pair with the smallest
    positive distance is used.
    """
    X = np.asarray(X, float)
    best = None
    best_d = np.inf
    for _ in range(trials):
        i = choose_node(p1, rng, p_internal)
        j = choose_node(p2, rng, p_internal)
        a = p1.subtree(i).evaluate(X)
        b = p2.subtree(j).evaluate(X)
        d = float(np.mean(np.abs(a - b)))
        if not np.isfinite(d):
            continue
        if lower <= d <= upper:
            return p1.replace(i, p2.subtree(j))
        if lower <= d < best_d:
            best, best_d = (i, j), d
    if best is None:
        return subtree_crossover(p1, p2, rng, p_internal)
    return p1.replace(best[0], p2.subtree(best[1]))
