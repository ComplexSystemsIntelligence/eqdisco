"""Building blocks: frequent subtrees, their co-occurrence, and variable interactions.

The schema theory of genetic programming explains the search by the propagation
of useful subtrees, *building blocks* (Poli, Langdon and McPhee, 2008). This
module makes them visible in a set of models -- a final population, a Pareto
archive or the models of repeated runs:

* :func:`subtree_counts` -- canonical subtrees and the number of models that
  contain them (support);
* :func:`frequent_building_blocks` -- the frequent ones, as a table;
* :func:`building_block_network` -- a networkx graph of building blocks linked by
  co-occurrence (lift);
* :func:`variable_interaction_network` -- variables linked when they appear
  together under a nonlinear function, weighted by frequency, in the spirit of the
  variable interaction networks of Kronberger et al. (2011);
* :func:`mine_library` -- the frequent blocks as expressions with free parameters,
  used by the library-learning genetic programming of eqdisco (**new in eqdisco**).

Subtrees are compared by structure: the values of parameters are ignored, so
``2.1*x0`` and ``-0.3*x0`` are the same block ``c*x0``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence

import networkx as nx
import numpy as np
import pandas as pd

from ..equation import Equation
from ..expr import CONST, FUNC, VAR, Expression, Node

__all__ = [
    "canonical_subtree",
    "subtree_counts",
    "frequent_building_blocks",
    "building_block_network",
    "variable_interaction_network",
    "mine_library",
]

_LINEAR = {"add", "sub", "neg"}


def _as_expr(m) -> Expression:
    if isinstance(m, Equation):
        return m.expr
    if isinstance(m, Expression):
        return m
    raise TypeError("expected Equation or Expression")


def canonical_subtree(expr: Expression, i: int = 0, names: Sequence[str] | None = None) -> str:
    """Canonical string of the subtree at ``i``: parameters become ``c``, commutative arguments are sorted."""
    nodes = expr.nodes
    names = names or expr.feature_names

    def rec(j):
        nd = nodes[j]
        if nd.kind == VAR:
            return (names[nd.value] if names and nd.value < len(names) else f"x{nd.value}"), j + 1
        if nd.kind == CONST:
            return (repr(nd.value) if nd.fixed else "c"), j + 1
        args = []
        k = j + 1
        for _ in range(nd.value.arity):
            s, k = rec(k)
            args.append(s)
        if nd.value.commutative:
            args.sort()
        return f"{nd.value.name}({','.join(args)})", k

    return rec(i)[0]


def _blocks(expr: Expression, min_size: int, max_size: int, names=None) -> set[str]:
    out = set()
    for i in range(expr.size):
        if expr.nodes[i].arity == 0:
            continue
        j = expr.subtree_end(i)
        if min_size <= j - i <= max_size:
            out.add(canonical_subtree(expr, i, names))
    return out


def subtree_counts(models: Iterable, min_size: int = 2, max_size: int = 9, names: Sequence[str] | None = None) -> Counter:
    """Number of models that contain each canonical subtree of ``min_size..max_size`` nodes."""
    c: Counter = Counter()
    for m in models:
        c.update(_blocks(_as_expr(m), min_size, max_size, names))
    return c


def frequent_building_blocks(models: Sequence, min_support: float = 0.1, min_size: int = 2, max_size: int = 9, names=None) -> pd.DataFrame:
    """Subtrees contained in at least ``min_support`` share of the models.

    Returns a table with the block, its size, absolute and relative support,
    sorted by support.
    """
    models = list(models)
    cnt = subtree_counts(models, min_size, max_size, names)
    n = len(models)
    rows = [{"block": b, "size": b.count("(") + b.count(",") + 1, "support": s, "rel_support": s / n} for b, s in cnt.items() if s / n >= min_support]
    df = pd.DataFrame(rows, columns=["block", "size", "support", "rel_support"])
    return df.sort_values(["support", "size"], ascending=[False, True]).reset_index(drop=True)


def building_block_network(models: Sequence, min_support: float = 0.1, min_lift: float = 1.0, min_size: int = 2, max_size: int = 9, names=None) -> nx.Graph:
    """Co-occurrence network of the frequent building blocks.

    Nodes carry ``support`` and ``size``; an edge links two blocks that occur in the
    same models more often than independence would predict (lift above ``min_lift``),
    with attributes ``count`` and ``lift``. Nested blocks (one contains the other)
    are not linked.
    """
    models = list(models)
    n = len(models)
    sets = [_blocks(_as_expr(m), min_size, max_size, names) for m in models]
    cnt = Counter(b for s in sets for b in s)
    freq = {b for b, s in cnt.items() if s / n >= min_support}
    G = nx.Graph()
    for b in freq:
        G.add_node(b, support=float(cnt[b] / n), size=int(b.count("(") + b.count(",") + 1))
    pair = Counter()
    for s in sets:
        fs = sorted(s & freq)
        for i in range(len(fs)):
            for j in range(i + 1, len(fs)):
                pair[(fs[i], fs[j])] += 1
    for (a, b), k in pair.items():
        if a in b or b in a:
            continue
        lift = (k / n) / ((cnt[a] / n) * (cnt[b] / n))
        if lift >= min_lift:
            G.add_edge(a, b, count=int(k), lift=float(lift))
    return G


def variable_interaction_network(models: Sequence, feature_names: Sequence[str] | None = None, weights: Sequence[float] | None = None) -> nx.Graph:
    """Variables linked by their joint occurrence inside nonlinear subtrees.

    For every function node that is not linear (not ``add``, ``sub``, ``neg``),
    all pairs of distinct variables below it interact. Node attribute
    ``frequency``: share of models that use the variable; edge attribute
    ``weight``: share of models in which the pair interacts (optionally weighted
    by ``weights``, e.g. the :math:`R^2` of each model).
    """
    models = list(models)
    if weights is None:
        weights = np.ones(len(models))
    weights = np.asarray(weights, float)
    total = weights.sum() or 1.0
    names = feature_names
    use = defaultdict(float)
    inter = defaultdict(float)
    for m, w in zip(models, weights, strict=True):
        e = _as_expr(m)
        names = names or e.feature_names
        vars_ = set(e.variables)
        for v in vars_:
            use[v] += w
        pairs = set()
        for i, nd in enumerate(e.nodes):
            if nd.kind != FUNC or nd.value.name in _LINEAR:
                continue
            if nd.value.name == "mul":
                # a product with a constant factor is linear
                kids = e.children(i)
                if any(e.subtree(k).variables == [] for k in kids):
                    continue
            vs = sorted({e.nodes[k].value for k in range(i, e.subtree_end(i)) if e.nodes[k].kind == VAR})
            for a in range(len(vs)):
                for b in range(a + 1, len(vs)):
                    pairs.add((vs[a], vs[b]))
        for p in pairs:
            inter[p] += w
    G = nx.Graph()
    for v, s in use.items():
        G.add_node(names[v] if names else f"x{v}", frequency=float(s / total))
    for (a, b), s in inter.items():
        na = names[a] if names else f"x{a}"
        nb = names[b] if names else f"x{b}"
        G.add_edge(na, nb, weight=float(s / total))
    return G


def mine_library(models: Sequence, max_blocks: int = 10, min_support: float = 0.15, min_size: int = 3, max_size: int = 9) -> list[Expression]:
    """Frequent building blocks as expressions with free parameters (library learning).

    Blocks are taken from the most frequent ones that contain at least one
    variable; within each block the parameters keep the values of one occurrence.
    The library is used by :class:`~eqdisco.models.SymbolicRegressor` with
    ``library_learning=True`` to insert useful subtrees into new offspring
    (**new in eqdisco**).
    """
    models = list(models)
    if not models:
        return []
    n = len(models)
    occurrences: dict[str, Expression] = {}
    cnt: Counter = Counter()
    for m in models:
        e = _as_expr(m)
        seen = set()
        for i in range(e.size):
            if e.nodes[i].arity == 0:
                continue
            j = e.subtree_end(i)
            if not (min_size <= j - i <= max_size):
                continue
            sub = e.subtree(i)
            if not sub.variables:
                continue
            key = canonical_subtree(e, i)
            if key in seen:
                continue
            seen.add(key)
            cnt[key] += 1
            occurrences.setdefault(key, sub)
    out = []
    for key, s in cnt.most_common():
        if s / n < min_support or len(out) >= max_blocks:
            break
        out.append(occurrences[key])
    return out


def _node_name(nd: Node) -> str:  # pragma: no cover - helper for debugging
    return nd.value.name if nd.kind == FUNC else str(nd.value)
