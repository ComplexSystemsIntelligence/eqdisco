"""Random expression generation.

* :func:`grow` and :func:`full` -- the two tree-creation methods of Koza (1992):
  *full* trees have every leaf at the maximum depth, *grow* trees may stop earlier;
* :func:`ramped_half_and_half` -- half grow, half full, over a range of depths,
  the standard initialization of genetic programming;
* :func:`ptc2` -- the probabilistic tree creation algorithm PTC2 of Luke (2000),
  which controls the *size* of the trees instead of their depth.

Examples
--------
>>> import numpy as np
>>> from eqdisco.expr import PrimitiveSet
>>> from eqdisco.generate import full, ramped_half_and_half
>>> pset = PrimitiveSet(n_features=2, functions=("add", "mul"))
>>> rng = np.random.default_rng(0)
>>> full(pset, 2, rng).depth
2
>>> len(ramped_half_and_half(pset, 10, rng, 1, 3))
10
"""

from __future__ import annotations

import numpy as np

from .expr import Expression, Node, PrimitiveSet

__all__ = ["grow", "full", "ramped_half_and_half", "ptc2", "random_expression"]


def _build(pset: PrimitiveSet, max_depth: int, rng: np.random.Generator, method: str, min_depth: int = 0) -> list[Node]:
    nodes: list[Node] = []
    n_f = len(pset.primitives)
    n_t = pset.n_features + 1
    p_term = n_t / (n_t + n_f)

    def rec(d):
        if d >= max_depth:
            nodes.append(pset.random_terminal(rng))
            return
        if method == "full" or d < min_depth or rng.random() >= p_term:
            f = pset.random_function(rng)
            nodes.append(f)
            for _ in range(f.arity):
                rec(d + 1)
        else:
            nodes.append(pset.random_terminal(rng))

    rec(0)
    return nodes


def grow(pset: PrimitiveSet, max_depth: int, rng: np.random.Generator, min_depth: int = 0) -> Expression:
    """Grow method: functions and terminals mixed until ``max_depth``."""
    return Expression(_build(pset, max_depth, rng, "grow", min_depth), pset.feature_names)


def full(pset: PrimitiveSet, depth: int, rng: np.random.Generator) -> Expression:
    """Full method: every leaf at depth ``depth``."""
    return Expression(_build(pset, depth, rng, "full"), pset.feature_names)


def ramped_half_and_half(
    pset: PrimitiveSet, n: int, rng: np.random.Generator, min_depth: int = 2, max_depth: int = 6, unique: bool = True, max_tries: int = 20
) -> list[Expression]:
    """``n`` expressions, half grow and half full, depths ramped over ``[min_depth, max_depth]``.

    With ``unique=True`` structural duplicates are regenerated (up to ``max_tries``
    times per individual), which increases the initial diversity.
    """
    out: list[Expression] = []
    seen = set()
    depths = list(range(min_depth, max_depth + 1))
    for i in range(n):
        d = depths[i % len(depths)]
        for _ in range(max_tries):
            e = full(pset, d, rng) if (i // len(depths)) % 2 else grow(pset, d, rng, min_depth=1 if d > 0 else 0)
            k = e.key()
            if not unique or k not in seen:
                break
        seen.add(e.key())
        out.append(e)
    return out


def ptc2(pset: PrimitiveSet, target_size: int, rng: np.random.Generator, max_depth: int = 17) -> Expression:
    """PTC2: a random tree with about ``target_size`` nodes (Luke, 2000).

    Open argument slots are expanded in random order with functions until the
    tree reaches the target size; the remaining slots are filled with terminals.
    """
    if target_size <= 1:
        return Expression([pset.random_terminal(rng)], pset.feature_names)
    # build as an explicit tree, then serialize to prefix
    root = {"n": pset.random_function(rng), "c": [], "d": 0}
    open_slots = [(root, i) for i in range(root["n"].arity)]
    size = 1 + len(open_slots)  # slots will become at least one node each
    while open_slots and size < target_size:
        k = int(rng.integers(len(open_slots)))
        parent, _ = open_slots.pop(k)
        if parent["d"] + 1 >= max_depth:
            child = {"n": pset.random_terminal(rng), "c": [], "d": parent["d"] + 1}
            parent["c"].append(child)
            continue
        f = pset.random_function(rng)
        child = {"n": f, "c": [], "d": parent["d"] + 1}
        parent["c"].append(child)
        open_slots += [(child, i) for i in range(f.arity)]
        size += f.arity
    for parent, _ in open_slots:
        parent["c"].append({"n": pset.random_terminal(rng), "c": [], "d": parent["d"] + 1})
    nodes: list[Node] = []

    def ser(t):
        nodes.append(t["n"])
        for c in t["c"]:
            ser(c)

    ser(root)
    return Expression(nodes, pset.feature_names)


def random_expression(pset: PrimitiveSet, rng: np.random.Generator, max_depth: int = 4, method: str = "grow") -> Expression:
    """Convenience wrapper: ``method`` is ``"grow"``, ``"full"`` or ``"ptc2"`` (then ``max_depth`` is the size)."""
    if method == "full":
        return full(pset, max_depth, rng)
    if method == "ptc2":
        return ptc2(pset, max_depth, rng)
    return grow(pset, max_depth, rng)
