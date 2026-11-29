"""Symbolic expressions: primitives, prefix trees, evaluation and conversion.

An expression is stored as a *prefix* (Polish) sequence of :class:`Node` objects.
A node is a function (a :class:`Primitive` with arity :math:`\\ge 1`), a variable
(column index of :math:`\\mathbf{X}`) or a constant. Constants are numeric
parameters :math:`\\boldsymbol\\theta` unless they are marked ``fixed``.

The module provides vectorized evaluation, forward-mode differentiation with
respect to the parameters (the Jacobian used by Levenberg--Marquardt fitting),
interval evaluation (used by shape constraints and safety checks), conversion to
SymPy, strings and LaTeX, and parsing from strings or SymPy expressions.

Examples
--------
>>> import numpy as np
>>> from eqdisco.expr import Expression, PrimitiveSet
>>> pset = PrimitiveSet(n_features=2)
>>> e = Expression.from_string("2.5*x0 + sin(x1)", pset)
>>> e.size, e.depth, e.n_params
(6, 2, 1)
>>> X = np.array([[1.0, 0.0], [2.0, np.pi / 2]])
>>> np.round(e.evaluate(X), 6)
array([2.5, 6. ])
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

__all__ = [
    "FUNC",
    "VAR",
    "CONST",
    "Primitive",
    "PRIMITIVES",
    "DEFAULT_FUNCTIONS",
    "Node",
    "PrimitiveSet",
    "Expression",
    "register_primitive",
    "subtree_end",
    "check_safe_text",
]

FUNC, VAR, CONST = 0, 1, 2

_EPS_DIV = 1e-10
_EXP_CLIP = 100.0
_LOG_EPS = 1e-300


# ---------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Primitive:
    """A function node of an expression.

    Parameters
    ----------
    name : str
        Unique name, used in strings, JSON files and exporters.
    arity : int
        Number of arguments (1 or 2 for the built-in primitives).
    func : callable
        Vectorized NumPy implementation; must not raise for finite inputs.
    sympy : callable
        Builds the SymPy expression from SymPy arguments.
    deriv : callable, optional
        ``deriv(args, value) -> tuple`` of the partial derivatives with respect to
        each argument (arrays or scalars), used for the parameter Jacobian.
    interval : callable, optional
        ``interval(lo_args, hi_args) -> (lo, hi)``; elementwise bounds of the
        function over boxes, used by shape constraints.
    complexity : float
        Weight of the node in the weighted complexity measure.
    commutative : bool
        True for symmetric binary functions (add, mul, max, min).
    symbol : str, optional
        Infix operator used by the string printer (``"+"`` for add).
    """

    name: str
    arity: int
    func: Callable
    sympy: Callable
    deriv: Callable | None = None
    interval: Callable | None = None
    complexity: float = 1.0
    commutative: bool = False
    symbol: str | None = None
    precedence: int = 10

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Primitive({self.name!r}, arity={self.arity})"


def _sp():
    import sympy

    return sympy


# -- numpy implementations (protected) ---------------------------------------
def _pdiv(a, b):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        safe = np.abs(b) > _EPS_DIV
        return np.where(safe, np.divide(a, np.where(safe, b, 1.0)), 1.0)


def _pdiv_d(args, v):
    a, b = args
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        safe = np.abs(b) > _EPS_DIV
        bb = np.where(safe, b, 1.0)
        return (np.where(safe, 1.0 / bb, 0.0), np.where(safe, -a / (bb * bb), 0.0))


def _aq(a, b):
    return a / np.sqrt(1.0 + np.square(b))


def _aq_d(args, v):
    a, b = args
    s = 1.0 + np.square(b)
    return (1.0 / np.sqrt(s), -a * b / (s * np.sqrt(s)))


def _psqrt(a):
    return np.sqrt(np.abs(a))


def _psqrt_d(args, v):
    (a,) = args
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.where(v > 0, np.sign(a) / (2.0 * np.where(v > 0, v, 1.0)), 0.0),)


def _pexp(a):
    with np.errstate(over="ignore"):
        return np.exp(np.minimum(a, _EXP_CLIP))


def _pexp_d(args, v):
    (a,) = args
    return (np.where(np.asarray(a) < _EXP_CLIP, v, 0.0),)


def _plog(a):
    with np.errstate(divide="ignore", invalid="ignore"):
        aa = np.abs(a)
        return np.where(aa > _LOG_EPS, np.log(np.where(aa > _LOG_EPS, aa, 1.0)), 0.0)


def _plog_d(args, v):
    (a,) = args
    with np.errstate(divide="ignore", invalid="ignore"):
        aa = np.abs(a)
        return (np.where(aa > _LOG_EPS, 1.0 / np.where(aa > _LOG_EPS, a, 1.0), 0.0),)


def _pinv(a):
    return _pdiv(1.0, a)


def _pinv_d(args, v):
    (a,) = args
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        safe = np.abs(a) > _EPS_DIV
        aa = np.where(safe, a, 1.0)
        return (np.where(safe, -1.0 / (aa * aa), 0.0),)


def _ppow(a, b):
    """Power: exact for integer exponents (sign kept), :math:`|a|^b` otherwise; 0 where undefined."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        b = np.asarray(b, float)
        isint = np.round(b) == b
        base = np.where(isint, a, np.abs(a))
        zero = np.asarray(base) == 0
        out = np.power(np.where(zero, 1.0, base), b)
        out = np.where(zero, np.where(b > 0, 0.0, 0.0), out)
        return np.where(np.isfinite(out), np.clip(out, -1e300, 1e300), 0.0)


def _ppow_d(args, v):
    a, b = args
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        nz = np.asarray(a) != 0
        da = np.where(nz, b * v / np.where(nz, a, 1.0), 0.0)
        aa = np.abs(a)
        db = np.where(nz, v * np.log(np.where(nz, aa, 1.0)), 0.0)
        return (np.where(np.isfinite(da), da, 0.0), np.where(np.isfinite(db), db, 0.0))


def _sym_pow(a, b):
    sp = _sp()
    if getattr(b, "is_Integer", False):
        return a**b
    return sp.Abs(a) ** b


def _logistic(a):
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-np.clip(a, -500, 500)))


def _gauss(a):
    return np.exp(-np.square(a))


def _ptan(a):
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.tan(a)
        return np.clip(out, -1e12, 1e12)


# -- interval rules (elementwise on arrays of boxes) ---------------------------
_INF = np.inf


def _iv(x):
    return np.asarray(x, dtype=float)


def _i_add(lo, hi):
    return lo[0] + lo[1], hi[0] + hi[1]


def _i_sub(lo, hi):
    return lo[0] - hi[1], hi[0] - lo[1]


def _i_mul(lo, hi):
    with np.errstate(invalid="ignore"):
        c = np.stack([lo[0] * lo[1], lo[0] * hi[1], hi[0] * lo[1], hi[0] * hi[1]])
        c = np.where(np.isnan(c), 0.0, c)  # 0 * inf
    return c.min(0), c.max(0)


def _i_recip(lo, hi):
    lo, hi = _iv(lo), _iv(hi)
    zero_in = (lo <= 0) & (hi >= 0)
    with np.errstate(divide="ignore"):
        rlo, rhi = 1.0 / hi, 1.0 / lo
    return np.where(zero_in, -_INF, rlo), np.where(zero_in, _INF, rhi)


def _i_div(lo, hi):
    rlo, rhi = _i_recip(lo[1], hi[1])
    return _i_mul([lo[0], rlo], [hi[0], rhi])


def _i_abs1(lo, hi):
    lo, hi = _iv(lo), _iv(hi)
    zero_in = (lo <= 0) & (hi >= 0)
    a, b = np.abs(lo), np.abs(hi)
    return np.where(zero_in, 0.0, np.minimum(a, b)), np.maximum(a, b)


def _mono(f):
    def rule(lo, hi):
        with np.errstate(all="ignore"):
            return f(_iv(lo[0])), f(_iv(hi[0]))

    return rule


def _i_neg(lo, hi):
    return -_iv(hi[0]), -_iv(lo[0])


def _i_square(lo, hi):
    a_lo, a_hi = _i_abs1(lo[0], hi[0])
    return a_lo**2, a_hi**2


def _i_cube(lo, hi):
    return _iv(lo[0]) ** 3, _iv(hi[0]) ** 3


def _i_sqrt(lo, hi):
    a_lo, a_hi = _i_abs1(lo[0], hi[0])
    return np.sqrt(a_lo), np.sqrt(a_hi)


def _i_exp(lo, hi):
    with np.errstate(over="ignore"):
        return np.exp(np.minimum(_iv(lo[0]), _EXP_CLIP)), np.exp(np.minimum(_iv(hi[0]), _EXP_CLIP))


def _i_log(lo, hi):
    a_lo, a_hi = _i_abs1(lo[0], hi[0])
    with np.errstate(divide="ignore"):
        return np.where(a_lo > 0, np.log(np.maximum(a_lo, 1e-300)), -_INF), np.log(np.maximum(a_hi, 1e-300))


def _i_periodic(lo, hi, f, peak):
    """Bounds of sin (peak=pi/2) or cos (peak=0) over [lo, hi]."""
    lo, hi = _iv(lo[0]), _iv(hi[0])
    flo, fhi = f(lo), f(hi)
    out_lo, out_hi = np.minimum(flo, fhi), np.maximum(flo, fhi)
    wide = (hi - lo) >= 2 * np.pi
    # a maximum at peak + 2 k pi, a minimum at peak + pi + 2 k pi inside [lo, hi]?
    with np.errstate(invalid="ignore"):
        kmax = np.ceil((lo - peak) / (2 * np.pi))
        has_max = peak + 2 * np.pi * kmax <= hi
        kmin = np.ceil((lo - peak - np.pi) / (2 * np.pi))
        has_min = peak + np.pi + 2 * np.pi * kmin <= hi
    out_hi = np.where(has_max | wide, 1.0, out_hi)
    out_lo = np.where(has_min | wide, -1.0, out_lo)
    bad = ~np.isfinite(lo) | ~np.isfinite(hi)
    return np.where(bad, -1.0, out_lo), np.where(bad, 1.0, out_hi)


def _i_sin(lo, hi):
    return _i_periodic(lo, hi, np.sin, np.pi / 2)


def _i_cos(lo, hi):
    return _i_periodic(lo, hi, np.cos, 0.0)


def _i_tan(lo, hi):
    lo0, hi0 = _iv(lo[0]), _iv(hi[0])
    k = np.ceil((lo0 - np.pi / 2) / np.pi)
    pole = np.pi / 2 + k * np.pi <= hi0
    with np.errstate(invalid="ignore"):
        a, b = np.tan(lo0), np.tan(hi0)
    return np.where(pole, -_INF, a), np.where(pole, _INF, b)


def _i_inv(lo, hi):
    return _i_recip(lo[0], hi[0])


def _i_aq(lo, hi):
    s_lo, s_hi = _i_square([lo[1]], [hi[1]])
    d_lo, d_hi = np.sqrt(1 + s_lo), np.sqrt(1 + s_hi)
    return _i_mul([lo[0], 1.0 / d_hi], [hi[0], 1.0 / d_lo])


def _i_gauss(lo, hi):
    s_lo, s_hi = _i_square(lo, hi)
    return np.exp(-s_hi), np.exp(-s_lo)


def _i_pow(lo, hi):
    blo, bhi = _iv(lo[1]), _iv(hi[1])
    n = blo
    integer = (blo == bhi) & (np.round(blo) == blo)
    # general case |a|^b = exp(b * log|a|)
    l_lo, l_hi = _i_log(lo[:1], hi[:1])
    m_lo, m_hi = _i_mul([lo[1], l_lo], [hi[1], l_hi])
    g_lo, g_hi = _i_exp([m_lo], [m_hi])
    if not np.any(integer):
        return g_lo, g_hi
    alo, ahi = _iv(lo[0]), _iv(hi[0])
    with np.errstate(all="ignore"):
        c1, c2 = alo**n, ahi**n
        odd = np.mod(n, 2) == 1
        pos_n = n > 0
        # odd positive powers are monotone; even ones behave like |a|^n
        a_lo, a_hi = _i_abs1(alo, ahi)
        e_lo, e_hi = a_lo**n, a_hi**n
        i_lo = np.where(odd, np.minimum(c1, c2), np.minimum(e_lo, e_hi))
        i_hi = np.where(odd, np.maximum(c1, c2), np.maximum(e_lo, e_hi))
        zero_in = (alo <= 0) & (ahi >= 0)
        i_lo = np.where(~pos_n & zero_in, -_INF, i_lo)
        i_hi = np.where(~pos_n & zero_in, _INF, i_hi)
    return np.where(integer, i_lo, g_lo), np.where(integer, i_hi, g_hi)


def _i_max(lo, hi):
    return np.maximum(lo[0], lo[1]), np.maximum(hi[0], hi[1])


def _i_min(lo, hi):
    return np.minimum(lo[0], lo[1]), np.minimum(hi[0], hi[1])


def _sym_pdiv(a, b):
    return a / b


def _build_primitives() -> dict[str, Primitive]:
    sp = None

    def S(name):
        def f(*args):
            nonlocal sp
            if sp is None:
                sp = _sp()
            return getattr(sp, name)(*args)

        return f

    one = 1.0
    P = [
        Primitive("add", 2, np.add, lambda a, b: a + b, lambda a, v: (one, one), _i_add, 1.0, True, "+", 1),
        Primitive("sub", 2, np.subtract, lambda a, b: a - b, lambda a, v: (one, -one), _i_sub, 1.0, False, "-", 1),
        Primitive("mul", 2, np.multiply, lambda a, b: a * b, lambda a, v: (a[1], a[0]), _i_mul, 1.0, True, "*", 2),
        Primitive("div", 2, _pdiv, _sym_pdiv, _pdiv_d, _i_div, 2.0, False, "/", 2),
        Primitive("aq", 2, _aq, lambda a, b: a / S("sqrt")(1 + b**2), _aq_d, _i_aq, 2.0),
        Primitive("pow", 2, _ppow, _sym_pow, _ppow_d, _i_pow, 4.0),
        Primitive("max", 2, np.maximum, S("Max"), lambda a, v: (np.asarray(a[0] >= a[1], float), np.asarray(a[0] < a[1], float)), _i_max, 2.0, True),
        Primitive("min", 2, np.minimum, S("Min"), lambda a, v: (np.asarray(a[0] <= a[1], float), np.asarray(a[0] > a[1], float)), _i_min, 2.0, True),
        Primitive("neg", 1, np.negative, lambda a: -a, lambda a, v: (-one,), _i_neg, 1.0, False, None, 3),
        Primitive("square", 1, np.square, lambda a: a**2, lambda a, v: (2.0 * a[0],), _i_square, 1.5),
        Primitive("cube", 1, lambda a: a * a * a, lambda a: a**3, lambda a, v: (3.0 * np.square(a[0]),), _i_cube, 2.0),
        Primitive("sqrt", 1, _psqrt, lambda a: S("sqrt")(a), _psqrt_d, _i_sqrt, 2.0),
        Primitive("inv", 1, _pinv, lambda a: 1 / a, _pinv_d, _i_inv, 2.0),
        Primitive("exp", 1, _pexp, S("exp"), _pexp_d, _i_exp, 3.0),
        Primitive("log", 1, _plog, lambda a: S("log")(a), _plog_d, _i_log, 3.0),
        Primitive("sin", 1, np.sin, S("sin"), lambda a, v: (np.cos(a[0]),), _i_sin, 3.0),
        Primitive("cos", 1, np.cos, S("cos"), lambda a, v: (-np.sin(a[0]),), _i_cos, 3.0),
        Primitive("tan", 1, _ptan, S("tan"), lambda a, v: (1.0 + np.square(v),), _i_tan, 3.0),
        Primitive("tanh", 1, np.tanh, S("tanh"), lambda a, v: (1.0 - np.square(v),), _mono(np.tanh), 3.0),
        Primitive("atan", 1, np.arctan, S("atan"), lambda a, v: (1.0 / (1.0 + np.square(a[0])),), _mono(np.arctan), 3.0),
        Primitive("abs", 1, np.abs, S("Abs"), lambda a, v: (np.sign(a[0]),), lambda lo, hi: _i_abs1(lo[0], hi[0]), 1.5),
        Primitive("logistic", 1, _logistic, lambda a: 1 / (1 + S("exp")(-a)), lambda a, v: (v * (1.0 - v),), _mono(_logistic), 3.0),
        Primitive("gauss", 1, _gauss, lambda a: S("exp")(-(a**2)), lambda a, v: (-2.0 * a[0] * v,), _i_gauss, 3.0),
    ]
    return {p.name: p for p in P}


PRIMITIVES: dict[str, Primitive] = _build_primitives()
"""Registry of the built-in primitives, by name."""

DEFAULT_FUNCTIONS = ("add", "sub", "mul", "div", "sin", "cos", "exp", "log", "sqrt", "square")
"""Function set used when none is given."""


def register_primitive(primitive: Primitive) -> None:
    """Add a user-defined primitive to the registry (used by parsing and JSON loading)."""
    PRIMITIVES[primitive.name] = primitive


# ---------------------------------------------------------------------------
# nodes
# ---------------------------------------------------------------------------
class Node(NamedTuple):
    """One node of a prefix expression.

    ``kind`` is :data:`FUNC`, :data:`VAR` or :data:`CONST`; ``value`` is the
    :class:`Primitive`, the column index or the numeric value; ``fixed`` marks
    constants that are not parameters.
    """

    kind: int
    value: Any
    fixed: bool = False

    @property
    def arity(self) -> int:
        return self.value.arity if self.kind == FUNC else 0

    def key(self):
        """Hashable identity used for deduplication and canonical forms."""
        if self.kind == FUNC:
            return ("f", self.value.name)
        if self.kind == VAR:
            return ("v", self.value)
        return ("c", "fix" if self.fixed else "p", round(float(self.value), 12) if self.fixed else None)


def subtree_end(nodes: Sequence[Node], start: int) -> int:
    """Index one past the last node of the subtree rooted at ``nodes[start]``."""
    need = 1
    i = start
    while need > 0:
        need += nodes[i].arity - 1
        i += 1
    return i


# ---------------------------------------------------------------------------
# primitive set
# ---------------------------------------------------------------------------
@dataclass
class PrimitiveSet:
    """Function and terminal sets of a search.

    Parameters
    ----------
    n_features : int
        Number of input variables :math:`n`.
    functions : sequence of str or Primitive
        Function set :math:`\\mathcal{F}`; names refer to :data:`PRIMITIVES`.
    feature_names : sequence of str, optional
        Variable names (default ``x0, x1, ...``).
    p_constant : float
        Probability that a random terminal is a constant rather than a variable.
    const_range : tuple of float
        Interval of the uniform distribution of new constants.
    function_weights : sequence of float, optional
        Relative probabilities of drawing each function.
    integer_constants : bool
        Draw integer constants (useful for exact recovery benchmarks).
    """

    n_features: int
    functions: Sequence[Any] = DEFAULT_FUNCTIONS
    feature_names: Sequence[str] | None = None
    p_constant: float = 0.2
    const_range: tuple[float, float] = (-5.0, 5.0)
    function_weights: Sequence[float] | None = None
    integer_constants: bool = False
    variable_weights: Sequence[float] | None = None
    _funcs: list[Primitive] = field(init=False, repr=False)

    def __post_init__(self):
        funcs = []
        for f in self.functions:
            if isinstance(f, Primitive):
                funcs.append(f)
            elif f in PRIMITIVES:
                funcs.append(PRIMITIVES[f])
            else:
                raise ValueError(f"unknown primitive {f!r}; available: {sorted(PRIMITIVES)}")
        if not funcs:
            raise ValueError("the function set is empty")
        self._funcs = funcs
        self.functions = tuple(p.name for p in funcs)
        if self.feature_names is None:
            self.feature_names = [f"x{j}" for j in range(self.n_features)]
        self.feature_names = [str(n) for n in self.feature_names]
        if len(self.feature_names) != self.n_features:
            raise ValueError("feature_names must have n_features entries")
        w = np.ones(len(funcs)) if self.function_weights is None else np.asarray(self.function_weights, float)
        self._fw = w / w.sum()
        vw = np.ones(self.n_features) if self.variable_weights is None else np.asarray(self.variable_weights, float)
        self._vw = vw / vw.sum() if self.n_features else vw
        self._by_arity = {}
        for k, p in enumerate(funcs):
            self._by_arity.setdefault(p.arity, []).append(k)

    # -- access ----------------------------------------------------------------
    @property
    def primitives(self) -> list[Primitive]:
        return list(self._funcs)

    @property
    def terminals(self) -> list[str]:
        return list(self.feature_names) + ["<const>"]

    def __getitem__(self, name: str) -> Primitive:
        for p in self._funcs:
            if p.name == name:
                return p
        return PRIMITIVES[name]

    def has(self, name: str) -> bool:
        return name in self.functions

    # -- random nodes ----------------------------------------------------------
    def random_function(self, rng: np.random.Generator, arity: int | None = None) -> Node:
        if arity is None:
            k = rng.choice(len(self._funcs), p=self._fw)
        else:
            idx = self._by_arity.get(arity)
            if not idx:
                raise ValueError(f"no function of arity {arity}")
            w = self._fw[idx]
            k = idx[rng.choice(len(idx), p=w / w.sum())]
        return Node(FUNC, self._funcs[k])

    def random_constant(self, rng: np.random.Generator) -> Node:
        lo, hi = self.const_range
        v = rng.integers(int(math.floor(lo)), int(math.ceil(hi)) + 1) if self.integer_constants else rng.uniform(lo, hi)
        return Node(CONST, float(v))

    def random_variable(self, rng: np.random.Generator) -> Node:
        return Node(VAR, int(rng.choice(self.n_features, p=self._vw)))

    def random_terminal(self, rng: np.random.Generator) -> Node:
        if self.n_features == 0 or rng.random() < self.p_constant:
            return self.random_constant(rng)
        return self.random_variable(rng)

    def arities(self) -> list[int]:
        return sorted(self._by_arity)

    def copy(self, **changes) -> PrimitiveSet:
        kw = dict(
            n_features=self.n_features,
            functions=self.functions,
            feature_names=list(self.feature_names),
            p_constant=self.p_constant,
            const_range=self.const_range,
            function_weights=self.function_weights,
            integer_constants=self.integer_constants,
            variable_weights=self.variable_weights,
        )
        kw.update(changes)
        return PrimitiveSet(**kw)


# ---------------------------------------------------------------------------
# expression
# ---------------------------------------------------------------------------
_SAFE_CHARS = re.compile(r"^[A-Za-z0-9_+\-*/^().,\s]*$")
_KNOWN_FUNCS = {
    "sqrt",
    "exp",
    "log",
    "ln",
    "sin",
    "cos",
    "tan",
    "tanh",
    "atan",
    "abs",
    "Abs",
    "square",
    "cube",
    "inv",
    "aq",
    "logistic",
    "gauss",
    "max",
    "min",
    "Max",
    "Min",
    "pi",
    "e",
    "E",
    "pow",
}


def check_safe_text(text: str, names) -> None:
    """Reject text that is not a plain arithmetic expression over known names.

    SymPy parses strings with Python's ``eval``; to make parsing of untrusted text
    (proposals of a language model, files) safe, only digits, operators,
    parentheses, commas and identifiers from ``names`` and the known functions are
    accepted. Raises ``ValueError`` otherwise.
    """
    if len(text) > 2000 or not _SAFE_CHARS.match(text) or "__" in text:
        raise ValueError(f"unsafe or invalid expression text: {text[:60]!r}")
    allowed = set(names) | _KNOWN_FUNCS
    for ident in re.findall(r"(?<![0-9.])[A-Za-z_][A-Za-z0-9_]*", text):
        if ident not in allowed and not re.fullmatch(r"x_?\d+", ident):
            raise ValueError(f"unknown name {ident!r} in expression")


def _fmt_num(v: float, digits: int = 4) -> str:
    if float(v).is_integer() and abs(v) < 1e6:
        return str(int(v))
    return f"{v:.{digits}g}"


class Expression:
    """A symbolic expression stored as a prefix sequence of :class:`Node`.

    Parameters
    ----------
    nodes : sequence of Node
        Prefix sequence; it must describe a single complete tree.
    feature_names : sequence of str, optional
        Names used by the printers (variables are always referenced by index).
    """

    __slots__ = ("nodes", "feature_names", "_key")

    def __init__(self, nodes: Iterable[Node], feature_names: Sequence[str] | None = None):
        self.nodes = list(nodes)
        self.feature_names = list(feature_names) if feature_names is not None else None
        self._key = None

    # -- structure -------------------------------------------------------------
    @property
    def size(self) -> int:
        """Number of nodes :math:`|f|`."""
        return len(self.nodes)

    def __len__(self) -> int:
        return len(self.nodes)

    @property
    def depth(self) -> int:
        """Length of the longest root--leaf path (a leaf has depth 0)."""
        stack: list[int] = []
        for nd in reversed(self.nodes):
            k = nd.arity
            if k == 0:
                stack.append(0)
            else:
                d = max(stack[-k:])
                del stack[-k:]
                stack.append(d + 1)
        return stack[-1]

    def depths(self) -> list[int]:
        """Depth of every node (distance from the root)."""
        out = [0] * len(self.nodes)
        stack = [0]  # depths pending
        for i, nd in enumerate(self.nodes):
            d = stack.pop()
            out[i] = d
            stack.extend([d + 1] * nd.arity)
        return out

    def is_valid(self) -> bool:
        need = 1
        for nd in self.nodes:
            if need <= 0:
                return False
            need += nd.arity - 1
        return need == 0

    def subtree_end(self, i: int) -> int:
        return subtree_end(self.nodes, i)

    def subtree(self, i: int) -> Expression:
        """The subtree rooted at node ``i`` as a new expression."""
        return Expression(self.nodes[i : subtree_end(self.nodes, i)], self.feature_names)

    def replace(self, i: int, new: Expression | Sequence[Node]) -> Expression:
        """A copy with the subtree at ``i`` replaced by ``new``."""
        new_nodes = new.nodes if isinstance(new, Expression) else list(new)
        j = subtree_end(self.nodes, i)
        return Expression(self.nodes[:i] + new_nodes + self.nodes[j:], self.feature_names)

    def children(self, i: int) -> list[int]:
        """Indices of the children of node ``i``."""
        out = []
        j = i + 1
        for _ in range(self.nodes[i].arity):
            out.append(j)
            j = subtree_end(self.nodes, j)
        return out

    def parents(self) -> list[int]:
        """Parent index of every node (-1 for the root)."""
        par = [-1] * len(self.nodes)
        stack: list[list[int]] = []  # [node index, remaining children]
        for i, nd in enumerate(self.nodes):
            if stack:
                par[i] = stack[-1][0]
                stack[-1][1] -= 1
                if stack[-1][1] == 0:
                    stack.pop()
            if nd.arity:
                stack.append([i, nd.arity])
        # fix chains: a node whose parent filled up must pop before next; handled above
        return par

    def copy(self) -> Expression:
        return Expression(self.nodes, self.feature_names)

    @property
    def variables(self) -> list[int]:
        """Sorted indices of the variables that occur in the expression."""
        return sorted({nd.value for nd in self.nodes if nd.kind == VAR})

    def count_functions(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for nd in self.nodes:
            if nd.kind == FUNC:
                out[nd.value.name] = out.get(nd.value.name, 0) + 1
        return out

    # -- parameters ------------------------------------------------------------
    def param_positions(self) -> list[int]:
        """Node indices of the parameters (non-fixed constants), prefix order."""
        return [i for i, nd in enumerate(self.nodes) if nd.kind == CONST and not nd.fixed]

    @property
    def n_params(self) -> int:
        return sum(1 for nd in self.nodes if nd.kind == CONST and not nd.fixed)

    @property
    def theta(self) -> np.ndarray:
        """Vector of parameter values :math:`\\boldsymbol\\theta` in prefix order."""
        return np.array([nd.value for nd in self.nodes if nd.kind == CONST and not nd.fixed], dtype=float)

    def with_theta(self, theta: Sequence[float]) -> Expression:
        """A copy with the parameters replaced by ``theta``."""
        theta = list(np.asarray(theta, dtype=float).ravel())
        out = list(self.nodes)
        k = 0
        for i, nd in enumerate(out):
            if nd.kind == CONST and not nd.fixed:
                out[i] = Node(CONST, float(theta[k]))
                k += 1
        if k != len(theta):
            raise ValueError(f"expected {k} parameters, got {len(theta)}")
        return Expression(out, self.feature_names)

    # -- evaluation ------------------------------------------------------------
    def evaluate(self, X, theta: Sequence[float] | None = None) -> np.ndarray:
        """Evaluate :math:`f(\\mathbf{x}_k;\\boldsymbol\\theta)` for every row of ``X``.

        Parameters
        ----------
        X : array-like of shape (N, n)
        theta : array-like, optional
            Parameter values to use instead of the stored ones.

        Returns
        -------
        ndarray of shape (N,)
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1) if (self.feature_names is None or len(self.feature_names) <= 1) else X.reshape(1, -1)
        N = X.shape[0]
        if theta is not None:
            theta = np.asarray(theta, dtype=float).ravel()
            ti = len(theta) - 1
        stack: list[Any] = []
        push, pop = stack.append, stack.pop
        with np.errstate(all="ignore"):
            for nd in reversed(self.nodes):
                kind = nd.kind
                if kind == VAR:
                    push(X[:, nd.value])
                elif kind == CONST:
                    if theta is not None and not nd.fixed:
                        push(float(theta[ti]))
                        ti -= 1
                    else:
                        push(nd.value)
                else:
                    p = nd.value
                    if p.arity == 1:
                        push(p.func(pop()))
                    elif p.arity == 2:
                        a = pop()
                        b = pop()
                        push(p.func(a, b))
                    else:
                        args = [pop() for _ in range(p.arity)]
                        push(p.func(*args))
        out = stack[-1]
        out = np.asarray(out, dtype=float)
        if out.shape != (N,):
            out = np.broadcast_to(out, (N,)).copy()
        return out

    __call__ = evaluate

    def jacobian(self, X, theta: Sequence[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Output and Jacobian :math:`\\partial f/\\partial\\boldsymbol\\theta` (forward mode).

        Returns
        -------
        value : ndarray of shape (N,)
        J : ndarray of shape (N, p)
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        N = X.shape[0]
        p = self.n_params
        if theta is None:
            theta = self.theta
        theta = np.asarray(theta, dtype=float).ravel()
        ti = p - 1
        stack: list[tuple[Any, Any]] = []
        with np.errstate(all="ignore"):
            for nd in reversed(self.nodes):
                if nd.kind == VAR:
                    stack.append((X[:, nd.value], None))
                elif nd.kind == CONST:
                    if nd.fixed:
                        stack.append((nd.value, None))
                    else:
                        g = np.zeros(p)
                        g[ti] = 1.0
                        stack.append((float(theta[ti]), g))
                        ti -= 1
                else:
                    prim = nd.value
                    args = [stack.pop() for _ in range(prim.arity)]
                    vals = [a[0] for a in args]
                    v = prim.func(*vals)
                    grads = [a[1] for a in args]
                    if all(g is None for g in grads):
                        stack.append((v, None))
                        continue
                    if prim.deriv is None:
                        raise ValueError(f"primitive {prim.name!r} has no derivative")
                    parts = prim.deriv(vals, v)
                    gout = None
                    for d, g in zip(parts, grads, strict=False):
                        if g is None:
                            continue
                        term = np.asarray(d, dtype=float)[..., None] * g
                        gout = term if gout is None else gout + term
                    stack.append((v, gout))
        v, g = stack[-1]
        v = np.broadcast_to(np.asarray(v, dtype=float), (N,)).copy()
        if g is None:
            g = np.zeros((N, p))
        else:
            g = np.broadcast_to(g, (N, p)).copy()
        return v, g

    def interval(self, lower: Sequence[float], upper: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Interval evaluation: bounds of :math:`f` over boxes.

        Parameters
        ----------
        lower, upper : array-like of shape (n,) or (B, n)
            Lower and upper corners of one or ``B`` boxes.

        Returns
        -------
        lo, hi : ndarray of shape (B,)
            Guaranteed (possibly loose) bounds of the expression on each box.
        """
        lower = np.atleast_2d(np.asarray(lower, dtype=float))
        upper = np.atleast_2d(np.asarray(upper, dtype=float))
        B = lower.shape[0]
        stack: list[tuple[Any, Any]] = []
        with np.errstate(all="ignore"):
            for nd in reversed(self.nodes):
                if nd.kind == VAR:
                    stack.append((lower[:, nd.value], upper[:, nd.value]))
                elif nd.kind == CONST:
                    c = np.full(B, float(nd.value))
                    stack.append((c, c))
                else:
                    prim = nd.value
                    args = [stack.pop() for _ in range(prim.arity)]
                    if prim.interval is None:
                        stack.append((np.full(B, -np.inf), np.full(B, np.inf)))
                        continue
                    lo, hi = prim.interval([a[0] for a in args], [a[1] for a in args])
                    lo = np.where(np.isnan(lo), -np.inf, lo)
                    hi = np.where(np.isnan(hi), np.inf, hi)
                    stack.append((np.broadcast_to(lo, (B,)), np.broadcast_to(hi, (B,))))
        lo, hi = stack[-1]
        return np.asarray(lo, float), np.asarray(hi, float)

    # -- identity --------------------------------------------------------------
    def key(self) -> tuple:
        """Structural key (parameters ignored) used for deduplication."""
        if self._key is None:
            self._key = tuple(nd.key() for nd in self.nodes)
        return self._key

    def __eq__(self, other) -> bool:
        if not isinstance(other, Expression):
            return NotImplemented
        if len(self.nodes) != len(other.nodes):
            return False
        for a, b in zip(self.nodes, other.nodes, strict=True):
            if a.kind != b.kind:
                return False
            if a.kind == FUNC and a.value.name != b.value.name:
                return False
            if a.kind != FUNC and a.value != b.value:
                return False
        return True

    def __hash__(self) -> int:
        return hash((self.key(), tuple(self.theta.round(12))))

    # -- printing --------------------------------------------------------------
    def _names(self, feature_names=None):
        names = feature_names or self.feature_names
        return names

    def to_string(self, feature_names: Sequence[str] | None = None, digits: int = 4) -> str:
        """Infix string with the minimum of parentheses; negative terms are printed with minus signs."""
        names = self._names(feature_names)
        # stack entries: (text, precedence, text of the negation or None)
        stack: list[tuple[str, int, str | None]] = []
        for nd in reversed(self.nodes):
            if nd.kind == VAR:
                stack.append((names[nd.value] if names else f"x{nd.value}", 100, None))
            elif nd.kind == CONST:
                s = _fmt_num(nd.value, digits)
                if nd.value < 0:
                    stack.append((s, 3, _fmt_num(-nd.value, digits)))
                else:
                    stack.append((s, 100, None))
            else:
                p = nd.value
                args = [stack.pop() for _ in range(p.arity)]
                if p.symbol and p.arity == 2:
                    (a, pa, na), (b, pb, nb) = args
                    prec = p.precedence
                    left = a if pa >= prec else f"({a})"
                    if p.name in ("add", "sub") and nb is not None:
                        # a + (-c)*x -> a - c*x ;  a - (-c)*x -> a + c*x
                        op = "-" if p.name == "add" else "+"
                        stack.append((f"{left} {op} {nb}", prec, None))
                        continue
                    # right operand of - and / needs parentheses at equal precedence
                    need = pb < prec or (pb == prec and p.name in ("sub", "div")) or b.startswith("-")
                    right = f"({b})" if need else b
                    neg = None
                    if p.name in ("mul", "div") and na is not None:
                        neg = f"{na} {p.symbol} {right}"
                    stack.append((f"{left} {p.symbol} {right}", prec, neg))
                elif p.name == "neg":
                    a, pa, _ = args[0]
                    stack.append((f"-{a}" if pa >= 3 else f"-({a})", 3, a if pa >= 2 else None))
                elif p.name == "square":
                    a, pa, _ = args[0]
                    stack.append((f"{a}^2" if pa >= 100 else f"({a})^2", 4, None))
                elif p.name == "cube":
                    a, pa, _ = args[0]
                    stack.append((f"{a}^3" if pa >= 100 else f"({a})^3", 4, None))
                elif p.name == "pow" and re.fullmatch(r"-?\d+(\.\d+)?(e[-+]?\d+)?", args[1][0]):
                    (a, pa, _), (b, _, _) = args
                    base = a if pa >= 100 else f"({a})"
                    stack.append((f"{base}^{b}" if not b.startswith("-") else f"{base}^({b})", 4, None))
                else:
                    stack.append((f"{p.name}({', '.join(a for a, _, _ in args)})", 100, None))
        text, _, neg = stack[-1]
        if neg is not None and text.startswith("(-"):
            return "-" + neg
        return text

    def __str__(self) -> str:
        return self.to_string()

    def __repr__(self) -> str:
        return f"Expression({self.to_string()!r}, size={self.size})"

    def to_sympy(self, feature_names: Sequence[str] | None = None, symbolic_params: bool = False, digits: int | None = None):
        """Convert to a SymPy expression.

        Protected operators become their plain mathematical counterparts.
        With ``symbolic_params=True`` the parameters are symbols ``theta_0, ...``.
        """
        sp = _sp()
        names = self._names(feature_names)
        stack: list[Any] = []
        pk = self.n_params - 1
        for nd in reversed(self.nodes):
            if nd.kind == VAR:
                stack.append(sp.Symbol(names[nd.value] if names else f"x{nd.value}", real=True))
            elif nd.kind == CONST:
                if symbolic_params and not nd.fixed:
                    stack.append(sp.Symbol(f"theta_{pk}", real=True))
                    pk -= 1
                else:
                    v = float(nd.value)
                    if not symbolic_params and not nd.fixed:
                        pk -= 1
                    if v.is_integer() and abs(v) < 1e9:
                        stack.append(sp.Integer(int(v)))
                    else:
                        stack.append(sp.Float(v, digits) if digits else sp.Float(v))
            else:
                p = nd.value
                args = [stack.pop() for _ in range(p.arity)]
                stack.append(p.sympy(*args))
        return stack[-1]

    def latex(self, feature_names: Sequence[str] | None = None, digits: int = 4) -> str:
        """LaTeX string (via SymPy) with ``digits`` significant digits."""
        sp = _sp()
        e = self.to_sympy(feature_names)
        e = e.xreplace({n: sp.Float(n, digits) for n in e.atoms(sp.Float)})
        return sp.latex(e)

    # -- construction ----------------------------------------------------------
    @classmethod
    def from_sympy(
        cls,
        expr,
        pset: PrimitiveSet | None = None,
        feature_names: Sequence[str] | None = None,
        params: bool = True,
    ) -> Expression:
        """Build an expression from a SymPy expression.

        Symbols must be feature names (or ``x0, x1, ...``). Numbers become
        parameters when ``params`` is true, except integer exponents, which are
        expressed with ``square``, ``cube``, ``sqrt``, ``inv`` or fixed constants.
        """
        sp = _sp()
        if feature_names is None:
            feature_names = list(pset.feature_names) if pset is not None else None
        lookup: dict[str, int] = {}
        if feature_names is not None:
            lookup = {str(n): j for j, n in enumerate(feature_names)}

        def var(sym):
            name = str(sym)
            if name in lookup:
                return [Node(VAR, lookup[name])]
            m = re.fullmatch(r"x_?(\d+)", name)
            if m:
                return [Node(VAR, int(m.group(1)))]
            raise ValueError(f"unknown variable {name!r}")

        def const(v, fixed=False):
            return [Node(CONST, float(v), fixed or not params)]

        def binary(name, args):
            # left fold of an n-ary operation
            out = conv(args[0])
            for a in args[1:]:
                out = [Node(FUNC, PRIMITIVES[name])] + out + conv(a)
            return out

        def conv(e) -> list[Node]:
            if e.is_Symbol:
                return var(e)
            if e.is_Number:
                if e == sp.pi:
                    return const(math.pi, True)
                return const(float(e))
            if e == sp.pi:
                return const(math.pi, True)
            if e == sp.E:
                return const(math.e, True)
            if e.is_Add:
                terms = list(e.as_ordered_terms())
                pos = [t for t in terms if not t.could_extract_minus_sign()]
                neg = [-t for t in terms if t.could_extract_minus_sign()]
                if not pos:
                    out = [Node(FUNC, PRIMITIVES["neg"])] + binary("add", neg) if len(neg) > 1 else [Node(FUNC, PRIMITIVES["neg"])] + conv(neg[0])
                    return out
                out = binary("add", pos) if len(pos) > 1 else conv(pos[0])
                for t in neg:
                    out = [Node(FUNC, PRIMITIVES["sub"])] + out + conv(t)
                return out
            if e.is_Mul:
                num, den = sp.fraction(e, exact=True)
                if den != 1:
                    return [Node(FUNC, PRIMITIVES["div"])] + conv(num) + conv(den)
                coeff, rest = e.as_coeff_Mul()
                if coeff == -1:
                    return [Node(FUNC, PRIMITIVES["neg"])] + conv(rest)
                if coeff != 1 and not rest.is_Number:
                    return [Node(FUNC, PRIMITIVES["mul"])] + conv(coeff) + conv(rest)
                factors = list(e.as_ordered_factors())
                return binary("mul", factors)
            if e.is_Pow:
                base, ex = e.args
                if ex == 2:
                    return [Node(FUNC, PRIMITIVES["square"])] + conv(base)
                if ex == 3:
                    return [Node(FUNC, PRIMITIVES["cube"])] + conv(base)
                if ex == sp.Rational(1, 2):
                    return [Node(FUNC, PRIMITIVES["sqrt"])] + conv(base)
                if ex == -1:
                    return [Node(FUNC, PRIMITIVES["div"]), Node(CONST, 1.0, True)] + conv(base)
                if ex.is_Integer and ex < 0:
                    return [Node(FUNC, PRIMITIVES["div"]), Node(CONST, 1.0, True)] + conv(base ** (-ex))
                if ex.is_Integer:
                    return [Node(FUNC, PRIMITIVES["pow"])] + conv(base) + const(float(ex), True)
                if ex.is_Number:  # a real exponent is a parameter
                    return [Node(FUNC, PRIMITIVES["pow"])] + conv(base) + const(float(ex))
                return [Node(FUNC, PRIMITIVES["pow"])] + conv(base) + conv(ex)
            fname = type(e).__name__
            mapping = {
                "sin": "sin",
                "cos": "cos",
                "tan": "tan",
                "exp": "exp",
                "log": "log",
                "tanh": "tanh",
                "atan": "atan",
                "Abs": "abs",
                "Max": "max",
                "Min": "min",
            }
            if fname in mapping:
                name = mapping[fname]
                if PRIMITIVES[name].arity == 2 and len(e.args) > 2:
                    return binary(name, list(e.args))
                out = [Node(FUNC, PRIMITIVES[name])]
                for a in e.args:
                    out += conv(a)
                return out
            if fname in PRIMITIVES and PRIMITIVES[fname].arity == len(e.args):
                out = [Node(FUNC, PRIMITIVES[fname])]
                for a in e.args:
                    out += conv(a)
                return out
            raise ValueError(f"cannot convert {e!r} ({fname}) to an expression")

        return cls(conv(sp.sympify(expr)), feature_names)

    @classmethod
    def from_string(cls, text: str, pset: PrimitiveSet | None = None, feature_names: Sequence[str] | None = None, params: bool = True) -> Expression:
        """Parse an infix string such as ``"2*x0 + sin(x1)"``.

        Function names of the registry (``sqrt``, ``exp``, ``aq``, ...) and ``^``
        for powers are understood.
        """
        sp = _sp()
        if feature_names is None:
            feature_names = list(pset.feature_names) if pset is not None else None
        local = {}
        if feature_names is not None:
            for n in feature_names:
                local[str(n)] = sp.Symbol(str(n), real=True)
        for j in range(64):
            local.setdefault(f"x{j}", sp.Symbol(f"x{j}", real=True))
        local.update(
            {
                "sqrt": sp.sqrt,
                "exp": sp.exp,
                "log": sp.log,
                "ln": sp.log,
                "sin": sp.sin,
                "cos": sp.cos,
                "tan": sp.tan,
                "tanh": sp.tanh,
                "atan": sp.atan,
                "abs": sp.Abs,
                "Abs": sp.Abs,
                "square": lambda a: a**2,
                "cube": lambda a: a**3,
                "inv": lambda a: 1 / a,
                "aq": lambda a, b: a / sp.sqrt(1 + b**2),
                "logistic": lambda a: 1 / (1 + sp.exp(-a)),
                "gauss": lambda a: sp.exp(-(a**2)),
                "max": sp.Max,
                "min": sp.Min,
                "pi": sp.pi,
                "e": sp.E,
            }
        )
        check_safe_text(text, list(local))
        text = text.replace("^", "**")
        expr = sp.sympify(text, locals=local)
        return cls.from_sympy(expr, pset, feature_names, params=params)

    # -- (de)serialization -----------------------------------------------------
    def to_list(self) -> list:
        """JSON-friendly list of nodes: ``["f", name]``, ``["v", j]``, ``["c", value, fixed]``."""
        out = []
        for nd in self.nodes:
            if nd.kind == FUNC:
                out.append(["f", nd.value.name])
            elif nd.kind == VAR:
                out.append(["v", int(nd.value)])
            else:
                out.append(["c", float(nd.value), bool(nd.fixed)])
        return out

    @classmethod
    def from_list(cls, items: Sequence, feature_names: Sequence[str] | None = None) -> Expression:
        nodes = []
        for it in items:
            if it[0] == "f":
                nodes.append(Node(FUNC, PRIMITIVES[it[1]]))
            elif it[0] == "v":
                nodes.append(Node(VAR, int(it[1])))
            else:
                nodes.append(Node(CONST, float(it[1]), bool(it[2]) if len(it) > 2 else False))
        return cls(nodes, feature_names)

    # -- helpers for building ----------------------------------------------------
    @staticmethod
    def var(j: int) -> Expression:
        return Expression([Node(VAR, int(j))])

    @staticmethod
    def const(v: float, fixed: bool = False) -> Expression:
        return Expression([Node(CONST, float(v), fixed)])

    @staticmethod
    def apply(name: str, *args: Expression) -> Expression:
        p = PRIMITIVES[name]
        if len(args) != p.arity:
            raise ValueError(f"{name} takes {p.arity} arguments")
        nodes = [Node(FUNC, p)]
        fn = None
        for a in args:
            nodes += a.nodes
            fn = fn or a.feature_names
        return Expression(nodes, fn)

    @staticmethod
    def linear_combination(terms: Sequence[Expression], weights: Sequence[float], intercept: float | None = None) -> Expression:
        """Build :math:`w_0 + \\sum_i w_i F_i` as one expression (weights are parameters)."""
        parts = []
        for t, w in zip(terms, weights, strict=True):
            parts.append(Expression.apply("mul", Expression.const(w), t))
        if intercept is not None:
            parts.insert(0, Expression.const(intercept))
        if not parts:
            return Expression.const(0.0 if intercept is None else intercept)
        out = parts[0]
        for p in parts[1:]:
            out = Expression.apply("add", out, p)
        fn = next((t.feature_names for t in terms if t.feature_names), None)
        out.feature_names = fn
        return out
