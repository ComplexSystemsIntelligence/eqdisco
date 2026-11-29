"""Physical units and dimensional analysis.

A unit is a vector of exponents of the seven SI base units
(m, kg, s, A, K, mol, cd). An expression is *dimensionally consistent* if only
quantities of the same unit are added, the arguments of transcendental functions
(exp, log, sin, ...) are dimensionless, and the output has the unit of the target.
Numeric parameters either carry whatever unit makes the expression consistent
(``constants="free"``, the default: a fitted constant such as :math:`g` or
:math:`k_B` has a unit) or are dimensionless (``constants="dimensionless"``).
Dimensional penalties guide genetic programming toward physically meaningful
models (Keijzer and Babovic, 1999).

The Buckingham :math:`\\Pi` theorem states that a physically meaningful relation
among :math:`n` quantities whose units span :math:`r` independent dimensions can
be written as a relation among :math:`n-r` dimensionless groups;
:func:`buckingham_pi` finds such groups from the null space of the dimension
matrix, the first step of AI Feynman (Udrescu and Tegmark, 2020).

Examples
--------
>>> from eqdisco.knowledge.units import parse_unit, check_units
>>> parse_unit("kg*m/s^2")
Unit(kg*m/s^2)
>>> from eqdisco import Equation
>>> eq = Equation.from_string("0.5*m*v^2", feature_names=["m", "v"])
>>> check_units(eq, {"m": "kg", "v": "m/s", "__target__": "kg*m^2/s^2"})["consistent"]
True
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from fractions import Fraction

import numpy as np

from ..equation import Equation
from ..expr import CONST, VAR, Expression

__all__ = ["BASE_UNITS", "Unit", "parse_unit", "check_units", "unit_violations", "buckingham_pi", "dimensionless_features"]

BASE_UNITS = ("m", "kg", "s", "A", "K", "mol", "cd")
"""SI base units, in the order of the exponent vector."""

_DERIVED = {
    "N": "kg*m/s^2",
    "J": "kg*m^2/s^2",
    "W": "kg*m^2/s^3",
    "Pa": "kg/(m*s^2)",
    "C": "A*s",
    "V": "kg*m^2/(A*s^3)",
    "Hz": "1/s",
    "Ohm": "kg*m^2/(A^2*s^3)",
    "F": "A^2*s^4/(kg*m^2)",
    "T": "kg/(A*s^2)",
    "g": "kg/1000",
}


class Unit:
    """Exponents of the SI base units; supports ``*``, ``/`` and ``**``."""

    __slots__ = ("e",)

    def __init__(self, exponents=None):
        self.e = np.zeros(7) if exponents is None else np.asarray(exponents, float)

    @property
    def dimensionless(self) -> bool:
        return bool(np.allclose(self.e, 0))

    def __mul__(self, o):
        return Unit(self.e + o.e)

    def __truediv__(self, o):
        return Unit(self.e - o.e)

    def __pow__(self, k):
        return Unit(self.e * float(k))

    def __eq__(self, o):
        return isinstance(o, Unit) and bool(np.allclose(self.e, o.e))

    def __hash__(self):
        return hash(tuple(np.round(self.e, 9)))

    def __str__(self):
        num, den = [], []
        order = [1, 0, 2, 3, 4, 5, 6]  # kg, m, s, A, K, mol, cd
        for b, x in ((BASE_UNITS[i], self.e[i]) for i in order):
            if abs(x) < 1e-12:
                continue
            fr = Fraction(x).limit_denominator(12)
            p = abs(fr)
            s = b if p == 1 else f"{b}^{p}"
            (num if x > 0 else den).append(s)
        if not num and not den:
            return "1"
        out = "*".join(num) if num else "1"
        if den:
            out += "/" + (den[0] if len(den) == 1 else "(" + "*".join(den) + ")")
        return out

    def __repr__(self):
        return f"Unit({self})"


def parse_unit(text) -> Unit:
    """Parse a unit such as ``"kg*m/s^2"``, ``"1/s"``, ``"N"`` or ``"1"`` (dimensionless)."""
    if isinstance(text, Unit):
        return text
    if text is None:
        return Unit()
    return Unit(_parse_cached(str(text)))


@functools.lru_cache(maxsize=1024)
def _parse_cached(text: str) -> tuple:
    import sympy as sp

    s = text.strip().replace("^", "**")
    if s in ("", "1", "-"):
        return tuple(np.zeros(7))
    loc = {b: sp.Symbol(b, positive=True) for b in BASE_UNITS}
    for k, v in _DERIVED.items():
        loc[k] = sp.sympify(v.replace("^", "**"), locals={b: loc[b] for b in BASE_UNITS})
    expr = sp.sympify(s, locals=loc)
    e = np.zeros(7)
    for base, power in sp.powsimp(sp.expand_power_base(expr, force=True), force=True).as_powers_dict().items():
        if base.is_Number:
            continue
        name = str(base)
        if name not in BASE_UNITS:
            raise ValueError(f"unknown unit {name!r} in {text!r}")
        e[BASE_UNITS.index(name)] += float(power)
    return tuple(e)


_FREE = "free"


def _infer(expr: Expression, var_units: list, constants: str = "free"):
    """Unit of the expression and the list of violations (node index, message)."""
    viol: list[tuple[int, str]] = []
    stack: list = []
    n = expr.size
    for idx in range(n - 1, -1, -1):
        nd = expr.nodes[idx]
        if nd.kind == VAR:
            u = var_units[nd.value] if nd.value < len(var_units) else None
            stack.append(_FREE if u is None else u)
        elif nd.kind == CONST:
            stack.append(_FREE if (constants == "free" and not nd.fixed) else Unit())
        else:
            name = nd.value.name
            args = [stack.pop() for _ in range(nd.value.arity)]
            if name in ("add", "sub", "max", "min"):
                a, b = args
                if a is _FREE:
                    stack.append(b)
                elif b is _FREE:
                    stack.append(a)
                else:
                    if a != b:
                        viol.append((idx, f"{name} of {a} and {b}"))
                    stack.append(a)
            elif name == "mul":
                a, b = args
                stack.append(_FREE if (a is _FREE or b is _FREE) else a * b)
            elif name == "div":
                a, b = args
                stack.append(_FREE if (a is _FREE or b is _FREE) else a / b)
            elif name == "aq":
                a, b = args
                if b is not _FREE and not b.dimensionless:
                    viol.append((idx, f"aq denominator has unit {b}"))
                stack.append(a)
            elif name in ("neg", "abs"):
                stack.append(args[0])
            elif name == "square":
                stack.append(args[0] if args[0] is _FREE else args[0] ** 2)
            elif name == "cube":
                stack.append(args[0] if args[0] is _FREE else args[0] ** 3)
            elif name == "sqrt":
                stack.append(args[0] if args[0] is _FREE else args[0] ** 0.5)
            elif name == "inv":
                stack.append(args[0] if args[0] is _FREE else args[0] ** -1)
            elif name == "pow":
                a, b = args
                k = idx + 1 + (expr.subtree_end(idx + 1) - (idx + 1))  # index of exponent subtree
                ex = expr.nodes[k] if k < n else None
                if b is not _FREE and not b.dimensionless:
                    viol.append((idx, f"exponent has unit {b}"))
                if a is _FREE:
                    stack.append(_FREE)
                elif ex is not None and ex.kind == CONST and expr.subtree_end(k) == k + 1:
                    stack.append(a ** float(ex.value))
                elif a.dimensionless:
                    stack.append(Unit())
                else:
                    viol.append((idx, f"base {a} raised to a non-constant power"))
                    stack.append(Unit())
            else:  # transcendental: argument(s) must be dimensionless
                for a in args:
                    if a is not _FREE and not a.dimensionless:
                        viol.append((idx, f"{name} of a quantity with unit {a}"))
                stack.append(Unit())
    return stack[-1], viol


def _var_units(units: dict, feature_names: Sequence[str]):
    return [parse_unit(units[nm]) if nm in units else None for nm in feature_names]


def check_units(equation, units: dict, feature_names: Sequence[str] | None = None, constants: str = "free") -> dict:
    """Dimensional analysis of an equation.

    Parameters
    ----------
    equation : Equation or Expression
    units : dict
        Units of the variables by name; the key ``"__target__"`` gives the unit
        of the output. Variables without a unit are treated as free.
    constants : {"free", "dimensionless"}

    Returns
    -------
    dict
        ``consistent`` (bool), ``unit`` (inferred output unit as a string, or
        ``"free"``), ``target`` and ``violations`` (list of messages).
    """
    expr = equation.expr if isinstance(equation, Equation) else equation
    names = feature_names or (equation.feature_names if isinstance(equation, Equation) else expr.feature_names)
    u, viol = _infer(expr, _var_units(units, names), constants)
    msgs = [m for _, m in viol]
    target = units.get("__target__")
    if target is not None and u is not _FREE:
        tu = parse_unit(target)
        if u != tu:
            msgs.append(f"output unit {u} differs from the target unit {tu}")
    return {"consistent": not msgs, "unit": "free" if u is _FREE else str(u), "target": None if target is None else str(parse_unit(target)), "violations": msgs}


def unit_violations(expr: Expression, units: dict, feature_names: Sequence[str], constants: str = "free") -> int:
    """Number of dimensional violations (used as a penalty by the search)."""
    u, viol = _infer(expr, _var_units(units, feature_names), constants)
    k = len(viol)
    target = units.get("__target__")
    if target is not None and u is not _FREE and u != parse_unit(target):
        k += 1
    return k


def buckingham_pi(units: dict, target: str | None = "__target__") -> list[dict]:
    """Dimensionless groups of the variables (Buckingham :math:`\\Pi` theorem).

    Parameters
    ----------
    units : dict
        Units by variable name (the target may be included under ``target``).

    Returns
    -------
    list of dict
        One dictionary per group: ``{variable: exponent}`` with rational
        exponents (as floats). If the target is included, the first group contains
        it with exponent 1, so that the relation can be written as
        :math:`\\Pi_0 = \\phi(\\Pi_1,\\dots)`.
    """
    import sympy as sp

    names = [k for k in units if k != target]
    if target is not None and target in units:
        names = [target] + names
    D = sp.Matrix([[sp.Rational(Fraction(parse_unit(units[nm]).e[i]).limit_denominator(12)) for nm in names] for i in range(7)])
    basis = D.nullspace()
    groups = []
    for v in basis:
        v = v / v[0] if (target is not None and target in units and v[0] != 0) else v
        den = sp.ilcm(*[sp.fraction(x)[1] for x in v]) if any(x != 0 for x in v) else 1
        v = v * den if not (target is not None and target in units and v[0] != 0) else v
        groups.append({nm: float(x) for nm, x in zip(names, v, strict=True) if x != 0})
    # put the group containing the target first
    if target is not None and target in units:
        groups.sort(key=lambda g: 0 if target in g else 1)
    return groups


def dimensionless_features(X, feature_names: Sequence[str], groups: list[dict]):
    """Values of the dimensionless groups :math:`\\Pi_k=\\prod_j x_j^{a_{kj}}` from data.

    Groups that contain a name not in ``feature_names`` (e.g. the target) are skipped.
    Returns ``(Pi, names)``.
    """
    X = np.asarray(X, float)
    cols, out_names = [], []
    for g in groups:
        if any(nm not in feature_names for nm in g):
            continue
        v = np.ones(len(X))
        parts = []
        for nm, a in g.items():
            v = v * np.abs(X[:, list(feature_names).index(nm)]) ** a
            parts.append(nm if a == 1 else f"{nm}^{a:g}")
        cols.append(v)
        out_names.append("*".join(parts))
    return (np.column_stack(cols) if cols else np.zeros((len(X), 0))), out_names
