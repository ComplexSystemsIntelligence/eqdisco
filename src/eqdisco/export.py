"""Export of equations to code, documents and model-exchange formats.

A discovered equation is most useful where it runs: in a control system, a
spreadsheet, a simulator or a database. This module writes it as

* source code -- Python (``math`` or NumPy), C, MATLAB/Octave, Julia;
* an Excel formula over cell references;
* LaTeX and SymPy;
* PMML 4.4 (a ``DerivedField`` built from ``Apply`` elements and a regression
  model), readable by PMML scoring engines;
* JSON (lossless, :meth:`eqdisco.Equation.to_json`).

With ``protected=True`` (default) the code reproduces eqdisco's protected
operators exactly (division by a near-zero value gives 1, logarithm and square
root of the absolute value, exponential clipped at :math:`e^{100}`); with
``protected=False`` the plain mathematical functions are written.

Examples
--------
>>> from eqdisco import Equation
>>> from eqdisco.export import to_python, to_excel
>>> eq = Equation.from_string("2.5*T*exp(-0.1*t)", feature_names=["T", "t"])
>>> print(to_python(eq, protected=False))
import math
<BLANKLINE>
def f(T, t):
    return 2.5 * T * math.exp(-0.1 * t)
>>> to_excel(eq, {"T": "A2", "t": "B2"}, protected=False)
'=2.5*A2*EXP(-0.1*B2)'
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence

from .equation import Equation
from .expr import CONST, VAR, Expression

__all__ = ["sanitize_names", "to_python", "to_numpy_function", "to_c", "to_matlab", "to_julia", "to_excel", "to_latex", "to_pmml", "to_code"]


def sanitize_names(names: Sequence[str]) -> list[str]:
    """Valid, unique identifiers for the variable names (``y(k-1)`` becomes ``y_k_1``)."""
    out, seen = [], set()
    for n in names:
        s = re.sub(r"[^0-9A-Za-z_]", "_", str(n))
        s = re.sub(r"_+", "_", s).strip("_") or "x"
        if s[0].isdigit():
            s = "x_" + s
        base, k = s, 1
        while s in seen:
            k += 1
            s = f"{base}_{k}"
        seen.add(s)
        out.append(s)
    return out


# templates per language: name -> format with {0}, {1}
_T = {
    "python": {
        "add": "{0} + {1}",
        "sub": "{0} - {1}",
        "mul": "{0} * {1}",
        "div": "{0} / {1}",
        "neg": "-{0}",
        "square": "{0} ** 2",
        "cube": "{0} ** 3",
        "sqrt": "math.sqrt({0})",
        "exp": "math.exp({0})",
        "log": "math.log({0})",
        "sin": "math.sin({0})",
        "cos": "math.cos({0})",
        "tan": "math.tan({0})",
        "tanh": "math.tanh({0})",
        "atan": "math.atan({0})",
        "abs": "abs({0})",
        "inv": "1 / {0}",
        "pow": "{0} ** {1}",
        "aq": "{0} / math.sqrt(1 + {1} ** 2)",
        "max": "max({0}, {1})",
        "min": "min({0}, {1})",
        "logistic": "1 / (1 + math.exp(-{0}))",
        "gauss": "math.exp(-{0} ** 2)",
    },
    "numpy": {
        "add": "{0} + {1}",
        "sub": "{0} - {1}",
        "mul": "{0} * {1}",
        "div": "{0} / {1}",
        "neg": "-{0}",
        "square": "{0} ** 2",
        "cube": "{0} ** 3",
        "sqrt": "np.sqrt({0})",
        "exp": "np.exp({0})",
        "log": "np.log({0})",
        "sin": "np.sin({0})",
        "cos": "np.cos({0})",
        "tan": "np.tan({0})",
        "tanh": "np.tanh({0})",
        "atan": "np.arctan({0})",
        "abs": "np.abs({0})",
        "inv": "1 / {0}",
        "pow": "{0} ** {1}",
        "aq": "{0} / np.sqrt(1 + {1} ** 2)",
        "max": "np.maximum({0}, {1})",
        "min": "np.minimum({0}, {1})",
        "logistic": "1 / (1 + np.exp(-{0}))",
        "gauss": "np.exp(-{0} ** 2)",
    },
    "c": {
        "add": "{0} + {1}",
        "sub": "{0} - {1}",
        "mul": "{0} * {1}",
        "div": "{0} / {1}",
        "neg": "-{0}",
        "square": "pow({0}, 2)",
        "cube": "pow({0}, 3)",
        "sqrt": "sqrt({0})",
        "exp": "exp({0})",
        "log": "log({0})",
        "sin": "sin({0})",
        "cos": "cos({0})",
        "tan": "tan({0})",
        "tanh": "tanh({0})",
        "atan": "atan({0})",
        "abs": "fabs({0})",
        "inv": "1.0 / {0}",
        "pow": "pow({0}, {1})",
        "aq": "{0} / sqrt(1.0 + pow({1}, 2))",
        "max": "fmax({0}, {1})",
        "min": "fmin({0}, {1})",
        "logistic": "1.0 / (1.0 + exp(-{0}))",
        "gauss": "exp(-pow({0}, 2))",
    },
    "matlab": {
        "add": "{0} + {1}",
        "sub": "{0} - {1}",
        "mul": "{0} .* {1}",
        "div": "{0} ./ {1}",
        "neg": "-{0}",
        "square": "{0}.^2",
        "cube": "{0}.^3",
        "sqrt": "sqrt({0})",
        "exp": "exp({0})",
        "log": "log({0})",
        "sin": "sin({0})",
        "cos": "cos({0})",
        "tan": "tan({0})",
        "tanh": "tanh({0})",
        "atan": "atan({0})",
        "abs": "abs({0})",
        "inv": "1 ./ {0}",
        "pow": "{0}.^{1}",
        "aq": "{0} ./ sqrt(1 + {1}.^2)",
        "max": "max({0}, {1})",
        "min": "min({0}, {1})",
        "logistic": "1 ./ (1 + exp(-{0}))",
        "gauss": "exp(-{0}.^2)",
    },
    "julia": {
        "add": "{0} + {1}",
        "sub": "{0} - {1}",
        "mul": "{0} * {1}",
        "div": "{0} / {1}",
        "neg": "-{0}",
        "square": "{0}^2",
        "cube": "{0}^3",
        "sqrt": "sqrt({0})",
        "exp": "exp({0})",
        "log": "log({0})",
        "sin": "sin({0})",
        "cos": "cos({0})",
        "tan": "tan({0})",
        "tanh": "tanh({0})",
        "atan": "atan({0})",
        "abs": "abs({0})",
        "inv": "1 / {0}",
        "pow": "{0}^{1}",
        "aq": "{0} / sqrt(1 + {1}^2)",
        "max": "max({0}, {1})",
        "min": "min({0}, {1})",
        "logistic": "1 / (1 + exp(-{0}))",
        "gauss": "exp(-{0}^2)",
    },
    "excel": {
        "add": "{0}+{1}",
        "sub": "{0}-{1}",
        "mul": "{0}*{1}",
        "div": "{0}/{1}",
        "neg": "-{0}",
        "square": "{0}^2",
        "cube": "{0}^3",
        "sqrt": "SQRT({0})",
        "exp": "EXP({0})",
        "log": "LN({0})",
        "sin": "SIN({0})",
        "cos": "COS({0})",
        "tan": "TAN({0})",
        "tanh": "TANH({0})",
        "atan": "ATAN({0})",
        "abs": "ABS({0})",
        "inv": "1/{0}",
        "pow": "{0}^{1}",
        "aq": "{0}/SQRT(1+{1}^2)",
        "max": "MAX({0},{1})",
        "min": "MIN({0},{1})",
        "logistic": "1/(1+EXP(-{0}))",
        "gauss": "EXP(-{0}^2)",
    },
}

# protected variants (reproduce eqdisco's numerical semantics)
_P = {
    "python": {
        "div": "_pdiv({0}, {1})",
        "inv": "_pdiv(1.0, {0})",
        "sqrt": "math.sqrt(abs({0}))",
        "log": "_plog({0})",
        "exp": "math.exp(min({0}, 100.0))",
        "pow": "_ppow({0}, {1})",
    },
    "numpy": {
        "div": "_pdiv({0}, {1})",
        "inv": "_pdiv(1.0, {0})",
        "sqrt": "np.sqrt(np.abs({0}))",
        "log": "_plog({0})",
        "exp": "np.exp(np.minimum({0}, 100.0))",
        "pow": "_ppow({0}, {1})",
    },
    "c": {
        "div": "pdiv({0}, {1})",
        "inv": "pdiv(1.0, {0})",
        "sqrt": "sqrt(fabs({0}))",
        "log": "plog({0})",
        "exp": "exp(fmin({0}, 100.0))",
        "pow": "pow(fabs({0}), {1})",
    },
    "matlab": {
        "div": "pdiv({0}, {1})",
        "inv": "pdiv(1, {0})",
        "sqrt": "sqrt(abs({0}))",
        "log": "plog({0})",
        "exp": "exp(min({0}, 100))",
        "pow": "abs({0}).^{1}",
    },
    "julia": {
        "div": "pdiv({0}, {1})",
        "inv": "pdiv(1.0, {0})",
        "sqrt": "sqrt(abs({0}))",
        "log": "plog({0})",
        "exp": "exp(min({0}, 100.0))",
        "pow": "abs({0})^{1}",
    },
    "excel": {
        "div": "IF(ABS({1})>1E-10,{0}/{1},1)",
        "inv": "IF(ABS({0})>1E-10,1/{0},1)",
        "sqrt": "SQRT(ABS({0}))",
        "log": "IF(ABS({0})>0,LN(ABS({0})),0)",
        "exp": "EXP(MIN({0},100))",
        "pow": "ABS({0})^{1}",
    },
}

_PREC = {"add": 1, "sub": 1, "mul": 2, "div": 2, "neg": 3}

_HELPERS = {
    "python": "def _pdiv(a, b):\n    return a / b if abs(b) > 1e-10 else 1.0\n\n\ndef _plog(a):\n    return math.log(abs(a)) if abs(a) > 1e-300 else 0.0\n\n\ndef _ppow(a, b):\n    return abs(a) ** b if a != 0 else 0.0\n\n\n",
    "numpy": "def _pdiv(a, b):\n    return np.where(np.abs(b) > 1e-10, a / np.where(np.abs(b) > 1e-10, b, 1.0), 1.0)\n\n\ndef _plog(a):\n    a = np.abs(a)\n    return np.where(a > 1e-300, np.log(np.where(a > 1e-300, a, 1.0)), 0.0)\n\n\ndef _ppow(a, b):\n    return np.where(a != 0, np.abs(a) ** b, 0.0)\n\n\n",
    "c": "static double pdiv(double a, double b) { return fabs(b) > 1e-10 ? a / b : 1.0; }\nstatic double plog(double a) { return fabs(a) > 1e-300 ? log(fabs(a)) : 0.0; }\n\n",
    "matlab": "",
    "julia": "pdiv(a, b) = abs(b) > 1e-10 ? a / b : 1.0\nplog(a) = abs(a) > 1e-300 ? log(abs(a)) : 0.0\n\n",
}


def _num(v: float, lang: str) -> str:
    s = repr(float(v)) if lang != "excel" else f"{float(v):.15g}"
    if s.endswith(".0") and lang in ("python", "numpy", "julia", "matlab", "excel"):
        s = s[:-2]
    return s


def _kind(t: str):
    """Classify a template: infix, neg, power (unary/binary), call or other."""
    if re.fullmatch(r"\{0\} (\+|-|\*|/|\.\*|\./) \{1\}", t) or re.fullmatch(r"\{0\}(\+|-|\*|/)\{1\}", t):
        return "infix"
    if t == "-{0}":
        return "neg"
    if re.fullmatch(r"\{0\}( \*\* |\^|\.\^)(\d|\{1\})", t):
        return "power"
    if re.fullmatch(r"[A-Za-z_.]+\((\{0\}|\{0\}, ?(\{1\}|\d)|\{0\},\{1\})\)", t):
        return "call"
    return "other"


def _code(expr: Expression, names: Sequence[str], lang: str, protected: bool) -> tuple[str, set]:
    tmpl = dict(_T[lang])
    used = set()
    if protected:
        tmpl.update(_P[lang])
    stack: list[tuple[str, int]] = []  # (text, precedence); 10 = atomic
    for nd in reversed(expr.nodes):
        if nd.kind == VAR:
            stack.append((names[nd.value], 10))
        elif nd.kind == CONST:
            s = _num(nd.value, lang)
            stack.append((s, 3) if nd.value < 0 else (s, 10))
        else:
            name = nd.value.name
            args = [stack.pop() for _ in range(nd.value.arity)]
            t = tmpl[name]
            if name == "pow" and re.fullmatch(r"-?\d+", args[1][0].strip("()")):
                t = _T[lang]["pow"]  # integer exponent: exact power, sign kept
            elif protected and name in _P[lang]:
                used.add(name)
            k = _kind(t)
            if k == "infix":
                prec = _PREC[name]
                (a, pa), (b, pb) = args
                a = a if pa >= prec else f"({a})"
                b = b if (pb > prec or (pb == prec and name in ("add", "mul"))) and not b.startswith("-") else f"({b})"
                stack.append((t.format(a, b), prec))
            elif k == "neg":
                a, pa = args[0]
                limit = 10 if lang == "excel" else 3
                stack.append((t.format(a if pa >= limit else f"({a})"), 3))
            elif k == "power":
                parts = [x if px >= 10 else f"({x})" for x, px in args]
                stack.append((t.format(*parts), 4))
            elif k == "call":
                stack.append((t.format(*[x for x, _ in args]), 10))
            else:
                parts = [x if px >= 10 else f"({x})" for x, px in args]
                stack.append((t.format(*parts), 0))
    return stack[-1][0], used


def to_code(model, lang: str = "python", name: str = "f", protected: bool = True, feature_names=None) -> str:
    """Source code of a function ``name`` that evaluates the equation in language ``lang``."""
    if lang not in _T or lang == "excel":
        raise ValueError(f"unknown language {lang!r}; choose python, numpy, c, matlab or julia")
    eq = model if isinstance(model, Equation) else Equation(model)
    names = sanitize_names(feature_names or eq.feature_names)
    body, used = _code(eq.expr, names, lang, protected)
    args = ", ".join(names)
    if lang in ("python", "numpy"):
        head = "import math\n\n" if lang == "python" else "import numpy as np\n\n"
        helpers = _HELPERS[lang] if used else ""
        return f"{head}{helpers}def {name}({args}):\n    return {body}"
    if lang == "c":
        cargs = ", ".join(f"double {a}" for a in names)
        helpers = _HELPERS["c"] if used else ""
        return f"#include <math.h>\n\n{helpers}double {name}({cargs})\n{{\n    return {body};\n}}"
    if lang == "matlab":
        extra = ""
        if used:
            extra = "\n\nfunction r = pdiv(a, b)\n    r = ones(size(a + b));\n    k = abs(b) > 1e-10;\n    q = a ./ b;\n    r(k) = q(k);\nend\n\nfunction r = plog(a)\n    r = zeros(size(a));\n    k = abs(a) > 0;\n    r(k) = log(abs(a(k)));\nend"
        return f"function y = {name}({args})\n    y = {body};\nend{extra}"
    if lang == "julia":
        helpers = _HELPERS["julia"] if used else ""
        return f"{helpers}{name}({args}) = {body}"
    raise ValueError(f"unknown language {lang!r}")


def to_python(model, name: str = "f", protected: bool = True, numpy: bool = False) -> str:
    """Python source (``math`` for scalars, NumPy for arrays with ``numpy=True``)."""
    return to_code(model, "numpy" if numpy else "python", name, protected)


def to_numpy_function(model):
    """A NumPy-vectorized callable ``f(X)`` built with :func:`sympy.lambdify` (no code is executed from text)."""
    import numpy as np
    import sympy as sp

    eq = model if isinstance(model, Equation) else Equation(model)
    syms = [sp.Symbol(n, real=True) for n in eq.feature_names]
    fn = sp.lambdify(syms, eq.sympy(), "numpy")

    def f(X):
        X = np.asarray(X, float)
        return np.broadcast_to(np.asarray(fn(*X.T), float), (len(X),)).copy()

    return f


def to_c(model, name: str = "f", protected: bool = True) -> str:
    """C source of a function ``double f(double x0, ...)``."""
    return to_code(model, "c", name, protected)


def to_matlab(model, name: str = "f", protected: bool = True) -> str:
    """MATLAB/Octave function file (element-wise operators)."""
    return to_code(model, "matlab", name, protected)


def to_julia(model, name: str = "f", protected: bool = True) -> str:
    """Julia one-line function."""
    return to_code(model, "julia", name, protected)


def to_excel(model, cells: dict | Sequence[str], protected: bool = True) -> str:
    """Excel formula with the variables replaced by cell references (``{"T": "A2"}`` or a list)."""
    eq = model if isinstance(model, Equation) else Equation(model)
    if not isinstance(cells, dict):
        cells = dict(zip(eq.feature_names, cells, strict=True))
    names = [cells.get(n, n) for n in eq.feature_names]
    body, _ = _code(eq.expr, names, "excel", protected)
    return "=" + body.replace(" ", "")


def to_latex(model, lhs: str = "y", digits: int = 4) -> str:
    """LaTeX equation ``lhs = ...``."""
    eq = model if isinstance(model, Equation) else Equation(model)
    return eq.latex(digits, lhs=lhs)


_PMML_FUNC = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "exp": "exp",
    "log": "ln",
    "sqrt": "sqrt",
    "abs": "abs",
    "pow": "pow",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "tanh": "tanh",
    "atan": "atan",
    "max": "max",
    "min": "min",
}


def to_pmml(model, path=None, target: str = "y", description: str | None = None) -> str:
    """PMML 4.4 document of the equation.

    The equation becomes a ``DerivedField`` of the ``TransformationDictionary``
    built from ``Apply`` elements (PMML built-in functions), used by a
    ``RegressionModel`` with intercept 0 and coefficient 1. Composite primitives
    are expanded (``square`` as ``pow(x, 2)``, ``neg`` as ``0 - x``, ``logistic``
    and ``gauss`` through ``exp``); protected operators are written as the plain
    functions.
    """
    eq = model if isinstance(model, Equation) else Equation(model)
    names = list(eq.feature_names)
    ns = "http://www.dmg.org/PMML-4_4"
    root = ET.Element("PMML", {"version": "4.4", "xmlns": ns})
    hdr = ET.SubElement(root, "Header", {"copyright": "", "description": description or f"eqdisco equation: {eq}"})
    ET.SubElement(hdr, "Application", {"name": "eqdisco", "version": "1.0"})
    dd = ET.SubElement(root, "DataDictionary", {"numberOfFields": str(len(names) + 1)})
    for n in names:
        ET.SubElement(dd, "DataField", {"name": n, "optype": "continuous", "dataType": "double"})
    ET.SubElement(dd, "DataField", {"name": target, "optype": "continuous", "dataType": "double"})
    td = ET.SubElement(root, "TransformationDictionary")
    df = ET.SubElement(td, "DerivedField", {"name": "equation", "optype": "continuous", "dataType": "double"})

    def const(parent, v):
        ET.SubElement(parent, "Constant", {"dataType": "double"}).text = repr(float(v))

    def build(parent, i):
        nd = eq.expr.nodes[i]
        if nd.kind == VAR:
            ET.SubElement(parent, "FieldRef", {"field": names[nd.value]})
            return
        if nd.kind == CONST:
            const(parent, nd.value)
            return
        name = nd.value.name
        kids = eq.expr.children(i)
        if name in _PMML_FUNC:
            ap = ET.SubElement(parent, "Apply", {"function": _PMML_FUNC[name]})
            for k in kids:
                build(ap, k)
        elif name in ("square", "cube"):
            ap = ET.SubElement(parent, "Apply", {"function": "pow"})
            build(ap, kids[0])
            const(ap, 2 if name == "square" else 3)
        elif name == "neg":
            ap = ET.SubElement(parent, "Apply", {"function": "-"})
            const(ap, 0)
            build(ap, kids[0])
        elif name == "inv":
            ap = ET.SubElement(parent, "Apply", {"function": "/"})
            const(ap, 1)
            build(ap, kids[0])
        elif name == "logistic":
            ap = ET.SubElement(parent, "Apply", {"function": "/"})
            const(ap, 1)
            s = ET.SubElement(ap, "Apply", {"function": "+"})
            const(s, 1)
            e = ET.SubElement(s, "Apply", {"function": "exp"})
            m = ET.SubElement(e, "Apply", {"function": "-"})
            const(m, 0)
            build(m, kids[0])
        elif name == "gauss":
            e = ET.SubElement(parent, "Apply", {"function": "exp"})
            m = ET.SubElement(e, "Apply", {"function": "-"})
            const(m, 0)
            p = ET.SubElement(m, "Apply", {"function": "pow"})
            build(p, kids[0])
            const(p, 2)
        elif name == "aq":
            ap = ET.SubElement(parent, "Apply", {"function": "/"})
            build(ap, kids[0])
            sq = ET.SubElement(ap, "Apply", {"function": "sqrt"})
            s = ET.SubElement(sq, "Apply", {"function": "+"})
            const(s, 1)
            p = ET.SubElement(s, "Apply", {"function": "pow"})
            build(p, kids[1])
            const(p, 2)
        else:
            raise ValueError(f"no PMML mapping for {name!r}")

    build(df, 0)
    rm = ET.SubElement(root, "RegressionModel", {"modelName": "eqdisco", "functionName": "regression"})
    ms = ET.SubElement(rm, "MiningSchema")
    for n in names:
        ET.SubElement(ms, "MiningField", {"name": n})
    ET.SubElement(ms, "MiningField", {"name": target, "usageType": "target"})
    lt = ET.SubElement(rm, "LocalTransformations")
    import copy

    lt.append(copy.deepcopy(df))
    rt = ET.SubElement(rm, "RegressionTable", {"intercept": "0"})
    ET.SubElement(rt, "NumericPredictor", {"name": "equation", "coefficient": "1"})
    ET.indent(root)
    text = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")
    if path is not None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return text
