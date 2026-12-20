> Symbolic expressions: primitives, prefix trees, evaluation and conversion. An expression is stored as a prefix (Polish) sequence of Node objects.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/expr.html

# Expressions

Symbolic expressions: primitives, prefix trees, evaluation and conversion.

An expression is stored as a *prefix* (Polish) sequence of [`Node`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.Node.html#eqdisco.expr.Node) objects. A node is a function (a [`Primitive`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.Primitive.html#eqdisco.expr.Primitive) with arity $\ge 1$), a variable (column index of $\mathbf{X}$) or a constant. Constants are numeric parameters $\boldsymbol\theta$ unless they are marked `fixed`.

The module provides vectorized evaluation, forward-mode differentiation with respect to the parameters (the Jacobian used by Levenberg–Marquardt fitting), interval evaluation (used by shape constraints and safety checks), conversion to SymPy, strings and LaTeX, and parsing from strings or SymPy expressions.

## Examples

```
>>> import numpy as np
>>> from eqdisco.expr import Expression, PrimitiveSet
>>> pset = PrimitiveSet(n_features=2)
>>> e = Expression.from_string("2.5*x0 + sin(x1)", pset)
>>> e.size, e.depth, e.n_params
(6, 2, 1)
>>> X = np.array([[1.0, 0.0], [2.0, np.pi / 2]])
>>> np.round(e.evaluate(X), 6)
array([2.5, 6. ])

```

Prefix-tree expressions, primitives and primitive sets, evaluation, Jacobians, intervals, SymPy.

## Classes

| [`Primitive`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.Primitive.html#eqdisco.expr.Primitive)(name, arity, func, sympy[, deriv, ...]) | A function node of an expression. |
|---|---|
| [`Node`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.Node.html#eqdisco.expr.Node)(kind, value[, fixed]) | One node of a prefix expression. |
| [`PrimitiveSet`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.PrimitiveSet.html#eqdisco.expr.PrimitiveSet)(n_features[, functions, ...]) | Function and terminal sets of a search. |
| [`Expression`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.Expression.html#eqdisco.expr.Expression)(nodes[, feature_names]) | A symbolic expression stored as a prefix sequence of [`Node`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.Node.html#eqdisco.expr.Node). |

## Functions

| [`register_primitive`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.register_primitive.html#eqdisco.expr.register_primitive)(primitive) | Add a user-defined primitive to the registry (used by parsing and JSON loading). |
|---|---|
| [`subtree_end`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.subtree_end.html#eqdisco.expr.subtree_end)(nodes, start) | Index one past the last node of the subtree rooted at `nodes[start]`. |
| [`check_safe_text`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.check_safe_text.html#eqdisco.expr.check_safe_text)(text, names) | Reject text that is not a plain arithmetic expression over known names. |

## Constants

| [`FUNC`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.FUNC.html#eqdisco.expr.FUNC) | int([x]) -> integer int(x, base=10) -> integer |
|---|---|
| [`VAR`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.VAR.html#eqdisco.expr.VAR) | int([x]) -> integer int(x, base=10) -> integer |
| [`CONST`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.CONST.html#eqdisco.expr.CONST) | int([x]) -> integer int(x, base=10) -> integer |
| [`PRIMITIVES`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.PRIMITIVES.html#eqdisco.expr.PRIMITIVES) | Registry of the built-in primitives, by name. |
| [`DEFAULT_FUNCTIONS`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.DEFAULT_FUNCTIONS.html#eqdisco.expr.DEFAULT_FUNCTIONS) | Function set used when none is given. |
