> Function and terminal sets of a search. Number of input variables n. Function set F; names refer to PRIMITIVES. Variable names (default x0, x1,...). Probability that a random terminal is a constant rather than a variable.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.PrimitiveSet.html

# eqdisco.expr.PrimitiveSet

classeqdisco.expr.PrimitiveSet(*n_features*, *functions=('add','sub','mul','div','sin','cos','exp','log','sqrt','square')*, *feature_names=None*, *p_constant=0.2*, *const_range=(-5.0,5.0)*, *function_weights=None*, *integer_constants=False*, *variable_weights=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#PrimitiveSet)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Function and terminal sets of a search.

Parameters:

**n_features**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Number of input variables $n$.

**functions**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str) or [`Primitive`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.Primitive.html#eqdisco.expr.Primitive)

Function set $\mathcal{F}$; names refer to [`PRIMITIVES`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.PRIMITIVES.html#eqdisco.expr.PRIMITIVES).

**feature_names**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Variable names (default `x0,x1,...`).

**p_constant**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Probability that a random terminal is a constant rather than a variable.

**const_range**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of`[`float`](https://docs.python.org/3/builtins/functions.html#float)

Interval of the uniform distribution of new constants.

**function_weights**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Relative probabilities of drawing each function.

**integer_constants**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Draw integer constants (useful for exact recovery benchmarks).
