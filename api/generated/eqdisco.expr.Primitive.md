> A function node of an expression. Unique name, used in strings, JSON files and exporters. Number of arguments (1 or 2 for the built-in primitives). Vectorized NumPy implementation; must not raise for finite inputs.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.Primitive.html

# eqdisco.expr.Primitive

classeqdisco.expr.Primitive(*name*, *arity*, *func*, *sympy*, *deriv=None*, *interval=None*, *complexity=1.0*, *commutative=False*, *symbol=None*, *precedence=10*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Primitive)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A function node of an expression.

Parameters:

**name**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

Unique name, used in strings, JSON files and exporters.

**arity**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Number of arguments (1 or 2 for the built-in primitives).

**func**[`callable()`](https://docs.python.org/3/builtins/functions.html#callable)

Vectorized NumPy implementation; must not raise for finite inputs.

**sympy**[`callable()`](https://docs.python.org/3/builtins/functions.html#callable)

Builds the SymPy expression from SymPy arguments.

**deriv**[`callable()`](https://docs.python.org/3/builtins/functions.html#callable), `optional`

`deriv(args,value)->tuple` of the partial derivatives with respect to each argument (arrays or scalars), used for the parameter Jacobian.

**interval**[`callable()`](https://docs.python.org/3/builtins/functions.html#callable), `optional`

`interval(lo_args,hi_args)->(lo,hi)`; elementwise bounds of the function over boxes, used by shape constraints.

**complexity**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Weight of the node in the weighted complexity measure.

**commutative**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

True for symmetric binary functions (add, mul, max, min).

**symbol**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Infix operator used by the string printer (`"+"` for add).
