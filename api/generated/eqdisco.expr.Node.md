> One node of a prefix expression. kind is FUNC, VAR or CONST; value is the Primitive, the column index or the numeric value; fixed marks constants that are not parameters.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.Node.html

# eqdisco.expr.Node

classeqdisco.expr.Node(*kind*, *value*, *fixed=False*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Node)

Bases: [`NamedTuple`](https://docs.python.org/3/library/typing.html#typing.NamedTuple)

One node of a prefix expression.

`kind` is [`FUNC`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.FUNC.html#eqdisco.expr.FUNC), [`VAR`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.VAR.html#eqdisco.expr.VAR) or [`CONST`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.CONST.html#eqdisco.expr.CONST); `value` is the [`Primitive`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.Primitive.html#eqdisco.expr.Primitive), the column index or the numeric value; `fixed` marks constants that are not parameters.

fixed

Alias for field number 2

key()[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Node.key)

Hashable identity used for deduplication and canonical forms.

kind

Alias for field number 0

value

Alias for field number 1
