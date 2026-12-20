> A constraint on the model or on one of its partial derivatives. increasing: partial f/partial x_j≥ 0; convex: partial^2 f/partial x_j^2≥0; nonnegative: f≥ 0; bounded: lower ≤ f≤ upper.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.ShapeConstraint.html

# eqdisco.knowledge.ShapeConstraint

classeqdisco.knowledge.ShapeConstraint(*kind*, *variable=None*, *lower=None*, *upper=None*, *domain=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/knowledge/constraints.html#ShapeConstraint)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A constraint on the model or on one of its partial derivatives.

Parameters:

**kind**{“increasing”, “decreasing”, “convex”, “concave”, “nonnegative”, “nonpositive”, “bounded”}

`increasing`: $\partial f/\partial x_j\ge 0$; `convex`: $\partial^2 f/\partial x_j^2\ge0$; `nonnegative`: $f\ge 0$; `bounded`: `lower`$\le f\le$`upper`.

**variable**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str) or [`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

The variable of the derivative (not needed for value constraints).

**lower, upper**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Bounds of `bounded`.

**domain**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of``arrays`, `optional`

`(lower_corner,upper_corner)` of the box on which the constraint must hold; default: the range of the training data.

## Examples using `eqdisco.knowledge.ShapeConstraint`

!

[Shape constraints for safe extrapolation](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/08_knowledge/plot_30_shape_constraints.html)

Shape constraints for safe extrapolation
