> Share of the domain where each constraint is violated. method="interval" uses interval arithmetic on the symbolic derivative over splits boxes (falls back to sampling when the derivative cannot be expressed);

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.check_constraints.html

# eqdisco.knowledge.check_constraints

eqdisco.knowledge.check_constraints(*equation*, *constraints*, *X=None*, *method='interval'*, *splits=64*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/knowledge/constraints.html#check_constraints)

Share of the domain where each constraint is violated.

`method="interval"` uses interval arithmetic on the symbolic derivative over `splits` boxes (falls back to sampling when the derivative cannot be expressed); `"sampling"` uses finite differences at random points. The default domain is the range of `X`.

## Examples using `eqdisco.knowledge.check_constraints`

!

[Shape constraints for safe extrapolation](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/08_knowledge/plot_30_shape_constraints.html)

Shape constraints for safe extrapolation
