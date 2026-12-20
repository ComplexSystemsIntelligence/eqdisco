> Absolute error of every individual on every training case. Threshold per case; "mad" uses the median absolute deviation of the errors of the population on that case (semi-dynamic ε-lexicase).

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.selection.epsilon_lexicase.html

# eqdisco.selection.epsilon_lexicase

eqdisco.selection.epsilon_lexicase(*errors*, *n*, *rng*, *epsilon='mad'*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/selection.html#epsilon_lexicase)

ε-lexicase selection.

Parameters:

**errors**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`P`, `N`)

Absolute error of every individual on every training case.

**n**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Number of selections.

**epsilon**“mad”, [`float`](https://docs.python.org/3/builtins/functions.html#float) or [`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (N,)

Threshold per case; `"mad"` uses the median absolute deviation of the errors of the population on that case (semi-dynamic ε-lexicase).

**Each selection shuffles the cases and keeps, case by case, the individuals**

**whose error is within ε of the best remaining error.**
