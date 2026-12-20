> Time derivative of sampled signals. Sample times or the (constant) sampling period. Savitzky–Golay local polynomial fit (uniform sampling;

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.derivative.html

# eqdisco.dynamics.derivative

eqdisco.dynamics.derivative(*x*, *t*, *method='savgol'*, *window=None*, *order=3*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#derivative)

Time derivative of sampled signals.

Parameters:

**x**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (T,) `or` (`T`, `d`)

**t**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (T,) `or`[`float`](https://docs.python.org/3/builtins/functions.html#float)

Sample times or the (constant) sampling period.

**method**{“savgol”, “finite_difference”, “spline”}

Savitzky–Golay local polynomial fit (uniform sampling; robust to noise), second-order central differences, or the derivative of a smoothing spline ([`scipy.interpolate.make_smoothing_spline()`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.make_smoothing_spline.html#scipy.interpolate.make_smoothing_spline), smoothing chosen by generalized cross-validation).

**window**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Savitzky–Golay window (odd); default $2\max(\text{order}, \lfloor T/400\rfloor)+1$.

## Examples using `eqdisco.dynamics.derivative`

!

[Differential equations by genetic programming](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/06_dynamics/plot_25_symbolic_ode.html)

Differential equations by genetic programming
