> Result of ols_err() and forward_ols(). ERR of every regressor in the original column order (0 if not selected). Least-squares weights w (0 if not selected).

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.ols.OLSResult.html

# eqdisco.ols.OLSResult

classeqdisco.ols.OLSResult(*err*, *coef*, *intercept*, *order*, *r2*, *history=<factory>*, *criterion=<factory>*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/ols.html#OLSResult)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Result of [`ols_err()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.ols.ols_err.html#eqdisco.ols.ols_err) and [`forward_ols()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.ols.forward_ols.html#eqdisco.ols.forward_ols).

Attributes:

**err**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (m,)

ERR of every regressor in the original column order (0 if not selected).

**coef**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (m,)

Least-squares weights $\mathbf{w}$ (0 if not selected).

**intercept**[`float`](https://docs.python.org/3/builtins/functions.html#float)

$w_0$ (0 without intercept).

**order**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int)

Columns in the order in which they were orthogonalized (selected).

**r2**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Sum of the ERR values (the $R^2$ of the model when an intercept is used).

**history**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`float`](https://docs.python.org/3/builtins/functions.html#float)

Cumulative ERR after each step (forward selection only).
