> Regressor matrix of a NARX model. Input sequence(s); None for an autonomous (NAR) model. Output order, input order and input delay (n_k≥ 0). Rows [y(t-1),…,y(t-n_a),u(t-n_k),…] for t=t_0,…,T-1.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.lagged_regressors.html

# eqdisco.dynamics.lagged_regressors

eqdisco.dynamics.lagged_regressors(*u*, *y*, *na=2*, *nb=2*, *nk=1*, *input_names=None*, *output_name='y'*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#lagged_regressors)

Regressor matrix of a NARX model.

Parameters:

**u**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (T,) `or` (`T`, `m`)

Input sequence(s); `None` for an autonomous (NAR) model.

**y**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (T,)

Output sequence.

**na, nb, nk**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Output order, input order and input delay ($n_k\ge 0$).

Returns:

**Phi**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`T` - `t0`, `na` + `m` * `nb`)

Rows $[y(t-1),\dots,y(t-n_a),u(t-n_k),\dots]$ for $t=t_0,\dots,T-1$.

**target**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`T` - t0,)

**names**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

Column names such as `"y(k-1)"` and `"u(k-2)"`.

**t0**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Index of the first predicted sample.
