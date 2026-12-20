> NARX model identified by any eqdisco regressor. Regressor fitted on the lagged regressors (default GPOLSRegressor). Output order, input order, input delay.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.NARXRegressor.html

# eqdisco.dynamics.NARXRegressor

classeqdisco.dynamics.NARXRegressor(*estimator=None*, *na=2*, *nb=2*, *nk=1*, *input_names=None*, *output_name='y'*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#NARXRegressor)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

NARX model identified by any eqdisco regressor.

Parameters:

**estimator**`estimator`, `optional`

Regressor fitted on the lagged regressors (default `GPOLSRegressor`).

**na, nb, nk**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Output order, input order, input delay.

**input_names**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

**output_name**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=”y”

Attributes:

**estimator_**`the``fitted``regressor`

**equation_**`Equation`

$y(k)$ as a function of the lagged variables.

**regressor_names_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

predict(*u*, *y*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#NARXRegressor.predict)

One-step-ahead prediction from measured outputs (first `t0_` samples are copied).

score(*u*, *y*, *mode='simulation'*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#NARXRegressor.score)

$R^2$ of the free-run simulation (`mode="simulation"`) or of the one-step prediction.

simulate(*u*, *y_init*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#NARXRegressor.simulate)

Free-run simulation: predictions are fed back as past outputs.

Parameters:

**u**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (T,) `or` (`T`, `m`)

Input sequence (`None` for NAR models; then `y_init` sets the length via its own length and the simulation horizon equals `len(y_init)`).

**y_init**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

Initial outputs; its first `t0_` values are used.
