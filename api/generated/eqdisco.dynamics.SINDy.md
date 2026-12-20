> Sparse identification of nonlinear dynamics (Brunton, Proctor and Kutz, 2016). Each derivative dot z_i is regressed on a library Theta(mathbf Z) of candidate terms by a sparse solver.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.SINDy.html

# eqdisco.dynamics.SINDy

classeqdisco.dynamics.SINDy(*degree=2*, *functions=()*, *library=None*, *method='stlsq'*, *threshold=0.1*, *ridge=0.0*, *normalize=True*, *derivative_method='finite_difference'*, *window=None*, *feature_names=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#SINDy)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Sparse identification of nonlinear dynamics (Brunton, Proctor and Kutz, 2016).

Each derivative $\dot z_i$ is regressed on a library $\Theta(\mathbf Z)$ of candidate terms by a sparse solver.

Parameters:

**degree**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2

Degree of the polynomial library.

**functions**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=()

Unary functions of the states added to the library.

**library**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list), `optional`

Explicit library (expressions or strings over the state and input names).

**method**{“stlsq”, “frols”, “lasso”}

**threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.1

STLSQ threshold (on coefficients scaled by the standard deviations of the term and of the derivative when `normalize`; on raw coefficients otherwise).

**ridge**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.0

**normalize**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

**derivative_method**{“finite_difference”, “savgol”, “spline”}

Derivative estimate when `t` is given (finite differences, as in PySINDy; use `"savgol"` or `"spline"` for noisy data).

**window**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

**feature_names**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Names of the states (then of the inputs).

Attributes:

**model_**[`ODEModel`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.ODEModel.html#eqdisco.dynamics.ODEModel)

**equations_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Equation`

**coef_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`d`, `m`)

**terms_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Expression`

fit(*Z*, *t=None*, *dZ=None*, *U=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#SINDy.fit)

Fit from states `Z` (T, d) and times `t` or derivatives `dZ`; `U` optional inputs.

predict(*Z*, *U=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#SINDy.predict)

Derivatives predicted by the model.

score(*Z*, *t=None*, *dZ=None*, *U=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#SINDy.score)

Mean $R^2$ of the derivatives.
