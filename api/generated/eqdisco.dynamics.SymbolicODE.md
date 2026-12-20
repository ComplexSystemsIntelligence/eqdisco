> ODE identification with any symbolic regressor, one state equation at a time. Default SymbolicRegressor with a moderate budget.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.SymbolicODE.html

# eqdisco.dynamics.SymbolicODE

classeqdisco.dynamics.SymbolicODE(*estimator=None*, *derivative_method='finite_difference'*, *window=None*, *feature_names=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#SymbolicODE)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

ODE identification with any symbolic regressor, one state equation at a time.

Parameters:

**estimator**`estimator`, `optional`

Default `SymbolicRegressor` with a moderate budget.

**derivative_method, window**`see`[`derivative()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.derivative.html#eqdisco.dynamics.derivative)

**feature_names**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Attributes:

**model_**[`ODEModel`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.ODEModel.html#eqdisco.dynamics.ODEModel)

**estimators_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)
