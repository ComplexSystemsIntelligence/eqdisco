> Bootstrap ensemble of any eqdisco regressor. A regressor with an equation_ attribute after fitting (default SymbolicRegressor with a small budget). Size of each bootstrap sample as a share of the data.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.SymbolicEnsemble.html

# eqdisco.models.SymbolicEnsemble

classeqdisco.models.SymbolicEnsemble(*estimator=None*, *n_estimators=10*, *max_samples=1.0*, *aggregate='median'*, *random_state=None*, *feature_names=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/models/ensemble.html#SymbolicEnsemble)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator), [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin)

Bootstrap ensemble of any eqdisco regressor.

Parameters:

**estimator**`estimator`, `optional`

A regressor with an `equation_` attribute after fitting (default `SymbolicRegressor` with a small budget).

**n_estimators**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=10

**max_samples**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1.0

Size of each bootstrap sample as a share of the data.

**aggregate**{“mean”, “median”}

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Attributes:

**estimators_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)

**equations_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Equation`

predict_all(*X*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/models/ensemble.html#SymbolicEnsemble.predict_all)

Predictions of every member, shape (n_estimators, N).

predict_interval(*X*, *coverage=0.9*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/models/ensemble.html#SymbolicEnsemble.predict_interval)

Lower and upper quantiles of the member predictions (model uncertainty only).

structure_frequency(*min_support=0.3*, *max_size=9*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/models/ensemble.html#SymbolicEnsemble.structure_frequency)

Building blocks shared by the members (`eqdisco.analysis.building_blocks.frequent_building_blocks()`).

variable_frequency()[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/models/ensemble.html#SymbolicEnsemble.variable_frequency)

Share of members that use each variable.
