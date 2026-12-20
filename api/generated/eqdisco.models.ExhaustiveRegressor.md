> Exhaustive symbolic regression with description-length ranking. Ranking: the description length of eqdisco.fitness.description_length(), or an information criterion.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.ExhaustiveRegressor.html

# eqdisco.models.ExhaustiveRegressor

classeqdisco.models.ExhaustiveRegressor(*functions=('add','sub','mul','div','exp','log','sqrt','square')*, *max_size=7*, *max_params=3*, *criterion='mdl'*, *restarts=1*, *prune_nesting=True*, *max_candidates=200000*, *random_state=None*, *feature_names=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/models/search.html#ExhaustiveRegressor)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator), [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin)

Exhaustive symbolic regression with description-length ranking.

Parameters:

**functions**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=(“add”, “sub”, “mul”, “div”, “exp”, “log”, “sqrt”, “square”)

**max_size**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=7

Largest number of nodes.

**max_params**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

**criterion**{“mdl”, “bic”, “aic”}

Ranking: the description length of [`eqdisco.fitness.description_length()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.fitness.description_length.html#eqdisco.fitness.description_length), or an information criterion.

**restarts**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=1

Additional random starts of the parameter fit.

**prune_nesting**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Attributes:

**results_**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

Every distinct function with its size, parameters, MSE, BIC and description length, ranked by `criterion`.

**equation_**`Equation`

The best function by `criterion`.

**pareto_front_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Equation`

**n_candidates_**[`int`](https://docs.python.org/3/builtins/functions.html#int)
