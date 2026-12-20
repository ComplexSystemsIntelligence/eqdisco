> Cooperative GP whose population is a library of terms selected by OLS (new in eqdisco). Size of the shared library of basis functions. Maximum number of terms of the model.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.CooperativeOLSRegressor.html

# eqdisco.models.CooperativeOLSRegressor

classeqdisco.models.CooperativeOLSRegressor(*population_size=200*, *generations=40*, *max_terms=8*, *criterion='bic'*, *functions=('add','sub','mul','div','sin','cos','exp','log','sqrt','square')*, *init_depth=(1,3)*, *max_depth=5*, *max_size=15*, *tournament_size=4*, *p_crossover=0.6*, *size_penalty=0.002*, *p_constant=0.1*, *const_range=(-3.0,3.0)*, *feature_names=None*, *random_state=None*, *verbose=0*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/models/cooperative.html#CooperativeOLSRegressor)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator), [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin)

Cooperative GP whose population is a library of terms selected by OLS (new in eqdisco).

Parameters:

**population_size**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=200

Size of the shared library of basis functions.

**generations**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=40

**max_terms**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=8

Maximum number of terms of the model.

**criterion**{“bic”, “aic”, “err”}, default=”bic”

Stopping rule of the forward selection.

**functions**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

**init_depth**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int), default=(1, 3)

**max_depth, max_size**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Limits of a basis function.

**tournament_size**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=4

**p_crossover**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.6

**size_penalty**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.002

Fitness penalty per node of a basis function (favors short terms).

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Attributes:

**equation_**`Equation`

The best model found (lowest BIC over the generations).

**pareto_front_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Equation`

Nested models of the forward selection paths (union over generations, non-dominated).

**terms_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Expression`

Terms of `equation_`.

**history_**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)
