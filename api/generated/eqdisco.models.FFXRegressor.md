> Fast Function Extraction (FFX; McConaghy, 2011). Knots per variable for the hinge bases (0: none). Path points with more bases are ignored. Rule of eqdisco.analysis.pareto.select_model().

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.FFXRegressor.html

# eqdisco.models.FFXRegressor

classeqdisco.models.FFXRegressor(*interactions=True*, *n_knots=3*, *operators=('abs','log','sqrt')*, *l1_ratio=0.95*, *n_alphas=100*, *max_bases=12*, *model_selection='bic'*, *selection_tolerance=0.01*, *feature_names=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/models/sparse.html#FFXRegressor)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator), [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin)

Fast Function Extraction (FFX; McConaghy, 2011).

Bases: $x_j$, $x_j^2$, $\sqrt{|x_j|}$, $|x_j|$, $\ln|x_j|$, hinge functions at quantile knots and (optionally) the pairwise products of the univariate bases. The elastic-net regularization path ([`sklearn.linear_model.enet_path()`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.enet_path.html#sklearn.linear_model.enet_path), `l1_ratio` 0.95 as in FFX) produces models of growing size; the support of every point of the path is refitted by least squares and the non-dominated models (number of bases vs NMSE) form `pareto_front_`.

Parameters:

**interactions**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

**n_knots**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

Knots per variable for the hinge bases (0: none).

**operators**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=(“abs”, “log”, “sqrt”)

**l1_ratio**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.95

**n_alphas**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=100

**max_bases**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=12

Path points with more bases are ignored.

**model_selection**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=”bic”

Rule of `eqdisco.analysis.pareto.select_model()`.

Attributes:

**equation_**`Equation`

**pareto_front_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Equation`

**bases_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Expression`
