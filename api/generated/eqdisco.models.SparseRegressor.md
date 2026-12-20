> Sparse regression over a library of candidate terms. Candidate terms; by default make_library() with degree and functions. stlsq – thresholded least squares with threshold;

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.SparseRegressor.html

# eqdisco.models.SparseRegressor

classeqdisco.models.SparseRegressor(*library=None*, *degree=2*, *functions=()*, *interactions=True*, *method='stlsq'*, *threshold=0.05*, *ridge=0.0*, *max_terms=None*, *criterion='bic'*, *err_tol=0.0001*, *feature_names=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/models/sparse.html#SparseRegressor)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator), [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin)

Sparse regression over a library of candidate terms.

Parameters:

**library**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Expression` or [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Candidate terms; by default [`make_library()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.make_library.html#eqdisco.models.make_library) with `degree` and `functions`.

**degree**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2

**functions**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=()

**interactions**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

**method**{“stlsq”, “lasso”, “frols”, “best_subset”}

- `stlsq` – thresholded least squares with `threshold`;

- `lasso` – [`sklearn.linear_model.LassoCV`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LassoCV.html#sklearn.linear_model.LassoCV) and refit of the support;

- `frols` – forward orthogonal least squares, stopped by `criterion`;

- `best_subset` – all subsets of up to `max_terms` terms, minimum BIC.

**threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.05

**ridge**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.0

**max_terms**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

**criterion**{“bic”, “aic”, “err”}, default=”bic”

Stopping rule of `frols`.

Attributes:

**equation_**`Equation`

**terms_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Expression`

The library.

**coef_, intercept_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [`float`](https://docs.python.org/3/builtins/functions.html#float)

**support_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)
