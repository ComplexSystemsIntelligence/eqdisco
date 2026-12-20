> ERR of every regressor, orthogonalized in a given order (modified Gram–Schmidt). Order of orthogonalization (default: column order). The ERR of a term depends on the order: it measures what the term adds to the terms before it.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.ols.ols_err.html

# eqdisco.ols.ols_err

eqdisco.ols.ols_err(*Phi*, *y*, *order=None*, *intercept=True*, *tol=1e-10*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/ols.html#ols_err)

ERR of every regressor, orthogonalized in a given order (modified Gram–Schmidt).

Parameters:

**Phi**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`N`, `m`)

Regressor matrix.

**y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (N,)

**order**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Order of orthogonalization (default: column order). The ERR of a term depends on the order: it measures what the term adds to the terms before it.

**intercept**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Center `y` and the regressors (the ERR values then sum to $R^2$).

**tol**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Columns whose orthogonal part has relative energy below `tol` are treated as linearly dependent (ERR and weight 0).

## Examples using `eqdisco.ols.ols_err`

!

[Orthogonal least squares and the error reduction ratio](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/03_gpols/plot_11_ols_err.html)

Orthogonal least squares and the error reduction ratio
