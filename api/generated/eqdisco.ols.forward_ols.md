> Forward regression with orthogonal least squares (FROLS). At every step the candidate whose orthogonal part explains the largest share of the remaining output energy (largest ERR) is added.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.ols.forward_ols.html

# eqdisco.ols.forward_ols

eqdisco.ols.forward_ols(*Phi*, *y*, *max_terms=None*, *err_tol=0.0001*, *criterion='err'*, *intercept=True*, *forced=None*, *tol=1e-10*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/ols.html#forward_ols)

Forward regression with orthogonal least squares (FROLS).

At every step the candidate whose orthogonal part explains the largest share of the remaining output energy (largest ERR) is added.

Parameters:

**Phi, y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)

**max_terms**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Upper limit of the number of selected terms.

**err_tol**[`float`](https://docs.python.org/3/builtins/functions.html#float)

`criterion="err"`: stop when the best remaining candidate adds less than `err_tol` (ERR is a share of the output energy).

**criterion**{“err”, “bic”, “aic”}

Stopping rule: the ERR threshold, or the minimum of the Bayesian/Akaike information criterion along the selection path.

**forced**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Columns that enter first, in this order.

## Examples using `eqdisco.ols.forward_ols`

!

[Orthogonal least squares and the error reduction ratio](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/03_gpols/plot_11_ols_err.html)

Orthogonal least squares and the error reduction ratio
