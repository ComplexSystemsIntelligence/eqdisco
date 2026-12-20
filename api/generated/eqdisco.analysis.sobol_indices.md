> First-order and total Sobol indices on independent uniform inputs. model(X) -> y (an Equation or any function of a matrix). Ranges of the inputs; default: the ranges of X.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.sobol_indices.html

# eqdisco.analysis.sobol_indices

eqdisco.analysis.sobol_indices(*model*, *bounds=None*, *X=None*, *n=4096*, *random_state=0*, *feature_names=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/analysis/sensitivity.html#sobol_indices)

First-order and total Sobol indices on independent uniform inputs.

Parameters:

**model**`Equation` or [`callable()`](https://docs.python.org/3/builtins/functions.html#callable)

`model(X)->y` (an `Equation` or any function of a matrix).

**bounds**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n`, 2), `optional`

Ranges of the inputs; default: the ranges of `X`.

**n**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Base sample size; the cost is $n(d+2)$ evaluations.

Returns:

[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

`S1` (first order: share of variance explained by the variable alone) and `ST` (total: including all its interactions). $\sum S_1\le 1$, and $S_T-S_1$ measures interactions.

## Examples using `eqdisco.analysis.sobol_indices`

!

[Sensitivity analysis of a discovered model](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/09_analysis/plot_34_sensitivity.html)

Sensitivity analysis of a discovered model
