> Cluster equations into families of (nearly) equivalent models. Distance at which the dendrogram is cut (ignored if n_families).

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.model_families.html

# eqdisco.analysis.model_families

eqdisco.analysis.model_families(*equations*, *X*, *y=None*, *threshold=0.05*, *n_families=None*, *metric='nrmse'*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/analysis/families.html#model_families)

Cluster equations into families of (nearly) equivalent models.

Parameters:

**threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Distance at which the dendrogram is cut (ignored if `n_families`).

**n_families**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Returns:

**labels**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int)

Family of every equation (0 = family of the most accurate model… ordered by the error of their best member when `y` is given).

**table**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

One row per family: size, representative (simplest member), its complexity, the best error in the family.

**linkage**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

The SciPy linkage matrix (for [`scipy.cluster.hierarchy.dendrogram()`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.dendrogram.html#scipy.cluster.hierarchy.dendrogram)).

## Examples using `eqdisco.analysis.model_families`

!

[Model families: how many different models do the data support? (new in eqdisco)](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/09_analysis/plot_36_model_families.html)

Model families: how many different models do the data support? (new in eqdisco)
