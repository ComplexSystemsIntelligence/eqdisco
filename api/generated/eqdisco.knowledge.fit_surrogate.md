> Smooth neural-network surrogate of the data (standardized inputs and output). Returns a callable f(X). Smoothness matters: the tests compare function values at nearby points, which piecewise-constant models (trees) cannot support.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.fit_surrogate.html

# eqdisco.knowledge.fit_surrogate

eqdisco.knowledge.fit_surrogate(*X*, *y*, *hidden=(64,64)*, *random_state=0*, *max_iter=3000*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/knowledge/symmetry.html#fit_surrogate)

Smooth neural-network surrogate of the data (standardized inputs and output).

Returns a callable `f(X)`. Smoothness matters: the tests compare function values at nearby points, which piecewise-constant models (trees) cannot support.

## Examples using `eqdisco.knowledge.fit_surrogate`

!

[Separability and symmetries detected from data](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/08_knowledge/plot_31_symmetry.html)

Separability and symmetries detected from data
