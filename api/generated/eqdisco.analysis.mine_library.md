> Frequent building blocks as expressions with free parameters (library learning). Blocks are taken from the most frequent ones that contain at least one variable; within each block the parameters keep the values of one occurrence.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.mine_library.html

# eqdisco.analysis.mine_library

eqdisco.analysis.mine_library(*models*, *max_blocks=10*, *min_support=0.15*, *min_size=3*, *max_size=9*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/analysis/building_blocks.html#mine_library)

Frequent building blocks as expressions with free parameters (library learning).

Blocks are taken from the most frequent ones that contain at least one variable; within each block the parameters keep the values of one occurrence. The library is used by [`SymbolicRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.SymbolicRegressor.html#eqdisco.models.SymbolicRegressor) with `library_learning=True` to insert useful subtrees into new offspring (**new in eqdisco**).

## Examples using `eqdisco.analysis.mine_library`

!

[Library learning: reusing building blocks (new in eqdisco)](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/02_gp/plot_10_library_learning.html)

Library learning: reusing building blocks (new in eqdisco)
