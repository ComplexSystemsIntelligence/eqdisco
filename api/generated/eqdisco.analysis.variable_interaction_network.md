> Variables linked by their joint occurrence inside nonlinear subtrees. For every function node that is not linear (not add, sub, neg), all pairs of distinct variables below it interact.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.variable_interaction_network.html

# eqdisco.analysis.variable_interaction_network

eqdisco.analysis.variable_interaction_network(*models*, *feature_names=None*, *weights=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/analysis/building_blocks.html#variable_interaction_network)

Variables linked by their joint occurrence inside nonlinear subtrees.

For every function node that is not linear (not `add`, `sub`, `neg`), all pairs of distinct variables below it interact. Node attribute `frequency`: share of models that use the variable; edge attribute `weight`: share of models in which the pair interacts (optionally weighted by `weights`, e.g. the $R^2$ of each model).

## Examples using `eqdisco.analysis.variable_interaction_network`

!

[Building blocks and variable interactions](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/09_analysis/plot_35_building_blocks.html)

Building blocks and variable interactions
