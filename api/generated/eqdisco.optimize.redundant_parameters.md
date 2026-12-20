> Indices of parameters that can be removed without reducing the Jacobian rank. Greedy elimination: a parameter is redundant if the remaining columns span the same space. The result is one possible set of redundant parameters.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.optimize.redundant_parameters.html

# eqdisco.optimize.redundant_parameters

eqdisco.optimize.redundant_parameters(*expr*, *X*, *theta=None*, *rtol=1e-08*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/optimize.html#redundant_parameters)

Indices of parameters that can be removed without reducing the Jacobian rank.

Greedy elimination: a parameter is redundant if the remaining columns span the same space. The result is one possible set of redundant parameters.
