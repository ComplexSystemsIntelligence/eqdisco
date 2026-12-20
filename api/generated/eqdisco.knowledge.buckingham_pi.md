> Dimensionless groups of the variables (Buckingham Pi theorem). Units by variable name (the target may be included under target). One dictionary per group: {variable: exponent} with rational exponents (as floats).

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.buckingham_pi.html

# eqdisco.knowledge.buckingham_pi

eqdisco.knowledge.buckingham_pi(*units*, *target='__target__'*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/knowledge/units.html#buckingham_pi)

Dimensionless groups of the variables (Buckingham $\Pi$ theorem).

Parameters:

**units**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

Units by variable name (the target may be included under `target`).

Returns:

[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

One dictionary per group: `{variable:exponent}` with rational exponents (as floats). If the target is included, the first group contains it with exponent 1, so that the relation can be written as $\Pi_0 = \phi(\Pi_1,\dots)$.

## Examples using `eqdisco.knowledge.buckingham_pi`

!

[Physical units: dimensional consistency and Buckingham groups](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/08_knowledge/plot_29_units.html)

Physical units: dimensional consistency and Buckingham groups
