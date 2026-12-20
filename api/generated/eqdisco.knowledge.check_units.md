> Dimensional analysis of an equation. Units of the variables by name; the key "__target__" gives the unit of the output. Variables without a unit are treated as free.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.check_units.html

# eqdisco.knowledge.check_units

eqdisco.knowledge.check_units(*equation*, *units*, *feature_names=None*, *constants='free'*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/knowledge/units.html#check_units)

Dimensional analysis of an equation.

Parameters:

**equation**`Equation` or `Expression`

**units**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

Units of the variables by name; the key `"__target__"` gives the unit of the output. Variables without a unit are treated as free.

**constants**{“free”, “dimensionless”}

Returns:

[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

`consistent` (bool), `unit` (inferred output unit as a string, or `"free"`), `target` and `violations` (list of messages).

## Examples using `eqdisco.knowledge.check_units`

!

[Physical units: dimensional consistency and Buckingham groups](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/08_knowledge/plot_29_units.html)

Physical units: dimensional consistency and Buckingham groups
