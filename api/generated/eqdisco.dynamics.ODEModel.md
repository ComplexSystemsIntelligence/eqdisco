> A system of identified ODEs dot z_i = g_i(mathbf z, mathbf u). Right-hand side of each state equation; their variables are the states followed by the inputs.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.ODEModel.html

# eqdisco.dynamics.ODEModel

classeqdisco.dynamics.ODEModel(*equations*, *state_names*, *input_names=()*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#ODEModel)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A system of identified ODEs $\dot z_i = g_i(\mathbf z, \mathbf u)$.

Parameters:

**equations**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Equation`

Right-hand side of each state equation; their variables are the states followed by the inputs.

**state_names, input_names**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

simulate(*z0*, *t*, *u=None*, ***kw*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#ODEModel.simulate)

Trajectory from the initial state `z0` at times `t`.
