> NARX benchmark y(k+1)=dfracy(k)1+y(k)^2+u(k)^3 (Narendra and Parthasarathy, 1990). The input is uniform on [-1, 1] unless given. Returns (u, y). Nonlinear input–output identification with GP-OLS

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.narendra_parthasarathy.html

# eqdisco.datasets.narendra_parthasarathy

eqdisco.datasets.narendra_parthasarathy(*T=600*, *random_state=0*, *noise=0.0*, *u=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/datasets.html#narendra_parthasarathy)

NARX benchmark $y(k+1)=\dfrac{y(k)}{1+y(k)^2}+u(k)^3$ (Narendra and Parthasarathy, 1990).

The input is uniform on $[-1, 1]$ unless given. Returns `(u,y)`.

## Examples using `eqdisco.datasets.narendra_parthasarathy`

!

[Nonlinear input–output identification with GP-OLS](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/06_dynamics/plot_22_narx_gpols.html)

Nonlinear input--output identification with GP-OLS
