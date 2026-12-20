> When the right-hand side is not a sparse combination of library terms, any symbolic regressor can be fitted to the estimated derivatives, one state at a time (SymbolicODE).

Source: https://complexsystemsintelligence.github.io/eqdisco/auto_examples/06_dynamics/plot_25_symbolic_ode.html

# Differential equations by genetic programming

When the right-hand side is not a sparse combination of library terms, any symbolic regressor can be fitted to the estimated derivatives, one state at a time (`SymbolicODE`). The predator–prey model of Lotka and Volterra, $\dot x=ax-bxy$, $\dot y=dxy-cy$, is identified from a noisy trajectory: the derivatives are estimated by a smoothing spline, the equations by genetic programming with parameter optimization.

```Python
import matplotlib.pyplot as plt
import numpy as np

import eqdisco as eq
from eqdisco.datasets import [lotka_volterra](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.lotka_volterra.html#eqdisco.datasets.lotka_volterra)

t, Z = [lotka_volterra](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.lotka_volterra.html#eqdisco.datasets.lotka_volterra)(T=30, dt=0.05, noise=0.005)

```

## Identification

```Python
gp = eq.SymbolicRegressor(population_size=250, generations=25, functions=("add", "sub", "mul"), optimize="lm", random_state=0)
ode = eq.SymbolicODE(gp, derivative_method="spline", feature_names=["prey", "predator"]).fit(Z, t)
print(ode.model_)
Zs = ode.simulate(Z[0], t)
fig, axs = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(10, 3.4))
for j, name in enumerate(["prey", "predator"]):
    axs[0].plot(t, Z[:, j], color=[eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO)[j], lw=1, alpha=0.6, label=f"{name} (data)")
    axs[0].plot(t, Zs[:, j], color=[eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO)[j], lw=1.5, ls="--", label=f"{name} (model)")
axs[0].set_xlabel("time")
axs[0].legend(frameon=False, fontsize=7, ncol=2)
[eq.viz.plot_phase_portrait](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.plot_phase_portrait.html#eqdisco.viz.plot_phase_portrait)(Z, Zs, ax=axs[1], names=["prey", "predator"])
fig.tight_layout()

```

![plot 25 symbolic ode](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_25_symbolic_ode_001.png)

```
dprey/dt = 0.0005015 - 0.2001 * (predator - 2.5) * (prey + prey)
dpredator/dt = -0.0003407 - 0.0997 * predator * (4.004 - prey)

```

## Parameter study: derivative estimators under noise

```Python
from eqdisco.dynamics import [derivative](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.derivative.html#eqdisco.dynamics.derivative)  # noqa: E402

true = [np.column_stack](https://numpy.org/doc/stable/reference/generated/numpy.column_stack.html#numpy.column_stack)([1.0 * Z[:, 0] - 0.4 * Z[:, 0] * Z[:, 1], 0.1 * Z[:, 0] * Z[:, 1] - 0.4 * Z[:, 1]])
noises = [0.0, 0.005, 0.02, 0.05]
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.8, 3.2))
for k, m in enumerate(("finite_difference", "savgol", "spline")):
    err = 
    for nz in noises:
        tn, Zn = [lotka_volterra](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.lotka_volterra.html#eqdisco.datasets.lotka_volterra)(T=30, dt=0.05, noise=nz, random_state=2)
        _, Z0 = [lotka_volterra](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.lotka_volterra.html#eqdisco.datasets.lotka_volterra)(T=30, dt=0.05)
        tr = [np.column_stack](https://numpy.org/doc/stable/reference/generated/numpy.column_stack.html#numpy.column_stack)([1.0 * Z0[:, 0] - 0.4 * Z0[:, 0] * Z0[:, 1], 0.1 * Z0[:, 0] * Z0[:, 1] - 0.4 * Z0[:, 1]])
        d = [derivative](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.derivative.html#eqdisco.dynamics.derivative)(Zn, tn, m, window=15)
        err.append([np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)((d - tr) ** 2)) / [np.std](https://numpy.org/doc/stable/reference/generated/numpy.std.html#numpy.std)(tr))
    print(m, "noise", noises, "relative RMS derivative error", [np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)(err, 3).tolist())
    ax.plot(noises, err, "o-", color=[eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO)[k], label=m)
ax.set_xlabel("noise level")
ax.set_ylabel("relative RMS error of the derivative")
ax.legend(frameon=False, fontsize=8)
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 25 symbolic ode](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_25_symbolic_ode_002.png)

```
finite_difference noise [0.0, 0.005, 0.02, 0.05] relative RMS derivative error [0.001, 0.089, 0.357, 0.892]
savgol noise [0.0, 0.005, 0.02, 0.05] relative RMS derivative error [0.004, 0.02, 0.079, 0.196]
spline noise [0.0, 0.005, 0.02, 0.05] relative RMS derivative error [0.001, 0.016, 0.038, 0.066]

```

**Total running time of the script:** (0 minutes 14.023 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
