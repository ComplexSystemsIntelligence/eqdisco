> Which lags matter? For every pair of orders (n_a, n_b), narx_order_scan() builds a second-degree polynomial NARX library and selects terms by forward orthogonal least squares with the Bayesian information criterion – the…

Source: https://complexsystemsintelligence.github.io/eqdisco/auto_examples/06_dynamics/plot_23_order_selection.html

# Model order selection for NARX models

Which lags matter? For every pair of orders $(n_a, n_b)$, [`narx_order_scan()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.narx_order_scan.html#eqdisco.dynamics.narx_order_scan) builds a second-degree polynomial NARX library and selects terms by forward orthogonal least squares with the Bayesian information criterion – the classical FROLS approach of the NARMAX literature (Billings, 2013). The system is a second-order Hammerstein model with a quadratic input nonlinearity and equation-error noise, so the scan should point to $n_a=2$. With measurement noise on the output instead, the equation error becomes colored and higher orders are selected to compensate – the parameter study shows the effect.

```Python
import matplotlib.pyplot as plt
import numpy as np

import eqdisco as eq
from eqdisco.dynamics import [narx_order_scan](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.narx_order_scan.html#eqdisco.dynamics.narx_order_scan)

rng = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(1)
T = 500
u = rng.uniform(-1, 1, T)
v = u + 0.5 * u**2
e = 0.01 * rng.normal(size=T)
y = [np.zeros](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html#numpy.zeros)(T)
for k in range(2, T):
    y[k] = 1.2 * y[k - 1] - 0.5 * y[k - 2] + 0.4 * v[k - 1] + e[k]

```

## The scan

```Python
scan = [narx_order_scan](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.narx_order_scan.html#eqdisco.dynamics.narx_order_scan)(u, y, max_na=4, max_nb=3, degree=2)
print(scan.head(5)[["na", "nb", "n_terms", "r2", "bic", "terms"]])
M = scan.pivot(index="na", columns="nb", values="bic")
fig, axs = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(10, 3.4))
im = axs[0].imshow(M.to_numpy(), cmap="Blues_r", aspect="auto")
axs[0].set_xticks(range(M.shape[1]))
axs[0].set_xticklabels(M.columns)
axs[0].set_yticks(range(M.shape[0]))
axs[0].set_yticklabels(M.index)
axs[0].set_xlabel("input order $n_b$")
axs[0].set_ylabel("output order $n_a$")
fig.colorbar(im, ax=axs[0], label="BIC")
best = scan.iloc[0]
m = eq.NARXRegressor(eq.SparseRegressor(degree=2, method="frols"), na=int(best["na"]), nb=int(best["nb"])).fit(u[:300], y[:300])
[eq.viz.plot_simulation](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.plot_simulation.html#eqdisco.viz.plot_simulation)([np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(200), y[300:], m.simulate(u[300:], y[300:]), ax=axs[1], labels=("measured", f"free run, na={int(best['na'])}, nb={int(best['nb'])}"))
fig.tight_layout()

```

![plot 23 order selection](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_23_order_selection_001.png)

```
   na  nb  n_terms        r2          bic                             terms
0   2   1        4  0.999503 -3089.171265  y(k-1), u(k-1), y(k-2), u(k-1)^2
1   2   2        4  0.999503 -3089.171265  y(k-1), u(k-1), y(k-2), u(k-1)^2
2   3   2        4  0.999503 -3082.252513  y(k-1), u(k-1), y(k-2), u(k-1)^2
3   3   3        4  0.999503 -3082.252513  y(k-1), u(k-1), y(k-2), u(k-1)^2
4   3   1        4  0.999503 -3082.252513  y(k-1), u(k-1), y(k-2), u(k-1)^2

```

## Parameter study: measurement noise and the selected order

```Python
noises = [0.0, 0.05, 0.2]
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.5, 3))
for k, nz in enumerate(noises):
    s = [narx_order_scan](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.narx_order_scan.html#eqdisco.dynamics.narx_order_scan)(u, y + nz * rng.normal(size=T), max_na=4, max_nb=3)
    best_by_na = s.groupby("na")["bic"].min()
    print(f"noise {nz}: best na by BIC = {int(best_by_na.idxmin())}")
    ax.plot(best_by_na.index, best_by_na - best_by_na.min(), "o-", color=[eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO)[k], label=f"measurement noise {nz}")
ax.set_xlabel("output order $n_a$")
ax.set_ylabel("BIC above the best")
ax.legend(frameon=False, fontsize=8)
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 23 order selection](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_23_order_selection_002.png)

```
noise 0.0: best na by BIC = 2
noise 0.05: best na by BIC = 4
noise 0.2: best na by BIC = 4

```

**Total running time of the script:** (0 minutes 0.308 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
