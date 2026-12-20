> Programs in genetic programming tend to grow without improving: bloat. Larger programs are slower to evaluate, harder to read and generalize worse.

Source: https://complexsystemsintelligence.github.io/eqdisco/auto_examples/02_gp/plot_06_bloat_control.html

# Bloat and its control

Programs in genetic programming tend to grow without improving: *bloat*. Larger programs are slower to evaluate, harder to read and generalize worse. This example follows the mean program size on Nguyen-6, $\sin x+\sin(x+x^2)$, under four policies: no control besides the size limit, parsimony pressure (a penalty per node added to the loss), double tournament (Luke and Panait, 2002), and NSGA-II with size as a second objective.

```Python
import matplotlib.pyplot as plt
import numpy as np

import eqdisco as eq

prob = [eq.datasets.get_problem](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.get_problem.html#eqdisco.datasets.get_problem)("nguyen-6")
base = dict(population_size=250, generations=30, functions=("add", "sub", "mul", "sin", "cos"), max_size=80, max_depth=14)
policies = {
    "size limit only": dict(),
    "parsimony 0.001": dict(parsimony=1e-3),
    "double tournament": dict(selection="double_tournament"),
    "NSGA-II (error, size)": dict(selection="nsga2"),
}

```

## Mean size and accuracy

```Python
results = {}
for name, kw in policies.items():
    results[name] = [eq.SymbolicRegressor(random_state=s, **base, **kw).fit(prob.X_train, prob.y_train) for s in range(4)]
for name, rr in results.items():
    print(f"{name:22s} final mean size {[np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([r.history_['mean_size'].iloc[-1] for r in rr]):5.1f}  "
          f"median best MSE {[np.median](https://numpy.org/doc/stable/reference/generated/numpy.median.html#numpy.median)([r.history_['best_loss'].iloc[-1] for r in rr]):.2e}  "
          f"median test 1-R2 {[np.median](https://numpy.org/doc/stable/reference/generated/numpy.median.html#numpy.median)([1 - r.equation_.score(prob.X_test, prob.y_test) for r in rr]):.2e}")
fig, axs = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(10, 3.4))
for k, (name, runs) in enumerate(results.items()):
    S = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([r.history_["mean_size"].to_numpy() for r in runs])
    axs[0].plot(S.mean(0), color=[eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO)[k], lw=2, label=name)
    L = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([r.history_["best_loss"].to_numpy() for r in runs])
    axs[1].semilogy([np.median](https://numpy.org/doc/stable/reference/generated/numpy.median.html#numpy.median)(L, 0), color=[eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO)[k], lw=2, label=name)
axs[0].set_xlabel("generation")
axs[0].set_ylabel("mean program size (nodes)")
axs[1].set_xlabel("generation")
axs[1].set_ylabel("median best MSE")
axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout()

```

![plot 06 bloat control](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_06_bloat_control_001.png)

```
size limit only        final mean size  53.8  median best MSE 2.35e-05  median test 1-R2 8.53e-05
parsimony 0.001        final mean size   5.8  median best MSE 1.11e-03  median test 1-R2 1.21e-03
double tournament      final mean size  16.7  median best MSE 3.10e-04  median test 1-R2 1.53e-03
NSGA-II (error, size)  final mean size  15.3  median best MSE 1.10e-04  median test 1-R2 7.71e-05

```

## Parameter study: the parsimony coefficient

```Python
coefs = [0, 1e-4, 1e-3, 1e-2]
sizes, errs = , 
for c in coefs:
    rr = [eq.SymbolicRegressor(random_state=s, parsimony=c, **base).fit(prob.X_train, prob.y_train) for s in range(3)]
    sizes.append([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([r.history_["mean_size"].iloc[-1] for r in rr]))
    errs.append([np.median](https://numpy.org/doc/stable/reference/generated/numpy.median.html#numpy.median)([1 - r.equation_.score(prob.X_test, prob.y_test) for r in rr]))
print("parsimony", coefs, "mean size", [np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)(sizes, 1).tolist(), "median test 1-R2", [f"{e:.1e}" for e in errs])
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.8, 3.2))
ax.plot(sizes, errs, "o-", color="#285780")
for c, s, e in zip(coefs, sizes, errs):
    ax.annotate(f"{c:g}", (s, e), xytext=(5, 3), textcoords="offset points", fontsize=8)
ax.set_xlabel("final mean program size")
ax.set_ylabel("median $1-R^2$ (test)")
ax.set_yscale("log")
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 06 bloat control](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_06_bloat_control_002.png)

```
parsimony [0, 0.0001, 0.001, 0.01] mean size [51.8, 13.6, 6.4, 4.1] median test 1-R2 ['1.3e-04', '1.0e-03', '9.6e-04', '2.6e-03']

```

**Total running time of the script:** (0 minutes 22.496 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
