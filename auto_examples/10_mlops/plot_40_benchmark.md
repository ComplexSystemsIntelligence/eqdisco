> run_benchmark() runs several estimators on several problems with repeated seeds and records test accuracy, model size, time and the recovery of the ground truth by the criterion of SRBench (La Cava et al., 2021).

Source: https://complexsystemsintelligence.github.io/eqdisco/auto_examples/10_mlops/plot_40_benchmark.html

# A small benchmark of methods

[`run_benchmark()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.benchmarks.run_benchmark.html#eqdisco.benchmarks.run_benchmark) runs several estimators on several problems with repeated seeds and records test accuracy, model size, time and the recovery of the ground truth by the criterion of SRBench (La Cava et al., 2021). The budgets here are small so that the example runs in a minute; the same call with larger budgets and more problems reproduces a proper comparison.

```Python
import matplotlib.pyplot as plt
import numpy as np

import eqdisco as eq
from eqdisco.benchmarks import [run_benchmark](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.benchmarks.run_benchmark.html#eqdisco.benchmarks.run_benchmark), [summarize](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.benchmarks.summarize.html#eqdisco.benchmarks.summarize)

```

## Five methods, six problems

```Python
methods = {
    "GP": eq.SymbolicRegressor(population_size=200, generations=20, functions=("add", "sub", "mul", "div", "sin", "cos", "exp", "log")),
    "GP + LM": eq.SymbolicRegressor(population_size=200, generations=20, optimize="lm", functions=("add", "sub", "mul", "div", "sin", "cos", "exp", "log")),
    "MGGP": eq.MultiGeneRegressor(population_size=200, generations=20, functions=("add", "sub", "mul", "div", "sin", "cos")),
    "FFX": eq.FFXRegressor(),
    "STLSQ": eq.SparseRegressor(degree=4, functions=("sin", "cos", "exp", "log")),
}
problems = ["nguyen-1", "nguyen-5", "nguyen-7", "keijzer-11", "keijzer-14", "feynman-I.12.2"]
results = [run_benchmark](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.benchmarks.run_benchmark.html#eqdisco.benchmarks.run_benchmark)(methods, problems, n_runs=2)
print([summarize](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.benchmarks.summarize.html#eqdisco.benchmarks.summarize)(results).round(3))
fig, axs = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(10, 3.6))
r = results.copy()
r["1-r2"] = (1 - r["r2_test"]).clip(lower=1e-12)
[eq.viz.plot_benchmark](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.plot_benchmark.html#eqdisco.viz.plot_benchmark)(r, metric="1-r2", ax=axs[0])
axs[0].set_yscale("log")
axs[0].set_ylabel("$1-R^2$ on test data")
s = [summarize](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.benchmarks.summarize.html#eqdisco.benchmarks.summarize)(results)
order = list(dict.fromkeys(results["method"]))  # same colours as the box plots
colour = {m: [eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO)[k % len([eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO))] for k, m in enumerate(order)}
axs[1].scatter(s["median_size"], s["solution_rate"], s=60, color=[colour[m] for m in s.index])
for k, (name, row) in enumerate(s.sort_values("median_size").iterrows()):
    axs[1].annotate(name, (row["median_size"], row["solution_rate"]), xytext=(6, 6 if k % 2 else -12), textcoords="offset points", fontsize=8)
axs[1].set_xlabel("median model size")
axs[1].set_ylabel("share of exact recoveries")
fig.tight_layout()

```

![plot 40 benchmark](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_40_benchmark_001.png)

```
         median_r2_test  median_size  solution_rate  median_time
method
MGGP              1.000         30.5          0.250        0.741
GP + LM           1.000         25.5          0.250        1.113
GP                1.000         15.5          0.167        0.467
STLSQ             0.991         65.0          0.167        0.001
FFX               0.976         45.5          0.000        0.030

```

## Parameter study: noise

```Python
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.8, 3.2))
for k, name in enumerate(("GP", "FFX")):
    med = 
    for nz in (0.0, 0.01, 0.1):
        rr = [run_benchmark](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.benchmarks.run_benchmark.html#eqdisco.benchmarks.run_benchmark)({name: methods[name]}, ["nguyen-7", "keijzer-11"], n_runs=1, noise=nz)
        med.append(rr["r2_test"].median())
    print(name, "median test R2 by noise (0, 0.01, 0.1):", [np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)(med, 4).tolist())
    ax.plot([0, 0.01, 0.1], med, "o-", color=[eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO)[k], label=name)
ax.set_xscale("symlog", linthresh=0.01)
ax.set_xlabel("noise level (training data)")
ax.set_ylabel("median test $R^2$")
ax.legend(frameon=False, fontsize=8)
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 40 benchmark](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_40_benchmark_002.png)

```
GP median test R2 by noise (0, 0.01, 0.1): [0.9756, 0.9752, 0.9737]
FFX median test R2 by noise (0, 0.01, 0.1): [0.9788, 0.9792, 0.9765]

```

**Total running time of the script:** (0 minutes 44.490 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
