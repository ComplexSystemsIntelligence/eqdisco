> Constants inside nonlinear functions – the 0.8 in e^-0.8x_0 – are hard to evolve by mutation. Modern symbolic regression systems tune them by gradient methods during the search (Kommenda et al., 2020; Burlacu et al., 2020).

Source: https://complexsystemsintelligence.github.io/eqdisco/auto_examples/02_gp/plot_07_parameter_optimization.html

# Parameter optimization inside the search

Constants inside nonlinear functions – the 0.8 in $e^{-0.8x_0}$ – are hard to evolve by mutation. Modern symbolic regression systems tune them by gradient methods during the search (Kommenda et al., 2020; Burlacu et al., 2020). eqdisco applies Levenberg–Marquardt with exact forward-mode Jacobians to the best share of the offspring and writes the tuned values back into the genome (Lamarckian learning). The target is $y=2.5\,e^{-0.8x_0}\sin x_1$.

```Python
import matplotlib.pyplot as plt
import numpy as np

import eqdisco as eq

rng = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(1)
X = rng.uniform(-2, 2, (200, 2))
y = 2.5 * [np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp)(-0.8 * X[:, 0]) * [np.sin](https://numpy.org/doc/stable/reference/generated/numpy.sin.html#numpy.sin)(X[:, 1])
funcs = ("add", "sub", "mul", "div", "exp", "sin")

```

## With and without Levenberg–Marquardt

```Python
runs = {}
for opt in ("none", "lm"):
    runs[opt] = [
        eq.SymbolicRegressor(population_size=200, generations=20, optimize=opt, optimize_fraction=0.1, optimize_iterations=10, functions=funcs, random_state=s).fit(X, y)
        for s in range(5)
    ]
for opt, rr in runs.items():
    print(opt, [str(r.equation_) for r in rr[:2]])
for opt in ("none", "lm"):
    print(f"{opt:4s} median final NMSE {[np.median](https://numpy.org/doc/stable/reference/generated/numpy.median.html#numpy.median)([r.history_['best_loss'].iloc[-1] for r in runs[opt]]) / [np.var](https://numpy.org/doc/stable/reference/generated/numpy.var.html#numpy.var)(y):.2e}  "
          f"median evaluations {[np.median](https://numpy.org/doc/stable/reference/generated/numpy.median.html#numpy.median)([r.history_['n_evaluations'].iloc[-1] for r in runs[opt]]):.0f}")
fig, axs = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(10, 3.4))
for opt, color in (("none", "#D55E00"), ("lm", "#285780")):
    for r in runs[opt]:
        h = r.history_
        axs[0].semilogy(h["n_evaluations"], h["best_loss"] / [np.var](https://numpy.org/doc/stable/reference/generated/numpy.var.html#numpy.var)(y), color=color, lw=0.8, alpha=0.6)
    axs[0].plot(, , color=color, label="no tuning" if opt == "none" else "Levenberg-Marquardt")
    [eq.viz.plot_pareto](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.plot_pareto.html#eqdisco.viz.plot_pareto)(runs[opt][0], ax=axs[1], annotate=False, color=color, label=opt)
axs[0].set_xlabel("fitness evaluations")
axs[0].set_ylabel("normalized MSE of the best")
axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout()

```

![plot 07 parameter optimization](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_07_parameter_optimization_001.png)

```
none ['0.03115 + 0.07203 * sin(x1) / exp(-3.266 + x0)', '0.005319 + 0.586 * (sin(x1) / exp(x0 - 0.981) + x1 / exp(exp(x0 - 0.237)) + sin(sin(x1)))']
lm ['-0.05235 + 0.03944 * (x1 + sin(x1) / (exp(-4.312 + exp(-7.193e+13 + x0)) + exp(-3.734 + x0)) + sin(x1) / (exp(-12.53 + x0) + exp(-3.536 + x0)) + exp(-4.817 + x0) + x0 - x0 + exp(sin(x1)))', '-68.73 + 0.611 * (sin(x1) / exp(exp(x0)) + sin(sin(x1)) / exp(x0 - 1.105) + sin(x1) + sin(x1 * 0.01234) + 112.5)']
none median final NMSE 6.03e-03  median evaluations 3262
lm   median final NMSE 2.49e-05  median evaluations 3319

```

## Parameter study: the share of optimized offspring

```Python
fracs = [0.0, 0.05, 0.2, 0.5]
med = 
for f in fracs:
    vals = [eq.SymbolicRegressor(population_size=150, generations=15, optimize="lm", optimize_fraction=f, functions=funcs, random_state=s).fit(X, y).score(X, y) for s in range(3)]
    med.append([np.median](https://numpy.org/doc/stable/reference/generated/numpy.median.html#numpy.median)(vals))
print("share optimized", fracs, "median 1-R2", [f"{1 - v:.1e}" for v in med])
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.5, 3))
ax.plot(fracs, 1 - [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)(med), "o-", color="#285780")
ax.set_yscale("log")
ax.set_xlabel("share of offspring tuned by LM")
ax.set_ylabel("median $1-R^2$")
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 07 parameter optimization](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_07_parameter_optimization_002.png)

```
share optimized [0.0, 0.05, 0.2, 0.5] median 1-R2 ['2.2e-03', '1.2e-03', '2.1e-04', '3.5e-05']

```

**Total running time of the script:** (0 minutes 44.095 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
