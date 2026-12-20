> A run returns the non-dominated models: each is the most accurate of its size. Which one to report is a decision, and eqdisco makes it explicit (select_model()): the lowest error, an information criterion, the knee of the front…

Source: https://complexsystemsintelligence.github.io/eqdisco/auto_examples/02_gp/plot_08_pareto_selection.html

# The Pareto front and the choice of one model

A run returns the non-dominated models: each is the most accurate of its size. Which one to report is a decision, and eqdisco makes it explicit ([`select_model()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.select_model.html#eqdisco.analysis.select_model)): the lowest error, an information criterion, the knee of the front, a tolerance on the error, the score rule of PySR (Cranmer, 2023), or the error on held-out data. The data are Nguyen-7, $\ln(x+1)+\ln(x^2+1)$, with 2 % noise.

```Python
import matplotlib.pyplot as plt
import numpy as np

import eqdisco as eq
from eqdisco.analysis import [select_model](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.select_model.html#eqdisco.analysis.select_model)

prob = [eq.datasets.get_problem](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.get_problem.html#eqdisco.datasets.get_problem)("nguyen-7", noise=0.02, n_train=100)

```

## One run, six rules

```Python
sr = eq.SymbolicRegressor(population_size=300, generations=30, functions=("add", "sub", "mul", "div", "log", "sqrt"), random_state=2)
sr.fit(prob.X_train, prob.y_train)
front = sr.pareto_front_
chosen = {rule: [select_model](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.select_model.html#eqdisco.analysis.select_model)(front, rule, prob.X_train, prob.y_train) for rule in ("best", "bic", "aic", "knee", "tolerance", "score")}
for rule, e in chosen.items():
    print(f"{rule:9s} size {e.complexity:3d}  test R2 {e.score(prob.X_test, prob.y_test):.5f}  {e}")
fig, axs = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 3.6))
[eq.viz.plot_pareto](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.plot_pareto.html#eqdisco.viz.plot_pareto)(front, ax=axs[0], annotate=False)
[eq.viz.plot_pareto](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.plot_pareto.html#eqdisco.viz.plot_pareto)(front, prob.X_test, prob.y_test, ax=axs[0], annotate=False, color="#009E73", label="test error")
marks = {"best": "v", "bic": "o", "aic": "s", "knee": "D", "tolerance": "^", "score": "P"}
for k, (rule, e) in enumerate(chosen.items()):
    axs[0].scatter([e.complexity], [e.metrics["mse"]], marker=marks[rule], s=90, facecolor="none", edgecolor=[eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO)[k], lw=1.8, label=rule, zorder=5)
axs[0].legend(frameon=False, fontsize=7, ncol=2)
xs = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(0, 2, 200).reshape(-1, 1)
axs[1].scatter(prob.X_train[:, 0], prob.y_train, s=10, color="#6B7785", label="noisy data")
for k, rule in enumerate(("best", "bic", "knee")):
    axs[1].plot(xs, chosen[rule].predict(xs), color=[eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO)[k], lw=1.5, label=f"{rule}: size {chosen[rule].complexity}")
axs[1].set_xlabel("x")
axs[1].legend(frameon=False, fontsize=8)
fig.tight_layout()

```

![plot 08 pareto selection](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_08_pareto_selection_001.png)

```
best      size  31  test R2 0.99999  0.007837 - 1.173 * ((log(sqrt(x0 / x0)) + sqrt(log(3.764 - x0))) * x0 / (-5.805) - sqrt(sqrt(sqrt(x0) / (x0 - log(x0)))) * x0)
bic       size  31  test R2 0.99999  0.007837 - 1.173 * ((log(sqrt(x0 / x0)) + sqrt(log(3.764 - x0))) * x0 / (-5.805) - sqrt(sqrt(sqrt(x0) / (x0 - log(x0)))) * x0)
aic       size  31  test R2 0.99999  0.007837 - 1.173 * ((log(sqrt(x0 / x0)) + sqrt(log(3.764 - x0))) * x0 / (-5.805) - sqrt(sqrt(sqrt(x0) / (x0 - log(x0)))) * x0)
knee      size  17  test R2 0.99993  -0.01847 + 1.027 * ((x0 * x0 * (2.708 - x0) + x0) / 7.523 + x0)
tolerance size  31  test R2 0.99999  0.007837 - 1.173 * ((log(sqrt(x0 / x0)) + sqrt(log(3.764 - x0))) * x0 / (-5.805) - sqrt(sqrt(sqrt(x0) / (x0 - log(x0)))) * x0)
score     size  17  test R2 0.99993  -0.01847 + 1.027 * ((x0 * x0 * (2.708 - x0) + x0) / 7.523 + x0)

```

## Parameter study: noise and the size of the chosen model

```Python
noises = [0.0, 0.01, 0.05, 0.1]
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.8, 3.2))
sizes_by_rule = {}
for k, rule in enumerate(("best", "bic", "knee")):
    sizes = 
    for nz in noises:
        p = [eq.datasets.get_problem](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.get_problem.html#eqdisco.datasets.get_problem)("nguyen-7", noise=nz, n_train=100)
        rr = eq.SymbolicRegressor(population_size=200, generations=20, functions=("add", "sub", "mul", "div", "log", "sqrt"), random_state=0, model_selection=rule)
        sizes.append(rr.fit(p.X_train, p.y_train).equation_.complexity)
    sizes_by_rule[rule] = sizes
    ax.plot(noises, sizes, "o-", color=[eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO)[k], label=rule)
print("noise", noises, "size of the selected model", sizes_by_rule)
ax.set_xlabel("noise level")
ax.set_ylabel("size of the selected model")
ax.legend(frameon=False, fontsize=8)
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 08 pareto selection](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_08_pareto_selection_002.png)

```
noise [0.0, 0.01, 0.05, 0.1] size of the selected model {'best': [25, 36, 16, 24], 'bic': [25, 13, 13, 5], 'knee': [16, 13, 13, 8]}

```

**Total running time of the script:** (0 minutes 10.704 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
