> Evolved expressions carry introns and redundant parameters. The simplification pipeline (eqdisco.simplify.simplify()) folds constant subtrees, rewrites identities, merges parameters of addition and multiplication chains (a…

Source: https://complexsystemsintelligence.github.io/eqdisco/auto_examples/09_analysis/plot_32_simplification.html

# Simplification of evolved models

Evolved expressions carry introns and redundant parameters. The simplification pipeline ([`eqdisco.simplify.simplify()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.simplify.html#eqdisco.simplify.simplify)) folds constant subtrees, rewrites identities, merges parameters of addition and multiplication chains (a rule-based form of the parameter reduction of de França and Kronberger, 2023), optionally calls SymPy, refits and rounds the coefficients. The function is unchanged except for the final rounding, which is checked against a tolerance on the error.

```Python
import matplotlib.pyplot as plt
import numpy as np

import eqdisco as eq
from eqdisco.optimize import [jacobian_rank](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.optimize.jacobian_rank.html#eqdisco.optimize.jacobian_rank)
from eqdisco.[simplify](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.simplify.html#eqdisco.simplify.simplify) import [apply_rules](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.apply_rules.html#eqdisco.simplify.apply_rules), [simplify](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.simplify.html#eqdisco.simplify.simplify)

prob = [eq.datasets.get_problem](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.get_problem.html#eqdisco.datasets.get_problem)("keijzer-12", noise=0.01)
sr = eq.SymbolicRegressor(population_size=300, generations=25, functions=("add", "sub", "mul", "div"), max_size=80, random_state=0).fit(prob.X_train, prob.y_train)

```

## One model before and after

```Python
raw = max(sr.pareto_front_, key=lambda e: e.complexity)
clean = [simplify](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.simplify.html#eqdisco.simplify.simplify)(raw, prob.X_train, prob.y_train, sympy=True, refit=True, round_digits=True)
print("before:", raw.complexity, "nodes,", raw.n_params, "parameters (rank", [jacobian_rank](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.optimize.jacobian_rank.html#eqdisco.optimize.jacobian_rank)(raw.expr, prob.X_train), ")")
print("   ", raw)
print("after: ", clean.complexity, "nodes,", clean.n_params, "parameters")
print("   ", clean)
fig, axs = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(10, 3.4))
pop = sr.population_[:120]
before = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([e.complexity for e in pop])
after = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[apply_rules](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.apply_rules.html#eqdisco.simplify.apply_rules)(e).complexity for e in pop])
axs[0].scatter(before, after, s=12, color="#285780", alpha=0.6)
axs[0].plot([0, before.max()], [0, before.max()], color="#6B7785", ls="--", lw=1)
axs[0].set_xlabel("size before (nodes)")
axs[0].set_ylabel("size after rules (nodes)")
axs[0].set_title(f"population: mean reduction {100 * (1 - after.sum() / before.sum()):.0f} %", fontsize=9)
p_before = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([e.n_params for e in pop])
p_rank = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[jacobian_rank](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.optimize.jacobian_rank.html#eqdisco.optimize.jacobian_rank)(e.expr, prob.X_train) for e in pop])
axs[1].scatter(p_before + [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0).uniform(-0.2, 0.2, len(pop)), p_rank, s=12, color="#D55E00", alpha=0.6)
axs[1].plot([0, p_before.max()], [0, p_before.max()], color="#6B7785", ls="--", lw=1)
axs[1].set_xlabel("parameters in the expression")
print(f"population: mean size before {before.mean():.1f}, after {after.mean():.1f}; parameters {p_before.sum()}, identifiable {p_rank.sum()}")
axs[1].set_ylabel("rank of the Jacobian (identifiable)")
fig.tight_layout()

```

![population: mean reduction 56 %](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_32_simplification_001.png)

```
before: 45 nodes, 3 parameters (rank 3 )
    1.735 - 0.9978 * (x0 * x0 + x1 - (x0 + x1 - x0 + x0 * x0 - (x0 * x0 - x0)) / (x0 - x0) * (x0 * x0 * x0 - (0.9974 * x0 * x0 - x0)) * x0)
after:  16 nodes, 4 parameters
    1 * x0^4 - 0.99 * x0^3 - 0.89 * x1 + 1.7
population: mean size before 46.5, after 20.6; parameters 307, identifiable 254

```

## Parameter study: rounding tolerance

```Python
from eqdisco.[simplify](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.simplify.html#eqdisco.simplify.simplify) import [round_coefficients](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.round_coefficients.html#eqdisco.simplify.round_coefficients)  # noqa: E402

unrounded = [simplify](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.simplify.html#eqdisco.simplify.simplify)(raw, prob.X_train, prob.y_train, sympy=True, refit=True)
tols = [0.0, 0.001, 0.01, 0.1]
digits = 
for t in tols:
    r = [round_coefficients](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.round_coefficients.html#eqdisco.simplify.round_coefficients)(unrounded, prob.X_train, prob.y_train, tolerance=t)
    digits.append([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([len(f"{abs(v):g}".replace(".", "").lstrip("0")) for v in r.theta]))
print("tolerance", tols, "mean significant digits", [np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)(digits, 2).tolist())
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.5, 3))
ax.plot(tols, digits, "o-", color="#285780")
ax.set_xscale("symlog", linthresh=1e-3)
ax.set_xlabel("allowed relative increase of the MSE")
ax.set_ylabel("mean significant digits")
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 32 simplification](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_32_simplification_002.png)

```
tolerance [0.0, 0.001, 0.01, 0.1] mean significant digits [6.0, 2.75, 1.75, 1.0]

```

**Total running time of the script:** (0 minutes 1.354 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
