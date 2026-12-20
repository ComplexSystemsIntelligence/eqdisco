> An exothermic reactor runs away when heat generation outgrows heat removal. Kummer, Varga and Abonyi (2019) formulated the prediction of runaway as a classification problem whose decision boundary is an equation, and identified…

Source: https://complexsystemsintelligence.github.io/eqdisco/auto_examples/07_beyond/plot_26_runaway_classifier.html

# A critical equation for reactor runaway

An exothermic reactor runs away when heat generation outgrows heat removal. Kummer, Varga and Abonyi (2019) formulated the prediction of runaway as a classification problem whose decision boundary is an equation, and identified the equation by genetic programming. `SymbolicClassifier` with `decision="sign"` does the same: the reactor is classified as running away where the evolved $f$ is positive. With `decision="logistic"` the probability of runaway is $\sigma(a+bf)$, and the parameters of the best offspring are tuned on the cross-entropy. The labels come from the classical Semenov criterion, so the true boundary is known. As in an Arrhenius plot, the temperature enters as $1000/T_0$.

```Python
import matplotlib.pyplot as plt
import numpy as np

import eqdisco as eq

X, y = [eq.datasets.make_runaway](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.make_runaway.html#eqdisco.datasets.make_runaway)(800, random_state=0)
X.insert(0, "invT", 1000.0 / X.pop("T0"))  # Arrhenius coordinate
Xtr, ytr, Xte, yte = X.iloc[:500], y[:500], X.iloc[500:], y[500:]

```

## A critical equation and a probabilistic classifier

```Python
funcs = ("add", "sub", "mul", "div", "log")
crit = eq.SymbolicClassifier(population_size=300, generations=30, decision="sign", functions=funcs, selection="double_tournament", random_state=0).fit(Xtr, ytr)
prob = eq.SymbolicClassifier(population_size=300, generations=30, decision="logistic", functions=funcs, optimize="lbfgs", parsimony=0.002, random_state=0).fit(Xtr, ytr)
print("critical equation:", [eq.simplify.simplify](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.simplify.html#eqdisco.simplify.simplify)(crit.equation_), "| test accuracy", crit.score(Xte, yte))
print("logistic model:   ", [eq.simplify.simplify](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.simplify.html#eqdisco.simplify.simplify)(prob.equation_), "| test accuracy", prob.score(Xte, yte))
fig, axs = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(10, 3.6))
T0 = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(290, 350, 200)
UA = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(50, 500, 200)
G = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([np.meshgrid](https://numpy.org/doc/stable/reference/generated/numpy.meshgrid.html#numpy.meshgrid)(T0, UA)).reshape(2, -1).T
grid = [np.column_stack](https://numpy.org/doc/stable/reference/generated/numpy.column_stack.html#numpy.column_stack)([1000.0 / G[:, 0], [np.full](https://numpy.org/doc/stable/reference/generated/numpy.full.html#numpy.full)(len(G), 1750.0), G[:, 1]])
for ax, m, title in ((axs[0], crit, "critical equation (sign)"), (axs[1], prob, "logistic probability")):
    z = m.decision_function(grid).reshape(200, 200) if m is crit else m.predict_proba(grid)[:, 1].reshape(200, 200)
    ax.contourf(T0, UA, z > (0 if m is crit else 0.5), levels=[-0.5, 0.5, 1.5], colors=["#E3EEF7", "#FBE3D6"])
    ax.contour(T0, UA, z, levels=[0 if m is crit else 0.5], colors=["#285780"], linewidths=2)
    sel = (np.abs(X["c0"] - 1750) < 300).to_numpy()
    ax.scatter(1000.0 / X.loc[sel, "invT"], X.loc[sel, "UA"], c=[np.where](https://numpy.org/doc/stable/reference/generated/numpy.where.html#numpy.where)(y[sel] == 1, "#D55E00", "#0072B2"), s=8, alpha=0.7)
    ax.set_xlabel("coolant temperature $T_0$ (K)")
    ax.set_ylabel("heat transfer UA (W/K)")
    ax.set_title(title + ", $c_0\\approx$ 1750", fontsize=9)
fig.tight_layout()

```

![critical equation (sign), $c_0\approx$ 1750, logistic probability, $c_0\approx$ 1750](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_26_runaway_classifier_001.png)

```
critical equation: 0.8025 * (-0.3229 * c0 + c0 / invT) * UA + 2 * c0 - 9.235 * UA - invT - log(UA - 4.281) + 3.101 | test accuracy 0.94
logistic model:    -20.71 * (invT * (invT^2 + log(1.538 * UA / c0)) + invT + log(invT^2 + log(2 * invT^2 + 165.3 * UA / (invT + c0)))) + 670.7 | test accuracy 0.9833333333333333

```

## Parameter study: label noise

```Python
noise = [0.0, 0.05, 0.1, 0.2]
acc = 
for ln in noise:
    Xn, yn = [eq.datasets.make_runaway](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.make_runaway.html#eqdisco.datasets.make_runaway)(800, random_state=1, label_noise=ln)
    Xn.insert(0, "invT", 1000.0 / Xn.pop("T0"))
    m = eq.SymbolicClassifier(population_size=200, generations=15, decision="logistic", functions=funcs, optimize="lbfgs", random_state=0).fit(Xn.iloc[:500], yn[:500])
    acc.append(m.score(X, y))  # accuracy against the noise-free labels
print("label noise", noise, "accuracy on clean labels", [np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)(acc, 3).tolist())
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.5, 3))
ax.plot(noise, acc, "o-", color="#285780")
ax.set_xlabel("share of flipped training labels")
ax.set_ylabel("accuracy on clean labels")
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 26 runaway classifier](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_26_runaway_classifier_002.png)

```
label noise [0.0, 0.05, 0.1, 0.2] accuracy on clean labels [0.979, 0.985, 0.966, 0.946]

```

**Total running time of the script:** (0 minutes 31.535 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
