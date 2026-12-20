> Why is equation discovery hard? The number of distinct expressions grows exponentially with their size.

Source: https://complexsystemsintelligence.github.io/eqdisco/auto_examples/01_basics/plot_03_search_space.html

# The size of the search space and the meaning of complexity

Why is equation discovery hard? The number of distinct expressions grows exponentially with their size. [`enumerate_expressions()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.enumerate_expressions.html#eqdisco.models.enumerate_expressions) counts the canonical expressions – with commutative arguments ordered and constant-only subtrees merged – for two variables and growing function sets. The second part compares the complexity measures of [`eqdisco.fitness.complexity()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.fitness.complexity.html#eqdisco.fitness.complexity) on a few textbook formulas: node count, weighted node count, and the recursive measure of Kommenda et al. (2015), which charges nested nonlinear functions much more than additions.

```Python
import matplotlib.pyplot as plt
import numpy as np

import eqdisco as eq
from eqdisco.fitness import [complexity](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.fitness.complexity.html#eqdisco.fitness.complexity)
from eqdisco.models import [enumerate_expressions](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.enumerate_expressions.html#eqdisco.models.enumerate_expressions)

```

## Counting expressions

```Python
sets = {"+ x": ("add", "mul"), "+ x -": ("add", "sub", "mul", "div"), "+ x - / exp log": ("add", "sub", "mul", "div", "exp", "log")}
counts = {}
for label, funcs in sets.items():
    pset = eq.PrimitiveSet(2, funcs)
    sizes = [e.size for e in [enumerate_expressions](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.enumerate_expressions.html#eqdisco.models.enumerate_expressions)(pset, max_size=7, max_params=3)]
    counts[label] = [np.bincount](https://numpy.org/doc/stable/reference/generated/numpy.bincount.html#numpy.bincount)(sizes)[1:]
    print(label, counts[label])
fig, axs = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(10, 3.4))
for k, (label, c) in enumerate(counts.items()):
    axs[0].semilogy([np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(1, len(c) + 1), [np.maximum](https://numpy.org/doc/stable/reference/generated/numpy.maximum.html#numpy.maximum)(c, 1), "o-", color=[eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO)[k], label=label)
axs[0].set_xlabel("expression size (nodes)")
axs[0].set_ylabel("canonical expressions")
axs[0].legend(frameon=False, fontsize=8, title="function set", title_fontsize=8)

```

![plot 03 search space](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_03_search_space_001.png)

```
+ x [  3   0  10   0  60   0 470]
+ x - [   3    0   22    0  396    0 8558]
+ x - / exp log [    3     4    22   116   584  3496 19958]

<matplotlib.legend.Legend object at 0x7f0dc50f2db0>

```

## Complexity measures

```Python
formulas = ["x0 + x1", "x0*x1", "x0^2 + x1^2", "sqrt(x0^2 + x1^2)", "exp(-x0)*x1", "sin(x0*x1)", "exp(sin(x0*x1))"]
kinds = ["size", "weighted", "recursive"]
table = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[[complexity](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.fitness.complexity.html#eqdisco.fitness.complexity)(eq.Expression.from_string(f), k) for k in kinds] for f in formulas])
w = 0.27
for j, k in enumerate(kinds):
    axs[1].barh([np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(len(formulas)) + (j - 1) * w, table[:, j] / table[:, j].max(), height=w, color=[eq.viz.OKABE_ITO](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.OKABE_ITO.html#eqdisco.viz.OKABE_ITO)[j], label=k)
axs[1].set_yticks(range(len(formulas)))
axs[1].set_yticklabels(formulas, fontsize=8)
axs[1].set_xlabel("complexity (relative to the largest)")
axs[1].legend(frameon=False, fontsize=8)
fig.tight_layout()

```

## Parameter study: the maximum number of parameters

Every constant leaf is a free parameter. Limiting their number prunes the space considerably.

```Python
pset = eq.PrimitiveSet(2, ("add", "sub", "mul", "div"))
n_by_p = [len([enumerate_expressions](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.enumerate_expressions.html#eqdisco.models.enumerate_expressions)(pset, 7, max_params=p)) for p in range(4)]
print("expressions up to size 7 with at most p parameters, p = 0..3:", n_by_p)
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(3.8, 2.8))
ax.bar(range(4), n_by_p, color="#285780")
ax.set_xlabel("maximum number of parameters")
ax.set_ylabel("expressions up to size 7")
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 03 search space](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_03_search_space_002.png)

```
expressions up to size 7 with at most p parameters, p = 0..3: [1862, 5967, 8547, 8979]

```

**Total running time of the script:** (0 minutes 0.817 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
