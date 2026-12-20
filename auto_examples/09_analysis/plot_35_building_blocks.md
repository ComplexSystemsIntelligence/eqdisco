> Which subtrees does the search keep reusing, and which variables does it combine nonlinearly? The frequent subtrees of a final population form a co-occurrence network (building_block_network()), and the joint occurrence of…

Source: https://complexsystemsintelligence.github.io/eqdisco/auto_examples/09_analysis/plot_35_building_blocks.html

# Building blocks and variable interactions

Which subtrees does the search keep reusing, and which variables does it combine nonlinearly? The frequent subtrees of a final population form a co-occurrence network ([`building_block_network()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.building_block_network.html#eqdisco.analysis.building_block_network)), and the joint occurrence of variables under nonlinear functions a variable interaction network in the spirit of Kronberger et al. (2011). The target is Vladislavleva-7, $(x-3)(y-3)+2\sin((x-4)(y-4))$.

```Python
import matplotlib.pyplot as plt

import eqdisco as eq
from eqdisco.analysis import [building_block_network](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.building_block_network.html#eqdisco.analysis.building_block_network), [frequent_building_blocks](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.frequent_building_blocks.html#eqdisco.analysis.frequent_building_blocks), [variable_interaction_network](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.variable_interaction_network.html#eqdisco.analysis.variable_interaction_network)

prob = [eq.datasets.get_problem](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.get_problem.html#eqdisco.datasets.get_problem)("vladislavleva-7")
X = prob.X_train
import numpy as np  # noqa: E402

X3 = [np.column_stack](https://numpy.org/doc/stable/reference/generated/numpy.column_stack.html#numpy.column_stack)([X, [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0).uniform(0, 6, len(X))])  # an irrelevant third input z
sr = eq.SymbolicRegressor(population_size=400, generations=30, functions=("add", "sub", "mul", "sin"), feature_names=["x", "y", "z"], random_state=0).fit(X3, prob.y_train)

```

## Frequent blocks of the final population

```Python
pop = sr.population_[:200]
print([frequent_building_blocks](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.frequent_building_blocks.html#eqdisco.analysis.frequent_building_blocks)(pop, min_support=0.25).head(8))
G = [building_block_network](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.building_block_network.html#eqdisco.analysis.building_block_network)(pop, min_support=0.2, min_lift=1.05)
V = [variable_interaction_network](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.variable_interaction_network.html#eqdisco.analysis.variable_interaction_network)(pop)
print({e: round(d["weight"], 2) for e, d in ((tuple(sorted(e)), V.edges[e]) for e in V.edges)})
fig, axs = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
[eq.viz.plot_building_blocks](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.plot_building_blocks.html#eqdisco.viz.plot_building_blocks)(G, ax=axs[0])
axs[0].set_title("frequent building blocks (area: support; edges: lift)", fontsize=9)
[eq.viz.plot_variable_interactions](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.plot_variable_interactions.html#eqdisco.viz.plot_variable_interactions)(V, ax=axs[1])
axs[1].set_title("variable interaction network", fontsize=9)
fig.tight_layout()

```

![frequent building blocks (area: support; edges: lift), variable interaction network](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_35_building_blocks_001.png)

```
                  block  size  support  rel_support
0                sin(y)     2      200        1.000
1                sin(x)     2      200        1.000
2              sub(c,y)     3      200        1.000
3              sub(y,x)     3      200        1.000
4  mul(sin(y),sub(y,x))     6      196        0.980
5  mul(sin(x),sub(c,y))     6      194        0.970
6           sin(sin(x))     3      121        0.605
7         sin(sub(y,x))     4       79        0.395
{(np.str_('x'), np.str_('y')): 1.0, (np.str_('x'), np.str_('z')): 0.1, (np.str_('y'), np.str_('z')): 0.1}

```

## Parameter study: minimum support

```Python
sups = [0.05, 0.1, 0.2, 0.4]
print("min support", sups, "blocks", [[building_block_network](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.building_block_network.html#eqdisco.analysis.building_block_network)(pop, min_support=s).number_of_nodes() for s in sups])
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.5, 3))
ax.plot(sups, [[building_block_network](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.building_block_network.html#eqdisco.analysis.building_block_network)(pop, min_support=s).number_of_nodes() for s in sups], "o-", color="#285780")
ax.set_xlabel("minimum support")
ax.set_ylabel("building blocks")
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 35 building blocks](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_35_building_blocks_002.png)

```
min support [0.05, 0.1, 0.2, 0.4] blocks [30, 24, 12, 7]

```

**Total running time of the script:** (0 minutes 2.086 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
