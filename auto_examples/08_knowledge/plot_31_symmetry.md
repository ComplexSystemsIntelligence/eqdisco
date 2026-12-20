> Before searching, it pays to ask what form the law has. Fitting a smooth neural surrogate to the data and probing it (fit_surrogate()) reveals additive and multiplicative separability, translational symmetry (f depends on…

Source: https://complexsystemsintelligence.github.io/eqdisco/auto_examples/08_knowledge/plot_31_symmetry.html

# Separability and symmetries detected from data

Before searching, it pays to ask what form the law has. Fitting a smooth neural surrogate to the data and probing it ([`fit_surrogate()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.fit_surrogate.html#eqdisco.knowledge.fit_surrogate)) reveals additive and multiplicative separability, translational symmetry ($f$ depends on $x_i-x_j$) and scaling symmetry ($x_i/x_j$) – the tests of AI Feynman (Udrescu and Tegmark, 2020). The data follow the Feynman equation I.18.4, the centre of mass $r=(m_1r_1+m_2r_2)/(m_1+m_2)$.

```Python
import matplotlib.pyplot as plt
import numpy as np

import eqdisco as eq
from eqdisco.knowledge import [fit_surrogate](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.fit_surrogate.html#eqdisco.knowledge.fit_surrogate), [interaction_matrix](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.interaction_matrix.html#eqdisco.knowledge.interaction_matrix), [suggest_structure](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.suggest_structure.html#eqdisco.knowledge.suggest_structure), [symmetry_tests](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.symmetry_tests.html#eqdisco.knowledge.symmetry_tests)

prob = [eq.datasets.get_problem](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.get_problem.html#eqdisco.datasets.get_problem)("feynman-I.18.4", n_train=800)
names = prob.feature_names

```

## Tests on a surrogate

```Python
f = [fit_surrogate](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.fit_surrogate.html#eqdisco.knowledge.fit_surrogate)(prob.X_train, prob.y_train, random_state=0)
M = [interaction_matrix](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.interaction_matrix.html#eqdisco.knowledge.interaction_matrix)(f, prob.X_train)
st = [symmetry_tests](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.symmetry_tests.html#eqdisco.knowledge.symmetry_tests)(f, prob.X_train, names)
print(st.round(4))
for line in [suggest_structure](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.suggest_structure.html#eqdisco.knowledge.suggest_structure)(f, prob.X_train, names, tol=0.03):
    print(line)
fig, axs = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(10, 3.6))
[eq.viz.plot_interaction_matrix](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.viz.plot_interaction_matrix.html#eqdisco.viz.plot_interaction_matrix)(M, names, ax=axs[0])
axs[0].set_title("additive interaction of variable pairs", fontsize=9)
x = [np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(len(st))
axs[1].bar(x - 0.2, st["scaling"], 0.4, color="#285780", label="scaling $x_i/x_j$")
axs[1].bar(x + 0.2, st["translation"], 0.4, color="#D55E00", label="translation $x_i-x_j$")
axs[1].plot(x, st["reference"], "k_", ms=18, label="change of one variable")
axs[1].set_xticks(x)
axs[1].set_xticklabels(st["pair"], rotation=30, fontsize=8)
axs[1].set_yscale("log")
axs[1].set_ylabel("relative change of f")
axs[1].legend(frameon=False, fontsize=7)
fig.tight_layout()

```

![additive interaction of variable pairs](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_31_symmetry_001.png)

```
     pair  translation  scaling  reference
0  m1, m2       0.0116   0.0060     0.0208
1  m1, r1       0.0773   0.2193     0.0208
2  m1, r2       0.0749   0.1860     0.0208
3  m2, r1       0.0738   0.1842     0.0218
4  m2, r2       0.0781   0.2248     0.0219
5  r1, r2       0.1407   0.3698     0.0727
scaling symmetry: f depends on m1 / m2  [error 0.00596]

```

## Parameter study: surrogate quality and the scaling test

```Python
sizes = [100, 200, 400, 800]
err = 
for n in sizes:
    fs = [fit_surrogate](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.fit_surrogate.html#eqdisco.knowledge.fit_surrogate)(prob.X_train[:n], prob.y_train[:n], random_state=0)
    s = [symmetry_tests](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.symmetry_tests.html#eqdisco.knowledge.symmetry_tests)(fs, prob.X_train[:n], names)
    err.append(float(s.loc[s.pair == "m1, m2", "scaling"].iloc[0]))
print("surrogate samples", sizes, "scaling-test error (m1, m2)", [np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)(err, 4).tolist())
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.5, 3))
ax.plot(sizes, err, "o-", color="#285780")
ax.set_xlabel("samples for the surrogate")
ax.set_ylabel("scaling-test error for (m1, m2)")
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 31 symmetry](https://complexsystemsintelligence.github.io/eqdisco/_images/sphx_glr_plot_31_symmetry_002.png)

```
surrogate samples [100, 200, 400, 800] scaling-test error (m1, m2) [0.0139, 0.0067, 0.0059, 0.006]

```

**Total running time of the script:** (0 minutes 23.025 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
