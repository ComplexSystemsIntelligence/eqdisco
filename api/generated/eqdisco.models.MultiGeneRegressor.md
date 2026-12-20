> Multi-gene genetic programming (MGGP) for symbolic regression. Maximum number of genes m. Depth range of new genes. Share of crossovers that exchange whole genes.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.MultiGeneRegressor.html

# eqdisco.models.MultiGeneRegressor

classeqdisco.models.MultiGeneRegressor(*population_size=300*, *generations=50*, *max_genes=4*, *functions=('add','sub','mul','div','sin','cos','exp','log','sqrt','square')*, *init_depth=(1,3)*, *max_depth=5*, *selection='tournament'*, *tournament_size=5*, *p_crossover=0.8*, *p_high_level=0.3*, *p_add_gene=0.15*, *p_delete_gene=0.1*, *p_constant=0.2*, *const_range=(-5.0,5.0)*, *ridge=1e-08*, *parsimony=0.0*, *loss='mse'*, *err_guided=False*, *elitism=1*, *n_islands=1*, *migration_interval=10*, *migration_size=2*, *seed_equations=None*, *model_selection='bic'*, *selection_tolerance=0.01*, *refit=False*, *patience=None*, *time_limit=None*, *max_evaluations=None*, *feature_names=None*, *random_state=None*, *verbose=0*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/models/mggp.html#MultiGeneRegressor)

Bases: `_GeneOps`, `EvolutionaryEstimator`, [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin)

Multi-gene genetic programming (MGGP) for symbolic regression.

Parameters:

**population_size, generations**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**max_genes**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=4

Maximum number of genes $m$.

**functions**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

**init_depth**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int), default=(1, 3)

Depth range of new genes.

**max_depth**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=5

Maximum depth of a gene.

**selection, tournament_size**`as``in`[`SymbolicRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.SymbolicRegressor.html#eqdisco.models.SymbolicRegressor)

**p_crossover**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.8

**p_high_level**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.3

Share of crossovers that exchange whole genes.

**p_add_gene, p_delete_gene**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Probabilities of the gene-level mutations.

**ridge**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1e-8

Ridge penalty of the weight estimation (numerical stability).

**parsimony**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.0

Penalty per node.

**err_guided**{[`False`](https://docs.python.org/3/builtins/constants.html#False), [`True`](https://docs.python.org/3/builtins/constants.html#True), “replace”}, default=False

ERR-guided variation (**new in eqdisco**, experimental): the gene to be replaced is chosen with probability inversely proportional to its error reduction ratio, the donor gene with probability proportional to it (`True`) or uniformly (`"replace"`).

**model_selection, selection_tolerance, refit, random_state**`as``in`[`SymbolicRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.SymbolicRegressor.html#eqdisco.models.SymbolicRegressor)

Attributes:

**equation_**`Equation`

**pareto_front_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Equation`

**genes_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Expression`

The genes of the selected model (without weights).

**coef_, intercept_**`weights``of``the``selected``model`

**history_**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

gene_table(*X=None*, *y=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/models/mggp.html#MultiGeneRegressor.gene_table)

ERR, weight and formula of every gene of the selected model (pandas DataFrame).
