> Evolve k explicit features z_j=F_j(x) for a goal. Number of features k (2 for a map of the data). sammon – preserve the distances of the standardized data (Sammon stress, the features are compared up to a common scale);

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.SymbolicTransformer.html

# eqdisco.models.SymbolicTransformer

classeqdisco.models.SymbolicTransformer(*n_components=2*, *goal='sammon'*, *population_size=200*, *generations=40*, *functions=('add','sub','mul','div','sqrt','log','exp')*, *init_depth=(1,3)*, *max_depth=5*, *selection='tournament'*, *tournament_size=5*, *p_crossover=0.8*, *p_high_level=0.3*, *p_constant=0.2*, *const_range=(-5.0,5.0)*, *parsimony=0.0*, *variable_penalty=0.0*, *max_samples=200*, *standardize=True*, *elitism=1*, *patience=None*, *time_limit=None*, *feature_names=None*, *random_state=None*, *verbose=0*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/models/mggp.html#SymbolicTransformer)

Bases: `_GeneOps`, `EvolutionaryEstimator`, [`TransformerMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.TransformerMixin.html#sklearn.base.TransformerMixin)

Evolve $k$ explicit features $z_j=F_j(\mathbf{x})$ for a goal.

Parameters:

**n_components**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2

Number of features $k$ (2 for a map of the data).

**goal**{“sammon”, “fisher”, “knn”, “target”} `or`[`callable()`](https://docs.python.org/3/builtins/functions.html#callable)

- `sammon` – preserve the distances of the standardized data (Sammon stress, the features are compared up to a common scale);

- `fisher` – separate the classes `y` (inverse Fisher criterion);

- `knn` – leave-one-out error of a 5-nearest-neighbour classifier of `y` in the feature space;

- `target` – predict the target `y` by a linear model of the features (goal-oriented projection for soft sensors);

- callable `cost(Z,X,y)->float` to minimize.

**variable_penalty**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.0

Cost per distinct input variable used (feature selection pressure).

**max_samples**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=200

Samples used to evaluate distance-based goals.

**The evolutionary parameters are those of :class:`MultiGeneRegressor`.**

Attributes:

**equations_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Equation`

The $k$ features.

**history_**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

transform(*X*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/models/mggp.html#SymbolicTransformer.transform)

Feature values; standardized with the training mean and scale if `standardize`.
