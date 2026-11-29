# eqdisco — design contract

This document is the single source of truth for notation, API conventions and
code organisation. Every module, docstring, example and book chapter follows it.
The visual identity and the book conventions are shared with the sister projects
`fuzzyclust`, `graphclust`, `nocad`, `hatvis` and `spmviz` (ComplexSystemsIntelligence).

## 1. Unified notation (docstrings, Sphinx and the book)

| Symbol | Meaning | Code name |
|---|---|---|
| $\mathbf{X}\in\mathbb{R}^{N\times n}$ | data matrix: $N$ samples (rows), $n$ input variables (columns) | `X` |
| $\mathbf{x}_k$ | the $k$-th sample (row of $\mathbf{X}$) | `X[k]` |
| $x_j$ | the $j$-th input variable; the book writes $x_1,\dots,x_n$, the code `x0, x1, ...` unless feature names are given | `feature_names_in_` |
| $\mathbf{y}\in\mathbb{R}^N$ | target values | `y` |
| $\hat{\mathbf{y}}$ | model output | `predict(X)` |
| $f(\mathbf{x};\boldsymbol\theta)$ | a symbolic model (expression) with numeric parameters $\boldsymbol\theta$ | `Expression` |
| $\boldsymbol\theta\in\mathbb{R}^{p}$ | the $p$ numeric parameters (constant leaves) of an expression, in prefix order | `expr.theta` |
| $\mathcal{F}$ | function set: primitives with arity $\ge 1$ | `PrimitiveSet.functions` |
| $\mathcal{T}$ | terminal set: variables and constants | `PrimitiveSet.terminals` |
| $\lvert f\rvert$ | size: number of nodes of the expression tree | `expr.size` |
| $d(f)$ | depth: number of edges on the longest root–leaf path (a single leaf has depth 0) | `expr.depth` |
| $C(f)$ | complexity measure (size by default; weighted and recursive variants) | `complexity(expr, kind=...)` |
| $\mu$ | population size | `population_size` |
| $G$ | number of generations | `generations` |
| $L(\mathbf{y},\hat{\mathbf{y}})$ | loss minimized by the search (MSE by default) | `loss` |
| $a+b\,f$ | linear scaling of an expression (Keijzer, 2003) | `linear_scaling=True` |
| $F_1,\dots,F_m$ | basis functions (genes, regressors, terms) of a linear-in-parameters model | `genes` |
| $\boldsymbol\Phi\in\mathbb{R}^{N\times m}$ | regressor matrix, $\Phi_{ki}=F_i(\mathbf{x}_k)$ | `Phi` |
| $\mathbf{w}\in\mathbb{R}^{m}$, $w_0$ | linear weights and intercept | `coef_`, `intercept_` |
| $\mathrm{ERR}_i$ | error reduction ratio of term $i$ in orthogonal least squares | `err_` |
| $\boldsymbol\Theta(\mathbf{X})$, $\boldsymbol\Xi$ | candidate library and sparse coefficient matrix (SINDy) | `library_`, `coef_` |
| $u(t), y(t)$ | input and output sequences of a dynamic system, $t=1,\dots,T$ | `u`, `y` |
| $n_a, n_b, n_k$ | output order, input order and input delay of a NARX model | `na`, `nb`, `nk` |
| $\dot{\mathbf{z}}=\mathbf{g}(\mathbf{z})$ | ordinary differential equation of the states $\mathbf{z}$ | `ODEModel` |
| $[\underline{x},\overline{x}]$ | interval (lower and upper bound) | `Interval` |
| $\boldsymbol\Pi_1,\dots$ | dimensionless groups (Buckingham $\Pi$ theorem) | `buckingham_pi` |
| $S_j, S_{Tj}$ | first-order and total Sobol indices of $x_j$ | `sobol_indices` |
| $\mathcal{A}$ | archive of non-dominated models (error vs complexity) | `pareto_front_` |

Conventions:
* Samples are rows, variables are columns (scikit-learn convention). Indices are
  0-based in code, 1-based in the book.
* An expression is a **prefix (Polish) sequence of nodes**; a node is a function,
  a variable (column index) or a constant. Constants are *parameters* by default:
  every constant leaf is an entry of $\boldsymbol\theta$ that the numeric optimizers
  may tune. Constants marked `fixed` (e.g. the exponent of `square`) are not.
* Protected operators (division, logarithm, square root, exponential, power) never
  raise and never return `inf` for finite inputs; their symbolic form is the plain
  mathematical function. The analytic quotient $\mathrm{aq}(a,b)=a/\sqrt{1+b^2}$
  is available as a smooth alternative to protected division.
* Fitness is always a quantity to **minimize** (loss). Reported scores ($R^2$) are
  to maximize; they are never used for selection.
* Every fitted model is an `Equation`: an expression with fitted parameters,
  feature names and training metadata. All estimators return `Equation` objects,
  so simplification, analysis, export and deployment work the same way for every
  method.

## 2. API contract

### Estimators
* Every search method is a scikit-learn estimator: `fit(X, y)`, `predict(X)`,
  `score(X, y)` ($R^2$), `get_params`/`set_params`, fitted attributes with a
  trailing underscore. They work in `Pipeline`, `GridSearchCV` and `clone`.
* `X` may be a NumPy array or a pandas DataFrame; column names become variable
  names (`feature_names_in_`).
* Fitted estimators expose `equation_` (the selected `Equation`),
  `pareto_front_` (list of `Equation`, increasing complexity) when the method
  produces several models, and `history_` (pandas DataFrame, one row per
  generation or iteration) for iterative methods.
* `random_state` controls every random decision; two fits with the same seed and
  data return the same equation.

### Equations
* `Equation.predict(X)`, `.sympy()`, `.latex()`, `str(eq)`, `.complexity`,
  `.theta`, `.metrics` (dict), `.to_dict()`/`Equation.from_dict` (lossless JSON).
* `Equation.refit(X, y)` re-estimates the parameters by nonlinear least squares
  without changing the structure.

### Analysis, visualization, export
* Analysis functions take an `Equation` (or a list of them) and data, never mutate
  their inputs, and return plain Python/NumPy/pandas objects or networkx graphs
  whose attributes are scalars (exportable to GraphML/GEXF/JSON).
* Every `plot_*` function returns the matplotlib `Axes` (or `Figure` for
  multi-panel figures), accepts `ax=`, and uses the shared palette: Okabe–Ito
  colors for data and node classes, Pannon blue `#285780` for structure, gray for
  context. Interactive figures (`eqdisco.interactive`) need plotly (optional).
* Exporters write source code (Python, C, MATLAB/Octave, Julia, Excel formulas),
  LaTeX, SymPy, JSON and PMML 4.4; the generated code depends on nothing but the
  standard math library of the target language.

### Optional components
* `mlflow`, `plotly` and any LLM client are optional; the package never imports
  them at import time. LLM support is a *protocol*: a proposer is any callable
  that maps a prompt string to a text answer.

## 3. Code organisation

| Module | Contents |
|---|---|
| `eqdisco.expr` | `Primitive`, `PrimitiveSet`, `Node`, `Expression` (evaluation, forward-mode Jacobian, interval evaluation, SymPy/LaTeX/string conversion, parsing) |
| `eqdisco.equation` | `Equation` (fitted model), linear scaling, metrics |
| `eqdisco.generate` | grow, full, ramped half-and-half, PTC2 |
| `eqdisco.variation` | crossover and mutation operators, semantic and ERR-guided variants |
| `eqdisco.selection` | tournament, double tournament, ε-lexicase, NSGA-II, age–fitness Pareto |
| `eqdisco.fitness` | losses, scores, complexity measures, information criteria |
| `eqdisco.optimize` | linear least squares, Levenberg–Marquardt parameter fitting, rank checks |
| `eqdisco.ols` | orthogonal least squares, error reduction ratios, forward regression |
| `eqdisco.models` | estimators: `SymbolicRegressor`, `MultiGeneRegressor`, `GPOLSRegressor`, `CooperativeOLSRegressor`, `FFXRegressor`, `SparseRegressor`, `SINDy`, `ExhaustiveRegressor`, `BayesianSymbolicRegressor`, `GrammarCERegressor`, `LLMGuidedRegressor`, `SymbolicClassifier`, `SymbolicTransformer`, `SymbolicEnsemble` |
| `eqdisco.dynamics` | lagged regressors, `NARXRegressor`, free-run simulation, derivative estimation, `ODEModel`, `SymbolicODE`, system simulators |
| `eqdisco.knowledge` | units and dimensional analysis, Buckingham Π, shape constraints, symmetry and separability tests |
| `eqdisco.simplify` | rule-based simplification, parameter merging, SymPy simplification, coefficient rounding, canonical forms |
| `eqdisco.analysis` | Pareto tools, validation, residual diagnostics, uncertainty, sensitivity, building blocks, variable interaction networks, model families |
| `eqdisco.viz` | static visualizations (matplotlib) |
| `eqdisco.interactive` | plotly figures (optional) |
| `eqdisco.export` | code, LaTeX, JSON and PMML export, import from JSON/strings |
| `eqdisco.mlops` | model registry, model cards, run tracking, drift monitoring, fingerprints |
| `eqdisco.llm` | prompt construction, parsing of proposals, proposer protocol, offline proposers |
| `eqdisco.datasets` | benchmark problems (Nguyen, Keijzer, Koza, Vladislavleva, Friedman, Feynman subset), dynamic systems, everyday data |
| `eqdisco.benchmarks` | benchmark runner, symbolic solution check, result tables |

## 4. Provenance of the methods

* GP-OLS (OLS-based pruning of genes in linear-in-parameters models): Madár,
  Abonyi & Szeifert, *Ind. Eng. Chem. Res.* 44(9), 3178–3186, 2005,
  doi:10.1021/ie049626e. eqdisco replaces the MATLAB GP-OLS toolbox.
* Critical-equation (decision-function) classification by GP: Kummer, Varga &
  Abonyi, *Comput. Chem. Eng.* 131, 106582, 2019, doi:10.1016/j.compchemeng.2019.106582.
* Goal-oriented dimension reduction by multi-gene GP: Dörgő, Kulcsár & Abonyi,
  *Chem. Eng. Sci.* 244, 116769, 2021, doi:10.1016/j.ces.2021.116769; visualization
  of high-dimensional data by GP: Kulcsár et al., 2014, doi:10.1007/978-3-319-00930-8_20.
* Methods of other authors are implemented from the original publications listed in
  the docstrings and in the book; methods marked **new in eqdisco** (ERR-guided
  variation, cooperative OLS-GP, building-block library learning, risk-seeking
  grammar cross-entropy search, model-family analysis) are contributions of this
  package and are described as such.
