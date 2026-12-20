> Equation discovery methods (scikit-learn compatible estimators). tree-based genetic programming (Koza, 1992) with linear scaling, parameter optimization, five selection schemes, islands

Source: https://complexsystemsintelligence.github.io/eqdisco/api/models.html

# Estimators

Equation discovery methods (scikit-learn compatible estimators).

| Estimator | Method |
|---|---|
| `SymbolicRegressor` | tree-based genetic programming (Koza, 1992) with linear scaling, parameter optimization, five selection schemes, islands |
| `SymbolicClassifier` | symbolic decision functions; critical equations (Kummer et al., 2019) |
| `MultiGeneRegressor` | multi-gene GP with least-squares weights (Searson et al., 2010) |
| `GPOLSRegressor` | GP-OLS: OLS/ERR pruning of terms (Madár, Abonyi and Szeifert, 2005) |
| `CooperativeOLSRegressor` | cooperative GP with OLS credit assignment (new in eqdisco) |
| `SymbolicTransformer` | goal-oriented symbolic features (Dörgő, Kulcsár and Abonyi, 2021) |
| `SparseRegressor` | STLSQ, Lasso, FROLS, best subset over a term library |
| `FFXRegressor` | Fast Function Extraction (McConaghy, 2011) |
| `ExhaustiveRegressor` | exhaustive enumeration with description length (Bartlett et al., 2024) |
| `BayesianSymbolicRegressor` | MCMC over expressions with parallel tempering (after Guimerà et al., 2020) |
| `GrammarCERegressor` | risk-seeking cross-entropy over a probabilistic grammar (new in eqdisco) |
| `LLMGuidedRegressor` | proposals of a language model or templates with constant fitting |
| `SymbolicEnsemble` | bootstrap ensembles of any of the above |

All search methods with the scikit-learn API.

## Classes

| [`SymbolicRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.SymbolicRegressor.html#eqdisco.models.SymbolicRegressor)([population_size, ...]) | Genetic programming for symbolic regression. |
|---|---|
| [`SymbolicClassifier`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.SymbolicClassifier.html#eqdisco.models.SymbolicClassifier)([population_size, ...]) | Genetic programming for classification by a symbolic decision function. |
| [`MultiGeneRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.MultiGeneRegressor.html#eqdisco.models.MultiGeneRegressor)([population_size, ...]) | Multi-gene genetic programming (MGGP) for symbolic regression. |
| [`GPOLSRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.GPOLSRegressor.html#eqdisco.models.GPOLSRegressor)([population_size, ...]) | GP-OLS: genetic programming with orthogonal-least-squares pruning (Madár et al., 2005). |
| [`SymbolicTransformer`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.SymbolicTransformer.html#eqdisco.models.SymbolicTransformer)([n_components, goal, ...]) | Evolve $k$ explicit features $z_j=F_j(\mathbf{x})$ for a goal. |
| [`Genes`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.Genes.html#eqdisco.models.Genes)(genes) | An immutable list of gene trees (a multi-gene individual). |
| [`CooperativeOLSRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.CooperativeOLSRegressor.html#eqdisco.models.CooperativeOLSRegressor)([population_size, ...]) | Cooperative GP whose population is a library of terms selected by OLS (new in eqdisco). |
| [`SparseRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.SparseRegressor.html#eqdisco.models.SparseRegressor)([library, degree, ...]) | Sparse regression over a library of candidate terms. |
| [`FFXRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.FFXRegressor.html#eqdisco.models.FFXRegressor)([interactions, n_knots, ...]) | Fast Function Extraction (FFX; McConaghy, 2011). |
| [`ExhaustiveRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.ExhaustiveRegressor.html#eqdisco.models.ExhaustiveRegressor)([functions, max_size, ...]) | Exhaustive symbolic regression with description-length ranking. |
| [`BayesianSymbolicRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.BayesianSymbolicRegressor.html#eqdisco.models.BayesianSymbolicRegressor)([functions, ...]) | Posterior sampling of model structures by Metropolis moves with parallel tempering. |
| [`GrammarCERegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.GrammarCERegressor.html#eqdisco.models.GrammarCERegressor)([functions, ...]) | Risk-seeking cross-entropy search over a probabilistic expression grammar. |
| [`LLMGuidedRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.LLMGuidedRegressor.html#eqdisco.models.LLMGuidedRegressor)([proposer, n_iterations, ...]) | Iterative equation discovery with a proposer (LLM or templates) and constant fitting. |
| [`SymbolicEnsemble`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.SymbolicEnsemble.html#eqdisco.models.SymbolicEnsemble)([estimator, n_estimators, ...]) | Bootstrap ensemble of any eqdisco regressor. |

## Functions

| [`logistic_scaling`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.logistic_scaling.html#eqdisco.models.logistic_scaling)(f, t[, sample_weight, n_iter]) | Intercept and slope of $P(t=1)=\sigma(a+bf)$by Newton--Raphson (1-D logistic regression). |
|---|---|
| [`split_terms`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.split_terms.html#eqdisco.models.split_terms)(expr) | Split an expression at its top-level `add`/`sub`/`neg` nodes. |
| [`polynomial_library`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.polynomial_library.html#eqdisco.models.polynomial_library)(n_features[, degree, ...]) | All monomials of total degree 1..``degree`` (without the constant). |
| [`function_library`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.function_library.html#eqdisco.models.function_library)(n_features[, functions, ...]) | Unary functions applied to every variable: $g(x_j)$. |
| [`hinge_library`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.hinge_library.html#eqdisco.models.hinge_library)(X[, n_knots, feature_names]) | Hinge functions $\max(0, x_j-t)$ and $\max(0, t-x_j)$ at quantile knots. |
| [`make_library`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.make_library.html#eqdisco.models.make_library)(n_features[, degree, ...]) | Polynomial terms, unary functions of the variables and (optionally) hinges. |
| [`library_matrix`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.library_matrix.html#eqdisco.models.library_matrix)(terms, X) | Regressor matrix $\Theta(\mathbf{X})$: one column per term. |
| [`stlsq`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.stlsq.html#eqdisco.models.stlsq)(Theta, y[, threshold, ridge, ...]) | Sequentially thresholded least squares (Brunton, Proctor and Kutz, 2016). |
| [`enumerate_expressions`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.models.enumerate_expressions.html#eqdisco.models.enumerate_expressions)(pset, max_size[, ...]) | All canonical expressions with at most `max_size` nodes. |
