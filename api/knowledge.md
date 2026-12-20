> Prior knowledge: physical units, shape constraints and symmetries. eqdisco.knowledge.units – unit algebra, dimensional consistency of expressions, Buckingham Pi groups;

Source: https://complexsystemsintelligence.github.io/eqdisco/api/knowledge.html

# Domain knowledge

Prior knowledge: physical units, shape constraints and symmetries.

- `eqdisco.knowledge.units` – unit algebra, dimensional consistency of expressions, Buckingham $\Pi$ groups;

- `eqdisco.knowledge.constraints` – shape constraints (monotonicity, convexity, bounds) checked by interval arithmetic or sampling;

- `eqdisco.knowledge.symmetry` – separability and symmetry tests on data or black-box models.

Units and dimensional analysis, shape constraints, symmetry and separability tests.

## Classes

| [`Unit`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.Unit.html#eqdisco.knowledge.Unit)([exponents]) | Exponents of the SI base units; supports `*`, `/`and `**`. |
|---|---|
| [`ShapeConstraint`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.ShapeConstraint.html#eqdisco.knowledge.ShapeConstraint)(kind[, variable, lower, ...]) | A constraint on the model or on one of its partial derivatives. |

## Functions

| [`parse_unit`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.parse_unit.html#eqdisco.knowledge.parse_unit)(text) | Parse a unit such as `"kg*m/s^2"`, `"1/s"`, `"N"`or `"1"`(dimensionless). |
|---|---|
| [`check_units`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.check_units.html#eqdisco.knowledge.check_units)(equation, units[, ...]) | Dimensional analysis of an equation. |
| [`unit_violations`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.unit_violations.html#eqdisco.knowledge.unit_violations)(expr, units, feature_names) | Number of dimensional violations (used as a penalty by the search). |
| [`buckingham_pi`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.buckingham_pi.html#eqdisco.knowledge.buckingham_pi)(units[, target]) | Dimensionless groups of the variables (Buckingham $\Pi$ theorem). |
| [`dimensionless_features`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.dimensionless_features.html#eqdisco.knowledge.dimensionless_features)(X, feature_names, groups) | Values of the dimensionless groups $\Pi_k=\prod_j x_j^{a_{kj}}$ from data. |
| [`check_constraints`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.check_constraints.html#eqdisco.knowledge.check_constraints)(equation, constraints[, ...]) | Share of the domain where each constraint is violated. |
| [`constraint_violation`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.constraint_violation.html#eqdisco.knowledge.constraint_violation)(expr, constraints, domain) | Mean share of the domain where the constraints fail (0 = all satisfied). |
| [`fit_surrogate`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.fit_surrogate.html#eqdisco.knowledge.fit_surrogate)(X, y[, hidden, random_state, ...]) | Smooth neural-network surrogate of the data (standardized inputs and output). |
| [`separability`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.separability.html#eqdisco.knowledge.separability)(f, X, group_a[, kind, n_pairs, ...]) | Relative violation of separability between `group_a` and the other variables. |
| [`interaction_matrix`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.interaction_matrix.html#eqdisco.knowledge.interaction_matrix)(f, X[, kind, n_pairs, ...]) | Pairwise interaction strength: separability of variable `i` from `j` with the others fixed. |
| [`symmetry_tests`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.symmetry_tests.html#eqdisco.knowledge.symmetry_tests)(f, X[, feature_names, n, ...]) | Translational and scaling symmetries of every pair of variables. |
| [`suggest_structure`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.knowledge.suggest_structure.html#eqdisco.knowledge.suggest_structure)(f, X[, feature_names, tol]) | Plain-language list of the separabilities and symmetries detected (threshold `tol`). |
