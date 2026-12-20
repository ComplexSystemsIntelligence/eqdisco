> Additive terms of an equation with their weights, ERR and unique contributions. The equation is split at its top-level sums (eqdisco.models.mggp.split_terms());

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.term_table.html

# eqdisco.analysis.term_table

eqdisco.analysis.term_table(*equation*, *X*, *y*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/analysis/validation.html#term_table)

Additive terms of an equation with their weights, ERR and unique contributions.

The equation is split at its top-level sums (`eqdisco.models.mggp.split_terms()`); the terms are refitted by least squares with an intercept, ordered by forward orthogonal least squares, and each term gets its error reduction ratio (in that order) and its unique contribution (the share of the output variance lost when it alone is removed). This is the GP-OLS view of any model.
