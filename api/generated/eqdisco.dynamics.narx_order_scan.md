> Model order selection: FROLS on a polynomial NARX library for every (n_a, n_b). Returns a table with the orders, the number of selected terms, the one-step R^2 and the information criterion, sorted by the criterion.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.dynamics.narx_order_scan.html

# eqdisco.dynamics.narx_order_scan

eqdisco.dynamics.narx_order_scan(*u*, *y*, *max_na=4*, *max_nb=4*, *nk=1*, *degree=2*, *criterion='bic'*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/dynamics.html#narx_order_scan)

Model order selection: FROLS on a polynomial NARX library for every $(n_a, n_b)$.

Returns a table with the orders, the number of selected terms, the one-step $R^2$ and the information criterion, sorted by the criterion.

## Examples using `eqdisco.dynamics.narx_order_scan`

!

[Model order selection for NARX models](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/06_dynamics/plot_23_order_selection.html)

Model order selection for NARX models
