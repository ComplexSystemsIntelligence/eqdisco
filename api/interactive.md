> Interactive figures (plotly, optional dependency). pareto_figure() – error–complexity front with the equations on hover; response_surface() – the model over two variables with the data;

Source: https://complexsystemsintelligence.github.io/eqdisco/api/interactive.html

# Interactive figures

Interactive figures (plotly, optional dependency).

- [`pareto_figure()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.interactive.pareto_figure.html#eqdisco.interactive.pareto_figure) – error–complexity front with the equations on hover;

- [`response_surface()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.interactive.response_surface.html#eqdisco.interactive.response_surface) – the model over two variables with the data;

- [`convergence_figure()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.interactive.convergence_figure.html#eqdisco.interactive.convergence_figure) – the run history.

Install the extra with `pipinstall"eqdisco[interactive]"`.

Plotly Pareto fronts, response surfaces and convergence plots.

## Functions

| [`pareto_figure`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.interactive.pareto_figure.html#eqdisco.interactive.pareto_figure)(models[, X, y, metric]) | Plotly scatter of the Pareto front; hover shows the equation. |
|---|---|
| [`response_surface`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.interactive.response_surface.html#eqdisco.interactive.response_surface)(equation, X[, y, i, j, n]) | 3-D surface of the equation over variables `i` and `j` (others at their medians). |
| [`convergence_figure`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.interactive.convergence_figure.html#eqdisco.interactive.convergence_figure)(history) | Best and median loss per generation. |
