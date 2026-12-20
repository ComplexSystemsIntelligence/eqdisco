> Documentation of a discovered equation. Training data: their range becomes the stated validity domain. Default: the metrics stored in the equation. Validation results (e.g. the summary of cross_validate_search()).

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.mlops.ModelCard.html

# eqdisco.mlops.ModelCard

classeqdisco.mlops.ModelCard(*equation*, *name='model'*, *intended_use=''*, *limitations=''*, *X=None*, *y=None*, *metrics=None*, *validation=None*, *constraints=None*, *units=None*, *method=None*, *authors=''*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/mlops.html#ModelCard)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Documentation of a discovered equation.

Parameters:

**equation**`Equation`

**name**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

**intended_use, limitations**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

**X, y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like), `optional`

Training data: their range becomes the stated validity domain.

**metrics**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict), `optional`

Default: the metrics stored in the equation.

**validation**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict), `optional`

Validation results (e.g. the summary of `cross_validate_search()`).

**constraints, units**`optional`

Prior knowledge used or checked.

to_html()[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/mlops.html#ModelCard.to_html)

Self-contained HTML (the Markdown rendered minimally, MathJax for the formula).

## Examples using `eqdisco.mlops.ModelCard`

!

[Registry, model card and drift monitoring](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/10_mlops/plot_39_registry_monitoring.html)

Registry, model card and drift monitoring
