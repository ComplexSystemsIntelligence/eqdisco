> Simplification pipeline: rules, optional SymPy, optional refit and rounding. Data for the checks of SymPy simplification, refitting and rounding. Also try simplify_sympy().

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.simplify.html

# eqdisco.simplify.simplify

eqdisco.simplify.simplify(*model*, *X=None*, *y=None*, *sympy=False*, *refit=False*, *round_digits=False*, *tolerance=0.01*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/simplify.html#simplify)

Simplification pipeline: rules, optional SymPy, optional refit and rounding.

Parameters:

**model**`Equation` or `Expression`

**X, y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like), `optional`

Data for the checks of SymPy simplification, refitting and rounding.

**sympy**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Also try [`simplify_sympy()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.simplify_sympy.html#eqdisco.simplify.simplify_sympy).

**refit**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Re-estimate the parameters by Levenberg–Marquardt (needs `X,y`).

**round_digits**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Round the parameters with [`round_coefficients()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.simplify.round_coefficients.html#eqdisco.simplify.round_coefficients) (needs `X,y`).

## Examples using `eqdisco.simplify.simplify`

!

[A critical equation for reactor runaway](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/07_beyond/plot_26_runaway_classifier.html)

A critical equation for reactor runaway

!

[Simplification of evolved models](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/09_analysis/plot_32_simplification.html)

Simplification of evolved models

!

[Exporting equations to code, spreadsheets and PMML](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/10_mlops/plot_38_export.html)

Exporting equations to code, spreadsheets and PMML

!

[A one-page report of a search](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/10_mlops/plot_41_dashboard.html)

A one-page report of a search
