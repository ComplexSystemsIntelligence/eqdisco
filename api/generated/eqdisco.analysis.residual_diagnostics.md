> Statistical tests of the residuals e=y-hat y. Number of autocorrelation lags of the Ljung–Box test. Order of the samples for the autocorrelation tests (time, position); default: the given order.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.residual_diagnostics.html

# eqdisco.analysis.residual_diagnostics

eqdisco.analysis.residual_diagnostics(*y*, *yhat*, *lags=10*, *order=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/analysis/validation.html#residual_diagnostics)

Statistical tests of the residuals $e=y-\hat y$.

Parameters:

**lags**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Number of autocorrelation lags of the Ljung–Box test.

**order**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like), `optional`

Order of the samples for the autocorrelation tests (time, position); default: the given order.

Returns:

[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

`mean`, `std`, `skewness`, `kurtosis`; `shapiro_p` (normality, Shapiro and Wilk, 1965); `durbin_watson` (about 2 without first-order autocorrelation; Durbin and Watson, 1950); `ljung_box_q` and `ljung_box_p` (Ljung and Box, 1978); `breusch_pagan_lm` and `breusch_pagan_p` (variance against $\hat y$; Breusch and Pagan, 1979).

## Examples using `eqdisco.analysis.residual_diagnostics`

!

[Validation and uncertainty of a discovered law](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/09_analysis/plot_33_validation_uncertainty.html)

Validation and uncertainty of a discovered law
