> Delta-method intervals of the model output at X_new. kind="confidence" gives the band of the mean response (mathbf g^mathsf TCov,mathbf g), "prediction" adds the residual variance for a new observation.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.prediction_intervals.html

# eqdisco.analysis.prediction_intervals

eqdisco.analysis.prediction_intervals(*equation*, *X_train*, *y_train*, *X_new*, *alpha=0.05*, *kind='prediction'*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/analysis/uncertainty.html#prediction_intervals)

Delta-method intervals of the model output at `X_new`.

`kind="confidence"` gives the band of the mean response ($\mathbf g^{\mathsf T}\mathrm{Cov}\,\mathbf g$), `"prediction"` adds the residual variance for a new observation. Returns `(yhat,lower,upper)`.

## Examples using `eqdisco.analysis.prediction_intervals`

!

[Validation and uncertainty of a discovered law](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/09_analysis/plot_33_validation_uncertainty.html)

Validation and uncertainty of a discovered law
