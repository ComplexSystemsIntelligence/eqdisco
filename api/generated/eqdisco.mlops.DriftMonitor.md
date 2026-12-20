> Monitor the inputs and residuals of a deployed equation. Reference (training) data. PSI thresholds of a warning and of a retraining recommendation.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.mlops.DriftMonitor.html

# eqdisco.mlops.DriftMonitor

classeqdisco.mlops.DriftMonitor(*equation*, *X_ref*, *y_ref=None*, *psi_warning=0.1*, *psi_retrain=0.25*, *domain_tolerance=0.05*, *ph_delta=0.1*, *ph_lambda=10.0*, *sample_size_correction=True*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/mlops.html#DriftMonitor)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Monitor the inputs and residuals of a deployed equation.

Parameters:

**equation**`Equation`

**X_ref, y_ref**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)

Reference (training) data.

**psi_warning, psi_retrain**[`float`](https://docs.python.org/3/builtins/functions.html#float)

PSI thresholds of a warning and of a retraining recommendation.

**sample_size_correction**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Raise each PSI threshold to the 95 % (warning) or 99 % (retraining) point of the PSI of two same-distribution samples of the actual sizes ([`psi_critical_value()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.mlops.psi_critical_value.html#eqdisco.mlops.psi_critical_value)), so that small batches do not raise false alarms.

**domain_tolerance**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Share of new samples allowed outside the training box before a warning.

**ph_delta, ph_lambda**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Page–Hinkley parameters, relative to the reference residual standard deviation: tolerated drift magnitude and detection threshold.

check(*X_new*, *y_new=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/mlops.html#DriftMonitor.check)

Drift report of a batch of new data.

Returns a dictionary with per-variable PSI and Kolmogorov–Smirnov p-values, the share of samples outside the training box, residual statistics and the Page–Hinkley alarm (if `y_new` is given), and `status` in `{"ok","warning","retrain"}` with the `reasons`.

page_hinkley(*residuals*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/mlops.html#DriftMonitor.page_hinkley)

Page–Hinkley test for an increase of the absolute standardized residual; returns (alarm, index).

## Examples using `eqdisco.mlops.DriftMonitor`

!

[Registry, model card and drift monitoring](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/10_mlops/plot_39_registry_monitoring.html)

Registry, model card and drift monitoring
