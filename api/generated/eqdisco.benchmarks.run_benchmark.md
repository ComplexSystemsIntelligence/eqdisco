> Run {name: estimator} on the named problems with n_runs seeds each. Returns one row per (method, problem, run) with r2_train, r2_test, size, time, solved and the equation.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.benchmarks.run_benchmark.html

# eqdisco.benchmarks.run_benchmark

eqdisco.benchmarks.run_benchmark(*estimators*, *problems*, *n_runs=3*, *noise=0.0*, *random_state=0*, *verbose=False*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/benchmarks.html#run_benchmark)

Run `{name:estimator}` on the named problems with `n_runs` seeds each.

Returns one row per (method, problem, run) with `r2_train`, `r2_test`, `size`, `time`, `solved` and the equation.

## Examples using `eqdisco.benchmarks.run_benchmark`

!

[A small benchmark of methods](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/10_mlops/plot_40_benchmark.html)

A small benchmark of methods
