> A benchmark problem by name. Gaussian noise added to the training target, with standard deviation noise times the standard deviation of the noise-free target (the noise convention of SRBench, La Cava et al., 2021).

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.get_problem.html

# eqdisco.datasets.get_problem

eqdisco.datasets.get_problem(*name*, *noise=0.0*, *random_state=0*, *n_train=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/datasets.html#get_problem)

A benchmark problem by name.

Parameters:

**noise**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.0

Gaussian noise added to the *training* target, with standard deviation `noise` times the standard deviation of the noise-free target (the noise convention of SRBench, La Cava et al., 2021).

**n_train**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Override the default number of training samples.

## Examples using `eqdisco.datasets.get_problem`

!

[Five selection schemes on one problem](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/02_gp/plot_05_selection_schemes.html)

Five selection schemes on one problem

!

[Bloat and its control](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/02_gp/plot_06_bloat_control.html)

Bloat and its control

!

[The Pareto front and the choice of one model](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/02_gp/plot_08_pareto_selection.html)

The Pareto front and the choice of one model

!

[Diversity: semantic crossover and islands](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/02_gp/plot_09_diversity.html)

Diversity: semantic crossover and islands

!

[Fast Function Extraction (FFX)](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/04_sparse/plot_17_ffx.html)

Fast Function Extraction (FFX)

!

[Exhaustive search with a description length](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/04_sparse/plot_18_exhaustive.html)

Exhaustive search with a description length

!

[Learning a grammar of good expressions (new in eqdisco)](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/05_probabilistic/plot_20_grammar_ce.html)

Learning a grammar of good expressions (new in eqdisco)

!

[Physical units: dimensional consistency and Buckingham groups](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/08_knowledge/plot_29_units.html)

Physical units: dimensional consistency and Buckingham groups

!

[Separability and symmetries detected from data](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/08_knowledge/plot_31_symmetry.html)

Separability and symmetries detected from data

!

[Simplification of evolved models](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/09_analysis/plot_32_simplification.html)

Simplification of evolved models

!

[Sensitivity analysis of a discovered model](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/09_analysis/plot_34_sensitivity.html)

Sensitivity analysis of a discovered model

!

[Building blocks and variable interactions](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/09_analysis/plot_35_building_blocks.html)

Building blocks and variable interactions

!

[A one-page report of a search](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/10_mlops/plot_41_dashboard.html)

A one-page report of a search
