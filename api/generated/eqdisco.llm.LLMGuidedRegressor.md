> Iterative equation discovery with a proposer (LLM or templates) and constant fitting. In every iteration the proposer receives the prompt of build_prompt() with the best equations so far;

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.LLMGuidedRegressor.html

# eqdisco.llm.LLMGuidedRegressor

classeqdisco.llm.LLMGuidedRegressor(*proposer=None*, *n_iterations=10*, *n_proposals=5*, *n_feedback=5*, *description=None*, *variable_descriptions=None*, *seed_equations=None*, *model_selection='bic'*, *selection_tolerance=0.01*, *feature_names=None*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/llm.html#LLMGuidedRegressor)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator), [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin)

Iterative equation discovery with a proposer (LLM or templates) and constant fitting.

In every iteration the proposer receives the prompt of [`build_prompt()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.build_prompt.html#eqdisco.llm.build_prompt) with the best equations so far; the proposals are parsed, their constants are fitted by Levenberg–Marquardt with restarts, and the pool of evaluated equations is updated. The final model is chosen from the Pareto front of the pool.

Parameters:

**proposer**[`callable()`](https://docs.python.org/3/builtins/functions.html#callable)

`proposer(prompt)->text`.

**n_iterations**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=10

**n_proposals**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=5

**n_feedback**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=5

Number of best equations shown in the prompt.

**description**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Scientific context of the task.

**variable_descriptions**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict), `optional`

Meaning (and units) of the variables.

**seed_equations**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Initial pool.

Attributes:

**equation_**`Equation`

**pareto_front_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Equation`

**history_**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

**prompts_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

The prompts sent (for auditing).
