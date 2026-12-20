> Large language models as proposal generators for equation discovery. Recent work uses large language models (LLMs) to propose equation skeletons from scientific context and the current best fits, while a numerical optimizer fits…

Source: https://complexsystemsintelligence.github.io/eqdisco/api/llm.html

# Language-model proposals

Large language models as proposal generators for equation discovery.

Recent work uses large language models (LLMs) to propose equation skeletons from scientific context and the current best fits, while a numerical optimizer fits the constants: in-context symbolic regression (Merler et al., 2024), LLM-SR (Shojaee et al., 2025) and concept-guided search (Grayeli et al., 2024).

eqdisco supports this without depending on any LLM service. A *proposer* is any callable `proposer(prompt:str)->str`; it can wrap the client library of any provider. This module builds the prompt from the variables, their meaning, a data summary and the best equations so far, parses the answer into expressions with free constants, and fits them:

- [`build_prompt()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.build_prompt.html#eqdisco.llm.build_prompt), [`parse_proposals()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.parse_proposals.html#eqdisco.llm.parse_proposals), [`propose_expressions()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.propose_expressions.html#eqdisco.llm.propose_expressions);

- [`TemplateProposer`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.TemplateProposer.html#eqdisco.llm.TemplateProposer) – an offline proposer drawing from templates (for tests, teaching and as a knowledge-based baseline);

- [`LLMGuidedRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.LLMGuidedRegressor.html#eqdisco.llm.LLMGuidedRegressor) – the iterative loop of prompt, proposals, constant fitting and feedback. The proposer can also be given to `SymbolicRegressor` (`llm_proposer=`), which injects the proposals into its population.

Proposals are treated as untrusted text: they are parsed by SymPy into the restricted expression language of eqdisco and never executed.

Prompt construction, safe parsing and the LLM-guided regressor.

## Classes

| [`TemplateProposer`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.TemplateProposer.html#eqdisco.llm.TemplateProposer)(templates[, n, random_state]) | Offline proposer that answers with templates (no language model). |
|---|---|
| [`LLMGuidedRegressor`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.LLMGuidedRegressor.html#eqdisco.llm.LLMGuidedRegressor)([proposer, n_iterations, ...]) | Iterative equation discovery with a proposer (LLM or templates) and constant fitting. |

## Functions

| [`build_prompt`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.build_prompt.html#eqdisco.llm.build_prompt)(feature_names, X, y[, best, ...]) | Prompt that asks for `n`new candidate equations. |
|---|---|
| [`parse_proposals`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.parse_proposals.html#eqdisco.llm.parse_proposals)(text, feature_names[, max_size]) | Parse an answer into expressions; constants `c0,c1,...` become parameters (start value 1). |
| [`propose_expressions`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.propose_expressions.html#eqdisco.llm.propose_expressions)(proposer, best, pset, X, y) | Ask the proposer for `n` expressions and fit their parameters; failures give an empty list. |
