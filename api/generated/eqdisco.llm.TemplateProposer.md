> Offline proposer that answers with templates (no language model). Candidate equations in the answer format, e.g. "c0*x0^c1". Number of templates per answer (drawn without replacement).

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.TemplateProposer.html

# eqdisco.llm.TemplateProposer

classeqdisco.llm.TemplateProposer(*templates*, *n=5*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/llm.html#TemplateProposer)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Offline proposer that answers with templates (no language model).

Parameters:

**templates**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

Candidate equations in the answer format, e.g. `"c0*x0^c1"`.

**n**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=5

Number of templates per answer (drawn without replacement).

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

**The prompt is ignored except for the variable names, which replace ``x0, x1, …``**

**in the templates. Useful for tests and as a baseline of domain knowledge.**
