> A symbolic model hat y = f(x;boldsymbolθ). The model, with fitted parameters. Names of the input variables (column order of X). Training (or validation) metrics, e.g. {"mse":..., "r2":...}.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.equation.Equation.html

# eqdisco.equation.Equation

classeqdisco.equation.Equation(*expr*, *feature_names=None*, *metrics=None*, *meta=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/equation.html#Equation)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A symbolic model $\hat y = f(\mathbf{x};\boldsymbol\theta)$.

Parameters:

**expr**`Expression`

The model, with fitted parameters.

**feature_names**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Names of the input variables (column order of `X`).

**metrics**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict), `optional`

Training (or validation) metrics, e.g. `{"mse":...,"r2":...}`.

**meta**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict), `optional`

Free-form metadata (method, generation found, seed, …).

propertycomplexity

Number of nodes (use `complexity_of()` for other measures).

evaluate_metrics(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/equation.html#Equation.evaluate_metrics)

All regression metrics of [`regression_metrics()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.equation.regression_metrics.html#eqdisco.equation.regression_metrics) on `(X,y)`.

classmethodfrom_string(*text*, *feature_names=None*, ***kw*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/equation.html#Equation.from_string)

Parse an equation such as `"3.2*x0*exp(-0.5*x1)"`.

latex(*digits=4*, *lhs=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/equation.html#Equation.latex)

LaTeX string, e.g. `eq.latex(lhs="y")` gives `y=...`.

predict(*X*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/equation.html#Equation.predict)

Model output for every row of `X` (array or DataFrame).

refit(*X*, *y*, *method='lm'*, *restarts=0*, *random_state=None*, *sample_weight=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/equation.html#Equation.refit)

Re-estimate the parameters by nonlinear least squares (structure unchanged).

rounded(*digits=4*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/equation.html#Equation.rounded)

A copy with every parameter rounded to `digits` significant digits.

score(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/equation.html#Equation.score)

$R^2$ on `(X,y)`.

sympy(*simplify=False*, *digits=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/equation.html#Equation.sympy)

SymPy form (optionally simplified with `sympy.simplify()`).

to_dict()[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/equation.html#Equation.to_dict)

Lossless JSON-friendly dictionary (`Equation.from_dict` restores it).

propertyvariables

Names of the variables that occur in the equation.
