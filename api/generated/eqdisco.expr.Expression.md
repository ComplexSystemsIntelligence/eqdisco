> A symbolic expression stored as a prefix sequence of Node. Prefix sequence; it must describe a single complete tree. Names used by the printers (variables are always referenced by index).

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.Expression.html

# eqdisco.expr.Expression

classeqdisco.expr.Expression(*nodes*, *feature_names=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A symbolic expression stored as a prefix sequence of [`Node`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.Node.html#eqdisco.expr.Node).

Parameters:

**nodes**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`Node`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.expr.Node.html#eqdisco.expr.Node)

Prefix sequence; it must describe a single complete tree.

**feature_names**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Names used by the printers (variables are always referenced by index).

children(*i*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.children)

Indices of the children of node `i`.

propertydepth

Length of the longest root–leaf path (a leaf has depth 0).

depths()[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.depths)

Depth of every node (distance from the root).

evaluate(*X*, *theta=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.evaluate)

Evaluate $f(\mathbf{x}_k;\boldsymbol\theta)$ for every row of `X`.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`N`, `n`)

**theta**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like), `optional`

Parameter values to use instead of the stored ones.

Returns:

[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (N,)

classmethodfrom_string(*text*, *pset=None*, *feature_names=None*, *params=True*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.from_string)

Parse an infix string such as `"2*x0+sin(x1)"`.

Function names of the registry (`sqrt`, `exp`, `aq`, …) and `^` for powers are understood.

classmethodfrom_sympy(*expr*, *pset=None*, *feature_names=None*, *params=True*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.from_sympy)

Build an expression from a SymPy expression.

Symbols must be feature names (or `x0,x1,...`). Numbers become parameters when `params` is true, except integer exponents, which are expressed with `square`, `cube`, `sqrt`, `inv` or fixed constants.

interval(*lower*, *upper*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.interval)

Interval evaluation: bounds of $f$ over boxes.

Parameters:

**lower, upper**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n,) `or` (`B`, `n`)

Lower and upper corners of one or `B` boxes.

Returns:

**lo, hi**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (B,)

Guaranteed (possibly loose) bounds of the expression on each box.

jacobian(*X*, *theta=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.jacobian)

Output and Jacobian $\partial f/\partial\boldsymbol\theta$ (forward mode).

Returns:

**value**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (N,)

**J**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`N`, `p`)

key()[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.key)

Structural key (parameters ignored) used for deduplication.

latex(*feature_names=None*, *digits=4*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.latex)

LaTeX string (via SymPy) with `digits` significant digits.

staticlinear_combination(*terms*, *weights*, *intercept=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.linear_combination)

Build $w_0 + \sum_i w_i F_i$ as one expression (weights are parameters).

param_positions()[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.param_positions)

Node indices of the parameters (non-fixed constants), prefix order.

parents()[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.parents)

Parent index of every node (-1 for the root).

replace(*i*, *new*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.replace)

A copy with the subtree at `i` replaced by `new`.

propertysize

Number of nodes $|f|$.

subtree(*i*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.subtree)

The subtree rooted at node `i` as a new expression.

propertytheta

Vector of parameter values $\boldsymbol\theta$ in prefix order.

to_list()[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.to_list)

JSON-friendly list of nodes: `["f",name]`, `["v",j]`, `["c",value,fixed]`.

to_string(*feature_names=None*, *digits=4*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.to_string)

Infix string with the minimum of parentheses; negative terms are printed with minus signs.

to_sympy(*feature_names=None*, *symbolic_params=False*, *digits=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.to_sympy)

Convert to a SymPy expression.

Protected operators become their plain mathematical counterparts. With `symbolic_params=True` the parameters are symbols `theta_0,...`.

propertyvariables

Sorted indices of the variables that occur in the expression.

with_theta(*theta*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/expr.html#Expression.with_theta)

A copy with the parameters replaced by `theta`.
