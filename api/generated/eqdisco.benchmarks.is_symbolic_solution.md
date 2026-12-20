> True if found - truth is constant or found / truth is a nonzero constant. Floating constants of found are rounded to this many significant digits (and snapped to nearby simple rationals) before the symbolic test.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.benchmarks.is_symbolic_solution.html

# eqdisco.benchmarks.is_symbolic_solution

eqdisco.benchmarks.is_symbolic_solution(*found*, *truth*, *feature_names=None*, *digits=3*, *X=None*, *tol=1e-06*, *affine=False*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/benchmarks.html#is_symbolic_solution)

True if `found-truth` is constant or `found/truth` is a nonzero constant.

Parameters:

**found**`Equation`, `SymPy``expression` or [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

**truth**`SymPy``expression` or [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

**digits**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Floating constants of `found` are rounded to this many significant digits (and snapped to nearby simple rationals) before the symbolic test.

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like), `optional`

If given, a numerical test on `X` is used when the symbolic one is inconclusive: the standard deviation of the difference (or of the ratio) relative to that of the true values must be below `tol`.

**affine**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=False

Also accept `found=a+b*truth` (equivalence up to the linear scaling that eqdisco applies to every candidate), tested numerically on `X` (or on random points of [0.5, 2] when `X` is not given). This is a relaxation of the SRBench criterion and is reported as such.

## Examples using `eqdisco.benchmarks.is_symbolic_solution`

!

[A first search: Kepler’s third law from the planets](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/01_basics/plot_02_kepler.html)

A first search: Kepler's third law from the planets

!

[A one-page report of a search](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/10_mlops/plot_41_dashboard.html)

A one-page report of a search
