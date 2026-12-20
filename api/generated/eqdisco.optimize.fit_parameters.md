> Nonlinear least-squares estimate of the parameters boldsymbolθ. Minimizes Σ_k (y_k - f(x_k;boldsymbolθ))^2 with scipy.optimize.least_squares() using the analytic Jacobian of Expression.jacobian().

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.optimize.fit_parameters.html

# eqdisco.optimize.fit_parameters

eqdisco.optimize.fit_parameters(*expr*, *X*, *y*, *theta0=None*, *method='lm'*, *max_iter=100*, *sample_weight=None*, *restarts=0*, *random_state=None*, *bounds=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/optimize.html#fit_parameters)

Nonlinear least-squares estimate of the parameters $\boldsymbol\theta$.

Minimizes $\sum_k (y_k - f(\mathbf{x}_k;\boldsymbol\theta))^2$ with [`scipy.optimize.least_squares()`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html#scipy.optimize.least_squares) using the analytic Jacobian of `Expression.jacobian()`.

Parameters:

**expr**`Expression`

**X, y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)

**theta0**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like), `optional`

Start values (default: the stored parameters).

**method**{“lm”, “trf”}

Levenberg–Marquardt (default) or trust-region reflective (needed with bounds).

**max_iter**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Maximum number of function evaluations per start, as a multiple of the number of parameters (`max_nfev=max_iter*(p+1)`).

**restarts**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Additional random starts around `theta0`; the best solution is kept.

**bounds**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of``arrays`, `optional`

Box constraints on the parameters (requires `method="trf"`).

Returns:

[`FitResult`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.optimize.FitResult.html#eqdisco.optimize.FitResult)

The parameters, the final cost (half the residual sum of squares), a success flag, the number of evaluations and the updated expression. If the optimizer fails, the start values are returned with `success=False`.
