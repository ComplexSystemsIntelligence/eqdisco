"""Tree-based genetic programming for symbolic regression and classification.

:class:`SymbolicRegressor` is a complete, configurable genetic-programming system
in the tradition of Koza (1992): ramped half-and-half initialization, subtree
crossover and five mutation operators, with the improvements that two decades of
research have shown to matter --

* linear scaling of every candidate (Keijzer, 2003);
* parameter optimization by Levenberg--Marquardt with exact Jacobians, applied
  to the best offspring (Kommenda et al., 2020; Burlacu et al., 2020);
* five selection schemes: tournament, double tournament (Luke and Panait, 2002),
  ε-lexicase (La Cava et al., 2016), NSGA-II on error and complexity (Deb et al.,
  2002; Kommenda et al., 2016) and age--fitness Pareto optimization (Schmidt and
  Lipson, 2011);
* semantic similarity-based crossover (Uy et al., 2011);
* islands with ring migration, a Pareto archive of accuracy and complexity, and
  explicit model selection rules;
* prior knowledge: shape constraints (Kronberger et al., 2022) and dimensional
  consistency (:mod:`eqdisco.knowledge`), seed equations;
* library learning from frequent building blocks and LLM proposals as injected
  offspring (**new in eqdisco**, :mod:`eqdisco.analysis.building_blocks`,
  :mod:`eqdisco.llm`).

:class:`SymbolicClassifier` evolves a decision function :math:`f(\\mathbf{x})`
whose sign separates two classes -- the *critical equation* of Kummer, Varga and
Abonyi (2019) -- or whose logistic transform estimates the class probability.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.base import ClassifierMixin, RegressorMixin, clone

from ..equation import Equation, regression_metrics, scaled_expression
from ..expr import DEFAULT_FUNCTIONS, Expression
from ..fitness import complexity as complexity_of
from ..fitness import get_loss, per_case_errors
from ..generate import full, grow
from ..optimize import fit_parameters, linear_scaling
from ..variation import (
    constant_mutation,
    hoist_mutation,
    insert_mutation,
    point_mutation,
    semantic_crossover,
    shrink_mutation,
    subtree_crossover,
    subtree_mutation,
    within_limits,
)
from ._engine import EvolutionaryEstimator, Record, check_Xy, feature_names_of

__all__ = ["SymbolicRegressor", "SymbolicClassifier"]


def _to_expr(s, pset) -> Expression:
    if isinstance(s, Equation):
        return Expression(s.expr.nodes, pset.feature_names)
    if isinstance(s, Expression):
        return Expression(s.nodes, pset.feature_names)
    return Expression.from_string(str(s), pset)


class _TreeGP(EvolutionaryEstimator):
    """Shared hooks of the single-tree estimators."""

    # -- individuals ---------------------------------------------------------------
    def _new_individual(self, rng, depth):
        if rng.random() < 0.5:
            return full(self._pset, depth, rng)
        return grow(self._pset, depth, rng, min_depth=1 if depth > 0 else 0)

    def _seed_individuals(self):
        out = []
        for s in self.seed_equations or []:
            try:
                out.append(_to_expr(s, self._pset))
            except Exception:
                continue
        return out

    def _within_limits(self, ind):
        return within_limits(ind, self.max_depth, self.max_size)

    def _crossover(self, a, b, rng):
        if self.crossover == "semantic":
            return semantic_crossover(a, b, self._Xsem, rng)
        return subtree_crossover(a, b, rng)

    def _mutate(self, a, rng):
        ops = np.array(
            [self.p_subtree_mutation, self.p_point_mutation, self.p_hoist_mutation, self.p_constant_mutation, self.p_shrink_mutation, self.p_insert_mutation],
            float,
        )
        if ops.sum() <= 0:
            return a.copy()
        k = rng.choice(len(ops), p=ops / ops.sum())
        if k == 0:
            return subtree_mutation(a, self._pset, rng)
        if k == 1:
            return point_mutation(a, self._pset, rng)
        if k == 2:
            return hoist_mutation(a, rng)
        if k == 3:
            return constant_mutation(a, rng)
        if k == 4:
            return shrink_mutation(a, self._pset, rng)
        return insert_mutation(a, self._pset, rng)

    def _size(self, ind):
        return ind.size

    # -- knowledge penalties -----------------------------------------------------
    def _penalty(self, expr: Expression) -> float:
        v = 0.0
        if self.constraints:
            from ..knowledge.constraints import constraint_violation

            v += constraint_violation(expr, self.constraints, self._domain)
        if self.units is not None:
            from ..knowledge.units import unit_violations

            v += min(1.0, 0.5 * unit_violations(expr, self.units, self._pset.feature_names))
        return v

    # -- injected offspring -------------------------------------------------------
    def _extra_offspring(self, rng, population, generation):
        extra = []
        if self.library_learning and generation > 0 and generation % max(1, self.library_interval) == 0:
            from ..analysis.building_blocks import mine_library

            top = sorted(population, key=lambda r: r.loss)[: max(10, len(population) // 5)]
            self._library = mine_library([r.ind for r in top], max_blocks=8, min_support=0.2)
        if self._library:
            n = max(1, int(round(self.p_library * len(population))))
            for _ in range(n):
                host = population[int(rng.integers(len(population)))].ind
                block = self._library[int(rng.integers(len(self._library)))]
                i = int(rng.integers(host.size))
                child = host.replace(i, block)
                if self._within_limits(child):
                    extra.append(child)
        if self.llm_proposer is not None and generation % max(1, self.llm_interval) == 0:
            from ..llm import propose_expressions

            best = sorted(population, key=lambda r: r.loss)[:5]
            extra += propose_expressions(self.llm_proposer, [self._make_equation(r) for r in best], self._pset, self._X, self._y, n=self.llm_n_proposals)
        return extra

    def _common_setup(self, X, y):
        self.feature_names_in_ = np.array(feature_names_of(X, self.feature_names, np.asarray(X).shape[1] if np.ndim(X) == 2 else 1))
        X, y = check_Xy(X, y)
        self.n_features_in_ = X.shape[1]
        self._pset = self._make_pset(X.shape[1], list(self.feature_names_in_))
        rng = np.random.default_rng(self.random_state)
        # internal validation split
        if self.validation_fraction and 0 < self.validation_fraction < 1:
            idx = rng.permutation(len(X))
            nv = max(1, int(round(self.validation_fraction * len(X))))
            self._Xval, self._yval = X[idx[:nv]], y[idx[:nv]]
            X, y = X[idx[nv:]], y[idx[nv:]]
        else:
            self._Xval = self._yval = None
        self._X, self._y = X, y
        self._domain = (X.min(0), X.max(0))
        ns = min(len(X), 64)
        self._Xsem = X[rng.choice(len(X), ns, replace=False)]
        self._library = [_to_expr(s, self._pset) for s in (self.library or [])]
        return X, y


class SymbolicRegressor(_TreeGP, RegressorMixin):
    """Genetic programming for symbolic regression.

    Parameters
    ----------
    population_size : int, default=500
        Number of individuals :math:`\\mu` (split equally among the islands).
    generations : int, default=50
        Number of generations :math:`G`.
    functions : sequence of str, default=DEFAULT_FUNCTIONS
        Function set :math:`\\mathcal{F}` (names of :data:`eqdisco.expr.PRIMITIVES`).
    selection : {"tournament", "double_tournament", "lexicase", "nsga2", "afp"}
        Selection scheme.
    tournament_size : int, default=5
    parsimony : float, default=0.0
        Penalty per unit of complexity added to the loss (parsimony pressure).
    complexity : str, default="size"
        Complexity measure (:func:`eqdisco.fitness.complexity`).
    init_depth : tuple of int, default=(2, 5)
        Depth range of ramped half-and-half initialization.
    max_depth, max_size : int
        Limits of the offspring (an offspring that violates them is retried, then
        replaced by its parent).
    p_crossover : float, default=0.7
        Probability of crossover; otherwise one of the mutations is applied, chosen
        with probabilities proportional to the ``p_*_mutation`` weights.
    crossover : {"subtree", "semantic"}
    p_constant : float, default=0.2
        Probability that a new leaf is a constant.
    const_range : tuple of float, default=(-5, 5)
    linear_scaling : bool, default=True
        Evaluate :math:`a + b f` with optimal :math:`a, b` (Keijzer, 2003).
    loss : str or callable, default="mse"
    optimize : {"none", "lm"}, default="none"
        Local parameter optimization of the best ``optimize_fraction`` of the
        offspring by Levenberg--Marquardt (Lamarckian: the tuned parameters are
        inherited).
    optimize_fraction : float, default=0.1
    optimize_iterations : int, default=10
    n_islands : int, default=1
    migration_interval, migration_size : int
        Ring migration of the ``migration_size`` best individuals every
        ``migration_interval`` generations.
    elitism : int, default=1
        Number of best individuals copied unchanged (generational schemes).
    constraints : list of ShapeConstraint, optional
        Prior knowledge on the shape of the model (monotonicity, convexity, bounds).
    units : dict, optional
        Physical units of the variables and of the target for dimensional
        consistency (``{"x0": "m", "x1": "s", "__target__": "m/s"}``).
    constraint_weight : float, default=10.0
        Weight of the constraint and unit penalties (relative to the variance of
        the target).
    seed_equations : list, optional
        Equations (strings, :class:`Equation` or :class:`Expression`) placed in the
        initial population.
    library : list, optional
        Building blocks inserted into offspring with rate ``p_library``.
    library_learning : bool, default=False
        Mine the library from the frequent subtrees of the best individuals every
        ``library_interval`` generations (**new in eqdisco**).
    llm_proposer : callable, optional
        A proposer (prompt -> text) whose suggestions are added every
        ``llm_interval`` generations (see :mod:`eqdisco.llm`).
    validation_fraction : float, default=0.0
        Share of the data held out to choose the final model.
    model_selection : {"bic", "aic", "best", "knee", "tolerance", "score", "validation"}
        Rule that picks :attr:`equation_` from the Pareto front
        (:func:`eqdisco.analysis.pareto.select_model`); the default is the lowest
        Bayesian information criterion, with exact fits tied and ties broken by
        size, which guards against selecting bloated models on small data.
    selection_tolerance : float, default=0.01
    refit : bool, default=True
        Re-estimate the parameters of the front by Levenberg--Marquardt at the end.
    early_stopping_loss : float, optional
        Stop when the best loss is at most this value.
    patience : int, optional
        Stop after ``patience`` generations without improvement.
    time_limit : float, optional
        Wall-clock limit in seconds.
    random_state : int, optional

    Attributes
    ----------
    equation_ : Equation
        The selected model.
    pareto_front_ : list of Equation
        Non-dominated models (training error vs size), by increasing size.
    history_ : pandas.DataFrame
        One row per generation.
    n_evaluations_ : int
        Number of distinct fitness evaluations.

    Examples
    --------
    >>> import numpy as np
    >>> from eqdisco import SymbolicRegressor
    >>> rng = np.random.default_rng(0)
    >>> X = rng.uniform(-2, 2, size=(200, 2))
    >>> y = X[:, 0] ** 2 + 0.5 * X[:, 1]
    >>> sr = SymbolicRegressor(population_size=200, generations=15, random_state=1,
    ...                        functions=("add", "sub", "mul")).fit(X, y)
    >>> sr.score(X, y) > 0.99
    True
    """

    def __init__(
        self,
        population_size=500,
        generations=50,
        functions=DEFAULT_FUNCTIONS,
        selection="tournament",
        tournament_size=5,
        parsimony=0.0,
        complexity="size",
        init_depth=(2, 5),
        max_depth=10,
        max_size=60,
        p_crossover=0.7,
        crossover="subtree",
        p_subtree_mutation=0.4,
        p_point_mutation=0.25,
        p_hoist_mutation=0.1,
        p_constant_mutation=0.15,
        p_shrink_mutation=0.05,
        p_insert_mutation=0.05,
        p_constant=0.2,
        const_range=(-5.0, 5.0),
        linear_scaling=True,
        loss="mse",
        optimize="none",
        optimize_fraction=0.1,
        optimize_iterations=10,
        n_islands=1,
        migration_interval=10,
        migration_size=2,
        elitism=1,
        lexicase_epsilon="mad",
        constraints=None,
        units=None,
        constraint_weight=10.0,
        seed_equations=None,
        library=None,
        p_library=0.05,
        library_learning=False,
        library_interval=5,
        llm_proposer=None,
        llm_interval=5,
        llm_n_proposals=5,
        validation_fraction=0.0,
        model_selection="bic",
        selection_tolerance=0.01,
        refit=True,
        early_stopping_loss=None,
        patience=None,
        time_limit=None,
        max_evaluations=None,
        feature_names=None,
        random_state=None,
        verbose=0,
    ):
        self.population_size = population_size
        self.generations = generations
        self.functions = functions
        self.selection = selection
        self.tournament_size = tournament_size
        self.parsimony = parsimony
        self.complexity = complexity
        self.init_depth = init_depth
        self.max_depth = max_depth
        self.max_size = max_size
        self.p_crossover = p_crossover
        self.crossover = crossover
        self.p_subtree_mutation = p_subtree_mutation
        self.p_point_mutation = p_point_mutation
        self.p_hoist_mutation = p_hoist_mutation
        self.p_constant_mutation = p_constant_mutation
        self.p_shrink_mutation = p_shrink_mutation
        self.p_insert_mutation = p_insert_mutation
        self.p_constant = p_constant
        self.const_range = const_range
        self.linear_scaling = linear_scaling
        self.loss = loss
        self.optimize = optimize
        self.optimize_fraction = optimize_fraction
        self.optimize_iterations = optimize_iterations
        self.n_islands = n_islands
        self.migration_interval = migration_interval
        self.migration_size = migration_size
        self.elitism = elitism
        self.lexicase_epsilon = lexicase_epsilon
        self.constraints = constraints
        self.units = units
        self.constraint_weight = constraint_weight
        self.seed_equations = seed_equations
        self.library = library
        self.p_library = p_library
        self.library_learning = library_learning
        self.library_interval = library_interval
        self.llm_proposer = llm_proposer
        self.llm_interval = llm_interval
        self.llm_n_proposals = llm_n_proposals
        self.validation_fraction = validation_fraction
        self.model_selection = model_selection
        self.selection_tolerance = selection_tolerance
        self.refit = refit
        self.early_stopping_loss = early_stopping_loss
        self.patience = patience
        self.time_limit = time_limit
        self.max_evaluations = max_evaluations
        self.feature_names = feature_names
        self.random_state = random_state
        self.verbose = verbose

    # -- evaluation --------------------------------------------------------------------
    def _evaluate(self, expr: Expression) -> Record:
        c = complexity_of(expr, self.complexity)
        f = expr.evaluate(self._X)
        if not np.all(np.isfinite(f)):
            return Record(expr, math.inf, math.inf, c)
        if self.linear_scaling:
            a, b = linear_scaling(f, self._y)
            yhat = a + b * f
        else:
            a, b = 0.0, 1.0
            yhat = f
        raw = self._loss_fn(self._y, yhat)
        if not math.isfinite(raw):
            return Record(expr, math.inf, math.inf, c)
        loss = raw + self.parsimony * c
        if self.constraints or self.units is not None:
            loss += self.constraint_weight * self._penalty(scaled_expression(expr, a, b)) * self._yvar
        errors = per_case_errors(self._y, yhat) if self.selection == "lexicase" else None
        return Record(expr, loss, raw, c, {"a": a, "b": b}, errors)

    def _optimize(self, rec: Record) -> Record:
        expr = rec.ind
        if expr.n_params == 0 or not math.isfinite(rec.raw_loss):
            return rec
        a = rec.extra.get("a", 0.0)
        b = rec.extra.get("b", 1.0)
        if self.linear_scaling:
            wrapped = Expression.apply("add", Expression.const(a), Expression.apply("mul", Expression.const(b), expr))
            res = fit_parameters(wrapped, self._X, self._y, max_iter=self.optimize_iterations)
            inner = res.expression.subtree(4)
        else:
            res = fit_parameters(expr, self._X, self._y, max_iter=self.optimize_iterations)
            inner = res.expression
        inner.feature_names = expr.feature_names
        new = self._evaluate(inner)
        return new if new.loss < rec.loss else rec

    def _make_equation(self, rec: Record) -> Equation:
        a = rec.extra.get("a", 0.0) if self.linear_scaling else 0.0
        b = rec.extra.get("b", 1.0) if self.linear_scaling else 1.0
        e = scaled_expression(rec.ind, a, b)
        eq = Equation(e, list(self.feature_names_in_), meta={"method": type(self).__name__, "generation": rec.generation})
        eq.metrics = regression_metrics(self._y, eq.predict(self._X), eq.n_params)
        return eq

    # -- fit / predict ---------------------------------------------------------------------
    def fit(self, X, y):
        """Run the search on ``(X, y)``."""
        X, y = self._common_setup(X, y)
        y = y.astype(float)
        self._y = y
        self._yvar = float(np.var(y)) or 1.0
        self._loss_fn = get_loss(self.loss)
        self._evolve(X, y)
        front = [self._make_equation(r) for r in self._archive.records()]
        if self.refit:
            refitted = []
            for eq in front:
                try:
                    new = eq.refit(X, y)
                    refitted.append(new if new.metrics["mse"] <= eq.metrics["mse"] else eq)
                except Exception:
                    refitted.append(eq)
            front = refitted
        from ..analysis.pareto import pareto_front_indices, select_model

        idx = pareto_front_indices([e.metrics["mse"] for e in front], [e.complexity for e in front])
        front = [front[i] for i in idx]
        self.pareto_front_ = front
        self.equation_ = select_model(front, self.model_selection, X, y, self._Xval, self._yval, self.selection_tolerance)
        return self

    def predict(self, X):
        """Output of :attr:`equation_`."""
        X = check_Xy(X)
        return self.equation_.predict(X)

    def __str__(self):  # pragma: no cover - cosmetic
        if hasattr(self, "equation_"):
            return str(self.equation_)
        return super().__repr__()

    def sympy(self):
        """SymPy form of :attr:`equation_`."""
        return self.equation_.sympy()

    def latex(self, digits: int = 4) -> str:
        return self.equation_.latex(digits)


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------
def logistic_scaling(f, t, sample_weight=None, n_iter: int = 25) -> tuple[float, float]:
    """Intercept and slope of :math:`P(t=1)=\\sigma(a+bf)` by Newton--Raphson (1-D logistic regression)."""
    f = np.asarray(f, float)
    t = np.asarray(t, float)
    w = np.ones_like(f) if sample_weight is None else np.asarray(sample_weight, float)
    sd = f.std()
    if not np.isfinite(sd) or sd < 1e-12:
        p = np.clip(np.average(t, weights=w), 1e-6, 1 - 1e-6)
        return float(np.log(p / (1 - p))), 0.0
    z = (f - f.mean()) / sd
    a, b = 0.0, 0.0
    lam = 1e-4
    for _ in range(n_iter):
        eta = np.clip(a + b * z, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        g = np.array([np.sum(w * (p - t)), np.sum(w * (p - t) * z) + lam * b])
        s = w * p * (1 - p)
        H = np.array([[s.sum(), np.sum(s * z)], [np.sum(s * z), np.sum(s * z * z) + lam]])
        try:
            step = np.linalg.solve(H + 1e-9 * np.eye(2), g)
        except np.linalg.LinAlgError:
            break
        a, b = a - step[0], b - step[1]
        if np.max(np.abs(step)) < 1e-8:
            break
    b_f = b / sd
    a_f = a - b * f.mean() / sd
    return float(a_f), float(b_f)


class SymbolicClassifier(_TreeGP, ClassifierMixin):
    """Genetic programming for classification by a symbolic decision function.

    Binary problems evolve one expression :math:`f`; multi-class problems are
    solved one-versus-rest. With ``decision="logistic"`` the probability of the
    positive class is :math:`\\sigma(a+bf)` with :math:`a, b` fitted by logistic
    regression for every candidate, and the loss is the cross-entropy. With
    ``decision="sign"`` the classifier is the critical equation
    :math:`f(\\mathbf{x})>0` and the loss is the balanced error, as in the
    GP-based identification of reactor runaway criteria of Kummer, Varga and
    Abonyi (2019).

    The parameters are those of :class:`SymbolicRegressor`; ``loss`` is
    ``"log_loss"`` or ``"balanced_error"`` (defaults follow ``decision``),
    ``class_weight="balanced"`` reweights the classes, and ``optimize="lbfgs"``
    tunes the parameters of the best offspring by L-BFGS on the cross-entropy
    (logistic decision).

    Attributes
    ----------
    equation_ : Equation
        Decision function (binary problems): positive class where it is above 0.
    equations_ : dict
        Decision function of every class (multi-class problems).
    classes_ : ndarray
    """

    def __init__(
        self,
        population_size=300,
        generations=30,
        functions=DEFAULT_FUNCTIONS,
        decision="logistic",
        loss=None,
        class_weight=None,
        optimize="none",
        optimize_fraction=0.1,
        optimize_iterations=20,
        selection="tournament",
        tournament_size=5,
        parsimony=0.0,
        complexity="size",
        init_depth=(2, 5),
        max_depth=10,
        max_size=50,
        p_crossover=0.7,
        crossover="subtree",
        p_subtree_mutation=0.4,
        p_point_mutation=0.25,
        p_hoist_mutation=0.1,
        p_constant_mutation=0.15,
        p_shrink_mutation=0.05,
        p_insert_mutation=0.05,
        p_constant=0.2,
        const_range=(-5.0, 5.0),
        n_islands=1,
        migration_interval=10,
        migration_size=2,
        elitism=1,
        constraints=None,
        units=None,
        constraint_weight=10.0,
        seed_equations=None,
        library=None,
        p_library=0.05,
        library_learning=False,
        library_interval=5,
        llm_proposer=None,
        llm_interval=5,
        llm_n_proposals=5,
        validation_fraction=0.0,
        model_selection="best",
        patience=None,
        time_limit=None,
        max_evaluations=None,
        feature_names=None,
        random_state=None,
        verbose=0,
    ):
        self.population_size = population_size
        self.generations = generations
        self.functions = functions
        self.decision = decision
        self.loss = loss
        self.class_weight = class_weight
        self.optimize = optimize
        self.optimize_fraction = optimize_fraction
        self.optimize_iterations = optimize_iterations
        self.selection = selection
        self.tournament_size = tournament_size
        self.parsimony = parsimony
        self.complexity = complexity
        self.init_depth = init_depth
        self.max_depth = max_depth
        self.max_size = max_size
        self.p_crossover = p_crossover
        self.crossover = crossover
        self.p_subtree_mutation = p_subtree_mutation
        self.p_point_mutation = p_point_mutation
        self.p_hoist_mutation = p_hoist_mutation
        self.p_constant_mutation = p_constant_mutation
        self.p_shrink_mutation = p_shrink_mutation
        self.p_insert_mutation = p_insert_mutation
        self.p_constant = p_constant
        self.const_range = const_range
        self.n_islands = n_islands
        self.migration_interval = migration_interval
        self.migration_size = migration_size
        self.elitism = elitism
        self.constraints = constraints
        self.units = units
        self.constraint_weight = constraint_weight
        self.seed_equations = seed_equations
        self.library = library
        self.p_library = p_library
        self.library_learning = library_learning
        self.library_interval = library_interval
        self.llm_proposer = llm_proposer
        self.llm_interval = llm_interval
        self.llm_n_proposals = llm_n_proposals
        self.validation_fraction = validation_fraction
        self.model_selection = model_selection
        self.patience = patience
        self.time_limit = time_limit
        self.max_evaluations = max_evaluations
        self.feature_names = feature_names
        self.random_state = random_state
        self.verbose = verbose

    lexicase_epsilon = "mad"

    def _optimize(self, rec: Record) -> Record:
        """Tune the parameters of :math:`\\sigma(a+bf)` by L-BFGS on the cross-entropy (logistic decision only)."""
        from scipy.optimize import minimize

        expr = rec.ind
        if self.decision != "logistic" or expr.n_params == 0 or not math.isfinite(rec.raw_loss):
            return rec
        a, b = rec.extra.get("a", 0.0), rec.extra.get("b", 1.0)
        wrapped = Expression.apply("add", Expression.const(a), Expression.apply("mul", Expression.const(b), expr))
        t = self._t.astype(float)
        w = np.ones(len(t)) if self._w is None else self._w
        sw = w.sum()

        def fun(th):
            v, J = wrapped.jacobian(self._X, th)
            if not np.all(np.isfinite(v)):
                return 1e10, np.zeros_like(th)
            z = np.clip(v, -30, 30)
            p = 1.0 / (1.0 + np.exp(-z))
            loss = float(np.sum(w * (np.logaddexp(0, z) - t * z)) / sw)
            g = ((w * (p - t)) @ np.where(np.isfinite(J), J, 0.0)) / sw
            return loss, g

        try:
            res = minimize(fun, wrapped.theta, jac=True, method="L-BFGS-B", options={"maxiter": self.optimize_iterations})
            inner = wrapped.with_theta(res.x).subtree(4)
        except Exception:
            return rec
        inner.feature_names = expr.feature_names
        new = self._evaluate(inner)
        return new if new.loss < rec.loss else rec

    def _loss_name(self):
        if self.loss is not None:
            return self.loss
        return "log_loss" if self.decision == "logistic" else "balanced_error"

    def _evaluate(self, expr: Expression) -> Record:
        from ..fitness import balanced_error, log_loss

        c = complexity_of(expr, self.complexity)
        f = expr.evaluate(self._X)
        if not np.all(np.isfinite(f)):
            return Record(expr, math.inf, math.inf, c)
        t = self._t
        w = self._w
        lname = self._loss_name()
        if self.decision == "logistic":
            a, b = logistic_scaling(f, t, w)
            p = 1.0 / (1.0 + np.exp(-np.clip(a + b * f, -30, 30)))
            raw = log_loss(t, p, w) if lname == "log_loss" else balanced_error(t, (p > 0.5).astype(int))
            extra = {"a": a, "b": b}
        else:
            pred = (f > 0).astype(int)
            raw = balanced_error(t, pred)
            # tie-breaking by a smooth margin term keeps the search moving
            s = np.where(t == 1, 1.0, -1.0)
            scale = np.median(np.abs(f)) or 1.0
            raw += 1e-3 * float(np.mean(np.maximum(0.0, 1.0 - s * f / scale)))
            extra = {"a": 0.0, "b": 1.0}
        loss = raw + self.parsimony * c
        if self.constraints or self.units is not None:
            loss += self.constraint_weight * self._penalty(expr)
        return Record(expr, loss, raw, c, extra)

    def _make_equation(self, rec: Record) -> Equation:
        a = rec.extra.get("a", 0.0)
        b = rec.extra.get("b", 1.0)
        e = scaled_expression(rec.ind, a, b)
        eq = Equation(e, list(self.feature_names_in_), meta={"method": "SymbolicClassifier", "decision": self.decision, "generation": rec.generation})
        from ..fitness import balanced_error

        d = eq.predict(self._X)
        eq.metrics = {
            "balanced_error": balanced_error(self._t, (d > 0).astype(int)),
            "accuracy": float(np.mean((d > 0).astype(int) == self._t)),
            "loss": rec.raw_loss,
        }
        return eq

    def _fit_binary(self, X, t):
        self._t = t.astype(int)
        if self.class_weight == "balanced":
            frac = np.bincount(self._t, minlength=2) / len(self._t)
            self._w = np.where(self._t == 1, 0.5 / max(frac[1], 1e-12), 0.5 / max(frac[0], 1e-12))
        else:
            self._w = None
        self._evolve(X, t)
        front = [self._make_equation(r) for r in self._archive.records()]
        best = min(front, key=lambda e: (e.metrics["loss"], e.complexity))
        return best, front

    def fit(self, X, y):
        """Run the search on ``(X, y)`` with class labels ``y``."""
        X, y = self._common_setup(X, y)
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("at least two classes are needed")
        if len(self.classes_) == 2:
            t = (y == self.classes_[1]).astype(int)
            self.equation_, self.pareto_front_ = self._fit_binary(X, t)
            self.equations_ = {self.classes_[1]: self.equation_}
        else:
            self.equations_ = {}
            self.estimators_ = {}
            for c in self.classes_:
                est = clone(self)
                est.set_params(feature_names=list(self.feature_names_in_))
                est.set_params(random_state=None if self.random_state is None else self.random_state + int(np.flatnonzero(self.classes_ == c)[0]))
                est._common_setup(X, (y == c).astype(int))
                eq, _ = est._fit_binary(X, (y == c).astype(int))
                self.equations_[c] = eq
                self.estimators_[c] = est
            self.equation_ = None
        return self

    def decision_function(self, X):
        """Value of the decision function(s): shape (N,) for two classes, (N, K) otherwise."""
        X = check_Xy(X)
        if len(self.classes_) == 2:
            return self.equation_.predict(X)
        return np.column_stack([self.equations_[c].predict(X) for c in self.classes_])

    def predict_proba(self, X):
        """Class probabilities (logistic transform of the decision functions)."""
        d = self.decision_function(X)
        p = 1.0 / (1.0 + np.exp(-np.clip(d, -30, 30)))
        if p.ndim == 1:
            return np.column_stack([1 - p, p])
        return p / p.sum(1, keepdims=True)

    def predict(self, X):
        d = self.decision_function(X)
        if d.ndim == 1:
            return self.classes_[(d > 0).astype(int)]
        return self.classes_[np.argmax(d, axis=1)]
