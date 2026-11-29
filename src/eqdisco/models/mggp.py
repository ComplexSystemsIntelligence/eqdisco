"""Multi-gene genetic programming, GP-OLS and symbolic feature construction.

A multi-gene individual is a list of trees (genes) :math:`F_1,\\dots,F_m`; the
model is linear in its parameters,

.. math:: \\hat y = w_0 + \\sum_{i=1}^{m} w_i F_i(\\mathbf{x}),

and the weights are computed by least squares for every candidate (Hinchliffe et
al., 1996; Searson, Leahy and Willis, 2010). Variation acts on two levels: high-level
crossover exchanges whole genes, low-level crossover and mutation act inside one
gene.

:class:`GPOLSRegressor` implements GP-OLS (Madár, Abonyi and Szeifert, 2005):
orthogonal least squares measures the contribution of every gene by its error
reduction ratio (ERR), and the genes whose contribution is below a threshold are
pruned from the individual. eqdisco adds an experimental **ERR-guided
variation** (new in eqdisco): weak genes are more likely to be mutated or
replaced, strong genes are more likely to be passed to other individuals.

:class:`SymbolicTransformer` evolves :math:`k` genes as explicit features or
projection functions, scored by a goal-oriented cost: distance preservation
(Sammon stress), class separability, or the predictive power for a target. It
generalizes the GP-based visualization of Kulcsár et al. (2014) and the
goal-oriented dimension reduction of Dörgő, Kulcsár and Abonyi (2021).
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.base import RegressorMixin, TransformerMixin

from ..equation import Equation, regression_metrics
from ..expr import DEFAULT_FUNCTIONS, Expression
from ..fitness import get_loss
from ..generate import full, grow
from ..ols import forward_ols
from ..optimize import lstsq
from ..variation import constant_mutation, hoist_mutation, point_mutation, subtree_crossover, subtree_mutation
from ._engine import EvolutionaryEstimator, Record, check_Xy, feature_names_of

__all__ = ["Genes", "MultiGeneRegressor", "GPOLSRegressor", "SymbolicTransformer", "split_terms"]


class Genes:
    """An immutable list of gene trees (a multi-gene individual)."""

    __slots__ = ("genes", "_key")

    def __init__(self, genes):
        self.genes = tuple(genes)
        self._key = None

    def key(self):
        if self._key is None:
            self._key = tuple(sorted(g.key() for g in self.genes))
        return self._key

    @property
    def size(self) -> int:
        return sum(g.size for g in self.genes)

    @property
    def theta(self):
        return np.concatenate([g.theta for g in self.genes]) if self.genes else np.zeros(0)

    def __len__(self):
        return len(self.genes)

    def __iter__(self):
        return iter(self.genes)

    def __getitem__(self, i):
        return self.genes[i]

    def replace(self, i, gene) -> Genes:
        g = list(self.genes)
        g[i] = gene
        return Genes(g)

    def to_string(self) -> str:
        return " | ".join(g.to_string() for g in self.genes)


def split_terms(expr: Expression) -> list[tuple[float, Expression]]:
    """Split an expression at its top-level ``add``/``sub``/``neg`` nodes.

    Returns a list of ``(sign, term)``: the additive terms of the expression, the
    basis functions of a linear-in-parameters reading of the model. A constant
    factor of a term (``mul(c, F)``) is removed, so that ``2*x0 - 3*sin(x1)``
    gives the terms ``x0`` and ``sin(x1)``.
    """
    out: list[tuple[float, Expression]] = []

    def rec(e: Expression, sign: float):
        root = e.nodes[0]
        if root.arity and root.value.name in ("add", "sub"):
            kids = e.children(0)
            rec(e.subtree(kids[0]), sign)
            rec(e.subtree(kids[1]), sign if root.value.name == "add" else -sign)
            return
        if root.arity and root.value.name == "neg":
            rec(e.subtree(1), -sign)
            return
        if root.arity and root.value.name == "mul":
            kids = e.children(0)
            a, b = e.subtree(kids[0]), e.subtree(kids[1])
            if a.size == 1 and not a.variables:
                rec(b, sign)
                return
            if b.size == 1 and not b.variables:
                rec(a, sign)
                return
        if not e.variables:  # constant term: absorbed by the intercept
            return
        out.append((sign, e))

    rec(expr, 1.0)
    return out


class _GeneOps:
    """Variation hooks for multi-gene individuals."""

    def _new_gene(self, rng, depth):
        if rng.random() < 0.5:
            return full(self._pset, depth, rng)
        return grow(self._pset, depth, rng, min_depth=1 if depth > 0 else 0)

    def _within_limits(self, ind):
        return all(g.depth <= self.max_depth for g in ind) and 1 <= len(ind) <= self._max_genes()

    def _max_genes(self):
        return self.max_genes

    def _gene_weakness(self, ind):
        """Probability of choosing each gene for replacement (ERR-guided or uniform)."""
        m = len(ind)
        err = self._err_memory.get(ind.key()) if getattr(self, "err_guided", False) else None
        if err is None or len(err) != m:
            return np.full(m, 1.0 / m)
        share = np.asarray(err, float)
        share = share / share.sum() if share.sum() > 0 else np.full(m, 1.0 / m)
        w = 1.0 / (share + 0.02)  # a gene that explains little is chosen often
        return w / w.sum()

    def _gene_strength(self, ind):
        m = len(ind)
        if getattr(self, "err_guided", False) == "replace":
            return np.full(m, 1.0 / m)
        err = self._err_memory.get(ind.key()) if getattr(self, "err_guided", False) else None
        if err is None or len(err) != m:
            return np.full(m, 1.0 / m)
        w = np.asarray(err, float) + 0.02
        return w / w.sum()

    def _crossover(self, a, b, rng):
        if rng.random() < self.p_high_level and len(b) > 0:
            # high-level: a gene of b (chosen by strength) replaces or joins the genes of a
            j = rng.choice(len(b), p=self._gene_strength(b))
            if len(a) < self._max_genes() and rng.random() < 0.5:
                return Genes(list(a.genes) + [b[j]])
            i = rng.choice(len(a), p=self._gene_weakness(a))
            return a.replace(i, b[j])
        i = rng.choice(len(a), p=self._gene_weakness(a))
        j = rng.choice(len(b), p=self._gene_strength(b))
        return a.replace(i, subtree_crossover(a[i], b[j], rng))

    def _mutate(self, a, rng):
        u = rng.random()
        if u < self.p_add_gene and len(a) < self._max_genes():
            return Genes(list(a.genes) + [self._new_gene(rng, int(rng.integers(1, self.init_depth[1] + 1)))])
        if u < self.p_add_gene + self.p_delete_gene and len(a) > 1:
            i = rng.choice(len(a), p=self._gene_weakness(a))
            return Genes([g for k, g in enumerate(a.genes) if k != i])
        i = rng.choice(len(a), p=self._gene_weakness(a))
        r = rng.random()
        if r < 0.6:
            g = subtree_mutation(a[i], self._pset, rng, max_depth=3)
        elif r < 0.8:
            g = point_mutation(a[i], self._pset, rng)
        elif r < 0.9:
            g = hoist_mutation(a[i], rng)
        else:
            g = constant_mutation(a[i], rng)
        return a.replace(i, g)

    def _describe(self, ind):
        return ind.to_string()


class MultiGeneRegressor(_GeneOps, EvolutionaryEstimator, RegressorMixin):
    """Multi-gene genetic programming (MGGP) for symbolic regression.

    Parameters
    ----------
    population_size, generations : int
    max_genes : int, default=4
        Maximum number of genes :math:`m`.
    functions : sequence of str
    init_depth : tuple of int, default=(1, 3)
        Depth range of new genes.
    max_depth : int, default=5
        Maximum depth of a gene.
    selection, tournament_size : as in :class:`SymbolicRegressor`
    p_crossover : float, default=0.8
    p_high_level : float, default=0.3
        Share of crossovers that exchange whole genes.
    p_add_gene, p_delete_gene : float
        Probabilities of the gene-level mutations.
    ridge : float, default=1e-8
        Ridge penalty of the weight estimation (numerical stability).
    parsimony : float, default=0.0
        Penalty per node.
    err_guided : {False, True, "replace"}, default=False
        ERR-guided variation (**new in eqdisco**, experimental): the gene to be
        replaced is chosen with probability inversely proportional to its error
        reduction ratio, the donor gene with probability proportional to it
        (``True``) or uniformly (``"replace"``).
    model_selection, selection_tolerance, refit, random_state : as in :class:`SymbolicRegressor`

    Attributes
    ----------
    equation_ : Equation
    pareto_front_ : list of Equation
    genes_ : list of Expression
        The genes of the selected model (without weights).
    coef_, intercept_ : weights of the selected model
    history_ : pandas.DataFrame
    """

    def __init__(
        self,
        population_size=300,
        generations=50,
        max_genes=4,
        functions=DEFAULT_FUNCTIONS,
        init_depth=(1, 3),
        max_depth=5,
        selection="tournament",
        tournament_size=5,
        p_crossover=0.8,
        p_high_level=0.3,
        p_add_gene=0.15,
        p_delete_gene=0.1,
        p_constant=0.2,
        const_range=(-5.0, 5.0),
        ridge=1e-8,
        parsimony=0.0,
        loss="mse",
        err_guided=False,
        elitism=1,
        n_islands=1,
        migration_interval=10,
        migration_size=2,
        seed_equations=None,
        model_selection="bic",
        selection_tolerance=0.01,
        refit=False,
        patience=None,
        time_limit=None,
        max_evaluations=None,
        feature_names=None,
        random_state=None,
        verbose=0,
    ):
        self.population_size = population_size
        self.generations = generations
        self.max_genes = max_genes
        self.functions = functions
        self.init_depth = init_depth
        self.max_depth = max_depth
        self.selection = selection
        self.tournament_size = tournament_size
        self.p_crossover = p_crossover
        self.p_high_level = p_high_level
        self.p_add_gene = p_add_gene
        self.p_delete_gene = p_delete_gene
        self.p_constant = p_constant
        self.const_range = const_range
        self.ridge = ridge
        self.parsimony = parsimony
        self.loss = loss
        self.err_guided = err_guided
        self.elitism = elitism
        self.n_islands = n_islands
        self.migration_interval = migration_interval
        self.migration_size = migration_size
        self.seed_equations = seed_equations
        self.model_selection = model_selection
        self.selection_tolerance = selection_tolerance
        self.refit = refit
        self.patience = patience
        self.time_limit = time_limit
        self.max_evaluations = max_evaluations
        self.feature_names = feature_names
        self.random_state = random_state
        self.verbose = verbose

    lexicase_epsilon = "mad"

    # -- hooks -------------------------------------------------------------------------
    def _new_individual(self, rng, depth):
        m = int(rng.integers(1, self.max_genes + 1))
        return Genes([self._new_gene(rng, int(rng.integers(max(1, self.init_depth[0]), self.init_depth[1] + 1))) for _ in range(m)])

    def _seed_individuals(self):
        out = []
        for s in self.seed_equations or []:
            e = s.expr if isinstance(s, Equation) else (s if isinstance(s, Expression) else Expression.from_string(str(s), self._pset))
            terms = [Expression(t.nodes, self._pset.feature_names) for _, t in split_terms(e)]
            if terms:
                out.append(Genes(terms[: self._max_genes()]))
        return out

    def _phi(self, ind, X):
        cols = [g.evaluate(X) for g in ind]
        return np.column_stack(cols) if cols else np.zeros((len(X), 0))

    def _complexity(self, ind):
        return ind.size + len(ind)

    def _evaluate(self, ind) -> Record:
        c = self._complexity(ind)
        Phi = self._phi(ind, self._X)
        if not np.all(np.isfinite(Phi)):
            return Record(ind, math.inf, math.inf, c)
        w0, w = lstsq(Phi, self._y, ridge=self.ridge)
        yhat = w0 + Phi @ w
        raw = self._loss_fn(self._y, yhat)
        if not math.isfinite(raw):
            return Record(ind, math.inf, math.inf, c)
        extra = {"w0": w0, "w": w}
        if self.err_guided and len(ind) > 1:
            res = forward_ols(Phi, self._y, max_terms=len(ind), err_tol=0.0)
            self._err_memory[ind.key()] = res.err
        errors = np.abs(self._y - yhat) if self.selection == "lexicase" else None
        return Record(ind, raw + self.parsimony * c, raw, c, extra, errors)

    def _make_equation(self, rec: Record) -> Equation:
        ind = rec.ind
        Phi = self._phi(ind, self._X)
        w0, w = lstsq(Phi, self._y, ridge=self.ridge)
        e = Expression.linear_combination(list(ind.genes), list(w), w0)
        eq = Equation(
            e, list(self.feature_names_in_), meta={"method": type(self).__name__, "genes": [g.to_string() for g in ind], "generation": rec.generation}
        )
        eq.metrics = regression_metrics(self._y, eq.predict(self._X), eq.n_params)
        return eq

    def _make_pset(self, n_features, feature_names):
        return super()._make_pset(n_features, feature_names)

    # -- fit ---------------------------------------------------------------------------
    def _setup(self, X, y):
        self.feature_names_in_ = np.array(feature_names_of(X, self.feature_names, np.asarray(X).shape[1] if np.ndim(X) == 2 else 1))
        X, y = check_Xy(X, y)
        self.n_features_in_ = X.shape[1]
        self._pset = self._make_pset(X.shape[1], list(self.feature_names_in_))
        self._X, self._y = X, np.asarray(y, float)
        self._loss_fn = get_loss(self.loss)
        self._err_memory = {}
        return X, self._y

    def fit(self, X, y):
        X, y = self._setup(X, y)
        self._evolve(X, y)
        recs = self._archive.records()
        front = [self._make_equation(r) for r in recs]
        if self.refit:
            front = [eq.refit(X, y) if eq.n_params else eq for eq in front]
        from ..analysis.pareto import pareto_front_indices, select_model

        idx = pareto_front_indices([e.metrics["mse"] for e in front], [e.complexity for e in front])
        self.pareto_front_ = [front[i] for i in idx]
        self._front_records = [recs[i] for i in idx]
        self.equation_ = select_model(self.pareto_front_, self.model_selection, X, y, tolerance=self.selection_tolerance)
        k = self.pareto_front_.index(self.equation_)
        rec = self._front_records[k]
        self.genes_ = list(rec.ind.genes)
        Phi = self._phi(rec.ind, X)
        self.intercept_, self.coef_ = lstsq(Phi, y, ridge=self.ridge)
        return self

    def predict(self, X):
        return self.equation_.predict(check_Xy(X))

    def gene_table(self, X=None, y=None):
        """ERR, weight and formula of every gene of the selected model (pandas DataFrame)."""
        import pandas as pd

        from ..ols import ols_err

        X = self._X if X is None else check_Xy(X)
        y = self._y if y is None else np.asarray(y, float)
        Phi = self._phi(Genes(self.genes_), X)
        res = forward_ols(Phi, y, max_terms=len(self.genes_), err_tol=0.0)
        sol = ols_err(Phi, y)
        rows = [{"gene": g.to_string(), "size": g.size, "weight": sol.coef[i], "err": res.err[i]} for i, g in enumerate(self.genes_)]
        return pd.DataFrame(rows).sort_values("err", ascending=False).reset_index(drop=True)


def _unique_contributions(Phi, y, cols, ridge=1e-8):
    """Share of the output variance lost when each column is removed from the model."""
    sst = float(np.sum((y - y.mean()) ** 2)) or 1.0
    w0, w = lstsq(Phi[:, cols], y, ridge=ridge)
    sse = float(np.sum((y - w0 - Phi[:, cols] @ w) ** 2))
    out = []
    for k in range(len(cols)):
        rest = cols[:k] + cols[k + 1 :]
        w0r, wr = lstsq(Phi[:, rest], y, ridge=ridge)
        sse_r = float(np.sum((y - w0r - Phi[:, rest] @ wr) ** 2))
        out.append((sse_r - sse) / sst)
    return np.array(out)


class GPOLSRegressor(MultiGeneRegressor):
    """GP-OLS: genetic programming with orthogonal-least-squares pruning (Madár et al., 2005).

    Every individual is a sum of terms (genes); orthogonal least squares
    estimates the weights and the error reduction ratio of every term, and terms
    whose ERR is below ``err_threshold`` are removed from the individual
    (Lamarckian pruning). The method was proposed for the structure
    identification of linear-in-parameters models such as NAARX and polynomial
    ARMA models; with :class:`eqdisco.dynamics.NARXRegressor` it identifies the
    order and the structure of nonlinear input--output models.

    Parameters
    ----------
    err_threshold : float, default=0.01
        Terms with an ERR below this value are pruned.
    backward_check : bool, default=True
        After the ERR pruning in forward order, remove one by one the terms whose
        unique contribution (the share of output variance lost when the term alone
        is removed) is below ``err_threshold``. This guards against collinear terms
        that receive a large ERR only because of their position in the order
        (an addition of eqdisco to the original method).
    err_guided : {False, True, "replace"}, default=False
        ERR-guided variation (**new in eqdisco**, experimental; see
        :class:`MultiGeneRegressor`).
    functions : default ("add", "mul")
        The function set of the linear-in-parameters models of the original paper;
        any primitives can be used.

    The other parameters are those of :class:`MultiGeneRegressor`.

    Examples
    --------
    >>> import numpy as np
    >>> from eqdisco import GPOLSRegressor
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(300, 3))
    >>> y = 1.5 * X[:, 0] * X[:, 1] - 0.8 * X[:, 2] ** 2 + 0.01 * rng.normal(size=300)
    >>> m = GPOLSRegressor(generations=20, random_state=0).fit(X, y)
    >>> m.score(X, y) > 0.99
    True
    """

    def __init__(
        self,
        population_size=300,
        generations=50,
        max_genes=6,
        functions=("add", "mul"),
        init_depth=(1, 3),
        max_depth=4,
        err_threshold=0.01,
        backward_check=True,
        selection="tournament",
        tournament_size=5,
        p_crossover=0.8,
        p_high_level=0.3,
        p_add_gene=0.2,
        p_delete_gene=0.05,
        p_constant=0.0,
        const_range=(-5.0, 5.0),
        ridge=1e-8,
        parsimony=0.0,
        loss="mse",
        err_guided=False,
        elitism=1,
        n_islands=1,
        migration_interval=10,
        migration_size=2,
        seed_equations=None,
        model_selection="bic",
        selection_tolerance=0.01,
        refit=False,
        patience=None,
        time_limit=None,
        max_evaluations=None,
        feature_names=None,
        random_state=None,
        verbose=0,
    ):
        super().__init__(
            population_size=population_size,
            generations=generations,
            max_genes=max_genes,
            functions=functions,
            init_depth=init_depth,
            max_depth=max_depth,
            selection=selection,
            tournament_size=tournament_size,
            p_crossover=p_crossover,
            p_high_level=p_high_level,
            p_add_gene=p_add_gene,
            p_delete_gene=p_delete_gene,
            p_constant=p_constant,
            const_range=const_range,
            ridge=ridge,
            parsimony=parsimony,
            loss=loss,
            err_guided=err_guided,
            elitism=elitism,
            n_islands=n_islands,
            migration_interval=migration_interval,
            migration_size=migration_size,
            seed_equations=seed_equations,
            model_selection=model_selection,
            selection_tolerance=selection_tolerance,
            refit=refit,
            patience=patience,
            time_limit=time_limit,
            max_evaluations=max_evaluations,
            feature_names=feature_names,
            random_state=random_state,
            verbose=verbose,
        )
        self.err_threshold = err_threshold
        self.backward_check = backward_check

    def _backward(self, Phi, keep):
        keep = list(keep)
        while len(keep) > 1:
            u = _unique_contributions(Phi, self._y, keep, self.ridge)
            k = int(np.argmin(u))
            if u[k] >= self.err_threshold:
                break
            keep.pop(k)
        return keep

    def _evaluate(self, ind) -> Record:
        Phi = self._phi(ind, self._X)
        if not np.all(np.isfinite(Phi)) or len(ind) == 0:
            return Record(ind, math.inf, math.inf, self._complexity(ind))
        # remove numerically duplicated genes, then prune by ERR
        res = forward_ols(Phi, self._y, max_terms=len(ind), err_tol=0.0)
        keep = [i for i in range(len(ind)) if res.err[i] >= self.err_threshold]
        if not keep:
            keep = [int(np.argmax(res.err))]
        if self.backward_check and len(keep) > 1:
            keep = self._backward(Phi, keep)
        if len(keep) < len(ind):
            ind = Genes([ind[i] for i in keep])
            Phi = Phi[:, keep]
            res = forward_ols(Phi, self._y, max_terms=len(ind), err_tol=0.0)
        c = self._complexity(ind)
        w0, w = lstsq(Phi, self._y, ridge=self.ridge)
        yhat = w0 + Phi @ w
        raw = self._loss_fn(self._y, yhat)
        if not math.isfinite(raw):
            return Record(ind, math.inf, math.inf, c)
        self._err_memory[ind.key()] = res.err
        errors = np.abs(self._y - yhat) if self.selection == "lexicase" else None
        return Record(ind, raw + self.parsimony * c, raw, c, {"w0": w0, "w": w, "err": res.err}, errors)


# ---------------------------------------------------------------------------
# symbolic feature construction / goal-oriented dimension reduction
# ---------------------------------------------------------------------------
def _sammon(DX, Z):
    from scipy.spatial.distance import pdist

    DZ = pdist(Z)
    mask = DX > 1e-12
    dx, dz = DX[mask], DZ[mask]
    # optimal scale of the projection (the features are free up to a factor)
    s = np.sum(dx * dz / dx) / max(np.sum(dz * dz / dx), 1e-300)
    return float(np.sum((dx - s * dz) ** 2 / dx) / np.sum(dx))


def _fisher_cost(Z, labels):
    classes = np.unique(labels)
    mu = Z.mean(0)
    Sw = np.zeros((Z.shape[1], Z.shape[1]))
    Sb = np.zeros_like(Sw)
    for c in classes:
        Zc = Z[labels == c]
        mc = Zc.mean(0)
        D = Zc - mc
        Sw += D.T @ D
        Sb += len(Zc) * np.outer(mc - mu, mc - mu)
    J = np.trace(np.linalg.pinv(Sw + 1e-9 * np.eye(len(Sw))) @ Sb)
    return float(1.0 / (1.0 + J))


def _knn_error(Z, labels, k=5):
    from scipy.spatial.distance import cdist

    D = cdist(Z, Z)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    votes = labels[nn]
    pred = np.array([np.bincount(v).argmax() for v in votes])
    return float(np.mean(pred != labels))


def _target_cost(Z, y):
    w0, w = lstsq(Z, y, ridge=1e-6)
    r = y - (w0 + Z @ w)
    v = np.var(y)
    return float(np.mean(r * r) / v) if v > 0 else float(np.mean(r * r))


class SymbolicTransformer(_GeneOps, EvolutionaryEstimator, TransformerMixin):
    """Evolve :math:`k` explicit features :math:`z_j=F_j(\\mathbf{x})` for a goal.

    Parameters
    ----------
    n_components : int, default=2
        Number of features :math:`k` (2 for a map of the data).
    goal : {"sammon", "fisher", "knn", "target"} or callable
        * ``sammon`` -- preserve the distances of the standardized data (Sammon
          stress, the features are compared up to a common scale);
        * ``fisher`` -- separate the classes ``y`` (inverse Fisher criterion);
        * ``knn`` -- leave-one-out error of a 5-nearest-neighbour classifier of ``y``
          in the feature space;
        * ``target`` -- predict the target ``y`` by a linear model of the features
          (goal-oriented projection for soft sensors);
        * callable ``cost(Z, X, y) -> float`` to minimize.
    variable_penalty : float, default=0.0
        Cost per distinct input variable used (feature selection pressure).
    max_samples : int, default=200
        Samples used to evaluate distance-based goals.

    The evolutionary parameters are those of :class:`MultiGeneRegressor`.

    Attributes
    ----------
    equations_ : list of Equation
        The :math:`k` features.
    history_ : pandas.DataFrame
    """

    def __init__(
        self,
        n_components=2,
        goal="sammon",
        population_size=200,
        generations=40,
        functions=("add", "sub", "mul", "div", "sqrt", "log", "exp"),
        init_depth=(1, 3),
        max_depth=5,
        selection="tournament",
        tournament_size=5,
        p_crossover=0.8,
        p_high_level=0.3,
        p_constant=0.2,
        const_range=(-5.0, 5.0),
        parsimony=0.0,
        variable_penalty=0.0,
        max_samples=200,
        standardize=True,
        elitism=1,
        patience=None,
        time_limit=None,
        feature_names=None,
        random_state=None,
        verbose=0,
    ):
        self.n_components = n_components
        self.goal = goal
        self.population_size = population_size
        self.generations = generations
        self.functions = functions
        self.init_depth = init_depth
        self.max_depth = max_depth
        self.selection = selection
        self.tournament_size = tournament_size
        self.p_crossover = p_crossover
        self.p_high_level = p_high_level
        self.p_constant = p_constant
        self.const_range = const_range
        self.parsimony = parsimony
        self.variable_penalty = variable_penalty
        self.max_samples = max_samples
        self.standardize = standardize
        self.elitism = elitism
        self.patience = patience
        self.time_limit = time_limit
        self.feature_names = feature_names
        self.random_state = random_state
        self.verbose = verbose

    p_add_gene = 0.0
    p_delete_gene = 0.0
    err_guided = False
    lexicase_epsilon = "mad"

    def _max_genes(self):
        return self.n_components

    def _within_limits(self, ind):
        return len(ind) == self.n_components and all(g.depth <= self.max_depth for g in ind)

    def _new_individual(self, rng, depth):
        return Genes([self._new_gene(rng, int(rng.integers(max(1, self.init_depth[0]), self.init_depth[1] + 1))) for _ in range(self.n_components)])

    def _crossover(self, a, b, rng):
        if rng.random() < self.p_high_level:
            i, j = int(rng.integers(len(a))), int(rng.integers(len(b)))
            return a.replace(i, b[j])
        i, j = int(rng.integers(len(a))), int(rng.integers(len(b)))
        return a.replace(i, subtree_crossover(a[i], b[j], rng))

    def _features(self, ind, X):
        Z = np.column_stack([g.evaluate(X) for g in ind])
        return Z

    def _evaluate(self, ind) -> Record:
        c = ind.size
        Z = self._features(ind, self._Xs)
        if not np.all(np.isfinite(Z)) or np.any(Z.std(0) < 1e-12):
            return Record(ind, math.inf, math.inf, c)
        Zs = (Z - Z.mean(0)) / Z.std(0)
        g = self.goal
        if callable(g):
            raw = float(g(Z, self._Xs, self._ys))
        elif g == "sammon":
            raw = _sammon(self._DX, Zs)
        elif g == "fisher":
            raw = _fisher_cost(Zs, self._ys_codes)
        elif g == "knn":
            raw = _knn_error(Zs, self._ys_codes)
        elif g == "target":
            raw = _target_cost(Zs, self._ys.astype(float))
        else:
            raise ValueError(f"unknown goal {g!r}")
        nvars = len({v for gg in ind for v in gg.variables})
        loss = raw + self.parsimony * c + self.variable_penalty * nvars
        return Record(ind, loss, raw, c)

    def _make_equation(self, rec):  # used for the population_ property
        return [Equation(Expression(g.nodes, list(self.feature_names_in_)), list(self.feature_names_in_)) for g in rec.ind]

    def fit(self, X, y=None):
        self.feature_names_in_ = np.array(feature_names_of(X, self.feature_names, np.asarray(X).shape[1] if np.ndim(X) == 2 else 1))
        X = check_Xy(X)
        self.n_features_in_ = X.shape[1]
        self._pset = self._make_pset(X.shape[1], list(self.feature_names_in_))
        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(X), min(len(X), self.max_samples), replace=False)
        self._X = X
        self._Xs = X[idx]
        self._ys = None if y is None else np.asarray(y)[idx]
        if self._ys is not None and not callable(self.goal) and self.goal in ("fisher", "knn"):
            _, self._ys_codes = np.unique(self._ys, return_inverse=True)
        if not callable(self.goal) and self.goal == "sammon":
            from scipy.spatial.distance import pdist

            Xs = (self._Xs - self._Xs.mean(0)) / np.where(self._Xs.std(0) > 0, self._Xs.std(0), 1.0)
            self._DX = pdist(Xs)
        if not callable(self.goal) and self.goal in ("fisher", "knn", "target") and y is None:
            raise ValueError(f"goal {self.goal!r} needs y")
        self._err_memory = {}
        best, _ = self._evolve(self._Xs, self._ys if self._ys is not None else np.zeros(len(self._Xs)))
        self.equations_ = [Equation(Expression(g.nodes, list(self.feature_names_in_)), list(self.feature_names_in_)) for g in best.ind]
        Z = self._features(best.ind, X)
        self.mean_ = Z.mean(0)
        self.scale_ = np.where(Z.std(0) > 0, Z.std(0), 1.0)
        self.cost_ = best.raw_loss
        return self

    def transform(self, X):
        """Feature values; standardized with the training mean and scale if ``standardize``."""
        X = check_Xy(X)
        Z = np.column_stack([eq.predict(X) for eq in self.equations_])
        return (Z - self.mean_) / self.scale_ if self.standardize else Z

    def get_feature_names_out(self, input_features=None):
        return np.array([f"z{j}" for j in range(self.n_components)])
