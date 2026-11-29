"""Cooperative genetic programming with orthogonal-least-squares credit assignment.

**New in eqdisco.** The population is not a set of competing models but a shared
library of basis functions. In every generation forward orthogonal least squares
(:func:`eqdisco.ols.forward_ols`) selects the subset of the population that best
explains the target; the selected individuals form the current model. Credit is
assigned by orthogonal least squares:

* a selected individual earns its error reduction ratio, the share of output
  variance it adds to the model;
* a non-selected individual earns the share of the *residual* variance it could
  explain (its squared correlation with the current residual, scaled by the
  unexplained share), so the rest of the population is driven toward the part of
  the data the model does not yet explain.

The members of the model are kept unchanged (elitism), the others are replaced by
offspring of tournament-selected parents. The forward selection path itself is a
sequence of nested models of increasing size, which gives the Pareto front of
accuracy and complexity at no extra cost.

The idea combines GP-OLS (Madár, Abonyi and Szeifert, 2005), the cooperative
co-evolution of model terms used by evolutionary feature synthesis (Arnaldo,
O'Reilly and Veeramachaneni, 2015) and the FROLS algorithm of the NARMAX
literature (Billings, 2013).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from ..equation import Equation, regression_metrics
from ..expr import Expression, PrimitiveSet
from ..fitness import bic as _bic
from ..generate import ramped_half_and_half
from ..ols import forward_ols
from ..optimize import lstsq
from ..selection import tournament
from ..variation import hoist_mutation, point_mutation, subtree_crossover, subtree_mutation, within_limits
from ._engine import check_Xy, feature_names_of

__all__ = ["CooperativeOLSRegressor"]


class CooperativeOLSRegressor(BaseEstimator, RegressorMixin):
    """Cooperative GP whose population is a library of terms selected by OLS (new in eqdisco).

    Parameters
    ----------
    population_size : int, default=200
        Size of the shared library of basis functions.
    generations : int, default=40
    max_terms : int, default=8
        Maximum number of terms of the model.
    criterion : {"bic", "aic", "err"}, default="bic"
        Stopping rule of the forward selection.
    functions : sequence of str
    init_depth : tuple of int, default=(1, 3)
    max_depth, max_size : int
        Limits of a basis function.
    tournament_size : int, default=4
    p_crossover : float, default=0.6
    size_penalty : float, default=0.002
        Fitness penalty per node of a basis function (favors short terms).
    random_state : int, optional

    Attributes
    ----------
    equation_ : Equation
        The best model found (lowest BIC over the generations).
    pareto_front_ : list of Equation
        Nested models of the forward selection paths (union over generations,
        non-dominated).
    terms_ : list of Expression
        Terms of :attr:`equation_`.
    history_ : pandas.DataFrame
    """

    def __init__(
        self,
        population_size=200,
        generations=40,
        max_terms=8,
        criterion="bic",
        functions=("add", "sub", "mul", "div", "sin", "cos", "exp", "log", "sqrt", "square"),
        init_depth=(1, 3),
        max_depth=5,
        max_size=15,
        tournament_size=4,
        p_crossover=0.6,
        size_penalty=0.002,
        p_constant=0.1,
        const_range=(-3.0, 3.0),
        feature_names=None,
        random_state=None,
        verbose=0,
    ):
        self.population_size = population_size
        self.generations = generations
        self.max_terms = max_terms
        self.criterion = criterion
        self.functions = functions
        self.init_depth = init_depth
        self.max_depth = max_depth
        self.max_size = max_size
        self.tournament_size = tournament_size
        self.p_crossover = p_crossover
        self.size_penalty = size_penalty
        self.p_constant = p_constant
        self.const_range = const_range
        self.feature_names = feature_names
        self.random_state = random_state
        self.verbose = verbose

    def _column(self, e):
        k = (e.key(), tuple(np.round(e.theta, 10)))
        v = self._cols.get(k)
        if v is None:
            v = e.evaluate(self._X)
            if not np.all(np.isfinite(v)) or np.std(v) < 1e-12:
                v = None
            self._cols[k] = v
        return v

    def fit(self, X, y):
        names = feature_names_of(X, self.feature_names)
        X, y = check_Xy(X, y)
        y = y.astype(float)
        self._X, self._y = X, y
        self.feature_names_in_ = np.array(names)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        pset = PrimitiveSet(X.shape[1], self.functions, names, p_constant=self.p_constant, const_range=self.const_range)
        pop = ramped_half_and_half(pset, self.population_size, rng, *self.init_depth)
        self._cols = {}
        n = len(y)
        sst = float(np.sum((y - y.mean()) ** 2)) or 1.0
        best_model = None
        front_cands: dict = {}
        hist = []
        for gen in range(self.generations + 1):
            cols, idx, seen = [], [], {}
            for i, e in enumerate(pop):
                v = self._column(e)
                if v is None:
                    continue
                sig = tuple(np.round(v[:16] / (np.abs(v[:16]).max() + 1e-300), 8))
                if sig in seen:  # numerically identical term: keep the smaller one
                    j = seen[sig]
                    if pop[i].size < pop[idx[j]].size:
                        idx[j] = i
                        cols[j] = v
                    continue
                seen[sig] = len(cols)
                cols.append(v)
                idx.append(i)
            Phi = np.column_stack(cols)
            res = forward_ols(Phi, y, max_terms=self.max_terms, criterion=self.criterion)
            sel = list(res.order)
            # nested models of the selection path
            for k in range(1, len(sel) + 1):
                S = sel[:k]
                key = tuple(sorted(pop[idx[s]].key() for s in S))
                if key in front_cands:
                    continue
                w0, w = lstsq(Phi[:, S], y)
                rss = float(np.sum((y - w0 - Phi[:, S] @ w) ** 2))
                cpx = sum(pop[idx[s]].size for s in S) + k
                front_cands[key] = (rss / n, cpx, [pop[idx[s]] for s in S], w0, w, _bic(rss, n, k))
            w0, w = lstsq(Phi[:, sel], y) if sel else (float(y.mean()), np.zeros(0))
            resid = y - w0 - (Phi[:, sel] @ w if sel else 0.0)
            rss = float(resid @ resid)
            b = _bic(rss, n, len(sel))
            if best_model is None or b < best_model[0]:
                best_model = (b, [pop[idx[s]] for s in sel], w0, w)
            hist.append({"generation": gen, "r2": 1 - rss / sst, "bic": b, "n_terms": len(sel), "best_bic": best_model[0], "library": len(cols)})
            if self.verbose:
                print(f"gen {gen:3d}  R2 {1 - rss / sst:.5f}  terms {len(sel)}  BIC {b:.2f}")
            if gen == self.generations:
                break
            # credit assignment
            fit = np.full(len(pop), 1.0)
            unexplained = rss / sst
            rc = resid - resid.mean()
            rr = float(rc @ rc) or 1.0
            for j, i in enumerate(idx):
                if j in sel:
                    fit[i] = -res.err[j]  # selected: negative ERR (better)
                else:
                    v = cols[j] - cols[j].mean()
                    rho2 = float(v @ rc) ** 2 / (float(v @ v) * rr) if float(v @ v) > 0 else 0.0
                    fit[i] = -rho2 * unexplained
            fit = fit + self.size_penalty * np.array([e.size for e in pop])
            elite = {idx[j] for j in sel}
            new = [pop[i] for i in sorted(elite)]
            parents = tournament(fit, 2 * self.population_size, self.tournament_size, rng)
            p = 0
            while len(new) < self.population_size:
                a = pop[parents[p % len(parents)]]
                bb = pop[parents[(p + 1) % len(parents)]]
                p += 2
                for _ in range(3):
                    r = rng.random()
                    if r < self.p_crossover:
                        c = subtree_crossover(a, bb, rng)
                    elif r < self.p_crossover + 0.25:
                        c = subtree_mutation(a, pset, rng, 3)
                    elif r < self.p_crossover + 0.35:
                        c = point_mutation(a, pset, rng)
                    else:
                        c = hoist_mutation(a, rng)
                    if within_limits(c, self.max_depth, self.max_size):
                        break
                else:
                    c = a
                new.append(c)
            pop = new
        self.history_ = pd.DataFrame(hist)
        _, terms, w0, w = best_model
        self.terms_ = terms
        self.equation_ = self._eq(terms, w0, w)
        from ..analysis.pareto import pareto_front_indices

        vals = list(front_cands.values())
        fidx = pareto_front_indices([v[0] for v in vals], [v[1] for v in vals])
        self.pareto_front_ = [self._eq(vals[i][2], vals[i][3], vals[i][4]) for i in fidx]
        return self

    def _eq(self, terms, w0, w):
        e = Expression.linear_combination(terms, list(w), w0)
        eq = Equation(e, list(self.feature_names_in_), meta={"method": "CooperativeOLS", "terms": [t.to_string() for t in terms]})
        eq.metrics = regression_metrics(self._y, eq.predict(self._X), eq.n_params)
        return eq

    def predict(self, X):
        return self.equation_.predict(check_Xy(X))
