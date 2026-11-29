"""Search strategies beyond genetic programming.

* :class:`ExhaustiveRegressor` -- enumerates every expression up to a given size
  (with canonical pruning of symmetric and constant-only subtrees), fits the
  parameters of each and ranks them by a description length; the idea of
  exhaustive symbolic regression with the minimum description length principle of
  Bartlett, Desmond and Ferreira (2024).
* :class:`BayesianSymbolicRegressor` -- a Metropolis sampler with parallel
  tempering over expression trees whose energy is half the Bayesian information
  criterion plus a description-length prior on the operations, in the spirit of
  the Bayesian machine scientist of Guimerà et al. (2020). It returns a posterior
  sample of model structures instead of a single model.
* :class:`GrammarCERegressor` -- a probabilistic grammar over expression trees
  (context: parent symbol and argument position) learned by the cross-entropy
  method with a risk-seeking elite, the top quantile of a batch (**new in
  eqdisco**; it combines probabilistic incremental program evolution, Sałustowicz
  and Schmidhuber, 1997, with the risk-seeking objective of deep symbolic
  regression, Petersen et al., 2021).
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from ..equation import Equation, regression_metrics, scaled_expression
from ..expr import CONST, FUNC, VAR, Expression, Node, PrimitiveSet
from ..fitness import bic as _bic
from ..fitness import description_length
from ..generate import grow
from ..optimize import fit_parameters, linear_scaling
from ._engine import check_Xy, feature_names_of

__all__ = ["ExhaustiveRegressor", "BayesianSymbolicRegressor", "GrammarCERegressor", "enumerate_expressions"]

_TRANSC = {"exp", "log", "sin", "cos", "tan", "tanh", "sqrt", "logistic", "gauss", "atan"}
_INVERSES = {("exp", "log"), ("log", "exp"), ("square", "sqrt"), ("neg", "neg")}


# ---------------------------------------------------------------------------
# exhaustive enumeration
# ---------------------------------------------------------------------------
def enumerate_expressions(pset: PrimitiveSet, max_size: int, max_params: int = 3, prune_nesting: bool = True, max_candidates: int = 200000) -> list[Expression]:
    """All canonical expressions with at most ``max_size`` nodes.

    Pruning rules: arguments of commutative functions are ordered; no function
    has only constant arguments (a constant subtree is a single parameter); no
    ``a - a`` or ``a / a``; no directly nested inverse pairs (``exp(log(.))``); with
    ``prune_nesting`` no transcendental function directly inside another; at most
    ``max_params`` parameters.
    """
    funcs = pset.primitives
    unary = [p for p in funcs if p.arity == 1]
    binary = [p for p in funcs if p.arity == 2]
    leaves = [(Node(VAR, j),) for j in range(pset.n_features)] + [(Node(CONST, 1.0),)]
    # memo[s] = list of (nodes tuple, key tuple, n_params, is_const, root_name)
    memo: dict[int, list] = {}

    def key_of(nodes):
        return tuple(nd.key() for nd in nodes)

    def build(s):
        if s in memo:
            return memo[s]
        out = []
        if s == 1:
            for lf in leaves:
                out.append((lf, key_of(lf), 1 if lf[0].kind == CONST else 0, lf[0].kind == CONST, None))
        else:
            for f in unary:
                for nodes, k, npar, isc, root in build(s - 1):
                    if isc:
                        continue
                    if root is not None and (f.name, root) in _INVERSES:
                        continue
                    if prune_nesting and f.name in _TRANSC and root in _TRANSC:
                        continue
                    nn = (Node(FUNC, f),) + nodes
                    out.append((nn, (("f", f.name),) + k, npar, False, f.name))
            for f in binary:
                for ka in range(1, s - 1):
                    kb = s - 1 - ka
                    for na, keya, pa, ca, _ra in build(ka):
                        for nb, keyb, pb, cb, _rb in build(kb):
                            if ca and cb:
                                continue
                            if pa + pb > max_params:
                                continue
                            if f.commutative and keya > keyb:
                                continue
                            if f.name in ("sub", "div") and keya == keyb:
                                continue
                            nn = (Node(FUNC, f),) + na + nb
                            out.append((nn, (("f", f.name),) + keya + keyb, pa + pb, False, f.name))
                            if len(out) > max_candidates:
                                raise ValueError("too many candidates; reduce max_size or the function set")
        memo[s] = out
        return out

    result = []
    for s in range(1, max_size + 1):
        for nodes, _, npar, isc, _ in build(s):
            if isc and s > 1:
                continue
            if npar <= max_params:
                result.append(Expression(list(nodes), pset.feature_names))
    return result


class ExhaustiveRegressor(BaseEstimator, RegressorMixin):
    """Exhaustive symbolic regression with description-length ranking.

    Parameters
    ----------
    functions : sequence of str, default=("add", "sub", "mul", "div", "exp", "log", "sqrt", "square")
    max_size : int, default=7
        Largest number of nodes.
    max_params : int, default=3
    criterion : {"mdl", "bic", "aic"}
        Ranking: the description length of :func:`eqdisco.fitness.description_length`,
        or an information criterion.
    restarts : int, default=1
        Additional random starts of the parameter fit.
    prune_nesting : bool, default=True

    Attributes
    ----------
    results_ : pandas.DataFrame
        Every distinct function with its size, parameters, MSE, BIC and description
        length, ranked by ``criterion``.
    equation_ : Equation
        The best function by ``criterion``.
    pareto_front_ : list of Equation
    n_candidates_ : int
    """

    def __init__(
        self,
        functions=("add", "sub", "mul", "div", "exp", "log", "sqrt", "square"),
        max_size=7,
        max_params=3,
        criterion="mdl",
        restarts=1,
        prune_nesting=True,
        max_candidates=200000,
        random_state=None,
        feature_names=None,
    ):
        self.functions = functions
        self.max_size = max_size
        self.max_params = max_params
        self.criterion = criterion
        self.restarts = restarts
        self.prune_nesting = prune_nesting
        self.max_candidates = max_candidates
        self.random_state = random_state
        self.feature_names = feature_names

    def fit(self, X, y):
        names = feature_names_of(X, self.feature_names)
        X, y = check_Xy(X, y)
        y = y.astype(float)
        self.feature_names_in_ = np.array(names)
        self.n_features_in_ = X.shape[1]
        pset = PrimitiveSet(X.shape[1], self.functions, names)
        cands = enumerate_expressions(pset, self.max_size, self.max_params, self.prune_nesting, self.max_candidates)
        self.n_candidates_ = len(cands)
        n = len(y)
        n_sym = len(pset.primitives) + pset.n_features + 1
        rows = []
        seen_sem = {}
        yscale = float(np.std(y)) or 1.0
        for e in cands:
            if e.n_params:
                res = fit_parameters(e, X, y, restarts=self.restarts, random_state=self.random_state, max_iter=30)
                e = res.expression
            yhat = e.evaluate(X)
            if not np.all(np.isfinite(yhat)):
                continue
            rss = float(np.sum((y - yhat) ** 2))
            # identical predictions (on the scale of y) = the same function; candidates are
            # bucketed by their error and compared with a tolerance, so that two forms whose
            # parameters were fitted separately (x + k and k + x) are recognized as one
            key = round(rss / (n * yscale**2), 4)
            bucket = seen_sem.setdefault(key, [])
            if any(np.allclose(yhat, other, rtol=1e-5, atol=1e-5 * yscale) for other in bucket):
                continue
            bucket.append(yhat)
            rows.append(
                {
                    "expression": e,
                    "size": e.size,
                    "n_params": e.n_params,
                    "mse": rss / n,
                    "bic": _bic(rss, n, e.n_params),
                    "aic": 2 * (e.n_params + 1) + n * math.log(max(rss, 1e-300) / n),
                    "mdl": description_length(e, y, yhat, n_symbols=n_sym),
                }
            )
        df = pd.DataFrame(rows)
        df = df.sort_values(self.criterion).reset_index(drop=True)
        df.insert(0, "equation", [e.to_string(names) for e in df["expression"]])
        self.results_ = df
        best = df.iloc[0]["expression"]
        self.equation_ = self._eq(best, X, y)
        from ..analysis.pareto import pareto_front_indices

        idx = pareto_front_indices(df["mse"].to_numpy(), df["size"].to_numpy())
        self.pareto_front_ = [self._eq(df.iloc[i]["expression"], X, y) for i in idx]
        return self

    def _eq(self, e, X, y):
        eq = Equation(Expression(e.nodes, list(self.feature_names_in_)), list(self.feature_names_in_), meta={"method": "Exhaustive"})
        eq.metrics = regression_metrics(y, eq.predict(X), eq.n_params)
        return eq

    def predict(self, X):
        return self.equation_.predict(check_Xy(X))


# ---------------------------------------------------------------------------
# Bayesian MCMC
# ---------------------------------------------------------------------------
class BayesianSymbolicRegressor(BaseEstimator, RegressorMixin):
    """Posterior sampling of model structures by Metropolis moves with parallel tempering.

    The energy of an expression :math:`f` with fitted parameters is

    .. math:: E(f) = \\tfrac12\\,\\mathrm{BIC}(f) + \\sum_{o\\in f}\\lambda_o,

    where the second term is a prior that charges every operation :math:`o`
    (``prior_penalty`` or a per-operation dictionary ``prior``). At temperature
    :math:`T=1`, :math:`\\exp(-E)` approximates the posterior probability of the
    structure up to a constant (the BIC approximates the log marginal likelihood).
    Moves: replacement of a node by another of the same arity, regrowth of a
    subtree, addition of a new root, and removal of the root. Chains at
    temperatures ``temperatures`` exchange states every ``swap_interval`` steps.
    The proposal is not exactly symmetric, so the chain targets the posterior only
    approximately; the sample is used to rank structures and to measure how
    certain the identification is.

    Attributes
    ----------
    equation_ : Equation
        The structure of lowest energy visited (maximum a posteriori estimate).
    posterior_ : pandas.DataFrame
        Visited structures with their posterior probability estimated from the
        energies (:math:`p\\propto e^{-E}`, normalized over the visited
        structures; a Bayesian-information-criterion approximation of Bayesian
        model averaging), their share of the :math:`T=1` sample (``share``; it
        converges to the posterior only for long chains), energy, BIC and size.
    trace_ : pandas.DataFrame
        Energy of the :math:`T=1` chain per step.
    pareto_front_ : list of Equation
    """

    def __init__(
        self,
        functions=("add", "sub", "mul", "div", "exp", "log", "sin", "square"),
        n_steps=2000,
        temperatures=(1.0, 1.6, 2.6, 4.2),
        prior_penalty=1.0,
        prior=None,
        max_size=25,
        swap_interval=10,
        burn_in=0.2,
        p_constant=0.3,
        random_state=None,
        feature_names=None,
    ):
        self.functions = functions
        self.n_steps = n_steps
        self.temperatures = temperatures
        self.prior_penalty = prior_penalty
        self.prior = prior
        self.max_size = max_size
        self.swap_interval = swap_interval
        self.burn_in = burn_in
        self.p_constant = p_constant
        self.random_state = random_state
        self.feature_names = feature_names

    def _energy(self, e: Expression):
        k = e.key()
        hit = self._cache.get(k)
        if hit is not None:
            return hit
        if e.size > self.max_size:
            out = (math.inf, e, math.inf)
        else:
            if e.n_params:
                res = fit_parameters(e, self._X, self._y, max_iter=30)
                e = res.expression
            yhat = e.evaluate(self._X)
            if not np.all(np.isfinite(yhat)):
                out = (math.inf, e, math.inf)
            else:
                # linear scaling is part of every model (two extra parameters)
                a, b = linear_scaling(yhat, self._y)
                yh = a + b * yhat
                rss = float(np.sum((self._y - yh) ** 2))
                bic = _bic(rss, len(self._y), e.n_params + 2)
                pr = sum((self.prior or {}).get(nd.value.name, self.prior_penalty) for nd in e.nodes if nd.kind == FUNC)
                out = (0.5 * bic + pr, e, bic)
        self._cache[k] = out
        return out

    def _propose(self, e: Expression, rng) -> Expression:
        u = rng.random()
        ps = self._pset
        if u < 0.4:
            i = int(rng.integers(e.size))
            nd = e.nodes[i]
            nodes = list(e.nodes)
            if nd.kind == FUNC:
                try:
                    nodes[i] = ps.random_function(rng, nd.arity)
                except ValueError:
                    pass
            else:
                nodes[i] = ps.random_terminal(rng)
            return Expression(nodes, e.feature_names)
        if u < 0.7:
            i = int(rng.integers(e.size))
            return e.replace(i, grow(ps, int(rng.integers(0, 3)), rng))
        if u < 0.85:
            f = ps.random_function(rng)
            if f.arity == 1:
                return Expression([f] + e.nodes, e.feature_names)
            leaf = [ps.random_terminal(rng)]
            if rng.random() < 0.5:
                return Expression([f] + e.nodes + leaf, e.feature_names)
            return Expression([f] + leaf + e.nodes, e.feature_names)
        if e.nodes[0].arity:
            kids = e.children(0)
            return e.subtree(kids[int(rng.integers(len(kids)))])
        return Expression([ps.random_terminal(rng)], e.feature_names)

    def fit(self, X, y):
        names = feature_names_of(X, self.feature_names)
        X, y = check_Xy(X, y)
        self._X, self._y = X, y.astype(float)
        self.feature_names_in_ = np.array(names)
        self.n_features_in_ = X.shape[1]
        self._pset = PrimitiveSet(X.shape[1], self.functions, names, p_constant=self.p_constant)
        rng = np.random.default_rng(self.random_state)
        self._cache = {}
        temps = list(self.temperatures)
        chains = []
        for _ in temps:
            e = grow(self._pset, 2, rng)
            E, e, _ = self._energy(e)
            chains.append([e, E])
        visits: Counter = Counter()
        best = {}
        trace = []
        burn = int(self.burn_in * self.n_steps)
        acc = np.zeros(len(temps))
        for step in range(self.n_steps):
            for c, T in enumerate(temps):
                e, E = chains[c]
                cand = self._propose(e, rng)
                En, cand, _ = self._energy(cand)
                if math.isfinite(En) and (En <= E or rng.random() < math.exp(-(En - E) / T)):
                    chains[c] = [cand, En]
                    acc[c] += 1
            if step % self.swap_interval == 0:
                for c in range(len(temps) - 1):
                    E1, E2 = chains[c][1], chains[c + 1][1]
                    d = (E1 - E2) * (1 / temps[c] - 1 / temps[c + 1])
                    if math.isfinite(d) and (d >= 0 or rng.random() < math.exp(d)):
                        chains[c], chains[c + 1] = chains[c + 1], chains[c]
            e0, E0 = chains[0]
            trace.append(E0)
            k = e0.key()
            if step >= burn:
                visits[k] += 1
            for e, E in chains:
                kk = e.key()
                if kk not in best or E < best[kk][1]:
                    best[kk] = (e, E)
        self.acceptance_ = acc / self.n_steps
        self.trace_ = pd.DataFrame({"step": np.arange(self.n_steps), "energy": trace})
        total = sum(visits.values()) or 1
        rows = []
        for kk, (e, E) in best.items():
            rows.append({"equation": e.to_string(names), "posterior": 0.0, "share": visits.get(kk, 0) / total, "energy": E, "bic": self._cache[kk][2], "size": e.size, "expression": e})
        df = pd.DataFrame(rows)
        # posterior over the visited structures from their energies, p ~ exp(-E)
        Ev = df["energy"].to_numpy()
        w = np.exp(-(Ev - np.min(Ev)))
        df["posterior"] = w / w.sum()
        df = df.sort_values(["posterior", "share"], ascending=[False, False]).reset_index(drop=True)
        self.posterior_ = df
        emap = min(best.values(), key=lambda t: t[1])[0]
        self.equation_ = self._eq(emap)
        from ..analysis.pareto import pareto_front_indices

        eqs = [self._eq(e) for e in df["expression"]]
        idx = pareto_front_indices([q.metrics["mse"] for q in eqs], [q.complexity for q in eqs])
        self.pareto_front_ = [eqs[i] for i in idx]
        return self

    def _eq(self, e):
        f = e.evaluate(self._X)
        a, b = linear_scaling(f, self._y)
        eq = Equation(scaled_expression(e, a, b), list(self.feature_names_in_), meta={"method": "BayesianMCMC"})
        eq.metrics = regression_metrics(self._y, eq.predict(self._X), eq.n_params)
        return eq

    def predict(self, X):
        return self.equation_.predict(check_Xy(X))


# ---------------------------------------------------------------------------
# grammar cross-entropy search
# ---------------------------------------------------------------------------
class GrammarCERegressor(BaseEstimator, RegressorMixin):
    """Risk-seeking cross-entropy search over a probabilistic expression grammar.

    A probability table :math:`P(s\\mid c)` gives the probability of symbol
    :math:`s` (function, variable or constant) in context :math:`c=` (parent
    symbol, argument position). Each iteration samples ``batch_size`` expressions,
    scores them by the reward :math:`1/(1+\\mathrm{NRMSE})` after linear scaling,
    keeps the elite above the :math:`1-\\varepsilon` quantile (``elite_fraction``
    :math:`=\\varepsilon`), and moves the table toward the symbol frequencies of the
    elite with rate ``learning_rate``. Only the best few percent drive learning,
    which is the risk-seeking principle of deep symbolic regression (Petersen et al.,
    2021) applied to a tabular model (**new in eqdisco**).

    Attributes
    ----------
    equation_ : Equation
    pareto_front_ : list of Equation
    history_ : pandas.DataFrame
        Best and elite rewards and the mean entropy of the table per iteration.
    probabilities_ : dict
        The learned table: context -> {symbol: probability}.
    """

    def __init__(
        self,
        functions=("add", "sub", "mul", "div", "sin", "cos", "exp", "log"),
        n_iterations=60,
        batch_size=400,
        elite_fraction=0.05,
        learning_rate=0.3,
        min_prob=0.005,
        max_depth=6,
        max_size=30,
        const_range=(-2.0, 2.0),
        optimize="lm",
        random_state=None,
        feature_names=None,
        verbose=0,
    ):
        self.functions = functions
        self.n_iterations = n_iterations
        self.batch_size = batch_size
        self.elite_fraction = elite_fraction
        self.learning_rate = learning_rate
        self.min_prob = min_prob
        self.max_depth = max_depth
        self.max_size = max_size
        self.const_range = const_range
        self.optimize = optimize
        self.random_state = random_state
        self.feature_names = feature_names
        self.verbose = verbose

    def _symbols(self):
        out = [Node(FUNC, p) for p in self._pset.primitives]
        out += [Node(VAR, j) for j in range(self._pset.n_features)]
        out += [Node(CONST, 1.0)]
        return out

    def _init_table(self):
        S = len(self._syms)
        nf = len(self._pset.primitives)
        nt = S - nf
        self._P = {}
        base = np.empty(S)
        base[:nf] = 0.45 / nf
        base[nf:] = 0.55 / nt
        root = np.empty(S)
        root[:nf] = 0.8 / nf
        root[nf:] = 0.2 / nt
        self._base, self._root = base, root
        self._is_term = np.array([s.arity == 0 for s in self._syms])

    def _probs(self, ctx):
        p = self._P.get(ctx)
        if p is None:
            p = self._root.copy() if ctx[0] == -1 else self._base.copy()
            self._P[ctx] = p
        return p

    def _sample(self, rng):
        nodes, trace = [], []
        lo, hi = self.const_range

        def rec(ctx, depth):
            p = self._probs(ctx)
            if depth >= self.max_depth or len(nodes) >= self.max_size - 2:
                p = np.where(self._is_term, p, 0.0)
            p = p / p.sum()
            k = int(rng.choice(len(p), p=p))
            sym = self._syms[k]
            trace.append((ctx, k))
            if sym.kind == CONST:
                nodes.append(Node(CONST, float(rng.uniform(lo, hi))))
            else:
                nodes.append(sym)
            for a in range(sym.arity):
                rec((k, a), depth + 1)

        rec((-1, 0), 0)
        return Expression(nodes, self._pset.feature_names), trace

    def _score(self, e):
        f = e.evaluate(self._X)
        if not np.all(np.isfinite(f)):
            return -1.0, 0.0, 1.0
        a, b = linear_scaling(f, self._y)
        r = self._y - (a + b * f)
        nrmse = math.sqrt(float(np.mean(r * r))) / self._ysd
        return 1.0 / (1.0 + nrmse), a, b

    def fit(self, X, y):
        names = feature_names_of(X, self.feature_names)
        X, y = check_Xy(X, y)
        self._X, self._y = X, y.astype(float)
        self._ysd = float(np.std(self._y)) or 1.0
        self.feature_names_in_ = np.array(names)
        self.n_features_in_ = X.shape[1]
        self._pset = PrimitiveSet(X.shape[1], self.functions, names)
        self._syms = self._symbols()
        self._init_table()
        rng = np.random.default_rng(self.random_state)
        hof: dict = {}
        hist = []
        n_elite = max(1, int(math.ceil(self.elite_fraction * self.batch_size)))
        for it in range(self.n_iterations):
            batch = [self._sample(rng) for _ in range(self.batch_size)]
            scored = []
            for e, tr in batch:
                r, a, b = self._score(e)
                scored.append((r, e, tr, a, b))
            scored.sort(key=lambda t: -t[0])
            elite = scored[:n_elite]
            if self.optimize == "lm":
                new = []
                for r, e, tr, a, b in elite:
                    if e.n_params:
                        e2 = fit_parameters(e, X, self._y, max_iter=10).expression
                        r2_, a2, b2 = self._score(e2)
                        if r2_ > r:
                            r, e, a, b = r2_, e2, a2, b2
                    new.append((r, e, tr, a, b))
                elite = new
            for r, e, _tr, a, b in elite:
                k = e.key()
                if k not in hof or r > hof[k][0]:
                    hof[k] = (r, e, a, b)
            # cross-entropy update toward the elite frequencies
            counts: dict = {}
            for _, _, tr, _, _ in elite:
                for ctx, k in tr:
                    counts.setdefault(ctx, np.zeros(len(self._syms)))[k] += 1
            for ctx, c in counts.items():
                p = self._probs(ctx)
                p = (1 - self.learning_rate) * p + self.learning_rate * c / c.sum()
                p = np.maximum(p, self.min_prob)
                self._P[ctx] = p / p.sum()
            ent = np.mean([-np.sum(p * np.log(p)) for p in self._P.values()])
            best = max(hof.values(), key=lambda t: t[0])
            hist.append(
                {
                    "iteration": it,
                    "best_reward": best[0],
                    "elite_reward": float(np.mean([t[0] for t in elite])),
                    "entropy": float(ent),
                    "best": best[1].to_string(names),
                }
            )
            if self.verbose:
                print(f"iter {it:3d}  best {best[0]:.4f}  {best[1].to_string(names)}")
        self.history_ = pd.DataFrame(hist)
        self.probabilities_ = {
            ctx: {
                str(self._syms[k].value.name if self._syms[k].kind == FUNC else (names[self._syms[k].value] if self._syms[k].kind == VAR else "c")): float(p[k])
                for k in range(len(p))
            }
            for ctx, p in self._P.items()
        }
        eqs = [self._eq(e, a, b) for _, e, a, b in hof.values()]
        from ..analysis.pareto import pareto_front_indices, select_model

        idx = pareto_front_indices([q.metrics["mse"] for q in eqs], [q.complexity for q in eqs])
        self.pareto_front_ = [eqs[i] for i in idx]
        self.equation_ = select_model(self.pareto_front_, "bic", X, self._y)
        return self

    def _eq(self, e, a, b):
        eq = Equation(scaled_expression(e, a, b), list(self.feature_names_in_), meta={"method": "GrammarCE"})
        eq.metrics = regression_metrics(self._y, eq.predict(self._X), eq.n_params)
        return eq

    def predict(self, X):
        return self.equation_.predict(check_Xy(X))
