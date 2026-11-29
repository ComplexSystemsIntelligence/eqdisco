"""Generic evolutionary loop shared by the genetic-programming estimators.

The loop is independent of the representation: subclasses provide hooks that
create, vary, evaluate and measure individuals (single trees, lists of genes,
sets of features). The loop implements the selection schemes, elitism, islands
with ring migration, the Pareto archive, Lamarckian parameter optimization,
early stopping and the run history.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from .._utils import check_Xy, feature_names_of
from ..equation import Equation
from ..expr import PrimitiveSet
from ..selection import crowded_tournament, double_tournament, epsilon_lexicase, nsga2_survivors, pareto_mask, tournament

__all__ = ["Record", "ParetoArchive", "EvolutionaryEstimator", "check_Xy", "feature_names_of"]

SELECTIONS = ("tournament", "double_tournament", "lexicase", "nsga2", "afp")


@dataclass
class Record:
    """An evaluated individual."""

    ind: Any
    loss: float  # loss used for selection (with penalties)
    raw_loss: float  # loss without penalties
    complexity: float
    extra: dict = field(default_factory=dict)
    errors: np.ndarray | None = None
    age: int = 0
    generation: int = 0


class ParetoArchive:
    """Non-dominated set of (loss, complexity) over all evaluated individuals.

    Structural duplicates are kept once (the one with the lowest loss).
    """

    def __init__(self, max_size: int = 200):
        self.max_size = max_size
        self.items: dict[Any, Record] = {}

    def update(self, records, key_fn):
        changed = False
        for r in records:
            if not math.isfinite(r.raw_loss):
                continue
            k = key_fn(r.ind)
            old = self.items.get(k)
            if old is None or r.raw_loss < old.raw_loss:
                self.items[k] = r
                changed = True
        if changed:
            self._prune()

    def _prune(self):
        recs = list(self.items.items())
        F = np.array([[r.raw_loss, r.complexity] for _, r in recs])
        mask = pareto_mask(F)
        keep = [recs[i] for i in np.flatnonzero(mask)]
        keep.sort(key=lambda kr: (kr[1].complexity, kr[1].raw_loss))
        if len(keep) > self.max_size:
            idx = np.linspace(0, len(keep) - 1, self.max_size).round().astype(int)
            keep = [keep[i] for i in idx]
        self.items = dict(keep)

    def records(self) -> list[Record]:
        return sorted(self.items.values(), key=lambda r: (r.complexity, r.raw_loss))


class EvolutionaryEstimator(BaseEstimator):
    """Base class of the evolutionary estimators (hooks are implemented by subclasses)."""

    # ---- hooks -----------------------------------------------------------------
    def _new_individual(self, rng, depth):  # pragma: no cover - abstract
        raise NotImplementedError

    def _seed_individuals(self) -> list:
        return []

    def _crossover(self, a, b, rng):  # pragma: no cover - abstract
        raise NotImplementedError

    def _mutate(self, a, rng):  # pragma: no cover - abstract
        raise NotImplementedError

    def _evaluate(self, ind) -> Record:  # pragma: no cover - abstract
        raise NotImplementedError

    def _key(self, ind):
        return ind.key()

    def _size(self, ind) -> int:
        return ind.size

    def _within_limits(self, ind) -> bool:
        return True

    def _optimize(self, rec: Record) -> Record:
        return rec

    def _make_equation(self, rec: Record) -> Equation:  # pragma: no cover - abstract
        raise NotImplementedError

    def _extra_offspring(self, rng, population, generation) -> list:
        """Additional individuals injected each generation (LLM proposals, library)."""
        return []

    # ---- helpers -------------------------------------------------------------
    def _make_pset(self, n_features, feature_names) -> PrimitiveSet:
        return PrimitiveSet(
            n_features=n_features,
            functions=self.functions,
            feature_names=feature_names,
            p_constant=self.p_constant,
            const_range=tuple(self.const_range),
        )

    def _eval_cached(self, ind, cache):
        k = (self._key(ind), self._param_key(ind))
        rec = cache.get(k)
        if rec is None:
            rec = self._evaluate(ind)
            self.n_evaluations_ += 1
            if len(cache) < 200000:
                cache[k] = rec
            return rec
        return Record(rec.ind, rec.loss, rec.raw_loss, rec.complexity, rec.extra, rec.errors)

    def _param_key(self, ind):
        try:
            return tuple(np.round(ind.theta, 10))
        except AttributeError:
            return tuple(tuple(np.round(g.theta, 10)) for g in ind)

    def _breed(self, parents_idx, recs, rng, n):
        """Produce ``n`` offspring from the selected parent indices."""
        out = []
        pc = getattr(self, "p_crossover", 0.7)
        i = 0
        while len(out) < n:
            a = recs[parents_idx[i % len(parents_idx)]].ind
            b = recs[parents_idx[(i + 1) % len(parents_idx)]].ind
            i += 2
            child = None
            for _ in range(3):
                if rng.random() < pc:
                    child = self._crossover(a, b, rng)
                else:
                    child = self._mutate(a, rng)
                if self._within_limits(child):
                    break
                child = None
            out.append(child if child is not None else a)
        return out

    def _select_parents(self, recs, n, rng):
        sel = self.selection
        loss = np.array([r.loss for r in recs])
        if sel == "tournament":
            return tournament(loss, n, self.tournament_size, rng)
        if sel == "double_tournament":
            sizes = np.array([r.complexity for r in recs])
            return double_tournament(loss, sizes, n, self.tournament_size, rng, getattr(self, "parsimony_d", 1.4))
        if sel == "lexicase":
            E = np.vstack([r.errors if r.errors is not None else np.full(self._n_cases, np.inf) for r in recs])
            return epsilon_lexicase(E, n, rng, getattr(self, "lexicase_epsilon", "mad"))
        if sel in ("nsga2", "afp"):
            return crowded_tournament(self._ranks, self._crowd, n, rng)
        raise ValueError(f"unknown selection {sel!r}; choose from {SELECTIONS}")

    def _objectives(self, recs):
        if self.selection == "afp":
            return np.array([[r.loss, r.age] for r in recs])
        return np.array([[r.loss, r.complexity] for r in recs])

    # ---- the loop --------------------------------------------------------------
    def _evolve(self, X, y):
        rng = np.random.default_rng(self.random_state)
        self._rng = rng
        self.n_evaluations_ = 0
        self._n_cases = len(X)
        t0 = time.perf_counter()
        n_isl = max(1, int(getattr(self, "n_islands", 1)))
        mu = int(self.population_size)
        mu_isl = max(4, mu // n_isl)
        cache: dict = {}
        archive = ParetoArchive(getattr(self, "archive_size", 200))
        lo, hi = self.init_depth
        islands = []
        seeds = list(self._seed_individuals())
        for _isl in range(n_isl):
            pop = []
            depths = list(range(lo, hi + 1))
            seen = set()
            for i in range(mu_isl):
                if seeds:
                    ind = seeds.pop(0)
                else:
                    for _ in range(10):
                        ind = self._new_individual(rng, depths[i % len(depths)])
                        if self._key(ind) not in seen:
                            break
                seen.add(self._key(ind))
                pop.append(ind)
            recs = [self._eval_cached(ind, cache) for ind in pop]
            islands.append(recs)
        history = []
        best_overall = None
        stall = 0
        elitism = int(getattr(self, "elitism", 1))
        for gen in range(int(self.generations) + 1):
            # -- bookkeeping of the current state
            allrecs = [r for recs in islands for r in recs]
            archive.update(allrecs, self._key)
            gbest = min(allrecs, key=lambda r: r.loss)
            improved = best_overall is None or gbest.raw_loss < best_overall.raw_loss - 1e-12 * max(1.0, abs(best_overall.raw_loss))
            if best_overall is None or gbest.raw_loss < best_overall.raw_loss:
                best_overall = gbest
            stall = 0 if improved else stall + 1
            losses = np.array([r.raw_loss for r in allrecs])
            fin = losses[np.isfinite(losses)]
            history.append(
                {
                    "generation": gen,
                    "best_loss": float(best_overall.raw_loss),
                    "gen_best_loss": float(gbest.raw_loss),
                    "median_loss": float(np.median(fin)) if fin.size else math.inf,
                    "mean_size": float(np.mean([self._size(r.ind) for r in allrecs])),
                    "best_size": int(self._size(best_overall.ind)),
                    "unique": len({self._key(r.ind) for r in allrecs}) / len(allrecs),
                    "archive_size": len(archive.items),
                    "n_evaluations": self.n_evaluations_,
                    "time": time.perf_counter() - t0,
                    "best": self._describe(best_overall.ind),
                }
            )
            if self.verbose:
                h = history[-1]
                print(f"gen {gen:4d}  best {h['best_loss']:.6g}  median {h['median_loss']:.4g}  size {h['mean_size']:.1f}  {h['best']}")
            if gen == int(self.generations):
                break
            stop_loss = getattr(self, "early_stopping_loss", None)
            if stop_loss is not None and best_overall.raw_loss <= stop_loss:
                break
            patience = getattr(self, "patience", None)
            if patience is not None and stall >= patience:
                break
            tl = getattr(self, "time_limit", None)
            if tl is not None and time.perf_counter() - t0 > tl:
                break
            me = getattr(self, "max_evaluations", None)
            if me is not None and self.n_evaluations_ >= me:
                break
            # -- one generation on every island
            new_islands = []
            for recs in islands:
                if self.selection in ("nsga2", "afp"):
                    F = self._objectives(recs)
                    # ranks and crowding distances indexed like recs
                    order, ranks, crowd = nsga2_survivors(F, len(recs))
                    rk = np.empty(len(recs), int)
                    cd = np.empty(len(recs))
                    rk[order] = ranks
                    cd[order] = crowd
                    self._ranks, self._crowd = rk, cd
                n_off = len(recs) - (0 if self.selection in ("nsga2", "afp") else elitism)
                parents = self._select_parents(recs, max(2, n_off + 1), rng)
                kids = self._breed(parents, recs, rng, n_off)
                kids += self._extra_offspring(rng, recs, gen)
                if self.selection == "afp":
                    n_new = max(1, len(recs) // 20)
                    kids += [self._new_individual(rng, int(rng.integers(lo, hi + 1))) for _ in range(n_new)]
                krecs = [self._eval_cached(k, cache) for k in kids]
                # ages: offspring inherit the age of their oldest parent
                if self.selection == "afp":
                    pages = [max(recs[parents[(2 * i) % len(parents)]].age, recs[parents[(2 * i + 1) % len(parents)]].age) for i in range(n_off)]
                    for i, r in enumerate(krecs):
                        r.age = pages[i] + 1 if i < n_off else 0
                for r in krecs:
                    r.generation = gen + 1
                # Lamarckian local optimization of the best offspring
                frac = float(getattr(self, "optimize_fraction", 0.0) or 0.0)
                if getattr(self, "optimize", "none") not in (None, "none") and frac > 0 and krecs:
                    k = max(1, int(round(frac * len(krecs))))
                    order = np.argsort([r.loss for r in krecs])[:k]
                    for i in order:
                        krecs[i] = self._optimize(krecs[i])
                        krecs[i].generation = gen + 1
                # survivors
                if self.selection in ("nsga2", "afp"):
                    pool = recs + krecs
                    if self.selection == "afp":
                        for r in recs:
                            r.age += 1
                    # duplicates (same structure) would let a few small models take over
                    # the population; only one copy of each competes, the copies fill up
                    seen, uniq, dup = set(), [], []
                    for r in pool:
                        k = self._key(r.ind)
                        (dup if k in seen else uniq).append(r)
                        seen.add(k)
                    F = self._objectives(uniq)
                    keep, _, _ = nsga2_survivors(F, min(len(recs), len(uniq)))
                    new = [uniq[i] for i in keep]
                    if len(new) < len(recs):
                        new += sorted(dup, key=lambda r: r.loss)[: len(recs) - len(new)]
                else:
                    elite = sorted(recs, key=lambda r: r.loss)[:elitism]
                    new = elite + krecs[: len(recs) - elitism]
                    if len(krecs) > len(recs) - elitism:  # injected extras replace the worst
                        extra = krecs[len(recs) - elitism :]
                        new = sorted(new + extra, key=lambda r: r.loss)[: len(recs)]
                new_islands.append(new)
            islands = new_islands
            # ring migration
            mi = int(getattr(self, "migration_interval", 10) or 0)
            if n_isl > 1 and mi and (gen + 1) % mi == 0:
                m = int(getattr(self, "migration_size", 2))
                bests = [sorted(isl, key=lambda r: r.loss)[:m] for isl in islands]
                for i in range(n_isl):
                    target = islands[(i + 1) % n_isl]
                    target.sort(key=lambda r: r.loss)
                    target[-m:] = [Record(r.ind, r.loss, r.raw_loss, r.complexity, r.extra, r.errors, r.age, r.generation) for r in bests[i]]
        allrecs = [r for recs in islands for r in recs]
        archive.update(allrecs, self._key)
        self.history_ = pd.DataFrame(history)
        self._archive = archive
        self._final_population = sorted(allrecs, key=lambda r: r.loss)
        self._best_record = best_overall
        return best_overall, archive

    def _describe(self, ind) -> str:
        try:
            return ind.to_string()
        except AttributeError:
            return " | ".join(g.to_string() for g in ind)

    # ---- results -----------------------------------------------------------------
    @property
    def population_(self) -> list[Equation]:
        """Final population as equations (sorted by loss)."""
        return [self._make_equation(r) for r in self._final_population]
