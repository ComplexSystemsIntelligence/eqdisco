"""Large language models as proposal generators for equation discovery.

Recent work uses large language models (LLMs) to propose equation skeletons from
scientific context and the current best fits, while a numerical optimizer fits
the constants: in-context symbolic regression (Merler et al., 2024), LLM-SR
(Shojaee et al., 2025) and concept-guided search (Grayeli et al., 2024).

eqdisco supports this without depending on any LLM service. A *proposer* is any
callable ``proposer(prompt: str) -> str``; it can wrap the client library of any
provider. This module builds the prompt from the variables, their meaning, a data
summary and the best equations so far, parses the answer into expressions with
free constants, and fits them:

* :func:`build_prompt`, :func:`parse_proposals`, :func:`propose_expressions`;
* :class:`TemplateProposer` -- an offline proposer drawing from templates (for
  tests, teaching and as a knowledge-based baseline);
* :class:`LLMGuidedRegressor` -- the iterative loop of prompt, proposals, constant
  fitting and feedback. The proposer can also be given to
  :class:`~eqdisco.SymbolicRegressor` (``llm_proposer=``), which injects the
  proposals into its population.

Proposals are treated as untrusted text: they are parsed by SymPy into the
restricted expression language of eqdisco and never executed.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from ._utils import check_Xy, feature_names_of
from .equation import Equation, regression_metrics
from .expr import CONST, Expression, Node, PrimitiveSet, check_safe_text
from .optimize import fit_parameters

__all__ = ["build_prompt", "parse_proposals", "propose_expressions", "TemplateProposer", "LLMGuidedRegressor"]

_ALLOWED_FUNCS = "sin, cos, tan, exp, log, sqrt, tanh, abs"


def _data_summary(X, y, names, n_rows=8):
    lines = []
    for j, nm in enumerate(names):
        col = X[:, j]
        lines.append(f"  {nm}: min {col.min():.4g}, max {col.max():.4g}, mean {col.mean():.4g}")
    lines.append(f"  y: min {y.min():.4g}, max {y.max():.4g}, mean {y.mean():.4g}")
    idx = np.linspace(0, len(y) - 1, min(n_rows, len(y))).astype(int)
    rows = [", ".join(f"{X[i, j]:.4g}" for j in range(X.shape[1])) + f" -> {y[i]:.4g}" for i in idx]
    return "\n".join(lines), "\n".join("  " + r for r in rows)


def build_prompt(
    feature_names: Sequence[str], X, y, best: Sequence[Equation] = (), description: str | None = None, variable_descriptions: dict | None = None, n: int = 5
) -> str:
    """Prompt that asks for ``n`` new candidate equations.

    The prompt lists the variables (with their meaning if given), a summary and a
    few rows of the data, the best equations so far with their errors, and the
    rules of the answer format: one equation per line, constants written as
    ``c0, c1, ...``, only the listed variables and elementary functions.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    summ, rows = _data_summary(X, y, feature_names)
    var_lines = []
    for nm in feature_names:
        d = (variable_descriptions or {}).get(nm)
        var_lines.append(f"  {nm}" + (f": {d}" if d else ""))
    best_lines = []
    for eq in best:
        m = eq.metrics.get("mse", float("nan"))
        best_lines.append(f"  y = {eq.to_string(4)}    (MSE {m:.4g}, size {eq.complexity})")
    parts = [
        "You are helping to discover a mathematical equation y = f(x) from data.",
        f"Task: {description}" if description else "",
        "Variables:",
        "\n".join(var_lines),
        "Data summary:",
        summ,
        "Sample rows (inputs -> y):",
        rows,
    ]
    if best_lines:
        parts += ["Best equations so far (improve on them, try different structures):", "\n".join(best_lines)]
    parts += [
        f"Propose {n} new candidate equations for y.",
        "Rules: one equation per line, in the form 'y = <expression>'; write the free constants as c0, c1, c2, ...;"
        f" use only the variables listed above, + - * / ^, and the functions {_ALLOWED_FUNCS}; no explanations.",
    ]
    return "\n".join(p for p in parts if p)


def parse_proposals(text: str, feature_names: Sequence[str], max_size: int = 60) -> list[Expression]:
    """Parse an answer into expressions; constants ``c0, c1, ...`` become parameters (start value 1).

    Lines that do not parse, use unknown symbols or exceed ``max_size`` nodes are
    skipped silently.
    """
    import sympy as sp

    out = []
    names = list(feature_names)
    for line in str(text).splitlines():
        line = line.strip().strip("`").strip()
        if not line:
            continue
        line = re.sub(r"^\s*(\d+[\.\)]|[-*•])\s*", "", line)
        if "=" in line:
            line = line.split("=", 1)[1]
        line = line.strip().rstrip(".;,")
        if not line or len(line) > 400:
            continue
        line = line.replace("^", "**")
        consts = sorted(set(re.findall(r"\bc\d+\b", line)), key=lambda s: int(s[1:]))
        local = {nm: sp.Symbol(nm, real=True) for nm in names}
        csyms = {c: sp.Symbol(c, real=True) for c in consts}
        local.update(csyms)
        local.update(
            {
                "sqrt": sp.sqrt,
                "exp": sp.exp,
                "log": sp.log,
                "ln": sp.log,
                "sin": sp.sin,
                "cos": sp.cos,
                "tan": sp.tan,
                "tanh": sp.tanh,
                "abs": sp.Abs,
                "pi": sp.pi,
            }
        )
        try:
            check_safe_text(line, list(names) + consts)
            ex = sp.sympify(line, locals=local, rational=False)
        except Exception:
            continue
        if not ex.free_symbols <= set(local[nm] for nm in names) | set(csyms.values()):
            continue
        # constants c_i -> placeholder numbers then parameters
        placeholder = {s: sp.Float(1.0 + 1e-9 * (k + 1)) for k, s in enumerate(csyms.values())}
        try:
            e = Expression.from_sympy(ex.xreplace(placeholder), feature_names=names)
        except Exception:
            continue
        nodes = [Node(CONST, 1.0) if (nd.kind == CONST and not nd.fixed) else nd for nd in e.nodes]
        e = Expression(nodes, names)
        if e.size <= max_size and e.is_valid():
            out.append(e)
    return out


def propose_expressions(
    proposer: Callable[[str], str],
    best: Sequence[Equation],
    pset: PrimitiveSet,
    X,
    y,
    n: int = 5,
    description: str | None = None,
    variable_descriptions: dict | None = None,
) -> list[Expression]:
    """Ask the proposer for ``n`` expressions and fit their parameters; failures give an empty list."""
    prompt = build_prompt(pset.feature_names, X, y, best, description, variable_descriptions, n)
    try:
        text = proposer(prompt)
    except Exception:
        return []
    out = []
    for e in parse_proposals(text, pset.feature_names):
        if e.n_params:
            try:
                e = fit_parameters(e, X, y, restarts=2, max_iter=30).expression
            except Exception:
                continue
        out.append(e)
    return out


class TemplateProposer:
    """Offline proposer that answers with templates (no language model).

    Parameters
    ----------
    templates : sequence of str
        Candidate equations in the answer format, e.g. ``"c0*x0^c1"``.
    n : int, default=5
        Number of templates per answer (drawn without replacement).
    random_state : int, optional

    The prompt is ignored except for the variable names, which replace ``x0, x1, ...``
    in the templates. Useful for tests and as a baseline of domain knowledge.
    """

    def __init__(self, templates: Sequence[str], n: int = 5, random_state=None):
        self.templates = list(templates)
        self.n = n
        self.rng = np.random.default_rng(random_state)
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        k = min(self.n, len(self.templates))
        pick = self.rng.choice(len(self.templates), k, replace=False)
        names = re.findall(r"^  (\S+?)(?::|$)", prompt.split("Data summary:")[0], flags=re.M)
        lines = []
        for i in pick:
            t = self.templates[i]
            for j, nm in enumerate(names):
                t = re.sub(rf"\bx{j}\b", nm, t)
            lines.append(f"y = {t}")
        return "\n".join(lines)


class LLMGuidedRegressor(BaseEstimator, RegressorMixin):
    """Iterative equation discovery with a proposer (LLM or templates) and constant fitting.

    In every iteration the proposer receives the prompt of :func:`build_prompt`
    with the best equations so far; the proposals are parsed, their constants are
    fitted by Levenberg--Marquardt with restarts, and the pool of evaluated
    equations is updated. The final model is chosen from the Pareto front of the
    pool.

    Parameters
    ----------
    proposer : callable
        ``proposer(prompt) -> text``.
    n_iterations : int, default=10
    n_proposals : int, default=5
    n_feedback : int, default=5
        Number of best equations shown in the prompt.
    description : str, optional
        Scientific context of the task.
    variable_descriptions : dict, optional
        Meaning (and units) of the variables.
    seed_equations : list of str, optional
        Initial pool.

    Attributes
    ----------
    equation_ : Equation
    pareto_front_ : list of Equation
    history_ : pandas.DataFrame
    prompts_ : list of str
        The prompts sent (for auditing).
    """

    def __init__(
        self,
        proposer=None,
        n_iterations=10,
        n_proposals=5,
        n_feedback=5,
        description=None,
        variable_descriptions=None,
        seed_equations=None,
        model_selection="bic",
        selection_tolerance=0.01,
        feature_names=None,
        random_state=None,
    ):
        self.proposer = proposer
        self.n_iterations = n_iterations
        self.n_proposals = n_proposals
        self.n_feedback = n_feedback
        self.description = description
        self.variable_descriptions = variable_descriptions
        self.seed_equations = seed_equations
        self.model_selection = model_selection
        self.selection_tolerance = selection_tolerance
        self.feature_names = feature_names
        self.random_state = random_state

    def fit(self, X, y):
        if self.proposer is None:
            raise ValueError("a proposer is required")
        names = feature_names_of(X, self.feature_names)
        X, y = check_Xy(X, y)
        y = y.astype(float)
        self.feature_names_in_ = np.array(names)
        self.n_features_in_ = X.shape[1]
        pool: dict = {}
        hist = []
        self.prompts_ = []

        def add(e, it):
            yhat = e.evaluate(X)
            if not np.all(np.isfinite(yhat)):
                return
            eq = Equation(Expression(e.nodes, names), names, meta={"method": "LLMGuided", "iteration": it})
            eq.metrics = regression_metrics(y, yhat, eq.n_params)
            k = e.key()
            if k not in pool or eq.metrics["mse"] < pool[k].metrics["mse"]:
                pool[k] = eq

        for s in self.seed_equations or []:
            for e in parse_proposals(f"y = {s}", names):
                add(fit_parameters(e, X, y, restarts=2).expression if e.n_params else e, 0)
        for it in range(1, self.n_iterations + 1):
            best = sorted(pool.values(), key=lambda q: q.metrics["mse"])[: self.n_feedback]
            prompt = build_prompt(names, X, y, best, self.description, self.variable_descriptions, self.n_proposals)
            self.prompts_.append(prompt)
            try:
                text = self.proposer(prompt)
            except Exception:
                text = ""
            props = parse_proposals(text, names)
            for e in props:
                if e.n_params:
                    e = fit_parameters(e, X, y, restarts=3, random_state=self.random_state, max_iter=50).expression
                add(e, it)
            b = min(pool.values(), key=lambda q: q.metrics["mse"]) if pool else None
            hist.append(
                {"iteration": it, "n_proposals": len(props), "pool": len(pool), "best_mse": b.metrics["mse"] if b else math.inf, "best": str(b) if b else ""}
            )
        if not pool:
            raise RuntimeError("the proposer did not return any valid equation")
        self.history_ = pd.DataFrame(hist)
        from .analysis.pareto import pareto_front_indices, select_model

        eqs = list(pool.values())
        idx = pareto_front_indices([q.metrics["mse"] for q in eqs], [q.complexity for q in eqs])
        self.pareto_front_ = [eqs[i] for i in idx]
        self.equation_ = select_model(self.pareto_front_, self.model_selection, X, y, tolerance=self.selection_tolerance)
        return self

    def predict(self, X):
        return self.equation_.predict(check_Xy(X))
