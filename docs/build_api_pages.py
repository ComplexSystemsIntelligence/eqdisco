"""Generate docs/api/*.rst (autosummary stubs) from the public API of every module."""

from __future__ import annotations

import importlib
import inspect
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent / "api"
ROOT.mkdir(exist_ok=True)

SECTIONS = [
    ("eqdisco.expr", "Expressions", "Prefix-tree expressions, primitives and primitive sets, evaluation, Jacobians, intervals, SymPy."),
    ("eqdisco.equation", "Equations", "The fitted Equation: prediction, metrics, LaTeX, JSON."),
    ("eqdisco.fitness", "Losses and criteria", "Losses, complexity measures, information criteria and description length."),
    ("eqdisco.optimize", "Parameter estimation", "Linear scaling, least squares and Levenberg--Marquardt fitting with analytic Jacobians."),
    ("eqdisco.ols", "Orthogonal least squares", "OLS with error reduction ratios and forward regression (FROLS)."),
    ("eqdisco.generate", "Initialization", "Grow, full, ramped half-and-half and PTC2 tree generation."),
    ("eqdisco.variation", "Variation operators", "Crossover and mutation operators on expression trees."),
    ("eqdisco.selection", "Selection", "Tournament, double tournament, epsilon-lexicase, Pareto sorting and NSGA-II survival."),
    ("eqdisco.models", "Estimators", "All search methods with the scikit-learn API."),
    ("eqdisco.llm", "Language-model proposals", "Prompt construction, safe parsing and the LLM-guided regressor."),
    ("eqdisco.dynamics", "Dynamic systems", "NARX models, order scan, derivatives, SINDy, symbolic ODEs."),
    ("eqdisco.knowledge", "Domain knowledge", "Units and dimensional analysis, shape constraints, symmetry and separability tests."),
    ("eqdisco.simplify", "Simplification", "Rewrite rules, parameter merging, SymPy simplification, coefficient rounding."),
    ("eqdisco.analysis", "Model analysis", "Pareto tools, validation, uncertainty, sensitivity, building blocks, model families."),
    ("eqdisco.viz", "Visualization", "Matplotlib views of expressions, searches, models and diagnostics."),
    ("eqdisco.interactive", "Interactive figures", "Plotly Pareto fronts, response surfaces and convergence plots."),
    ("eqdisco.export", "Export", "Code generation (Python, NumPy, C, MATLAB, Julia, Excel, LaTeX) and PMML."),
    ("eqdisco.mlops", "MLOps", "Model registry, model cards, run tracking and drift monitoring."),
    ("eqdisco.datasets", "Data sets", "Benchmark problems, Feynman equations, Kepler, thermal runaway and dynamical systems."),
    ("eqdisco.benchmarks", "Benchmarks", "Benchmark runner and the SRBench solution criterion."),
]


def kind(obj):
    if inspect.isclass(obj):
        return "class"
    if callable(obj):
        return "function"
    return "data"


def main():
    index = ["API reference", "=" * 13, "",
             "The public API of ``eqdisco`` by module. Every estimator follows the scikit-learn API "
             "(``fit``, ``predict``, ``score``) and exposes the selected model as ``equation_`` and the "
             "non-dominated models as ``pareto_front_``. The notation is the one of the :doc:`book <../book>`.", "",
             ".. toctree::", "   :maxdepth: 1", ""]
    for modname, title, blurb in SECTIONS:
        mod = importlib.import_module(modname)
        names = list(getattr(mod, "__all__", []))
        classes = [n for n in names if kind(getattr(mod, n)) == "class"]
        funcs = [n for n in names if kind(getattr(mod, n)) == "function"]
        data = [n for n in names if kind(getattr(mod, n)) == "data"]
        slug = modname.split(".")[-1]
        lines = [f"{title}", "=" * len(title), "", f".. currentmodule:: {modname}", "",
                 f".. automodule:: {modname}", "   :no-members:", "", blurb, ""]
        for heading, items, tmpl in [("Classes", classes, "autosummary/class.rst"),
                                     ("Functions", funcs, "autosummary/function.rst"), ("Constants", data, None)]:
            if not items:
                continue
            lines += [heading, "-" * len(heading), "", ".. autosummary::", "   :toctree: generated/"]
            if tmpl:
                lines.append(f"   :template: {tmpl}")
            lines.append("")
            lines += [f"   {n}" for n in items]
            lines.append("")
        (ROOT / f"{slug}.rst").write_text("\n".join(lines))
        index.append(f"   {slug}")
    (ROOT / "index.rst").write_text("\n".join(index) + "\n")
    print("api pages written")


if __name__ == "__main__":
    main()
