"""eqdisco: equation discovery in Python.

Genetic programming, symbolic regression and structure identification: search
methods (tree-based and multi-gene genetic programming, GP-OLS, sparse regression,
FFX, SINDy, exhaustive, Bayesian and grammar-based search, LLM proposals),
dynamic-system identification, prior knowledge (units, shape constraints,
symmetries), simplification, analysis, visualization, export and deployment.

The package succeeds the GP-OLS MATLAB toolbox of Madár, Abonyi and Szeifert (2005).
"""

__version__ = "1.0"

from . import analysis, benchmarks, datasets, dynamics, export, knowledge, llm, mlops, simplify, viz
from .dynamics import NARXRegressor, ODEModel, SINDy, SymbolicODE
from .equation import Equation
from .expr import DEFAULT_FUNCTIONS, PRIMITIVES, Expression, Primitive, PrimitiveSet, register_primitive
from .llm import TemplateProposer
from .models import (
    BayesianSymbolicRegressor,
    CooperativeOLSRegressor,
    ExhaustiveRegressor,
    FFXRegressor,
    GPOLSRegressor,
    GrammarCERegressor,
    LLMGuidedRegressor,
    MultiGeneRegressor,
    SparseRegressor,
    SymbolicClassifier,
    SymbolicEnsemble,
    SymbolicRegressor,
    SymbolicTransformer,
)

__all__ = [
    "__version__",
    "Expression",
    "Primitive",
    "PrimitiveSet",
    "PRIMITIVES",
    "DEFAULT_FUNCTIONS",
    "register_primitive",
    "Equation",
    "SymbolicRegressor",
    "SymbolicClassifier",
    "MultiGeneRegressor",
    "GPOLSRegressor",
    "CooperativeOLSRegressor",
    "SymbolicTransformer",
    "SparseRegressor",
    "FFXRegressor",
    "ExhaustiveRegressor",
    "BayesianSymbolicRegressor",
    "GrammarCERegressor",
    "LLMGuidedRegressor",
    "SymbolicEnsemble",
    "TemplateProposer",
    "NARXRegressor",
    "SINDy",
    "SymbolicODE",
    "ODEModel",
    "analysis",
    "benchmarks",
    "datasets",
    "dynamics",
    "export",
    "knowledge",
    "llm",
    "mlops",
    "simplify",
    "viz",
]
