"""Equation discovery methods (scikit-learn compatible estimators).

=============================  ==============================================================
Estimator                      Method
=============================  ==============================================================
``SymbolicRegressor``          tree-based genetic programming (Koza, 1992) with linear scaling,
                               parameter optimization, five selection schemes, islands
``SymbolicClassifier``         symbolic decision functions; critical equations (Kummer et al., 2019)
``MultiGeneRegressor``         multi-gene GP with least-squares weights (Searson et al., 2010)
``GPOLSRegressor``             GP-OLS: OLS/ERR pruning of terms (Madár, Abonyi and Szeifert, 2005)
``CooperativeOLSRegressor``    cooperative GP with OLS credit assignment (new in eqdisco)
``SymbolicTransformer``        goal-oriented symbolic features (Dörgő, Kulcsár and Abonyi, 2021)
``SparseRegressor``            STLSQ, Lasso, FROLS, best subset over a term library
``FFXRegressor``               Fast Function Extraction (McConaghy, 2011)
``ExhaustiveRegressor``        exhaustive enumeration with description length (Bartlett et al., 2024)
``BayesianSymbolicRegressor``  MCMC over expressions with parallel tempering (after Guimerà et al., 2020)
``GrammarCERegressor``         risk-seeking cross-entropy over a probabilistic grammar (new in eqdisco)
``LLMGuidedRegressor``         proposals of a language model or templates with constant fitting
``SymbolicEnsemble``           bootstrap ensembles of any of the above
=============================  ==============================================================
"""

from ..llm import LLMGuidedRegressor
from .cooperative import CooperativeOLSRegressor
from .ensemble import SymbolicEnsemble
from .gp import SymbolicClassifier, SymbolicRegressor, logistic_scaling
from .mggp import Genes, GPOLSRegressor, MultiGeneRegressor, SymbolicTransformer, split_terms
from .search import BayesianSymbolicRegressor, ExhaustiveRegressor, GrammarCERegressor, enumerate_expressions
from .sparse import FFXRegressor, SparseRegressor, function_library, hinge_library, library_matrix, make_library, polynomial_library, stlsq

__all__ = [
    "SymbolicRegressor",
    "SymbolicClassifier",
    "logistic_scaling",
    "MultiGeneRegressor",
    "GPOLSRegressor",
    "SymbolicTransformer",
    "Genes",
    "split_terms",
    "CooperativeOLSRegressor",
    "SparseRegressor",
    "FFXRegressor",
    "polynomial_library",
    "function_library",
    "hinge_library",
    "make_library",
    "library_matrix",
    "stlsq",
    "ExhaustiveRegressor",
    "BayesianSymbolicRegressor",
    "GrammarCERegressor",
    "enumerate_expressions",
    "LLMGuidedRegressor",
    "SymbolicEnsemble",
]
