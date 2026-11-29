"""Analysis of discovered equations: selection, validation, uncertainty, sensitivity, structure.

* :mod:`~eqdisco.analysis.pareto` -- Pareto fronts, knee points, hypervolume, model selection;
* :mod:`~eqdisco.analysis.validation` -- cross-validation of searches, extrapolation tests,
  residual diagnostics, additive-term tables, learning curves;
* :mod:`~eqdisco.analysis.uncertainty` -- parameter covariance, Wald, profile and bootstrap
  intervals, prediction bands;
* :mod:`~eqdisco.analysis.sensitivity` -- symbolic derivatives, local sensitivities, Sobol
  indices, permutation importance;
* :mod:`~eqdisco.analysis.building_blocks` -- frequent subtrees, co-occurrence networks,
  variable interaction networks, library mining;
* :mod:`~eqdisco.analysis.families` -- semantic clustering of candidate models.
"""

from .building_blocks import (
    building_block_network,
    canonical_subtree,
    frequent_building_blocks,
    mine_library,
    subtree_counts,
    variable_interaction_network,
)
from .families import family_map, model_families, semantic_distance_matrix
from .pareto import SELECTION_RULES, front_table, hypervolume_2d, knee_index, pareto_front, pareto_front_indices, select_model
from .sensitivity import local_sensitivity, partial_derivatives, permutation_importance, sobol_indices
from .uncertainty import confidence_intervals, parameter_covariance, prediction_intervals
from .validation import cross_validate_search, extrapolation_split, learning_curve, residual_diagnostics, structure_agreement, term_table

__all__ = [
    "pareto_front_indices",
    "pareto_front",
    "knee_index",
    "hypervolume_2d",
    "select_model",
    "SELECTION_RULES",
    "front_table",
    "cross_validate_search",
    "extrapolation_split",
    "residual_diagnostics",
    "term_table",
    "learning_curve",
    "structure_agreement",
    "parameter_covariance",
    "confidence_intervals",
    "prediction_intervals",
    "partial_derivatives",
    "local_sensitivity",
    "sobol_indices",
    "permutation_importance",
    "canonical_subtree",
    "subtree_counts",
    "frequent_building_blocks",
    "building_block_network",
    "variable_interaction_network",
    "mine_library",
    "semantic_distance_matrix",
    "model_families",
    "family_map",
]
