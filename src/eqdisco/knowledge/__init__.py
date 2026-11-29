"""Prior knowledge: physical units, shape constraints and symmetries.

* :mod:`eqdisco.knowledge.units` -- unit algebra, dimensional consistency of
  expressions, Buckingham :math:`\\Pi` groups;
* :mod:`eqdisco.knowledge.constraints` -- shape constraints (monotonicity,
  convexity, bounds) checked by interval arithmetic or sampling;
* :mod:`eqdisco.knowledge.symmetry` -- separability and symmetry tests on data or
  black-box models.
"""

from .constraints import ShapeConstraint, check_constraints, constraint_violation
from .symmetry import fit_surrogate, interaction_matrix, separability, suggest_structure, symmetry_tests
from .units import Unit, buckingham_pi, check_units, dimensionless_features, parse_unit, unit_violations

__all__ = [
    "Unit",
    "parse_unit",
    "check_units",
    "unit_violations",
    "buckingham_pi",
    "dimensionless_features",
    "ShapeConstraint",
    "check_constraints",
    "constraint_violation",
    "fit_surrogate",
    "separability",
    "interaction_matrix",
    "symmetry_tests",
    "suggest_structure",
]
