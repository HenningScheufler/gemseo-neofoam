"""NeoFOAM cases as GEMSEO disciplines."""

from gemseo_neofoam.discipline import NeoFoamDiscipline
from gemseo_neofoam.evaluation import EvaluationError
from gemseo_neofoam.variables import Variables, design_space

__all__ = ["EvaluationError", "NeoFoamDiscipline", "Variables", "design_space"]
