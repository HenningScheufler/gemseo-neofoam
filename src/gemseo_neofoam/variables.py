"""The inputs and outputs of a case, and the GEMSEO design space of the inputs."""

import math
from collections.abc import Mapping
from typing import Any, TypeAlias, get_args, get_origin

from gemseo import create_design_space
from gemseo.algos.design_space import DesignSpace
from numpy import atleast_1d, float64
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from pydantic.fields import FieldInfo

#: GEMSEO scales the variables, which can put a point at a bound this far beyond it
#: (relative to the larger bound).
_ROUND_OFF = 1e-12

#: The values of one variable as GEMSEO passes them.
Values: TypeAlias = NDArray[float64]


class Variables(BaseModel):
    """The named values a case takes or returns; subclass it once for each.

    A field is a ``float``. An input can also be a ``tuple`` of them, such as one value per
    cell. ``ge`` and ``le`` bound each value; an input also needs a default, its start value.
    Values are immutable and finite, and unknown names are refused. Example::

        Density = Annotated[float, Field(ge=0.0, le=1.0)]

        class Plate(Variables):
            width: float = Field(0.02, ge=0.01, le=0.04, description="half axis along x [m]")
            density: tuple[Density, ...] = (0.5,) * 1000
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def design_space(inputs: type[Variables]) -> DesignSpace:
    """The GEMSEO design space of *inputs*: each field's ``ge``, ``le`` and default.

    Use it for a scenario over all inputs of a case. For a scenario over some of them, drop
    the others with ``space.remove_variable(name)``: the case then runs at their defaults.
    A field without both bounds raises ``ValueError``. Example::

        scenario = create_scenario([discipline], "stress", design_space(Hole), ...)
    """
    space = create_design_space()
    for name, default in defaults(inputs).items():
        lower, upper = _bounds(inputs.model_fields[name])
        if math.isinf(lower) or math.isinf(upper):
            raise ValueError(f"{inputs.__name__}.{name} needs ge= and le= for a design space")
        space.add_variable(
            name, size=default.size, lower_bound=lower, upper_bound=upper, value=default
        )
    return space


def defaults(inputs: type[Variables]) -> dict[str, Values]:
    """The default of every field of *inputs*; a field without one raises ``ValueError``."""
    missing = [name for name, field in inputs.model_fields.items() if field.is_required()]
    if missing:
        raise ValueError(f"{inputs.__name__}: {missing} need a default value")
    return {
        name: atleast_1d(field.default).astype(float) for name, field in inputs.model_fields.items()
    }


def at_point(inputs: type[Variables], values: Mapping[str, Values]) -> Variables:
    """*inputs* at GEMSEO's *values*; one beyond a bound by round-off only is set to the bound."""
    fields = inputs.model_fields
    point: dict[str, Any] = {}
    for name, value in values.items():
        snapped = _snapped(value, fields[name])
        point[name] = tuple(snapped) if _is_tuple(fields[name]) else snapped.item()
    return inputs(**point)


def _snapped(values: Values, field: FieldInfo) -> Values:
    bounds = [bound for bound in _bounds(field) if math.isfinite(bound)]
    tolerance = _ROUND_OFF * max(map(abs, bounds), default=0.0)
    snapped = values.astype(float)
    for bound in bounds:
        snapped[abs(snapped - bound) <= tolerance] = bound
    return snapped


def _is_tuple(field: FieldInfo) -> bool:
    return get_origin(field.annotation) is tuple


def _bounds(field: FieldInfo) -> tuple[float, float]:
    """The bounds of the field, or of each value of a tuple."""
    if _is_tuple(field):
        field = FieldInfo.from_annotation(get_args(field.annotation)[0])
    lower, upper = -math.inf, math.inf
    for constraint in field.metadata:
        lower = getattr(constraint, "ge", lower)
        upper = getattr(constraint, "le", upper)
    return float(lower), float(upper)
