"""The inputs of a case and their design space; no solver run."""

import pytest
from pydantic import Field, ValidationError

from gemseo_neofoam.variables import Variables, at_point, design_space


class Hole(Variables):
    width: float = Field(0.2, ge=0.1, le=0.3)
    height: float = Field(0.5, ge=0.4, le=0.6)


class Unbounded(Variables):
    width: float = Field(0.2, ge=0.1)


class WithoutDefault(Variables):
    width: float = Field(ge=0.1, le=0.3)


def test_design_space_has_the_bounds_and_defaults_of_the_fields() -> None:
    space = design_space(Hole)

    assert space.variable_names == ["width", "height"]
    assert space.get_lower_bounds().tolist() == [0.1, 0.4]
    assert space.get_upper_bounds().tolist() == [0.3, 0.6]
    assert space.get_current_value().tolist() == [0.2, 0.5]


def test_design_space_refuses_a_field_without_both_bounds() -> None:
    with pytest.raises(ValueError, match="Unbounded.width needs ge= and le="):
        design_space(Unbounded)


def test_design_space_refuses_a_field_without_default() -> None:
    with pytest.raises(ValueError, match="need a default value"):
        design_space(WithoutDefault)


def test_at_point_sets_a_value_beyond_a_bound_by_round_off_to_the_bound() -> None:
    """GEMSEO's scaling of the variables lands there for about 2 % of all bounds."""
    point = at_point(Hole, {"width": 0.30000000000000004, "height": 0.5})

    assert point == Hole(width=0.3, height=0.5)


def test_at_point_refuses_a_value_outside_the_bounds() -> None:
    with pytest.raises(ValidationError, match="less than or equal to 0.3"):
        at_point(Hole, {"width": 0.3001, "height": 0.5})
