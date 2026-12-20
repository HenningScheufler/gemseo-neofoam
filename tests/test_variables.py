"""The inputs of a case and their design space; no solver run."""

from typing import Annotated

import pytest
from numpy import array
from pydantic import Field, ValidationError

from gemseo_neofoam.variables import Variables, at_point, design_space


class Hole(Variables):
    width: float = Field(0.2, ge=0.1, le=0.3)
    height: float = Field(0.5, ge=0.4, le=0.6)


class Unbounded(Variables):
    width: float = Field(0.2, ge=0.1)


class WithoutDefault(Variables):
    width: float = Field(ge=0.1, le=0.3)


class Cells(Variables):
    density: tuple[Annotated[float, Field(ge=0.0, le=1.0)], ...] = (0.5, 0.25, 0.5)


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
    point = at_point(Hole, {"width": array([0.30000000000000004]), "height": array([0.5])})

    assert point == Hole(width=0.3, height=0.5)


def test_at_point_refuses_a_value_outside_the_bounds() -> None:
    with pytest.raises(ValidationError, match="less than or equal to 0.3"):
        at_point(Hole, {"width": array([0.3001]), "height": array([0.5])})


def test_a_tuple_is_one_variable_with_a_value_per_item() -> None:
    space = design_space(Cells)

    assert space.get_size("density") == 3
    assert space.get_lower_bounds().tolist() == [0.0, 0.0, 0.0]
    assert space.get_upper_bounds().tolist() == [1.0, 1.0, 1.0]
    assert space.get_current_value().tolist() == [0.5, 0.25, 0.5]


def test_at_point_checks_every_item_of_a_tuple() -> None:
    assert at_point(Cells, {"density": array([0.0, 1.0 + 1e-14])}) == Cells(density=(0.0, 1.0))
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        at_point(Cells, {"density": array([0.0, 1.1])})
