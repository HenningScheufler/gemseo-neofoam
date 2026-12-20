"""A steel bar in tension: pulled with ``traction``, it gets longer by ``elongation``."""

from pathlib import Path
from typing import Annotated

import h5py
from neofoam.tooling.casebuild import Pipeline, from_template, patch
from numpy import full
from numpy.typing import NDArray
from pydantic import Field

from gemseo_neofoam import Variables

TEMPLATE = Path(__file__).parent / "bar"


class Load(Variables):
    traction: float = Field(100.0, ge=10.0, le=200.0, description="pull on the end [MPa]")
    youngs_modulus: float = Field(200.0, description="stiffness [GPa]")


class Response(Variables):
    elongation: float = Field(description="displacement of the pulled end [mm]")
    stress: float = Field(description="largest von Mises stress [MPa]")


def bar(load: Load) -> Pipeline:
    return from_template(TEMPLATE) | patch(
        "constant/solid.yaml",
        {
            "material.E": load.youngs_modulus * 1e9,
            "mechanical.patches.xmax.value": [load.traction * 1e6, 0.0],
        },
    )


def response(case: Path) -> Response:
    with h5py.File(case / "results/solid.vtkhdf") as file:
        data = file["VTKHDF"]
        elongation = data["PointData/D_x"][:].max()
        stress = data["CellData/von_mises"][:].max()
    return Response(elongation=elongation * 1e3, stress=stress / 1e6)


def gradients(case: Path, load: Load) -> dict[str, dict[str, float]]:
    """By hand: the elongation is traction / stiffness, the stress the traction."""
    solved = response(case)
    return {
        "elongation": {
            "traction": solved.elongation / load.traction,
            "youngs_modulus": -solved.elongation / load.youngs_modulus,
        },
        "stress": {"traction": 1.0, "youngs_modulus": 0.0},
    }


class Ropes(Variables):
    pulls: tuple[Annotated[float, Field(ge=0.0, le=100.0)], ...] = (50.0, 30.0, 20.0)


def bar_on_ropes(ropes: Ropes) -> Pipeline:
    """The bar pulled by several ropes at once."""
    return bar(Load(traction=sum(ropes.pulls)))


def rope_gradients(case: Path, ropes: Ropes) -> dict[str, dict[str, NDArray]]:
    by_traction = gradients(case, Load(traction=sum(ropes.pulls)))
    return {
        output: {"pulls": full(len(ropes.pulls), by_input["traction"])}
        for output, by_input in by_traction.items()
    }
