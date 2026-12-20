"""A bar in tension as a GEMSEO discipline, solved by neofoam_fem's fenicsxSolid.

The stress is uniform and equals the traction; the elongation is traction * length / E, which
linear elements represent exactly, so the tolerance only covers the linear solver.
"""

import json
from pathlib import Path

import pytest
from bar_case import bar, bar_on_ropes, gradients, response, rope_gradients
from gemseo import create_scenario
from gemseo.algos.design_space import DesignSpace
from numpy import array
from numpy.testing import assert_allclose

from gemseo_neofoam import EvaluationError, NeoFoamDiscipline
from gemseo_neofoam.evaluation import Case

SOLVER_TOLERANCE = 1e-8


@pytest.fixture
def discipline(tmp_path: Path) -> NeoFoamDiscipline:
    return NeoFoamDiscipline(bar, "fenicsxsolid", response, tmp_path / "runs")


def traction_space() -> DesignSpace:
    space = DesignSpace()
    space.add_variable("traction", lower_bound=10.0, upper_bound=200.0, value=100.0)
    return space


def test_discipline_takes_its_variables_from_the_annotations(
    discipline: NeoFoamDiscipline,
) -> None:
    assert set(discipline.io.input_grammar) == {"traction", "youngs_modulus"}
    assert set(discipline.io.output_grammar) == {"elongation", "stress"}
    assert discipline.default_input_data["traction"] == array([100.0])


def test_discipline_refuses_a_function_without_annotations(tmp_path: Path) -> None:
    def unannotated(load):  # type: ignore[no-untyped-def]
        return bar(load)

    with pytest.raises(TypeError, match="annotate 'load' with a Variables class"):
        NeoFoamDiscipline(unannotated, "fenicsxsolid", response, tmp_path)


def test_execute_solves_the_case_at_the_inputs(discipline: NeoFoamDiscipline) -> None:
    outputs = discipline.execute({"traction": array([150.0]), "youngs_modulus": array([100.0])})

    assert_allclose(outputs["elongation"], [1.5], rtol=SOLVER_TOLERANCE)
    assert_allclose(outputs["stress"], [150.0], rtol=SOLVER_TOLERANCE)


def test_several_processes_start_the_solver_with_mpi() -> None:
    case = Case(bar, "fenicsxsolid", response, processes=4)

    assert case.command() == "mpirun --bind-to none -n 4 neofoam solver fenicsxsolid".split()


def test_execute_keeps_the_run_folder(discipline: NeoFoamDiscipline, tmp_path: Path) -> None:
    discipline.execute({"traction": array([50.0])})

    (folder,) = (tmp_path / "runs").iterdir()
    assert json.loads((folder / "inputs.json").read_text()) == {
        "traction": 50.0,
        "youngs_modulus": 200.0,
    }
    assert {"case", "log.solver", "outputs.json"} <= {path.name for path in folder.iterdir()}


def test_hdf5_cache_avoids_a_second_solve_in_a_new_session(tmp_path: Path) -> None:
    for _ in range(2):
        discipline = NeoFoamDiscipline(bar, "fenicsxsolid", response, tmp_path / "runs")
        discipline.set_cache("HDF5Cache", hdf_file_path=tmp_path / "cache.h5")
        discipline.execute({"traction": array([50.0])})

    assert len(list((tmp_path / "runs").iterdir())) == 1


def test_given_gradients_are_the_discipline_s_derivatives(tmp_path: Path) -> None:
    """check_jacobian compares them with GEMSEO's finite differences of real solves."""
    discipline = NeoFoamDiscipline(bar, "fenicsxsolid", response, tmp_path, gradients)

    assert discipline.check_jacobian(
        {"traction": array([50.0]), "youngs_modulus": array([200.0])}, step=1e-3, threshold=1e-4
    )


def test_a_tuple_input_has_a_derivative_per_item(tmp_path: Path) -> None:
    discipline = NeoFoamDiscipline(bar_on_ropes, "fenicsxsolid", response, tmp_path, rope_gradients)

    assert discipline.check_jacobian(
        {"pulls": array([40.0, 20.0, 10.0])}, step=1e-3, threshold=1e-4
    )
    assert discipline.jac["elongation"]["pulls"].shape == (1, 3)


def test_optimisation_with_gradients_solves_once_per_point(tmp_path: Path) -> None:
    """Finite differences would solve a second time at every point."""
    discipline = NeoFoamDiscipline(bar, "fenicsxsolid", response, tmp_path, gradients)
    scenario = create_scenario(
        [discipline],
        "stress",
        traction_space(),
        formulation_name="DisciplinaryOpt",
        maximize_objective=True,
    )
    scenario.add_constraint("elongation", constraint_type="ineq", value=0.4)

    scenario.execute(algo_name="SLSQP", max_iter=10)

    assert_allclose(scenario.optimization_result.x_opt, [80.0], rtol=1e-3)
    assert len(list(tmp_path.iterdir())) == len(scenario.formulation.optimization_problem.database)


def test_failed_solve_raises_with_the_end_of_the_log(discipline: NeoFoamDiscipline) -> None:
    """fenicsxSolid refuses a negative Young's modulus when it reads the case."""
    with pytest.raises(EvaluationError, match=r"log\.solver:(.|\n)*greater than or equal"):
        discipline.execute({"youngs_modulus": array([-1.0])})


def test_doe_skips_a_point_that_fails(discipline: NeoFoamDiscipline) -> None:
    space = DesignSpace()
    space.add_variable("youngs_modulus", lower_bound=-1.0, upper_bound=200.0, value=200.0)
    doe = create_scenario(
        [discipline], "elongation", space, scenario_type="DOE", formulation_name="DisciplinaryOpt"
    )

    doe.execute(algo_name="CustomDOE", samples=array([[-1.0], [200.0]]))

    dataset = doe.to_dataset(opt_naming=False)
    solved = dataset.get_view(variable_names="youngs_modulus").to_numpy()
    assert solved.tolist() == [[200.0]]


def test_parallel_doe_gives_every_point_its_own_result(discipline: NeoFoamDiscipline) -> None:
    doe = create_scenario(
        [discipline],
        "elongation",
        traction_space(),
        scenario_type="DOE",
        formulation_name="DisciplinaryOpt",
    )

    doe.execute(algo_name="CustomDOE", samples=array([[50.0], [100.0], [200.0]]), n_processes=3)

    dataset = doe.to_dataset(opt_naming=False)
    elongations = dataset.get_view(variable_names="elongation").to_numpy().ravel()
    assert_allclose(elongations, [0.25, 0.5, 1.0], rtol=SOLVER_TOLERANCE)


def test_optimisation_finds_the_largest_stress_within_an_elongation(
    discipline: NeoFoamDiscipline,
) -> None:
    """0.4 mm on 1 m of steel (200 GPa) allow 80 MPa."""
    scenario = create_scenario(
        [discipline],
        "stress",
        traction_space(),
        formulation_name="DisciplinaryOpt",
        maximize_objective=True,
    )
    scenario.add_constraint("elongation", constraint_type="ineq", value=0.4)
    scenario.set_differentiation_method("finite_differences", step=1e-3)

    scenario.execute(algo_name="SLSQP", max_iter=10)

    optimum = scenario.optimization_result
    assert optimum.is_feasible
    # the constraint tolerance of SLSQP and the round-off of the finite differences
    assert_allclose(optimum.x_opt, [80.0], rtol=1e-3)
