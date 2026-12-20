"""A NeoFOAM case as a GEMSEO discipline."""

import inspect
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, get_type_hints

from gemseo.core.discipline import Discipline
from numpy import array

from gemseo_neofoam.evaluation import Case, CasePipeline, Gradients, evaluate
from gemseo_neofoam.variables import Variables, at_point, defaults


class NeoFoamDiscipline(Discipline):
    """A NeoFOAM case GEMSEO can run: *build* makes it, *solver* solves it, *read* reads it.

    Use it wherever GEMSEO takes a discipline (DOE, optimisation, MDA). The discipline's
    inputs and outputs are the fields of the :class:`Variables` classes that annotate
    *build*'s parameter and *read*'s return value. *solver* is any ``neofoam solver`` command.

    Every evaluation solves in a new folder of *run_root* (see :func:`evaluation.evaluate`);
    GEMSEO's own caches avoid repeated solves, also across sessions
    (``discipline.set_cache("HDF5Cache", hdf_file_path="cache.h5")``).

    *gradients*, if given, gets the solved case's folder and the inputs, and returns the
    derivative of every output by every input, ``{"peak": {"width": ...}}`` (an array for a
    tuple input); GEMSEO's
    gradient-based algorithms then use it. Without it, use a gradient-free algorithm or
    GEMSEO's finite differences.

    For a parallel DOE, all three must be module-level functions. Example::

        def plate(hole: Hole) -> Pipeline:
            return from_template("case") | patch("constant/solid.yaml", {...: hole.width})

        def stresses(case: Path) -> Stresses:
            return Stresses(peak=...)

        discipline = NeoFoamDiscipline(plate, "fenicsxsolid", stresses, "runs")
    """

    def __init__(
        self,
        build: Callable[[Any], CasePipeline],
        solver: str,
        read: Callable[[Path], Variables],
        run_root: Path | str,
        gradients: Callable[[Path, Any], Gradients] | None = None,
        processes: int = 1,
    ) -> None:
        """
        Args:
            build: The function from the inputs to the case's ``casebuild`` pipeline.
            solver: The solver's name, as in ``neofoam solver NAME``.
            read: The function from the solved case's folder to the outputs.
            run_root: The folder the evaluations run in.
            gradients: The function from the solved case's folder and the inputs to the
                derivative of every output by every input.
            processes: The MPI processes of one solve; more than one needs a solver that
                runs in parallel and ``mpirun`` on the path.
        """
        super().__init__(build.__name__)
        self._case = Case(build, solver, read, gradients, processes)
        self._inputs = _variables(build, next(iter(inspect.signature(build).parameters)))
        self._run_root = Path(run_root).resolve()
        values = defaults(self._inputs)
        self.io.input_grammar.update_from_names(list(values))
        self.io.output_grammar.update_from_names(list(_variables(read, "return").model_fields))
        self.default_input_data = values

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, Any]:
        names = list(self._inputs.model_fields)
        point = at_point(self._inputs, {name: input_data[name] for name in names})
        outputs, gradients = evaluate(self._case, point, self._run_root)
        if gradients is not None:
            # computed with the outputs, so GEMSEO's caches keep both of the same run
            self.jac = {
                output: {name: array(gradients[output][name]).reshape(1, -1) for name in names}
                for output in outputs.model_dump()
            }
            self._has_jacobian = True
        return {name: array([value]) for name, value in outputs.model_dump().items()}


def _variables(function: Callable[..., Any], name: str) -> type[Variables]:
    """The Variables class that annotates *name* ("return": the return value) of *function*."""
    hint = get_type_hints(function).get(name)
    if not (isinstance(hint, type) and issubclass(hint, Variables)):
        raise TypeError(f"{function.__name__}: annotate {name!r} with a Variables class")
    return hint
