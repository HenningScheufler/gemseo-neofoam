"""One evaluation of a case: build it in a folder of its own, run the solver, read the outputs."""

import subprocess
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeAlias

from numpy import float64
from numpy.typing import NDArray

from gemseo_neofoam.variables import Variables

_LOG_LINES_SHOWN = 20


#: The derivative of every output (outer key) with respect to every input (inner key), an
#: array for a tuple input.
Gradients: TypeAlias = Mapping[str, Mapping[str, float | NDArray[float64]]]


class CasePipeline(Protocol):
    """What a build function returns: a ``neofoam.tooling.casebuild`` pipeline."""

    def build_at(self, dest: Path) -> Any:
        """Write the case into *dest*."""


class EvaluationError(ValueError):
    """A case could not be built or solved at a point.

    A ``ValueError``, so a GEMSEO DOE logs the point and goes on with the next one; an
    optimisation stops. The message names the run folder, which is kept.
    """


@dataclass(frozen=True)
class Case:
    """A parametrised NeoFOAM case: how to build, solve and read it, maybe with gradients."""

    build: Callable[[Any], CasePipeline]
    solver: str
    read: Callable[[Path], Variables]
    gradients: Callable[[Path, Any], Gradients] | None = None
    processes: int = 1

    def command(self) -> list[str]:
        """What solves the case, with MPI for several processes."""
        solve = ["neofoam", "solver", self.solver]
        if self.processes == 1:
            return solve
        # unbound: parallel evaluations would else share the same cores
        return ["mpirun", "--bind-to", "none", "-n", str(self.processes), *solve]


def evaluate(case: Case, inputs: Variables, run_root: Path) -> tuple[Variables, Gradients | None]:
    """Run *case* at *inputs* in a new folder of *run_root*; its outputs and their gradients.

    The folder keeps the case, ``log.solver``, ``inputs.json`` and ``outputs.json``. Every
    call solves, also for inputs seen before; concurrent calls do not share a folder.
    Example::

        outputs, _ = evaluate(Case(build, "fenicsxsolid", read), Hole(), Path("runs"))
    """
    run_root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="run-", dir=run_root))
    _write(folder / "inputs.json", inputs)
    try:
        case.build(inputs).build_at(folder / "case")
    except RuntimeError as error:  # what a failing casebuild tool step raises
        raise EvaluationError(f"building the case in {folder} failed: {error}") from error
    _solve(case, folder)
    outputs = case.read(folder / "case")
    _write(folder / "outputs.json", outputs)
    if case.gradients is None:
        return outputs, None
    return outputs, case.gradients(folder / "case", inputs)


def _solve(case: Case, folder: Path) -> None:
    log = folder / "log.solver"
    with log.open("w") as stream:
        code = subprocess.run(
            case.command(),
            cwd=folder / "case",
            stdout=stream,
            stderr=subprocess.STDOUT,
        ).returncode
    if code != 0:
        raise EvaluationError(f"{case.solver} failed (exit {code}), see {log}:\n{_tail(log)}")


def _tail(log: Path) -> str:
    # nanobind reports leaked objects at exit, below the error that matters
    text = log.read_text().split("nanobind: leaked", 1)[0]
    return "\n".join(text.splitlines()[-_LOG_LINES_SHOWN:])


def _write(path: Path, values: Variables) -> None:
    path.write_text(values.model_dump_json(indent=2) + "\n")
