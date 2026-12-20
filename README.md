# gemseo-neofoam

Runs NeoFOAM cases from [GEMSEO](https://gemseo.readthedocs.io): a case becomes a GEMSEO
discipline, ready for a design of experiments, an optimisation or a coupled problem. It
works with any `neofoam solver` command, including the solid solver of
[neofoam_fem](https://github.com/HenningScheufler/neofoam_fem).

## Use

Describe the inputs and outputs, a function that builds the case and one that reads it:

```python
class Load(Variables):
    traction: float = Field(100.0, ge=10.0, le=200.0, description="pull on the end [MPa]")


class Response(Variables):
    elongation: float
    stress: float


def bar(load: Load) -> Pipeline:  # a neofoam.tooling.casebuild pipeline
    return from_template("bar") | patch(
        "constant/solid.yaml", {"mechanical.patches.xmax.value": [load.traction * 1e6, 0.0]}
    )


def response(case: Path) -> Response:
    ...  # read the files the solver wrote


discipline = NeoFoamDiscipline(bar, "fenicsxsolid", response, run_root="runs")

scenario = create_scenario(
    [discipline], "stress", design_space(Load),
    formulation_name="DisciplinaryOpt", maximize_objective=True,
)
scenario.add_constraint("elongation", constraint_type="ineq", value=0.4)
scenario.set_differentiation_method("finite_differences", step=1e-3)
scenario.execute(algo_name="SLSQP", max_iter=10)
```

The complete case is [tests/cases/bar_case.py](tests/cases/bar_case.py).

- Every evaluation runs in its own folder `runs/run-*`, which keeps the case, the solver log,
  the inputs and the outputs.
- `processes=4` runs every solve on four MPI processes, for a solver that supports it.
- A repeated point is solved again unless the discipline has a GEMSEO cache:
  `discipline.set_cache("HDF5Cache", hdf_file_path="cache.h5")`. Delete the cache file after
  changing the case.
- An input can have many values, such as a density per cell: `density: tuple[Density, ...]`,
  with `Density = Annotated[float, Field(ge=0.0, le=1.0)]`.
- A point that cannot be built or solved raises `EvaluationError`: a DOE skips it, an
  optimisation stops.
- For derivatives, pass `gradients=`, a function from the solved case and its inputs to
  `{"stress": {"traction": ...}, ...}`. neofoam_fem's `adjoint` model supplies them for shapes
  by automatic differentiation. Without it, use finite differences as above or a gradient-free
  algorithm.

## Develop

Requires [pixi](https://pixi.sh). The tests run real solves in neofoam_fem's environment,
by default that of `../neofoam_mechanics` (set `NEOFOAM_FEM_ENV` for another one), with
OpenFOAM-v2406 (`NEOFOAM_BASHRC`).

```bash
pixi run test          # about a minute
pixi run lint
pixi run type-check
```

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
