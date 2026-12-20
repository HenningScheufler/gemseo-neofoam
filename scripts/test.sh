#!/bin/bash
# Run the tests in neofoam_fem's environment: pixi run test [PYTEST OPTIONS]
set -euo pipefail
cd "$(dirname "$0")/.."
# OpenFOAM's bashrc uses unset variables and returns non-zero
set +eu
# shellcheck disable=SC1090
source "$NEOFOAM_BASHRC" >/dev/null 2>&1
set -eu
export PATH="$NEOFOAM_FEM_ENV/bin:$PATH"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# one thread: the dolfinx solves oversubscribe the cores otherwise
export OMP_NUM_THREADS=1
exec python -m pytest "$@"
