"""Makes the cases in ``cases/`` importable, also in the worker processes of a parallel DOE."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "cases"))
