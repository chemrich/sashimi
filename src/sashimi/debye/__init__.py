"""debye: a clean-room Poisson-Boltzmann solver, in process and in pure Python.

In-repo as `sashimi.debye` by the decision recorded in ROADMAP.md sections 10,
12 and 14: the packaging cycle a separate repo would avoid does not bite until
there is a consumer other than sashimi, and the corpus, the registry and the
protocol all live here. `tests/test_protocol_boundary.py` is what keeps the
extraction mechanical when that changes — debye is the first module that would
want to reach into `sashimi.apbs` for a shortcut, and the layering test is the
thing that says no.

Registered in `sashimi.backends` as of M5, once the solvent-excluded surface
arrived at M4 so debye could answer the default `molecular` surface model. It
needs no external binary, making it the portable reference backend alongside
APBS, DelPhi, and TABI-PB.
"""

from __future__ import annotations

from sashimi.debye.backend import BACKEND_VERSION, DebyeSolver
from sashimi.debye.options import SUPPORTED_SURFACES, DebyeOptions

__all__ = ["BACKEND_VERSION", "SUPPORTED_SURFACES", "DebyeOptions", "DebyeSolver"]
