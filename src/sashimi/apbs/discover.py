"""Locating the APBS binary.

Order: `$SASHIMI_APBS_PATH`, then `shutil.which`, then an active conda
environment. APBS is a compiled binary that no Python installer can provide, so
it comes from a package manager (`brew install brewsci/bio/apbs`, `apt install
apbs`, `micromamba install -c conda-forge apbs`) and `which` is the normal
answer. The conda fallback is a courtesy for environments that still supply it.

Nothing here pins a version — the supported versions (3.4.1 and 3.5.0) are
asserted in the test suite and re-verified against the golden corpus, so a
drifted system binary fails loudly with numbers rather than silently at import.
The resolved path and version travel in `SolveResult.backend` and the
diagnostics either way.

Every APBS invocation writes an `io.mc` log into the working directory,
`--version` included, so the version probe runs inside a temp dir.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sashimi.errors import BackendUnavailable

__all__ = ["ApbsBinary", "ApbsNotFound", "discover_apbs"]

_VERSION_RE = re.compile(r"APBS\s+(\d+\.\d+\.\d+)")
# `brew install apbs` does not work and never did: APBS is not in homebrew-core.
# It lives in the third-party `brewsci/bio` tap, which recent Homebrew refuses to
# load without an explicit trust step, so the tap has to be named. A hint that
# names a command which fails is worse than no hint — the reader believes the
# problem is their machine.
_INSTALL_HINT = (
    "Install it with `brew tap brewsci/bio && brew install brewsci/bio/apbs` (macOS, 3.4.1), "
    "`apt install apbs` (Ubuntu 24.04+ / Debian 12+), or `micromamba install -c "
    "conda-forge apbs=3.5.0` (recommended; 3.4.1 also supported); or point $SASHIMI_APBS_PATH "
    "at an existing binary. If you do not need APBS specifically, `debye` and `gb` "
    "run in this process and need no binary at all."
)


class ApbsNotFound(BackendUnavailable):
    """The APBS binary could not be located, or is not runnable."""


@dataclass(frozen=True)
class ApbsBinary:
    path: Path
    version: str

    @property
    def label(self) -> str:
        """Provenance string for `Provenance.backend`."""
        return f"apbs-{self.version}"

    @property
    def sha256(self) -> str:
        """Checksum of the binary that produced a result.

        Version alone is not provenance: distributions patch, and conda-forge,
        Debian and Homebrew all ship builds calling themselves the same version
        (e.g. 3.4.1 or 3.5.0) that differ observably (ROADMAP.md section 5).
        Cached per resolved path, since the file cannot change under us without
        the path resolving elsewhere.
        """
        return _checksum(str(self.path))


@lru_cache(maxsize=8)
def _checksum(path: str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _candidates() -> list[Path]:
    found: list[Path] = []

    if explicit := os.environ.get("SASHIMI_APBS_PATH"):
        found.append(Path(explicit).expanduser())

    if on_path := shutil.which("apbs"):
        found.append(Path(on_path))

    # Courtesy fallback for conda users; `conda activate` exports CONDA_PREFIX.
    if prefix := os.environ.get("CONDA_PREFIX"):
        found.append(Path(prefix) / "bin" / "apbs")

    return found


def _probe_version(path: Path) -> str | None:
    """Run `apbs --version` in a temp dir; return the version or None."""
    with tempfile.TemporaryDirectory(prefix="sashimi-probe-") as tmp:
        try:
            proc = subprocess.run(
                [str(path), "--version"],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=tmp,
                check=False,  # a non-zero exit just means "not a usable APBS"
            )
        except (OSError, subprocess.SubprocessError):
            return None
    match = _VERSION_RE.search(proc.stdout + proc.stderr)
    return match.group(1) if match else None


@lru_cache(maxsize=8)
def _discover_cached(_explicit: str | None, _conda_prefix: str | None, _cwd: str) -> ApbsBinary:
    """Arguments are cache keys only; `_candidates` reads the environment itself."""
    tried: list[str] = []
    for candidate in _candidates():
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            tried.append(f"{candidate} (missing or not executable)")
            continue
        version = _probe_version(candidate)
        if version is None:
            tried.append(f"{candidate} (did not report a version)")
            continue
        return ApbsBinary(path=candidate.resolve(), version=version)

    detail = "\n  ".join(tried) if tried else "no candidate paths"
    raise ApbsNotFound(f"No usable APBS binary found. Tried:\n  {detail}\n\n{_INSTALL_HINT}")


def discover_apbs() -> ApbsBinary:
    """Locate APBS. Cached per (SASHIMI_APBS_PATH, CONDA_PREFIX, cwd)."""
    return _discover_cached(
        os.environ.get("SASHIMI_APBS_PATH"),
        os.environ.get("CONDA_PREFIX"),
        str(Path.cwd()),
    )
