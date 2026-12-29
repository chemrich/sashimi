"""Binary-free unit tests for APBS 3.4.1 and 3.5.0 parsing, provenance, and DX naming."""

from __future__ import annotations

import hashlib
import stat
import textwrap
from pathlib import Path

import numpy as np
import pytest

from sashimi.apbs import discover
from sashimi.apbs.discover import _VERSION_RE, ApbsBinary, _probe_version, discover_apbs
from sashimi.apbs.run import find_potential
from sashimi.dx import read_dx

_BANNER_TEMPLATE = textwrap.dedent(
    """\
    ----------------------------------------------------------------------
        APBS -- Adaptive Poisson-Boltzmann Solver
        Version APBS {version}
    ----------------------------------------------------------------------
    This executable compiled on {compiled}

    APBS {version}
    """
)


@pytest.mark.parametrize(
    ("version", "compiled"),
    [
        ("3.4.1", "Apr 29 2022 at 18:53:08"),
        ("3.5.0", "Oct 26 2026 at 04:09:46"),
    ],
)
def test_version_regex_parses_supported_banners(version: str, compiled: str) -> None:
    banner = _BANNER_TEMPLATE.format(version=version, compiled=compiled)
    match = _VERSION_RE.search(banner)
    assert match is not None
    assert match.group(1) == version


@pytest.mark.parametrize("version", ["3.4.1", "3.5.0"])
def test_probe_version_handles_nonzero_exit_and_isolates_io_mc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    """Real `apbs --version` exits 13 and writes `io.mc` into its cwd."""
    script = tmp_path / "fake-apbs"
    script.write_text(
        "#!/bin/sh\n"
        "printf 'log' > io.mc\n"
        f"printf '    Version APBS {version}\\n\\nAPBS {version}\\n' >&2\n"
        "exit 13\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)

    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)

    assert _probe_version(script) == version
    assert not (caller / "io.mc").exists()


@pytest.mark.parametrize("version", ["3.4.1", "3.5.0"])
def test_apbs_binary_label_and_sha256(tmp_path: Path, version: str) -> None:
    payload = f"binary-content-for-{version}".encode()
    path = tmp_path / f"apbs-{version}"
    path.write_bytes(payload)

    binary = ApbsBinary(path=path, version=version)
    assert binary.label == f"apbs-{version}"
    assert binary.sha256 == hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize("version", ["3.4.1", "3.5.0"])
def test_discover_apbs_accepts_explicit_supported_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    script = tmp_path / "apbs"
    script.write_text(f"#!/bin/sh\necho 'APBS {version}'\nexit 13\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)

    discover._discover_cached.cache_clear()
    monkeypatch.setenv("SASHIMI_APBS_PATH", str(script))
    try:
        found = discover_apbs()
        assert found.version == version
        assert found.label == f"apbs-{version}"
        assert found.path == script.resolve()
        assert found.sha256 == hashlib.sha256(script.read_bytes()).hexdigest()
    finally:
        discover._discover_cached.cache_clear()


@pytest.mark.parametrize("filename", ["potential.dx", "potential-PE0.dx"])
def test_find_potential_and_read_dx_for_apbs_350_output(tmp_path: Path, filename: str) -> None:
    dx_path = tmp_path / filename
    dx_path.write_text(
        textwrap.dedent(
            """\
            # Data from APBS 3.5.0
            #
            # POTENTIAL (kT/e)
            #
            object 1 class gridpositions counts 2 2 2
            origin 0.000000e+00 0.000000e+00 0.000000e+00
            delta 1.000000e+00 0.000000e+00 0.000000e+00
            delta 0.000000e+00 1.000000e+00 0.000000e+00
            delta 0.000000e+00 0.000000e+00 1.000000e+00
            object 2 class gridconnections counts 2 2 2
            object 3 class array type double rank 0 items 8 data follows
            1.0 2.0 3.0
            4.0 5.0 6.0
            7.0 8.0
            attribute "dep" string "positions"
            object "regular positions regular connections" class field
            component "positions" value 1
            component "connections" value 2
            component "data" value 3
            """
        )
    )

    found = find_potential(tmp_path)
    assert found == dx_path
    grid = read_dx(found)
    assert grid.shape == (2, 2, 2)
    np.testing.assert_allclose(grid.values.ravel(), np.arange(1.0, 9.0))
