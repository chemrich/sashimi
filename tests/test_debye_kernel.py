"""The optional compiled kernel, and the one thing it is not allowed to be: different.

`sashimi.debye.kernel` is a second implementation of the hottest loop in
`surface.py`, selected when `sashimi-electro[fast]` is installed. The numpy path
is the reference — it defines the answer and it is what the corpus is recorded
against — so every test here is about the two agreeing, not about either being
fast.

**Bit-identical, not close.** `decided` feeds a boolean or, so a node claimed by
any rim is the node claimed by the first and nothing downstream depends on which.
That makes exact equality the right bar, and a tolerance here would pass exactly
the bug the check exists for — the same reasoning `tests/test_bench.py` and
`tests/test_debye_m7.py` both record.

**Skipping is the danger, so it is made loud.** numba is absent from the default
development environment by design, which means most runs of this file exercise
nothing. That is the "a skipped tier and a passing tier look identical" trap this
project keeps hitting — CI therefore installs the extra on its `full` leg and
asserts the compiled path was actually taken, and
`test_the_environment_agrees_with_itself` below fails rather than skips if the
two ever disagree about whether the kernel is present.
"""

from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest

from sashimi.debye import kernel
from sashimi.debye import surface as surface_module
from sashimi.debye.grid import axis_coordinates, size_grid
from sashimi.debye.surface import ReducedSurface
from sashimi.pqr import read_pqr
from sashimi.protocol import GridSpec, SolventModel, SurfaceModel

# Small enough to run on every push, and it genuinely reaches the rim loop: a
# lone sphere never does, because its two boundaries coincide.
PEPTIDE = "tests/data/ala-gly.pqr"
HAVE_NUMBA = importlib.util.find_spec("numba") is not None
needs_numba = pytest.mark.skipif(not HAVE_NUMBA, reason="numba is an optional extra")


def _masks(structure: str, monkeypatch, resolution: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """The molecular mask down both paths, on the same lattice.

    `monkeypatch` rather than mutating `os.environ` directly: a developer who
    has `SASHIMI_NO_NUMBA` exported — which is how the README says to turn the
    kernel off — would otherwise lose it for the rest of the pytest process the
    first time this ran, and every later test would silently switch paths
    against their explicit instruction.

    **Both halves set the variable, and the compiled half checks it took.** The
    first version only forced the reference half and let the other inherit the
    environment — so for exactly that developer, with numba installed and
    `SASHIMI_NO_NUMBA` exported, both halves ran the numpy path and every
    comparison in this file passed by comparing a run to itself. A check that
    cannot fail, in the file whose entire purpose is one check.
    """
    pqr = read_pqr(structure)
    solvent = SolventModel(surface_model=SurfaceModel.MOLECULAR)
    axes = axis_coordinates(size_grid(pqr, GridSpec(resolution=resolution)))

    with monkeypatch.context() as patched:
        patched.setenv(kernel.DISABLE, "true")
        reference = ReducedSurface(pqr, solvent).inside(axes)
    with monkeypatch.context() as patched:
        patched.delenv(kernel.DISABLE, raising=False)
        assert kernel.available(), "the compiled half of this comparison is not compiled"
        compiled = ReducedSurface(pqr, solvent).inside(axes)
    return reference, compiled


def test_the_environment_agrees_with_itself(monkeypatch):
    """`available()` must match reality, or every skip below is meaningless.

    It answers by `find_spec` rather than by importing numba, since importing it
    costs about a second on every `import sashimi`. That is a real optimisation
    and therefore a real thing to get wrong.
    """
    monkeypatch.delenv(kernel.DISABLE, raising=False)
    assert kernel.available() == HAVE_NUMBA


@pytest.mark.parametrize("spelling", ["TRUE", "True", "true", "1", "yes", "on", "ture"])
def test_the_disable_switch_accepts_how_people_write_it(spelling: str, monkeypatch):
    """Readable spellings, and a typo, all mean disable.

    The asymmetry is deliberate and documented in `kernel._disabled`: the
    variable is named `NO_NUMBA`, so setting it at all expresses intent to turn
    the kernel off, and off is the safe direction — the answer is identical
    either way and only the wait changes. `ture` is in this list on purpose.
    """
    monkeypatch.setenv(kernel.DISABLE, spelling)
    assert not kernel.available()
    reason = kernel.why_unavailable()
    assert reason is not None
    assert kernel.DISABLE in reason


@pytest.mark.parametrize("spelling", ["0", "false", "False", "FALSE", "no", "off", ""])
def test_a_false_spelling_does_not_disable_it(spelling: str, monkeypatch):
    """The trap the first version of this shipped with.

    `os.environ.get(DISABLE)` is truthy for any non-empty string, so
    `SASHIMI_NO_NUMBA=false` and `=0` both *disabled* the kernel — the opposite
    of what they say, and silently, because a correct-but-slow answer is
    indistinguishable from a correct one.
    """
    monkeypatch.setenv(kernel.DISABLE, spelling)
    assert kernel.available() == HAVE_NUMBA


def test_disabling_it_yields_the_reference_path(monkeypatch):
    """Otherwise the reference half of every comparison below is not the reference."""
    monkeypatch.setenv(kernel.DISABLE, "true")
    assert not kernel.available()
    assert kernel.DISABLE in str(kernel.why_unavailable())


def test_an_absent_kernel_explains_itself_and_a_present_one_says_nothing(monkeypatch):
    """`delenv` first: the README documents exporting `SASHIMI_NO_NUMBA`, and a
    developer who has taken that advice would otherwise fail this assertion for
    doing what they were told."""
    monkeypatch.delenv(kernel.DISABLE, raising=False)
    if HAVE_NUMBA:
        assert kernel.why_unavailable() is None
    else:
        reason = kernel.why_unavailable()
        assert reason is not None
        assert "numba" in reason
        # The size of the ask is part of the message: a caller deciding whether
        # to install it needs the cost, not just the benefit.
        assert "145 MB" in reason


@needs_numba
def test_a_numba_that_will_not_import_falls_back_rather_than_crashing(monkeypatch):
    """The regression an optional accelerator must never introduce.

    Needs numba present to be meaningful: without it `find_spec` short-circuits
    first and the branch under test is unreachable, so this asserts nothing on
    a machine that has no numba at all.

    numba raises `ImportError` from its own `__init__` when numpy is outside the
    window it supports, and this package pins no numpy ceiling — so `find_spec`
    saying yes is not proof the import succeeds. Before the guard, that
    environment died inside `_toroidally_reachable` on every `molecular` solve,
    on a machine that had worked before the extra existed. Slower is acceptable;
    broken is not.
    """
    monkeypatch.delenv(kernel.DISABLE, raising=False)
    kernel._importable.cache_clear()
    monkeypatch.setattr(kernel, "_importable", lambda: False)
    assert not kernel.available()
    reason = kernel.why_unavailable()
    assert reason is not None
    assert "will not import" in reason


@needs_numba
def test_the_compiled_mask_is_identical_on_a_peptide(monkeypatch):
    reference, compiled = _masks(PEPTIDE, monkeypatch)
    assert reference.any(), "the fixture decided nothing, so this compares two empties"
    assert np.array_equal(reference, compiled)


@needs_numba
def test_the_compiled_mask_is_identical_on_a_protein(monkeypatch):
    """Peptide geometry is not protein geometry: 62 rims against 11,380.

    The trap M4 records is a construction that is right on small solutes and
    wrong where three atoms meet, which is most of a real surface.
    """
    reference, compiled = _masks("tests/data/apbs-examples/fas2.pqr", monkeypatch, resolution=1.0)
    assert reference.any()
    assert np.array_equal(reference, compiled)


@needs_numba
def test_the_compiled_energy_is_identical_to_the_last_digit(monkeypatch):
    """The claim the corpus recordings rest on, stated end to end."""
    from sashimi.debye import DebyeSolver  # noqa: PLC0415 — keeps import cost local
    from sashimi.protocol import FiniteDifferenceRequest  # noqa: PLC0415

    request = FiniteDifferenceRequest(
        structure=read_pqr(PEPTIDE),
        solvent=SolventModel(surface_model=SurfaceModel.MOLECULAR),
        grid=GridSpec(resolution=0.5),
        want_potential=False,
    )
    with monkeypatch.context() as patched:
        patched.setenv(kernel.DISABLE, "true")
        reference = DebyeSolver().solve(request).energy_kj_mol
    with monkeypatch.context() as patched:
        patched.delenv(kernel.DISABLE, raising=False)
        assert kernel.available(), "the compiled half of this comparison is not compiled"
        compiled = DebyeSolver().solve(request).energy_kj_mol
    assert reference is not None
    assert repr(compiled) == repr(reference)


@needs_numba
def test_the_blocker_table_round_trips_every_rim():
    """The CSR both paths index. An off-by-one here is a wrong surface, silently."""
    pqr = read_pqr(PEPTIDE)
    surface = ReducedSurface(pqr, SolventModel(surface_model=SurfaceModel.MOLECULAR))
    flat, offset, count = surface_module._blocker_table(surface.rims)
    assert len(offset) == len(count) == len(surface.rims)
    assert int(count.sum()) == len(flat)
    for index, (*_, blockers) in enumerate(surface.rims):
        start = int(offset[index])
        assert np.array_equal(flat[start : start + int(count[index])], blockers)


def _per_family(
    structure: str, monkeypatch, resolution: float
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each family's mask down both paths, on one lattice and one geometry.

    The families are chained rather than run independently, because that is how
    `inside()` runs them: each is asked only about the nodes its predecessors
    left undecided. Grading one on the whole shell would grade it on a node set
    the solver never hands it — and the vertex family in particular exists for
    the junctions the other two cannot reach, so on the full shell it would be
    asked mostly about nodes that are already decided.
    """
    pqr = read_pqr(structure)
    surface = ReducedSurface(pqr, SolventModel(surface_model=SurfaceModel.MOLECULAR))
    axes = axis_coordinates(size_grid(pqr, GridSpec(resolution=resolution)))
    union = surface_module.inside_union_of_spheres
    undecided = union(axes, pqr.coords, pqr.radii + surface.probe) & ~union(
        axes, pqr.coords, pqr.radii
    )

    families = {
        "radial": lambda still: surface_module._radially_reachable(axes, surface.spheres, still),
        "toroidal": lambda still: surface_module._toroidally_reachable(axes, surface, still),
        "vertex": lambda still: surface_module._vertex_reachable(axes, surface, still),
    }
    out = {}
    still = undecided
    for name, family in families.items():
        with monkeypatch.context() as patched:
            patched.setenv(kernel.DISABLE, "true")
            reference = family(still)
        with monkeypatch.context() as patched:
            patched.delenv(kernel.DISABLE, raising=False)
            assert kernel.available(), "the compiled half of this comparison is not compiled"
            out[name] = (reference, family(still))
        still = still & ~reference
    return out


@needs_numba
@pytest.mark.parametrize("family", ["radial", "toroidal", "vertex"])
def test_every_compiled_family_is_identical_on_a_protein(family: str, monkeypatch):
    """All three families are compiled now, so all three are held to the same bar.

    The count assertion is not decoration. Two of these families decide a few
    hundred nodes where the first decides tens of thousands, and a comparison of
    two empty masks passes for the wrong reason — which is this repository's most
    frequent defect and the reason the vertex family is chained onto the other
    two above rather than run on the whole shell.
    """
    reference, compiled = _per_family(
        "tests/data/apbs-examples/fas2.pqr", monkeypatch, resolution=1.0
    )[family]
    assert reference.sum() > 0, f"the {family} family decided nothing, so this compares two empties"
    assert np.array_equal(reference, compiled)


@needs_numba
def test_the_compiled_energy_is_identical_on_a_protein(monkeypatch):
    """The peptide reaches every family; only a protein reaches them at scale.

    `fas2` has 906 atoms against the dipeptide's 20, and the families divide its
    shell 4,732 / 1,928 / 446 — so all three carry weight here and a kernel that
    agreed on the peptide by deciding nothing would show up.
    """
    from sashimi.debye import DebyeSolver  # noqa: PLC0415 — keeps import cost local
    from sashimi.protocol import FiniteDifferenceRequest  # noqa: PLC0415

    request = FiniteDifferenceRequest(
        structure=read_pqr("tests/data/apbs-examples/fas2.pqr"),
        solvent=SolventModel(surface_model=SurfaceModel.MOLECULAR),
        grid=GridSpec(resolution=1.0),
        want_potential=False,
    )
    with monkeypatch.context() as patched:
        patched.setenv(kernel.DISABLE, "true")
        reference = DebyeSolver().solve(request).energy_kj_mol
    with monkeypatch.context() as patched:
        patched.delenv(kernel.DISABLE, raising=False)
        assert kernel.available(), "the compiled half of this comparison is not compiled"
        compiled = DebyeSolver().solve(request).energy_kj_mol
    assert reference is not None
    assert repr(compiled) == repr(reference)


def test_the_ragged_table_round_trips_every_atoms_neighbours():
    """The CSR the radial kernel indexes, which is `_blocker_table`'s generalisation.

    Same failure mode as the rim table and a wider blast radius: an off-by-one
    here gives an atom somebody else's blockers, and the surface comes out
    subtly wrong everywhere rather than visibly wrong somewhere.
    """
    pqr = read_pqr(PEPTIDE)
    surface = ReducedSurface(pqr, SolventModel(surface_model=SurfaceModel.MOLECULAR))
    flat, offset, count = surface_module._ragged_table(surface.spheres.testable)
    assert len(offset) == len(count) == len(surface.spheres.testable)
    assert int(count.sum()) == len(flat)
    for index, testable in enumerate(surface.spheres.testable):
        start = int(offset[index])
        assert np.array_equal(flat[start : start + int(count[index])], testable)


def _both_ways(monkeypatch, build):
    """One builder's output down both paths, on one structure's geometry.

    The builders take a `_Spheres`, and `_Spheres` is itself built by one of
    them — so the bundle is made once on the reference path and handed to both
    halves. Otherwise the compiled `_rims` would be graded against neighbour
    lists the compiled `_neighbours` produced, and a shared error in the two
    would cancel instead of showing.
    """
    with monkeypatch.context() as patched:
        patched.setenv(kernel.DISABLE, "true")
        reference = build()
    with monkeypatch.context() as patched:
        patched.delenv(kernel.DISABLE, raising=False)
        assert kernel.available(), "the compiled half of this comparison is not compiled"
        compiled = build()
    return reference, compiled


@needs_numba
@pytest.mark.parametrize("structure", [PEPTIDE, "tests/data/apbs-examples/fas2.pqr"])
def test_the_compiled_neighbour_search_agrees_element_for_element(structure: str, monkeypatch):
    """Not "the same set" — the same lists, in the same order.

    The kernel walks the twenty-seven bins in the reference's order and each bin
    in ascending atom index precisely so this can be an equality rather than a
    set comparison. Order does not reach an answer, but a test that can say
    `==` catches an off-by-one that a set comparison would absorb.
    """
    pqr = read_pqr(structure)
    inflated = pqr.radii + SolventModel(surface_model=SurfaceModel.MOLECULAR).surface_radius
    reference, compiled = _both_ways(
        monkeypatch, lambda: surface_module._neighbours(pqr.coords, inflated)
    )
    assert sum(len(near) for near in reference) > 0, "no atom overlaps another in this fixture"
    assert reference == compiled


@needs_numba
@pytest.mark.parametrize("structure", [PEPTIDE, "tests/data/apbs-examples/fas2.pqr"])
def test_the_compiled_rims_are_identical_to_the_last_bit(structure: str, monkeypatch):
    """Geometry, not a verdict — so `array_equal`, never `allclose`.

    A rim circle is compared against atom radii by three later stages, so one
    ulp on a radius is a different surface rather than a rounding. This test
    found two real divergences, both `x ** 2` on a scalar resolving to the
    platform's `pow` rather than to a multiplication; `_rim` records what that
    was worth.
    """
    pqr = read_pqr(structure)
    spheres = surface_module._Spheres.around(
        pqr, SolventModel(surface_model=SurfaceModel.MOLECULAR).surface_radius
    )
    reference, compiled = _both_ways(monkeypatch, lambda: surface_module._rims(spheres))
    assert len(reference) > 0, "no two spheres meet in this fixture"
    assert len(reference) == len(compiled)

    # Reported rather than asserted bare. When this failed on one of GitHub's
    # Linux runners and passed on another, `assert np.array_equal(...)` printed
    # `assert False` and nothing else — so the cause (a BLAS `ddot` dispatched
    # per CPU, inside `np.linalg.norm`) took a CI round trip to see. A test of
    # last bits has to print the last bits.
    for index, (rim, other) in enumerate(zip(reference, compiled, strict=True)):
        for field, left, right in zip(
            ("origin", "normal", "radius", "blockers"), rim, other, strict=True
        ):
            mine, theirs = np.asarray(left), np.asarray(right)
            if np.array_equal(mine, theirs):
                continue
            detail = ""
            if mine.dtype.kind == "f":
                ulps = np.abs(mine.view(np.int64) - theirs.view(np.int64))
                detail = f", {ulps.max()} ulp apart"
            raise AssertionError(
                f"rim {index} of {len(reference)} differs in {field}{detail}:\n"
                f"  reference {mine!r}\n  compiled  {theirs!r}"
            )


@needs_numba
@pytest.mark.parametrize("structure", [PEPTIDE, "tests/data/apbs-examples/fas2.pqr"])
def test_the_compiled_seats_are_identical_to_the_last_bit(structure: str, monkeypatch):
    """Same bar as the rims, and the same reason.

    The seats reach an answer through `_within`, which reduces with `any`, so
    their *order* cannot matter — but the kernel reproduces it anyway, because
    an ordered comparison is a stronger test than an unordered one and the cost
    was sweeping the triple loop once per mirror image.
    """
    pqr = read_pqr(structure)
    spheres = surface_module._Spheres.around(
        pqr, SolventModel(surface_model=SurfaceModel.MOLECULAR).surface_radius
    )
    reference, compiled = _both_ways(monkeypatch, lambda: surface_module._probe_seats(spheres))
    assert len(reference) > 0, "no probe seats against three atoms in this fixture"
    assert np.array_equal(reference, compiled)


def test_the_rim_does_not_square_a_scalar_with_pow():
    """The defect behind the two rim divergences, pinned as an invariant.

    `x ** 2` on a scalar — Python float or numpy float64 — is a call to the
    platform's `pow`, and this platform's is off by an ulp for some inputs;
    `x * x` is correctly rounded by IEEE 754. An *array* `** 2` is safe, since
    numpy fast-paths it to `np.square`. So `_rim` spells its squares as
    multiplications, and this recomputes its radius that way to catch a
    reintroduced `**`.

    **Honest about its own reach**: on a platform whose `pow` *is* correctly
    rounded the two spellings agree and this passes either way. It is written
    as the invariant rather than as the platform quirk for exactly that reason —
    asserting `x ** 2 != x * x` would be asserting somebody's libm, and would
    redden CI the day that libm improved.
    """
    pqr = read_pqr(PEPTIDE)
    probe = SolventModel(surface_model=SurfaceModel.MOLECULAR).surface_radius
    coords, inflated = pqr.coords, pqr.radii + probe
    spheres = surface_module._Spheres.around(pqr, probe)

    checked = 0
    for i in range(len(coords)):
        for j in spheres.neighbours[i]:
            ring = surface_module._rim(coords, inflated, i, int(j))
            if ring is None:
                continue
            # Not `np.linalg.norm`, for the same reason `_rim` stopped using
            # it: numpy routes that through BLAS, whose `ddot` is dispatched per
            # CPU. This test mirrors `_rim`'s formula, so it has to mirror its
            # arithmetic too — with the norm left in, it passed on macOS and
            # failed on Linux by one ulp, which is how the BLAS dependency was
            # confirmed rather than merely suspected.
            offset = coords[j] - coords[i]
            separation = math.sqrt(
                float(offset[0]) * float(offset[0])
                + float(offset[1]) * float(offset[1])
                + float(offset[2]) * float(offset[2])
            )
            along = (
                separation * separation + inflated[i] * inflated[i] - inflated[j] * inflated[j]
            ) / (2.0 * separation)
            assert ring[2] == float(np.sqrt(inflated[i] * inflated[i] - along * along))
            checked += 1
    assert checked > 0, "no rim survived, so nothing was checked"


@needs_numba
@pytest.mark.parametrize("structure", [PEPTIDE, "tests/data/apbs-examples/fas2.pqr"])
def test_the_compiled_union_of_spheres_is_identical(structure: str, monkeypatch):
    """Both radii sets, because the two differ by more than a constant.

    `inside()` asks this twice — once at the van der Waals radii and once
    inflated by the probe — and the inflated union is roughly twice the nodes,
    with far more overlap between spheres. A kernel that got the window bounds
    right for one could still be wrong at the other.
    """
    pqr = read_pqr(structure)
    probe = SolventModel(surface_model=SurfaceModel.MOLECULAR).surface_radius
    axes = axis_coordinates(size_grid(pqr, GridSpec(resolution=1.0, padding=10.0)))
    for radii in (pqr.radii, pqr.radii + probe):
        reference, compiled = _both_ways(
            monkeypatch, lambda r=radii: surface_module.inside_union_of_spheres(axes, pqr.coords, r)
        )
        assert reference.any(), "the fixture marked nothing, so this compares two empties"
        assert np.array_equal(reference, compiled)


@needs_numba
@pytest.mark.parametrize(
    ("structure", "resolution"),
    [(PEPTIDE, 0.5), ("tests/data/apbs-examples/fas2.pqr", 1.0)],
)
@pytest.mark.parametrize("model", [SurfaceModel.MOLECULAR, SurfaceModel.VAN_DER_WAALS])
def test_the_compiled_toroidal_distance_agrees_to_the_last_bit(
    structure: str, resolution: float, model: SurfaceModel, monkeypatch
):
    """`signed_gap` down both paths, on real geometry, to the last bit.

    **This family returns geometry, not a verdict, and that raises the bar.**
    The classification kernels above write into a boolean, so a floating-point
    association only has to be *arranged* to match; `best` here is compared
    against a ramp width in `sashimi.debye.dielectric`, so one ulp is a
    different dielectric map. This module's header draws that distinction and
    this is the first distance kernel it applies to.

    Graded on `signed_gap` rather than on `_toroidal_distance` alone, because
    that is what a caller consumes and it catches a dispatch that returns
    correct numbers into the wrong array — the shape of the defect
    `test_the_signed_distance_agrees_with_the_boolean_it_is_derived_from`
    found in the radial family, where every value landed in a temporary.

    **Both surfaces**, because the van der Waals branch reaches this kernel too
    now that it measures to the union's own rims rather than to the nearest
    sphere. It hands the same loop a *different* reach — the ramp's band, where
    the solvent-excluded branch hands it the probe — so it is a second set of
    bin bounds through the same arithmetic, and the ulp bar applies to it for
    the same reason.
    """
    from sashimi.debye.grid import axis_coordinates, size_grid  # noqa: PLC0415
    from sashimi.protocol import GridSpec  # noqa: PLC0415

    pqr = read_pqr(structure)
    axes = axis_coordinates(size_grid(pqr, GridSpec(resolution=resolution, padding=10.0)))

    def build():
        surface = ReducedSurface(pqr, SolventModel(surface_model=model))
        return surface.signed_gap(axes)

    reference, compiled = _both_ways(monkeypatch, build)

    # Not vacuous: `nearest` starts saturated, so an array that agrees
    # everywhere would also agree if neither path had touched it. The band is
    # what the ramp actually reads, and it has to be populated.
    inside = int((np.abs(reference) < 0.5).sum())
    assert inside > 100, f"only {inside} nodes near the surface; this grades nothing"

    if np.array_equal(reference, compiled):
        return
    # Reported rather than asserted bare, for the reason the rim comparison
    # above gives: a test of last bits has to print the last bits.
    moved = np.flatnonzero(reference != compiled)
    ulps = np.abs(reference.view(np.int64) - compiled.view(np.int64))
    raise AssertionError(
        f"{len(moved)} of {reference.size} nodes differ, max {ulps.max()} ulp; "
        f"first at flat index {moved[0]}: reference {reference.ravel()[moved[0]]!r} "
        f"compiled {compiled.ravel()[moved[0]]!r}"
    )


@needs_numba
def test_the_distance_reaches_past_the_probe_where_the_boolean_twin_stops():
    """The precondition that makes the gate above able to fail, asserted.

    `kernel._compiled` skips a pair once `gap*gap + axial*axial > probe*probe` —
    correct for a boolean, wrong for a distance, because
    `ReducedSurface.signed_gap` fills to `far = 2 * probe` and the ramp reads
    the whole band. Transcribing that one line into the distance kernel is the
    single most likely copy-paste error in it.

    **The mutation was run rather than described.** Inserting the cull into
    `_compiled_distance` reddens the comparison above by **637 of 240,825 nodes
    on `ala-gly` at 0.5 A and 1,552 of 207,025 on `fas2` at 1.0 A** — the first
    differing node reading -0.4266 against -0.4352. Restoring the kernel greens
    it. That is recorded here rather than automated because reinstating it costs
    a numba recompile, and this module's header already notes three subtle
    mutations that moved no node at all — so a gate this family passes needs its
    control shown, not assumed.

    What is asserted here is the property that makes the cull matter: nodes
    whose nearest legal probe centre is genuinely **further than one probe** and
    nearer than the saturation fill. Those are exactly the nodes the cull would
    corrupt, and if the population ever empties the comparison above stops being
    able to catch it.
    """
    from sashimi.debye.grid import axis_coordinates, size_grid  # noqa: PLC0415
    from sashimi.protocol import GridSpec  # noqa: PLC0415

    pqr = read_pqr("tests/data/apbs-examples/fas2.pqr")
    axes = axis_coordinates(size_grid(pqr, GridSpec(resolution=1.0, padding=10.0)))
    solvent = SolventModel(surface_model=SurfaceModel.MOLECULAR)
    gap = ReducedSurface(pqr, solvent).signed_gap(axes)

    probe = solvent.surface_radius
    # `gap = probe - nearest`, so this is `probe < nearest < 2 * probe`: computed
    # by a family, past the probe, and short of the saturation fill.
    beyond = int(((gap < 0.0) & (gap > -probe)).sum())
    assert beyond > 100, (
        f"only {beyond} nodes lie between one probe and the fill, so a kernel "
        "that culled at the probe would be nearly indistinguishable here"
    )


def _assert_bit_identical(reference: np.ndarray, compiled: np.ndarray, label: str) -> None:
    """Assert `np.array_equal` and report the exact ulp delta on failure."""
    if np.array_equal(reference, compiled):
        return
    moved = np.flatnonzero(reference != compiled)
    ulps = np.abs(reference.view(np.int64) - compiled.view(np.int64))
    raise AssertionError(
        f"{label}: {len(moved)} of {reference.size} nodes differ, max {ulps.max()} ulp; "
        f"first at flat index {moved[0]}: reference {reference.ravel()[moved[0]]!r} "
        f"compiled {compiled.ravel()[moved[0]]!r}"
    )


@needs_numba
@pytest.mark.parametrize(
    ("structure", "resolution"),
    [(PEPTIDE, 0.5), ("tests/data/apbs-examples/fas2.pqr", 1.0)],
)
@pytest.mark.parametrize("model", [SurfaceModel.MOLECULAR, SurfaceModel.VAN_DER_WAALS])
def test_the_compiled_radial_distance_agrees_to_the_last_bit(
    structure: str, resolution: float, model: SurfaceModel, monkeypatch
):
    """`_radial_distance` down both paths on real geometry, to the last bit."""
    pqr = read_pqr(structure)
    solvent = SolventModel(surface_model=model)
    surface = ReducedSurface(pqr, solvent)
    axes = axis_coordinates(size_grid(pqr, GridSpec(resolution=resolution, padding=10.0)))
    inflated = pqr.radii + surface.probe
    shell = surface_module.inside_union_of_spheres(axes, pqr.coords, inflated)
    far = 2.0 * (surface.probe if surface.probe > 0.0 else float(np.max(pqr.radii)))

    def build():
        nearest = np.where(shell, far, 0.0).astype(np.float64)
        surface_module._radial_distance(axes, surface.spheres, shell, nearest)
        return nearest

    reference, compiled = _both_ways(monkeypatch, build)
    lowered = int((shell & (reference < far)).sum())
    assert lowered > 100, f"only {lowered} nodes lowered by _radial_distance; test is vacuous"
    # Non-vacuity for the `span < radius` guard: ensure the shell genuinely has
    # nodes left untouched at `far` (either blocked or at/beyond the sphere edge).
    untouched = int((shell & (reference == far)).sum())
    assert untouched > 0, "no shell node remained at `far`, so the early-out/bound is unexercised"
    _assert_bit_identical(reference, compiled, f"radial_distance({structure}, {model.value})")


@needs_numba
@pytest.mark.parametrize(
    ("structure", "resolution"),
    [(PEPTIDE, 0.5), ("tests/data/apbs-examples/fas2.pqr", 1.0)],
)
@pytest.mark.parametrize("model", [SurfaceModel.MOLECULAR, SurfaceModel.VAN_DER_WAALS])
def test_the_compiled_vertex_distance_agrees_to_the_last_bit(
    structure: str, resolution: float, model: SurfaceModel, monkeypatch
):
    """`_vertex_distance` down both paths on real geometry, to the last bit."""
    pqr = read_pqr(structure)
    solvent = SolventModel(surface_model=model)
    surface = ReducedSurface(pqr, solvent)
    axes = axis_coordinates(size_grid(pqr, GridSpec(resolution=resolution, padding=10.0)))
    inflated = pqr.radii + surface.probe
    shell = surface_module.inside_union_of_spheres(axes, pqr.coords, inflated)
    reach = 2.0 * surface.probe if surface.probe > 0.0 else float(np.max(pqr.radii))
    far = 2.0 * reach

    def build():
        nearest = np.where(shell, far, 0.0).astype(np.float64)
        surface_module._vertex_distance(axes, surface, shell, nearest, reach=reach)
        return nearest

    reference, compiled = _both_ways(monkeypatch, build)
    lowered = int((shell & (reference < far)).sum())
    assert lowered > 100, f"only {lowered} nodes lowered by _vertex_distance; test is vacuous"
    _assert_bit_identical(reference, compiled, f"vertex_distance({structure}, {model.value})")


@needs_numba
def test_vertex_distance_lowers_nodes_left_by_radial_and_toroidal(monkeypatch):
    """Non-vacuity guard: seats genuinely win nodes in the real `signed_gap` pipeline."""
    pqr = read_pqr("tests/data/apbs-examples/fas2.pqr")
    solvent = SolventModel(surface_model=SurfaceModel.MOLECULAR)
    surface = ReducedSurface(pqr, solvent)
    axes = axis_coordinates(size_grid(pqr, GridSpec(resolution=1.0, padding=10.0)))
    shell = surface_module.inside_union_of_spheres(axes, pqr.coords, pqr.radii + surface.probe)
    far = 2.0 * surface.probe

    before = np.where(shell, far, 0.0).astype(np.float64)
    surface_module._radial_distance(axes, surface.spheres, shell, before)
    surface_module._toroidal_distance(axes, surface, shell, before, reach=far)

    def build():
        after = before.copy()
        surface_module._vertex_distance(axes, surface, shell, after, reach=far)
        return after

    reference, compiled = _both_ways(monkeypatch, build)
    improved = int((reference < before).sum())
    assert improved > 0, "seats lowered no node beyond radial+toroidal on fas2"
    _assert_bit_identical(reference, compiled, "vertex_distance(after radial+toroidal, fas2)")


@needs_numba
@pytest.mark.parametrize(
    ("structure", "resolution"),
    [(PEPTIDE, 0.5), ("tests/data/apbs-examples/fas2.pqr", 1.0)],
)
@pytest.mark.parametrize("reach", [None, 0.5, 1.0])
def test_the_compiled_union_gap_agrees_to_the_last_bit(
    structure: str, resolution: float, reach: float | None, monkeypatch
):
    """`_union_gap` down both paths for both unclamped and windowed calls."""
    pqr = read_pqr(structure)
    axes = axis_coordinates(size_grid(pqr, GridSpec(resolution=resolution, padding=10.0)))

    reference, compiled = _both_ways(
        monkeypatch,
        lambda: surface_module._union_gap(axes, pqr.coords, pqr.radii, reach=reach),
    )
    assert int((reference < 0.0).sum()) > 100, "no interior nodes; test is vacuous"
    assert int((reference > 0.0).sum()) > 100, "no exterior nodes; test is vacuous"
    if reach is not None:
        assert int((reference == reach).sum()) > 100, (
            "no nodes clamped at `reach`; windowing branch is unexercised"
        )
    _assert_bit_identical(reference, compiled, f"union_gap({structure}, reach={reach})")


@needs_numba
@pytest.mark.parametrize("reach", [None, 1.5])
def test_union_gap_does_not_skip_zero_radius_atoms(reach: float | None, monkeypatch):
    """Control guard: unlike `mark_union`, `union_gap` includes zero-radius atoms.

    Copying `if radius <= 0.0: continue` from `_compiled_union` into
    `_compiled_union_gap` would leave a zero-radius atom's grid at `inf`/`reach`.
    """
    axes = [np.linspace(-2.0, 2.0, 9), np.linspace(-2.0, 2.0, 9), np.linspace(-2.0, 2.0, 9)]
    coords = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    radii = np.array([0.0], dtype=np.float64)

    reference, compiled = _both_ways(
        monkeypatch,
        lambda: surface_module._union_gap(axes, coords, radii, reach=reach),
    )
    fill = np.inf if reach is None else reach
    assert int((reference < fill).sum()) > 0, "zero-radius atom contributed nothing in reference"
    assert reference[4, 4, 4] == 0.0
    _assert_bit_identical(reference, compiled, f"union_gap(zero-radius, reach={reach})")


@needs_numba
def test_distance_radial_excludes_bounding_box_corners_outside_sphere(monkeypatch):
    """Control guard: `_radial_distance` must exclude `span >= radius`.

    Omitting that check from `_compiled_distance_radial` writes negative
    `radius - span` distances at box corners outside the sphere.
    """
    axes = [np.linspace(-1.5, 1.5, 7), np.linspace(-1.5, 1.5, 7), np.linspace(-1.5, 1.5, 7)]
    coords = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    radii = np.array([1.0], dtype=np.float64)
    shell = np.ones((7, 7, 7), dtype=bool)
    far = 5.0
    testable = (
        np.zeros(0, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
    )

    def build():
        nearest = np.full((7, 7, 7), far, dtype=np.float64)
        if kernel.available():
            kernel.distance_radial(
                axes, coords, radii, testable, shell, nearest, surface_module.DEGENERATE
            )
            return nearest
        spheres = surface_module._Spheres(
            coords=coords,
            inflated=radii,
            neighbours=[[]],
            probe=0.0,
            testable=[np.zeros(0, dtype=np.int64)],
        )
        surface_module._radial_distance(axes, spheres, shell, nearest)
        return nearest

    reference, compiled = _both_ways(monkeypatch, build)
    assert np.all(reference > 0.0), "reference produced non-positive radial distance"
    assert reference[3, 3, 3] == far, "degenerate centre node was not skipped"
    assert reference[1, 1, 1] == far, "bounding-box corner with span >= radius was not skipped"
    _assert_bit_identical(reference, compiled, "distance_radial(single sphere bounds)")


def test_new_kernels_are_exported_in_all():
    """The three new kernel entry points are part of `kernel.__all__`."""
    for name in ("distance_radial", "distance_seated", "union_gap"):
        assert name in kernel.__all__
        assert callable(getattr(kernel, name))
