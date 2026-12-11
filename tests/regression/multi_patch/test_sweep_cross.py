"""TransportSolve.CROSS against the exact sweeper: the low-rank transport solves must
reach the same discrete solution to the requested tolerance, in 1/2/3-D, with vacuum and
reflective boundaries, for fixed-source and k-eigenvalue problems."""

import math

import mpi4py.MPI
import pytest
import torch

from tests.unit.sweep.problems import BUILDERS, driver, quadrature
from ttnte import mpi_context
from ttnte.cross import CrossConfig, CrossRun
from ttnte.sweep import InnerSolver, SweepConfig, TransportSolve

G = 6
TOL = 1e-6


def _solve(num_dim, reflective, transport, fissile=False, n=3, **kw):
    # CROSS is serial in space (SweepSolver::build_samplers throws on more than
    # one rank). Skip on every rank alike, before any collective: a throw
    # partway through setup leaves the ranks out of step and hangs later tests.
    # (pytest-mpi has no max_size for the mpi marker.)
    if transport == TransportSolve.CROSS and mpi_context.world_size > 1:
        pytest.skip("CROSS transport solves are serial in space for now")
    cross = kw.pop("cross", CrossConfig())
    mesh, xs = BUILDERS[num_dim](G, reflective, fissile)
    sw = driver(num_dim, mesh, xs)
    cfg = SweepConfig(
        tol=TOL,
        max_iter=300,
        verbose=False,
        num_threads=4,
        transport=transport,
        cross=cross,
        **kw,
    )
    sw.setup(quadrature(num_dim, n), cfg)
    if fissile:
        sw.solve_eigenvalue(1e-8)
    else:
        sw.solve_fixed_source()
    assert sw.converged
    return sw


def _scalar_flux(sw):
    """The rank's scalar flux (empty on a rank that owns no patches)."""
    parts = [sw.get_moments(gid)[0].flatten() for gid in sw.local_gids]
    return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float64)


def _rel(a, b):
    """Relative error of local tensors (no communication)."""
    return ((a - b).norm() / b.norm()).item()


def _flux_rel(sw, ref):
    """Relative error of sw's scalar flux against ref's over all ranks: every rank gets
    the same value (a collective; call it on every rank)."""
    a, b = _scalar_flux(sw), _scalar_flux(ref)
    sums = [((a - b) ** 2).sum().item(), (b**2).sum().item()]
    if mpi_context.world_size > 1:
        sums = [mpi4py.MPI.COMM_WORLD.allreduce(v) for v in sums]
    return math.sqrt(sums[0] / sums[1])


CASES = [(d, r) for d in (1, 2, 3) for r in (False, True)]


@pytest.mark.mpi(min_size=1)
@pytest.mark.parametrize("num_dim, reflective", CASES)
def test_fixed_source_matches_exact(num_dim, reflective):
    exact = _solve(num_dim, reflective, TransportSolve.EXACT)
    cross = _solve(num_dim, reflective, TransportSolve.CROSS)
    assert _flux_rel(cross, exact) < 10 * TOL
    assert len(cross.sampling_records) > 0
    assert all(isinstance(r, CrossRun) for r in cross.sampling_records)
    assert max(r.tolerance for r in cross.sampling_records) <= (
        SweepConfig().sampling_max_tol
    )


@pytest.mark.mpi(min_size=1)
@pytest.mark.parametrize("num_dim, reflective", [(1, True), (2, True), (3, False)])
def test_eigenvalue_matches_exact(num_dim, reflective):
    exact = _solve(num_dim, reflective, TransportSolve.EXACT, fissile=True)
    cross = _solve(num_dim, reflective, TransportSolve.CROSS, fissile=True)
    assert abs(cross.k_eff - exact.k_eff) < 1e-5
    assert _flux_rel(cross, exact) < 1e-4


@pytest.mark.mpi(min_size=1)
@pytest.mark.parametrize("num_dim, reflective", [(1, True), (2, True), (3, False)])
@pytest.mark.parametrize("transport", [TransportSolve.EXACT, TransportSolve.CROSS])
def test_correction_form_fixed_source(num_dim, reflective, transport):
    exact = _solve(num_dim, reflective, TransportSolve.EXACT)
    corr = _solve(num_dim, reflective, transport, correction_form=True)
    assert _flux_rel(corr, exact) < 10 * TOL


@pytest.mark.mpi(min_size=1)
@pytest.mark.parametrize("num_dim, reflective", [(1, True), (2, True), (3, False)])
@pytest.mark.parametrize("transport", [TransportSolve.EXACT, TransportSolve.CROSS])
def test_correction_form_eigenvalue(num_dim, reflective, transport):
    exact = _solve(num_dim, reflective, TransportSolve.EXACT, fissile=True)
    corr = _solve(num_dim, reflective, transport, fissile=True, correction_form=True)
    assert abs(corr.k_eff - exact.k_eff) < 1e-5
    assert _flux_rel(corr, exact) < 1e-4
    # One transport solve per group set per outer (no right-hand side and
    # final sweeps): fewer group-set sweeps than the standard form
    if transport == TransportSolve.EXACT:
        assert corr.equivalent_sweeps < exact.equivalent_sweeps


@pytest.mark.mpi(min_size=1)
@pytest.mark.parametrize("transport", [TransportSolve.EXACT, TransportSolve.CROSS])
def test_correction_form_with_forcing(transport):
    # Loose forced inner tolerances skip GMRES in some outers; those must
    # still take the new fission source (accept y0) and not stall
    standard = _solve(2, True, TransportSolve.EXACT, fissile=True, inner_forcing=0.1)
    corr = _solve(
        2, True, transport, fissile=True, inner_forcing=0.1, correction_form=True
    )
    assert abs(corr.k_eff - standard.k_eff) < 1e-5
    assert _flux_rel(corr, standard) < 1e-4
    assert corr.num_iterations <= standard.num_iterations + 2


@pytest.mark.mpi(min_size=1)
@pytest.mark.parametrize(
    "layout",
    [
        "polar,azimuthal,space|energy",
        "polar,azimuthal|space|energy",
        "energy|space|azimuthal,polar",
    ],
)
def test_layouts_and_richardson(layout):
    exact = _solve(2, True, TransportSolve.EXACT)
    cross = _solve(
        2,
        True,
        TransportSolve.CROSS,
        cross=CrossConfig(layout=layout),
        inner_solver=InnerSolver.RICHARDSON,
    )
    assert _flux_rel(cross, exact) < 10 * TOL


@pytest.mark.mpi(min_size=1)
@pytest.mark.parametrize("num_dim", [2, 3])
def test_patch_tts_match_angular_flux(num_dim):
    """keep_angular_flux: each patch's TT in a split, reordered layout reproduces the
    exact angular flux of that patch."""
    layout = {
        2: "polar|azimuthal|y|x|energy",
        3: "energy|x,y,z|polar,azimuthal",
    }[num_dim]
    exact = _solve(num_dim, False, TransportSolve.EXACT, store_angular_flux=True)
    cross = _solve(
        num_dim,
        False,
        TransportSolve.CROSS,
        # Energy first: the angle bond grows from the initial directions by
        # one-site residual growth, which needs more sweeps
        cross=CrossConfig(layout=layout, keep_angular_flux=True, max_sweeps=40),
    )
    order = layout.replace("|", ",").split(",")
    for gid in cross.local_gids:
        cores = cross.get_patch_angular_flux_tt(gid)
        t = cores[0]
        for c in cores[1:]:
            t = torch.tensordot(t, c, ([t.dim() - 1], [0]))
        # exact: (polar, azimuthal, x, y[, z], energy)
        ref = exact.get_dense_angular_flux(gid)
        names = ["polar", "azimuthal", "x", "y", "z"][: ref.dim() - 1] + ["energy"]
        if num_dim == 2:
            names = ["polar", "azimuthal", "x", "y", "energy"]
        ref = ref.permute([names.index(a) for a in order])
        assert _rel(t.reshape(ref.shape), ref) < 1e-4


@pytest.mark.mpi(min_size=1)
def test_store_angular_flux_and_release():
    exact = _solve(2, True, TransportSolve.EXACT, store_angular_flux=True)
    cross = _solve(2, True, TransportSolve.CROSS, store_angular_flux=True)
    for gid in exact.local_gids:
        assert (
            _rel(cross.get_dense_angular_flux(gid), exact.get_dense_angular_flux(gid))
            < 1e-4
        )
    # A stored angular flux of sampled transport is the cross's own TT: kept even
    # with keep_angular_flux off
    assert cross.get_patch_angular_flux_tt(cross.local_gids[0])
    # Neither stored nor kept: the TT is released after the solve
    released = _solve(2, True, TransportSolve.CROSS)
    with pytest.raises(RuntimeError, match="No TT held"):
        released.get_patch_angular_flux_tt(released.local_gids[0])
    # An exact transport solve has no cross
    with pytest.raises(RuntimeError, match="No cross"):
        exact.get_cross()


@pytest.mark.mpi(min_size=1)
def test_angular_flux_from_kept_tt_and_histories():
    exact = _solve(2, True, TransportSolve.EXACT, store_angular_flux=True)
    cross = _solve(
        2, True, TransportSolve.CROSS, cross=CrossConfig(keep_angular_flux=True)
    )
    for gid in exact.local_gids:
        assert (
            _rel(cross.get_dense_angular_flux(gid), exact.get_dense_angular_flux(gid))
            < 1e-4
        )
    solution = cross.angular_solution()
    for gid in cross.local_gids:
        # The solution holds the cross's TT (global, its own layout): compare
        # in ttnte's fixed order
        field = solution.get_canonical_field(gid).to_dense()
        assert (
            _rel(field.reshape(-1), cross.get_dense_angular_flux(gid).reshape(-1))
            < 1e-12
        )
    records = cross.sampling_records
    history = [r.history for r in records]
    assert all(len(run) >= 1 for run in history)
    first = history[0]
    assert first[-1]["ranks"] == records[0].ranks
    assert [h["phase"] for h in first[:2]] == ["forward", "backward"]
    assert all(a["fibers"] <= b["fibers"] for a, b in zip(first, first[1:]))


@pytest.mark.mpi(min_size=1)
@pytest.mark.parametrize("num_dim, reflective", [(1, True), (2, True), (3, False)])
@pytest.mark.parametrize("correction_form", [False, True])
def test_warm_start_eigenvalue(num_dim, reflective, correction_form):
    """Each transport solve starts from the previous one's index sets: same solution,
    and no more cross sweeps per transport solve (in 1-D a cold cross already needs
    one)."""
    exact = _solve(num_dim, reflective, TransportSolve.EXACT, fissile=True)
    cold = _solve(
        num_dim,
        reflective,
        TransportSolve.CROSS,
        fissile=True,
        correction_form=correction_form,
    )
    warm = _solve(
        num_dim,
        reflective,
        TransportSolve.CROSS,
        fissile=True,
        correction_form=correction_form,
        cross=CrossConfig(warm_start=True),
    )
    assert abs(warm.k_eff - exact.k_eff) < 1e-5
    assert _flux_rel(warm, exact) < 1e-4

    def mean_sweeps(sw):
        runs = [r.history for r in sw.sampling_records]
        return sum(len(run) for run in runs) / len(runs)

    assert mean_sweeps(warm) <= mean_sweeps(cold)


@pytest.mark.mpi(min_size=1)
@pytest.mark.parametrize("num_dim, reflective", [(2, True), (3, False)])
def test_warm_start_fixed_source(num_dim, reflective):
    exact = _solve(num_dim, reflective, TransportSolve.EXACT)
    warm = _solve(
        num_dim, reflective, TransportSolve.CROSS, cross=CrossConfig(warm_start=True)
    )
    assert _flux_rel(warm, exact) < 10 * TOL


@pytest.mark.mpi(min_size=1)
@pytest.mark.parametrize("num_dim, reflective", [(1, True), (2, True), (3, False)])
@pytest.mark.parametrize("transport", [TransportSolve.EXACT, TransportSolve.CROSS])
def test_incremental_transport_eigenvalue(num_dim, reflective, transport):
    """Y0 = y_prev + T(change of the input): T is linear, so the exact sweeper must
    reproduce its own solution and the cross the exact one."""
    exact = _solve(num_dim, reflective, TransportSolve.EXACT, fissile=True)
    inc = _solve(
        num_dim,
        reflective,
        transport,
        fissile=True,
        correction_form=True,
        incremental_transport=True,
    )
    assert abs(inc.k_eff - exact.k_eff) < 1e-5
    assert _flux_rel(inc, exact) < 1e-4


@pytest.mark.mpi(min_size=1)
@pytest.mark.parametrize("transport", [TransportSolve.EXACT, TransportSolve.CROSS])
def test_incremental_transport_fixed_source(transport):
    exact = _solve(2, True, TransportSolve.EXACT)
    inc = _solve(2, True, transport, correction_form=True, incremental_transport=True)
    assert _flux_rel(inc, exact) < 10 * TOL


@pytest.mark.mpi(min_size=1)
def test_no_solution():
    mesh, xs = BUILDERS[2](G, True, False)
    sw = driver(2, mesh, xs)
    sw.setup(quadrature(2, 3), SweepConfig(tol=TOL, build_solution=False))
    assert sw.solve_fixed_source() is None
    assert sw.converged
